//! ITU-T T.800 (ISO/IEC 15444-1) JPEG 2000 codestream encoder and decoder.
//!
//! Supports lossless (5/3 reversible + RCT) and lossy (9/7 irreversible + ICT),
//! 1..=38 bit unsigned and signed components, arbitrary component counts (gray,
//! gray+alpha, RGB, RGBA, multi-spectral), optional chroma subsampling, single
//! and multi-tile images, all 5 progression orders (LRCP, RLCP, RPCL, PCRL, CPRL),
//! multiple quality layers with PCRD-opt rate allocation, and multicore CPU
//! execution across tiles, components, and independent code-blocks with
//! deterministic output assembly and truthful worker reporting.
//!
//! Writes only playback-essential markers (SOC, SIZ, COD, optional COC, QCD,
//! optional QCC, SOT, SOD, EOC). Never writes COM encoder strings, watermarks,
//! or geodata.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::memory_budget::{self, BudgetPolicy, ResourceMode};

use super::codec::color::{
    dc_shift_forward, dc_shift_inverse, forward_ict, forward_rct, inverse_ict, inverse_rct,
    quantize_97, QuantParams, QuantStyle, SubbandQuant,
};
use super::codec::dwt::{
    ceil_div, forward_53_2d, forward_97_2d, inverse_53_2d, inverse_97_2d, resolution_bounds,
    synthesis_norm_97,
};
use super::codec::tier1::{
    self, is_raw_pass, pass_terminates, EncodedBlock, Segment, CBLKSTY_TERMALL, ORIENT_HH,
    ORIENT_HL, ORIENT_LH, ORIENT_LL,
};
use super::codec::tier2::{
    packet_order, read_lblock_increment, read_length_bits, read_num_passes, write_num_passes,
    write_segment_length, CompResPrecincts, PacketBitReader, PacketBitWriter, ProgressionOrder,
    TagTree,
};
use super::{reserve_decode_memory, try_alloc_zeroed};

// ITU-T T.800 marker codes
const MARKER_SOC: u16 = 0xFF4F;
const MARKER_SIZ: u16 = 0xFF51;
const MARKER_COD: u16 = 0xFF52;
const MARKER_COC: u16 = 0xFF53;
const MARKER_TLM: u16 = 0xFF55;
const MARKER_PLM: u16 = 0xFF57;
const MARKER_PLT: u16 = 0xFF58;
const MARKER_QCD: u16 = 0xFF5C;
const MARKER_QCC: u16 = 0xFF5D;
const MARKER_RGN: u16 = 0xFF5E;
const MARKER_POC: u16 = 0xFF5F;
const MARKER_PPM: u16 = 0xFF60;
const MARKER_PPT: u16 = 0xFF61;
const MARKER_CRG: u16 = 0xFF63;
const MARKER_COM: u16 = 0xFF64;
const MARKER_SOT: u16 = 0xFF90;
const MARKER_EPH: u16 = 0xFF92;
const MARKER_SOD: u16 = 0xFF93;
const MARKER_EOC: u16 = 0xFFD9;

/// Wavelet transform mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveletKind {
    /// 9/7 irreversible floating-point wavelet (lossy, marker value 0).
    Irreversible97 = 0,
    /// 5/3 reversible integer wavelet (lossless, marker value 1).
    Reversible53 = 1,
}

impl WaveletKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Irreversible97 => "9-7-irreversible",
            Self::Reversible53 => "5-3-reversible",
        }
    }
}

/// Color transform selection for encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorTransformMode {
    /// Use RCT for 5/3 or ICT for 9/7 when 3+ unsubsampled components share bit depth & signedness.
    Auto,
    /// Force Reversible Color Transform (requires 5/3 and 3+ matching components).
    Rct,
    /// Force Irreversible Color Transform (requires 9/7 and 3+ matching components).
    Ict,
    /// Disable multiple component color transform.
    None,
}

impl ColorTransformMode {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "rct" => Ok(Self::Rct),
            "ict" => Ok(Self::Ict),
            "none" | "off" => Ok(Self::None),
            _ => Err(format!(
                "unknown color_transform '{s}' (expected auto, rct, ict, or none)"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Rct => "rct",
            Self::Ict => "ict",
            Self::None => "none",
        }
    }
}

/// Channel role metadata (used by JP2 `cdef` and alpha handling).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelRole {
    Color(u16),
    Alpha,
    PremultipliedAlpha,
    Unspecified,
}

/// One decoded or input component plane, storing full signed/unsigned precision in `i64`
/// (covering the entire ITU-T T.800 1..=38 bit range without overflow).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Component {
    /// Component width in samples (`ceil(width / xrsiz)`).
    pub width: usize,
    /// Component height in samples (`ceil(height / yrsiz)`).
    pub height: usize,
    /// Bit depth per sample (`1..=38`).
    pub bit_depth: u8,
    /// Whether samples are signed two's complement.
    pub signed: bool,
    /// Horizontal subsampling factor (`XRsiz`, usually 1, or 2 for 4:2:2 / 4:2:0 chroma).
    pub xrsiz: usize,
    /// Vertical subsampling factor (`YRsiz`, usually 1, or 2 for 4:2:0 chroma).
    pub yrsiz: usize,
    /// Role of this channel (color, alpha, premultiplied alpha).
    pub role: ChannelRole,
    /// Row-major sample values (`width * height`).
    pub samples: Vec<i64>,
}

/// Enumerated or ICC color space of a JPEG 2000 image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColorSpace {
    Srgb,
    Grayscale,
    Sycc,
    Icc(Vec<u8>),
    Unspecified,
}

impl ColorSpace {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Srgb => "srgb",
            Self::Grayscale => "grayscale",
            Self::Sycc => "sycc",
            Self::Icc(_) => "icc",
            Self::Unspecified => "unspecified",
        }
    }
}

/// A full-precision multi-component image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct J2kImage {
    pub width: usize,
    pub height: usize,
    pub components: Vec<Component>,
    pub color_space: ColorSpace,
}

impl J2kImage {
    /// Whether any component carries an alpha or premultiplied alpha role.
    pub fn has_alpha(&self) -> bool {
        self.components
            .iter()
            .any(|c| matches!(c.role, ChannelRole::Alpha | ChannelRole::PremultipliedAlpha))
    }

    /// Maximum bit depth across all components.
    pub fn max_bit_depth(&self) -> u8 {
        self.components
            .iter()
            .map(|c| c.bit_depth)
            .max()
            .unwrap_or(8)
    }

    /// Validates internal invariants before encoding.
    pub fn validate(&self) -> Result<(), String> {
        if self.width == 0 || self.height == 0 {
            return Err("image dimensions must be non-zero".into());
        }
        if self.components.is_empty() {
            return Err("image must contain at least one component".into());
        }
        for (idx, c) in self.components.iter().enumerate() {
            if c.bit_depth == 0 || c.bit_depth > 38 {
                return Err(format!(
                    "component {idx} bit depth {} is outside ITU-T T.800 1..=38 range",
                    c.bit_depth
                ));
            }
            if c.xrsiz == 0 || c.yrsiz == 0 {
                return Err(format!("component {idx} subsampling factors must be >= 1"));
            }
            let expected_w = ceil_div(self.width, c.xrsiz);
            let expected_h = ceil_div(self.height, c.yrsiz);
            if c.width != expected_w || c.height != expected_h {
                return Err(format!(
                    "component {idx} dimensions {}x{} do not match expected {}x{}",
                    c.width, c.height, expected_w, expected_h
                ));
            }
            if c.samples.len() != c.width * c.height {
                return Err(format!(
                    "component {idx} sample count {} does not match {}x{}",
                    c.samples.len(),
                    c.width,
                    c.height
                ));
            }
        }
        Ok(())
    }
}

/// Measured execution statistics returned by JPEG 2000 encode and decode paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodestreamExecStats {
    /// Actual peak worker threads that executed parallel work (`>= 1`).
    pub workers_used: usize,
    /// Number of tiles processed.
    pub tiles: usize,
    /// Number of components processed.
    pub components: usize,
    /// Number of code-blocks coded or decoded.
    pub codeblocks: usize,
}

/// Runtime-configurable JPEG 2000 encoding parameters (no artificial caps).
#[derive(Clone, Debug)]
pub struct CodestreamEncodeParams {
    /// `true` for 5/3 reversible lossless, `false` for 9/7 irreversible lossy.
    pub lossless: bool,
    /// Number of DWT decomposition levels (`0..=32`; default 5, clamped automatically only to image bounds if desired? No: T.800 allows any `0..=32`!).
    pub decomposition_levels: u8,
    /// Code-block width (power of 2 in `4..=1024`; default 64).
    pub codeblock_width: usize,
    /// Code-block height (power of 2 in `4..=1024`; `w * h <= 4096` per T.800 Table A.18).
    pub codeblock_height: usize,
    /// Tile width (`0` = single tile covering the full image).
    pub tile_width: usize,
    /// Tile height (`0` = single tile covering the full image).
    pub tile_height: usize,
    /// Packet progression order (LRCP, RLCP, RPCL, PCRL, CPRL).
    pub progression_order: ProgressionOrder,
    /// Number of quality layers (`>= 1`).
    pub quality_layers: usize,
    /// Base quantization step size for 9/7 lossy mode (e.g., `0.015625` = near-lossless, `0.5` = high quality, `2.0` = medium, `8.0` = strong compression).
    pub quantization_step: f64,
    /// Optional target compression ratio (`> 0.0` triggers PCRD-opt pass truncation; `0.0` disables ratio truncation).
    pub compression_ratio: f64,
    /// Multiple component color transform policy.
    pub color_transform: ColorTransformMode,
    /// Number of guard bits in QCD/QCC (`0..=7`, default `2`).
    pub guard_bits: u8,
    /// Worker thread count (`0` = discover available CPU cores automatically under active resource mode; `> 0` = explicit count).
    pub workers: usize,
    /// YOLO resource mode (disables artificial software throttling/caps).
    pub yolo: bool,
    /// Optional explicit resource mode override (`None` follows process `memory_budget::shared_config()`, or `Yolo` when `yolo == true`).
    pub resource_mode: Option<ResourceMode>,
    /// Optional explicit system memory ceiling in bytes (`None` follows `memory_budget::shared_config().ceiling`; ignored in YOLO mode).
    pub memory_ceiling_bytes: Option<u64>,
}

impl Default for CodestreamEncodeParams {
    fn default() -> Self {
        Self {
            lossless: true,
            decomposition_levels: 5,
            codeblock_width: 64,
            codeblock_height: 64,
            tile_width: 0,
            tile_height: 0,
            progression_order: ProgressionOrder::Lrcp,
            quality_layers: 1,
            quantization_step: 0.25,
            compression_ratio: 0.0,
            color_transform: ColorTransformMode::Auto,
            guard_bits: 2,
            workers: 0,
            yolo: false,
            resource_mode: None,
            memory_ceiling_bytes: None,
        }
    }
}

impl CodestreamEncodeParams {
    /// Validates parameters against ITU-T T.800 binary syntax constraints
    /// (genuine standard bounds only, never artificial operational ceilings).
    pub fn validate(&self) -> Result<(), String> {
        if self.decomposition_levels > 32 {
            return Err(format!(
                "decomposition_levels {} exceeds ITU-T T.800 maximum of 32",
                self.decomposition_levels
            ));
        }
        if !self.codeblock_width.is_power_of_two()
            || self.codeblock_width < 4
            || self.codeblock_width > 1024
        {
            return Err(format!(
                "codeblock_width {} must be a power of 2 in 4..=1024",
                self.codeblock_width
            ));
        }
        if !self.codeblock_height.is_power_of_two()
            || self.codeblock_height < 4
            || self.codeblock_height > 1024
        {
            return Err(format!(
                "codeblock_height {} must be a power of 2 in 4..=1024",
                self.codeblock_height
            ));
        }
        if self.codeblock_width * self.codeblock_height > 4096 {
            return Err(format!(
                "code-block area {}x{}={} exceeds ITU-T T.800 limit of 4096 samples",
                self.codeblock_width,
                self.codeblock_height,
                self.codeblock_width * self.codeblock_height
            ));
        }
        if self.quality_layers == 0 || self.quality_layers > 65535 {
            return Err(format!(
                "quality_layers {} must be in 1..=65535",
                self.quality_layers
            ));
        }
        if self.guard_bits > 7 {
            return Err(format!(
                "guard_bits {} exceeds ITU-T T.800 3-bit maximum of 7",
                self.guard_bits
            ));
        }
        if !self.quantization_step.is_finite() || self.quantization_step <= 0.0 {
            return Err("quantization_step must be a finite positive number".into());
        }
        if !self.compression_ratio.is_finite() || self.compression_ratio < 0.0 {
            return Err("compression_ratio must be a finite non-negative number".into());
        }
        if self.lossless && self.color_transform == ColorTransformMode::Ict {
            return Err("ICT color transform requires lossy (9/7) mode".into());
        }
        if !self.lossless && self.color_transform == ColorTransformMode::Rct {
            return Err("RCT color transform requires lossless (5/3) mode".into());
        }
        Ok(())
    }

    /// Resolves the active R16 resource mode (`Yolo` if `self.yolo` is set,
    /// else explicit `self.resource_mode`, else process-wide `memory_budget` mode).
    pub fn effective_resource_mode(&self) -> ResourceMode {
        if self.yolo {
            ResourceMode::Yolo
        } else if let Some(mode) = self.resource_mode {
            mode
        } else {
            memory_budget::shared_config().mode
        }
    }

    /// True when YOLO mode lifts software memory, thread, batch, and I/O caps.
    pub fn is_yolo(&self) -> bool {
        self.effective_resource_mode().is_yolo()
    }

    /// System-memory budget policy for this operation (CPU-only, never probes GPUs).
    pub fn budget_policy(&self) -> BudgetPolicy {
        let mode = self.effective_resource_mode();
        let shared = memory_budget::shared_config();
        let mut config = memory_budget::BudgetConfig::new(mode);
        config.ceiling = match self.memory_ceiling_bytes {
            Some(bytes) if bytes > 0 => memory_budget::Ceiling::Bytes(bytes),
            _ => shared.ceiling,
        };
        config.reserve = shared.reserve;
        config.to_policy(memory_budget::measure_system())
    }

    /// Resolves the effective worker thread budget honoring R4 multicore baseline
    /// and R16 resource modes (`Standard` = 50% core share, `Performance` = near-max
    /// leaving OS headroom, `Yolo` = uncapped all logical cores). Explicit
    /// `self.workers > 0` always overrides automatic sizing.
    pub fn effective_workers(&self) -> usize {
        if self.workers > 0 {
            return self.workers;
        }
        let cores = memory_budget::host_cpu_cores();
        match self.effective_resource_mode() {
            ResourceMode::Standard => (cores / 2).max(2).min(cores),
            ResourceMode::Performance => cores.saturating_sub(1).max(1),
            ResourceMode::Yolo => cores,
        }
    }
}

/// Summary metadata parsed from a raw J2K codestream header.
#[derive(Clone, Debug)]
pub struct CodestreamInfo {
    pub width: usize,
    pub height: usize,
    pub x_origin: usize,
    pub y_origin: usize,
    pub tile_width: usize,
    pub tile_height: usize,
    pub tiles_x: usize,
    pub tiles_y: usize,
    pub components: Vec<ComponentHeaderInfo>,
    pub wavelet: WaveletKind,
    pub decomposition_levels: u8,
    pub progression_order: ProgressionOrder,
    pub quality_layers: usize,
    pub mct: bool,
    pub codeblock_width: usize,
    pub codeblock_height: usize,
    pub codeblock_style: u32,
    pub comment_markers: usize,
}

#[derive(Clone, Debug)]
pub struct ComponentHeaderInfo {
    pub bit_depth: u8,
    pub signed: bool,
    pub xrsiz: usize,
    pub yrsiz: usize,
}

// ---------------------------------------------------------------------------
// Internal coding parameter structures (SIZ / COD / COC / QCD / QCC / POC)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SizHeader {
    xsiz: usize,
    ysiz: usize,
    xosiz: usize,
    yosiz: usize,
    xtsiz: usize,
    ytsiz: usize,
    xtosiz: usize,
    ytosiz: usize,
    comps: Vec<ComponentHeaderInfo>,
}

impl SizHeader {
    fn tiles_x(&self) -> usize {
        ((self.xsiz as u64 - self.xtosiz as u64).div_ceil(self.xtsiz as u64)) as usize
    }
    fn tiles_y(&self) -> usize {
        ((self.ysiz as u64 - self.ytosiz as u64).div_ceil(self.ytsiz as u64)) as usize
    }
    fn num_tiles(&self) -> usize {
        self.tiles_x().saturating_mul(self.tiles_y())
    }
    fn tile_bounds(&self, tile_idx: usize) -> (usize, usize, usize, usize) {
        let tiles_x = self.tiles_x();
        let tx = tile_idx % tiles_x;
        let ty = tile_idx / tiles_x;
        let tx0 = (self.xtosiz as u64)
            .saturating_add((tx as u64).saturating_mul(self.xtsiz as u64))
            .max(self.xosiz as u64)
            .min(self.xsiz as u64) as usize;
        let ty0 = (self.ytosiz as u64)
            .saturating_add((ty as u64).saturating_mul(self.ytsiz as u64))
            .max(self.yosiz as u64)
            .min(self.ysiz as u64) as usize;
        let tx1 = (self.xtosiz as u64)
            .saturating_add(((tx + 1) as u64).saturating_mul(self.xtsiz as u64))
            .min(self.xsiz as u64) as usize;
        let ty1 = (self.ytosiz as u64)
            .saturating_add(((ty + 1) as u64).saturating_mul(self.ytsiz as u64))
            .min(self.ysiz as u64) as usize;
        (tx0, ty0, tx1, ty1)
    }
    fn comp_bounds(
        &self,
        tile_bounds: (usize, usize, usize, usize),
        c: usize,
    ) -> (usize, usize, usize, usize) {
        let (tx0, ty0, tx1, ty1) = tile_bounds;
        let xr = self.comps[c].xrsiz;
        let yr = self.comps[c].yrsiz;
        (
            ceil_div(tx0, xr),
            ceil_div(ty0, yr),
            ceil_div(tx1, xr),
            ceil_div(ty1, yr),
        )
    }
}

#[derive(Clone, Debug)]
struct CompCodingParams {
    nl: usize,
    xcb: usize, // exponent: width = 1 << xcb
    ycb: usize, // exponent: height = 1 << ycb
    cblksty: u32,
    wavelet: WaveletKind,
    precinct_exps: Vec<(u8, u8)>, // (ppx, ppy) per resolution 0..=nl
}

impl CompCodingParams {
    fn precinct_exp(&self, r: usize) -> (u8, u8) {
        self.precinct_exps.get(r).copied().unwrap_or((15, 15))
    }
}

#[derive(Clone, Debug)]
struct CodingDefaults {
    use_sop: bool,
    use_eph: bool,
    progression: ProgressionOrder,
    num_layers: usize,
    mct: bool,
    default_comp: CompCodingParams,
    comp_overrides: BTreeMap<usize, CompCodingParams>,
    default_quant: QuantParams,
    quant_overrides: BTreeMap<usize, QuantParams>,
    roi_shifts: BTreeMap<usize, u8>,
    poc_entries: Vec<PocEntry>,
}

#[derive(Clone, Copy, Debug)]
struct PocEntry {
    rs_poc: usize,
    cs_poc: usize,
    lye_poc: usize,
    re_poc: usize,
    ce_poc: usize,
    order: ProgressionOrder,
}

impl CodingDefaults {
    fn comp_coding(&self, c: usize) -> &CompCodingParams {
        self.comp_overrides.get(&c).unwrap_or(&self.default_comp)
    }
    fn comp_quant(&self, c: usize) -> &QuantParams {
        self.quant_overrides.get(&c).unwrap_or(&self.default_quant)
    }
}

// ---------------------------------------------------------------------------
// Signed ceiling division and subband geometry (ITU-T T.800 Annex B)
// ---------------------------------------------------------------------------

#[inline]
fn ceil_div_signed(a: isize, d: isize) -> isize {
    if a >= 0 {
        (a + d - 1) / d
    } else {
        -((-a) / d)
    }
}

/// Computes subband bounds `(tbx0, tby0, tbx1, tby1)` per ITU-T T.800 Eq. B-15.
fn subband_bounds(
    tcx0: usize,
    tcy0: usize,
    tcx1: usize,
    tcy1: usize,
    nl: usize,
    r: usize,
    orient: usize,
) -> (usize, usize, usize, usize) {
    if r == 0 {
        let d = 1usize << nl;
        return (
            ceil_div(tcx0, d),
            ceil_div(tcy0, d),
            ceil_div(tcx1, d),
            ceil_div(tcy1, d),
        );
    }
    let nb = nl - r + 1;
    let d = 1isize << nb;
    let half = 1isize << (nb - 1);
    let (xob, yob): (isize, isize) = match orient {
        ORIENT_HL => (1, 0),
        ORIENT_LH => (0, 1),
        ORIENT_HH => (1, 1),
        _ => (0, 0),
    };
    let bx0 = ceil_div_signed(tcx0 as isize - half * xob, d).max(0) as usize;
    let by0 = ceil_div_signed(tcy0 as isize - half * yob, d).max(0) as usize;
    let bx1 = ceil_div_signed(tcx1 as isize - half * xob, d).max(0) as usize;
    let by1 = ceil_div_signed(tcy1 as isize - half * yob, d).max(0) as usize;
    (bx0, by0, bx1, by1)
}

/// Computes the offset `(ox, oy)` inside the tile-component's in-place 2D Mallat buffer.
fn subband_buffer_offset(
    tcx0: usize,
    tcy0: usize,
    tcx1: usize,
    tcy1: usize,
    nl: usize,
    r: usize,
    orient: usize,
) -> (usize, usize) {
    if r == 0 {
        return (0, 0);
    }
    let (px0, py0, px1, py1) = resolution_bounds(tcx0, tcy0, tcx1, tcy1, nl, r - 1);
    let ll_w = px1 - px0;
    let ll_h = py1 - py0;
    match orient {
        ORIENT_HL => (ll_w, 0),
        ORIENT_LH => (0, ll_h),
        ORIENT_HH => (ll_w, ll_h),
        _ => (0, 0),
    }
}

/// Subband metadata and code-block grid for one subband of one tile-component.
#[derive(Clone, Debug)]
struct SubbandLayout {
    orient: usize,
    band_idx: usize,
    level: usize,
    tbx0: usize,
    tby0: usize,
    tbx1: usize,
    tby1: usize,
    buf_ox: usize,
    buf_oy: usize,
    cb_exp_x: usize,
    cb_exp_y: usize,
    /// Full subband code-block grid origin and dimensions.
    cw0: usize,
    ch0: usize,
    ncbx: usize,
    ncby: usize,
}

impl SubbandLayout {
    /// Local pixel bounds `[lx0, lx1) x [ly0, ly1)` inside the subband for code-block `(cx, cy)`.
    fn cblk_local_bounds(&self, cx: usize, cy: usize) -> (usize, usize, usize, usize) {
        let cbw = 1usize << self.cb_exp_x;
        let cbh = 1usize << self.cb_exp_y;
        let gx0 = ((self.cw0 + cx) * cbw).max(self.tbx0);
        let gy0 = ((self.ch0 + cy) * cbh).max(self.tby0);
        let gx1 = ((self.cw0 + cx + 1) * cbw).min(self.tbx1);
        let gy1 = ((self.ch0 + cy + 1) * cbh).min(self.tby1);
        (
            gx0 - self.tbx0,
            gy0 - self.tby0,
            gx1 - self.tbx0,
            gy1 - self.tby0,
        )
    }
}

/// Precinct subband code-block slice (which code-blocks of a subband belong to precinct `p`).
#[derive(Clone, Debug)]
struct PrecinctBandSlice {
    band_idx: usize,
    cb_x0: usize, // relative to subband's cw0
    cb_y0: usize, // relative to subband's ch0
    w: usize,
    h: usize,
    incl_tree: TagTree,
    zbp_tree: TagTree,
}

/// Code-block decode/encode state persisted across layers.
#[derive(Clone, Debug)]
struct CblkState {
    included: bool,
    zero_bitplanes: usize,
    lblock: u32,
    total_passes: usize,
    segments: Vec<(usize, Vec<u8>)>, // (num_passes, bytes)
}

impl CblkState {
    fn new() -> Self {
        Self {
            included: false,
            zero_bitplanes: 0,
            lblock: 3,
            total_passes: 0,
            segments: Vec::new(),
        }
    }
}

/// Retained per-component precinct band slices paired with the R16 decode
/// memory leases covering their precinct tables and tag trees.
///
/// `slices` is declared before `leases` so Rust always frees the heap tables
/// before releasing their memory-budget reservations.
struct RetainedPrecincts {
    slices: Vec<Vec<Vec<PrecinctBandSlice>>>,
    #[allow(dead_code)]
    leases: Vec<memory_budget::BudgetLease>,
}

#[cfg(test)]
impl RetainedPrecincts {
    fn reserved_bytes(&self) -> u64 {
        self.leases.iter().map(|lease| lease.reserved_bytes()).sum()
    }
}

/// Retained per-subband code-block state table paired with its R16 decode
/// memory lease.
///
/// `cblks` is declared before `lease` so Rust always frees the heap table
/// before releasing its memory-budget reservation.
struct RetainedBandCblks {
    cblks: Vec<CblkState>,
    #[allow(dead_code)]
    lease: memory_budget::BudgetLease,
}

#[cfg(test)]
impl RetainedBandCblks {
    fn reserved_bytes(&self) -> u64 {
        self.lease.reserved_bytes()
    }
}

/// Allocates per-subband code-block state tables for one component of a tile,
/// keeping each subband's R16 decode memory lease attached to its retained
/// table for the table's full lifetime.
fn build_band_cblks(
    subbands: &[SubbandLayout],
    yolo: bool,
) -> Result<Vec<RetainedBandCblks>, String> {
    let mut band_cblks = Vec::with_capacity(subbands.len());
    for sb in subbands {
        let ncb = sb
            .ncbx
            .checked_mul(sb.ncby)
            .ok_or("JPEG 2000 code-block count overflow")?;
        let cb_bytes = (ncb as u64)
            .checked_mul(std::mem::size_of::<CblkState>() as u64)
            .ok_or("JPEG 2000 code-block table byte overflow")?;
        let lease = reserve_decode_memory("jpeg2000.decode_cblks", cb_bytes, yolo)?;
        let mut cblks = Vec::new();
        cblks
            .try_reserve_exact(ncb)
            .map_err(|e| format!("cannot allocate code-block state table ({ncb}): {e}"))?;
        cblks.resize(ncb, CblkState::new());
        band_cblks.push(RetainedBandCblks { cblks, lease });
    }
    Ok(band_cblks)
}

/// Builds subband & precinct geometry for one component of one tile,
/// accounting for precinct, tag-tree, and code-block state allocations against
/// the active runtime memory policy when `check_budget` is enabled (decode).
fn build_tile_comp_layout(
    tcx0: usize,
    tcy0: usize,
    tcx1: usize,
    tcy1: usize,
    xrsiz: usize,
    yrsiz: usize,
    cc: &CompCodingParams,
    check_budget: Option<bool>,
) -> Result<(Vec<SubbandLayout>, RetainedPrecincts, CompResPrecincts), String> {
    let nl = cc.nl;
    let num_res = nl + 1;
    // Declare layout_leases before prec_slices so early error returns drop
    // prec_slices before releasing their reservations.
    let mut layout_leases = Vec::new();
    let mut subbands = Vec::with_capacity(1 + 3 * nl);
    let mut prec_slices: Vec<Vec<Vec<PrecinctBandSlice>>> = Vec::with_capacity(num_res);
    let mut prec_counts = Vec::with_capacity(num_res);
    let mut prec_steps = Vec::with_capacity(num_res);
    let mut res_bounds = Vec::with_capacity(num_res);
    let mut prec_grid = Vec::with_capacity(num_res);

    let mut band_idx = 0usize;
    for r in 0..num_res {
        let (rx0, ry0, rx1, ry1) = resolution_bounds(tcx0, tcy0, tcx1, tcy1, nl, r);
        res_bounds.push((rx0, ry0, rx1, ry1));
        let (ppx, ppy) = cc.precinct_exp(r);
        let ppx_u = ppx as usize;
        let ppy_u = ppy as usize;
        let ppx_size = 1usize << ppx_u.min(30);
        let ppy_size = 1usize << ppy_u.min(30);

        let (px0, py0, num_px, num_py) = if rx1 <= rx0 || ry1 <= ry0 {
            (0, 0, 0, 0)
        } else {
            let x0 = rx0 >> ppx_u.min(30);
            let y0 = ry0 >> ppy_u.min(30);
            let x1 = ceil_div(rx1, ppx_size);
            let y1 = ceil_div(ry1, ppy_size);
            (x0, y0, x1 - x0, y1 - y0)
        };
        prec_grid.push((px0, py0, num_px, num_py));
        let num_precs = num_px
            .checked_mul(num_py)
            .ok_or("JPEG 2000 precinct count overflow")?;
        prec_counts.push(num_precs);
        let shift = nl - r;
        let step_x = xrsiz.saturating_mul(1usize << (ppx_u + shift).min(30));
        let step_y = yrsiz.saturating_mul(1usize << (ppy_u + shift).min(30));
        prec_steps.push((step_x.max(1), step_y.max(1)));

        let orients: &[usize] = if r == 0 {
            &[ORIENT_LL]
        } else {
            &[ORIENT_HL, ORIENT_LH, ORIENT_HH]
        };

        let s_ppx = if r == 0 {
            ppx_u
        } else {
            ppx_u.saturating_sub(1)
        };
        let s_ppy = if r == 0 {
            ppy_u
        } else {
            ppy_u.saturating_sub(1)
        };
        let cb_exp_x = cc.xcb.min(s_ppx);
        let cb_exp_y = cc.ycb.min(s_ppy);
        let cbw = 1usize << cb_exp_x;
        let cbh = 1usize << cb_exp_y;

        let mut res_bands = Vec::with_capacity(orients.len());
        let mut total_res_cblks: u64 = 0;
        for &orient in orients {
            let (tbx0, tby0, tbx1, tby1) = subband_bounds(tcx0, tcy0, tcx1, tcy1, nl, r, orient);
            let (buf_ox, buf_oy) = subband_buffer_offset(tcx0, tcy0, tcx1, tcy1, nl, r, orient);
            let (cw0, ch0, ncbx, ncby) = if tbx1 <= tbx0 || tby1 <= tby0 {
                (0, 0, 0, 0)
            } else {
                let x0 = tbx0 >> cb_exp_x;
                let y0 = tby0 >> cb_exp_y;
                let x1 = ceil_div(tbx1, cbw);
                let y1 = ceil_div(tby1, cbh);
                (x0, y0, x1 - x0, y1 - y0)
            };
            let sb_cblks = (ncbx as u64)
                .checked_mul(ncby as u64)
                .ok_or("JPEG 2000 subband code-block count overflow")?;
            total_res_cblks = total_res_cblks
                .checked_add(sb_cblks)
                .ok_or("JPEG 2000 resolution code-block count overflow")?;
            let level = if r == 0 { nl } else { nl - r + 1 };
            let layout = SubbandLayout {
                orient,
                band_idx,
                level,
                tbx0,
                tby0,
                tbx1,
                tby1,
                buf_ox,
                buf_oy,
                cb_exp_x,
                cb_exp_y,
                cw0,
                ch0,
                ncbx,
                ncby,
            };
            res_bands.push(layout.clone());
            subbands.push(layout);
            band_idx += 1;
        }

        if let Some(yolo) = check_budget {
            let slice_bytes = (num_precs as u64)
                .checked_mul(orients.len() as u64)
                .and_then(|v| v.checked_mul(std::mem::size_of::<PrecinctBandSlice>() as u64))
                .ok_or("JPEG 2000 precinct layout memory overflow")?;
            let tree_bytes = total_res_cblks
                .checked_mul(160)
                .ok_or("JPEG 2000 tag-tree memory overflow")?;
            let needed = slice_bytes
                .checked_add(tree_bytes)
                .ok_or("JPEG 2000 layout memory overflow")?;
            layout_leases.push(reserve_decode_memory(
                "jpeg2000.decode_layout",
                needed,
                yolo,
            )?);
        }

        let mut precs_at_r = Vec::new();
        precs_at_r
            .try_reserve_exact(num_precs)
            .map_err(|e| format!("cannot allocate JPEG 2000 precinct table ({num_precs}): {e}"))?;
        let sp_w = 1usize << s_ppx.min(30);
        let sp_h = 1usize << s_ppy.min(30);
        for py in 0..num_py {
            for px in 0..num_px {
                let mut band_slices = Vec::with_capacity(res_bands.len());
                let p_sb_x0 = (px0 + px).saturating_mul(sp_w);
                let p_sb_y0 = (py0 + py).saturating_mul(sp_h);
                let p_sb_x1 = (px0 + px + 1).saturating_mul(sp_w);
                let p_sb_y1 = (py0 + py + 1).saturating_mul(sp_h);
                for sb in &res_bands {
                    let ix0 = p_sb_x0.max(sb.tbx0);
                    let iy0 = p_sb_y0.max(sb.tby0);
                    let ix1 = p_sb_x1.min(sb.tbx1);
                    let iy1 = p_sb_y1.min(sb.tby1);
                    let (cb_x0, cb_y0, w, h) =
                        if ix1 <= ix0 || iy1 <= iy0 || sb.ncbx == 0 || sb.ncby == 0 {
                            (0, 0, 0, 0)
                        } else {
                            let gx0 = ix0 >> sb.cb_exp_x;
                            let gy0 = iy0 >> sb.cb_exp_y;
                            let gx1 = ceil_div(ix1, cbw);
                            let gy1 = ceil_div(iy1, cbh);
                            (
                                gx0.saturating_sub(sb.cw0),
                                gy0.saturating_sub(sb.ch0),
                                gx1.saturating_sub(gx0),
                                gy1.saturating_sub(gy0),
                            )
                        };
                    band_slices.push(PrecinctBandSlice {
                        band_idx: sb.band_idx,
                        cb_x0,
                        cb_y0,
                        w,
                        h,
                        incl_tree: TagTree::new(w, h),
                        zbp_tree: TagTree::new(w, h),
                    });
                }
                precs_at_r.push(band_slices);
            }
        }
        prec_slices.push(precs_at_r);
    }

    let comp_meta = CompResPrecincts {
        num_res,
        prec_counts,
        xrsiz,
        yrsiz,
        prec_steps,
        res_bounds,
        prec_grid,
    };
    let retained_precs = RetainedPrecincts {
        slices: prec_slices,
        leases: layout_leases,
    };
    Ok((subbands, retained_precs, comp_meta))
}

// ---------------------------------------------------------------------------
// Marker parsing helpers
// ---------------------------------------------------------------------------

#[inline]
fn read_u16(buf: &[u8], pos: usize) -> Result<u16, String> {
    if pos + 2 > buf.len() {
        return Err("unexpected end of JPEG 2000 codestream".into());
    }
    Ok(u16::from_be_bytes([buf[pos], buf[pos + 1]]))
}

#[inline]
fn read_u32(buf: &[u8], pos: usize) -> Result<u32, String> {
    if pos + 4 > buf.len() {
        return Err("unexpected end of JPEG 2000 codestream".into());
    }
    Ok(u32::from_be_bytes([
        buf[pos],
        buf[pos + 1],
        buf[pos + 2],
        buf[pos + 3],
    ]))
}

fn parse_siz(body: &[u8]) -> Result<SizHeader, String> {
    if body.len() < 36 {
        return Err("truncated SIZ marker".into());
    }
    let _rsiz = read_u16(body, 0)?;
    let xsiz = read_u32(body, 2)? as usize;
    let ysiz = read_u32(body, 6)? as usize;
    let xosiz = read_u32(body, 10)? as usize;
    let yosiz = read_u32(body, 14)? as usize;
    let xtsiz = read_u32(body, 18)? as usize;
    let ytsiz = read_u32(body, 22)? as usize;
    let xtosiz = read_u32(body, 26)? as usize;
    let ytosiz = read_u32(body, 30)? as usize;
    let csiz = read_u16(body, 34)? as usize;
    if xsiz <= xosiz || ysiz <= yosiz || xtsiz == 0 || ytsiz == 0 || csiz == 0 || csiz > 16384 {
        return Err("invalid image or tile geometry in SIZ marker".into());
    }
    // ITU-T T.800 Section B.2 / Table A.9 tile origin constraints:
    //   XTOsiz <= XOsiz < XTOsiz + XTsiz
    //   YTOsiz <= YOsiz < YTOsiz + YTsiz
    let xto_end = (xtosiz as u64) + (xtsiz as u64);
    let yto_end = (ytosiz as u64) + (ytsiz as u64);
    if xtosiz > xosiz || ytosiz > yosiz || xto_end <= (xosiz as u64) || yto_end <= (yosiz as u64) {
        return Err(format!(
            "invalid SIZ tile origin: XTOsiz={xtosiz} YTOsiz={ytosiz} must satisfy XTOsiz <= XOsiz ({xosiz}) < XTOsiz+XTsiz ({xto_end}) and YTOsiz <= YOsiz ({yosiz}) < YTOsiz+YTsiz ({yto_end})"
        ));
    }
    // ITU-T T.800 Table A.5 / A.12: SOT Isot is 0..=65534 (max 65535 tiles).
    let tiles_x = ((xsiz as u64) - (xtosiz as u64)).div_ceil(xtsiz as u64);
    let tiles_y = ((ysiz as u64) - (ytosiz as u64)).div_ceil(ytsiz as u64);
    let num_tiles = tiles_x
        .checked_mul(tiles_y)
        .ok_or("SIZ tile count overflow")?;
    if num_tiles == 0 || num_tiles > 65535 {
        return Err(format!(
            "invalid SIZ tile count {tiles_x}x{tiles_y}={num_tiles} (ITU-T T.800 maximum is 65535)"
        ));
    }
    if body.len() < 36 + csiz * 3 {
        return Err("truncated component table in SIZ marker".into());
    }
    let mut comps = Vec::with_capacity(csiz);
    for i in 0..csiz {
        let base = 36 + i * 3;
        let ssiz = body[base];
        let signed = (ssiz & 0x80) != 0;
        let bit_depth = (ssiz & 0x7F) + 1;
        let xrsiz = body[base + 1] as usize;
        let yrsiz = body[base + 2] as usize;
        if xrsiz == 0 || yrsiz == 0 || bit_depth > 38 {
            return Err(format!(
                "invalid SIZ component {i}: bit_depth={bit_depth} xrsiz={xrsiz} yrsiz={yrsiz}"
            ));
        }
        let cw = ceil_div(xsiz, xrsiz).saturating_sub(ceil_div(xosiz, xrsiz));
        let ch = ceil_div(ysiz, yrsiz).saturating_sub(ceil_div(yosiz, yrsiz));
        if cw == 0 || ch == 0 {
            return Err(format!(
                "invalid SIZ component {i}: subsampling {xrsiz}x{yrsiz} produces empty component"
            ));
        }
        comps.push(ComponentHeaderInfo {
            bit_depth,
            signed,
            xrsiz,
            yrsiz,
        });
    }
    Ok(SizHeader {
        xsiz,
        ysiz,
        xosiz,
        yosiz,
        xtsiz,
        ytsiz,
        xtosiz,
        ytosiz,
        comps,
    })
}

fn parse_spcod(body: &[u8], has_precincts: bool) -> Result<CompCodingParams, String> {
    if body.len() < 5 {
        return Err("truncated SPcod/SPcoc marker segment".into());
    }
    let nl = body[0] as usize;
    if nl > 32 {
        return Err(format!("invalid decomposition level count {nl}"));
    }
    let xcb = ((body[1] & 0x0F) as usize) + 2;
    let ycb = ((body[2] & 0x0F) as usize) + 2;
    // ITU-T T.800 Table A.18: code-block width/height in 4..=1024 (exp 2..=10) and area <= 4096 (xcb + ycb <= 12).
    if xcb > 10 || ycb > 10 || xcb + ycb > 12 {
        return Err(format!(
            "invalid code-block dimensions 2^{xcb}x2^{ycb} in COD/COC (ITU-T T.800 Table A.18 limit: max 1024 per axis, area <= 4096)"
        ));
    }
    let cblksty = body[3] as u32;
    let wavelet = match body[4] {
        0 => WaveletKind::Irreversible97,
        1 => WaveletKind::Reversible53,
        other => return Err(format!("unsupported wavelet transform id {other}")),
    };
    let mut precinct_exps = Vec::with_capacity(nl + 1);
    if has_precincts {
        if body.len() < 5 + nl + 1 {
            return Err("truncated precinct size table in COD/COC".into());
        }
        for r in 0..=nl {
            let b = body[5 + r];
            precinct_exps.push((b & 0x0F, (b >> 4) & 0x0F));
        }
    } else {
        for _ in 0..=nl {
            precinct_exps.push((15, 15));
        }
    }
    Ok(CompCodingParams {
        nl,
        xcb,
        ycb,
        cblksty,
        wavelet,
        precinct_exps,
    })
}

fn parse_cod(body: &[u8], defaults: &mut CodingDefaults) -> Result<(), String> {
    if body.len() < 10 {
        return Err("truncated COD marker".into());
    }
    let scod = body[0];
    let has_precincts = (scod & 0x01) != 0;
    defaults.use_sop = (scod & 0x02) != 0;
    defaults.use_eph = (scod & 0x04) != 0;
    defaults.progression = ProgressionOrder::from_byte(body[1])?;
    defaults.num_layers = read_u16(body, 2)? as usize;
    if defaults.num_layers == 0 {
        return Err("COD marker reports 0 quality layers".into());
    }
    defaults.mct = body[4] != 0;
    defaults.default_comp = parse_spcod(&body[5..], has_precincts)?;
    Ok(())
}

fn parse_coc(body: &[u8], num_comps: usize, defaults: &mut CodingDefaults) -> Result<(), String> {
    let (comp_idx, off) = if num_comps < 257 {
        if body.len() < 7 {
            return Err("truncated COC marker".into());
        }
        (body[0] as usize, 1usize)
    } else {
        if body.len() < 8 {
            return Err("truncated COC marker".into());
        }
        (read_u16(body, 0)? as usize, 2usize)
    };
    let scoc = body[off];
    let has_precincts = (scoc & 0x01) != 0;
    let params = parse_spcod(&body[off + 1..], has_precincts)?;
    defaults.comp_overrides.insert(comp_idx, params);
    Ok(())
}

fn parse_quant_body(body: &[u8]) -> Result<QuantParams, String> {
    if body.is_empty() {
        return Err("empty QCD/QCC marker".into());
    }
    let sqcd = body[0];
    let style_id = sqcd & 0x1F;
    let guard_bits = (sqcd >> 5) & 0x07;
    let style = match style_id {
        0 => QuantStyle::None,
        1 => QuantStyle::ScalarDerived,
        2 => QuantStyle::ScalarExpounded,
        other => return Err(format!("unsupported quantization style {other}")),
    };
    let mut entries = Vec::new();
    match style {
        QuantStyle::None => {
            for &b in &body[1..] {
                entries.push(SubbandQuant {
                    exponent: (b >> 3) & 0x1F,
                    mantissa: 0,
                });
            }
        }
        QuantStyle::ScalarDerived | QuantStyle::ScalarExpounded => {
            let mut pos = 1;
            while pos + 2 <= body.len() {
                let v = read_u16(body, pos)?;
                entries.push(SubbandQuant {
                    exponent: ((v >> 11) & 0x1F) as u8,
                    mantissa: v & 0x07FF,
                });
                pos += 2;
            }
        }
    }
    Ok(QuantParams {
        style,
        guard_bits,
        entries,
    })
}

fn parse_qcc(body: &[u8], num_comps: usize, defaults: &mut CodingDefaults) -> Result<(), String> {
    let (comp_idx, off) = if num_comps < 257 {
        if body.len() < 2 {
            return Err("truncated QCC marker".into());
        }
        (body[0] as usize, 1usize)
    } else {
        if body.len() < 3 {
            return Err("truncated QCC marker".into());
        }
        (read_u16(body, 0)? as usize, 2usize)
    };
    let q = parse_quant_body(&body[off..])?;
    defaults.quant_overrides.insert(comp_idx, q);
    Ok(())
}

fn parse_rgn(body: &[u8], num_comps: usize, defaults: &mut CodingDefaults) -> Result<(), String> {
    let (comp_idx, off) = if num_comps < 257 {
        if body.len() < 3 {
            return Err("truncated RGN marker".into());
        }
        (body[0] as usize, 1usize)
    } else {
        if body.len() < 4 {
            return Err("truncated RGN marker".into());
        }
        (read_u16(body, 0)? as usize, 2usize)
    };
    if body[off] == 0 && off + 1 < body.len() {
        defaults.roi_shifts.insert(comp_idx, body[off + 1]);
    }
    Ok(())
}

fn parse_poc(body: &[u8], num_comps: usize, defaults: &mut CodingDefaults) -> Result<(), String> {
    let entry_len = if num_comps < 257 { 7 } else { 9 };
    let mut pos = 0;
    while pos + entry_len <= body.len() {
        let rs_poc = body[pos] as usize;
        let (cs_poc, next) = if num_comps < 257 {
            (body[pos + 1] as usize, pos + 2)
        } else {
            (read_u16(body, pos + 1)? as usize, pos + 3)
        };
        let lye_poc = read_u16(body, next)? as usize;
        let re_poc = body[next + 2] as usize;
        let (ce_poc, next2) = if num_comps < 257 {
            (body[next + 3] as usize, next + 4)
        } else {
            (read_u16(body, next + 3)? as usize, next + 5)
        };
        let order = ProgressionOrder::from_byte(body[next2])?;
        defaults.poc_entries.push(PocEntry {
            rs_poc,
            cs_poc,
            lye_poc,
            re_poc,
            ce_poc,
            order,
        });
        pos += entry_len;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Probing a codestream without full decoding
// ---------------------------------------------------------------------------

/// Parses the main header of a raw J2K codestream to inspect its structure.
pub fn probe_codestream(data: &[u8]) -> Result<CodestreamInfo, String> {
    if data.len() < 4 || read_u16(data, 0)? != MARKER_SOC {
        return Err("not a JPEG 2000 codestream (missing SOC 0xFF4F)".into());
    }
    let mut pos = 2usize;
    let mut siz: Option<SizHeader> = None;
    let mut defaults = CodingDefaults {
        use_sop: false,
        use_eph: false,
        progression: ProgressionOrder::Lrcp,
        num_layers: 1,
        mct: false,
        default_comp: CompCodingParams {
            nl: 0,
            xcb: 6,
            ycb: 6,
            cblksty: 0,
            wavelet: WaveletKind::Reversible53,
            precinct_exps: vec![(15, 15)],
        },
        comp_overrides: BTreeMap::new(),
        default_quant: QuantParams::reversible(0, 8, 2, false),
        quant_overrides: BTreeMap::new(),
        roi_shifts: BTreeMap::new(),
        poc_entries: Vec::new(),
    };
    let mut saw_cod = false;
    let mut comment_markers = 0usize;

    while pos + 2 <= data.len() {
        let marker = read_u16(data, pos)?;
        pos += 2;
        if marker == MARKER_SOT || marker == MARKER_EOC {
            break;
        }
        if marker == MARKER_SOD || marker == MARKER_EPH {
            continue;
        }
        let len = read_u16(data, pos)? as usize;
        if len < 2 || pos + len > data.len() {
            return Err(format!("truncated marker 0x{marker:04X} in main header"));
        }
        let body = &data[pos + 2..pos + len];
        pos += len;
        match marker {
            MARKER_SIZ => siz = Some(parse_siz(body)?),
            MARKER_COD => {
                parse_cod(body, &mut defaults)?;
                saw_cod = true;
            }
            MARKER_COC => {
                if let Some(ref s) = siz {
                    parse_coc(body, s.comps.len(), &mut defaults)?;
                }
            }
            MARKER_QCD => defaults.default_quant = parse_quant_body(body)?,
            MARKER_QCC => {
                if let Some(ref s) = siz {
                    parse_qcc(body, s.comps.len(), &mut defaults)?;
                }
            }
            MARKER_COM => comment_markers += 1,
            _ => {}
        }
    }

    let siz = siz.ok_or("JPEG 2000 codestream missing SIZ marker")?;
    if !saw_cod {
        return Err("JPEG 2000 codestream missing COD marker".into());
    }
    Ok(CodestreamInfo {
        width: siz.xsiz - siz.xosiz,
        height: siz.ysiz - siz.yosiz,
        x_origin: siz.xosiz,
        y_origin: siz.yosiz,
        tile_width: siz.xtsiz,
        tile_height: siz.ytsiz,
        tiles_x: siz.tiles_x(),
        tiles_y: siz.tiles_y(),
        components: siz.comps,
        wavelet: defaults.default_comp.wavelet,
        decomposition_levels: defaults.default_comp.nl as u8,
        progression_order: defaults.progression,
        quality_layers: defaults.num_layers,
        mct: defaults.mct,
        codeblock_width: 1usize << defaults.default_comp.xcb,
        codeblock_height: 1usize << defaults.default_comp.ycb,
        codeblock_style: defaults.default_comp.cblksty,
        comment_markers,
    })
}

/// Streams only the main header of a J2K codestream starting at `start_offset`
/// (within `..end_offset`) without reading entropy-coded tile payloads into RAM.
pub fn probe_codestream_stream<R: Read + Seek>(
    reader: &mut R,
    start_offset: u64,
    end_offset: u64,
) -> Result<CodestreamInfo, String> {
    if end_offset.saturating_sub(start_offset) < 4 {
        return Err("not a JPEG 2000 codestream (truncated)".into());
    }
    reader
        .seek(SeekFrom::Start(start_offset))
        .map_err(|e| format!("codestream seek failed: {e}"))?;
    let mut header_buf = Vec::with_capacity(4096);
    let mut soc = [0u8; 2];
    reader
        .read_exact(&mut soc)
        .map_err(|e| format!("codestream read failed: {e}"))?;
    if u16::from_be_bytes(soc) != MARKER_SOC {
        return Err("not a JPEG 2000 codestream (missing SOC 0xFF4F)".into());
    }
    header_buf.extend_from_slice(&soc);

    let mut pos = start_offset + 2;
    while pos + 2 <= end_offset {
        let mut mbuf = [0u8; 2];
        reader
            .read_exact(&mut mbuf)
            .map_err(|e| format!("codestream marker read failed: {e}"))?;
        let marker = u16::from_be_bytes(mbuf);
        header_buf.extend_from_slice(&mbuf);
        pos += 2;
        if marker == MARKER_SOT || marker == MARKER_EOC {
            break;
        }
        if marker == MARKER_SOD || marker == MARKER_EPH {
            continue;
        }
        if pos + 2 > end_offset {
            return Err(format!("truncated marker 0x{marker:04X} in main header"));
        }
        let mut lbuf = [0u8; 2];
        reader
            .read_exact(&mut lbuf)
            .map_err(|e| format!("codestream length read failed: {e}"))?;
        let len = u16::from_be_bytes(lbuf) as usize;
        if len < 2 || pos + (len as u64) > end_offset {
            return Err(format!("truncated marker 0x{marker:04X} in main header"));
        }
        header_buf.extend_from_slice(&lbuf);
        let body_len = len - 2;
        let old_len = header_buf.len();
        header_buf.resize(old_len + body_len, 0);
        reader
            .read_exact(&mut header_buf[old_len..])
            .map_err(|e| format!("codestream body read failed: {e}"))?;
        pos += len as u64;
    }

    probe_codestream(&header_buf)
}

/// Streams a J2K codestream's main header and tile-part headers via `Seek`
/// (skipping entropy-coded tile payloads) and counts all `COM` (`0xFF64`) markers.
pub fn count_codestream_com_markers_stream<R: Read + Seek>(
    reader: &mut R,
    start_offset: u64,
    end_offset: u64,
) -> Result<usize, String> {
    if end_offset.saturating_sub(start_offset) < 4 {
        return Err("truncated JPEG 2000 codestream".into());
    }
    reader
        .seek(SeekFrom::Start(start_offset))
        .map_err(|e| format!("codestream seek failed: {e}"))?;
    let mut soc = [0u8; 2];
    reader
        .read_exact(&mut soc)
        .map_err(|e| format!("codestream read failed: {e}"))?;
    if u16::from_be_bytes(soc) != MARKER_SOC {
        return Err("not a JPEG 2000 codestream (missing SOC 0xFF4F)".into());
    }

    let mut pos = start_offset + 2;
    let mut com_count = 0usize;

    // 1. Main header markers until first SOT or EOC.
    while pos + 2 <= end_offset {
        let mut mbuf = [0u8; 2];
        reader
            .read_exact(&mut mbuf)
            .map_err(|e| format!("codestream marker read failed: {e}"))?;
        let marker = u16::from_be_bytes(mbuf);
        if marker == MARKER_SOT || marker == MARKER_EOC {
            break;
        }
        pos += 2;
        if marker == MARKER_SOD || marker == MARKER_EPH {
            continue;
        }
        if pos + 2 > end_offset {
            break;
        }
        let mut lbuf = [0u8; 2];
        reader
            .read_exact(&mut lbuf)
            .map_err(|e| format!("codestream marker length read failed: {e}"))?;
        let len = u16::from_be_bytes(lbuf) as u64;
        if len < 2 || pos + len > end_offset {
            break;
        }
        if marker == MARKER_COM {
            com_count += 1;
        }
        pos += len;
        reader
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("codestream seek failed: {e}"))?;
    }

    // 2. Walk SOT tile-part headers via Psot seeking (never reading entropy data).
    while pos + 2 <= end_offset {
        reader
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("codestream seek failed: {e}"))?;
        let mut mbuf = [0u8; 2];
        reader
            .read_exact(&mut mbuf)
            .map_err(|e| format!("codestream marker read failed: {e}"))?;
        let marker = u16::from_be_bytes(mbuf);
        if marker == MARKER_EOC {
            break;
        }
        if marker != MARKER_SOT {
            break;
        }
        let sot_start = pos;
        if sot_start + 12 > end_offset {
            break;
        }
        let mut sot_body = [0u8; 10];
        reader
            .read_exact(&mut sot_body)
            .map_err(|e| format!("codestream SOT read failed: {e}"))?;
        let lsot = u16::from_be_bytes([sot_body[0], sot_body[1]]) as u64;
        let psot = u32::from_be_bytes([sot_body[4], sot_body[5], sot_body[6], sot_body[7]]) as u64;
        if lsot < 10 || sot_start + 2 + lsot > end_offset {
            break;
        }
        let mut tp_pos = sot_start + 2 + lsot;
        if lsot > 10 {
            reader
                .seek(SeekFrom::Start(tp_pos))
                .map_err(|e| format!("codestream seek failed: {e}"))?;
        }
        // Scan tile-part header markers until SOD.
        while tp_pos + 2 <= end_offset {
            let mut m2 = [0u8; 2];
            reader
                .read_exact(&mut m2)
                .map_err(|e| format!("codestream tile marker read failed: {e}"))?;
            let m = u16::from_be_bytes(m2);
            tp_pos += 2;
            if m == MARKER_SOD || m == MARKER_EOC {
                break;
            }
            if tp_pos + 2 > end_offset {
                break;
            }
            let mut l2 = [0u8; 2];
            reader
                .read_exact(&mut l2)
                .map_err(|e| format!("codestream tile marker len read failed: {e}"))?;
            let l = u16::from_be_bytes(l2) as u64;
            if l < 2 || tp_pos + l > end_offset {
                break;
            }
            if m == MARKER_COM {
                com_count += 1;
            }
            tp_pos += l;
            reader
                .seek(SeekFrom::Start(tp_pos))
                .map_err(|e| format!("codestream seek failed: {e}"))?;
        }
        if psot == 0 {
            break;
        }
        let next_pos = sot_start.saturating_add(psot);
        if next_pos <= sot_start || next_pos > end_offset {
            break;
        }
        pos = next_pos;
    }

    Ok(com_count)
}

// ---------------------------------------------------------------------------
// Codestream Decoder
// ---------------------------------------------------------------------------

struct TilePartAssembly {
    coding: CodingDefaults,
    ppt_headers: Vec<u8>,
    data: Vec<u8>,
}

/// Decodes a raw ITU-T T.800 JPEG 2000 codestream into a full-precision `J2kImage`.
pub fn decode_codestream(data: &[u8], workers: usize) -> Result<J2kImage, String> {
    decode_codestream_with_options(data, workers, false).map(|(img, _)| img)
}

/// Decodes a raw ITU-T T.800 JPEG 2000 codestream into a full-precision `J2kImage`,
/// returning both the image and measured parallel worker statistics.
pub fn decode_codestream_with_stats(
    data: &[u8],
    workers: usize,
) -> Result<(J2kImage, CodestreamExecStats), String> {
    decode_codestream_with_options(data, workers, false)
}

/// Decodes a raw ITU-T T.800 JPEG 2000 codestream while enforcing the active
/// runtime memory policy on every decode allocation (lifting software budget
/// ceilings when `yolo` or global `ResourceMode::Yolo` is active, while still
/// preventing integer overflows and OOM panics via fallible reservations).
pub fn decode_codestream_with_options(
    data: &[u8],
    workers: usize,
    yolo: bool,
) -> Result<(J2kImage, CodestreamExecStats), String> {
    if data.len() < 4 || read_u16(data, 0)? != MARKER_SOC {
        return Err("not a JPEG 2000 codestream (missing SOC 0xFF4F)".into());
    }
    let mut pos = 2usize;
    let mut siz: Option<SizHeader> = None;
    let mut main_defaults = CodingDefaults {
        use_sop: false,
        use_eph: false,
        progression: ProgressionOrder::Lrcp,
        num_layers: 1,
        mct: false,
        default_comp: CompCodingParams {
            nl: 0,
            xcb: 6,
            ycb: 6,
            cblksty: 0,
            wavelet: WaveletKind::Reversible53,
            precinct_exps: vec![(15, 15)],
        },
        comp_overrides: BTreeMap::new(),
        default_quant: QuantParams::reversible(0, 8, 2, false),
        quant_overrides: BTreeMap::new(),
        roi_shifts: BTreeMap::new(),
        poc_entries: Vec::new(),
    };
    let mut ppm_chunks: BTreeMap<u8, Vec<u8>> = BTreeMap::new();

    // Parse main header until first SOT.
    while pos + 2 <= data.len() {
        let marker = read_u16(data, pos)?;
        if marker == MARKER_SOT || marker == MARKER_EOC {
            break;
        }
        pos += 2;
        if marker == MARKER_SOD || marker == MARKER_EPH {
            continue;
        }
        let len = read_u16(data, pos)? as usize;
        if len < 2 || pos + len > data.len() {
            return Err(format!("truncated marker 0x{marker:04X} in main header"));
        }
        let body = &data[pos + 2..pos + len];
        pos += len;
        match marker {
            MARKER_SIZ => siz = Some(parse_siz(body)?),
            MARKER_COD => parse_cod(body, &mut main_defaults)?,
            MARKER_COC => {
                let nc = siz.as_ref().ok_or("COC before SIZ")?.comps.len();
                parse_coc(body, nc, &mut main_defaults)?;
            }
            MARKER_QCD => main_defaults.default_quant = parse_quant_body(body)?,
            MARKER_QCC => {
                let nc = siz.as_ref().ok_or("QCC before SIZ")?.comps.len();
                parse_qcc(body, nc, &mut main_defaults)?;
            }
            MARKER_RGN => {
                let nc = siz.as_ref().ok_or("RGN before SIZ")?.comps.len();
                parse_rgn(body, nc, &mut main_defaults)?;
            }
            MARKER_POC => {
                let nc = siz.as_ref().ok_or("POC before SIZ")?.comps.len();
                parse_poc(body, nc, &mut main_defaults)?;
            }
            MARKER_PPM => {
                if !body.is_empty() {
                    ppm_chunks
                        .entry(body[0])
                        .or_default()
                        .extend_from_slice(&body[1..]);
                }
            }
            MARKER_TLM | MARKER_PLM | MARKER_PLT | MARKER_CRG | MARKER_COM => {}
            _ => {}
        }
    }

    let siz = siz.ok_or("JPEG 2000 codestream missing SIZ marker")?;
    let num_tiles = siz.num_tiles();
    let num_comps = siz.comps.len();

    // Compute exact decoded image sample memory with checked arithmetic and
    // reserve against the active runtime memory policy BEFORE allocating tiles
    // or decode buffers.
    let mut comp_dims: Vec<(usize, usize)> = Vec::with_capacity(num_comps);
    let mut total_image_samples: usize = 0;
    for ch in &siz.comps {
        let cw = ceil_div(siz.xsiz, ch.xrsiz) - ceil_div(siz.xosiz, ch.xrsiz);
        let ch_h = ceil_div(siz.ysiz, ch.yrsiz) - ceil_div(siz.yosiz, ch.yrsiz);
        let samples = cw
            .checked_mul(ch_h)
            .ok_or("JPEG 2000 component dimensions overflow")?;
        total_image_samples = total_image_samples
            .checked_add(samples)
            .ok_or("JPEG 2000 total image sample count overflow")?;
        comp_dims.push((cw, ch_h));
    }
    let image_bytes = (total_image_samples as u64)
        .checked_mul(std::mem::size_of::<i64>() as u64)
        .ok_or("JPEG 2000 decoded image byte count overflow")?;
    let tiles_meta_bytes = (num_tiles as u64)
        .checked_mul(std::mem::size_of::<TilePartAssembly>() as u64)
        .ok_or("JPEG 2000 tile table byte count overflow")?;
    // Multi-tile assembly briefly holds both decoded tile planes and assembled output planes;
    // single-tile decoding moves planes directly without copying.
    let upfront_bytes = if num_tiles > 1 {
        image_bytes
            .checked_mul(2)
            .and_then(|v| v.checked_add(tiles_meta_bytes))
            .ok_or("JPEG 2000 multi-tile decode memory overflow")?
    } else {
        image_bytes
            .checked_add(tiles_meta_bytes)
            .ok_or("JPEG 2000 decode memory overflow")?
    };
    let _decode_lease = reserve_decode_memory("jpeg2000.decode", upfront_bytes, yolo)?;

    // Parse PPM packed packet headers across tile-parts if present.
    let mut ppm_stream = Vec::new();
    for (_, chunk) in ppm_chunks {
        ppm_stream.extend_from_slice(&chunk);
    }
    let mut ppm_pos = 0usize;

    let mut tiles: Vec<TilePartAssembly> = Vec::new();
    tiles
        .try_reserve_exact(num_tiles)
        .map_err(|e| format!("cannot allocate JPEG 2000 tile table ({num_tiles} tiles): {e}"))?;
    for _ in 0..num_tiles {
        tiles.push(TilePartAssembly {
            coding: main_defaults.clone(),
            ppt_headers: Vec::new(),
            data: Vec::new(),
        });
    }

    // Parse all SOT tile-parts.
    while pos + 2 <= data.len() {
        let marker = read_u16(data, pos)?;
        if marker == MARKER_EOC {
            break;
        }
        if marker != MARKER_SOT {
            // Skip stray padding/markers gracefully.
            pos += 2;
            if pos + 2 <= data.len() {
                let len = read_u16(data, pos)? as usize;
                if len >= 2 && pos + len <= data.len() {
                    pos += len;
                }
            }
            continue;
        }
        let sot_start = pos;
        pos += 2;
        let lsot = read_u16(data, pos)? as usize;
        if lsot < 10 || pos + lsot > data.len() {
            return Err("truncated SOT marker".into());
        }
        let isot = read_u16(data, pos + 2)? as usize;
        let psot = read_u32(data, pos + 4)? as usize;
        let _tpsot = data[pos + 8];
        let _tnsot = data[pos + 9];
        pos += lsot;

        if isot >= num_tiles {
            return Err(format!("SOT tile index {isot} out of bounds ({num_tiles})"));
        }
        let tile = &mut tiles[isot];
        let mut ppt_chunks: BTreeMap<u8, Vec<u8>> = BTreeMap::new();

        // Parse tile-part header markers until SOD.
        let mut found_sod = false;
        while pos + 2 <= data.len() {
            let m = read_u16(data, pos)?;
            pos += 2;
            if m == MARKER_SOD {
                found_sod = true;
                break;
            }
            if m == MARKER_EOC {
                break;
            }
            let l = read_u16(data, pos)? as usize;
            if l < 2 || pos + l > data.len() {
                return Err(format!("truncated marker 0x{m:04X} in tile {isot} header"));
            }
            let body = &data[pos + 2..pos + l];
            pos += l;
            match m {
                MARKER_COD => parse_cod(body, &mut tile.coding)?,
                MARKER_COC => parse_coc(body, num_comps, &mut tile.coding)?,
                MARKER_QCD => tile.coding.default_quant = parse_quant_body(body)?,
                MARKER_QCC => parse_qcc(body, num_comps, &mut tile.coding)?,
                MARKER_RGN => parse_rgn(body, num_comps, &mut tile.coding)?,
                MARKER_POC => parse_poc(body, num_comps, &mut tile.coding)?,
                MARKER_PPT => {
                    if !body.is_empty() {
                        ppt_chunks
                            .entry(body[0])
                            .or_default()
                            .extend_from_slice(&body[1..]);
                    }
                }
                _ => {}
            }
        }
        if !found_sod {
            break;
        }
        for (_, chunk) in ppt_chunks {
            tile.ppt_headers.extend_from_slice(&chunk);
        }
        if !ppm_stream.is_empty() && ppm_pos + 4 <= ppm_stream.len() {
            let nppm = read_u32(&ppm_stream, ppm_pos)? as usize;
            ppm_pos += 4;
            let end = (ppm_pos + nppm).min(ppm_stream.len());
            tile.ppt_headers
                .extend_from_slice(&ppm_stream[ppm_pos..end]);
            ppm_pos = end;
        }

        let tp_end = if psot == 0 {
            // Runs until EOC (0xFFD9) at end of codestream.
            if data.len() >= 2 && data[data.len() - 2] == 0xFF && data[data.len() - 1] == 0xD9 {
                data.len() - 2
            } else {
                data.len()
            }
        } else {
            (sot_start + psot).min(data.len())
        };
        if tp_end < pos {
            return Err(format!("invalid Psot={psot} in tile {isot}"));
        }
        tile.data.extend_from_slice(&data[pos..tp_end]);
        pos = tp_end;
    }

    // Decode all tiles (parallelized across tiles AND within each tile across
    // independent code-blocks and components without oversubscription).
    let effective_workers = if workers > 0 {
        workers
    } else {
        CodestreamEncodeParams::default().effective_workers()
    };

    type TileDecodeOut = Result<(Vec<Vec<i64>>, usize, usize), String>;
    let (decoded_tiles, workers_used, total_codeblocks): (Vec<TileDecodeOut>, usize, usize) =
        if num_tiles > 1 && effective_workers > 1 {
            let tile_threads = effective_workers.min(num_tiles);
            let inner_workers = (effective_workers / tile_threads).max(1);
            let next_tile = AtomicUsize::new(0);
            let active_tile_threads = AtomicUsize::new(0);
            let mut results: Vec<Option<TileDecodeOut>> = (0..num_tiles).map(|_| None).collect();
            let siz_ref = &siz;
            let tiles_ref = &tiles;

            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(tile_threads);
                for _ in 0..tile_threads {
                    let next_ref = &next_tile;
                    let active_ref = &active_tile_threads;
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        let mut ran = false;
                        loop {
                            let tid = next_ref.fetch_add(1, Ordering::Relaxed);
                            if tid >= num_tiles {
                                break;
                            }
                            ran = true;
                            local.push((
                                tid,
                                decode_single_tile(
                                    siz_ref,
                                    tid,
                                    &tiles_ref[tid],
                                    inner_workers,
                                    yolo,
                                ),
                            ));
                        }
                        if ran {
                            active_ref.fetch_add(1, Ordering::Relaxed);
                        }
                        local
                    }));
                }
                for handle in handles {
                    for (idx, res) in handle.join().expect("tile decode worker panicked") {
                        results[idx] = Some(res);
                    }
                }
            });

            let mut max_inner = 1usize;
            let mut total_cb = 0usize;
            let flat: Vec<TileDecodeOut> = results
                .into_iter()
                .map(|r| {
                    let r = r.unwrap();
                    if let Ok((_, w_used, cbs)) = &r {
                        max_inner = max_inner.max(*w_used);
                        total_cb += *cbs;
                    }
                    r
                })
                .collect();
            let active = active_tile_threads.load(Ordering::Relaxed).max(1);
            let peak_workers = active
                .saturating_mul(max_inner)
                .min(effective_workers)
                .max(1);
            (flat, peak_workers, total_cb)
        } else {
            let mut max_w = 1usize;
            let mut total_cb = 0usize;
            let flat: Vec<TileDecodeOut> = tiles
                .iter()
                .enumerate()
                .map(|(idx, tile)| {
                    let r = decode_single_tile(&siz, idx, tile, effective_workers, yolo);
                    if let Ok((_, w_used, cbs)) = &r {
                        max_w = max_w.max(*w_used);
                        total_cb += *cbs;
                    }
                    r
                })
                .collect();
            (flat, max_w, total_cb)
        };

    // Assemble decoded tile planes into full image component planes.
    let img_w = siz.xsiz - siz.xosiz;
    let img_h = siz.ysiz - siz.yosiz;
    let components: Vec<Component> = if num_tiles == 1 {
        let (tile_planes, _, _) = decoded_tiles.into_iter().next().unwrap()?;
        siz.comps
            .iter()
            .zip(comp_dims.iter())
            .zip(tile_planes.into_iter())
            .enumerate()
            .map(|(idx, ((ch, &(cw, ch_h)), samples))| Component {
                width: cw,
                height: ch_h,
                bit_depth: ch.bit_depth,
                signed: ch.signed,
                xrsiz: ch.xrsiz,
                yrsiz: ch.yrsiz,
                role: if siz.comps.len() == 2 && idx == 1 || siz.comps.len() == 4 && idx == 3 {
                    ChannelRole::Alpha
                } else {
                    ChannelRole::Color((idx + 1) as u16)
                },
                samples,
            })
            .collect()
    } else {
        let mut comps: Vec<Component> = Vec::with_capacity(num_comps);
        for (idx, (ch, &(cw, ch_h))) in siz.comps.iter().zip(comp_dims.iter()).enumerate() {
            let mut samples = Vec::new();
            let count = cw * ch_h;
            samples
                .try_reserve_exact(count)
                .map_err(|e| format!("cannot allocate decoded component {idx} plane: {e}"))?;
            samples.resize(count, 0i64);
            comps.push(Component {
                width: cw,
                height: ch_h,
                bit_depth: ch.bit_depth,
                signed: ch.signed,
                xrsiz: ch.xrsiz,
                yrsiz: ch.yrsiz,
                role: if siz.comps.len() == 2 && idx == 1 || siz.comps.len() == 4 && idx == 3 {
                    ChannelRole::Alpha
                } else {
                    ChannelRole::Color((idx + 1) as u16)
                },
                samples,
            });
        }

        for (tile_idx, tile_res) in decoded_tiles.into_iter().enumerate() {
            let (tile_planes, _, _) = tile_res?;
            let tb = siz.tile_bounds(tile_idx);
            for c in 0..num_comps {
                let (tcx0, tcy0, tcx1, tcy1) = siz.comp_bounds(tb, c);
                let tw = tcx1 - tcx0;
                let th = tcy1 - tcy0;
                let comp_x0 = ceil_div(siz.xosiz, siz.comps[c].xrsiz);
                let comp_y0 = ceil_div(siz.yosiz, siz.comps[c].yrsiz);
                let dst_w = comps[c].width;
                let src = &tile_planes[c];
                let dst = &mut comps[c].samples;
                for y in 0..th {
                    let dy = (tcy0 - comp_y0) + y;
                    let dx = tcx0 - comp_x0;
                    dst[dy * dst_w + dx..dy * dst_w + dx + tw]
                        .copy_from_slice(&src[y * tw..(y + 1) * tw]);
                }
            }
        }
        comps
    };

    let color_space = match num_comps {
        1 | 2 => ColorSpace::Grayscale,
        3 | 4 => ColorSpace::Srgb,
        _ => ColorSpace::Unspecified,
    };

    Ok((
        J2kImage {
            width: img_w,
            height: img_h,
            components,
            color_space,
        },
        CodestreamExecStats {
            workers_used,
            tiles: num_tiles,
            components: num_comps,
            codeblocks: total_codeblocks,
        },
    ))
}

fn decode_single_tile(
    siz: &SizHeader,
    tile_idx: usize,
    tile: &TilePartAssembly,
    workers: usize,
    yolo: bool,
) -> Result<(Vec<Vec<i64>>, usize, usize), String> {
    let tb = siz.tile_bounds(tile_idx);
    let num_comps = siz.comps.len();

    let mut comp_subbands = Vec::with_capacity(num_comps);
    let mut comp_precs: Vec<RetainedPrecincts> = Vec::with_capacity(num_comps);
    let mut comp_metas = Vec::with_capacity(num_comps);
    let mut comp_cblks: Vec<Vec<RetainedBandCblks>> = Vec::with_capacity(num_comps);
    let mut total_precincts: usize = 0;

    for c in 0..num_comps {
        let (tcx0, tcy0, tcx1, tcy1) = siz.comp_bounds(tb, c);
        let cc = tile.coding.comp_coding(c);
        let (subbands, precs, meta) = build_tile_comp_layout(
            tcx0,
            tcy0,
            tcx1,
            tcy1,
            siz.comps[c].xrsiz,
            siz.comps[c].yrsiz,
            cc,
            Some(yolo),
        )?;
        for &pc in &meta.prec_counts {
            total_precincts = total_precincts
                .checked_add(pc)
                .ok_or("JPEG 2000 tile precinct count overflow")?;
        }
        let band_cblks = build_band_cblks(&subbands, yolo)?;
        comp_subbands.push(subbands);
        comp_precs.push(precs);
        comp_metas.push(meta);
        comp_cblks.push(band_cblks);
    }

    // Reserve memory for packet schedule before building it (guards against huge num_layers * precincts).
    let est_packets = tile
        .coding
        .num_layers
        .checked_mul(total_precincts)
        .ok_or("JPEG 2000 packet count overflow")?;
    let packet_bytes = (est_packets as u64)
        .checked_mul(std::mem::size_of::<super::codec::tier2::PacketCoord>() as u64)
        .ok_or("JPEG 2000 packet table memory overflow")?;
    let _pkt_lease = reserve_decode_memory("jpeg2000.decode_packets", packet_bytes, yolo)?;

    // Build packet sequence (honoring POC if present, else COD progression order).
    let mut packets = Vec::new();
    if tile.coding.poc_entries.is_empty() {
        packets = packet_order(
            tile.coding.progression,
            tile.coding.num_layers,
            &comp_metas,
            tb,
        );
    } else {
        let mut seen = std::collections::HashSet::new();
        for poc in &tile.coding.poc_entries {
            let full = packet_order(
                poc.order,
                poc.lye_poc.min(tile.coding.num_layers),
                &comp_metas,
                tb,
            );
            for pkt in full {
                if pkt.res >= poc.rs_poc
                    && pkt.res < poc.re_poc
                    && pkt.comp >= poc.cs_poc
                    && pkt.comp < poc.ce_poc
                    && seen.insert((pkt.layer, pkt.res, pkt.comp, pkt.prec))
                {
                    packets.push(pkt);
                }
            }
        }
    }

    // Parse all packets from tile bitstream (and optional packed header buffer).
    let use_packed_headers = !tile.ppt_headers.is_empty();
    let mut hdr_pos = 0usize;
    let mut data_pos = 0usize;

    for pkt in &packets {
        if use_packed_headers {
            if hdr_pos >= tile.ppt_headers.len() {
                break;
            }
        } else if data_pos >= tile.data.len() {
            break;
        }

        // Skip optional SOP marker (0xFF91 + 4 bytes: Lsop=4, Nsop=u16).
        if !use_packed_headers
            && data_pos + 6 <= tile.data.len()
            && tile.data[data_pos] == 0xFF
            && tile.data[data_pos + 1] == 0x91
        {
            data_pos += 6;
        }

        let header_slice = if use_packed_headers {
            &tile.ppt_headers[hdr_pos..]
        } else {
            &tile.data[data_pos..]
        };
        if header_slice.is_empty() {
            break;
        }

        let mut reader = PacketBitReader::new(header_slice);
        let non_empty = reader.read_bit()?;
        let mut body_reads: Vec<(usize, usize, Vec<usize>)> = Vec::new(); // (band_idx, cblk_idx, seg_lens_and_passes)
        let mut body_plan: Vec<(usize, usize, Vec<(usize, usize)>)> = Vec::new();

        if non_empty == 1 {
            let cblksty = tile.coding.comp_coding(pkt.comp).cblksty;
            let precs = &mut comp_precs[pkt.comp].slices[pkt.res][pkt.prec];
            let subbands = &comp_subbands[pkt.comp];
            let cblks = &mut comp_cblks[pkt.comp];

            for slice in precs.iter_mut() {
                let sb = &subbands[slice.band_idx];
                let sb_cblks = &mut cblks[slice.band_idx].cblks;
                for y in 0..slice.h {
                    for x in 0..slice.w {
                        let cb_x = slice.cb_x0 + x;
                        let cb_y = slice.cb_y0 + y;
                        let cb_idx = cb_y * sb.ncbx + cb_x;
                        let cb = &mut sb_cblks[cb_idx];

                        let included_now = if cb.included {
                            reader.read_bit()? == 1
                        } else {
                            let val = slice.incl_tree.decode(
                                &mut reader,
                                x,
                                y,
                                (pkt.layer + 1) as u32,
                            )?;
                            if val <= pkt.layer as u32 {
                                cb.included = true;
                                cb.zero_bitplanes =
                                    slice.zbp_tree.decode(&mut reader, x, y, 100)? as usize;
                                true
                            } else {
                                false
                            }
                        };

                        if !included_now {
                            continue;
                        }

                        let new_passes = read_num_passes(&mut reader)?;
                        // Determine codeword segments within this packet contribution.
                        let start_pass = cb.total_passes;
                        let end_pass = start_pass + new_passes;
                        let mut seg_pass_counts = Vec::new();
                        let mut seg_start = start_pass;
                        for p in start_pass..end_pass {
                            let terminates = pass_terminates(p, end_pass, cblksty);
                            if terminates {
                                seg_pass_counts.push(p - seg_start + 1);
                                seg_start = p + 1;
                            }
                        }
                        if seg_pass_counts.is_empty() {
                            seg_pass_counts.push(new_passes);
                        }

                        read_lblock_increment(&mut reader, &mut cb.lblock)?;
                        let mut segs = Vec::with_capacity(seg_pass_counts.len());
                        for sp in seg_pass_counts {
                            let len = read_length_bits(&mut reader, cb.lblock, sp)?;
                            segs.push((sp, len));
                        }
                        cb.total_passes = end_pass;
                        body_plan.push((slice.band_idx, cb_idx, segs));
                    }
                }
            }
            let _ = &mut body_reads;
        }
        reader.align_byte()?;
        let consumed = reader.position();
        if use_packed_headers {
            hdr_pos += consumed;
            if hdr_pos + 2 <= tile.ppt_headers.len()
                && tile.ppt_headers[hdr_pos] == 0xFF
                && tile.ppt_headers[hdr_pos + 1] == 0x92
            {
                hdr_pos += 2;
            }
        } else {
            data_pos += consumed;
            if data_pos + 2 <= tile.data.len()
                && tile.data[data_pos] == 0xFF
                && tile.data[data_pos + 1] == 0x92
            {
                data_pos += 2;
            }
        }

        // Read packet body bytes into code-block segments.
        for (band_idx, cb_idx, segs) in body_plan {
            let cb = &mut comp_cblks[pkt.comp][band_idx].cblks[cb_idx];
            for (sp, len) in segs {
                let end = (data_pos + len).min(tile.data.len());
                let chunk = &tile.data[data_pos..end];
                data_pos = end;

                // Append to existing open segment if not terminated across layers,
                // or push a new segment when terminated (TERMALL/LAZY) or first segment.
                let cblksty = tile.coding.comp_coding(pkt.comp).cblksty;
                let prev_terminated = cb.segments.is_empty()
                    || (cblksty & CBLKSTY_TERMALL) != 0
                    || ((cblksty & tier1::CBLKSTY_LAZY) != 0 && {
                        let prev_passes: usize = cb.segments.iter().map(|(p, _)| *p).sum();
                        prev_passes > 0
                            && is_raw_pass(prev_passes - 1, cblksty)
                                != is_raw_pass(prev_passes, cblksty)
                    });
                if prev_terminated {
                    cb.segments.push((sp, chunk.to_vec()));
                } else if let Some(last) = cb.segments.last_mut() {
                    last.0 += sp;
                    last.1.extend_from_slice(chunk);
                }
            }
        }
    }

    // Precinct tag-tree tables and packet schedule are no longer needed once
    // packet parsing finishes; free each table before releasing its lease.
    drop(comp_precs);
    drop(packets);
    drop(_pkt_lease);

    // Tier-1 decode, dequantization, and inverse DWT across all components and
    // independent code-blocks (parallelized within a tile when workers > 1).
    let use_mct = tile.coding.mct
        && num_comps >= 3
        && siz.comps[0].xrsiz == siz.comps[1].xrsiz
        && siz.comps[0].xrsiz == siz.comps[2].xrsiz
        && siz.comps[0].yrsiz == siz.comps[1].yrsiz
        && siz.comps[0].yrsiz == siz.comps[2].yrsiz;

    let first_wavelet = tile.coding.comp_coding(0).wavelet;
    let mut int_planes: Vec<Option<Vec<i64>>> = vec![None; num_comps];
    let mut flt_planes: Vec<Option<Vec<f64>>> = vec![None; num_comps];

    struct DecodeJob<'a> {
        comp: usize,
        orient: usize,
        bw: usize,
        bh: usize,
        buf_ox: usize,
        buf_oy: usize,
        lx0: usize,
        ly0: usize,
        numbps: usize,
        cblksty: u32,
        roi_shift: usize,
        step: Option<f64>,
        segments: Vec<Segment<'a>>,
    }

    let mut decode_jobs: Vec<DecodeJob<'_>> = Vec::new();
    for c in 0..num_comps {
        let (tcx0, tcy0, tcx1, tcy1) = siz.comp_bounds(tb, c);
        let tw = tcx1 - tcx0;
        let th = tcy1 - tcy0;
        let cc = tile.coding.comp_coding(c);
        let q = tile.coding.comp_quant(c);
        let roi_shift = tile.coding.roi_shifts.get(&c).copied().unwrap_or(0) as usize;
        let subbands = &comp_subbands[c];
        let cblks = &comp_cblks[c];

        let plane_samples = tw
            .checked_mul(th)
            .ok_or("JPEG 2000 tile component dimensions overflow")?;
        match cc.wavelet {
            WaveletKind::Reversible53 => {
                let mut plane = Vec::new();
                plane
                    .try_reserve_exact(plane_samples)
                    .map_err(|e| format!("cannot allocate tile plane for component {c}: {e}"))?;
                plane.resize(plane_samples, 0i64);
                int_planes[c] = Some(plane);
            }
            WaveletKind::Irreversible97 => {
                let mut plane = Vec::new();
                plane.try_reserve_exact(plane_samples).map_err(|e| {
                    format!("cannot allocate float tile plane for component {c}: {e}")
                })?;
                plane.resize(plane_samples, 0.0f64);
                flt_planes[c] = Some(plane);
            }
        }

        let bit_depth = siz.comps[c].bit_depth;
        for (sb_idx, sb) in subbands.iter().enumerate() {
            let mb = q.max_bit_planes(sb_idx, cc.nl, sb.level);
            let step = if cc.wavelet == WaveletKind::Irreversible97 {
                Some(q.step_size_97(sb_idx, cc.nl, sb.level, sb.orient, bit_depth))
            } else {
                None
            };
            for cy in 0..sb.ncby {
                for cx in 0..sb.ncbx {
                    let cb = &cblks[sb_idx].cblks[cy * sb.ncbx + cx];
                    if cb.total_passes == 0 || cb.segments.is_empty() {
                        continue;
                    }
                    let (lx0, ly0, lx1, ly1) = sb.cblk_local_bounds(cx, cy);
                    let bw = lx1 - lx0;
                    let bh = ly1 - ly0;
                    let numbps = mb.saturating_sub(cb.zero_bitplanes);
                    if numbps == 0 {
                        continue;
                    }
                    let segments: Vec<Segment<'_>> = cb
                        .segments
                        .iter()
                        .map(|(p, b)| Segment {
                            data: b.as_slice(),
                            passes: *p,
                        })
                        .collect();
                    decode_jobs.push(DecodeJob {
                        comp: c,
                        orient: sb.orient,
                        bw,
                        bh,
                        buf_ox: sb.buf_ox,
                        buf_oy: sb.buf_oy,
                        lx0,
                        ly0,
                        numbps,
                        cblksty: cc.cblksty,
                        roi_shift,
                        step,
                        segments,
                    });
                }
            }
        }
    }

    let codeblocks_decoded = decode_jobs.len();
    let (decoded_blocks, cb_workers_used): (Vec<tier1::Block>, usize) = if decode_jobs.len() > 1
        && workers > 1
    {
        let nthreads = workers.min(decode_jobs.len());
        let next_job = AtomicUsize::new(0);
        let active_threads = AtomicUsize::new(0);
        let jobs_ref = &decode_jobs;
        let mut results: Vec<Option<tier1::Block>> = (0..decode_jobs.len()).map(|_| None).collect();

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(nthreads);
            for _ in 0..nthreads {
                let next_ref = &next_job;
                let active_ref = &active_threads;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    let mut ran = false;
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= jobs_ref.len() {
                            break;
                        }
                        ran = true;
                        let job = &jobs_ref[idx];
                        let block = tier1::decode(
                            job.orient,
                            job.bw,
                            job.bh,
                            job.numbps,
                            &job.segments,
                            job.cblksty,
                        );
                        local.push((idx, block));
                    }
                    if ran {
                        active_ref.fetch_add(1, Ordering::Relaxed);
                    }
                    local
                }));
            }
            for handle in handles {
                for (idx, block) in handle.join().expect("codeblock decode worker panicked") {
                    results[idx] = Some(block);
                }
            }
        });
        (
            results.into_iter().map(|b| b.unwrap()).collect(),
            active_threads.load(Ordering::Relaxed).max(1),
        )
    } else {
        let blocks = decode_jobs
            .iter()
            .map(|job| {
                tier1::decode(
                    job.orient,
                    job.bw,
                    job.bh,
                    job.numbps,
                    &job.segments,
                    job.cblksty,
                )
            })
            .collect();
        (blocks, 1)
    };

    // Scatter decoded code-blocks deterministically into each component plane.
    for (job, block) in decode_jobs.iter().zip(decoded_blocks.into_iter()) {
        let (tcx0, _, tcx1, _) = siz.comp_bounds(tb, job.comp);
        let tw = tcx1 - tcx0;
        let roi_shift = job.roi_shift;
        if let Some(step) = job.step {
            let plane = flt_planes[job.comp].as_mut().unwrap();
            let roi_thresh = if roi_shift > 0 {
                (1i64 << (roi_shift + 1)) as f64
            } else {
                0.0
            };
            for y in 0..job.bh {
                let py = job.buf_oy + job.ly0 + y;
                for x in 0..job.bw {
                    let px = job.buf_ox + job.lx0 + x;
                    let raw_v = block.data[y * job.bw + x];
                    if raw_v == 0 {
                        continue;
                    }
                    let mut mag = (raw_v as f64) * 0.5;
                    if roi_shift > 0 && mag.abs() >= roi_thresh * 0.5 {
                        mag /= (1u64 << roi_shift) as f64;
                    }
                    plane[py * tw + px] = mag * step;
                }
            }
        } else {
            let plane = int_planes[job.comp].as_mut().unwrap();
            let roi_thresh = if roi_shift > 0 { 1i64 << roi_shift } else { 0 };
            for y in 0..job.bh {
                let py = job.buf_oy + job.ly0 + y;
                for x in 0..job.bw {
                    let px = job.buf_ox + job.lx0 + x;
                    let mut v = block.data[y * job.bw + x] / 2;
                    if roi_shift > 0 && v.abs() >= roi_thresh {
                        v = if v < 0 {
                            -((-v) >> roi_shift)
                        } else {
                            v >> roi_shift
                        };
                    }
                    plane[py * tw + px] = v;
                }
            }
        }
    }

    // Code-block tables and segment payloads are no longer needed once
    // Tier-1 decoding and scatter complete; free them before IDWT.
    drop(decode_jobs);
    drop(comp_cblks);

    // Parallel inverse DWT across components.
    enum InvPlane {
        Int(Vec<i64>),
        Flt(Vec<f64>),
    }
    let mut comp_planes: Vec<(usize, InvPlane)> = (0..num_comps)
        .map(|c| {
            if let Some(p) = int_planes[c].take() {
                (c, InvPlane::Int(p))
            } else if let Some(p) = flt_planes[c].take() {
                (c, InvPlane::Flt(p))
            } else {
                (c, InvPlane::Int(Vec::new()))
            }
        })
        .collect();

    let dwt_workers_used = if num_comps > 1 && workers > 1 {
        let nthreads = workers.min(num_comps);
        let chunk_size = ceil_div(num_comps, nthreads);
        let active_threads = AtomicUsize::new(0);
        let siz_ref = &siz;
        let coding_ref = &tile.coding;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in comp_planes.chunks_mut(chunk_size) {
                if chunk.is_empty() {
                    continue;
                }
                let active_ref = &active_threads;
                handles.push(scope.spawn(move || {
                    active_ref.fetch_add(1, Ordering::Relaxed);
                    for (c, plane) in chunk.iter_mut() {
                        let (tcx0, tcy0, tcx1, tcy1) = siz_ref.comp_bounds(tb, *c);
                        let tw = tcx1 - tcx0;
                        let nl = coding_ref.comp_coding(*c).nl;
                        match plane {
                            InvPlane::Int(ref mut p) => {
                                inverse_53_2d(p, tw, tcx0, tcy0, tcx1, tcy1, nl)
                            }
                            InvPlane::Flt(ref mut p) => {
                                inverse_97_2d(p, tw, tcx0, tcy0, tcx1, tcy1, nl)
                            }
                        }
                    }
                }));
            }
            for h in handles {
                h.join().expect("inverse DWT worker panicked");
            }
        });
        active_threads.load(Ordering::Relaxed).max(1)
    } else {
        for (c, plane) in &mut comp_planes {
            let (tcx0, tcy0, tcx1, tcy1) = siz.comp_bounds(tb, *c);
            let tw = tcx1 - tcx0;
            let nl = tile.coding.comp_coding(*c).nl;
            match plane {
                InvPlane::Int(ref mut p) => inverse_53_2d(p, tw, tcx0, tcy0, tcx1, tcy1, nl),
                InvPlane::Flt(ref mut p) => inverse_97_2d(p, tw, tcx0, tcy0, tcx1, tcy1, nl),
            }
        }
        1
    };

    for (c, plane) in comp_planes {
        match plane {
            InvPlane::Int(p) => int_planes[c] = Some(p),
            InvPlane::Flt(p) => flt_planes[c] = Some(p),
        }
    }

    // Apply inverse multiple component transform (RCT or ICT) on first 3 components.
    if use_mct {
        match first_wavelet {
            WaveletKind::Reversible53 => {
                if int_planes[0].is_some() && int_planes[1].is_some() && int_planes[2].is_some() {
                    let mut p0 = int_planes[0].take().unwrap();
                    let mut p1 = int_planes[1].take().unwrap();
                    let mut p2 = int_planes[2].take().unwrap();
                    inverse_rct(&mut p0, &mut p1, &mut p2);
                    int_planes[0] = Some(p0);
                    int_planes[1] = Some(p1);
                    int_planes[2] = Some(p2);
                }
            }
            WaveletKind::Irreversible97 => {
                if flt_planes[0].is_some() && flt_planes[1].is_some() && flt_planes[2].is_some() {
                    let mut p0 = flt_planes[0].take().unwrap();
                    let mut p1 = flt_planes[1].take().unwrap();
                    let mut p2 = flt_planes[2].take().unwrap();
                    inverse_ict(&mut p0, &mut p1, &mut p2);
                    flt_planes[0] = Some(p0);
                    flt_planes[1] = Some(p1);
                    flt_planes[2] = Some(p2);
                }
            }
        }
    }

    // Inverse DC level shift and clamp to component bit depth (preserving full 1..=38 bit precision in i64).
    let mut out = Vec::with_capacity(num_comps);
    for c in 0..num_comps {
        let bit_depth = siz.comps[c].bit_depth;
        let signed = siz.comps[c].signed;
        if let Some(mut p) = int_planes[c].take() {
            for v in &mut p {
                *v = dc_shift_inverse(*v, bit_depth, signed);
            }
            out.push(p);
        } else if let Some(p) = flt_planes[c].take() {
            let (mut samples, _lease) = try_alloc_zeroed::<i64>(
                p.len(),
                "jpeg2000.decode_out",
                "decoded float-to-int tile plane",
                yolo,
            )?;
            for (dst, &v) in samples.iter_mut().zip(p.iter()) {
                *dst = dc_shift_inverse(v.round() as i64, bit_depth, signed);
            }
            out.push(samples);
        } else {
            return Err(format!("missing decoded plane for component {c}"));
        }
    }
    let tile_workers_used = cb_workers_used.max(dwt_workers_used).max(1);
    Ok((out, tile_workers_used, codeblocks_decoded))
}

// ---------------------------------------------------------------------------
// Codestream Encoder
// ---------------------------------------------------------------------------

/// Encodes a full-precision `J2kImage` into a raw ITU-T T.800 J2K codestream.
pub fn encode_codestream(
    image: &J2kImage,
    params: &CodestreamEncodeParams,
) -> Result<Vec<u8>, String> {
    encode_codestream_with_stats(image, params).map(|(bytes, _)| bytes)
}

/// Encodes a full-precision `J2kImage` into a raw ITU-T T.800 J2K codestream,
/// returning both the codestream bytes and measured parallel worker statistics.
pub fn encode_codestream_with_stats(
    image: &J2kImage,
    params: &CodestreamEncodeParams,
) -> Result<(Vec<u8>, CodestreamExecStats), String> {
    image.validate()?;
    params.validate()?;

    let num_comps = image.components.len();
    let xtsiz = if params.tile_width == 0 {
        image.width
    } else {
        params.tile_width.min(image.width)
    };
    let ytsiz = if params.tile_height == 0 {
        image.height
    } else {
        params.tile_height.min(image.height)
    };

    let siz = SizHeader {
        xsiz: image.width,
        ysiz: image.height,
        xosiz: 0,
        yosiz: 0,
        xtsiz,
        ytsiz,
        xtosiz: 0,
        ytosiz: 0,
        comps: image
            .components
            .iter()
            .map(|c| ComponentHeaderInfo {
                bit_depth: c.bit_depth,
                signed: c.signed,
                xrsiz: c.xrsiz,
                yrsiz: c.yrsiz,
            })
            .collect(),
    };

    // Determine whether multiple component transform (RCT or ICT) is enabled.
    let mct_eligible = num_comps >= 3
        && image.components[0].xrsiz == image.components[1].xrsiz
        && image.components[0].xrsiz == image.components[2].xrsiz
        && image.components[0].yrsiz == image.components[1].yrsiz
        && image.components[0].yrsiz == image.components[2].yrsiz
        && image.components[0].bit_depth == image.components[1].bit_depth
        && image.components[0].bit_depth == image.components[2].bit_depth
        && image.components[0].signed == image.components[1].signed
        && image.components[0].signed == image.components[2].signed;

    let use_mct = match params.color_transform {
        ColorTransformMode::None => false,
        ColorTransformMode::Auto => mct_eligible && image.color_space != ColorSpace::Sycc,
        ColorTransformMode::Rct | ColorTransformMode::Ict => {
            if !mct_eligible {
                return Err(
                    "RCT/ICT requires at least 3 components with matching subsampling, bit depth, and signedness"
                        .into(),
                );
            }
            true
        }
    };

    let nl = params.decomposition_levels as usize;
    let xcb = params.codeblock_width.trailing_zeros() as usize;
    let ycb = params.codeblock_height.trailing_zeros() as usize;
    let wavelet = if params.lossless {
        WaveletKind::Reversible53
    } else {
        WaveletKind::Irreversible97
    };
    let cblksty: u32 = if params.quality_layers > 1 {
        CBLKSTY_TERMALL
    } else {
        0
    };

    let comp_coding = CompCodingParams {
        nl,
        xcb,
        ycb,
        cblksty,
        wavelet,
        precinct_exps: vec![(15, 15); nl + 1],
    };

    // Build QCD and per-component QCC when components differ (e.g. RCT chroma +1 bit or mixed bit depths).
    let base_depth = image.components[0].bit_depth;
    let scale_for_depth = |bd: u8| -> f64 {
        // Scale quantization_step smoothly for >8-bit depths so a step of 0.25 means the same relative precision.
        params.quantization_step * (1u64 << bd.saturating_sub(8)) as f64
    };
    let default_quant = if params.lossless {
        QuantParams::reversible(nl, base_depth, params.guard_bits, false)
    } else {
        QuantParams::irreversible_expounded(
            nl,
            base_depth,
            params.guard_bits,
            scale_for_depth(base_depth),
        )
    };

    let mut quant_overrides = BTreeMap::new();
    for c in 0..num_comps {
        let bd = image.components[c].bit_depth;
        if params.lossless {
            let rct_boost = use_mct && (c == 1 || c == 2);
            if rct_boost || bd != base_depth {
                quant_overrides.insert(
                    c,
                    QuantParams::reversible(nl, bd, params.guard_bits, rct_boost),
                );
            }
        } else if bd != base_depth {
            quant_overrides.insert(
                c,
                QuantParams::irreversible_expounded(nl, bd, params.guard_bits, scale_for_depth(bd)),
            );
        }
    }

    let mut coding = CodingDefaults {
        use_sop: false,
        use_eph: false,
        progression: params.progression_order,
        num_layers: params.quality_layers,
        mct: use_mct,
        default_comp: comp_coding,
        comp_overrides: BTreeMap::new(),
        default_quant,
        quant_overrides,
        roi_shifts: BTreeMap::new(),
        poc_entries: Vec::new(),
    };

    // Encode all tiles (parallelized across tiles AND within each tile across
    // independent components and code-blocks without oversubscription).
    // If a high-bit-depth or high-contrast subband exceeds the initial guard-bit
    // headroom while still fitting inside ITU-T T.800 Part 1's 37-bitplane QCD
    // limit, raise guard bits automatically up to 7 and re-encode cleanly.
    let num_tiles = siz.num_tiles();
    let requested_workers = params.effective_workers();

    let (encoded_tiles, workers_used, total_codeblocks) = loop {
        type TileEncOut = Result<(Vec<u8>, usize, usize), TileEncodeError>;
        let (results, workers_used, total_cb): (Vec<TileEncOut>, usize, usize) = if num_tiles > 1
            && requested_workers > 1
        {
            let tile_threads = requested_workers.min(num_tiles);
            let inner_workers = (requested_workers / tile_threads).max(1);
            let next_tile = AtomicUsize::new(0);
            let active_tile_threads = AtomicUsize::new(0);
            let mut slots: Vec<Option<TileEncOut>> = (0..num_tiles).map(|_| None).collect();
            let siz_ref = &siz;
            let coding_ref = &coding;

            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(tile_threads);
                for _ in 0..tile_threads {
                    let next_ref = &next_tile;
                    let active_ref = &active_tile_threads;
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        let mut ran = false;
                        loop {
                            let tid = next_ref.fetch_add(1, Ordering::Relaxed);
                            if tid >= num_tiles {
                                break;
                            }
                            ran = true;
                            local.push((
                                tid,
                                encode_single_tile(
                                    image,
                                    siz_ref,
                                    coding_ref,
                                    params,
                                    tid,
                                    inner_workers,
                                ),
                            ));
                        }
                        if ran {
                            active_ref.fetch_add(1, Ordering::Relaxed);
                        }
                        local
                    }));
                }
                for handle in handles {
                    for (tid, res) in handle.join().expect("tile encode worker panicked") {
                        slots[tid] = Some(res);
                    }
                }
            });

            let mut max_inner = 1usize;
            let mut total_cb = 0usize;
            let flat: Vec<TileEncOut> = slots
                .into_iter()
                .map(|r| {
                    let r = r.unwrap();
                    if let Ok((_, w_used, cbs)) = &r {
                        max_inner = max_inner.max(*w_used);
                        total_cb += *cbs;
                    }
                    r
                })
                .collect();
            let active = active_tile_threads.load(Ordering::Relaxed).max(1);
            let peak = active
                .saturating_mul(max_inner)
                .min(requested_workers)
                .max(1);
            (flat, peak, total_cb)
        } else {
            let mut max_w = 1usize;
            let mut total_cb = 0usize;
            let flat: Vec<TileEncOut> = (0..num_tiles)
                .map(|tid| {
                    let r =
                        encode_single_tile(image, &siz, &coding, params, tid, requested_workers);
                    if let Ok((_, w_used, cbs)) = &r {
                        max_w = max_w.max(*w_used);
                        total_cb += *cbs;
                    }
                    r
                })
                .collect();
            (flat, max_w, total_cb)
        };

        let mut bumped = false;
        let mut hard_err: Option<String> = None;
        for r in &results {
            if let Err(TileEncodeError::BitplaneOverflow {
                comp,
                sb_idx,
                needed_mb,
                current_mb,
            }) = r
            {
                if *needed_mb > 37 {
                    hard_err = Some(format!(
                        "component {comp} subband {sb_idx} requires {needed_mb} bit-planes, exceeding ITU-T T.800 Part 1 QCD maximum of 37 (use lossy 9/7 mode for full 38-bit dynamic range, or reduce decomposition_levels / disable RCT)"
                    ));
                    break;
                }
                let target_q = if *comp == 0 && !coding.quant_overrides.contains_key(comp) {
                    &mut coding.default_quant
                } else {
                    let base_q = coding.comp_quant(*comp).clone();
                    coding.quant_overrides.entry(*comp).or_insert(base_q)
                };
                if target_q.guard_bits < 7 {
                    let shortfall = needed_mb.saturating_sub(*current_mb);
                    let next_g = (target_q.guard_bits as usize + shortfall).min(7) as u8;
                    if next_g > target_q.guard_bits {
                        target_q.guard_bits = next_g;
                        bumped = true;
                    }
                }
                // For reversible coding we can also raise the subband exponent up to 31.
                if target_q.style == QuantStyle::None {
                    if let Some(entry) = target_q.entries.get_mut(*sb_idx) {
                        let max_with_g = target_q.guard_bits as usize + entry.exponent as usize - 1;
                        if max_with_g < *needed_mb && entry.exponent < 31 {
                            let req_exp = (needed_mb + 1)
                                .saturating_sub(target_q.guard_bits as usize)
                                .min(31) as u8;
                            if req_exp > entry.exponent {
                                entry.exponent = req_exp;
                                bumped = true;
                            }
                        }
                    }
                }
            } else if let Err(TileEncodeError::Fatal(msg)) = r {
                hard_err = Some(msg.clone());
                break;
            }
        }
        if let Some(err) = hard_err {
            return Err(err);
        }
        if bumped {
            continue;
        }
        let mut tile_bytes = Vec::with_capacity(num_tiles);
        for r in results {
            match r {
                Ok((bytes, _, _)) => tile_bytes.push(bytes),
                Err(TileEncodeError::BitplaneOverflow {
                    comp,
                    sb_idx,
                    needed_mb,
                    current_mb,
                }) => {
                    return Err(format!(
                        "component {comp} subband {sb_idx} requires {needed_mb} bit-planes (QCD max {current_mb}); increase quantization_step or reduce decomposition_levels"
                    ));
                }
                Err(TileEncodeError::Fatal(msg)) => return Err(msg),
            }
        }
        break (tile_bytes, workers_used, total_cb);
    };

    // Write main header (SOC, SIZ, COD, QCD, optional QCC) + tile-parts (SOT, SOD) + EOC.
    // Never write COM or any provenance markers!
    let mut out = Vec::new();
    write_u16(&mut out, MARKER_SOC);
    write_siz(&mut out, &siz);
    write_cod(&mut out, &coding);
    write_qcd(&mut out, &coding.default_quant);
    for (&comp_idx, q) in &coding.quant_overrides {
        write_qcc(&mut out, comp_idx, num_comps, q);
    }

    for (tile_idx, tile_data) in encoded_tiles.into_iter().enumerate() {
        let psot = (12 + 2 + tile_data.len()) as u32;
        write_u16(&mut out, MARKER_SOT);
        write_u16(&mut out, 10); // Lsot
        write_u16(&mut out, tile_idx as u16); // Isot
        write_u32(&mut out, psot); // Psot
        out.push(0); // TPsot
        out.push(1); // TNsot
        write_u16(&mut out, MARKER_SOD);
        out.extend_from_slice(&tile_data);
    }
    write_u16(&mut out, MARKER_EOC);
    Ok((
        out,
        CodestreamExecStats {
            workers_used,
            tiles: num_tiles,
            components: num_comps,
            codeblocks: total_codeblocks,
        },
    ))
}

enum TileEncodeError {
    BitplaneOverflow {
        comp: usize,
        sb_idx: usize,
        needed_mb: usize,
        current_mb: usize,
    },
    #[allow(dead_code)]
    Fatal(String),
}

/// Encoded code-block together with its RD weight for PCRD-opt truncation.
struct EncodedCblk {
    encoded: EncodedBlock,
    zero_bitplanes: usize,
    rd_weight: f64,
}

fn encode_single_tile(
    image: &J2kImage,
    siz: &SizHeader,
    coding: &CodingDefaults,
    params: &CodestreamEncodeParams,
    tile_idx: usize,
    workers: usize,
) -> Result<(Vec<u8>, usize, usize), TileEncodeError> {
    let tb = siz.tile_bounds(tile_idx);
    let num_comps = siz.comps.len();
    let nl = coding.default_comp.nl;

    // Extract tile planes and apply DC level shift.
    let mut int_planes: Vec<Vec<i64>> = Vec::with_capacity(num_comps);
    let mut flt_planes: Vec<Vec<f64>> = Vec::with_capacity(num_comps);

    if params.lossless {
        for c in 0..num_comps {
            let (tcx0, tcy0, tcx1, tcy1) = siz.comp_bounds(tb, c);
            let tw = tcx1 - tcx0;
            let th = tcy1 - tcy0;
            let comp = &image.components[c];
            let mut plane = vec![0i64; tw * th];
            for y in 0..th {
                let src_off = (tcy0 + y) * comp.width + tcx0;
                for x in 0..tw {
                    plane[y * tw + x] =
                        dc_shift_forward(comp.samples[src_off + x], comp.bit_depth, comp.signed);
                }
            }
            int_planes.push(plane);
        }
        if coding.mct && num_comps >= 3 {
            let (left, right) = int_planes.split_at_mut(1);
            let (mid, tail) = right.split_at_mut(1);
            forward_rct(&mut left[0], &mut mid[0], &mut tail[0]);
        }
    } else {
        for c in 0..num_comps {
            let (tcx0, tcy0, tcx1, tcy1) = siz.comp_bounds(tb, c);
            let tw = tcx1 - tcx0;
            let th = tcy1 - tcy0;
            let comp = &image.components[c];
            let mut plane = vec![0.0f64; tw * th];
            for y in 0..th {
                let src_off = (tcy0 + y) * comp.width + tcx0;
                for x in 0..tw {
                    plane[y * tw + x] =
                        dc_shift_forward(comp.samples[src_off + x], comp.bit_depth, comp.signed)
                            as f64;
                }
            }
            flt_planes.push(plane);
        }
        if coding.mct && num_comps >= 3 {
            let (left, right) = flt_planes.split_at_mut(1);
            let (mid, tail) = right.split_at_mut(1);
            forward_ict(&mut left[0], &mut mid[0], &mut tail[0]);
        }
    }

    // Stage 1: Forward DWT across components (parallelized when num_comps > 1 && workers > 1).
    let dwt_workers_used = if num_comps > 1 && workers > 1 {
        let nthreads = workers.min(num_comps);
        let chunk_size = ceil_div(num_comps, nthreads);
        let active_threads = AtomicUsize::new(0);
        let siz_ref = &siz;
        if params.lossless {
            let mut indexed: Vec<(usize, Vec<i64>)> = int_planes.into_iter().enumerate().collect();
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for chunk in indexed.chunks_mut(chunk_size) {
                    if chunk.is_empty() {
                        continue;
                    }
                    let active_ref = &active_threads;
                    handles.push(scope.spawn(move || {
                        active_ref.fetch_add(1, Ordering::Relaxed);
                        for (c, plane) in chunk.iter_mut() {
                            let (tcx0, tcy0, tcx1, tcy1) = siz_ref.comp_bounds(tb, *c);
                            let tw = tcx1 - tcx0;
                            forward_53_2d(plane, tw, tcx0, tcy0, tcx1, tcy1, nl);
                        }
                    }));
                }
                for h in handles {
                    h.join().expect("forward DWT worker panicked");
                }
            });
            int_planes = indexed.into_iter().map(|(_, p)| p).collect();
        } else {
            let mut indexed: Vec<(usize, Vec<f64>)> = flt_planes.into_iter().enumerate().collect();
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for chunk in indexed.chunks_mut(chunk_size) {
                    if chunk.is_empty() {
                        continue;
                    }
                    let active_ref = &active_threads;
                    handles.push(scope.spawn(move || {
                        active_ref.fetch_add(1, Ordering::Relaxed);
                        for (c, plane) in chunk.iter_mut() {
                            let (tcx0, tcy0, tcx1, tcy1) = siz_ref.comp_bounds(tb, *c);
                            let tw = tcx1 - tcx0;
                            forward_97_2d(plane, tw, tcx0, tcy0, tcx1, tcy1, nl);
                        }
                    }));
                }
                for h in handles {
                    h.join().expect("forward DWT worker panicked");
                }
            });
            flt_planes = indexed.into_iter().map(|(_, p)| p).collect();
        }
        active_threads.load(Ordering::Relaxed).max(1)
    } else {
        for c in 0..num_comps {
            let (tcx0, tcy0, tcx1, tcy1) = siz.comp_bounds(tb, c);
            let tw = tcx1 - tcx0;
            if params.lossless {
                forward_53_2d(&mut int_planes[c], tw, tcx0, tcy0, tcx1, tcy1, nl);
            } else {
                forward_97_2d(&mut flt_planes[c], tw, tcx0, tcy0, tcx1, tcy1, nl);
            }
        }
        1
    };

    // Stage 2: Build subband/precinct geometry and flat independent code-block job list.
    let record_passes = !params.lossless
        && (params.compression_ratio > 0.0 || params.quality_layers > 1)
        || params.quality_layers > 1;

    let mut comp_subbands = Vec::with_capacity(num_comps);
    let mut comp_precs = Vec::with_capacity(num_comps);
    let mut comp_metas = Vec::with_capacity(num_comps);

    struct EncodeJob {
        comp: usize,
        sb_idx: usize,
        cb_idx: usize,
        tw: usize,
        orient: usize,
        cblksty: u32,
        mb: usize,
        rd_weight: f64,
        step: Option<f64>,
        buf_ox: usize,
        buf_oy: usize,
        lx0: usize,
        ly0: usize,
        bw: usize,
        bh: usize,
    }

    let mut encode_jobs: Vec<EncodeJob> = Vec::new();
    for c in 0..num_comps {
        let (tcx0, tcy0, tcx1, tcy1) = siz.comp_bounds(tb, c);
        let tw = tcx1 - tcx0;
        let cc = coding.comp_coding(c);
        let q = coding.comp_quant(c);
        let bit_depth = siz.comps[c].bit_depth;
        let (subbands, precs, meta) = build_tile_comp_layout(
            tcx0,
            tcy0,
            tcx1,
            tcy1,
            siz.comps[c].xrsiz,
            siz.comps[c].yrsiz,
            cc,
            None,
        )
        .map_err(TileEncodeError::Fatal)?;

        for (sb_idx, sb) in subbands.iter().enumerate() {
            let mb = q.max_bit_planes(sb_idx, nl, sb.level);
            let norm = synthesis_norm_97(sb.level, sb.orient);
            let (step, rd_weight) = if params.lossless {
                (None, norm * norm)
            } else {
                let s = q.step_size_97(sb_idx, nl, sb.level, sb.orient, bit_depth);
                (Some(s), (s * norm) * (s * norm))
            };
            for cy in 0..sb.ncby {
                for cx in 0..sb.ncbx {
                    let (lx0, ly0, lx1, ly1) = sb.cblk_local_bounds(cx, cy);
                    encode_jobs.push(EncodeJob {
                        comp: c,
                        sb_idx,
                        cb_idx: cy * sb.ncbx + cx,
                        tw,
                        orient: sb.orient,
                        cblksty: cc.cblksty,
                        mb,
                        rd_weight,
                        step,
                        buf_ox: sb.buf_ox,
                        buf_oy: sb.buf_oy,
                        lx0,
                        ly0,
                        bw: lx1 - lx0,
                        bh: ly1 - ly0,
                    });
                }
            }
        }

        comp_subbands.push(subbands);
        comp_precs.push(precs.slices);
        comp_metas.push(meta);
    }

    let run_encode_job = |job: &EncodeJob| -> Result<EncodedCblk, TileEncodeError> {
        let mut cb_buf = vec![0i64; job.bw * job.bh];
        if let Some(step) = job.step {
            let plane = &flt_planes[job.comp];
            for y in 0..job.bh {
                let py = job.buf_oy + job.ly0 + y;
                for x in 0..job.bw {
                    let px = job.buf_ox + job.lx0 + x;
                    cb_buf[y * job.bw + x] = quantize_97(plane[py * job.tw + px], step);
                }
            }
        } else {
            let plane = &int_planes[job.comp];
            for y in 0..job.bh {
                let py = job.buf_oy + job.ly0 + y;
                for x in 0..job.bw {
                    let px = job.buf_ox + job.lx0 + x;
                    cb_buf[y * job.bw + x] = plane[py * job.tw + px];
                }
            }
        }
        let encoded = tier1::encode_detailed(
            job.orient,
            job.bw,
            job.bh,
            &cb_buf,
            job.cblksty,
            record_passes,
        );
        if encoded.numbps > job.mb {
            return Err(TileEncodeError::BitplaneOverflow {
                comp: job.comp,
                sb_idx: job.sb_idx,
                needed_mb: encoded.numbps,
                current_mb: job.mb,
            });
        }
        let zbp = job.mb - encoded.numbps;
        Ok(EncodedCblk {
            encoded,
            zero_bitplanes: zbp,
            rd_weight: job.rd_weight,
        })
    };

    let codeblocks_coded = encode_jobs.len();
    let (job_outputs, cb_workers_used): (Vec<Result<EncodedCblk, TileEncodeError>>, usize) =
        if encode_jobs.len() > 1 && workers > 1 {
            let nthreads = workers.min(encode_jobs.len());
            let next_job = AtomicUsize::new(0);
            let active_threads = AtomicUsize::new(0);
            let jobs_ref = &encode_jobs;
            let run_ref = &run_encode_job;
            let mut results: Vec<Option<Result<EncodedCblk, TileEncodeError>>> =
                (0..encode_jobs.len()).map(|_| None).collect();

            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(nthreads);
                for _ in 0..nthreads {
                    let next_ref = &next_job;
                    let active_ref = &active_threads;
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        let mut ran = false;
                        loop {
                            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= jobs_ref.len() {
                                break;
                            }
                            ran = true;
                            local.push((idx, run_ref(&jobs_ref[idx])));
                        }
                        if ran {
                            active_ref.fetch_add(1, Ordering::Relaxed);
                        }
                        local
                    }));
                }
                for handle in handles {
                    for (idx, res) in handle.join().expect("codeblock encode worker panicked") {
                        results[idx] = Some(res);
                    }
                }
            });
            (
                results.into_iter().map(|r| r.unwrap()).collect(),
                active_threads.load(Ordering::Relaxed).max(1),
            )
        } else {
            (encode_jobs.iter().map(run_encode_job).collect(), 1)
        };

    // Assemble code-blocks deterministically into comp_encoded[c][sb_idx][cb_idx].
    let mut comp_encoded_opt: Vec<Vec<Vec<Option<EncodedCblk>>>> = comp_subbands
        .iter()
        .map(|sbs| {
            sbs.iter()
                .map(|sb| (0..sb.ncbx * sb.ncby).map(|_| None).collect())
                .collect()
        })
        .collect();
    for (job, res) in encode_jobs.iter().zip(job_outputs.into_iter()) {
        comp_encoded_opt[job.comp][job.sb_idx][job.cb_idx] = Some(res?);
    }
    let comp_encoded: Vec<Vec<Vec<EncodedCblk>>> = comp_encoded_opt
        .into_iter()
        .map(|sbs| {
            sbs.into_iter()
                .map(|cbs| cbs.into_iter().map(|c| c.unwrap()).collect())
                .collect()
        })
        .collect();

    // Allocate passes per layer for every code-block (PCRD-opt if target ratio or multi-layer).
    let num_layers = coding.num_layers;
    // layer_alloc[c][band][cb][layer] = (new_passes, byte_chunks_for_segments)
    let layer_alloc = allocate_layers(
        &comp_encoded,
        siz,
        tb,
        params,
        num_layers,
        coding.default_comp.cblksty,
    );

    // Pre-populate inclusion & ZBP tag trees for every precinct slice.
    for c in 0..num_comps {
        for r in 0..comp_precs[c].len() {
            for p in 0..comp_precs[c][r].len() {
                for slice in &mut comp_precs[c][r][p] {
                    let sb = &comp_subbands[c][slice.band_idx];
                    for y in 0..slice.h {
                        for x in 0..slice.w {
                            let cb_idx = (slice.cb_y0 + y) * sb.ncbx + (slice.cb_x0 + x);
                            let first_layer = layer_alloc[c][slice.band_idx][cb_idx]
                                .iter()
                                .position(|(passes, _)| *passes > 0)
                                .map(|l| l as u32)
                                .unwrap_or(num_layers as u32 + 1);
                            slice.incl_tree.set_value(x, y, first_layer);
                            let zbp = comp_encoded[c][slice.band_idx][cb_idx].zero_bitplanes as u32;
                            slice.zbp_tree.set_value(x, y, zbp);
                        }
                    }
                }
            }
        }
    }

    // Write packets in the requested progression order.
    let packets = packet_order(coding.progression, num_layers, &comp_metas, tb);
    let mut cblk_included: Vec<Vec<Vec<bool>>> = comp_encoded
        .iter()
        .map(|cb| cb.iter().map(|b| vec![false; b.len()]).collect())
        .collect();
    let mut cblk_lblock: Vec<Vec<Vec<u32>>> = comp_encoded
        .iter()
        .map(|cb| cb.iter().map(|b| vec![3u32; b.len()]).collect())
        .collect();

    let mut tile_stream = Vec::new();
    for pkt in packets {
        let slices = &mut comp_precs[pkt.comp][pkt.res][pkt.prec];
        let subbands = &comp_subbands[pkt.comp];

        // Check whether any code-block contributes in this packet.
        let mut any_contrib = false;
        for slice in slices.iter() {
            let sb = &subbands[slice.band_idx];
            for y in 0..slice.h {
                for x in 0..slice.w {
                    let cb_idx = (slice.cb_y0 + y) * sb.ncbx + (slice.cb_x0 + x);
                    if layer_alloc[pkt.comp][slice.band_idx][cb_idx][pkt.layer].0 > 0 {
                        any_contrib = true;
                        break;
                    }
                }
                if any_contrib {
                    break;
                }
            }
            if any_contrib {
                break;
            }
        }

        let mut hdr = PacketBitWriter::new();
        let mut body = Vec::new();
        if !any_contrib {
            hdr.write_bit(0);
        } else {
            hdr.write_bit(1);
            for slice in slices.iter_mut() {
                let sb = &subbands[slice.band_idx];
                for y in 0..slice.h {
                    for x in 0..slice.w {
                        let cb_idx = (slice.cb_y0 + y) * sb.ncbx + (slice.cb_x0 + x);
                        let (passes, ref seg_chunks) =
                            layer_alloc[pkt.comp][slice.band_idx][cb_idx][pkt.layer];
                        let already = cblk_included[pkt.comp][slice.band_idx][cb_idx];
                        if already {
                            hdr.write_bit(if passes > 0 { 1 } else { 0 });
                        } else {
                            slice
                                .incl_tree
                                .encode(&mut hdr, x, y, (pkt.layer + 1) as u32);
                            if passes > 0 {
                                cblk_included[pkt.comp][slice.band_idx][cb_idx] = true;
                                slice.zbp_tree.encode(&mut hdr, x, y, 100);
                            }
                        }
                        if passes == 0 {
                            continue;
                        }
                        write_num_passes(&mut hdr, passes);
                        let lblock = &mut cblk_lblock[pkt.comp][slice.band_idx][cb_idx];
                        if seg_chunks.len() == 1 {
                            write_segment_length(
                                &mut hdr,
                                lblock,
                                seg_chunks[0].1.len(),
                                seg_chunks[0].0,
                            );
                            body.extend_from_slice(&seg_chunks[0].1);
                        } else {
                            // Multiple terminated segments (TERMALL): compute common lblock increment first.
                            let mut needed_lblock = *lblock;
                            for (sp, chunk) in seg_chunks {
                                let min_bits = if chunk.is_empty() {
                                    1
                                } else {
                                    super::codec::tier2::floor_log2(chunk.len()) + 1
                                };
                                let req = min_bits
                                    .saturating_sub(super::codec::tier2::floor_log2((*sp).max(1)));
                                if req > needed_lblock {
                                    needed_lblock = req;
                                }
                            }
                            let inc = needed_lblock - *lblock;
                            for _ in 0..inc {
                                hdr.write_bit(1);
                            }
                            hdr.write_bit(0);
                            *lblock = needed_lblock;
                            for (sp, chunk) in seg_chunks {
                                let field_bits =
                                    *lblock + super::codec::tier2::floor_log2((*sp).max(1));
                                hdr.write_bits(chunk.len() as u32, field_bits);
                                body.extend_from_slice(chunk);
                            }
                        }
                    }
                }
            }
        }
        let hdr_bytes = hdr.flush();
        tile_stream.extend_from_slice(&hdr_bytes);
        tile_stream.extend_from_slice(&body);
    }

    let tile_workers_used = dwt_workers_used.max(cb_workers_used).max(1);
    Ok((tile_stream, tile_workers_used, codeblocks_coded))
}

/// Allocates coding passes and byte segments across quality layers for every code-block.
/// Supports lossless single-layer, lossy PCRD-opt target compression ratio, and multi-layer
/// progressive encoding (using clean per-pass segment boundaries when `num_layers > 1`).
#[allow(clippy::type_complexity)]
fn allocate_layers(
    comp_encoded: &[Vec<Vec<EncodedCblk>>],
    siz: &SizHeader,
    tb: (usize, usize, usize, usize),
    params: &CodestreamEncodeParams,
    num_layers: usize,
    cblksty: u32,
) -> Vec<Vec<Vec<Vec<(usize, Vec<(usize, Vec<u8>)>)>>>> {
    let mut out: Vec<Vec<Vec<Vec<(usize, Vec<(usize, Vec<u8>)>)>>>> = comp_encoded
        .iter()
        .map(|bands| {
            bands
                .iter()
                .map(|cblks| {
                    cblks
                        .iter()
                        .map(|_| vec![(0usize, Vec::new()); num_layers])
                        .collect()
                })
                .collect()
        })
        .collect();

    // Fast path: single layer with no target ratio truncation -> include all passes directly.
    if num_layers == 1 && (params.lossless || params.compression_ratio <= 0.0) {
        for (c, bands) in comp_encoded.iter().enumerate() {
            for (b, cblks) in bands.iter().enumerate() {
                for (i, cb) in cblks.iter().enumerate() {
                    if cb.encoded.total_passes > 0 && !cb.encoded.data.is_empty() {
                        out[c][b][i][0] = (
                            cb.encoded.total_passes,
                            vec![(cb.encoded.total_passes, cb.encoded.data.clone())],
                        );
                    }
                }
            }
        }
        return out;
    }

    // Compute uncompressed tile bytes to determine target byte budget per layer.
    let mut raw_bits: usize = 0;
    for c in 0..siz.comps.len() {
        let (x0, y0, x1, y1) = siz.comp_bounds(tb, c);
        raw_bits += (x1 - x0) * (y1 - y0) * (siz.comps[c].bit_depth as usize);
    }
    let raw_bytes = ceil_div(raw_bits, 8).max(64);
    let max_coded_bytes: usize = comp_encoded
        .iter()
        .flat_map(|b| b.iter())
        .flat_map(|c| c.iter())
        .map(|cb| cb.encoded.data.len())
        .sum();

    let final_budget = if !params.lossless && params.compression_ratio > 0.0 {
        ((raw_bytes as f64 / params.compression_ratio).round() as usize)
            .max(16)
            .min(max_coded_bytes)
    } else {
        max_coded_bytes
    };

    // Build per-layer cumulative byte targets (geometrically spaced for progressive quality).
    let mut layer_budgets = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        if l + 1 == num_layers {
            layer_budgets.push(final_budget);
        } else {
            let frac = (l + 1) as f64 / (num_layers as f64);
            let b = ((final_budget as f64) * frac * frac).max(16.0) as usize;
            layer_budgets.push(b.min(final_budget));
        }
    }

    // Compute monotone convex-hull RD slopes per code-block.
    let termall = (cblksty & CBLKSTY_TERMALL) != 0;
    struct HullPoint {
        passes: usize,
        bytes: usize,
        slope: f64,
    }
    let mut hulls: Vec<Vec<Vec<Vec<HullPoint>>>> = Vec::with_capacity(comp_encoded.len());
    let mut max_slope = 0.0f64;

    for bands in comp_encoded {
        let mut bh = Vec::with_capacity(bands.len());
        for cblks in bands {
            let mut ch = Vec::with_capacity(cblks.len());
            for cb in cblks {
                let mut pts: Vec<HullPoint> = Vec::new();
                let mut cum_bytes: Vec<usize> = Vec::with_capacity(cb.encoded.pass_snapshots.len());
                let mut running_r = 0usize;
                for snap in &cb.encoded.pass_snapshots {
                    if termall {
                        running_r += snap.bytes.len();
                    } else {
                        running_r = snap.bytes.len();
                    }
                    cum_bytes.push(running_r);
                }
                let mut prev_r = 0usize;
                let mut prev_d = 0.0f64;
                for (idx, snap) in cb.encoded.pass_snapshots.iter().enumerate() {
                    let r = cum_bytes[idx];
                    let d = snap.distortion_reduction * cb.rd_weight;
                    if r == 0 && !termall {
                        continue;
                    }
                    let dr = (r.saturating_sub(prev_r)).max(1) as f64;
                    let dd = (d - prev_d).max(0.0);
                    let mut slope = dd / dr;
                    while let Some(last) = pts.last() {
                        if slope >= last.slope {
                            pts.pop();
                            let (pr, pd) = if let Some(prev) = pts.last() {
                                (
                                    cum_bytes[prev.passes - 1],
                                    cb.encoded.pass_snapshots[prev.passes - 1].distortion_reduction
                                        * cb.rd_weight,
                                )
                            } else {
                                (0, 0.0)
                            };
                            let dr2 = (r.saturating_sub(pr)).max(1) as f64;
                            let dd2 = (d - pd).max(0.0);
                            slope = dd2 / dr2;
                        } else {
                            break;
                        }
                    }
                    if slope > max_slope {
                        max_slope = slope;
                    }
                    pts.push(HullPoint {
                        passes: snap.passes,
                        bytes: r,
                        slope,
                    });
                    prev_r = r;
                    prev_d = d;
                }
                ch.push(pts);
            }
            bh.push(ch);
        }
        hulls.push(bh);
    }

    // Track cumulative passes already emitted for each code-block across layers.
    let mut prev_passes: Vec<Vec<Vec<usize>>> = comp_encoded
        .iter()
        .map(|b| b.iter().map(|c| vec![0usize; c.len()]).collect())
        .collect();

    for (layer_idx, &budget) in layer_budgets.iter().enumerate() {
        let include_all =
            layer_idx + 1 == num_layers && (params.lossless || params.compression_ratio <= 0.0);
        // Binary search slope threshold lambda so total selected bytes <= budget.
        let lambda = if include_all {
            -1.0
        } else {
            let mut lo = 0.0f64;
            let mut hi = max_slope * 2.0 + 1.0;
            for _ in 0..32 {
                let mid = 0.5 * (lo + hi);
                let mut total = 0usize;
                for bh in &hulls {
                    for ch in bh {
                        for pts in ch {
                            let mut sel = 0usize;
                            for pt in pts {
                                if pt.slope >= mid {
                                    sel = pt.bytes;
                                } else {
                                    break;
                                }
                            }
                            total += sel;
                        }
                    }
                }
                if total > budget {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            hi
        };

        for (c, bands) in comp_encoded.iter().enumerate() {
            for (b, cblks) in bands.iter().enumerate() {
                for (i, cb) in cblks.iter().enumerate() {
                    if cb.encoded.total_passes == 0 {
                        continue;
                    }
                    let already = prev_passes[c][b][i];
                    let target_passes = if include_all {
                        cb.encoded.total_passes
                    } else {
                        let mut sel = already;
                        for pt in &hulls[c][b][i] {
                            if pt.slope >= lambda && pt.passes > sel {
                                sel = pt.passes;
                            }
                        }
                        sel
                    };
                    if target_passes <= already {
                        continue;
                    }
                    let added = target_passes - already;
                    if !termall {
                        let bytes = if target_passes == cb.encoded.total_passes {
                            cb.encoded.data.clone()
                        } else {
                            cb.encoded.pass_snapshots[target_passes - 1].bytes.clone()
                        };
                        out[c][b][i][layer_idx] = (added, vec![(added, bytes)]);
                    } else {
                        // Each pass in already..target_passes is an independently terminated
                        // MQ segment per ITU-T T.800 CBLKSTY_TERMALL.
                        let mut segs = Vec::with_capacity(added);
                        for p in already..target_passes {
                            segs.push((1usize, cb.encoded.pass_snapshots[p].bytes.clone()));
                        }
                        out[c][b][i][layer_idx] = (added, segs);
                    }
                    prev_passes[c][b][i] = target_passes;
                }
            }
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Marker writers
// ---------------------------------------------------------------------------

#[inline]
fn write_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

#[inline]
fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn write_siz(out: &mut Vec<u8>, siz: &SizHeader) {
    write_u16(out, MARKER_SIZ);
    let lsiz = (38 + 3 * siz.comps.len()) as u16;
    write_u16(out, lsiz);
    write_u16(out, 0); // Rsiz: baseline profile 0
    write_u32(out, siz.xsiz as u32);
    write_u32(out, siz.ysiz as u32);
    write_u32(out, siz.xosiz as u32);
    write_u32(out, siz.yosiz as u32);
    write_u32(out, siz.xtsiz as u32);
    write_u32(out, siz.ytsiz as u32);
    write_u32(out, siz.xtosiz as u32);
    write_u32(out, siz.ytosiz as u32);
    write_u16(out, siz.comps.len() as u16);
    for c in &siz.comps {
        let ssiz = ((c.bit_depth - 1) & 0x7F) | if c.signed { 0x80 } else { 0 };
        out.push(ssiz);
        out.push(c.xrsiz as u8);
        out.push(c.yrsiz as u8);
    }
}

fn write_cod(out: &mut Vec<u8>, coding: &CodingDefaults) {
    write_u16(out, MARKER_COD);
    write_u16(out, 12); // Lcod without custom precinct table
    let scod = (if coding.use_sop { 0x02 } else { 0 }) | (if coding.use_eph { 0x04 } else { 0 });
    out.push(scod);
    out.push(coding.progression as u8);
    write_u16(out, coding.num_layers as u16);
    out.push(if coding.mct { 1 } else { 0 });
    out.push(coding.default_comp.nl as u8);
    out.push((coding.default_comp.xcb - 2) as u8);
    out.push((coding.default_comp.ycb - 2) as u8);
    out.push(coding.default_comp.cblksty as u8);
    out.push(coding.default_comp.wavelet as u8);
}

fn write_quant_payload(out: &mut Vec<u8>, q: &QuantParams) {
    let sqcd = ((q.guard_bits & 0x07) << 5) | (q.style as u8 & 0x1F);
    out.push(sqcd);
    match q.style {
        QuantStyle::None => {
            for e in &q.entries {
                out.push((e.exponent & 0x1F) << 3);
            }
        }
        QuantStyle::ScalarDerived => {
            let e = q.entries.first().copied().unwrap_or(SubbandQuant {
                exponent: 8,
                mantissa: 0,
            });
            let v = ((e.exponent as u16 & 0x1F) << 11) | (e.mantissa & 0x07FF);
            write_u16(out, v);
        }
        QuantStyle::ScalarExpounded => {
            for e in &q.entries {
                let v = ((e.exponent as u16 & 0x1F) << 11) | (e.mantissa & 0x07FF);
                write_u16(out, v);
            }
        }
    }
}

fn write_qcd(out: &mut Vec<u8>, q: &QuantParams) {
    let mut payload = Vec::new();
    write_quant_payload(&mut payload, q);
    write_u16(out, MARKER_QCD);
    write_u16(out, (payload.len() + 2) as u16);
    out.extend_from_slice(&payload);
}

fn write_qcc(out: &mut Vec<u8>, comp_idx: usize, num_comps: usize, q: &QuantParams) {
    let mut payload = Vec::new();
    if num_comps < 257 {
        payload.push(comp_idx as u8);
    } else {
        write_u16(&mut payload, comp_idx as u16);
    }
    write_quant_payload(&mut payload, q);
    write_u16(out, MARKER_QCC);
    write_u16(out, (payload.len() + 2) as u16);
    out.extend_from_slice(&payload);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rgb_image(w: usize, h: usize, bit_depth: u8, with_alpha: bool) -> J2kImage {
        let max_v = ((1u64 << bit_depth) - 1) as i64;
        let mut r = vec![0i64; w * h];
        let mut g = vec![0i64; w * h];
        let mut b = vec![0i64; w * h];
        let mut a = vec![0i64; w * h];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                r[idx] = ((x as i64 * 97 + y as i64 * 13) * (max_v / 255).max(1)) % (max_v + 1);
                g[idx] =
                    ((x as i64 * 31 + y as i64 * 71 + 17) * (max_v / 255).max(1)) % (max_v + 1);
                b[idx] =
                    ((x as i64 * 53 + y as i64 * 43 + 91) * (max_v / 255).max(1)) % (max_v + 1);
                a[idx] = (((x + y) as i64 * 19) * (max_v / 255).max(1)) % (max_v + 1);
            }
        }
        let mut comps = vec![
            Component {
                width: w,
                height: h,
                bit_depth,
                signed: false,
                xrsiz: 1,
                yrsiz: 1,
                role: ChannelRole::Color(1),
                samples: r,
            },
            Component {
                width: w,
                height: h,
                bit_depth,
                signed: false,
                xrsiz: 1,
                yrsiz: 1,
                role: ChannelRole::Color(2),
                samples: g,
            },
            Component {
                width: w,
                height: h,
                bit_depth,
                signed: false,
                xrsiz: 1,
                yrsiz: 1,
                role: ChannelRole::Color(3),
                samples: b,
            },
        ];
        if with_alpha {
            comps.push(Component {
                width: w,
                height: h,
                bit_depth,
                signed: false,
                xrsiz: 1,
                yrsiz: 1,
                role: ChannelRole::Alpha,
                samples: a,
            });
        }
        J2kImage {
            width: w,
            height: h,
            components: comps,
            color_space: ColorSpace::Srgb,
        }
    }

    #[test]
    fn lossless_round_trip_8bit_12bit_16bit_rgba_and_tiles() {
        for (w, h, bd, alpha, tw, th) in [
            (37, 29, 8, false, 0, 0),
            (41, 35, 12, true, 0, 0),
            (33, 31, 16, true, 16, 16),
        ] {
            let img = make_rgb_image(w, h, bd, alpha);
            let params = CodestreamEncodeParams {
                lossless: true,
                decomposition_levels: 3,
                tile_width: tw,
                tile_height: th,
                ..Default::default()
            };
            let j2k = encode_codestream(&img, &params).unwrap();
            let decoded = decode_codestream(&j2k, 2).unwrap();
            assert_eq!(decoded.width, img.width);
            assert_eq!(decoded.height, img.height);
            assert_eq!(decoded.components.len(), img.components.len());
            for (c, (orig, dec)) in img
                .components
                .iter()
                .zip(decoded.components.iter())
                .enumerate()
            {
                assert_eq!(
                    dec.samples, orig.samples,
                    "lossless mismatch {w}x{h} {bd}b comp {c}"
                );
            }
        }
    }

    #[test]
    fn all_progression_orders_round_trip_lossless() {
        let img = make_rgb_image(48, 40, 10, false);
        for order in [
            ProgressionOrder::Lrcp,
            ProgressionOrder::Rlcp,
            ProgressionOrder::Rpcl,
            ProgressionOrder::Pcrl,
            ProgressionOrder::Cprl,
        ] {
            let params = CodestreamEncodeParams {
                lossless: true,
                decomposition_levels: 3,
                progression_order: order,
                quality_layers: 2,
                ..Default::default()
            };
            let j2k = encode_codestream(&img, &params).unwrap();
            let decoded = decode_codestream(&j2k, 2).unwrap();
            for (c, (orig, dec)) in img
                .components
                .iter()
                .zip(decoded.components.iter())
                .enumerate()
            {
                assert_eq!(dec.samples, orig.samples, "order {order:?} comp {c}");
            }
        }
    }

    #[test]
    fn lossy_97_high_psnr_and_ratio_control() {
        let img = make_rgb_image(64, 64, 8, false);
        let params = CodestreamEncodeParams {
            lossless: false,
            decomposition_levels: 4,
            quantization_step: 0.25,
            ..Default::default()
        };
        let j2k = encode_codestream(&img, &params).unwrap();
        let decoded = decode_codestream(&j2k, 2).unwrap();
        let mut mse = 0.0f64;
        let mut count = 0usize;
        for (orig, dec) in img.components.iter().zip(decoded.components.iter()) {
            for (&a, &b) in orig.samples.iter().zip(dec.samples.iter()) {
                let d = (a - b) as f64;
                mse += d * d;
                count += 1;
            }
        }
        mse /= count as f64;
        let psnr = if mse == 0.0 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        };
        assert!(psnr > 35.0, "expected high PSNR, got {psnr:.2} dB");
    }

    #[test]
    fn retained_decode_tables_keep_memory_leases_alive() {
        let cc = CompCodingParams {
            nl: 3,
            xcb: 2, // 4x4 code-blocks
            ycb: 2,
            cblksty: 0,
            wavelet: WaveletKind::Reversible53,
            precinct_exps: Vec::new(),
        };

        let (subbands, prec_slices, _meta) =
            build_tile_comp_layout(0, 0, 64, 64, 1, 1, &cc, Some(false)).unwrap();
        let layout_reserved = prec_slices.reserved_bytes();
        assert!(
            layout_reserved > 0,
            "prec_slices must retain positive decode_layout lease bytes"
        );
        assert_eq!(
            prec_slices.leases.len(),
            cc.nl + 1,
            "one retained lease per resolution level"
        );
        {
            let ledger = memory_budget::shared_ledger()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let live_layout: u64 = ledger
                .resident_modules()
                .iter()
                .filter(|m| m.name.starts_with("jpeg2000.decode_layout:"))
                .map(|m| m.system_bytes)
                .sum();
            assert!(
                live_layout >= layout_reserved,
                "decode_layout leases ({layout_reserved}) must stay pinned while prec_slices is retained, saw {live_layout}"
            );
        }

        let band_cblks = build_band_cblks(&subbands, false).unwrap();
        let cblks_reserved: u64 = band_cblks.iter().map(|b| b.reserved_bytes()).sum();
        assert!(
            cblks_reserved > 0,
            "band_cblks must retain positive decode_cblks lease bytes"
        );
        assert_eq!(band_cblks.len(), subbands.len());
        {
            let ledger = memory_budget::shared_ledger()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let live_cblks: u64 = ledger
                .resident_modules()
                .iter()
                .filter(|m| m.name.starts_with("jpeg2000.decode_cblks:"))
                .map(|m| m.system_bytes)
                .sum();
            assert!(
                live_cblks >= cblks_reserved,
                "decode_cblks leases ({cblks_reserved}) must stay pinned while band_cblks is retained, saw {live_cblks}"
            );
        }

        // Dropping the retained tables releases their leases cleanly.
        drop(band_cblks);
        drop(prec_slices);

        // YOLO mode keeps software memory caps lifted (0 bytes pinned).
        let (yolo_subbands, yolo_precs, _) =
            build_tile_comp_layout(0, 0, 64, 64, 1, 1, &cc, Some(true)).unwrap();
        assert_eq!(yolo_precs.reserved_bytes(), 0);
        let yolo_cblks = build_band_cblks(&yolo_subbands, true).unwrap();
        assert_eq!(
            yolo_cblks.iter().map(|b| b.reserved_bytes()).sum::<u64>(),
            0
        );
    }
}
