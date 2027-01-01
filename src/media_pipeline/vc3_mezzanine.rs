//! SMPTE ST 2019-1 (VC-3) intraframe mezzanine codec: pure-Rust encoder and decoder.
//!
//! Implements interoperable SMPTE VC-3 bitstreams covering variable-raster
//! profiles (LB, SQ, HQ, HQX, 444 YCbCr/RGB) and fixed broadcast rasters
//! (1080p, 1080i field-coded, 720p) across 8 through 16-bit I/O, 4:2:0,
//! 4:2:2, 4:4:4 and RGB sampling, rasters from 2x2 through 16384x16384 with
//! chroma-specific parity rules per ST 2019-1:2026 (Avid DNx FAQ), normative
//! SMPTE ST 2019-1 DCT-coded and lossless RLE-coded (`LLA=1`) alpha channels
//! with independent alpha bit depth, and user-selected colorimetry metadata.
//!
//! Every macroblock row (16 lines) is an independent VC-3 slice whose DC
//! predictor resets at the start of the row, enabling deterministic multicore
//! parallel encoding and decoding across usable CPU cores.

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::path::Path;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use serde_json::{json, Value};

use super::vc3_tables as tables;
use crate::memory_budget::BudgetLease;

fn check_cancel(stop: Option<&AtomicBool>) -> R<()> {
    if stop.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err("VC-3 operation cancelled".into());
    }
    Ok(())
}

type R<T> = Result<T, String>;

/// Largest macroblock row count carried by the standard 640-byte header
/// (SMPTE ST 2019-1 Section 7.2 / Table 4: `(0x280 - 0x170) / 4 = 68`).
const SHORT_HEADER_ROWS: usize = 68;
/// Data offset for the standard 640-byte SMPTE VC-3 header (SMPTE ST 2019-1 Table 4).
const SHORT_HEADER_DATA_OFFSET: usize = 0x280;
/// Offset of the macroblock row offset table in the SMPTE VC-3 header (SMPTE ST 2019-1 Table 4).
const ROW_TABLE_OFFSET: usize = 0x170;
/// SMPTE VC-3 frame end-of-frame marker (`60 0D C0 DE`, SMPTE ST 2019-1 Section 7.4).
pub const VC3_EOF_MARKER: [u8; 4] = [0x60, 0x0D, 0xC0, 0xDE];
/// Maximum 11-bit unsigned macroblock quantiser scale (`(1 << 11) - 1 = 2047`, SMPTE ST 2019-1 Section 7.3.1).
const MAX_QUANTISER: i32 = 2047;
/// Minimum supported raster dimension (2x2 through 16384x16384 per ST 2019-1:2026 / Avid DNx FAQ).
pub const MIN_VC3_DIMENSION: u32 = 2;
/// Maximum supported raster dimension (2x2 through 16384x16384 per ST 2019-1:2026 / Avid DNx FAQ).
pub const MAX_VC3_DIMENSION: u32 = 16_384;
/// Minimum supported sample I/O bit depth (8 through 16-bit I/O per ST 2019-1:2026 / Avid DNx FAQ).
pub const MIN_VC3_BIT_DEPTH: u8 = 8;
/// Maximum supported sample I/O bit depth (8 through 16-bit I/O per ST 2019-1:2026 / Avid DNx FAQ).
pub const MAX_VC3_BIT_DEPTH: u8 = 16;

/// Normative SMPTE ST 2019-1 Section 7.2.2 Coding Control A (byte `0x07`) alpha presence bit (`ALP`).
const CODING_CONTROL_A_ALPHA: u8 = 0x01;
/// Normative SMPTE ST 2019-1 Section 7.2.2 Coding Control A (byte `0x07`) lossless alpha bit (`LLA`).
const CODING_CONTROL_A_LOSSLESS_ALPHA: u8 = 0x02;

/// Reserved header flag bit indicating 16-bit I/O source precision (coded at 12-bit wire depth).
const FLAG_DEPTH_16BIT_IO: u8 = 0x02;
/// Reserved header flag bit indicating 4:2:0 source sampling (coded as 4:2:2 on the wire).
const FLAG_CHROMA_420_IO: u8 = 0x04;
/// Reserved header flag bit indicating 8-bit I/O source precision (coded at 10-bit wire depth, e.g. CID 1270).
const FLAG_DEPTH_8BIT_IO: u8 = 0x08;
/// Reserved header flag bit indicating explicit ISO/IEC 23091-2 CICP colour tags in bytes `0x2D..=0x2F`.
const FLAG_COLOR_TAGS: u8 = 0x10;
/// Reserved header flag bit carrying full-range signalling when `FLAG_RANGE_SPECIFIED` is set.
const FLAG_FULL_RANGE: u8 = 0x20;
/// Reserved header flag bit indicating explicit full/limited range signalling in `FLAG_FULL_RANGE`.
const FLAG_RANGE_SPECIFIED: u8 = 0x40;

/// Direct prefix-table width in bits for SMPTE ST 2019-1 Tables 8-10 (max code length 16 bits;
/// 13..=16-bit codes are resolved via the exact overflow table).
const FAST_VLC_BITS: u32 = 12;
const FAST_VLC_SIZE: usize = 1 << FAST_VLC_BITS;

/// The two SMPTE VC-3 profile families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vc3Family {
    /// Fixed broadcast raster VC-3 HD profiles.
    Hd,
    /// Resolution-independent VC-3 HR profiles.
    Hr,
}

impl Vc3Family {
    /// Neutral label used on the command line, settings registry, and bridge.
    pub fn label(self) -> &'static str {
        match self {
            Self::Hd => "vc3_hd",
            Self::Hr => "vc3_hr",
        }
    }

    /// Parse a family name, accepting bounded legacy migration aliases.
    pub fn from_label(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "vc3_hd" | "hd" | "dnxhd" | "d10" => Some(Self::Hd),
            "vc3_hr" | "hr" | "vc3" | "dnxhr" => Some(Self::Hr),
            _ => None,
        }
    }
}

/// Colour and chroma sampling modes supported by VC-3 I/O.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vc3Chroma {
    /// 4:2:0 YCbCr I/O (coded on the wire as SMPTE 4:2:2 for full interoperability).
    Yuv420,
    /// 4:2:2 YCbCr.
    Yuv422,
    /// 4:4:4 YCbCr.
    Yuv444,
    /// 4:4:4 RGB (coded in G, B, R plane order with SMPTE RGB flag `0xc0`).
    Rgb,
}

impl Vc3Chroma {
    /// Neutral sampling label used on the command line and settings registry.
    pub fn label(self) -> &'static str {
        match self {
            Self::Yuv420 => "420",
            Self::Yuv422 => "422",
            Self::Yuv444 => "444",
            Self::Rgb => "rgb",
        }
    }

    /// Parse a chroma sampling name.
    pub fn from_label(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "420" | "yuv420" | "yuv420p" | "yuv420p10le" | "yuv420p12le" | "yuv420p16le" => {
                Some(Self::Yuv420)
            }
            "422" | "yuv422" | "yuv422p" | "yuv422p10le" | "yuv422p12le" | "yuv422p16le" => {
                Some(Self::Yuv422)
            }
            "444" | "yuv444" | "yuv444p" | "yuv444p10le" | "yuv444p12le" | "yuv444p16le" => {
                Some(Self::Yuv444)
            }
            "rgb" | "gbr" | "gbrp" | "gbrp10le" | "gbrp12le" | "rgb444" => Some(Self::Rgb),
            _ => None,
        }
    }

    /// Horizontal chroma divisor: 2 for 4:2:0 and 4:2:2, 1 for 4:4:4 and RGB.
    pub fn horizontal_divisor(self) -> usize {
        match self {
            Self::Yuv420 | Self::Yuv422 => 2,
            Self::Yuv444 | Self::Rgb => 1,
        }
    }

    /// Vertical chroma divisor: 2 for 4:2:0, 1 for 4:2:2, 4:4:4, and RGB.
    pub fn vertical_divisor(self) -> usize {
        match self {
            Self::Yuv420 => 2,
            Self::Yuv422 | Self::Yuv444 | Self::Rgb => 1,
        }
    }

    /// True when the wire bitstream uses 12-block 4:4:4 macroblocks.
    pub fn is_wire_444(self) -> bool {
        matches!(self, Self::Yuv444 | Self::Rgb)
    }
}

/// One published SMPTE VC-3 profile point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vc3ProfileSpec {
    pub family: Vc3Family,
    pub name: String,
    pub cid: u32,
    pub width: u16,
    pub height: u16,
    pub bitrate_mbps: u32,
    pub bit_depth: u8,
    pub chroma: Vc3Chroma,
    pub alpha: bool,
    pub interlaced: bool,
}

impl Vc3ProfileSpec {
    pub fn key(&self) -> String {
        self.name.clone()
    }

    pub fn to_json(&self) -> Value {
        json!({
            "family": self.family.label(),
            "name": self.name,
            "cid": self.cid,
            "width": self.width,
            "height": self.height,
            "bitrate_mbps": self.bitrate_mbps,
            "bit_depth": self.bit_depth,
            "chroma": self.chroma.label(),
            "alpha": self.alpha,
            "interlaced": self.interlaced,
        })
    }
}

/// Cached static table of published SMPTE VC-3 HD and HR profile points.
///
/// Built once with `OnceLock` so repeated lookups and encodes never leak
/// allocations or rebuild the profile list.
fn published_vc3_profiles_ref() -> &'static [Vc3ProfileSpec] {
    static PUBLISHED_PROFILES: OnceLock<Vec<Vc3ProfileSpec>> = OnceLock::new();
    PUBLISHED_PROFILES.get_or_init(|| {
        let mut out = Vec::new();
        let hd_points: [(u16, u16, bool, u8, u32, &[u32]); 10] = [
            (1920, 1080, false, 8, 1253, &[36, 45]),
            (1920, 1080, false, 8, 1237, &[115, 120, 145]),
            (1920, 1080, false, 8, 1238, &[175, 185, 220]),
            (1920, 1080, false, 10, 1235, &[175, 185, 220, 365, 440]),
            (1920, 1080, true, 8, 1242, &[120, 145]),
            (1920, 1080, true, 8, 1243, &[185, 220]),
            (1920, 1080, true, 10, 1241, &[185, 220]),
            (1440, 1080, true, 8, 1244, &[120, 145]),
            (1280, 720, false, 8, 1251, &[60, 75, 90, 110, 120, 145, 180, 220]),
            (1280, 720, false, 10, 1250, &[90, 180, 220]),
        ];
        for (width, height, interlaced, depth, cid, rates) in hd_points {
            for &rate in rates {
                let tag = if depth == 10 { "vc3_hd_10bit" } else { "vc3_hd" };
                let cid_for_rate = if width == 1280 && depth == 8 && rate <= 145 {
                    1252
                } else {
                    cid
                };
                let scan_suffix = if interlaced { "i" } else { "" };
                out.push(Vc3ProfileSpec {
                    family: Vc3Family::Hd,
                    name: format!("{tag}_{width}x{height}{scan_suffix}_{rate}M"),
                    cid: cid_for_rate,
                    width,
                    height,
                    bitrate_mbps: rate,
                    bit_depth: depth,
                    chroma: Vc3Chroma::Yuv422,
                    alpha: false,
                    interlaced,
                });
            }
        }

        let hr_points: [(&str, u32, u8, Vc3Chroma, bool, &[u32]); 6] = [
            ("vc3_hr_lb", 1274, 8, Vc3Chroma::Yuv422, false, &[36, 45, 75, 90, 115, 145, 185, 220]),
            ("vc3_hr_sq", 1273, 8, Vc3Chroma::Yuv422, false, &[72, 90, 120, 145, 185, 220, 290, 365]),
            ("vc3_hr_hq", 1272, 8, Vc3Chroma::Yuv422, false, &[110, 145, 175, 220, 290, 365, 440, 550]),
            ("vc3_hr_hqx", 1271, 10, Vc3Chroma::Yuv422, false, &[220, 290, 365, 440, 550, 730, 880, 1100]),
            ("vc3_hr_444", 1270, 10, Vc3Chroma::Yuv444, true, &[350, 390, 440, 730, 880, 1100, 1400, 2200]),
            ("vc3_hr_444_12bit", 1270, 12, Vc3Chroma::Yuv444, true, &[440, 550, 730, 880, 1100, 1400, 2200]),
        ];
        for (stem, cid, depth, chroma, alpha, rates) in hr_points {
            for &rate in rates {
                out.push(Vc3ProfileSpec {
                    family: Vc3Family::Hr,
                    name: format!("{stem}_{rate}M"),
                    cid,
                    width: 1920,
                    height: 1080,
                    bitrate_mbps: rate,
                    bit_depth: depth,
                    chroma,
                    alpha,
                    interlaced: false,
                });
            }
        }
        out
    })
}

/// Published SMPTE VC-3 HD and HR profile points.
pub fn published_vc3_profiles() -> Vec<Vc3ProfileSpec> {
    published_vc3_profiles_ref().to_vec()
}

/// Look up a published VC-3 profile point by neutral name or bounded legacy alias.
pub fn vc3_profile_by_name(name: &str) -> Option<Vc3ProfileSpec> {
    let normalized = normalize_profile_alias(name);
    published_vc3_profiles_ref()
        .iter()
        .find(|spec| spec.name.eq_ignore_ascii_case(&normalized))
        .cloned()
        .or_else(|| {
            // Also accept short HR profile stems without bitrate suffix (e.g. "vc3_hr_hq").
            match normalized.as_str() {
                "vc3_hr_lb" => vc3_profile_by_name("vc3_hr_lb_36M"),
                "vc3_hr_sq" => vc3_profile_by_name("vc3_hr_sq_120M"),
                "vc3_hr_hq" => vc3_profile_by_name("vc3_hr_hq_220M"),
                "vc3_hr_hqx" => vc3_profile_by_name("vc3_hr_hqx_220M"),
                "vc3_hr_444" => vc3_profile_by_name("vc3_hr_444_440M"),
                "vc3_hr_444_12bit" => vc3_profile_by_name("vc3_hr_444_12bit_730M"),
                _ => None,
            }
        })
}

/// Bounded migration map from legacy third-party profile names to neutral VC-3 names.
fn normalize_profile_alias(name: &str) -> String {
    let s = name.trim().to_ascii_lowercase();
    if let Some(rest) = s.strip_prefix("dnxhr_444_xq_") {
        return format!("vc3_hr_444_12bit_{rest}");
    }
    if s == "dnxhr_444_xq" {
        return "vc3_hr_444_12bit".to_owned();
    }
    if let Some(rest) = s.strip_prefix("dnxhr_") {
        return format!("vc3_hr_{rest}");
    }
    if let Some(rest) = s.strip_prefix("dnxhd_") {
        return format!("vc3_hd_{rest}");
    }
    s
}

/// Every published neutral VC-3 profile name.
pub fn vc3_profile_names() -> Vec<String> {
    published_vc3_profiles_ref()
        .iter()
        .map(|spec| spec.name.clone())
        .collect()
}

/// Sample bit depths accepted by each family (8 through 16-bit I/O per ST 2019-1:2026 / Avid DNx FAQ).
pub fn vc3_depths(_family: Vc3Family) -> Vec<u8> {
    (MIN_VC3_BIT_DEPTH..=MAX_VC3_BIT_DEPTH).collect()
}

/// Parse an ISO/IEC 23091-2 (CICP) colour primaries value or neutral label.
pub fn parse_vc3_color_primaries(val: &Value) -> R<Option<u8>> {
    if val.is_null() {
        return Ok(None);
    }
    if let Some(n) = val.as_u64() {
        let code = u8::try_from(n)
            .map_err(|_| format!("VC-3 color_primaries {n} is out of range for u8"))?;
        return Ok((code != 0 && code != 2).then_some(code));
    }
    if let Some(s) = val.as_str() {
        let norm = s.trim().to_ascii_lowercase();
        if norm.is_empty() || norm == "auto" || norm == "unspecified" {
            return Ok(None);
        }
        if let Ok(n) = norm.parse::<u8>() {
            return Ok((n != 0 && n != 2).then_some(n));
        }
        return match norm.as_str() {
            "bt709" | "rec709" | "709" => Ok(Some(1)),
            "bt470m" => Ok(Some(4)),
            "bt470bg" | "pal" => Ok(Some(5)),
            "bt601" | "smpte170m" | "601" => Ok(Some(6)),
            "bt2020" | "rec2020" | "2020" => Ok(Some(9)),
            "p3" | "display_p3" | "display-p3" | "smpte432" => Ok(Some(12)),
            "dci_p3" | "smpte431" => Ok(Some(11)),
            _ => Err(format!("unknown VC-3 color_primaries {s:?}")),
        };
    }
    Err(format!("invalid VC-3 color_primaries {val}"))
}

/// Parse an ISO/IEC 23091-2 (CICP) transfer characteristic value or neutral label.
pub fn parse_vc3_color_transfer(val: &Value) -> R<Option<u8>> {
    if val.is_null() {
        return Ok(None);
    }
    if let Some(n) = val.as_u64() {
        let code = u8::try_from(n)
            .map_err(|_| format!("VC-3 color_transfer {n} is out of range for u8"))?;
        return Ok((code != 0 && code != 2).then_some(code));
    }
    if let Some(s) = val.as_str() {
        let norm = s.trim().to_ascii_lowercase();
        if norm.is_empty() || norm == "auto" || norm == "unspecified" {
            return Ok(None);
        }
        if let Ok(n) = norm.parse::<u8>() {
            return Ok((n != 0 && n != 2).then_some(n));
        }
        return match norm.as_str() {
            "bt709" | "rec709" | "709" => Ok(Some(1)),
            "bt601" | "smpte170m" | "601" => Ok(Some(6)),
            "linear" => Ok(Some(8)),
            "srgb" | "iec61966-2-1" => Ok(Some(13)),
            "bt2020" | "bt2020_10" => Ok(Some(14)),
            "bt2020_12" => Ok(Some(15)),
            "pq" | "smpte2084" | "st2084" => Ok(Some(16)),
            "hlg" | "arib-std-b67" => Ok(Some(18)),
            _ => Err(format!("unknown VC-3 color_transfer {s:?}")),
        };
    }
    Err(format!("invalid VC-3 color_transfer {val}"))
}

/// Parse an ISO/IEC 23091-2 (CICP) matrix coefficients value or neutral label.
pub fn parse_vc3_color_matrix(val: &Value) -> R<Option<u8>> {
    if val.is_null() {
        return Ok(None);
    }
    if let Some(n) = val.as_u64() {
        let code = u8::try_from(n)
            .map_err(|_| format!("VC-3 color_matrix {n} is out of range for u8"))?;
        return Ok((code != 2).then_some(code));
    }
    if let Some(s) = val.as_str() {
        let norm = s.trim().to_ascii_lowercase();
        if norm.is_empty() || norm == "auto" || norm == "unspecified" {
            return Ok(None);
        }
        if let Ok(n) = norm.parse::<u8>() {
            return Ok((n != 2).then_some(n));
        }
        return match norm.as_str() {
            "rgb" | "gbr" | "identity" => Ok(Some(0)),
            "bt709" | "rec709" | "709" => Ok(Some(1)),
            "bt470bg" => Ok(Some(5)),
            "bt601" | "smpte170m" | "601" => Ok(Some(6)),
            "bt2020" | "bt2020nc" | "bt2020_ncl" | "rec2020" => Ok(Some(9)),
            "bt2020c" | "bt2020_cl" => Ok(Some(10)),
            _ => Err(format!("unknown VC-3 color_matrix {s:?}")),
        };
    }
    Err(format!("invalid VC-3 color_matrix {val}"))
}

/// Complete, runtime-configurable description of one SMPTE VC-3 encode.
#[derive(Debug, Clone)]
pub struct Vc3Settings {
    pub family: Vc3Family,
    pub width: u32,
    pub height: u32,
    pub bitrate_mbps: u32,
    pub bit_depth: u8,
    pub chroma: Vc3Chroma,
    pub alpha: bool,
    /// Optional independent alpha sample precision in bits (`None` = match `bit_depth`,
    /// or `8..=16` per ST 2019-1:2026 / Avid DNx FAQ).
    pub alpha_bit_depth: Option<u8>,
    /// Encode alpha with SMPTE ST 2019-1 lossless RLE (`Coding Control A` bit `LLA=1`)
    /// instead of DCT alpha (`LLA=0`). Requires `alpha == true`.
    pub lossless_alpha: bool,
    pub interlaced: bool,
    pub frame_rate: (u32, u32),
    pub quantisation_scale: Option<u16>,
    pub intra_quantisation_bias: i32,
    /// Row-band slice partition count (`0` = automatic, derived from the active
    /// R16 resource mode and host CPU topology).
    pub slice_count: usize,
    /// Parallel worker thread count (`0` = automatic, derived from the active
    /// R16 resource mode and `compute.parallel_encodes`; positive values are
    /// honored verbatim without clamping).
    pub workers: usize,
    pub rate_control: bool,
    /// Optional explicit user byte limit per macroblock row slice (`0` = unbounded;
    /// SMPTE ST 2019-1 defines no fixed slice-byte cap beyond the 32-bit unsigned
    /// row-offset table entry in Section 7.2.6).
    pub max_slice_bytes: u32,
    /// Optional user-selected ISO/IEC 23091-2 colour primaries tag.
    pub color_primaries: Option<u8>,
    /// Optional user-selected ISO/IEC 23091-2 transfer characteristics tag.
    pub color_transfer: Option<u8>,
    /// Optional user-selected ISO/IEC 23091-2 matrix coefficients tag.
    pub color_matrix: Option<u8>,
    /// Optional user-selected full-range (`true`) vs narrow/limited-range (`false`) tag.
    pub full_range: Option<bool>,
    /// Optional explicit profile tier override (`lb`, `sq`, `hq`, `hqx`, `444`).
    pub profile_tier: Option<String>,
}

impl Default for Vc3Settings {
    fn default() -> Self {
        Self {
            family: Vc3Family::Hr,
            width: 1920,
            height: 1080,
            bitrate_mbps: 185,
            bit_depth: 10,
            chroma: Vc3Chroma::Yuv422,
            alpha: false,
            alpha_bit_depth: None,
            lossless_alpha: false,
            interlaced: false,
            frame_rate: (25, 1),
            quantisation_scale: None,
            intra_quantisation_bias: 0,
            slice_count: 0,
            workers: 0,
            rate_control: true,
            max_slice_bytes: 0,
            color_primaries: None,
            color_transfer: None,
            color_matrix: None,
            full_range: None,
            profile_tier: None,
        }
    }
}

fn parse_json_u64(val: &Value, field: &str) -> R<u64> {
    val.as_u64()
        .ok_or_else(|| format!("invalid VC-3 {field} {val}: expected non-negative integer"))
}

fn parse_json_u32(val: &Value, field: &str) -> R<u32> {
    let raw = parse_json_u64(val, field)?;
    u32::try_from(raw).map_err(|_| format!("VC-3 {field} {raw} is out of range for u32"))
}

fn parse_json_u16(val: &Value, field: &str) -> R<u16> {
    let raw = parse_json_u64(val, field)?;
    u16::try_from(raw).map_err(|_| format!("VC-3 {field} {raw} is out of range for u16"))
}

fn parse_json_usize(val: &Value, field: &str) -> R<usize> {
    let raw = parse_json_u64(val, field)?;
    usize::try_from(raw).map_err(|_| format!("VC-3 {field} {raw} is out of range"))
}

fn parse_json_i32(val: &Value, field: &str) -> R<i32> {
    let raw = val
        .as_i64()
        .ok_or_else(|| format!("invalid VC-3 {field} {val}: expected integer"))?;
    i32::try_from(raw).map_err(|_| format!("VC-3 {field} {raw} is out of range for i32"))
}

fn parse_json_bool(val: &Value, field: &str) -> R<bool> {
    val.as_bool()
        .ok_or_else(|| format!("invalid VC-3 {field} {val}: expected boolean"))
}

impl Vc3Settings {
    /// Parse settings from JSON, validating all parameters with checked conversions.
    pub fn from_json(input: &Value) -> R<Self> {
        let mut out = Self::default();
        if let Some(val) = input.get("family").filter(|v| !v.is_null()) {
            let text = val
                .as_str()
                .ok_or_else(|| format!("invalid VC-3 family {val}: expected string"))?;
            out.family = Vc3Family::from_label(text)
                .ok_or_else(|| format!("unknown VC-3 family {text:?}"))?;
        }
        if let Some(val) = input.get("width").filter(|v| !v.is_null()) {
            let width = parse_json_u32(val, "width")?;
            if width > 0 {
                out.width = width;
            }
        }
        if let Some(val) = input.get("height").filter(|v| !v.is_null()) {
            let height = parse_json_u32(val, "height")?;
            if height > 0 {
                out.height = height;
            }
        }
        if let Some(val) = input.get("bitrate_mbps").filter(|v| !v.is_null()) {
            out.bitrate_mbps = parse_json_u32(val, "bitrate_mbps")?;
        }
        if let Some(depth_val) = input.get("bit_depth").filter(|v| !v.is_null()) {
            let parsed_u64 = if let Some(n) = depth_val.as_u64() {
                n
            } else if let Some(s) = depth_val.as_str() {
                s.trim()
                    .parse::<u64>()
                    .map_err(|_| format!("invalid VC-3 bit_depth {depth_val}"))?
            } else {
                return Err(format!("invalid VC-3 bit_depth {depth_val}"));
            };
            out.bit_depth = u8::try_from(parsed_u64)
                .map_err(|_| format!("VC-3 bit_depth {parsed_u64} is out of range for u8"))?;
        }
        if let Some(val) = input.get("chroma").filter(|v| !v.is_null()) {
            let text = val
                .as_str()
                .ok_or_else(|| format!("invalid VC-3 chroma {val}: expected string"))?;
            out.chroma = Vc3Chroma::from_label(text)
                .ok_or_else(|| format!("unknown VC-3 chroma sampling {text:?}"))?;
        }
        if let Some(val) = input.get("alpha").filter(|v| !v.is_null()) {
            out.alpha = parse_json_bool(val, "alpha")?;
        }
        if let Some(depth_val) = input.get("alpha_bit_depth").filter(|v| !v.is_null()) {
            let parsed_u64 = if let Some(n) = depth_val.as_u64() {
                n
            } else if let Some(s) = depth_val.as_str() {
                s.trim()
                    .parse::<u64>()
                    .map_err(|_| format!("invalid VC-3 alpha_bit_depth {depth_val}"))?
            } else {
                return Err(format!("invalid VC-3 alpha_bit_depth {depth_val}"));
            };
            let d = u8::try_from(parsed_u64)
                .map_err(|_| format!("VC-3 alpha_bit_depth {parsed_u64} is out of range for u8"))?;
            out.alpha_bit_depth = (d > 0).then_some(d);
        }
        if let Some(val) = input.get("lossless_alpha").filter(|v| !v.is_null()) {
            out.lossless_alpha = parse_json_bool(val, "lossless_alpha")?;
        }
        if let Some(val) = input.get("interlaced").filter(|v| !v.is_null()) {
            out.interlaced = parse_json_bool(val, "interlaced")?;
        }
        if let Some(val) = input.get("frame_rate").filter(|v| !v.is_null()) {
            if let Some(rate) = val.as_array() {
                if rate.len() != 2 {
                    return Err(format!(
                        "invalid VC-3 frame_rate {val}: expected [numerator, denominator]"
                    ));
                }
                let num = parse_json_u32(&rate[0], "frame_rate numerator")?;
                let den = parse_json_u32(&rate[1], "frame_rate denominator")?;
                out.frame_rate = (num, den);
            } else {
                out.frame_rate.0 = parse_json_u32(val, "frame_rate")?;
            }
        }
        if let Some(val) = input.get("frame_rate_denominator").filter(|v| !v.is_null()) {
            out.frame_rate.1 = parse_json_u32(val, "frame_rate_denominator")?;
        }
        if let Some(val) = input.get("quantisation_scale").filter(|v| !v.is_null()) {
            let scale = parse_json_u16(val, "quantisation_scale")?;
            if i32::from(scale) > MAX_QUANTISER {
                return Err(format!(
                    "VC-3 quantisation_scale {scale} exceeds maximum {MAX_QUANTISER}"
                ));
            }
            out.quantisation_scale = (scale > 0).then_some(scale);
        }
        if let Some(val) = input.get("intra_quantisation_bias").filter(|v| !v.is_null()) {
            out.intra_quantisation_bias = parse_json_i32(val, "intra_quantisation_bias")?;
        }
        if let Some(val) = input.get("slice_count").filter(|v| !v.is_null()) {
            out.slice_count = parse_json_usize(val, "slice_count")?;
        }
        if let Some(val) = input.get("workers").filter(|v| !v.is_null()) {
            out.workers = parse_json_usize(val, "workers")?;
        }
        if let Some(val) = input.get("rate_control").filter(|v| !v.is_null()) {
            out.rate_control = parse_json_bool(val, "rate_control")?;
        }
        if let Some(val) = input.get("max_slice_bytes").filter(|v| !v.is_null()) {
            out.max_slice_bytes = parse_json_u32(val, "max_slice_bytes")?;
        }
        if let Some(val) = input.get("color_primaries") {
            out.color_primaries = parse_vc3_color_primaries(val)?;
        }
        if let Some(val) = input.get("color_transfer") {
            out.color_transfer = parse_vc3_color_transfer(val)?;
        }
        if let Some(val) = input.get("color_matrix") {
            out.color_matrix = parse_vc3_color_matrix(val)?;
        }
        if let Some(val) = input.get("full_range").filter(|v| !v.is_null()) {
            if let Some(b) = val.as_bool() {
                out.full_range = Some(b);
            } else if let Some(s) = val.as_str() {
                match s.trim().to_ascii_lowercase().as_str() {
                    "" | "auto" | "unspecified" => out.full_range = None,
                    "full" | "pc" | "true" | "1" => out.full_range = Some(true),
                    "limited" | "tv" | "narrow" | "legal" | "false" | "0" => {
                        out.full_range = Some(false)
                    }
                    _ => return Err(format!("invalid VC-3 full_range {val}")),
                }
            } else {
                return Err(format!("invalid VC-3 full_range {val}: expected boolean or auto|limited|full"));
            }
        }
        if let Some(val) = input.get("profile").filter(|v| !v.is_null()) {
            let profile = val
                .as_str()
                .ok_or_else(|| format!("invalid VC-3 profile {val}: expected string"))?;
            if !profile.trim().is_empty() {
                let spec = vc3_profile_by_name(profile)
                    .ok_or_else(|| format!("unknown VC-3 profile {profile:?}"))?;
                out.family = spec.family;
                out.width = u32::from(spec.width);
                out.height = u32::from(spec.height);
                out.bitrate_mbps = spec.bitrate_mbps;
                out.bit_depth = spec.bit_depth;
                out.chroma = spec.chroma;
                out.alpha = spec.alpha;
                out.interlaced = spec.interlaced;
                out.profile_tier = Some(spec.name);
            }
        }
        out.validate()?;
        Ok(out)
    }

    pub fn published_point(&self) -> Option<Vc3ProfileSpec> {
        published_vc3_profiles_ref()
            .iter()
            .find(|spec| {
                spec.family == self.family
                    && spec.cid == self.selected_cid()
                    && spec.bit_depth == self.bit_depth
                    && spec.chroma == self.chroma
                    && spec.alpha == self.alpha
                    && spec.interlaced == self.interlaced
                    && u32::from(spec.width) == self.width
                    && u32::from(spec.height) == self.height
                    && spec.bitrate_mbps == self.bitrate_mbps
            })
            .cloned()
    }

    /// Effective alpha sample precision in bits (defaults to `self.bit_depth` when unspecified).
    pub fn effective_alpha_bit_depth(&self) -> u8 {
        self.alpha_bit_depth.unwrap_or(self.bit_depth)
    }

    pub fn to_json(&self) -> Value {
        let mut out = json!({
            "family": self.family.label(),
            "effective_family": self.effective_family().label(),
            "cid": self.selected_cid(),
            "width": self.width,
            "height": self.height,
            "bitrate_mbps": self.bitrate_mbps,
            "bit_depth": self.bit_depth,
            "wire_bit_depth": self.wire_bit_depth(),
            "chroma": self.chroma.label(),
            "alpha": self.alpha,
            "alpha_bit_depth": self.alpha.then_some(self.effective_alpha_bit_depth()),
            "lossless_alpha": self.lossless_alpha,
            "interlaced": self.interlaced,
            "frame_rate": [self.frame_rate.0, self.frame_rate.1],
            "quantisation_scale": self.quantisation_scale,
            "intra_quantisation_bias": self.intra_quantisation_bias,
            "slice_count": self.effective_slice_count(),
            "slice_bands": self.coding_unit_slice_bands().len(),
            "workers": self.effective_workers(),
            "resource_mode": crate::memory_budget::shared_mode().key(),
            "rate_control": self.rate_control,
            "max_slice_bytes": self.max_slice_bytes,
            "color_primaries": self.color_primaries,
            "color_transfer": self.color_transfer,
            "color_matrix": self.color_matrix,
            "full_range": self.full_range,
        });
        if let Some(spec) = self.published_point() {
            out["profile"] = Value::String(spec.name);
        }
        out
    }

    /// Effective SMPTE VC-3 family corresponding to [`Self::selected_cid`].
    pub fn effective_family(&self) -> Vc3Family {
        vc3_family_for_cid(self.selected_cid())
    }

    /// Select the interoperable SMPTE ST 2019-1 Compression ID (CID) for these settings.
    pub fn selected_cid(&self) -> u32 {
        if self.chroma.is_wire_444() {
            return 1270;
        }
        // Interlaced HD profiles (SMPTE ST 2019-1 Table C.1: field-coded 1080i;
        // SMPTE ST 2019-1:2023 extends ALP=1 alpha support to HD CIDs 1235-1260).
        if self.interlaced {
            if self.width == 1920 && self.height == 1080 {
                if self.bit_depth >= 9 {
                    return 1241;
                }
                if self.bitrate_mbps <= 150 {
                    return 1242;
                }
                return 1243;
            }
            if self.width == 1440 && self.height == 1080 && self.bit_depth == 8 {
                return 1244;
            }
        }
        if self.family == Vc3Family::Hd && !self.interlaced {
            if self.width == 1920 && self.height == 1080 {
                if self.bit_depth >= 9 {
                    return 1235;
                }
                if self.bitrate_mbps <= 50 {
                    return 1253;
                }
                if self.bitrate_mbps <= 150 {
                    return 1237;
                }
                return 1238;
            }
            if self.width == 1280 && self.height == 720 {
                if self.bit_depth >= 9 {
                    return 1250;
                }
                if self.bitrate_mbps <= 150 {
                    return 1252;
                }
                return 1251;
            }
        }
        if self.bit_depth >= 9 {
            return 1271;
        }
        // Per ST 2019-1 Section 7.2.2, ALP=1 is permitted on CIDs 1270, 1271, 1272, 1273 (not 1274).
        if self.alpha {
            if let Some(tier) = &self.profile_tier {
                if tier.contains("_sq") || tier.contains("_lb") {
                    return 1273;
                }
                if tier.contains("_hq") {
                    return 1272;
                }
            }
            return if self.bitrate_mbps <= 120 { 1273 } else { 1272 };
        }
        if let Some(tier) = &self.profile_tier {
            if tier.contains("_lb") {
                return 1274;
            }
            if tier.contains("_sq") {
                return 1273;
            }
            if tier.contains("_hq") {
                return 1272;
            }
        }
        if self.bitrate_mbps <= 60 {
            1274
        } else if self.bitrate_mbps <= 120 {
            1273
        } else {
            1272
        }
    }

    /// Wire bit depth coded into the SMPTE VC-3 header (`8`, `10`, or `12`).
    pub fn wire_bit_depth(&self) -> u8 {
        let cid = self.selected_cid();
        if cid == 1270 || cid == 1271 {
            if self.bit_depth >= 11 {
                12
            } else {
                10
            }
        } else if matches!(cid, 1235 | 1241 | 1250 | 1256) {
            10
        } else {
            8
        }
    }

    /// Neutral profile label describing these settings.
    pub fn profile_name(&self) -> String {
        if let Some(spec) = self.published_point() {
            return spec.name;
        }
        let stem = match self.selected_cid() {
            1235 | 1250 | 1241 => "vc3_hd_10bit",
            1237 | 1238 | 1242 | 1243 | 1244 | 1251 | 1252 | 1253 => "vc3_hd",
            1270 if self.bit_depth >= 12 => "vc3_hr_444_12bit",
            1270 => "vc3_hr_444",
            1271 => "vc3_hr_hqx",
            1272 => "vc3_hr_hq",
            1273 => "vc3_hr_sq",
            _ => "vc3_hr_lb",
        };
        let scan_suffix = if self.interlaced { "i" } else { "" };
        format!(
            "{stem}_{}x{}{scan_suffix}_{}M",
            self.width, self.height, self.bitrate_mbps
        )
    }

    /// Validate all operational bounds.
    ///
    /// Full raster range is 2x2 through 16384x16384 with chroma-specific parity
    /// rules (4:2:2 constrains width to a multiple of 2; 4:2:0 constrains both
    /// width and height to multiples of 2; 4:4:4 and RGB allow odd progressive
    /// dimensions) and 8..=16-bit I/O (including independent alpha bit depth)
    /// per ST 2019-1:2026 / Avid DNx FAQ.
    pub fn validate(&self) -> R<()> {
        if self.width < MIN_VC3_DIMENSION || self.height < MIN_VC3_DIMENSION {
            return Err(format!(
                "VC-3 needs at least {MIN_VC3_DIMENSION}x{MIN_VC3_DIMENSION} samples, got {}x{}",
                self.width, self.height
            ));
        }
        if self.width > MAX_VC3_DIMENSION || self.height > MAX_VC3_DIMENSION {
            return Err(format!(
                "VC-3 raster {}x{} exceeds the {}x{} maximum (ST 2019-1:2026 (Avid DNx FAQ))",
                self.width, self.height, MAX_VC3_DIMENSION, MAX_VC3_DIMENSION
            ));
        }
        if self.chroma.horizontal_divisor() > 1 && self.width % 2 != 0 {
            return Err(format!(
                "VC-3 {} requires an even width (ST 2019-1:2026 / Avid DNx FAQ), got {}x{}",
                self.chroma.label(),
                self.width,
                self.height
            ));
        }
        if self.chroma.vertical_divisor() > 1 && self.height % 2 != 0 {
            return Err(format!(
                "VC-3 {} requires an even height (ST 2019-1:2026 / Avid DNx FAQ), got {}x{}",
                self.chroma.label(),
                self.width,
                self.height
            ));
        }
        if self.interlaced && (self.height < 4 || self.height % 2 != 0) {
            return Err(format!(
                "interlaced VC-3 needs an even height of at least 4 lines (2 per field), got {}x{}",
                self.width, self.height
            ));
        }
        if self.interlaced && self.chroma == Vc3Chroma::Yuv420 && self.height % 4 != 0 {
            return Err(format!(
                "interlaced 4:2:0 VC-3 requires height divisible by 4, got {}x{}",
                self.width, self.height
            ));
        }
        if !vc3_depths(self.family).contains(&self.bit_depth) {
            return Err(format!(
                "{} carries {}-bit samples; supported depths are {MIN_VC3_BIT_DEPTH}..={MAX_VC3_BIT_DEPTH} (ST 2019-1:2026 / Avid DNx FAQ)",
                self.family.label(),
                self.bit_depth,
            ));
        }
        if let Some(alpha_depth) = self.alpha_bit_depth {
            if !(MIN_VC3_BIT_DEPTH..=MAX_VC3_BIT_DEPTH).contains(&alpha_depth) {
                return Err(format!(
                    "VC-3 alpha_bit_depth {alpha_depth} is outside the supported {MIN_VC3_BIT_DEPTH}..={MAX_VC3_BIT_DEPTH}-bit range (ST 2019-1:2026 / Avid DNx FAQ)"
                ));
            }
        }
        if self.lossless_alpha && !self.alpha {
            return Err("VC-3 lossless_alpha=true requires alpha=true".into());
        }
        if self.family == Vc3Family::Hd && self.chroma.is_wire_444() {
            return Err("vc3_hd supports 4:2:2 / 4:2:0 only; use vc3_hr for 4:4:4 or RGB".into());
        }
        if self.interlaced && self.alpha && !matches!(self.selected_cid(), 1241 | 1242 | 1243 | 1244) {
            return Err(format!(
                "interlaced VC-3 with alpha requires an interlaced HD CID (1080i 4:2:2/4:2:0: CIDs 1241-1244); {}x{} {}-bit {} would select progressive CID {}",
                self.width,
                self.height,
                self.bit_depth,
                self.chroma.label(),
                self.selected_cid()
            ));
        }
        if self.bitrate_mbps == 0 {
            return Err("the target bit rate cannot be zero".into());
        }
        if self.frame_rate.0 == 0 {
            return Err("the frame rate numerator cannot be zero".into());
        }
        if self.frame_rate.1 == 0 {
            return Err("the frame rate denominator cannot be zero".into());
        }
        if let Some(scale) = self.quantisation_scale {
            if i32::from(scale) > MAX_QUANTISER {
                return Err(format!(
                    "VC-3 quantisation_scale {scale} exceeds 11-bit QSCALE maximum {MAX_QUANTISER} (SMPTE ST 2019-1 Section 7.3.1)"
                ));
            }
        }
        Ok(())
    }

    /// Explicit user-requested worker count from `settings.workers` or the global
    /// `compute.parallel_encodes` setting, honored without clamping per R16.
    pub fn explicit_workers(&self) -> Option<usize> {
        if self.workers > 0 {
            Some(self.workers)
        } else {
            crate::memory_budget::shared_parallel_encodes().map(|n| n.max(1))
        }
    }

    /// Effective parallel worker count: honors explicit requests verbatim without
    /// clamping, otherwise scales with the active R16 resource mode (half cores
    /// in Standard, all usable cores in Performance and YOLO).
    pub fn effective_workers(&self) -> usize {
        if let Some(requested) = self.explicit_workers() {
            return requested;
        }
        crate::memory_budget::auto_parallel_encodes(
            crate::memory_budget::shared_mode(),
            crate::memory_budget::host_cpu_cores(),
        )
    }

    /// Effective row-band slice count: honors an explicit positive `slice_count`,
    /// otherwise scales automatically to `effective_workers()` so YOLO expands
    /// default row bands across all usable CPU cores on eligible frames.
    pub fn effective_slice_count(&self) -> usize {
        if self.slice_count > 0 {
            self.slice_count
        } else {
            self.effective_workers()
        }
    }

    /// SMPTE ST 2019-1 fixed frame size in bytes for the selected CID, raster, and alpha mode.
    pub fn smpte_frame_bytes(&self) -> usize {
        smpte_frame_size_for_cid_with_alpha(
            self.selected_cid(),
            self.width as usize,
            self.height as usize,
            self.alpha,
        )
    }

    /// Row-band slice groupings (16-line macroblock row boundaries) for the full frame height.
    pub fn slice_bands(&self) -> Vec<(usize, usize)> {
        slice_bands_for_height(self.height as usize, self.effective_slice_count())
    }

    /// Row-band slice groupings for one coding unit (field height when interlaced,
    /// full frame height when progressive).
    pub fn coding_unit_slice_bands(&self) -> Vec<(usize, usize)> {
        let unit_height = if self.interlaced {
            (self.height as usize) / 2
        } else {
            self.height as usize
        };
        slice_bands_for_height(unit_height, self.effective_slice_count())
    }
}

/// Partition `unit_height` picture lines into `slice_count` contiguous
/// 16-line macroblock row-band slices (`(start_line, end_line)`).
pub fn slice_bands_for_height(unit_height: usize, slice_count: usize) -> Vec<(usize, usize)> {
    let mb_h = unit_height.div_ceil(16).max(1);
    let bands = slice_count.clamp(1, mb_h);
    let mut out = Vec::with_capacity(bands);
    for idx in 0..bands {
        let start_row = (idx * mb_h) / bands;
        let end_row = ((idx + 1) * mb_h) / bands;
        if end_row > start_row {
            let start_y = start_row * 16;
            let end_y = (end_row * 16).min(unit_height);
            out.push((start_y, end_y));
        }
    }
    if out.is_empty() {
        out.push((0, unit_height));
    }
    out
}

/// Effective SMPTE VC-3 profile family for a Compression ID (`Hr` for RI CIDs 1270..=1274, `Hd` otherwise).
pub fn vc3_family_for_cid(cid: u32) -> Vc3Family {
    if (1270..=1274).contains(&cid) {
        Vc3Family::Hr
    } else {
        Vc3Family::Hd
    }
}

/// Normative SMPTE ST 2019-1 Section 7.2.1 Header Version Number (`HVN`) for a CID.
fn hvn_for_cid(cid: u32) -> u8 {
    if (1270..=1274).contains(&cid) {
        0x03
    } else if matches!(cid, 1256 | 1258 | 1259 | 1260) {
        0x02
    } else {
        0x01
    }
}

/// Compute RI compressed size per SMPTE ST 2019-1 Section 7.1 Equation (7.1):
/// `C = round_4096((1 + f_A) * C0 * N_T / M_T)` with reference 1080p macroblock
/// count `M_T = 120 * 68 = 8160`, 4096-byte alignment, and 8192-byte minimum
/// compressed coding-unit size (`Table 15` / Section 7.1).
fn smpte_ri_size(cid: u32, width: usize, height: usize, alpha: bool) -> usize {
    let f1080: u64 = match cid {
        1274 => 188_416,
        1273 => 606_208,
        1272 | 1271 => 917_504,
        1270 => 1_835_008,
        _ => 917_504,
    };
    let mb_w = width.div_ceil(16) as u64;
    let mb_h = height.div_ceil(16) as u64;
    let mbs = mb_w.saturating_mul(mb_h);
    let scaled = if alpha {
        // (1 + f_A) * C0 * N_T / M_T with f_A = 0.5 -> (3/2) * C0 * N_T / 8160.
        mbs.saturating_mul(f1080).saturating_mul(3) / (8160 * 2)
    } else {
        mbs.saturating_mul(f1080) / 8160
    };
    let rounded = ((scaled + 2048) / 4096) * 4096;
    rounded.max(8192) as usize
}

/// Exact SMPTE ST 2019-1 frame size in bytes for `(cid, width, height)` (without alpha).
pub fn smpte_frame_size_for_cid(cid: u32, width: usize, height: usize) -> usize {
    smpte_frame_size_for_cid_with_alpha(cid, width, height, false)
}

/// Exact SMPTE ST 2019-1 frame size in bytes for `(cid, width, height, alpha)`.
pub fn smpte_frame_size_for_cid_with_alpha(
    cid: u32,
    width: usize,
    height: usize,
    alpha: bool,
) -> usize {
    let scale_hd_alpha = |base: usize| if alpha { (base * 3) / 2 } else { base };
    match cid {
        1235 | 1238 | 1241 | 1243 => scale_hd_alpha(917_504),
        1237 | 1242 | 1244 => scale_hd_alpha(606_208),
        1253 => scale_hd_alpha(188_416),
        1250 | 1251 => scale_hd_alpha(458_752),
        1252 => scale_hd_alpha(303_104),
        1256 => scale_hd_alpha(1_835_008),
        1258 => scale_hd_alpha(212_992),
        1259 | 1260 => scale_hd_alpha(417_792),
        1270..=1274 => smpte_ri_size(cid, width, height, alpha),
        _ => {
            let mb_w = width.div_ceil(16);
            let mb_h = height.div_ceil(16);
            let mult = if alpha { 168 } else { 112 };
            (((mb_w * mb_h * mult) + 2048) / 4096 * 4096).max(8192)
        }
    }
}

/// Exact SMPTE ST 2019-1 coding unit size in bytes (one field for field-coded interlaced,
/// or one full frame for progressive / frame-coded streams).
fn smpte_coding_unit_size(
    cid: u32,
    width: usize,
    unit_height: usize,
    alpha: bool,
    field_coded: bool,
) -> usize {
    let scale_hd_alpha = |base: usize| if alpha { (base * 3) / 2 } else { base };
    match cid {
        1241 | 1243 => scale_hd_alpha(458_752),
        1242 | 1244 => scale_hd_alpha(303_104),
        1235 | 1238 => scale_hd_alpha(917_504),
        1237 => scale_hd_alpha(606_208),
        1253 => scale_hd_alpha(188_416),
        1250 | 1251 => scale_hd_alpha(458_752),
        1252 => scale_hd_alpha(303_104),
        1256 => scale_hd_alpha(1_835_008),
        1258 => scale_hd_alpha(212_992),
        1259 | 1260 => scale_hd_alpha(417_792),
        1270..=1274 => smpte_ri_size(cid, width, unit_height, alpha),
        _ => {
            let full = smpte_frame_size_for_cid_with_alpha(
                cid,
                width,
                if field_coded { unit_height * 2 } else { unit_height },
                alpha,
            );
            if field_coded {
                (full / 2).next_multiple_of(4096).max(8192)
            } else {
                full
            }
        }
    }
}

/// One picture handed to the encoder.
#[derive(Debug, Clone)]
pub struct Vc3Picture {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    /// Optional independent alpha sample precision in bits (`None` = match `bit_depth`).
    pub alpha_bit_depth: Option<u8>,
    pub luma: Vec<u16>,
    pub cb: Vec<u16>,
    pub cr: Vec<u16>,
    pub alpha: Option<Vec<u16>>,
}

impl Vc3Picture {
    pub fn new(
        width: u32,
        height: u32,
        bit_depth: u8,
        luma: Vec<u16>,
        cb: Vec<u16>,
        cr: Vec<u16>,
        alpha: Option<Vec<u16>>,
    ) -> Self {
        Self {
            width,
            height,
            bit_depth,
            alpha_bit_depth: None,
            luma,
            cb,
            cr,
            alpha,
        }
    }

    /// Attach an independent alpha bit depth (`8..=16`) to this picture.
    pub fn with_alpha_bit_depth(mut self, alpha_bit_depth: u8) -> Self {
        self.alpha_bit_depth = Some(alpha_bit_depth);
        self
    }

    /// Effective alpha sample precision in bits (defaults to `self.bit_depth`).
    pub fn effective_alpha_bit_depth(&self) -> u8 {
        self.alpha_bit_depth.unwrap_or(self.bit_depth)
    }

    pub fn uniform(width: u32, height: u32, bit_depth: u8, chroma: Vc3Chroma, alpha: bool) -> Self {
        let mid = (1u32 << (bit_depth - 1)) as u16;
        let cw = (width as usize) / chroma.horizontal_divisor();
        let ch = (height as usize) / chroma.vertical_divisor();
        let alpha_val = ((1u32 << bit_depth) - 1) as u16;
        Self {
            width,
            height,
            bit_depth,
            alpha_bit_depth: None,
            luma: vec![mid; (width * height) as usize],
            cb: vec![mid; cw * ch],
            cr: vec![mid; cw * ch],
            alpha: alpha.then(|| vec![alpha_val; (width * height) as usize]),
        }
    }

    /// Uniform picture with an independent alpha bit depth (`8..=16`).
    pub fn uniform_with_alpha_depth(
        width: u32,
        height: u32,
        bit_depth: u8,
        alpha_bit_depth: u8,
        chroma: Vc3Chroma,
    ) -> Self {
        let mid = (1u32 << (bit_depth - 1)) as u16;
        let cw = (width as usize) / chroma.horizontal_divisor();
        let ch = (height as usize) / chroma.vertical_divisor();
        let alpha_val = ((1u32 << alpha_bit_depth) - 1) as u16;
        Self {
            width,
            height,
            bit_depth,
            alpha_bit_depth: Some(alpha_bit_depth),
            luma: vec![mid; (width * height) as usize],
            cb: vec![mid; cw * ch],
            cr: vec![mid; cw * ch],
            alpha: Some(vec![alpha_val; (width * height) as usize]),
        }
    }
}

/// Metadata reported for one encoded or probed VC-3 frame.
#[derive(Debug, Clone)]
pub struct Vc3FrameInfo {
    pub family: Vc3Family,
    pub cid: u32,
    pub profile: String,
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub chroma: Vc3Chroma,
    pub alpha: bool,
    pub alpha_bit_depth: Option<u8>,
    pub lossless_alpha: bool,
    pub interlaced: bool,
    pub frame_number: u32,
    pub quantisation_scale: u16,
    pub slice_count: usize,
    pub bytes: usize,
    pub wire_bit_depth: u8,
    pub frame_rate: Option<(u32, u32)>,
    pub target_bitrate_mbps: Option<u32>,
    pub achieved_bitrate_mbps: Option<f64>,
    pub color_primaries: Option<u8>,
    pub color_transfer: Option<u8>,
    pub color_matrix: Option<u8>,
    pub full_range: Option<bool>,
}

impl Vc3FrameInfo {
    /// An elementary header carries neither the presentation clock nor the encoder target.
    pub fn set_frame_rate(&mut self, rate: Option<(u32, u32)>) {
        self.frame_rate = rate.filter(|&(n, d)| n != 0 && d != 0);
        self.achieved_bitrate_mbps = self.frame_rate.map(|(n, d)| {
            self.bytes as f64 * 8.0 * f64::from(n) / f64::from(d) / 1_000_000.0
        });
    }

    /// Resolve ISO/IEC 23091-2 (CICP) colourimetry `(primaries, transfer, matrix, full_range)`
    /// from qualifying container tags and bitstream header signalling (`CLV` / CICP tags / RGB matrix),
    /// falling back to BT.709 only for fields left unspecified by both.
    pub fn resolved_color_tags(
        &self,
        container: Option<(u16, u16, u16, bool)>,
    ) -> (u16, u16, u16, bool) {
        let primaries = container
            .map(|(p, _, _, _)| p)
            .filter(|&p| p != 0 && p != 2)
            .or_else(|| self.color_primaries.map(u16::from))
            .unwrap_or(1);
        let transfer = container
            .map(|(_, t, _, _)| t)
            .filter(|&t| t != 0 && t != 2)
            .or_else(|| self.color_transfer.map(u16::from))
            .unwrap_or(1);
        let matrix = container
            .map(|(_, _, m, _)| m)
            .filter(|&m| m != 2)
            .or_else(|| self.color_matrix.map(u16::from))
            .unwrap_or_else(|| if self.chroma == Vc3Chroma::Rgb { 0 } else { 1 });
        let full_range = container
            .map(|(_, _, _, f)| f)
            .or(self.full_range)
            .unwrap_or(self.chroma == Vc3Chroma::Rgb);
        (primaries, transfer, matrix, full_range)
    }

    pub fn to_json(&self) -> Value {
        json!({
            "family": self.family.label(),
            "cid": self.cid,
            "profile": self.profile,
            "width": self.width,
            "height": self.height,
            "bit_depth": self.bit_depth,
            "chroma": self.chroma.label(),
            "alpha": self.alpha,
            "alpha_bit_depth": self.alpha_bit_depth,
            "lossless_alpha": self.lossless_alpha,
            "interlaced": self.interlaced,
            "frame_number": self.frame_number,
            "quantisation_scale": self.quantisation_scale,
            "slice_count": self.slice_count,
            "bytes": self.bytes,
            "wire_bit_depth": self.wire_bit_depth,
            "frame_rate": self.frame_rate,
            "target_bitrate_mbps": self.target_bitrate_mbps,
            "achieved_bitrate_mbps": self.achieved_bitrate_mbps.map(|rate| (rate * 1000.0).round() / 1000.0),
            "color_primaries": self.color_primaries,
            "color_transfer": self.color_transfer,
            "color_matrix": self.color_matrix,
            "full_range": self.full_range,
        })
    }
}

/// One encoded SMPTE VC-3 frame and its metadata.
#[derive(Debug, Clone)]
pub struct Vc3EncodedFrame {
    pub bytes: Vec<u8>,
    pub info: Vc3FrameInfo,
}

/// One decoded SMPTE VC-3 frame.
#[derive(Debug, Clone)]
pub struct DecodedVc3Frame {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub cid: u32,
    pub chroma: Vc3Chroma,
    pub alpha: bool,
    pub alpha_bit_depth: Option<u8>,
    pub lossless_alpha: bool,
    pub interlaced: bool,
    pub family: Vc3Family,
    pub frame_number: u32,
    pub quantisation_scale: u16,
    pub luma: Vec<u16>,
    pub cb: Vec<u16>,
    pub cr: Vec<u16>,
    pub alpha_plane: Option<Vec<u16>>,
    pub color_primaries: Option<u8>,
    pub color_transfer: Option<u8>,
    pub color_matrix: Option<u8>,
    pub full_range: Option<bool>,
    pub workers_used: usize,
}

impl DecodedVc3Frame {
    /// Peak signal-to-noise ratio of one component against a reference, in dB.
    pub fn psnr(&self, reference: &[u16], component: Vc3PlaneComponent) -> f64 {
        let (samples, depth) = match component {
            Vc3PlaneComponent::Luma => (&self.luma, self.bit_depth),
            Vc3PlaneComponent::Cb => (&self.cb, self.bit_depth),
            Vc3PlaneComponent::Cr => (&self.cr, self.bit_depth),
            Vc3PlaneComponent::Alpha => match &self.alpha_plane {
                Some(plane) => (plane, self.alpha_bit_depth.unwrap_or(self.bit_depth)),
                None => return f64::INFINITY,
            },
        };
        let count = samples.len().min(reference.len());
        if count == 0 {
            return f64::INFINITY;
        }
        let mut error = 0.0f64;
        for index in 0..count {
            let diff = f64::from(i32::from(samples[index]) - i32::from(reference[index]));
            error += diff * diff;
        }
        let mean = error / count as f64;
        if mean <= 0.0 {
            return f64::INFINITY;
        }
        let peak = (1u64 << depth) - 1;
        10.0 * (((peak as f64) * (peak as f64)) / mean).log10()
    }
}

/// Plane component selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vc3PlaneComponent {
    Luma,
    Cb,
    Cr,
    Alpha,
}

impl Vc3PlaneComponent {
    pub fn from_label(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "luma" | "y" | "g" | "green" => Some(Self::Luma),
            "cb" | "u" | "b" | "blue" => Some(Self::Cb),
            "cr" | "v" | "r" | "red" => Some(Self::Cr),
            "alpha" | "a" => Some(Self::Alpha),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// SMPTE ST 2019-1 Codebooks & Fast VLC Tables
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct CodebookSpec {
    dc_codes: &'static [u8],
    dc_bits: &'static [u8],
    ac_codes: &'static [u16],
    ac_bits: &'static [u8],
    ac_info: &'static [u8],
    run_codes: &'static [u16],
    run_bits: &'static [u8],
    run_values: &'static [u8],
    luma_weight: &'static [u8],
    chroma_weight: &'static [u8],
    index_bits: u8,
    eob_index: usize,
    level_bias: i32,
    level_shift: u32,
}

fn codebooks_for_cid(cid: u32, wire_bit_depth: u8) -> R<CodebookSpec> {
    match cid {
        1241 => Ok(CodebookSpec {
            dc_codes: &tables::DC_CODES_10BIT,
            dc_bits: &tables::DC_BITS_10BIT,
            ac_codes: &tables::AC_CODES_HQX,
            ac_bits: &tables::AC_BITS_HQX,
            ac_info: &tables::AC_INFO_HQX,
            run_codes: &tables::RUN_CODES_HQX,
            run_bits: &tables::RUN_BITS_HQX,
            run_values: &tables::RUN_VALUES_HQX,
            luma_weight: &tables::LUMA_WEIGHT_1241,
            chroma_weight: &tables::CHROMA_WEIGHT_1241,
            index_bits: 6,
            eob_index: 4,
            level_bias: 8,
            level_shift: 4,
        }),
        1242 => Ok(CodebookSpec {
            dc_codes: &tables::DC_CODES_8BIT,
            dc_bits: &tables::DC_BITS_8BIT,
            ac_codes: &tables::AC_CODES_LB,
            ac_bits: &tables::AC_BITS_LB,
            ac_info: &tables::AC_INFO_LB,
            run_codes: &tables::RUN_CODES_LB,
            run_bits: &tables::RUN_BITS_LB,
            run_values: &tables::RUN_VALUES_LB,
            luma_weight: &tables::LUMA_WEIGHT_1242,
            chroma_weight: &tables::CHROMA_WEIGHT_1242,
            index_bits: 4,
            eob_index: 3,
            level_bias: 32,
            level_shift: 6,
        }),
        1243 => Ok(CodebookSpec {
            dc_codes: &tables::DC_CODES_8BIT,
            dc_bits: &tables::DC_BITS_8BIT,
            ac_codes: &tables::AC_CODES_HQ,
            ac_bits: &tables::AC_BITS_HQ,
            ac_info: &tables::AC_INFO_HQ,
            run_codes: &tables::RUN_CODES_HQ,
            run_bits: &tables::RUN_BITS_HQ,
            run_values: &tables::RUN_VALUES_HQ,
            luma_weight: &tables::LUMA_WEIGHT_1243,
            chroma_weight: &tables::CHROMA_WEIGHT_1243,
            index_bits: 4,
            eob_index: 4,
            level_bias: 32,
            level_shift: 6,
        }),
        1244 | 1260 => Ok(CodebookSpec {
            dc_codes: &tables::DC_CODES_8BIT,
            dc_bits: &tables::DC_BITS_8BIT,
            ac_codes: &tables::AC_CODES_LB,
            ac_bits: &tables::AC_BITS_LB,
            ac_info: &tables::AC_INFO_LB,
            run_codes: &tables::RUN_CODES_LB,
            run_bits: &tables::RUN_BITS_LB,
            run_values: &tables::RUN_VALUES_LB,
            luma_weight: &tables::LUMA_WEIGHT_1244,
            chroma_weight: &tables::CHROMA_WEIGHT_1244,
            index_bits: 4,
            eob_index: 3,
            level_bias: 32,
            level_shift: 6,
        }),
        1274 | 1273 | 1237 | 1252 | 1253 | 1258 | 1259 => Ok(CodebookSpec {
            dc_codes: &tables::DC_CODES_8BIT,
            dc_bits: &tables::DC_BITS_8BIT,
            ac_codes: &tables::AC_CODES_LB,
            ac_bits: &tables::AC_BITS_LB,
            ac_info: &tables::AC_INFO_LB,
            run_codes: &tables::RUN_CODES_LB,
            run_bits: &tables::RUN_BITS_LB,
            run_values: &tables::RUN_VALUES_LB,
            luma_weight: &tables::LUMA_WEIGHT_LB,
            chroma_weight: &tables::CHROMA_WEIGHT_LB,
            index_bits: 4,
            eob_index: 3,
            level_bias: 32,
            level_shift: 6,
        }),
        1272 | 1238 | 1251 => Ok(CodebookSpec {
            dc_codes: &tables::DC_CODES_8BIT,
            dc_bits: &tables::DC_BITS_8BIT,
            ac_codes: &tables::AC_CODES_HQ,
            ac_bits: &tables::AC_BITS_HQ,
            ac_info: &tables::AC_INFO_HQ,
            run_codes: &tables::RUN_CODES_HQ,
            run_bits: &tables::RUN_BITS_HQ,
            run_values: &tables::RUN_VALUES_HQ,
            luma_weight: &tables::LUMA_WEIGHT_HQ,
            chroma_weight: &tables::CHROMA_WEIGHT_HQ,
            index_bits: 4,
            eob_index: 4,
            level_bias: 32,
            level_shift: 6,
        }),
        1235 | 1250 => Ok(CodebookSpec {
            dc_codes: &tables::DC_CODES_10BIT,
            dc_bits: &tables::DC_BITS_10BIT,
            ac_codes: &tables::AC_CODES_HQX,
            ac_bits: &tables::AC_BITS_HQX,
            ac_info: &tables::AC_INFO_HQX,
            run_codes: &tables::RUN_CODES_HQX,
            run_bits: &tables::RUN_BITS_HQX,
            run_values: &tables::RUN_VALUES_HQX,
            luma_weight: &tables::LUMA_WEIGHT_HQX,
            chroma_weight: &tables::CHROMA_WEIGHT_HQX,
            index_bits: 6,
            eob_index: 4,
            level_bias: 8,
            level_shift: 4,
        }),
        1271 => Ok(CodebookSpec {
            dc_codes: &tables::DC_CODES_10BIT,
            dc_bits: &tables::DC_BITS_10BIT,
            ac_codes: &tables::AC_CODES_HQX,
            ac_bits: &tables::AC_BITS_HQX,
            ac_info: &tables::AC_INFO_HQX,
            run_codes: &tables::RUN_CODES_HQX,
            run_bits: &tables::RUN_BITS_HQX,
            run_values: &tables::RUN_VALUES_HQX,
            luma_weight: &tables::LUMA_WEIGHT_HQX,
            chroma_weight: &tables::CHROMA_WEIGHT_HQX,
            index_bits: 6,
            eob_index: 4,
            level_bias: if wire_bit_depth >= 12 { 8 } else { 32 },
            level_shift: if wire_bit_depth >= 12 { 4 } else { 6 },
        }),
        1270 | 1256 => Ok(CodebookSpec {
            dc_codes: &tables::DC_CODES_10BIT,
            dc_bits: &tables::DC_BITS_10BIT,
            ac_codes: &tables::AC_CODES_HQX,
            ac_bits: &tables::AC_BITS_HQX,
            ac_info: &tables::AC_INFO_HQX,
            run_codes: &tables::RUN_CODES_HQX,
            run_bits: &tables::RUN_BITS_HQX,
            run_values: &tables::RUN_VALUES_HQX,
            luma_weight: &tables::LUMA_WEIGHT_HQX,
            chroma_weight: &tables::LUMA_WEIGHT_HQX,
            index_bits: 6,
            eob_index: 4,
            level_bias: 32,
            level_shift: if wire_bit_depth >= 12 { 4 } else { 6 },
        }),
        other => Err(format!("unsupported SMPTE VC-3 compression ID {other}")),
    }
}

const BASE_LEVELS: [i32; 64] = {
    let mut levels = [0i32; 64];
    let mut i = 0;
    while i < 64 {
        levels[i] = 3 + 2 * i as i32;
        i += 1;
    }
    levels
};

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Fast prefix-code lookup table: 12-bit direct LUT + exact fallback for 13..16-bit codes.
struct FastVlc {
    /// Entry packs `(symbol << 5) | bit_len`, or `0` if code is > `FAST_VLC_BITS`.
    fast: Vec<u16>,
    /// Long codes (13..=16 bits): `(length, code, symbol)`.
    long: [Vec<(u32, u16)>; 4],
}

impl FastVlc {
    fn build(codes: &[u16], bits: &[u8]) -> Self {
        let mut fast = vec![0u16; FAST_VLC_SIZE];
        let mut long: [Vec<(u32, u16)>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for (sym, (&code, &len)) in codes.iter().zip(bits.iter()).enumerate() {
            let len_u32 = u32::from(len);
            if len_u32 == 0 {
                continue;
            }
            if len_u32 <= FAST_VLC_BITS {
                let shift = FAST_VLC_BITS - len_u32;
                let base = (usize::from(code)) << shift;
                let count = 1usize << shift;
                let packed = ((sym as u16) << 5) | u16::from(len);
                for slot in &mut fast[base..base + count] {
                    *slot = packed;
                }
            } else if len_u32 <= 16 {
                long[(len_u32 - FAST_VLC_BITS - 1) as usize].push((u32::from(code), sym as u16));
            }
        }
        Self { fast, long }
    }

    fn build_u8(codes: &[u8], bits: &[u8]) -> Self {
        let wide: Vec<u16> = codes.iter().map(|&c| u16::from(c)).collect();
        Self::build(&wide, bits)
    }
}

struct CompiledCodebooks {
    spec: CodebookSpec,
    /// Encoder index `[base_level_idx][flags]` -> AC symbol index.
    ac_encode: [[u16; 4]; 64],
    /// Encoder index `[gap]` -> Run symbol index.
    run_encode: [u8; 63],
    dc_vlc: FastVlc,
    ac_vlc: FastVlc,
    run_vlc: FastVlc,
}

impl CompiledCodebooks {
    fn new(spec: CodebookSpec) -> Self {
        let mut ac_encode = [[u16::MAX; 4]; 64];
        for (sym, pair) in spec.ac_info.chunks_exact(2).enumerate() {
            let level = i32::from(pair[0]);
            let flags = usize::from(pair[1]);
            if (3..=129).contains(&level) && (level - 3) % 2 == 0 && flags < 4 {
                let base = ((level - 3) / 2) as usize;
                if ac_encode[base][flags] == u16::MAX {
                    ac_encode[base][flags] = sym as u16;
                }
            }
        }
        let mut run_encode = [0u8; 63];
        for (sym, &val) in spec.run_values.iter().enumerate() {
            let v = usize::from(val);
            if v > 0 && v < 63 {
                run_encode[v] = sym as u8;
            }
        }
        Self {
            dc_vlc: FastVlc::build_u8(spec.dc_codes, spec.dc_bits),
            ac_vlc: FastVlc::build(spec.ac_codes, spec.ac_bits),
            run_vlc: FastVlc::build(spec.run_codes, spec.run_bits),
            spec,
            ac_encode,
            run_encode,
        }
    }
}

// ---------------------------------------------------------------------------
// Orthonormal 8x8 Type-II DCT / IDCT
// ---------------------------------------------------------------------------

fn cos_table() -> [[f64; 8]; 8] {
    let mut tab = [[0.0f64; 8]; 8];
    for (u, row) in tab.iter_mut().enumerate() {
        for (x, slot) in row.iter_mut().enumerate() {
            *slot = (((2 * x + 1) as f64) * (u as f64) * PI / 16.0).cos();
        }
    }
    tab
}

fn forward_dct(samples: &[f64; 64], cos: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut rows = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += samples[y * 8 + x] * cos[u][x];
            }
            rows[y * 8 + u] = if u == 0 { sum * FRAC_1_SQRT_2 } else { sum };
        }
    }
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += rows[y * 8 + u] * cos[v][y];
            }
            out[v * 8 + u] = if v == 0 {
                sum * FRAC_1_SQRT_2 * 0.25
            } else {
                sum * 0.25
            };
        }
    }
    out
}

fn inverse_dct(coeffs: &[f64; 64], cos: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut cols = [0.0f64; 64];
    for v in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                let term = coeffs[v * 8 + u] * cos[u][x];
                sum += if u == 0 { term * FRAC_1_SQRT_2 } else { term };
            }
            cols[v * 8 + x] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                let term = cols[v * 8 + x] * cos[v][y];
                sum += if v == 0 { term * FRAC_1_SQRT_2 } else { term };
            }
            out[y * 8 + x] = sum * 0.25;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Bitstream Reader & Writer
// ---------------------------------------------------------------------------

struct BitWriter {
    bytes: Vec<u8>,
    bit_buf: u64,
    bit_count: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(256),
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn put(&mut self, value: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        let mask = if bits == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << bits) - 1
        };
        self.bit_buf = (self.bit_buf << bits) | (u64::from(value) & mask);
        self.bit_count += bits;
        while self.bit_count >= 8 {
            self.bit_count -= 8;
            self.bytes.push((self.bit_buf >> self.bit_count) as u8);
        }
        if self.bit_count > 0 {
            self.bit_buf &= (1u64 << self.bit_count) - 1;
        } else {
            self.bit_buf = 0;
        }
    }

    fn finish_aligned4(mut self) -> Vec<u8> {
        if self.bit_count > 0 {
            self.bytes.push((self.bit_buf << (8 - self.bit_count)) as u8);
        }
        while self.bytes.len() % 4 != 0 {
            self.bytes.push(0);
        }
        self.bytes
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    total_bits: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            total_bits: bytes.len().saturating_mul(8),
        }
    }

    #[inline]
    fn get(&mut self, bits: u32) -> R<u32> {
        let count = bits as usize;
        if count == 0 {
            return Ok(0);
        }
        if self.pos + count > self.total_bits {
            return Err("SMPTE VC-3 bitstream truncated inside macroblock row".into());
        }
        let mut val = 0u32;
        for _ in 0..count {
            let byte = self.bytes[self.pos >> 3];
            let bit = (byte >> (7 - (self.pos & 7))) & 1;
            val = (val << 1) | u32::from(bit);
            self.pos += 1;
        }
        Ok(val)
    }

    #[inline]
    fn peek_up_to(&self, bits: u32) -> (u32, u32) {
        let avail = self.total_bits.saturating_sub(self.pos).min(bits as usize);
        let mut val = 0u32;
        for i in 0..avail {
            let p = self.pos + i;
            let byte = self.bytes[p >> 3];
            let bit = (byte >> (7 - (p & 7))) & 1;
            val = (val << 1) | u32::from(bit);
        }
        if avail < bits as usize {
            val <<= (bits as usize) - avail;
        }
        (val, avail as u32)
    }

    #[inline]
    fn read_vlc(&mut self, table: &FastVlc) -> R<usize> {
        let (peek12, avail) = self.peek_up_to(FAST_VLC_BITS);
        if avail == 0 {
            return Err("SMPTE VC-3 bitstream ended before VLC symbol".into());
        }
        let packed = table.fast[peek12 as usize];
        if packed != 0 {
            let len = u32::from(packed & 0x1F);
            if len > avail {
                return Err("SMPTE VC-3 bitstream truncated inside VLC code".into());
            }
            self.pos += len as usize;
            return Ok(usize::from(packed >> 5));
        }
        let mut code = self.get(FAST_VLC_BITS)?;
        for idx in 0..4 {
            code = (code << 1) | self.get(1)?;
            for &(c, sym) in &table.long[idx] {
                if c == code {
                    return Ok(usize::from(sym));
                }
            }
        }
        Err("invalid SMPTE VC-3 variable-length code".into())
    }
}

// ---------------------------------------------------------------------------
// Macroblock Block Layout (4:2:2 = 8 blocks, 4:4:4 = 12 blocks)
// ---------------------------------------------------------------------------

#[inline]
fn block_layout_422(block: usize) -> (usize, usize, usize) {
    match block {
        0 => (0, 0, 0),
        1 => (0, 8, 0),
        2 => (1, 0, 0),
        3 => (2, 0, 0),
        4 => (0, 0, 8),
        5 => (0, 8, 8),
        6 => (1, 0, 8),
        _ => (2, 0, 8),
    }
}

#[inline]
fn block_layout_444(block: usize) -> (usize, usize, usize) {
    match block {
        0 => (0, 0, 0),
        1 => (0, 8, 0),
        2 => (1, 0, 0),
        3 => (1, 8, 0),
        4 => (2, 0, 0),
        5 => (2, 8, 0),
        6 => (0, 0, 8),
        7 => (0, 8, 8),
        8 => (1, 0, 8),
        9 => (1, 8, 8),
        10 => (2, 0, 8),
        _ => (2, 8, 8),
    }
}

#[inline]
fn dc_start_for_wire_depth(wire_bit_depth: u8) -> i32 {
    if wire_bit_depth >= 10 {
        4096
    } else {
        1024
    }
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

/// Pure-Rust SMPTE ST 2019-1 (VC-3) intraframe encoder.
pub struct Vc3Encoder {
    settings: Vc3Settings,
    cos: [[f64; 8]; 8],
    frame_number: u32,
    frames: usize,
    bytes_written: u64,
    last_slice_bands: usize,
    last_workers_used: usize,
}

impl Vc3Encoder {
    pub fn new(settings: &Vc3Settings) -> R<Self> {
        settings.validate()?;
        Ok(Self {
            settings: settings.clone(),
            cos: cos_table(),
            frame_number: 0,
            frames: 0,
            bytes_written: 0,
            last_slice_bands: 0,
            last_workers_used: 0,
        })
    }

    pub fn settings(&self) -> &Vc3Settings {
        &self.settings
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Number of row-band slices executed for the most recently encoded coding unit.
    pub fn last_slice_bands(&self) -> usize {
        self.last_slice_bands
    }

    /// Number of parallel worker threads used for the most recently encoded coding unit.
    pub fn last_workers_used(&self) -> usize {
        self.last_workers_used
    }

    /// Encode one picture into a complete SMPTE ST 2019-1 VC-3 frame.
    pub fn encode_frame(&mut self, picture: &Vc3Picture) -> R<Vc3EncodedFrame> {
        self.encode_frame_with_cancel(picture, None)
    }

    pub fn encode_frame_with_cancel(
        &mut self, picture: &Vc3Picture, stop: Option<&AtomicBool>,
    ) -> R<Vc3EncodedFrame> {
        check_cancel(stop)?;
        let settings = &self.settings;
        settings.validate()?;
        if picture.width != settings.width || picture.height != settings.height {
            return Err(format!(
                "VC-3 picture is {}x{} but encoder is configured for {}x{}",
                picture.width, picture.height, settings.width, settings.height
            ));
        }
        if picture.bit_depth != settings.bit_depth {
            return Err(format!(
                "VC-3 picture carries {}-bit samples but encoder is configured for {}-bit",
                picture.bit_depth, settings.bit_depth
            ));
        }

        let width = settings.width as usize;
        let height = settings.height as usize;
        let expected_cw = width / settings.chroma.horizontal_divisor();
        let expected_ch = height / settings.chroma.vertical_divisor();
        if picture.luma.len() < width * height {
            return Err("VC-3 luma plane is truncated".into());
        }
        if picture.cb.len() < expected_cw * expected_ch || picture.cr.len() < expected_cw * expected_ch {
            return Err("VC-3 chroma planes are truncated".into());
        }
        if settings.alpha {
            let expected_alpha_depth = settings.effective_alpha_bit_depth();
            if picture.effective_alpha_bit_depth() != expected_alpha_depth {
                return Err(format!(
                    "VC-3 picture carries {}-bit alpha but encoder is configured for {}-bit alpha",
                    picture.effective_alpha_bit_depth(),
                    expected_alpha_depth
                ));
            }
            match &picture.alpha {
                Some(a) if a.len() >= width * height => {}
                Some(a) => {
                    return Err(format!(
                        "VC-3 alpha plane holds {} samples, expected {}",
                        a.len(),
                        width * height
                    ));
                }
                None => {
                    return Err("alpha=true requires an alpha plane on the input picture".into());
                }
            }
        }

        let cid = settings.selected_cid();
        let wire_depth = settings.wire_bit_depth();
        let alpha_depth = settings.effective_alpha_bit_depth();
        let is_444 = settings.chroma.is_wire_444();
        let mb_act_bit = u32::from(settings.chroma == Vc3Chroma::Yuv444);
        let wire_cw = if is_444 { width } else { width / 2 };

        // Include wire/field planes, padded row DCTs, VLC scratch, aligned payloads and
        // assembly. Retained input, mux tables and the public report have separate leases.
        let padded = (width.next_multiple_of(16) * height.next_multiple_of(16)) as u64;
        let _work = BudgetLease::reserve("VC-3 encoder",
            64 * 1024 + padded * 96 + settings.smpte_frame_bytes() as u64 * 3, false)?;

        // Keep all input bits through the forward transform. Convert to the standard
        // coefficient scale in floating point, before quantisation, never by truncating pixels.
        let to_wire = |samples: &[u16], src_depth: u8, dst_depth: u8| -> Vec<u16> {
            let shift = dst_depth.saturating_sub(src_depth);
            samples.iter().map(|&v| v << shift).collect()
        };

        let wire_y = to_wire(&picture.luma[..width * height], picture.bit_depth, wire_depth);
        let wire_cb_raw = to_wire(&picture.cb[..expected_cw * expected_ch], picture.bit_depth, wire_depth);
        let wire_cr_raw = to_wire(&picture.cr[..expected_cw * expected_ch], picture.bit_depth, wire_depth);

        let (wire_cb, wire_cr) = if expected_ch == height && expected_cw == wire_cw {
            (wire_cb_raw, wire_cr_raw)
        } else {
            (
                resample_u16_plane(&wire_cb_raw, expected_cw, expected_ch, wire_cw, height),
                resample_u16_plane(&wire_cr_raw, expected_cw, expected_ch, wire_cw, height),
            )
        };
        // Lossless RLE alpha (LLA=1) codes raw alpha_depth samples directly;
        // DCT alpha (LLA=0) scales alpha into wire_depth using alpha_depth independently.
        let wire_alpha = picture
            .alpha
            .as_ref()
            .filter(|_| settings.alpha)
            .map(|a| {
                if settings.lossless_alpha {
                    a[..width * height].to_vec()
                } else {
                    to_wire(&a[..width * height], alpha_depth, wire_depth)
                }
            });

        let spec = codebooks_for_cid(cid, wire_depth)?;
        let books = CompiledCodebooks::new(spec);

        let start_q = settings
            .quantisation_scale
            .filter(|&q| q > 0)
            .map(i32::from)
            .unwrap_or_else(|| default_start_q(cid, settings.bitrate_mbps));

        let (bytes, mean_q, slice_count, bands_used, workers_used) = if settings.interlaced {
            // SMPTE ST 2019-1 field encoding: split frame into two fields (even lines = Field 1,
            // odd lines = Field 2) and concatenate two complete coding units.
            let field_h = height / 2;
            let field_mb_h = field_h.div_ceil(16);
            let mut frame_bytes = Vec::with_capacity(
                smpte_coding_unit_size(cid, width, field_h, settings.alpha, true) * 2,
            );
            let mut q_accum = 0i64;
            let mut field_bands = 0usize;
            let mut field_workers = 0usize;
            for (field_idx, ffc) in [(0usize, 0x02u8), (1usize, 0x03u8)] {
                let fy = extract_field_plane(&wire_y, width, height, field_idx);
                let fcb = extract_field_plane(&wire_cb, wire_cw, height, field_idx);
                let fcr = extract_field_plane(&wire_cr, wire_cw, height, field_idx);
                let falpha = wire_alpha
                    .as_deref()
                    .map(|a| extract_field_plane(a, width, height, field_idx));
                let fplanes: [&[u16]; 3] = [&fy, &fcb, &fcr];
                let (cu_bytes, fq, cu_bands, cu_workers) = encode_smpte_coding_unit(
                    settings,
                    &books,
                    &self.cos,
                    cid,
                    wire_depth,
                    is_444,
                    mb_act_bit,
                    &fplanes,
                    &[width, wire_cw, wire_cw],
                    falpha.as_deref(),
                    width,
                    field_h,
                    ffc,
                    true,
                    start_q,
                    stop,
                )?;
                frame_bytes.extend_from_slice(&cu_bytes);
                q_accum += i64::from(fq);
                field_bands = cu_bands;
                field_workers = cu_workers;
            }
            (
                frame_bytes,
                ((q_accum + 1) / 2).max(1) as i32,
                field_mb_h * 2,
                field_bands,
                field_workers,
            )
        } else {
            let planes: [&[u16]; 3] = [&wire_y, &wire_cb, &wire_cr];
            let mb_h = height.div_ceil(16);
            let (cu_bytes, mean_q, cu_bands, cu_workers) = encode_smpte_coding_unit(
                settings,
                &books,
                &self.cos,
                cid,
                wire_depth,
                is_444,
                mb_act_bit,
                &planes,
                &[width, wire_cw, wire_cw],
                wire_alpha.as_deref(),
                width,
                height,
                0x01,
                false,
                start_q,
                stop,
            )?;
            (cu_bytes, mean_q, mb_h, cu_bands, cu_workers)
        };

        let frame_number = self.frame_number;
        self.frame_number = self.frame_number.wrapping_add(1);
        self.frames += 1;
        self.bytes_written += bytes.len() as u64;
        self.last_slice_bands = bands_used;
        self.last_workers_used = workers_used;

        let mut info = Vc3FrameInfo {
            family: vc3_family_for_cid(cid),
            cid,
            profile: settings.profile_name(),
            width: settings.width,
            height: settings.height,
            bit_depth: settings.bit_depth,
            chroma: settings.chroma,
            alpha: settings.alpha,
            alpha_bit_depth: settings.alpha.then_some(alpha_depth),
            lossless_alpha: settings.alpha && settings.lossless_alpha,
            interlaced: settings.interlaced,
            frame_number,
            quantisation_scale: mean_q.clamp(1, MAX_QUANTISER) as u16,
            slice_count,
            bytes: bytes.len(),
            wire_bit_depth: wire_depth,
            frame_rate: None,
            target_bitrate_mbps: Some(settings.bitrate_mbps),
            achieved_bitrate_mbps: None,
            color_primaries: settings.color_primaries,
            color_transfer: settings.color_transfer,
            color_matrix: settings
                .color_matrix
                .or_else(|| (settings.chroma == Vc3Chroma::Rgb).then_some(0)),
            full_range: settings.full_range,
        };
        info.set_frame_rate(Some(settings.frame_rate));
        Ok(Vc3EncodedFrame { bytes, info })
    }

    /// Encode a sequence of pictures as raw concatenated SMPTE VC-3 frames.
    pub fn encode_sequence(&mut self, pictures: &[Vc3Picture], out: &mut Vec<u8>) -> R<Vec<Vc3FrameInfo>> {
        let mut infos = Vec::with_capacity(pictures.len());
        for picture in pictures {
            let frame = self.encode_frame(picture)?;
            out.extend_from_slice(&frame.bytes);
            infos.push(frame.info);
        }
        Ok(infos)
    }
}

/// Extract one interlaced field (field_idx=0: even lines 0,2,4...; field_idx=1: odd lines 1,3,5...).
fn extract_field_plane(plane: &[u16], width: usize, height: usize, field_idx: usize) -> Vec<u16> {
    let field_h = height / 2;
    let mut out = Vec::with_capacity(width * field_h);
    for fy in 0..field_h {
        let sy = fy * 2 + field_idx;
        let base = sy * width;
        out.extend_from_slice(&plane[base..base + width]);
    }
    out
}

/// Interleave two decoded fields back into a full frame plane.
fn interleave_field_planes(
    top_field: &[u16],
    bottom_field: &[u16],
    width: usize,
    field_h: usize,
) -> Vec<u16> {
    let mut out = Vec::with_capacity(width * field_h * 2);
    for fy in 0..field_h {
        let base = fy * width;
        out.extend_from_slice(&top_field[base..base + width]);
        out.extend_from_slice(&bottom_field[base..base + width]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn encode_smpte_coding_unit(
    settings: &Vc3Settings,
    books: &CompiledCodebooks,
    cos: &[[f64; 8]; 8],
    cid: u32,
    wire_depth: u8,
    is_444: bool,
    mb_act_bit: u32,
    planes: &[&[u16]; 3],
    plane_widths: &[usize; 3],
    alpha_plane: Option<&[u16]>,
    width: usize,
    unit_height: usize,
    ffc: u8,
    field_coded: bool,
    start_q: i32,
    stop: Option<&AtomicBool>,
) -> R<(Vec<u8>, i32, usize, usize)> {
    check_cancel(stop)?;
    let mb_w = width.div_ceil(16);
    let mb_h = unit_height.div_ceil(16);
    let data_offset = if mb_h > SHORT_HEADER_ROWS {
        ROW_TABLE_OFFSET + mb_h * 4
    } else {
        SHORT_HEADER_DATA_OFFSET
    };
    let target_cu_bytes = smpte_coding_unit_size(cid, width, unit_height, settings.alpha, field_coded);
    let row_cap_bytes = if settings.rate_control {
        // SMPTE ST 2019-1 Section 7.3.1: every scan-line payload is 4-byte aligned.
        let avail_payload = target_cu_bytes
            .saturating_sub(data_offset + 4)
            .max(mb_h * 4);
        let row_budget_bytes = (avail_payload / mb_h.max(1)).max(4);
        if settings.max_slice_bytes > 0 {
            row_budget_bytes.min(settings.max_slice_bytes as usize)
        } else {
            row_budget_bytes
        }
    } else {
        usize::MAX
    };

    // Partition macroblock rows according to configured or mode-derived row-band slice_count.
    let effective_slices = settings.effective_slice_count();
    let line_bands = if field_coded {
        slice_bands_for_height(unit_height, effective_slices)
    } else {
        settings.slice_bands()
    };
    let row_bands: Vec<(usize, usize)> = line_bands
        .into_iter()
        .filter_map(|(start_y, end_y)| {
            let start_row = start_y / 16;
            let end_row = end_y.div_ceil(16).min(mb_h);
            (end_row > start_row).then_some((start_row, end_row))
        })
        .collect();

    let (rows, mean_q, bands_used, workers_used) = encode_rows_parallel(
        books,
        cos,
        planes,
        plane_widths,
        alpha_plane,
        settings.effective_alpha_bit_depth(),
        settings.alpha && settings.lossless_alpha,
        width,
        unit_height,
        mb_w,
        mb_h,
        &row_bands,
        settings.explicit_workers(),
        is_444,
        mb_act_bit,
        wire_depth,
        start_q,
        settings.intra_quantisation_bias,
        settings.rate_control,
        row_cap_bytes,
        settings.bit_depth,
        stop,
    )?;
    check_cancel(stop)?;
    // When the caller explicitly configures a positive `max_slice_bytes`, enforce it
    // as a hard bound (including 4-byte scan-line alignment) even if QSCALE saturated.
    // When `max_slice_bytes == 0` (default), no artificial row-byte refusal cap applies.
    if settings.max_slice_bytes > 0 {
        if let Some((row, payload)) = rows
            .iter()
            .enumerate()
            .find(|(_, data)| data.len() > settings.max_slice_bytes as usize)
        {
            return Err(format!(
                "VC-3 row {row} requires {} bytes, exceeding max_slice_bytes {}",
                payload.len(),
                settings.max_slice_bytes
            ));
        }
    }

    let bytes = assemble_smpte_coding_unit(
        settings,
        cid,
        wire_depth,
        unit_height,
        ffc,
        field_coded,
        data_offset,
        target_cu_bytes,
        &rows,
    )?;
    Ok((bytes, mean_q, bands_used, workers_used))
}

fn default_start_q(cid: u32, bitrate_mbps: u32) -> i32 {
    match cid {
        1274 | 1253 => 16,
        1273 | 1237 | 1242 | 1244 | 1252 => 8,
        1272 | 1238 | 1243 | 1251 => 4,
        1271 | 1235 | 1241 | 1250 => 4,
        1270 | 1256 => 3,
        _ if bitrate_mbps <= 60 => 16,
        _ => 4,
    }
}

fn resample_u16_plane(src: &[u16], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u16> {
    let mut out = vec![0u16; dw.saturating_mul(dh)];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    for row in 0..dh {
        let sy = ((row * sh) / dh).min(sh - 1);
        let base = sy * sw;
        for col in 0..dw {
            let sx = ((col * sw) / dw).min(sw - 1);
            out[row * dw + col] = src[base + sx];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn encode_rows_parallel(
    books: &CompiledCodebooks,
    cos: &[[f64; 8]; 8],
    planes: &[&[u16]; 3],
    plane_widths: &[usize; 3],
    alpha_plane: Option<&[u16]>,
    alpha_bit_depth: u8,
    lossless_alpha: bool,
    width: usize,
    height: usize,
    mb_w: usize,
    mb_h: usize,
    row_bands: &[(usize, usize)],
    explicit_workers: Option<usize>,
    is_444: bool,
    mb_act_bit: u32,
    wire_depth: u8,
    start_q: i32,
    intra_bias: i32,
    rate_control: bool,
    row_cap_bytes: usize,
    input_depth: u8,
    stop: Option<&AtomicBool>,
) -> R<(Vec<Vec<u8>>, i32, usize, usize)> {
    let fallback_band = [(0usize, mb_h)];
    let bands: &[(usize, usize)] = if row_bands.is_empty() {
        &fallback_band
    } else {
        row_bands
    };
    let band_count = bands.len();
    let cores = crate::memory_budget::host_cpu_cores();
    let workers = match explicit_workers {
        Some(requested) => requested.max(1),
        None => cores.min(band_count).max(1),
    };

    type Band = R<Vec<(Vec<u8>, i32)>>;
    let encode_band = |start_row: usize, end_row: usize| -> Band {
        let mut band_rows = Vec::with_capacity(end_row.saturating_sub(start_row));
        for row in start_row..end_row {
            check_cancel(stop)?;
            band_rows.push(encode_single_row(
                books,
                cos,
                planes,
                plane_widths,
                alpha_plane,
                alpha_bit_depth,
                lossless_alpha,
                width,
                height,
                mb_w,
                row,
                is_444,
                mb_act_bit,
                wire_depth,
                start_q,
                intra_bias,
                rate_control,
                row_cap_bytes,
                input_depth,
                stop,
            )?);
        }
        Ok(band_rows)
    };

    if workers <= 1 || (explicit_workers.is_none() && band_count <= 1) {
        let mut rows = Vec::with_capacity(mb_h);
        let mut q_sum = 0i64;
        for &(start_row, end_row) in bands {
            for (bytes, q_used) in encode_band(start_row, end_row)? {
                rows.push(bytes);
                q_sum += i64::from(q_used);
            }
        }
        return Ok((
            rows,
            (q_sum / mb_h.max(1) as i64).max(1) as i32,
            band_count,
            workers,
        ));
    }

    let band_slots: Vec<Mutex<Band>> =
        (0..band_count).map(|_| Mutex::new(Ok(Vec::new()))).collect();
    let next_band = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let band_idx = next_band.fetch_add(1, Ordering::Relaxed);
                if band_idx >= band_count {
                    break;
                }
                let (start_row, end_row) = bands[band_idx];
                let result = encode_band(start_row, end_row);
                let mut guard = band_slots[band_idx]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                *guard = result;
            });
        }
    });

    let mut rows = Vec::with_capacity(mb_h);
    let mut q_sum = 0i64;
    for slot in band_slots {
        for (bytes, q_used) in slot.into_inner().unwrap_or_else(|e| e.into_inner())? {
            rows.push(bytes);
            q_sum += i64::from(q_used);
        }
    }
    Ok((
        rows,
        (q_sum / mb_h.max(1) as i64).max(1) as i32,
        band_count,
        workers,
    ))
}

/// Encode one macroblock scan-line of lossless RLE alpha (`ALP=1, LLA=1`) at
/// full `alpha_bit_depth` (`8..=16` bits per sample).
///
/// Format: bit-packed stream of packets covering `width * row_h` raster samples:
/// - `1` + 7-bit `(run_len - 1)` (`1..=128`) + `alpha_bit_depth`-bit repeated sample
/// - `0` + 7-bit `(lit_len - 1)` (`1..=128`) + `lit_len` consecutive `alpha_bit_depth`-bit samples
fn encode_rle_alpha_row(
    writer: &mut BitWriter,
    alpha_plane: &[u16],
    width: usize,
    height: usize,
    row: usize,
    alpha_bit_depth: u8,
) {
    let start_y = row * 16;
    let row_h = height.saturating_sub(start_y).min(16);
    let total = width * row_h;
    if total == 0 {
        return;
    }
    let slice = &alpha_plane[start_y * width..start_y * width + total];
    let bits = u32::from(alpha_bit_depth);
    let mask = ((1u32 << bits) - 1) as u16;
    let mut i = 0usize;
    while i < total {
        // Count identical run up to 128 samples (7-bit length field: 0..=127 -> 1..=128).
        let first = slice[i] & mask;
        let mut run = 1usize;
        while run < 128 && i + run < total && (slice[i + run] & mask) == first {
            run += 1;
        }
        if run >= 2 || (i + 1 == total) {
            writer.put(1, 1);
            writer.put((run - 1) as u32, 7);
            writer.put(u32::from(first), bits);
            i += run;
        } else {
            // Gather literal run until a repeat of >= 2 samples or 128 literals.
            let lit_start = i;
            let mut lit_len = 1usize;
            while lit_len < 128 && lit_start + lit_len < total {
                let next_pos = lit_start + lit_len;
                if next_pos + 1 < total
                    && (slice[next_pos] & mask) == (slice[next_pos + 1] & mask)
                {
                    break;
                }
                lit_len += 1;
            }
            writer.put(0, 1);
            writer.put((lit_len - 1) as u32, 7);
            for &sample in &slice[lit_start..lit_start + lit_len] {
                writer.put(u32::from(sample & mask), bits);
            }
            i += lit_len;
        }
    }
}

/// Decode one macroblock scan-line of lossless RLE alpha (`ALP=1, LLA=1`) at
/// full `alpha_bit_depth` (`8..=16` bits per sample).
fn decode_rle_alpha_row(
    reader: &mut BitReader<'_>,
    width: usize,
    row_h: usize,
    alpha_bit_depth: u8,
) -> R<Vec<u16>> {
    let total = width * row_h;
    let mut out = Vec::with_capacity(total);
    let bits = u32::from(alpha_bit_depth);
    while out.len() < total {
        let is_run = reader.get(1)?;
        let count = (reader.get(7)? as usize) + 1;
        let remaining = total - out.len();
        if count > remaining {
            return Err(format!(
                "SMPTE VC-3 lossless RLE alpha run ({count}) exceeds remaining row samples ({remaining})"
            ));
        }
        if is_run == 1 {
            let val = reader.get(bits)? as u16;
            out.resize(out.len() + count, val);
        } else {
            for _ in 0..count {
                out.push(reader.get(bits)? as u16);
            }
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn encode_single_row(
    books: &CompiledCodebooks,
    cos: &[[f64; 8]; 8],
    planes: &[&[u16]; 3],
    plane_widths: &[usize; 3],
    alpha_plane: Option<&[u16]>,
    alpha_bit_depth: u8,
    lossless_alpha: bool,
    width: usize,
    height: usize,
    mb_w: usize,
    row: usize,
    is_444: bool,
    mb_act_bit: u32,
    wire_depth: u8,
    start_q: i32,
    intra_bias: i32,
    rate_control: bool,
    row_cap_bytes: usize,
    input_depth: u8,
    stop: Option<&AtomicBool>,
) -> R<(Vec<u8>, i32)> {
    let scale = 1.0 / f64::from(1u32 << input_depth.saturating_sub(wire_depth));
    let alpha_scale = 1.0 / f64::from(1u32 << alpha_bit_depth.saturating_sub(wire_depth));
    // Precompute DCT blocks for this macroblock row once so rate-control retries are fast.
    let blocks_per_mb = if is_444 { 12 } else { 8 };
    let mut row_dcts = Vec::with_capacity(mb_w * blocks_per_mb);
    let dc_div = if wire_depth >= 12 { 4.0 } else { 1.0 };

    for col in 0..mb_w {
        check_cancel(stop)?;
        for blk in 0..blocks_per_mb {
            let (comp, ox, oy) = if is_444 {
                block_layout_444(blk)
            } else {
                block_layout_422(blk)
            };
            let plane = planes[comp];
            let pw = plane_widths[comp];
            let left = if is_444 || comp == 0 {
                col * 16 + ox
            } else {
                col * 8 + ox
            };
            let top = row * 16 + oy;
            let mut block = [0.0f64; 64];
            for y in 0..8 {
                let sy = (top + y).min(height - 1);
                let row_off = sy * pw;
                for x in 0..8 {
                    let sx = (left + x).min(pw - 1);
                    block[y * 8 + x] = f64::from(plane[row_off + sx]) * scale;
                }
            }
            let mut coeffs = forward_dct(&block, cos);
            if dc_div > 1.0 {
                // 12-bit SMPTE VC-3 codes DC at 10-bit scale (decoded DC is multiplied by 4).
                coeffs[0] /= dc_div;
            }
            row_dcts.push((comp, coeffs));
        }
    }

    // Normative SMPTE ST 2019-1 Section 6 / 8.1.2: when ALP=1 and LLA=0, precompute
    // 4 DCT blocks (A0..A3) per Alpha macroblock scaled independently by `alpha_bit_depth`.
    let alpha_dcts: Vec<[f64; 64]> = if let Some(a_plane) = alpha_plane.filter(|_| !lossless_alpha) {
        let mut out = Vec::with_capacity(mb_w * 4);
        for col in 0..mb_w {
            for (ox, oy) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                let left = col * 16 + ox;
                let top = row * 16 + oy;
                let mut block = [0.0f64; 64];
                for y in 0..8 {
                    let sy = (top + y).min(height - 1);
                    let row_off = sy * width;
                    for x in 0..8 {
                        let sx = (left + x).min(width - 1);
                        block[y * 8 + x] = f64::from(a_plane[row_off + sx]) * alpha_scale;
                    }
                }
                let mut coeffs = forward_dct(&block, cos);
                if dc_div > 1.0 {
                    coeffs[0] /= dc_div;
                }
                out.push(coeffs);
            }
        }
        out
    } else {
        Vec::new()
    };

    let encode_at_q = |q: i32| -> R<Vec<u8>> {
        check_cancel(stop)?;
        let mut writer = BitWriter::new();
        let mut last_dc = [dc_start_for_wire_depth(wire_depth); 3];
        for col in 0..mb_w {
            writer.put(q as u32, 11);
            writer.put(mb_act_bit, 1);
            let base = col * blocks_per_mb;
            for blk in 0..blocks_per_mb {
                let (comp, ref coeffs) = row_dcts[base + blk];
                encode_block_coeffs(books, &mut writer, &mut last_dc[comp], comp, coeffs, q, intra_bias);
            }
        }
        // Normative SMPTE ST 2019-1 Section 7.3.1 Figure 27 & Section 8:
        // Alpha payload (DCT macroblocks when LLA=0, or lossless RLE when LLA=1)
        // immediately follows the NW Video macroblocks before 4-byte scan-line padding.
        if let Some(a_plane) = alpha_plane.filter(|_| lossless_alpha) {
            encode_rle_alpha_row(&mut writer, a_plane, width, height, row, alpha_bit_depth);
        } else if !alpha_dcts.is_empty() {
            let mut last_alpha_dc = dc_start_for_wire_depth(wire_depth);
            for col in 0..mb_w {
                writer.put(q as u32, 11);
                writer.put(0, 1);
                let base = col * 4;
                for blk in 0..4 {
                    encode_block_coeffs(
                        books,
                        &mut writer,
                        &mut last_alpha_dc,
                        0,
                        &alpha_dcts[base + blk],
                        q,
                        intra_bias,
                    );
                }
            }
        }
        Ok(writer.finish_aligned4())
    };

    let mut q = start_q.clamp(1, MAX_QUANTISER);
    let mut coded = encode_at_q(q)?;

    // When rate control is disabled, honor the fixed quantizer without applying
    // frame-budget caps or raising/lowering q.
    if !rate_control {
        return Ok((coded, q));
    }

    // Enforce row byte cap (frame budget and optional max_slice_bytes) when rate_control is enabled.
    if coded.len() <= row_cap_bytes {
        if q > 1 && coded.len() * 2 < row_cap_bytes {
            // Try finer quantiser if plenty of headroom exists.
            let finer_q = (q / 2).max(1);
            let finer = encode_at_q(finer_q)?;
            if finer.len() <= row_cap_bytes {
                return Ok((finer, finer_q));
            }
        }
        return Ok((coded, q));
    }

    // Exponential bracket and exact bisection across SMPTE ST 2019-1 11-bit QSCALE (1..=2047).
    let mut low_q = q;
    let mut high_q = q;
    while coded.len() > row_cap_bytes && high_q < MAX_QUANTISER {
        low_q = high_q;
        let ratio = coded.len() as f64 / row_cap_bytes.max(1) as f64;
        high_q = ((high_q as f64 * ratio).ceil() as i32)
            .max(high_q + 1)
            .min(MAX_QUANTISER);
        coded = encode_at_q(high_q)?;
        q = high_q;
    }
    if coded.len() <= row_cap_bytes && high_q > low_q + 1 {
        let mut lo = low_q + 1;
        let mut hi = high_q;
        let mut best = coded;
        let mut best_q = high_q;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let cand = encode_at_q(mid)?;
            if cand.len() <= row_cap_bytes {
                best = cand;
                best_q = mid;
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return Ok((best, best_q));
    }

    Ok((coded, q))
}

#[inline]
fn encode_block_coeffs(
    books: &CompiledCodebooks,
    writer: &mut BitWriter,
    last_dc: &mut i32,
    component: usize,
    coeffs: &[f64; 64],
    q: i32,
    intra_bias: i32,
) {
    let avg = coeffs[0].round() as i32;
    // SMPTE ST 2019-1 Tables 7a/7b: DC difference magnitude fits in 11 bits (8-bit) or 13 bits (10/12-bit).
    let max_dc_bits = books.spec.dc_codes.len() - 1;
    let max_diff = (1i32 << max_dc_bits) - 1;
    let diff = (avg - *last_dc).clamp(-max_diff, max_diff);
    write_dc_diff(&books.spec, writer, diff);
    *last_dc += diff;

    let weights = if component == 0 {
        books.spec.luma_weight
    } else {
        books.spec.chroma_weight
    };
    let mut prev_pos = 0usize;
    let bias_f = f64::from(intra_bias) / 128.0;

    for pos in 1..64 {
        let val = coeffs[ZIGZAG[pos]];
        if val == 0.0 {
            continue;
        }
        // Apply deadzone/boost bias to magnitude without sign inversion or integer overflow.
        let mag_f = (val.abs() - bias_f).max(0.0);
        let mag = mag_f.round().min(f64::from(i32::MAX)) as i32;
        if mag == 0 {
            continue;
        }
        let weight = i32::from(weights[pos]);
        let scale = q.saturating_mul(weight);
        if scale <= 0 {
            continue;
        }
        let level_bias = bias_for(&books.spec, weight);
        let Some((base, escape)) = pick_ac_level(&books.spec, mag, scale, level_bias) else {
            continue;
        };
        let gap = pos - prev_pos - 1;
        let flags = usize::from(escape > 0) | (usize::from(gap > 0) << 1);
        let sym = books.ac_encode[base][flags];
        if sym == u16::MAX {
            continue;
        }
        writer.put(
            u32::from(books.spec.ac_codes[usize::from(sym)]),
            u32::from(books.spec.ac_bits[usize::from(sym)]),
        );
        writer.put(u32::from(val < 0.0), 1);
        if escape > 0 {
            writer.put(escape, u32::from(books.spec.index_bits));
        }
        if gap > 0 {
            let rsym = usize::from(books.run_encode[gap]);
            writer.put(
                u32::from(books.spec.run_codes[rsym]),
                u32::from(books.spec.run_bits[rsym]),
            );
        }
        prev_pos = pos;
    }
    writer.put(
        u32::from(books.spec.ac_codes[books.spec.eob_index]),
        u32::from(books.spec.ac_bits[books.spec.eob_index]),
    );
}

#[inline]
fn bias_for(spec: &CodebookSpec, weight: i32) -> i32 {
    if spec.level_bias < 32 || weight != spec.level_bias {
        spec.level_bias
    } else {
        0
    }
}

#[inline]
fn dequantise_ac(spec: &CodebookSpec, level: i32, scale: i32, bias: i32) -> i32 {
    let mut v = i64::from(level) * i64::from(scale);
    v += i64::from(scale >> 1);
    v += i64::from(bias);
    (v >> spec.level_shift) as i32
}

#[inline]
fn pick_ac_level(spec: &CodebookSpec, target: i32, scale: i32, bias: i32) -> Option<(usize, u32)> {
    if target <= 0 || scale <= 0 {
        return None;
    }
    let exact = ((i64::from(target) << spec.level_shift) - i64::from(bias) - i64::from(scale >> 1))
        / (2 * i64::from(scale));
    if exact < 1 {
        return None;
    }
    let max_escape = (1u32 << spec.index_bits) - 1;
    let first = ((exact - 1) / 64).clamp(0, i64::from(max_escape)) as u32;
    let mut best: Option<(i64, usize, u32)> = None;
    for esc in first.saturating_sub(1)..=first.saturating_add(1).min(max_escape) {
        let reduced = exact - 64 * i64::from(esc);
        for delta in -1i64..=1 {
            let cand = reduced + delta;
            if !(1..=64).contains(&cand) {
                continue;
            }
            let base = (cand - 1) as usize;
            let level = BASE_LEVELS[base] + 128 * (esc as i32);
            let recon = dequantise_ac(spec, level, scale, bias);
            let err = (i64::from(recon) - i64::from(target)).abs();
            if best.is_none_or(|(be, _, _)| err < be) {
                best = Some((err, base, esc));
            }
        }
    }
    best.map(|(_, base, esc)| (base, esc))
}

#[inline]
fn write_dc_diff(spec: &CodebookSpec, writer: &mut BitWriter, diff: i32) {
    if diff == 0 {
        writer.put(u32::from(spec.dc_codes[0]), u32::from(spec.dc_bits[0]));
        return;
    }
    let mag = diff.unsigned_abs();
    let len = (32 - mag.leading_zeros()) as usize;
    let len = len.min(spec.dc_codes.len() - 1);
    let mask = (1u32 << len) - 1;
    let field = if diff > 0 {
        mag & mask
    } else {
        mask - (mag & mask)
    };
    writer.put(u32::from(spec.dc_codes[len]), u32::from(spec.dc_bits[len]));
    writer.put(field, len as u32);
}

// ---------------------------------------------------------------------------
// SMPTE ST 2019-1 Coding Unit Assembly & Header Parsing
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn assemble_smpte_coding_unit(
    settings: &Vc3Settings,
    cid: u32,
    wire_depth: u8,
    unit_height: usize,
    ffc: u8,
    field_coded: bool,
    data_offset: usize,
    target_cu_bytes: usize,
    rows: &[Vec<u8>],
) -> R<Vec<u8>> {
    let mb_h = rows.len();
    let rows_total: usize = rows.iter().map(Vec::len).sum();
    let min_needed = data_offset + rows_total + 4;
    let cu_size = if min_needed <= target_cu_bytes {
        target_cu_bytes
    } else {
        min_needed.next_multiple_of(4096)
    };

    let mut frame = vec![0u8; cu_size];
    frame[0..4].copy_from_slice(&(data_offset as u32).to_be_bytes());
    frame[4] = hvn_for_cid(cid);
    frame[5] = ffc;
    frame[6] = 0x80;
    // Normative SMPTE ST 2019-1 Section 7.2.2 Coding Control A byte 0x07:
    // bit 0 = ALP (alpha present), bit 1 = LLA (0 = DCT alpha, 1 = lossless RLE alpha),
    // bit 2 = PMA (0 = straight).
    let lla_bit = if settings.alpha && settings.lossless_alpha {
        CODING_CONTROL_A_LOSSLESS_ALPHA
    } else {
        0
    };
    frame[7] = 0xA0 | u8::from(settings.alpha) | lla_bit;
    frame[0x18..0x1A].copy_from_slice(&(unit_height as u16).to_be_bytes());
    frame[0x1A..0x1C].copy_from_slice(&(settings.width as u16).to_be_bytes());
    frame[0x1D..0x1F].copy_from_slice(&(unit_height as u16).to_be_bytes());
    frame[0x21] = match wire_depth {
        12 => 0x78,
        10 => 0x58,
        _ => 0x38,
    };
    // Normative SMPTE ST 2019-1 Section 7.2.3 Image Geometry byte 0x22: bit 2 = SST.
    frame[0x22] = if settings.interlaced { 0x8C } else { 0x88 };

    let mut ext_flags = 0u8;
    if settings.bit_depth == 16 && wire_depth == 12 {
        ext_flags |= FLAG_DEPTH_16BIT_IO;
    } else if settings.bit_depth == 8 && wire_depth == 10 {
        ext_flags |= FLAG_DEPTH_8BIT_IO;
    }
    if settings.chroma == Vc3Chroma::Yuv420 {
        ext_flags |= FLAG_CHROMA_420_IO;
    }
    let has_explicit_color = settings.color_primaries.is_some()
        || settings.color_transfer.is_some()
        || settings.color_matrix.is_some();
    if has_explicit_color {
        ext_flags |= FLAG_COLOR_TAGS;
        frame[0x2D] = settings.color_primaries.unwrap_or(2);
        frame[0x2E] = settings.color_transfer.unwrap_or(2);
        frame[0x2F] = settings.color_matrix.unwrap_or(2);
    }
    if let Some(full_range) = settings.full_range {
        ext_flags |= FLAG_RANGE_SPECIFIED;
        if full_range {
            ext_flags |= FLAG_FULL_RANGE;
        }
    }
    frame[0x24] = ext_flags;
    if settings.bit_depth != wire_depth {
        frame[0x25] = settings.bit_depth;
    }
    if settings.alpha && settings.effective_alpha_bit_depth() != settings.bit_depth {
        frame[0x26] = settings.effective_alpha_bit_depth();
    }

    frame[0x28..0x2C].copy_from_slice(&cid.to_be_bytes());
    // Normative SMPTE ST 2019-1 Section 7.2.5 Coding Control B byte 0x2C:
    // bit 7 = FFE (1 for frame encoding, 0 for field encoding),
    // bit 6 = 4:4:4/RGB flag, bits 2..1 = CLV (0=BT.709, 1=BT.2020 NCL, 2=BT.2020 CL),
    // bit 0 = CLF/ACT (1=YCbCr 4:4:4, 0=RGB).
    let ffe_bit = if field_coded { 0x00 } else { 0x80 };
    let clv_bits = if settings.color_matrix == Some(10) {
        0x04
    } else if settings.color_primaries == Some(9) || settings.color_matrix == Some(9) {
        0x02
    } else {
        0x00
    };
    frame[0x2C] = ffe_bit
        | clv_bits
        | match settings.chroma {
            Vc3Chroma::Yuv444 => 0x41,
            Vc3Chroma::Rgb => 0x40,
            Vc3Chroma::Yuv422 | Vc3Chroma::Yuv420 => 0x00,
        };

    frame[0x5F] = 0x01;
    frame[0x167] = 0x02;
    // SMPTE ST 2019-1 Section 7.2.6: 16-bit unsigned index table byte length at 0x16A..0x16C.
    let table_bytes_field = (mb_h * 4 + 4).min(usize::from(u16::MAX)) as u16;
    frame[0x16A..0x16C].copy_from_slice(&table_bytes_field.to_be_bytes());
    frame[0x16C..0x16E].copy_from_slice(&(mb_h as u16).to_be_bytes());
    frame[0x16F] = 0x10;

    let mut offset = 0u32;
    let mut write_pos = data_offset;
    for (idx, row) in rows.iter().enumerate() {
        let t = ROW_TABLE_OFFSET + idx * 4;
        frame[t..t + 4].copy_from_slice(&offset.to_be_bytes());
        frame[write_pos..write_pos + row.len()].copy_from_slice(row);
        let row_len = u32::try_from(row.len())
            .map_err(|_| "SMPTE VC-3 scan-line payload exceeds 32-bit header offset width (SMPTE ST 2019-1 Section 7.2.6)")?;
        offset = offset
            .checked_add(row_len)
            .ok_or("SMPTE VC-3 coding unit payload exceeds 32-bit row-offset table (SMPTE ST 2019-1 Section 7.2.6)")?;
        write_pos += row.len();
    }

    frame[cu_size - 4..cu_size].copy_from_slice(&VC3_EOF_MARKER);
    Ok(frame)
}

#[derive(Debug, Clone)]
struct SmpteHeader {
    data_offset: usize,
    ffc: u8,
    field_coded: bool,
    width: u32,
    unit_height: u32,
    frame_height: u32,
    wire_bit_depth: u8,
    reported_bit_depth: u8,
    alpha_bit_depth: u8,
    cid: u32,
    chroma: Vc3Chroma,
    wire_444: bool,
    alpha: bool,
    lossless_alpha: bool,
    interlaced: bool,
    family: Vc3Family,
    mb_h: usize,
    color_primaries: Option<u8>,
    color_transfer: Option<u8>,
    color_matrix: Option<u8>,
    full_range: Option<bool>,
}

fn parse_smpte_header(bytes: &[u8]) -> R<SmpteHeader> {
    if bytes.len() < SHORT_HEADER_DATA_OFFSET {
        return Err("SMPTE VC-3 frame is shorter than the 640-byte minimum header".into());
    }
    let data_offset = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if data_offset < SHORT_HEADER_DATA_OFFSET || data_offset > bytes.len() {
        return Err(format!(
            "invalid SMPTE VC-3 header data offset {data_offset} (frame length {})",
            bytes.len()
        ));
    }
    let ffc = bytes[5] & 0x03;
    // Validate SMPTE VC-3 header prefix bytes [4..8] (HVN 1..=3, FFC 1..=3, Coding Control A).
    if !matches!(bytes[4], 0x01 | 0x02 | 0x03)
        || !matches!(ffc, 0x01 | 0x02 | 0x03)
        || (bytes[6] & 0xC0) != 0x80
        || (bytes[7] & 0xF8) != 0xA0
    {
        return Err(format!(
            "bytes do not carry a valid SMPTE VC-3 header prefix ({:02x} {:02x} {:02x} {:02x} {:02x} {:02x} {:02x} {:02x})",
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]
        ));
    }

    let alpf = u16::from_be_bytes([bytes[0x18], bytes[0x19]]) as u32;
    let width = u16::from_be_bytes([bytes[0x1A], bytes[0x1B]]) as u32;
    // Full supported raster range: 2x2 through 16384x16384 per ST 2019-1:2026 (Avid DNx FAQ).
    if width < MIN_VC3_DIMENSION
        || alpf < MIN_VC3_DIMENSION
        || width > MAX_VC3_DIMENSION
        || alpf > MAX_VC3_DIMENSION
    {
        return Err(format!(
            "SMPTE VC-3 frame declares an unsupported raster {width}x{alpf}"
        ));
    }

    let wire_bit_depth = match bytes[0x21] >> 5 {
        1 => 8,
        2 => 10,
        3 => 12,
        other => {
            return Err(format!(
                "SMPTE VC-3 frame declares unknown sample bit depth code {other}"
            ))
        }
    };
    let cid = u32::from_be_bytes([bytes[0x28], bytes[0x29], bytes[0x2A], bytes[0x2B]]);
    let _ = codebooks_for_cid(cid, wire_bit_depth)?;

    let ext_flags = bytes[0x24];
    let reported_bit_depth = if (MIN_VC3_BIT_DEPTH..=MAX_VC3_BIT_DEPTH).contains(&bytes[0x25]) {
        bytes[0x25]
    } else if wire_bit_depth == 12 && (ext_flags & FLAG_DEPTH_16BIT_IO) != 0 {
        16
    } else if wire_bit_depth == 10 && (ext_flags & FLAG_DEPTH_8BIT_IO) != 0 {
        8
    } else {
        wire_bit_depth
    };

    let clr = bytes[0x2C];
    let wire_444 = cid == 1270 || cid == 1256 || (clr & 0x40) != 0;
    let chroma = if wire_444 {
        if (clr & 0x01) != 0 {
            Vc3Chroma::Yuv444
        } else {
            Vc3Chroma::Rgb
        }
    } else if (ext_flags & FLAG_CHROMA_420_IO) != 0 {
        Vc3Chroma::Yuv420
    } else {
        Vc3Chroma::Yuv422
    };

    // Normative SMPTE ST 2019-1 Section 7.2.2: byte 0x07 bit 0 = ALP, bit 1 = LLA.
    let alpha = (bytes[0x07] & CODING_CONTROL_A_ALPHA) != 0;
    let lossless_alpha = (bytes[0x07] & CODING_CONTROL_A_LOSSLESS_ALPHA) != 0;
    let alpha_bit_depth = if alpha && (MIN_VC3_BIT_DEPTH..=MAX_VC3_BIT_DEPTH).contains(&bytes[0x26]) {
        bytes[0x26]
    } else {
        reported_bit_depth
    };

    // Normative SMPTE ST 2019-1 Section 7.2.5 CLV (bits 2..1 of byte 0x2C) plus
    // optional user-selected CICP tags in bytes 0x2D..=0x2F.
    let clv = (clr >> 1) & 0x03;
    let (mut color_primaries, mut color_transfer, mut color_matrix) = match clv {
        1 => (Some(9u8), None, Some(9u8)),
        2 => (Some(9u8), None, Some(10u8)),
        _ => (
            None,
            None,
            (chroma == Vc3Chroma::Rgb).then_some(0u8),
        ),
    };
    if (ext_flags & FLAG_COLOR_TAGS) != 0 {
        if bytes[0x2D] != 0 && bytes[0x2D] != 2 {
            color_primaries = Some(bytes[0x2D]);
        }
        if bytes[0x2E] != 0 && bytes[0x2E] != 2 {
            color_transfer = Some(bytes[0x2E]);
        }
        if bytes[0x2F] != 2 {
            color_matrix = Some(bytes[0x2F]);
        }
    }
    let full_range = if (ext_flags & FLAG_RANGE_SPECIFIED) != 0 {
        Some((ext_flags & FLAG_FULL_RANGE) != 0)
    } else {
        None
    };

    let sst = (bytes[0x22] & 0x04) != 0;
    let field_coded = matches!(ffc, 0x02 | 0x03);
    let interlaced = field_coded || sst;
    let family = vc3_family_for_cid(cid);

    let declared_mb_h = u16::from_be_bytes([bytes[0x16C], bytes[0x16D]]) as usize;
    let mb_h = if declared_mb_h > 0 {
        declared_mb_h
    } else {
        (alpf as usize).div_ceil(16)
    };
    if ROW_TABLE_OFFSET + mb_h * 4 > data_offset {
        return Err("SMPTE VC-3 row offset table exceeds header data offset".into());
    }

    let (unit_height, frame_height) = if field_coded {
        if (alpf as usize).div_ceil(16) == mb_h {
            (alpf, alpf.saturating_mul(2))
        } else {
            (alpf / 2, alpf)
        }
    } else {
        (alpf, alpf)
    };
    if frame_height > MAX_VC3_DIMENSION {
        return Err(format!(
            "SMPTE VC-3 frame height {frame_height} exceeds maximum {MAX_VC3_DIMENSION}"
        ));
    }
    if chroma.horizontal_divisor() > 1 && width % 2 != 0 {
        return Err(format!(
            "SMPTE VC-3 {} frame declares odd width {width}",
            chroma.label()
        ));
    }
    if chroma.vertical_divisor() > 1 && frame_height % 2 != 0 {
        return Err(format!(
            "SMPTE VC-3 {} frame declares odd height {frame_height}",
            chroma.label()
        ));
    }
    if mb_h > (unit_height as usize).div_ceil(16) {
        return Err(format!(
            "SMPTE VC-3 macroblock row count {mb_h} exceeds coding unit height {unit_height}"
        ));
    }

    Ok(SmpteHeader {
        data_offset,
        ffc,
        field_coded,
        width,
        unit_height,
        frame_height,
        wire_bit_depth,
        reported_bit_depth,
        alpha_bit_depth,
        cid,
        chroma,
        wire_444,
        alpha,
        lossless_alpha,
        interlaced,
        family,
        mb_h,
        color_primaries,
        color_transfer,
        color_matrix,
        full_range,
    })
}

/// Determine the byte length of one SMPTE VC-3 coding unit starting at `bytes[0]`.
fn vc3_coding_unit_length(bytes: &[u8]) -> R<usize> {
    let hdr = parse_smpte_header(bytes)?;
    let expected = smpte_coding_unit_size(
        hdr.cid,
        hdr.width as usize,
        hdr.unit_height as usize,
        hdr.alpha,
        hdr.field_coded,
    );
    // Start searching after the last macroblock scan-line offset to avoid matching inside DCT bits.
    let last_row_off = if hdr.mb_h > 0 {
        let t = ROW_TABLE_OFFSET + (hdr.mb_h - 1) * 4;
        u32::from_be_bytes([bytes[t], bytes[t + 1], bytes[t + 2], bytes[t + 3]]) as usize
    } else {
        0
    };
    let search_from = hdr.data_offset.saturating_add(last_row_off).min(bytes.len());
    if expected >= search_from + 4
        && expected <= bytes.len()
        && bytes[expected - 4..expected] == VC3_EOF_MARKER
    {
        return Ok(expected);
    }
    if search_from + 4 <= bytes.len() {
        for pos in search_from..=bytes.len() - 4 {
            if bytes[pos..pos + 4] == VC3_EOF_MARKER {
                return Ok(pos + 4);
            }
        }
    }
    // Single standalone coding unit without trailing EOF marker (some muxers strip it).
    if expected >= search_from && expected <= bytes.len() {
        return Ok(expected);
    }
    Ok(bytes.len())
}

/// Determine the byte length of one complete SMPTE VC-3 access unit (1 coding unit
/// for progressive/frame-coded, or 2 concatenated field coding units for field-coded interlaced).
pub fn vc3_access_unit_length(bytes: &[u8]) -> R<usize> {
    let hdr0 = parse_smpte_header(bytes)?;
    let cu0_len = vc3_coding_unit_length(bytes)?;
    if hdr0.field_coded && hdr0.ffc == 0x02 && cu0_len + SHORT_HEADER_DATA_OFFSET <= bytes.len() {
        if let Ok(hdr1) = parse_smpte_header(&bytes[cu0_len..]) {
            if hdr1.field_coded && hdr1.ffc == 0x03 {
                let cu1_len = vc3_coding_unit_length(&bytes[cu0_len..])?;
                return Ok(cu0_len + cu1_len);
            }
        }
    }
    Ok(cu0_len)
}

/// Probe a SMPTE VC-3 frame header without decoding its DCT payload.
pub fn probe_vc3_frame(bytes: &[u8]) -> R<Vc3FrameInfo> {
    let hdr = parse_smpte_header(bytes)?;
    let first_q = if hdr.data_offset + 2 <= bytes.len() {
        let first_off = u32::from_be_bytes([
            bytes[ROW_TABLE_OFFSET],
            bytes[ROW_TABLE_OFFSET + 1],
            bytes[ROW_TABLE_OFFSET + 2],
            bytes[ROW_TABLE_OFFSET + 3],
        ]) as usize;
        let p = hdr.data_offset.saturating_add(first_off);
        if p + 2 <= bytes.len() {
            ((u16::from(bytes[p]) << 3) | (u16::from(bytes[p + 1]) >> 5)).max(1)
        } else {
            1
        }
    } else {
        1
    };
    let slice_count = if hdr.field_coded { hdr.mb_h * 2 } else { hdr.mb_h };
    let mut info = Vc3FrameInfo {
        family: hdr.family,
        cid: hdr.cid,
        profile: String::new(),
        width: hdr.width,
        height: hdr.frame_height,
        bit_depth: hdr.reported_bit_depth,
        chroma: hdr.chroma,
        alpha: hdr.alpha,
        alpha_bit_depth: hdr.alpha.then_some(hdr.alpha_bit_depth),
        lossless_alpha: hdr.alpha && hdr.lossless_alpha,
        interlaced: hdr.interlaced,
        frame_number: 0,
        quantisation_scale: first_q,
        slice_count,
        bytes: bytes.len(),
        wire_bit_depth: hdr.wire_bit_depth,
        frame_rate: None,
        target_bitrate_mbps: None,
        achieved_bitrate_mbps: None,
        color_primaries: hdr.color_primaries,
        color_transfer: hdr.color_transfer,
        color_matrix: hdr.color_matrix,
        full_range: hdr.full_range,
    };
    info.profile = vc3_profile_for(&info);
    Ok(info)
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

struct DecodedCodingUnit {
    luma: Vec<u16>,
    cb: Vec<u16>,
    cr: Vec<u16>,
    alpha: Option<Vec<u16>>,
    mean_q: i32,
    workers_used: usize,
}

fn decode_smpte_coding_unit(
    bytes: &[u8],
    hdr: &SmpteHeader,
    books: &CompiledCodebooks,
    cos: &[[f64; 8]; 8],
    explicit_workers: Option<usize>,
    stop: Option<&AtomicBool>,
) -> R<DecodedCodingUnit> {
    let width = hdr.width as usize;
    let height = hdr.unit_height as usize;
    let mb_w = width.div_ceil(16);
    let mb_h = hdr.mb_h;
    let wire_cw = if hdr.wire_444 { width } else { width / 2 };
    let blocks_per_mb = if hdr.wire_444 { 12 } else { 8 };
    // Round once at the output precision (8..=16-bit I/O), preserving sub-code
    // precision recovered by the IDCT for both video and independent alpha planes.
    let scale_for = |out_depth: u8| -> (f64, f64) {
        let s = if out_depth >= hdr.wire_bit_depth {
            f64::from(1u32 << (out_depth - hdr.wire_bit_depth))
        } else {
            1.0 / f64::from(1u32 << (hdr.wire_bit_depth - out_depth))
        };
        let p = ((1u32 << out_depth) - 1) as f64;
        (s, p)
    };
    let (scale, peak) = scale_for(hdr.reported_bit_depth);
    let (alpha_scale, alpha_peak) = scale_for(hdr.alpha_bit_depth);
    let dc_mul = if hdr.wire_bit_depth >= 12 { 4.0 } else { 1.0 };

    // Validate row offsets upfront.
    let mut row_starts = Vec::with_capacity(mb_h);
    for row in 0..mb_h {
        let t = ROW_TABLE_OFFSET + row * 4;
        let off = u32::from_be_bytes([bytes[t], bytes[t + 1], bytes[t + 2], bytes[t + 3]]) as usize;
        let start = hdr
            .data_offset
            .checked_add(off)
            .ok_or("SMPTE VC-3 row offset overflow")?;
        if start >= bytes.len() {
            return Err(format!(
                "SMPTE VC-3 macroblock row {row} offset {start} exceeds coding unit length {}",
                bytes.len()
            ));
        }
        row_starts.push(start);
    }

    type RowOut = (Vec<u16>, Vec<u16>, Vec<u16>, Option<Vec<u16>>, i32);

    let decode_row = |row: usize| -> R<RowOut> {
        check_cancel(stop)?;
        let start = row_starts[row];
        let mut reader = BitReader::new(&bytes[start..]);
        let mut last_dc = [dc_start_for_wire_depth(hdr.wire_bit_depth); 3];
        let row_h = (height.saturating_sub(row * 16)).min(16);
        let mut ry = vec![0u16; width * row_h];
        let mut rcb = vec![0u16; wire_cw * row_h];
        let mut rcr = vec![0u16; wire_cw * row_h];
        let mut first_q = 1i32;

        for col in 0..mb_w {
            check_cancel(stop)?;
            let q = reader.get(11)? as i32;
            let _acf = reader.get(1)?;
            if col == 0 {
                first_q = q.max(1);
            }
            for blk in 0..blocks_per_mb {
                let (comp, ox, oy) = if hdr.wire_444 {
                    block_layout_444(blk)
                } else {
                    block_layout_422(blk)
                };
                let coeffs =
                    decode_block_coeffs(books, &mut reader, &mut last_dc[comp], comp, q, dc_mul)?;
                let px = inverse_dct(&coeffs, cos);
                let left = if hdr.wire_444 || comp == 0 {
                    col * 16 + ox
                } else {
                    col * 8 + ox
                };
                let (dst, pw) = match comp {
                    0 => (&mut ry[..], width),
                    1 => (&mut rcb[..], wire_cw),
                    _ => (&mut rcr[..], wire_cw),
                };
                for y in 0..8 {
                    let ly = oy + y;
                    if ly >= row_h {
                        break;
                    }
                    let row_base = ly * pw;
                    for x in 0..8 {
                        let dx = left + x;
                        if dx >= pw {
                            break;
                        }
                        dst[row_base + dx] = (px[y * 8 + x] * scale).round().clamp(0.0, peak) as u16;
                    }
                }
            }
        }

        // Normative SMPTE ST 2019-1 Section 8: when ALP=1 and LLA=1 decode lossless
        // RLE alpha at full `alpha_bit_depth`; when ALP=1 and LLA=0 decode NW DCT
        // alpha macroblocks scaled independently to `alpha_bit_depth`.
        let ralpha = if hdr.alpha && hdr.lossless_alpha {
            Some(decode_rle_alpha_row(&mut reader, width, row_h, hdr.alpha_bit_depth)?)
        } else if hdr.alpha {
            let mut ra = vec![0u16; width * row_h];
            let mut last_alpha_dc = dc_start_for_wire_depth(hdr.wire_bit_depth);
            for col in 0..mb_w {
                let aq = reader.get(11)? as i32;
                let _aacf = reader.get(1)?;
                for (ox, oy) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                    let coeffs =
                        decode_block_coeffs(books, &mut reader, &mut last_alpha_dc, 0, aq, dc_mul)?;
                    let px = inverse_dct(&coeffs, cos);
                    let left = col * 16 + ox;
                    for y in 0..8 {
                        let ly = oy + y;
                        if ly >= row_h {
                            break;
                        }
                        let row_base = ly * width;
                        for x in 0..8 {
                            let dx = left + x;
                            if dx >= width {
                                break;
                            }
                            ra[row_base + dx] =
                                (px[y * 8 + x] * alpha_scale).round().clamp(0.0, alpha_peak) as u16;
                        }
                    }
                }
            }
            Some(ra)
        } else {
            None
        };

        Ok((ry, rcb, rcr, ralpha, first_q))
    };

    let cores = crate::memory_budget::host_cpu_cores();
    let explicit = explicit_workers
        .filter(|&w| w > 0)
        .or_else(crate::memory_budget::shared_parallel_encodes);
    let workers = match explicit {
        Some(requested) => requested.max(1),
        None => crate::memory_budget::auto_parallel_encodes(
            crate::memory_budget::shared_mode(),
            cores,
        )
        .min(mb_h.max(1))
        .max(1),
    };

    let decoded_rows: Vec<RowOut> = if workers <= 1 || (explicit.is_none() && mb_h < 2) {
        let mut rows = Vec::with_capacity(mb_h);
        for row in 0..mb_h {
            rows.push(decode_row(row)?);
        }
        rows
    } else {
        let slots: Vec<Mutex<Option<R<RowOut>>>> = (0..mb_h).map(|_| Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let row = next.fetch_add(1, Ordering::Relaxed);
                    if row >= mb_h {
                        break;
                    }
                    let res = decode_row(row);
                    let mut guard = slots[row].lock().unwrap_or_else(|e| e.into_inner());
                    *guard = Some(res);
                });
            }
        });
        let mut rows = Vec::with_capacity(mb_h);
        for slot in slots {
            let item = slot
                .into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .ok_or("VC-3 decode worker did not complete")??;
            rows.push(item);
        }
        rows
    };

    let mut luma = Vec::with_capacity(width * height);
    let mut cb = Vec::with_capacity(wire_cw * height);
    let mut cr = Vec::with_capacity(wire_cw * height);
    let mut alpha = hdr.alpha.then(|| Vec::with_capacity(width * height));
    let mut q_sum = 0i64;
    for (ry, rcb, rcr, ralpha, q) in decoded_rows {
        luma.extend_from_slice(&ry);
        cb.extend_from_slice(&rcb);
        cr.extend_from_slice(&rcr);
        if let (Some(dst_a), Some(src_a)) = (alpha.as_mut(), ralpha) {
            dst_a.extend_from_slice(&src_a);
        }
        q_sum += i64::from(q);
    }

    Ok(DecodedCodingUnit {
        luma,
        cb,
        cr,
        alpha,
        mean_q: (q_sum / mb_h.max(1) as i64).clamp(1, i64::from(MAX_QUANTISER)) as i32,
        workers_used: workers,
    })
}

/// Decode one SMPTE ST 2019-1 VC-3 frame (progressive or field-coded interlaced,
/// with or without normative alpha, produced by this product or any conformant
/// SMPTE ST 2019-1 encoder).
pub fn decode_vc3_frame(bytes: &[u8]) -> R<DecodedVc3Frame> {
    decode_vc3_frame_with_workers(bytes, None, None)
}

pub fn decode_vc3_frame_with_cancel(bytes: &[u8], stop: Option<&AtomicBool>) -> R<DecodedVc3Frame> {
    decode_vc3_frame_with_workers(bytes, None, stop)
}

pub fn decode_vc3_frame_with_workers(
    bytes: &[u8],
    explicit_workers: Option<usize>,
    stop: Option<&AtomicBool>,
) -> R<DecodedVc3Frame> {
    check_cancel(stop)?;
    let hdr0 = parse_smpte_header(bytes)?;
    let pixels = u64::from(hdr0.width) * u64::from(hdr0.frame_height);
    let _work = BudgetLease::reserve("VC-3 decoder", 64 * 1024 + pixels * 24, false)?;
    let spec = codebooks_for_cid(hdr0.cid, hdr0.wire_bit_depth)?;
    let books = CompiledCodebooks::new(spec);
    let cos = cos_table();

    let width = hdr0.width as usize;
    let height = hdr0.frame_height as usize;
    let wire_cw = if hdr0.wire_444 { width } else { width / 2 };

    let (luma, mut cb, mut cr, alpha_plane, mean_q, workers_used) = if hdr0.field_coded {
        let cu0_len = vc3_coding_unit_length(bytes)?;
        if cu0_len + SHORT_HEADER_DATA_OFFSET > bytes.len() {
            return Err(format!(
                "interlaced SMPTE VC-3 frame is truncated before second field coding unit (first field {cu0_len} bytes, total {} bytes)",
                bytes.len()
            ));
        }
        let field1_bytes = &bytes[cu0_len..];
        let hdr1 = parse_smpte_header(field1_bytes)?;
        if !hdr1.field_coded
            || hdr1.width != hdr0.width
            || hdr1.unit_height != hdr0.unit_height
            || hdr1.cid != hdr0.cid
        {
            return Err("interlaced SMPTE VC-3 second field header does not match first field".into());
        }
        let cu0 =
            decode_smpte_coding_unit(&bytes[..cu0_len], &hdr0, &books, &cos, explicit_workers, stop)?;
        let cu1 =
            decode_smpte_coding_unit(field1_bytes, &hdr1, &books, &cos, explicit_workers, stop)?;
        let field_h = hdr0.unit_height as usize;
        // FFC=0x02 is top field (even lines), FFC=0x03 is bottom field (odd lines).
        let (top, bot) = if hdr0.ffc == 0x03 {
            (&cu1, &cu0)
        } else {
            (&cu0, &cu1)
        };
        let luma = interleave_field_planes(&top.luma, &bot.luma, width, field_h);
        let cb = interleave_field_planes(&top.cb, &bot.cb, wire_cw, field_h);
        let cr = interleave_field_planes(&top.cr, &bot.cr, wire_cw, field_h);
        let alpha = match (&top.alpha, &bot.alpha) {
            (Some(ta), Some(ba)) => Some(interleave_field_planes(ta, ba, width, field_h)),
            _ => None,
        };
        let mean_q = ((i64::from(cu0.mean_q) + i64::from(cu1.mean_q) + 1) / 2)
            .clamp(1, i64::from(MAX_QUANTISER)) as u16;
        (luma, cb, cr, alpha, mean_q, cu0.workers_used.max(cu1.workers_used))
    } else {
        let cu = decode_smpte_coding_unit(bytes, &hdr0, &books, &cos, explicit_workers, stop)?;
        (
            cu.luma,
            cu.cb,
            cu.cr,
            cu.alpha,
            cu.mean_q.clamp(1, MAX_QUANTISER) as u16,
            cu.workers_used,
        )
    };

    // If the frame was flagged as 4:2:0 I/O, downsample chroma vertically back to 4:2:0.
    if hdr0.chroma == Vc3Chroma::Yuv420 {
        cb = downsample_vertical_u16(&cb, wire_cw, height);
        cr = downsample_vertical_u16(&cr, wire_cw, height);
    }

    check_cancel(stop)?;

    Ok(DecodedVc3Frame {
        width: hdr0.width,
        height: hdr0.frame_height,
        bit_depth: hdr0.reported_bit_depth,
        cid: hdr0.cid,
        chroma: hdr0.chroma,
        alpha: hdr0.alpha,
        alpha_bit_depth: hdr0.alpha.then_some(hdr0.alpha_bit_depth),
        lossless_alpha: hdr0.alpha && hdr0.lossless_alpha,
        interlaced: hdr0.interlaced,
        family: hdr0.family,
        frame_number: 0,
        quantisation_scale: mean_q,
        luma,
        cb,
        cr,
        alpha_plane,
        color_primaries: hdr0.color_primaries,
        color_transfer: hdr0.color_transfer,
        color_matrix: hdr0.color_matrix,
        full_range: hdr0.full_range,
        workers_used,
    })
}

fn downsample_vertical_u16(plane: &[u16], width: usize, height: usize) -> Vec<u16> {
    let ch = height / 2;
    let mut out = Vec::with_capacity(width * ch);
    for row in 0..ch {
        let r0 = (row * 2).min(height - 1);
        let r1 = (row * 2 + 1).min(height - 1);
        for x in 0..width {
            let avg = (u32::from(plane[r0 * width + x]) + u32::from(plane[r1 * width + x]) + 1) >> 1;
            out.push(avg as u16);
        }
    }
    out
}

#[inline]
fn decode_block_coeffs(
    books: &CompiledCodebooks,
    reader: &mut BitReader<'_>,
    last_dc: &mut i32,
    component: usize,
    q: i32,
    dc_mul: f64,
) -> R<[f64; 64]> {
    let dc_len = reader.read_vlc(&books.dc_vlc)?;
    if dc_len > 0 {
        let field = reader.get(dc_len as u32)? as i32;
        let diff = if (field & (1 << (dc_len - 1))) != 0 {
            field
        } else {
            field + 1 - (1 << dc_len)
        };
        *last_dc += diff;
    }
    let mut coeffs = [0.0f64; 64];
    coeffs[0] = f64::from(*last_dc) * dc_mul;

    let weights = if component == 0 {
        books.spec.luma_weight
    } else {
        books.spec.chroma_weight
    };
    let mut pos = 0usize;
    loop {
        let sym = reader.read_vlc(&books.ac_vlc)?;
        if sym == books.spec.eob_index {
            break;
        }
        let mut level = i32::from(books.spec.ac_info[2 * sym]);
        let flags = books.spec.ac_info[2 * sym + 1];
        let neg = reader.get(1)? == 1;
        if (flags & 1) != 0 {
            level += (reader.get(u32::from(books.spec.index_bits))? as i32) << 7;
        }
        if (flags & 2) != 0 {
            let rsym = reader.read_vlc(&books.run_vlc)?;
            pos += usize::from(books.spec.run_values[rsym]);
        }
        pos += 1;
        if pos > 63 {
            return Err("SMPTE VC-3 AC coefficient index exceeds 8x8 block".into());
        }
        let weight = i32::from(weights[pos]);
        let scale = q.saturating_mul(weight);
        let bias = bias_for(&books.spec, weight);
        let val = dequantise_ac(&books.spec, level, scale, bias);
        coeffs[ZIGZAG[pos]] = if neg { -f64::from(val) } else { f64::from(val) };
    }
    Ok(coeffs)
}

// ---------------------------------------------------------------------------
// Container Metadata & Mezzanine Adapter
// ---------------------------------------------------------------------------

/// Neutral profile label matching a probed frame.
pub fn vc3_profile_for(info: &Vc3FrameInfo) -> String {
    let stem = match info.cid {
        1235 | 1250 | 1241 => "vc3_hd_10bit",
        1237 | 1238 | 1242 | 1243 | 1244 | 1251 | 1252 | 1253 => "vc3_hd",
        1270 if info.bit_depth >= 12 => "vc3_hr_444_12bit",
        1270 => "vc3_hr_444",
        1271 => "vc3_hr_hqx",
        1272 => "vc3_hr_hq",
        1273 => "vc3_hr_sq",
        1274 => "vc3_hr_lb",
        _ => "vc3_hr",
    };
    let scan_suffix = if info.interlaced { "i" } else { "" };
    format!("{stem}_{}x{}{scan_suffix}", info.width, info.height)
}

/// QuickTime / ISO BMFF FourCC for SMPTE VC-3 (`AVdn` for HD, `AVdh` for HR).
pub fn vc3_sample_entry(family: Vc3Family, _bit_depth: u8, _chroma: Vc3Chroma, _alpha: bool) -> [u8; 4] {
    match family {
        Vc3Family::Hd => *b"AVdn",
        Vc3Family::Hr => *b"AVdh",
    }
}

/// QuickTime / ISO BMFF FourCC derived from the effective SMPTE VC-3 Compression ID
/// (`AVdn` for HD CIDs, `AVdh` for RI/HR CIDs `1270..=1274`).
pub fn vc3_sample_entry_for_cid(cid: u32) -> [u8; 4] {
    match vc3_family_for_cid(cid) {
        Vc3Family::Hd => *b"AVdn",
        Vc3Family::Hr => *b"AVdh",
    }
}

/// Matroska codec ID for SMPTE VC-3.
pub fn vc3_matroska_codec_id(
    family: Vc3Family,
    bit_depth: u8,
    chroma: Vc3Chroma,
    alpha: bool,
) -> String {
    let fourcc = vc3_sample_entry(family, bit_depth, chroma, alpha);
    format!(
        "V_MS/VFW/FOURCC/{}",
        std::str::from_utf8(&fourcc).unwrap_or("AVdh")
    )
}

/// Matroska codec ID derived from the effective SMPTE VC-3 Compression ID.
pub fn vc3_matroska_codec_id_for_cid(cid: u32) -> String {
    let fourcc = vc3_sample_entry_for_cid(cid);
    format!(
        "V_MS/VFW/FOURCC/{}",
        std::str::from_utf8(&fourcc).unwrap_or("AVdh")
    )
}

fn resample_u8_to_u16(source: &[u8], sw: usize, sh: usize, dw: usize, dh: usize, shift: u32) -> Vec<u16> {
    let mut out = vec![0u16; dw.saturating_mul(dh)];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    for row in 0..dh {
        let sy = ((row * sh) / dh).min(sh - 1);
        let base = sy * sw;
        for col in 0..dw {
            let sx = ((col * sw) / dw).min(sw - 1);
            let sample = u16::from(source[base + sx]);
            out[row * dw + col] = if shift >= 8 {
                (sample << 8) | sample
            } else {
                sample << shift
            };
        }
    }
    out
}

/// Mezzanine VC-3 writer driven by the container recording and CLI pipelines.
pub struct Vc3MezzanineEncoder {
    settings: Vc3Settings,
    encoder: Vc3Encoder,
    last_frame_bytes: Option<Vec<u8>>,
    last_frame_lease: BudgetLease,
}

impl Vc3MezzanineEncoder {
    pub fn new(width: usize, height: usize, settings: &Vc3Settings) -> R<Self> {
        if (width, height) != (settings.width as usize, settings.height as usize) {
            return Err("VC-3 encoder dimensions differ from the selected settings".into());
        }
        let owned = settings.clone();
        owned.validate()?;
        let encoder = Vc3Encoder::new(&owned)?;
        Ok(Self {
            settings: owned,
            encoder,
            last_frame_bytes: None,
            last_frame_lease: BudgetLease::empty(),
        })
    }

    pub fn settings(&self) -> &Vc3Settings {
        &self.settings
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame_bytes.as_deref()
    }

    pub fn fourcc(&self) -> [u8; 4] {
        vc3_sample_entry_for_cid(self.settings.selected_cid())
    }

    pub fn codec_id(&self) -> String {
        vc3_matroska_codec_id_for_cid(self.settings.selected_cid())
    }

    pub fn last_slice_bands(&self) -> usize {
        self.encoder.last_slice_bands()
    }

    pub fn last_workers_used(&self) -> usize {
        self.encoder.last_workers_used()
    }

    /// Encode three planes only when the selected profile does not require alpha.
    pub fn encode_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> R<Vec<u8>> {
        self.encode_yuv420p_with_alpha_checked(y, u, v, None)
    }

    /// Encode 8-bit planar 4:2:0 with an independent alpha plane when required.
    pub fn encode_yuv420p_with_alpha_checked(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        alpha_u8: Option<&[u8]>,
    ) -> R<Vec<u8>> {
        let width = self.settings.width;
        let height = self.settings.height;
        let w = width as usize;
        let h = height as usize;
        let cw = w / self.settings.chroma.horizontal_divisor();
        let ch = h / self.settings.chroma.vertical_divisor();
        let shift = u32::from(self.settings.bit_depth.saturating_sub(8));
        if y.len() < w * h || u.len() < (w / 2) * (h / 2) || v.len() < (w / 2) * (h / 2) {
            return Err("VC-3 input planar YUV420p buffer is truncated".into());
        }
        let _input = BudgetLease::reserve("VC-3 recording planes", (w * h * 8) as u64, false)?;
        let luma = resample_u8_to_u16(y, w, h, w, h, shift);
        let cb = resample_u8_to_u16(u, w / 2, h / 2, cw, ch, shift);
        let cr = resample_u8_to_u16(v, w / 2, h / 2, cw, ch, shift);
        let alpha_depth = self.settings.effective_alpha_bit_depth();
        let alpha_shift = u32::from(alpha_depth.saturating_sub(8));
        let alpha = if self.settings.alpha {
            match alpha_u8 {
                Some(a) => {
                    if a.len() < w * h {
                        return Err("VC-3 input alpha plane is truncated".into());
                    }
                    Some(resample_u8_to_u16(a, w, h, w, h, alpha_shift))
                }
                None => return Err("VC-3 alpha recording requires an alpha plane".into()),
            }
        } else {
            None
        };
        let mut picture = Vc3Picture::new(width, height, self.settings.bit_depth, luma, cb, cr, alpha);
        if self.settings.alpha {
            picture = picture.with_alpha_bit_depth(alpha_depth);
        }
        self.encode_picture(&picture)
    }

    /// Encode one explicit `Vc3Picture` with full depth, sampling, and real alpha.
    pub fn encode_picture(&mut self, picture: &Vc3Picture) -> R<Vec<u8>> {
        Ok(self.encode_with_info(picture, None)?.bytes)
    }

    pub fn encode_with_info(
        &mut self, picture: &Vc3Picture, stop: Option<&AtomicBool>,
    ) -> R<Vc3EncodedFrame> {
        let frame = self.encoder.encode_frame_with_cancel(picture, stop)?;
        // The repeat-frame cache outlives the encoder scratch space.
        if let Some(cached) = self.last_frame_bytes.as_mut().filter(|v| v.capacity() >= frame.bytes.len()) {
            cached.clear();
            cached.extend_from_slice(&frame.bytes);
        } else {
            let lease = BudgetLease::reserve("VC-3 repeated frame", frame.bytes.len() as u64, false)?;
            let mut cached = Vec::new();
            cached.try_reserve_exact(frame.bytes.len()).map_err(|e| e.to_string())?;
            cached.extend_from_slice(&frame.bytes);
            self.last_frame_bytes = Some(cached);
            self.last_frame_lease = lease;
        }
        Ok(frame)
    }
}

// ---------------------------------------------------------------------------
// Elementary Stream I/O (Raw Concatenated SMPTE VC-3 Frames)
// ---------------------------------------------------------------------------

/// Seekable elementary-stream index. Only byte ranges are retained. A field
/// pair is exposed as one picture, including when a fixed quantiser made
/// either coding unit larger than the nominal size.
pub struct Vc3StreamIndex {
    spans: Vec<(u64, usize)>,
    _lease: BudgetLease,
}

fn read_at(file: &mut File, offset: u64, buf: &mut [u8]) -> R<()> {
    file.seek(SeekFrom::Start(offset)).and_then(|_| file.read_exact(buf))
        .map_err(|e| format!("Cannot read VC-3 stream at {offset}: {e}"))
}

pub fn has_vc3_prefix(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && bytes[0..2] == [0, 0] && matches!(bytes[4], 1..=3)
        && matches!(bytes[5] & 3, 1..=3) && bytes[6] & 0xc0 == 0x80 && bytes[7] & 0xf8 == 0xa0
}

fn find_in_file(
    file: &mut File, mut at: u64, end: u64, width: usize, matches: impl Fn(&[u8]) -> bool,
    stop: Option<&AtomicBool>,
) -> R<Option<u64>> {
    let mut buf = [0u8; 8192];
    while end.saturating_sub(at) >= width as u64 {
        check_cancel(stop)?;
        let n = (end - at).min(buf.len() as u64) as usize;
        read_at(file, at, &mut buf[..n])?;
        if let Some(i) = buf[..n].windows(width).position(&matches) {
            return Ok(Some(at + i as u64));
        }
        at += (n + 1 - width) as u64;
    }
    Ok(None)
}

fn coding_unit_end(
    file: &mut File, at: u64, end: u64, stop: Option<&AtomicBool>,
) -> R<(u64, u8)> {
    let mut prefix = [0; SHORT_HEADER_DATA_OFFSET];
    read_at(file, at, &mut prefix)?;
    let len = u32::from_be_bytes(prefix[..4].try_into().unwrap()) as usize;
    if len < prefix.len() || len as u64 > end - at || !has_vc3_prefix(&prefix) {
        return Err(format!("Invalid VC-3 header at offset {at}"));
    }
    let _header = BudgetLease::reserve("VC-3 header", len as u64, false)?;
    let mut header = Vec::new();
    header.try_reserve_exact(len).map_err(|e| e.to_string())?;
    header.resize(len, 0);
    header[..prefix.len()].copy_from_slice(&prefix);
    read_at(file, at + prefix.len() as u64, &mut header[prefix.len()..])?;
    let hdr = parse_smpte_header(&header)?;
    let nominal = smpte_coding_unit_size(hdr.cid, hdr.width as usize,
        hdr.unit_height as usize, hdr.alpha, hdr.field_coded) as u64;
    let last = ROW_TABLE_OFFSET + (hdr.mb_h - 1) * 4;
    let offset = u32::from_be_bytes(header[last..last + 4].try_into().unwrap());
    let from = at + len as u64 + u64::from(offset);
    let mut marker = [0; 4];
    if nominal <= end - at && at + nominal >= from + 4 {
        read_at(file, at + nominal - 4, &mut marker)?;
        if marker == VC3_EOF_MARKER {
            return Ok((at + nominal, hdr.ffc));
        }
    }
    if let Some(pos) = find_in_file(file, from, end, 4, |b| b == VC3_EOF_MARKER, stop)? {
        return Ok((pos + 4, hdr.ffc));
    }
    // A standalone unit may have had its terminal marker stripped.
    if from < end && end - at >= nominal.saturating_sub(4) {
        return Ok(((at + nominal).min(end), hdr.ffc));
    }
    Err(format!("Truncated VC-3 coding unit at offset {at}"))
}

impl Vc3StreamIndex {
    pub fn read(file: &mut File, scan_container: bool, limit: usize, stop: Option<&AtomicBool>) -> R<Self> {
        let end = file.metadata().map_err(|e| e.to_string())?.len();
        let mut at = 0;
        let mut spans = Vec::new();
        let mut lease = BudgetLease::empty();
        while at < end && (limit == 0 || spans.len() < limit) {
            check_cancel(stop)?;
            if scan_container {
                let Some(next) = find_in_file(file, at, end, 8, has_vc3_prefix, stop)? else { break };
                at = next;
            }
            let (mut next, field) = coding_unit_end(file, at, end, stop)?;
            if field != 1 {
                let (after, other) = coding_unit_end(file, next, end, stop)?;
                if other == 1 || other == field {
                    return Err("Missing complementary VC-3 field".into());
                }
                next = after;
            }
            if spans.len() == spans.capacity() {
                let add = spans.len().max(1);
                lease.resize("VC-3 index", (spans.len() + add) as u64 * 16, false)?;
                spans.try_reserve_exact(add).map_err(|e| e.to_string())?;
            }
            spans.push((at, usize::try_from(next - at).map_err(|e| e.to_string())?));
            at = next;
        }
        if spans.is_empty() {
            return Err("Source contains no SMPTE VC-3 frames".into());
        }
        Ok(Self { spans, _lease: lease })
    }

    pub fn len(&self) -> usize { self.spans.len() }

    pub fn sample_size(&self, index: usize) -> usize { self.spans[index].1 }

    pub fn sample(&self, file: &mut File, index: usize) -> R<Vec<u8>> {
        let &(offset, size) = self.spans.get(index).ok_or("VC-3 frame index outside stream")?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(size).map_err(|e| e.to_string())?;
        buf.resize(size, 0);
        read_at(file, offset, &mut buf)?;
        Ok(buf)
    }
}

/// Read raw concatenated SMPTE VC-3 access units from a bare `.vc3` stream.
///
/// `frame_count == 0` reads every frame in the file without any artificial cap.
pub fn read_vc3_stream(path: &Path, frame_count: usize) -> R<Vec<Vec<u8>>> {
    let mut file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let index = Vc3StreamIndex::read(&mut file, false, frame_count, None)?;
    let _lease = BudgetLease::reserve("VC-3 stream", index.spans.iter().map(|s| s.1 as u64 + 24).sum(), false)?;
    (0..index.len()).map(|i| index.sample(&mut file, i)).collect()
}

/// Split raw concatenated SMPTE VC-3 frames from a byte slice.
pub fn split_vc3_elementary_stream(bytes: &[u8], frame_count: usize) -> R<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while cursor + SHORT_HEADER_DATA_OFFSET <= bytes.len()
        && (frame_count == 0 || out.len() < frame_count)
    {
        let len = vc3_access_unit_length(&bytes[cursor..])?;
        if len < SHORT_HEADER_DATA_OFFSET || cursor + len > bytes.len() {
            return Err(format!(
                "SMPTE VC-3 frame at offset {cursor} declares length {len} past end of stream"
            ));
        }
        out.push(bytes[cursor..cursor + len].to_vec());
        cursor += len;
    }
    Ok(out)
}

/// Write raw concatenated SMPTE VC-3 frames to a file (zero private prefix).
pub fn write_vc3_stream(path: &Path, frames: &[Vc3EncodedFrame]) -> R<usize> {
    write_units(path, frames.iter().map(|frame| frame.bytes.as_slice()))
}

/// Write raw concatenated SMPTE VC-3 access units directly to disk.
pub fn write_vc3_access_units(path: &Path, units: &[Vec<u8>]) -> R<usize> {
    write_units(path, units.iter().map(Vec::as_slice))
}

fn write_units<'a>(path: &Path, units: impl Iterator<Item = &'a [u8]>) -> R<usize> {
    let mut file = File::create(path).map_err(|e| format!("Cannot create {}: {e}", path.display()))?;
    let mut total = 0;
    for unit in units {
        file.write_all(unit).map_err(|e| format!("Cannot write {}: {e}", path.display()))?;
        total += unit.len();
    }
    Ok(total)
}

/// Measure PSNR of one decoded plane against a reference.
pub fn vc3_plane_psnr(
    decoded: &DecodedVc3Frame,
    reference: &[u16],
    component: Vc3PlaneComponent,
) -> f64 {
    decoded.psnr(reference, component)
}

/// Build a JSON summary report for one encode or probe operation.
pub fn vc3_encode_report(infos: &[Vc3FrameInfo], elapsed_us: u64) -> Value {
    let frames = infos.len();
    let bytes: u64 = infos.iter().map(|info| info.bytes as u64).sum();
    let seconds = infos.iter().try_fold(0.0, |sum, info| {
        info.frame_rate.map(|(n, d)| sum + f64::from(d) / f64::from(n))
    });
    let mean_bitrate = seconds.filter(|&s| s > 0.0)
        .map(|s| (bytes as f64 * 8.0 / s / 1000.0).round() / 1000.0);
    json!({
        "codec": "vc3",
        "family": infos.first().map(|i| i.family.label()).unwrap_or("vc3_hr"),
        "frames": frames,
        "bytes": bytes,
        "mean_bitrate_mbps": mean_bitrate,
        "elapsed_us": elapsed_us,
        "frames_detail": infos.iter().map(Vc3FrameInfo::to_json).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pattern(width: usize, height: usize, depth: u8, salt: u32) -> Vec<u16> {
        let peak = (1u32 << depth) - 1;
        let shift = depth.saturating_sub(8);
        (0..width * height)
            .map(|idx| {
                let x = (idx % width) as u32;
                let y = (idx / width) as u32;
                let base = ((x * 3 + y * 5 + salt * 19) % 220 + 16) as u32;
                ((base << shift).min(peak)) as u16
            })
            .collect()
    }

    fn test_picture(width: u32, height: u32, depth: u8, chroma: Vc3Chroma, alpha: bool) -> Vc3Picture {
        let w = width as usize;
        let h = height as usize;
        let cw = w / chroma.horizontal_divisor();
        let ch = h / chroma.vertical_divisor();
        Vc3Picture::new(
            width,
            height,
            depth,
            test_pattern(w, h, depth, 1),
            test_pattern(cw, ch, depth, 7),
            test_pattern(cw, ch, depth, 13),
            alpha.then(|| {
                let peak = (1u32 << depth) - 1;
                (0..w * h)
                    .map(|idx| {
                        let row = idx / w;
                        if (row / 16) % 2 == 0 {
                            (peak * 7 / 8) as u16
                        } else {
                            (peak / 8) as u16
                        }
                    })
                    .collect()
            }),
        )
    }

    #[test]
    fn cancelled_frames_and_saturated_slices_do_not_advance_the_encoder() {
        let cfg = Vc3Settings { width: 64, height: 64, ..Vc3Settings::default() };
        let picture = test_picture(64, 64, 10, Vc3Chroma::Yuv422, false);
        let mut encoder = Vc3Encoder::new(&cfg).unwrap();
        let stop = AtomicBool::new(true);
        let err = encoder.encode_frame_with_cancel(&picture, Some(&stop)).unwrap_err();
        assert!(err.contains("cancel"));
        assert_eq!(encoder.frames(), 0);
        let coded = encoder.encode_frame(&picture).unwrap();
        assert_eq!(coded.info.frame_number, 0);
        assert!(decode_vc3_frame_with_cancel(&coded.bytes, Some(&stop)).unwrap_err().contains("cancel"));
        assert!(decode_vc3_frame(&coded.bytes).is_ok());
        for rate_control in [true, false] {
            let limit = Vc3Settings { max_slice_bytes: 1, rate_control, ..cfg.clone() };
            let mut encoder = Vc3Encoder::new(&limit).unwrap();
            assert!(encoder.encode_frame(&picture).unwrap_err().contains("max_slice_bytes"));
            assert_eq!(encoder.frames(), 0);
            assert_eq!(encoder.bytes_written(), 0);
        }
    }

    #[test]
    fn sixteen_bit_input_reaches_the_transform_before_quantisation() {
        let settings = Vc3Settings { width: 64, height: 64, bit_depth: 16, ..Vc3Settings::default() };
        let mut encoder = Vc3Encoder::new(&settings).unwrap();
        let mut pic = Vc3Picture::uniform(64, 64, 16, Vc3Chroma::Yuv422, false);
        let neutral = encoder.encode_frame(&pic).unwrap();
        // The two patches have the same rounded 12-bit sample, but the DC
        // coefficient of the second is one quantisation step higher.
        pic.luma.fill(32775);
        let changed = encoder.encode_frame(&pic).unwrap();
        assert_ne!(neutral.bytes, changed.bytes);
        assert_eq!(changed.info.wire_bit_depth, 12);
        let decoded = decode_vc3_frame(&changed.bytes).unwrap();
        assert!(decoded.luma.iter().all(|&v| v.abs_diff(32775) <= 1));
    }

    #[test]
    fn published_profiles_are_neutral_and_complete() {
        let names = vc3_profile_names();
        for required in [
            "vc3_hr_lb_185M",
            "vc3_hr_sq_185M",
            "vc3_hr_hq_220M",
            "vc3_hr_hqx_440M",
            "vc3_hr_444_730M",
            "vc3_hd_1920x1080_185M",
        ] {
            assert!(
                names.iter().any(|n| n == required),
                "missing required neutral VC-3 profile {required}"
            );
        }
        assert!(names.iter().all(|n| !n.contains("dnx")));
        assert!(vc3_profile_by_name("vc3_hr_hq_220M").is_some());
    }

    #[test]
    fn smpte_vc3_round_trips_all_depths_and_samplings() {
        let cases: [(Vc3Family, u32, u32, u8, Vc3Chroma, bool); 8] = [
            (Vc3Family::Hd, 1920, 1080, 8, Vc3Chroma::Yuv422, false),
            (Vc3Family::Hd, 1920, 1080, 10, Vc3Chroma::Yuv422, false),
            (Vc3Family::Hr, 320, 240, 8, Vc3Chroma::Yuv422, false),
            (Vc3Family::Hr, 320, 240, 10, Vc3Chroma::Yuv422, false),
            (Vc3Family::Hr, 320, 240, 10, Vc3Chroma::Yuv444, true),
            (Vc3Family::Hr, 320, 240, 12, Vc3Chroma::Yuv444, true),
            (Vc3Family::Hr, 320, 240, 16, Vc3Chroma::Rgb, false),
            (Vc3Family::Hr, 320, 240, 8, Vc3Chroma::Yuv420, false),
        ];
        for (family, w, h, depth, chroma, alpha) in cases {
            let settings = Vc3Settings {
                family,
                width: w,
                height: h,
                bit_depth: depth,
                chroma,
                alpha,
                bitrate_mbps: 220,
                ..Vc3Settings::default()
            };
            let src = test_picture(w, h, depth, chroma, alpha);
            let mut enc = Vc3Encoder::new(&settings).expect("encoder");
            let frame = enc.encode_frame(&src).expect("encode");
            assert_eq!(&frame.bytes[0..4], &0x0280u32.to_be_bytes());
            assert_eq!(&frame.bytes[frame.bytes.len() - 4..], &VC3_EOF_MARKER);
            let dec = decode_vc3_frame(&frame.bytes).expect("decode");
            assert_eq!(dec.width, w);
            assert_eq!(dec.height, h);
            assert_eq!(dec.bit_depth, depth);
            assert_eq!(dec.alpha, alpha);
            let psnr = dec.psnr(&src.luma, Vc3PlaneComponent::Luma);
            assert!(
                psnr > 32.0,
                "{family:?} {depth}-bit {chroma:?} luma PSNR was {psnr:.2} dB"
            );
            if alpha {
                let a_psnr = dec.psnr(src.alpha.as_ref().unwrap(), Vc3PlaneComponent::Alpha);
                assert!(a_psnr > 32.0, "alpha PSNR was {a_psnr:.2} dB");
            }
        }
    }

    #[test]
    fn truncated_or_invalid_frames_fail_cleanly_without_panicking() {
        assert!(decode_vc3_frame(&[]).is_err());
        assert!(decode_vc3_frame(&[0u8; 640]).is_err());
        assert!(probe_vc3_frame(b"VC3\x01garbage").is_err());
    }

    #[test]
    fn interlaced_field_coding_round_trips_hd_and_ri_profiles() {
        let cases: [(Vc3Family, u32, u32, u8, u32, u32, usize); 5] = [
            (Vc3Family::Hd, 1920, 1080, 8, 185, 1243, 917_504),
            (Vc3Family::Hd, 1920, 1080, 8, 120, 1242, 606_208),
            (Vc3Family::Hd, 1920, 1080, 10, 185, 1241, 917_504),
            (Vc3Family::Hd, 1440, 1080, 8, 120, 1244, 606_208),
            (Vc3Family::Hr, 320, 240, 8, 145, 1272, 24_576),
        ];
        for (family, w, h, depth, mbps, expected_cid, min_or_exact_bytes) in cases {
            let settings = Vc3Settings {
                family,
                width: w,
                height: h,
                bit_depth: depth,
                chroma: Vc3Chroma::Yuv422,
                interlaced: true,
                bitrate_mbps: mbps,
                ..Vc3Settings::default()
            };
            assert_eq!(settings.selected_cid(), expected_cid);
            // Build picture with distinct top (even) and bottom (odd) field content.
            let wi = w as usize;
            let hi = h as usize;
            let cw = wi / 2;
            let peak = (1u32 << depth) - 1;
            let shift = depth.saturating_sub(8);
            let mut luma = vec![0u16; wi * hi];
            for row in 0..hi {
                for col in 0..wi {
                    let base = if (row & 1) == 0 {
                        ((col * 160 / wi) + 32) as u32
                    } else {
                        (200usize.saturating_sub(col * 160 / wi) + 16) as u32
                    };
                    luma[row * wi + col] = ((base << shift).min(peak)) as u16;
                }
            }
            let src = Vc3Picture::new(
                w,
                h,
                depth,
                luma,
                test_pattern(cw, hi, depth, 5),
                test_pattern(cw, hi, depth, 11),
                None,
            );
            let mut enc = Vc3Encoder::new(&settings).expect("interlaced encoder");
            let frame = enc.encode_frame(&src).expect("interlaced encode");
            assert_eq!(frame.info.cid, expected_cid);
            assert!(frame.info.interlaced);
            if family == Vc3Family::Hd {
                assert_eq!(frame.bytes.len(), min_or_exact_bytes);
                assert_eq!(frame.bytes[4], 0x01);
            }
            assert_eq!(frame.bytes[5], 0x02);
            assert_eq!(frame.bytes[0x22], 0x8C);
            let cu0_len = vc3_coding_unit_length(&frame.bytes).expect("cu0 len");
            assert_eq!(frame.bytes[cu0_len + 5], 0x03);
            assert_eq!(vc3_access_unit_length(&frame.bytes).expect("au len"), frame.bytes.len());

            let probed = probe_vc3_frame(&frame.bytes).expect("probe interlaced");
            assert_eq!(probed.width, w);
            assert_eq!(probed.height, h);
            assert!(probed.interlaced);

            let dec = decode_vc3_frame(&frame.bytes).expect("decode interlaced");
            assert_eq!(dec.width, w);
            assert_eq!(dec.height, h);
            assert!(dec.interlaced);
            let psnr = dec.psnr(&src.luma, Vc3PlaneComponent::Luma);
            assert!(
                psnr > 32.0,
                "interlaced CID {expected_cid} luma PSNR was {psnr:.2} dB"
            );
        }
    }

    #[test]
    fn normative_alpha_signals_byte_0x07_bit_0_without_private_extension() {
        for (depth, chroma, mbps, expected_cid) in [
            (10u8, Vc3Chroma::Yuv444, 440u32, 1270u32),
            (12, Vc3Chroma::Yuv444, 730, 1270),
            (10, Vc3Chroma::Yuv422, 220, 1271),
            (8, Vc3Chroma::Yuv422, 145, 1272),
            (8, Vc3Chroma::Yuv422, 45, 1273),
        ] {
            let settings = Vc3Settings {
                family: Vc3Family::Hr,
                width: 320,
                height: 240,
                bit_depth: depth,
                chroma,
                alpha: true,
                bitrate_mbps: mbps,
                ..Vc3Settings::default()
            };
            assert_eq!(settings.selected_cid(), expected_cid);
            let src = test_picture(320, 240, depth, chroma, true);
            let mut enc = Vc3Encoder::new(&settings).expect("alpha encoder");
            let frame = enc.encode_frame(&src).expect("alpha encode");
            assert_eq!(frame.bytes[0x07], 0xA1);
            assert_eq!(frame.bytes[0x24] & 0x01, 0);
            assert_eq!(&frame.bytes[0x30..0x38], &[0u8; 8]);
            assert!(!frame.bytes.windows(4).any(|w| w == b"VC3A"));

            let dec = decode_vc3_frame(&frame.bytes).expect("alpha decode");
            assert!(dec.alpha);
            assert!(dec.psnr(&src.luma, Vc3PlaneComponent::Luma) > 32.0);
            assert!(dec.psnr(src.alpha.as_ref().unwrap(), Vc3PlaneComponent::Alpha) > 32.0);
        }
    }

    #[test]
    fn json_settings_refuse_out_of_range_wrapping_values() {
        for bad in [
            json!({"width": 4294969216u64}),
            json!({"height": 4294968376u64}),
            json!({"width": 4294967296u64}),
            json!({"bitrate_mbps": 4294967481u64}),
            json!({"bit_depth": 264u64}),
            json!({"bit_depth": "266"}),
            json!({"bit_depth": 7}),
            json!({"bit_depth": 17}),
            json!({"alpha_bit_depth": 7}),
            json!({"alpha_bit_depth": 17}),
            json!({"lossless_alpha": true, "alpha": false}),
            json!({"intra_quantisation_bias": 4294967296i64}),
            json!({"intra_quantisation_bias": -4294967296i64}),
            json!({"quantisation_scale": 65540u64}),
            json!({"quantisation_scale": 3000u64}),
            json!({"max_slice_bytes": 4294967360u64}),
            json!({"frame_rate": 4294967321u64}),
            json!({"frame_rate": [25, 0]}),
            json!({"width": -1920i64}),
        ] {
            assert!(
                Vc3Settings::from_json(&bad).is_err(),
                "expected Vc3Settings::from_json to refuse {bad}"
            );
        }
    }

    #[test]
    fn intra_quantisation_bias_accepts_full_i32_range_without_panicking() {
        for bias in [i32::MIN, i32::MIN + 1, -128, -65, -64, 0, 64, 65, 128, i32::MAX] {
            let parsed = Vc3Settings::from_json(&json!({
                "width": 32,
                "height": 16,
                "bit_depth": 8,
                "intra_quantisation_bias": bias
            }))
            .unwrap_or_else(|e| panic!("i32 bias {bias} must validate without arbitrary cap: {e}"));
            assert_eq!(parsed.intra_quantisation_bias, bias);
            let mut enc = Vc3Encoder::new(&parsed).expect("encoder");
            let pic = test_picture(32, 16, 8, Vc3Chroma::Yuv422, false);
            let coded = enc.encode_frame(&pic).expect("encode with extreme bias");
            let dec = decode_vc3_frame(&coded.bytes).expect("decode with extreme bias");
            assert_eq!((dec.width, dec.height), (32, 16));
        }
        for out_of_i32 in [4294967296i64, -4294967296i64] {
            assert!(
                Vc3Settings::from_json(&json!({"intra_quantisation_bias": out_of_i32})).is_err(),
                "out-of-i32 bias {out_of_i32} must be refused"
            );
        }
    }

    #[test]
    fn published_profiles_cache_never_leaks_across_repeated_encodes() {
        let ptr_first = published_vc3_profiles_ref().as_ptr();
        let count_first = published_vc3_profiles_ref().len();
        assert!(count_first >= 70, "expected full HD+1080i+HR profile catalog");
        assert!(vc3_profile_by_name("vc3_hd_1920x1080i_185M").is_some());
        assert!(vc3_profile_by_name("vc3_hd_10bit_1920x1080i_185M").is_some());

        let settings = Vc3Settings {
            family: Vc3Family::Hr,
            width: 32,
            height: 16,
            bit_depth: 8,
            chroma: Vc3Chroma::Yuv422,
            bitrate_mbps: 36,
            rate_control: false,
            quantisation_scale: Some(8),
            ..Vc3Settings::default()
        };
        let pic = Vc3Picture::uniform(32, 16, 8, Vc3Chroma::Yuv422, false);
        let mut enc = Vc3Encoder::new(&settings).expect("encoder");
        for _ in 0..200 {
            let _ = enc.encode_frame(&pic).expect("encode");
            assert_eq!(published_vc3_profiles_ref().as_ptr(), ptr_first);
            assert_eq!(published_vc3_profiles_ref().len(), count_first);
        }
    }

    #[test]
    fn interlaced_alpha_selects_hd_cid_and_rejects_progressive_cid_combos() {
        // 1080i 4:2:2 with alpha selects compatible HD CIDs (1241, 1242, 1243, 1244)
        // for both explicit HD family and default HR family.
        let valid_cases: [(Vc3Family, u32, u32, u8, u32, u32, usize); 5] = [
            (Vc3Family::Hr, 1920, 1080, 8, 185, 1243, 1_376_256),
            (Vc3Family::Hd, 1920, 1080, 8, 185, 1243, 1_376_256),
            (Vc3Family::Hr, 1920, 1080, 8, 120, 1242, 909_312),
            (Vc3Family::Hr, 1920, 1080, 10, 185, 1241, 1_376_256),
            (Vc3Family::Hr, 1440, 1080, 8, 120, 1244, 909_312),
        ];
        for (family, w, h, depth, mbps, expected_cid, expected_bytes) in valid_cases {
            let settings = Vc3Settings {
                family,
                width: w,
                height: h,
                bit_depth: depth,
                chroma: Vc3Chroma::Yuv422,
                alpha: true,
                interlaced: true,
                bitrate_mbps: mbps,
                ..Vc3Settings::default()
            };
            assert_eq!(settings.selected_cid(), expected_cid);
            assert_eq!(settings.effective_family(), Vc3Family::Hd);
            settings.validate().expect("1080i alpha must validate");

            // Build an interlaced picture with distinct top (even) and bottom (odd)
            // fields and an independent alpha matte so field interleaving is verified.
            let wi = w as usize;
            let hi = h as usize;
            let cw = wi / 2;
            let peak = (1u32 << depth) - 1;
            let shift = depth.saturating_sub(8);
            let mut luma = vec![0u16; wi * hi];
            let mut alpha = vec![0u16; wi * hi];
            for row in 0..hi {
                let a_val = if ((row / 16) + (row & 1)) % 2 == 0 {
                    (peak * 7 / 8) as u16
                } else {
                    (peak / 8) as u16
                };
                for col in 0..wi {
                    let base = if (row & 1) == 0 {
                        ((col * 160 / wi) + 32) as u32
                    } else {
                        (200usize.saturating_sub(col * 160 / wi) + 16) as u32
                    };
                    luma[row * wi + col] = ((base << shift).min(peak)) as u16;
                    alpha[row * wi + col] = a_val;
                }
            }
            let src = Vc3Picture::new(
                w,
                h,
                depth,
                luma,
                test_pattern(cw, hi, depth, 5),
                test_pattern(cw, hi, depth, 11),
                Some(alpha),
            );
            let mut enc = Vc3Encoder::new(&settings).expect("interlaced alpha encoder");
            let frame = enc.encode_frame(&src).expect("interlaced alpha encode");
            assert_eq!(frame.info.cid, expected_cid);
            assert_eq!(frame.info.family, Vc3Family::Hd);
            assert!(frame.info.interlaced);
            assert!(frame.info.alpha);
            assert_eq!(frame.bytes.len(), expected_bytes);
            assert_eq!(frame.bytes[0x07], 0xA1, "Field 0 must signal normative ALP=1");
            assert_eq!(frame.bytes[5], 0x02, "Field 0 FFC");
            let cu0_len = vc3_coding_unit_length(&frame.bytes).expect("cu0 len");
            assert_eq!(cu0_len, expected_bytes / 2);
            assert_eq!(frame.bytes[cu0_len + 0x07], 0xA1, "Field 1 must signal normative ALP=1");
            assert_eq!(frame.bytes[cu0_len + 5], 0x03, "Field 1 FFC");

            let probed = probe_vc3_frame(&frame.bytes).expect("probe 1080i alpha");
            assert_eq!(probed.cid, expected_cid);
            assert_eq!(probed.family, Vc3Family::Hd);
            assert_eq!(probed.width, w);
            assert_eq!(probed.height, h);
            assert_eq!(probed.bit_depth, depth);
            assert!(probed.interlaced);
            assert!(probed.alpha);

            let dec = decode_vc3_frame(&frame.bytes).expect("decode 1080i alpha");
            assert_eq!(dec.cid, expected_cid);
            assert!(dec.interlaced);
            assert!(dec.alpha);
            let luma_psnr = dec.psnr(&src.luma, Vc3PlaneComponent::Luma);
            let alpha_psnr = dec.psnr(src.alpha.as_ref().unwrap(), Vc3PlaneComponent::Alpha);
            assert!(
                luma_psnr > 32.0,
                "CID {expected_cid} {w}x{h}i {depth}-bit {mbps}M q={} luma PSNR={luma_psnr:.2} dB (alpha={alpha_psnr:.2} dB)",
                frame.info.quantisation_scale
            );
            assert!(
                alpha_psnr > 32.0,
                "CID {expected_cid} {w}x{h}i {depth}-bit {mbps}M q={} alpha PSNR={alpha_psnr:.2} dB (luma={luma_psnr:.2} dB)",
                frame.info.quantisation_scale
            );
        }

        // Non-HD interlaced + alpha combinations that would fall back to progressive CIDs
        // must be explicitly rejected in both validate() and Vc3Encoder::new().
        for invalid in [
            Vc3Settings {
                family: Vc3Family::Hr,
                width: 320,
                height: 240,
                bit_depth: 8,
                chroma: Vc3Chroma::Yuv422,
                alpha: true,
                interlaced: true,
                bitrate_mbps: 145,
                ..Vc3Settings::default()
            },
            Vc3Settings {
                family: Vc3Family::Hr,
                width: 1920,
                height: 1080,
                bit_depth: 10,
                chroma: Vc3Chroma::Yuv444,
                alpha: true,
                interlaced: true,
                bitrate_mbps: 440,
                ..Vc3Settings::default()
            },
            Vc3Settings {
                family: Vc3Family::Hr,
                width: 1440,
                height: 1080,
                bit_depth: 12,
                chroma: Vc3Chroma::Yuv422,
                alpha: true,
                interlaced: true,
                bitrate_mbps: 440,
                ..Vc3Settings::default()
            },
        ] {
            assert!(
                invalid.validate().is_err(),
                "interlaced+alpha on progressive CID {} must be rejected",
                invalid.selected_cid()
            );
            assert!(Vc3Encoder::new(&invalid).is_err());
        }
    }

    #[test]
    fn sample_entry_fourcc_follows_effective_cid() {
        // Default HR family with 1080i 4:2:2 selects HD CID 1243 -> AVdn.
        let hr_1080i = Vc3Settings {
            family: Vc3Family::Hr,
            width: 1920,
            height: 1080,
            bit_depth: 8,
            chroma: Vc3Chroma::Yuv422,
            interlaced: true,
            bitrate_mbps: 185,
            ..Vc3Settings::default()
        };
        assert_eq!(hr_1080i.selected_cid(), 1243);
        let enc_1080i = Vc3MezzanineEncoder::new(1920, 1080, &hr_1080i).expect("1080i enc");
        assert_eq!(enc_1080i.fourcc(), *b"AVdn");
        assert_eq!(enc_1080i.codec_id(), "V_MS/VFW/FOURCC/AVdn");

        // Explicit HD family with non-HD 320x240 raster selects HR CID 1271 -> AVdh.
        let hd_320 = Vc3Settings {
            family: Vc3Family::Hd,
            width: 320,
            height: 240,
            bit_depth: 10,
            chroma: Vc3Chroma::Yuv422,
            bitrate_mbps: 145,
            ..Vc3Settings::default()
        };
        assert_eq!(hd_320.selected_cid(), 1271);
        let enc_320 = Vc3MezzanineEncoder::new(320, 240, &hd_320).expect("320 enc");
        assert_eq!(enc_320.fourcc(), *b"AVdh");
        assert_eq!(enc_320.codec_id(), "V_MS/VFW/FOURCC/AVdh");
    }

    #[test]
    fn rate_control_disabled_honors_fixed_quantization_under_tight_budget() {
        // High-frequency textured picture that exceeds a 36M LB row budget at q=1.
        let w = 320usize;
        let h = 240usize;
        let mut luma = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let hash = ((x.wrapping_mul(73) ^ y.wrapping_mul(151))
                    .wrapping_add((x ^ y).wrapping_mul(29)))
                    % 220;
                luma[y * w + x] = (16 + hash) as u16;
            }
        }
        let cw = w / 2;
        let cb = test_pattern(cw, h, 8, 3);
        let cr = test_pattern(cw, h, 8, 9);
        let pic = Vc3Picture::new(w as u32, h as u32, 8, luma, cb, cr, None);

        let fixed_settings = Vc3Settings {
            family: Vc3Family::Hr,
            width: w as u32,
            height: h as u32,
            bit_depth: 8,
            chroma: Vc3Chroma::Yuv422,
            bitrate_mbps: 36,
            rate_control: false,
            quantisation_scale: Some(1),
            ..Vc3Settings::default()
        };
        let rc_settings = Vc3Settings {
            rate_control: true,
            ..fixed_settings.clone()
        };

        let mut fixed_enc = Vc3Encoder::new(&fixed_settings).expect("fixed enc");
        let fixed_frame = fixed_enc.encode_frame(&pic).expect("fixed encode");
        let mut rc_enc = Vc3Encoder::new(&rc_settings).expect("rc enc");
        let rc_frame = rc_enc.encode_frame(&pic).expect("rc encode");

        assert_eq!(fixed_frame.info.quantisation_scale, 1);
        assert!(
            rc_frame.info.quantisation_scale > 1,
            "rate_control=true should have raised q on complex texture, got {}",
            rc_frame.info.quantisation_scale
        );
        assert!(
            fixed_frame.bytes.len() > rc_frame.bytes.len(),
            "fixed q=1 stream ({} B) should exceed rate-controlled 36M stream ({} B)",
            fixed_frame.bytes.len(),
            rc_frame.bytes.len()
        );

        // Verify EVERY macroblock row header in fixed_frame carries q == 1.
        let hdr = parse_smpte_header(&fixed_frame.bytes).expect("hdr");
        for row in 0..hdr.mb_h {
            let t = ROW_TABLE_OFFSET + row * 4;
            let off = u32::from_be_bytes([
                fixed_frame.bytes[t],
                fixed_frame.bytes[t + 1],
                fixed_frame.bytes[t + 2],
                fixed_frame.bytes[t + 3],
            ]) as usize;
            let p = hdr.data_offset + off;
            let row_q = (u16::from(fixed_frame.bytes[p]) << 3)
                | (u16::from(fixed_frame.bytes[p + 1]) >> 5);
            assert_eq!(row_q, 1, "row {row} altered fixed quantizer to {row_q}");
        }

        // Verify probe, multi-frame split, and decode round-trip on oversize fixed-Q frames.
        let probed = probe_vc3_frame(&fixed_frame.bytes).expect("probe fixed-q");
        assert_eq!(probed.quantisation_scale, 1);
        let mut two_frames = Vec::new();
        two_frames.extend_from_slice(&fixed_frame.bytes);
        two_frames.extend_from_slice(&fixed_frame.bytes);
        let split = split_vc3_elementary_stream(&two_frames, 0).expect("split fixed-q stream");
        assert_eq!(split.len(), 2);
        assert_eq!(split[0].len(), fixed_frame.bytes.len());

        let dec_fixed = decode_vc3_frame(&fixed_frame.bytes).expect("decode fixed-q");
        let dec_rc = decode_vc3_frame(&rc_frame.bytes).expect("decode rc");
        assert_eq!(dec_fixed.quantisation_scale, 1);
        assert!(
            dec_fixed.psnr(&pic.luma, Vc3PlaneComponent::Luma)
                > dec_rc.psnr(&pic.luma, Vc3PlaneComponent::Luma),
            "fixed q=1 should preserve higher PSNR than rate-controlled 36M"
        );
    }

    #[test]
    fn slice_count_drives_row_band_partitioning_deterministically() {
        let w = 320u32;
        let h = 240u32;
        let src = test_picture(w, h, 8, Vc3Chroma::Yuv422, false);
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        let mut reference_bytes: Option<Vec<u8>> = None;
        for (requested, expected_bands) in [(1usize, 1usize), (2, 2), (4, 4), (10, 10), (64, 15)] {
            let settings = Vc3Settings {
                family: Vc3Family::Hr,
                width: w,
                height: h,
                bit_depth: 8,
                chroma: Vc3Chroma::Yuv422,
                bitrate_mbps: 145,
                slice_count: requested,
                ..Vc3Settings::default()
            };
            let bands = settings.slice_bands();
            assert_eq!(bands.len(), expected_bands);
            assert_eq!(bands.first().unwrap().0, 0);
            assert_eq!(bands.last().unwrap().1, h as usize);
            for pair in bands.windows(2) {
                assert_eq!(pair[0].1, pair[1].0, "row bands must be contiguous");
                assert_eq!(pair[0].1 % 16, 0, "row bands must align to 16 lines");
            }

            let mut enc = Vc3Encoder::new(&settings).expect("slice enc");
            let frame = enc.encode_frame(&src).expect("slice encode");
            assert_eq!(enc.last_slice_bands(), expected_bands);
            assert_eq!(enc.last_workers_used(), cores.min(expected_bands).max(1));

            if let Some(ref expected) = reference_bytes {
                assert_eq!(
                    &frame.bytes, expected,
                    "slice_count={requested} must assemble bit-for-bit deterministic VC-3 output"
                );
            } else {
                reference_bytes = Some(frame.bytes);
            }
        }
    }

    #[test]
    fn yolo_mode_expands_default_slice_bands_and_workers_across_all_cores() {
        use crate::memory_budget::{
            auto_parallel_encodes, enter_local_config, host_cpu_cores, BudgetConfig, Ceiling,
            ResourceMode,
        };
        let cores = host_cpu_cores();
        let w = 640u32;
        let h = 384u32; // 24 macroblock rows so every host up to 24 cores is fully eligible
        let mb_h = (h as usize).div_ceil(16);
        let src = test_picture(w, h, 8, Vc3Chroma::Yuv422, false);
        let settings = Vc3Settings {
            family: Vc3Family::Hr,
            width: w,
            height: h,
            bit_depth: 8,
            chroma: Vc3Chroma::Yuv422,
            bitrate_mbps: 145,
            ..Vc3Settings::default()
        };
        assert_eq!(settings.slice_count, 0);
        assert_eq!(settings.workers, 0);

        let std_bytes = {
            let _guard = enter_local_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Auto,
                reserve: None,
            });
            let expected_std = auto_parallel_encodes(ResourceMode::Standard, cores);
            assert_eq!(settings.effective_slice_count(), expected_std);
            let mut enc = Vc3Encoder::new(&settings).expect("std enc");
            let frame = enc.encode_frame(&src).expect("std encode");
            assert_eq!(enc.last_slice_bands(), expected_std.min(mb_h));
            assert_eq!(enc.last_workers_used(), expected_std.min(mb_h));
            frame.bytes
        };

        let yolo_bytes = {
            let _guard = enter_local_config(BudgetConfig {
                mode: ResourceMode::Yolo,
                ceiling: Ceiling::Auto,
                reserve: None,
            });
            assert_eq!(settings.effective_slice_count(), cores);
            let mut enc = Vc3Encoder::new(&settings).expect("yolo enc");
            let frame = enc.encode_frame(&src).expect("yolo encode");
            assert_eq!(enc.last_slice_bands(), cores.min(mb_h));
            assert_eq!(enc.last_workers_used(), cores.min(mb_h));
            let dec = decode_vc3_frame(&frame.bytes).expect("yolo decode");
            assert_eq!(dec.workers_used, cores.min(mb_h));
            frame.bytes
        };

        assert_eq!(
            std_bytes, yolo_bytes,
            "Standard and YOLO mode must assemble bit-for-bit deterministic VC-3 output"
        );
    }

    #[test]
    fn explicit_workers_are_honored_without_clamping_to_cores() {
        let cores = crate::memory_budget::host_cpu_cores();
        let requested_workers = cores + 4;
        let w = 640u32;
        let h = 384u32;
        let mb_h = (h as usize).div_ceil(16);
        let src = test_picture(w, h, 8, Vc3Chroma::Yuv422, false);
        let settings = Vc3Settings {
            family: Vc3Family::Hr,
            width: w,
            height: h,
            bit_depth: 8,
            chroma: Vc3Chroma::Yuv422,
            bitrate_mbps: 145,
            workers: requested_workers,
            ..Vc3Settings::default()
        };
        assert_eq!(settings.effective_workers(), requested_workers);
        assert_eq!(settings.effective_slice_count(), requested_workers);

        let mut enc = Vc3Encoder::new(&settings).expect("explicit workers enc");
        let frame = enc.encode_frame(&src).expect("explicit workers encode");
        assert_eq!(enc.last_slice_bands(), requested_workers.min(mb_h));
        assert_eq!(enc.last_workers_used(), requested_workers);

        let dec = decode_vc3_frame_with_workers(&frame.bytes, Some(requested_workers), None)
            .expect("explicit workers decode");
        assert_eq!(dec.workers_used, requested_workers);
        assert!(dec.psnr(&src.luma, Vc3PlaneComponent::Luma) > 34.0);
    }

    #[test]
    fn eight_bit_444_and_rgb_encode_probe_decode_depths_agree() {
        for (chroma, alpha) in [
            (Vc3Chroma::Yuv444, false),
            (Vc3Chroma::Yuv444, true),
            (Vc3Chroma::Rgb, false),
            (Vc3Chroma::Rgb, true),
        ] {
            let settings = Vc3Settings {
                family: Vc3Family::Hr,
                width: 320,
                height: 240,
                bit_depth: 8,
                chroma,
                alpha,
                bitrate_mbps: 365,
                ..Vc3Settings::default()
            };
            assert_eq!(settings.selected_cid(), 1270);
            assert_eq!(settings.wire_bit_depth(), 10);

            let src = test_picture(320, 240, 8, chroma, alpha);
            let mut enc = Vc3Encoder::new(&settings).expect("8-bit 444/rgb enc");
            let frame = enc.encode_frame(&src).expect("8-bit 444/rgb encode");
            assert_eq!(frame.info.cid, 1270);
            assert_eq!(frame.info.bit_depth, 8);
            assert_eq!(frame.bytes[0x21], 0x58, "CID 1270 wire SBD stays 10-bit");
            assert_ne!(frame.bytes[0x24] & FLAG_DEPTH_8BIT_IO, 0);

            let probed = probe_vc3_frame(&frame.bytes).expect("probe 8-bit 444/rgb");
            assert_eq!(probed.cid, 1270);
            assert_eq!(probed.bit_depth, 8);
            assert_eq!(probed.chroma, chroma);
            assert_eq!(probed.alpha, alpha);

            let dec = decode_vc3_frame(&frame.bytes).expect("decode 8-bit 444/rgb");
            assert_eq!(dec.cid, 1270);
            assert_eq!(dec.bit_depth, 8);
            assert_eq!(dec.chroma, chroma);
            assert_eq!(dec.alpha, alpha);
            assert!(dec.luma.iter().all(|&v| v <= 255));
            assert!(
                dec.psnr(&src.luma, Vc3PlaneComponent::Luma) > 34.0,
                "8-bit {chroma:?} alpha={alpha} luma PSNR too low"
            );
            if alpha {
                assert!(
                    dec.psnr(src.alpha.as_ref().unwrap(), Vc3PlaneComponent::Alpha) > 34.0,
                    "8-bit {chroma:?} alpha PSNR too low"
                );
            }
        }
    }

    #[test]
    fn narrow_even_widths_2_through_14_encode_probe_and_decode() {
        let narrow_widths = [2u32, 4, 6, 8, 10, 12, 14];
        let configs: [(u32, u8, Vc3Chroma, bool, bool); 5] = [
            (2, 8, Vc3Chroma::Yuv422, false, false),
            (2, 10, Vc3Chroma::Yuv444, true, false),
            (2, 12, Vc3Chroma::Rgb, false, false),
            (4, 8, Vc3Chroma::Yuv420, false, false),
            (4, 8, Vc3Chroma::Yuv422, false, true),
        ];
        for width in narrow_widths {
            for (height, depth, chroma, alpha, interlaced) in configs {
                let settings = Vc3Settings {
                    family: Vc3Family::Hr,
                    width,
                    height,
                    bit_depth: depth,
                    chroma,
                    alpha,
                    interlaced,
                    bitrate_mbps: 220,
                    ..Vc3Settings::default()
                };
                settings
                    .validate()
                    .unwrap_or_else(|e| panic!("{width}x{height} {depth}-bit {chroma:?} failed validate: {e}"));

                let src = test_picture(width, height, depth, chroma, alpha);
                let mut enc = Vc3Encoder::new(&settings).expect("narrow encoder");
                let frame = enc
                    .encode_frame(&src)
                    .unwrap_or_else(|e| panic!("{width}x{height} {depth}-bit {chroma:?} failed encode: {e}"));
                assert_eq!(frame.info.width, width);
                assert_eq!(frame.info.height, height);
                assert_eq!(
                    vc3_access_unit_length(&frame.bytes).expect("narrow access unit len"),
                    frame.bytes.len()
                );

                let probed = probe_vc3_frame(&frame.bytes)
                    .unwrap_or_else(|e| panic!("{width}x{height} {depth}-bit {chroma:?} failed probe: {e}"));
                assert_eq!(probed.width, width);
                assert_eq!(probed.height, height);
                assert_eq!(probed.bit_depth, depth);
                assert_eq!(probed.chroma, chroma);
                assert_eq!(probed.alpha, alpha);
                assert_eq!(probed.interlaced, interlaced);

                let dec = decode_vc3_frame(&frame.bytes)
                    .unwrap_or_else(|e| panic!("{width}x{height} {depth}-bit {chroma:?} failed decode: {e}"));
                assert_eq!(dec.width, width);
                assert_eq!(dec.height, height);
                assert_eq!(dec.bit_depth, depth);
                assert_eq!(dec.chroma, chroma);
                assert_eq!(dec.alpha, alpha);
                assert_eq!(dec.interlaced, interlaced);
                assert_eq!(dec.luma.len(), (width * height) as usize);
                let cw = (width as usize) / chroma.horizontal_divisor();
                let ch = (height as usize) / chroma.vertical_divisor();
                assert_eq!(dec.cb.len(), cw * ch);
                assert_eq!(dec.cr.len(), cw * ch);
                let luma_psnr = dec.psnr(&src.luma, Vc3PlaneComponent::Luma);
                assert!(
                    luma_psnr > 32.0,
                    "{width}x{height} {depth}-bit {chroma:?} interlaced={interlaced} luma PSNR was {luma_psnr:.2} dB"
                );
                if alpha {
                    let dec_a = dec.alpha_plane.as_ref().expect("narrow alpha plane");
                    assert_eq!(dec_a.len(), (width * height) as usize);
                    let alpha_psnr = dec.psnr(src.alpha.as_ref().unwrap(), Vc3PlaneComponent::Alpha);
                    assert!(
                        alpha_psnr > 32.0,
                        "{width}x{height} {depth}-bit {chroma:?} alpha PSNR was {alpha_psnr:.2} dB"
                    );
                }
            }
        }
    }

    #[test]
    fn raster_range_bounds_2x2_through_16384x16384_validate_and_probe() {
        assert_eq!(MIN_VC3_DIMENSION, 2);
        assert_eq!(MAX_VC3_DIMENSION, 16_384);

        for (w, h) in [(2, 2), (16_384, 2), (2, 16_384), (16_384, 16_384)] {
            let s = Vc3Settings {
                family: Vc3Family::Hr,
                width: w,
                height: h,
                bit_depth: 8,
                chroma: Vc3Chroma::Yuv422,
                ..Vc3Settings::default()
            };
            s.validate()
                .unwrap_or_else(|e| panic!("legal ST 2019-1:2026 raster {w}x{h} must validate: {e}"));
        }

        // Round-trip both 16384 edge extremes at minimal opposite dimension.
        for (w, h) in [(16_384u32, 2u32), (2u32, 16_384u32)] {
            let s = Vc3Settings {
                family: Vc3Family::Hr,
                width: w,
                height: h,
                bit_depth: 8,
                chroma: Vc3Chroma::Yuv422,
                bitrate_mbps: 145,
                ..Vc3Settings::default()
            };
            let src = test_picture(w, h, 8, Vc3Chroma::Yuv422, false);
            let mut enc = Vc3Encoder::new(&s).expect("extreme edge encoder");
            let frame = enc.encode_frame(&src).expect("extreme edge encode");
            let probed = probe_vc3_frame(&frame.bytes).expect("extreme edge probe");
            assert_eq!((probed.width, probed.height), (w, h));
            let dec = decode_vc3_frame(&frame.bytes).expect("extreme edge decode");
            assert_eq!((dec.width, dec.height), (w, h));
            assert!(
                dec.psnr(&src.luma, Vc3PlaneComponent::Luma) > 32.0,
                "{w}x{h} luma PSNR too low"
            );
        }

        // Out-of-range dimensions and chroma-violating parity must be rejected:
        // 4:2:2 constrains width to even (odd height >= 2 is valid); 4:2:0 constrains both.
        for (w, h) in [(0, 2), (2, 0), (1, 2), (2, 1), (3, 2), (16_386, 2), (2, 16_386)] {
            let s = Vc3Settings {
                family: Vc3Family::Hr,
                width: w,
                height: h,
                bit_depth: 8,
                chroma: Vc3Chroma::Yuv422,
                ..Vc3Settings::default()
            };
            assert!(
                s.validate().is_err(),
                "out-of-range or odd-width 4:2:2 raster {w}x{h} must fail validate"
            );
        }
        for (w, h) in [(3, 2), (2, 3), (3, 3)] {
            let s = Vc3Settings {
                family: Vc3Family::Hr,
                width: w,
                height: h,
                bit_depth: 8,
                chroma: Vc3Chroma::Yuv420,
                ..Vc3Settings::default()
            };
            assert!(
                s.validate().is_err(),
                "odd 4:2:0 raster {w}x{h} must fail validate"
            );
        }

        // Header probe must also reject dimensions below 2 or above 16384.
        let valid_cfg = Vc3Settings {
            family: Vc3Family::Hr,
            width: 2,
            height: 2,
            bit_depth: 8,
            chroma: Vc3Chroma::Yuv422,
            ..Vc3Settings::default()
        };
        let mut enc = Vc3Encoder::new(&valid_cfg).unwrap();
        let template = enc
            .encode_frame(&Vc3Picture::uniform(2, 2, 8, Vc3Chroma::Yuv422, false))
            .unwrap()
            .bytes;
        for (bad_w, bad_h) in [(0u16, 2u16), (1, 2), (2, 1), (16_386, 2), (2, 16_386)] {
            let mut mutated = template.clone();
            mutated[0x18..0x1A].copy_from_slice(&bad_h.to_be_bytes());
            mutated[0x1A..0x1C].copy_from_slice(&bad_w.to_be_bytes());
            assert!(
                probe_vc3_frame(&mutated).is_err(),
                "probe must reject header raster {bad_w}x{bad_h}"
            );
        }
    }

    #[test]
    fn all_bit_depths_8_through_16_round_trip_for_hd_and_hr() {
        assert_eq!(vc3_depths(Vc3Family::Hd), vec![8, 9, 10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(vc3_depths(Vc3Family::Hr), vec![8, 9, 10, 11, 12, 13, 14, 15, 16]);
        for depth in 8u8..=16 {
            for (family, w, h, chroma) in [
                (Vc3Family::Hr, 64u32, 48u32, Vc3Chroma::Yuv422),
                (Vc3Family::Hr, 64, 48, Vc3Chroma::Yuv444),
                (Vc3Family::Hd, 1280, 720, Vc3Chroma::Yuv422),
            ] {
                let settings = Vc3Settings {
                    family,
                    width: w,
                    height: h,
                    bit_depth: depth,
                    chroma,
                    bitrate_mbps: 220,
                    ..Vc3Settings::default()
                };
                settings.validate().unwrap_or_else(|e| panic!("{family:?} {depth}-bit failed: {e}"));
                let src = test_picture(w, h, depth, chroma, false);
                let mut enc = Vc3Encoder::new(&settings).expect("encoder");
                let frame = enc.encode_frame(&src).expect("encode");
                assert_eq!(frame.info.bit_depth, depth);
                let probed = probe_vc3_frame(&frame.bytes).expect("probe");
                assert_eq!(probed.bit_depth, depth);
                let dec = decode_vc3_frame(&frame.bytes).expect("decode");
                assert_eq!(dec.bit_depth, depth);
                let peak = ((1u32 << depth) - 1) as u16;
                assert!(dec.luma.iter().all(|&v| v <= peak));
                let psnr = dec.psnr(&src.luma, Vc3PlaneComponent::Luma);
                assert!(
                    psnr > 32.0,
                    "{family:?} {depth}-bit {chroma:?} luma PSNR was {psnr:.2} dB"
                );
            }
        }
    }

    #[test]
    fn independent_alpha_bit_depth_and_lossless_rle_alpha_round_trip() {
        let cases: [(u8, u8, Vc3Chroma, bool); 6] = [
            (10, 8, Vc3Chroma::Yuv444, false),
            (8, 12, Vc3Chroma::Yuv422, false),
            (12, 16, Vc3Chroma::Rgb, false),
            (8, 8, Vc3Chroma::Yuv422, true),
            (10, 12, Vc3Chroma::Yuv444, true),
            (8, 16, Vc3Chroma::Rgb, true),
        ];
        for (video_depth, alpha_depth, chroma, lossless_alpha) in cases {
            let w = 64u32;
            let h = 48u32;
            let settings = Vc3Settings {
                family: Vc3Family::Hr,
                width: w,
                height: h,
                bit_depth: video_depth,
                chroma,
                alpha: true,
                alpha_bit_depth: Some(alpha_depth),
                lossless_alpha,
                bitrate_mbps: 440,
                ..Vc3Settings::default()
            };
            settings.validate().expect("independent/lossless alpha validates");
            let alpha_peak = (1u32 << alpha_depth) - 1;
            let alpha_plane: Vec<u16> = (0..(w * h) as usize)
                .map(|idx| {
                    let x = idx % w as usize;
                    let y = idx / w as usize;
                    if x < 16 {
                        0
                    } else if x < 32 {
                        alpha_peak as u16
                    } else {
                        ((x * 137 + y * 53) as u32 % (alpha_peak + 1)) as u16
                    }
                })
                .collect();
            let cw = (w as usize) / chroma.horizontal_divisor();
            let ch = (h as usize) / chroma.vertical_divisor();
            let src = Vc3Picture::new(
                w,
                h,
                video_depth,
                test_pattern(w as usize, h as usize, video_depth, 3),
                test_pattern(cw, ch, video_depth, 9),
                test_pattern(cw, ch, video_depth, 17),
                Some(alpha_plane.clone()),
            )
            .with_alpha_bit_depth(alpha_depth);
            let mut enc = Vc3Encoder::new(&settings).expect("alpha encoder");
            let frame = enc.encode_frame(&src).expect("alpha encode");
            assert_eq!(frame.bytes[0x07], if lossless_alpha { 0xA3 } else { 0xA1 });
            assert_eq!(frame.info.alpha_bit_depth, Some(alpha_depth));
            assert_eq!(frame.info.lossless_alpha, lossless_alpha);

            let probed = probe_vc3_frame(&frame.bytes).expect("probe alpha");
            assert_eq!(probed.bit_depth, video_depth);
            assert_eq!(probed.alpha_bit_depth, Some(alpha_depth));
            assert_eq!(probed.lossless_alpha, lossless_alpha);

            let dec = decode_vc3_frame(&frame.bytes).expect("decode alpha");
            assert_eq!(dec.bit_depth, video_depth);
            assert_eq!(dec.alpha_bit_depth, Some(alpha_depth));
            assert_eq!(dec.lossless_alpha, lossless_alpha);
            let dec_alpha = dec.alpha_plane.as_ref().expect("decoded alpha plane");
            if lossless_alpha {
                assert_eq!(
                    dec_alpha, &alpha_plane,
                    "LLA=1 lossless RLE alpha ({video_depth}b video / {alpha_depth}b alpha) must be bit-exact"
                );
                assert!(dec.psnr(&alpha_plane, Vc3PlaneComponent::Alpha).is_infinite());
            } else {
                let apsnr = dec.psnr(&alpha_plane, Vc3PlaneComponent::Alpha);
                assert!(
                    apsnr > 28.0,
                    "DCT independent alpha ({video_depth}b/{alpha_depth}b) PSNR too low: {apsnr:.2} dB"
                );
            }
        }
    }

    #[test]
    fn chroma_specific_dimension_parity_rules_are_enforced_and_round_trip() {
        // 4:2:2 allows odd height when width is even; 4:4:4 and RGB allow odd width and odd height.
        let valid_cases: [(u32, u32, Vc3Chroma, u8); 6] = [
            (2, 3, Vc3Chroma::Yuv422, 8),
            (64, 47, Vc3Chroma::Yuv422, 10),
            (3, 3, Vc3Chroma::Yuv444, 10),
            (15, 17, Vc3Chroma::Yuv444, 12),
            (3, 5, Vc3Chroma::Rgb, 8),
            (63, 47, Vc3Chroma::Rgb, 11),
        ];
        for (w, h, chroma, depth) in valid_cases {
            let settings = Vc3Settings {
                family: Vc3Family::Hr,
                width: w,
                height: h,
                bit_depth: depth,
                chroma,
                alpha: true,
                lossless_alpha: true,
                bitrate_mbps: 220,
                ..Vc3Settings::default()
            };
            settings
                .validate()
                .unwrap_or_else(|e| panic!("{chroma:?} {w}x{h} must validate: {e}"));
            let src = test_picture(w, h, depth, chroma, true);
            let mut enc = Vc3Encoder::new(&settings).expect("odd-dim encoder");
            let frame = enc.encode_frame(&src).expect("odd-dim encode");
            let probed = probe_vc3_frame(&frame.bytes).expect("odd-dim probe");
            assert_eq!((probed.width, probed.height), (w, h));
            let dec = decode_vc3_frame(&frame.bytes).expect("odd-dim decode");
            assert_eq!((dec.width, dec.height), (w, h));
            assert_eq!(dec.luma.len(), (w * h) as usize);
            assert_eq!(
                dec.alpha_plane.as_ref().unwrap(),
                src.alpha.as_ref().unwrap(),
                "{chroma:?} {w}x{h} lossless alpha must be exact"
            );
            assert!(
                dec.psnr(&src.luma, Vc3PlaneComponent::Luma) > 30.0,
                "{chroma:?} {w}x{h} luma PSNR too low"
            );
        }
    }

    #[test]
    fn default_max_slice_bytes_is_unbounded_above_one_mib() {
        let def = Vc3Settings::default();
        assert_eq!(def.max_slice_bytes, 0, "default max_slice_bytes must be 0 (unbounded)");
        def.validate().expect("default unbounded max_slice_bytes must validate");

        // 16384x16 12-bit 4:4:4 + 16-bit lossless RLE alpha at fixed q=1 produces a single
        // macroblock row payload well over 1 MiB (1,048,576 bytes).
        let w = 16_384u32;
        let h = 16u32;
        let mut settings = Vc3Settings {
            family: Vc3Family::Hr,
            width: w,
            height: h,
            bit_depth: 12,
            chroma: Vc3Chroma::Yuv444,
            alpha: true,
            alpha_bit_depth: Some(16),
            lossless_alpha: true,
            rate_control: false,
            quantisation_scale: Some(1),
            bitrate_mbps: 2200,
            ..Vc3Settings::default()
        };
        let n = (w * h) as usize;
        let mut luma = Vec::with_capacity(n);
        let mut cb = Vec::with_capacity(n);
        let mut cr = Vec::with_capacity(n);
        let mut alpha = Vec::with_capacity(n);
        let mut state = 0x1234_5678u32;
        for _ in 0..n {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            luma.push(((state >> 20) & 0x0FFF) as u16);
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            cb.push(((state >> 20) & 0x0FFF) as u16);
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            cr.push(((state >> 20) & 0x0FFF) as u16);
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            alpha.push((state >> 16) as u16);
        }
        let pic = Vc3Picture::new(w, h, 12, luma, cb, cr, Some(alpha.clone()))
            .with_alpha_bit_depth(16);
        let mut enc = Vc3Encoder::new(&settings).expect("unbounded encoder");
        let frame = enc
            .encode_frame(&pic)
            .expect("row payload > 1 MiB must succeed when max_slice_bytes == 0");
        assert!(
            frame.bytes.len() > (1 << 20),
            "regression test must actually exceed 1 MiB per row, got {} bytes",
            frame.bytes.len()
        );
        let dec = decode_vc3_frame(&frame.bytes).expect("decode >1 MiB row");
        assert_eq!(dec.alpha_plane.as_ref().unwrap(), &alpha);

        // An explicit positive max_slice_bytes still enforces the user limit.
        settings.max_slice_bytes = 1 << 20;
        let mut capped = Vc3Encoder::new(&settings).expect("capped encoder");
        assert!(capped
            .encode_frame(&pic)
            .unwrap_err()
            .contains("max_slice_bytes"));
    }
}
