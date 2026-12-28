//! SMPTE ST 2019-1 (VC-3) intraframe mezzanine codec: pure-Rust encoder and decoder.
//!
//! Implements interoperable SMPTE VC-3 bitstreams covering variable-raster
//! profiles (LB, SQ, HQ, HQX, 444 YCbCr/RGB) and fixed broadcast rasters
//! (1080p, 1080i, 720p) across 8, 10, 12 and 16-bit I/O, 4:2:0, 4:2:2, 4:4:4
//! and RGB sampling, progressive rasters up to 16384x16384, and an independent
//! DCT/VLC-coded alpha plane.
//!
//! Every macroblock row (16 lines) is an independent VC-3 slice whose DC
//! predictor resets at the start of the row, enabling deterministic multicore
//! parallel encoding and decoding across usable CPU cores.

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use serde_json::{json, Value};

use super::vc3_tables as tables;

type R<T> = Result<T, String>;

/// Largest macroblock row count carried by the standard 640-byte header.
const SHORT_HEADER_ROWS: usize = 68;
/// Data offset for the standard 640-byte SMPTE VC-3 header.
const SHORT_HEADER_DATA_OFFSET: usize = 0x280;
/// Offset of the macroblock row offset table in the SMPTE VC-3 header.
const ROW_TABLE_OFFSET: usize = 0x170;
/// SMPTE VC-3 frame end-of-frame marker (`60 0D C0 DE`).
pub const VC3_EOF_MARKER: [u8; 4] = [0x60, 0x0D, 0xC0, 0xDE];
/// Maximum 11-bit macroblock quantiser scale.
const MAX_QUANTISER: i32 = 2047;
/// Maximum supported raster dimension (16k x 16k per ST 2019-1:2026).
pub const MAX_VC3_DIMENSION: u32 = 16_384;

/// Reserved header flag bit indicating an independent VC-3 alpha payload at `0x30..0x38`.
const FLAG_ALPHA_PRESENT: u8 = 0x01;
/// Reserved header flag bit indicating 16-bit I/O source precision (coded at 12-bit wire depth).
const FLAG_DEPTH_16BIT_IO: u8 = 0x02;
/// Reserved header flag bit indicating 4:2:0 source sampling (coded as 4:2:2 on the wire).
const FLAG_CHROMA_420_IO: u8 = 0x04;

/// Fast VLC lookup table width in bits.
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

/// Published SMPTE VC-3 HD and HR profile points.
pub fn published_vc3_profiles() -> Vec<Vc3ProfileSpec> {
    let mut out = Vec::new();
    let hd_points: [(u16, u16, bool, u8, u32, &[u32]); 6] = [
        (1920, 1080, false, 8, 1253, &[36, 45]),
        (1920, 1080, false, 8, 1237, &[115, 120, 145]),
        (1920, 1080, false, 8, 1238, &[175, 185, 220]),
        (1920, 1080, false, 10, 1235, &[175, 185, 220, 365, 440]),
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
            out.push(Vc3ProfileSpec {
                family: Vc3Family::Hd,
                name: format!("{tag}_{width}x{height}_{rate}M"),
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
}

/// Look up a published VC-3 profile point by neutral name or bounded legacy alias.
pub fn vc3_profile_by_name(name: &str) -> Option<Vc3ProfileSpec> {
    let normalized = normalize_profile_alias(name);
    published_vc3_profiles()
        .into_iter()
        .find(|spec| spec.name.eq_ignore_ascii_case(&normalized))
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
    published_vc3_profiles()
        .into_iter()
        .map(|spec| spec.name)
        .collect()
}

/// Sample bit depths accepted by each family (ST 2019-1:2026: 8, 10, 12, 16-bit I/O).
pub fn vc3_depths(family: Vc3Family) -> Vec<u8> {
    match family {
        Vc3Family::Hd => vec![8, 10],
        Vc3Family::Hr => vec![8, 10, 12, 16],
    }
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
    pub interlaced: bool,
    pub frame_rate: (u32, u32),
    pub quantisation_scale: Option<u16>,
    pub intra_quantisation_bias: i32,
    pub slice_count: usize,
    pub rate_control: bool,
    pub max_slice_bytes: u32,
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
            interlaced: false,
            frame_rate: (25, 1),
            quantisation_scale: None,
            intra_quantisation_bias: 0,
            slice_count: 4,
            rate_control: true,
            max_slice_bytes: 1 << 20,
            profile_tier: None,
        }
    }
}

impl Vc3Settings {
    /// Parse settings from JSON, validating all parameters.
    pub fn from_json(input: &Value) -> R<Self> {
        let mut out = Self::default();
        if let Some(text) = input.get("family").and_then(Value::as_str) {
            out.family = Vc3Family::from_label(text)
                .ok_or_else(|| format!("unknown VC-3 family {text:?}"))?;
        }
        if let Some(width) = input.get("width").and_then(Value::as_u64) {
            if width > 0 {
                out.width = width as u32;
            }
        }
        if let Some(height) = input.get("height").and_then(Value::as_u64) {
            if height > 0 {
                out.height = height as u32;
            }
        }
        if let Some(rate) = input.get("bitrate_mbps").and_then(Value::as_u64) {
            out.bitrate_mbps = rate as u32;
        }
        if let Some(depth_val) = input.get("bit_depth") {
            let parsed = depth_val
                .as_u64()
                .or_else(|| depth_val.as_str().and_then(|s| s.trim().parse::<u64>().ok()));
            match parsed {
                Some(d) => out.bit_depth = d as u8,
                None => return Err(format!("invalid VC-3 bit_depth {depth_val}")),
            }
        }
        if let Some(text) = input.get("chroma").and_then(Value::as_str) {
            out.chroma = Vc3Chroma::from_label(text)
                .ok_or_else(|| format!("unknown VC-3 chroma sampling {text:?}"))?;
        }
        if let Some(alpha) = input.get("alpha").and_then(Value::as_bool) {
            out.alpha = alpha;
        }
        if let Some(interlaced) = input.get("interlaced").and_then(Value::as_bool) {
            out.interlaced = interlaced;
        }
        if let Some(rate) = input.get("frame_rate").and_then(Value::as_array) {
            if rate.len() == 2 {
                let num = rate[0].as_u64().unwrap_or(25) as u32;
                let den = rate[1].as_u64().unwrap_or(1).max(1) as u32;
                out.frame_rate = (num.max(1), den);
            }
        } else if let Some(num) = input.get("frame_rate").and_then(Value::as_u64) {
            out.frame_rate.0 = (num as u32).max(1);
        }
        if let Some(den) = input.get("frame_rate_denominator").and_then(Value::as_u64) {
            out.frame_rate.1 = (den as u32).max(1);
        }
        if let Some(scale) = input.get("quantisation_scale").and_then(Value::as_u64) {
            out.quantisation_scale = (scale > 0).then_some(scale.min(MAX_QUANTISER as u64) as u16);
        }
        if let Some(bias) = input.get("intra_quantisation_bias").and_then(Value::as_i64) {
            out.intra_quantisation_bias = bias as i32;
        }
        if let Some(slices) = input.get("slice_count").and_then(Value::as_u64) {
            out.slice_count = (slices as usize).max(1);
        }
        if let Some(control) = input.get("rate_control").and_then(Value::as_bool) {
            out.rate_control = control;
        }
        if let Some(limit) = input.get("max_slice_bytes").and_then(Value::as_u64) {
            out.max_slice_bytes = (limit as u32).max(1);
        }
        if let Some(profile) = input.get("profile").and_then(Value::as_str) {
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
        published_vc3_profiles().into_iter().find(|spec| {
            spec.family == self.family
                && spec.bit_depth == self.bit_depth
                && spec.chroma == self.chroma
                && spec.alpha == self.alpha
                && u32::from(spec.width) == self.width
                && u32::from(spec.height) == self.height
                && spec.bitrate_mbps == self.bitrate_mbps
        })
    }

    pub fn to_json(&self) -> Value {
        let mut out = json!({
            "family": self.family.label(),
            "cid": self.selected_cid(),
            "width": self.width,
            "height": self.height,
            "bitrate_mbps": self.bitrate_mbps,
            "bit_depth": self.bit_depth,
            "chroma": self.chroma.label(),
            "alpha": self.alpha,
            "interlaced": self.interlaced,
            "frame_rate": [self.frame_rate.0, self.frame_rate.1],
            "quantisation_scale": self.quantisation_scale,
            "intra_quantisation_bias": self.intra_quantisation_bias,
            "slice_count": self.slice_count,
            "rate_control": self.rate_control,
            "max_slice_bytes": self.max_slice_bytes,
        });
        if let Some(spec) = self.published_point() {
            out["profile"] = Value::String(spec.name);
        }
        out
    }

    /// Select the interoperable SMPTE ST 2019-1 Compression ID (CID) for these settings.
    pub fn selected_cid(&self) -> u32 {
        if self.chroma.is_wire_444() {
            return 1270;
        }
        if self.family == Vc3Family::Hd && !self.interlaced && !self.alpha {
            if self.width == 1920 && self.height == 1080 {
                if self.bit_depth >= 10 {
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
                if self.bit_depth >= 10 {
                    return 1250;
                }
                if self.bitrate_mbps <= 150 {
                    return 1252;
                }
                return 1251;
            }
        }
        if self.bit_depth >= 10 {
            return 1271;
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
            match self.bit_depth {
                12 | 16 => 12,
                _ => 10,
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
            1237 | 1238 | 1242 | 1243 | 1251 | 1252 | 1253 => "vc3_hd",
            1270 if self.bit_depth >= 12 => "vc3_hr_444_12bit",
            1270 => "vc3_hr_444",
            1271 => "vc3_hr_hqx",
            1272 => "vc3_hr_hq",
            1273 => "vc3_hr_sq",
            _ => "vc3_hr_lb",
        };
        format!("{stem}_{}x{}_{}M", self.width, self.height, self.bitrate_mbps)
    }

    /// Validate all operational bounds.
    pub fn validate(&self) -> R<()> {
        if self.width < 16 || self.height < 2 {
            return Err(format!(
                "VC-3 needs at least 16x2 samples, got {}x{}",
                self.width, self.height
            ));
        }
        if self.width > MAX_VC3_DIMENSION || self.height > MAX_VC3_DIMENSION {
            return Err(format!(
                "VC-3 raster {}x{} exceeds the {}x{} maximum",
                self.width, self.height, MAX_VC3_DIMENSION, MAX_VC3_DIMENSION
            ));
        }
        if self.width % 2 != 0 || self.height % 2 != 0 {
            return Err(format!(
                "VC-3 needs even dimensions, got {}x{}",
                self.width, self.height
            ));
        }
        if !vc3_depths(self.family).contains(&self.bit_depth) {
            return Err(format!(
                "{} carries {}-bit samples; supported depths are {}",
                self.family.label(),
                self.bit_depth,
                vc3_depths(self.family)
                    .iter()
                    .map(u8::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        if self.family == Vc3Family::Hd && self.chroma.is_wire_444() {
            return Err("vc3_hd supports 4:2:2 / 4:2:0 only; use vc3_hr for 4:4:4 or RGB".into());
        }
        if self.bitrate_mbps == 0 {
            return Err("the target bit rate cannot be zero".into());
        }
        if self.frame_rate.0 == 0 {
            return Err("the frame rate numerator cannot be zero".into());
        }
        if self.intra_quantisation_bias.abs() > 64 {
            return Err("the intra quantisation bias must stay within +/-64".into());
        }
        if self.slice_count == 0 {
            return Err("a frame needs at least one slice".into());
        }
        Ok(())
    }

    /// SMPTE ST 2019-1 fixed frame size in bytes for the selected CID and raster.
    pub fn smpte_frame_bytes(&self) -> usize {
        smpte_frame_size_for_cid(self.selected_cid(), self.width as usize, self.height as usize)
    }

    /// Row-band slice groupings (16-line macroblock row boundaries).
    pub fn slice_bands(&self) -> Vec<(usize, usize)> {
        let height = self.height as usize;
        let bands = self.slice_count.clamp(1, (height / 16).max(1));
        let rows_per_band = height.div_ceil(bands).next_multiple_of(16).max(16);
        let mut out = Vec::new();
        let mut start = 0usize;
        while start < height {
            let end = (start + rows_per_band).min(height);
            out.push((start, end));
            start = end;
        }
        if out.is_empty() {
            out.push((0, height));
        }
        out
    }
}

/// Exact SMPTE ST 2019-1 frame size in bytes for `(cid, width, height)`.
pub fn smpte_frame_size_for_cid(cid: u32, width: usize, height: usize) -> usize {
    match cid {
        1235 | 1238 | 1241 | 1243 => 917_504,
        1237 | 1242 => 606_208,
        1253 => 188_416,
        1250 | 1251 => 458_752,
        1252 => 303_104,
        1256 => 1_835_008,
        1270..=1274 => {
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
            let scaled = (mbs.saturating_mul(f1080)) / 8160;
            let rounded = ((scaled + 2048) / 4096) * 4096;
            rounded.max(8192) as usize
        }
        _ => {
            let mb_w = width.div_ceil(16);
            let mb_h = height.div_ceil(16);
            (((mb_w * mb_h * 112) + 2048) / 4096 * 4096).max(8192)
        }
    }
}

/// One picture handed to the encoder.
#[derive(Debug, Clone)]
pub struct Vc3Picture {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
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
            luma,
            cb,
            cr,
            alpha,
        }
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
            luma: vec![mid; (width * height) as usize],
            cb: vec![mid; cw * ch],
            cr: vec![mid; cw * ch],
            alpha: alpha.then(|| vec![alpha_val; (width * height) as usize]),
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
    pub interlaced: bool,
    pub frame_number: u32,
    pub quantisation_scale: u16,
    pub slice_count: usize,
    pub bytes: usize,
    pub target_bitrate_mbps: u32,
    pub achieved_bitrate_mbps: f64,
}

impl Vc3FrameInfo {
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
            "interlaced": self.interlaced,
            "frame_number": self.frame_number,
            "quantisation_scale": self.quantisation_scale,
            "slice_count": self.slice_count,
            "bytes": self.bytes,
            "target_bitrate_mbps": self.target_bitrate_mbps,
            "achieved_bitrate_mbps": (self.achieved_bitrate_mbps * 1000.0).round() / 1000.0,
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
    pub interlaced: bool,
    pub family: Vc3Family,
    pub frame_number: u32,
    pub quantisation_scale: u16,
    pub luma: Vec<u16>,
    pub cb: Vec<u16>,
    pub cr: Vec<u16>,
    pub alpha_plane: Option<Vec<u16>>,
}

impl DecodedVc3Frame {
    /// Peak signal-to-noise ratio of one component against a reference, in dB.
    pub fn psnr(&self, reference: &[u16], component: Vc3PlaneComponent) -> f64 {
        let samples = match component {
            Vc3PlaneComponent::Luma => &self.luma,
            Vc3PlaneComponent::Cb => &self.cb,
            Vc3PlaneComponent::Cr => &self.cr,
            Vc3PlaneComponent::Alpha => match &self.alpha_plane {
                Some(plane) => plane,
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
        let peak = (1u64 << self.bit_depth) - 1;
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
    let shift_12 = if wire_bit_depth >= 12 { 4 } else { 6 };
    match cid {
        1274 | 1273 | 1237 | 1242 | 1252 | 1253 => Ok(CodebookSpec {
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
        1272 | 1238 | 1243 | 1251 => Ok(CodebookSpec {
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
        1271 | 1270 | 1235 | 1241 | 1250 | 1256 => Ok(CodebookSpec {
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
            level_bias: 32,
            level_shift: shift_12,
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

    /// Encode one picture into a complete SMPTE ST 2019-1 VC-3 frame.
    pub fn encode_frame(&mut self, picture: &Vc3Picture) -> R<Vc3EncodedFrame> {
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
        let is_444 = settings.chroma.is_wire_444();
        let mb_act_bit = u32::from(settings.chroma == Vc3Chroma::Yuv444);
        let wire_cw = if is_444 { width } else { width / 2 };

        // Convert picture planes to wire sampling (4:2:0 -> 4:2:2 vertically if needed)
        // and wire bit depth (8, 10, or 12; 16-bit I/O maps into 12-bit wire precision).
        let to_wire = |samples: &[u16], src_depth: u8, dst_depth: u8| -> Vec<u16> {
            if src_depth == dst_depth {
                samples.to_vec()
            } else if src_depth > dst_depth {
                let shift = u32::from(src_depth - dst_depth);
                let round = 1u32 << (shift - 1);
                let max_val = (1u32 << dst_depth) - 1;
                samples
                    .iter()
                    .map(|&v| ((u32::from(v) + round) >> shift).min(max_val) as u16)
                    .collect()
            } else {
                let shift = u32::from(dst_depth - src_depth);
                samples.iter().map(|&v| v << shift).collect()
            }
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
        let wire_alpha = picture
            .alpha
            .as_ref()
            .filter(|_| settings.alpha)
            .map(|a| to_wire(&a[..width * height], picture.bit_depth, wire_depth));

        let spec = codebooks_for_cid(cid, wire_depth)?;
        let books = CompiledCodebooks::new(spec);

        let mb_w = width.div_ceil(16);
        let mb_h = height.div_ceil(16);
        let data_offset = if mb_h > SHORT_HEADER_ROWS {
            ROW_TABLE_OFFSET + mb_h * 4
        } else {
            SHORT_HEADER_DATA_OFFSET
        };
        let target_frame_bytes = settings.smpte_frame_bytes();
        let avail_payload = target_frame_bytes
            .saturating_sub(data_offset + 4)
            .max(mb_h * 16);

        // When alpha is active, split the frame payload budget between color (75%) and alpha (25%).
        let color_budget_bytes = if settings.alpha {
            (avail_payload * 3) / 4
        } else {
            avail_payload
        };
        let alpha_budget_bytes = if settings.alpha {
            avail_payload.saturating_sub(color_budget_bytes).max(mb_h * 8)
        } else {
            0
        };

        let start_q = settings
            .quantisation_scale
            .filter(|&q| q > 0)
            .map(i32::from)
            .unwrap_or_else(|| default_start_q(cid, settings.bitrate_mbps));
        let row_budget_bytes = (color_budget_bytes / mb_h.max(1)).max(16);
        let row_cap_bytes = row_budget_bytes.min(settings.max_slice_bytes as usize).max(4);

        let planes: [&[u16]; 3] = [&wire_y, &wire_cb, &wire_cr];
        let plane_widths = [width, wire_cw, wire_cw];

        let (rows, mean_q) = encode_rows_parallel(
            &books,
            &self.cos,
            &planes,
            &plane_widths,
            width,
            height,
            mb_w,
            mb_h,
            is_444,
            mb_act_bit,
            wire_depth,
            start_q,
            settings.intra_quantisation_bias,
            settings.rate_control,
            row_cap_bytes,
        );

        let alpha_payload = if let Some(ref a_plane) = wire_alpha {
            let alpha_row_budget = (alpha_budget_bytes / mb_h.max(1))
                .min(settings.max_slice_bytes as usize)
                .max(8);
            Some(encode_alpha_plane_parallel(
                &books,
                &self.cos,
                a_plane,
                width,
                height,
                mb_w,
                mb_h,
                wire_depth,
                start_q.max(1),
                settings.intra_quantisation_bias,
                alpha_row_budget,
            ))
        } else {
            None
        };

        let bytes = assemble_smpte_frame(
            settings,
            cid,
            wire_depth,
            data_offset,
            target_frame_bytes,
            &rows,
            alpha_payload.as_deref(),
        );

        let frame_number = self.frame_number;
        self.frame_number = self.frame_number.wrapping_add(1);
        self.frames += 1;
        self.bytes_written += bytes.len() as u64;

        let achieved = (bytes.len() as f64 * 8.0 * f64::from(settings.frame_rate.0))
            / f64::from(settings.frame_rate.1.max(1))
            / 1_000_000.0;
        let info = Vc3FrameInfo {
            family: settings.family,
            cid,
            profile: settings.profile_name(),
            width: settings.width,
            height: settings.height,
            bit_depth: settings.bit_depth,
            chroma: settings.chroma,
            alpha: settings.alpha,
            interlaced: settings.interlaced,
            frame_number,
            quantisation_scale: mean_q.clamp(1, MAX_QUANTISER) as u16,
            slice_count: mb_h,
            bytes: bytes.len(),
            target_bitrate_mbps: settings.bitrate_mbps,
            achieved_bitrate_mbps: achieved,
        };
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

fn default_start_q(cid: u32, bitrate_mbps: u32) -> i32 {
    match cid {
        1274 | 1253 => 16,
        1273 | 1237 | 1242 | 1252 => 8,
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
    width: usize,
    height: usize,
    mb_w: usize,
    mb_h: usize,
    is_444: bool,
    mb_act_bit: u32,
    wire_depth: u8,
    start_q: i32,
    intra_bias: i32,
    rate_control: bool,
    row_cap_bytes: usize,
) -> (Vec<Vec<u8>>, i32) {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let workers = cores.min(mb_h.max(1));

    if workers <= 1 || mb_h < 2 {
        let mut rows = Vec::with_capacity(mb_h);
        let mut q_sum = 0i64;
        for row in 0..mb_h {
            let (bytes, q_used) = encode_single_row(
                books,
                cos,
                planes,
                plane_widths,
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
            );
            rows.push(bytes);
            q_sum += i64::from(q_used);
        }
        return (rows, (q_sum / mb_h.max(1) as i64).max(1) as i32);
    }

    let slots: Vec<Mutex<(Vec<u8>, i32)>> = (0..mb_h)
        .map(|_| Mutex::new((Vec::new(), start_q)))
        .collect();
    let next_row = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let row = next_row.fetch_add(1, Ordering::Relaxed);
                if row >= mb_h {
                    break;
                }
                let result = encode_single_row(
                    books,
                    cos,
                    planes,
                    plane_widths,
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
                );
                let mut guard = slots[row].lock().unwrap_or_else(|e| e.into_inner());
                *guard = result;
            });
        }
    });

    let mut rows = Vec::with_capacity(mb_h);
    let mut q_sum = 0i64;
    for slot in slots {
        let (bytes, q_used) = slot.into_inner().unwrap_or_else(|e| e.into_inner());
        rows.push(bytes);
        q_sum += i64::from(q_used);
    }
    (rows, (q_sum / mb_h.max(1) as i64).max(1) as i32)
}

#[allow(clippy::too_many_arguments)]
fn encode_single_row(
    books: &CompiledCodebooks,
    cos: &[[f64; 8]; 8],
    planes: &[&[u16]; 3],
    plane_widths: &[usize; 3],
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
) -> (Vec<u8>, i32) {
    // Precompute DCT blocks for this macroblock row once so rate-control retries are fast.
    let blocks_per_mb = if is_444 { 12 } else { 8 };
    let mut row_dcts = Vec::with_capacity(mb_w * blocks_per_mb);
    let dc_div = if wire_depth >= 12 { 4.0 } else { 1.0 };

    for col in 0..mb_w {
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
                    block[y * 8 + x] = f64::from(plane[row_off + sx]);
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
    let _ = width;

    let encode_at_q = |q: i32| -> Vec<u8> {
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
        writer.finish_aligned4()
    };

    let mut q = start_q.clamp(1, MAX_QUANTISER);
    let mut coded = encode_at_q(q);

    // Enforce row byte cap (from frame budget when rate_control is on, or always from max_slice_bytes).
    if coded.len() <= row_cap_bytes {
        if rate_control && q > 1 && coded.len() * 2 < row_cap_bytes {
            // Try finer quantiser if plenty of headroom exists.
            let finer_q = (q / 2).max(1);
            let finer = encode_at_q(finer_q);
            if finer.len() <= row_cap_bytes {
                return (finer, finer_q);
            }
        }
        return (coded, q);
    }

    // Binary/multiplicative search upward to satisfy row_cap_bytes.
    let mut low_q = q;
    let mut high_q = q;
    while coded.len() > row_cap_bytes && high_q < MAX_QUANTISER {
        low_q = high_q;
        let ratio = (coded.len() as f64 / row_cap_bytes.max(1) as f64).clamp(1.25, 4.0);
        high_q = ((high_q as f64 * ratio).ceil() as i32)
            .max(high_q + 1)
            .min(MAX_QUANTISER);
        coded = encode_at_q(high_q);
        q = high_q;
    }
    if coded.len() <= row_cap_bytes && high_q > low_q + 1 {
        let mut lo = low_q + 1;
        let mut hi = high_q;
        let mut best = coded;
        let mut best_q = high_q;
        for _ in 0..4 {
            if lo >= hi {
                break;
            }
            let mid = (lo + hi) / 2;
            let cand = encode_at_q(mid);
            if cand.len() <= row_cap_bytes {
                best = cand;
                best_q = mid;
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return (best, best_q);
    }

    (coded, q)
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
        let adjusted = if val >= 0.0 {
            val - bias_f
        } else {
            val + bias_f
        };
        let target = adjusted.round() as i32;
        if target == 0 {
            continue;
        }
        let weight = i32::from(weights[pos]);
        let scale = q.saturating_mul(weight);
        if scale <= 0 {
            continue;
        }
        let level_bias = bias_for(&books.spec, weight);
        let Some((base, escape)) = pick_ac_level(&books.spec, target.abs(), scale, level_bias) else {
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
        writer.put(u32::from(target < 0), 1);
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
// Independent VC-3 Alpha Plane Coding (DCT + SMPTE VC-3 Huffman)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn encode_alpha_plane_parallel(
    books: &CompiledCodebooks,
    cos: &[[f64; 8]; 8],
    alpha: &[u16],
    width: usize,
    height: usize,
    mb_w: usize,
    mb_h: usize,
    wire_depth: u8,
    start_q: i32,
    intra_bias: i32,
    row_budget_bytes: usize,
) -> Vec<u8> {
    let dc_div = if wire_depth >= 12 { 4.0 } else { 1.0 };
    let mut rows: Vec<Vec<u8>> = Vec::with_capacity(mb_h);
    for row in 0..mb_h {
        let mut dcts = Vec::with_capacity(mb_w * 4);
        for col in 0..mb_w {
            for (ox, oy) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                let left = col * 16 + ox;
                let top = row * 16 + oy;
                let mut block = [0.0f64; 64];
                for y in 0..8 {
                    let sy = (top + y).min(height - 1);
                    for x in 0..8 {
                        let sx = (left + x).min(width - 1);
                        block[y * 8 + x] = f64::from(alpha[sy * width + sx]);
                    }
                }
                let mut coeffs = forward_dct(&block, cos);
                if dc_div > 1.0 {
                    coeffs[0] /= dc_div;
                }
                dcts.push(coeffs);
            }
        }
        let encode_row = |q: i32| -> Vec<u8> {
            let mut writer = BitWriter::new();
            let mut last_dc = dc_start_for_wire_depth(wire_depth);
            for col in 0..mb_w {
                writer.put(q as u32, 11);
                writer.put(0, 1);
                for b in 0..4 {
                    encode_block_coeffs(
                        books,
                        &mut writer,
                        &mut last_dc,
                        0,
                        &dcts[col * 4 + b],
                        q,
                        intra_bias,
                    );
                }
            }
            writer.finish_aligned4()
        };
        let mut q = start_q.clamp(1, MAX_QUANTISER);
        let mut coded = encode_row(q);
        while coded.len() > row_budget_bytes && q < MAX_QUANTISER {
            q = (q * 2).min(MAX_QUANTISER);
            coded = encode_row(q);
        }
        rows.push(coded);
    }

    // Alpha container layout: [magic "VC3A"][mb_h: u32][row_offsets: mb_h * u32][rows...]
    let header_len = 8 + mb_h * 4;
    let payload_len: usize = rows.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(header_len + payload_len);
    out.extend_from_slice(b"VC3A");
    out.extend_from_slice(&(mb_h as u32).to_be_bytes());
    let mut offset = 0u32;
    for r in &rows {
        out.extend_from_slice(&offset.to_be_bytes());
        offset = offset.saturating_add(r.len() as u32);
    }
    for r in rows {
        out.extend_from_slice(&r);
    }
    out
}

fn decode_alpha_plane(
    bytes: &[u8],
    books: &CompiledCodebooks,
    cos: &[[f64; 8]; 8],
    width: usize,
    height: usize,
    wire_depth: u8,
) -> R<Vec<u16>> {
    if bytes.len() < 8 || &bytes[0..4] != b"VC3A" {
        return Err("invalid VC-3 alpha payload marker".into());
    }
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let declared_rows = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if declared_rows != mb_h {
        return Err(format!(
            "VC-3 alpha row count {declared_rows} does not match picture rows {mb_h}"
        ));
    }
    let data_start = 8 + mb_h * 4;
    if data_start > bytes.len() {
        return Err("VC-3 alpha row offset table is truncated".into());
    }
    let mut out = vec![0u16; width * height];
    let peak = ((1u32 << wire_depth) - 1) as f64;
    let dc_mul = if wire_depth >= 12 { 4.0 } else { 1.0 };

    for row in 0..mb_h {
        let p = 8 + row * 4;
        let off = u32::from_be_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]) as usize;
        let start = data_start
            .checked_add(off)
            .ok_or("VC-3 alpha row offset overflow")?;
        if start >= bytes.len() {
            return Err("VC-3 alpha row runs past payload end".into());
        }
        let mut reader = BitReader::new(&bytes[start..]);
        let mut last_dc = dc_start_for_wire_depth(wire_depth);
        for col in 0..mb_w {
            let q = reader.get(11)? as i32;
            let _acf = reader.get(1)?;
            for (ox, oy) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                let coeffs = decode_block_coeffs(books, &mut reader, &mut last_dc, 0, q, dc_mul)?;
                let px = inverse_dct(&coeffs, cos);
                let left = col * 16 + ox;
                let top = row * 16 + oy;
                for y in 0..8 {
                    let dy = top + y;
                    if dy >= height {
                        break;
                    }
                    for x in 0..8 {
                        let dx = left + x;
                        if dx >= width {
                            break;
                        }
                        out[dy * width + dx] = px[y * 8 + x].round().clamp(0.0, peak) as u16;
                    }
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// SMPTE ST 2019-1 Frame Assembly & Header Parsing
// ---------------------------------------------------------------------------

fn assemble_smpte_frame(
    settings: &Vc3Settings,
    cid: u32,
    wire_depth: u8,
    data_offset: usize,
    target_frame_bytes: usize,
    rows: &[Vec<u8>],
    alpha_payload: Option<&[u8]>,
) -> Vec<u8> {
    let mb_h = rows.len();
    let rows_total: usize = rows.iter().map(Vec::len).sum();
    let alpha_len = alpha_payload.map_or(0, |a| a.len());
    let min_needed = data_offset + rows_total + alpha_len + 4;
    let frame_size = if min_needed <= target_frame_bytes {
        target_frame_bytes
    } else {
        min_needed.next_multiple_of(4096)
    };

    let mut frame = vec![0u8; frame_size];
    frame[0..4].copy_from_slice(&(data_offset as u32).to_be_bytes());
    frame[4] = if (1270..=1274).contains(&cid) {
        0x03
    } else if settings.interlaced {
        0x02
    } else {
        0x01
    };
    frame[5] = if settings.interlaced { 0x02 } else { 0x01 };
    frame[6] = 0x80;
    frame[7] = 0xA0;
    frame[0x18..0x1A].copy_from_slice(&(settings.height as u16).to_be_bytes());
    frame[0x1A..0x1C].copy_from_slice(&(settings.width as u16).to_be_bytes());
    frame[0x1D..0x1F].copy_from_slice(&(settings.height as u16).to_be_bytes());
    frame[0x21] = match wire_depth {
        12 => 0x78,
        10 => 0x58,
        _ => 0x38,
    };
    frame[0x22] = 0x88;

    let mut ext_flags = 0u8;
    if alpha_payload.is_some() {
        ext_flags |= FLAG_ALPHA_PRESENT;
    }
    if settings.bit_depth == 16 {
        ext_flags |= FLAG_DEPTH_16BIT_IO;
    }
    if settings.chroma == Vc3Chroma::Yuv420 {
        ext_flags |= FLAG_CHROMA_420_IO;
    }
    frame[0x24] = ext_flags;

    frame[0x28..0x2C].copy_from_slice(&cid.to_be_bytes());
    frame[0x2C] = match settings.chroma {
        Vc3Chroma::Yuv444 => 0xC1,
        Vc3Chroma::Rgb => 0xC0,
        Vc3Chroma::Yuv422 | Vc3Chroma::Yuv420 => 0x80,
    };

    if let Some(alpha) = alpha_payload {
        let alpha_offset = data_offset + rows_total;
        frame[0x30..0x34].copy_from_slice(&(alpha_offset as u32).to_be_bytes());
        frame[0x34..0x38].copy_from_slice(&(alpha.len() as u32).to_be_bytes());
        frame[alpha_offset..alpha_offset + alpha.len()].copy_from_slice(alpha);
    }

    frame[0x5F] = 0x01;
    frame[0x167] = 0x02;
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
        offset = offset.saturating_add(row.len() as u32);
        write_pos += row.len();
    }

    frame[frame_size - 4..frame_size].copy_from_slice(&VC3_EOF_MARKER);
    frame
}

#[derive(Debug, Clone)]
struct SmpteHeader {
    data_offset: usize,
    coding_unit_type: u8,
    width: u32,
    height: u32,
    wire_bit_depth: u8,
    reported_bit_depth: u8,
    cid: u32,
    chroma: Vc3Chroma,
    wire_444: bool,
    alpha: bool,
    alpha_offset: usize,
    alpha_len: usize,
    interlaced: bool,
    family: Vc3Family,
    mb_h: usize,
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
    // Validate SMPTE VC-3 header prefix bytes [4..8] (`01|02|03`, `01|02|03`, `80`, `a0`).
    if !matches!(bytes[4], 0x01 | 0x02 | 0x03) || !matches!(bytes[5], 0x01 | 0x02 | 0x03) {
        return Err(format!(
            "bytes do not carry a valid SMPTE VC-3 header prefix ({:02x} {:02x} {:02x} {:02x} {:02x} {:02x})",
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5]
        ));
    }

    let height = u16::from_be_bytes([bytes[0x18], bytes[0x19]]) as u32;
    let width = u16::from_be_bytes([bytes[0x1A], bytes[0x1B]]) as u32;
    if width < 16 || height < 2 || width > MAX_VC3_DIMENSION || height > MAX_VC3_DIMENSION {
        return Err(format!(
            "SMPTE VC-3 frame declares an unsupported raster {width}x{height}"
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
    let reported_bit_depth = if wire_bit_depth == 12 && (ext_flags & FLAG_DEPTH_16BIT_IO) != 0 {
        16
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

    let alpha_offset = u32::from_be_bytes([bytes[0x30], bytes[0x31], bytes[0x32], bytes[0x33]]) as usize;
    let alpha_len = u32::from_be_bytes([bytes[0x34], bytes[0x35], bytes[0x36], bytes[0x37]]) as usize;
    let alpha = (ext_flags & FLAG_ALPHA_PRESENT) != 0
        && alpha_len >= 8
        && alpha_offset >= data_offset
        && alpha_offset.saturating_add(alpha_len) <= bytes.len();

    let interlaced = bytes[4] == 0x02 || matches!(bytes[5], 0x02 | 0x03);
    let family = if (1270..=1274).contains(&cid) {
        Vc3Family::Hr
    } else {
        Vc3Family::Hd
    };
    let mb_h = (height as usize).div_ceil(16);
    if ROW_TABLE_OFFSET + mb_h * 4 > data_offset {
        return Err("SMPTE VC-3 row offset table exceeds header data offset".into());
    }

    Ok(SmpteHeader {
        data_offset,
        coding_unit_type: bytes[5],
        width,
        height,
        wire_bit_depth,
        reported_bit_depth,
        cid,
        chroma,
        wire_444,
        alpha,
        alpha_offset,
        alpha_len,
        interlaced,
        family,
        mb_h,
    })
}

/// Determine the byte length of one SMPTE VC-3 access unit starting at `bytes[0]`.
pub fn vc3_access_unit_length(bytes: &[u8]) -> R<usize> {
    let hdr = parse_smpte_header(bytes)?;
    let expected = smpte_frame_size_for_cid(hdr.cid, hdr.width as usize, hdr.height as usize);
    if expected <= bytes.len() && bytes[expected - 4..expected] == VC3_EOF_MARKER {
        return Ok(expected);
    }
    // Check for an extended (e.g. alpha-expanded) frame ending with 60 0D C0 DE.
    let search_from = if hdr.alpha {
        (hdr.alpha_offset + hdr.alpha_len).min(bytes.len())
    } else {
        hdr.data_offset
    };
    if search_from + 4 <= bytes.len() {
        for pos in search_from..=bytes.len() - 4 {
            if bytes[pos..pos + 4] == VC3_EOF_MARKER {
                return Ok(pos + 4);
            }
        }
    }
    // Single standalone frame without trailing EOF marker (some muxers strip it).
    if expected <= bytes.len() {
        return Ok(expected);
    }
    Ok(bytes.len())
}

/// Probe a SMPTE VC-3 frame header without decoding its DCT payload.
pub fn probe_vc3_frame(bytes: &[u8]) -> R<Vc3FrameInfo> {
    let hdr = parse_smpte_header(bytes)?;
    let _ = hdr.coding_unit_type;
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
    let achieved = (bytes.len() as f64 * 8.0 * 25.0) / 1_000_000.0;
    let mut info = Vc3FrameInfo {
        family: hdr.family,
        cid: hdr.cid,
        profile: String::new(),
        width: hdr.width,
        height: hdr.height,
        bit_depth: hdr.reported_bit_depth,
        chroma: hdr.chroma,
        alpha: hdr.alpha,
        interlaced: hdr.interlaced,
        frame_number: 0,
        quantisation_scale: first_q,
        slice_count: hdr.mb_h,
        bytes: bytes.len(),
        target_bitrate_mbps: achieved.round().max(1.0) as u32,
        achieved_bitrate_mbps: achieved,
    };
    info.profile = vc3_profile_for(&info);
    Ok(info)
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

/// Decode one SMPTE ST 2019-1 VC-3 frame (produced by this product or by FFmpeg).
pub fn decode_vc3_frame(bytes: &[u8]) -> R<DecodedVc3Frame> {
    let hdr = parse_smpte_header(bytes)?;
    let spec = codebooks_for_cid(hdr.cid, hdr.wire_bit_depth)?;
    let books = CompiledCodebooks::new(spec);
    let cos = cos_table();

    let width = hdr.width as usize;
    let height = hdr.height as usize;
    let mb_w = width.div_ceil(16);
    let mb_h = hdr.mb_h;
    let wire_cw = if hdr.wire_444 { width } else { width / 2 };
    let blocks_per_mb = if hdr.wire_444 { 12 } else { 8 };
    let peak = ((1u32 << hdr.wire_bit_depth) - 1) as f64;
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
                "SMPTE VC-3 macroblock row {row} offset {start} exceeds frame length {}",
                bytes.len()
            ));
        }
        row_starts.push(start);
    }

    let decode_row = |row: usize| -> R<(Vec<u16>, Vec<u16>, Vec<u16>, i32)> {
        let start = row_starts[row];
        let mut reader = BitReader::new(&bytes[start..]);
        let mut last_dc = [dc_start_for_wire_depth(hdr.wire_bit_depth); 3];
        let row_h = (height - row * 16).min(16);
        let mut ry = vec![0u16; width * row_h];
        let mut rcb = vec![0u16; wire_cw * row_h];
        let mut rcr = vec![0u16; wire_cw * row_h];
        let mut first_q = 1i32;

        for col in 0..mb_w {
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
                    decode_block_coeffs(&books, &mut reader, &mut last_dc[comp], comp, q, dc_mul)?;
                let px = inverse_dct(&coeffs, &cos);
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
                        dst[row_base + dx] = px[y * 8 + x].round().clamp(0.0, peak) as u16;
                    }
                }
            }
        }
        Ok((ry, rcb, rcr, first_q))
    };

    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let workers = cores.min(mb_h.max(1));

    let decoded_rows: Vec<(Vec<u16>, Vec<u16>, Vec<u16>, i32)> = if workers <= 1 || mb_h < 2 {
        let mut rows = Vec::with_capacity(mb_h);
        for row in 0..mb_h {
            rows.push(decode_row(row)?);
        }
        rows
    } else {
        let slots: Vec<Mutex<Option<R<(Vec<u16>, Vec<u16>, Vec<u16>, i32)>>>> =
            (0..mb_h).map(|_| Mutex::new(None)).collect();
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
    let mut q_sum = 0i64;
    for (ry, rcb, rcr, q) in decoded_rows {
        luma.extend_from_slice(&ry);
        cb.extend_from_slice(&rcb);
        cr.extend_from_slice(&rcr);
        q_sum += i64::from(q);
    }

    let mut alpha_plane = if hdr.alpha {
        let a_slice = &bytes[hdr.alpha_offset..hdr.alpha_offset + hdr.alpha_len];
        Some(decode_alpha_plane(a_slice, &books, &cos, width, height, hdr.wire_bit_depth)?)
    } else {
        None
    };

    // If the frame was flagged as 4:2:0 I/O, downsample chroma vertically back to 4:2:0.
    if hdr.chroma == Vc3Chroma::Yuv420 {
        cb = downsample_vertical_u16(&cb, wire_cw, height);
        cr = downsample_vertical_u16(&cr, wire_cw, height);
    }

    // If the frame was flagged as 16-bit I/O, lift 12-bit wire samples back to 16-bit.
    if hdr.reported_bit_depth == 16 && hdr.wire_bit_depth == 12 {
        for v in &mut luma {
            *v = (*v << 4) | (*v >> 8);
        }
        for v in &mut cb {
            *v = (*v << 4) | (*v >> 8);
        }
        for v in &mut cr {
            *v = (*v << 4) | (*v >> 8);
        }
        if let Some(ref mut a) = alpha_plane {
            for v in a.iter_mut() {
                *v = (*v << 4) | (*v >> 8);
            }
        }
    }

    Ok(DecodedVc3Frame {
        width: hdr.width,
        height: hdr.height,
        bit_depth: hdr.reported_bit_depth,
        cid: hdr.cid,
        chroma: hdr.chroma,
        alpha: hdr.alpha,
        interlaced: hdr.interlaced,
        family: hdr.family,
        frame_number: 0,
        quantisation_scale: (q_sum / mb_h.max(1) as i64).clamp(1, i64::from(MAX_QUANTISER)) as u16,
        luma,
        cb,
        cr,
        alpha_plane,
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
        1237 | 1238 | 1242 | 1243 | 1251 | 1252 | 1253 => "vc3_hd",
        1270 if info.bit_depth >= 12 => "vc3_hr_444_12bit",
        1270 => "vc3_hr_444",
        1271 => "vc3_hr_hqx",
        1272 => "vc3_hr_hq",
        1273 => "vc3_hr_sq",
        1274 => "vc3_hr_lb",
        _ => "vc3_hr",
    };
    format!("{stem}_{}x{}", info.width, info.height)
}

/// QuickTime / ISO BMFF FourCC for SMPTE VC-3 (`AVdn` for HD, `AVdh` for HR).
pub fn vc3_sample_entry(family: Vc3Family, _bit_depth: u8, _chroma: Vc3Chroma, _alpha: bool) -> [u8; 4] {
    match family {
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
}

impl Vc3MezzanineEncoder {
    pub fn new(width: usize, height: usize, settings: &Vc3Settings) -> R<Self> {
        let mut owned = settings.clone();
        owned.width = (width.max(16) as u32) & !1;
        owned.height = (height.max(2) as u32) & !1;
        owned.validate()?;
        let encoder = Vc3Encoder::new(&owned)?;
        Ok(Self {
            settings: owned,
            encoder,
            last_frame_bytes: None,
        })
    }

    pub fn settings(&self) -> &Vc3Settings {
        &self.settings
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame_bytes.as_deref()
    }

    pub fn fourcc(&self) -> [u8; 4] {
        vc3_sample_entry(
            self.settings.family,
            self.settings.bit_depth,
            self.settings.chroma,
            self.settings.alpha,
        )
    }

    pub fn codec_id(&self) -> String {
        vc3_matroska_codec_id(
            self.settings.family,
            self.settings.bit_depth,
            self.settings.chroma,
            self.settings.alpha,
        )
    }

    /// Encode one 8-bit planar 4:2:0 frame (opaque alpha when profile expects alpha).
    pub fn encode_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        self.encode_yuv420p_with_alpha_checked(y, u, v, None)
            .unwrap_or_default()
    }

    /// Encode one 8-bit planar 4:2:0 frame with optional real alpha plane.
    ///
    /// Never clones luma as alpha: if `settings.alpha` is true and `alpha_u8`
    /// is provided, codes the real alpha plane; if `alpha_u8` is `None` (e.g.,
    /// from a 3-plane recording sink), uses uniform opaque full alpha.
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
        let luma = resample_u8_to_u16(y, w, h, w, h, shift);
        let cb = resample_u8_to_u16(u, w / 2, h / 2, cw, ch, shift);
        let cr = resample_u8_to_u16(v, w / 2, h / 2, cw, ch, shift);
        let alpha = if self.settings.alpha {
            match alpha_u8 {
                Some(a) => {
                    if a.len() < w * h {
                        return Err("VC-3 input alpha plane is truncated".into());
                    }
                    Some(resample_u8_to_u16(a, w, h, w, h, shift))
                }
                None => {
                    let opaque = ((1u32 << self.settings.bit_depth) - 1) as u16;
                    Some(vec![opaque; w * h])
                }
            }
        } else {
            None
        };
        let picture = Vc3Picture::new(width, height, self.settings.bit_depth, luma, cb, cr, alpha);
        self.encode_picture(&picture)
    }

    /// Encode one explicit `Vc3Picture` with full depth, sampling, and real alpha.
    pub fn encode_picture(&mut self, picture: &Vc3Picture) -> R<Vec<u8>> {
        let frame = self.encoder.encode_frame(picture)?;
        self.last_frame_bytes = Some(frame.bytes.clone());
        Ok(frame.bytes)
    }
}

// ---------------------------------------------------------------------------
// Elementary Stream I/O (Raw Concatenated SMPTE VC-3 Frames)
// ---------------------------------------------------------------------------

/// Read raw concatenated SMPTE VC-3 access units from a bare `.vc3` stream.
///
/// `frame_count == 0` reads every frame in the file without any artificial cap.
pub fn read_vc3_stream(path: &Path, frame_count: usize) -> R<Vec<Vec<u8>>> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let units = split_vc3_elementary_stream(&bytes, frame_count)?;
    if units.is_empty() {
        return Err(format!("{} holds no SMPTE VC-3 frames", path.display()));
    }
    Ok(units)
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
    let units: Vec<Vec<u8>> = frames.iter().map(|f| f.bytes.clone()).collect();
    write_vc3_access_units(path, &units)
}

/// Write raw concatenated SMPTE VC-3 access units directly to disk.
pub fn write_vc3_access_units(path: &Path, units: &[Vec<u8>]) -> R<usize> {
    let total: usize = units.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for unit in units {
        out.extend_from_slice(unit);
    }
    std::fs::write(path, &out).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(out.len())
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
    let mean_bitrate = if frames == 0 {
        0.0
    } else {
        infos.iter().map(|info| info.achieved_bitrate_mbps).sum::<f64>() / frames as f64
    };
    json!({
        "codec": "vc3",
        "family": infos.first().map(|i| i.family.label()).unwrap_or("vc3_hr"),
        "frames": frames,
        "bytes": bytes,
        "mean_bitrate_mbps": (mean_bitrate * 1000.0).round() / 1000.0,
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
}
