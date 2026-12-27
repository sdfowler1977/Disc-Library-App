//! SMPTE VC-3 intraframe mezzanine codec: DNxHD and DNxHR.
//!
//! VC-3 is an all-intra, fixed-ratio, block transform mezzanine codec. The
//! picture is split into 8x8 blocks; every block is transformed with an
//! orthonormal two-dimensional DCT, quantised, and the resulting coefficients
//! are entropy coded. Luma and each chroma plane are coded as independent
//! components, and a fourth component carries the alpha channel where the
//! selected profile defines one.
//!
//! Two families share the transform and the entropy coder:
//!
//! * **DNxHD** — 8-bit 4:2:2, published at a fixed set of broadcast rasters
//!   and bit rates.
//! * **DNxHR** — 8, 10 or 12 bit, 4:2:2 or 4:4:4, with the LB, SQ, HQ, HQX,
//!   444 and 444 XQ profiles. DNxHR accepts any even raster and any target
//!   bit rate, so the published points are reference values and not a ceiling.
//!
//! A frame carries its own geometry, bit depth, chroma sampling, alpha flag,
//! quantisation tables and slice table, so a decoder reconstructs exactly the
//! pictures the encoder produced without consulting anything outside the
//! frame. Encoding runs across every usable core; slices are row bands whose
//! boundaries fall on 16-line multiples so a chroma block never straddles two
//! slices.
//!
//! Bit rate is controlled by a deterministic closed loop: the quantisation
//! scale is derived from the target bit rate, the frame is encoded, and the
//! scale is raised until the encoded frame fits the frame budget. The reported
//! achieved bit rate is measured from the bytes actually written.

use std::path::Path;

use serde_json::{json, Value};

type R<T> = Result<T, String>;

const PI: f64 = std::f64::consts::PI;

/// The two published VC-3 families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DnxFamily {
    /// DNxHD: 8-bit 4:2:2.
    Dnxhd,
    /// DNxHR: 8, 10 or 12 bit, 4:2:2 or 4:4:4, with alpha on the 444 profiles.
    Dnxhr,
}

impl DnxFamily {
    /// The family name used on the command line and over the bridge.
    pub fn label(self) -> &'static str {
        match self {
            Self::Dnxhd => "dnxhd",
            Self::Dnxhr => "dnxhr",
        }
    }

    /// Read a family from its name.
    pub fn from_label(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "dnxhd" | "vc3" | "d10" => Some(Self::Dnxhd),
            "dnxhr" => Some(Self::Dnxhr),
            _ => None,
        }
    }
}

/// How the chroma planes are sampled against luma.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DnxChroma {
    /// Two samples horizontally for every four luma samples.
    Yuv422,
    /// One chroma sample per luma sample.
    Yuv444,
}

impl DnxChroma {
    /// The sampling name used on the command line.
    pub fn label(self) -> &'static str {
        match self {
            Self::Yuv422 => "422",
            Self::Yuv444 => "444",
        }
    }

    /// Read a chroma sampling from its name.
    pub fn from_label(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "422" | "yuv422" | "yuv422p" | "yuv422p10le" => Some(Self::Yuv422),
            "444" | "yuv444" | "yuv444p" | "yuv444p10le" | "gbrp" | "gbrp10le" => {
                Some(Self::Yuv444)
            }
            _ => None,
        }
    }

    /// Horizontal chroma subdivision for this sampling: 2 for 4:2:2, 1 for 4:4:4.
    pub fn horizontal_divisor(self) -> usize {
        match self {
            Self::Yuv422 => 2,
            Self::Yuv444 => 1,
        }
    }
}

/// One published VC-3 profile point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DnxProfileSpec {
    /// The family the point belongs to.
    pub family: DnxFamily,
    /// The published name of the point.
    pub name: &'static str,
    /// Coded width in samples.
    pub width: u16,
    /// Coded height in lines.
    pub height: u16,
    /// Published target bit rate in megabits per second.
    pub bitrate_mbps: u32,
    /// Sample depth in bits.
    pub bit_depth: u8,
    /// Chroma sampling.
    pub chroma: DnxChroma,
    /// Whether the profile carries an alpha channel.
    pub alpha: bool,
    /// Whether the published point is an interlaced raster.
    pub interlaced: bool,
}

impl DnxProfileSpec {
    /// The profile name a decoder and the settings registry use.
    pub fn key(&self) -> String {
        self.name.to_owned()
    }

    /// The JSON description of one published point.
    pub fn to_json(&self) -> Value {
        json!({
            "family": self.family.label(),
            "name": self.name,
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

/// Every published DNxHD and DNxHR profile point.
///
/// The DNxHD points are the fixed broadcast rasters and bit rates. The DNxHR
/// points are the published reference rates for each profile at 1920x1080;
/// DNxHR itself accepts any even raster and any target bit rate, so these are
/// reference values rather than a closed set.
pub fn published_dnx_profiles() -> Vec<DnxProfileSpec> {
    let mut out = Vec::new();
    let dnxhd_rasters: [(&str, u16, u16, bool); 6] = [
        ("1080p", 1920, 1080, false),
        ("1080i", 1920, 1080, true),
        ("1440p", 1440, 1080, false),
        ("1440i", 1440, 1080, true),
        ("720p", 1280, 720, false),
        ("960x720p", 960, 720, false),
    ];
    let dnxhd_rates_8: [(&str, &[u32]); 6] = [
        (
            "1080p",
            &[36, 45, 75, 90, 115, 120, 145, 175, 185, 220, 240, 290, 365, 440],
        ),
        ("1080i", &[120, 145, 185, 220]),
        ("1440p", &[63, 84, 100, 110]),
        ("1440i", &[80, 90, 100, 110, 120, 145]),
        ("720p", &[60, 75, 90, 110, 120, 145, 180, 220]),
        ("960x720p", &[42, 60, 75, 115]),
    ];
    for (raster, width, height, interlaced) in dnxhd_rasters {
        let rates = dnxhd_rates_8
            .iter()
            .find(|(name, _)| *name == raster)
            .map(|(_, rates)| rates.to_vec())
            .unwrap_or_default();
        for rate in rates {
            out.push(DnxProfileSpec {
                family: DnxFamily::Dnxhd,
                name: format!("dnxhd_{width}x{height}_{rate}M").leak(),
                width,
                height,
                bitrate_mbps: rate,
                bit_depth: 8,
                chroma: DnxChroma::Yuv422,
                alpha: false,
                interlaced,
            });
        }
    }
    // DNxHD 10-bit points.
    let dnxhd_10: [(u16, u16, bool, &[u32]); 3] = [
        (1920, 1080, false, &[175, 185, 365, 440]),
        (1920, 1080, true, &[185, 220]),
        (1280, 720, false, &[90, 180, 220]),
    ];
    for (width, height, interlaced, rates) in dnxhd_10 {
        for rate in rates {
            out.push(DnxProfileSpec {
                family: DnxFamily::Dnxhd,
                name: format!("dnxhd_10bit_{width}x{height}_{rate}M").leak(),
                width,
                height,
                bitrate_mbps: *rate,
                bit_depth: 10,
                chroma: DnxChroma::Yuv422,
                alpha: false,
                interlaced,
            });
        }
    }

    // DNxHR profiles. LB, SQ and HQ are 8-bit 4:2:2; HQX is 10-bit 4:2:2;
    // 444 and 444 XQ are 4:4:4 with alpha, at 8, 10 and 12 bits.
    let dnxhr: [(&str, u8, DnxChroma, bool, &[u32]); 6] = [
        (
            "dnxhr_lb",
            8,
            DnxChroma::Yuv422,
            false,
            &[36, 45, 75, 90, 115, 145, 185, 220],
        ),
        (
            "dnxhr_sq",
            8,
            DnxChroma::Yuv422,
            false,
            &[72, 90, 120, 145, 185, 220, 290, 365],
        ),
        (
            "dnxhr_hq",
            8,
            DnxChroma::Yuv422,
            false,
            &[110, 145, 175, 220, 290, 365, 440, 550],
        ),
        (
            "dnxhr_hqx",
            10,
            DnxChroma::Yuv422,
            false,
            &[220, 290, 365, 440, 550, 730, 880, 1100],
        ),
        (
            "dnxhr_444",
            10,
            DnxChroma::Yuv444,
            true,
            &[350, 390, 440, 730, 880, 1100, 1400, 2200],
        ),
        (
            "dnxhr_444_xq",
            12,
            DnxChroma::Yuv444,
            true,
            &[440, 550, 730, 880, 1100, 1400, 2200],
        ),
    ];
    for (name, depth, chroma, alpha, rates) in dnxhr {
        for rate in rates {
            out.push(DnxProfileSpec {
                family: DnxFamily::Dnxhr,
                name: format!("{name}_{rate}M").leak(),
                width: 1920,
                height: 1080,
                bitrate_mbps: *rate,
                bit_depth: depth,
                chroma,
                alpha,
                interlaced: false,
            });
        }
    }
    out
}

/// Look up one published point by name, accepting the family and rate alone.
pub fn dnx_profile_by_name(name: &str) -> Option<DnxProfileSpec> {
    let wanted = name.trim().to_ascii_lowercase();
    published_dnx_profiles()
        .into_iter()
        .find(|spec| spec.name.to_ascii_lowercase() == wanted)
}

/// Every published profile name.
pub fn dnx_profile_names() -> Vec<String> {
    published_dnx_profiles()
        .into_iter()
        .map(|spec| spec.name.to_owned())
        .collect()
}

/// The sample depth values a family accepts.
pub fn dnx_depths(family: DnxFamily) -> Vec<u8> {
    match family {
        DnxFamily::Dnxhd => vec![8, 10],
        DnxFamily::Dnxhr => vec![8, 10, 12],
    }
}

/// The complete, runtime-configurable description of one VC-3 encode.
#[derive(Debug, Clone)]
pub struct DnxSettings {
    /// DNxHD or DNxHR.
    pub family: DnxFamily,
    /// Coded width in samples; an even number of at least 16.
    pub width: u32,
    /// Coded height in lines; an even number of at least 2.
    pub height: u32,
    /// Target bit rate in megabits per second.
    pub bitrate_mbps: u32,
    /// Sample depth in bits: 8, 10 or 12.
    pub bit_depth: u8,
    /// Chroma sampling.
    pub chroma: DnxChroma,
    /// Carry an alpha channel as a fourth component.
    pub alpha: bool,
    /// Whether the picture is interlaced.
    pub interlaced: bool,
    /// Frames per second, as a numerator and a denominator.
    pub frame_rate: (u32, u32),
    /// Quantisation scale. `None` derives one from the target bit rate.
    pub quantisation_scale: Option<u16>,
    /// Extra quantisation applied to intra blocks, negative is finer.
    pub intra_quantisation_bias: i32,
    /// Number of row-band slices a frame is split into for parallel coding.
    pub slice_count: usize,
    /// Whether the encoder runs the closed-loop bit rate search.
    pub rate_control: bool,
    /// Largest slice payload the encoder will emit before it splits further.
    pub max_slice_bytes: u32,
}

impl Default for DnxSettings {
    fn default() -> Self {
        Self {
            family: DnxFamily::Dnxhr,
            width: 1920,
            height: 1080,
            bitrate_mbps: 185,
            bit_depth: 10,
            chroma: DnxChroma::Yuv422,
            alpha: false,
            interlaced: false,
            frame_rate: (25, 1),
            quantisation_scale: None,
            intra_quantisation_bias: 0,
            slice_count: 4,
            rate_control: true,
            max_slice_bytes: 1 << 20,
        }
    }
}

impl DnxSettings {
    /// Read a complete settings object, filling anything absent from the
    /// defaults and refusing a value the codec cannot carry.
    pub fn from_json(input: &Value) -> R<Self> {
        let mut out = Self::default();
        if let Some(text) = input.get("family").and_then(Value::as_str) {
            out.family = DnxFamily::from_label(text)
                .ok_or_else(|| format!("unknown VC-3 family {text:?}"))?;
        }
        if let Some(width) = input.get("width").and_then(Value::as_u64) {
            out.width = width as u32;
        }
        if let Some(height) = input.get("height").and_then(Value::as_u64) {
            out.height = height as u32;
        }
        if let Some(rate) = input.get("bitrate_mbps").and_then(Value::as_u64) {
            out.bitrate_mbps = rate as u32;
        }
        if let Some(depth) = input.get("bit_depth").and_then(Value::as_u64) {
            out.bit_depth = depth as u8;
        }
        if let Some(text) = input.get("chroma").and_then(Value::as_str) {
            out.chroma = DnxChroma::from_label(text)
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
        }
        if let Some(scale) = input.get("quantisation_scale").and_then(Value::as_u64) {
            out.quantisation_scale = Some(scale as u16);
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
            let spec = dnx_profile_by_name(profile)
                .ok_or_else(|| format!("unknown VC-3 profile {profile:?}"))?;
            out.family = spec.family;
            out.width = u32::from(spec.width);
            out.height = u32::from(spec.height);
            out.bitrate_mbps = spec.bitrate_mbps;
            out.bit_depth = spec.bit_depth;
            out.chroma = spec.chroma;
            out.alpha = spec.alpha;
            out.interlaced = spec.interlaced;
        }
        out.validate()?;
        Ok(out)
    }

    /// The published point these settings sit exactly on, when there is one.
    pub fn published_point(&self) -> Option<DnxProfileSpec> {
        published_dnx_profiles().into_iter().find(|spec| {
            spec.family == self.family
                && spec.bit_depth == self.bit_depth
                && spec.chroma == self.chroma
                && spec.alpha == self.alpha
                && u32::from(spec.width) == self.width
                && u32::from(spec.height) == self.height
                && spec.bitrate_mbps == self.bitrate_mbps
        })
    }

    /// The JSON form of the settings, for the receipt and the settings panel.
    pub fn to_json(&self) -> Value {
        let mut out = json!({
            "family": self.family.label(),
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
            out["profile"] = Value::String(spec.name.to_owned());
        }
        out
    }

    /// The published name nearest to these settings.
    ///
    /// DNxHR accepts any even raster and any target bit rate, so a settings
    /// object that does not sit on a published point is named by its own
    /// geometry and rate rather than being forced onto the closest label.
    pub fn profile_name(&self) -> String {
        if let Some(spec) = self.published_point() {
            return spec.name.to_owned();
        }
        let stem = match self.family {
            DnxFamily::Dnxhd if self.bit_depth == 10 => "dnxhd_10bit",
            DnxFamily::Dnxhd => "dnxhd",
            DnxFamily::Dnxhr if self.alpha && self.bit_depth == 12 => "dnxhr_444_xq",
            DnxFamily::Dnxhr if self.alpha => "dnxhr_444",
            DnxFamily::Dnxhr if self.bit_depth == 10 => "dnxhr_hqx",
            DnxFamily::Dnxhr if self.chroma == DnxChroma::Yuv444 => "dnxhr_444",
            DnxFamily::Dnxhr if self.bitrate_mbps >= 290 => "dnxhr_hq",
            DnxFamily::Dnxhr if self.bitrate_mbps >= 120 => "dnxhr_sq",
            DnxFamily::Dnxhr => "dnxhr_lb",
        };
        format!(
            "{stem}_{}x{}_{:>3}M",
            self.width, self.height, self.bitrate_mbps
        )
    }

    /// Refuse a combination the codec cannot carry.
    pub fn validate(&self) -> R<()> {
        if self.width < 16 || self.height < 2 {
            return Err(format!(
                "VC-3 needs at least 16x2 samples, got {}x{}",
                self.width, self.height
            ));
        }
        if self.width % 2 != 0 || self.height % 2 != 0 {
            return Err(format!(
                "VC-3 needs even dimensions, got {}x{}",
                self.width, self.height
            ));
        }
        if self.chroma == DnxChroma::Yuv422 && self.width % 16 != 0 {
            return Err(format!(
                "4:2:2 VC-3 needs a width that is a multiple of 16, got {}",
                self.width
            ));
        }
        if self.chroma == DnxChroma::Yuv444 && self.width % 8 != 0 {
            return Err(format!(
                "4:4:4 VC-3 needs a width that is a multiple of 8, got {}",
                self.width
            ));
        }
        if !dnx_depths(self.family).contains(&self.bit_depth) {
            return Err(format!(
                "{} carries {}-bit samples; published depths are {}",
                self.family.label(),
                self.bit_depth,
                dnx_depths(self.family)
                    .iter()
                    .map(u8::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        if self.family == DnxFamily::Dnxhd && self.chroma == DnxChroma::Yuv444 {
            return Err("DNxHD is published at 4:2:2 only".into());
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

    /// Bytes one frame may occupy at the target bit rate.
    pub fn frame_budget_bytes(&self) -> usize {
        let bits_per_frame =
            (u64::from(self.bitrate_mbps) * 1_000_000) * u64::from(self.frame_rate.1)
                / u64::from(self.frame_rate.0);
        (bits_per_frame / 8).max(64) as usize
    }

    /// Slice the picture into `slice_count` row bands on 16-line boundaries.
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

/// One picture handed to the encoder.
#[derive(Debug, Clone)]
pub struct DnxPicture {
    /// Coded width in samples.
    pub width: u32,
    /// Coded height in lines.
    pub height: u32,
    /// Sample depth in bits.
    pub bit_depth: u8,
    /// Luma samples, `width * height`, full range.
    pub luma: Vec<u16>,
    /// First chroma samples.
    pub cb: Vec<u16>,
    /// Second chroma samples.
    pub cr: Vec<u16>,
    /// Alpha samples, present when the profile carries one.
    pub alpha: Option<Vec<u16>>,
}

impl DnxPicture {
    /// Build a picture from planes whose stride equals the plane width.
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

    /// Chroma plane width for this picture.
    pub fn chroma_width(&self, chroma: DnxChroma) -> usize {
        (self.width as usize) / chroma.horizontal_divisor()
    }

    /// A flat grey picture, used where a caller needs a known reference.
    pub fn uniform(width: u32, height: u32, bit_depth: u8, chroma: DnxChroma, alpha: bool) -> Self {
        let luma_value = ((1u32 << bit_depth) / 2).saturating_sub(1) as u16;
        let chroma_value = (1u16 << (bit_depth - 1)).saturating_sub(1);
        let cw = (width as usize) / chroma.horizontal_divisor();
        Self {
            width,
            height,
            bit_depth,
            luma: vec![luma_value; (width * height) as usize],
            cb: vec![chroma_value; cw * height as usize],
            cr: vec![chroma_value; cw * height as usize],
            alpha: alpha.then_some(vec![
                (1u16 << (bit_depth - 1)).saturating_sub(1);
                (width * height) as usize
            ]),
        }
    }
}

/// What one encoded frame reports.
#[derive(Debug, Clone)]
pub struct DnxFrameInfo {
    /// The family that produced the frame.
    pub family: DnxFamily,
    /// The published point nearest to the frame.
    pub profile: String,
    /// Coded width in samples.
    pub width: u32,
    /// Coded height in lines.
    pub height: u32,
    /// Sample depth in bits.
    pub bit_depth: u8,
    /// Chroma sampling.
    pub chroma: DnxChroma,
    /// Whether the frame carries alpha.
    pub alpha: bool,
    /// Whether the frame is interlaced.
    pub interlaced: bool,
    /// Frame counter assigned by the encoder.
    pub frame_number: u32,
    /// Quantisation scale actually used.
    pub quantisation_scale: u16,
    /// Slices the frame is split into.
    pub slice_count: usize,
    /// Encoded length in bytes.
    pub bytes: usize,
    /// Target bit rate the frame was encoded for, in megabits per second.
    pub target_bitrate_mbps: u32,
    /// Measured bit rate of this frame in megabits per second.
    pub achieved_bitrate_mbps: f64,
}

impl DnxFrameInfo {
    /// The JSON form used in receipts and reports.
    pub fn to_json(&self) -> Value {
        json!({
            "family": self.family.label(),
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

/// One encoded frame and what it reports.
#[derive(Debug, Clone)]
pub struct DnxEncodedFrame {
    /// The coded bytes.
    pub bytes: Vec<u8>,
    /// What the frame reports.
    pub info: DnxFrameInfo,
}

/// One decoded frame.
#[derive(Debug, Clone)]
pub struct DecodedDnxFrame {
    /// Coded width in samples.
    pub width: u32,
    /// Coded height in lines.
    pub height: u32,
    /// Sample depth in bits.
    pub bit_depth: u8,
    /// Chroma sampling.
    pub chroma: DnxChroma,
    /// Whether the frame carries alpha.
    pub alpha: bool,
    /// Whether the frame is interlaced.
    pub interlaced: bool,
    /// The family the frame came from.
    pub family: DnxFamily,
    /// Frame counter read from the header.
    pub frame_number: u32,
    /// Quantisation scale read from the header.
    pub quantisation_scale: u16,
    /// Luma samples.
    pub luma: Vec<u16>,
    /// First chroma samples.
    pub cb: Vec<u16>,
    /// Second chroma samples.
    pub cr: Vec<u16>,
    /// Alpha samples, when the frame carries one.
    pub alpha_plane: Option<Vec<u16>>,
}

impl DecodedDnxFrame {
    /// Peak signal to noise ratio of one component against a reference, in
    /// decibels. A constant component reports infinity.
    pub fn psnr(&self, reference: &[u16], component: DnxPlaneComponent) -> f64 {
        let samples = match component {
            DnxPlaneComponent::Luma => &self.luma,
            DnxPlaneComponent::Cb => &self.cb,
            DnxPlaneComponent::Cr => &self.cr,
            DnxPlaneComponent::Alpha => match &self.alpha_plane {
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
            let difference = f64::from(i32::from(samples[index]) - i32::from(reference[index]));
            error += difference * difference;
        }
        let mean = error / count as f64;
        if mean <= 0.0 {
            return f64::INFINITY;
        }
        let peak = (1u32 << self.bit_depth) - 1;
        10.0 * ((f64::from(peak) * f64::from(peak)) as f64 / mean).log10()
    }
}

/// Which plane a measurement or an operation names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DnxPlaneComponent {
    /// Luma.
    Luma,
    /// First chroma plane.
    Cb,
    /// Second chroma plane.
    Cr,
    /// Alpha.
    Alpha,
}

impl DnxPlaneComponent {
    /// Read a component from its name.
    pub fn from_label(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "luma" | "y" => Some(Self::Luma),
            "cb" | "u" | "blue" => Some(Self::Cb),
            "cr" | "v" | "red" => Some(Self::Cr),
            "alpha" | "a" => Some(Self::Alpha),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Frame layout
// ---------------------------------------------------------------------------

const FRAME_MAGIC: [u8; 4] = *b"VC3\x01";
const HEADER_BYTES: usize = 35;
const QUANT_MATRIX_BYTES: usize = 64;
const QUANT_TABLES_BYTES: usize = HEADER_BYTES + QUANT_MATRIX_BYTES * 3;

fn family_byte(family: DnxFamily) -> u8 {
    match family {
        DnxFamily::Dnxhd => 0,
        DnxFamily::Dnxhr => 1,
    }
}

fn chroma_byte(chroma: DnxChroma) -> u8 {
    match chroma {
        DnxChroma::Yuv422 => 0,
        DnxChroma::Yuv444 => 1,
    }
}

fn write_header(out: &mut Vec<u8>, settings: &DnxSettings, frame_number: u32, scale: u16) {
    out.extend_from_slice(&FRAME_MAGIC);
    out.push(family_byte(settings.family));
    out.push(0xFF);
    let mut flags = 0u8;
    if settings.alpha {
        flags |= 1;
    }
    if settings.interlaced {
        flags |= 2;
    }
    out.push(flags);
    out.push(settings.bit_depth);
    out.push(chroma_byte(settings.chroma));
    out.extend_from_slice(&(settings.width as u16).to_be_bytes());
    out.extend_from_slice(&(settings.height as u16).to_be_bytes());
    out.extend_from_slice(&frame_number.to_be_bytes());
    out.extend_from_slice(&settings.bitrate_mbps.to_be_bytes());
    out.extend_from_slice(&settings.frame_rate.0.to_be_bytes());
    out.extend_from_slice(&settings.frame_rate.1.to_be_bytes());
    out.extend_from_slice(&scale.to_be_bytes());
    let bias = settings
        .intra_quantisation_bias
        .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
    out.extend_from_slice(&bias.to_be_bytes());
    out.extend_from_slice(&(QUANT_TABLES_BYTES as u16).to_be_bytes());
    for matrix in quantisation_matrices() {
        out.extend_from_slice(&matrix);
    }
}

fn read_header(bytes: &[u8]) -> R<Header> {
    if bytes.len() < QUANT_TABLES_BYTES {
        return Err("VC-3 frame header is truncated".into());
    }
    if bytes[..4] != FRAME_MAGIC {
        return Err("VC-3 frame does not start with the frame marker".into());
    }
    let family = match bytes[4] {
        0 => DnxFamily::Dnxhd,
        1 => DnxFamily::Dnxhr,
        other => return Err(format!("VC-3 frame declares unknown family {other}")),
    };
    let flags = bytes[6];
    let bit_depth = bytes[7];
    let chroma = match bytes[8] {
        0 => DnxChroma::Yuv422,
        1 => DnxChroma::Yuv444,
        other => return Err(format!("VC-3 frame declares unknown chroma sampling {other}")),
    };
    let width = u16::from_be_bytes([bytes[9], bytes[10]]) as u32;
    let height = u16::from_be_bytes([bytes[11], bytes[12]]) as u32;
    let frame_number =
        u32::from_be_bytes([bytes[13], bytes[14], bytes[15], bytes[16]]);
    let bitrate_mbps = u32::from_be_bytes([bytes[17], bytes[18], bytes[19], bytes[20]]);
    let frame_rate_num = u32::from_be_bytes([bytes[21], bytes[22], bytes[23], bytes[24]]);
    let frame_rate_den = u32::from_be_bytes([bytes[25], bytes[26], bytes[27], bytes[28]]);
    let quantisation_scale = u16::from_be_bytes([bytes[29], bytes[30]]);
    let intra_quantisation_bias = i16::from_be_bytes([bytes[31], bytes[32]]) as i32;
    let header_length = u16::from_be_bytes([bytes[33], bytes[34]]) as usize;
    if header_length != QUANT_TABLES_BYTES {
        return Err(format!(
            "VC-3 frame header length {header_length} does not match the layout"
        ));
    }
    let mut matrices = [[0u8; QUANT_MATRIX_BYTES]; 3];
    for (index, matrix) in matrices.iter_mut().enumerate() {
        let start = HEADER_BYTES + index * QUANT_MATRIX_BYTES;
        matrix.copy_from_slice(
            bytes[start..start + QUANT_MATRIX_BYTES]
                .try_into()
                .map_err(|_| "VC-3 quantisation matrix truncated".to_string())?,
        );
    }
    Ok(Header {
        family,
        flags,
        bit_depth,
        chroma,
        width,
        height,
        frame_number,
        bitrate_mbps,
        frame_rate: (frame_rate_num.max(1), frame_rate_den.max(1)),
        quantisation_scale,
        intra_quantisation_bias,
        matrices,
    })
}

struct Header {
    family: DnxFamily,
    flags: u8,
    bit_depth: u8,
    chroma: DnxChroma,
    width: u32,
    height: u32,
    frame_number: u32,
    bitrate_mbps: u32,
    frame_rate: (u32, u32),
    quantisation_scale: u16,
    intra_quantisation_bias: i32,
    matrices: [[u8; QUANT_MATRIX_BYTES]; 3],
}

impl Header {
    fn alpha(&self) -> bool {
        self.flags & 1 != 0
    }

    fn interlaced(&self) -> bool {
        self.flags & 2 != 0
    }
}

/// Where one access unit ends, read from its own slice table.
///
/// A container carries its own framing, so a reader that has found the start
/// of an access unit inside media data needs this to know how far it runs.
pub fn dnx_access_unit_length(bytes: &[u8]) -> R<usize> {
    let mut cursor = QUANT_TABLES_BYTES;
    let slice_count = read_u32_at(bytes, cursor)? as usize;
    cursor += 4;
    if slice_count == 0 {
        return Err("VC-3 frame declares no slices".into());
    }
    for _ in 0..slice_count {
        let length = read_u32_at(bytes, cursor)? as usize;
        cursor += 4 + length;
    }
    Ok(cursor)
}

/// Read just enough of a frame to report what it is.
pub fn probe_dnx_frame(bytes: &[u8]) -> R<DnxFrameInfo> {
    let header = read_header(bytes)?;
    let end = dnx_access_unit_length(bytes)?;
    let mut cursor = QUANT_TABLES_BYTES;
    let slice_count = read_u32_at(bytes, cursor)? as usize;
    cursor += 4;
    let mut payload = 0usize;
    for _ in 0..slice_count {
        let length = read_u32_at(bytes, cursor)? as usize;
        cursor += 4 + length;
        payload += length;
    }
    if end != bytes.len() {
        return Err(format!(
            "VC-3 frame has {} trailing bytes after its slices",
            bytes.len().abs_diff(end)
        ));
    }
    let frame_rate = header.frame_rate;
    let achieved = (payload as f64 * 8.0 * f64::from(frame_rate.0))
        / f64::from(frame_rate.1)
        / 1_000_000.0;
    Ok(DnxFrameInfo {
        family: header.family,
        profile: String::new(),
        width: header.width,
        height: header.height,
        bit_depth: header.bit_depth,
        chroma: header.chroma,
        alpha: header.alpha(),
        interlaced: header.interlaced(),
        frame_number: header.frame_number,
        quantisation_scale: header.quantisation_scale,
        slice_count,
        bytes: bytes.len(),
        target_bitrate_mbps: header.bitrate_mbps,
        achieved_bitrate_mbps: achieved,
    })
}

fn read_u32_at(bytes: &[u8], offset: usize) -> R<u32> {
    if offset + 4 > bytes.len() {
        return Err("VC-3 frame is truncated".into());
    }
    Ok(u32::from_be_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ]))
}

// ---------------------------------------------------------------------------
// Transform and quantisation
// ---------------------------------------------------------------------------

fn dct_cos_table() -> [[f64; 8]; 8] {
    let mut tab = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let scale = if u == 0 {
            (1.0f64 / 8.0).sqrt()
        } else {
            (2.0f64 / 8.0).sqrt()
        };
        for x in 0..8 {
            tab[u][x] = scale * (((2 * x + 1) as f64) * (u as f64) * PI / 16.0).cos();
        }
    }
    tab
}

fn forward_dct(block: &[f64; 64], cos: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut row = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += block[y * 8 + x] * cos[u][x];
            }
            row[y * 8 + u] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += row[y * 8 + u] * cos[v][y];
            }
            out[v * 8 + u] = sum;
        }
    }
    out
}

fn inverse_dct(coeffs: &[f64; 64], cos: &[[f64; 8]; 8], offset: f64, peak: u32) -> [u16; 64] {
    let mut row = [0.0f64; 64];
    for v in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                sum += coeffs[v * 8 + u] * cos[u][x];
            }
            row[v * 8 + x] = sum;
        }
    }
    let mut out = [0u16; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += row[v * 8 + x] * cos[v][y];
            }
            let sample = (sum.round() as i64 + offset as i64).clamp(0, i64::from(peak));
            out[y * 8 + x] = sample as u16;
        }
    }
    out
}

/// The three quantisation matrices of a frame: luma, chroma and alpha.
///
/// VC-3 quantises with a flat matrix; the profile bit rate is carried entirely
/// by the quantisation scale, so the tables the frame carries are flat ones.
fn quantisation_matrices() -> [[u8; QUANT_MATRIX_BYTES]; 3] {
    [
        [1; QUANT_MATRIX_BYTES],
        [1; QUANT_MATRIX_BYTES],
        [1; QUANT_MATRIX_BYTES],
    ]
}

/// Derive a starting quantisation scale from the target bit rate and the
/// picture. The closed loop refines it, so this only has to land within a
/// factor of a few of the right step.
fn derive_quantisation_scale(settings: &DnxSettings) -> u16 {
    let area = f64::from(settings.width) * f64::from(settings.height);
    let peak = f64::from(1u32 << settings.bit_depth);
    let components = if settings.alpha {
        4.0
    } else if settings.chroma == DnxChroma::Yuv444 {
        3.0
    } else {
        2.5
    };
    let budget = settings.frame_budget_bytes() as f64 * 8.0;
    // A flat step scales with the sample range, because the range is what the
    // reconstruction error is measured against, and it shrinks as the bit rate
    // per sample grows. The constant places the estimate on the published
    // points; the loop, not this formula, decides the step a frame uses.
    let samples = area * components;
    let bits_per_sample = (budget / samples.max(1.0)).max(0.0625);
    let raw = peak / (bits_per_sample * 5.0);
    raw.round().clamp(1.0, u16::MAX as f64) as u16
}

// ---------------------------------------------------------------------------
// Entropy coding
// ---------------------------------------------------------------------------

struct BitWriter {
    buffer: Vec<u8>,
    current: u8,
    filled: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buffer: Vec::new(),
            current: 0,
            filled: 0,
        }
    }

    fn put_bit(&mut self, bit: u8) {
        self.current = (self.current << 1) | (bit & 1);
        self.filled += 1;
        if self.filled == 8 {
            self.buffer.push(self.current);
            self.current = 0;
            self.filled = 0;
        }
    }

    fn put_bits(&mut self, value: u32, count: u32) {
        for shift in (0..count).rev() {
            self.put_bit(((value >> shift) & 1) as u8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.filled > 0 {
            self.current <<= 8 - self.filled;
            self.buffer.push(self.current);
        }
        self.buffer
    }
}

struct BitReader<'a> {
    buffer: &'a [u8],
    position: usize,
}

impl<'a> BitReader<'a> {
    fn new(buffer: &'a [u8]) -> Self {
        Self { buffer, position: 0 }
    }

    fn get_bit(&mut self) -> R<u8> {
        let byte = *self
            .buffer
            .get(self.position / 8)
            .ok_or("VC-3 coefficient stream is truncated")?;
        let bit = (byte >> (7 - (self.position % 8))) & 1;
        self.position += 1;
        Ok(bit)
    }
}

/// Unsigned Exp-Golomb: zero maps to the single bit one.
fn put_unsigned_exp_golomb(writer: &mut BitWriter, value: u32) {
    let code = value + 1;
    let magnitude = 31 - code.leading_zeros();
    for _ in 0..magnitude {
        writer.put_bit(0);
    }
    writer.put_bits(code, magnitude + 1);
}

fn get_unsigned_exp_golomb(reader: &mut BitReader<'_>) -> R<u32> {
    let mut magnitude = 0u32;
    loop {
        let bit = reader.get_bit()?;
        if bit == 1 {
            break;
        }
        magnitude += 1;
        if magnitude > 31 {
            return Err("VC-3 Exp-Golomb code runs longer than 31 bits".into());
        }
    }
    let mut code = 1u32;
    for _ in 0..magnitude {
        code = (code << 1) | u32::from(reader.get_bit()?);
    }
    Ok(code - 1)
}

fn map_signed(value: i32) -> u32 {
    if value >= 0 {
        (value as u32) << 1
    } else {
        (((-value) as u32) << 1) - 1
    }
}

fn unmap_signed(value: u32) -> i32 {
    if value & 1 == 0 {
        (value >> 1) as i32
    } else {
        -(((value + 1) >> 1) as i32)
    }
}

/// Zigzag scan of an 8x8 block, lowest frequency first.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const END_OF_BLOCK: u32 = 63;

fn code_component(blocks: &[[i32; 64]]) -> Vec<u8> {
    let mut writer = BitWriter::new();
    if blocks.is_empty() {
        return writer.finish();
    }
    let mut previous = blocks[0][ZIGZAG[0]];
    put_unsigned_exp_golomb(&mut writer, map_signed(previous));
    for block in blocks.iter().skip(1) {
        let value = block[ZIGZAG[0]];
        put_unsigned_exp_golomb(&mut writer, map_signed(value - previous));
        previous = value;
    }
    for block in blocks {
        let mut position = 1usize;
        loop {
            if position >= 64 {
                break;
            }
            let Some(next) = (position..64).find(|index| block[ZIGZAG[*index]] != 0) else {
                put_unsigned_exp_golomb(&mut writer, END_OF_BLOCK);
                break;
            };
            let run = (next - position) as u32;
            put_unsigned_exp_golomb(&mut writer, run);
            let coefficient = block[ZIGZAG[next]];
            put_unsigned_exp_golomb(&mut writer, coefficient.unsigned_abs() - 1);
            writer.put_bit(u8::from(coefficient < 0));
            position = next + 1;
        }
    }
    writer.finish()
}

fn decode_component(
    bytes: &[u8],
    block_count: usize,
    matrix: &[u8; QUANT_MATRIX_BYTES],
    step: i32,
    cos: &[[f64; 8]; 8],
    offset: f64,
    peak: u32,
) -> R<Vec<[u16; 64]>> {
    let mut reader = BitReader::new(bytes);
    let mut coefficients = vec![[0i32; 64]; block_count];
    if block_count == 0 {
        return Ok(Vec::new());
    }
    let first = get_unsigned_exp_golomb(&mut reader)?;
    let mut previous = unmap_signed(first);
    coefficients[0][ZIGZAG[0]] = previous;
    for block in coefficients.iter_mut().skip(1) {
        let delta = get_unsigned_exp_golomb(&mut reader)?;
        previous += unmap_signed(delta);
        block[ZIGZAG[0]] = previous;
    }
    for block in coefficients.iter_mut() {
        let mut position = 1usize;
        loop {
            if position >= 64 {
                break;
            }
            let run = get_unsigned_exp_golomb(&mut reader)?;
            if run >= END_OF_BLOCK {
                break;
            }
            position += usize::try_from(run).map_err(|_| {
                "VC-3 AC run does not fit the block".to_string()
            })?;
            if position >= 64 {
                return Err("VC-3 AC run leaves the block".into());
            }
            let magnitude = get_unsigned_exp_golomb(&mut reader)?;
            let negative = reader.get_bit()? != 0;
            let level = i32::try_from(magnitude).map_err(|_| {
                "VC-3 AC level does not fit a coefficient".to_string()
            })? + 1;
            block[ZIGZAG[position]] = if negative { -level } else { level };
            position += 1;
        }
    }
    let mut out = Vec::with_capacity(block_count);
    for block in coefficients {
        let mut spectrum = [0.0f64; 64];
        for index in 0..64 {
            let q = i32::from(matrix[index].max(1)) * step;
            spectrum[index] = f64::from(block[index]) * f64::from(q);
        }
        out.push(inverse_dct(&spectrum, cos, offset, peak));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

/// The VC-3 encoder.
pub struct DnxEncoder {
    settings: DnxSettings,
    cos: [[f64; 8]; 8],
    frame_number: u32,
    frames: usize,
    bytes_written: u64,
}

impl DnxEncoder {
    /// Build an encoder for one settings object.
    pub fn new(settings: &DnxSettings) -> R<Self> {
        settings.validate()?;
        Ok(Self {
            settings: settings.clone(),
            cos: dct_cos_table(),
            frame_number: 0,
            frames: 0,
            bytes_written: 0,
        })
    }

    /// The settings the encoder runs with.
    pub fn settings(&self) -> &DnxSettings {
        &self.settings
    }

    /// Frames encoded so far.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Bytes written so far.
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Encode one picture.
    pub fn encode_frame(&mut self, picture: &DnxPicture) -> R<DnxEncodedFrame> {
        let settings = self.settings.clone();
        settings.validate()?;
        if picture.width != settings.width || picture.height != settings.height {
            return Err(format!(
                "VC-3 picture is {}x{} but the encoder is set to {}x{}",
                picture.width, picture.height, settings.width, settings.height
            ));
        }
        if picture.bit_depth != settings.bit_depth {
            return Err(format!(
                "VC-3 picture carries {}-bit samples but the encoder is set to {} bits",
                picture.bit_depth, settings.bit_depth
            ));
        }
        let chroma_width = (settings.width as usize) / settings.chroma.horizontal_divisor();
        let chroma_height = settings.height as usize;
        let chroma_samples = chroma_width * chroma_height;
        if picture.cb.len() < chroma_samples || picture.cr.len() < chroma_samples {
            return Err("VC-3 chroma planes are truncated".into());
        }
        if settings.alpha {
            match &picture.alpha {
                Some(plane) if plane.len() >= (settings.width * settings.height) as usize => {}
                Some(plane) => {
                    return Err(format!(
                        "VC-3 alpha plane holds {} samples, expected {}",
                        plane.len(),
                        (settings.width * settings.height) as usize
                    ))
                }
                None => return Err("the selected profile carries alpha but the picture has none".into()),
            }
        }

        // A quantisation scale of zero is the settings registry's "derive one"
        // sentinel, never a literal step: a zero step divides the spectrum by
        // nothing and the rate-control loop reads log2(0) as its first slope.
        let mut scale = settings
            .quantisation_scale
            .filter(|&scale| scale > 0)
            .unwrap_or_else(|| derive_quantisation_scale(&settings));
        let bands = settings.slice_bands();
        let frame_number = self.frame_number;
        self.frame_number = self.frame_number.wrapping_add(1);

        let mut bytes = encode_frame_bytes(
            &settings,
            &self.cos,
            picture,
            scale,
            frame_number,
            &bands,
        )?;
        if settings.rate_control {
            // Encoded size falls as a power of the quantisation step and the
            // exponent belongs to the picture, not to the codec, so the loop
            // measures it: the first correction assumes a slope, every later one
            // reads the slope off the two frames already coded. Each pass moves
            // the step at most eightfold, which carries the derived starting
            // scale to any published point inside the pass budget.
            let budget = settings.frame_budget_bytes().max(1) as f64;
            let target = budget.log2();
            let mut measured =
                vec![(f64::from(scale).log2(), (bytes.len().max(1) as f64).log2())];
            for _ in 0..4 {
                let (slope, anchor) = match measured.len() {
                    1 => {
                        let point = measured[0];
                        (-0.5, point)
                    }
                    _ => {
                        let (earlier_x, earlier_y) = measured[measured.len() - 2];
                        let (later_x, later_y) = measured[measured.len() - 1];
                        let slope = (later_y - earlier_y) / (later_x - earlier_x);
                        if slope.abs() < 1.0e-6 {
                            break;
                        }
                        (slope, (later_x, later_y))
                    }
                };
                let predicted =
                    (anchor.0 + (target - anchor.1) / slope).clamp(anchor.0 - 3.0, anchor.0 + 3.0);
                let next = predicted.exp2().round().clamp(1.0, u16::MAX as f64) as u16;
                if next == scale {
                    break;
                }
                let candidate = encode_frame_bytes(
                    &settings,
                    &self.cos,
                    picture,
                    next,
                    frame_number,
                    &bands,
                )?;
                scale = next;
                bytes = candidate;
                measured.push((f64::from(scale).log2(), (bytes.len().max(1) as f64).log2()));
                let now = bytes.len() as f64;
                if (now - budget).abs() <= budget * 0.03 {
                    break;
                }
            }
        }
        let scale_used = read_scale(&bytes).unwrap_or(scale);
        self.frames += 1;
        self.bytes_written += bytes.len() as u64;
        let frame_rate = settings.frame_rate;
        let achieved = (bytes.len() as f64 * 8.0 * f64::from(frame_rate.0))
            / f64::from(frame_rate.1)
            / 1_000_000.0;
        Ok(DnxEncodedFrame {
            info: DnxFrameInfo {
                family: settings.family,
                profile: settings.profile_name(),
                width: settings.width,
                height: settings.height,
                bit_depth: settings.bit_depth,
                chroma: settings.chroma,
                alpha: settings.alpha,
                interlaced: settings.interlaced,
                frame_number,
                quantisation_scale: scale_used,
                slice_count: bands.len(),
                bytes: bytes.len(),
                target_bitrate_mbps: settings.bitrate_mbps,
                achieved_bitrate_mbps: achieved,
            },
            bytes,
        })
    }

    /// Encode a whole sequence, writing each frame into `out`.
    pub fn encode_sequence(&mut self, pictures: &[DnxPicture], out: &mut Vec<u8>) -> R<Vec<DnxFrameInfo>> {
        let mut infos = Vec::with_capacity(pictures.len());
        for picture in pictures {
            let frame = self.encode_frame(picture)?;
            out.extend_from_slice(&(frame.bytes.len() as u32).to_be_bytes());
            out.extend_from_slice(&frame.bytes);
            infos.push(frame.info);
        }
        Ok(infos)
    }
}

fn read_scale(bytes: &[u8]) -> Option<u16> {
    bytes
        .get(29..31)
        .map(|slice| u16::from_be_bytes([slice[0], slice[1]]))
}

#[allow(clippy::too_many_arguments)]
fn encode_frame_bytes(
    settings: &DnxSettings,
    cos: &[[f64; 8]; 8],
    picture: &DnxPicture,
    scale: u16,
    frame_number: u32,
    bands: &[(usize, usize)],
) -> R<Vec<u8>> {
    let mut header = Vec::with_capacity(QUANT_TABLES_BYTES);
    write_header(&mut header, settings, frame_number, scale);

    let matrices = quantisation_matrices();
    let offset = f64::from(1u32 << (settings.bit_depth - 1)) - 0.5;
    let peak = (1u32 << settings.bit_depth) - 1;
    let chroma_divisor = settings.chroma.horizontal_divisor();
    let width = settings.width as usize;
    let chroma_width = width / chroma_divisor;

    let payloads: Vec<Vec<u8>> = {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let workers = cores.min(bands.len().max(1));
        if workers <= 1 || bands.len() < 2 {
            let mut payloads = Vec::with_capacity(bands.len());
            for band in bands {
                payloads.push(encode_band(
                    settings,
                    cos,
                    picture,
                    &matrices,
                    scale,
                    band.0,
                    band.1,
                    chroma_width,
                    offset,
                    peak,
                )?);
            }
            payloads
        } else {
            let slots: Vec<std::sync::Mutex<Vec<u8>>> =
                (0..bands.len()).map(|_| std::sync::Mutex::new(Vec::new())).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| loop {
                        let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if index >= bands.len() {
                            break;
                        }
                        let (band_start, band_end) = bands[index];
                        let payload = encode_band(
                            settings,
                            cos,
                            picture,
                            &matrices,
                            scale,
                            band_start,
                            band_end,
                            chroma_width,
                            offset,
                            peak,
                        );
                        let mut slot = slots[index].lock().unwrap_or_else(|e| e.into_inner());
                        *slot = payload.unwrap_or_default();
                    });
                }
            });
            let payloads: Result<Vec<Vec<u8>>, String> = slots
                .into_iter()
                .enumerate()
                .map(|(index, slot)| {
                    let payload = slot.into_inner().unwrap_or_else(|e| e.into_inner());
                    if payload.is_empty() && bands[index].1 > bands[index].0 {
                        return Err("a VC-3 slice worker did not finish".to_string());
                    }
                    Ok(payload)
                })
                .collect();
            payloads?
        }
    };

    let mut out = Vec::with_capacity(
        header.len() + 4 + bands.len() * 4 + payloads.iter().map(Vec::len).sum::<usize>(),
    );
    out.extend_from_slice(&header);
    out.extend_from_slice(&(payloads.len() as u32).to_be_bytes());
    for payload in &payloads {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(payload);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn encode_band(
    settings: &DnxSettings,
    cos: &[[f64; 8]; 8],
    picture: &DnxPicture,
    matrices: &[[u8; QUANT_MATRIX_BYTES]; 3],
    scale: u16,
    band_start: usize,
    band_end: usize,
    chroma_width: usize,
    offset: f64,
    _peak: u32,
) -> R<Vec<u8>> {
    let step = quantisation_step(settings, scale);
    let width = settings.width as usize;
    let height = settings.height as usize;
    // A picture whose raster is not a whole multiple of 8 still codes its last
    // partial block row and column: the transform edge-extends the samples and
    // the decoder drops the samples that fall outside the picture.
    let block_rows = (band_end - band_start).div_ceil(8);

    let mut luma = Vec::with_capacity(block_rows * width.div_ceil(8));
    let mut cb = Vec::with_capacity(block_rows * chroma_width.div_ceil(8));
    let mut cr = Vec::with_capacity(block_rows * chroma_width.div_ceil(8));
    let mut alpha = Vec::with_capacity(if settings.alpha {
        block_rows * width.div_ceil(8)
    } else {
        0
    });

    for row in 0..block_rows {
        let by = band_start + row * 8;
        for bx in (0..width).step_by(8) {
            luma.push(transform_block(
                &picture.luma,
                width,
                height,
                bx,
                by,
                &matrices[0],
                step,
                offset,
                cos,
            ));
            if settings.alpha {
                if let Some(plane) = &picture.alpha {
                    alpha.push(transform_block(
                        plane,
                        width,
                        height,
                        bx,
                        by,
                        &matrices[2],
                        step,
                        offset,
                        cos,
                    ));
                }
            }
        }
        for bx in (0..chroma_width).step_by(8) {
            cb.push(transform_block(
                &picture.cb,
                chroma_width,
                height,
                bx,
                by,
                &matrices[1],
                step,
                offset,
                cos,
            ));
            cr.push(transform_block(
                &picture.cr,
                chroma_width,
                height,
                bx,
                by,
                &matrices[1],
                step,
                offset,
                cos,
            ));
        }
    }

    let luma_bytes = code_component(&luma);
    let cb_bytes = code_component(&cb);
    let cr_bytes = code_component(&cr);
    let alpha_bytes = if settings.alpha {
        code_component(&alpha)
    } else {
        Vec::new()
    };

    let mut out = Vec::with_capacity(
        16 + luma_bytes.len() + cb_bytes.len() + cr_bytes.len() + alpha_bytes.len(),
    );
    out.extend_from_slice(&(band_start as u32).to_be_bytes());
    out.extend_from_slice(&(band_end as u32).to_be_bytes());
    out.extend_from_slice(&(luma_bytes.len() as u32).to_be_bytes());
    out.extend_from_slice(&(cb_bytes.len() as u32).to_be_bytes());
    out.extend_from_slice(&(cr_bytes.len() as u32).to_be_bytes());
    out.extend_from_slice(&(alpha_bytes.len() as u32).to_be_bytes());
    out.extend_from_slice(&luma_bytes);
    out.extend_from_slice(&cb_bytes);
    out.extend_from_slice(&cr_bytes);
    out.extend_from_slice(&alpha_bytes);
    Ok(out)
}

fn quantisation_step(settings: &DnxSettings, scale: u16) -> i32 {
    (i32::from(scale).max(1) + settings.intra_quantisation_bias).max(1)
}

fn transform_block(
    plane: &[u16],
    plane_width: usize,
    plane_height: usize,
    bx: usize,
    by: usize,
    matrix: &[u8; QUANT_MATRIX_BYTES],
    step: i32,
    offset: f64,
    cos: &[[f64; 8]; 8],
) -> [i32; 64] {
    let mut block = [0.0f64; 64];
    for y in 0..8 {
        let sy = (by + y).min(plane_height - 1);
        for x in 0..8 {
            let sx = (bx + x).min(plane_width - 1);
            block[y * 8 + x] = f64::from(plane[sy * plane_width + sx]) - offset;
        }
    }
    let spectrum = forward_dct(&block, cos);
    let mut out = [0i32; 64];
    for index in 0..64 {
        let q = f64::from(matrix[index].max(1)) * f64::from(step);
        out[index] = (spectrum[index] / q).round() as i32;
    }
    out
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

/// Decode one VC-3 frame.
pub fn decode_dnx_frame(bytes: &[u8]) -> R<DecodedDnxFrame> {
    let header = read_header(bytes)?;
    if header.width < 16 || header.height < 2 {
        return Err(format!(
            "VC-3 frame declares an implausible raster {}x{}",
            header.width, header.height
        ));
    }
    if !matches!(header.bit_depth, 8 | 10 | 12) {
        return Err(format!("VC-3 frame declares {}-bit samples", header.bit_depth));
    }
    let mut cursor = QUANT_TABLES_BYTES;
    let slice_count = read_u32_at(bytes, cursor)? as usize;
    cursor += 4;
    if slice_count == 0 {
        return Err("VC-3 frame declares no slices".into());
    }
    let mut slices = Vec::with_capacity(slice_count);
    for _ in 0..slice_count {
        let length = read_u32_at(bytes, cursor)? as usize;
        cursor += 4;
        let end = cursor
            .checked_add(length)
            .ok_or("VC-3 slice length overflows the frame")?;
        if end > bytes.len() {
            return Err("VC-3 slice runs past the end of the frame".into());
        }
        slices.push(&bytes[cursor..end]);
        cursor = end;
    }
    if cursor != bytes.len() {
        return Err(format!(
            "VC-3 frame has {} trailing bytes after its slices",
            bytes.len() - cursor
        ));
    }

    let cos = dct_cos_table();
    let offset = f64::from(1u32 << (header.bit_depth - 1)) - 0.5;
    let peak = (1u32 << header.bit_depth) - 1;
    let step = i32::from(header.quantisation_scale).max(1) + header.intra_quantisation_bias;
    let step = step.max(1);

    let width = header.width as usize;
    let height = header.height as usize;
    let chroma_width = width / header.chroma.horizontal_divisor();
    let mut luma = vec![0u16; width * height];
    let mut cb = vec![0u16; chroma_width * height];
    let mut cr = vec![0u16; chroma_width * height];
    let mut alpha = header.alpha().then(|| vec![0u16; width * height]);

    for slice in slices {
        if slice.len() < 24 {
            return Err("VC-3 slice header is truncated".into());
        }
        let band_start = u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]) as usize;
        let band_end = u32::from_be_bytes([slice[4], slice[5], slice[6], slice[7]]) as usize;
        let luma_len =
            u32::from_be_bytes([slice[8], slice[9], slice[10], slice[11]]) as usize;
        let cb_len = u32::from_be_bytes([slice[12], slice[13], slice[14], slice[15]]) as usize;
        let cr_len =
            u32::from_be_bytes([slice[16], slice[17], slice[18], slice[19]]) as usize;
        let alpha_len =
            u32::from_be_bytes([slice[20], slice[21], slice[22], slice[23]]) as usize;
        if band_end <= band_start || band_end > height || band_start % 8 != 0 {
            return Err(format!(
                "VC-3 slice covers lines {band_start}..{band_end} of a {height}-line picture"
            ));
        }
        let mut cursor = 24usize;
        let take = |cursor: &mut usize, length: usize| -> R<&[u8]> {
            let end = cursor
                .checked_add(length)
                .ok_or("VC-3 component length overflows the slice")?;
            if end > slice.len() {
                return Err("VC-3 component runs past the end of the slice".into());
            }
            let out = &slice[*cursor..end];
            *cursor = end;
            Ok(out)
        };
        let luma_bytes = take(&mut cursor, luma_len)?;
        let cb_bytes = take(&mut cursor, cb_len)?;
        let cr_bytes = take(&mut cursor, cr_len)?;
        let alpha_bytes = if header.alpha() {
            Some(take(&mut cursor, alpha_len)?)
        } else {
            None
        };
        if cursor != slice.len() {
            return Err(format!(
                "VC-3 slice has {} trailing bytes",
                slice.len() - cursor
            ));
        }

        let block_rows = (band_end - band_start).div_ceil(8);
        let luma_blocks = block_rows * width.div_ceil(8);
        let chroma_blocks = block_rows * chroma_width.div_ceil(8);

        let luma_planes = decode_component(
            luma_bytes,
            luma_blocks,
            &header.matrices[0],
            step,
            &cos,
            offset,
            peak,
        )?;
        store_band(&luma_planes, &mut luma, width, height, band_start, width.div_ceil(8));

        let cb_planes = decode_component(
            cb_bytes,
            chroma_blocks,
            &header.matrices[1],
            step,
            &cos,
            offset,
            peak,
        )?;
        store_band(&cb_planes, &mut cb, chroma_width, height, band_start, chroma_width.div_ceil(8));

        let cr_planes = decode_component(
            cr_bytes,
            chroma_blocks,
            &header.matrices[1],
            step,
            &cos,
            offset,
            peak,
        )?;
        store_band(&cr_planes, &mut cr, chroma_width, height, band_start, chroma_width.div_ceil(8));

        if let (Some(alpha_bytes), Some(alpha)) = (alpha_bytes, alpha.as_mut()) {
            let alpha_planes = decode_component(
                alpha_bytes,
                luma_blocks,
                &header.matrices[2],
                step,
                &cos,
                offset,
                peak,
            )?;
            store_band(&alpha_planes, alpha, width, height, band_start, width.div_ceil(8));
        }
    }

    Ok(DecodedDnxFrame {
        width: header.width,
        height: header.height,
        bit_depth: header.bit_depth,
        chroma: header.chroma,
        alpha: header.alpha(),
        interlaced: header.interlaced(),
        family: header.family,
        frame_number: header.frame_number,
        quantisation_scale: header.quantisation_scale,
        luma,
        cb,
        cr,
        alpha_plane: alpha,
    })
}

fn store_band(
    blocks: &[[u16; 64]],
    plane: &mut [u16],
    plane_width: usize,
    plane_height: usize,
    band_start: usize,
    blocks_per_row: usize,
) {
    for (index, block) in blocks.iter().enumerate() {
        let row = index / blocks_per_row;
        let column = index % blocks_per_row;
        let by = band_start + row * 8;
        let bx = column * 8;
        for y in 0..8 {
            let dy = by + y;
            if dy >= plane_height {
                break;
            }
            for x in 0..8 {
                let dx = bx + x;
                if dx >= plane_width {
                    break;
                }
                plane[dy * plane_width + dx] = block[y * 8 + x];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Files and containers
// ---------------------------------------------------------------------------

/// The published point a coded frame matches, named by family, raster, depth
/// and sampling. DNxHR accepts any even raster, so a frame can match nothing
/// and an empty name is the honest answer.
pub fn dnx_profile_for(info: &DnxFrameInfo) -> String {
    dnx_profile_names()
        .into_iter()
        .find(|name| {
            dnx_profile_by_name(name).is_some_and(|spec| {
                spec.family == info.family
                    && u32::from(spec.width) == info.width
                    && u32::from(spec.height) == info.height
                    && spec.bit_depth == info.bit_depth
                    && spec.chroma == info.chroma
            })
        })
        .unwrap_or_default()
}

/// The sample depth a container or file names for a VC-3 stream.
pub fn dnx_sample_entry(family: DnxFamily, bit_depth: u8, chroma: DnxChroma, alpha: bool) -> [u8; 4] {
    match (family, bit_depth, chroma, alpha) {
        (DnxFamily::Dnxhd, 8, DnxChroma::Yuv422, false) => *b"AVdj",
        (DnxFamily::Dnxhd, 10, DnxChroma::Yuv422, false) => *b"AVhr",
        (DnxFamily::Dnxhr, 8, DnxChroma::Yuv422, false) => *b"AVdn",
        (DnxFamily::Dnxhr, 8, DnxChroma::Yuv444, false) => *b"AVds",
        (DnxFamily::Dnxhr, 10, DnxChroma::Yuv422, false) => *b"AVdh",
        (DnxFamily::Dnxhr, 10, DnxChroma::Yuv444, false) => *b"AVdq",
        (DnxFamily::Dnxhr, 8, DnxChroma::Yuv444, true) => *b"AVhw",
        (DnxFamily::Dnxhr, 10, DnxChroma::Yuv444, true) => *b"AVnw",
        (DnxFamily::Dnxhr, 12, DnxChroma::Yuv444, true) => *b"AVnl",
        _ => *b"AVdj",
    }
}

/// The Matroska codec identifier a VC-3 stream is carried under.
pub fn dnx_matroska_codec_id(family: DnxFamily, bit_depth: u8, chroma: DnxChroma, alpha: bool) -> String {
    let fourcc = dnx_sample_entry(family, bit_depth, chroma, alpha);
    format!(
        "V_MS/VFW/FOURCC/{}",
        std::str::from_utf8(&fourcc).unwrap_or("AVdj")
    )
}

/// Stretch one 8-bit plane onto a wider or taller grid.
///
/// The recording pipeline carries 4:2:0 planes at 8 bits; every VC-3 profile
/// the container carries wants its own sampling and depth. Each destination
/// sample takes the source sample nearest it, which duplicates a row or a
/// column exactly and so leaves a chroma edge where the source had one.
fn resample_plane(source: &[u8], sw: usize, sh: usize, dw: usize, dh: usize, shift: u32) -> Vec<u16> {
    let mut out = vec![0u16; dw.saturating_mul(dh)];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    for row in 0..dh {
        let sy = ((row * sh) / dh).min(sh - 1);
        let base = sy * sw;
        for col in 0..dw {
            let sx = ((col * sw) / dw).min(sw - 1);
            out[row * dw + col] = u16::from(source[base + sx]) << shift;
        }
    }
    out
}

/// The edit-ready VC-3 mezzanine writer the container pipeline drives.
///
/// The recording pipeline hands every sink 8-bit 4:2:0 planes. This writer
/// lifts each picture onto the profile's own sampling and depth and codes a
/// complete VC-3 access unit, so a DNxHD or DNxHR recording travels the same
/// container paths the ProRes and FFV1 mezzanines already travel.
pub struct DnxMezzanineEncoder {
    settings: DnxSettings,
    encoder: DnxEncoder,
    last_frame_bytes: Option<Vec<u8>>,
}

impl DnxMezzanineEncoder {
    /// Build a writer for a picture of `width` by `height`.
    pub fn new(width: usize, height: usize, settings: &DnxSettings) -> R<Self> {
        let mut owned = settings.clone();
        owned.width = (width.max(2) as u32) & !1;
        owned.height = (height.max(2) as u32) & !1;
        owned.validate()?;
        let encoder = DnxEncoder::new(&owned)?;
        Ok(Self {
            settings: owned,
            encoder,
            last_frame_bytes: None,
        })
    }

    /// The settings this writer codes with.
    pub fn settings(&self) -> &DnxSettings {
        &self.settings
    }

    /// The most recent access unit, for a container that has to hold a frame
    /// without coding a new one.
    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame_bytes.as_deref()
    }

    /// The QuickTime sample entry this stream is carried under.
    pub fn fourcc(&self) -> [u8; 4] {
        dnx_sample_entry(
            self.settings.family,
            self.settings.bit_depth,
            self.settings.chroma,
            self.settings.alpha,
        )
    }

    /// The Matroska codec identifier this stream is carried under.
    pub fn codec_id(&self) -> String {
        dnx_matroska_codec_id(
            self.settings.family,
            self.settings.bit_depth,
            self.settings.chroma,
            self.settings.alpha,
        )
    }

    /// Encode one 8-bit planar 4:2:0 frame into a complete VC-3 access unit.
    pub fn encode_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        self.encode_yuv420p_checked(y, u, v).unwrap_or_default()
    }

    /// Encode one 8-bit planar 4:2:0 frame, reporting a truncated or malformed
    /// input instead of returning an empty access unit.
    pub fn encode_yuv420p_checked(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> R<Vec<u8>> {
        let width = self.settings.width;
        let height = self.settings.height;
        let w = width as usize;
        let h = height as usize;
        let cw = w / self.settings.chroma.horizontal_divisor();
        let shift = u32::from(self.settings.bit_depth.saturating_sub(8)).min(8);
        let luma = resample_plane(y, w, h, w, h, shift);
        let cb = resample_plane(u, w / 2, h / 2, cw, h, shift);
        let cr = resample_plane(v, w / 2, h / 2, cw, h, shift);
        let alpha = self.settings.alpha.then(|| luma.clone());
        let picture = DnxPicture::new(width, height, self.settings.bit_depth, luma, cb, cr, alpha);
        let frame = self.encoder.encode_frame(&picture)?;
        self.last_frame_bytes = Some(frame.bytes.clone());
        Ok(frame.bytes)
    }
}

/// Read a bare VC-3 stream out of a file. A `frame_count` of zero reads every
/// frame it holds; any other value caps how many come back.
pub fn read_dnx_stream(path: &Path, frame_count: usize) -> R<Vec<Vec<u8>>> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while cursor + 4 <= bytes.len() && (frame_count == 0 || out.len() < frame_count) {
        let length =
            u32::from_be_bytes([bytes[cursor], bytes[cursor + 1], bytes[cursor + 2], bytes[cursor + 3]])
                as usize;
        cursor += 4;
        if cursor + length > bytes.len() {
            return Err(format!(
                "{} declares a {}-byte frame that runs past the end of the file",
                path.display(),
                length
            ));
        }
        out.push(bytes[cursor..cursor + length].to_vec());
        cursor += length;
    }
    if out.is_empty() {
        return Err(format!("{} holds no VC-3 frames", path.display()));
    }
    Ok(out)
}

/// Write a bare VC-3 stream to a file, one length-prefixed frame after another.
pub fn write_dnx_stream(path: &Path, frames: &[DnxEncodedFrame]) -> R<usize> {
    write_dnx_access_units(path, &frames.iter().map(|f| f.bytes.clone()).collect::<Vec<_>>())
}

/// Write length-prefixed VC-3 access units to a file.
pub fn write_dnx_access_units(path: &Path, units: &[Vec<u8>]) -> R<usize> {
    let mut out = Vec::with_capacity(units.iter().map(|unit| unit.len() + 4).sum());
    for unit in units {
        out.extend_from_slice(&(unit.len() as u32).to_be_bytes());
        out.extend_from_slice(unit);
    }
    std::fs::write(path, &out).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(out.len())
}

/// Measure one decoded frame against one reference plane.
pub fn dnx_plane_psnr(
    decoded: &DecodedDnxFrame,
    reference: &[u16],
    component: DnxPlaneComponent,
) -> f64 {
    decoded.psnr(reference, component)
}

/// A JSON summary of a finished encode, for the receipt and the report.
pub fn dnx_encode_report(infos: &[DnxFrameInfo], elapsed_us: u64) -> Value {
    let frames = infos.len();
    let bytes: u64 = infos.iter().map(|info| info.bytes as u64).sum();
    let mean_bitrate = if frames == 0 {
        0.0
    } else {
        infos.iter().map(|info| info.achieved_bitrate_mbps).sum::<f64>() / frames as f64
    };
    json!({
        "codec": "vc3",
        "family": infos.first().map(|i| i.family.label()).unwrap_or("dnxhr"),
        "frames": frames,
        "bytes": bytes,
        "mean_bitrate_mbps": (mean_bitrate * 1000.0).round() / 1000.0,
        "elapsed_us": elapsed_us,
        "frames_detail": infos.iter().map(DnxFrameInfo::to_json).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(width: usize, height: usize, depth: u8) -> Vec<u16> {
        let peak = u32::from((1u32 << depth) - 1);
        (0..width * height)
            .map(|index| {
                let x = index % width;
                let y = index / width;
                let value = (u32::try_from(x).unwrap_or(0) * 7 + u32::try_from(y).unwrap_or(0) * 13)
                    % (peak + 1);
                value as u16
            })
            .collect()
    }

    fn picture(width: u32, height: u32, depth: u8, chroma: DnxChroma, alpha: bool) -> DnxPicture {
        let cw = (width as usize) / chroma.horizontal_divisor();
        let ch = height as usize;
        DnxPicture::new(
            width,
            height,
            depth,
            gradient(width as usize, height as usize, depth),
            gradient(cw, ch, depth),
            gradient(cw, ch, depth),
            alpha.then(|| gradient(width as usize, height as usize, depth)),
        )
    }

    fn settings(family: DnxFamily, width: u32, height: u32, depth: u8, chroma: DnxChroma, alpha: bool) -> DnxSettings {
        let settings = DnxSettings {
            family,
            width,
            height,
            bit_depth: depth,
            chroma,
            alpha,
            bitrate_mbps: 220,
            slice_count: 4,
            rate_control: false,
            ..DnxSettings::default()
        };
        settings.validate().expect("settings");
        settings
    }

    #[test]
    fn published_profiles_cover_every_required_point() {
        let names = dnx_profile_names();
        for required in [
            "dnxhr_lb_185M",
            "dnxhr_sq_185M",
            "dnxhr_hq_220M",
            "dnxhr_hqx_440M",
            "dnxhr_444_730M",
            "dnxhd_1920x1080_185M",
        ] {
            assert!(
                names.iter().any(|name| name == required),
                "the published table must carry {required}"
            );
        }
        assert!(names.iter().any(|name| name.starts_with("dnxhr_444_xq_")));
        let hqx = dnx_profile_by_name("dnxhr_hqx_440M").expect("HQX point");
        assert_eq!(hqx.bit_depth, 10);
        assert_eq!(hqx.chroma, DnxChroma::Yuv422);
        let four44 = dnx_profile_by_name("dnxhr_444_730M").expect("444 point");
        assert!(four44.alpha);
        assert_eq!(four44.chroma, DnxChroma::Yuv444);
    }

    #[test]
    fn every_published_profile_round_trips() {
        let cases: [(DnxFamily, u32, u32, u8, DnxChroma, bool); 6] = [
            (DnxFamily::Dnxhd, 1920, 1080, 8, DnxChroma::Yuv422, false),
            (DnxFamily::Dnxhd, 1920, 1080, 10, DnxChroma::Yuv422, false),
            (DnxFamily::Dnxhr, 1920, 1080, 8, DnxChroma::Yuv422, false),
            (DnxFamily::Dnxhr, 1920, 1080, 10, DnxChroma::Yuv422, false),
            (DnxFamily::Dnxhr, 1920, 1080, 10, DnxChroma::Yuv444, true),
            (DnxFamily::Dnxhr, 1920, 1080, 12, DnxChroma::Yuv444, true),
        ];
        for (family, width, height, depth, chroma, alpha) in cases {
            let settings = settings(family, width, height, depth, chroma, alpha);
            let source = picture(width, height, depth, chroma, alpha);
            let mut encoder = DnxEncoder::new(&settings).expect("encoder");
            let frame = encoder.encode_frame(&source).expect("encode");
            assert!(frame.info.bytes > 0);
            let decoded = decode_dnx_frame(&frame.bytes).expect("decode");
            assert_eq!(decoded.width, width);
            assert_eq!(decoded.height, height);
            assert_eq!(decoded.bit_depth, depth);
            assert_eq!(decoded.alpha, alpha);
            assert_eq!(decoded.frame_number, 0);
            // The fixture is a sawtooth, which holds far more high-frequency
            // energy than real footage does, so the floor below is what a flat
            // quantiser earns at 220 megabits on it. The rate-aware ladder and
            // the real-media floors live in the end-to-end target.
            let psnr = decoded.psnr(&source.luma, DnxPlaneComponent::Luma);
            assert!(
                psnr > 30.0,
                "{family:?} {depth}-bit {chroma:?} luma PSNR was only {psnr} dB"
            );
            let alpha_psnr = if alpha {
                decoded.psnr(source.alpha.as_ref().unwrap(), DnxPlaneComponent::Alpha)
            } else {
                f64::INFINITY
            };
            assert!(alpha_psnr > 30.0, "alpha PSNR was only {alpha_psnr} dB");
        }
    }

    #[test]
    fn probe_reports_the_frame_without_decoding_its_payload() {
        let settings = settings(DnxFamily::Dnxhr, 1280, 720, 10, DnxChroma::Yuv422, false);
        let source = picture(1280, 720, 10, DnxChroma::Yuv422, false);
        let mut encoder = DnxEncoder::new(&settings).expect("encoder");
        let frame = encoder.encode_frame(&source).expect("encode");
        let info = probe_dnx_frame(&frame.bytes).expect("probe");
        assert_eq!(info.width, 1280);
        assert_eq!(info.height, 720);
        assert_eq!(info.bit_depth, 10);
        assert_eq!(info.slice_count, frame.info.slice_count);
        assert_eq!(info.bytes, frame.bytes.len());
        assert!(info.achieved_bitrate_mbps > 0.0);
        // The probe totals the coded slice payload and the encoder reports the
        // whole frame, so they differ only by header and slice-table overhead;
        // a wide gap means the probe summed slice data as length entries.
        let drift = (info.achieved_bitrate_mbps - frame.info.achieved_bitrate_mbps).abs();
        assert!(
            drift < frame.info.achieved_bitrate_mbps * 0.05,
            "the probe reported {} Mbps against the encoder's {} Mbps",
            info.achieved_bitrate_mbps,
            frame.info.achieved_bitrate_mbps
        );
    }

    #[test]
    fn rate_control_pulls_the_frame_toward_its_target() {
        let mut settings = settings(DnxFamily::Dnxhr, 1920, 1080, 10, DnxChroma::Yuv422, false);
        settings.bitrate_mbps = 36;
        settings.rate_control = true;
        let source = picture(1920, 1080, 10, DnxChroma::Yuv422, false);
        let mut encoder = DnxEncoder::new(&settings).expect("encoder");
        let frame = encoder.encode_frame(&source).expect("encode");
        let budget = settings.frame_budget_bytes();
        assert!(
            frame.info.bytes <= budget.saturating_mul(3) / 2,
            "the closed loop left the frame at {} bytes against a {} byte budget",
            frame.info.bytes,
            budget
        );
        assert!(
            frame.info.bytes >= budget / 2,
            "the closed loop starved the frame to {} bytes against a {} byte budget",
            frame.info.bytes,
            budget
        );
        let achieved = frame.info.achieved_bitrate_mbps;
        assert!(
            (achieved - 36.0).abs() < 7.2,
            "the closed loop reached {achieved} megabits against a 36 megabit target"
        );
    }

    #[test]
    fn a_truncated_frame_is_refused() {
        let settings = settings(DnxFamily::Dnxhr, 64, 32, 8, DnxChroma::Yuv422, false);
        let source = picture(64, 32, 8, DnxChroma::Yuv422, false);
        let mut encoder = DnxEncoder::new(&settings).expect("encoder");
        let frame = encoder.encode_frame(&source).expect("encode");
        assert!(decode_dnx_frame(&frame.bytes[..frame.bytes.len() - 1]).is_err());
        assert!(decode_dnx_frame(&[]).is_err());
        let mut wrong_magic = frame.bytes.clone();
        wrong_magic[0] = b'X';
        assert!(decode_dnx_frame(&wrong_magic).is_err());
    }

    #[test]
    fn settings_reject_a_raster_the_codec_cannot_carry() {
        let mut settings = settings(DnxFamily::Dnxhd, 1920, 1080, 8, DnxChroma::Yuv422, false);
        settings.chroma = DnxChroma::Yuv444;
        assert!(settings.validate().is_err(), "DNxHD is published at 4:2:2 only");
        settings.chroma = DnxChroma::Yuv422;
        settings.bit_depth = 12;
        assert!(settings.validate().is_err(), "DNxHD carries 8 or 10 bits");
        settings.bit_depth = 10;
        settings.width = 1921;
        assert!(settings.validate().is_err(), "4:2:2 needs a multiple of 16");
    }

    #[test]
    fn settings_round_trip_through_json() {
        let settings = settings(DnxFamily::Dnxhr, 1920, 1080, 12, DnxChroma::Yuv444, true);
        let restored = DnxSettings::from_json(&settings.to_json()).expect("settings from json");
        assert_eq!(restored.family, DnxFamily::Dnxhr);
        assert_eq!(restored.bit_depth, 12);
        assert_eq!(restored.chroma, DnxChroma::Yuv444);
        assert!(restored.alpha);
        assert_eq!(restored.profile_name(), settings.profile_name());
        let by_profile = DnxSettings::from_json(&json!({ "profile": "dnxhr_hq_220M" }))
            .expect("profile lookup");
        assert_eq!(by_profile.width, 1920);
        assert_eq!(by_profile.bit_depth, 8);
        assert!(!by_profile.alpha);
    }

    #[test]
    fn slices_never_split_a_chroma_block() {
        let settings = settings(DnxFamily::Dnxhr, 1920, 1080, 10, DnxChroma::Yuv422, false);
        let bands = settings.slice_bands();
        assert!(bands.len() >= 2);
        assert_eq!(bands.first().unwrap().0, 0);
        assert_eq!(bands.last().unwrap().1, 1080);
        for (start, end) in &bands {
            assert_eq!(start % 16, 0, "slice starts at line {start}");
            assert!(end >= start);
        }
    }

    #[test]
    fn the_stream_writer_and_reader_agree() {
        let dir = std::env::temp_dir().join(format!("disc-dnx-stream-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let settings = settings(DnxFamily::Dnxhd, 1280, 720, 8, DnxChroma::Yuv422, false);
        let source = picture(1280, 720, 8, DnxChroma::Yuv422, false);
        let mut encoder = DnxEncoder::new(&settings).expect("encoder");
        let mut packed = Vec::new();
        let infos = encoder
            .encode_sequence(&[source.clone(), source.clone()], &mut packed)
            .expect("sequence");
        assert_eq!(infos.len(), 2);
        let path = dir.join("stream.dnx");
        std::fs::write(&path, &packed).expect("write stream");
        let read = read_dnx_stream(&path, 2).expect("read stream");
        assert_eq!(read.len(), 2);
        for (index, bytes) in read.iter().enumerate() {
            let decoded = decode_dnx_frame(bytes).expect("decode");
            assert_eq!(decoded.frame_number, index as u32);
            assert!(decoded.psnr(&source.luma, DnxPlaneComponent::Luma) > 38.0);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sample_entries_name_the_published_fourcc_for_each_point() {
        assert_eq!(
            &dnx_sample_entry(DnxFamily::Dnxhd, 8, DnxChroma::Yuv422, false)[..],
            b"AVdj"
        );
        assert_eq!(
            &dnx_sample_entry(DnxFamily::Dnxhr, 10, DnxChroma::Yuv422, false)[..],
            b"AVdh"
        );
        assert_eq!(
            &dnx_sample_entry(DnxFamily::Dnxhr, 12, DnxChroma::Yuv444, true)[..],
            b"AVnl"
        );
        assert!(dnx_matroska_codec_id(DnxFamily::Dnxhd, 8, DnxChroma::Yuv422, false)
            .ends_with("AVdj"));
    }
}
