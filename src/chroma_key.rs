//! The chroma, luma and spill keying engine.
//!
//! A key colour, or a set of them, becomes an alpha matte: the distance of
//! every pixel to the key is measured in the colour space the operator
//! selects, ramped by the similarity and smoothness the operator sets, then
//! clipped, choked, feathered, and used to pull the spill colour out of the
//! edge pixels that survive. The live studio compositor and the offline
//! picture and video filter chain both run this one implementation.

use serde_json::{json, Value};
use std::time::Instant;

pub type R<T> = Result<T, String>;

/// The operation key this engine answers to in the operation registry.
pub const OPERATION: &str = "chroma_key";

/// Every key space name the operation surface accepts.
pub const KEY_SPACES: [&str; 5] = ["rgb", "ycbcr", "hsv", "luma", "chebyshev"];

/// Every spill mode name the operation surface accepts.
pub const SPILL_MODES: [&str; 4] = ["none", "auto", "green", "blue"];

/// Every matte preview name the operation surface accepts.
pub const MATTE_PREVIEWS: [&str; 2] = ["keyed", "matte"];

/// The highest worker count a request may ask for outside an uncapped run.
pub const MAX_WORKERS: usize = 1024;

/// Every field one request may carry, the two paths the picture operation
/// reads and writes among them. The request surface is closed: a field
/// outside this set is refused before the engine reads anything.
pub const REQUEST_FIELDS: [&str; 20] = [
    "source",
    "output",
    "enabled",
    "space",
    "key_color",
    "key_colors",
    "similarity",
    "smoothness",
    "invert",
    "clip_black",
    "clip_white",
    "shadow",
    "highlight",
    "choke",
    "feather",
    "spill",
    "spill_strength",
    "spill_mode",
    "preview",
    "workers",
];

/// Refuse a request that carries a field the engine does not read.
pub fn validate_request_object(fields: &serde_json::Map<String, Value>) -> R<()> {
    for key in fields.keys() {
        if !REQUEST_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown chroma key field {key:?}"));
        }
    }
    Ok(())
}

/// The colour space a key distance is measured in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeySpace {
    /// Straight red, green and blue channels.
    Rgb,
    /// The Cb and Cr chroma planes of a standard definition YCbCr conversion.
    Ycbcr,
    /// Hue and saturation of a hue, saturation, value conversion.
    Hsv,
    /// Brightness alone, for a luma key.
    Luma,
    /// The largest single channel difference, the Chebyshev distance.
    Chebyshev,
}

impl KeySpace {
    /// The name the operation surface uses for this space.
    pub fn key(&self) -> &'static str {
        match self {
            KeySpace::Rgb => "rgb",
            KeySpace::Ycbcr => "ycbcr",
            KeySpace::Hsv => "hsv",
            KeySpace::Luma => "luma",
            KeySpace::Chebyshev => "chebyshev",
        }
    }

    /// Read a space from the name the operation surface uses.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "rgb" => Ok(KeySpace::Rgb),
            "ycbcr" => Ok(KeySpace::Ycbcr),
            "hsv" => Ok(KeySpace::Hsv),
            "luma" => Ok(KeySpace::Luma),
            "chebyshev" => Ok(KeySpace::Chebyshev),
            other => Err(format!("Unknown key space {other}")),
        }
    }
}

/// The colour spill the engine suppresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpillMode {
    /// Leave the spill alone.
    None,
    /// Suppress the dominant channel of the key a pixel matched.
    Auto,
    /// Suppress the green channel.
    Green,
    /// Suppress the blue channel.
    Blue,
}

impl SpillMode {
    /// The name the operation surface uses for this mode.
    pub fn key(&self) -> &'static str {
        match self {
            SpillMode::None => "none",
            SpillMode::Auto => "auto",
            SpillMode::Green => "green",
            SpillMode::Blue => "blue",
        }
    }

    /// Read a mode from the name the operation surface uses.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(SpillMode::None),
            "auto" => Ok(SpillMode::Auto),
            "green" => Ok(SpillMode::Green),
            "blue" => Ok(SpillMode::Blue),
            other => Err(format!("Unknown spill mode {other}")),
        }
    }
}

impl Default for SpillMode {
    fn default() -> Self {
        SpillMode::Auto
    }
}

/// How a keyed picture is presented.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MattePreview {
    /// The keyed picture, with the matte written to the alpha channel.
    Keyed,
    /// The matte itself, written as grey with the alpha channel left opaque.
    Matte,
}

impl MattePreview {
    /// The name the operation surface uses for this preview.
    pub fn key(&self) -> &'static str {
        match self {
            MattePreview::Keyed => "keyed",
            MattePreview::Matte => "matte",
        }
    }

    /// Read a preview from the name the operation surface uses.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "keyed" => Ok(MattePreview::Keyed),
            "matte" => Ok(MattePreview::Matte),
            other => Err(format!("Unknown matte preview {other}")),
        }
    }
}

impl Default for MattePreview {
    fn default() -> Self {
        MattePreview::Keyed
    }
}

/// One key colour in eight bit channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyColor {
    /// The red channel.
    pub r: u8,
    /// The green channel.
    pub g: u8,
    /// The blue channel.
    pub b: u8,
}

impl KeyColor {
    /// Read a key colour from `#RRGGBB` or `RRGGBB`.
    pub fn parse(text: &str) -> R<Self> {
        let value = text.trim().trim_start_matches('#');
        if value.len() != 6 || !value.is_ascii() {
            return Err(format!("Invalid key colour {text}"));
        }
        let channel = |at: usize| {
            u8::from_str_radix(&value[at..at + 2], 16)
                .map_err(|_| format!("Invalid key colour {text}"))
        };
        Ok(KeyColor {
            r: channel(0)?,
            g: channel(2)?,
            b: channel(4)?,
        })
    }

    /// The colour as the `#RRGGBB` text the operation surface uses.
    pub fn to_hex(&self) -> String {
        format!("#{:02x}{:02x}{:02x}", self.r, self.g, self.b)
    }

    /// The colour as three channels at full scale.
    pub fn channels(&self) -> [f64; 3] {
        [
            f64::from(self.r) / 255.0,
            f64::from(self.g) / 255.0,
            f64::from(self.b) / 255.0,
        ]
    }

    /// The channel this colour spills when it is a backdrop.
    pub fn dominant(&self) -> usize {
        if self.g >= self.r && self.g >= self.b {
            1
        } else if self.b >= self.r && self.b >= self.g {
            2
        } else {
            0
        }
    }
}

/// The spill suppression a run applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spill {
    /// Which colour is suppressed.
    pub mode: SpillMode,
    /// How much of the excess over the two surviving channels is removed.
    pub strength: f32,
}

impl Default for Spill {
    fn default() -> Self {
        Self {
            mode: SpillMode::Auto,
            strength: 0.0,
        }
    }
}

/// Every control the keying engine holds. Each one is a number or a name the
/// caller supplies; the product fixes none of them beyond the defaults below.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Whether the engine keys at all. A run with the engine off copies the
    /// picture through untouched and measures nothing.
    pub enabled: bool,
    /// The colour space the key distance is measured in.
    pub space: KeySpace,
    /// The colours a pixel is measured against. An empty set keys nothing.
    pub keys: Vec<KeyColor>,
    /// The distance at which a pixel starts to be kept.
    pub similarity: f32,
    /// The distance band over which a pixel ramps from keyed out to kept.
    pub smoothness: f32,
    /// Whether the matte is inverted before anything else reads it.
    pub invert: bool,
    /// The matte level below which a pixel is forced fully keyed out.
    pub clip_black: f32,
    /// The matte level above which a pixel is forced fully kept.
    pub clip_white: f32,
    /// How much a dark pixel's matte is raised.
    pub shadow: f32,
    /// How much a bright pixel's matte is raised.
    pub highlight: f32,
    /// How many pixels the matte edge is eroded or dilated, signed.
    pub choke: f32,
    /// How many pixels the matte edge is blurred over.
    pub feather: f32,
    /// The spill suppression a run applies.
    pub spill: Spill,
    /// How a keyed picture is presented.
    pub preview: MattePreview,
    /// How many bands the picture is keyed in. Zero lets the engine choose.
    pub workers: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            enabled: true,
            space: KeySpace::Rgb,
            keys: vec![KeyColor {
                r: 0x00,
                g: 0xff,
                b: 0x00,
            }],
            similarity: 0.2,
            smoothness: 0.1,
            invert: false,
            clip_black: 0.0,
            clip_white: 1.0,
            shadow: 0.0,
            highlight: 0.0,
            choke: 0.0,
            feather: 0.0,
            spill: Spill::default(),
            preview: MattePreview::Keyed,
            workers: 0,
        }
    }
}

impl Settings {
    /// Read the whole control set from one operation request. A field the
    /// request omits keeps the product default for it.
    pub fn from_json(request: &Value) -> R<Self> {
        let mut settings = Settings::default();
        if let Some(value) = request.get("enabled") {
            settings.enabled = value
                .as_bool()
                .ok_or("The keying engine switch must be a switch")?;
        }
        if let Some(value) = request.get("space").and_then(Value::as_str) {
            settings.space = KeySpace::parse(value)?;
        }
        if let Some(value) = request.get("key_color").filter(|v| !v.is_null()) {
            let text = value.as_str().ok_or("The key colour must be text")?;
            settings.keys = vec![KeyColor::parse(text)?];
        }
        if let Some(value) = request.get("key_colors").filter(|v| !v.is_null()) {
            let list = value.as_array().ok_or("The key colours must be a list")?;
            let mut keys = Vec::with_capacity(list.len());
            for entry in list {
                let text = entry.as_str().ok_or("A key colour must be text")?;
                keys.push(KeyColor::parse(text)?);
            }
            if !keys.is_empty() {
                settings.keys = keys;
            }
        }
        settings.similarity = share(request, "similarity", settings.similarity)?;
        settings.smoothness = share(request, "smoothness", settings.smoothness)?;
        settings.clip_black = share(request, "clip_black", settings.clip_black)?;
        settings.clip_white = share(request, "clip_white", settings.clip_white)?;
        settings.shadow = share(request, "shadow", settings.shadow)?;
        settings.highlight = share(request, "highlight", settings.highlight)?;
        settings.spill.strength = share(request, "spill", settings.spill.strength)?;
        settings.spill.strength = share(request, "spill_strength", settings.spill.strength)?;
        if let Some(value) = request.get("spill_mode").and_then(Value::as_str) {
            settings.spill.mode = SpillMode::parse(value)?;
        }
        if let Some(value) = request.get("invert") {
            settings.invert = value
                .as_bool()
                .ok_or("The matte inversion must be a switch")?;
        }
        settings.choke = pixels(request, "choke", settings.choke)?;
        settings.feather = pixels(request, "feather", settings.feather)?;
        if let Some(value) = request.get("preview").and_then(Value::as_str) {
            settings.preview = MattePreview::parse(value)?;
        }
        if let Some(value) = request.get("workers") {
            settings.workers = usize::try_from(
                value
                    .as_u64()
                    .ok_or("The worker count must be a whole number")?,
            )
            .map_err(|_| "The worker count is too large".to_owned())?;
        }
        settings.validate()?;
        Ok(settings)
    }

    /// The same controls as the object the operation surface writes back.
    pub fn to_json(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "space": self.space.key(),
            "key_color": self.keys.first().map(KeyColor::to_hex),
            "key_colors": self.keys.iter().map(KeyColor::to_hex).collect::<Vec<_>>(),
            "similarity": self.similarity,
            "smoothness": self.smoothness,
            "invert": self.invert,
            "clip_black": self.clip_black,
            "clip_white": self.clip_white,
            "shadow": self.shadow,
            "highlight": self.highlight,
            "choke": self.choke,
            "feather": self.feather,
            "spill_mode": self.spill.mode.key(),
            "spill": self.spill.strength,
            "preview": self.preview.key(),
            "workers": self.workers,
        })
    }

    /// Refuse a control set the engine cannot run. Every refusal names the
    /// field and the value it carries so a caller can correct the request.
    pub fn validate(&self) -> R<()> {
        if !self.enabled {
            return Ok(());
        }
        if self.keys.is_empty() {
            return Err("The key needs at least one key colour".into());
        }
        for (name, value) in [
            ("similarity", self.similarity),
            ("smoothness", self.smoothness),
            ("clip_black", self.clip_black),
            ("clip_white", self.clip_white),
            ("shadow", self.shadow),
            ("highlight", self.highlight),
            ("spill", self.spill.strength),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!(
                    "{name} carries {value}, which is outside the 0 to 1 shares"
                ));
            }
        }
        if self.clip_black > self.clip_white {
            return Err(format!(
                "clip_black carries {} above the clip_white of {}",
                self.clip_black, self.clip_white
            ));
        }
        for (name, value) in [("choke", self.choke), ("feather", self.feather)] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!(
                    "{name} carries {value}, which is not a pixel count of zero or more"
                ));
            }
        }
        if self.workers > MAX_WORKERS && !crate::memory_budget::shared_config().mode.is_yolo() {
            return Err(format!(
                "workers carries {}, which exceeds the maximum of {MAX_WORKERS} workers",
                self.workers
            ));
        }
        Ok(())
    }
}

/// What the engine measured while it keyed one picture.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyReport {
    /// How many pixels the picture holds.
    pub pixels: usize,
    /// How many pixels ended fully keyed out.
    pub keyed: usize,
    /// How many pixels ended fully kept.
    pub kept: usize,
    /// How many pixels ended part way between the two.
    pub partial: usize,
    /// How many pixels had spill taken out of them.
    pub spill_corrected: usize,
    /// The mean of the matte over the whole picture.
    pub matte_mean: f64,
    /// The lowest matte level in the picture.
    pub matte_minimum: f64,
    /// The highest matte level in the picture.
    pub matte_maximum: f64,
    /// The first key colour the run measured against.
    pub key: KeyColor,
    /// The colour space the run measured in.
    pub space: KeySpace,
    /// How the run presented the picture.
    pub preview: MattePreview,
    /// How many bands the run keyed the picture in.
    pub workers: usize,
    /// How long the run took.
    pub elapsed_ms: u128,
}

impl KeyReport {
    /// The measurement as the object the operation surface writes back.
    pub fn to_json(&self) -> Value {
        json!({
            "pixels": self.pixels,
            "keyed": self.keyed,
            "kept": self.kept,
            "partial": self.partial,
            "spill_corrected": self.spill_corrected,
            "matte_mean": self.matte_mean,
            "matte_minimum": self.matte_minimum,
            "matte_maximum": self.matte_maximum,
            "key": self.key.to_hex(),
            "space": self.space.key(),
            "preview": self.preview.key(),
            "workers": self.workers,
            "elapsed_ms": self.elapsed_ms,
        })
    }
}

/// Fold one run's measurement into another, so a picture keyed one frame at a
/// time reports a single measurement for the whole clip. The counts add, the
/// matte bounds widen, and the mean is weighted by the pixels behind it.
pub fn merge_reports(into: &mut KeyReport, other: &KeyReport) {
    let total = into.pixels + other.pixels;
    into.matte_mean = if total > 0 {
        (into.matte_mean * into.pixels as f64 + other.matte_mean * other.pixels as f64)
            / total as f64
    } else {
        0.0
    };
    into.pixels = total;
    into.keyed += other.keyed;
    into.kept += other.kept;
    into.partial += other.partial;
    into.spill_corrected += other.spill_corrected;
    into.matte_minimum = into.matte_minimum.min(other.matte_minimum);
    into.matte_maximum = into.matte_maximum.max(other.matte_maximum);
    into.elapsed_ms += other.elapsed_ms;
}

/// One pixel as the engine works it. Every channel is a share of full scale
/// in the closed 0 to 1 range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pixel {
    /// The red channel.
    pub r: f64,
    /// The green channel.
    pub g: f64,
    /// The blue channel.
    pub b: f64,
    /// The alpha channel.
    pub a: f64,
}

impl Pixel {
    /// A pixel that is fully opaque.
    pub fn opaque(r: f64, g: f64, b: f64) -> Self {
        Self { r, g, b, a: 1.0 }
    }

    /// The Rec. 709 brightness of the pixel.
    pub fn luma(&self) -> f64 {
        0.2126 * self.r + 0.7152 * self.g + 0.0722 * self.b
    }
}

/// The brightness and the Cb and Cr chroma planes of one colour. The chroma
/// divisors are the ones that carry a Rec. 709 luma back to full scale, so
/// the planes span the whole 0 to 1 range.
fn to_ycbcr(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let cb = (b - y) / 1.8556 + 0.5;
    let cr = (r - y) / 1.5748 + 0.5;
    (y, cb, cr)
}

/// The hue, saturation and value of one colour, each a share of full scale.
fn to_hsv(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let high = r.max(g).max(b);
    let low = r.min(g).min(b);
    let delta = high - low;
    let hue = if delta <= f64::EPSILON {
        0.0
    } else if high == r {
        ((g - b) / delta).rem_euclid(6.0) / 6.0
    } else if high == g {
        ((b - r) / delta + 2.0) / 6.0
    } else {
        ((r - g) / delta + 4.0) / 6.0
    };
    let saturation = if high <= f64::EPSILON {
        0.0
    } else {
        delta / high
    };
    (hue, saturation, high)
}

/// How far one pixel sits from one key colour, as a share of full scale.
fn distance(space: KeySpace, pixel: &Pixel, key: &KeyColor) -> f64 {
    let channels = key.channels();
    match space {
        KeySpace::Rgb => {
            let dr = pixel.r - channels[0];
            let dg = pixel.g - channels[1];
            let db = pixel.b - channels[2];
            ((dr * dr + dg * dg + db * db) / 3.0).sqrt()
        }
        KeySpace::Ycbcr => {
            let (_, cb, cr) = to_ycbcr(pixel.r, pixel.g, pixel.b);
            let (_, key_cb, key_cr) = to_ycbcr(channels[0], channels[1], channels[2]);
            let dcb = cb - key_cb;
            let dcr = cr - key_cr;
            let raw = (dcb * dcb + dcr * dcr).sqrt();
            // The Cb and Cr distance is measured relative to how far the key
            // colour itself sits from neutral, so a strongly saturated
            // backdrop is keyed by a proportionally tighter tolerance than a
            // near-neutral one.
            let span = (key_cb - 0.5).powi(2) + (key_cr - 0.5).powi(2);
            let span = span.sqrt();
            let span = if span > 1.0e-9 { span } else { 1.0 };
            raw / span
        }
        KeySpace::Hsv => {
            let (hue, saturation, _) = to_hsv(pixel.r, pixel.g, pixel.b);
            let (key_hue, key_saturation, _) = to_hsv(channels[0], channels[1], channels[2]);
            let mut delta = hue - key_hue;
            if delta > 0.5 {
                delta -= 1.0;
            } else if delta < -0.5 {
                delta += 1.0;
            }
            let ds = saturation - key_saturation;
            ((delta * delta + ds * ds) / 2.0).sqrt()
        }
        KeySpace::Luma => {
            let key_luma =
                0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2];
            (pixel.luma() - key_luma).abs()
        }
        KeySpace::Chebyshev => {
            let dr = (pixel.r - channels[0]).abs();
            let dg = (pixel.g - channels[1]).abs();
            let db = (pixel.b - channels[2]).abs();
            dr.max(dg).max(db)
        }
    }
}

/// Turn one distance into one matte level.
fn ramp(value: f64, similarity: f64, smoothness: f64, invert: bool) -> f64 {
    let span = smoothness.max(f64::EPSILON);
    let share = ((value - similarity) / span).clamp(0.0, 1.0);
    let matte = share * share * (3.0 - 2.0 * share);
    if invert {
        1.0 - matte
    } else {
        matte
    }
}

/// Remap one matte level between the black and white clip points.
fn clip(matte: f64, black: f64, white: f64) -> f64 {
    let span = (white - black).max(f64::EPSILON);
    ((matte - black) / span).clamp(0.0, 1.0)
}

/// Raise one matte level on the brightness axis a shadow or a highlight asks
/// for. A dark pixel gains `shadow`, a bright one gains `highlight`, and a
/// mid grey gains nothing.
fn shade(matte: f64, luma: f64, shadow: f64, highlight: f64) -> f64 {
    let gain = 1.0 + shadow * (0.5 - luma) * 2.0 + highlight * (luma - 0.5) * 2.0;
    (matte * gain).clamp(0.0, 1.0)
}

/// Take the spill out of one pixel. The weight is how much of the pixel the
/// matte left behind, so a fully kept pixel keeps its colour untouched.
fn suppress_spill(pixel: &mut Pixel, channel: usize, strength: f64, weight: f64) -> bool {
    if strength <= 0.0 || weight <= 0.0 {
        return false;
    }
    let channels = [pixel.r, pixel.g, pixel.b];
    let others = match channel {
        0 => [channels[1], channels[2]],
        1 => [channels[0], channels[2]],
        _ => [channels[0], channels[1]],
    };
    let floor = others[0].max(others[1]);
    let dominant = channels[channel];
    let excess = dominant - floor;
    if excess <= 0.0 {
        return false;
    }
    let value = (dominant - strength * weight * excess).max(0.0);
    match channel {
        0 => pixel.r = value,
        1 => pixel.g = value,
        _ => pixel.b = value,
    }
    true
}

/// The smallest or largest value over every window of `radius + 1` values
/// that ends at each index.
fn forward_extremes(values: &[f64], radius: usize, minimum: bool) -> Vec<f64> {
    let count = values.len();
    let mut out = vec![0.0; count];
    if count == 0 {
        return out;
    }
    let mut window: Vec<usize> = Vec::with_capacity(count);
    let mut head = 0usize;
    for (index, value) in values.iter().enumerate() {
        while head < window.len() {
            let back = values[window[window.len() - 1]];
            let dominated = if minimum { back >= *value } else { back <= *value };
            if !dominated {
                break;
            }
            window.pop();
        }
        window.push(index);
        while window[head] + radius < index {
            head += 1;
        }
        out[index] = values[window[head]];
    }
    out
}

/// The smallest or largest value over every window of `2 * radius + 1`
/// values centred on an index, clamping at the ends of the run.
fn centred_extremes(values: &[f64], radius: usize, minimum: bool) -> Vec<f64> {
    let count = values.len();
    let forward = forward_extremes(values, radius, minimum);
    let mut reversed: Vec<f64> = values.to_vec();
    reversed.reverse();
    let backward = forward_extremes(&reversed, radius, minimum);
    let mut out = vec![0.0; count];
    for index in 0..count {
        let left = forward[index];
        let right = backward[count - 1 - index];
        out[index] = if minimum {
            left.min(right)
        } else {
            left.max(right)
        };
    }
    out
}

/// The mean of every window of `2 * radius + 1` values centred on an index,
/// clamping at the ends of the run.
fn centred_average(values: &[f64], radius: usize) -> Vec<f64> {
    let count = values.len();
    let mut prefix = vec![0.0; count + 1];
    for index in 0..count {
        prefix[index + 1] = prefix[index] + values[index];
    }
    let mut out = vec![0.0; count];
    for index in 0..count {
        let low = index.saturating_sub(radius);
        let high = (index + radius).min(count - 1) + 1;
        out[index] = (prefix[high] - prefix[low]) / (high - low) as f64;
    }
    out
}

/// Run one window over every row of a matte and then over every column.
fn separable<F>(
    matte: &[f64],
    width: usize,
    height: usize,
    window: F,
    radius: usize,
) -> Vec<f64>
where
    F: Fn(&[f64], usize) -> Vec<f64>,
{
    let count = matte.len();
    let mut horizontal = vec![0.0; count];
    for row in 0..height {
        let start = row * width;
        let filtered = window(&matte[start..start + width], radius);
        horizontal[start..start + width].copy_from_slice(&filtered);
    }
    let mut out = vec![0.0; count];
    let mut column = vec![0.0; height];
    for col in 0..width {
        for row in 0..height {
            column[row] = horizontal[row * width + col];
        }
        let filtered = window(&column, radius);
        for row in 0..height {
            out[row * width + col] = filtered[row];
        }
    }
    out
}

/// Blend two matte runs by `share`, which is the fraction of the second.
fn blend(first: &[f64], second: &[f64], share: f64) -> Vec<f64> {
    first
        .iter()
        .zip(second)
        .map(|(a, b)| a + (b - a) * share)
        .collect()
}

/// The partial measurement one band returns, summed by the caller so the
/// result does not depend on how the bands were scheduled.
#[derive(Default)]
struct Measurement {
    keyed: usize,
    kept: usize,
    partial: usize,
    spill: usize,
    total: f64,
    lowest: f64,
    highest: f64,
}

impl Measurement {
    fn merge(&mut self, other: &Measurement) {
        self.keyed += other.keyed;
        self.kept += other.kept;
        self.partial += other.partial;
        self.spill += other.spill;
        self.total += other.total;
        self.lowest = self.lowest.min(other.lowest);
        self.highest = self.highest.max(other.highest);
    }
}

/// Count one matte level.
fn measure(measurement: &mut Measurement, level: f64) {
    measurement.total += level;
    measurement.lowest = measurement.lowest.min(level);
    measurement.highest = measurement.highest.max(level);
    if level <= 0.0 {
        measurement.keyed += 1;
    } else if level >= 1.0 {
        measurement.kept += 1;
    } else {
        measurement.partial += 1;
    }
}

/// How many bands a picture of `height` rows is keyed in.
fn bands_of(height: usize, requested: usize) -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let automatic = cores.min(height.max(1));
    if requested == 0 {
        automatic
    } else {
        requested.clamp(1, height.max(1))
    }
}

/// The band boundaries of a picture of `height` rows split into `bands`.
fn band_rows(height: usize, bands: usize) -> Vec<(usize, usize)> {
    let rows = height.div_ceil(bands.max(1));
    let mut spans = Vec::with_capacity(bands);
    let mut start = 0usize;
    while start < height {
        let end = (start + rows).min(height);
        spans.push((start, end));
        start = end;
    }
    spans
}

/// A mutable slice that worker threads may share while each of them writes a
/// disjoint region of it.
#[derive(Clone, Copy)]
struct Shared<T>(*mut T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

impl<T> Shared<T> {
    /// The whole slice the pointer stands at the head of.
    ///
    /// # Safety
    /// The caller keeps the length it names alive for as long as the shared
    /// pointer is read through.
    unsafe fn whole(&self, length: usize) -> &'static mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.0, length) }
    }
}

/// Measure every pixel against the keys, write the matte, and record which
/// key each pixel was nearest to.
fn key_bands(
    pixels: &[Pixel],
    matte: &mut [f64],
    nearest: &mut [u16],
    width: usize,
    height: usize,
    bands: usize,
    settings: &Settings,
) {
    let matte_len = matte.len();
    let nearest_len = nearest.len();
    let keys: &[KeyColor] = &settings.keys;
    let space = settings.space;
    let similarity = f64::from(settings.similarity);
    let smoothness = f64::from(settings.smoothness);
    let invert = settings.invert;
    let clip_black = f64::from(settings.clip_black);
    let clip_white = f64::from(settings.clip_white);
    let shadow = f64::from(settings.shadow);
    let highlight = f64::from(settings.highlight);
    let matte = Shared(matte.as_mut_ptr());
    let matte_count = matte_len;
    let nearest = Shared(nearest.as_mut_ptr());
    let nearest_count = nearest_len;
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (start, end) in band_rows(height, bands) {
            handles.push(scope.spawn(move || {
                let mut measurement = Measurement::default();
                let matte = unsafe { matte.whole(matte_count) };
                let nearest = unsafe { nearest.whole(nearest_count) };
                for index in start * width..end * width {
                    let pixel = pixels[index];
                    let luma = pixel.luma();
                    let mut best = 0usize;
                    let mut best_distance = f64::MAX;
                    for (position, key) in keys.iter().enumerate() {
                        let value = distance(space, &pixel, key);
                        if value < best_distance {
                            best_distance = value;
                            best = position;
                        }
                    }
                    let mut level = ramp(best_distance, similarity, smoothness, invert);
                    level = clip(level, clip_black, clip_white);
                    level = shade(level, luma, shadow, highlight);
                    matte[index] = level;
                    nearest[index] = best as u16;
                    measure(&mut measurement, level);
                }
                measurement
            }));
        }
        for handle in handles {
            let _: Measurement = handle.join().unwrap_or_else(|_| {
                panic!("a keying worker died on a {height} row picture")
            });
        }
    });
}

/// Write the matte into the alpha channel, take the spill, and measure.
fn apply_bands(
    pixels: &mut [Pixel],
    matte: &[f64],
    nearest: &[u16],
    width: usize,
    height: usize,
    bands: usize,
    settings: &Settings,
) -> Measurement {
    let pixels_len = pixels.len();
    let keys: &[KeyColor] = &settings.keys;
    let spill_mode = settings.spill.mode;
    let spill_strength = f64::from(settings.spill.strength);
    let preview = settings.preview;
    let pixels = Shared(pixels.as_mut_ptr());
    let pixel_count = pixels_len;
    let mut parts = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (start, end) in band_rows(height, bands) {
            handles.push(scope.spawn(move || {
                let mut measurement = Measurement::default();
                let pixels = unsafe { pixels.whole(pixel_count) };
                for index in start * width..end * width {
                    let level = matte[index];
                    let mut pixel = pixels[index];
                    let mut corrected = false;
                    if spill_strength > 0.0 && spill_mode != SpillMode::None {
                        let channel = match spill_mode {
                            SpillMode::Auto => keys[nearest[index] as usize].dominant(),
                            SpillMode::Green => 1,
                            SpillMode::Blue => 2,
                            SpillMode::None => 0,
                        };
                        corrected =
                            suppress_spill(&mut pixel, channel, spill_strength, 1.0 - level);
                    }
                    pixel.a = match preview {
                        MattePreview::Keyed => pixel.a * level,
                        MattePreview::Matte => 1.0,
                    };
                    if preview == MattePreview::Matte {
                        pixel.r = level;
                        pixel.g = level;
                        pixel.b = level;
                    }
                    pixels[index] = pixel;
                    if corrected {
                        measurement.spill += 1;
                    }
                    measure(&mut measurement, level);
                }
                measurement
            }));
        }
        for handle in handles {
            parts.push(handle.join().unwrap_or_else(|_| {
                panic!("a keying worker died on a {height} row picture")
            }));
        }
    });
    let mut total = Measurement::default();
    for part in &parts {
        total.merge(part);
    }
    total
}

/// Key one picture. `pixels` is edited in place and the measurement of the
/// run is returned.
pub fn key(pixels: &mut [Pixel], width: usize, height: usize, settings: &Settings) -> KeyReport {
    let started = Instant::now();
    let count = pixels.len();
    let key = settings.keys.first().copied().unwrap_or(KeyColor {
        r: 0,
        g: 0,
        b: 0,
    });
    let mut report = KeyReport {
        pixels: count,
        keyed: 0,
        kept: 0,
        partial: 0,
        spill_corrected: 0,
        matte_mean: 0.0,
        matte_minimum: 0.0,
        matte_maximum: 0.0,
        key,
        space: settings.space,
        preview: settings.preview,
        workers: 0,
        elapsed_ms: 0,
    };
    if count == 0 || width == 0 || height == 0 || width * height != count {
        report.elapsed_ms = started.elapsed().as_millis();
        return report;
    }
    if !settings.enabled || settings.keys.is_empty() {
        report.elapsed_ms = started.elapsed().as_millis();
        return report;
    }

    let bands = bands_of(height, settings.workers);
    report.workers = bands;
    let mut matte = vec![0.0; count];
    let mut nearest = vec![0u16; count];
    key_bands(
        pixels,
        &mut matte,
        &mut nearest,
        width,
        height,
        bands,
        settings,
    );

    if settings.choke > 0.0 || settings.feather > 0.0 {
        let mut edge = matte.clone();
        if settings.choke > 0.0 {
            let radius = settings.choke.floor() as usize;
            let share = (settings.choke - radius as f32) as f64;
            let eroded = separable(
                &edge,
                width,
                height,
                |values, radius| centred_extremes(values, radius, true),
                radius,
            );
            edge = if share > 0.0 {
                blend(
                    &eroded,
                    &separable(
                        &edge,
                        width,
                        height,
                        |values, radius| centred_extremes(values, radius, true),
                        radius + 1,
                    ),
                    share,
                )
            } else {
                eroded
            };
        }
        if settings.feather > 0.0 {
            let radius = settings.feather.floor() as usize;
            let share = (settings.feather - radius as f32) as f64;
            let blurred = separable(
                &edge,
                width,
                height,
                |values, radius| centred_average(values, radius),
                radius,
            );
            matte = if share > 0.0 {
                blend(
                    &blurred,
                    &separable(
                        &edge,
                        width,
                        height,
                        |values, radius| centred_average(values, radius),
                        radius + 1,
                    ),
                    share,
                )
            } else {
                blurred
            };
        } else {
            matte = edge;
        }
    }

    let measurement = apply_bands(
        pixels,
        &matte,
        &nearest,
        width,
        height,
        bands,
        settings,
    );
    report.keyed = measurement.keyed;
    report.kept = measurement.kept;
    report.partial = measurement.partial;
    report.spill_corrected = measurement.spill;
    report.matte_mean = measurement.total / count as f64;
    report.matte_minimum = measurement.lowest;
    report.matte_maximum = measurement.highest;
    report.elapsed_ms = started.elapsed().as_millis();
    report
}

/// Key one picture held as eight bit bytes, `width` by `height`, in the
/// channel order the caller names.
pub fn key_bytes(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    bgra: bool,
    settings: &Settings,
) -> KeyReport {
    let count = width * height;
    let mut frame: Vec<Pixel> = Vec::with_capacity(count);
    for index in 0..count {
        let at = index * 4;
        let (first, second, third) = if bgra {
            (pixels[at + 2], pixels[at + 1], pixels[at])
        } else {
            (pixels[at], pixels[at + 1], pixels[at + 2])
        };
        frame.push(Pixel {
            r: f64::from(first) / 255.0,
            g: f64::from(second) / 255.0,
            b: f64::from(third) / 255.0,
            a: f64::from(pixels[at + 3]) / 255.0,
        });
    }
    let report = key(&mut frame, width, height, settings);
    for index in 0..count {
        let at = index * 4;
        let pixel = frame[index];
        let (first, second, third) = if bgra {
            (pixel.b, pixel.g, pixel.r)
        } else {
            (pixel.r, pixel.g, pixel.b)
        };
        pixels[at] = (first * 255.0).round().clamp(0.0, 255.0) as u8;
        pixels[at + 1] = (second * 255.0).round().clamp(0.0, 255.0) as u8;
        pixels[at + 2] = (third * 255.0).round().clamp(0.0, 255.0) as u8;
        pixels[at + 3] = (pixel.a * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    report
}

/// Key one picture held as sixteen bit samples, as the offline filter chain
/// carries it.
pub fn key_samples(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    settings: &Settings,
) -> KeyReport {
    let count = width * height;
    let mut frame: Vec<Pixel> = Vec::with_capacity(count);
    for index in 0..count {
        let sample = samples[index];
        frame.push(Pixel {
            r: f64::from(sample.r) / 65535.0,
            g: f64::from(sample.g) / 65535.0,
            b: f64::from(sample.b) / 65535.0,
            a: f64::from(sample.a) / 65535.0,
        });
    }
    let report = key(&mut frame, width, height, settings);
    for index in 0..count {
        let pixel = frame[index];
        samples[index] = crate::video_filters::Sample16 {
            r: (pixel.r * 65535.0).round().clamp(0.0, 65535.0) as u16,
            g: (pixel.g * 65535.0).round().clamp(0.0, 65535.0) as u16,
            b: (pixel.b * 65535.0).round().clamp(0.0, 65535.0) as u16,
            a: (pixel.a * 65535.0).round().clamp(0.0, 65535.0) as u16,
        };
    }
    report
}

fn share(request: &Value, name: &str, default: f32) -> R<f32> {
    match request.get(name) {
        None => Ok(default),
        Some(Value::Number(value)) => value
            .as_f64()
            .map(|n| n as f32)
            .ok_or_else(|| format!("{name} must be a number")),
        Some(other) => Err(format!("{name} must be a number, got {other}")),
    }
}

fn pixels(request: &Value, name: &str, default: f32) -> R<f32> {
    match request.get(name) {
        None => Ok(default),
        Some(Value::Number(value)) => value
            .as_f64()
            .map(|n| n as f32)
            .ok_or_else(|| format!("{name} must be a number")),
        Some(other) => Err(format!("{name} must be a number, got {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixel(r: u8, g: u8, b: u8) -> Pixel {
        Pixel::opaque(f64::from(r) / 255.0, f64::from(g) / 255.0, f64::from(b) / 255.0)
    }

    #[test]
    fn key_colours_round_trip_through_their_text_form() {
        let key = KeyColor::parse("#1f8f3a").expect("key colour");
        assert_eq!(key.to_hex(), "#1f8f3a");
        assert_eq!(KeyColor::parse("1f8f3a").expect("key colour"), key);
        assert!(KeyColor::parse("#1f8f3").is_err());
        assert!(KeyColor::parse("#12ab4g").is_err());
    }

    #[test]
    fn a_backdrop_colour_keys_out_and_a_subject_colour_survives() {
        let mut pixels = vec![pixel(0, 255, 0), pixel(200, 160, 140)];
        let report = key(&mut pixels, 2, 1, &Settings::default());
        assert_eq!(report.keyed, 1);
        assert_eq!(report.kept, 1);
        assert_eq!(pixels[0].a, 0.0);
        assert!(pixels[1].a > 0.9);
    }

    #[test]
    fn smoothness_ramps_a_pixel_between_the_two_extremes() {
        let settings = Settings {
            similarity: 0.2,
            smoothness: 0.4,
            ..Settings::default()
        };
        let mut pixels = vec![pixel(60, 200, 60)];
        key(&mut pixels, 1, 1, &settings);
        assert!(pixels[0].a > 0.0 && pixels[0].a < 1.0);
    }

    #[test]
    fn inversion_swaps_which_pixels_are_kept() {
        let settings = Settings {
            invert: true,
            ..Settings::default()
        };
        let mut pixels = vec![pixel(0, 255, 0), pixel(200, 160, 140)];
        key(&mut pixels, 2, 1, &settings);
        assert!(pixels[0].a > 0.9);
        assert_eq!(pixels[1].a, 0.0);
    }

    #[test]
    fn every_key_space_separates_a_backdrop_from_a_subject() {
        for space in [
            KeySpace::Rgb,
            KeySpace::Ycbcr,
            KeySpace::Hsv,
            KeySpace::Luma,
            KeySpace::Chebyshev,
        ] {
            let settings = Settings {
                space,
                ..Settings::default()
            };
            let mut pixels = vec![pixel(0, 255, 0), pixel(20, 20, 20)];
            let report = key(&mut pixels, 2, 1, &settings);
            assert_eq!(report.keyed, 1, "{space:?} keyed the wrong pixel");
        }
    }

    #[test]
    fn a_matte_preview_writes_the_matte_as_grey() {
        let settings = Settings {
            preview: MattePreview::Matte,
            ..Settings::default()
        };
        let mut pixels = vec![pixel(0, 255, 0)];
        key(&mut pixels, 1, 1, &settings);
        assert_eq!(pixels[0].a, 1.0);
        assert_eq!(pixels[0].r, 0.0);
        assert_eq!(pixels[0].g, 0.0);
        assert_eq!(pixels[0].b, 0.0);
    }

    #[test]
    fn spill_comes_out_of_an_edge_pixel_and_not_out_of_the_subject() {
        let settings = Settings {
            spill: Spill {
                mode: SpillMode::Auto,
                strength: 1.0,
            },
            similarity: 0.3,
            smoothness: 0.6,
            ..Settings::default()
        };
        let mut edge = vec![pixel(120, 230, 120)];
        key(&mut edge, 1, 1, &settings);
        assert!(edge[0].g < 230.0 / 255.0);

        let mut subject = vec![pixel(120, 230, 120)];
        key(
            &mut subject,
            1,
            1,
            &Settings {
                spill: Spill {
                    mode: SpillMode::Auto,
                    strength: 1.0,
                },
                ..Settings::default()
            },
        );
        assert_eq!(subject[0].g, 230.0 / 255.0);
    }

    #[test]
    fn choke_erodes_and_feather_blurs_the_matte_edge() {
        let base = Settings::default();
        let source = || vec![pixel(0, 255, 0), pixel(0, 255, 0), pixel(200, 160, 140)];

        let mut plain = source();
        key(&mut plain, 3, 1, &base);
        assert_eq!((plain[0].a, plain[1].a, plain[2].a), (0.0, 0.0, 1.0));

        let mut choked = source();
        let report = key(
            &mut choked,
            3,
            1,
            &Settings {
                choke: 1.0,
                ..base.clone()
            },
        );
        assert_eq!(report.keyed, 3);
        assert_eq!(choked[2].a, 0.0);

        let mut feathered = source();
        key(
            &mut feathered,
            3,
            1,
            &Settings {
                feather: 1.0,
                ..base.clone()
            },
        );
        assert!(feathered[1].a > plain[1].a);
        assert!(feathered[2].a < plain[2].a);
        assert!(feathered[0].a < plain[2].a);
    }

    #[test]
    fn a_disabled_engine_copies_the_picture_through() {
        let settings = Settings {
            enabled: false,
            ..Settings::default()
        };
        let before = pixel(0, 255, 0);
        let mut pixels = vec![before];
        let report = key(&mut pixels, 1, 1, &settings);
        assert_eq!(pixels[0], before);
        assert_eq!(report.pixels, 1);
    }

    #[test]
    fn a_request_outside_the_shares_is_refused_by_name() {
        let error = Settings::from_json(&json!({"similarity": 1.5}))
            .expect_err("an out of range similarity is refused");
        assert!(error.contains("similarity"), "{error}");
        let error = Settings::from_json(&json!({"feather": -1.0}))
            .expect_err("a negative feather is refused");
        assert!(error.contains("feather"), "{error}");
        let error = Settings::from_json(&json!({"space": "cmyk"}))
            .expect_err("an unknown space is refused");
        assert!(error.contains("cmyk"), "{error}");
    }

    #[test]
    fn a_saved_control_set_reads_back_the_same() {
        let settings = Settings::from_json(&json!({
            "space": "ycbcr",
            "key_color": "#0000ff",
            "similarity": 0.3,
            "smoothness": 0.2,
            "choke": 2.0,
            "feather": 1.5,
            "spill_mode": "blue",
            "spill": 0.4,
            "preview": "matte",
        }))
        .expect("control set");
        let back = Settings::from_json(&settings.to_json()).expect("round trip");
        assert_eq!(back, settings);
    }

    #[test]
    fn a_centred_window_clamps_at_the_ends_of_a_run() {
        let values = [0.9, 0.1, 0.8, 0.7];
        let eroded = centred_extremes(&values, 1, true);
        assert_eq!(eroded, vec![0.1, 0.1, 0.1, 0.7]);
        let blurred = centred_average(&values, 1);
        assert!((blurred[0] - 0.5).abs() < 1e-12, "{blurred:?}");
        assert!((blurred[1] - (0.9 + 0.1 + 0.8) / 3.0).abs() < 1e-12);
        assert!((blurred[2] - (0.1 + 0.8 + 0.7) / 3.0).abs() < 1e-12);
        assert!((blurred[3] - 0.75).abs() < 1e-12, "{blurred:?}");
    }
}