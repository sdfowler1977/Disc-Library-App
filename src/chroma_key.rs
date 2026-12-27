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

/// The worker bound derived from a resource policy when the caller asks for
/// parallel keying:
/// - Standard: half of the host's measured logical CPU cores (at least 2 when
///   the host exposes more than one usable core, keeping the default multicore
///   and protecting against oversubscription).
/// - Performance: all measured logical CPU cores.
/// - YOLO: `None` (uncapped; lifts all software thread caps).
pub fn policy_worker_limit(policy: &crate::memory_budget::BudgetPolicy) -> Option<usize> {
    let cores = policy.runtime_limits().cpu_cores.max(1);
    match policy.mode {
        crate::memory_budget::ResourceMode::Standard => {
            Some(if cores <= 1 { 1 } else { (cores / 2).max(2) })
        }
        crate::memory_budget::ResourceMode::Performance => Some(cores),
        crate::memory_budget::ResourceMode::Yolo => None,
    }
}

/// The active process resource policy's worker bound (`None` in YOLO mode).
pub fn active_worker_limit() -> Option<usize> {
    let policy = crate::memory_budget::shared_system_policy();
    policy_worker_limit(&policy)
}

/// How many bands a picture of `height` rows is keyed in under `policy`.
///
/// Zero lets the active resource policy choose; an explicit worker count is
/// bounded by the active Standard/Performance policy and left uncapped in YOLO
/// mode (up to the picture's row count, since a band holds at least one row).
pub fn effective_workers(
    height: usize,
    requested: usize,
    policy: &crate::memory_budget::BudgetPolicy,
) -> usize {
    let max_bands = height.max(1);
    let cores = policy.runtime_limits().cpu_cores.max(1);
    if requested == 0 {
        let automatic = match policy_worker_limit(policy) {
            Some(limit) => limit.min(cores),
            None => cores,
        };
        automatic.clamp(1, max_bands)
    } else {
        match policy_worker_limit(policy) {
            Some(limit) => requested.clamp(1, limit.min(max_bands)),
            None => requested.clamp(1, max_bands),
        }
    }
}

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

/// Validate persisted `chroma_key` saved defaults before writing to or reading
/// from `studio.json`. Every control is checked even when `enabled` is false so
/// turning the keyer back on never uncovers invalid saved defaults.
pub fn validate_defaults(input: &Value) -> R<()> {
    let fields = input
        .as_object()
        .ok_or("The chroma key defaults must be a JSON object")?;
    for field in ["source", "output"] {
        if fields.contains_key(field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    validate_request_object(fields)?;
    if let Some(value) = fields.get("key_color") {
        let text = value.as_str().ok_or("The key colour must be text")?;
        let _ = KeyColor::parse(text)?;
    }
    if let Some(value) = fields.get("key_colors") {
        let list = value.as_array().ok_or("The key colours must be a list")?;
        for entry in list {
            let text = entry.as_str().ok_or("A key colour must be text")?;
            let _ = KeyColor::parse(text)?;
        }
    }
    let mut settings = Settings::from_json(input)?;
    settings.enabled = true;
    settings.validate()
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
        if !request.is_object() {
            return Err("The chroma key request must be a JSON object".into());
        }
        let mut settings = Settings::default();
        if let Some(value) = request.get("enabled") {
            settings.enabled = value
                .as_bool()
                .ok_or("The keying engine switch must be a switch")?;
        }
        if let Some(value) = request.get("space") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("space must be text, got {value}"))?;
            settings.space = KeySpace::parse(text)?;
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
        if request.get("spill").is_some() {
            let value = share(request, "spill", settings.spill.strength)?;
            if !(0.0..=1.0).contains(&value) {
                return Err(format!(
                    "spill carries {value}, which is outside the 0 to 1 shares"
                ));
            }
            settings.spill.strength = value;
        }
        if request.get("spill_strength").is_some() {
            let value = share(request, "spill_strength", settings.spill.strength)?;
            if !(0.0..=1.0).contains(&value) {
                return Err(format!(
                    "spill_strength carries {value}, which is outside the 0 to 1 shares"
                ));
            }
            settings.spill.strength = value;
        }
        if let Some(value) = request.get("spill_mode") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("spill_mode must be text, got {value}"))?;
            settings.spill.mode = SpillMode::parse(text)?;
        }
        if let Some(value) = request.get("invert") {
            settings.invert = value
                .as_bool()
                .ok_or("The matte inversion must be a switch")?;
        }
        settings.choke = pixels(request, "choke", settings.choke)?;
        settings.feather = pixels(request, "feather", settings.feather)?;
        if let Some(value) = request.get("preview") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("preview must be text, got {value}"))?;
            settings.preview = MattePreview::parse(text)?;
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
        while window[head].saturating_add(radius) < index {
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
    if count == 0 {
        return Vec::new();
    }
    let effective = radius.min(count.saturating_sub(1));
    let forward = forward_extremes(values, effective, minimum);
    let mut reversed: Vec<f64> = values.to_vec();
    reversed.reverse();
    let backward = forward_extremes(&reversed, effective, minimum);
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
    if count == 0 {
        return Vec::new();
    }
    let effective = radius.min(count.saturating_sub(1));
    let mut prefix = vec![0.0; count + 1];
    for index in 0..count {
        prefix[index + 1] = prefix[index] + values[index];
    }
    let mut out = vec![0.0; count];
    for index in 0..count {
        let low = index.saturating_sub(effective);
        let high = index.saturating_add(effective).min(count - 1) + 1;
        out[index] = (prefix[high] - prefix[low]) / (high - low) as f64;
    }
    out
}

/// Bound a requested non-negative pixel radius to the picture's largest
/// dimension without capping the setting itself. Once a radius reaches
/// `max_extent - 1`, every window already spans the full row and column, so
/// larger radii are mathematically identical and need no fractional blend.
fn effective_radius(pixels: f32, max_extent: usize) -> (usize, f64) {
    let max_radius = max_extent.saturating_sub(1);
    let value = f64::from(pixels);
    if !value.is_finite() || value <= 0.0 || max_radius == 0 {
        return (0, 0.0);
    }
    if value >= max_radius as f64 {
        return (max_radius, 0.0);
    }
    let floored = value.floor();
    let radius = (floored as usize).min(max_radius);
    let share = (value - floored).clamp(0.0, 1.0);
    (radius, share)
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
struct Measurement {
    keyed: usize,
    kept: usize,
    partial: usize,
    spill: usize,
    total: f64,
    lowest: f64,
    highest: f64,
}

impl Default for Measurement {
    fn default() -> Self {
        Self {
            keyed: 0,
            kept: 0,
            partial: 0,
            spill: 0,
            total: 0.0,
            lowest: f64::INFINITY,
            highest: f64::NEG_INFINITY,
        }
    }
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

/// How many bands a picture of `height` rows is keyed in under the active
/// process resource policy.
fn bands_of(height: usize, requested: usize) -> usize {
    let policy = crate::memory_budget::shared_system_policy();
    effective_workers(height, requested, &policy)
}

/// Measure one disjoint band of pixels against the keys.
fn key_slice(
    pixel_band: &[Pixel],
    matte_band: &mut [f64],
    nearest_band: &mut [u16],
    keys: &[KeyColor],
    space: KeySpace,
    similarity: f64,
    smoothness: f64,
    invert: bool,
    clip_black: f64,
    clip_white: f64,
    shadow: f64,
    highlight: f64,
) {
    for ((pixel, matte_out), nearest_out) in pixel_band
        .iter()
        .zip(matte_band.iter_mut())
        .zip(nearest_band.iter_mut())
    {
        let luma = pixel.luma();
        let mut best = 0usize;
        let mut best_distance = f64::MAX;
        for (position, key) in keys.iter().enumerate() {
            let value = distance(space, pixel, key);
            if value < best_distance {
                best_distance = value;
                best = position;
            }
        }
        let mut level = ramp(best_distance, similarity, smoothness, invert);
        level = clip(level, clip_black, clip_white);
        level = shade(level, luma, shadow, highlight);
        *matte_out = level;
        *nearest_out = best as u16;
    }
}

/// Partition an immutable slice of `height` rows (each `width` items) into
/// `bands` balanced, non-empty disjoint bands.
fn split_bands<T>(mut slice: &[T], width: usize, height: usize, bands: usize) -> Vec<&[T]> {
    let bands = bands.clamp(1, height.max(1));
    let base = height / bands;
    let extra = height % bands;
    let mut out = Vec::with_capacity(bands);
    for i in 0..bands {
        let rows = base + usize::from(i < extra);
        let (head, tail) = slice.split_at(rows * width);
        out.push(head);
        slice = tail;
    }
    out
}

/// Partition a mutable slice of `height` rows (each `width` items) into
/// `bands` balanced, non-empty disjoint mutable bands.
fn split_bands_mut<T>(
    mut slice: &mut [T],
    width: usize,
    height: usize,
    bands: usize,
) -> Vec<&mut [T]> {
    let bands = bands.clamp(1, height.max(1));
    let base = height / bands;
    let extra = height % bands;
    let mut out = Vec::with_capacity(bands);
    for i in 0..bands {
        let rows = base + usize::from(i < extra);
        let (head, tail) = slice.split_at_mut(rows * width);
        out.push(head);
        slice = tail;
    }
    out
}

/// Measure every pixel against the keys, write the matte, and record which
/// key each pixel was nearest to, partitioning the output buffers into safe
/// disjoint slices across parallel workers.
fn key_bands(
    pixels: &[Pixel],
    matte: &mut [f64],
    nearest: &mut [u16],
    width: usize,
    height: usize,
    bands: usize,
    settings: &Settings,
) {
    let keys: &[KeyColor] = &settings.keys;
    let space = settings.space;
    let similarity = f64::from(settings.similarity);
    let smoothness = f64::from(settings.smoothness);
    let invert = settings.invert;
    let clip_black = f64::from(settings.clip_black);
    let clip_white = f64::from(settings.clip_white);
    let shadow = f64::from(settings.shadow);
    let highlight = f64::from(settings.highlight);
    let bands = bands.clamp(1, height.max(1));
    if bands == 1 {
        key_slice(
            pixels,
            matte,
            nearest,
            keys,
            space,
            similarity,
            smoothness,
            invert,
            clip_black,
            clip_white,
            shadow,
            highlight,
        );
        return;
    }
    let pixel_bands = split_bands(pixels, width, height, bands);
    let matte_bands = split_bands_mut(matte, width, height, bands);
    let nearest_bands = split_bands_mut(nearest, width, height, bands);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bands);
        for ((pixel_band, matte_band), nearest_band) in pixel_bands
            .into_iter()
            .zip(matte_bands)
            .zip(nearest_bands)
        {
            handles.push(scope.spawn(move || {
                key_slice(
                    pixel_band,
                    matte_band,
                    nearest_band,
                    keys,
                    space,
                    similarity,
                    smoothness,
                    invert,
                    clip_black,
                    clip_white,
                    shadow,
                    highlight,
                );
            }));
        }
        for handle in handles {
            handle.join().unwrap_or_else(|_| {
                panic!("a keying worker died on a {height} row picture")
            });
        }
    });
}

/// Write the matte into the alpha channel, take the spill, and measure one
/// disjoint band of pixels.
fn apply_slice(
    pixel_band: &mut [Pixel],
    matte_band: &[f64],
    nearest_band: &[u16],
    keys: &[KeyColor],
    spill_mode: SpillMode,
    spill_strength: f64,
    preview: MattePreview,
) -> Measurement {
    let mut measurement = Measurement::default();
    for ((pixel, &level), &nearest_key) in pixel_band
        .iter_mut()
        .zip(matte_band.iter())
        .zip(nearest_band.iter())
    {
        let mut corrected = false;
        if spill_strength > 0.0 && spill_mode != SpillMode::None {
            let channel = match spill_mode {
                SpillMode::Auto => keys[nearest_key as usize].dominant(),
                SpillMode::Green => 1,
                SpillMode::Blue => 2,
                SpillMode::None => 0,
            };
            corrected = suppress_spill(pixel, channel, spill_strength, 1.0 - level);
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
        if corrected {
            measurement.spill += 1;
        }
        measure(&mut measurement, level);
    }
    measurement
}

/// Write the matte into the alpha channel, take the spill, and measure across
/// safe disjoint slices in parallel.
fn apply_bands(
    pixels: &mut [Pixel],
    matte: &[f64],
    nearest: &[u16],
    width: usize,
    height: usize,
    bands: usize,
    settings: &Settings,
) -> Measurement {
    let keys: &[KeyColor] = &settings.keys;
    let spill_mode = settings.spill.mode;
    let spill_strength = f64::from(settings.spill.strength);
    let preview = settings.preview;
    let bands = bands.clamp(1, height.max(1));
    if bands == 1 {
        return apply_slice(
            pixels,
            matte,
            nearest,
            keys,
            spill_mode,
            spill_strength,
            preview,
        );
    }
    let pixel_bands = split_bands_mut(pixels, width, height, bands);
    let matte_bands = split_bands(matte, width, height, bands);
    let nearest_bands = split_bands(nearest, width, height, bands);
    let mut parts = Vec::with_capacity(bands);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bands);
        for ((pixel_band, matte_band), nearest_band) in pixel_bands
            .into_iter()
            .zip(matte_bands)
            .zip(nearest_bands)
        {
            handles.push(scope.spawn(move || {
                apply_slice(
                    pixel_band,
                    matte_band,
                    nearest_band,
                    keys,
                    spill_mode,
                    spill_strength,
                    preview,
                )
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
        let max_extent = width.max(height);
        let mut edge = matte.clone();
        if settings.choke > 0.0 {
            let (radius, share) = effective_radius(settings.choke, max_extent);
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
                        radius.saturating_add(1),
                    ),
                    share,
                )
            } else {
                eroded
            };
        }
        if settings.feather > 0.0 {
            let (radius, share) = effective_radius(settings.feather, max_extent);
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
                        radius.saturating_add(1),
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
    report.matte_minimum = if measurement.lowest.is_finite() {
        measurement.lowest
    } else {
        0.0
    };
    report.matte_maximum = if measurement.highest.is_finite() {
        measurement.highest
    } else {
        0.0
    };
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

    #[test]
    fn malformed_enum_types_return_scoped_errors() {
        for (field, bad) in [
            ("space", json!(123)),
            ("space", json!(true)),
            ("space", json!(null)),
            ("space", json!([])),
            ("spill_mode", json!(42)),
            ("spill_mode", json!(false)),
            ("spill_mode", json!(null)),
            ("preview", json!(7)),
            ("preview", json!(true)),
            ("preview", json!({})),
        ] {
            let mut map = serde_json::Map::new();
            map.insert(field.into(), bad.clone());
            let err = Settings::from_json(&Value::Object(map))
                .expect_err(&format!("{field}={bad} must be refused"));
            assert!(
                err.contains(field),
                "scoped error must name {field}, got: {err}"
            );
        }
    }

    #[test]
    fn large_finite_choke_and_feather_never_panic() {
        let width = 5usize;
        let height = 3usize;
        let mut base = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                if x == 0 && y == 0 {
                    base.push(pixel(0, 255, 0));
                } else {
                    base.push(pixel(200, 160, 140));
                }
            }
        }
        for value in [1.0e20_f32, f32::MAX] {
            let choke_settings = Settings {
                choke: value,
                ..Settings::default()
            };
            choke_settings.validate().expect("finite choke is valid");
            let mut choked = base.clone();
            let report = key(&mut choked, width, height, &choke_settings);
            assert_eq!(report.keyed, width * height);
            assert!(choked.iter().all(|p| p.a == 0.0));

            let feather_settings = Settings {
                feather: value,
                ..Settings::default()
            };
            feather_settings.validate().expect("finite feather is valid");
            let mut feathered = base.clone();
            let report = key(&mut feathered, width, height, &feather_settings);
            assert_eq!(report.pixels, width * height);
            assert!(feathered.iter().all(|p| p.a.is_finite() && p.a > 0.0 && p.a < 1.0));
        }
    }

    #[test]
    fn parallel_disjoint_keying_matches_single_band_exactly() {
        let width = 16usize;
        let height = 17usize;
        let mut source = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                source.push(pixel(
                    ((x * 19 + y * 7) % 256) as u8,
                    ((y * 23 + 120) % 256) as u8,
                    ((x * 11 + y * 5) % 256) as u8,
                ));
            }
        }
        let single_settings = Settings {
            space: KeySpace::Ycbcr,
            similarity: 0.25,
            smoothness: 0.15,
            spill: Spill {
                mode: SpillMode::Auto,
                strength: 0.6,
            },
            workers: 1,
            ..Settings::default()
        };
        let multi_settings = Settings {
            workers: 8,
            ..single_settings.clone()
        };
        let mut single = source.clone();
        let mut multi = source;
        let r1 = key(&mut single, width, height, &single_settings);
        let r2 = key(&mut multi, width, height, &multi_settings);
        assert_eq!(single, multi);
        assert_eq!(r1.keyed, r2.keyed);
        assert_eq!(r1.kept, r2.kept);
        assert_eq!(r1.partial, r2.partial);
        assert_eq!(r1.spill_corrected, r2.spill_corrected);
        assert!((r1.matte_mean - r2.matte_mean).abs() < 1.0e-12);
        assert!((r1.matte_minimum - r2.matte_minimum).abs() < 1.0e-12);
        assert!((r1.matte_maximum - r2.matte_maximum).abs() < 1.0e-12);
    }

    #[test]
    fn worker_policy_follows_resource_mode_and_keeps_yolo_uncapped() {
        use crate::memory_budget::{BudgetPolicy, MemoryCapacity, ResourceMode};
        let cap = MemoryCapacity::unmeasured();
        let standard = BudgetPolicy::new(ResourceMode::Standard, cap);
        let performance = BudgetPolicy::new(ResourceMode::Performance, cap);
        let yolo = BudgetPolicy::new(ResourceMode::Yolo, cap);

        let std_limit = policy_worker_limit(&standard).expect("Standard has policy limit");
        let perf_limit = policy_worker_limit(&performance).expect("Performance has policy limit");
        assert!(policy_worker_limit(&yolo).is_none(), "YOLO is uncapped");
        assert!(std_limit <= perf_limit);
        assert_eq!(effective_workers(4096, 2048, &standard), std_limit);
        assert_eq!(effective_workers(4096, 2048, &performance), perf_limit);
        assert_eq!(effective_workers(4096, 2048, &yolo), 2048);

        // No fixed 1024 validation cap exists on Settings.
        let high = Settings {
            workers: 2048,
            ..Settings::default()
        };
        assert!(high.validate().is_ok());
    }

    #[test]
    fn validate_defaults_accepts_valid_and_refuses_invalid_saved_defaults() {
        assert!(validate_defaults(&json!({})).is_ok());
        assert!(validate_defaults(&json!({
            "enabled": false,
            "space": "ycbcr",
            "key_color": "#00ff00",
            "key_colors": ["#00ff00", "0000ff"],
            "similarity": 0.25,
            "smoothness": 0.15,
            "clip_black": 0.1,
            "clip_white": 0.9,
            "shadow": 0.2,
            "highlight": 0.3,
            "choke": 1.5,
            "feather": 2.0,
            "spill": 0.5,
            "spill_mode": "auto",
            "preview": "matte",
            "invert": true,
            "workers": 2048
        }))
        .is_ok());

        for (label, bad) in [
            ("non-object", json!("raw")),
            ("request source", json!({"source": "in.ppm"})),
            ("request output", json!({"output": "out.png"})),
            ("unknown field", json!({"bogus": 1})),
            ("bad key_color", json!({"key_color": "nothex"})),
            ("null key_color", json!({"key_color": null})),
            ("bad key_colors entry", json!({"key_colors": ["#00ff00", "#12345"]})),
            ("null key_colors", json!({"key_colors": null})),
            ("clip inversion", json!({"clip_black": 0.8, "clip_white": 0.2})),
            ("disabled with clip inversion", json!({"enabled": false, "clip_black": 0.9, "clip_white": 0.1})),
            ("disabled with bad similarity", json!({"enabled": false, "similarity": 1.5})),
            ("bad spill masked by spill_strength", json!({"spill": 1.5, "spill_strength": 0.2})),
            ("negative choke", json!({"choke": -0.1})),
            ("unknown space", json!({"space": "cmyk"})),
        ] {
            let err = validate_defaults(&bad)
                .expect_err(&format!("{label} ({bad}) must be refused"));
            assert!(!err.is_empty(), "{label} error must be non-empty");
        }
    }
}