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

/// Default video output bitrate in kilobits per second when a request omits
/// `bitrate_kbps`. Callers may configure any positive bitrate at runtime via
/// CLI, RPC/MCP, saved settings, or the native Operations panel.
pub const DEFAULT_BITRATE_KBPS: u32 = 8000;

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
pub const REQUEST_FIELDS: [&str; 21] = [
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
    "bitrate_kbps",
];

/// Read the optional video output bitrate in kilobits per second from a
/// request, defaulting to [`DEFAULT_BITRATE_KBPS`] (8,000 kbps) when omitted.
/// Any explicit value must be a positive whole number; no artificial upper
/// cap is imposed.
pub fn parse_bitrate_kbps(request: &Value) -> R<u32> {
    match request.get("bitrate_kbps") {
        None => Ok(DEFAULT_BITRATE_KBPS),
        Some(value) => value
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                format!("bitrate_kbps carries {value}, which must be a positive whole number")
            }),
    }
}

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
    let _ = parse_bitrate_kbps(input)?;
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
    /// Read the whole control set from one operation request under the active
    /// process memory policy, reserving any key-colour list allocation before
    /// allocating. A field the request omits keeps the product default for it.
    pub fn from_json(request: &Value) -> R<Self> {
        let policy = crate::memory_budget::shared_system_policy();
        Self::from_json_with_policy(request, &policy)
    }

    /// Read the whole control set from one operation request under an explicit
    /// memory `policy`, reserving the key-colour list before allocating.
    pub fn from_json_with_policy(
        request: &Value,
        policy: &crate::memory_budget::BudgetPolicy,
    ) -> R<Self> {
        Self::from_json_with_policy_leased(request, policy).map(|(settings, _)| settings)
    }

    /// Read the whole control set from one operation request under `policy` and
    /// return the active memory reservation lease for any allocated key-colour
    /// list so callers can keep it accounted while `Settings` remains resident.
    pub fn from_json_with_policy_leased(
        request: &Value,
        policy: &crate::memory_budget::BudgetPolicy,
    ) -> R<(Self, Option<crate::memory_budget::DispatchLease>)> {
        if !request.is_object() {
            return Err("The chroma key request must be a JSON object".into());
        }
        let mut settings = Settings::default();
        let mut key_list_lease: Option<crate::memory_budget::DispatchLease> = None;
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
            let parsed = KeyColor::parse(text)?;
            if settings.keys.len() == 1 {
                settings.keys[0] = parsed;
            } else {
                settings.keys = vec![parsed];
            }
        }
        if let Some(value) = request.get("key_colors").filter(|v| !v.is_null()) {
            let list = value.as_array().ok_or("The key colours must be a list")?;
            if !list.is_empty() {
                let key_bytes = u64::try_from(
                    list.len()
                        .checked_mul(std::mem::size_of::<KeyColor>())
                        .ok_or("The key colour list byte size overflows")?,
                )
                .map_err(|_| "The key colour list byte size overflows".to_owned())?;
                let lease = crate::memory_budget::reserve_dispatch(policy, key_bytes, None)
                    .map_err(|err| {
                        format!(
                            "Chroma key key-colour list ({} entries, {key_bytes} bytes) requires {key_bytes} bytes under the {} memory policy: {err}",
                            list.len(),
                            policy.mode.label()
                        )
                    })?;
                let mut keys = Vec::new();
                keys.try_reserve_exact(list.len())
                    .map_err(|e| format!("Chroma key could not allocate key-colour list: {e}"))?;
                for entry in list {
                    let text = entry.as_str().ok_or("A key colour must be text")?;
                    keys.push(KeyColor::parse(text)?);
                }
                settings.keys = keys;
                key_list_lease = Some(lease);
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
        Ok((settings, key_list_lease))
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
    /// Error recorded when a nonfallible helper (`key`, `key_bytes`, or
    /// `key_samples`) failed before completing; `None` for every ordinary
    /// measurement.
    pub error: Option<String>,
}

impl KeyReport {
    /// Construct a failure report carrying the scoped error so nonfallible
    /// helpers never masquerade as an ordinary zeroed measurement.
    fn failed(pixels: usize, settings: &Settings, error: String) -> Self {
        Self {
            pixels,
            keyed: 0,
            kept: 0,
            partial: 0,
            spill_corrected: 0,
            matte_mean: 0.0,
            matte_minimum: 0.0,
            matte_maximum: 0.0,
            key: settings
                .keys
                .first()
                .copied()
                .unwrap_or(KeyColor { r: 0, g: 0, b: 0 }),
            space: settings.space,
            preview: settings.preview,
            workers: 0,
            elapsed_ms: 0,
            error: Some(error),
        }
    }

    /// Whether this report came from a completed run rather than a failure.
    pub fn is_ok(&self) -> bool {
        self.error.is_none()
    }

    /// Error message if the run failed, or `None` for an ordinary measurement.
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    /// Convert this report into a `Result`, yielding `Err` when the run failed.
    pub fn into_result(self) -> R<Self> {
        match self.error {
            Some(err) => Err(err),
            None => Ok(self),
        }
    }

    /// The measurement as the object the operation surface writes back.
    pub fn to_json(&self) -> Value {
        let mut object = json!({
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
        });
        if let Some(err) = &self.error {
            object["error"] = json!(err);
        }
        object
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
    if into.error.is_none() && other.error.is_some() {
        into.error = other.error.clone();
    }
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
            let key_luma = 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2];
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

/// Fallible zero-initialized allocation that returns a scoped error on OOM
/// rather than aborting the process.
fn try_vec_zeroed<T: Clone>(len: usize, zero: T, what: &str) -> R<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|err| format!("Chroma key could not allocate {len} entries for {what}: {err}"))?;
    out.resize(len, zero);
    Ok(out)
}

/// The smallest or largest value over every window of `radius + 1` values
/// that ends at each index, writing into caller-provided scratch buffers.
fn forward_extremes_into(
    values: &[f64],
    radius: usize,
    minimum: bool,
    out: &mut [f64],
    window: &mut Vec<usize>,
) {
    let count = values.len();
    if count == 0 {
        return;
    }
    window.clear();
    let mut head = 0usize;
    for (index, value) in values.iter().enumerate() {
        while head < window.len() {
            let back = values[window[window.len() - 1]];
            let dominated = if minimum {
                back >= *value
            } else {
                back <= *value
            };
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
}

/// Reusable scratch buffers for 1D horizontal morphological filtering.
struct ExtremesScratch {
    forward: Vec<f64>,
    reversed: Vec<f64>,
    backward: Vec<f64>,
    window: Vec<usize>,
}

impl ExtremesScratch {
    fn try_new(width: usize) -> R<Self> {
        let mut window = Vec::new();
        window
            .try_reserve_exact(width)
            .map_err(|err| format!("Chroma key could not allocate filter window: {err}"))?;
        Ok(Self {
            forward: try_vec_zeroed(width, 0.0, "choke forward window")?,
            reversed: try_vec_zeroed(width, 0.0, "choke reversed row")?,
            backward: try_vec_zeroed(width, 0.0, "choke backward window")?,
            window,
        })
    }

    fn centred_extremes_into(
        &mut self,
        values: &[f64],
        radius: usize,
        minimum: bool,
        out: &mut [f64],
    ) {
        let count = values.len();
        if count == 0 {
            return;
        }
        let effective = radius.min(count.saturating_sub(1));
        forward_extremes_into(
            values,
            effective,
            minimum,
            &mut self.forward[..count],
            &mut self.window,
        );
        for index in 0..count {
            self.reversed[index] = values[count - 1 - index];
        }
        forward_extremes_into(
            &self.reversed[..count],
            effective,
            minimum,
            &mut self.backward[..count],
            &mut self.window,
        );
        for index in 0..count {
            let left = self.forward[index];
            let right = self.backward[count - 1 - index];
            out[index] = if minimum {
                left.min(right)
            } else {
                left.max(right)
            };
        }
    }
}

/// The smallest or largest value over every window of `2 * radius + 1`
/// values centred on an index, clamping at the ends of the run.
#[cfg(test)]
fn centred_extremes(values: &[f64], radius: usize, minimum: bool) -> Vec<f64> {
    let count = values.len();
    if count == 0 {
        return Vec::new();
    }
    let mut scratch = ExtremesScratch::try_new(count).expect("test scratch");
    let mut out = vec![0.0; count];
    scratch.centred_extremes_into(values, radius, minimum, &mut out);
    out
}

/// The mean of every window of `2 * radius + 1` values centred on an index,
/// clamping at the ends of the run, using a caller-owned prefix buffer.
fn centred_average_into(values: &[f64], radius: usize, prefix: &mut [f64], out: &mut [f64]) {
    let count = values.len();
    if count == 0 {
        return;
    }
    let effective = radius.min(count.saturating_sub(1));
    prefix[0] = 0.0;
    for index in 0..count {
        prefix[index + 1] = prefix[index] + values[index];
    }
    for index in 0..count {
        let low = index.saturating_sub(effective);
        let high = index.saturating_add(effective).min(count - 1) + 1;
        out[index] = (prefix[high] - prefix[low]) / (high - low) as f64;
    }
}

/// The mean of every window of `2 * radius + 1` values centred on an index,
/// clamping at the ends of the run.
#[cfg(test)]
fn centred_average(values: &[f64], radius: usize) -> Vec<f64> {
    let count = values.len();
    if count == 0 {
        return Vec::new();
    }
    let mut prefix = vec![0.0; count + 1];
    let mut out = vec![0.0; count];
    centred_average_into(values, radius, &mut prefix, &mut out);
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
#[inline]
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

/// Read-only view over a caller's pixel buffer in its native representation,
/// avoiding full-frame pixel-conversion copies.
#[derive(Clone, Copy)]
enum PlaneRef<'a> {
    Pixels(&'a [Pixel]),
    Bytes { data: &'a [u8], bgra: bool },
    Samples(&'a [crate::video_filters::Sample16]),
}

impl<'a> PlaneRef<'a> {
    #[inline]
    fn read_pixel(&self, index: usize) -> Pixel {
        match *self {
            PlaneRef::Pixels(slice) => slice[index],
            PlaneRef::Bytes { data, bgra } => {
                let at = index * 4;
                let (r, g, b) = if bgra {
                    (data[at + 2], data[at + 1], data[at])
                } else {
                    (data[at], data[at + 1], data[at + 2])
                };
                Pixel {
                    r: f64::from(r) / 255.0,
                    g: f64::from(g) / 255.0,
                    b: f64::from(b) / 255.0,
                    a: f64::from(data[at + 3]) / 255.0,
                }
            }
            PlaneRef::Samples(slice) => {
                let sample = slice[index];
                Pixel {
                    r: f64::from(sample.r) / 65535.0,
                    g: f64::from(sample.g) / 65535.0,
                    b: f64::from(sample.b) / 65535.0,
                    a: f64::from(sample.a) / 65535.0,
                }
            }
        }
    }

    fn subslice(self, start_pixel: usize, pixel_count: usize) -> Self {
        match self {
            PlaneRef::Pixels(slice) => {
                PlaneRef::Pixels(&slice[start_pixel..start_pixel + pixel_count])
            }
            PlaneRef::Bytes { data, bgra } => PlaneRef::Bytes {
                data: &data[start_pixel * 4..(start_pixel + pixel_count) * 4],
                bgra,
            },
            PlaneRef::Samples(slice) => {
                PlaneRef::Samples(&slice[start_pixel..start_pixel + pixel_count])
            }
        }
    }
}

/// Mutable view over a caller's pixel buffer in its native representation,
/// supporting safe disjoint row-band splitting without intermediate frame copies.
enum PlaneMut<'a> {
    Pixels(&'a mut [Pixel]),
    Bytes { data: &'a mut [u8], bgra: bool },
    Samples(&'a mut [crate::video_filters::Sample16]),
}

impl<'a> PlaneMut<'a> {
    fn pixel_len(&self) -> usize {
        match self {
            PlaneMut::Pixels(slice) => slice.len(),
            PlaneMut::Bytes { data, .. } => data.len() / 4,
            PlaneMut::Samples(slice) => slice.len(),
        }
    }

    fn as_ref(&self) -> PlaneRef<'_> {
        match self {
            PlaneMut::Pixels(slice) => PlaneRef::Pixels(slice),
            PlaneMut::Bytes { data, bgra } => PlaneRef::Bytes { data, bgra: *bgra },
            PlaneMut::Samples(slice) => PlaneRef::Samples(slice),
        }
    }

    #[inline]
    fn read_pixel(&self, index: usize) -> Pixel {
        self.as_ref().read_pixel(index)
    }

    #[inline]
    fn write_pixel(&mut self, index: usize, pixel: Pixel) {
        match self {
            PlaneMut::Pixels(slice) => slice[index] = pixel,
            PlaneMut::Bytes { data, bgra } => {
                let at = index * 4;
                let (first, second, third) = if *bgra {
                    (pixel.b, pixel.g, pixel.r)
                } else {
                    (pixel.r, pixel.g, pixel.b)
                };
                data[at] = (first * 255.0).round().clamp(0.0, 255.0) as u8;
                data[at + 1] = (second * 255.0).round().clamp(0.0, 255.0) as u8;
                data[at + 2] = (third * 255.0).round().clamp(0.0, 255.0) as u8;
                data[at + 3] = (pixel.a * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            PlaneMut::Samples(slice) => {
                slice[index] = crate::video_filters::Sample16 {
                    r: (pixel.r * 65535.0).round().clamp(0.0, 65535.0) as u16,
                    g: (pixel.g * 65535.0).round().clamp(0.0, 65535.0) as u16,
                    b: (pixel.b * 65535.0).round().clamp(0.0, 65535.0) as u16,
                    a: (pixel.a * 65535.0).round().clamp(0.0, 65535.0) as u16,
                };
            }
        }
    }

    fn split_at_pixel(self, mid_pixel: usize) -> (Self, Self) {
        match self {
            PlaneMut::Pixels(slice) => {
                let (left, right) = slice.split_at_mut(mid_pixel);
                (PlaneMut::Pixels(left), PlaneMut::Pixels(right))
            }
            PlaneMut::Bytes { data, bgra } => {
                let (left, right) = data.split_at_mut(mid_pixel * 4);
                (
                    PlaneMut::Bytes { data: left, bgra },
                    PlaneMut::Bytes { data: right, bgra },
                )
            }
            PlaneMut::Samples(slice) => {
                let (left, right) = slice.split_at_mut(mid_pixel);
                (PlaneMut::Samples(left), PlaneMut::Samples(right))
            }
        }
    }

    fn subslice_mut(&mut self, start_pixel: usize, pixel_count: usize) -> PlaneMut<'_> {
        match self {
            PlaneMut::Pixels(slice) => {
                PlaneMut::Pixels(&mut slice[start_pixel..start_pixel + pixel_count])
            }
            PlaneMut::Bytes { data, bgra } => PlaneMut::Bytes {
                data: &mut data[start_pixel * 4..(start_pixel + pixel_count) * 4],
                bgra: *bgra,
            },
            PlaneMut::Samples(slice) => {
                PlaneMut::Samples(&mut slice[start_pixel..start_pixel + pixel_count])
            }
        }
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

/// Partition a mutable pixel plane of `height` rows (each `width` pixels) into
/// `bands` balanced, non-empty disjoint mutable bands.
fn split_plane_bands_mut<'a>(
    mut plane: PlaneMut<'a>,
    width: usize,
    height: usize,
    bands: usize,
) -> Vec<PlaneMut<'a>> {
    let bands = bands.clamp(1, height.max(1));
    let base = height / bands;
    let extra = height % bands;
    let mut out = Vec::with_capacity(bands);
    for i in 0..bands {
        let rows = base + usize::from(i < extra);
        let (head, tail) = plane.split_at_pixel(rows * width);
        out.push(head);
        plane = tail;
    }
    out
}

/// Measure one pixel against every key colour, returning the matte level and
/// the full-width `usize` index of the nearest key colour (never truncated).
#[inline]
fn measure_pixel(
    pixel: &Pixel,
    keys: &[KeyColor],
    space: KeySpace,
    similarity: f64,
    smoothness: f64,
    invert: bool,
    clip_black: f64,
    clip_white: f64,
    shadow: f64,
    highlight: f64,
) -> (f64, usize) {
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
    (level, best)
}

/// Find the full-width `usize` index of the nearest key colour for one pixel.
#[inline]
fn nearest_key_index(pixel: &Pixel, keys: &[KeyColor], space: KeySpace) -> usize {
    if keys.len() <= 1 {
        return 0;
    }
    let mut best = 0usize;
    let mut best_distance = f64::MAX;
    for (position, key) in keys.iter().enumerate() {
        let value = distance(space, pixel, key);
        if value < best_distance {
            best_distance = value;
            best = position;
        }
    }
    best
}

/// Apply one matte level and nearest key index to one pixel in place.
#[inline]
fn apply_pixel(
    pixel: &mut Pixel,
    level: f64,
    nearest_key: usize,
    keys: &[KeyColor],
    spill_mode: SpillMode,
    spill_strength: f64,
    preview: MattePreview,
    measurement: &mut Measurement,
) {
    let mut corrected = false;
    if spill_strength > 0.0 && spill_mode != SpillMode::None {
        let channel = match spill_mode {
            SpillMode::Auto => keys[nearest_key].dominant(),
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
    measure(measurement, level);
}

/// Key one disjoint band directly in place with zero per-pixel heap buffers
/// when no spatial matte filter (choke or feather) is active.
fn key_direct_slice(mut band: PlaneMut<'_>, settings: &Settings) -> Measurement {
    let keys: &[KeyColor] = &settings.keys;
    let space = settings.space;
    let similarity = f64::from(settings.similarity);
    let smoothness = f64::from(settings.smoothness);
    let invert = settings.invert;
    let clip_black = f64::from(settings.clip_black);
    let clip_white = f64::from(settings.clip_white);
    let shadow = f64::from(settings.shadow);
    let highlight = f64::from(settings.highlight);
    let spill_mode = settings.spill.mode;
    let spill_strength = f64::from(settings.spill.strength);
    let preview = settings.preview;
    let len = band.pixel_len();
    let mut measurement = Measurement::default();
    for index in 0..len {
        let mut pixel = band.read_pixel(index);
        let (level, best) = measure_pixel(
            &pixel, keys, space, similarity, smoothness, invert, clip_black, clip_white, shadow,
            highlight,
        );
        apply_pixel(
            &mut pixel,
            level,
            best,
            keys,
            spill_mode,
            spill_strength,
            preview,
            &mut measurement,
        );
        band.write_pixel(index, pixel);
    }
    measurement
}

/// Run the zero-buffer streaming pass across disjoint parallel bands.
fn key_direct_bands(
    plane: PlaneMut<'_>,
    width: usize,
    height: usize,
    bands: usize,
    settings: &Settings,
) -> Measurement {
    let bands = bands.clamp(1, height.max(1));
    if bands == 1 {
        return key_direct_slice(plane, settings);
    }
    let plane_bands = split_plane_bands_mut(plane, width, height, bands);
    let mut parts = Vec::with_capacity(bands);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bands);
        for band in plane_bands {
            handles.push(scope.spawn(move || key_direct_slice(band, settings)));
        }
        for handle in handles {
            parts.push(
                handle
                    .join()
                    .unwrap_or_else(|_| panic!("a keying worker died on a {height} row picture")),
            );
        }
    });
    let mut total = Measurement::default();
    for part in &parts {
        total.merge(part);
    }
    total
}

/// Apply a constant scalar matte level across the picture in place with zero
/// per-pixel heap buffers (used when choke or feather radius spans the full
/// picture extent).
fn key_constant_level_bands(
    plane: PlaneMut<'_>,
    width: usize,
    height: usize,
    bands: usize,
    level: f64,
    settings: &Settings,
) -> Measurement {
    let keys: &[KeyColor] = &settings.keys;
    let space = settings.space;
    let spill_mode = settings.spill.mode;
    let spill_strength = f64::from(settings.spill.strength);
    let preview = settings.preview;
    let need_nearest = spill_strength > 0.0 && spill_mode == SpillMode::Auto && keys.len() > 1;
    let run_band = |mut band: PlaneMut<'_>| -> Measurement {
        let len = band.pixel_len();
        let mut measurement = Measurement::default();
        for index in 0..len {
            let mut pixel = band.read_pixel(index);
            let best = if need_nearest {
                nearest_key_index(&pixel, keys, space)
            } else {
                0
            };
            apply_pixel(
                &mut pixel,
                level,
                best,
                keys,
                spill_mode,
                spill_strength,
                preview,
                &mut measurement,
            );
            band.write_pixel(index, pixel);
        }
        measurement
    };
    let bands = bands.clamp(1, height.max(1));
    if bands == 1 {
        return run_band(plane);
    }
    let plane_bands = split_plane_bands_mut(plane, width, height, bands);
    let mut parts = Vec::with_capacity(bands);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bands);
        for band in plane_bands {
            handles.push(scope.spawn(move || run_band(band)));
        }
        for handle in handles {
            parts.push(
                handle
                    .join()
                    .unwrap_or_else(|_| panic!("a keying worker died on a {height} row picture")),
            );
        }
    });
    let mut total = Measurement::default();
    for part in &parts {
        total.merge(part);
    }
    total
}

/// Compute the global minimum raw matte across the entire frame in O(1) heap.
fn global_matte_min(
    plane: PlaneRef<'_>,
    width: usize,
    height: usize,
    bands: usize,
    settings: &Settings,
) -> f64 {
    let keys: &[KeyColor] = &settings.keys;
    let space = settings.space;
    let similarity = f64::from(settings.similarity);
    let smoothness = f64::from(settings.smoothness);
    let invert = settings.invert;
    let clip_black = f64::from(settings.clip_black);
    let clip_white = f64::from(settings.clip_white);
    let shadow = f64::from(settings.shadow);
    let highlight = f64::from(settings.highlight);
    let scan = |sub: PlaneRef<'_>, len: usize| -> f64 {
        let mut best = f64::INFINITY;
        for i in 0..len {
            let px = sub.read_pixel(i);
            let (level, _) = measure_pixel(
                &px, keys, space, similarity, smoothness, invert, clip_black, clip_white, shadow,
                highlight,
            );
            best = best.min(level);
        }
        best
    };
    let bands = bands.clamp(1, height.max(1));
    if bands == 1 {
        return scan(plane, width * height);
    }
    let base = height / bands;
    let extra = height % bands;
    let mut mins = Vec::with_capacity(bands);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bands);
        let mut row = 0usize;
        for i in 0..bands {
            let rows = base + usize::from(i < extra);
            let sub = plane.subslice(row * width, rows * width);
            row += rows;
            handles.push(scope.spawn(move || scan(sub, rows * width)));
        }
        for handle in handles {
            mins.push(
                handle
                    .join()
                    .unwrap_or_else(|_| panic!("a keying worker died on a {height} row picture")),
            );
        }
    });
    mins.into_iter().fold(f64::INFINITY, f64::min)
}

/// Compute the global mean raw matte across the entire frame in O(1) heap.
fn global_matte_mean(
    plane: PlaneRef<'_>,
    width: usize,
    height: usize,
    bands: usize,
    settings: &Settings,
) -> f64 {
    let keys: &[KeyColor] = &settings.keys;
    let space = settings.space;
    let similarity = f64::from(settings.similarity);
    let smoothness = f64::from(settings.smoothness);
    let invert = settings.invert;
    let clip_black = f64::from(settings.clip_black);
    let clip_white = f64::from(settings.clip_white);
    let shadow = f64::from(settings.shadow);
    let highlight = f64::from(settings.highlight);
    let scan = |sub: PlaneRef<'_>, rows: usize| -> f64 {
        let mut sum_of_row_means = 0.0;
        for r in 0..rows {
            let mut row_sum = 0.0;
            let row_base = r * width;
            for x in 0..width {
                let px = sub.read_pixel(row_base + x);
                let (level, _) = measure_pixel(
                    &px, keys, space, similarity, smoothness, invert, clip_black, clip_white,
                    shadow, highlight,
                );
                row_sum += level;
            }
            sum_of_row_means += row_sum / width as f64;
        }
        sum_of_row_means
    };
    let bands = bands.clamp(1, height.max(1));
    let total_row_means =
        if bands == 1 {
            scan(plane, height)
        } else {
            let base = height / bands;
            let extra = height % bands;
            let mut sums = Vec::with_capacity(bands);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(bands);
                let mut row = 0usize;
                for i in 0..bands {
                    let rows = base + usize::from(i < extra);
                    let sub = plane.subslice(row * width, rows * width);
                    row += rows;
                    handles.push(scope.spawn(move || scan(sub, rows)));
                }
                for handle in handles {
                    sums.push(handle.join().unwrap_or_else(|_| {
                        panic!("a keying worker died on a {height} row picture")
                    }));
                }
            });
            sums.into_iter().sum()
        };
    (total_row_means / height as f64).clamp(0.0, 1.0)
}

/// Measure one row of raw matte values from `plane` into `out_row`.
fn measure_row_into(
    plane: PlaneRef<'_>,
    row: usize,
    width: usize,
    settings: &Settings,
    out_row: &mut [f64],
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
    let base = row * width;
    for x in 0..width {
        let px = plane.read_pixel(base + x);
        let (level, _) = measure_pixel(
            &px, keys, space, similarity, smoothness, invert, clip_black, clip_white, shadow,
            highlight,
        );
        out_row[x] = level;
    }
}

/// Vertical erosion for one row `y` from the rolling horizontal-choke ring buffer.
fn vertical_choke_row(
    y: usize,
    width: usize,
    height: usize,
    radius: usize,
    share: f64,
    hc_cap: usize,
    hc_ring: &[f64],
    hc_ring_hi: &[f64],
    out_row: &mut [f64],
) {
    let low1 = y.saturating_sub(radius);
    let high1 = y.saturating_add(radius).min(height - 1);
    let first_slot = (low1 % hc_cap) * width;
    out_row.copy_from_slice(&hc_ring[first_slot..first_slot + width]);
    for r in (low1 + 1)..=high1 {
        let slot = (r % hc_cap) * width;
        let src = &hc_ring[slot..slot + width];
        for (dst, &val) in out_row.iter_mut().zip(src.iter()) {
            if val < *dst {
                *dst = val;
            }
        }
    }
    if share > 0.0 {
        let r2 = radius.saturating_add(1);
        let low2 = y.saturating_sub(r2);
        let high2 = y.saturating_add(r2).min(height - 1);
        for x in 0..width {
            let mut m2 = f64::INFINITY;
            for r in low2..=high2 {
                let val = hc_ring_hi[(r % hc_cap) * width + x];
                if val < m2 {
                    m2 = val;
                }
            }
            out_row[x] += (m2 - out_row[x]) * share;
        }
    }
}

/// Vertical average across output rows `[y0..y1)` from the rolling
/// horizontal-feather ring buffer using a single running column-sum scratch row.
fn vertical_feather_rows(
    y0: usize,
    y1: usize,
    width: usize,
    height: usize,
    radius: usize,
    share: f64,
    hf_cap: usize,
    hf_ring: &[f64],
    hf_ring_hi: &[f64],
    col_sum: &mut [f64],
    col_sum_hi: &mut [f64],
    out_strip: &mut [f64],
) {
    if y0 >= y1 {
        return;
    }
    let mut prev_low1 = y0.saturating_sub(radius);
    let mut prev_high1 = y0.saturating_add(radius).min(height - 1);
    col_sum.fill(0.0);
    for r in prev_low1..=prev_high1 {
        let slot = (r % hf_cap) * width;
        for (acc, &val) in col_sum.iter_mut().zip(&hf_ring[slot..slot + width]) {
            *acc += val;
        }
    }
    let r2 = radius.saturating_add(1);
    let mut prev_low2 = y0.saturating_sub(r2);
    let mut prev_high2 = y0.saturating_add(r2).min(height - 1);
    if share > 0.0 {
        col_sum_hi.fill(0.0);
        for r in prev_low2..=prev_high2 {
            let slot = (r % hf_cap) * width;
            for (acc, &val) in col_sum_hi.iter_mut().zip(&hf_ring_hi[slot..slot + width]) {
                *acc += val;
            }
        }
    }
    for (local_y, y) in (y0..y1).enumerate() {
        let low1 = y.saturating_sub(radius);
        let high1 = y.saturating_add(radius).min(height - 1);
        if local_y > 0 {
            if low1 > prev_low1 {
                let slot = (prev_low1 % hf_cap) * width;
                for (acc, &val) in col_sum.iter_mut().zip(&hf_ring[slot..slot + width]) {
                    *acc -= val;
                }
            }
            if high1 > prev_high1 {
                let slot = (high1 % hf_cap) * width;
                for (acc, &val) in col_sum.iter_mut().zip(&hf_ring[slot..slot + width]) {
                    *acc += val;
                }
            }
            prev_low1 = low1;
            prev_high1 = high1;
        }
        let inv1 = 1.0 / (high1 - low1 + 1) as f64;
        let out_row = &mut out_strip[local_y * width..(local_y + 1) * width];
        if share > 0.0 {
            let low2 = y.saturating_sub(r2);
            let high2 = y.saturating_add(r2).min(height - 1);
            if local_y > 0 {
                if low2 > prev_low2 {
                    let slot = (prev_low2 % hf_cap) * width;
                    for (acc, &val) in col_sum_hi.iter_mut().zip(&hf_ring_hi[slot..slot + width]) {
                        *acc -= val;
                    }
                }
                if high2 > prev_high2 {
                    let slot = (high2 % hf_cap) * width;
                    for (acc, &val) in col_sum_hi.iter_mut().zip(&hf_ring_hi[slot..slot + width]) {
                        *acc += val;
                    }
                }
                prev_low2 = low2;
                prev_high2 = high2;
            }
            let inv2 = 1.0 / (high2 - low2 + 1) as f64;
            for x in 0..width {
                let v1 = (col_sum[x] * inv1).clamp(0.0, 1.0);
                let v2 = (col_sum_hi[x] * inv2).clamp(0.0, 1.0);
                out_row[x] = (v1 + (v2 - v1) * share).clamp(0.0, 1.0);
            }
        } else {
            for x in 0..width {
                out_row[x] = (col_sum[x] * inv1).clamp(0.0, 1.0);
            }
        }
    }
}

/// Apply one matte strip (and optional `usize` nearest-key strip) to one
/// disjoint strip of pixels across parallel bands.
fn apply_strip_bands(
    plane: PlaneMut<'_>,
    matte: &[f64],
    nearest: Option<&[usize]>,
    width: usize,
    strip_rows: usize,
    bands: usize,
    settings: &Settings,
) -> Measurement {
    let keys: &[KeyColor] = &settings.keys;
    let spill_mode = settings.spill.mode;
    let spill_strength = f64::from(settings.spill.strength);
    let preview = settings.preview;
    let run_band = |mut band: PlaneMut<'_>, matte_band: &[f64], nearest_band: Option<&[usize]>| {
        let mut measurement = Measurement::default();
        let len = band.pixel_len();
        for index in 0..len {
            let mut pixel = band.read_pixel(index);
            let nearest_key = nearest_band.map_or(0, |slice| slice[index]);
            apply_pixel(
                &mut pixel,
                matte_band[index],
                nearest_key,
                keys,
                spill_mode,
                spill_strength,
                preview,
                &mut measurement,
            );
            band.write_pixel(index, pixel);
        }
        measurement
    };
    let bands = bands.clamp(1, strip_rows.max(1));
    if bands == 1 {
        return run_band(plane, matte, nearest);
    }
    let plane_bands = split_plane_bands_mut(plane, width, strip_rows, bands);
    let matte_bands = split_bands(matte, width, strip_rows, bands);
    let nearest_bands: Vec<Option<&[usize]>> = match nearest {
        Some(slice) => split_bands(slice, width, strip_rows, bands)
            .into_iter()
            .map(Some)
            .collect(),
        None => vec![None; bands],
    };
    let mut parts = Vec::with_capacity(bands);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bands);
        for ((band, matte_band), nearest_band) in
            plane_bands.into_iter().zip(matte_bands).zip(nearest_bands)
        {
            handles.push(scope.spawn(move || run_band(band, matte_band, nearest_band)));
        }
        for handle in handles {
            parts.push(
                handle
                    .join()
                    .unwrap_or_else(|_| panic!("a keying worker died on a {strip_rows} row strip")),
            );
        }
    });
    let mut total = Measurement::default();
    for part in &parts {
        total.merge(part);
    }
    total
}

/// Available host memory headroom in bytes under `policy` and the shared
/// residency ledger. Returns `UNBOUNDED_CEILING` in YOLO mode.
fn available_host_budget(policy: &crate::memory_budget::BudgetPolicy) -> u64 {
    if policy.mode.is_yolo() {
        return crate::memory_budget::UNBOUNDED_CEILING;
    }
    let ledger_headroom = crate::memory_budget::shared_ledger()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .headroom_system();
    let live = crate::memory_budget::shared_config().to_policy(policy.capacity);
    let mut limit = policy
        .system_ceiling()
        .min(live.system_ceiling())
        .min(ledger_headroom);
    if policy.capacity.system_available != 0 {
        limit = limit.min(policy.capacity.system_available);
    }
    limit
}

/// Exact working-memory plan for one tiled spatial choke/feather pass.
struct SpatialPlan {
    strip_h: usize,
    hc_cap: usize,
    hf_cap: usize,
    bytes: u64,
}

fn spatial_working_bytes(
    width: usize,
    height: usize,
    strip_h: usize,
    has_choke: bool,
    choke_halo: usize,
    choke_share: f64,
    has_feather: bool,
    feather_halo: usize,
    feather_share: f64,
    need_nearest: bool,
) -> R<SpatialPlan> {
    let f64_sz = std::mem::size_of::<f64>();
    let usize_sz = std::mem::size_of::<usize>();
    let hc_cap = if has_choke {
        height.min(strip_h.saturating_add(choke_halo.saturating_mul(2)))
    } else {
        0
    };
    let hf_cap = if has_feather {
        height.min(strip_h.saturating_add(feather_halo.saturating_mul(2)))
    } else {
        0
    };
    let choke_planes = if !has_choke {
        0usize
    } else if choke_share > 0.0 {
        2usize
    } else {
        1usize
    };
    let feather_planes = if !has_feather {
        0usize
    } else if feather_share > 0.0 {
        2usize
    } else {
        1usize
    };
    let hc_elems = choke_planes
        .checked_mul(hc_cap)
        .and_then(|n| n.checked_mul(width))
        .ok_or("Chroma key choke ring buffer size overflows")?;
    let hf_elems = feather_planes
        .checked_mul(hf_cap)
        .and_then(|n| n.checked_mul(width))
        .ok_or("Chroma key feather ring buffer size overflows")?;
    let matte_strip_elems = strip_h
        .checked_mul(width)
        .ok_or("Chroma key matte strip size overflows")?;
    let raw_row_elems = width;
    let m1_row_elems = if has_choke && has_feather { width } else { 0 };
    let extremes_f64_elems = if has_choke {
        width
            .checked_mul(3)
            .ok_or("Chroma key choke scratch size overflows")?
    } else {
        0
    };
    let extremes_usize_elems = if has_choke { width } else { 0 };
    let feather_prefix_elems = if has_feather {
        width
            .checked_add(1)
            .ok_or("Chroma key feather prefix size overflows")?
    } else {
        0
    };
    let col_sum_elems = if has_feather {
        feather_planes
            .checked_mul(width)
            .ok_or("Chroma key feather column sum size overflows")?
    } else {
        0
    };
    let total_f64_elems = hc_elems
        .checked_add(hf_elems)
        .and_then(|n| n.checked_add(matte_strip_elems))
        .and_then(|n| n.checked_add(raw_row_elems))
        .and_then(|n| n.checked_add(m1_row_elems))
        .and_then(|n| n.checked_add(extremes_f64_elems))
        .and_then(|n| n.checked_add(feather_prefix_elems))
        .and_then(|n| n.checked_add(col_sum_elems))
        .ok_or("Chroma key working buffer count overflows")?;
    let nearest_elems = if need_nearest {
        strip_h
            .checked_mul(width)
            .ok_or("Chroma key nearest index strip size overflows")?
    } else {
        0
    };
    let total_usize_elems = extremes_usize_elems
        .checked_add(nearest_elems)
        .ok_or("Chroma key index buffer count overflows")?;
    let f64_bytes = total_f64_elems
        .checked_mul(f64_sz)
        .ok_or("Chroma key byte size overflows")?;
    let usize_bytes = total_usize_elems
        .checked_mul(usize_sz)
        .ok_or("Chroma key index byte size overflows")?;
    let total_bytes = f64_bytes
        .checked_add(usize_bytes)
        .and_then(|n| u64::try_from(n).ok())
        .ok_or("Chroma key working memory exceeds addressable range")?;
    Ok(SpatialPlan {
        strip_h,
        hc_cap,
        hf_cap,
        bytes: total_bytes,
    })
}

/// Stream spatial choke and/or feather matte filtering in memory-budgeted row
/// strips, reserving all working buffers under `policy` before allocation.
fn key_spatial_tiled(
    mut plane: PlaneMut<'_>,
    width: usize,
    height: usize,
    bands: usize,
    settings: &Settings,
    policy: &crate::memory_budget::BudgetPolicy,
    has_choke: bool,
    choke_r: usize,
    choke_share: f64,
    has_feather: bool,
    feather_r: usize,
    feather_share: f64,
) -> R<Measurement> {
    let choke_halo = if has_choke {
        choke_r.saturating_add(usize::from(choke_share > 0.0))
    } else {
        0
    };
    let feather_halo = if has_feather {
        feather_r.saturating_add(usize::from(feather_share > 0.0))
    } else {
        0
    };
    let need_nearest = f64::from(settings.spill.strength) > 0.0
        && settings.spill.mode == SpillMode::Auto
        && settings.keys.len() > 1;

    let plan_for = |strip_h: usize| {
        spatial_working_bytes(
            width,
            height,
            strip_h,
            has_choke,
            choke_halo,
            choke_share,
            has_feather,
            feather_halo,
            feather_share,
            need_nearest,
        )
    };

    // Choose the largest strip height that fits the active resource policy.
    // YOLO lifts software caps and runs the full frame height without tiling
    // down; Standard and Performance tile down to fit the memory ceiling and
    // return a scoped error if even a single-row tile exceeds the policy.
    let mut chosen_strip = if policy.mode.is_yolo() {
        height
    } else {
        let budget = available_host_budget(policy);
        let min_plan = plan_for(1)?;
        if min_plan.bytes > budget {
            // Let `reserve_dispatch` produce the canonical policy refusal so
            // ledger accounting and error text stay authoritative.
            let _ = crate::memory_budget::reserve_dispatch(policy, min_plan.bytes, None).map_err(
                |err| {
                    format!(
                        "Chroma key spatial matte buffers require at least {} bytes under the {} memory policy: {err}",
                        min_plan.bytes,
                        policy.mode.label()
                    )
                },
            )?;
            // If headroom raced upward just before reservation, still proceed
            // safely with strip height 1.
            1
        } else {
            let mut low = 1usize;
            let mut high = height;
            let mut best = 1usize;
            while low <= high {
                let mid = low + (high - low) / 2;
                let candidate = plan_for(mid)?;
                if candidate.bytes <= budget {
                    best = mid;
                    low = mid.saturating_add(1);
                } else {
                    high = mid.saturating_sub(1);
                }
            }
            best
        }
    };

    // Reserve working memory BEFORE allocating any buffer; under concurrent
    // memory pressure, halve the strip height down to 1 before refusing.
    let (plan, _lease) = loop {
        let candidate = plan_for(chosen_strip)?;
        match crate::memory_budget::reserve_dispatch(policy, candidate.bytes, None) {
            Ok(lease) => break (candidate, lease),
            Err(err) => {
                if chosen_strip > 1 {
                    chosen_strip = (chosen_strip / 2).max(1);
                } else {
                    return Err(format!(
                        "Chroma key spatial matte buffers require at least {} bytes under the {} memory policy: {err}",
                        candidate.bytes,
                        policy.mode.label()
                    ));
                }
            }
        }
    };

    let strip_h = plan.strip_h;
    let hc_cap = plan.hc_cap;
    let hf_cap = plan.hf_cap;

    let mut hc_ring = if has_choke {
        try_vec_zeroed(hc_cap * width, 0.0, "choke ring buffer")?
    } else {
        Vec::new()
    };
    let mut hc_ring_hi = if has_choke && choke_share > 0.0 {
        try_vec_zeroed(hc_cap * width, 0.0, "fractional choke ring buffer")?
    } else {
        Vec::new()
    };
    let mut hf_ring = if has_feather {
        try_vec_zeroed(hf_cap * width, 0.0, "feather ring buffer")?
    } else {
        Vec::new()
    };
    let mut hf_ring_hi = if has_feather && feather_share > 0.0 {
        try_vec_zeroed(hf_cap * width, 0.0, "fractional feather ring buffer")?
    } else {
        Vec::new()
    };
    let mut matte_strip = try_vec_zeroed(strip_h * width, 0.0, "matte strip buffer")?;
    let mut nearest_strip = if need_nearest {
        try_vec_zeroed(strip_h * width, 0usize, "nearest key index strip")?
    } else {
        Vec::new()
    };
    let mut raw_row = try_vec_zeroed(width, 0.0, "raw matte row")?;
    let mut m1_row = if has_choke && has_feather {
        try_vec_zeroed(width, 0.0, "choked matte row")?
    } else {
        Vec::new()
    };
    let mut extremes = if has_choke {
        Some(ExtremesScratch::try_new(width)?)
    } else {
        None
    };
    let mut feather_prefix = if has_feather {
        try_vec_zeroed(width + 1, 0.0, "feather prefix row")?
    } else {
        Vec::new()
    };
    let mut col_sum = if has_feather {
        try_vec_zeroed(width, 0.0, "feather column sum")?
    } else {
        Vec::new()
    };
    let mut col_sum_hi = if has_feather && feather_share > 0.0 {
        try_vec_zeroed(width, 0.0, "fractional feather column sum")?
    } else {
        Vec::new()
    };

    let mut hc_produced = 0usize;
    let mut hf_produced = 0usize;
    let mut total = Measurement::default();

    let mut y0 = 0usize;
    while y0 < height {
        let y1 = y0.saturating_add(strip_h).min(height);
        let rows = y1 - y0;
        let strip_pixels = rows * width;

        {
            let src = plane.as_ref();
            if has_feather {
                let hf_target = y1.saturating_add(feather_halo).min(height);
                while hf_produced < hf_target {
                    let r = hf_produced;
                    let feather_input: &[f64] = if has_choke {
                        let hc_target = r.saturating_add(1).saturating_add(choke_halo).min(height);
                        while hc_produced < hc_target {
                            let s = hc_produced;
                            measure_row_into(src, s, width, settings, &mut raw_row);
                            let slot = (s % hc_cap) * width;
                            let scratch = extremes.as_mut().expect("choke scratch");
                            scratch.centred_extremes_into(
                                &raw_row,
                                choke_r,
                                true,
                                &mut hc_ring[slot..slot + width],
                            );
                            if choke_share > 0.0 {
                                scratch.centred_extremes_into(
                                    &raw_row,
                                    choke_r.saturating_add(1),
                                    true,
                                    &mut hc_ring_hi[slot..slot + width],
                                );
                            }
                            hc_produced += 1;
                        }
                        vertical_choke_row(
                            r,
                            width,
                            height,
                            choke_r,
                            choke_share,
                            hc_cap,
                            &hc_ring,
                            &hc_ring_hi,
                            &mut m1_row,
                        );
                        &m1_row
                    } else {
                        measure_row_into(src, r, width, settings, &mut raw_row);
                        &raw_row
                    };
                    let slot = (r % hf_cap) * width;
                    centred_average_into(
                        feather_input,
                        feather_r,
                        &mut feather_prefix,
                        &mut hf_ring[slot..slot + width],
                    );
                    if feather_share > 0.0 {
                        centred_average_into(
                            feather_input,
                            feather_r.saturating_add(1),
                            &mut feather_prefix,
                            &mut hf_ring_hi[slot..slot + width],
                        );
                    }
                    hf_produced += 1;
                }
                vertical_feather_rows(
                    y0,
                    y1,
                    width,
                    height,
                    feather_r,
                    feather_share,
                    hf_cap,
                    &hf_ring,
                    &hf_ring_hi,
                    &mut col_sum,
                    &mut col_sum_hi,
                    &mut matte_strip[..strip_pixels],
                );
            } else {
                let hc_target = y1.saturating_add(choke_halo).min(height);
                while hc_produced < hc_target {
                    let s = hc_produced;
                    measure_row_into(src, s, width, settings, &mut raw_row);
                    let slot = (s % hc_cap) * width;
                    let scratch = extremes.as_mut().expect("choke scratch");
                    scratch.centred_extremes_into(
                        &raw_row,
                        choke_r,
                        true,
                        &mut hc_ring[slot..slot + width],
                    );
                    if choke_share > 0.0 {
                        scratch.centred_extremes_into(
                            &raw_row,
                            choke_r.saturating_add(1),
                            true,
                            &mut hc_ring_hi[slot..slot + width],
                        );
                    }
                    hc_produced += 1;
                }
                for (local_y, y) in (y0..y1).enumerate() {
                    vertical_choke_row(
                        y,
                        width,
                        height,
                        choke_r,
                        choke_share,
                        hc_cap,
                        &hc_ring,
                        &hc_ring_hi,
                        &mut matte_strip[local_y * width..(local_y + 1) * width],
                    );
                }
            }

            if need_nearest {
                let keys = &settings.keys;
                let space = settings.space;
                let base = y0 * width;
                for i in 0..strip_pixels {
                    let px = src.read_pixel(base + i);
                    nearest_strip[i] = nearest_key_index(&px, keys, space);
                }
            }
        }

        let strip_plane = plane.subslice_mut(y0 * width, strip_pixels);
        let part = apply_strip_bands(
            strip_plane,
            &matte_strip[..strip_pixels],
            if need_nearest {
                Some(&nearest_strip[..strip_pixels])
            } else {
                None
            },
            width,
            rows,
            bands,
            settings,
        );
        total.merge(&part);
        y0 = y1;
    }

    Ok(total)
}

/// Core memory-budgeted keying entry point over any native pixel plane.
fn key_plane(
    plane: PlaneMut<'_>,
    width: usize,
    height: usize,
    settings: &Settings,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<KeyReport> {
    let started = Instant::now();
    let count = plane.pixel_len();
    let key = settings
        .keys
        .first()
        .copied()
        .unwrap_or(KeyColor { r: 0, g: 0, b: 0 });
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
        error: None,
    };
    if width.checked_mul(height) != Some(count) {
        return Err(format!(
            "Chroma key pixel buffer length {count} does not match {}x{}",
            width, height
        ));
    }
    if !settings.enabled {
        report.elapsed_ms = started.elapsed().as_millis();
        return Ok(report);
    }
    settings.validate()?;
    if count == 0 || width == 0 || height == 0 {
        report.elapsed_ms = started.elapsed().as_millis();
        return Ok(report);
    }

    let bands = effective_workers(height, settings.workers, policy);
    report.workers = bands;

    let max_extent = width.max(height);
    let (choke_r, choke_share) = if settings.choke > 0.0 {
        effective_radius(settings.choke, max_extent)
    } else {
        (0, 0.0)
    };
    let (feather_r, feather_share) = if settings.feather > 0.0 {
        effective_radius(settings.feather, max_extent)
    } else {
        (0, 0.0)
    };
    let has_choke = settings.choke > 0.0 && (choke_r > 0 || choke_share > 0.0);
    let has_feather = settings.feather > 0.0 && (feather_r > 0 || feather_share > 0.0);

    let full_span = max_extent.saturating_sub(1);
    let measurement = if !has_choke && !has_feather {
        key_direct_bands(plane, width, height, bands, settings)
    } else if has_choke && choke_r >= full_span && choke_share == 0.0 {
        let constant = global_matte_min(plane.as_ref(), width, height, bands, settings);
        key_constant_level_bands(plane, width, height, bands, constant, settings)
    } else if !has_choke && has_feather && feather_r >= full_span && feather_share == 0.0 {
        let constant = global_matte_mean(plane.as_ref(), width, height, bands, settings);
        key_constant_level_bands(plane, width, height, bands, constant, settings)
    } else {
        key_spatial_tiled(
            plane,
            width,
            height,
            bands,
            settings,
            policy,
            has_choke,
            choke_r,
            choke_share,
            has_feather,
            feather_r,
            feather_share,
        )?
    };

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
    Ok(report)
}

/// Key one picture under an explicit memory `policy`, reserving working
/// buffers before allocation, streaming or tiling to fit, and returning a
/// scoped error if the policy cannot accommodate the minimum working set.
pub fn try_key_with_policy(
    pixels: &mut [Pixel],
    width: usize,
    height: usize,
    settings: &Settings,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<KeyReport> {
    let expected = width
        .checked_mul(height)
        .ok_or("Chroma key picture dimensions overflow pixel count")?;
    if pixels.len() != expected {
        return Err(format!(
            "Chroma key pixel buffer length {} does not match {}x{} ({expected} pixels)",
            pixels.len(),
            width,
            height
        ));
    }
    key_plane(PlaneMut::Pixels(pixels), width, height, settings, policy)
}

/// Key one picture under the active process memory policy.
pub fn try_key(
    pixels: &mut [Pixel],
    width: usize,
    height: usize,
    settings: &Settings,
) -> R<KeyReport> {
    let policy = crate::memory_budget::shared_system_policy();
    try_key_with_policy(pixels, width, height, settings, &policy)
}

/// Key one picture. `pixels` is edited in place and the measurement of the
/// run is returned. If keying fails (for example on a buffer-dimension
/// mismatch, invalid settings, or memory-ceiling refusal), the returned
/// [`KeyReport`] records the error in [`KeyReport::error`] (`!report.is_ok()`)
/// so callers can distinguish failure from an ordinary measurement; prefer
/// [`try_key`] for `Result`-based error handling.
pub fn key(pixels: &mut [Pixel], width: usize, height: usize, settings: &Settings) -> KeyReport {
    try_key(pixels, width, height, settings)
        .unwrap_or_else(|err| KeyReport::failed(pixels.len(), settings, err))
}

/// Key one picture held as eight bit bytes, `width` by `height`, in the
/// channel order the caller names, streaming directly over the byte slice
/// without a full-frame `Vec<Pixel>` conversion under `policy`.
pub fn try_key_bytes_with_policy(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    bgra: bool,
    settings: &Settings,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<KeyReport> {
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .ok_or("Chroma key picture dimensions overflow byte count")?;
    if pixels.len() != expected {
        return Err(format!(
            "Chroma key byte buffer length {} does not match {}x{} RGBA/BGRA ({expected} bytes)",
            pixels.len(),
            width,
            height
        ));
    }
    key_plane(
        PlaneMut::Bytes { data: pixels, bgra },
        width,
        height,
        settings,
        policy,
    )
}

/// Key one picture held as eight bit bytes under the active process memory policy.
pub fn try_key_bytes(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    bgra: bool,
    settings: &Settings,
) -> R<KeyReport> {
    let policy = crate::memory_budget::shared_system_policy();
    try_key_bytes_with_policy(pixels, width, height, bgra, settings, &policy)
}

/// Key one picture held as eight bit bytes, `width` by `height`, in the
/// channel order the caller names. On failure, [`KeyReport::error`] is
/// populated (`!report.is_ok()`) rather than returning an ordinary zeroed
/// measurement; prefer [`try_key_bytes`] for `Result`-based error handling.
pub fn key_bytes(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    bgra: bool,
    settings: &Settings,
) -> KeyReport {
    try_key_bytes(pixels, width, height, bgra, settings)
        .unwrap_or_else(|err| KeyReport::failed(width.saturating_mul(height), settings, err))
}

/// Key one picture held as sixteen bit samples, streaming directly over the
/// sample slice without a full-frame `Vec<Pixel>` conversion under `policy`.
pub fn try_key_samples_with_policy(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    settings: &Settings,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<KeyReport> {
    let expected = width
        .checked_mul(height)
        .ok_or("Chroma key picture dimensions overflow sample count")?;
    if samples.len() != expected {
        return Err(format!(
            "Chroma key sample buffer length {} does not match {}x{} ({expected} samples)",
            samples.len(),
            width,
            height
        ));
    }
    key_plane(PlaneMut::Samples(samples), width, height, settings, policy)
}

/// Key one picture held as sixteen bit samples under the active process memory policy.
pub fn try_key_samples(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    settings: &Settings,
) -> R<KeyReport> {
    let policy = crate::memory_budget::shared_system_policy();
    try_key_samples_with_policy(samples, width, height, settings, &policy)
}

/// Key one picture held as sixteen bit samples, as the offline filter chain
/// carries it. On failure, [`KeyReport::error`] is populated
/// (`!report.is_ok()`) rather than returning an ordinary zeroed measurement;
/// prefer [`try_key_samples`] for `Result`-based error handling.
pub fn key_samples(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    settings: &Settings,
) -> KeyReport {
    try_key_samples(samples, width, height, settings)
        .unwrap_or_else(|err| KeyReport::failed(width.saturating_mul(height), settings, err))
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
        Pixel::opaque(
            f64::from(r) / 255.0,
            f64::from(g) / 255.0,
            f64::from(b) / 255.0,
        )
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
            feather_settings
                .validate()
                .expect("finite feather is valid");
            let mut feathered = base.clone();
            let report = key(&mut feathered, width, height, &feather_settings);
            assert_eq!(report.pixels, width * height);
            assert!(feathered
                .iter()
                .all(|p| p.a.is_finite() && p.a > 0.0 && p.a < 1.0));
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
            (
                "bad key_colors entry",
                json!({"key_colors": ["#00ff00", "#12345"]}),
            ),
            ("null key_colors", json!({"key_colors": null})),
            (
                "clip inversion",
                json!({"clip_black": 0.8, "clip_white": 0.2}),
            ),
            (
                "disabled with clip inversion",
                json!({"enabled": false, "clip_black": 0.9, "clip_white": 0.1}),
            ),
            (
                "disabled with bad similarity",
                json!({"enabled": false, "similarity": 1.5}),
            ),
            (
                "bad spill masked by spill_strength",
                json!({"spill": 1.5, "spill_strength": 0.2}),
            ),
            ("negative choke", json!({"choke": -0.1})),
            ("unknown space", json!({"space": "cmyk"})),
        ] {
            let err =
                validate_defaults(&bad).expect_err(&format!("{label} ({bad}) must be refused"));
            assert!(!err.is_empty(), "{label} error must be non-empty");
        }
    }

    #[test]
    fn nearest_key_index_above_u16_max_preserves_auto_spill_channel() {
        let mut keys = Vec::with_capacity(65_537);
        keys.push(KeyColor { r: 0, g: 255, b: 0 }); // index 0: green dominant
        for _ in 1..65_536 {
            keys.push(KeyColor { r: 1, g: 1, b: 1 });
        }
        keys.push(KeyColor { r: 0, g: 0, b: 255 }); // index 65_536: blue dominant
        let direct_settings = Settings {
            space: KeySpace::Rgb,
            keys: keys.clone(),
            similarity: 0.2,
            smoothness: 0.6,
            spill: Spill {
                mode: SpillMode::Auto,
                strength: 1.0,
            },
            workers: 1,
            ..Settings::default()
        };

        // 1. Direct streaming path (choke = 0, feather = 0).
        let mut pixels = vec![pixel(100, 140, 230)];
        let report = try_key(&mut pixels, 1, 1, &direct_settings).expect("direct key");
        assert_eq!(
            report.spill_corrected, 1,
            "blue spill at index 65536 must be corrected"
        );
        assert!(
            pixels[0].b < 230.0 / 255.0,
            "blue channel must be suppressed using key index 65536, got b={}",
            pixels[0].b
        );

        // 2. Spatial tiled path (choke > 0, feather > 0) exercising `nearest_strip: Vec<usize>`.
        let spatial_settings = Settings {
            choke: 1.0,
            feather: 1.0,
            ..direct_settings.clone()
        };
        let mut grid = vec![pixel(100, 140, 230); 4];
        let spatial_report = try_key(&mut grid, 2, 2, &spatial_settings).expect("spatial key");
        assert_eq!(spatial_report.spill_corrected, 4);
        assert!(grid.iter().all(|p| p.b < 230.0 / 255.0));

        // 3. Zero-copy byte and 16-bit sample paths.
        let mut rgba = vec![100u8, 140, 230, 255];
        let bytes_report =
            try_key_bytes(&mut rgba, 1, 1, false, &direct_settings).expect("byte key");
        assert_eq!(bytes_report.spill_corrected, 1);
        assert!(rgba[2] < 230, "blue byte must drop, got {}", rgba[2]);

        let mut samples = vec![crate::video_filters::Sample16 {
            r: 100 * 257,
            g: 140 * 257,
            b: 230 * 257,
            a: 65535,
        }];
        let samples_report =
            try_key_samples(&mut samples, 1, 1, &direct_settings).expect("sample key");
        assert_eq!(samples_report.spill_corrected, 1);
        assert!(samples[0].b < 230 * 257);
    }

    static BUDGET_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn tiled_spatial_keying_matches_full_frame_across_choke_and_feather() {
        let _guard = BUDGET_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::memory_budget::{BudgetPolicy, Ceiling, MemoryCapacity, ResourceMode};

        let width = 24usize;
        let height = 32usize;
        let mut source = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let p = if (x + y) % 5 == 0 {
                    pixel(0, 255, 0)
                } else if x % 4 == 1 {
                    pixel(110, 210, 115)
                } else if y % 6 == 2 {
                    pixel(100, 130, 225)
                } else {
                    pixel(200, 160, 140)
                };
                source.push(p);
            }
        }
        let settings = Settings {
            space: KeySpace::Rgb,
            keys: vec![
                KeyColor { r: 0, g: 255, b: 0 },
                KeyColor { r: 0, g: 0, b: 255 },
            ],
            similarity: 0.22,
            smoothness: 0.35,
            choke: 1.5,
            feather: 2.5,
            spill: Spill {
                mode: SpillMode::Auto,
                strength: 0.75,
            },
            workers: 2,
            ..Settings::default()
        };

        let full_plan =
            spatial_working_bytes(width, height, height, true, 2, 0.5, true, 3, 0.5, true)
                .expect("full plan");
        let strip1_plan = spatial_working_bytes(width, height, 1, true, 2, 0.5, true, 3, 0.5, true)
            .expect("strip1 plan");
        assert!(
            strip1_plan.bytes < full_plan.bytes,
            "tiled plan ({}) must require strictly less memory than full-frame ({})",
            strip1_plan.bytes,
            full_plan.bytes
        );

        let cap = MemoryCapacity::new(64 << 20, 64 << 20, 0, 0, false);
        let generous = BudgetPolicy::new(ResourceMode::Standard, cap);
        let tight_tiled = BudgetPolicy::with_ceiling(
            ResourceMode::Standard,
            cap,
            0,
            Ceiling::Bytes(strip1_plan.bytes + 256),
        );

        let mut ref_pixels = source.clone();
        let ref_report = try_key_with_policy(&mut ref_pixels, width, height, &settings, &generous)
            .expect("generous run");

        let mut tiled_pixels = source;
        let tiled_report =
            try_key_with_policy(&mut tiled_pixels, width, height, &settings, &tight_tiled)
                .expect("tight tiled run must succeed via strip streaming");

        assert_eq!(ref_report.keyed, tiled_report.keyed);
        assert_eq!(ref_report.kept, tiled_report.kept);
        assert_eq!(ref_report.partial, tiled_report.partial);
        assert_eq!(ref_report.spill_corrected, tiled_report.spill_corrected);
        assert!((ref_report.matte_mean - tiled_report.matte_mean).abs() < 1e-12);
        for (idx, (a, b)) in ref_pixels.iter().zip(tiled_pixels.iter()).enumerate() {
            assert!(
                (a.r - b.r).abs() < 1e-12
                    && (a.g - b.g).abs() < 1e-12
                    && (a.b - b.b).abs() < 1e-12
                    && (a.a - b.a).abs() < 1e-12,
                "pixel {idx} diverged between full-frame {a:?} and tiled {b:?}"
            );
        }
    }

    #[test]
    fn memory_policy_refuses_below_minimum_tile_in_standard_and_performance_but_keeps_yolo_uncapped(
    ) {
        let _guard = BUDGET_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::memory_budget::{BudgetPolicy, Ceiling, MemoryCapacity, ResourceMode};

        let width = 64usize;
        let height = 64usize;
        let mut rgba = vec![0u8; width * height * 4];
        for (i, px) in rgba.chunks_exact_mut(4).enumerate() {
            if i % 3 == 0 {
                px.copy_from_slice(&[0, 255, 0, 255]);
            } else {
                px.copy_from_slice(&[200, 160, 140, 255]);
            }
        }
        let settings = Settings {
            choke: 2.0,
            feather: 2.0,
            ..Settings::default()
        };

        let cap = MemoryCapacity::new(64 << 20, 64 << 20, 0, 0, false);
        let too_small_std =
            BudgetPolicy::with_ceiling(ResourceMode::Standard, cap, 0, Ceiling::Bytes(1024));
        let too_small_perf =
            BudgetPolicy::with_ceiling(ResourceMode::Performance, cap, 0, Ceiling::Bytes(1024));
        let yolo_same_ceiling =
            BudgetPolicy::with_ceiling(ResourceMode::Yolo, cap, 0, Ceiling::Bytes(1024));

        let before = rgba.clone();
        let err_std =
            try_key_bytes_with_policy(&mut rgba, width, height, false, &settings, &too_small_std)
                .expect_err("Standard policy below min tile must fail");
        assert!(
            err_std.contains("Standard") && err_std.contains("ceiling"),
            "unexpected Standard error: {err_std}"
        );
        assert_eq!(
            rgba, before,
            "failed Standard reservation must leave pixels untouched"
        );

        let err_perf =
            try_key_bytes_with_policy(&mut rgba, width, height, false, &settings, &too_small_perf)
                .expect_err("Performance policy below min tile must fail");
        assert!(
            err_perf.contains("Performance") && err_perf.contains("ceiling"),
            "unexpected Performance error: {err_perf}"
        );
        assert_eq!(
            rgba, before,
            "failed Performance reservation must leave pixels untouched"
        );

        // YOLO lifts the configured 1024-byte ceiling and succeeds uncapped.
        let yolo_report = try_key_bytes_with_policy(
            &mut rgba,
            width,
            height,
            false,
            &settings,
            &yolo_same_ceiling,
        )
        .expect("YOLO must remain uncapped");
        assert_eq!(yolo_report.pixels, width * height);
    }

    #[test]
    fn bitrate_kbps_defaults_to_8000_accepts_positive_values_and_refuses_invalid() {
        assert_eq!(
            parse_bitrate_kbps(&json!({})).unwrap(),
            DEFAULT_BITRATE_KBPS
        );
        assert_eq!(DEFAULT_BITRATE_KBPS, 8000);
        for valid in [1u32, 250, 2500, 8000, 250_000] {
            assert_eq!(
                parse_bitrate_kbps(&json!({"bitrate_kbps": valid})).unwrap(),
                valid
            );
            assert!(validate_defaults(&json!({"bitrate_kbps": valid})).is_ok());
        }
        let mut req = serde_json::Map::new();
        req.insert("bitrate_kbps".into(), json!(2500));
        assert!(validate_request_object(&req).is_ok());

        for bad in [
            json!(0),
            json!(-100),
            json!("2500"),
            json!(2500.5),
            json!(null),
            json!(true),
            json!(u64::from(u32::MAX) + 1),
        ] {
            let err = parse_bitrate_kbps(&json!({"bitrate_kbps": bad}))
                .expect_err(&format!("invalid bitrate_kbps {bad} must be refused"));
            assert!(err.contains("bitrate_kbps"), "{err}");
            assert!(validate_defaults(&json!({"bitrate_kbps": bad})).is_err());
        }
    }

    #[test]
    fn key_color_list_allocation_honors_memory_policy_and_keeps_yolo_uncapped() {
        let _guard = BUDGET_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::memory_budget::{BudgetPolicy, Ceiling, MemoryCapacity, ResourceMode};

        // 2,048 key colours require 6,144 bytes (exceeding a 1 KiB ceiling).
        let colours: Vec<Value> = (0..2048u32)
            .map(|i| {
                json!(format!(
                    "#{:02x}{:02x}{:02x}",
                    (i & 0xff) as u8,
                    ((i >> 4) & 0xff) as u8,
                    0x00
                ))
            })
            .collect();
        let req = json!({"key_colors": colours});

        let cap = MemoryCapacity::new(64 << 20, 64 << 20, 0, 0, false);
        let too_small_std =
            BudgetPolicy::with_ceiling(ResourceMode::Standard, cap, 0, Ceiling::Bytes(1024));
        let too_small_perf =
            BudgetPolicy::with_ceiling(ResourceMode::Performance, cap, 0, Ceiling::Bytes(1024));
        let generous_std = BudgetPolicy::new(ResourceMode::Standard, cap);
        let yolo_same_ceiling =
            BudgetPolicy::with_ceiling(ResourceMode::Yolo, cap, 0, Ceiling::Bytes(1024));

        let err_std = Settings::from_json_with_policy(&req, &too_small_std)
            .expect_err("Standard 1 KiB ceiling must refuse 6,144-byte key_colors list");
        assert!(
            err_std.contains("Standard") && err_std.contains("ceiling"),
            "unexpected Standard error: {err_std}"
        );

        let err_perf = Settings::from_json_with_policy(&req, &too_small_perf)
            .expect_err("Performance 1 KiB ceiling must refuse 6,144-byte key_colors list");
        assert!(
            err_perf.contains("Performance") && err_perf.contains("ceiling"),
            "unexpected Performance error: {err_perf}"
        );

        let ok_std = Settings::from_json_with_policy(&req, &generous_std)
            .expect("generous Standard policy must allow 2,048 key colours");
        assert_eq!(ok_std.keys.len(), 2048);

        let ok_yolo = Settings::from_json_with_policy(&req, &yolo_same_ceiling)
            .expect("YOLO must lift ceiling for 2,048 key colours");
        assert_eq!(ok_yolo.keys.len(), 2048);
    }

    #[test]
    fn nonfallible_helpers_distinguish_failures_from_ordinary_zeroed_measurements() {
        // 1. Ordinary zeroed measurement (disabled engine) reports ok with no error.
        let disabled = Settings {
            enabled: false,
            ..Settings::default()
        };
        let mut ok_px = vec![pixel(0, 255, 0)];
        let disabled_report = key(&mut ok_px, 1, 1, &disabled);
        assert!(disabled_report.is_ok());
        assert!(disabled_report.error().is_none());
        assert!(disabled_report.to_json().get("error").is_none());
        assert!(disabled_report.into_result().is_ok());

        // 2. Nonfallible `key` on mismatched buffer length reports an error rather
        //    than masquerading as an ordinary zeroed measurement.
        let mut bad_px = vec![pixel(0, 255, 0); 2];
        let failed_px = key(&mut bad_px, 2, 2, &Settings::default());
        assert!(!failed_px.is_ok());
        assert!(failed_px.error().is_some_and(|e| e.contains("length")));
        assert!(failed_px.to_json()["error"].is_string());
        assert!(failed_px.into_result().is_err());
        assert!(try_key(&mut bad_px, 2, 2, &Settings::default()).is_err());

        // 3. Nonfallible `key_bytes` on mismatched byte length reports an error.
        let mut bad_bytes = vec![0u8, 255, 0, 255];
        let failed_bytes = key_bytes(&mut bad_bytes, 2, 2, false, &Settings::default());
        assert!(!failed_bytes.is_ok());
        assert!(failed_bytes.error().is_some_and(|e| e.contains("length")));
        assert!(failed_bytes.into_result().is_err());
        assert!(try_key_bytes(&mut bad_bytes, 2, 2, false, &Settings::default()).is_err());

        // 4. Nonfallible `key_samples` on mismatched sample length reports an error.
        let mut bad_samples = vec![crate::video_filters::Sample16 {
            r: 0,
            g: 65535,
            b: 0,
            a: 65535,
        }];
        let failed_samples = key_samples(&mut bad_samples, 2, 2, &Settings::default());
        assert!(!failed_samples.is_ok());
        assert!(failed_samples.error().is_some_and(|e| e.contains("length")));
        assert!(failed_samples.into_result().is_err());
        assert!(try_key_samples(&mut bad_samples, 2, 2, &Settings::default()).is_err());

        // 5. Invalid numeric settings also report error instead of silent zero report.
        let bad_settings = Settings {
            similarity: 1.5,
            ..Settings::default()
        };
        let mut valid_px = vec![pixel(0, 255, 0)];
        let failed_settings = key(&mut valid_px, 1, 1, &bad_settings);
        assert!(!failed_settings.is_ok());
        assert!(failed_settings
            .error()
            .is_some_and(|e| e.contains("similarity")));
        assert!(try_key(&mut valid_px, 1, 1, &bad_settings).is_err());

        // 6. Empty key list while enabled and invalid settings on 0x0 geometry
        //    also fail truthfully instead of returning an ordinary ok report.
        let empty_keys = Settings {
            enabled: true,
            keys: Vec::new(),
            ..Settings::default()
        };
        let failed_empty = key(&mut valid_px, 1, 1, &empty_keys);
        assert!(!failed_empty.is_ok());
        assert!(failed_empty
            .error()
            .is_some_and(|e| e.contains("key colour")));
        assert!(try_key(&mut valid_px, 1, 1, &empty_keys).is_err());

        let mut zero_px: Vec<Pixel> = Vec::new();
        let failed_zero = key(&mut zero_px, 0, 0, &bad_settings);
        assert!(!failed_zero.is_ok());
        assert!(failed_zero
            .error()
            .is_some_and(|e| e.contains("similarity")));
        assert!(try_key(&mut zero_px, 0, 0, &bad_settings).is_err());
    }
}
