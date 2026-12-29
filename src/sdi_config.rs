//! Shared runtime configuration types for broadcast SDI input and key/fill.
//!
//! Used identically by the Settings Registry, Studio SDI FrameSource, CLI,
//! RPC/MCP schemas, and GUI widget bindings so there is a single source of
//! truth for every operational SDI setting.

pub type R<T> = Result<T, String>;

/// Broadcast SDI raster and frame-rate format selection.
///
/// Supports `"auto"`, all standard SMPTE HD/3G/6G/12G/Quad-Link 12G/24G/48G-SDI
/// formats through 4K DCI and 8K UHD-2/DCI (`4320p60`, SMPTE ST 2082-12), and
/// any custom `WIDTHxHEIGHT@FPS[i|p]` geometry (including fractional broadcast
/// rates) without artificial caps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SdiInputFormat {
    #[default]
    Auto,
    Hd720p50,
    Hd720p5994,
    Hd720p60,
    Hd1080i50,
    Hd1080i5994,
    Hd1080p2398,
    Hd1080p24,
    Hd1080p25,
    Hd1080p2997,
    Hd1080p30,
    Hd1080p50,
    Hd1080p5994,
    Hd1080p60,
    Uhd2160p2398,
    Uhd2160p24,
    Uhd2160p25,
    Uhd2160p2997,
    Uhd2160p30,
    Uhd2160p50,
    Uhd2160p5994,
    Uhd2160p60,
    Dci4k2160p2398,
    Dci4k2160p24,
    Dci4k2160p25,
    Dci4k2160p2997,
    Dci4k2160p30,
    Dci4k2160p50,
    Dci4k2160p5994,
    Dci4k2160p60,
    Uhd4320p2398,
    Uhd4320p24,
    Uhd4320p25,
    Uhd4320p2997,
    Uhd4320p30,
    Uhd4320p50,
    Uhd4320p5994,
    Uhd4320p60,
    Dci8k4320p24,
    Dci8k4320p50,
    Dci8k4320p60,
    Custom {
        width: u32,
        height: u32,
        fps_num: u32,
        fps_den: u32,
        interlaced: bool,
    },
}

impl SdiInputFormat {
    pub const STANDARD_KEYS: &'static [&'static str] = &[
        "auto",
        "720p50",
        "720p59.94",
        "720p60",
        "1080i50",
        "1080i59.94",
        "1080p23.98",
        "1080p24",
        "1080p25",
        "1080p29.97",
        "1080p30",
        "1080p50",
        "1080p59.94",
        "1080p60",
        "2160p23.98",
        "2160p24",
        "2160p25",
        "2160p29.97",
        "2160p30",
        "2160p50",
        "2160p59.94",
        "2160p60",
        "4k_dci_2160p23.98",
        "4k_dci_2160p24",
        "4k_dci_2160p25",
        "4k_dci_2160p29.97",
        "4k_dci_2160p30",
        "4k_dci_2160p50",
        "4k_dci_2160p59.94",
        "4k_dci_2160p60",
        "4320p23.98",
        "4320p24",
        "4320p25",
        "4320p29.97",
        "4320p30",
        "4320p50",
        "4320p59.94",
        "4320p60",
        "8k_dci_4320p24",
        "8k_dci_4320p50",
        "8k_dci_4320p60",
    ];

    pub fn parse(raw: &str) -> R<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Self::Auto);
        }
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "auto" => Ok(Self::Auto),
            "720p50" => Ok(Self::Hd720p50),
            "720p59.94" | "720p5994" => Ok(Self::Hd720p5994),
            "720p60" => Ok(Self::Hd720p60),
            "1080i50" => Ok(Self::Hd1080i50),
            "1080i59.94" | "1080i5994" => Ok(Self::Hd1080i5994),
            "1080p23.98" | "1080p23.976" | "1080p2398" => Ok(Self::Hd1080p2398),
            "1080p24" => Ok(Self::Hd1080p24),
            "1080p25" => Ok(Self::Hd1080p25),
            "1080p29.97" | "1080p2997" => Ok(Self::Hd1080p2997),
            "1080p30" => Ok(Self::Hd1080p30),
            "1080p50" => Ok(Self::Hd1080p50),
            "1080p59.94" | "1080p5994" => Ok(Self::Hd1080p5994),
            "1080p60" => Ok(Self::Hd1080p60),
            "2160p23.98" | "2160p23.976" | "2160p2398" => Ok(Self::Uhd2160p2398),
            "2160p24" => Ok(Self::Uhd2160p24),
            "2160p25" => Ok(Self::Uhd2160p25),
            "2160p29.97" | "2160p2997" => Ok(Self::Uhd2160p2997),
            "2160p30" => Ok(Self::Uhd2160p30),
            "2160p50" => Ok(Self::Uhd2160p50),
            "2160p59.94" | "2160p5994" => Ok(Self::Uhd2160p5994),
            "2160p60" => Ok(Self::Uhd2160p60),
            "4k_dci_2160p23.98" | "4k_dci_2160p23.976" | "4kdci23.98" => Ok(Self::Dci4k2160p2398),
            "4k_dci_2160p24" | "4kdci24" => Ok(Self::Dci4k2160p24),
            "4k_dci_2160p25" | "4kdci25" => Ok(Self::Dci4k2160p25),
            "4k_dci_2160p29.97" | "4kdci29.97" => Ok(Self::Dci4k2160p2997),
            "4k_dci_2160p30" | "4kdci30" => Ok(Self::Dci4k2160p30),
            "4k_dci_2160p50" | "4kdci50" => Ok(Self::Dci4k2160p50),
            "4k_dci_2160p59.94" | "4kdci59.94" => Ok(Self::Dci4k2160p5994),
            "4k_dci_2160p60" | "4kdci60" => Ok(Self::Dci4k2160p60),
            "4320p23.98" | "4320p23.976" | "4320p2398" | "8kp23.98" => Ok(Self::Uhd4320p2398),
            "4320p24" | "8kp24" => Ok(Self::Uhd4320p24),
            "4320p25" | "8kp25" => Ok(Self::Uhd4320p25),
            "4320p29.97" | "4320p2997" | "8kp29.97" => Ok(Self::Uhd4320p2997),
            "4320p30" | "8kp30" => Ok(Self::Uhd4320p30),
            "4320p50" | "8kp50" => Ok(Self::Uhd4320p50),
            "4320p59.94" | "4320p5994" | "8kp59.94" => Ok(Self::Uhd4320p5994),
            "4320p60" | "8kp60" => Ok(Self::Uhd4320p60),
            "8k_dci_4320p24" | "8kdci24" => Ok(Self::Dci8k4320p24),
            "8k_dci_4320p50" | "8kdci50" => Ok(Self::Dci8k4320p50),
            "8k_dci_4320p60" | "8kdci60" => Ok(Self::Dci8k4320p60),
            other => {
                // Custom format: WIDTHxHEIGHT@FPS or WIDTHxHEIGHT@FPSi / WIDTHxHEIGHT@FPSp
                // Supports both integer rates (e.g. 120) and fractional NTSC rates (e.g. 59.94, 119.88).
                let Some((dims, rate_part)) = other.split_once('@') else {
                    return Err(format!(
                        "Unsupported SDI input format '{trimmed}'; use auto, a broadcast format such as 1080p59.94, 2160p60 or 4320p60, or WIDTHxHEIGHT@FPS"
                    ));
                };
                let Some((w_str, h_str)) = dims.split_once('x') else {
                    return Err(format!("Invalid SDI custom dimensions '{dims}'"));
                };
                let width: u32 = w_str
                    .parse()
                    .map_err(|_| format!("Invalid SDI width '{w_str}'"))?;
                let height: u32 = h_str
                    .parse()
                    .map_err(|_| format!("Invalid SDI height '{h_str}'"))?;
                if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
                    return Err(format!(
                        "SDI custom dimensions must be even and at least 2x2, got {width}x{height}"
                    ));
                }
                let (fps_str, interlaced) = if let Some(stripped) = rate_part.strip_suffix('i') {
                    (stripped, true)
                } else if let Some(stripped) = rate_part.strip_suffix('p') {
                    (stripped, false)
                } else {
                    (rate_part, false)
                };
                let (fps_num, fps_den) = match fps_str {
                    "23.98" | "23.976" => (24_000, 1_001),
                    "29.97" => (30_000, 1_001),
                    "47.95" | "47.952" => (48_000, 1_001),
                    "59.94" => (60_000, 1_001),
                    "119.88" => (120_000, 1_001),
                    _ => {
                        let fps: u32 = fps_str
                            .parse()
                            .map_err(|_| format!("Invalid SDI frame rate '{fps_str}'"))?;
                        if fps == 0 {
                            return Err("SDI custom frame rate must be at least 1 fps".into());
                        }
                        (fps, 1)
                    }
                };
                Ok(Self::Custom {
                    width,
                    height,
                    fps_num,
                    fps_den,
                    interlaced,
                })
            }
        }
    }

    pub fn key(&self) -> String {
        match *self {
            Self::Auto => "auto".into(),
            Self::Hd720p50 => "720p50".into(),
            Self::Hd720p5994 => "720p59.94".into(),
            Self::Hd720p60 => "720p60".into(),
            Self::Hd1080i50 => "1080i50".into(),
            Self::Hd1080i5994 => "1080i59.94".into(),
            Self::Hd1080p2398 => "1080p23.98".into(),
            Self::Hd1080p24 => "1080p24".into(),
            Self::Hd1080p25 => "1080p25".into(),
            Self::Hd1080p2997 => "1080p29.97".into(),
            Self::Hd1080p30 => "1080p30".into(),
            Self::Hd1080p50 => "1080p50".into(),
            Self::Hd1080p5994 => "1080p59.94".into(),
            Self::Hd1080p60 => "1080p60".into(),
            Self::Uhd2160p2398 => "2160p23.98".into(),
            Self::Uhd2160p24 => "2160p24".into(),
            Self::Uhd2160p25 => "2160p25".into(),
            Self::Uhd2160p2997 => "2160p29.97".into(),
            Self::Uhd2160p30 => "2160p30".into(),
            Self::Uhd2160p50 => "2160p50".into(),
            Self::Uhd2160p5994 => "2160p59.94".into(),
            Self::Uhd2160p60 => "2160p60".into(),
            Self::Dci4k2160p2398 => "4k_dci_2160p23.98".into(),
            Self::Dci4k2160p24 => "4k_dci_2160p24".into(),
            Self::Dci4k2160p25 => "4k_dci_2160p25".into(),
            Self::Dci4k2160p2997 => "4k_dci_2160p29.97".into(),
            Self::Dci4k2160p30 => "4k_dci_2160p30".into(),
            Self::Dci4k2160p50 => "4k_dci_2160p50".into(),
            Self::Dci4k2160p5994 => "4k_dci_2160p59.94".into(),
            Self::Dci4k2160p60 => "4k_dci_2160p60".into(),
            Self::Uhd4320p2398 => "4320p23.98".into(),
            Self::Uhd4320p24 => "4320p24".into(),
            Self::Uhd4320p25 => "4320p25".into(),
            Self::Uhd4320p2997 => "4320p29.97".into(),
            Self::Uhd4320p30 => "4320p30".into(),
            Self::Uhd4320p50 => "4320p50".into(),
            Self::Uhd4320p5994 => "4320p59.94".into(),
            Self::Uhd4320p60 => "4320p60".into(),
            Self::Dci8k4320p24 => "8k_dci_4320p24".into(),
            Self::Dci8k4320p50 => "8k_dci_4320p50".into(),
            Self::Dci8k4320p60 => "8k_dci_4320p60".into(),
            Self::Custom {
                width,
                height,
                fps_num,
                fps_den,
                interlaced,
            } => {
                let rate = match (fps_num, fps_den) {
                    (24_000, 1_001) => "23.98".to_owned(),
                    (30_000, 1_001) => "29.97".to_owned(),
                    (48_000, 1_001) => "47.95".to_owned(),
                    (60_000, 1_001) => "59.94".to_owned(),
                    (120_000, 1_001) => "119.88".to_owned(),
                    (n, 1) => n.to_string(),
                    (n, d) => format!("{:.2}", f64::from(n) / f64::from(d.max(1))),
                };
                format!(
                    "{width}x{height}@{rate}{}",
                    if interlaced { "i" } else { "p" }
                )
            }
        }
    }

    pub fn dimensions(&self) -> Option<(u32, u32)> {
        match *self {
            Self::Auto => None,
            Self::Hd720p50 | Self::Hd720p5994 | Self::Hd720p60 => Some((1_280, 720)),
            Self::Hd1080i50
            | Self::Hd1080i5994
            | Self::Hd1080p2398
            | Self::Hd1080p24
            | Self::Hd1080p25
            | Self::Hd1080p2997
            | Self::Hd1080p30
            | Self::Hd1080p50
            | Self::Hd1080p5994
            | Self::Hd1080p60 => Some((1_920, 1_080)),
            Self::Uhd2160p2398
            | Self::Uhd2160p24
            | Self::Uhd2160p25
            | Self::Uhd2160p2997
            | Self::Uhd2160p30
            | Self::Uhd2160p50
            | Self::Uhd2160p5994
            | Self::Uhd2160p60 => Some((3_840, 2_160)),
            Self::Dci4k2160p2398
            | Self::Dci4k2160p24
            | Self::Dci4k2160p25
            | Self::Dci4k2160p2997
            | Self::Dci4k2160p30
            | Self::Dci4k2160p50
            | Self::Dci4k2160p5994
            | Self::Dci4k2160p60 => Some((4_096, 2_160)),
            Self::Uhd4320p2398
            | Self::Uhd4320p24
            | Self::Uhd4320p25
            | Self::Uhd4320p2997
            | Self::Uhd4320p30
            | Self::Uhd4320p50
            | Self::Uhd4320p5994
            | Self::Uhd4320p60 => Some((7_680, 4_320)),
            Self::Dci8k4320p24 | Self::Dci8k4320p50 | Self::Dci8k4320p60 => Some((8_192, 4_320)),
            Self::Custom { width, height, .. } => Some((width, height)),
        }
    }

    pub fn frame_rate_ratio(&self) -> Option<(u32, u32)> {
        match *self {
            Self::Auto => None,
            Self::Hd1080p2398 | Self::Uhd2160p2398 | Self::Dci4k2160p2398 | Self::Uhd4320p2398 => {
                Some((24_000, 1_001))
            }
            Self::Hd1080p24
            | Self::Uhd2160p24
            | Self::Dci4k2160p24
            | Self::Uhd4320p24
            | Self::Dci8k4320p24 => Some((24, 1)),
            Self::Hd1080i50
            | Self::Hd1080p25
            | Self::Uhd2160p25
            | Self::Dci4k2160p25
            | Self::Uhd4320p25 => Some((25, 1)),
            Self::Hd1080i5994
            | Self::Hd1080p2997
            | Self::Uhd2160p2997
            | Self::Dci4k2160p2997
            | Self::Uhd4320p2997 => Some((30_000, 1_001)),
            Self::Hd1080p30 | Self::Uhd2160p30 | Self::Dci4k2160p30 | Self::Uhd4320p30 => {
                Some((30, 1))
            }
            Self::Hd720p50
            | Self::Hd1080p50
            | Self::Uhd2160p50
            | Self::Dci4k2160p50
            | Self::Uhd4320p50
            | Self::Dci8k4320p50 => Some((50, 1)),
            Self::Hd720p5994
            | Self::Hd1080p5994
            | Self::Uhd2160p5994
            | Self::Dci4k2160p5994
            | Self::Uhd4320p5994 => Some((60_000, 1_001)),
            Self::Hd720p60
            | Self::Hd1080p60
            | Self::Uhd2160p60
            | Self::Dci4k2160p60
            | Self::Uhd4320p60
            | Self::Dci8k4320p60 => Some((60, 1)),
            Self::Custom {
                fps_num, fps_den, ..
            } => Some((fps_num, fps_den)),
        }
    }

    pub fn nominal_fps(&self) -> Option<u32> {
        self.frame_rate_ratio().map(|(num, den)| {
            ((u64::from(num) + u64::from(den) / 2) / u64::from(den.max(1))) as u32
        })
    }

    pub fn is_drop_frame_family(&self) -> bool {
        match *self {
            Self::Hd720p5994
            | Self::Hd1080i5994
            | Self::Hd1080p2997
            | Self::Hd1080p5994
            | Self::Uhd2160p2997
            | Self::Uhd2160p5994
            | Self::Dci4k2160p2997
            | Self::Dci4k2160p5994
            | Self::Uhd4320p2997
            | Self::Uhd4320p5994 => true,
            Self::Custom {
                fps_num, fps_den, ..
            } => fps_den == 1_001 && (fps_num == 30_000 || fps_num == 60_000),
            _ => false,
        }
    }

    pub fn is_interlaced(&self) -> bool {
        matches!(
            self,
            Self::Hd1080i50
                | Self::Hd1080i5994
                | Self::Custom {
                    interlaced: true,
                    ..
                }
        )
    }

    /// Broadcast SMPTE SDI link standard corresponding to this raster and frame rate.
    pub fn link_standard(&self) -> &'static str {
        let Some((w, h)) = self.dimensions() else {
            return "auto";
        };
        let fps = self.nominal_fps().unwrap_or(30);
        let pixels_per_sec = u64::from(w) * u64::from(h) * u64::from(fps);
        if self.is_interlaced() || pixels_per_sec <= 1_920 * 1_080 * 30 {
            "HD-SDI (1.5G, ST 292-1)"
        } else if pixels_per_sec <= 1_920 * 1_080 * 60 {
            "3G-SDI (ST 424 / ST 425-1)"
        } else if pixels_per_sec <= 4_096 * 2_160 * 30 {
            "6G-SDI (ST 2081-10)"
        } else if pixels_per_sec <= 4_096 * 2_160 * 60 {
            "12G-SDI (ST 2082-10)"
        } else if pixels_per_sec <= 8_192 * 4_320 * 30 {
            "Dual-Link 12G-SDI / 24G-SDI (ST 2082-11 / EG 2111-2)"
        } else if pixels_per_sec <= 8_192 * 4_320 * 60 {
            "Quad-Link 12G-SDI / 24G-SDI / 48G-SDI (ST 2082-12)"
        } else {
            "Multi-Link 12G-SDI / 48G-SDI"
        }
    }
}

/// Broadcast SDI key/fill matte compositing mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SdiKeyFillMode {
    /// Fill-only single-link SDI input (opaque alpha).
    Off,
    /// Single-link internal luma/alpha keyer.
    InternalKey,
    /// Dual-link paired straight Fill + Key matte SDI inputs.
    #[default]
    ExternalKeyFill,
    /// Dual-link paired Fill + inverted Key matte (black reveals, white hides).
    ExternalKeyInverted,
    /// Dual-link paired premultiplied (shaped) Fill + Key matte SDI inputs.
    PremultipliedKeyFill,
}

impl SdiKeyFillMode {
    pub const KEYS: &'static [&'static str] = &[
        "off",
        "internal_key",
        "external_key_fill",
        "external_key_inverted",
        "premultiplied_key_fill",
    ];

    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "off" | "none" | "fill_only" | "disabled" => Ok(Self::Off),
            "internal_key" | "internal" | "luma_key" => Ok(Self::InternalKey),
            "external_key_fill" | "external" | "key_fill" | "straight" | "on" | "true" => {
                Ok(Self::ExternalKeyFill)
            }
            "external_key_inverted" | "inverted" | "external_inverted" => {
                Ok(Self::ExternalKeyInverted)
            }
            "premultiplied_key_fill" | "premultiplied" | "shaped" => {
                Ok(Self::PremultipliedKeyFill)
            }
            other => Err(format!(
                "Unsupported SDI key/fill mode '{other}'; expected off, internal_key, external_key_fill, external_key_inverted or premultiplied_key_fill"
            )),
        }
    }

    pub fn key(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::InternalKey => "internal_key",
            Self::ExternalKeyFill => "external_key_fill",
            Self::ExternalKeyInverted => "external_key_inverted",
            Self::PremultipliedKeyFill => "premultiplied_key_fill",
        }
    }

    pub fn uses_external_key(&self) -> bool {
        matches!(
            self,
            Self::ExternalKeyFill | Self::ExternalKeyInverted | Self::PremultipliedKeyFill
        )
    }

    pub fn is_enabled(&self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Timestamp synchronization policy for dual-link key/fill SDI streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SdiKeyFillSyncPolicy {
    /// Advance whichever input lags until `|fill_pts - key_pts| <= max_skew`.
    #[default]
    Align,
    /// Require fill and key timestamps to align within `max_skew` or return a
    /// scoped synchronization error.
    Strict,
    /// Select the nearest-timestamped key frame within a bounded lookahead window.
    Nearest,
}

impl SdiKeyFillSyncPolicy {
    pub const KEYS: &'static [&'static str] = &["align", "strict", "nearest"];

    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "align" | "auto" => Ok(Self::Align),
            "strict" => Ok(Self::Strict),
            "nearest" => Ok(Self::Nearest),
            other => Err(format!(
                "Unsupported SDI key/fill sync policy '{other}'; expected align, strict or nearest"
            )),
        }
    }

    pub fn key(&self) -> &'static str {
        match self {
            Self::Align => "align",
            Self::Strict => "strict",
            Self::Nearest => "nearest",
        }
    }
}

/// Embedded SDI audio channel selection (SMPTE 272M / SMPTE 299M 1..=16 channels).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SdiAudioChannelSelection {
    /// Mute / ignore embedded SDI audio.
    Off,
    /// Extract all embedded channels reported by the SDI stream.
    All,
    /// Explicit 1-based channel indices in output order (e.g. `[1, 2]`, `[3, 4]`, `[1..=8]`).
    Channels(Vec<u16>),
}

impl Default for SdiAudioChannelSelection {
    fn default() -> Self {
        Self::Channels(vec![1, 2])
    }
}

impl SdiAudioChannelSelection {
    pub const PRESET_KEYS: &'static [&'static str] = &[
        "off", "1+2", "3+4", "5+6", "7+8", "9+10", "11+12", "13+14", "15+16", "1-6", "1-8", "1-16",
        "all",
    ];

    pub fn parse(raw: &str) -> R<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Self::default());
        }
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "off" | "none" | "mute" => return Ok(Self::Off),
            "all" => return Ok(Self::All),
            "pair1" => return Ok(Self::Channels(vec![1, 2])),
            "pair2" => return Ok(Self::Channels(vec![3, 4])),
            "pair3" => return Ok(Self::Channels(vec![5, 6])),
            "pair4" => return Ok(Self::Channels(vec![7, 8])),
            "pair5" => return Ok(Self::Channels(vec![9, 10])),
            "pair6" => return Ok(Self::Channels(vec![11, 12])),
            "pair7" => return Ok(Self::Channels(vec![13, 14])),
            "pair8" => return Ok(Self::Channels(vec![15, 16])),
            _ => {}
        }
        let mut out = Vec::new();
        for token in lower.split([',', '+']) {
            let tok = token.trim();
            if tok.is_empty() {
                continue;
            }
            if let Some((start_s, end_s)) = tok.split_once('-') {
                let start: u16 = start_s
                    .trim()
                    .parse()
                    .map_err(|_| format!("Invalid SDI audio channel '{start_s}'"))?;
                let end: u16 = end_s
                    .trim()
                    .parse()
                    .map_err(|_| format!("Invalid SDI audio channel '{end_s}'"))?;
                if start == 0 || end == 0 || start > end {
                    return Err(format!(
                        "Invalid SDI audio channel range '{tok}': channels are 1-based and start must not exceed end"
                    ));
                }
                for ch in start..=end {
                    if !out.contains(&ch) {
                        out.push(ch);
                    }
                }
            } else {
                let ch: u16 = tok
                    .parse()
                    .map_err(|_| format!("Invalid SDI audio channel '{tok}'"))?;
                if ch == 0 {
                    return Err("SDI audio channels are 1-based (channel 0 is invalid)".into());
                }
                if !out.contains(&ch) {
                    out.push(ch);
                }
            }
        }
        if out.is_empty() {
            return Err(format!(
                "SDI audio channel selection '{trimmed}' names no channels"
            ));
        }
        Ok(Self::Channels(out))
    }

    pub fn key(&self) -> String {
        match self {
            Self::Off => "off".into(),
            Self::All => "all".into(),
            Self::Channels(chs) => {
                if chs.len() == 2 && chs[1] == chs[0] + 1 && chs[0] % 2 == 1 {
                    format!("{}+{}", chs[0], chs[1])
                } else if chs.len() > 2 && chs.windows(2).all(|w| w[1] == w[0] + 1) {
                    format!("{}-{}", chs[0], chs[chs.len() - 1])
                } else {
                    chs.iter().map(u16::to_string).collect::<Vec<_>>().join(",")
                }
            }
        }
    }

    pub fn is_enabled(&self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Which SMPTE timecode carrier an SDI source reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SdiTimecodeSource {
    #[default]
    Auto,
    Rp188Vitc,
    Rp188Ltc,
    Ltc,
    FreeRun,
    RecordRun,
    Off,
}

impl SdiTimecodeSource {
    pub const KEYS: &'static [&'static str] = &[
        "auto",
        "rp188_vitc",
        "rp188_ltc",
        "ltc",
        "free_run",
        "record_run",
        "off",
    ];

    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "rp188_vitc" | "vitc" | "sdi_vitc" | "rp188" => Ok(Self::Rp188Vitc),
            "rp188_ltc" | "atc_ltc" => Ok(Self::Rp188Ltc),
            "ltc" | "ltc_audio" => Ok(Self::Ltc),
            "free_run" | "freerun" => Ok(Self::FreeRun),
            "record_run" | "recordrun" => Ok(Self::RecordRun),
            "off" | "none" | "disabled" => Ok(Self::Off),
            other => Err(format!(
                "Unsupported SDI timecode source '{other}'; expected auto, rp188_vitc, rp188_ltc, ltc, free_run, record_run or off"
            )),
        }
    }

    pub fn key(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Rp188Vitc => "rp188_vitc",
            Self::Rp188Ltc => "rp188_ltc",
            Self::Ltc => "ltc",
            Self::FreeRun => "free_run",
            Self::RecordRun => "record_run",
            Self::Off => "off",
        }
    }
}

/// Drop-frame policy for SDI timecode labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SdiDropFrameMode {
    #[default]
    Auto,
    DropFrame,
    NonDropFrame,
}

impl SdiDropFrameMode {
    pub const KEYS: &'static [&'static str] = &["auto", "drop_frame", "non_drop_frame"];

    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "drop_frame" | "df" | "drop" | "true" => Ok(Self::DropFrame),
            "non_drop_frame" | "ndf" | "non_drop" | "false" => Ok(Self::NonDropFrame),
            other => Err(format!(
                "Unsupported SDI drop-frame mode '{other}'; expected auto, drop_frame or non_drop_frame"
            )),
        }
    }

    pub fn key(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::DropFrame => "drop_frame",
            Self::NonDropFrame => "non_drop_frame",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdi_input_format_parses_standard_and_custom_formats() {
        assert_eq!(SdiInputFormat::parse("auto").unwrap(), SdiInputFormat::Auto);
        assert_eq!(
            SdiInputFormat::parse("1080p59.94").unwrap().dimensions(),
            Some((1_920, 1_080))
        );
        assert!(SdiInputFormat::parse("1080p29.97")
            .unwrap()
            .is_drop_frame_family());
        assert!(!SdiInputFormat::parse("1080p25")
            .unwrap()
            .is_drop_frame_family());
        assert!(SdiInputFormat::parse("1080i59.94").unwrap().is_interlaced());
        let custom = SdiInputFormat::parse("4096x2160@120p").unwrap();
        assert_eq!(custom.dimensions(), Some((4_096, 2_160)));
        assert_eq!(custom.nominal_fps(), Some(120));
        assert_eq!(custom.key(), "4096x2160@120p");
        let uhd8k = SdiInputFormat::parse("4320p60").unwrap();
        assert_eq!(uhd8k.dimensions(), Some((7_680, 4_320)));
        assert_eq!(uhd8k.nominal_fps(), Some(60));
        assert!(uhd8k.link_standard().contains("ST 2082-12"));
        let uhd8k_df = SdiInputFormat::parse("4320p59.94").unwrap();
        assert!(uhd8k_df.is_drop_frame_family());
        assert_eq!(uhd8k_df.frame_rate_ratio(), Some((60_000, 1_001)));
        let custom_frac = SdiInputFormat::parse("7680x4320@59.94p").unwrap();
        assert_eq!(custom_frac.frame_rate_ratio(), Some((60_000, 1_001)));
        assert_eq!(custom_frac.key(), "7680x4320@59.94p");
        assert!(SdiInputFormat::parse("1921x1080@30").is_err());
        assert!(SdiInputFormat::parse("bogus").is_err());
    }

    #[test]
    fn sdi_key_fill_and_timecode_modes_round_trip() {
        for key in SdiKeyFillMode::KEYS {
            assert_eq!(SdiKeyFillMode::parse(key).unwrap().key(), *key);
        }
        for key in SdiTimecodeSource::KEYS {
            assert_eq!(SdiTimecodeSource::parse(key).unwrap().key(), *key);
        }
        for key in SdiDropFrameMode::KEYS {
            assert_eq!(SdiDropFrameMode::parse(key).unwrap().key(), *key);
        }
        assert!(SdiKeyFillMode::parse("nope").is_err());
        assert!(SdiTimecodeSource::parse("nope").is_err());
        assert!(SdiDropFrameMode::parse("nope").is_err());
    }

    #[test]
    fn sdi_audio_channel_selection_parses_pairs_ranges_and_custom_lists() {
        assert_eq!(
            SdiAudioChannelSelection::parse("1+2").unwrap(),
            SdiAudioChannelSelection::Channels(vec![1, 2])
        );
        assert_eq!(SdiAudioChannelSelection::parse("3+4").unwrap().key(), "3+4");
        assert_eq!(
            SdiAudioChannelSelection::parse("1-8").unwrap(),
            SdiAudioChannelSelection::Channels(vec![1, 2, 3, 4, 5, 6, 7, 8])
        );
        assert_eq!(SdiAudioChannelSelection::parse("1-8").unwrap().key(), "1-8");
        assert_eq!(
            SdiAudioChannelSelection::parse("1,3,5,7").unwrap(),
            SdiAudioChannelSelection::Channels(vec![1, 3, 5, 7])
        );
        assert_eq!(
            SdiAudioChannelSelection::parse("off").unwrap(),
            SdiAudioChannelSelection::Off
        );
        assert_eq!(
            SdiAudioChannelSelection::parse("all").unwrap(),
            SdiAudioChannelSelection::All
        );
        assert!(SdiAudioChannelSelection::parse("0+1").is_err());
        assert!(SdiAudioChannelSelection::parse("8-4").is_err());
    }
}
