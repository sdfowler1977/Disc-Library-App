//! Native audio input device enumeration and capture.
//!
//! The host audio runtime is reached directly without external processes or
//! runtime shared-library linking: PipeWire/PulseAudio over its native Unix
//! domain socket protocol, ALSA through direct Linux kernel PCM ioctls and
//! `/proc/asound`, and WASAPI through the Windows Core Audio COM interfaces.
//!
//! Enumeration reports each input device with the identifier the capture path
//! accepts, its human label, the runtime that serves it, and the real format
//! and capability bounds the device offers. A host with no input device
//! reports an empty list rather than an error, so callers can raise a scoped
//! message of their own.

/// The PCM sample encoding carried by an input capture stream or WAVE output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SampleFormat {
    /// 16-bit signed little-endian integer PCM.
    #[default]
    S16Le,
    /// 24-bit signed little-endian packed integer PCM.
    S24Le,
    /// 32-bit signed little-endian integer PCM.
    S32Le,
    /// 32-bit IEEE 754 floating-point little-endian PCM.
    F32Le,
}

impl SampleFormat {
    /// All supported sample formats in ascending precision order.
    pub const ALL: [Self; 4] = [Self::S16Le, Self::S24Le, Self::S32Le, Self::F32Le];

    /// The stable machine name of the sample format.
    pub const fn name(self) -> &'static str {
        match self {
            Self::S16Le => "s16le",
            Self::S24Le => "s24le",
            Self::S32Le => "s32le",
            Self::F32Le => "f32le",
        }
    }

    /// Significant bits per sample stored in the format.
    pub const fn bits_per_sample(self) -> u16 {
        match self {
            Self::S16Le => 16,
            Self::S24Le => 24,
            Self::S32Le | Self::F32Le => 32,
        }
    }

    /// Packed byte width of one sample in the format.
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::S16Le => 2,
            Self::S24Le => 3,
            Self::S32Le | Self::F32Le => 4,
        }
    }

    /// True for IEEE 754 floating-point PCM.
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32Le)
    }

    /// Standard RIFF WAVE `wFormatTag` (`1` = PCM, `3` = IEEE float).
    pub const fn wav_format_tag(self) -> u16 {
        if self.is_float() {
            3
        } else {
            1
        }
    }

    /// Parse a user-supplied or stored sample format name.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "s16le" | "s16" | "pcm16" | "16" | "i16" => Some(Self::S16Le),
            "s24le" | "s24" | "s24_3le" | "pcm24" | "24" | "i24" => Some(Self::S24Le),
            "s32le" | "s32" | "pcm32" | "32" | "i32" => Some(Self::S32Le),
            "f32le" | "f32" | "float32" | "float" => Some(Self::F32Le),
            _ => None,
        }
    }

    /// Infer the closest `SampleFormat` from raw bit depth and float flag.
    pub const fn from_bits(bits: u16, valid_bits: u16, is_float: bool) -> Self {
        if is_float && bits == 32 {
            Self::F32Le
        } else if bits == 24 || (bits == 32 && valid_bits == 24) {
            Self::S24Le
        } else if bits == 32 {
            Self::S32Le
        } else {
            Self::S16Le
        }
    }
}

/// Decode packed little-endian PCM bytes in `format` into lossless normalized
/// `f64` samples in `[-1.0, 1.0)`.
///
/// IEEE 754 `f64` carries 53 bits of significand precision, so every 16-bit,
/// 24-bit, 32-bit integer, and 32-bit float sample is represented bit-for-bit
/// without quantization loss.
pub fn decode_samples_f64(format: SampleFormat, bytes: &[u8], out: &mut Vec<f64>) {
    match format {
        SampleFormat::S16Le => {
            out.reserve(bytes.len() / 2);
            for chunk in bytes.chunks_exact(2) {
                let s = i16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(f64::from(s) / 32_768.0);
            }
        }
        SampleFormat::S24Le => {
            out.reserve(bytes.len() / 3);
            for chunk in bytes.chunks_exact(3) {
                let sign = if (chunk[2] & 0x80) != 0 { 0xFF } else { 0x00 };
                let s24 = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], sign]);
                out.push(f64::from(s24) / 8_388_608.0);
            }
        }
        SampleFormat::S32Le => {
            out.reserve(bytes.len() / 4);
            for chunk in bytes.chunks_exact(4) {
                let s32 = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(f64::from(s32) / 2_147_483_648.0);
            }
        }
        SampleFormat::F32Le => {
            out.reserve(bytes.len() / 4);
            for chunk in bytes.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(f64::from(v));
            }
        }
    }
}

/// Encode normalized `f64` samples into packed little-endian PCM bytes in
/// `format`.
pub fn encode_samples_f64(format: SampleFormat, samples: &[f64], out: &mut Vec<u8>) {
    out.reserve(samples.len() * format.bytes_per_sample());
    match format {
        SampleFormat::S16Le => {
            for &v in samples {
                let s = (v * 32_768.0)
                    .round()
                    .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16;
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        SampleFormat::S24Le => {
            for &v in samples {
                let s = (v * 8_388_608.0)
                    .round()
                    .clamp(-8_388_608.0, 8_388_607.0) as i32;
                let le = s.to_le_bytes();
                out.extend_from_slice(&le[..3]);
            }
        }
        SampleFormat::S32Le => {
            for &v in samples {
                let s = (v * 2_147_483_648.0)
                    .round()
                    .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        SampleFormat::F32Le => {
            for &v in samples {
                out.extend_from_slice(&(v as f32).to_le_bytes());
            }
        }
    }
}

/// Convert normalized `f64` samples into 16-bit signed PCM samples.
pub fn f64_to_i16_samples(samples: &[f64]) -> Vec<i16> {
    samples
        .iter()
        .map(|&v| {
            (v * 32_768.0)
                .round()
                .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16
        })
        .collect()
}

/// The OS audio runtime that serves an input device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InputBackend {
    /// PipeWire served through its PulseAudio-compatible socket protocol.
    PipeWire,
    /// A PulseAudio server.
    PulseAudio,
    /// Native ALSA PCM devices.
    Alsa,
    /// Windows WASAPI capture endpoints.
    Wasapi,
}

impl InputBackend {
    /// The stable machine name of the runtime.
    pub const fn name(self) -> &'static str {
        match self {
            Self::PipeWire => "pipewire",
            Self::PulseAudio => "pulseaudio",
            Self::Alsa => "alsa",
            Self::Wasapi => "wasapi",
        }
    }

    /// The label shown to the user.
    pub const fn label(self) -> &'static str {
        match self {
            Self::PipeWire => "PipeWire",
            Self::PulseAudio => "PulseAudio",
            Self::Alsa => "ALSA",
            Self::Wasapi => "WASAPI",
        }
    }

    /// Resolve a runtime name written by the user or stored in settings.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "pipewire" => Some(Self::PipeWire),
            "pulseaudio" | "pulse" => Some(Self::PulseAudio),
            "alsa" => Some(Self::Alsa),
            "wasapi" => Some(Self::Wasapi),
            _ => None,
        }
    }
}

/// Real hardware capabilities discovered for one ALSA capture device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlsaCapabilities {
    /// Smallest channel count the hardware accepts.
    pub min_channels: u16,
    /// Largest channel count the hardware accepts.
    pub max_channels: u16,
    /// Preferred native channel count inside `min_channels..=max_channels`.
    pub default_channels: u16,
    /// Smallest sample rate the hardware accepts, in Hz.
    pub min_sample_rate: u32,
    /// Largest sample rate the hardware accepts, in Hz.
    pub max_sample_rate: u32,
    /// Preferred native sample rate inside `min_sample_rate..=max_sample_rate`.
    pub default_sample_rate: u32,
    /// Supported PCM sample formats reported by the device.
    pub sample_formats: Vec<SampleFormat>,
}

/// Build [`AlsaCapabilities`] from the channel interval, rate interval, and
/// format bitmask returned by `SNDRV_PCM_IOCTL_HW_REFINE`.
pub fn alsa_capabilities_from_hw_refine(
    min_ch: u32,
    max_ch: u32,
    min_rate: u32,
    max_rate: u32,
    format_mask_bits: &[u32; 8],
) -> Option<AlsaCapabilities> {
    if max_ch == 0 || max_rate == 0 || min_ch > max_ch || min_rate > max_rate {
        return None;
    }
    let min_channels = min_ch.clamp(1, u32::from(u16::MAX)) as u16;
    let max_channels = max_ch.clamp(u32::from(min_channels), u32::from(u16::MAX)) as u16;
    let default_channels = if min_channels <= 2 && 2 <= max_channels {
        2
    } else {
        min_channels
    };
    let min_sample_rate = min_rate.max(1);
    let max_sample_rate = max_rate.max(min_sample_rate);
    let default_sample_rate = if min_sample_rate <= 48_000 && 48_000 <= max_sample_rate {
        48_000
    } else if min_sample_rate <= 44_100 && 44_100 <= max_sample_rate {
        44_100
    } else {
        max_sample_rate
    };
    let has_fmt = |id: usize| -> bool {
        let word = id / 32;
        let bit = id % 32;
        word < format_mask_bits.len() && (format_mask_bits[word] & (1u32 << bit)) != 0
    };
    let mut sample_formats = Vec::new();
    // ALSA `<sound/asound.h>` SNDRV_PCM_FORMAT_* numeric identifiers.
    if has_fmt(2) {
        sample_formats.push(SampleFormat::S16Le);
    }
    if has_fmt(32) || has_fmt(6) {
        // S24_3LE (32, packed 3-byte) or S24_LE (6, 24-bit in 32-bit container).
        sample_formats.push(SampleFormat::S24Le);
    }
    if has_fmt(10) {
        sample_formats.push(SampleFormat::S32Le);
    }
    if has_fmt(14) {
        sample_formats.push(SampleFormat::F32Le);
    }
    Some(AlsaCapabilities {
        min_channels,
        max_channels,
        default_channels,
        min_sample_rate,
        max_sample_rate,
        default_sample_rate,
        sample_formats,
    })
}

fn parse_alsa_format_token(token: &str) -> Option<SampleFormat> {
    match token.trim().to_ascii_uppercase().as_str() {
        "S16_LE" | "S16_BE" => Some(SampleFormat::S16Le),
        "S24_LE" | "S24_3LE" | "S24_BE" | "S24_3BE" => Some(SampleFormat::S24Le),
        "S32_LE" | "S32_BE" => Some(SampleFormat::S32Le),
        "FLOAT_LE" | "FLOAT_BE" => Some(SampleFormat::F32Le),
        _ => None,
    }
}

/// Parse the `Capture:` section of `/proc/asound/card<N>/stream<M>` (exposed by
/// USB audio interfaces and similar ALSA drivers) into real hardware bounds.
pub fn parse_proc_asound_stream_capture(text: &str) -> Option<AlsaCapabilities> {
    let mut in_capture = false;
    let mut min_ch = u32::MAX;
    let mut max_ch = 0u32;
    let mut min_rate = u32::MAX;
    let mut max_rate = 0u32;
    let mut formats = Vec::new();

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !raw_line.starts_with(' ') && !raw_line.starts_with('\t') {
            if trimmed.eq_ignore_ascii_case("Capture:") {
                in_capture = true;
                continue;
            }
            if trimmed.ends_with(':') {
                in_capture = false;
                continue;
            }
        }
        if !in_capture {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Channels:") {
            if let Ok(ch) = rest.trim().parse::<u32>() {
                if ch > 0 {
                    min_ch = min_ch.min(ch);
                    max_ch = max_ch.max(ch);
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("Format:") {
            for tok in rest.split(|c: char| c.is_whitespace() || c == ',') {
                if let Some(fmt) = parse_alsa_format_token(tok) {
                    if !formats.contains(&fmt) {
                        formats.push(fmt);
                    }
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("Rates:") {
            for part in rest.split(',') {
                let part = part.trim();
                if let Some((lo, hi)) = part.split_once('-') {
                    if let (Ok(a), Ok(b)) = (
                        lo.trim().split_whitespace().next().unwrap_or("").parse::<u32>(),
                        hi.trim().split_whitespace().next().unwrap_or("").parse::<u32>(),
                    ) {
                        if a > 0 && b >= a {
                            min_rate = min_rate.min(a);
                            max_rate = max_rate.max(b);
                        }
                    }
                } else if let Some(tok) = part.split_whitespace().next() {
                    if let Ok(r) = tok.parse::<u32>() {
                        if r > 0 {
                            min_rate = min_rate.min(r);
                            max_rate = max_rate.max(r);
                        }
                    }
                }
            }
        }
    }

    if max_ch == 0 || max_rate == 0 {
        return None;
    }
    formats.sort();
    let min_channels = min_ch.clamp(1, u32::from(u16::MAX)) as u16;
    let max_channels = max_ch.clamp(u32::from(min_channels), u32::from(u16::MAX)) as u16;
    let default_channels = if min_channels <= 2 && 2 <= max_channels {
        2
    } else {
        min_channels
    };
    let default_sample_rate = if min_rate <= 48_000 && 48_000 <= max_rate {
        48_000
    } else if min_rate <= 44_100 && 44_100 <= max_rate {
        44_100
    } else {
        max_rate
    };
    Some(AlsaCapabilities {
        min_channels,
        max_channels,
        default_channels,
        min_sample_rate: min_rate,
        max_sample_rate: max_rate,
        default_sample_rate,
        sample_formats: formats,
    })
}

/// Parse `/proc/asound/card<N>/pcm<M>c/sub0/hw_params` when a capture device is
/// currently held open by another process.
pub fn parse_proc_asound_hw_params(text: &str) -> Option<AlsaCapabilities> {
    let mut channels = 0u32;
    let mut rate = 0u32;
    let mut formats = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("channels:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(ch) = tok.parse::<u32>() {
                    channels = ch;
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("rate:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(r) = tok.parse::<u32>() {
                    rate = r;
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("format:") {
            if let Some(fmt) = parse_alsa_format_token(rest) {
                if !formats.contains(&fmt) {
                    formats.push(fmt);
                }
            }
        }
    }
    if channels == 0 || rate == 0 {
        return None;
    }
    let ch = channels.clamp(1, u32::from(u16::MAX)) as u16;
    Some(AlsaCapabilities {
        min_channels: ch,
        max_channels: ch,
        default_channels: ch,
        min_sample_rate: rate,
        max_sample_rate: rate,
        default_sample_rate: rate,
        sample_formats: formats,
    })
}

/// One selectable audio input device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputDevice {
    /// The identifier the capture path accepts.
    pub id: String,
    /// The human-readable device label.
    pub name: String,
    /// The runtime that serves the device.
    pub backend: InputBackend,
    /// The native channel count the device offers.
    pub channels: u16,
    /// The native sample rate the device offers, in Hz.
    pub sample_rate: u32,
    /// True for the runtime's default input device.
    pub is_default: bool,
    /// Smallest channel count the device accepts (discovered where available).
    pub min_channels: u16,
    /// Largest channel count the device accepts (discovered where available).
    pub max_channels: u16,
    /// Smallest sample rate the device accepts, in Hz.
    pub min_sample_rate: u32,
    /// Largest sample rate the device accepts, in Hz.
    pub max_sample_rate: u32,
    /// Sample formats the device supports natively.
    pub sample_formats: Vec<SampleFormat>,
}

/// A parsed ALSA PCM table row from `/proc/asound/pcm`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlsaPcmRow {
    /// The card number as the kernel numbers it.
    pub card: u32,
    /// The device number inside the card.
    pub device: u32,
    /// The card label.
    pub card_name: String,
    /// The device label.
    pub device_name: String,
    /// True when the device can record.
    pub capture: bool,
}

impl AlsaPcmRow {
    /// The ALSA PCM identifier that opens this device.
    pub fn alsa_name(&self) -> String {
        format!("hw:{},{}", self.card, self.device)
    }
}

/// Parse the `/proc/asound/pcm` table into its rows.
///
/// Each row reads `<card>-<device>: <card name> : <device name> : <streams>`,
/// where the stream list names `playback` and `capture` counts.
pub fn parse_proc_asound_pcm(text: &str) -> Vec<AlsaPcmRow> {
    let mut rows = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(3, ':');
        let Some(index) = parts.next() else { continue };
        let Some(card_name) = parts.next() else { continue };
        let Some(rest) = parts.next() else { continue };
        let mut rest_parts = rest.splitn(2, ':');
        let device_name = rest_parts.next().unwrap_or("").trim().to_owned();
        let streams = rest_parts.next().unwrap_or("");
        let Some((card, device)) = index.trim().split_once('-') else {
            continue;
        };
        let (Ok(card), Ok(device)) = (card.trim().parse::<u32>(), device.trim().parse::<u32>())
        else {
            continue;
        };
        rows.push(AlsaPcmRow {
            card,
            device,
            card_name: card_name.trim().to_owned(),
            device_name,
            capture: streams.split_whitespace().any(|word| word == "capture"),
        });
    }
    rows
}

/// Map the `/proc/asound/cards` table to card numbers and long labels.
pub fn parse_proc_asound_card_labels(text: &str) -> Vec<(u32, String)> {
    let mut cards = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        let Some(first) = trimmed.chars().next() else {
            continue;
        };
        if !first.is_ascii_digit() || !trimmed.contains('[') || !trimmed.contains("]:") {
            continue;
        }
        let (number, rest) = trimmed.split_once(' ').unwrap_or((trimmed, ""));
        let Ok(number) = number.trim().parse::<u32>() else {
            continue;
        };
        let Some((_, label)) = rest.split_once("]:") else {
            continue;
        };
        let label = label.trim();
        if !label.is_empty() {
            cards.push((number, label.to_owned()));
        }
    }
    cards
}

/// Build an ALSA [`InputDevice`] from `/proc/asound/pcm` metadata and an
/// optional real hardware capability probe.
///
/// When capability discovery fails (`caps` is `None`), all numeric bounds are
/// reported as `0` and `sample_formats` is empty rather than fabricating
/// fixed hardware limits.
pub fn alsa_input_device_from_probe(
    row: &AlsaPcmRow,
    name: String,
    caps: Option<AlsaCapabilities>,
) -> InputDevice {
    if let Some(caps) = caps {
        InputDevice {
            id: row.alsa_name(),
            name,
            backend: InputBackend::Alsa,
            channels: caps.default_channels,
            sample_rate: caps.default_sample_rate,
            is_default: false,
            min_channels: caps.min_channels,
            max_channels: caps.max_channels,
            min_sample_rate: caps.min_sample_rate,
            max_sample_rate: caps.max_sample_rate,
            sample_formats: caps.sample_formats,
        }
    } else {
        InputDevice {
            id: row.alsa_name(),
            name,
            backend: InputBackend::Alsa,
            channels: 0,
            sample_rate: 0,
            is_default: false,
            min_channels: 0,
            max_channels: 0,
            min_sample_rate: 0,
            max_sample_rate: 0,
            sample_formats: Vec::new(),
        }
    }
}

/// Build a PipeWire/PulseAudio [`InputDevice`] reporting only the backend's
/// actual source capabilities without inflating channel counts, sample rates,
/// or unprobed sample formats.
pub fn pulse_input_device_from_source(
    id: String,
    name: String,
    pipewire: bool,
    channels: u16,
    sample_rate: u32,
    sample_format: SampleFormat,
    is_default: bool,
) -> InputDevice {
    let backend = if pipewire {
        InputBackend::PipeWire
    } else {
        InputBackend::PulseAudio
    };
    if channels == 0 || sample_rate == 0 {
        return InputDevice {
            id,
            name,
            backend,
            channels: 0,
            sample_rate: 0,
            is_default,
            min_channels: 0,
            max_channels: 0,
            min_sample_rate: 0,
            max_sample_rate: 0,
            sample_formats: Vec::new(),
        };
    }
    InputDevice {
        id,
        name,
        backend,
        channels,
        sample_rate,
        is_default,
        min_channels: channels,
        max_channels: channels,
        min_sample_rate: sample_rate,
        max_sample_rate: sample_rate,
        sample_formats: vec![sample_format],
    }
}

/// Build a WASAPI [`InputDevice`] reporting only the endpoint's actual
/// `GetMixFormat` capabilities without inflating channel counts, sample rates,
/// or unprobed sample formats.
pub fn wasapi_input_device_from_endpoint(
    id: String,
    name: String,
    channels: u16,
    sample_rate: u32,
    sample_format: SampleFormat,
    is_default: bool,
) -> InputDevice {
    if channels == 0 || sample_rate == 0 {
        return InputDevice {
            id,
            name,
            backend: InputBackend::Wasapi,
            channels: 0,
            sample_rate: 0,
            is_default,
            min_channels: 0,
            max_channels: 0,
            min_sample_rate: 0,
            max_sample_rate: 0,
            sample_formats: Vec::new(),
        };
    }
    InputDevice {
        id,
        name,
        backend: InputBackend::Wasapi,
        channels,
        sample_rate,
        is_default,
        min_channels: channels,
        max_channels: channels,
        min_sample_rate: sample_rate,
        max_sample_rate: sample_rate,
        sample_formats: vec![sample_format],
    }
}

/// Enumerate every audio input device the host offers.
///
/// A host with no input device returns an empty list; the caller decides how
/// to report that, so one missing device never degrades another source.
pub fn list_input_devices() -> Vec<InputDevice> {
    let mut devices = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for device in platform::list_devices() {
        if seen.insert(device.id.clone()) {
            devices.push(device);
        }
    }
    // If the host exposes input devices (e.g., ALSA-only without a sound
    // server default marker) and none carried `is_default`, designate the
    // primary capture device as the default so default selection is explicit.
    if !devices.is_empty() && !devices.iter().any(|d| d.is_default) {
        devices[0].is_default = true;
    }
    devices.sort_by(|a, b| {
        b.is_default
            .cmp(&a.is_default)
            .then_with(|| a.backend.name().cmp(b.backend.name()))
            .then_with(|| a.name.cmp(&b.name))
    });
    devices
}

/// A live capture from one audio input device.
///
/// The stream preserves the full bit depth of the opened device (including
/// 24-bit and 32-bit PCM as well as 32-bit IEEE float) via
/// [`InputStream::read_f64`], and also provides [`InputStream::read`] for
/// 16-bit PCM callers.
pub struct InputStream {
    inner: platform::Stream,
}

impl InputStream {
    /// Open one input device by identifier at a requested rate and channel
    /// count using the default 16-bit PCM format.
    ///
    /// An empty `device_id` (or `"default"`) opens the host's default input
    /// device. A `sample_rate` or `channels` of zero asks the device for its
    /// native format.
    pub fn open(device_id: &str, sample_rate: u32, channels: u16) -> Result<Self, String> {
        Self::open_with_format(device_id, sample_rate, channels, SampleFormat::S16Le)
    }

    /// Open one input device by identifier at a requested rate, channel count,
    /// and sample format.
    ///
    /// An empty `device_id` (or `"default"`) opens the host's default input
    /// device rather than failing. The opened format is reported by
    /// [`InputStream::sample_rate`], [`InputStream::channels`], and
    /// [`InputStream::sample_format`].
    pub fn open_with_format(
        device_id: &str,
        sample_rate: u32,
        channels: u16,
        sample_format: SampleFormat,
    ) -> Result<Self, String> {
        let device_id = device_id.trim();
        let inner = if device_id.is_empty() || device_id.eq_ignore_ascii_case("default") {
            platform::Stream::open_default(sample_rate, channels, sample_format)?
        } else {
            platform::Stream::open(device_id, sample_rate, channels, sample_format)?
        };
        Ok(Self { inner })
    }

    /// The sample rate the device delivered, in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.inner.sample_rate()
    }

    /// The channel count the device delivered.
    pub fn channels(&self) -> u16 {
        self.inner.channels()
    }

    /// The sample format the device was opened with.
    pub fn sample_format(&self) -> SampleFormat {
        self.inner.sample_format()
    }

    /// The runtime serving the open device.
    pub fn backend(&self) -> InputBackend {
        self.inner.backend()
    }

    /// The label of the open device.
    pub fn device_label(&self) -> &str {
        self.inner.device_label()
    }

    /// Drain the audio captured since the last call as lossless normalized
    /// interleaved `f64` samples in `[-1.0, 1.0)`.
    pub fn read_f64(&self) -> Vec<f64> {
        self.inner.read_f64()
    }

    /// Drain the audio captured since the last call as interleaved PCM16.
    pub fn read(&self) -> Vec<i16> {
        f64_to_i16_samples(&self.inner.read_f64())
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use super::{InputBackend, InputDevice, SampleFormat};
    use crate::audio_linux::{
        list_pulse_sources_native, pipewire_daemon_active, probe_alsa_device_capabilities,
        LinuxAudioCapture,
    };

    /// True when a source name names a monitor of an output stream.
    ///
    /// A monitor carries the desktop output back into the server; it is an
    /// output tap, not an input device a microphone can be taken from.
    fn is_monitor_source(name: &str) -> bool {
        let name = name.trim();
        name.ends_with(".monitor") || name.starts_with("@DEFAULT_MONITOR@")
    }

    /// The label shown for a PulseAudio source name.
    fn pulse_source_label(name: &str) -> String {
        let trimmed = name.trim_start_matches('@').trim_end_matches('@');
        let readable = trimmed
            .split('.')
            .map(|part| {
                if part.starts_with("alsa_input") {
                    part.trim_start_matches("alsa_input.").replace('-', " ")
                } else {
                    part.replace('-', " ")
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        if readable.trim().is_empty() {
            name.to_owned()
        } else {
            readable
        }
    }

    pub(super) fn list_devices() -> Vec<InputDevice> {
        let mut devices = Vec::new();
        // PipeWire and PulseAudio sources discovered over the native Unix
        // domain socket protocol (zero `dlopen`, zero subprocesses).
        let pipewire = pipewire_daemon_active();
        for source in list_pulse_sources_native() {
            // A monitor is an output tap, not an input device.
            if is_monitor_source(&source.name) {
                continue;
            }
            let name = if source.description.trim().is_empty() {
                pulse_source_label(&source.name)
            } else {
                source.description.clone()
            };
            devices.push(super::pulse_input_device_from_source(
                source.name.clone(),
                name,
                pipewire,
                source.channels,
                source.rate,
                source.sample_format,
                source.is_default,
            ));
        }
        // ALSA PCM devices the kernel exposes, probing real hardware
        // capabilities via `SNDRV_PCM_IOCTL_HW_REFINE` and `/proc/asound`.
        if let Ok(pcm) = std::fs::read_to_string("/proc/asound/pcm") {
            let labels = std::fs::read_to_string("/proc/asound/cards")
                .map(|text| super::parse_proc_asound_card_labels(&text))
                .unwrap_or_default();
            for row in super::parse_proc_asound_pcm(&pcm) {
                if !row.capture {
                    continue;
                }
                let card_label = labels
                    .iter()
                    .find(|(number, _)| *number == row.card)
                    .map(|(_, label)| label.clone())
                    .unwrap_or_else(|| row.card_name.clone());
                let name = if row.device_name.is_empty() {
                    card_label.clone()
                } else {
                    format!("{} {}", card_label, row.device_name)
                };
                let caps = probe_alsa_device_capabilities(row.card, row.device);
                devices.push(super::alsa_input_device_from_probe(&row, name, caps));
            }
        }
        devices
    }

    pub(super) struct Stream {
        capture: LinuxAudioCapture,
    }

    impl Stream {
        pub(super) fn open_default(
            sample_rate: u32,
            channels: u16,
            sample_format: SampleFormat,
        ) -> Result<Self, String> {
            let rate = if sample_rate == 0 { 48_000 } else { sample_rate };
            let ch = if channels == 0 { 2 } else { channels.max(1) };
            LinuxAudioCapture::open_default_capture_device_with_format(rate, ch, sample_format)
                .map(|capture| Self { capture })
                .ok_or_else(|| "No default audio input device could be opened".to_owned())
        }

        pub(super) fn open(
            device_id: &str,
            sample_rate: u32,
            channels: u16,
            sample_format: SampleFormat,
        ) -> Result<Self, String> {
            let rate = if sample_rate == 0 { 48_000 } else { sample_rate };
            let ch = if channels == 0 { 2 } else { channels.max(1) };
            LinuxAudioCapture::open_capture_device_with_format(device_id, rate, ch, sample_format)
                .map(|capture| Self { capture })
                .ok_or_else(|| format!("The audio input device '{device_id}' could not be opened"))
        }

        pub(super) fn sample_rate(&self) -> u32 {
            self.capture.sample_rate()
        }

        pub(super) fn channels(&self) -> u16 {
            self.capture.channels()
        }

        pub(super) fn sample_format(&self) -> SampleFormat {
            self.capture.sample_format()
        }

        pub(super) fn backend(&self) -> InputBackend {
            match self.capture.backend() {
                crate::audio_linux::LinuxAudioBackend::PipeWirePulse => InputBackend::PipeWire,
                crate::audio_linux::LinuxAudioBackend::PulseAudio => InputBackend::PulseAudio,
                crate::audio_linux::LinuxAudioBackend::Alsa => InputBackend::Alsa,
            }
        }

        pub(super) fn device_label(&self) -> &str {
            self.capture.device_label()
        }

        pub(super) fn read_f64(&self) -> Vec<f64> {
            self.capture.read_f64()
        }
    }
}

#[cfg(windows)]
mod platform {
    use super::{InputBackend, InputDevice, SampleFormat};
    use crate::capture_win::{open_capture_endpoints, WasapiMicCapture};
    use std::sync::Arc;

    pub(super) fn list_devices() -> Vec<InputDevice> {
        open_capture_endpoints()
            .into_iter()
            .map(|endpoint| {
                super::wasapi_input_device_from_endpoint(
                    endpoint.id,
                    endpoint.name,
                    endpoint.channels,
                    endpoint.sample_rate,
                    endpoint.sample_format,
                    endpoint.is_default,
                )
            })
            .collect()
    }

    pub(super) struct Stream {
        capture: Arc<WasapiMicCapture>,
    }

    impl Stream {
        pub(super) fn open_default(
            sample_rate: u32,
            channels: u16,
            sample_format: SampleFormat,
        ) -> Result<Self, String> {
            let capture =
                WasapiMicCapture::open_default_with_format(sample_rate, channels, sample_format)
                    .ok_or_else(|| "No default audio input device could be opened".to_owned())?;
            Ok(Self {
                capture: Arc::new(capture),
            })
        }

        pub(super) fn open(
            device_id: &str,
            sample_rate: u32,
            channels: u16,
            sample_format: SampleFormat,
        ) -> Result<Self, String> {
            let capture = WasapiMicCapture::open_endpoint_with_format(
                device_id,
                sample_rate,
                channels,
                sample_format,
            )
            .ok_or_else(|| format!("The audio input device '{device_id}' could not be opened"))?;
            Ok(Self {
                capture: Arc::new(capture),
            })
        }

        pub(super) fn sample_rate(&self) -> u32 {
            self.capture.sample_rate()
        }

        pub(super) fn channels(&self) -> u16 {
            self.capture.channels()
        }

        pub(super) fn sample_format(&self) -> SampleFormat {
            self.capture.sample_format()
        }

        pub(super) fn backend(&self) -> InputBackend {
            InputBackend::Wasapi
        }

        pub(super) fn device_label(&self) -> &str {
            self.capture.device_label()
        }

        pub(super) fn read_f64(&self) -> Vec<f64> {
            self.capture.read_native_f64()
        }
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
mod platform {
    use super::{InputBackend, InputDevice, SampleFormat};

    pub(super) fn list_devices() -> Vec<InputDevice> {
        Vec::new()
    }

    pub(super) struct Stream;

    impl Stream {
        pub(super) fn open_default(
            _sample_rate: u32,
            _channels: u16,
            _sample_format: SampleFormat,
        ) -> Result<Self, String> {
            Err("No audio input runtime is available on this platform".into())
        }

        pub(super) fn open(
            _device_id: &str,
            _sample_rate: u32,
            _channels: u16,
            _sample_format: SampleFormat,
        ) -> Result<Self, String> {
            Err("No audio input runtime is available on this platform".into())
        }

        pub(super) fn sample_rate(&self) -> u32 {
            0
        }

        pub(super) fn channels(&self) -> u16 {
            0
        }

        pub(super) fn sample_format(&self) -> SampleFormat {
            SampleFormat::S16Le
        }

        pub(super) fn backend(&self) -> InputBackend {
            InputBackend::Alsa
        }

        pub(super) fn device_label(&self) -> &str {
            ""
        }

        pub(super) fn read_f64(&self) -> Vec<f64> {
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proc_asound_pcm_parser_reads_capture_devices() {
        let sample = "\
00-00: HDA Intel PCH : ALC295 Analog : playback 1 : capture 1
00-01: HDA Intel PCH : ALC295 Digital : playback 1
01-00: USB Audio : USB Audio : playback 1 : capture 1
";
        let rows = parse_proc_asound_pcm(sample);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].alsa_name(), "hw:0,0");
        assert_eq!(rows[0].card_name, "HDA Intel PCH");
        assert_eq!(rows[0].device_name, "ALC295 Analog");
        assert!(rows[0].capture);
        assert!(!rows[1].capture);
        assert_eq!(rows[2].alsa_name(), "hw:1,0");
        assert!(rows[2].capture);
    }

    #[test]
    fn proc_asound_card_labels_map_numbers_to_names() {
        let sample = "\
 0 [PCH            ]: HDA-Intel - HDA Intel PCH
                      HDA Intel PCH at 0xdf220000 irq 142
 1 [USB            ]: USB Audio
                      USB  Audio 1.00
";
        assert_eq!(
            parse_proc_asound_card_labels(sample),
            vec![
                (0, "HDA-Intel - HDA Intel PCH".to_owned()),
                (1, "USB Audio".to_owned())
            ]
        );
    }

    #[test]
    fn backend_names_round_trip() {
        for backend in [
            InputBackend::PipeWire,
            InputBackend::PulseAudio,
            InputBackend::Alsa,
            InputBackend::Wasapi,
        ] {
            assert_eq!(InputBackend::parse(backend.name()), Some(backend));
        }
        assert_eq!(InputBackend::parse("PULSE"), Some(InputBackend::PulseAudio));
        assert_eq!(InputBackend::parse("nonsense"), None);
    }

    #[test]
    fn sample_format_24bit_round_trips_bit_exact_including_lsbs() {
        // Test critical 24-bit values whose low 8 bits are destroyed by 16-bit truncation.
        let raw_samples: &[i32] = &[
            -8_388_608, // -2^23 (full-scale negative)
            -8_388_607, // -2^23 + 1
            -257,       // low byte nonzero
            -1,         // -1 LSB
            0,
            1,          // +1 LSB (0x000001 -> 0 in 16-bit)
            127,        // 0x00007F -> 0 in 16-bit
            255,        // 0x0000FF -> 0 in 16-bit
            0x12_3456,  // arbitrary 24-bit value
            8_388_607,  // 2^23 - 1 (full-scale positive)
        ];
        let mut raw_bytes = Vec::with_capacity(raw_samples.len() * 3);
        for &s in raw_samples {
            let le = s.to_le_bytes();
            raw_bytes.extend_from_slice(&le[..3]);
        }
        let mut decoded = Vec::new();
        decode_samples_f64(SampleFormat::S24Le, &raw_bytes, &mut decoded);
        assert_eq!(decoded.len(), raw_samples.len());
        let mut reencoded = Vec::new();
        encode_samples_f64(SampleFormat::S24Le, &decoded, &mut reencoded);
        assert_eq!(reencoded, raw_bytes);
    }

    #[test]
    fn sample_formats_parse_and_round_trip() {
        for fmt in SampleFormat::ALL {
            assert_eq!(SampleFormat::parse(fmt.name()), Some(fmt));
        }
        assert_eq!(SampleFormat::parse("pcm24"), Some(SampleFormat::S24Le));
        assert_eq!(SampleFormat::parse("24"), Some(SampleFormat::S24Le));
        assert_eq!(SampleFormat::parse("float32"), Some(SampleFormat::F32Le));
        assert_eq!(SampleFormat::parse("invalid"), None);
    }

    #[test]
    fn alsa_hw_refine_capabilities_discover_multichannel_and_24bit() {
        let mut mask = [0u32; 8];
        // S16_LE (2), S32_LE (10), FLOAT_LE (14), S24_3LE (32 -> word 1 bit 0).
        mask[0] = (1 << 2) | (1 << 10) | (1 << 14);
        mask[1] = 1 << 0;
        let caps = alsa_capabilities_from_hw_refine(1, 16, 44_100, 192_000, &mask).unwrap();
        assert_eq!(caps.min_channels, 1);
        assert_eq!(caps.max_channels, 16);
        assert_eq!(caps.default_channels, 2);
        assert_eq!(caps.min_sample_rate, 44_100);
        assert_eq!(caps.max_sample_rate, 192_000);
        assert_eq!(caps.default_sample_rate, 48_000);
        assert_eq!(
            caps.sample_formats,
            vec![
                SampleFormat::S16Le,
                SampleFormat::S24Le,
                SampleFormat::S32Le,
                SampleFormat::F32Le
            ]
        );
    }

    #[test]
    fn proc_asound_stream_parser_reads_real_capture_capabilities() {
        let stream_text = "\
Focusrite Scarlett 18i20 at usb-0000:00:14.0-2, high speed : USB Audio

Playback:
  Status: Stop
  Interface 1
    Altset 1
    Format: S32_LE
    Channels: 20
    Rates: 44100, 48000

Capture:
  Status: Stop
  Interface 2
    Altset 1
    Format: S24_3LE
    Channels: 18
    Endpoint: 0x82 (18 IN) (ASYNC)
    Rates: 44100, 48000, 88200, 96000, 176400, 192000
";
        let caps = parse_proc_asound_stream_capture(stream_text).unwrap();
        assert_eq!(caps.min_channels, 18);
        assert_eq!(caps.max_channels, 18);
        assert_eq!(caps.default_channels, 18);
        assert_eq!(caps.min_sample_rate, 44_100);
        assert_eq!(caps.max_sample_rate, 192_000);
        assert_eq!(caps.default_sample_rate, 48_000);
        assert_eq!(caps.sample_formats, vec![SampleFormat::S24Le]);
    }

    #[test]
    fn proc_asound_hw_params_parser_reads_active_capture_format() {
        let hw = "\
access: MMAP_INTERLEAVED
format: S24_LE
subformat: STD
channels: 4
rate: 96000 (96000/1)
period_size: 1024
buffer_size: 4096
";
        let caps = parse_proc_asound_hw_params(hw).unwrap();
        assert_eq!(caps.default_channels, 4);
        assert_eq!(caps.default_sample_rate, 96_000);
        assert_eq!(caps.sample_formats, vec![SampleFormat::S24Le]);
    }

    #[test]
    fn alsa_enumeration_does_not_fabricate_capabilities_when_discovery_fails() {
        let row = AlsaPcmRow {
            card: 1,
            device: 0,
            card_name: "USB Audio".to_owned(),
            device_name: "USB Audio".to_owned(),
            capture: true,
        };
        let undiscovered = alsa_input_device_from_probe(&row, "USB Audio".to_owned(), None);
        assert_eq!(undiscovered.id, "hw:1,0");
        assert_eq!(undiscovered.backend, InputBackend::Alsa);
        assert_eq!(undiscovered.channels, 0);
        assert_eq!(undiscovered.sample_rate, 0);
        assert_eq!(undiscovered.min_channels, 0);
        assert_eq!(undiscovered.max_channels, 0);
        assert_eq!(undiscovered.min_sample_rate, 0);
        assert_eq!(undiscovered.max_sample_rate, 0);
        assert!(
            undiscovered.sample_formats.is_empty(),
            "failed discovery must not fabricate S16Le or any other format"
        );

        let partial = alsa_input_device_from_probe(
            &row,
            "USB Audio".to_owned(),
            Some(AlsaCapabilities {
                min_channels: 2,
                max_channels: 2,
                default_channels: 2,
                min_sample_rate: 44_100,
                max_sample_rate: 192_000,
                default_sample_rate: 48_000,
                sample_formats: Vec::new(),
            }),
        );
        assert!(
            partial.sample_formats.is_empty(),
            "empty discovered format set must not be backfilled with fabricated S16Le"
        );
    }

    #[test]
    fn pulse_and_wasapi_capability_reporting_never_inflates_backend_values() {
        let pulse_mono = pulse_input_device_from_source(
            "alsa_input.usb-mic".to_owned(),
            "USB Mic".to_owned(),
            true,
            1,
            16_000,
            SampleFormat::S16Le,
            true,
        );
        assert_eq!(pulse_mono.backend, InputBackend::PipeWire);
        assert_eq!(pulse_mono.channels, 1);
        assert_eq!(pulse_mono.min_channels, 1);
        assert_eq!(pulse_mono.max_channels, 1, "must not inflate to 32");
        assert_eq!(pulse_mono.sample_rate, 16_000);
        assert_eq!(pulse_mono.min_sample_rate, 16_000);
        assert_eq!(
            pulse_mono.max_sample_rate, 16_000,
            "must not inflate to 384000"
        );
        assert_eq!(pulse_mono.sample_formats, vec![SampleFormat::S16Le]);

        let pulse_multich = pulse_input_device_from_source(
            "alsa_input.interface".to_owned(),
            "18ch Interface".to_owned(),
            false,
            18,
            192_000,
            SampleFormat::S24Le,
            false,
        );
        assert_eq!(pulse_multich.backend, InputBackend::PulseAudio);
        assert_eq!(pulse_multich.max_channels, 18);
        assert_eq!(pulse_multich.max_sample_rate, 192_000);
        assert_eq!(pulse_multich.sample_formats, vec![SampleFormat::S24Le]);

        let pulse_unknown = pulse_input_device_from_source(
            "unknown".to_owned(),
            "Unknown".to_owned(),
            true,
            0,
            0,
            SampleFormat::S16Le,
            false,
        );
        assert_eq!(pulse_unknown.max_channels, 0);
        assert_eq!(pulse_unknown.max_sample_rate, 0);
        assert!(pulse_unknown.sample_formats.is_empty());

        let wasapi_stereo = wasapi_input_device_from_endpoint(
            "{0.0.1.00000000}.{abc}".to_owned(),
            "Headset Mic".to_owned(),
            2,
            48_000,
            SampleFormat::F32Le,
            true,
        );
        assert_eq!(wasapi_stereo.backend, InputBackend::Wasapi);
        assert_eq!(wasapi_stereo.channels, 2);
        assert_eq!(wasapi_stereo.min_channels, 2);
        assert_eq!(wasapi_stereo.max_channels, 2, "must not inflate to 8");
        assert_eq!(wasapi_stereo.sample_rate, 48_000);
        assert_eq!(wasapi_stereo.min_sample_rate, 48_000);
        assert_eq!(wasapi_stereo.max_sample_rate, 48_000);
        assert_eq!(wasapi_stereo.sample_formats, vec![SampleFormat::F32Le]);

        let wasapi_unknown = wasapi_input_device_from_endpoint(
            "{0.0.1.00000000}.{def}".to_owned(),
            "Unqueried Mic".to_owned(),
            0,
            0,
            SampleFormat::S16Le,
            false,
        );
        assert_eq!(wasapi_unknown.max_channels, 0);
        assert_eq!(wasapi_unknown.max_sample_rate, 0);
        assert!(wasapi_unknown.sample_formats.is_empty());
    }
}
