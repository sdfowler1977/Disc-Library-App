//! Pure-Rust audio codecs, resampling, and format dispatch.
//!
//! Every codec in this module runs in process with zero external tools or
//! runtime libraries. Decoders and encoders preserve channel counts, sample
//! precision, language codes, and track titles across lossless and lossy
//! audio streams and containers.

pub mod aiff;
pub mod alac;
pub mod flac;
pub mod mpeg_audio;
mod mpeg_tables;
pub mod ogg;
pub mod opus;
mod opus_tables;

use std::f64::consts::PI;
use std::path::Path;

/// One decoded or ready-to-encode PCM audio track in interleaved `f32` samples
/// normalized to `[-1.0, 1.0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct PcmTrack {
    pub sample_rate: u32,
    pub channels: usize,
    pub samples: Vec<f32>,
    pub language: [u8; 3],
    pub name: String,
    /// The bit depth the samples were stored at in their source container.
    ///
    /// A lossless writer uses this to keep the source width; a codec with no
    /// fixed width reports the width its decoder produced.
    pub bit_depth: u8,
    /// True when the source stored the samples as IEEE floats rather than
    /// integers. A float-capable writer keeps the float layout; an integer
    /// writer quantizes.
    pub float: bool,
}

impl PcmTrack {
    pub fn new(sample_rate: u32, channels: usize, samples: Vec<f32>) -> Self {
        Self {
            sample_rate: sample_rate.max(1),
            channels: channels.max(1),
            samples,
            language: *b"und",
            name: "Sound".to_owned(),
            bit_depth: 24,
            float: false,
        }
    }

    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels.max(1)
    }
}

/// Supported audio and media container output formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioFormat {
    Wav,
    Aiff,
    Aifc,
    Flac,
    Alac,
    M4a,
    Mp3,
    Mp2,
    Aac,
    Ac3,
    Ogg,
    Opus,
    Mp4,
    Mkv,
    Mov,
}

/// All selectable output format identifiers accepted by CLI, RPC, settings,
/// and UI controls. `source` keeps the input's own container.
pub const FORMAT_CHOICES: &[&str] = &[
    "source", "auto", "wav", "wave", "flac", "alac", "m4a", "m4b", "mp3", "mp2", "aac", "ac3",
    "aif", "aiff", "aifc", "ogg", "oga", "opus", "mp4", "m4v", "mkv", "mka", "mov",
];

/// Compact ordered format cycle used by compact GUI buttons.
pub const FORMAT_CYCLE: &[&str] = &[
    "auto", "wav", "flac", "alac", "m4a", "mp3", "mp2", "aac", "ac3", "aiff", "ogg", "opus", "mp4",
    "mkv", "mov",
];

impl AudioFormat {
    /// Resolve a format from a file extension (without leading dot).
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext
            .trim()
            .trim_start_matches('.')
            .to_ascii_lowercase()
            .as_str()
        {
            "wav" | "wave" => Some(Self::Wav),
            "aif" | "aiff" => Some(Self::Aiff),
            "aifc" => Some(Self::Aifc),
            "flac" => Some(Self::Flac),
            "alac" => Some(Self::Alac),
            "m4a" | "m4b" => Some(Self::M4a),
            "mp3" => Some(Self::Mp3),
            "mp2" => Some(Self::Mp2),
            "aac" => Some(Self::Aac),
            "ac3" => Some(Self::Ac3),
            "ogg" | "oga" => Some(Self::Ogg),
            "opus" => Some(Self::Opus),
            "mp4" | "m4v" => Some(Self::Mp4),
            "mkv" | "mka" => Some(Self::Mkv),
            "mov" => Some(Self::Mov),
            _ => None,
        }
    }

    /// Resolve a format from an output file path's extension.
    pub fn from_path(path: &Path) -> Option<Self> {
        path.extension()
            .and_then(|ext| ext.to_str())
            .and_then(Self::from_extension)
    }

    /// Resolve a format from an option value; returns `Ok(None)` for `"auto"`.
    pub fn parse_option(value: &str) -> Result<Option<Self>, String> {
        let trimmed = value.trim().to_ascii_lowercase();
        if trimmed.is_empty() || trimmed == "auto" {
            return Ok(None);
        }
        Self::from_extension(&trimmed).map(Some).ok_or_else(|| {
            format!(
                "Unsupported audio format {value:?}; supported formats: wav, flac, alac, m4a, mp3, mp2, aac, ac3, aiff, aifc, ogg, opus, mp4, mkv, mov"
            )
        })
    }

    /// Canonical file extension (without dot) for this format.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Aiff => "aiff",
            Self::Aifc => "aifc",
            Self::Flac => "flac",
            Self::Alac => "alac",
            Self::M4a => "m4a",
            Self::Mp3 => "mp3",
            Self::Mp2 => "mp2",
            Self::Aac => "aac",
            Self::Ac3 => "ac3",
            Self::Ogg => "ogg",
            Self::Opus => "opus",
            Self::Mp4 => "mp4",
            Self::Mkv => "mkv",
            Self::Mov => "mov",
        }
    }

    /// Whether this format is a container capable of carrying video streams.
    pub fn supports_video(self) -> bool {
        matches!(self, Self::Mp4 | Self::Mkv | Self::Mov)
    }

    /// Whether this format preserves multiple distinct audio tracks.
    pub fn supports_multi_track(self) -> bool {
        matches!(
            self,
            Self::Alac | Self::M4a | Self::Ogg | Self::Opus | Self::Mp4 | Self::Mkv | Self::Mov
        )
    }

    /// Resolve the requested output path against an optional explicit `format`
    /// option, refusing unsupported extensions and any extension/format
    /// mismatch so encoded bytes always match the destination path.
    pub fn resolve_output(path: &Path, format_opt: Option<&str>) -> Result<Self, String> {
        let path_fmt = Self::from_path(path).ok_or_else(|| {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("<none>");
            format!(
                "Unsupported output extension .{ext}; supported formats: wav, flac, alac, m4a, mp3, mp2, aac, ac3, aiff, aifc, ogg, opus, mp4, mkv, mov"
            )
        })?;
        if let Some(raw) = format_opt {
            if let Some(explicit) = Self::parse_option(raw)? {
                // `.m4a` and `.mp4` are the same ISO base media family,
                // `.aif`/`.aifc` are the same AIFF family, and Ogg Opus
                // rides in the same `OggS` container as `.ogg`/`.oga`.
                let compatible = explicit == path_fmt
                    || (explicit == Self::Aiff && path_fmt == Self::Aifc)
                    || (explicit == Self::Aifc && path_fmt == Self::Aiff)
                    || (explicit == Self::Opus && path_fmt == Self::Ogg)
                    || ((explicit == Self::M4a || explicit == Self::Mp4)
                        && (path_fmt == Self::M4a || path_fmt == Self::Mp4));
                if !compatible {
                    return Err(format!(
                        "Requested format '{}' does not match output extension '.{}'",
                        explicit.extension(),
                        path_fmt.extension()
                    ));
                }
            }
        }
        Ok(path_fmt)
    }
}

/// Normalize an ISO 639-2 or BCP-47 language tag to 3-letter lowercase ASCII bytes.
pub fn normalize_language_code(raw: &str) -> [u8; 3] {
    let trimmed = raw.trim().to_ascii_lowercase();
    let primary = trimmed.split(['-', '_']).next().unwrap_or("");
    let b = primary.as_bytes();
    if b.len() == 2 {
        return match b {
            b"en" => *b"eng",
            b"es" => *b"spa",
            b"fr" => *b"fra",
            b"de" => *b"deu",
            b"it" => *b"ita",
            b"pt" => *b"por",
            b"ja" => *b"jpn",
            b"zh" => *b"zho",
            b"ko" => *b"kor",
            b"ru" => *b"rus",
            b"nl" => *b"nld",
            b"pl" => *b"pol",
            b"sv" => *b"swe",
            _ => *b"und",
        };
    }
    if b.len() >= 3 && b[..3].iter().all(u8::is_ascii_alphabetic) {
        let code = [b[0], b[1], b[2]];
        return match &code {
            b"fre" => *b"fra",
            b"ger" => *b"deu",
            b"dut" => *b"nld",
            b"chi" => *b"zho",
            b"cze" => *b"ces",
            b"gre" => *b"ell",
            _ => code,
        };
    }
    *b"und"
}

/// Order audio tracks with the primary English track first, followed by
/// remaining English tracks, followed by other languages in original order.
pub fn order_english_first<T>(
    tracks: &mut Vec<T>,
    language_of: impl Fn(&T) -> [u8; 3],
    channels_of: impl Fn(&T) -> usize,
    name_of: impl Fn(&T) -> &str,
) {
    if tracks.len() <= 1 {
        return;
    }
    let is_english = |code: [u8; 3]| {
        [
            code[0].to_ascii_lowercase(),
            code[1].to_ascii_lowercase(),
            code[2].to_ascii_lowercase(),
        ] == *b"eng"
    };
    let is_secondary = |name: &str| {
        let lower = name.to_ascii_lowercase();
        lower.contains("commentary")
            || lower.contains("description")
            || lower.contains("visually impaired")
            || lower.contains("director")
    };
    let best = tracks
        .iter()
        .position(|t| {
            is_english(language_of(t)) && channels_of(t) == 2 && !is_secondary(name_of(t))
        })
        .or_else(|| {
            tracks
                .iter()
                .position(|t| is_english(language_of(t)) && !is_secondary(name_of(t)))
        })
        .or_else(|| tracks.iter().position(|t| is_english(language_of(t))))
        .unwrap_or(0);
    let mut ordered = Vec::with_capacity(tracks.len());
    let mut slots: Vec<Option<T>> = tracks.drain(..).map(Some).collect();
    if let Some(first) = slots[best].take() {
        ordered.push(first);
    }
    for slot in &mut slots {
        if let Some(ref item) = slot {
            if is_english(language_of(item)) {
                ordered.push(slot.take().unwrap());
            }
        }
    }
    for slot in &mut slots {
        if let Some(item) = slot.take() {
            ordered.push(item);
        }
    }
    *tracks = ordered;
}

/// High-precision windowed-sinc resampler for interleaved `f32` PCM.
pub fn resample_f32(samples: &[f32], channels: usize, src_rate: u32, dst_rate: u32) -> Vec<f32> {
    let ch = channels.max(1);
    if samples.len() < ch || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        return samples.to_vec();
    }
    let src_frames = samples.len() / ch;
    let dst_frames = (((src_frames as u64) * u64::from(dst_rate) + u64::from(src_rate / 2))
        / u64::from(src_rate))
    .max(1) as usize;
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let cutoff = (f64::from(dst_rate) / f64::from(src_rate)).min(1.0);
    let half_taps: isize = 12;
    let mut out = vec![0.0f32; dst_frames * ch];
    for frame in 0..dst_frames {
        let center = frame as f64 * ratio;
        let base = center.floor() as isize;
        let mut weights = [0.0f64; 25];
        let mut weight_sum = 0.0f64;
        for (idx, tap) in (-half_taps..=half_taps).enumerate() {
            let x = (base + tap) as f64 - center;
            let sinc = if x.abs() < 1e-12 {
                cutoff
            } else {
                (PI * cutoff * x).sin() / (PI * x)
            };
            let norm = (x / (half_taps as f64 + 1.0)).clamp(-1.0, 1.0);
            let win = 0.54 + 0.46 * (PI * norm).cos();
            let w = sinc * win;
            weights[idx] = w;
            weight_sum += w;
        }
        let inv = if weight_sum.abs() > 1e-12 {
            1.0 / weight_sum
        } else {
            1.0
        };
        for c in 0..ch {
            let mut acc = 0.0f64;
            for (idx, tap) in (-half_taps..=half_taps).enumerate() {
                let s_idx = (base + tap).clamp(0, src_frames as isize - 1) as usize;
                acc += f64::from(samples[s_idx * ch + c]) * weights[idx];
            }
            out[frame * ch + c] = (acc * inv) as f32;
        }
    }
    out
}

/// Convert float sample `[-1.0, 1.0]` to clamped 24-bit signed integer.
#[inline]
pub(crate) fn f32_to_i24(v: f32) -> i32 {
    let scaled = (f64::from(v.clamp(-1.0, 1.0)) * 8_388_607.0).round() as i64;
    scaled.clamp(-8_388_608, 8_388_607) as i32
}

/// Convert 24-bit signed integer to normalized `f32`.
#[inline]
pub(crate) fn i24_to_f32(v: i32) -> f32 {
    (f64::from(v) / 8_388_608.0) as f32
}
