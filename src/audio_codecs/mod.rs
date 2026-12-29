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
}

impl PcmTrack {
    pub fn new(sample_rate: u32, channels: usize, samples: Vec<f32>) -> Self {
        Self {
            sample_rate: sample_rate.max(1),
            channels: channels.max(1),
            samples,
            language: *b"und",
            name: "Sound".to_owned(),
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
/// and UI controls.
pub const FORMAT_CHOICES: &[&str] = &[
    "auto", "wav", "wave", "flac", "alac", "m4a", "m4b", "mp3", "mp2", "aac", "ac3", "aif", "aiff",
    "aifc", "ogg", "oga", "opus", "mp4", "m4v", "mkv", "mka", "mov",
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
    /// Empty, whitespace-only, or surrounding-whitespace strings are refused.
    pub fn parse_option(value: &str) -> Result<Option<Self>, String> {
        if value.is_empty() || value != value.trim() || value.chars().any(char::is_control) {
            return Err(format!(
                "Unsupported audio format {value:?}; supported formats: auto, wav, flac, alac, m4a, mp3, mp2, aac, ac3, aiff, aifc, ogg, opus, mp4, mkv, mov"
            ));
        }
        let lower = value.to_ascii_lowercase();
        if lower == "auto" {
            return Ok(None);
        }
        Self::from_extension(&lower).map(Some).ok_or_else(|| {
            format!(
                "Unsupported audio format {value:?}; supported formats: auto, wav, flac, alac, m4a, mp3, mp2, aac, ac3, aiff, aifc, ogg, opus, mp4, mkv, mov"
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

    /// Whether this format encodes audio with a configurable lossy bitrate.
    pub fn uses_lossy_bitrate(self) -> bool {
        matches!(
            self,
            Self::M4a
                | Self::Mp3
                | Self::Mp2
                | Self::Aac
                | Self::Ac3
                | Self::Ogg
                | Self::Opus
                | Self::Mp4
        )
    }

    /// Exact legal `bitrate_kbps` range `(min_kbps, max_kbps)` for this format
    /// (and optional channel count when known), or `None` for lossless/PCM formats.
    pub fn bitrate_range_kbps(self, channels: Option<usize>) -> Option<(u32, u32)> {
        match self {
            Self::Wav
            | Self::Aiff
            | Self::Aifc
            | Self::Flac
            | Self::Alac
            | Self::Mkv
            | Self::Mov => None,
            Self::Mp3 => Some((32, 320)),
            Self::Mp2 => match channels {
                Some(1) => Some((32, 192)),
                Some(2) => Some((64, 384)),
                _ => Some((32, 384)),
            },
            Self::Opus => {
                let min = match channels {
                    Some(ch) if ch > 2 => (8 * ch as u32).max(32),
                    _ => 32,
                };
                Some((min, 510))
            }
            Self::Ac3 => {
                let min = match channels {
                    Some(1) | None => 32,
                    Some(2) => 64,
                    Some(3 | 4) => 128,
                    Some(_) => 192,
                };
                Some((min, 640))
            }
            Self::Aac | Self::M4a | Self::Mp4 => match channels {
                Some(ch) if ch >= 1 => {
                    let c = ch as u32;
                    Some((16 * c, (288 * c).max(320)))
                }
                _ => Some((16, 2304)),
            },
            Self::Ogg => match channels {
                Some(ch) if ch >= 1 => {
                    let c = ch as u32;
                    Some(((16 * c).max(32), (250 * c).max(500)))
                }
                _ => Some((32, 2000)),
            },
        }
    }

    /// Discrete standard bitrates (in kbps) for fixed-table codecs (MP3, MP2, AC-3),
    /// or `None` for continuous-bitrate or lossless codecs.
    pub fn discrete_bitrates_kbps(self, channels: Option<usize>) -> Option<&'static [u32]> {
        const MP3_RATES: &[u32] = &[
            32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
        ];
        const MP2_MONO_RATES: &[u32] = &[32, 48, 56, 64, 80, 96, 112, 128, 160, 192];
        const MP2_STEREO_RATES: &[u32] = &[64, 96, 112, 128, 160, 192, 224, 256, 320, 384];
        const MP2_ALL_RATES: &[u32] = &[
            32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384,
        ];
        const AC3_RATES_32: &[u32] = &[
            32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,
        ];
        const AC3_RATES_64: &[u32] = &[
            64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,
        ];
        const AC3_RATES_128: &[u32] = &[128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640];
        const AC3_RATES_192: &[u32] = &[192, 224, 256, 320, 384, 448, 512, 576, 640];
        match self {
            Self::Mp3 => Some(MP3_RATES),
            Self::Mp2 => match channels {
                Some(1) => Some(MP2_MONO_RATES),
                Some(2) => Some(MP2_STEREO_RATES),
                _ => Some(MP2_ALL_RATES),
            },
            Self::Ac3 => match channels {
                Some(1) | None => Some(AC3_RATES_32),
                Some(2) => Some(AC3_RATES_64),
                Some(3 | 4) => Some(AC3_RATES_128),
                Some(_) => Some(AC3_RATES_192),
            },
            _ => None,
        }
    }

    /// Validate a requested `bitrate_kbps` against this format's legal codec range.
    /// When `explicit` is false, `0` denotes the codec's built-in default bitrate.
    pub fn validate_bitrate_kbps(
        self,
        bitrate_kbps: u32,
        channels: Option<usize>,
        explicit: bool,
    ) -> Result<(), String> {
        if bitrate_kbps == 0 {
            if explicit {
                return Err(format!(
                    "Invalid bitrate_kbps 0 for format '{}': bitrate_kbps must be a positive integer",
                    self.extension()
                ));
            }
            return Ok(());
        }
        match self.bitrate_range_kbps(channels) {
            None => {
                if explicit {
                    Err(format!(
                        "Output format '{}' is lossless and does not accept bitrate_kbps ({bitrate_kbps} kbps requested)",
                        self.extension()
                    ))
                } else if !(16..=2304).contains(&bitrate_kbps) {
                    Err(format!(
                        "Configured bitrate_kbps {bitrate_kbps} is outside legal audio range (16..=2304 kbps)"
                    ))
                } else {
                    Ok(())
                }
            }
            Some((min, max)) => {
                let ch_detail = match channels {
                    Some(ch) => format!(" ({ch}-channel)"),
                    None => String::new(),
                };
                if !(min..=max).contains(&bitrate_kbps) {
                    return Err(format!(
                        "Invalid bitrate_kbps {bitrate_kbps} for format '{}'{ch_detail}: must be between {min} and {max} kbps",
                        self.extension()
                    ));
                }
                if let Some(allowed) = self.discrete_bitrates_kbps(channels) {
                    if !allowed.contains(&bitrate_kbps) {
                        let list = allowed
                            .iter()
                            .map(u32::to_string)
                            .collect::<Vec<_>>()
                            .join(", ");
                        return Err(format!(
                            "Invalid bitrate_kbps {bitrate_kbps} for format '{}'{ch_detail}: supported discrete bitrates are {list} kbps",
                            self.extension()
                        ));
                    }
                }
                Ok(())
            }
        }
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
                let compatible = explicit == path_fmt
                    || (explicit == Self::Aiff && path_fmt == Self::Aifc)
                    || (explicit == Self::Aifc && path_fmt == Self::Aiff);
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
    let scaled = (f64::from(v.clamp(-1.0, 1.0)) * 8_388_608.0).round() as i64;
    scaled.clamp(-8_388_608, 8_388_607) as i32
}

/// Convert 24-bit signed integer to normalized `f32`.
#[inline]
pub(crate) fn i24_to_f32(v: i32) -> f32 {
    (f64::from(v) / 8_388_608.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_track(channels: usize) -> PcmTrack {
        let frames = 4_800usize;
        let mut samples = Vec::with_capacity(frames * channels);
        for i in 0..frames {
            let v = ((2.0 * PI * 440.0 * i as f64 / 48_000.0).sin() * 0.25) as f32;
            for _ in 0..channels {
                samples.push(v);
            }
        }
        PcmTrack::new(48_000, channels, samples)
    }

    #[test]
    fn bitrate_validation_enforces_exact_codec_bounds_without_silent_clamping() {
        // MP3: 32..=320 kbps
        assert!(AudioFormat::Mp3
            .validate_bitrate_kbps(32, Some(2), true)
            .is_ok());
        assert!(AudioFormat::Mp3
            .validate_bitrate_kbps(192, Some(2), true)
            .is_ok());
        assert!(AudioFormat::Mp3
            .validate_bitrate_kbps(320, Some(2), true)
            .is_ok());
        for bad in [0, 5, 31, 321, 512, 99_999] {
            assert!(
                AudioFormat::Mp3
                    .validate_bitrate_kbps(bad, Some(2), true)
                    .is_err(),
                "MP3 must reject bitrate_kbps={bad}"
            );
        }
        let stereo = sample_track(2);
        let mono = sample_track(1);
        assert!(mpeg_audio::encode_mp3(&stereo, 5).is_err());
        assert!(mpeg_audio::encode_mp3(&stereo, 99_999).is_err());
        assert!(mpeg_audio::encode_mp3(&stereo, 32).is_ok());
        assert!(mpeg_audio::encode_mp3(&stereo, 320).is_ok());

        // MP2: 32..=192 kbps mono, 64..=384 kbps stereo
        assert!(AudioFormat::Mp2
            .validate_bitrate_kbps(32, Some(1), true)
            .is_ok());
        assert!(AudioFormat::Mp2
            .validate_bitrate_kbps(192, Some(1), true)
            .is_ok());
        assert!(AudioFormat::Mp2
            .validate_bitrate_kbps(193, Some(1), true)
            .is_err());
        assert!(AudioFormat::Mp2
            .validate_bitrate_kbps(384, Some(1), true)
            .is_err());
        assert!(AudioFormat::Mp2
            .validate_bitrate_kbps(64, Some(2), true)
            .is_ok());
        assert!(AudioFormat::Mp2
            .validate_bitrate_kbps(384, Some(2), true)
            .is_ok());
        for bad in [0, 5, 32, 63, 385, 99_999] {
            assert!(
                AudioFormat::Mp2
                    .validate_bitrate_kbps(bad, Some(2), true)
                    .is_err(),
                "stereo MP2 must reject bitrate_kbps={bad}"
            );
        }
        assert!(mpeg_audio::encode_mp2(&stereo, 5).is_err());
        assert!(mpeg_audio::encode_mp2(&stereo, 48).is_err());
        assert!(mpeg_audio::encode_mp2(&stereo, 99_999).is_err());
        assert!(mpeg_audio::encode_mp2(&mono, 224).is_err());
        assert!(mpeg_audio::encode_mp2(&stereo, 64).is_ok());
        assert!(mpeg_audio::encode_mp2(&stereo, 384).is_ok());

        // Opus: 32..=510 kbps (1-2 ch), 48..=510 kbps (6 ch)
        assert!(AudioFormat::Opus
            .validate_bitrate_kbps(32, Some(2), true)
            .is_ok());
        assert!(AudioFormat::Opus
            .validate_bitrate_kbps(510, Some(2), true)
            .is_ok());
        assert!(AudioFormat::Opus
            .validate_bitrate_kbps(32, Some(6), true)
            .is_err());
        assert!(AudioFormat::Opus
            .validate_bitrate_kbps(48, Some(6), true)
            .is_ok());
        for bad in [0, 5, 31, 511, 99_999] {
            assert!(
                AudioFormat::Opus
                    .validate_bitrate_kbps(bad, Some(2), true)
                    .is_err(),
                "Opus must reject bitrate_kbps={bad}"
            );
        }
        assert!(opus::encode_ogg_opus(std::slice::from_ref(&stereo), 5).is_err());
        assert!(opus::encode_ogg_opus(std::slice::from_ref(&stereo), 511).is_err());

        // AC-3: 32..=640 (1 ch), 64..=640 (2 ch), 192..=640 (6 ch)
        assert!(AudioFormat::Ac3
            .validate_bitrate_kbps(32, Some(1), true)
            .is_ok());
        assert!(AudioFormat::Ac3
            .validate_bitrate_kbps(32, Some(2), true)
            .is_err());
        assert!(AudioFormat::Ac3
            .validate_bitrate_kbps(64, Some(2), true)
            .is_ok());
        assert!(AudioFormat::Ac3
            .validate_bitrate_kbps(640, Some(2), true)
            .is_ok());
        assert!(AudioFormat::Ac3
            .validate_bitrate_kbps(128, Some(6), true)
            .is_err());
        assert!(AudioFormat::Ac3
            .validate_bitrate_kbps(192, Some(6), true)
            .is_ok());
        assert!(AudioFormat::Ac3
            .validate_bitrate_kbps(641, Some(2), true)
            .is_err());
        assert!(AudioFormat::Ac3
            .validate_bitrate_kbps(99_999, Some(2), true)
            .is_err());

        // AAC / M4A / MP4: 16..=320 (1 ch), 32..=576 (2 ch)
        for fmt in [AudioFormat::Aac, AudioFormat::M4a, AudioFormat::Mp4] {
            assert!(fmt.validate_bitrate_kbps(16, Some(1), true).is_ok());
            assert!(fmt.validate_bitrate_kbps(320, Some(1), true).is_ok());
            assert!(fmt.validate_bitrate_kbps(15, Some(1), true).is_err());
            assert!(fmt.validate_bitrate_kbps(321, Some(1), true).is_err());
            assert!(fmt.validate_bitrate_kbps(32, Some(2), true).is_ok());
            assert!(fmt.validate_bitrate_kbps(576, Some(2), true).is_ok());
            assert!(fmt.validate_bitrate_kbps(31, Some(2), true).is_err());
            assert!(fmt.validate_bitrate_kbps(577, Some(2), true).is_err());
            assert!(fmt.validate_bitrate_kbps(99_999, Some(2), true).is_err());
        }

        // Ogg Vorbis: 32..=500 (1-2 ch) without integer overflow on huge inputs
        assert!(AudioFormat::Ogg
            .validate_bitrate_kbps(32, Some(2), true)
            .is_ok());
        assert!(AudioFormat::Ogg
            .validate_bitrate_kbps(500, Some(2), true)
            .is_ok());
        assert!(AudioFormat::Ogg
            .validate_bitrate_kbps(5, Some(2), true)
            .is_err());
        assert!(AudioFormat::Ogg
            .validate_bitrate_kbps(501, Some(2), true)
            .is_err());
        assert!(ogg::encode_ogg_vorbis(std::slice::from_ref(&stereo), 3_000_000).is_err());

        // Lossless formats reject explicit bitrate_kbps
        for lossless in [
            AudioFormat::Wav,
            AudioFormat::Flac,
            AudioFormat::Alac,
            AudioFormat::Aiff,
            AudioFormat::Aifc,
            AudioFormat::Mkv,
            AudioFormat::Mov,
        ] {
            assert!(lossless.validate_bitrate_kbps(192, Some(2), true).is_err());
            assert!(lossless.validate_bitrate_kbps(0, Some(2), false).is_ok());
        }
    }
}
