//! Pure-Rust universal File & Audio Conversion + Mastering Engine for the File Library.
//!
//! Complete universal media & audio mastering engine in 100% pure Rust with zero external binaries:
//! - Video container conversion & AI restoration/upscaling (`.mp4`, `.m4v`, `.mov`, `.mkv`)
//!   from `.mp4`, `.m4v`, `.mov`, `.mkv`, `.m2ts`, `.ts`, `.mpg`, `.mpeg`, `.vob`, `.m2v`
//!   with bit-exact lossless remuxing, `ParallelNeuralPool` AI upscaling, HDR/10-bit EBML
//!   preservation, Blu-ray PGS -> VobSub subtitle preservation, and never-downgrade floor.
//! - Hi-Res Lossless & Lossy Audio extraction/conversion (`.flac`, `.wav`, `.m4a`, `.ac3`)
//!   from any supported video OR audio source (`.wav`, `.flac`, `.au`/`.snd`, `.ac3`, `.m4a`):
//!   - Genuine RFC 9639 Fixed-LPC (orders 0..=4) + Mid-Side Stereo + Rice/Rice2 compressed
//!     FLAC encoder & decoder with RFC 1321 STREAMINFO MD5, CRC-8, and CRC-16 (16-bit & 24-bit).
//!   - 16-bit & 24-bit Hi-Res RIFF WAVE reader & writer (plus 32-bit float WAV input).
//!   - Sun/NeXT AU (`.au`/`.snd`) G.711 mu-law, A-law, linear PCM, float and
//!     G.726/G.722 ADPCM decoding,
//!     detected by content, preserving sample rate, channels and sample fidelity.
//!   - ITU-R BS.1770 / EBU R128 loudness mastering + 4x oversampled true-peak look-ahead
//!     limiting via `crate::audio_mastering`.
//!   - Per-track audio selection and batch folder conversion.

use crate::audio_mastering::{MasteringRequest, Soundtrack};
use crate::disc::R;
use crate::media_pipeline::{self, aac, aac_lc, ac3, mkv, mp2, mp4, profile, ps, source};
use crate::quality::Quality;
use crate::conversion_resources::{self, Profile};
use crate::media_pipeline::compute::ConversionSchedule;
use disc_library::audio_codecs::au;
use disc_library::audio_codecs::flac::Md5;
use disc_library::audio_codecs::ircam;
mod pcm;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Metadata tags embedded into exported FLAC (`VORBIS_COMMENT`), WAV (`LIST/INFO`),
/// and M4A/MP4/MOV (`ilst`) files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AudioTags {
    pub title: String,
    pub artist: String,
    pub album: String,
    pub year: String,
    pub track: Option<u32>,
    pub track_total: Option<u32>,
}

impl AudioTags {
    pub fn is_empty(&self) -> bool {
        self.title.trim().is_empty()
            && self.artist.trim().is_empty()
            && self.album.trim().is_empty()
            && self.year.trim().is_empty()
            && self.track.is_none()
    }
}

/// Optional 5-stage pure-Rust audio restoration preset (wired to `audio_restoration::RestorationRack`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AudioRestorePreset {
    #[default]
    Off,
    /// Mains hum removal (60 Hz + harmonics) + decision-directed Wiener spectral denoise + de-esser.
    Broadcast,
    /// Full 5-stage archive cleanup: impulse de-click/de-pop + de-hum + Wiener spectral denoise + de-esser.
    VinylTape,
}

impl AudioRestorePreset {
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "off" | "none" => Ok(Self::Off),
            "broadcast" | "clean" | "dialogue" => Ok(Self::Broadcast),
            "tape" | "vinyl" | "vinyl_tape" | "vhs" | "archive" => Ok(Self::VinylTape),
            other => Err(format!(
                "Invalid --audio-restore preset {other:?}. Use off, broadcast, or tape"
            )),
        }
    }
}

/// Premiere-compatible video export and rate-control settings for file conversion.
///
/// Every setting is optional with clean defaults so callers that omit export
/// controls keep the standard conversion behavior, while callers that specify
/// rate-control, mezzanine intraframe, CFR, hardware acceleration, or audio
/// resync execute those exact settings end-to-end.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VideoExportSettings {
    pub chapters: Option<(crate::autopilot::Chaptering, u16)>,
    /// Video codec: `"h264"`, `"h264_intra"` (all-intra mezzanine), `"hevc"`, or `"av1"`.
    pub video_codec: Option<String>,
    /// Rate control mode: `"vbr"` / `"vbr_1pass"`, `"vbr_2pass"`, `"cbr"`, `"cqp"`, `"crf"`.
    pub rate_control: Option<String>,
    /// Target average video bitrate in kbps.
    pub target_bitrate_kbps: Option<u32>,
    /// Maximum peak video bitrate in kbps (VBR 1-pass / 2-pass / CRF VBV ceiling).
    pub max_bitrate_kbps: Option<u32>,
    /// Encoding pass count (`1` or `2`; `2` runs Pass-1 complexity analysis + Pass-2 allocation).
    pub passes: Option<u8>,
    /// Constant Rate Factor (`0.0..=51.0`) when `rate_control == "crf"`.
    pub crf: Option<f32>,
    /// Constant Quantizer (`0..=51`) when `rate_control == "cqp"`.
    pub cqp: Option<u8>,
    /// Target constant frame rate as exact rational `(num, den)`.
    pub frame_rate: Option<(u32, u32)>,
    /// Enforce constant frame rate (CFR) `stts` timing and cadence resampling.
    pub constant_frame_rate: bool,
    /// Optional explicit hardware encoder preference (`Some(true)` = prefer HW with
    /// truthful CPU fallback for H.264; `Some(false)` = force multicore CPU).
    pub hardware_encoder: Option<bool>,
    /// Optional GOP keyframe interval in frames (`Some(1)` forces all-intra).
    pub keyframe_interval: Option<u32>,
    /// Optional Premiere-style lossless audio resync offset in milliseconds.
    pub audio_resync_ms: Option<i64>,
    /// Optional lossless video clock speed ratio (`1.0` = unchanged, e.g. `1.001` for 24->23.976).
    pub audio_speed_ratio: Option<f64>,
    /// Optional reference audio/media path for GCC-PHAT waveform auto-resync.
    pub audio_sync_reference: Option<PathBuf>,
}

impl VideoExportSettings {
    /// Returns true when any explicit export control requires the export pipeline
    /// rather than a bare passthrough remux.
    pub fn has_explicit_controls(&self) -> bool {
        self.video_codec.is_some()
            || self.rate_control.is_some()
            || self.target_bitrate_kbps.is_some()
            || self.max_bitrate_kbps.is_some()
            || self.passes.is_some()
            || self.crf.is_some()
            || self.cqp.is_some()
            || self.frame_rate.is_some()
            || self.constant_frame_rate
            || self.hardware_encoder.is_some()
            || self.keyframe_interval.is_some()
            || self.audio_resync_ms.is_some_and(|v| v != 0)
            || self.audio_speed_ratio.is_some_and(|r| (r - 1.0).abs() > 1e-6)
            || self.audio_sync_reference.is_some()
    }
}

/// Truthful execution receipt describing what the encoder actually executed
/// (never planning telemetry pretending to be encoded output).
#[derive(Debug, Clone, Default)]
pub struct ConvertExecutionReceipt {
    pub summary: String,
    pub video_codec: String,
    pub rate_control: String,
    pub passes_executed: u8,
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub crf: Option<f32>,
    pub cqp: Option<u8>,
    pub constant_frame_rate: bool,
    pub frame_rate_num: u32,
    pub frame_rate_den: u32,
    pub all_intra: bool,
    pub encoder_backend: String,
    pub hardware_encoder_requested: bool,
    pub hardware_encoder_used: bool,
    pub fallback_to_cpu: bool,
    pub fallback_reason: Option<String>,
    pub frames_encoded: u64,
    pub workers_used: Option<usize>,
    pub audio_resync_applied: bool,
    pub audio_resync_offset_ms: i64,
    pub audio_speed_ratio: f64,
}

#[derive(Debug, Clone)]
pub struct ConvertRequest {
    /// Frozen when the command or UI submits a job, including a whole folder.
    pub resources: crate::memory_budget::BudgetConfig,
    pub source: PathBuf,
    pub output: PathBuf,
    /// Target height floor (`0` = keep native resolution; never downscales higher-res sources
    /// unless `allow_downscale` is true).
    pub height: u32,
    pub allow_downscale: bool,
    pub quality: Quality,
    pub detail: bool,
    /// When true, prefer bit-exact lossless container remuxing without re-encoding.
    pub lossless: bool,
    /// Optional explicit AI upscale tier (`"fast"`, `"temporal_ai"`, `"deep_ai"`, `"auto"`).
    pub upscale_mode: Option<String>,
    /// Output AAC-LC audio bitrate in kbps for `.m4a` output (default 256).
    pub audio_bitrate_kbps: u32,
    /// Requested AAC output layout (1, 2, or 6 channels); None preserves a
    /// supported source layout, with stereo fallback for other layouts.
    pub audio_channels: Option<u16>,
    /// Requested AAC sample rate; None preserves a supported source rate.
    pub audio_sample_rate_hz: Option<u32>,
    /// PCM bit depth for `.wav` and `.flac` output (`16` or `24`, default `16`).
    pub bit_depth: u16,
    /// Optional 0-based audio track index for multi-track sources (`None` = first track).
    pub audio_track: Option<usize>,
    /// Optional ITU-R BS.1770 / EBU R128 integrated loudness target in LUFS (e.g. `-16.0` or `-23.0`).
    /// When `Some`, applies owned loudness mastering + `-1.0 dBTP` look-ahead true-peak limiting.
    pub loudness_lufs: Option<f64>,
    /// Optional 5-stage pure-Rust audio restoration preset (de-click, de-hum, Wiener denoise, de-ess).
    pub audio_restore: AudioRestorePreset,
    /// When true on an audio target (`.flac`, `.wav`, `.m4a`) and source has >= 2 chapters,
    /// exports one tagged audio track per chapter into an album folder.
    pub split_chapters: bool,
    /// Metadata tags embedded into FLAC (`VORBIS_COMMENT`), WAV (`LIST/INFO`), and M4A.
    pub tags: AudioTags,
    /// Premiere-compatible video export, rate-control, CFR, mezzanine, hardware
    /// acceleration, and lossless audio resync settings.
    pub export: VideoExportSettings,
}

impl ConvertRequest {
    pub fn new(source: PathBuf, output: PathBuf) -> Self {
        Self {
            resources: crate::memory_budget::shared_config(),
            source,
            output,
            height: 0,
            allow_downscale: false,
            quality: Quality::default(),
            detail: false,
            lossless: false,
            upscale_mode: None,
            audio_bitrate_kbps: 256,
            audio_channels: None,
            audio_sample_rate_hz: None,
            bit_depth: 16,
            audio_track: None,
            loudness_lufs: None,
            audio_restore: AudioRestorePreset::Off,
            split_chapters: false,
            tags: AudioTags::default(),
            export: VideoExportSettings::default(),
        }
    }
}

/// Supported file conversion target formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetFormat {
    Mp4,
    Mov,
    Mkv,
    Wav,
    Flac,
    M4a,
    Ac3,
    Srt,
}

impl TargetFormat {
    pub const ALL: [Self; 8] = [
        Self::Mp4,
        Self::Mkv,
        Self::Mov,
        Self::Flac,
        Self::Wav,
        Self::M4a,
        Self::Ac3,
        Self::Srt,
    ];

    pub fn from_ext(ext: &str) -> R<Self> {
        match ext.trim().trim_start_matches('.').to_ascii_lowercase().as_str() {
            "mp4" | "m4v" => Ok(Self::Mp4),
            "mov" => Ok(Self::Mov),
            "mkv" => Ok(Self::Mkv),
            "wav" => Ok(Self::Wav),
            "flac" => Ok(Self::Flac),
            "m4a" => Ok(Self::M4a),
            "ac3" => Ok(Self::Ac3),
            "srt" => Ok(Self::Srt),
            other => Err(format!(
                "Unsupported output format '.{other}'. Supported formats: .mp4, .m4v, .mov, .mkv, .wav, .flac, .m4a, .ac3, .srt"
            )),
        }
    }

    pub fn from_path(path: &Path) -> R<Self> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("");
        Self::from_ext(ext)
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
            Self::Mkv => "mkv",
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::M4a => "m4a",
            Self::Ac3 => "ac3",
            Self::Srt => "srt",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Mp4 => "MP4",
            Self::Mov => "MOV",
            Self::Mkv => "MKV",
            Self::Wav => "WAV",
            Self::Flac => "FLAC",
            Self::M4a => "M4A",
            Self::Ac3 => "AC-3",
            Self::Srt => "SRT",
        }
    }

    pub fn is_audio_only(self) -> bool {
        matches!(self, Self::Wav | Self::Flac | Self::M4a | Self::Ac3 | Self::Srt)
    }
}

/// Summary of a batch folder conversion run.
#[derive(Debug, Clone, Default)]
pub struct BatchConvertReport {
    pub converted: usize,
    pub failed: usize,
    pub outputs: Vec<PathBuf>,
    pub errors: Vec<String>,
    pub parallel_files: usize,
    /// The audio and video save locations in force during the run, `null`
    /// when the operator has not configured that location.
    pub audio_directory: Option<String>,
    pub video_directory: Option<String>,
    /// The save-location routing of every completed output, in batch order:
    /// the requested path, the destination it received, the output kind,
    /// the rule that decided it, and whether a collision forced a free name.
    pub routes: Vec<serde_json::Value>,
}

/// Returns true if a file extension is recognized as a convertible video or audio input.
pub fn is_convertible_input(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        ext.as_str(),
        "mp4"
            | "m4v"
            | "mov"
            | "mkv"
            | "m2ts"
            | "ts"
            | "mts"
            | "mpg"
            | "mpeg"
            | "vob"
            | "m2v"
            | "wav"
            | "flac"
            | "au"
            | "snd"
            | "m4a"
            | "aac"
            | "ac3"
            | "sf"
            | "pvf"
    )
}

/// Converts every supported media file inside `src_dir` into `dst_dir` using `format`
/// and the options from `template`.
pub fn convert_batch(
    src_dir: &Path,
    dst_dir: &Path,
    format: TargetFormat,
    template: &ConvertRequest,
    mut progress: impl FnMut(f32, String) -> R<()>,
) -> R<BatchConvertReport> {
    if !src_dir.is_dir() {
        return Err(format!(
            "Batch source folder does not exist: {}",
            src_dir.display()
        ));
    }
    fs::create_dir_all(dst_dir).map_err(|e| format!("Create batch output folder: {e}"))?;
    let mut files: Vec<PathBuf> = fs::read_dir(src_dir)
        .map_err(|e| format!("Read folder {}: {e}", src_dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_convertible_input(p))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!(
            "No convertible video or audio files found in {}",
            src_dir.display()
        ));
    }
    let total = files.len();
    let mut planned_outputs =
        crate::conversion_profiles::batch_output_paths(&files, dst_dir, format.extension());
    // Avoid overwriting the source file when converting in-place (comparing
    // case-insensitively so Windows/macOS and mixed-case names never collide),
    // and ensure fallback `-converted` names stay unique case-insensitively.
    let same_dir = fs::canonicalize(src_dir).ok() == fs::canonicalize(dst_dir).ok();
    let mut used_lower: std::collections::HashSet<String> = planned_outputs
        .iter()
        .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_lowercase()))
        .collect();
    for (src, out) in files.iter().zip(planned_outputs.iter_mut()) {
        let same_name = same_dir
            && src
                .file_name()
                .zip(out.file_name())
                .is_some_and(|(a, b)| {
                    a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
                });
        if *out == *src || same_name {
            let base_stem = out
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("converted")
                .to_owned();
            let ext = format.extension();
            let mut candidate = format!("{base_stem}-converted.{ext}");
            let mut n = 2usize;
            while used_lower.contains(&candidate.to_lowercase()) {
                candidate = format!("{base_stem}-converted-{n}.{ext}");
                n += 1;
            }
            used_lower.insert(candidate.to_lowercase());
            *out = dst_dir.join(candidate);
        }
    }

    let mut report = BatchConvertReport::default();
    // Route every planned output through the configured save locations: an
    // audio-only output goes to the audio save location and a video output
    // to the video save location. When neither location is configured the
    // destination folder stays the default, and a routed destination that
    // already exists is never silently replaced.
    let save_locations = crate::save_locations::SaveLocations::load()?;
    report.audio_directory = save_locations
        .audio_dir
        .as_ref()
        .map(|dir| dir.display().to_string());
    report.video_directory = save_locations
        .video_dir
        .as_ref()
        .map(|dir| dir.display().to_string());
    let mut reservations: Vec<PathBuf> = Vec::new();
    let mut planned_routes: Vec<serde_json::Value> = Vec::with_capacity(total);
    for out in planned_outputs.iter_mut() {
        let requested = out.clone();
        let plan = crate::save_locations::route(out, false, &save_locations)?;
        let destination = match plan.rule {
            crate::save_locations::DestinationRule::AudioSaveLocation
            | crate::save_locations::DestinationRule::VideoSaveLocation => {
                // Two outputs of one batch can route onto the same name;
                // keep every routed destination unique before any file is
                // written, without replacing anything that already exists.
                crate::save_locations::reserve_in_use(&plan.destination, &mut reservations)
            }
            _ => plan.destination.clone(),
        };
        let renamed = destination.file_name() != requested.file_name();
        let explanation = if destination != plan.destination {
            format!(
                "{} collides with another output in this batch in the {} save location, so the output is saved as {} instead of being silently overwritten",
                requested
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy(),
                plan.kind.label(),
                destination.display()
            )
        } else {
            plan.explanation
        };
        planned_routes.push(serde_json::json!({
            "requested": requested.display().to_string(),
            "destination": destination.display().to_string(),
            "kind": plan.kind.label(),
            "rule": plan.rule.label(),
            "renamed": renamed,
            "explanation": explanation,
        }));
        *out = destination;
    }
    let mut requests = Vec::with_capacity(total);
    let mut destinations = std::collections::BTreeSet::new();
    let mut independent = !template.split_chapters && !same_dir;
    for (src, out) in files.iter().zip(planned_outputs.into_iter()) {
        let mut req = template.clone();
        req.source = src.clone();
        independent &= destinations.insert(out.to_string_lossy().to_lowercase());
        req.output = out;
        requests.push(req);
    }

    let mut start = 0;
    while start < total {
        let profile = Profile::current(template.resources);
        let width = if !independent || profile.mode == crate::memory_budget::ResourceMode::Standard
        {
            1
        } else {
            profile.workers.min(total - start)
        };
        let mut count = 0;
        let mut demand = 0u64;
        for req in requests[start..].iter().take(width) {
            let len = req.source.metadata().map_or(0, |m| m.len());
            demand = demand
                .saturating_add(len.saturating_mul(4))
                .saturating_add(2 << 20);
            if count > 0 && !profile.mode.is_yolo() && demand > profile.headroom {
                break;
            }
            count += 1;
        }
        let group = &requests[start..start + count];
        report.parallel_files = report.parallel_files.max(count);
        let label = |i: usize| {
            group[i]
                .source
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
        };
        progress(
            start as f32 / total as f32,
            format!("({}/{total}) {}", start + 1, label(0)),
        )?;
        // Keep the UI callback on its owning thread. The bounded channel
        // propagates cancellation to active codecs without starting a new
        // group, and joins preserve the directory's deterministic order.
        let results = std::thread::scope(|scope| -> R<Vec<R<()>>> {
            let (tx, rx) = std::sync::mpsc::sync_channel(count);
            let mut handles = Vec::new();
            for (index, req) in group.iter().enumerate() {
                let mut local = profile;
                local.device_start = index;
                local.workers =
                    (profile.workers / count + usize::from(index < profile.workers % count)).max(1);
                let sender = tx.clone();
                handles.push(
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || {
                            let outcome = convert_scheduled(req, local, |f| {
                                sender
                                    .send((index, f))
                                    .map_err(|_| "Conversion cancelled".to_owned())
                            })
                            .map(|_| ());
                            disc_library::job_notifications::conversion(&req.source, &outcome);
                            outcome
                        })
                        .map_err(|e| format!("Start conversion: {e}"))?,
                );
            }
            drop(tx);
            let mut fractions = vec![0.0f32; count];
            for (index, f) in rx {
                fractions[index] = fractions[index].max(f.clamp(0.0, 1.0));
                let aggregate = (start as f32 + fractions.iter().sum::<f32>()) / total as f32;
                progress(
                    aggregate,
                    format!(
                        "({}/{total}) {} · {:.0}%",
                        start + index + 1,
                        label(index),
                        f * 100.0
                    ),
                )?;
            }
            handles
                .into_iter()
                .map(|h| h.join().map_err(|_| "Conversion worker stopped".to_owned()))
                .collect()
        })?;
        for (index, result) in results.into_iter().enumerate() {
            match result {
                Ok(()) => {
                    report.converted += 1;
                    report.outputs.push(group[index].output.clone());
                    report.routes.push(planned_routes[start + index].clone());
                }
                Err(err) => {
                    report.failed += 1;
                    report.errors.push(format!("{}: {err}", label(index)));
                }
            }
        }
        start += count;
    }
    progress(
        1.0,
        format!(
            "Batch finished: {} converted, {} failed",
            report.converted, report.failed
        ),
    )?;
    Ok(report)
}

/// Converts any supported local media file to `.mp4`, `.m4v`, `.mov`, `.mkv`,
/// `.wav`, `.flac`, `.m4a`, or `.ac3` completely in-process in pure Rust.
pub fn convert_file(
    req: &ConvertRequest,
    progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    let outcome = convert_file_with_receipt(req, progress).map(|receipt| receipt.summary);
    disc_library::job_notifications::conversion(&req.source, &outcome);
    outcome
}

/// Converts any supported local media file and returns a structured, truthful
/// [`ConvertExecutionReceipt`] recording the exact encoder, codec, rate-control
/// mode, pass count, bitrate targets, CFR timing, hardware dispatch/fallback,
/// and Premiere-style audio resync actually executed.
pub fn convert_file_with_receipt(
    req: &ConvertRequest,
    progress: impl FnMut(f32) -> R<()>,
) -> R<ConvertExecutionReceipt> {
    convert_scheduled(req, Profile::current(req.resources), progress).map(|(receipt, _)| receipt)
}

pub fn convert_measured(
    req: &ConvertRequest,
    progress: impl FnMut(f32) -> R<()>,
) -> R<(String, serde_json::Value)> {
    let outcome = convert_scheduled(req, Profile::current(req.resources), progress)
        .map(|(receipt, resources)| (receipt.summary, resources));
    disc_library::job_notifications::conversion(&req.source, &outcome);
    outcome
}

fn convert_scheduled(
    req: &ConvertRequest,
    profile: Profile,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<(ConvertExecutionReceipt, serde_json::Value)> {
    use std::io::Read;
    if !req.source.is_file() {
        return Err(format!("Source file does not exist: {}", req.source.display()));
    }
    let fmt = TargetFormat::from_path(&req.output)?;
    let mut input = File::open(&req.source)
        .map_err(|e| format!("Open source {}: {e}", req.source.display()))?;
    let bytes = input.metadata().map_err(|e| e.to_string())?.len();
    let mut head = [0; 42];
    let n = input.read(&mut head).map_err(|e| e.to_string())?;
    drop(input);
    let wave = is_wav_header(&head[..n]);
    let streaming = wave
        && matches!(fmt, TargetFormat::Wav | TargetFormat::Flac)
        && req.audio_restore == AudioRestorePreset::Off
        && req.loudness_lufs.is_none();
    let pcm = if wave {
        bytes.saturating_mul(2)
    } else {
        conversion_resources::flac_pcm_bytes(&head[..n])
    };
    let fixed = if streaming || fmt == TargetFormat::Srt {
        0
    } else if fmt.is_audio_only() {
        // Whole-program filters hold planar processing and limiter history.
        let copies = if req.loudness_lufs.is_some() || req.audio_restore != AudioRestorePreset::Off
        {
            16
        } else {
            3
        };
        if head[4..8] == *b"ftyp" {
            // MP4 sample tables address the selected track directly.
            0
        } else {
            bytes
                .saturating_mul(2)
                .saturating_add(pcm.saturating_mul(copies))
        }
    } else if head.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) && fmt != TargetFormat::Mkv {
        bytes.saturating_mul(2)
    } else {
        0
    };
    let stream = streaming
        .then(|| pcm::Wave::open(&req.source))
        .transpose()?;
    let tasks = stream.as_ref().map_or(usize::MAX, |w| {
        w.samples.div_ceil(4096 * usize::from(w.channels))
    });
    let job = profile.admit(fixed, tasks, bytes)?;
    progress(0.0)?;
    let receipt = job.schedule.run(|| {
        // Stage in the same filesystem so refusal, cancellation and codec
        // errors never replace an existing destination with a partial file.
        // Chapter exports have individual filenames under the album folder.
        if req.split_chapters
            && !wave
            && matches!(
                fmt,
                TargetFormat::Flac | TargetFormat::Wav | TargetFormat::M4a
            )
            && read_source_chapters(&req.source).len() >= 2
        {
            return convert_inner(req, &job, progress);
        }
        let parent = req
            .output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent).map_err(|e| format!("Create output directory: {e}"))?;
        let mut nonce = [0; 16];
        getrandom::fill(&mut nonce).map_err(|e| format!("Conversion staging: {e}"))?;
        let dir = parent.join(format!(".conversion-{:032x}", u128::from_ne_bytes(nonce)));
        fs::create_dir(&dir).map_err(|e| format!("Create conversion directory: {e}"))?;
        let mut staged = req.clone();
        staged.output = dir.join(req.output.file_name().ok_or("Missing output name")?);
        let result = if let Some(wave) = stream {
            stream_wave(&staged, wave, fmt, progress).map(|summary| ConvertExecutionReceipt {
                summary,
                video_codec: "none".into(),
                rate_control: "audio".into(),
                passes_executed: 1,
                target_bitrate_kbps: req.audio_bitrate_kbps,
                encoder_backend: format!("Pure-Rust {} Audio Encoder", fmt.label()),
                audio_speed_ratio: 1.0,
                ..Default::default()
            })
        } else {
            convert_inner(&staged, &job, progress)
        }
        .and_then(|receipt| {
            fs::rename(&staged.output, &req.output)
                .map_err(|e| format!("Publish conversion: {e}"))?;
            Ok(receipt)
        });
        if result.is_err() {
            let _ = fs::remove_file(&staged.output);
        }
        let _ = fs::remove_dir(&dir);
        result
    })?;
    // Keep the published path in the review queue. The temporary conversion
    // directory no longer exists when the user requests another measurement.
    let job_name = if req.tags.title.trim().is_empty() {
        req.source.file_stem().and_then(|stem| stem.to_str()).unwrap_or("conversion")
    } else {
        req.tags.title.trim()
    };
    crate::post_save_verification::verify_after_save(
        &req.output,
        crate::post_save_verification::Reference::Media(&req.source),
        job_name,
    );
    Ok((receipt, job.receipt()))
}

fn stream_wave(
    req: &ConvertRequest,
    mut wave: pcm::Wave,
    fmt: TargetFormat,
    progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    let (sr, ch, bits) = (wave.rate, wave.channels, req.bit_depth);
    let tags = (!req.tags.is_empty()).then_some(&req.tags);
    if fmt == TargetFormat::Wav {
        write_wav_input(
            &req.output,
            sr,
            ch,
            bits,
            pcm::Input::Wave(&mut wave),
            tags,
            progress,
        )?;
        return Ok(format!("WAV PCM {bits}-bit · {sr} Hz · {ch} ch"));
    }
    let mut out = File::create(&req.output).map_err(|e| format!("Create FLAC: {e}"))?;
    let size = write_flac_input(
        &mut out,
        sr,
        ch,
        bits,
        pcm::Input::Wave(&mut wave),
        tags,
        progress,
    )?;
    let ratio = size as f64 * 100.0 / (wave.samples * usize::from(bits / 8)).max(1) as f64;
    Ok(format!(
        "FLAC Lossless {bits}-bit · {sr} Hz · {ch} ch · {ratio:.0}% size"
    ))
}

fn convert_inner(
    req: &ConvertRequest,
    job: &conversion_resources::Job,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<ConvertExecutionReceipt> {
    if !req.source.is_file() {
        return Err(format!("Source file does not exist: {}", req.source.display()));
    }
    if let Some(parent) = req.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Create output directory: {e}"))?;
        }
    }
    let fmt = TargetFormat::from_path(&req.output)?;
    if fmt == TargetFormat::Srt {
        let summary = extract_subtitles_srt(&req.source, &req.output, req.audio_track, progress)?;
        return Ok(ConvertExecutionReceipt {
            summary,
            video_codec: "none".into(),
            rate_control: "subtitle".into(),
            passes_executed: 1,
            encoder_backend: "Pure-Rust Subtitle Extractor".into(),
            audio_speed_ratio: 1.0,
            ..Default::default()
        });
    }
    if fmt.is_audio_only() {
        let summary = convert_audio_only(req, fmt, job, progress)?;
        return Ok(ConvertExecutionReceipt {
            summary,
            video_codec: "none".into(),
            rate_control: "audio".into(),
            passes_executed: 1,
            target_bitrate_kbps: req.audio_bitrate_kbps,
            encoder_backend: format!("Pure-Rust {} Audio Encoder", fmt.label()),
            audio_speed_ratio: 1.0,
            ..Default::default()
        });
    }

    let info = source::probe(&req.source)?;
    let eff_height = if req.height == 0 {
        0
    } else if req.allow_downscale {
        req.height
    } else {
        let (sw, sh) = (info.size.0 & !1, info.size.1 & !1);
        match media_pipeline::target_size_with_par(info.size, info.par, req.height) {
            Ok((tw, th)) if tw < sw || th < sh || (tw == sw && th == sh) => 0,
            _ => req.height,
        }
    };

    // Execute the full Premiere-compatible export pipeline whenever explicit
    // codec, rate-control, 2-pass, CFR, mezzanine, hardware-encoder, or audio
    // resync controls are requested (and lossless remux is not forced).
    if !req.lossless && req.export.has_explicit_controls() {
        return encode_video_with_export_settings(req, fmt, &info, eff_height, progress);
    }

    let needs_reencode = !req.lossless && (eff_height > 0 || req.quality.cleanup() || req.detail);

    // 1. Fast bit-exact lossless container remux whenever no scaling or cleanup is needed.
    if !needs_reencode {
        let title = if !req.tags.title.trim().is_empty() {
            req.tags.title.clone()
        } else {
            req.source
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_owned()
        };
        let mut cancelled = None;
        let mut remux_req = media_pipeline::EncodeRequest {
            source: &req.source,
            output: &req.output,
            height: 0,
            bitrate_kbps: 0,
            tags: media_pipeline::MediaTags {
                title,
                ..Default::default()
            },
            chapters: Vec::new(),
            cleanup: Default::default(),
            deinterlace: None,
            resampler: media_pipeline::scale::Resampler::Lanczos,
            frame_rate: None,
            target: None,
            pad: None,
            detail: false,
            grain: None,
            audio_stream: None,
            audio_out: None,
            neural: None,
            reframe: None,
            picture_hook: None,
            progress: &mut |fraction| progress(fraction).inspect_err(|e| cancelled = Some(e.clone())),
        };
        if let Ok(desc) = media_pipeline::remux(&mut remux_req) {
            return Ok(ConvertExecutionReceipt {
                summary: desc,
                video_codec: "passthrough".into(),
                rate_control: "remux".into(),
                passes_executed: 1,
                frame_rate_num: info.fps.0.max(1),
                frame_rate_den: info.fps.1.max(1),
                encoder_backend: "Pure-Rust Lossless Remuxer".into(),
                audio_speed_ratio: 1.0,
                ..Default::default()
            });
        }
        if let Some(reason) = cancelled {
            return Err(reason);
        }
        if req.lossless {
            return Err("Lossless remux is not compatible between these codecs and container; rerun without --lossless to transcode".into());
        }
    }

    // 2. Full AI-enhanced transcode / upscale via quality::encode_with_upscale_mode
    //    (ParallelNeuralPool + never-downgrade resolution floor + 8K bitrate tier).
    let (w, h) = media_pipeline::target_size_with_par(info.size, info.par, eff_height)?;
    // Reference pictures, reconstruction, scale planes, and independent
    // entropy-coding scratch. Never reduce resolution or alter the slice map.
    let pixels = u64::from(w.max(info.size.0)) * u64::from(h.max(info.size.1));
    let slices = (h / 128).max(1).min(crate::memory_budget::host_cpu_cores() as u32);
    job.ensure(pixels.saturating_mul(48 + 12 * u64::from(slices)))?;
    let out_is_mkv = fmt == TargetFormat::Mkv;
    let stage_mp4 = if out_is_mkv {
        req.output.with_extension("convert-stage.mp4")
    } else {
        req.output.clone()
    };
    let media_info = crate::media::Info {
        size: info.size,
        par: info.par,
        fps: info.fps,
        ticks: info.ticks,
        video: info.video,
        audio: info.audio,
    };
    let out_h = if eff_height > 0 { eff_height } else { info.size.1 & !1 };
    let target_kbps = req.quality.kbps(out_h, false);
    let transcode_res = (|| -> R<String> {
        let mut p1 = |f: f32| progress(if out_is_mkv { f * 0.9 } else { f });
        let desc = crate::quality::encode_with_upscale_mode(
            &req.source,
            &stage_mp4,
            &media_info,
            eff_height,
            req.quality,
            req.detail,
            req.upscale_mode.as_deref(),
            &mut p1,
        )?;
        if out_is_mkv {
            let title = if !req.tags.title.trim().is_empty() {
                req.tags.title.clone()
            } else {
                req.source
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_owned()
            };
            let (frames, _) = mkv::remux_mp4_to_mkv(
                &stage_mp4,
                &req.output,
                &title,
                &profile::Colour::default(),
                |f| progress(0.9 + f * 0.1),
            )?;
            Ok(format!("{desc}  ·  MKV ({frames} frames)"))
        } else {
            Ok(desc)
        }
    })();
    if out_is_mkv {
        let _ = fs::remove_file(&stage_mp4);
    }
    let summary = transcode_res?;
    Ok(ConvertExecutionReceipt {
        summary,
        video_codec: "h264".into(),
        rate_control: "vbr".into(),
        passes_executed: 1,
        target_bitrate_kbps: target_kbps,
        frame_rate_num: info.fps.0.max(1),
        frame_rate_den: info.fps.1.max(1),
        encoder_backend: "Pure-Rust Multicore CABAC H.264".into(),
        audio_speed_ratio: 1.0,
        ..Default::default()
    })
}

/// Normalize a requested video codec key into `(canonical_name, live_codec, all_intra)`.
fn parse_export_video_codec(
    raw: Option<&str>,
) -> R<(String, disc_os_ffi::h264_annexb::LiveVideoCodec, bool)> {
    use disc_os_ffi::h264_annexb::LiveVideoCodec;
    let key = raw.unwrap_or("h264").trim().to_ascii_lowercase();
    match key.as_str() {
        "" | "h264" | "h.264" | "avc" | "avc1" => Ok(("h264".into(), LiveVideoCodec::H264, false)),
        "h264_intra" | "mezzanine" | "intra" | "all_intra" | "all-intra" | "avc_intra" => {
            Ok(("h264_intra".into(), LiveVideoCodec::H264, true))
        }
        "hevc" | "h265" | "h.265" | "hvc1" => Ok(("hevc".into(), LiveVideoCodec::Hevc, false)),
        "av1" | "av01" => Ok(("av1".into(), LiveVideoCodec::Av1, false)),
        other => Err(format!(
            "Unsupported export video codec {other:?}. Use h264, h264_intra (mezzanine), hevc, or av1"
        )),
    }
}

/// Normalize a requested rate-control mode into `(canonical_label, RateControlMode, passes)`.
fn parse_export_rate_control(
    exp: &VideoExportSettings,
) -> R<(String, media_pipeline::h264::RateControlMode, u8)> {
    use media_pipeline::h264::RateControlMode;
    let raw = exp
        .rate_control
        .as_deref()
        .unwrap_or(if exp.passes == Some(2) {
            "vbr_2pass"
        } else if exp.crf.is_some() {
            "crf"
        } else if exp.cqp.is_some() {
            "cqp"
        } else {
            "vbr"
        })
        .trim()
        .to_ascii_lowercase();
    match raw.as_str() {
        "" | "vbr" | "vbr_1pass" | "vbr1" => {
            if exp.passes == Some(2) {
                Ok(("vbr_2pass".into(), RateControlMode::Vbr2Pass, 2))
            } else {
                Ok(("vbr_1pass".into(), RateControlMode::Vbr, 1))
            }
        }
        "vbr_2pass" | "vbr2" | "2pass" | "two_pass" => {
            Ok(("vbr_2pass".into(), RateControlMode::Vbr2Pass, 2))
        }
        "cbr" | "constant" => Ok(("cbr".into(), RateControlMode::Cbr, 1)),
        "cqp" | "qp" => {
            let qp = exp.cqp.unwrap_or(18);
            if qp > 51 {
                return Err("CQP must be between 0 and 51".into());
            }
            Ok(("cqp".into(), RateControlMode::Cqp { qp }, 1))
        }
        "crf" => {
            let crf = exp.crf.unwrap_or(18.0);
            if !crf.is_finite() || !(0.0..=51.0).contains(&crf) {
                return Err(format!("CRF value {crf} must be between 0.0 and 51.0"));
            }
            let crf_tenths = (crf * 10.0).round() as u16;
            Ok(("crf".into(), RateControlMode::CrfTenths { crf_tenths }, 1))
        }
        other => Err(format!(
            "Unsupported rate_control {other:?}. Use vbr_1pass, vbr_2pass, cbr, cqp, or crf"
        )),
    }
}

/// Chapter times use the output cadence. Borrow the decoded planes by
/// transferring their buffers to the scene detector and back without copies.
fn export_chapters(
    policy: Option<(crate::autopilot::Chaptering, u16)>,
    frames: &mut [(Vec<u8>, Vec<u8>, Vec<u8>)],
    width: u32,
    height: u32,
    timestamp: impl Fn(usize) -> u64,
) -> R<Vec<media_pipeline::types::MarkerSpan>> {
    use crate::autopilot::Chaptering;
    use crate::scene_chapters::{shot_boundaries, ChapterSettings};
    use media_pipeline::types::{MarkerKind, MarkerSpan};
    let duration = timestamp(frames.len());
    let starts = match policy {
        None | Some((Chaptering::None, _)) => return Ok(Vec::new()),
        Some((Chaptering::Fixed, 0)) => return Err("Chapter interval must be positive".into()),
        Some((Chaptering::Fixed, minutes)) => {
            (0..duration).step_by(usize::from(minutes) * 60_000).collect::<Vec<_>>()
        }
        Some((Chaptering::Scene, _)) => {
            let pictures: Vec<_> = frames.iter_mut().map(|frame| {
                let (luma, cb, cr) = std::mem::take(frame);
                crate::scene_qc::Picture { width, height, luma, cb, cr }
            }).collect();
            let cuts = shot_boundaries(&pictures, &ChapterSettings::default());
            for (frame, picture) in frames.iter_mut().zip(pictures) {
                *frame = (picture.luma, picture.cb, picture.cr);
            }
            let mut starts = vec![0];
            starts.extend(cuts.iter().map(|cut| timestamp(cut.frame as usize)).filter(|&t| t < duration));
            starts.dedup();
            starts
        }
    };
    // The chapter count in the container's chpl atom is a single byte.
    if starts.len() > usize::from(u8::MAX) {
        return Err("The chapter list exceeds the container's one-byte chapter count".into());
    }
    Ok(starts.iter().enumerate().map(|(i, &start_ms)| MarkerSpan {
        start_ms,
        end_ms: starts.get(i + 1).copied().unwrap_or(duration),
        kind: MarkerKind::Chapter,
        label: format!("Chapter {}", i + 1),
    }).collect())
}

/// Execute the full Premiere-compatible video export pipeline:
/// VBR 1-pass / 2-pass with target & max bitrate, CRF, CQP, CBR, CFR cadence
/// pacing, edit-ready All-Intra mezzanine, hardware encoder dispatch with
/// truthful multicore CPU fallback, and Premiere-style lossless audio resync.
fn encode_video_with_export_settings(
    req: &ConvertRequest,
    fmt: TargetFormat,
    info: &source::Info,
    eff_height: u32,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<ConvertExecutionReceipt> {
    use crate::screen_capture::studio::recorder::LiveVideoEncoder;
    use disc_os_ffi::h264_annexb::LiveVideoCodec;
    use media_pipeline::h264::{analyze_frame_pass1, frame_complexity_luma, solve_two_pass_plan, H264EncoderConfig, RealH264Encoder};

    let (codec_name, live_codec, all_intra) =
        parse_export_video_codec(req.export.video_codec.as_deref())?;
    let (rc_name, rc_mode, passes) = parse_export_rate_control(&req.export)?;

    if let (Some(target), Some(max)) = (req.export.target_bitrate_kbps, req.export.max_bitrate_kbps)
    {
        if target == 0 || max == 0 {
            return Err("Target and max video bitrates must be greater than zero".into());
        }
        if max < target {
            return Err(format!(
                "max_bitrate_kbps ({max}) must be greater than or equal to target_bitrate_kbps ({target})"
            ));
        }
    }

    let clip = crate::footage::read(&req.source)?;
    if clip.frames.is_empty() || clip.width < 16 || clip.height < 16 {
        return Err("The source file contains no decodable video frames".into());
    }

    let (target_w, target_h) = if eff_height == 0 {
        ((clip.width as u32) & !1, (clip.height as u32) & !1)
    } else {
        media_pipeline::target_size_with_par(
            (clip.width as u32, clip.height as u32),
            info.par,
            eff_height,
        )?
    };
    let (src_fps_num, src_fps_den) = if clip.fps.0 > 0 && clip.fps.1 > 0 {
        clip.fps
    } else if info.fps.0 > 0 && info.fps.1 > 0 {
        info.fps
    } else {
        (30, 1)
    };
    let (out_fps_num, out_fps_den) = match req.export.frame_rate {
        Some((n, d)) if n > 0 && d > 0 => (n, d),
        Some(_) => return Err("Export frame_rate numerator and denominator must be positive".into()),
        None => (src_fps_num, src_fps_den),
    };
    let fps_rounded = ((u64::from(out_fps_num) + u64::from(out_fps_den) / 2)
        / u64::from(out_fps_den.max(1)))
    .max(1) as u32;

    let default_target_kbps = if all_intra {
        req.quality.kbps(target_h, false).saturating_mul(2).max(20_000)
    } else {
        req.quality.kbps(target_h, false)
    };
    let target_kbps = req
        .export
        .target_bitrate_kbps
        .filter(|&v| v > 0)
        .unwrap_or(default_target_kbps);
    let max_kbps = req.export.max_bitrate_kbps.map(|m| m.max(target_kbps));
    let gop_frames = if all_intra {
        1
    } else {
        req.export
            .keyframe_interval
            .filter(|&g| g > 0)
            .unwrap_or(fps_rounded.saturating_mul(2).max(1))
    };

    // Exact rational CFR cadence resampling: map output frame indices onto
    // source frames when target CFR differs from source frame rate.
    let src_count = clip.frames.len();
    let count = (src_count as u128 * u128::from(src_fps_den) * u128::from(out_fps_num))
        / (u128::from(src_fps_num) * u128::from(out_fps_den));
    let out_count = usize::try_from(count.max(1)).map_err(|_| "Output frame count overflow")?;
    let pixels = u64::from(target_w) * u64::from(target_h);
    let frame_bytes = pixels.checked_add(pixels / 2)
        .and_then(|n| n.checked_add(std::mem::size_of::<[Vec<u8>; 3]>() as u64))
        .and_then(|n| n.checked_mul(out_count as u64))
        .ok_or("Output frame storage exceeds addressable memory")?;
    let yolo = crate::memory_budget::shared_config().mode.is_yolo();
    let _frames = crate::memory_budget::BudgetLease::reserve("export pictures", frame_bytes, yolo)?;

    // Prepare YUV420p frames (with optional cleanup & rescaling).
    let cleanup_cfg = if req.quality.cleanup() {
        media_pipeline::cleanup::Cleanup::from_settings(req.quality.texture(), 0)
    } else {
        media_pipeline::cleanup::Cleanup::default()
    };
    let mut temporal_state = media_pipeline::cleanup::TemporalState::default();
    let scale_topo = media_pipeline::active_topology(false);
    let resampler = if req.quality.grain() {
        media_pipeline::scale::Resampler::Bicubic
    } else {
        media_pipeline::scale::Resampler::Lanczos
    };
    let need_scale = clip.width != target_w as usize || clip.height != target_h as usize;

    let mut yuv_frames: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::new();
    yuv_frames.try_reserve_exact(out_count)
        .map_err(|e| format!("Cannot reserve export frames: {e}"))?;
    for idx in 0..out_count {
        let source_index = (idx as u128 * u128::from(out_fps_den) * u128::from(src_fps_num))
            / (u128::from(out_fps_num) * u128::from(src_fps_den));
        let src_i = source_index.min((src_count - 1) as u128) as usize;
        let (mut y, mut u, mut v) =
            media_pipeline::color::rgb24_to_yuv420p(&clip.frames[src_i], clip.width, clip.height)?;
        if !cleanup_cfg.is_empty() {
            let cleaned = media_pipeline::cleanup::clean(
                &cleanup_cfg,
                &y,
                &u,
                &v,
                clip.width,
                clip.height,
                &mut temporal_state,
            );
            y = cleaned.luma;
            u = cleaned.cb;
            v = cleaned.cr;
        }
        if need_scale {
            let (sy, su, sv) = media_pipeline::scale::rescale_yuv420p(
                &scale_topo,
                resampler,
                &y,
                &u,
                &v,
                clip.width,
                clip.height,
                target_w as usize,
                target_h as usize,
            );
            y = sy;
            u = su;
            v = sv;
        }
        yuv_frames.push((y, u, v));
        progress(0.25 * (idx + 1) as f32 / out_count as f32)?;
    }

    let timestamp = |i: usize, scale: u64| -> u64 {
        (i as u128 * u128::from(scale) * u128::from(out_fps_den) / u128::from(out_fps_num))
            .min(u128::from(u64::MAX)) as u64
    };
    let mut workers_used = None;
    let pass_stats = if passes == 2 {
        let indices: Vec<_> = (0..yuv_frames.len()).collect();
        let (stats, receipt) = media_pipeline::compute::parallel_map(
            &scale_topo, "export picture analysis", &indices, |&i| {
                let y = &yuv_frames[i].0;
                let prev = i.checked_sub(1).map(|p| yuv_frames[p].0.as_slice());
                let mut stat = analyze_frame_pass1(
                    y, prev, target_w as usize, target_h as usize, i as u64,
                    timestamp(i, 1_000_000), i % gop_frames as usize == 0,
                    (i % gop_frames as usize) as u32, gop_frames, false,
                );
                // Include the block-local texture estimate alongside motion and scene cuts.
                stat.combined_complexity *= frame_complexity_luma(y, target_w as usize, target_h as usize);
                stat
            },
        );
        workers_used = Some(receipt.threads);
        progress(0.35)?;
        Some(stats)
    } else {
        None
    };
    let out_is_mkv = fmt == TargetFormat::Mkv;
    let stage_mp4 = if out_is_mkv {
        req.output.with_extension("convert-stage.mp4")
    } else {
        req.output.clone()
    };

    let title = if !req.tags.title.trim().is_empty() {
        req.tags.title.clone()
    } else {
        req.source
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_owned()
    };
    let tags = media_pipeline::metadata::playback_tags(&media_pipeline::MediaTags {
        title: title.clone(),
        ..Default::default()
    });
    let chapters = export_chapters(req.export.chapters, &mut yuv_frames, target_w, target_h,
        |i| timestamp(i, 1_000))?;
    let mut writer = mp4::Mp4Writer::create(
        &stage_mp4,
        target_w,
        target_h,
        fps_rounded,
        &tags,
        &chapters,
    )?;
    writer.set_yolo(yolo)?;
    if fmt == TargetFormat::Mov {
        writer.set_brand(mp4::Mp4Brand::QuickTime);
    }
    writer.set_picture_rate(out_fps_num, out_fps_den)?;

    // Determine whether hardware encoder dispatch should be attempted.
    // Hardware encoders handle H.264/HEVC/AV1 1-pass; 2-pass VBR, CRF, CQP,
    // and All-Intra mezzanine run on the deterministic multicore software
    // H.264 engine unless HEVC/AV1 explicitly requires a hardware encoder.
    let hw_requested = req.export.hardware_encoder.unwrap_or(false)
        || matches!(live_codec, LiveVideoCodec::Hevc | LiveVideoCodec::Av1);
    let sw_required_for_mode = live_codec == LiveVideoCodec::H264
        && (all_intra
            || passes == 2
            || matches!(
                rc_mode,
                media_pipeline::h264::RateControlMode::Crf { .. }
                    | media_pipeline::h264::RateControlMode::CrfTenths { .. }
                    | media_pipeline::h264::RateControlMode::Cqp { .. }
            ));

    if live_codec != LiveVideoCodec::H264 && (passes != 1 || !matches!(rc_mode, media_pipeline::h264::RateControlMode::Vbr | media_pipeline::h264::RateControlMode::Cbr)) {
        return Err(format!("{} hardware export does not implement {rc_name}", live_codec.label()));
    }
    let topology = media_pipeline::active_topology(hw_requested && !sw_required_for_mode);
    let mut encoder_backend = String::new();
    let mut hardware_used = false;
    let mut fallback_to_cpu = false;
    let mut fallback_reason: Option<String> = None;
    let mut frames_encoded = 0u64;

    let try_hw = hw_requested && !sw_required_for_mode;
    let mut used_hw_path = false;
    if try_hw {
        match LiveVideoEncoder::open_strict_codec(
            target_w as usize,
            target_h as usize,
            fps_rounded,
            target_kbps,
            gop_frames,
            crate::screen_capture::config::EncoderPreference::Auto,
            live_codec,
            topology.default_workers.max(1),
        ) {
            Ok(mut live_enc) if live_enc.is_hardware() => {
                hardware_used = true;
                encoder_backend = live_enc.label();
                let (fourcc, cfg_fourcc) = match live_enc.codec() {
                    LiveVideoCodec::H264 => (*b"avc1", *b"avcC"),
                    LiveVideoCodec::Hevc => (*b"hvc1", *b"hvcC"),
                    LiveVideoCodec::Av1 => (*b"av01", *b"av1C"),
                };
                let mut config_set = false;
                let mut scratch_buf = Vec::new();
                let mut hw_packets = Vec::new();
                let mut hw_err: Option<String> = None;
                for (i, (y, u, v)) in yuv_frames.iter().enumerate() {
                    let pts_ms = timestamp(i, 1_000);
                    let force_key = all_intra || i == 0 || (i as u32 % gop_frames == 0);
                    match live_enc.encode_i420(
                        &topology,
                        y,
                        u,
                        v,
                        &mut scratch_buf,
                        fps_rounded,
                        pts_ms,
                        force_key,
                    ) {
                        Ok(pkts) => hw_packets.extend(pkts),
                        Err(e) => {
                            hw_err = Some(e);
                            break;
                        }
                    }
                    progress(0.35 + 0.45 * (i + 1) as f32 / yuv_frames.len().max(1) as f32)?;
                }
                if hw_err.is_none() {
                    hw_packets.extend(live_enc.flush_frames());
                }
                if let Some(err) = hw_err {
                    if live_codec != LiveVideoCodec::H264 {
                        let _ = fs::remove_file(&stage_mp4);
                        return Err(format!("{} hardware export failed: {err}", live_codec.label()));
                    }
                    hardware_used = false;
                    fallback_to_cpu = true;
                    fallback_reason = Some(format!("Hardware encoder runtime fallback: {err}"));
                } else if hw_packets.is_empty() {
                    if live_codec != LiveVideoCodec::H264 {
                        let _ = fs::remove_file(&stage_mp4);
                        return Err(format!("{} hardware encoder produced zero frames", live_codec.label()));
                    }
                    hardware_used = false;
                    fallback_to_cpu = true;
                    fallback_reason = Some("Hardware encoder returned 0 frames; fell back to multicore CPU".into());
                } else {
                    for pkt in &hw_packets {
                        if !config_set {
                            if let Some(ref cfg) = pkt.config_record {
                                writer.set_video_codec(fourcc, cfg_fourcc, cfg.clone());
                                config_set = true;
                            }
                        }
                        writer.write_video_sample(&pkt.sample, pkt.keyframe)?;
                        frames_encoded += 1;
                    }
                    used_hw_path = true;
                }
            }
            Ok(_sw) => {
                if live_codec != LiveVideoCodec::H264 {
                    let _ = fs::remove_file(&stage_mp4);
                    return Err(format!(
                        "{} export requires a compatible host hardware encoder",
                        live_codec.label()
                    ));
                }
                fallback_to_cpu = hw_requested;
                fallback_reason = Some(
                    "No compatible hardware video encoder available; executed on multicore CPU"
                        .into(),
                );
            }
            Err(err) => {
                if live_codec != LiveVideoCodec::H264 {
                    let _ = fs::remove_file(&stage_mp4);
                    return Err(format!(
                        "{} export refused (no compatible hardware encoder): {err}",
                        live_codec.label()
                    ));
                }
                fallback_to_cpu = hw_requested;
                fallback_reason = Some(format!(
                    "Hardware video encoder unavailable ({err}); executed on multicore CPU"
                ));
            }
        }
    } else if hw_requested && sw_required_for_mode {
        fallback_to_cpu = true;
        fallback_reason = Some(format!(
            "Mode '{rc_name}' / codec '{codec_name}' executed on deterministic multicore CPU encoder"
        ));
    }

    if !used_hw_path {
        let mut enc_cfg =
            H264EncoderConfig::new_rational(target_w as usize, target_h as usize, out_fps_num, out_fps_den, target_kbps);
        enc_cfg.rate_control = rc_mode;
        enc_cfg.max_bitrate_kbps = max_kbps;
        enc_cfg.keyframe_interval = gop_frames;
        enc_cfg.all_intra = all_intra;
        if all_intra {
            enc_cfg.b_frames = 0;
            enc_cfg.qp_min = 4;
        }
        let plan = pass_stats.as_ref().map(|stats| solve_two_pass_plan(
            stats, f64::from(out_fps_num) / f64::from(out_fps_den), target_kbps,
            max_kbps, None, enc_cfg.qp_min, enc_cfg.qp_max,
        ));
        let mut encoder = RealH264Encoder::with_config(enc_cfg);
        if let Some(plan) = plan {
            encoder.set_two_pass_plan(plan);
        }
        encoder.mv_track_threads = topology.default_workers.max(1);
        writer.set_video_config(encoder.avcc_record());
        encoder_backend = if all_intra {
            "Pure-Rust Multicore CABAC H.264 All-Intra Mezzanine".into()
        } else if passes == 2 {
            "Pure-Rust Multicore CABAC H.264 (2-Pass VBR)".into()
        } else {
            format!("Pure-Rust Multicore CABAC H.264 ({})", rc_name.to_ascii_uppercase())
        };
        for (i, (y, u, v)) in yuv_frames.iter().enumerate() {
            let force_key = all_intra || i % gop_frames as usize == 0;
            let (sample, receipt) = encoder.encode_yuv420p_checked(
                &topology, y, u, v, timestamp(i, 1_000_000), force_key,
            )?;
            workers_used = Some(receipt.threads.max(workers_used.unwrap_or(0)));
            writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
            frames_encoded += 1;
            progress(0.35 + 0.45 * (i + 1) as f32 / yuv_frames.len().max(1) as f32)?;
        }
    }

    // Carry audio tracks in preferred language order (English non-commentary first).
    let mut audio_order: Vec<usize> = (0..clip.audio.len()).collect();
    audio_order.sort_by_key(|&i| {
        let tr = &clip.audio[i];
        let is_eng = tr.language.eq_ignore_ascii_case(b"eng");
        let is_comm = tr.name.to_ascii_lowercase().contains("commentary");
        if is_eng && !is_comm {
            0u8
        } else if is_eng {
            1u8
        } else {
            2u8
        }
    });
    for &src_idx in &audio_order {
        let sound = &clip.audio[src_idx];
        if !matches!(sound.channels, 1 | 2 | 6) || sound.sample_rate == 0 || sound.samples.is_empty()
        {
            continue;
        }
        let out_rate = if matches!(
            sound.sample_rate,
            32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
        ) {
            sound.sample_rate
        } else {
            48_000
        };
        let aac_enc = aac::AacEncoder::new(
            out_rate,
            sound.channels as u16,
            req.audio_bitrate_kbps.max(96),
        );
        let track_idx = writer.add_audio(mp4::AudioTrackSpec::aac(
            if sound.name.is_empty() { "Audio" } else { &sound.name },
            sound.language,
            aac_enc.sample_rate,
            aac_enc.channels,
            aac_enc.audio_specific_config(),
        ));
        let mut pcm: Vec<i16> = sound
            .samples
            .iter()
            .map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect();
        if aac_enc.sample_rate != sound.sample_rate {
            pcm = aac::resample_pcm_i16(&pcm, sound.channels, sound.sample_rate, aac_enc.sample_rate);
        }
        let frame_len = 1024 * sound.channels;
        if pcm.len() % frame_len != 0 {
            pcm.resize(pcm.len().div_ceil(frame_len) * frame_len, 0);
        }
        for sample in aac_enc.encode_pcm(&pcm, 0) {
            writer.set_audio_frame_samples(track_idx, sample.samples_per_channel);
            writer.write_audio_sample(track_idx, &sample.data)?;
        }
    }

    writer.finish()?;

    // Premiere-style lossless audio resync post-pass when requested on MP4/MOV with audio.
    let mut audio_resync_applied = false;
    let mut audio_resync_offset_ms = req.export.audio_resync_ms.unwrap_or(0);
    let mut audio_speed_ratio = req.export.audio_speed_ratio.unwrap_or(1.0);
    let wants_resync = req.export.audio_sync_reference.is_some()
        || audio_resync_offset_ms != 0
        || (audio_speed_ratio - 1.0).abs() > 1e-6;
    if wants_resync && (clip.audio.is_empty() || live_codec != LiveVideoCodec::H264) {
        return Err("Audio resync requires an audio track and H.264 video".into());
    }
    if wants_resync {
        if let Some(ref ref_path) = req.export.audio_sync_reference {
            let (est, rep) = media_pipeline::audio_sync::auto_resync_mp4_from_reference(
                &stage_mp4,
                ref_path,
                &stage_mp4,
                true,
                |f| progress(0.82 + f * 0.08),
            )?;
            audio_resync_applied = rep.is_some();
            audio_resync_offset_ms = est.offset_ms;
            audio_speed_ratio = rep
                .as_ref()
                .map_or(est.recommended_video_speed_ratio, |r| r.video_speed_ratio);
        } else {
            let rep = media_pipeline::audio_sync::resync_mp4_audio(
                &stage_mp4,
                &stage_mp4,
                &media_pipeline::audio_sync::ResyncOptions {
                    offset_ms: audio_resync_offset_ms,
                    video_speed_ratio: audio_speed_ratio,
                    audio_track: req.audio_track,
                },
                |f| progress(0.82 + f * 0.08),
            )?;
            audio_resync_applied = true;
            audio_resync_offset_ms = rep.offset_ms;
            audio_speed_ratio = rep.video_speed_ratio;
        }
    }

    if out_is_mkv {
        let mkv_res = mkv::remux_mp4_to_mkv(
            &stage_mp4,
            &req.output,
            &title,
            &profile::Colour::default(),
            |f| progress(0.9 + f * 0.1),
        );
        let _ = fs::remove_file(&stage_mp4);
        mkv_res?;
    } else {
        progress(1.0)?;
    }

    let summary = format!(
        "{target_w} × {target_h}  ·  {}  ·  {} ({}-pass)  ·  {} kbps{}  ·  {}/{} CFR  ·  {} frames  ·  {}",
        codec_name.to_ascii_uppercase(),
        rc_name.to_ascii_uppercase(),
        passes,
        target_kbps,
        max_kbps.map(|m| format!(" / max {m} kbps")).unwrap_or_default(),
        out_fps_num,
        out_fps_den,
        frames_encoded,
        encoder_backend
    );

    Ok(ConvertExecutionReceipt {
        summary,
        video_codec: codec_name,
        rate_control: rc_name,
        passes_executed: passes,
        target_bitrate_kbps: target_kbps,
        max_bitrate_kbps: max_kbps,
        crf: match rc_mode {
            media_pipeline::h264::RateControlMode::CrfTenths { crf_tenths } => Some(f32::from(crf_tenths) / 10.0),
            _ => None,
        },
        cqp: match rc_mode {
            media_pipeline::h264::RateControlMode::Cqp { qp } => Some(qp),
            _ => None,
        },
        constant_frame_rate: req.export.constant_frame_rate || req.export.frame_rate.is_some(),
        frame_rate_num: out_fps_num,
        frame_rate_den: out_fps_den,
        all_intra,
        encoder_backend,
        hardware_encoder_requested: hw_requested,
        hardware_encoder_used: hardware_used,
        fallback_to_cpu,
        fallback_reason,
        frames_encoded,
        workers_used,
        audio_resync_applied,
        audio_resync_offset_ms,
        audio_speed_ratio,
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust Audio Extraction, Decoding & Mastering (WAV / FLAC / AU / M4A / AC-3)
// ---------------------------------------------------------------------------

enum ExtractedAudio {
    Ac3(Vec<u8>),
    Mp2(Vec<u8>),
    Aac {
        samples: Vec<Vec<u8>>,
        sample_rate: u32,
        channels: u16,
        asc: [u8; 2],
    },
    Pcm {
        sample_rate: u32,
        channels: u16,
        bit_depth: u16,
        samples: Vec<i32>,
    },
    /// Normalized float samples at full scale 1.0, for sources whose native
    /// representation is float (IRCAM 32-bit float) or exceeds the integer
    /// path's 24-bit range (IRCAM 32-bit PCM).
    Float {
        sample_rate: u32,
        channels: u16,
        samples: Vec<f32>,
    },
}

/// Inspect the selected source soundtrack using the same extraction path as
/// conversion, so delivery selection reflects the track actually encoded.
pub fn source_audio_channels(path: &Path, track_index: Option<usize>) -> R<u16> {
    let extracted = extract_audio_track(path, track_index, None)?;
    Ok(match extracted {
        ExtractedAudio::Aac { channels, .. }
        | ExtractedAudio::Pcm { channels, .. }
        | ExtractedAudio::Float { channels, .. } => channels,
        other => decode_audio(other)?.channels,
    })
}

fn is_wav_header(head: &[u8]) -> bool {
    head.len() >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"WAVE"
}

fn is_flac_header(head: &[u8]) -> bool {
    head.len() >= 4 && &head[0..4] == b"fLaC"
}

fn extract_audio_track(
    path: &Path,
    track_index: Option<usize>,
    job: Option<&conversion_resources::Job>,
) -> R<ExtractedAudio> {
    let head = {
        let mut buf = [0u8; 16];
        let mut f = File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
        let n = std::io::Read::read(&mut f, &mut buf).unwrap_or(0);
        buf[..n].to_vec()
    };
    if is_wav_header(&head) {
        let (sr, ch, bps, samples) = read_wav(path)?;
        return Ok(ExtractedAudio::Pcm {
            sample_rate: sr,
            channels: ch,
            bit_depth: bps,
            samples,
        });
    }
    if is_flac_header(&head) {
        let bytes = conversion_resources::read(path)?;
        let (sr, ch, bps, samples) = decode_flac_inner(&bytes, job)?;
        return Ok(ExtractedAudio::Pcm {
            sample_rate: sr,
            channels: ch,
            bit_depth: bps,
            samples,
        });
    }
    if ircam::looks_like_ircam(&head) {
        let bytes = conversion_resources::read(path)?;
        let (track, header) = ircam::decode_ircam_with_header(&bytes)?;
        let channels = u16::try_from(header.channels).unwrap_or(1);
        let job_bytes = (track.samples.len() * 4) as u64;
        if let Some(job) = job {
            job.ensure(job_bytes)?;
        }
        // 16-bit PCM and G.711 expand to the exact native 16-bit integer
        // range; float and 32-bit PCM keep the pipeline's float
        // representation so no precision is invented or dropped early.
        return Ok(match header.encoding {
            ircam::IrcamEncoding::Pcm16 | ircam::IrcamEncoding::MuLaw | ircam::IrcamEncoding::Alaw => {
                ExtractedAudio::Pcm {
                    sample_rate: header.sample_rate,
                    channels,
                    bit_depth: 16,
                    samples: track
                        .samples
                        .iter()
                        .map(|&s| (s * 32_768.0).round() as i32)
                        .collect(),
                }
            }
            ircam::IrcamEncoding::Pcm32 | ircam::IrcamEncoding::Float32 => ExtractedAudio::Float {
                sample_rate: header.sample_rate,
                channels,
                samples: track.samples,
            },
        });
    }
    if disc_library::audio_codecs::pvf::looks_like_pvf(&head) {
        let bytes = conversion_resources::read(path)?;
        let pcm = disc_library::audio_codecs::pvf::decode_pvf_pcm(&bytes)?;
        if let Some(job) = job {
            job.ensure(pcm.samples.len() as u64 * 4)?;
        }
        // 8-bit samples expand to left-aligned 16-bit integers, 16-bit
        // samples pass through at their native width, and 32-bit samples
        // fold into the pipeline's 24-bit ceiling by rounding — the same
        // treatment the WAV reader gives 32-bit float sources.
        let channels = u16::try_from(pcm.channels).unwrap_or(1);
        let samples = match pcm.bits {
            8 => pcm.samples.iter().map(|&v| v << 8).collect(),
            16 => pcm.samples,
            _ => pcm
                .samples
                .iter()
                .map(|&v| {
                    (f64::from(v) / 256.0)
                        .round()
                        .clamp(-8_388_608.0, 8_388_607.0) as i32
                })
                .collect(),
        };
        return Ok(ExtractedAudio::Pcm {
            sample_rate: pcm.sample_rate,
            channels,
            bit_depth: if pcm.bits == 32 { 24 } else { 16 },
            samples,
        });
    }
    // A Sun/NeXT AU file is recognized by its content, exactly like the
    // library import path, so `--convert` accepts `.au` and `.snd` sources.
    if au::looks_like_au(&head) {
        let bytes = conversion_resources::read(path)?;
        let header = au::parse(&bytes)?;
        let frames = header.frames().saturating_mul(usize::from(header.channels));
        if let Some(job) = job {
            job.ensure(frames.saturating_mul(8) as u64)?;
        }
        // Quantize the codec's normalized samples onto the pipeline grid that
        // carries their full fidelity. Every AU encoding round-trips exactly
        // through its own scale, so integer sources stay bit-exact and float
        // sources land on the same 24-bit grid the 32-bit float WAV path uses.
        let bits = au::conversion_bit_depth(header.encoding);
        let (scale, low, high) = if bits == 24 {
            (8_388_608.0f64, -8_388_608.0f64, 8_388_607.0f64)
        } else {
            (32_768.0f64, -32_768.0f64, 32_767.0f64)
        };
        let samples = au::decode_range(&bytes, &header, 0, header.data_size as usize)?
            .into_iter()
            .map(|s| (f64::from(s) * scale).round().clamp(low, high) as i32)
            .collect();
        return Ok(ExtractedAudio::Pcm {
            sample_rate: header.sample_rate,
            channels: header.channels as u16,
            bit_depth: bits,
            samples,
        });
    }
    if let Some(adts_offset) = detect_adts_input(path, &head)? {
        let (sample_rate, channels, asc, samples) = parse_adts_file(path, adts_offset, job)?;
        return Ok(ExtractedAudio::Aac {
            samples,
            sample_rate,
            channels,
            asc,
        });
    }

    let wanted = track_index.unwrap_or(0);
    match source::detect(path)? {
        source::SourceKind::Ac3Elementary => {
            Ok(ExtractedAudio::Ac3(conversion_resources::read(path)?))
        }
        source::SourceKind::ProgramStream => {
            let info = ps::PsDemuxer::probe(path)?;
            let mut candidates: Vec<(bool, u8)> = Vec::new();
            if info.has_ac3 {
                for id in 0x80u8..=0x87 {
                    if let Ok(b) = ps::extract_audio_stream(path, id) {
                        if !b.is_empty() {
                            candidates.push((true, id));
                        }
                    }
                }
            }
            if info.has_mp2 {
                for id in 0xC0u8..=0xC7 {
                    if let Ok(b) = ps::extract_audio_stream(path, id) {
                        if !b.is_empty() {
                            candidates.push((false, id));
                        }
                    }
                }
            }
            if candidates.is_empty() {
                return Err("No extractable AC-3 or MP2 audio track in program stream".into());
            }
            let &(is_ac3, id) = candidates.get(wanted).ok_or_else(|| {
                format!(
                    "Requested audio track {} out of range ({} track(s) found)",
                    wanted + 1,
                    candidates.len()
                )
            })?;
            let bytes = ps::extract_audio_stream(path, id)?;
            if is_ac3 {
                Ok(ExtractedAudio::Ac3(bytes))
            } else {
                Ok(ExtractedAudio::Mp2(bytes))
            }
        }
        source::SourceKind::Mp4 => {
            let tracks = mp4::read_tracks(path)?;
            let audio_tracks: Vec<_> =
                tracks.iter().filter(|t| t.is_audio()).collect();
            if audio_tracks.is_empty() {
                return Err("MP4/MOV/M4A source contains no audio track".into());
            }
            let audio = *audio_tracks.get(wanted).ok_or_else(|| {
                format!(
                    "Requested audio track {} out of range ({} track(s) found)",
                    wanted + 1,
                    audio_tracks.len()
                )
            })?;
            let payload = audio.sizes.iter().map(|&n| u64::from(n)).sum::<u64>();
            let metadata = tracks.iter().map(|t| t.sizes.len() as u64 * 64).sum::<u64>();
            if let Some(job) = job {
                job.ensure(metadata.saturating_add(payload.saturating_mul(2)))?;
            }
            let packets = (0..audio.sizes.len()).map(|i| (audio, i, ()));
            if audio.is_ac3 || matches!(audio.codec.as_str(), ".mp2" | ".mp3") {
                let mut raw = Vec::new();
                raw.try_reserve_exact(usize::try_from(payload).map_err(|_| "Audio track too large")?)
                    .map_err(|e| format!("Audio track buffer: {e}"))?;
                mp4::visit_samples(path, packets, |(), sample| {
                    raw.extend_from_slice(&sample);
                    Ok(())
                })?;
                Ok(if audio.is_ac3 { ExtractedAudio::Ac3(raw) } else { ExtractedAudio::Mp2(raw) })
            } else {
                let mut samples = Vec::with_capacity(audio.sizes.len());
                mp4::visit_samples(path, packets, |(), sample| {
                    samples.push(sample);
                    Ok(())
                })?;
                Ok(ExtractedAudio::Aac {
                    samples,
                    sample_rate: if audio.sample_rate == 0 {
                        48_000
                    } else {
                        audio.sample_rate
                    },
                    channels: audio.channels.max(1),
                    asc: audio.audio_specific_config,
                })
            }
        }
        source::SourceKind::Matroska => {
            let demux = mkv::read_mkv_media(path)?;
            let audio_tracks: Vec<&mkv::MkvDemuxTrack> =
                demux.tracks.iter().filter(|t| t.track_type == 2).collect();
            if audio_tracks.is_empty() {
                return Err("Matroska source contains no audio track".into());
            }
            let audio = *audio_tracks.get(wanted).ok_or_else(|| {
                format!(
                    "Requested audio track {} out of range ({} track(s) found)",
                    wanted + 1,
                    audio_tracks.len()
                )
            })?;
            let tnum = audio.track_number;
            let codec_id = audio.codec_id.clone();
            let sr = if audio.sample_rate == 0 {
                48_000
            } else {
                audio.sample_rate
            };
            let ch = audio.channels.max(1);
            let codec_priv = audio.codec_private.clone();
            if codec_id == "A_AC3" {
                let mut raw = Vec::new();
                for blk in demux.blocks.iter().filter(|b| b.track_number == tnum) {
                    raw.extend_from_slice(&blk.data);
                }
                Ok(ExtractedAudio::Ac3(raw))
            } else if codec_id == "A_MPEG/L2" || codec_id == "A_MPEG/L1" {
                let mut raw = Vec::new();
                for blk in demux.blocks.iter().filter(|b| b.track_number == tnum) {
                    raw.extend_from_slice(&blk.data);
                }
                Ok(ExtractedAudio::Mp2(raw))
            } else if codec_id.starts_with("A_AAC") {
                let samples: Vec<Vec<u8>> = demux
                    .blocks
                    .into_iter()
                    .filter(|b| b.track_number == tnum)
                    .map(|b| b.data)
                    .collect();
                let asc = if codec_priv.len() >= 2 {
                    [codec_priv[0], codec_priv[1]]
                } else {
                    aac_lc_asc(sr, ch)
                };
                Ok(ExtractedAudio::Aac {
                    samples,
                    sample_rate: sr,
                    channels: ch,
                    asc,
                })
            } else if codec_id == "A_FLAC" {
                let mut stream = codec_priv;
                for blk in demux.blocks.iter().filter(|b| b.track_number == tnum) {
                    stream.extend_from_slice(&blk.data);
                }
                let (fsr, fch, fbps, fsamples) = decode_flac_inner(&stream, job)?;
                Ok(ExtractedAudio::Pcm {
                    sample_rate: fsr,
                    channels: fch,
                    bit_depth: fbps,
                    samples: fsamples,
                })
            } else {
                Err(format!(
                    "Audio codec {codec_id} extraction to PCM/AAC is not yet decoded in process"
                ))
            }
        }
        source::SourceKind::TransportStream => {
            let bytes = conversion_resources::read(path)?;
            let tracks = media_pipeline::transport::demux(&bytes)?;
            let audio_tracks: Vec<_> = tracks
                .into_iter()
                .filter(|t| {
                    matches!(
                        t.codec,
                        media_pipeline::transport::Codec::Ac3
                            | media_pipeline::transport::Codec::MpegAudio
                            | media_pipeline::transport::Codec::Aac
                    )
                })
                .collect();
            if audio_tracks.is_empty() {
                return Err("Transport stream contains no decodable AC-3, MP2, or AAC audio track".into());
            }
            let audio = audio_tracks.into_iter().nth(wanted).ok_or_else(|| {
                format!("Requested audio track {} out of range", wanted + 1)
            })?;
            match audio.codec {
                media_pipeline::transport::Codec::Ac3 => Ok(ExtractedAudio::Ac3(audio.bytes)),
                media_pipeline::transport::Codec::MpegAudio => Ok(ExtractedAudio::Mp2(audio.bytes)),
                media_pipeline::transport::Codec::Aac => {
                    let offset = find_adts_sync(&audio.bytes)
                        .ok_or("Transport AAC has no valid ADTS channel configuration")?;
                    let (sample_rate, channels, asc, samples) =
                        parse_adts_stream(&audio.bytes[offset..])?;
                    Ok(ExtractedAudio::Aac {
                        samples,
                        sample_rate,
                        channels,
                        asc,
                    })
                }
                _ => unreachable!(),
            }
        }
        _ => Err("Source container does not support pure-Rust audio extraction".into()),
    }
}

const ADTS_SAMPLE_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

fn aac_lc_asc(sample_rate: u32, channels: u16) -> [u8; 2] {
    let index = ADTS_SAMPLE_RATES
        .iter()
        .position(|&r| r == sample_rate)
        .unwrap_or(3) as u8;
    let ch_cfg: u8 = match channels {
        1..=6 => channels as u8,
        8 => 7,
        _ => 2,
    };
    [(2 << 3) | (index >> 1), ((index & 1) << 7) | (ch_cfg << 3)]
}

fn adts_header(head: &[u8]) -> Option<(u32, u16, [u8; 2], usize, usize)> {
    if head.len() < 7 || head[0] != 0xff || head[1] & 0xf6 != 0xf0 {
        return None;
    }
    if (head[6] & 0x03) != 0 {
        return None;
    }
    let header_len = if head[1] & 1 == 0 { 9 } else { 7 };
    if head.len() < header_len {
        return None;
    }
    let index = ((head[2] >> 2) & 0x0f) as usize;
    let rate = *ADTS_SAMPLE_RATES.get(index)?;
    let raw_channels = (u16::from(head[2] & 1) << 2) | u16::from(head[3] >> 6);
    if raw_channels == 0 || raw_channels > 7 {
        return None;
    }
    let channels = if raw_channels == 7 { 8 } else { raw_channels };
    let frame_len = (usize::from(head[3] & 3) << 11)
        | (usize::from(head[4]) << 3)
        | usize::from(head[5] >> 5);
    if frame_len <= header_len {
        return None;
    }
    let object = ((head[2] >> 6) & 3) + 1;
    if object != 2 {
        return None;
    }
    let asc = [
        (object << 3) | ((index as u8) >> 1),
        (((index as u8) & 1) << 7) | ((raw_channels as u8) << 3),
    ];
    Some((rate, channels, asc, header_len, frame_len))
}

fn id3v2_tag_len(head: &[u8]) -> Option<u64> {
    if head.len() < 10
        || &head[..3] != b"ID3"
        || head[3] == 0xff
        || head[4] == 0xff
        || head[6..10].iter().any(|&b| b >= 0x80)
    {
        return None;
    }
    let size = (u64::from(head[6]) << 21)
        | (u64::from(head[7]) << 14)
        | (u64::from(head[8]) << 7)
        | u64::from(head[9]);
    let footer = if head[5] & 0x10 != 0 { 10 } else { 0 };
    Some(10 + size + footer)
}

fn detect_adts_input(path: &Path, head: &[u8]) -> R<Option<u64>> {
    use std::io::{Read, Seek, SeekFrom};

    if adts_header(head).is_some() {
        return Ok(Some(0));
    }
    let is_aac_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("aac"));
    if let Some(offset) = id3v2_tag_len(head) {
        let mut f = File::open(path).map_err(|e| format!("Open AAC {}: {e}", path.display()))?;
        if f.seek(SeekFrom::Start(offset)).is_ok() {
            let mut probe = [0u8; 9];
            let n = f.read(&mut probe).unwrap_or(0);
            if adts_header(&probe[..n]).is_some() {
                return Ok(Some(offset));
            }
        }
        if is_aac_ext {
            return Ok(Some(offset));
        }
    }
    let looks_like_mp4 = head.len() >= 8 && &head[4..8] == b"ftyp";
    if is_aac_ext && !looks_like_mp4 {
        return Ok(Some(0));
    }
    Ok(None)
}

fn find_adts_sync(bytes: &[u8]) -> Option<usize> {
    let mut first_candidate = None;
    for i in 0..bytes.len() {
        let Some((_, _, _, _, frame_len)) = adts_header(&bytes[i..]) else {
            continue;
        };
        if first_candidate.is_none() {
            first_candidate = Some(i);
        }
        let next = i + frame_len;
        if next == bytes.len() || (next < bytes.len() && adts_header(&bytes[next..]).is_some()) {
            return Some(i);
        }
    }
    first_candidate
}

fn read_exact_or_eof(reader: &mut impl std::io::Read, mut dst: &mut [u8]) -> R<bool> {
    while !dst.is_empty() {
        match reader.read(dst) {
            Ok(0) => return Ok(false),
            Ok(n) => dst = &mut dst[n..],
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("Read AAC ADTS stream: {e}")),
        }
    }
    Ok(true)
}

fn parse_adts_reader<Rd: std::io::Read>(
    mut reader: Rd,
    job: Option<&conversion_resources::Job>,
) -> R<(u32, u16, [u8; 2], Vec<Vec<u8>>)> {
    let mut layout = None;
    let mut samples = Vec::new();
    let mut total_payload = 0u64;
    let mut hdr = [0u8; 9];
    loop {
        let first = loop {
            match reader.read(&mut hdr[..1]) {
                Ok(n) => break n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("Read AAC ADTS stream: {e}")),
            }
        };
        if first == 0 {
            break;
        }
        if !read_exact_or_eof(&mut reader, &mut hdr[1..7])? {
            return Err("Truncated AAC ADTS frame".into());
        }
        if hdr[0] != 0xff || hdr[1] & 0xf6 != 0xf0 {
            return Err("Invalid or non-contiguous AAC ADTS frame".into());
        }
        let has_crc = (hdr[1] & 1) == 0;
        let hdr_len = if has_crc { 9 } else { 7 };
        if has_crc && !read_exact_or_eof(&mut reader, &mut hdr[7..9])? {
            return Err("Truncated AAC ADTS frame".into());
        }
        let (rate, channels, asc, _, frame_len) = adts_header(&hdr[..hdr_len])
            .ok_or("Invalid or non-contiguous AAC ADTS frame")?;
        if let Some(previous) = layout {
            if previous != (rate, channels, asc) {
                return Err("AAC ADTS layout changes mid-stream".into());
            }
        }
        layout = Some((rate, channels, asc));
        let payload_len = frame_len - hdr_len;
        total_payload = total_payload.saturating_add(payload_len as u64);
        if let Some(job) = job {
            job.ensure(total_payload)?;
        }
        let mut payload = vec![0u8; payload_len];
        if !read_exact_or_eof(&mut reader, &mut payload)? {
            return Err("Truncated AAC ADTS frame".into());
        }
        samples.push(payload);
    }
    let (rate, channels, asc) = layout.ok_or("Empty AAC ADTS stream")?;
    Ok((rate, channels, asc, samples))
}

fn parse_adts_file(
    path: &Path,
    offset: u64,
    job: Option<&conversion_resources::Job>,
) -> R<(u32, u16, [u8; 2], Vec<Vec<u8>>)> {
    use std::io::{BufReader, Seek, SeekFrom};

    let mut file = File::open(path).map_err(|e| format!("Read AAC {}: {e}", path.display()))?;
    if offset > 0 {
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Seek AAC {}: {e}", path.display()))?;
    }
    parse_adts_reader(BufReader::with_capacity(64 * 1024, file), job)
}

fn parse_adts_stream(bytes: &[u8]) -> R<(u32, u16, [u8; 2], Vec<Vec<u8>>)> {
    parse_adts_reader(std::io::Cursor::new(bytes), None)
}

/// Decodes extracted audio into normalized interleaved `f32` samples (`[-1.0, 1.0]`)
/// alongside the native integer bit depth (16 or 24) and exact native `i32` samples
/// when lossless passthrough without mastering is requested.
struct DecodedPcm {
    sample_rate: u32,
    channels: u16,
    native_bits: u16,
    /// Exact integer PCM samples scaled to `native_bits` (16-bit or 24-bit signed).
    native_i32: Option<Vec<i32>>,
    /// High-precision normalized float samples for mastering / 24-bit export.
    float_samples: Vec<f32>,
}

fn decode_audio(audio: ExtractedAudio) -> R<DecodedPcm> {
    match audio {
        ExtractedAudio::Pcm {
            sample_rate,
            channels,
            bit_depth,
            samples,
        } => {
            let bits = if bit_depth >= 20 { 24u16 } else { 16u16 };
            let scale = if bits == 24 { 8_388_608.0f32 } else { 32_768.0f32 };
            let float_samples: Vec<f32> = samples.iter().map(|&s| (s as f32) / scale).collect();
            Ok(DecodedPcm {
                sample_rate: sample_rate.max(1),
                channels: channels.max(1),
                native_bits: bits,
                native_i32: Some(samples),
                float_samples,
            })
        }
        ExtractedAudio::Ac3(raw) => {
            let pcm = ac3::decode_pcm(&raw)?.into_wave();
            let ch = pcm.channels.max(1);
            let samples_per_ch = pcm.planes.first().map(|p| p.len()).unwrap_or(0);
            let mut native = Vec::with_capacity(samples_per_ch * ch);
            let mut floats = Vec::with_capacity(samples_per_ch * ch);
            for i in 0..samples_per_ch {
                for c in 0..ch {
                    let v = pcm.planes[c][i];
                    native.push(i32::from(v));
                    floats.push(f32::from(v) / 32_768.0);
                }
            }
            Ok(DecodedPcm {
                sample_rate: pcm.sample_rate.max(1),
                channels: ch as u16,
                native_bits: 16,
                native_i32: Some(native),
                float_samples: floats,
            })
        }
        ExtractedAudio::Mp2(raw) => {
            let pcm = mp2::decode_pcm(&raw)?;
            Ok(DecodedPcm {
                sample_rate: pcm.sample_rate.max(1),
                channels: pcm.channels.max(1) as u16,
                native_bits: 24,
                native_i32: None,
                float_samples: pcm.samples,
            })
        }
        ExtractedAudio::Aac {
            samples,
            sample_rate,
            channels,
            ..
        } => {
            let f32s = aac_lc::decode_audio_with_rate(&samples, channels as usize, sample_rate)?;
            Ok(DecodedPcm {
                sample_rate: sample_rate.max(1),
                channels: channels.max(1),
                native_bits: 24,
                native_i32: None,
                float_samples: f32s,
            })
        }
        ExtractedAudio::Float {
            sample_rate,
            channels,
            samples,
        } => Ok(DecodedPcm {
            sample_rate: sample_rate.max(1),
            channels: channels.max(1),
            native_bits: 24,
            native_i32: None,
            float_samples: samples,
        }),
    }
}

/// Applies optional 5-stage pure-Rust audio restoration (`audio_restoration::RestorationRack`)
/// and ITU-R BS.1770 / EBU R128 loudness normalization + look-ahead true-peak limiting
/// (`-1.0 dBTP`) via our owned `audio_mastering` engine, then quantizes cleanly to 16/24-bit PCM.
fn finalize_pcm(
    mut decoded: DecodedPcm,
    target_bits: u16,
    loudness_lufs: Option<f64>,
    restore: AudioRestorePreset,
) -> R<(u32, u16, u16, Vec<i32>, Option<String>)> {
    let bits = if target_bits >= 24 { 24u16 } else { 16u16 };
    let mut notes: Vec<String> = Vec::new();

    if restore != AudioRestorePreset::Off {
        let ch = usize::from(decoded.channels).max(1);
        let frames = decoded.float_samples.len() / ch;
        if frames >= 64 {
            let mut program = crate::audio_restoration::AudioProgram::new(decoded.sample_rate, ch)?;
            for c in 0..ch {
                let mut plane = Vec::with_capacity(frames);
                for f in 0..frames {
                    plane.push(f64::from(decoded.float_samples[f * ch + c]));
                }
                program.set_channel(c, plane)?;
            }
            let mut settings = crate::audio_restoration::RestorationSettings::default();
            settings.de_click.enabled = restore == AudioRestorePreset::VinylTape;
            settings.de_hum.enabled = true;
            settings.denoise.enabled = true;
            settings.de_esser.enabled = true;
            settings.leveler.enabled = false;
            let mut rack = crate::audio_restoration::RestorationRack::new(settings)?;
            let rep = rack.process(&mut program)?;
            for c in 0..ch {
                let plane = program.channel(c)?;
                for f in 0..frames.min(plane.len()) {
                    decoded.float_samples[f * ch + c] = plane[f] as f32;
                }
            }
            decoded.native_i32 = None;
            let mut rparts = Vec::new();
            if rep.clicks_repaired + rep.pops_repaired > 0 {
                rparts.push(format!("{} clicks/pops", rep.clicks_repaired + rep.pops_repaired));
            }
            if rep.hum_notches > 0 {
                rparts.push(format!("{} hum notches", rep.hum_notches));
            }
            rparts.push("Wiener denoise".into());
            notes.push(format!("Restored ({})", rparts.join(" · ")));
        }
    }

    if let Some(target_lufs) = loudness_lufs {
        let track = Soundtrack::new(
            decoded.sample_rate,
            usize::from(decoded.channels),
            decoded.float_samples,
        );
        let mreq = MasteringRequest {
            target_loudness: target_lufs,
            peak_ceiling: -1.0,
            limit: true,
            ..MasteringRequest::default()
        };
        let (mastered, report) = crate::audio_mastering::master(&track, &mreq)?;
        let samples = quantize_f32_to_pcm(&mastered.samples, bits);
        let mnote = match report.after.integrated {
            Some(lufs) => format!(
                "EBU R128 {:.1} LUFS · TP {:.1} dBTP",
                lufs, report.after.max_true_peak
            ),
            None => format!("EBU R128 mastered ({:+.1} dB)", report.gain),
        };
        notes.push(mnote);
        return Ok((
            mastered.sample_rate,
            mastered.channels as u16,
            bits,
            samples,
            (!notes.is_empty()).then(|| notes.join(" · ")),
        ));
    }

    // No loudness or restoration processing: keep bit-exact integer samples whenever bit depths match!
    if let Some(native) = decoded.native_i32 {
        let samples = if decoded.native_bits == bits {
            native
        } else if decoded.native_bits == 16 && bits == 24 {
            native.into_iter().map(|s| s << 8).collect()
        } else {
            // 24-bit -> 16-bit with deterministic TPDF dither
            quantize_f32_to_pcm(&decoded.float_samples, 16)
        };
        return Ok((
            decoded.sample_rate,
            decoded.channels,
            bits,
            samples,
            (!notes.is_empty()).then(|| notes.join(" · ")),
        ));
    }

    let samples = quantize_f32_to_pcm(&decoded.float_samples, bits);
    Ok((
        decoded.sample_rate,
        decoded.channels,
        bits,
        samples,
        (!notes.is_empty()).then(|| notes.join(" · ")),
    ))
}

fn quantize_f32_to_pcm(samples: &[f32], bits: u16) -> Vec<i32> {
    let mut out = Vec::with_capacity(samples.len());
    // Deterministic Lehmer PRNG for subtle 1-LSB TPDF dither on 16-bit down-quantization.
    let mut rng = 0x5EED_CAFE_u64;
    if bits == 24 {
        const MIN24: f64 = -8_388_608.0;
        const MAX24: f64 = 8_388_607.0;
        for &s in samples {
            let v = (f64::from(s) * 8_388_608.0).round().clamp(MIN24, MAX24) as i32;
            out.push(v);
        }
    } else {
        for &s in samples {
            out.push(pcm::dither(s, &mut rng));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 16-bit & 24-bit Hi-Res RIFF WAVE Reader & Writer
// ---------------------------------------------------------------------------

fn build_wav_info_chunk(tags: &AudioTags) -> Vec<u8> {
    let mut pairs: Vec<(&[u8; 4], String)> = Vec::new();
    if !tags.title.trim().is_empty() {
        pairs.push((b"INAM", tags.title.trim().to_owned()));
    }
    if !tags.artist.trim().is_empty() {
        pairs.push((b"IART", tags.artist.trim().to_owned()));
    }
    if !tags.album.trim().is_empty() {
        pairs.push((b"IPRD", tags.album.trim().to_owned()));
    }
    if !tags.year.trim().is_empty() {
        pairs.push((b"ICRD", tags.year.trim().to_owned()));
    }
    if let Some(t) = tags.track {
        let txt = match tags.track_total {
            Some(tot) if tot > 0 => format!("{t}/{tot}"),
            _ => t.to_string(),
        };
        pairs.push((b"ITRK", txt));
    }
    if pairs.is_empty() {
        return Vec::new();
    }
    let mut body = Vec::new();
    body.extend_from_slice(b"INFO");
    for (id, val) in pairs {
        let mut z = val.into_bytes();
        z.push(0);
        body.extend_from_slice(id);
        body.extend_from_slice(&(z.len() as u32).to_le_bytes());
        body.extend_from_slice(&z);
        if (z.len() & 1) == 1 {
            body.push(0);
        }
    }
    let mut chunk = Vec::with_capacity(8 + body.len());
    chunk.extend_from_slice(b"LIST");
    chunk.extend_from_slice(&(body.len() as u32).to_le_bytes());
    chunk.extend_from_slice(&body);
    chunk
}

pub fn write_wav(
    path: &Path,
    sample_rate: u32,
    channels: u16,
    bit_depth: u16,
    pcm: &[i32],
) -> R<()> {
    write_wav_with_tags(path, sample_rate, channels, bit_depth, pcm, None)
}

pub fn write_wav_with_tags(
    path: &Path,
    sample_rate: u32,
    channels: u16,
    bit_depth: u16,
    pcm: &[i32],
    tags: Option<&AudioTags>,
) -> R<()> {
    write_wav_input(
        path,
        sample_rate,
        channels,
        bit_depth,
        pcm::Input::Slice(pcm),
        tags,
        |_| Ok(()),
    )
}

fn write_wav_input(
    path: &Path,
    sample_rate: u32,
    channels: u16,
    bit_depth: u16,
    mut pcm: pcm::Input<'_>,
    tags: Option<&AudioTags>,
    progress: impl FnMut(f32) -> R<()>,
) -> R<()> {
    let bps = if bit_depth >= 24 { 24u16 } else { 16u16 };
    let bytes_per_sample = usize::from(bps / 8);
    let data_bytes = u32::try_from(pcm.len() * bytes_per_sample)
        .map_err(|_| "WAV payload exceeds 4 GB RIFF limit; use .flac for long Hi-Res exports")?;
    let data_pad = (data_bytes & 1) as u32;
    let info_chunk = tags.map(build_wav_info_chunk).unwrap_or_default();
    let byte_rate = sample_rate
        .saturating_mul(u32::from(channels))
        .saturating_mul(bytes_per_sample as u32);
    let block_align = channels.saturating_mul(bytes_per_sample as u16);
    let riff_size = 36u32
        .saturating_add(data_bytes)
        .saturating_add(data_pad)
        .saturating_add(info_chunk.len() as u32);
    let mut f = File::create(path).map_err(|e| format!("Create WAV {}: {e}", path.display()))?;
    f.write_all(b"RIFF").map_err(|e| e.to_string())?;
    f.write_all(&riff_size.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(b"WAVEfmt ").map_err(|e| e.to_string())?;
    f.write_all(&16u32.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&1u16.to_le_bytes())
        .map_err(|e| e.to_string())?; // PCM
    f.write_all(&channels.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&sample_rate.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&byte_rate.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&block_align.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&bps.to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(b"data").map_err(|e| e.to_string())?;
    f.write_all(&data_bytes.to_le_bytes())
        .map_err(|e| e.to_string())?;
    pcm.blocks(
        bps,
        4096 * usize::from(channels).max(1),
        |_, samples| pcm::packed(samples, bps),
        |_, bytes| conversion_resources::write(&mut f, bytes),
        progress,
    )?;
    if data_pad == 1 {
        f.write_all(&[0u8]).map_err(|e| e.to_string())?;
    }
    if !info_chunk.is_empty() {
        f.write_all(&info_chunk).map_err(|e| e.to_string())?;
    }
    f.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// Header metadata read from a RIFF WAVE file, including full
/// `WAVEFORMATEXTENSIBLE` fields (`wValidBitsPerSample`, `dwChannelMask`,
/// and validated `SubFormat` GUID).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WavProbeInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub container_bits: u16,
    pub valid_bits: u16,
    pub channel_mask: u32,
    pub is_float: bool,
    pub frames: u64,
}

/// Inspects a RIFF WAVE header (`WAVEFORMATEX` and full `WAVEFORMATEXTENSIBLE`)
/// without decoding sample frames.
pub fn probe_wav_info(path: &Path) -> R<WavProbeInfo> {
    let wave = pcm::Wave::open(path)?;
    Ok(WavProbeInfo {
        sample_rate: wave.rate,
        channels: wave.channels,
        container_bits: wave.container_bits,
        valid_bits: wave.valid_bits,
        channel_mask: wave.channel_mask,
        is_float: wave.is_float,
        frames: (wave.samples / usize::from(wave.channels)) as u64,
    })
}

/// Pure-Rust RIFF WAVE reader supporting 8-bit unsigned PCM (`WAVEFORMATEX`),
/// 16-bit PCM, 24-bit and 32-bit integer PCM, and 32-bit IEEE 754 float across
/// both `WAVEFORMATEX` and full `WAVEFORMATEXTENSIBLE` headers.
pub fn read_wav(path: &Path) -> R<(u32, u16, u16, Vec<i32>)> {
    let mut wave = pcm::Wave::open(path)?;
    // Widen 8-bit unsigned PCM losslessly to signed 16-bit PCM (v << 8),
    // matching the 16/24-bit signed PCM internal pipeline (RFC 9639 frame
    // header sample-size codes 0x04 and 0x06).
    let out_bits = if wave.bits < 16 {
        16
    } else if wave.valid_bits <= 16 && wave.bits == 24 {
        16
    } else {
        wave.bits
    };
    Ok((
        wave.rate,
        wave.channels,
        out_bits,
        wave.read(wave.samples, out_bits)?,
    ))
}

// ---------------------------------------------------------------------------
// Pure-Rust RFC 9639 Compressed FLAC Encoder & Decoder
// (Fixed-LPC order 0..=4 + Mid-Side Stereo + Rice/Rice2 + RFC 1321 MD5)
// ---------------------------------------------------------------------------

struct BitWriter {
    bytes: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u64, count: u32) {
        if count == 0 {
            return;
        }
        let mask = if count >= 64 {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        let masked = val & mask;
        if self.bits + count <= 64 {
            self.acc = (self.acc << count) | masked;
            self.bits += count;
        } else {
            // Flush whole bytes first so shift never overflows 64 bits.
            while self.bits >= 8 {
                self.bits -= 8;
                self.bytes.push((self.acc >> self.bits) as u8);
            }
            self.acc = ((self.acc & ((1u64 << self.bits) - 1)) << count) | masked;
            self.bits += count;
        }
        while self.bits >= 8 {
            self.bits -= 8;
            self.bytes.push((self.acc >> self.bits) as u8);
        }
        if self.bits == 0 {
            self.acc = 0;
        } else {
            self.acc &= (1u64 << self.bits) - 1;
        }
    }

    #[inline]
    fn write_signed(&mut self, val: i64, count: u32) {
        self.write_bits(val as u64, count);
    }

    #[inline]
    fn write_unary_zeros_then_one(&mut self, mut zeros: u64) {
        while zeros >= 32 {
            self.write_bits(0, 32);
            zeros -= 32;
        }
        if zeros > 0 {
            self.write_bits(0, zeros as u32);
        }
        self.write_bits(1, 1);
    }

    fn align_to_byte(&mut self) {
        if self.bits > 0 {
            let pad = 8 - self.bits;
            self.write_bits(0, pad);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align_to_byte();
        self.bytes
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8, // 0..8 bits already consumed in current byte
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    fn read_bits(&mut self, mut count: u32) -> R<u64> {
        if count > 64 {
            return Err("FLAC bitstream read > 64 bits".into());
        }
        let mut out = 0u64;
        while count > 0 {
            if self.byte_pos >= self.data.len() {
                return Err("Unexpected EOF inside FLAC bitstream".into());
            }
            let avail = u32::from(8 - self.bit_pos);
            let take = count.min(avail);
            let shift = avail - take;
            let mask = ((1u16 << take) - 1) as u8;
            let chunk = (self.data[self.byte_pos] >> shift) & mask;
            out = (out << take) | u64::from(chunk);
            self.bit_pos += take as u8;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
            count -= take;
        }
        Ok(out)
    }

    fn read_signed(&mut self, count: u32) -> R<i64> {
        if count == 0 {
            return Ok(0);
        }
        let raw = self.read_bits(count)?;
        if count >= 64 {
            return Ok(raw as i64);
        }
        let sign_bit = 1u64 << (count - 1);
        if (raw & sign_bit) != 0 {
            Ok((raw | (!0u64 << count)) as i64)
        } else {
            Ok(raw as i64)
        }
    }

    fn read_unary_zeros(&mut self) -> R<u64> {
        let mut q = 0u64;
        loop {
            if self.byte_pos >= self.data.len() {
                return Err("Unexpected EOF inside FLAC Rice unary code".into());
            }
            let b = self.read_bits(1)?;
            if b == 1 {
                return Ok(q);
            }
            q += 1;
            if q > 1_000_000 {
                return Err("Corrupt FLAC unary code".into());
            }
        }
    }

    fn align_to_byte(&mut self) {
        if self.bit_pos != 0 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
    }
}

/// RFC 9639 FLAC CRC-8 (poly 0x07) for frame headers.
fn flac_crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &b in data {
        crc ^= b;
        for _ in 0..8 {
            crc = if (crc & 0x80) != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// RFC 9639 FLAC CRC-16 (poly 0x8005) for frame footers.
fn flac_crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &b in data {
        crc ^= u16::from(b) << 8;
        for _ in 0..8 {
            crc = if (crc & 0x8000) != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// Pure-Rust RFC 1321 MD5 digest for FLAC STREAMINFO unencoded-PCM verification.
fn pcm_digest(pcm: &[i32], bits: u16) -> [u8; 16] {
    let mut digest = Md5::new();
    for block in pcm.chunks(4096) {
        digest.update(&pcm::packed(block, bits));
    }
    digest.finalize()
}

fn push_utf8_coded_u64(out: &mut Vec<u8>, v: u64) {
    if v < 0x80 {
        out.push(v as u8);
    } else if v < 0x800 {
        out.push(0xC0 | ((v >> 6) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
    } else if v < 0x10000 {
        out.push(0xE0 | ((v >> 12) as u8));
        out.push(0x80 | (((v >> 6) & 0x3F) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
    } else if v < 0x20_0000 {
        out.push(0xF0 | ((v >> 18) as u8));
        out.push(0x80 | (((v >> 12) & 0x3F) as u8));
        out.push(0x80 | (((v >> 6) & 0x3F) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
    } else {
        out.push(0xF8 | ((v >> 24) as u8));
        out.push(0x80 | (((v >> 18) & 0x3F) as u8));
        out.push(0x80 | (((v >> 12) & 0x3F) as u8));
        out.push(0x80 | (((v >> 6) & 0x3F) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
    }
}

fn read_utf8_coded_u64(bytes: &[u8], pos: &mut usize) -> R<u64> {
    if *pos >= bytes.len() {
        return Err("EOF reading FLAC UTF-8 frame number".into());
    }
    let b0 = bytes[*pos];
    *pos += 1;
    if (b0 & 0x80) == 0 {
        return Ok(u64::from(b0));
    }
    let extra = if (b0 & 0xE0) == 0xC0 {
        1
    } else if (b0 & 0xF0) == 0xE0 {
        2
    } else if (b0 & 0xF8) == 0xF0 {
        3
    } else if (b0 & 0xFC) == 0xF8 {
        4
    } else if (b0 & 0xFE) == 0xFC {
        5
    } else if b0 == 0xFE {
        6
    } else {
        return Err("Invalid FLAC UTF-8 leading byte".into());
    };
    let mask = if extra == 6 { 0 } else { (1u8 << (6 - extra)) - 1 };
    let mut v = u64::from(b0 & mask);
    for _ in 0..extra {
        if *pos >= bytes.len() {
            return Err("EOF in FLAC UTF-8 continuation".into());
        }
        let c = bytes[*pos];
        *pos += 1;
        v = (v << 6) | u64::from(c & 0x3F);
    }
    Ok(v)
}

#[inline]
fn zigzag_encode(r: i64) -> u64 {
    if r >= 0 {
        (r as u64) << 1
    } else {
        ((-r) as u64).wrapping_shl(1).wrapping_sub(1)
    }
}

#[inline]
fn zigzag_decode(u: u64) -> i64 {
    if (u & 1) == 0 {
        (u >> 1) as i64
    } else {
        -(((u + 1) >> 1) as i64)
    }
}

fn fixed_residuals(samples: &[i32], order: usize) -> Vec<i64> {
    let n = samples.len();
    let mut res = Vec::with_capacity(n.saturating_sub(order));
    for i in order..n {
        let x0 = i64::from(samples[i]);
        let pred = match order {
            0 => 0,
            1 => i64::from(samples[i - 1]),
            2 => 2 * i64::from(samples[i - 1]) - i64::from(samples[i - 2]),
            3 => {
                3 * i64::from(samples[i - 1]) - 3 * i64::from(samples[i - 2])
                    + i64::from(samples[i - 3])
            }
            4 => {
                4 * i64::from(samples[i - 1]) - 6 * i64::from(samples[i - 2])
                    + 4 * i64::from(samples[i - 3])
                    - i64::from(samples[i - 4])
            }
            _ => unreachable!(),
        };
        res.push(x0 - pred);
    }
    res
}

struct RicePlan {
    order: usize,
    partition_order: u32,
    use_rice2: bool,
    params: Vec<u32>,
    residuals: Vec<i64>,
    total_bits: u64,
}

fn best_fixed_plan(samples: &[i32], sub_bps: u32) -> Option<RicePlan> {
    let n = samples.len();
    let mut best: Option<RicePlan> = None;

    for order in 0..=4usize {
        if order >= n {
            break;
        }
        let residuals = fixed_residuals(samples, order);
        let max_p = (0u32..=4)
            .rev()
            .find(|&p| (n % (1usize << p)) == 0 && (n >> p) > order)
            .unwrap_or(0);

        for p in 0..=max_p {
            let parts = 1usize << p;
            let part_base = n >> p;
            let mut params_r1 = Vec::with_capacity(parts);
            let mut params_r2 = Vec::with_capacity(parts);
            let mut bits_r1 = 8u64 + (order as u64) * u64::from(sub_bps) + 2 + 4;
            let mut bits_r2 = bits_r1;
            let mut r1_ok = true;
            let mut r2_ok = true;
            let mut offset = 0usize;

            for pi in 0..parts {
                let count = if pi == 0 { part_base - order } else { part_base };
                let slice = &residuals[offset..offset + count];
                offset += count;
                let mut sum_u = 0u128;
                let mut max_u = 0u64;
                for &r in slice {
                    let u = zigzag_encode(r);
                    sum_u += u128::from(u);
                    if u > max_u {
                        max_u = u;
                    }
                }
                let mean = if count > 0 {
                    (sum_u / (count as u128)) as u64
                } else {
                    0
                };
                let est = if mean == 0 {
                    0u32
                } else {
                    (63 - mean.leading_zeros()).min(30)
                };

                // Pick best 4-bit RICE param (0..=14)
                let mut best_k1 = 0u32;
                let mut best_c1 = u64::MAX;
                let lo1 = est.saturating_sub(1).min(14);
                let hi1 = (est + 1).min(14);
                for k in lo1..=hi1 {
                    if (max_u >> k) > 4096 {
                        continue;
                    }
                    let mut cost = 4u64;
                    for &r in slice {
                        let u = zigzag_encode(r);
                        cost += (u >> k) + 1 + u64::from(k);
                    }
                    if cost < best_c1 {
                        best_c1 = cost;
                        best_k1 = k;
                    }
                }
                if best_c1 == u64::MAX {
                    r1_ok = false;
                } else {
                    bits_r1 += best_c1;
                    params_r1.push(best_k1);
                }

                // Pick best 5-bit RICE2 param (0..=30)
                let mut best_k2 = 0u32;
                let mut best_c2 = u64::MAX;
                let lo2 = est.saturating_sub(1).min(30);
                let hi2 = (est + 1).min(30);
                for k in lo2..=hi2 {
                    if (max_u >> k) > 4096 {
                        continue;
                    }
                    let mut cost = 5u64;
                    for &r in slice {
                        let u = zigzag_encode(r);
                        cost += (u >> k) + 1 + u64::from(k);
                    }
                    if cost < best_c2 {
                        best_c2 = cost;
                        best_k2 = k;
                    }
                }
                if best_c2 == u64::MAX {
                    r2_ok = false;
                } else {
                    bits_r2 += best_c2;
                    params_r2.push(best_k2);
                }
            }

            if r1_ok && best.as_ref().is_none_or(|b| bits_r1 < b.total_bits) {
                best = Some(RicePlan {
                    order,
                    partition_order: p,
                    use_rice2: false,
                    params: params_r1,
                    residuals: residuals.clone(),
                    total_bits: bits_r1,
                });
            }
            if r2_ok && best.as_ref().is_none_or(|b| bits_r2 < b.total_bits) {
                best = Some(RicePlan {
                    order,
                    partition_order: p,
                    use_rice2: true,
                    params: params_r2,
                    residuals: residuals.clone(),
                    total_bits: bits_r2,
                });
            }
        }
    }
    best
}

fn encode_subframe_bits(bw: &mut BitWriter, samples: &[i32], sub_bps: u32) {
    let n = samples.len();
    if n > 0 && samples.iter().all(|&s| s == samples[0]) {
        // CONSTANT subframe: 0 (pad) | 000000 (constant) | 0 (no wasted bits)
        bw.write_bits(0x00, 8);
        bw.write_signed(i64::from(samples[0]), sub_bps);
        return;
    }
    let verbatim_bits = 8u64 + (n as u64) * u64::from(sub_bps);
    if let Some(plan) = best_fixed_plan(samples, sub_bps) {
        if plan.total_bits < verbatim_bits {
            // FIXED subframe header: 0 (pad) | (001000 | order) | 0 (no wasted bits)
            let hdr = ((0x08u64 | (plan.order as u64)) << 1) & 0x7E;
            bw.write_bits(hdr, 8);
            for &w in &samples[..plan.order] {
                bw.write_signed(i64::from(w), sub_bps);
            }
            // Residual coding method: 0 = RICE (4-bit), 1 = RICE2 (5-bit)
            bw.write_bits(if plan.use_rice2 { 1 } else { 0 }, 2);
            bw.write_bits(u64::from(plan.partition_order), 4);
            let parts = 1usize << plan.partition_order;
            let part_base = n >> plan.partition_order;
            let param_bits = if plan.use_rice2 { 5 } else { 4 };
            let mut offset = 0usize;
            for pi in 0..parts {
                let count = if pi == 0 {
                    part_base - plan.order
                } else {
                    part_base
                };
                let k = plan.params[pi];
                bw.write_bits(u64::from(k), param_bits);
                for &r in &plan.residuals[offset..offset + count] {
                    let u = zigzag_encode(r);
                    bw.write_unary_zeros_then_one(u >> k);
                    if k > 0 {
                        bw.write_bits(u, k);
                    }
                }
                offset += count;
            }
            return;
        }
    }
    // VERBATIM fallback: 0 (pad) | 000001 (verbatim) | 0 (no wasted bits)
    bw.write_bits(0x02, 8);
    for &s in samples {
        bw.write_signed(i64::from(s), sub_bps);
    }
}

fn build_flac_frame(
    frame_num: u64,
    sample_rate: u32,
    sr_code: u8,
    bps: u16,
    channel_assign: u8,
    channel_data: &[Vec<i32>],
    channel_bps: &[u32],
) -> Vec<u8> {
    let n = channel_data[0].len();
    let mut header = Vec::with_capacity(20);
    header.push(0xFF);
    header.push(0xF8); // fixed blocksize sync
    let bs_code: u8 = if n == 4096 { 0x0C } else { 0x07 };
    header.push((bs_code << 4) | sr_code);
    let ss_code: u8 = if bps == 24 { 0x06 } else { 0x04 };
    header.push(((channel_assign & 0x0F) << 4) | (ss_code << 1));
    push_utf8_coded_u64(&mut header, frame_num);
    if bs_code == 0x07 {
        header.extend_from_slice(&((n - 1) as u16).to_be_bytes());
    }
    if sr_code == 0x0D {
        header.extend_from_slice(&(sample_rate as u16).to_be_bytes());
    }
    let crc8 = flac_crc8(&header);
    header.push(crc8);

    let mut bw = BitWriter::new(n * channel_data.len() * 2);
    for (data, &sub_bps) in channel_data.iter().zip(channel_bps.iter()) {
        encode_subframe_bits(&mut bw, data, sub_bps);
    }
    let payload = bw.finish();
    let mut frame = Vec::with_capacity(header.len() + payload.len() + 2);
    frame.extend_from_slice(&header);
    frame.extend_from_slice(&payload);
    let crc16 = flac_crc16(&frame);
    frame.extend_from_slice(&crc16.to_be_bytes());
    frame
}

fn build_vorbis_comment_payload(tags: &AudioTags) -> Vec<u8> {
    let mut fields: Vec<String> = Vec::new();
    if !tags.title.trim().is_empty() {
        fields.push(format!("TITLE={}", tags.title.trim()));
    }
    if !tags.artist.trim().is_empty() {
        fields.push(format!("ARTIST={}", tags.artist.trim()));
    }
    if !tags.album.trim().is_empty() {
        fields.push(format!("ALBUM={}", tags.album.trim()));
    }
    if !tags.year.trim().is_empty() {
        fields.push(format!("DATE={}", tags.year.trim()));
    }
    if let Some(t) = tags.track {
        fields.push(format!("TRACKNUMBER={t}"));
    }
    if let Some(tot) = tags.track_total {
        fields.push(format!("TRACKTOTAL={tot}"));
    }
    if fields.is_empty() {
        return Vec::new();
    }
    let mut payload = Vec::new();
    // Vorbis comments require a vendor length. Leave the vendor empty.
    payload.extend_from_slice(&0u32.to_le_bytes());
    payload.extend_from_slice(&(fields.len() as u32).to_le_bytes());
    for f in fields {
        let fb = f.as_bytes();
        payload.extend_from_slice(&(fb.len() as u32).to_le_bytes());
        payload.extend_from_slice(fb);
    }
    payload
}

/// Encodes interleaved 16-bit or 24-bit signed PCM into a standards-compliant
/// RFC 9639 compressed lossless `.flac` byte stream using Fixed-LPC (0..=4),
/// Mid-Side stereo decorrelation, adaptive Rice/Rice2 coding, STREAMINFO MD5,
/// CRC-8, and CRC-16.
pub fn encode_flac_bytes(
    sample_rate: u32,
    channels: u16,
    bit_depth: u16,
    pcm: &[i32],
) -> R<Vec<u8>> {
    encode_flac_bytes_with_tags(sample_rate, channels, bit_depth, pcm, None)
}

/// Encodes interleaved 16-bit or 24-bit signed PCM into compressed lossless `.flac`
/// with optional RFC 9639 `VORBIS_COMMENT` metadata tags (block type 4).
pub fn encode_flac_bytes_with_tags(
    sample_rate: u32,
    channels: u16,
    bit_depth: u16,
    pcm: &[i32],
    tags: Option<&AudioTags>,
) -> R<Vec<u8>> {
    let mut out = std::io::Cursor::new(Vec::new());
    write_flac_input(
        &mut out,
        sample_rate,
        channels,
        bit_depth,
        pcm::Input::Slice(pcm),
        tags,
        |_| Ok(()),
    )?;
    Ok(out.into_inner())
}

fn write_flac_input(
    writer: &mut (impl Write + std::io::Seek),
    sample_rate: u32,
    channels: u16,
    bit_depth: u16,
    mut pcm: pcm::Input<'_>,
    tags: Option<&AudioTags>,
    progress: impl FnMut(f32) -> R<()>,
) -> R<usize> {
    let ch = (channels as usize).clamp(1, 8);
    let bps = if bit_depth >= 24 { 24u16 } else { 16u16 };
    let total_samples = (pcm.len() / ch) as u64;
    let block_size = 4096usize;
    let sr_code: u8 = match sample_rate {
        88_200 => 0x01,
        176_400 => 0x02,
        192_000 => 0x03,
        8_000 => 0x04,
        16_000 => 0x05,
        22_050 => 0x06,
        24_000 => 0x07,
        32_000 => 0x08,
        44_100 => 0x09,
        48_000 => 0x0A,
        96_000 => 0x0B,
        r if r <= 65_535 => 0x0D,
        _ => 0x0A,
    };

    let mut digest = Md5::new();
    let mut min_frame_size = u32::MAX;
    let mut max_frame_size = 0u32;
    let vc_payload = tags.map(build_vorbis_comment_payload).unwrap_or_default();
    let has_vc = !vc_payload.is_empty() && vc_payload.len() < 0xFF_FFFF;
    let mut out = Vec::with_capacity(42 + vc_payload.len() + 4);
    out.extend_from_slice(b"fLaC");
    // Block 0 = STREAMINFO (last-block flag 0x80 only when no VORBIS_COMMENT follows)
    out.extend_from_slice(&[if has_vc { 0x00 } else { 0x80 }, 0x00, 0x00, 34]);
    let mut si = [0u8; 34];
    let eff_min_bs = (total_samples as usize).clamp(16, block_size) as u16;
    si[0..2].copy_from_slice(&eff_min_bs.to_be_bytes());
    si[2..4].copy_from_slice(&(block_size as u16).to_be_bytes());
    let sr20 = sample_rate & 0xF_FFFF;
    let bps_m1 = (bps - 1) as u8; // 15 (0b01111) or 23 (0b10111)
    si[10] = (sr20 >> 12) as u8;
    si[11] = (sr20 >> 4) as u8;
    si[12] = (((sr20 & 0x0F) as u8) << 4) | (((ch as u8 - 1) & 7) << 1) | ((bps_m1 >> 4) & 1);
    si[13] = ((bps_m1 & 0x0F) << 4) | (((total_samples >> 32) & 0x0F) as u8);
    si[14..18].copy_from_slice(&(total_samples as u32).to_be_bytes());
    out.extend_from_slice(&si);
    if has_vc {
        let len_b = (vc_payload.len() as u32).to_be_bytes();
        out.extend_from_slice(&[0x84, len_b[1], len_b[2], len_b[3]]); // LAST | VORBIS_COMMENT (4)
        out.extend_from_slice(&vc_payload);
    }
    conversion_resources::write(writer, &out)?;
    let mut written = out.len();
    pcm.blocks(
        bps,
        block_size * ch,
        |index, samples| {
            let frame_num = index as u64;
            let n = samples.len() / ch;
            let mut chans: Vec<Vec<i32>> = (0..ch).map(|_| Vec::with_capacity(n)).collect();
            for k in 0..n {
                for c in 0..ch {
                    chans[c].push(samples[k * ch + c]);
                }
            }
            let indep_bps = vec![u32::from(bps); ch];
            let mut best_frame = build_flac_frame(
                frame_num,
                sample_rate,
                sr_code,
                bps,
                (ch - 1) as u8,
                &chans,
                &indep_bps,
            );

            // For stereo, also try Mid-Side decorrelation (assignment 0x0A) and keep strictly smaller.
            if ch == 2 {
                let mut mid = Vec::with_capacity(n);
                let mut side = Vec::with_capacity(n);
                for k in 0..n {
                    let l = chans[0][k];
                    let r = chans[1][k];
                    mid.push((l + r) >> 1);
                    side.push(l - r);
                }
                let ms_frame = build_flac_frame(
                    frame_num,
                    sample_rate,
                    sr_code,
                    bps,
                    0x0A,
                    &[mid, side],
                    &[u32::from(bps), u32::from(bps) + 1],
                );
                if ms_frame.len() < best_frame.len() {
                    best_frame = ms_frame;
                }
            }

            best_frame
        },
        |samples, frame| {
            digest.update(&pcm::packed(samples, bps));
            min_frame_size = min_frame_size.min(frame.len() as u32);
            max_frame_size = max_frame_size.max(frame.len() as u32);
            written += frame.len();
            conversion_resources::write(writer, frame)
        },
        progress,
    )?;
    // Backpatch STREAMINFO once the ordered frames and checksum are complete.
    if max_frame_size > 0 {
        si[4..7].copy_from_slice(&min_frame_size.to_be_bytes()[1..4]);
        si[7..10].copy_from_slice(&max_frame_size.to_be_bytes()[1..4]);
    }
    si[18..34].copy_from_slice(&digest.finalize());
    writer
        .seek(std::io::SeekFrom::Start(8))
        .map_err(|e| e.to_string())?;
    writer.write_all(&si).map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())?;
    Ok(written)
}

pub fn write_flac_with_tags(
    path: &Path,
    sample_rate: u32,
    channels: u16,
    bit_depth: u16,
    pcm: &[i32],
    tags: Option<&AudioTags>,
) -> R<usize> {
    let mut out = File::create(path).map_err(|e| format!("Create FLAC {}: {e}", path.display()))?;
    write_flac_input(
        &mut out,
        sample_rate,
        channels,
        bit_depth,
        pcm::Input::Slice(pcm),
        tags,
        |_| Ok(()),
    )
}

/// Pure-Rust RFC 9639 FLAC decoder supporting CONSTANT, VERBATIM, FIXED (0..=4),
/// and generic LPC (1..=32) subframes with RICE/RICE2 residuals and stereo decorrelation.
pub fn decode_flac(bytes: &[u8]) -> R<(u32, u16, u16, Vec<i32>)> {
    decode_flac_inner(bytes, None)
}

fn decode_flac_inner(bytes: &[u8], job: Option<&conversion_resources::Job>) -> R<(u32, u16, u16, Vec<i32>)> {
    if bytes.len() < 42 || &bytes[0..4] != b"fLaC" {
        return Err("Invalid FLAC stream marker".into());
    }
    let mut pos = 4usize;
    let mut stream_sr = 0u32;
    let mut stream_ch = 0u16;
    let mut stream_bps = 16u16;
    let mut total_samples = 0u64;
    let mut expected_md5 = [0u8; 16];

    loop {
        if pos + 4 > bytes.len() {
            return Err("Truncated FLAC metadata header".into());
        }
        let header = bytes[pos];
        let is_last = (header & 0x80) != 0;
        let block_type = header & 0x7F;
        let len = ((usize::from(bytes[pos + 1]) << 16)
            | (usize::from(bytes[pos + 2]) << 8)
            | usize::from(bytes[pos + 3])) as usize;
        pos += 4;
        if pos + len > bytes.len() {
            return Err("Truncated FLAC metadata payload".into());
        }
        if block_type == 0 && len >= 34 {
            let si = &bytes[pos..pos + 34];
            stream_sr = (u32::from(si[10]) << 12)
                | (u32::from(si[11]) << 4)
                | u32::from(si[12] >> 4);
            stream_ch = u16::from(((si[12] >> 1) & 7) + 1);
            stream_bps = u16::from((((si[12] & 1) << 4) | (si[13] >> 4)) + 1);
            total_samples = (u64::from(si[13] & 0x0F) << 32)
                | u64::from(u32::from_be_bytes([si[14], si[15], si[16], si[17]]));
            expected_md5.copy_from_slice(&si[18..34]);
        }
        pos += len;
        if is_last {
            break;
        }
    }
    if stream_ch == 0 || stream_sr == 0 {
        return Err("FLAC missing valid STREAMINFO".into());
    }

    // An unknown or malformed STREAMINFO count is not an allocation order.
    let mut out = Vec::new();
    let declared = total_samples.saturating_mul(u64::from(stream_ch));
    while pos + 6 < bytes.len() {
        let frame_start = pos;
        if bytes[pos] != 0xFF || (bytes[pos + 1] & 0xFC) != 0xF8 {
            return Err(format!("FLAC sync lost at offset {pos}"));
        }
        let bs_code = bytes[pos + 2] >> 4;
        let sr_code = bytes[pos + 2] & 0x0F;
        let ch_assign = bytes[pos + 3] >> 4;
        let ss_code = (bytes[pos + 3] >> 1) & 0x07;
        pos += 4;
        let _frame_or_sample_num = read_utf8_coded_u64(bytes, &mut pos)?;
        let block_size = match bs_code {
            1 => 192,
            2..=5 => 576usize << (bs_code - 2),
            6 => {
                let v = usize::from(*bytes.get(pos).ok_or("EOF blocksize 8")?) + 1;
                pos += 1;
                v
            }
            7 => {
                if pos + 2 > bytes.len() {
                    return Err("EOF blocksize 16".into());
                }
                let v = usize::from(u16::from_be_bytes([bytes[pos], bytes[pos + 1]])) + 1;
                pos += 2;
                v
            }
            8..=15 => 256usize << (bs_code - 8),
            _ => return Err("Invalid FLAC blocksize code".into()),
        };
        let _frame_sr = match sr_code {
            0 => stream_sr,
            1 => 88_200,
            2 => 176_400,
            3 => 192_000,
            4 => 8_000,
            5 => 16_000,
            6 => 22_050,
            7 => 24_000,
            8 => 32_000,
            9 => 44_100,
            10 => 48_000,
            11 => 96_000,
            12 => {
                let v = u32::from(*bytes.get(pos).ok_or("EOF sr8")?) * 1000;
                pos += 1;
                v
            }
            13 => {
                if pos + 2 > bytes.len() {
                    return Err("EOF sr16".into());
                }
                let v = u32::from(u16::from_be_bytes([bytes[pos], bytes[pos + 1]]));
                pos += 2;
                v
            }
            14 => {
                if pos + 2 > bytes.len() {
                    return Err("EOF sr16x10".into());
                }
                let v = u32::from(u16::from_be_bytes([bytes[pos], bytes[pos + 1]])) * 10;
                pos += 2;
                v
            }
            _ => return Err("Invalid FLAC sample rate code".into()),
        };
        let frame_bps: u32 = match ss_code {
            0 => u32::from(stream_bps),
            1 => 8,
            2 => 12,
            4 => 16,
            5 => 20,
            6 => 24,
            _ => return Err("Invalid FLAC bit depth code".into()),
        };
        if pos >= bytes.len() {
            return Err("EOF reading FLAC header CRC-8".into());
        }
        let header_crc = bytes[pos];
        if flac_crc8(&bytes[frame_start..pos]) != header_crc {
            return Err(format!("FLAC frame header CRC-8 mismatch at offset {frame_start}"));
        }
        pos += 1;

        let n_ch: usize = match ch_assign {
            0..=7 => usize::from(ch_assign) + 1,
            8..=10 => 2,
            _ => return Err("Invalid FLAC channel assignment".into()),
        };

        let next = out.len().checked_add(block_size * n_ch).ok_or("FLAC sample count overflow")?;
        if declared != 0 && next as u64 > declared {
            return Err("FLAC sample count exceeds STREAMINFO".into());
        }
        if next > out.capacity() {
            let target = next.max(out.capacity().saturating_mul(2));
            let target = if declared == 0 { target } else { target.min(declared as usize) };
            if let Some(job) = job {
                job.ensure((bytes.len() as u64).saturating_add((target as u64).saturating_mul(8)))?;
            }
            out.try_reserve_exact(target - out.len()).map_err(|e| format!("FLAC samples: {e}"))?;
        }
        let mut br = BitReader::new(&bytes[pos..]);
        let mut decoded_ch: Vec<Vec<i32>> = Vec::with_capacity(n_ch);
        for c in 0..n_ch {
            let mut sub_bps = frame_bps;
            if (ch_assign == 8 && c == 1)
                || (ch_assign == 9 && c == 0)
                || (ch_assign == 10 && c == 1)
            {
                sub_bps += 1;
            }
            decoded_ch.push(decode_subframe_bits(&mut br, block_size, sub_bps)?);
        }
        br.align_to_byte();
        let consumed = br.byte_pos;
        pos += consumed;
        if pos + 2 > bytes.len() {
            return Err("EOF reading FLAC frame CRC-16".into());
        }
        let footer_crc = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]);
        if flac_crc16(&bytes[frame_start..pos]) != footer_crc {
            return Err(format!("FLAC frame CRC-16 mismatch at offset {frame_start}"));
        }
        pos += 2;

        // Undo stereo decorrelation when active.
        match ch_assign {
            8 => {
                // left / side
                for i in 0..block_size {
                    let l = decoded_ch[0][i];
                    let s = decoded_ch[1][i];
                    decoded_ch[1][i] = l - s;
                }
            }
            9 => {
                // side / right
                for i in 0..block_size {
                    let s = decoded_ch[0][i];
                    let r = decoded_ch[1][i];
                    decoded_ch[0][i] = r + s;
                }
            }
            10 => {
                // mid / side
                for i in 0..block_size {
                    let mid = decoded_ch[0][i];
                    let side = decoded_ch[1][i];
                    let m2 = (mid << 1) | (side & 1);
                    decoded_ch[0][i] = (m2 + side) >> 1;
                    decoded_ch[1][i] = (m2 - side) >> 1;
                }
            }
            _ => {}
        }

        for i in 0..block_size {
            for ch_vec in &decoded_ch {
                out.push(ch_vec[i]);
            }
        }
    }

    // Verify STREAMINFO MD5 when present (non-zero).
    if expected_md5.iter().any(|&b| b != 0) && matches!(stream_bps, 16 | 24) {
        if pcm_digest(&out, stream_bps) != expected_md5 {
            return Err("FLAC decoded PCM failed STREAMINFO MD5 integrity check".into());
        }
    }

    Ok((stream_sr, stream_ch, stream_bps, out))
}

fn decode_subframe_bits(br: &mut BitReader, block_size: usize, mut sub_bps: u32) -> R<Vec<i32>> {
    if br.read_bits(1)? != 0 {
        return Err("Invalid FLAC subframe zero-pad bit".into());
    }
    let stype = br.read_bits(6)? as u8;
    let mut wasted = 0u32;
    if br.read_bits(1)? == 1 {
        wasted = br.read_unary_zeros()? as u32 + 1;
        sub_bps = sub_bps.saturating_sub(wasted);
    }

    let mut samples = vec![0i32; block_size];
    match stype {
        0 => {
            // CONSTANT
            let v = br.read_signed(sub_bps)? as i32;
            samples.fill(v);
        }
        1 => {
            // VERBATIM
            for s in &mut samples {
                *s = br.read_signed(sub_bps)? as i32;
            }
        }
        8..=12 => {
            // FIXED
            let order = usize::from(stype - 8);
            for s in samples.iter_mut().take(order) {
                *s = br.read_signed(sub_bps)? as i32;
            }
            let residuals = decode_residual_bits(br, block_size, order)?;
            for i in order..block_size {
                let pred = match order {
                    0 => 0i64,
                    1 => i64::from(samples[i - 1]),
                    2 => 2 * i64::from(samples[i - 1]) - i64::from(samples[i - 2]),
                    3 => {
                        3 * i64::from(samples[i - 1]) - 3 * i64::from(samples[i - 2])
                            + i64::from(samples[i - 3])
                    }
                    4 => {
                        4 * i64::from(samples[i - 1]) - 6 * i64::from(samples[i - 2])
                            + 4 * i64::from(samples[i - 3])
                            - i64::from(samples[i - 4])
                    }
                    _ => unreachable!(),
                };
                samples[i] = (pred + residuals[i - order]) as i32;
            }
        }
        32..=63 => {
            // Generic LPC (order 1..=32) so third-party FLAC files also decode cleanly!
            let order = usize::from(stype - 31);
            for s in samples.iter_mut().take(order) {
                *s = br.read_signed(sub_bps)? as i32;
            }
            let qlp_prec = br.read_bits(4)? as u32 + 1;
            let qlp_shift = br.read_signed(5)?;
            let mut coeffs = Vec::with_capacity(order);
            for _ in 0..order {
                coeffs.push(br.read_signed(qlp_prec)?);
            }
            let residuals = decode_residual_bits(br, block_size, order)?;
            for i in order..block_size {
                let mut sum = 0i64;
                for (j, &c) in coeffs.iter().enumerate() {
                    sum += c * i64::from(samples[i - 1 - j]);
                }
                let pred = if qlp_shift >= 0 {
                    sum >> qlp_shift
                } else {
                    sum << (-qlp_shift)
                };
                samples[i] = (pred + residuals[i - order]) as i32;
            }
        }
        _ => return Err(format!("Unsupported FLAC subframe type {stype}")),
    }

    if wasted > 0 {
        for s in &mut samples {
            *s <<= wasted;
        }
    }
    Ok(samples)
}

fn decode_residual_bits(br: &mut BitReader, block_size: usize, order: usize) -> R<Vec<i64>> {
    let method = br.read_bits(2)?;
    let (param_bits, escape) = match method {
        0 => (4u32, 15u32),
        1 => (5u32, 31u32),
        _ => return Err(format!("Unsupported FLAC residual method {method}")),
    };
    let p_order = br.read_bits(4)? as u32;
    let parts = 1usize << p_order;
    let part_base = block_size >> p_order;
    let mut residuals = Vec::with_capacity(block_size.saturating_sub(order));
    for pi in 0..parts {
        let count = if pi == 0 {
            part_base
                .checked_sub(order)
                .ok_or("Invalid FLAC Rice partition size")?
        } else {
            part_base
        };
        let k = br.read_bits(param_bits)? as u32;
        if k == escape {
            let raw_bps = br.read_bits(5)? as u32;
            for _ in 0..count {
                residuals.push(br.read_signed(raw_bps)?);
            }
        } else {
            for _ in 0..count {
                let q = br.read_unary_zeros()?;
                let rem = if k > 0 { br.read_bits(k)? } else { 0 };
                let u = (q << k) | rem;
                residuals.push(zigzag_decode(u));
            }
        }
    }
    Ok(residuals)
}

fn format_srt_timestamp(ms: u64) -> String {
    let hrs = ms / 3_600_000;
    let mins = (ms % 3_600_000) / 60_000;
    let secs = (ms % 60_000) / 1_000;
    let rem = ms % 1_000;
    format!("{hrs:02}:{mins:02}:{secs:02},{rem:03}")
}

fn clean_ass_text(raw: &str) -> String {
    // ASS dialogue blocks in MKV follow: ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text
    let body = if raw.matches(',').count() >= 8 {
        raw.splitn(9, ',').nth(8).unwrap_or(raw)
    } else {
        raw
    };
    let mut out = String::with_capacity(body.len());
    let mut in_brace = false;
    let chars: Vec<char> = body.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '{' {
            in_brace = true;
        } else if ch == '}' {
            in_brace = false;
        } else if !in_brace {
            if ch == '\\' && i + 1 < chars.len() && matches!(chars[i + 1], 'N' | 'n') {
                out.push('\n');
                i += 1;
            } else {
                out.push(ch);
            }
        }
        i += 1;
    }
    out.trim().to_owned()
}

fn extract_subtitles_srt(
    source: &Path,
    output: &Path,
    track_index: Option<usize>,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    progress(0.1)?;
    if source::detect(source)? != source::SourceKind::Matroska {
        return Err("SRT text subtitle extraction currently supports Matroska (.mkv) text subtitle tracks (S_TEXT/UTF8, S_TEXT/ASS)".into());
    }
    let demux = mkv::read_mkv_media(source)?;
    let text_subs: Vec<&mkv::MkvDemuxTrack> = demux
        .tracks
        .iter()
        .filter(|t| {
            t.track_type == 17
                && (t.codec_id == "S_TEXT/UTF8"
                    || t.codec_id == "S_TEXT/ASS"
                    || t.codec_id == "S_TEXT/SSA")
        })
        .collect();
    if text_subs.is_empty() {
        return Err("Matroska file has no text subtitle tracks (S_TEXT/UTF8 or S_TEXT/ASS)".into());
    }
    let chosen = *text_subs
        .get(track_index.unwrap_or(0))
        .ok_or("Requested subtitle track index out of range")?;
    let is_ass = chosen.codec_id != "S_TEXT/UTF8";
    let mut cues: Vec<(u64, u64, String)> = Vec::new();
    for blk in demux
        .blocks
        .iter()
        .filter(|b| b.track_number == chosen.track_number)
    {
        let raw = String::from_utf8_lossy(&blk.data);
        let txt = if is_ass {
            clean_ass_text(&raw)
        } else {
            raw.trim().to_owned()
        };
        if txt.is_empty() {
            continue;
        }
        let end_ms = blk.pts_ms.saturating_add(blk.duration_ms.unwrap_or(2500).max(500));
        cues.push((blk.pts_ms, end_ms, txt));
    }
    if cues.is_empty() {
        return Err("Selected subtitle track contains no text cues".into());
    }
    let mut srt = String::new();
    for (idx, (start, end, txt)) in cues.iter().enumerate() {
        srt.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            idx + 1,
            format_srt_timestamp(*start),
            format_srt_timestamp(*end),
            txt
        ));
    }
    fs::write(output, srt.as_bytes()).map_err(|e| format!("Write SRT {}: {e}", output.display()))?;
    progress(1.0)?;
    Ok(format!("SRT Subtitles · {} cue(s) extracted", cues.len()))
}

pub(crate) fn read_source_chapters(path: &Path) -> Vec<media_pipeline::types::MarkerSpan> {
    match source::detect(path) {
        Ok(source::SourceKind::Mp4) => mp4::read_chapters(path).unwrap_or_default(),
        Ok(source::SourceKind::Matroska) => mkv::read_mkv_media(path)
            .map(|m| m.chapters)
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

fn sanitize_filename_component(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => '-',
            c if c.is_control() => ' ',
            other => other,
        })
        .collect();
    let trimmed = cleaned.trim().trim_matches('.');
    if trimmed.is_empty() {
        "Track".into()
    } else {
        trimmed.chars().take(80).collect()
    }
}

/// Fold one interleaved multichannel PCM frame into normalized stereo `(L, R)`
/// in `f64` using standard WAVEFORMATEXTENSIBLE / FLAC / BS.1770 channel order:
/// - 3ch: FL, FR, C
/// - 4ch: FL, FR, SL, SR
/// - 5ch: FL, FR, C, SL, SR
/// - 6ch: FL, FR, C, LFE, SL, SR
/// - 7ch: FL, FR, C, LFE, BC, SL, SR
/// - 8ch+: FL, FR, C, LFE, SL, SR, SBL, SBR [, extra...]
fn fold_frame_to_stereo_f64(fr: &[i16]) -> (f64, f64) {
    const HALF_POWER: f64 = std::f64::consts::FRAC_1_SQRT_2;
    const LFE_WEIGHT: f64 = 0.5;
    const BACK_CENTER_WEIGHT: f64 = 0.5;

    let s = |i: usize| f64::from(fr[i]);
    match fr.len() {
        0 => (0.0, 0.0),
        1 => (s(0), s(0)),
        2 => (s(0), s(1)),
        3 => {
            let norm = 1.0 + HALF_POWER;
            (
                (s(0) + HALF_POWER * s(2)) / norm,
                (s(1) + HALF_POWER * s(2)) / norm,
            )
        }
        4 => {
            let norm = 1.0 + HALF_POWER;
            (
                (s(0) + HALF_POWER * s(2)) / norm,
                (s(1) + HALF_POWER * s(3)) / norm,
            )
        }
        5 => {
            let norm = 1.0 + 2.0 * HALF_POWER;
            (
                (s(0) + HALF_POWER * s(2) + HALF_POWER * s(3)) / norm,
                (s(1) + HALF_POWER * s(2) + HALF_POWER * s(4)) / norm,
            )
        }
        6 => {
            let norm = 1.0 + 2.0 * HALF_POWER + LFE_WEIGHT;
            (
                (s(0) + HALF_POWER * s(2) + LFE_WEIGHT * s(3) + HALF_POWER * s(4)) / norm,
                (s(1) + HALF_POWER * s(2) + LFE_WEIGHT * s(3) + HALF_POWER * s(5)) / norm,
            )
        }
        7 => {
            let norm = 1.0 + 2.0 * HALF_POWER + LFE_WEIGHT + BACK_CENTER_WEIGHT;
            (
                (s(0)
                    + HALF_POWER * s(2)
                    + LFE_WEIGHT * s(3)
                    + BACK_CENTER_WEIGHT * s(4)
                    + HALF_POWER * s(5))
                    / norm,
                (s(1)
                    + HALF_POWER * s(2)
                    + LFE_WEIGHT * s(3)
                    + BACK_CENTER_WEIGHT * s(4)
                    + HALF_POWER * s(6))
                    / norm,
            )
        }
        n => {
            let mut l = s(0)
                + HALF_POWER * s(2)
                + LFE_WEIGHT * s(3)
                + HALF_POWER * s(4)
                + HALF_POWER * s(6);
            let mut r = s(1)
                + HALF_POWER * s(2)
                + LFE_WEIGHT * s(3)
                + HALF_POWER * s(5)
                + HALF_POWER * s(7);
            let mut norm_l = 1.0 + 3.0 * HALF_POWER + LFE_WEIGHT;
            let mut norm_r = 1.0 + 3.0 * HALF_POWER + LFE_WEIGHT;
            for idx in 8..n {
                if idx % 2 == 0 {
                    l += HALF_POWER * s(idx);
                    norm_l += HALF_POWER;
                } else {
                    r += HALF_POWER * s(idx);
                    norm_r += HALF_POWER;
                }
            }
            (l / norm_l, r / norm_r)
        }
    }
}

/// Fold a 6+ channel PCM frame into 5.1 (FL, FR, C, LFE, SL, SR) without
/// dropping back-center or back-surround channels.
fn fold_frame_to_surround5_i16(fr: &[i16]) -> [i16; 6] {
    const HALF_POWER: f64 = std::f64::consts::FRAC_1_SQRT_2;
    let clamp_i16 = |v: f64| v.round().clamp(-32_768.0, 32_767.0) as i16;
    let s = |i: usize| f64::from(fr[i]);
    match fr.len() {
        6 => [fr[0], fr[1], fr[2], fr[3], fr[4], fr[5]],
        7 => {
            let norm = 1.0 + HALF_POWER;
            [
                fr[0],
                fr[1],
                fr[2],
                fr[3],
                clamp_i16((s(5) + HALF_POWER * s(4)) / norm),
                clamp_i16((s(6) + HALF_POWER * s(4)) / norm),
            ]
        }
        n => {
            let mut sl = s(4) + HALF_POWER * s(6);
            let mut sr = s(5) + HALF_POWER * s(7);
            let mut norm_sl = 1.0 + HALF_POWER;
            let mut norm_sr = 1.0 + HALF_POWER;
            for idx in 8..n {
                if idx % 2 == 0 {
                    sl += HALF_POWER * s(idx);
                    norm_sl += HALF_POWER;
                } else {
                    sr += HALF_POWER * s(idx);
                    norm_sr += HALF_POWER;
                }
            }
            [
                fr[0],
                fr[1],
                fr[2],
                fr[3],
                clamp_i16(sl / norm_sl),
                clamp_i16(sr / norm_sr),
            ]
        }
    }
}

fn write_m4a_from_pcm(
    path: &Path,
    src_sr: u32,
    src_ch: u16,
    pcm32: &[i32],
    bitrate_kbps: u32,
    target_channels: Option<u16>,
    target_sample_rate: Option<u32>,
    tags: &AudioTags,
) -> R<(usize, u32, u16)> {
    let out_ch = target_channels.unwrap_or_else(|| if matches!(src_ch, 1 | 2 | 6) { src_ch } else { 2 });
    if !matches!(out_ch, 1 | 2 | 6) || (out_ch == 6 && src_ch < 6) {
        return Err(format!("Unsupported AAC output layout: {src_ch} source channels to {out_ch} channels"));
    }
    let mut pcm: Vec<i16> = pcm32.iter().map(|&s| s.clamp(-32_768, 32_767) as i16).collect();
    let out_sr = if let Some(rate) = target_sample_rate {
        if !matches!(rate, 32_000 | 44_100 | 48_000) {
            return Err(format!("Unsupported AAC sample rate: {rate}"));
        }
        rate
    } else if matches!(src_sr, 32_000 | 44_100 | 48_000) {
        src_sr
    } else {
        48_000
    };
    if src_ch != out_ch {
        let sc = usize::from(src_ch).max(1);
        let clamp_i16 = |v: f64| v.round().clamp(-32_768.0, 32_767.0) as i16;
        let mut down = Vec::with_capacity((pcm.len() / sc) * usize::from(out_ch));
        for fr in pcm.chunks_exact(sc) {
            if out_ch == 6 {
                down.extend_from_slice(&fold_frame_to_surround5_i16(fr));
            } else {
                let (left, right) = fold_frame_to_stereo_f64(fr);
                if out_ch == 2 {
                    down.extend_from_slice(&[clamp_i16(left), clamp_i16(right)]);
                } else {
                    down.push(clamp_i16((left + right) * 0.5));
                }
            }
        }
        pcm = down;
    }
    if src_sr != out_sr {
        pcm = aac::resample_pcm_i16(&pcm, usize::from(out_ch), src_sr, out_sr);
    }
    let frame_len = 1024 * usize::from(out_ch);
    if pcm.len() % frame_len != 0 {
        pcm.resize(pcm.len().div_ceil(frame_len) * frame_len, 0);
    }
    let enc = aac::AacEncoder::new(out_sr, out_ch, bitrate_kbps);
    let asc = enc.audio_specific_config();
    let encoded: Vec<Vec<u8>> = enc
        .encode_pcm(&pcm, 0)
        .into_iter()
        .map(|f| f.data)
        .collect();
    let mtags = media_pipeline::MediaTags {
        title: tags.title.clone(),
        show: (!tags.album.trim().is_empty()).then(|| tags.album.clone()),
        ..Default::default()
    };
    let mut writer = mp4::Mp4Writer::create(
        path,
        0,
        0,
        1,
        &media_pipeline::metadata::playback_tags(&mtags),
        &[],
    )?;
    writer.set_brand(mp4::Mp4Brand::M4a);
    let aidx = writer.add_audio(mp4::AudioTrackSpec::aac("Audio", *b"eng", out_sr, out_ch, asc));
    for s in &encoded {
        writer.set_audio_frame_samples(aidx, 1024);
        writer.write_audio_sample(aidx, s)?;
    }
    writer.finish()?;
    Ok((encoded.len(), out_sr, out_ch))
}

fn convert_audio_only(
    req: &ConvertRequest,
    fmt: TargetFormat,
    job: &conversion_resources::Job,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    progress(0.1)?;
    let extracted = extract_audio_track(&req.source, req.audio_track, Some(job))?;
    let samples = match &extracted {
        ExtractedAudio::Pcm { samples, .. } => samples.len() as u64,
        ExtractedAudio::Float { samples, .. } => samples.len() as u64,
        ExtractedAudio::Aac { samples, channels, .. } => samples.len() as u64 * u64::from(*channels) * 1024,
        ExtractedAudio::Ac3(raw) if fmt == TargetFormat::Ac3 => raw.len() as u64,
        ExtractedAudio::Ac3(raw) | ExtractedAudio::Mp2(raw) => raw.len() as u64 * 16,
    };
    let bytes_per_sample = if req.loudness_lufs.is_some() || req.audio_restore != AudioRestorePreset::Off {
        64
    } else if fmt == TargetFormat::Ac3 || (fmt == TargetFormat::M4a && matches!(extracted, ExtractedAudio::Aac { .. })) {
        1
    } else {
        16
    };
    job.ensure(samples.saturating_mul(bytes_per_sample))?;
    progress(0.35)?;
    let base_tags = req.tags.clone();

    // Chapter-split album export: split soundtrack into one tagged audio track per chapter!
    if req.split_chapters && matches!(fmt, TargetFormat::Flac | TargetFormat::Wav | TargetFormat::M4a)
    {
        let chapters = read_source_chapters(&req.source);
        if chapters.len() >= 2 {
            let decoded = decode_audio(extracted)?;
            let target_bits = if fmt == TargetFormat::M4a {
                16
            } else {
                req.bit_depth
            };
            let (sr, ch, bits, pcm, master_note) =
                finalize_pcm(decoded, target_bits, req.loudness_lufs, req.audio_restore)?;
            let out_dir = if req.output.extension().is_some() {
                req.output
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(
                        req.output
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("chapters"),
                    )
            } else {
                req.output.clone()
            };
            fs::create_dir_all(&out_dir)
                .map_err(|e| format!("Create chapter folder {}: {e}", out_dir.display()))?;
            let total_frames = pcm.len() / usize::from(ch).max(1);
            let ch_us = usize::from(ch).max(1);
            let mut written = 0usize;
            for (idx, chap) in chapters.iter().enumerate() {
                let start_frame = ((chap.start_ms as u128 * u128::from(sr)) / 1000) as usize;
                let end_frame = if chap.end_ms > chap.start_ms {
                    (((chap.end_ms as u128 * u128::from(sr)) / 1000) as usize).min(total_frames)
                } else {
                    total_frames
                };
                if start_frame >= end_frame || end_frame > total_frames {
                    continue;
                }
                let slice = &pcm[start_frame * ch_us..end_frame * ch_us];
                let mut ctags = base_tags.clone();
                if ctags.album.trim().is_empty() {
                    ctags.album = base_tags.title.clone();
                }
                ctags.title = chap.label.clone();
                ctags.track = Some((idx + 1) as u32);
                ctags.track_total = Some(chapters.len() as u32);
                let fname = format!(
                    "{:02} - {}.{}",
                    idx + 1,
                    sanitize_filename_component(&chap.label),
                    fmt.extension()
                );
                let track_path = out_dir.join(fname);
                match fmt {
                    TargetFormat::Flac => {
                        write_flac_with_tags(&track_path, sr, ch, bits, slice, Some(&ctags))?;
                    }
                    TargetFormat::Wav => {
                        write_wav_with_tags(&track_path, sr, ch, bits, slice, Some(&ctags))?;
                    }
                    TargetFormat::M4a => {
                        write_m4a_from_pcm(&track_path, sr, ch, slice, req.audio_bitrate_kbps, req.audio_channels, req.audio_sample_rate_hz, &ctags)?;
                    }
                    _ => unreachable!(),
                }
                written += 1;
                progress(0.45 + 0.55 * ((idx + 1) as f32 / chapters.len() as f32))?;
            }
            let extra = master_note.map(|m| format!(" · {m}")).unwrap_or_default();
            return Ok(format!(
                "Split {written} chapter track(s) ({} {bits}-bit) into {}{extra}",
                fmt.label(),
                out_dir.display()
            ));
        }
    }

    match fmt {
        TargetFormat::Ac3 => {
            let (stream, method) = match extracted {
                ExtractedAudio::Ac3(raw)
                    if req.loudness_lufs.is_none()
                        && req.audio_restore == AudioRestorePreset::Off => (raw, "extracted"),
                audio => {
                    let decoded = decode_audio(audio)?;
                    let (rate, channels, samples) = if req.loudness_lufs.is_some()
                        || req.audio_restore != AudioRestorePreset::Off
                    {
                        let (rate, channels, _, pcm, _) =
                            finalize_pcm(decoded, 24, req.loudness_lufs, req.audio_restore)?;
                        let samples = pcm.into_iter().map(|s| s as f32 / 8_388_608.0).collect();
                        (rate, channels, samples)
                    } else {
                        (decoded.sample_rate, decoded.channels, decoded.float_samples)
                    };
                    progress(0.6)?;
                    let channels = usize::from(channels);
                    let bitrate = ac3::resolve_bitrate_kbps(channels, req.audio_bitrate_kbps);
                    (ac3::encode_pcm(&samples, channels, rate, bitrate)?, "encoded")
                }
            };
            let check = ac3::validate_stream(&stream)?;
            if check.crc_errors != 0 {
                return Err(format!("AC-3 integrity errors in {} frames", check.crc_errors));
            }
            let mut file = File::create(&req.output).map_err(|e| format!("Write AC-3: {e}"))?;
            conversion_resources::write(&mut file, &stream)?;
            progress(1.0)?;
            Ok(format!(
                "AC-3 {method} ({} frames, {} kbps)",
                check.frames, check.bit_rate_kbps
            ))
        }
        TargetFormat::Wav => {
            let decoded = decode_audio(extracted)?;
            progress(0.6)?;
            let (sr, ch, bits, pcm, master_note) =
                finalize_pcm(decoded, req.bit_depth, req.loudness_lufs, req.audio_restore)?;
            progress(0.85)?;
            let tag_opt = (!base_tags.is_empty()).then_some(&base_tags);
            write_wav_with_tags(&req.output, sr, ch, bits, &pcm, tag_opt)?;
            progress(1.0)?;
            let extra = master_note
                .map(|m| format!(" · {m}"))
                .unwrap_or_default();
            Ok(format!("WAV PCM {bits}-bit · {sr} Hz · {ch} ch{extra}"))
        }
        TargetFormat::Flac => {
            let decoded = decode_audio(extracted)?;
            progress(0.55)?;
            let (sr, ch, bits, pcm, master_note) =
                finalize_pcm(decoded, req.bit_depth, req.loudness_lufs, req.audio_restore)?;
            progress(0.75)?;
            let tag_opt = (!base_tags.is_empty()).then_some(&base_tags);
            let flac_len = write_flac_with_tags(&req.output, sr, ch, bits, &pcm, tag_opt)?;
            progress(1.0)?;
            let raw_bytes = (pcm.len() * usize::from(bits / 8)).max(1);
            let ratio_pct = (flac_len as f64 / raw_bytes as f64) * 100.0;
            let extra = master_note
                .map(|m| format!(" · {m}"))
                .unwrap_or_default();
            Ok(format!(
                "FLAC Lossless {bits}-bit · {sr} Hz · {ch} ch · {ratio_pct:.0}% size{extra}"
            ))
        }
        TargetFormat::M4a => {
            let (frames_count, sr, ch, master_note) = match extracted {
                ExtractedAudio::Aac { samples, sample_rate, channels, asc }
                    if req.audio_channels.is_none()
                        && req.audio_sample_rate_hz.is_none()
                        && req.loudness_lufs.is_none()
                        && req.audio_restore == AudioRestorePreset::Off => {
                    progress(0.8)?;
                    let mtags = media_pipeline::MediaTags {
                        title: base_tags.title.clone(),
                        show: (!base_tags.album.trim().is_empty()).then(|| base_tags.album.clone()),
                        ..Default::default()
                    };
                    let mut writer = mp4::Mp4Writer::create(
                        &req.output,
                        0,
                        0,
                        1,
                        &media_pipeline::metadata::playback_tags(&mtags),
                        &[],
                    )?;
                    writer.set_brand(mp4::Mp4Brand::M4a);
                    let aidx = writer.add_audio(mp4::AudioTrackSpec::aac(
                        "Audio", *b"eng", sample_rate, channels, asc,
                    ));
                    for s in &samples {
                        writer.set_audio_frame_samples(aidx, 1024);
                        writer.write_audio_sample(aidx, s)?;
                    }
                    writer.finish()?;
                    (samples.len(), sample_rate, channels, None)
                }
                other => {
                    let decoded = decode_audio(other)?;
                    let (src_sr, src_ch, _bits, pcm32, mnote) =
                        finalize_pcm(decoded, 16, req.loudness_lufs, req.audio_restore)?;
                    progress(0.8)?;
                    let (n, out_sr, out_ch) = write_m4a_from_pcm(
                        &req.output,
                        src_sr,
                        src_ch,
                        &pcm32,
                        req.audio_bitrate_kbps,
                        req.audio_channels,
                        req.audio_sample_rate_hz,
                        &base_tags,
                    )?;
                    (n, out_sr, out_ch, mnote)
                }
            };
            progress(1.0)?;
            let extra = master_note
                .map(|m| format!(" · {m}"))
                .unwrap_or_default();
            Ok(format!(
                "M4A AAC-LC · {sr} Hz · {ch} ch · {frames_count} frames{extra}"
            ))
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn aac_delivery_applies_layout_and_bitrate_to_pcm_and_aac_sources() {
        use super::*;
        let dir = media_pipeline::scratch_dir("file-convert", "aac-delivery-layout");
        fs::create_dir_all(&dir).unwrap();
        let input = dir.join("surround.wav");
        let mut pcm = Vec::new();
        for frame in 0..4096 {
            for channel in 0..6 {
                let phase = (frame * (channel + 1) * 37 % 1024) as i32;
                pcm.push((phase - 512) * 32);
            }
        }
        write_wav(&input, 48_000, 6, 16, &pcm).unwrap();
        assert_eq!(source_audio_channels(&input, None).unwrap(), 6);
        let surround = dir.join("surround.m4a");
        let mut req = ConvertRequest::new(input.clone(), surround.clone());
        req.audio_channels = Some(6);
        req.audio_bitrate_kbps = 512;
        convert_file(&req, |_| Ok(())).unwrap();
        let tracks = mp4::read_tracks(&surround).unwrap();
        assert_eq!(tracks.iter().find(|t| t.is_audio()).unwrap().channels, 6);
        assert_eq!(source_audio_channels(&surround, None).unwrap(), 6);

        let low_rate = dir.join("surround-low-rate.m4a");
        req.output = low_rate.clone();
        req.audio_bitrate_kbps = 128;
        convert_file(&req, |_| Ok(())).unwrap();
        let high_bytes: usize = mp4::read_tracks(&surround).unwrap().iter()
            .find(|t| t.is_audio()).unwrap().sizes.iter().map(|&n| n as usize).sum();
        let low_bytes: usize = mp4::read_tracks(&low_rate).unwrap().iter()
            .find(|t| t.is_audio()).unwrap().sizes.iter().map(|&n| n as usize).sum();
        assert!(high_bytes > low_bytes, "AAC bitrate request had no output effect: {high_bytes} vs {low_bytes}");

        let stereo = dir.join("stereo.m4a");
        let mut portable = ConvertRequest::new(surround.clone(), stereo.clone());
        portable.audio_channels = Some(2);
        portable.audio_bitrate_kbps = 128;
        convert_file(&portable, |_| Ok(())).unwrap();
        let tracks = mp4::read_tracks(&stereo).unwrap();
        assert_eq!(tracks.iter().find(|t| t.is_audio()).unwrap().channels, 2);
        assert_ne!(fs::read(&surround).unwrap(), fs::read(&stereo).unwrap());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn multichannel_downmix_preserves_every_channel_for_3_4_5_7_8_channel_sources() {
        use super::*;

        // 1. Exact frame-folding math: no channel is dropped and full-scale never clips.
        // 3ch: FL, FR, C -> C folds equally into L and R.
        let (l3, r3) = fold_frame_to_stereo_f64(&[0, 0, 20_000]);
        assert!(l3 > 8_000.0 && (l3 - r3).abs() < 1e-6, "3ch center: ({l3}, {r3})");

        // 4ch: FL, FR, SL, SR -> SL -> L, SR -> R.
        let (l4_sl, r4_sl) = fold_frame_to_stereo_f64(&[0, 0, 20_000, 0]);
        assert!(l4_sl > 8_000.0 && r4_sl.abs() < 1e-6, "4ch SL: ({l4_sl}, {r4_sl})");
        let (l4_sr, r4_sr) = fold_frame_to_stereo_f64(&[0, 0, 0, 20_000]);
        assert!(l4_sr.abs() < 1e-6 && r4_sr > 8_000.0, "4ch SR: ({l4_sr}, {r4_sr})");

        // 5ch: FL, FR, C, SL, SR -> C -> L&R, SL -> L, SR -> R.
        let (l5_c, r5_c) = fold_frame_to_stereo_f64(&[0, 0, 20_000, 0, 0]);
        assert!(l5_c > 5_000.0 && (l5_c - r5_c).abs() < 1e-6, "5ch C: ({l5_c}, {r5_c})");
        let (l5_sl, r5_sl) = fold_frame_to_stereo_f64(&[0, 0, 0, 20_000, 0]);
        assert!(l5_sl > 5_000.0 && r5_sl.abs() < 1e-6, "5ch SL: ({l5_sl}, {r5_sl})");
        let (l5_sr, r5_sr) = fold_frame_to_stereo_f64(&[0, 0, 0, 0, 20_000]);
        assert!(l5_sr.abs() < 1e-6 && r5_sr > 5_000.0, "5ch SR: ({l5_sr}, {r5_sr})");

        // 7ch (6.1) & 8ch (7.1): back channels fold into stereo and into 5.1 surrounds.
        let (l7_bc, r7_bc) = fold_frame_to_stereo_f64(&[0, 0, 0, 0, 20_000, 0, 0]);
        assert!(l7_bc > 2_500.0 && (l7_bc - r7_bc).abs() < 1e-6, "7ch BC: ({l7_bc}, {r7_bc})");
        let s5_from_7 = fold_frame_to_surround5_i16(&[0, 0, 0, 0, 20_000, 0, 0]);
        assert!(s5_from_7[4] > 8_000 && s5_from_7[4] == s5_from_7[5], "7ch->5.1 BC: {s5_from_7:?}");

        let (l8_sbl, r8_sbl) = fold_frame_to_stereo_f64(&[0, 0, 0, 0, 0, 0, 20_000, 0]);
        assert!(l8_sbl > 3_500.0 && r8_sbl.abs() < 1e-6, "8ch SBL: ({l8_sbl}, {r8_sbl})");
        let (l8_sbr, r8_sbr) = fold_frame_to_stereo_f64(&[0, 0, 0, 0, 0, 0, 0, 20_000]);
        assert!(l8_sbr.abs() < 1e-6 && r8_sbr > 3_500.0, "8ch SBR: ({l8_sbr}, {r8_sbr})");
        let s5_from_8 = fold_frame_to_surround5_i16(&[0, 0, 0, 0, 0, 0, 20_000, -20_000]);
        assert!(s5_from_8[4] > 8_000 && s5_from_8[5] < -8_000, "8ch->5.1 SBL/SBR: {s5_from_8:?}");

        // Full-scale coherent inputs never exceed i16 range for any channel count 1..=10.
        for ch in 1..=10usize {
            let max_fr = vec![i16::MAX; ch];
            let min_fr = vec![i16::MIN; ch];
            let (lmax, rmax) = fold_frame_to_stereo_f64(&max_fr);
            let (lmin, rmin) = fold_frame_to_stereo_f64(&min_fr);
            assert!(lmax <= 32_767.5 && rmax <= 32_767.5, "{ch}ch max: ({lmax}, {rmax})");
            assert!(lmin >= -32_768.5 && rmin >= -32_768.5, "{ch}ch min: ({lmin}, {rmin})");
        }

        // 2. Real WAV -> M4A -> decoded AAC-LC PCM for 3, 4, and 5 channels with silent FL/FR.
        let dir = media_pipeline::scratch_dir("file-convert", "multichannel-downmix-345");
        fs::create_dir_all(&dir).unwrap();
        let sr = 48_000u32;
        let frames = 16_384usize;

        for (label, tones) in [
            ("ch3", vec![None, None, Some(440.0f32)]),
            ("ch4", vec![None, None, Some(440.0), Some(660.0)]),
            ("ch5", vec![None, None, Some(523.25), Some(440.0), Some(660.0)]),
        ] {
            let ch = tones.len() as u16;
            let mut pcm = Vec::with_capacity(frames * tones.len());
            for frame in 0..frames {
                let t = frame as f32 / sr as f32;
                for tone in &tones {
                    let s = match tone {
                        Some(hz) => ((2.0 * std::f32::consts::PI * hz * t).sin() * 24_000.0).round() as i32,
                        None => 0,
                    };
                    pcm.push(s);
                }
            }
            let wav = dir.join(format!("{label}.wav"));
            write_wav(&wav, sr, ch, 16, &pcm).unwrap();

            let m4a = dir.join(format!("{label}.m4a"));
            let mut req = ConvertRequest::new(wav, m4a.clone());
            req.audio_channels = Some(2);
            req.audio_sample_rate_hz = Some(48_000);
            req.audio_bitrate_kbps = 192;
            let receipt = convert_file(&req, |_| Ok(())).unwrap();
            assert!(receipt.contains("2 ch"), "{label}: {receipt}");

            let extracted = extract_audio_track(&m4a, None, None).unwrap();
            let decoded = decode_audio(extracted).unwrap();
            assert_eq!(decoded.channels, 2, "{label}");
            let total = decoded.float_samples.len() / 2;
            let (mut l_sq, mut r_sq) = (0.0f64, 0.0f64);
            let start = total / 4;
            let end = (total * 3) / 4;
            for f in start..end {
                let l = f64::from(decoded.float_samples[f * 2]);
                let r = f64::from(decoded.float_samples[f * 2 + 1]);
                l_sq += l * l;
                r_sq += r * r;
            }
            let n = (end - start) as f64;
            let rms_l = (l_sq / n).sqrt();
            let rms_r = (r_sq / n).sqrt();
            assert!(
                rms_l > 0.08 && rms_r > 0.08,
                "{label}: stereo downmix lost non-front channels (rms_l={rms_l:.5}, rms_r={rms_r:.5})"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }
    use super::*;
    use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};

    fn make_sample_mp4(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        let mut enc = RealH264Encoder::with_config(H264EncoderConfig::new(64, 48, 24, 500));
        let mut writer = mp4::Mp4Writer::create(
            &path,
            64,
            48,
            24,
            &media_pipeline::metadata::playback_tags(&media_pipeline::MediaTags::default()),
            &[],
        )
        .unwrap();
        writer.set_video_config(enc.avcc_record());
        let aidx0 = writer.add_audio(mp4::AudioTrackSpec::ac3("Main", *b"spa", 48_000, 2));
        let aidx1 = writer.add_audio(mp4::AudioTrackSpec::ac3("Commentary", *b"eng", 48_000, 2));
        let topo = media_pipeline::compute::ComputeTopology::discover(
            media_pipeline::types::MemoryPolicy::Standard,
            false,
        );
        let ac3_main = ac3::split_syncframes(&ac3::generate_ac3_stream(4, ac3::Ac3Role::Main)).frames;
        let ac3_comm =
            ac3::split_syncframes(&ac3::generate_ac3_stream(4, ac3::Ac3Role::Commentary)).frames;
        for i in 0..4u64 {
            let y = vec![(64 + i * 20) as u8; 64 * 48];
            let c = vec![128u8; 64 * 48 / 4];
            let (s, _) = enc.encode_yuv420p(&topo, &y, &c, &c, i * 41_667, i == 0);
            writer.write_video_sample(&s.avcc_sample, s.keyframe).unwrap();
            if let Some(af) = ac3_main.get(i as usize) {
                writer.set_audio_frame_samples(aidx0, 1536);
                writer.write_audio_sample(aidx0, af).unwrap();
            }
            if let Some(af) = ac3_comm.get(i as usize) {
                writer.set_audio_frame_samples(aidx1, 1536);
                writer.write_audio_sample(aidx1, af).unwrap();
            }
        }
        writer.finish().unwrap();
        path
    }

    #[test]
    fn job_notifications_queue_success_follows_publication_and_is_not_replayed() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("notification-save");
        let source = make_sample_mp4(&data.path, "Feature.mp4");
        let mut cfg = crate::queue::Config::load();
        cfg.dest = data.path.join("movies").to_string_lossy().into_owned();
        fs::create_dir(&cfg.dest).unwrap();
        cfg.height = 0;
        cfg.hw = false;
        cfg.eject = true;
        let job = crate::queue::Job::new(source, None);
        let (tx, rx) = std::sync::mpsc::channel();
        job.clone().spawn(tx, cfg.clone(), true);
        let saved = rx.into_iter().last().unwrap();
        assert_eq!(saved.phase, "Saved", "{}", saved.note);
        let published_tracks = mp4::read_tracks(&saved.saved).unwrap();
        assert!(published_tracks.len() >= 3);
        let audio_langs: Vec<[u8; 3]> = published_tracks
            .iter()
            .filter(|t| t.is_audio())
            .map(|t| t.language)
            .collect();
        assert!(audio_langs.contains(b"spa"), "missing Spanish audio track: {audio_langs:?}");
        assert!(audio_langs.contains(b"eng"), "missing English audio track: {audio_langs:?}");
        let history = || disc_library::job_notifications::history(&data.path, 0, 0).unwrap();
        let first = history();
        assert_eq!(first["total"], 1);
        assert_eq!(first["entries"][0]["job_id"], job.id);
        assert_eq!(first["entries"][0]["event"], "success");
        let (tx, rx) = std::sync::mpsc::channel();
        job.spawn(tx, cfg, true);
        let events = rx.into_iter().collect::<Vec<_>>();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].saved, saved.saved);
        assert_eq!(history(), first);
    }

    #[test]
    fn multitrack_mp4_remux_and_queue_routing_preserve_all_audio_tracks() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("multitrack-mp4-remux");
        let multi = make_sample_mp4(&data.path, "MultiTrack.mp4");
        assert!(
            crate::queue::in_process_preserves_multitrack(&multi),
            "multi-track MP4 must route through the in-process encoder on all platforms"
        );

        let remuxed = data.path.join("Remuxed.mp4");
        let mut req = ConvertRequest::new(multi.clone(), remuxed.clone());
        req.lossless = true;
        convert_file(&req, |_| Ok(())).expect("lossless MP4 -> MP4 remux");

        let tracks = mp4::read_tracks(&remuxed).unwrap();
        assert_eq!(tracks.len(), 3, "expected 1 video + 2 audio tracks in remuxed MP4");
        let audio: Vec<&mp4::Mp4Track> = tracks.iter().filter(|t| t.is_audio()).collect();
        assert_eq!(audio.len(), 2);
        assert!(audio.iter().any(|t| t.language == *b"spa" && t.name == "Main" && t.is_ac3));
        assert!(audio.iter().any(|t| t.language == *b"eng" && t.name == "Commentary" && t.is_ac3));

        // Verify a single-audio-track MP4 does not claim multi-track routing.
        let single = data.path.join("SingleTrack.mp4");
        let mut enc = RealH264Encoder::with_config(H264EncoderConfig::new(64, 48, 24, 500));
        let mut writer = mp4::Mp4Writer::create(
            &single,
            64,
            48,
            24,
            &media_pipeline::metadata::playback_tags(&media_pipeline::MediaTags::default()),
            &[],
        )
        .unwrap();
        writer.set_video_config(enc.avcc_record());
        let a0 = writer.add_audio(mp4::AudioTrackSpec::ac3("Main", *b"eng", 48_000, 2));
        let topo = media_pipeline::compute::ComputeTopology::discover(
            media_pipeline::types::MemoryPolicy::Standard,
            false,
        );
        let ac3_main = ac3::split_syncframes(&ac3::generate_ac3_stream(2, ac3::Ac3Role::Main)).frames;
        for i in 0..2u64 {
            let y = vec![(64 + i * 20) as u8; 64 * 48];
            let c = vec![128u8; 64 * 48 / 4];
            let (s, _) = enc.encode_yuv420p(&topo, &y, &c, &c, i * 41_667, i == 0);
            writer.write_video_sample(&s.avcc_sample, s.keyframe).unwrap();
            if let Some(af) = ac3_main.get(i as usize) {
                writer.set_audio_frame_samples(a0, 1536);
                writer.write_audio_sample(a0, af).unwrap();
            }
        }
        writer.finish().unwrap();
        assert!(!crate::queue::in_process_preserves_multitrack(&single));
    }

    #[test]
    fn conversion_profiles_preserve_video_packets_transcode_and_ordered_batches() {
        use crate::memory_budget::{host_cpu_cores, ResourceMode};
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("file-profiles");
        let src = data.path.join("sources");
        fs::create_dir(&src).unwrap();
        let input = make_sample_mp4(&src, "clip.mp4");
        for file in ["a.mp4", "b.mp4", "d.mp4"] {
            fs::copy(&input, src.join(file)).unwrap();
        }
        let mut remux = None;
        let mut mov = None;
        let mut transcode = None;
        for mode in [
            ResourceMode::Standard,
            ResourceMode::Performance,
            ResourceMode::Yolo,
        ] {
            let dest = data.path.join(mode.key());
            let mut req = ConvertRequest::new(input.clone(), dest.join("movie.mkv"));
            req.resources = crate::memory_budget::BudgetConfig::new(mode);
            req.lossless = true;
            let (_, usage) = convert_measured(&req, |_| Ok(())).unwrap();
            assert_eq!(usage["mode"], mode.key());
            assert!(usage["largest_transfer_bytes"].as_u64().unwrap() > 0);
            let bytes = fs::read(&req.output).unwrap();
            assert!(remux.get_or_insert_with(|| bytes.clone()) == &bytes);
            let tracks = mkv::read_mkv_media(&req.output).unwrap();
            assert_eq!(tracks.tracks.len(), 3);
            let workers = usage["workers_used"].as_u64().unwrap() as usize;
            if mode.is_yolo() {
                assert_eq!(workers, host_cpu_cores().min(tracks.blocks.len()));
            } else {
                assert!(workers <= usage["worker_slots"].as_u64().unwrap() as usize);
            }
            let batch = convert_batch(&src, &dest, TargetFormat::Mkv, &req, |_, _| Ok(())).unwrap();
            assert_eq!((batch.converted, batch.failed), (4, 0), "{batch:?}");
            assert!(batch.outputs.windows(2).all(|w| w[0] < w[1]));
            assert!(fs::read(dest.join("clip.mkv")).unwrap() == bytes);
            match mode {
                ResourceMode::Standard => assert_eq!(batch.parallel_files, 1),
                ResourceMode::Performance => assert!(batch.parallel_files <= host_cpu_cores()),
                ResourceMode::Yolo => assert_eq!(batch.parallel_files, host_cpu_cores().min(4)),
            }
            req.output = dest.join("copy.mov");
            let (_, usage) = convert_measured(&req, |_| Ok(())).unwrap();
            assert_eq!(
                usage["workers_used"].as_u64().unwrap(),
                usage["worker_slots"].as_u64().unwrap().min(4)
            );
            let bytes = fs::read(&req.output).unwrap();
            assert!(mov.get_or_insert_with(|| bytes.clone()) == &bytes);
            assert_eq!(mp4::read_tracks(&req.output).unwrap().len(), 3);
            let mut started = false;
            let cancelled = convert_file(&req, |_| {
                if std::mem::replace(&mut started, true) {
                    Err("stop remux".into())
                } else {
                    Ok(())
                }
            });
            assert_eq!(cancelled.unwrap_err(), "stop remux");
            assert!(fs::read(&req.output).unwrap() == bytes);
            req.lossless = false;
            req.height = 96;
            req.upscale_mode = Some("fast".into());
            req.output = dest.join("upscale.mp4");
            let (_, usage) = convert_measured(&req, |_| Ok(())).unwrap();
            let video = mp4::read_tracks(&req.output)
                .unwrap()
                .into_iter()
                .find(|t| t.is_video())
                .unwrap();
            assert_eq!((video.width, video.height, video.sizes.len()), (128, 96, 4));
            assert!(usage["workers_used"].as_u64().unwrap() > 0);
            let bytes = fs::read(req.output).unwrap();
            assert!(transcode.get_or_insert_with(|| bytes.clone()) == &bytes);
        }
    }

    #[test]
    fn conversion_profiles_stream_waves_and_cancel_without_publication() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("streaming-profiles");
        let input = data.path.join("original.wav");
        let samples: Vec<i32> = (0..600_000)
            .map(|i| ((i * 29) % 16000000) - 8000000)
            .collect();
        write_wav(&input, 48_000, 2, 24, &samples).unwrap();
        let mut req = ConvertRequest::new(input.clone(), data.path.join("audio.wav"));
        req.bit_depth = 16;
        req.resources = BudgetConfig::new(ResourceMode::Standard);
        req.resources.ceiling = Ceiling::Bytes(1 << 20);
        fs::write(&req.output, b"untouched").unwrap();
        let failure = convert_file(&req, |f| {
            if f > 0.15 {
                Err("cancel".into())
            } else {
                Ok(())
            }
        });
        assert_eq!(failure.unwrap_err(), "cancel");
        assert_eq!(fs::read(&req.output).unwrap(), b"untouched");
        assert!(ConversionSchedule::current().is_none());
        let (_, usage) = convert_measured(&req, |_| Ok(())).unwrap();
        assert!(usage["reserved_bytes"].as_u64().unwrap() <= 1 << 20);
        assert!(fs::metadata(&input).unwrap().len() > 1 << 20);
        let original = fs::read(&req.output).unwrap();
        let normalized: Vec<f32> = samples.iter().map(|&s| s as f32 / 8_388_608.0).collect();
        assert!(read_wav(&req.output).unwrap().3 == quantize_f32_to_pcm(&normalized, 16));
        for mode in [ResourceMode::Performance, ResourceMode::Yolo] {
            req.resources = BudgetConfig::new(mode);
            convert_file(&req, |_| Ok(())).unwrap();
            assert!(fs::read(&req.output).unwrap() == original);
        }
    }

    #[test]
    fn file_convert_is_pure_rust_with_no_external_process_calls() {
        let src = include_str!("file_convert.rs");
        let prod = src.split("#[cfg(test)]").next().unwrap_or(src);
        for forbidden in ["std::process", "process::Command", "CommandExt"] {
            assert!(
                !prod.contains(forbidden),
                "file_convert.rs must never spawn external binaries: {forbidden}"
            );
        }
    }

    #[test]
    fn cli_convert_handles_single_file_and_batch_folder() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("cli-convert-e2e");
        let dir = media_pipeline::scratch_dir("file-convert", "cli-e2e");
        let wav_in = dir.join("tone.wav");
        let mut pcm = Vec::with_capacity(4800 * 2);
        for i in 0..4800usize {
            let s = ((i as f64 * 0.05).sin() * 12000.0).round() as i32;
            pcm.push(s);
            pcm.push(s);
        }
        write_wav(&wav_in, 48_000, 2, 16, &pcm).unwrap();
        let flac_out = dir.join("tone.flac");
        let argv = vec![
            "disc-library".to_owned(),
            "--convert".to_owned(),
            wav_in.display().to_string(),
            flac_out.display().to_string(),
            "--bit-depth".to_owned(),
            "24".to_owned(),
        ];
        let msg = crate::command::cli(&argv).expect("CLI --convert single file");
        assert!(msg.contains("FLAC Lossless 24-bit"), "{msg}");
        assert!(flac_out.is_file());

        let batch_out = dir.join("out_dir");
        let argv_batch = vec![
            "disc-library".to_owned(),
            "--convert".to_owned(),
            dir.display().to_string(),
            batch_out.display().to_string(),
            "--format".to_owned(),
            "wav".to_owned(),
        ];
        let bmsg = crate::command::cli(&argv_batch).expect("CLI --convert batch folder");
        let v: serde_json::Value = serde_json::from_str(&bmsg).unwrap();
        assert_eq!(v["converted"], serde_json::json!(2));
        assert_eq!(v["failed"], serde_json::json!(0));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn flac_fixed_lpc_mid_side_rice_is_bit_exact_and_compresses_16_and_24_bit() {
        // Generate 0.5 s of smooth correlated stereo harmonics (24,000 frames @ 48 kHz)
        let sr = 48_000u32;
        let frames = 12_000usize;
        let mut pcm16 = Vec::with_capacity(frames * 2);
        let mut pcm24 = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f64 / f64::from(sr);
            let base = 0.45 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                + 0.25 * (2.0 * std::f64::consts::PI * 880.0 * t).sin();
            let diff = 0.04 * (2.0 * std::f64::consts::PI * 660.0 * t).cos();
            let l = (base + diff).clamp(-0.99, 0.99);
            let r = (base - diff).clamp(-0.99, 0.99);
            pcm16.push((l * 32_767.0).round() as i32);
            pcm16.push((r * 32_767.0).round() as i32);
            pcm24.push((l * 8_388_607.0).round() as i32);
            pcm24.push((r * 8_388_607.0).round() as i32);
        }

        // 16-bit compressed FLAC roundtrip + MD5 verification + real compression!
        let enc16 = encode_flac_bytes(sr, 2, 16, &pcm16).expect("encode 16-bit FLAC");
        let raw16_len = pcm16.len() * 2;
        assert!(
            enc16.len() * 100 < raw16_len * 65,
            "16-bit FLAC must actually compress via Fixed-LPC/Mid-Side/Rice: {} vs {} bytes",
            enc16.len(),
            raw16_len
        );
        let (dsr16, dch16, dbps16, dec16) = decode_flac(&enc16).expect("decode 16-bit FLAC");
        assert_eq!((dsr16, dch16, dbps16), (sr, 2, 16));
        assert_eq!(dec16, pcm16, "16-bit FLAC must be 100% bit-exact lossless");

        // 24-bit Hi-Res compressed FLAC roundtrip + MD5 verification + real compression!
        let enc24 = encode_flac_bytes(sr, 2, 24, &pcm24).expect("encode 24-bit FLAC");
        let raw24_len = pcm24.len() * 3;
        assert!(
            enc24.len() * 100 < raw24_len * 75,
            "24-bit Hi-Res FLAC must actually compress: {} vs {} bytes",
            enc24.len(),
            raw24_len
        );
        let (dsr24, dch24, dbps24, dec24) = decode_flac(&enc24).expect("decode 24-bit FLAC");
        assert_eq!((dsr24, dch24, dbps24), (sr, 2, 24));
        assert_eq!(dec24, pcm24, "24-bit FLAC must be 100% bit-exact lossless");
    }

    #[test]
    fn wav_flac_audio_conversion_24bit_and_ebu_r128_loudness_mastering_e2e() {
        let dir = media_pipeline::scratch_dir("file-convert", "audio-mastering");
        let sr = 48_000u32;
        // 1.5 s quiet stereo tone (~ -30 LUFS) -> master to -16.0 LUFS with -1.0 dBTP limiter
        let frames = 72_000usize;
        let mut quiet_pcm24 = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f64 / f64::from(sr);
            let s = 0.04 * (2.0 * std::f64::consts::PI * 1000.0 * t).sin();
            let v = (s * 8_388_607.0).round() as i32;
            quiet_pcm24.push(v);
            quiet_pcm24.push(v);
        }
        let wav_in = dir.join("quiet24.wav");
        write_wav(&wav_in, sr, 2, 24, &quiet_pcm24).expect("write 24-bit WAV");

        // WAV 24-bit -> FLAC 24-bit bit-exact passthrough
        let flac_24 = dir.join("bitexact24.flac");
        let mut req_exact = ConvertRequest::new(wav_in.clone(), flac_24.clone());
        req_exact.bit_depth = 24;
        convert_file(&req_exact, |_| Ok(())).expect("WAV 24 -> FLAC 24");
        let (_, _, bps_out, dec_out) = decode_flac(&fs::read(&flac_24).unwrap()).unwrap();
        assert_eq!(bps_out, 24);
        assert_eq!(dec_out, quiet_pcm24);

        // FLAC 24-bit -> mastered 24-bit WAV @ -16.0 LUFS EBU R128
        let wav_mastered = dir.join("mastered24.wav");
        let mut req_master = ConvertRequest::new(flac_24.clone(), wav_mastered.clone());
        req_master.bit_depth = 24;
        req_master.loudness_lufs = Some(-16.0);
        let summary = convert_file(&req_master, |_| Ok(())).expect("FLAC 24 -> mastered WAV 24");
        assert!(summary.contains("EBU R128"), "summary missing EBU R128: {summary}");
        let (msr, mch, mbps, mpcm) = read_wav(&wav_mastered).expect("read mastered 24-bit WAV");
        assert_eq!((msr, mch, mbps), (sr, 2, 24));
        let floats: Vec<f32> = mpcm.iter().map(|&s| s as f32 / 8_388_608.0).collect();
        let report = crate::audio_mastering::measure(&Soundtrack::new(msr, usize::from(mch), floats));
        let lufs = report.integrated.expect("measured integrated loudness");
        assert!(
            (lufs - (-16.0)).abs() < 0.8,
            "expected ~ -16.0 LUFS after mastering, got {lufs:.2}"
        );
        assert!(
            report.max_true_peak <= -0.8,
            "expected true peak <= -0.8 dBTP, got {:.2}",
            report.max_true_peak
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn universal_file_converter_handles_mp4_mkv_mov_wav_flac_m4a_ac3_multitrack_and_batch() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("file-convert-all-formats");
        let dir = media_pipeline::scratch_dir("file-convert", "all-formats");
        let src_mp4 = make_sample_mp4(&dir, "input.mp4");

        // 1. MP4 -> MKV (lossless)
        let mkv_out = dir.join("out.mkv");
        let mut req = ConvertRequest::new(src_mp4.clone(), mkv_out.clone());
        req.lossless = true;
        convert_file(&req, |_| Ok(())).expect("MP4 -> MKV lossless");
        let mkv_prof = profile::profile(&mkv_out).unwrap();
        assert_eq!((mkv_prof.width, mkv_prof.height), (64, 48));
        assert_eq!(mkv_prof.video, "h264");
        assert_eq!(mkv_prof.audio, "ac3");

        // 2. MKV -> MP4 (lossless)
        let mp4_roundtrip = dir.join("roundtrip.mp4");
        let mut req2 = ConvertRequest::new(mkv_out.clone(), mp4_roundtrip.clone());
        req2.lossless = true;
        convert_file(&req2, |_| Ok(())).expect("MKV -> MP4 lossless");
        assert_eq!(media_pipeline::analysis::count_pictures(&mp4_roundtrip).unwrap(), 4);

        // 3. MKV -> MOV (lossless QuickTime container)
        let mov_out = dir.join("out.mov");
        let mut req_mov = ConvertRequest::new(mkv_out.clone(), mov_out.clone());
        req_mov.lossless = true;
        convert_file(&req_mov, |_| Ok(())).expect("MKV -> MOV lossless");
        assert_eq!(media_pipeline::analysis::count_pictures(&mov_out).unwrap(), 4);

        // 4. MKV -> WAV (pure-Rust AC-3 -> 16-bit PCM RIFF WAVE)
        let wav_out = dir.join("out.wav");
        convert_file(&ConvertRequest::new(mkv_out.clone(), wav_out.clone()), |_| Ok(()))
            .expect("MKV -> WAV");
        let (wsr, wch, wbps, wpcm) = read_wav(&wav_out).unwrap();
        assert_eq!((wsr, wch, wbps), (48_000, 2, 16));
        assert!(!wpcm.is_empty());

        // 5. MKV -> FLAC (compressed RFC 9639 lossless FLAC with MD5 + decode verification)
        let flac_out = dir.join("out.flac");
        convert_file(&ConvertRequest::new(mkv_out.clone(), flac_out.clone()), |_| Ok(()))
            .expect("MKV -> FLAC");
        let (fsr, fch, fbps, fpcm) = decode_flac(&fs::read(&flac_out).unwrap()).unwrap();
        assert_eq!((fsr, fch, fbps), (48_000, 2, 16));
        assert_eq!(fpcm, wpcm, "FLAC and WAV extracted from the same track must be bit-exact identical");

        // 6. Multi-track selection: extract track 2 (English Commentary) vs track 1 (Spanish Main)
        let ac3_t0 = dir.join("track0.ac3");
        let ac3_t1 = dir.join("track1.ac3");
        let mut r0 = ConvertRequest::new(src_mp4.clone(), ac3_t0.clone());
        r0.audio_track = Some(0);
        let mut r1 = ConvertRequest::new(src_mp4.clone(), ac3_t1.clone());
        r1.audio_track = Some(1);
        convert_file(&r0, |_| Ok(())).expect("Track 0 AC-3");
        convert_file(&r1, |_| Ok(())).expect("Track 1 AC-3");
        let b0 = fs::read(&ac3_t0).unwrap();
        let b1 = fs::read(&ac3_t1).unwrap();
        assert_eq!(&b0[0..2], &[0x0B, 0x77]);
        assert_eq!(&b1[0..2], &[0x0B, 0x77]);
        assert_ne!(b0, b1, "Track 0 (Main) and Track 1 (Commentary) must differ");

        // 7. MKV -> M4A (pure-Rust AC-3 -> AAC-LC)
        let m4a_out = dir.join("out.m4a");
        convert_file(&ConvertRequest::new(mkv_out.clone(), m4a_out.clone()), |_| Ok(()))
            .expect("MKV -> M4A");
        let m4a_tracks = mp4::read_tracks(&m4a_out).unwrap();
        assert!(m4a_tracks.iter().any(|t| t.is_audio() && t.codec == "mp4a"));

        // 8. MKV -> upscaled 96p MP4 (explicit fast mode so unit test stays fast & NPU-free!)
        let up_mp4 = dir.join("upscaled.mp4");
        let mut req_up = ConvertRequest::new(mkv_out.clone(), up_mp4.clone());
        req_up.height = 96;
        req_up.upscale_mode = Some("fast".into());
        convert_file(&req_up, |_| Ok(())).expect("MKV -> 96p upscaled MP4");
        let up_prof = profile::profile(&up_mp4).unwrap();
        assert_eq!(up_prof.height, 96);
        assert_eq!(media_pipeline::analysis::count_pictures(&up_mp4).unwrap(), 4);

        // 9. Batch folder conversion: convert folder of clips to compressed FLAC
        let batch_in = dir.join("batch_in");
        let batch_out = dir.join("batch_out");
        fs::create_dir_all(&batch_in).unwrap();
        fs::copy(&src_mp4, batch_in.join("clip_a.mp4")).unwrap();
        fs::copy(&mkv_out, batch_in.join("clip_b.mkv")).unwrap();
        let tmpl = ConvertRequest::new(PathBuf::new(), PathBuf::new());
        let report = convert_batch(&batch_in, &batch_out, TargetFormat::Flac, &tmpl, |_, _| Ok(()))
            .expect("batch folder convert");
        assert_eq!(report.converted, 2);
        assert_eq!(report.failed, 0);
        assert!(batch_out.join("clip_a.flac").is_file());
        assert!(batch_out.join("clip_b.flac").is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn chapters_roundtrip_mp4_mkv_and_chapter_split_flac_tags_and_srt_and_audio_restore_e2e() {
        let dir = media_pipeline::scratch_dir("file-convert", "chapters-tags-restore");
        let ch_mp4 = dir.join("concert.mp4");
        let chapters = vec![
            media_pipeline::types::MarkerSpan {
                start_ms: 0,
                end_ms: 60,
                kind: media_pipeline::types::MarkerKind::Chapter,
                label: "Overture".into(),
            },
            media_pipeline::types::MarkerSpan {
                start_ms: 60,
                end_ms: 128,
                kind: media_pipeline::types::MarkerKind::Chapter,
                label: "Finale".into(),
            },
        ];
        let mut enc = RealH264Encoder::with_config(H264EncoderConfig::new(64, 48, 24, 500));
        let mut writer = mp4::Mp4Writer::create(
            &ch_mp4,
            64,
            48,
            24,
            &media_pipeline::metadata::playback_tags(&media_pipeline::MediaTags {
                title: "Live Concert".into(),
                ..Default::default()
            }),
            &chapters,
        )
        .unwrap();
        writer.set_video_config(enc.avcc_record());
        let aidx = writer.add_audio(mp4::AudioTrackSpec::ac3("Main", *b"eng", 48_000, 2));
        let topo = media_pipeline::compute::ComputeTopology::discover(
            media_pipeline::types::MemoryPolicy::Standard,
            false,
        );
        let ac3_frames = ac3::split_syncframes(&ac3::generate_ac3_stream(4, ac3::Ac3Role::Main)).frames;
        for i in 0..4u64 {
            let y = vec![(80 + i * 15) as u8; 64 * 48];
            let c = vec![128u8; 64 * 48 / 4];
            let (s, _) = enc.encode_yuv420p(&topo, &y, &c, &c, i * 41_667, i == 0);
            writer.write_video_sample(&s.avcc_sample, s.keyframe).unwrap();
            if let Some(af) = ac3_frames.get(i as usize) {
                writer.set_audio_frame_samples(aidx, 1536);
                writer.write_audio_sample(aidx, af).unwrap();
            }
        }
        writer.finish().unwrap();

        // 1. Bidirectional Chapters: MP4 -> MKV -> MP4 preserves exact chapter names & timestamps!
        let ch_mkv = dir.join("concert.mkv");
        let mut req_mkv = ConvertRequest::new(ch_mp4.clone(), ch_mkv.clone());
        req_mkv.lossless = true;
        convert_file(&req_mkv, |_| Ok(())).expect("MP4 -> MKV chapters");
        let demuxed = mkv::read_mkv_media(&ch_mkv).expect("demux MKV chapters");
        assert_eq!(demuxed.chapters.len(), 2);
        assert_eq!(demuxed.chapters[0].label, "Overture");
        assert_eq!(demuxed.chapters[1].label, "Finale");
        assert_eq!(demuxed.chapters[1].start_ms, 60);

        let ch_mp4_rt = dir.join("concert_rt.mp4");
        let mut req_rt = ConvertRequest::new(ch_mkv.clone(), ch_mp4_rt.clone());
        req_rt.lossless = true;
        convert_file(&req_rt, |_| Ok(())).expect("MKV -> MP4 chapters");
        let rt_chapters = mp4::read_chapters(&ch_mp4_rt).expect("read MP4 chapters");
        assert_eq!(rt_chapters.len(), 2);
        assert_eq!(rt_chapters[0].label, "Overture");
        assert_eq!(rt_chapters[1].label, "Finale");

        // 2. Chapter-Split 24-bit FLAC Album Export with VORBIS_COMMENT metadata!
        let album_out = dir.join("album.flac");
        let mut req_split = ConvertRequest::new(ch_mkv.clone(), album_out);
        req_split.split_chapters = true;
        req_split.bit_depth = 24;
        req_split.tags = AudioTags {
            artist: "Orchestra".into(),
            album: "Live Concert".into(),
            year: "2026".into(),
            ..Default::default()
        };
        let split_msg = convert_file(&req_split, |_| Ok(())).expect("chapter split FLAC");
        assert!(split_msg.contains("Split 2 chapter track(s)"), "{split_msg}");
        let t1 = dir.join("album").join("01 - Overture.flac");
        let t2 = dir.join("album").join("02 - Finale.flac");
        assert!(t1.is_file() && t2.is_file());
        let t1_bytes = fs::read(&t1).unwrap();
        assert!(t1_bytes.windows(14).any(|w| w == b"TITLE=Overture"));
        assert!(!t1_bytes.windows(12).any(|w| w == b"Disc Library"));
        assert!(t1_bytes.windows(16).any(|w| w == b"ARTIST=Orchestra"));
        let (_, _, bps1, dec1) = decode_flac(&t1_bytes).expect("decode tagged 24-bit FLAC");
        assert_eq!(bps1, 24);
        assert!(!dec1.is_empty());

        // 3. 5-Stage Pure-Rust Audio Restoration (Vinyl/Tape click + hum + Wiener denoise) + WAV LIST/INFO!
        let noisy_wav = dir.join("noisy_vinyl.wav");
        let sr = 48_000u32;
        let frames = 24_000usize;
        let mut noisy = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f64 / f64::from(sr);
            let mut s = 0.25 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                + 0.08 * (2.0 * std::f64::consts::PI * 60.0 * t).sin();
            if i == 8000 || i == 16000 {
                s = 0.95; // vinyl click impulse
            }
            let v = (s * 32_767.0).round() as i32;
            noisy.push(v);
            noisy.push(v);
        }
        write_wav(&noisy_wav, sr, 2, 16, &noisy).unwrap();
        let clean_wav = dir.join("restored.wav");
        let mut req_rest = ConvertRequest::new(noisy_wav, clean_wav.clone());
        req_rest.audio_restore = AudioRestorePreset::VinylTape;
        req_rest.loudness_lufs = Some(-16.0);
        req_rest.tags.title = "Restored Master".into();
        let rest_msg = convert_file(&req_rest, |_| Ok(())).expect("5-stage audio restore");
        assert!(rest_msg.contains("Restored"), "{rest_msg}");
        assert!(rest_msg.contains("EBU R128"), "{rest_msg}");
        let raw_clean = fs::read(&clean_wav).unwrap();
        assert!(raw_clean.windows(4).any(|w| w == b"INFO"));
        assert!(raw_clean.windows(15).any(|w| w == b"Restored Master"));

        // 4. Embedded Matroska S_TEXT/UTF8 -> SRT subtitle extraction!
        let sub_mkv = dir.join("subtitled.mkv");
        let specs = vec![
            mkv::MkvTrackSpec {
                track_number: 1,
                codec_id: "V_MPEG4/ISO/AVC".into(),
                codec_private: enc.avcc_record(),
                language: *b"und",
                name: "Video".into(),
                default_track: true,
                kind: mkv::MkvTrackKind::Video {
                    width: 64,
                    height: 48,
                    default_duration_ns: 41_666_666,
                    colour: profile::Colour::default(),
                    bits_per_channel: 8,
                },
            },
            mkv::MkvTrackSpec {
                track_number: 2,
                codec_id: "S_TEXT/UTF8".into(),
                codec_private: Vec::new(),
                language: *b"eng",
                name: "English".into(),
                default_track: true,
                kind: mkv::MkvTrackKind::Subtitle,
            },
        ];
        let mut mw = mkv::MkvWriter::create(&sub_mkv, "Sub Test", &specs).unwrap();
        mw.write_block(1, 0, true, &[0, 0, 0, 2, 0x65, 0x88]).unwrap();
        mw.write_block(2, 1_500, true, b"Hello pure-Rust subtitles!").unwrap();
        mw.finish(Some(5_000)).unwrap();

        let srt_out = dir.join("subs.srt");
        let srt_msg = convert_file(&ConvertRequest::new(sub_mkv, srt_out.clone()), |_| Ok(()))
            .expect("MKV -> SRT");
        assert!(srt_msg.contains("1 cue(s)"), "{srt_msg}");
        let srt_txt = fs::read_to_string(&srt_out).unwrap();
        assert!(srt_txt.contains("00:00:01,500 -->"), "{srt_txt}");
        assert!(srt_txt.contains("Hello pure-Rust subtitles!"), "{srt_txt}");

        let _ = fs::remove_dir_all(&dir);
    }
}
