//! Reading the source and writing the finished export for the timecode
//! burn-in.
//!
//! The source is decoded by the product's own decoders and the export is
//! written by the product's own encoders, so nothing outside the program is
//! called and the finished file holds only what a player needs.
//!
//! Video burning streams one presentation picture at a time (retaining only
//! the codec's bounded reorder window) and passes AAC audio packets through
//! one sample at a time without decoding entire tracks into RAM. High-bit-depth
//! sources (10/12/16-bit HEVC, ProRes, PNG, PPM) retain full 16-bit precision
//! end to end, and finished files are published atomically without overwriting.

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::media_pipeline::{
    self,
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Track, Mp4TrackSummary, Mp4Writer},
    prores, MediaTags,
};
use crate::screen_capture::studio::recorder::LiveVideoEncoder;

use super::render::{reserve_memory, try_zeroed_vec, AccountedVec, MemoryLease, Picture};
use super::{FrameRate, Settings, VideoCodecChoice, VideoRateControl, DEFAULT_QUALITY, R};

/// What a finished export carries.
pub struct BurnOutcome {
    /// The container the export was written in.
    pub format: &'static str,
    /// The video codec written into the container (`"h264"`, `"prores"`, or `"png"`).
    pub codec: &'static str,
    /// Effective rate-control mode executed (`"crf"`, `"cqp"`, `"vbr"`, `"cbr"`, `"intra"`, or `"lossless"`).
    pub rate_control: &'static str,
    /// Effective target or capped bitrate in kbps when configured or bitrate-driven.
    pub bitrate_kbps: Option<u32>,
    /// Effective CRF/CQP quality level when quality-driven (`0..=51`).
    pub quality: Option<u8>,
    /// Effective keyframe interval (GOP) in frames (`1` for intra-only codecs).
    pub gop: u32,
    /// The preserved bit depth of the output video (8, 10, 12, or 16).
    pub bit_depth: u8,
    /// The width of the export in pixels.
    pub width: u32,
    /// The height of the export in pixels.
    pub height: u32,
    /// The pictures the export holds.
    pub frames: u64,
    /// The clock reading the first picture carries.
    pub first_timecode: String,
    /// The clock reading the last picture carries.
    pub last_timecode: String,
    /// The sound tracks the export carries.
    pub audio_tracks: usize,
    /// Whether hardware acceleration actually executed video encoding.
    pub accelerators_enabled: bool,
    /// Whether the active user scheduling policy permitted hardware accelerators.
    pub accelerators_policy_enabled: bool,
    /// Whether a hardware encoder actually produced the output stream.
    pub hardware_accelerated: bool,
    /// Actual execution device reported by the encoder receipt (e.g. `"cpu:0"`,
    /// `"gpu:nvenc"`, `"gpu:vaapi"`, `"gpu:vulkan_video"`, `"gpu:media_foundation"`).
    pub execution_device: String,
    /// Actual encoder engine reported by the encoder receipt.
    pub execution_engine: String,
    /// True when policy enabled accelerators and encoding fell back to CPU.
    pub fallback_used: bool,
    /// Truthful reason why CPU fallback was used when `fallback_used` is true.
    pub fallback_reason: Option<String>,
}

/// The file extension of a path, in lower case.
pub fn extension(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|text| text.to_str())
        .map(|text| text.to_ascii_lowercase())
}

/// Whether a path names a picture the burn-in can read.
pub fn is_picture_path(path: &Path) -> bool {
    matches!(
        extension(path).as_deref(),
        Some("png" | "jpg" | "jpeg" | "bmp" | "ppm")
    )
}

/// The rate a video track runs at, inspected in O(1) memory directly from disk.
pub fn source_frame_rate(path: &Path) -> R<FrameRate> {
    let tracks = mp4::inspect_tracks_streaming(path)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or_else(|| format!("The source at {} carries no video track", path.display()))?;
    summary_frame_rate(video)
}

/// The rate a video track runs at, taken from the clock of the track and
/// reduced to lowest terms (e.g. `90000/3003` -> `30000/1001`, `1000/40` -> `25/1`).
fn summary_frame_rate(video: &Mp4TrackSummary) -> R<FrameRate> {
    let timescale = video.timescale.max(1);
    let delta = if video.first_nonzero_delta > 0 {
        video.first_nonzero_delta
    } else {
        video.sample_delta
    };
    if delta == 0 {
        return Err("The video track of the source has no frame length".into());
    }
    Ok(FrameRate::new(timescale, delta)?.reduced())
}

/// Reads a still picture into a full 16-bit `Picture` without narrowing its
/// source bit depth, using fallible allocation and the active memory budget.
pub fn read_picture(path: &Path, yolo: bool) -> R<Picture> {
    let meta = std::fs::metadata(path).map_err(|error| {
        format!(
            "The source picture at {} could not be read: {error}",
            path.display()
        )
    })?;
    if meta.is_dir() {
        return Err(format!(
            "The source picture at {} names a directory",
            path.display()
        ));
    }
    let file_len = meta.len();
    let mut read_lease = reserve_memory(file_len, yolo)?;
    let byte_cap = usize::try_from(file_len).map_err(|_| {
        format!(
            "The source picture at {} exceeds host address space",
            path.display()
        )
    })?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(byte_cap).map_err(|error| {
        format!(
            "Could not allocate buffer to read {}: {error}",
            path.display()
        )
    })?;
    let mut file = std::fs::File::open(path).map_err(|error| {
        format!(
            "The source picture at {} could not be read: {error}",
            path.display()
        )
    })?;
    file.read_to_end(&mut bytes).map_err(|error| {
        format!(
            "The source picture at {} could not be read: {error}",
            path.display()
        )
    })?;
    read_lease.resize("timecode_slate:picture_read", bytes.capacity() as u64, yolo)?;

    let (frame, _format) = crate::color_scopes::decode_still_picture(path, &bytes, true)?;
    drop(bytes);
    drop(read_lease);

    let width = u32::try_from(frame.width).map_err(|_| "Source picture width exceeds 32 bits")?;
    let height =
        u32::try_from(frame.height).map_err(|_| "Source picture height exceeds 32 bits")?;
    let has_alpha = frame.alpha.is_some();
    let mut picture = Picture::allocate(width, height, frame.depth, has_alpha, yolo)?;
    for (index, pixel) in picture.rgb.chunks_exact_mut(3).enumerate() {
        pixel[0] = frame.red[index];
        pixel[1] = frame.green[index];
        pixel[2] = frame.blue[index];
    }
    if let (Some(dst_alpha), Some(src_alpha)) = (picture.alpha.as_mut(), frame.alpha.as_ref()) {
        dst_alpha.copy_from_slice(src_alpha);
    }
    picture.primaries = frame.primaries;
    picture.transfer = frame.transfer;
    picture.matrix = frame.matrix;
    Ok(picture)
}

/// Writes bytes beside their destination and publishes atomically without
/// overwriting any existing file.
fn write_bytes(path: &Path, bytes: &[u8]) -> R<()> {
    let mut nonce = [0u8; 16];
    getrandom::fill(&mut nonce).map_err(|error| format!("Cannot allocate a name: {error}"))?;
    let temporary = path.with_file_name(format!(
        ".timecode-slate-{:032x}.part",
        u128::from_ne_bytes(nonce)
    ));
    let guard = StagedFile(temporary.clone());
    {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|error| format!("Cannot write {}: {error}", temporary.display()))?;
        file.write_all(bytes)
            .map_err(|error| format!("Cannot write {}: {error}", temporary.display()))?;
        file.sync_all()
            .map_err(|error| format!("Cannot sync {}: {error}", temporary.display()))?;
    }
    crate::queue::publish(&temporary, path).map_err(|error| {
        format!(
            "Cannot publish {} without overwriting: {error}",
            path.display()
        )
    })?;
    drop(guard);
    verify_published_file(path)?;
    Ok(())
}

/// Verifies that `path` exists as a non-empty regular file after publication.
fn verify_published_file(path: &Path) -> R<()> {
    let meta = std::fs::metadata(path).map_err(|error| {
        format!(
            "Published output {} is missing or unreadable: {error}",
            path.display()
        )
    })?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(format!(
            "Published output {} is not a non-empty file",
            path.display()
        ));
    }
    Ok(())
}

/// Converts a `Picture` into a `color_scopes::Frame` using fallible allocation
/// and preserving full 16-bit precision, depth, optional alpha, and colour tags.
fn picture_to_frame(
    picture: &Picture,
    include_alpha: bool,
    yolo: bool,
) -> R<(crate::color_scopes::Frame, MemoryLease)> {
    let count = (picture.width as usize)
        .checked_mul(picture.height as usize)
        .ok_or("Picture dimensions overflow")?;
    let channels = if include_alpha { 4u64 } else { 3u64 };
    let plane_bytes = (count as u64)
        .checked_mul(channels)
        .and_then(|n| n.checked_mul(std::mem::size_of::<u16>() as u64))
        .ok_or("Picture plane byte count overflows")?;
    let mut lease = reserve_memory(plane_bytes, yolo)?;
    let mut red = try_zeroed_vec(count, 0u16, "red output plane")?;
    let mut green = try_zeroed_vec(count, 0u16, "green output plane")?;
    let mut blue = try_zeroed_vec(count, 0u16, "blue output plane")?;
    for (index, pixel) in picture.rgb.chunks_exact(3).enumerate() {
        red[index] = pixel[0];
        green[index] = pixel[1];
        blue[index] = pixel[2];
    }
    let alpha = if include_alpha {
        let mut a = try_zeroed_vec(count, u16::MAX, "alpha output plane")?;
        if let Some(src_alpha) = picture.alpha.as_ref() {
            a.copy_from_slice(src_alpha);
        }
        Some(a)
    } else {
        None
    };
    let live_samples = (red.capacity() as u64)
        .checked_add(green.capacity() as u64)
        .and_then(|n| n.checked_add(blue.capacity() as u64))
        .and_then(|n| n.checked_add(alpha.as_ref().map_or(0, |a| a.capacity() as u64)))
        .ok_or("Picture live plane sample count overflows")?;
    let live_bytes = live_samples
        .checked_mul(std::mem::size_of::<u16>() as u64)
        .ok_or("Picture live plane byte count overflows")?;
    lease.resize("timecode_slate:frame", live_bytes, yolo)?;
    let frame = crate::color_scopes::Frame {
        width: picture.width as usize,
        height: picture.height as usize,
        red,
        green,
        blue,
        depth: picture.depth,
        alpha,
        primaries: picture.primaries,
        transfer: picture.transfer,
        matrix: picture.matrix,
    };
    Ok((frame, lease))
}

/// Writes a picture preserving `picture.depth` (8-bit or 16-bit for
/// 10/12/16-bit sources) and returns the format it was written in.
pub fn write_picture(
    path: &Path,
    picture: &Picture,
    transparent: bool,
    yolo: bool,
) -> R<&'static str> {
    let format = match extension(path).as_deref() {
        Some("png") => "png",
        Some("ppm") => "ppm",
        Some(other) => {
            return Err(format!(
                "The output at {} has unsupported extension '.{other}'; a picture export needs a .png or .ppm output path",
                path.display()
            ))
        }
        None => {
            return Err(format!(
                "The output at {} has no file extension; a picture export needs a .png or .ppm output path",
                path.display()
            ))
        }
    };
    let include_alpha = format == "png" && (transparent || picture.alpha.is_some());
    let (frame, _lease) = picture_to_frame(picture, include_alpha, yolo)?;
    let bytes = match format {
        "png" => crate::color_scopes::media::encode_png(&frame)?,
        _ => crate::color_scopes::media::encode_ppm(&frame)?,
    };
    write_bytes(path, &bytes)?;
    Ok(format)
}

/// Resolves colour metadata `(primaries, transfer, matrix, full_range)` from
/// bitstream VUI tags, container `colr` tags, and picture dimensions.
fn resolve_colour(
    width: u32,
    height: u32,
    vui: (Option<u16>, Option<u16>, Option<u16>, Option<bool>),
    container: Option<(u16, u16, u16, Option<bool>)>,
) -> (Option<u16>, Option<u16>, u16, bool) {
    let pick = |a: Option<u16>, b: Option<u16>| a.filter(|&v| v != 2).or(b.filter(|&v| v != 2));
    let c_p = container.map(|c| c.0);
    let c_t = container.map(|c| c.1);
    let c_m = container.map(|c| c.2);
    let c_f = container.and_then(|c| c.3);
    let primaries = pick(vui.0, c_p);
    let transfer = pick(vui.1, c_t);
    let matrix = pick(vui.2, c_m)
        .filter(|&m| m != 0 || matches!(vui.2, Some(0)) || matches!(c_m, Some(0)))
        .unwrap_or_else(|| {
            if primaries == Some(9) {
                9
            } else if width >= 1280 || height >= 720 {
                1
            } else {
                6
            }
        });
    let full_range = vui.3.or(c_f).unwrap_or(false);
    (primaries, transfer, matrix, full_range)
}

/// Extracts the bit depth declared in an HEVC `hvcC` configuration record.
fn hevc_bit_depth(hvcc: &[u8]) -> u8 {
    match crate::hevc_av1::parse_hvcc(hvcc) {
        Ok(cfg) => cfg.bit_depth_luma.max(cfg.bit_depth_chroma).clamp(8, 16),
        Err(_) => 8,
    }
}

/// Peeks the PNG IHDR bit depth of the first sample in a `png ` track.
fn peek_png_track_depth(source: &Path, video: &Mp4Track) -> R<u8> {
    let mut file = std::fs::File::open(source)
        .map_err(|error| format!("Cannot read {}: {error}", source.display()))?;
    let sample = mp4::read_sample(&mut file, video, 0)?;
    if sample.len() >= 25 && &sample[0..8] == b"\x89PNG\r\n\x1a\n" && &sample[12..16] == b"IHDR" {
        Ok(sample[24].clamp(8, 16))
    } else {
        Ok(8)
    }
}

/// The decoder that reads the source video.
enum Source {
    /// An H.264 / AVC stream (8-bit).
    Avc(BaselineH264Decoder),
    /// An H.265 / HEVC stream (8-bit Main or 10/12-bit Main 10).
    Hevc(crate::legacy_footage::hevc::dec::HvccStreamDecoder),
    /// A 10-bit 4:2:2 SMPTE RDD 36 ProRes stream.
    ProRes,
    /// A QuickTime lossless PNG stream (8-bit or 16-bit).
    Png,
}

/// The output video encoder.
enum VideoEncoder {
    /// Hardware H.264 / AVC encoder (Media Foundation, NVENC, Vulkan Video, or VA-API).
    HardwareAvc {
        encoder: Box<LiveVideoEncoder>,
        pixel_buf: Vec<u8>,
        pixel_lease: MemoryLease,
        fps: u32,
        written_samples: u64,
        got_config: bool,
        device_id: &'static str,
        engine_label: String,
    },
    /// 8-bit pure-Rust multicore CPU H.264 / AVC encoder.
    Avc(Box<RealH264Encoder>),
    /// 10-bit 4:2:2 pure-Rust multicore CPU ProRes HQ (`apch`) encoder.
    ProRes(Box<prores::ProResEncoder>),
    /// Lossless QuickTime PNG (`png `) CPU encoder (8-bit or 16-bit).
    LosslessPng,
}

/// Measured execution receipt captured from the actual encoder run.
struct ActualEncoderReceipt {
    device_id: String,
    engine: String,
    hardware_accelerated: bool,
}

enum BurnAttemptError {
    HardwareFallback(String),
    Fatal(String),
}

impl From<String> for BurnAttemptError {
    fn from(message: String) -> Self {
        Self::Fatal(message)
    }
}

impl From<&str> for BurnAttemptError {
    fn from(message: &str) -> Self {
        Self::Fatal(message.to_string())
    }
}

/// Resolves whether hardware accelerators are enabled under the user's active
/// scheduling configuration (CLI `--accelerator` / `--cpu`, environment
/// `DISC_SOFTWARE` / `DISC_LIBRARY_DISABLE_ACCELERATORS`, persisted
/// `adv.accelerator`, `enc.force_software`, and `enc.device`).
///
/// Enabled by default (R20) unless the user explicitly disables accelerators.
pub(crate) fn accelerators_enabled_by_policy() -> bool {
    let extra = crate::overrides::load_extra_settings();
    if crate::overrides::resolve_force_software(&extra).value {
        return false;
    }
    if std::env::var("DISC_LIBRARY_DISABLE_ACCELERATORS")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
    {
        return false;
    }
    if let Some((_, value)) = crate::overrides::get_cli_override("accelerator") {
        return !value.trim().eq_ignore_ascii_case("cpu");
    }
    if !crate::overrides::accelerators_enabled() {
        return false;
    }
    if let Ok(settings) = crate::engine_cli::runtime_settings() {
        if settings.get_bool("enc.force_software").unwrap_or(false) {
            return false;
        }
        if let Ok((val, origin)) = settings.get_with_origin("enc.device") {
            if origin != disc_library::settings_registry::Origin::BuiltInDefault {
                return !val
                    .as_text()
                    .is_some_and(|dev| dev.trim().eq_ignore_ascii_case("cpu"));
            }
        }
    }
    if crate::queue_device::saved_device_is_cpu(&crate::queue::home()) {
        return false;
    }
    true
}

/// Converts media-clock `ticks` at `timescale` into rounded milliseconds.
fn ticks_to_milliseconds(ticks: u128, timescale: u32) -> u64 {
    let scale = u128::from(timescale.max(1));
    ((ticks.saturating_mul(1000) + scale / 2) / scale).min(u128::from(u64::MAX)) as u64
}

/// A file that is removed when the export is not published.
struct StagedFile(PathBuf);

impl Drop for StagedFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Reads the source video and writes the export with the overlays burned in,
/// streaming one presentation picture and one audio packet at a time.
///
/// The slate is written before the program and the sound is held back by the
/// length of the slate, so the sound and the picture stay together. High-bit-
/// depth sources preserve their precision end to end via 16-bit QuickTime PNG
/// output in `.mov`, and finished exports are verified and published atomically.
pub fn burn_video(
    settings: &Settings,
    source: &Path,
    source_rate: &FrameRate,
    rate: &FrameRate,
) -> R<BurnOutcome> {
    let policy_allows_accel = accelerators_enabled_by_policy();
    match burn_video_attempt(
        settings,
        source,
        source_rate,
        rate,
        policy_allows_accel,
        policy_allows_accel,
        None,
    ) {
        Ok(outcome) => Ok(outcome),
        Err(BurnAttemptError::HardwareFallback(reason)) => burn_video_attempt(
            settings,
            source,
            source_rate,
            rate,
            policy_allows_accel,
            false,
            Some(reason),
        )
        .map_err(|err| match err {
            BurnAttemptError::Fatal(msg) | BurnAttemptError::HardwareFallback(msg) => msg,
        }),
        Err(BurnAttemptError::Fatal(msg)) => Err(msg),
    }
}

#[allow(clippy::too_many_arguments)]
fn burn_video_attempt(
    settings: &Settings,
    source: &Path,
    source_rate: &FrameRate,
    rate: &FrameRate,
    policy_allows_accel: bool,
    try_hardware: bool,
    prior_fallback_reason: Option<String>,
) -> Result<BurnOutcome, BurnAttemptError> {
    let container = match extension(&settings.output).as_deref() {
        Some("mp4") => "mp4",
        Some("mov") => "mov",
        Some(other) => {
            return Err(format!(
                "The output at {} has unsupported extension '.{other}'; a video export needs a .mp4 or .mov output path",
                settings.output.display()
            )
            .into())
        }
        None => {
            return Err(format!(
                "The output at {} has no file extension; a video export needs a .mp4 or .mov output path",
                settings.output.display()
            )
            .into())
        }
    };

    let first_frame = settings.first_frame(rate)?;

    // Account for all source per-sample metadata against the active R16 memory
    // budget (uncapped in YOLO mode) while the parsed track tables stay live.
    let tracks = mp4::read_tracks_budgeted(source, settings.yolo)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or_else(|| format!("The source at {} carries no video track", source.display()))?;
    let width = video.width;
    let height = video.height;
    if width == 0 || height == 0 {
        return Err("The video track of the source has no size".into());
    }
    if width > u32::from(u16::MAX) || height > u32::from(u16::MAX) {
        return Err(format!(
            "The video track dimensions {}x{} exceed MP4/MOV container limits",
            width, height
        )
        .into());
    }
    let frame_count = video.sample_durations.len();
    if frame_count == 0 {
        return Err("The video track of the source carries no pictures".into());
    }
    if video.sizes.len() != frame_count {
        return Err(format!(
            "The video track sample table is inconsistent ({} sample sizes for {} sample durations)",
            video.sizes.len(),
            frame_count
        )
        .into());
    }
    let media_timescale = video.timescale;
    if media_timescale == 0 {
        return Err("The video track of the source has no media timescale".into());
    }
    let default_delta = video
        .sample_durations
        .iter()
        .copied()
        .find(|&duration| duration > 0)
        .unwrap_or(video.sample_delta);
    if default_delta == 0 {
        return Err("The video track of the source has no frame length".into());
    }

    let (mut decoder, source_depth) = match video.codec.as_str() {
        "avc1" | "avc3" => (
            Source::Avc(BaselineH264Decoder::from_avcc(&video.avcc_record)?),
            8u8,
        ),
        "hvc1" | "hev1" => {
            let depth = hevc_bit_depth(&video.avcc_record);
            (
                Source::Hevc(
                    crate::legacy_footage::hevc::dec::HvccStreamDecoder::from_hvcc(
                        &video.avcc_record,
                    )?,
                ),
                depth,
            )
        }
        "apch" | "apcn" | "apcs" | "apco" | "ap4h" | "ap4x" => (Source::ProRes, 10u8),
        "png " => (Source::Png, peek_png_track_depth(source, video)?),
        other => {
            return Err(format!(
                "The source video is coded as {other:?}, which the burn-in cannot read; it reads H.264, H.265, ProRes and QuickTime PNG video"
            )
            .into())
        }
    };

    let requested_depth = settings.resolved_depth(Some(source_depth));
    let resolved_codec = match settings.codec {
        VideoCodecChoice::Auto => {
            if requested_depth > 8 {
                VideoCodecChoice::Png
            } else {
                VideoCodecChoice::H264
            }
        }
        explicit => explicit,
    };
    let output_depth = match resolved_codec {
        VideoCodecChoice::H264 => {
            if requested_depth > 8 {
                return Err(format!(
                    "H.264 encoding supports 8-bit video only (resolved {requested_depth}-bit); set output_depth to 8 or choose codec \"prores\" or \"png\""
                )
                .into());
            }
            if width % 2 != 0 || height % 2 != 0 {
                return Err(format!(
                    "The video track of the source is {} by {}, which is not an even size for H.264 4:2:0 encoding",
                    width, height
                )
                .into());
            }
            8
        }
        VideoCodecChoice::ProRes
        | VideoCodecChoice::ProRes4444
        | VideoCodecChoice::ProRes4444Xq => {
            let profile_label = match resolved_codec {
                VideoCodecChoice::ProRes4444 => "4444",
                VideoCodecChoice::ProRes4444Xq => "4444 XQ",
                _ => "422 HQ",
            };
            if container != "mov" {
                return Err(
                    "ProRes video requires a .mov output path; choose a .mov output path or use codec \"h264\""
                        .into(),
                );
            }
            if let Some(explicit_depth @ (12 | 16)) = settings.output_depth {
                return Err(format!(
                    "ProRes {profile_label} encodes 10-bit video and cannot preserve {explicit_depth}-bit output_depth; set output_depth to 10 or \"source\", or use codec \"png\""
                )
                .into());
            }
            if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
                return Err(format!(
                    "ProRes encoding requires even dimensions of at least 16x16 (got {width}x{height})"
                )
                .into());
            }
            10
        }
        VideoCodecChoice::Png => {
            if container != "mov" {
                return Err(if settings.codec == VideoCodecChoice::Auto {
                    format!(
                        "Preserving {requested_depth}-bit video precision requires a .mov output path (H.264 .mp4 output supports 8-bit only); choose a .mov output path or set output_depth to 8"
                    )
                } else {
                    "QuickTime PNG video requires a .mov output path; choose a .mov output path or use codec \"h264\""
                        .to_string()
                }
                .into());
            }
            requested_depth
        }
        VideoCodecChoice::Auto => unreachable!(),
    };

    // Validate audio tracks up front without decoding whole audio streams into RAM.
    let audio_tracks: Vec<&Mp4Track> = tracks.iter().filter(|track| track.is_audio()).collect();
    for track in &audio_tracks {
        match track.codec.as_str() {
            "mp4a" => {
                if track.aac_config().is_empty() {
                    return Err(
                        "The source AAC sound track is missing its AudioSpecificConfig".into(),
                    );
                }
            }
            "ac-3" => {}
            "alac" => {
                if track.alac_cookie.is_empty() {
                    return Err("The source ALAC sound track is missing its magic cookie".into());
                }
            }
            other => {
                return Err(format!(
                    "The source sound is coded as {other:?}, which the burn-in cannot carry; it carries AAC, AC-3 and ALAC sound"
                )
                .into());
            }
        }
    }

    let mut topology = media_pipeline::active_topology(policy_allows_accel);
    topology.default_workers = settings.effective_workers();
    if settings.yolo {
        topology.memory.policy = media_pipeline::types::MemoryPolicy::Yolo;
    }

    // Reserve bounded per-frame decode/encode working set (independent of total
    // frame count). In YOLO mode software caps are lifted while fallible
    // allocations still protect against actual OOM.
    let pixels = u64::from(width) * u64::from(height);
    let working_bytes = pixels
        .checked_mul(if matches!(decoder, Source::Hevc(_)) {
            96
        } else {
            48
        })
        .ok_or("Video working-set byte count overflows")?;
    let _working_lease = reserve_memory(working_bytes, settings.yolo)?;

    let initial_vui = match &decoder {
        Source::Avc(avc) => (
            avc.vui_primaries().map(u16::from),
            avc.vui_transfer().map(u16::from),
            avc.vui_matrix_coefficients().map(u16::from),
            avc.vui_full_range(),
        ),
        _ => (None, None, None, None),
    };
    let (base_primaries, base_transfer, base_matrix, base_full_range) =
        resolve_colour(width, height, initial_vui, video.color_description);

    // Preserve the source's exact media timescale and per-frame durations so
    // variable-frame-rate sources keep their true timeline and audio stays
    // synchronized even when the SMPTE timecode clock rate (`rate`) is
    // overridden independently.
    let source_total_ticks: u128 = video
        .sample_durations
        .iter()
        .map(|&delta| u128::from(delta))
        .sum();
    let rounded = if source_total_ticks > 0 {
        let avg_fps = ((frame_count as f64) * f64::from(media_timescale)
            / (source_total_ticks as f64))
            .round()
            .max(1.0);
        if avg_fps >= f64::from(u32::MAX) {
            u32::MAX
        } else {
            (avg_fps as u32).max(1)
        }
    } else {
        source_rate.nominal()
    };
    let (staged, file) = mp4::open_unique_scratch_file(&settings.output, container)?;
    let guard = StagedFile(staged.clone());
    let mut writer = Mp4Writer::create_with_file(
        &staged,
        file,
        width,
        height,
        rounded,
        &MediaTags::default(),
        &[],
    )?;
    writer.set_yolo(settings.yolo)?;
    writer.set_picture_rate(media_timescale, default_delta)?;

    let mut fallback_reason = prior_fallback_reason;
    let (
        mut encoder,
        expected_fourcc,
        codec_name,
        effective_rate_control,
        effective_bitrate_kbps,
        effective_quality,
        effective_gop,
    ) = match resolved_codec {
        VideoCodecChoice::Png => {
            writer.set_brand(Mp4Brand::QuickTime);
            writer.set_video_codec(*b"png ", [0; 4], Vec::new());
            writer.set_video_sample_depth(if output_depth > 8 { 48 } else { 24 });
            if base_primaries.is_some() || base_transfer.is_some() {
                writer.set_color_info(
                    base_primaries.unwrap_or(2),
                    base_transfer.unwrap_or(2),
                    0,
                    true,
                );
            }
            if policy_allows_accel && fallback_reason.is_none() {
                fallback_reason = Some(format!(
                    "{}-bit lossless QuickTime PNG output uses pure-Rust CPU encoder",
                    if output_depth > 8 { 16 } else { 8 }
                ));
            }
            (
                VideoEncoder::LosslessPng,
                "png ",
                "png",
                "lossless",
                None,
                None,
                1u32,
            )
        }
        VideoCodecChoice::ProRes => {
            writer.set_brand(Mp4Brand::QuickTime);
            let primaries = base_primaries.unwrap_or(if base_matrix == 1 { 1 } else { 6 });
            let transfer = base_transfer.unwrap_or(if base_matrix == 1 { 1 } else { 6 });
            writer.set_color_info(primaries, transfer, base_matrix, base_full_range);
            let enc = prores::ProResEncoder::new(
                width as usize,
                height as usize,
                prores::ProResProfile::Hq,
            )
            .with_color(prores::ProResColorInfo {
                primaries: u8::try_from(primaries).unwrap_or(1),
                transfer: u8::try_from(transfer).unwrap_or(1),
                matrix: u8::try_from(base_matrix).unwrap_or(1),
                interlace_mode: 0,
            })
            .with_fps((rate.numerator, rate.denominator));
            writer.set_video_codec(enc.fourcc(), [0; 4], Vec::new());
            if policy_allows_accel && fallback_reason.is_none() {
                fallback_reason = Some(
                    "10-bit ProRes 422 HQ output uses pure-Rust multicore CPU encoder".to_string(),
                );
            }
            (
                VideoEncoder::ProRes(Box::new(enc)),
                "apch",
                "prores",
                "intra",
                None,
                None,
                1u32,
            )
        }
        VideoCodecChoice::ProRes4444 | VideoCodecChoice::ProRes4444Xq => {
            writer.set_brand(Mp4Brand::QuickTime);
            let primaries = base_primaries.unwrap_or(if base_matrix == 1 { 1 } else { 6 });
            let transfer = base_transfer.unwrap_or(if base_matrix == 1 { 1 } else { 6 });
            writer.set_color_info(primaries, transfer, base_matrix, base_full_range);
            let (profile, fourcc, profile_name) = match resolved_codec {
                VideoCodecChoice::ProRes4444Xq => (
                    prores::ProResProfile::ProRes4444Xq,
                    "ap4x",
                    "prores_4444_xq",
                ),
                _ => (prores::ProResProfile::ProRes4444, "ap4h", "prores_4444"),
            };
            let enc = prores::ProResEncoder::new(width as usize, height as usize, profile)
                .with_color(prores::ProResColorInfo {
                    primaries: u8::try_from(primaries).unwrap_or(1),
                    transfer: u8::try_from(transfer).unwrap_or(1),
                    matrix: u8::try_from(base_matrix).unwrap_or(1),
                    interlace_mode: 0,
                })
                .with_fps((rate.numerator, rate.denominator));
            writer.set_video_codec(enc.fourcc(), [0; 4], Vec::new());
            if policy_allows_accel && fallback_reason.is_none() {
                fallback_reason = Some(
                    "10-bit ProRes 4444 output uses pure-Rust multicore CPU encoder".to_string(),
                );
            }
            (
                VideoEncoder::ProRes(Box::new(enc)),
                fourcc,
                profile_name,
                "intra",
                None,
                None,
                1u32,
            )
        }
        VideoCodecChoice::H264 | VideoCodecChoice::Auto => {
            // Proportional auto bitrate without an artificial 800 kbps floor;
            // explicit `bitrate_kbps` passes straight through uncapped.
            let auto_bitrate =
                ((pixels * u64::from(rounded)) / 4000).clamp(1, u32::MAX as u64) as u32;
            let bitrate = if settings.bitrate_kbps > 0 {
                settings.bitrate_kbps
            } else {
                auto_bitrate
            };
            let gop = if settings.gop > 0 {
                settings.gop
            } else {
                rounded.max(1)
            };
            let resolved_quality = settings.quality.unwrap_or(DEFAULT_QUALITY);
            writer.set_color_info(
                base_primaries.unwrap_or(if base_matrix == 1 { 1 } else { 6 }),
                base_transfer.unwrap_or(if base_matrix == 1 { 1 } else { 6 }),
                base_matrix,
                base_full_range,
            );
            let hw_encoder = select_hardware_h264_encoder(
                try_hardware,
                settings.rate_control,
                settings.quality,
                base_full_range,
                width,
                height,
                rounded,
                bitrate,
                gop,
                &mut fallback_reason,
                LiveVideoEncoder::open_hardware_h264,
            );

            if let Some(hw) = hw_encoder {
                let device_id = hw.execution_device_id();
                let engine_label = hw.label();
                let applied_bitrate =
                    resolve_hardware_h264_receipt_bitrate_kbps(hw.applied_bitrate_kbps());
                let nv12_bytes = pixels.saturating_mul(3) / 2;
                let pixel_lease = reserve_memory(nv12_bytes, settings.yolo)?;
                (
                    VideoEncoder::HardwareAvc {
                        encoder: Box::new(hw),
                        pixel_buf: Vec::new(),
                        pixel_lease,
                        fps: rounded,
                        written_samples: 0,
                        got_config: false,
                        device_id,
                        engine_label,
                    },
                    "avc1",
                    "h264",
                    "cbr",
                    Some(applied_bitrate),
                    None,
                    gop,
                )
            } else {
                let mut config =
                    H264EncoderConfig::new(width as usize, height as usize, rounded, bitrate);
                config.keyframe_interval = gop;
                let (rc_mode, rc_label, rc_bitrate, rc_quality) = match settings.rate_control {
                    VideoRateControl::Crf => {
                        config.qp_min = 0;
                        config.qp_max = 51;
                        if settings.bitrate_kbps > 0 {
                            config.max_bitrate_kbps = Some(settings.bitrate_kbps);
                        }
                        (
                            RateControlMode::Crf {
                                crf: resolved_quality,
                            },
                            "crf",
                            (settings.bitrate_kbps > 0).then_some(settings.bitrate_kbps),
                            Some(resolved_quality),
                        )
                    }
                    VideoRateControl::Cqp => {
                        config.qp_min = 0;
                        config.qp_max = 51;
                        (
                            RateControlMode::Cqp {
                                qp: resolved_quality,
                            },
                            "cqp",
                            None,
                            Some(resolved_quality),
                        )
                    }
                    VideoRateControl::Vbr => {
                        config.qp_max = 51;
                        (RateControlMode::Vbr, "vbr", Some(bitrate), None)
                    }
                    VideoRateControl::Cbr => {
                        config.qp_max = 51;
                        (RateControlMode::Cbr, "cbr", Some(bitrate), None)
                    }
                    VideoRateControl::Auto => {
                        if let Some(explicit_quality) = settings.quality {
                            config.qp_min = 0;
                            config.qp_max = 51;
                            if settings.bitrate_kbps > 0 {
                                config.max_bitrate_kbps = Some(settings.bitrate_kbps);
                            }
                            (
                                RateControlMode::Crf {
                                    crf: explicit_quality,
                                },
                                "crf",
                                (settings.bitrate_kbps > 0).then_some(settings.bitrate_kbps),
                                Some(explicit_quality),
                            )
                        } else if settings.bitrate_kbps > 0 {
                            config.qp_max = 51;
                            (RateControlMode::Vbr, "vbr", Some(bitrate), None)
                        } else {
                            config.qp_min = 0;
                            config.qp_max = 51;
                            (
                                RateControlMode::Crf {
                                    crf: DEFAULT_QUALITY,
                                },
                                "crf",
                                None,
                                Some(DEFAULT_QUALITY),
                            )
                        }
                    }
                };
                config.rate_control = rc_mode;
                config.color_primaries = base_primaries.and_then(|v| u8::try_from(v).ok());
                config.transfer_characteristics = base_transfer.and_then(|v| u8::try_from(v).ok());
                config.matrix_coefficients = u8::try_from(base_matrix).ok();
                config.full_range = base_full_range;
                let enc = RealH264Encoder::with_config(config);
                writer.set_video_config(enc.avcc_record());
                (
                    VideoEncoder::Avc(Box::new(enc)),
                    "avc1",
                    "h264",
                    rc_label,
                    rc_bitrate,
                    rc_quality,
                    gop,
                )
            }
        }
    };

    // Declare every passthrough audio track before writing the first video sample.
    let slate_frame_delta = default_delta;
    let slate_ticks = u128::from(settings.slate_frames) * u128::from(slate_frame_delta);
    let slate_ms = ticks_to_milliseconds(slate_ticks, media_timescale);
    let mut out_audio_indices = Vec::new();
    for track in &audio_tracks {
        let name = if track.name.is_empty() {
            "Source"
        } else {
            track.name.as_str()
        };
        let spec = match track.codec.as_str() {
            "mp4a" => {
                let asc = if track.audio_specific_config != [0, 0] {
                    track.audio_specific_config
                } else {
                    let raw = track.aac_config();
                    if raw.len() < 2 {
                        return Err(
                            "The source AAC sound track has a truncated AudioSpecificConfig".into(),
                        );
                    }
                    [raw[0], raw[1]]
                };
                AudioTrackSpec::aac(
                    name,
                    track.language,
                    track.sample_rate.max(1),
                    track.channels.max(1),
                    asc,
                )
            }
            "ac-3" => AudioTrackSpec::ac3(
                name,
                track.language,
                track.sample_rate.max(1),
                track.channels.max(1),
            ),
            "alac" => AudioTrackSpec::alac(
                name,
                track.language,
                track.sample_rate.max(1),
                track.channels.max(1),
                track.alac_cookie.clone(),
            ),
            other => {
                return Err(format!(
                    "The source sound is coded as {other:?}, which the burn-in cannot carry"
                )
                .into())
            }
        };
        let index = writer.add_audio(spec);
        writer.set_audio_lead_ms(index, track.start_delay_ms.saturating_add(slate_ms));
        if track.media_start > 0 {
            writer.set_audio_media_start(index, track.media_start)?;
        }
        out_audio_indices.push(index);
    }

    let total_expected = frame_count
        .checked_add(settings.slate_frames as usize)
        .ok_or("Total output frame count overflows")?;
    let mut durations: AccountedVec<u32> = AccountedVec::try_with_exact_capacity(
        total_expected,
        "timecode_slate:video_durations",
        "frame duration table",
        settings.yolo,
    )?;
    let mut written = 0u64;
    let mut elapsed_ticks = 0u64;
    let mut last_receipt: Option<ActualEncoderReceipt> = None;

    // Stream slate frames reusing a single Picture allocation.
    if settings.slate_frames > 0 {
        let mut slate_picture = Picture::try_new(width, height, output_depth, settings.yolo)?;
        slate_picture.primaries = base_primaries;
        slate_picture.transfer = base_transfer;
        slate_picture.matrix = Some(base_matrix);
        slate_picture.full_range = Some(base_full_range);
        for index in 0..settings.slate_frames {
            let reading =
                super::timecode_at(first_frame + u64::from(index), rate, settings.drop_frame);
            super::apply_slate(&mut slate_picture, settings, &reading, rate);
            let receipt = write_video_frame(
                &mut writer,
                &mut encoder,
                &topology,
                &slate_picture,
                base_matrix,
                base_full_range,
                settings.yolo,
                &mut durations,
                media_timescale,
                elapsed_ticks,
                slate_frame_delta,
                index == 0,
            )?;
            last_receipt = Some(receipt);
            elapsed_ticks = elapsed_ticks.saturating_add(u64::from(slate_frame_delta));
            written += 1;
        }
    }

    // Build presentation order with R16-accounted live capacity (no decoded pixels).
    let mut order: AccountedVec<(i128, usize)> = AccountedVec::try_with_exact_capacity(
        frame_count,
        "timecode_slate:presentation_order",
        "presentation order table",
        settings.yolo,
    )?;
    let mut tick = 0i128;
    for (index, &delta) in video.sample_durations.iter().enumerate() {
        let offset = video
            .composition_offsets
            .get(index)
            .copied()
            .unwrap_or_default() as i128;
        order.push((tick + offset, index))?;
        tick += i128::from(delta);
    }
    let total_source_ticks = tick;
    order.sort_unstable();
    let first_pts = order.as_slice().first().map_or(0, |entry| entry.0);
    let end_pts = first_pts + total_source_ticks;

    let mut input = std::fs::File::open(source).map_err(|error| {
        format!(
            "The source at {} could not be read: {error}",
            source.display()
        )
    })?;

    // Stream source pictures one presentation frame at a time; only the codec's
    // bounded reorder window is ever resident.
    let mut sample_buf = Vec::new();
    let mut sample_buf_lease = MemoryLease::empty();
    let mut pending_avc: HashMap<usize, (media_pipeline::h264::DecodedYuvFrame, MemoryLease)> =
        HashMap::new();
    let mut ready_hevc: VecDeque<(crate::legacy_footage::hevc::SignalPicture, MemoryLease)> =
        VecDeque::new();
    let mut next = 0usize;

    for display_index in 0..order.len() {
        let (pts, target) = order.as_slice()[display_index];
        let next_pts = order
            .as_slice()
            .get(display_index + 1)
            .map_or(end_pts, |entry| entry.0);
        let raw_delta = next_pts - pts;
        let frame_duration = if raw_delta > 0 {
            u32::try_from(raw_delta).unwrap_or(u32::MAX)
        } else {
            video
                .sample_durations
                .get(target)
                .copied()
                .filter(|&d| d > 0)
                .unwrap_or(default_delta)
        };
        let mut picture = match &mut decoder {
            Source::Avc(avc) => {
                while next <= target {
                    mp4::read_sample_into(&mut input, video, next, &mut sample_buf)?;
                    sample_buf_lease.resize(
                        "timecode_slate:sample_buf",
                        sample_buf.capacity() as u64,
                        settings.yolo,
                    )?;
                    let decoded = avc.decode_avcc_sample(&sample_buf)?;
                    let yuv_bytes =
                        (decoded.y.capacity() + decoded.u.capacity() + decoded.v.capacity()) as u64;
                    let lease = reserve_memory(yuv_bytes, settings.yolo)?;
                    pending_avc.insert(next, (decoded, lease));
                    next += 1;
                }
                let (decoded, _yuv_lease) = pending_avc
                    .remove(&target)
                    .ok_or_else(|| "The source video is missing a picture".to_string())?;
                let vui = (
                    avc.vui_primaries().map(u16::from),
                    avc.vui_transfer().map(u16::from),
                    avc.vui_matrix_coefficients().map(u16::from),
                    avc.vui_full_range(),
                );
                let (primaries, transfer, matrix, full_range) = resolve_colour(
                    decoded.width as u32,
                    decoded.height as u32,
                    vui,
                    video.color_description,
                );
                yuv420_to_picture(
                    &decoded.y,
                    &decoded.u,
                    &decoded.v,
                    decoded.width,
                    decoded.height,
                    8,
                    output_depth,
                    primaries,
                    transfer,
                    matrix,
                    full_range,
                    settings.yolo,
                )?
            }
            Source::Hevc(hevc) => {
                while ready_hevc.is_empty() && next < frame_count {
                    mp4::read_sample_into(&mut input, video, next, &mut sample_buf)?;
                    sample_buf_lease.resize(
                        "timecode_slate:sample_buf",
                        sample_buf.capacity() as u64,
                        settings.yolo,
                    )?;
                    for signal in hevc.push_signal(&sample_buf)? {
                        let bytes =
                            ((signal.y.capacity() + signal.u.capacity() + signal.v.capacity())
                                * std::mem::size_of::<u16>()) as u64;
                        let lease = reserve_memory(bytes, settings.yolo)?;
                        ready_hevc.push_back((signal, lease));
                    }
                    next += 1;
                }
                if ready_hevc.is_empty() {
                    for signal in hevc.flush_signal() {
                        let bytes =
                            ((signal.y.capacity() + signal.u.capacity() + signal.v.capacity())
                                * std::mem::size_of::<u16>()) as u64;
                        let lease = reserve_memory(bytes, settings.yolo)?;
                        ready_hevc.push_back((signal, lease));
                    }
                }
                let (signal, _signal_lease) = ready_hevc
                    .pop_front()
                    .ok_or_else(|| "The source video is missing a picture".to_string())?;
                if signal.depth > 8 && output_depth <= 8 && settings.output_depth.is_none() {
                    return Err(format!(
                        "Decoded HEVC picture carries {}-bit samples, which exceeds the 8-bit encoder",
                        signal.depth
                    )
                    .into());
                }
                let (primaries, transfer, matrix, full_range) = resolve_colour(
                    signal.width as u32,
                    signal.height as u32,
                    signal.color,
                    video.color_description,
                );
                yuv420_to_picture(
                    &signal.y,
                    &signal.u,
                    &signal.v,
                    signal.width,
                    signal.height,
                    signal.depth,
                    output_depth,
                    primaries,
                    transfer,
                    matrix,
                    full_range,
                    settings.yolo,
                )?
            }
            Source::ProRes => {
                mp4::read_sample_into(&mut input, video, target, &mut sample_buf)?;
                sample_buf_lease.resize(
                    "timecode_slate:sample_buf",
                    sample_buf.capacity() as u64,
                    settings.yolo,
                )?;
                let decoded = prores::decode_prores_frame(&sample_buf)?;
                let vui = (
                    Some(u16::from(decoded.color.primaries)),
                    Some(u16::from(decoded.color.transfer)),
                    Some(u16::from(decoded.color.matrix)),
                    Some(false),
                );
                let (primaries, transfer, matrix, full_range) = resolve_colour(
                    decoded.width as u32,
                    decoded.height as u32,
                    vui,
                    video.color_description,
                );
                if decoded.chroma_format == 3 {
                    yuv444_10_to_picture(
                        &decoded.y10,
                        &decoded.cb10,
                        &decoded.cr10,
                        decoded.alpha16.as_deref(),
                        decoded.width,
                        decoded.height,
                        output_depth,
                        primaries,
                        transfer,
                        matrix,
                        full_range,
                        topology.default_workers,
                        settings.yolo,
                    )?
                } else {
                    yuv422_10_to_picture(
                        &decoded.y10,
                        &decoded.cb10,
                        &decoded.cr10,
                        decoded.width,
                        decoded.height,
                        output_depth,
                        primaries,
                        transfer,
                        matrix,
                        full_range,
                        topology.default_workers,
                        settings.yolo,
                    )?
                }
            }
            Source::Png => {
                mp4::read_sample_into(&mut input, video, target, &mut sample_buf)?;
                sample_buf_lease.resize(
                    "timecode_slate:sample_buf",
                    sample_buf.capacity() as u64,
                    settings.yolo,
                )?;
                let (frame, _) =
                    crate::color_scopes::decode_still_picture(source, &sample_buf, false)?;
                let w = u32::try_from(frame.width).map_err(|_| "PNG frame width overflows")?;
                let h = u32::try_from(frame.height).map_err(|_| "PNG frame height overflows")?;
                let mut pic = Picture::try_new(w, h, output_depth, settings.yolo)?;
                for (i, px) in pic.rgb.chunks_exact_mut(3).enumerate() {
                    px[0] = frame.red[i];
                    px[1] = frame.green[i];
                    px[2] = frame.blue[i];
                }
                pic.primaries = frame.primaries.or(base_primaries);
                pic.transfer = frame.transfer.or(base_transfer);
                pic.matrix = frame.matrix.or(Some(base_matrix));
                pic.full_range = Some(true);
                pic
            }
        };

        if picture.width != width || picture.height != height {
            return Err(format!(
                "Decoded source frame {} has dimensions {}x{}, which differs from track geometry {}x{}",
                display_index, picture.width, picture.height, width, height
            )
            .into());
        }

        let reading = super::timecode_at(
            first_frame + u64::from(settings.slate_frames) + display_index as u64,
            rate,
            settings.drop_frame,
        );
        super::apply_overlays(&mut picture, settings, &reading, rate);
        // Encode AVC output frames using the output stream's declared matrix
        // and range so coded YUV levels always match the H.264 VUI and colr box.
        let receipt = write_video_frame(
            &mut writer,
            &mut encoder,
            &topology,
            &picture,
            base_matrix,
            base_full_range,
            settings.yolo,
            &mut durations,
            media_timescale,
            elapsed_ticks,
            frame_duration,
            display_index == 0,
        )?;
        last_receipt = Some(receipt);
        elapsed_ticks = elapsed_ticks.saturating_add(u64::from(frame_duration));
        written += 1;
    }

    // Flush any buffered hardware frames and verify hardware sample completeness.
    if let VideoEncoder::HardwareAvc {
        encoder: hw,
        written_samples,
        got_config,
        engine_label,
        ..
    } = &mut encoder
    {
        for frame in hw.flush_frames() {
            if let Some(avcc) = frame.config_record {
                if !*got_config {
                    writer.set_video_config(avcc);
                    *got_config = true;
                }
            }
            if let Err(err) = writer.write_video_sample(&frame.sample, frame.keyframe) {
                return Err(BurnAttemptError::HardwareFallback(format!(
                    "{engine_label} emitted sample rejected during flush: {err}"
                )));
            }
            *written_samples += 1;
        }
        if !*got_config || *written_samples != written {
            return Err(BurnAttemptError::HardwareFallback(format!(
                "{engine_label} produced {} samples (expected {written}, config={got_config}); fell back to pure-Rust CPU encoder",
                *written_samples
            )));
        }
    }

    // Release presentation-order table, decode buffers, and encoder buffers
    // immediately after the video loop completes.
    drop(order);
    drop(pending_avc);
    drop(ready_hevc);
    drop(sample_buf);
    drop(sample_buf_lease);
    drop(encoder);

    // Transfer ownership of the duration vector and its live-capacity memory
    // reservation directly into the writer (zero copy; released when writer drops).
    let (durations_vec, durations_lease) = durations.into_parts();
    writer.take_video_durations(durations_vec, durations_lease, settings.yolo)?;

    // Stream compressed audio packets directly from source into output one
    // sample at a time (O(1) memory, zero generational re-encode loss).
    let mut expected_audio: Vec<(String, usize)> = Vec::with_capacity(audio_tracks.len());
    let mut audio_buf = Vec::new();
    let mut audio_buf_lease = MemoryLease::empty();
    for (track, &out_index) in audio_tracks.iter().zip(&out_audio_indices) {
        expected_audio.push((track.codec.clone(), track.sizes.len()));
        let default_spf = match track.codec.as_str() {
            "ac-3" => 1536,
            "alac" => 4096,
            _ => 1024,
        };
        let fallback_dur = track.sample_delta.max(default_spf);
        for sample_idx in 0..track.sizes.len() {
            mp4::read_sample_into(&mut input, track, sample_idx, &mut audio_buf)?;
            audio_buf_lease.resize(
                "timecode_slate:audio_buf",
                audio_buf.capacity() as u64,
                settings.yolo,
            )?;
            if track.codec == "mp4a" {
                mp4::clean_aac_sample(&mut audio_buf)?;
            }
            let duration = track
                .sample_durations
                .get(sample_idx)
                .copied()
                .filter(|&d| d > 0)
                .unwrap_or(fallback_dur);
            writer.write_audio_sample_with_duration(out_index, &audio_buf, duration)?;
        }
    }
    drop(audio_buf);
    drop(audio_buf_lease);
    drop(input);
    // Release source track sample tables and their R16 leases BEFORE finalizing
    // `moov` so source and final output tables are never held simultaneously.
    drop(audio_tracks);
    drop(tracks);

    writer.finish()?;

    // Verify the finalized container in O(1) memory without loading `moov` or
    // expanding per-sample vectors into RAM.
    let out_tracks = mp4::inspect_tracks_streaming(&staged)?;
    let out_video = out_tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or_else(|| "Finalized export is missing its video track".to_string())?;
    if out_video.codec != expected_fourcc
        || out_video.width != width
        || out_video.height != height
        || out_video.sample_count != written
        || out_video.has_zero_sample_size
        || out_video.timescale != media_timescale
        || out_video.duration_ticks != elapsed_ticks
    {
        return Err(format!(
            "Finalized export video track failed integrity verification (codec={}, {}x{}, {} of {} frames, timescale={} expected {}, duration={} expected {})",
            out_video.codec,
            out_video.width,
            out_video.height,
            out_video.sample_count,
            written,
            out_video.timescale,
            media_timescale,
            out_video.duration_ticks,
            elapsed_ticks
        )
        .into());
    }
    let out_audio: Vec<&Mp4TrackSummary> = out_tracks.iter().filter(|t| t.is_audio()).collect();
    if out_audio.len() != expected_audio.len() {
        return Err(format!(
            "Finalized export audio track count mismatch (got {}, expected {})",
            out_audio.len(),
            expected_audio.len()
        )
        .into());
    }
    for (idx, ((src_codec, src_samples), dst_a)) in
        expected_audio.iter().zip(&out_audio).enumerate()
    {
        if dst_a.codec != *src_codec
            || dst_a.sample_count != *src_samples as u64
            || dst_a.has_zero_sample_size
        {
            return Err(format!(
                "Finalized export audio track {} failed integrity verification (codec={}, {} of {} samples)",
                idx,
                dst_a.codec,
                dst_a.sample_count,
                src_samples
            )
            .into());
        }
    }

    // Publish atomically without overwriting, then confirm the output file exists.
    crate::queue::publish(&staged, &settings.output).map_err(|error| {
        format!(
            "Cannot publish {} without overwriting: {error}",
            settings.output.display()
        )
    })?;
    drop(guard);
    verify_published_file(&settings.output)?;

    let receipt = last_receipt.ok_or("No video frames were encoded")?;
    let fallback_used = policy_allows_accel && !receipt.hardware_accelerated;
    let effective_fallback_reason = if fallback_used {
        fallback_reason.or_else(|| {
            Some("no compatible hardware video encoder available; executed on CPU".to_string())
        })
    } else {
        None
    };

    let first = super::timecode_at(first_frame, rate, settings.drop_frame);
    let last = super::timecode_at(
        first_frame + written.saturating_sub(1),
        rate,
        settings.drop_frame,
    );
    Ok(BurnOutcome {
        format: container,
        codec: codec_name,
        rate_control: effective_rate_control,
        bitrate_kbps: effective_bitrate_kbps,
        quality: effective_quality,
        gop: effective_gop,
        bit_depth: output_depth,
        width,
        height,
        frames: written,
        first_timecode: first.format_for(rate, settings.drop_frame),
        last_timecode: last.format_for(rate, settings.drop_frame),
        audio_tracks: expected_audio.len(),
        accelerators_enabled: receipt.hardware_accelerated,
        accelerators_policy_enabled: policy_allows_accel,
        hardware_accelerated: receipt.hardware_accelerated,
        execution_device: receipt.device_id,
        execution_engine: receipt.engine,
        fallback_used,
        fallback_reason: effective_fallback_reason,
    })
}

/// Converts a YUV 4:2:0 plane set (8-, 10-, 12- or 16-bit) directly into a
/// 16-bit `Picture` preserving precision and colour tags.
#[allow(clippy::too_many_arguments)]
fn yuv420_to_picture<T: Copy + Into<u16>>(
    y: &[T],
    u: &[T],
    v: &[T],
    width: usize,
    height: usize,
    source_depth: u8,
    output_depth: u8,
    primaries: Option<u16>,
    transfer: Option<u16>,
    matrix: u16,
    full_range: bool,
    yolo: bool,
) -> R<Picture> {
    let (red, green, blue) = media_pipeline::color::yuv420p_matrix_to_rgb16(
        y,
        u,
        v,
        width,
        height,
        source_depth,
        matrix,
        full_range,
        transfer,
    )?;
    let w = u32::try_from(width).map_err(|_| "Video width exceeds 32 bits")?;
    let h = u32::try_from(height).map_err(|_| "Video height exceeds 32 bits")?;
    let mut picture = Picture::try_new(w, h, output_depth, yolo)?;
    for (index, pixel) in picture.rgb.chunks_exact_mut(3).enumerate() {
        pixel[0] = red[index];
        pixel[1] = green[index];
        pixel[2] = blue[index];
    }
    picture.primaries = primaries;
    picture.transfer = transfer;
    picture.matrix = Some(matrix);
    picture.full_range = Some(full_range);
    Ok(picture)
}

/// Converts 10-bit 4:2:2 YUV (ProRes) directly into a 16-bit `Picture` without
/// narrowing to 8-bit or subsampling vertically, striped deterministically
/// across CPU workers.
#[allow(clippy::too_many_arguments)]
fn yuv422_10_to_picture(
    y: &[u16],
    cb: &[u16],
    cr: &[u16],
    width: usize,
    height: usize,
    output_depth: u8,
    primaries: Option<u16>,
    transfer: Option<u16>,
    matrix: u16,
    full_range: bool,
    workers: usize,
    yolo: bool,
) -> R<Picture> {
    let pixels = width
        .checked_mul(height)
        .ok_or("ProRes picture geometry overflows")?;
    let chroma_w = width / 2;
    if y.len() < pixels || cb.len() < chroma_w * height || cr.len() < chroma_w * height {
        return Err("ProRes picture planes are shorter than declared dimensions".into());
    }
    let (kr, kb) = match matrix {
        1 => (0.2126, 0.0722),
        4 => (0.30, 0.11),
        5 | 6 => (0.299, 0.114),
        7 => (0.212, 0.087),
        9 | 10 => (0.2627, 0.0593),
        _ => (0.2126, 0.0722),
    };
    let kg = 1.0 - kr - kb;
    let y_min = if full_range { 0.0 } else { 64.0 };
    let y_span = if full_range { 1023.0 } else { 876.0 };
    let c_mid = 512.0;
    let c_span = if full_range { 1023.0 } else { 896.0 };

    let w = u32::try_from(width).map_err(|_| "ProRes width exceeds 32 bits")?;
    let h = u32::try_from(height).map_err(|_| "ProRes height exceeds 32 bits")?;
    let mut picture = Picture::try_new(w, h, output_depth, yolo)?;
    let convert_rows = |start_row: usize, rgb_band: &mut [u16]| {
        let encode = |v: f64| (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
        let row_stride = width * 3;
        for (local_row, dst_row) in rgb_band.chunks_exact_mut(row_stride).enumerate() {
            let row = start_row + local_row;
            let y_row = &y[row * width..(row + 1) * width];
            let cb_row = &cb[row * chroma_w..(row + 1) * chroma_w];
            let cr_row = &cr[row * chroma_w..(row + 1) * chroma_w];
            for col in 0..width {
                let ci = col / 2;
                let yn = (f64::from(y_row[col]) - y_min) / y_span;
                let u = (f64::from(cb_row[ci]) - c_mid) / c_span;
                let v = (f64::from(cr_row[ci]) - c_mid) / c_span;
                let r = yn + 2.0 * (1.0 - kr) * v;
                let b = yn + 2.0 * (1.0 - kb) * u;
                let g = yn - 2.0 * kb * (1.0 - kb) / kg * u - 2.0 * kr * (1.0 - kr) / kg * v;
                let off = col * 3;
                dst_row[off] = encode(r);
                dst_row[off + 1] = encode(g);
                dst_row[off + 2] = encode(b);
            }
        }
    };

    let threads = workers.max(1).min(height.max(1));
    if height >= 32 && threads > 1 {
        let rows = height.div_ceil(threads).max(8);
        std::thread::scope(|scope| {
            for (i, rgb_band) in picture.rgb.chunks_mut(rows * width * 3).enumerate() {
                scope.spawn(move || convert_rows(i * rows, rgb_band));
            }
        });
    } else {
        convert_rows(0, &mut picture.rgb);
    }
    picture.primaries = primaries;
    picture.transfer = transfer;
    picture.matrix = Some(matrix);
    picture.full_range = Some(full_range);
    Ok(picture)
}

/// Converts 10-bit YUV 4:4:4 planes into a 16-bit RGB picture using the
/// active H.273 matrix and range with multicore row striping.
///
/// A coded lossless 16-bit alpha plane, when the frame carries one, is copied
/// directly into the picture's own alpha buffer so the memory lease covers it.
fn yuv444_10_to_picture(
    y: &[u16],
    cb: &[u16],
    cr: &[u16],
    alpha16: Option<&[u16]>,
    width: usize,
    height: usize,
    output_depth: u8,
    primaries: Option<u16>,
    transfer: Option<u16>,
    matrix: u16,
    full_range: bool,
    workers: usize,
    yolo: bool,
) -> R<Picture> {
    let pixels = width
        .checked_mul(height)
        .ok_or("ProRes picture geometry overflows")?;
    if y.len() < pixels || cb.len() < pixels || cr.len() < pixels {
        return Err("ProRes 4:4:4 picture planes are shorter than declared dimensions".into());
    }
    if let Some(alpha) = alpha16 {
        if alpha.len() < pixels {
            return Err("ProRes 4:4:4 alpha plane is shorter than declared dimensions".into());
        }
    }
    let (kr, kb) = match matrix {
        1 => (0.2126, 0.0722),
        4 => (0.30, 0.11),
        5 | 6 => (0.299, 0.114),
        7 => (0.212, 0.087),
        9 | 10 => (0.2627, 0.0593),
        _ => (0.2126, 0.0722),
    };
    let kg = 1.0 - kr - kb;
    let y_min = if full_range { 0.0 } else { 64.0 };
    let y_span = if full_range { 1023.0 } else { 876.0 };
    let c_mid = 512.0;
    let c_span = if full_range { 1023.0 } else { 896.0 };

    let w = u32::try_from(width).map_err(|_| "ProRes width exceeds 32 bits")?;
    let h = u32::try_from(height).map_err(|_| "ProRes height exceeds 32 bits")?;
    let mut picture = Picture::allocate(w, h, output_depth, alpha16.is_some(), yolo)?;
    let convert_rows = |start_row: usize, rgb_band: &mut [u16]| {
        let encode = |v: f64| (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
        let row_stride = width * 3;
        for (local_row, dst_row) in rgb_band.chunks_exact_mut(row_stride).enumerate() {
            let row = start_row + local_row;
            let y_row = &y[row * width..(row + 1) * width];
            let cb_row = &cb[row * width..(row + 1) * width];
            let cr_row = &cr[row * width..(row + 1) * width];
            for col in 0..width {
                let yn = (f64::from(y_row[col]) - y_min) / y_span;
                let u = (f64::from(cb_row[col]) - c_mid) / c_span;
                let v = (f64::from(cr_row[col]) - c_mid) / c_span;
                let r = yn + 2.0 * (1.0 - kr) * v;
                let b = yn + 2.0 * (1.0 - kb) * u;
                let g = yn - 2.0 * kb * (1.0 - kb) / kg * u - 2.0 * kr * (1.0 - kr) / kg * v;
                let off = col * 3;
                dst_row[off] = encode(r);
                dst_row[off + 1] = encode(g);
                dst_row[off + 2] = encode(b);
            }
        }
    };

    let threads = workers.max(1).min(height.max(1));
    if height >= 32 && threads > 1 {
        let rows = height.div_ceil(threads).max(8);
        std::thread::scope(|scope| {
            for (i, rgb_band) in picture.rgb.chunks_mut(rows * width * 3).enumerate() {
                scope.spawn(move || convert_rows(i * rows, rgb_band));
            }
        });
    } else {
        convert_rows(0, &mut picture.rgb);
    }
    if let (Some(dst), Some(src)) = (picture.alpha.as_mut(), alpha16) {
        dst.copy_from_slice(&src[..pixels]);
    }
    picture.primaries = primaries;
    picture.transfer = transfer;
    picture.matrix = Some(matrix);
    picture.full_range = Some(full_range);
    Ok(picture)
}

/// Converts 16-bit RGB into 10-bit YUV 4:2:2 (ProRes) using the active H.273
/// matrix and range with multicore row striping and fallible allocation.
fn rgb16_to_yuv422p10(
    rgb: &[u16],
    width: usize,
    height: usize,
    matrix: u16,
    full_range: bool,
    workers: usize,
) -> R<(Vec<u16>, Vec<u16>, Vec<u16>)> {
    if width < 2 || height == 0 || width % 2 != 0 {
        return Err("10-bit YUV422 encoding requires positive even width".into());
    }
    let count = width
        .checked_mul(height)
        .ok_or("YUV422 dimensions overflow")?;
    let cw = width / 2;
    let chroma = cw
        .checked_mul(height)
        .ok_or("YUV422 chroma dimensions overflow")?;
    let mut y10 = try_zeroed_vec(count, 0u16, "Y10 plane")?;
    let mut cb10 = try_zeroed_vec(chroma, 0u16, "Cb10 plane")?;
    let mut cr10 = try_zeroed_vec(chroma, 0u16, "Cr10 plane")?;

    let (kr, kb) = match matrix {
        1 => (0.2126, 0.0722),
        4 => (0.30, 0.11),
        5 | 6 => (0.299, 0.114),
        7 => (0.212, 0.087),
        9 | 10 => (0.2627, 0.0593),
        _ => (0.2126, 0.0722),
    };
    let kg = 1.0 - kr - kb;
    let y_lo = if full_range { 0.0 } else { 64.0 };
    let y_hi = if full_range { 1023.0 } else { 940.0 };
    let y_span = y_hi - y_lo;
    let c_lo = if full_range { 0.0 } else { 64.0 };
    let c_hi = if full_range { 1023.0 } else { 960.0 };
    let c_span = c_hi - c_lo;
    let cb_div = 2.0 * (1.0 - kb);
    let cr_div = 2.0 * (1.0 - kr);

    let convert_band =
        |row0: usize, y_band: &mut [u16], cb_band: &mut [u16], cr_band: &mut [u16]| {
            for (local_row, ((y_row, u_row), v_row)) in y_band
                .chunks_exact_mut(width)
                .zip(cb_band.chunks_exact_mut(cw))
                .zip(cr_band.chunks_exact_mut(cw))
                .enumerate()
            {
                let row = row0 + local_row;
                let row_off = row * width;
                for cx in 0..cw {
                    let mut cb_sum = 0.0;
                    let mut cr_sum = 0.0;
                    for sub in 0..2 {
                        let px = 2 * cx + sub;
                        let at = (row_off + px) * 3;
                        let r = f64::from(rgb[at]) / 65535.0;
                        let g = f64::from(rgb[at + 1]) / 65535.0;
                        let b = f64::from(rgb[at + 2]) / 65535.0;
                        let luma = kr * r + kg * g + kb * b;
                        y_row[px] = (y_lo + y_span * luma).round().clamp(y_lo, y_hi) as u16;
                        cb_sum += (b - luma) / cb_div;
                        cr_sum += (r - luma) / cr_div;
                    }
                    u_row[cx] = (512.0 + c_span * (cb_sum * 0.5)).round().clamp(c_lo, c_hi) as u16;
                    v_row[cx] = (512.0 + c_span * (cr_sum * 0.5)).round().clamp(c_lo, c_hi) as u16;
                }
            }
        };

    let threads = workers.max(1).min(height.max(1));
    if height >= 32 && threads > 1 {
        let rows = height.div_ceil(threads).max(8);
        std::thread::scope(|scope| {
            for (i, ((y_band, cb_band), cr_band)) in y10
                .chunks_mut(rows * width)
                .zip(cb10.chunks_mut(rows * cw))
                .zip(cr10.chunks_mut(rows * cw))
                .enumerate()
            {
                scope.spawn(move || convert_band(i * rows, y_band, cb_band, cr_band));
            }
        });
    } else {
        convert_band(0, &mut y10, &mut cb10, &mut cr10);
    }
    Ok((y10, cb10, cr10))
}

/// Converts 16-bit RGB into 10-bit YUV 4:4:4 (ProRes 4444) using the active
/// H.273 matrix and range with multicore row striping and fallible allocation.
fn rgb16_to_yuv444p10(
    rgb: &[u16],
    width: usize,
    height: usize,
    matrix: u16,
    full_range: bool,
    workers: usize,
) -> R<(Vec<u16>, Vec<u16>, Vec<u16>)> {
    if width == 0 || height == 0 {
        return Err("10-bit YUV444 encoding requires positive dimensions".into());
    }
    let count = width
        .checked_mul(height)
        .ok_or("YUV444 dimensions overflow")?;
    let mut y10 = try_zeroed_vec(count, 0u16, "Y10 plane")?;
    let mut cb10 = try_zeroed_vec(count, 0u16, "Cb10 plane")?;
    let mut cr10 = try_zeroed_vec(count, 0u16, "Cr10 plane")?;

    let (kr, kb) = match matrix {
        1 => (0.2126, 0.0722),
        4 => (0.30, 0.11),
        5 | 6 => (0.299, 0.114),
        7 => (0.212, 0.087),
        9 | 10 => (0.2627, 0.0593),
        _ => (0.2126, 0.0722),
    };
    let kg = 1.0 - kr - kb;
    let y_lo = if full_range { 0.0 } else { 64.0 };
    let y_hi = if full_range { 1023.0 } else { 940.0 };
    let y_span = y_hi - y_lo;
    let c_lo = if full_range { 0.0 } else { 64.0 };
    let c_hi = if full_range { 1023.0 } else { 960.0 };
    let c_span = c_hi - c_lo;
    let cb_div = 2.0 * (1.0 - kb);
    let cr_div = 2.0 * (1.0 - kr);

    let convert_band =
        |row0: usize, y_band: &mut [u16], cb_band: &mut [u16], cr_band: &mut [u16]| {
            for (local_row, ((y_row, u_row), v_row)) in y_band
                .chunks_exact_mut(width)
                .zip(cb_band.chunks_exact_mut(width))
                .zip(cr_band.chunks_exact_mut(width))
                .enumerate()
            {
                let row = row0 + local_row;
                let row_off = row * width;
                for px in 0..width {
                    let at = (row_off + px) * 3;
                    let r = f64::from(rgb[at]) / 65535.0;
                    let g = f64::from(rgb[at + 1]) / 65535.0;
                    let b = f64::from(rgb[at + 2]) / 65535.0;
                    let luma = kr * r + kg * g + kb * b;
                    y_row[px] = (y_lo + y_span * luma).round().clamp(y_lo, y_hi) as u16;
                    u_row[px] = (512.0 + c_span * ((b - luma) / cb_div))
                        .round()
                        .clamp(c_lo, c_hi) as u16;
                    v_row[px] = (512.0 + c_span * ((r - luma) / cr_div))
                        .round()
                        .clamp(c_lo, c_hi) as u16;
                }
            }
        };

    let threads = workers.max(1).min(height.max(1));
    if height >= 32 && threads > 1 {
        let rows = height.div_ceil(threads).max(8);
        std::thread::scope(|scope| {
            for (i, ((y_band, cb_band), cr_band)) in y10
                .chunks_mut(rows * width)
                .zip(cb10.chunks_mut(rows * width))
                .zip(cr10.chunks_mut(rows * width))
                .enumerate()
            {
                scope.spawn(move || convert_band(i * rows, y_band, cb_band, cr_band));
            }
        });
    } else {
        convert_band(0, &mut y10, &mut cb10, &mut cr10);
    }
    Ok((y10, cb10, cr10))
}

/// Converts 16-bit RGB into 8-bit YUV 4:2:0 using the active H.273 matrix and
/// range with multicore row striping and fallible allocation.
fn rgb16_to_yuv420p_8bit(
    rgb: &[u16],
    width: usize,
    height: usize,
    matrix: u16,
    full_range: bool,
    workers: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("8-bit YUV420 encoding requires positive even dimensions".into());
    }
    let count = width
        .checked_mul(height)
        .ok_or("YUV420 dimensions overflow")?;
    let chroma = count / 4;
    let mut y = try_zeroed_vec(count, 0u8, "Y plane")?;
    let mut cb = try_zeroed_vec(chroma, 0u8, "Cb plane")?;
    let mut cr = try_zeroed_vec(chroma, 0u8, "Cr plane")?;

    let (kr, kb) = match matrix {
        1 => (0.2126, 0.0722),
        4 => (0.30, 0.11),
        5 | 6 => (0.299, 0.114),
        7 => (0.212, 0.087),
        9 | 10 => (0.2627, 0.0593),
        _ => (0.2126, 0.0722),
    };
    let kg = 1.0 - kr - kb;
    let y_min = if full_range { 0.0 } else { 16.0 };
    let y_span = if full_range { 255.0 } else { 219.0 };
    let y_hi = if full_range { 255.0 } else { 235.0 };
    let c_span = if full_range { 255.0 } else { 224.0 };
    let c_lo = if full_range { 0.0 } else { 16.0 };
    let c_hi = if full_range { 255.0 } else { 240.0 };
    let cb_div = 2.0 * (1.0 - kb);
    let cr_div = 2.0 * (1.0 - kr);
    let cw = width / 2;

    let convert_band = |cy0: usize, y_band: &mut [u8], cb_band: &mut [u8], cr_band: &mut [u8]| {
        for (local_cy, (u_row, v_row)) in cb_band
            .chunks_exact_mut(cw)
            .zip(cr_band.chunks_exact_mut(cw))
            .enumerate()
        {
            let cy = cy0 + local_cy;
            let y_rows = &mut y_band[local_cy * width * 2..(local_cy + 1) * width * 2];
            for cx in 0..cw {
                let mut cb_sum = 0.0;
                let mut cr_sum = 0.0;
                for px in [2 * cx, 2 * cx + 1, width + 2 * cx, width + 2 * cx + 1] {
                    let at = (cy * width * 2 + px) * 3;
                    let r = f64::from(rgb[at]) / 65535.0;
                    let g = f64::from(rgb[at + 1]) / 65535.0;
                    let b = f64::from(rgb[at + 2]) / 65535.0;
                    let luma = kr * r + kg * g + kb * b;
                    y_rows[px] = (y_min + y_span * luma).round().clamp(y_min, y_hi) as u8;
                    cb_sum += (b - luma) / cb_div;
                    cr_sum += (r - luma) / cr_div;
                }
                u_row[cx] = (128.0 + c_span * (cb_sum * 0.25)).round().clamp(c_lo, c_hi) as u8;
                v_row[cx] = (128.0 + c_span * (cr_sum * 0.25)).round().clamp(c_lo, c_hi) as u8;
            }
        }
    };

    let threads = workers.max(1).min((height / 2).max(1));
    if height >= 32 && threads > 1 {
        let rows = (height / 2).div_ceil(threads).max(4);
        std::thread::scope(|scope| {
            for (i, ((y_band, cb_band), cr_band)) in y
                .chunks_mut(rows * width * 2)
                .zip(cb.chunks_mut(rows * cw))
                .zip(cr.chunks_mut(rows * cw))
                .enumerate()
            {
                scope.spawn(move || convert_band(i * rows, y_band, cb_band, cr_band));
            }
        });
    } else {
        convert_band(0, &mut y, &mut cb, &mut cr);
    }
    Ok((y, cb, cr))
}

/// Encodes one picture and writes it into the export, recording its exact
/// duration on the source media clock and returning the actual encoder
/// execution receipt.
#[allow(clippy::too_many_arguments)]
fn write_video_frame(
    writer: &mut Mp4Writer,
    encoder: &mut VideoEncoder,
    topology: &ComputeTopology,
    picture: &Picture,
    matrix: u16,
    full_range: bool,
    yolo: bool,
    durations: &mut AccountedVec<u32>,
    media_timescale: u32,
    elapsed_ticks: u64,
    frame_duration: u32,
    keyframe: bool,
) -> Result<ActualEncoderReceipt, BurnAttemptError> {
    let receipt = match encoder {
        VideoEncoder::HardwareAvc {
            encoder: hw,
            pixel_buf,
            pixel_lease,
            fps,
            written_samples,
            got_config,
            device_id,
            engine_label,
        } => {
            let (y, u, v) = rgb16_to_yuv420p_8bit(
                &picture.rgb,
                picture.width as usize,
                picture.height as usize,
                matrix,
                full_range,
                topology.default_workers,
            )?;
            let pts_ms = ticks_to_milliseconds(u128::from(elapsed_ticks), media_timescale);
            let emitted = hw
                .encode_i420(topology, &y, &u, &v, pixel_buf, *fps, pts_ms, keyframe)
                .map_err(|err| {
                    BurnAttemptError::HardwareFallback(format!(
                        "{engine_label} failed encoding frame: {err}"
                    ))
                })?;
            pixel_lease.resize(
                "timecode_slate:hw_pixel_buf",
                pixel_buf.capacity() as u64,
                yolo,
            )?;
            for frame in emitted {
                if let Some(avcc) = frame.config_record {
                    if !*got_config {
                        writer.set_video_config(avcc);
                        *got_config = true;
                    }
                }
                writer
                    .write_video_sample(&frame.sample, frame.keyframe)
                    .map_err(|err| {
                        BurnAttemptError::HardwareFallback(format!(
                            "{engine_label} emitted sample rejected by container writer: {err}"
                        ))
                    })?;
                *written_samples += 1;
            }
            ActualEncoderReceipt {
                device_id: (*device_id).to_string(),
                engine: engine_label.clone(),
                hardware_accelerated: true,
            }
        }
        VideoEncoder::Avc(enc) => {
            let (y, u, v) = rgb16_to_yuv420p_8bit(
                &picture.rgb,
                picture.width as usize,
                picture.height as usize,
                matrix,
                full_range,
                topology.default_workers,
            )?;
            let scale = u128::from(media_timescale.max(1));
            let pts_us =
                ((u128::from(elapsed_ticks) * 1_000_000) / scale).min(u128::from(u64::MAX)) as u64;
            let (sample, exec_receipt) =
                enc.try_encode_yuv420p(topology, &y, &u, &v, pts_us, keyframe)?;
            writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
            ActualEncoderReceipt {
                device_id: exec_receipt.device_id,
                engine: exec_receipt.engine,
                hardware_accelerated: false,
            }
        }
        VideoEncoder::ProRes(enc) => {
            let profile = enc.profile;
            if profile.is_444() {
                let (y10, cb10, cr10) = rgb16_to_yuv444p10(
                    &picture.rgb,
                    picture.width as usize,
                    picture.height as usize,
                    matrix,
                    full_range,
                    topology.default_workers,
                )?;
                // The unified 12-bit 4:4:4 encoder takes 12-bit planes; the
                // 10-bit planes computed above scale exactly by four.
                let y12: Vec<u16> = y10.iter().map(|&v| v << 2).collect();
                let cb12: Vec<u16> = cb10.iter().map(|&v| v << 2).collect();
                let cr12: Vec<u16> = cr10.iter().map(|&v| v << 2).collect();
                let sample = match picture.alpha.as_deref() {
                    Some(alpha16) => {
                        enc.encode_yuv444p12_alpha(&y12, &cb12, &cr12, Some(alpha16), 2)?
                    }
                    None => enc.encode_yuv444p12_alpha(&y12, &cb12, &cr12, None, 0)?,
                };
                writer.write_video_sample(&sample, true)?;
                ActualEncoderReceipt {
                    device_id: "cpu:0".to_string(),
                    engine: "owned-prores-4444-cpu".to_string(),
                    hardware_accelerated: false,
                }
            } else {
                let (y10, cb10, cr10) = rgb16_to_yuv422p10(
                    &picture.rgb,
                    picture.width as usize,
                    picture.height as usize,
                    matrix,
                    full_range,
                    topology.default_workers,
                )?;
                let sample = enc.encode_yuv422p10(&y10, &cb10, &cr10)?;
                writer.write_video_sample(&sample, true)?;
                ActualEncoderReceipt {
                    device_id: "cpu:0".to_string(),
                    engine: "owned-prores-hq-cpu".to_string(),
                    hardware_accelerated: false,
                }
            }
        }
        VideoEncoder::LosslessPng => {
            let (frame, _lease) = picture_to_frame(picture, false, yolo)?;
            let png = crate::color_scopes::media::encode_png(&frame)?;
            writer.write_video_sample(&png, true)?;
            ActualEncoderReceipt {
                device_id: "cpu:0".to_string(),
                engine: "owned-png-cpu".to_string(),
                hardware_accelerated: false,
            }
        }
    };
    durations.push(frame_duration)?;
    Ok(receipt)
}

/// Selects and opens a hardware H.264 encoder when permitted by policy,
/// rate-control compatibility, and colour range, delegating all dimension and
/// device capability validation directly to the hardware adapter opener.
#[allow(clippy::too_many_arguments)]
fn select_hardware_h264_encoder<T, F>(
    try_hardware: bool,
    rate_control: VideoRateControl,
    explicit_quality: Option<u8>,
    base_full_range: bool,
    width: u32,
    height: u32,
    fps: u32,
    bitrate_kbps: u32,
    gop: u32,
    fallback_reason: &mut Option<String>,
    open_hw: F,
) -> Option<T>
where
    F: FnOnce(usize, usize, u32, u32, u32) -> R<T>,
{
    if !try_hardware {
        return None;
    }
    let hw_rc_incompatible = match rate_control {
        VideoRateControl::Crf => Some(
            "hardware H.264 encoder does not support CRF rate control; executed on pure-Rust CPU encoder",
        ),
        VideoRateControl::Cqp => Some(
            "hardware H.264 encoder does not support CQP rate control; executed on pure-Rust CPU encoder",
        ),
        VideoRateControl::Vbr => Some(
            "hardware H.264 live encoder uses CBR; VBR rate control executed on pure-Rust CPU encoder",
        ),
        VideoRateControl::Auto if explicit_quality.is_some() => Some(
            "hardware H.264 encoder does not support CRF quality targeting; executed on pure-Rust CPU encoder",
        ),
        VideoRateControl::Auto | VideoRateControl::Cbr => None,
    };
    if let Some(reason) = hw_rc_incompatible {
        if fallback_reason.is_none() {
            *fallback_reason = Some(reason.to_string());
        }
        return None;
    }
    if base_full_range {
        if fallback_reason.is_none() {
            *fallback_reason = Some(
                "hardware H.264 NV12 encoder requires limited-range video; fell back to pure-Rust CPU encoder"
                    .to_string(),
            );
        }
        return None;
    }
    match open_hw(width as usize, height as usize, fps, bitrate_kbps, gop) {
        Ok(hw) => Some(hw),
        Err(reason) => {
            if fallback_reason.is_none() {
                *fallback_reason = Some(reason);
            }
            None
        }
    }
}

/// Resolve the truthful bitrate receipt for a hardware CBR H.264 encoder.
/// Always reports the bitrate the hardware adapter actually applied instead of
/// echoing an unverified requested value.
fn resolve_hardware_h264_receipt_bitrate_kbps(applied_bitrate_kbps: u32) -> u32 {
    applied_bitrate_kbps.max(1)
}

#[cfg(test)]
mod tests {
    use super::{
        resolve_hardware_h264_receipt_bitrate_kbps, select_hardware_h264_encoder, LiveVideoEncoder,
        VideoRateControl,
    };

    #[test]
    fn hardware_h264_receipt_reports_applied_sub_128_kbps_and_device_adjustments_truthfully() {
        // Sub-128 kbps CBR requests must pass through hardware bitrate helpers
        // without an artificial 128 kbps floor and round-trip identically into
        // the receipt.
        for requested_kbps in [16u32, 32, 64, 96, 127] {
            let applied_bps_32 = disc_os_ffi::encode_settings::live_bitrate_bps_u32(requested_kbps);
            let applied_bps_64 = disc_os_ffi::encode_settings::live_bitrate_bps_u64(requested_kbps);
            assert_eq!(applied_bps_32, requested_kbps * 1_000);
            assert_eq!(applied_bps_64, u64::from(requested_kbps) * 1_000);
            let applied_kbps =
                disc_os_ffi::encode_settings::applied_bitrate_kbps_from_bps(applied_bps_64);
            assert_eq!(
                resolve_hardware_h264_receipt_bitrate_kbps(applied_kbps),
                requested_kbps
            );
        }

        // If a hardware encoder reports a driver-enforced minimum bitrate
        // different from the request, the receipt reports the applied rate.
        let driver_clamped_bps = 192_000u64;
        let applied_kbps =
            disc_os_ffi::encode_settings::applied_bitrate_kbps_from_bps(driver_clamped_bps);
        assert_eq!(
            resolve_hardware_h264_receipt_bitrate_kbps(applied_kbps),
            192
        );
    }

    #[test]
    fn sub_128_dimensions_delegate_to_hardware_device_capability_checks() {
        // Every sub-128 even dimension must reach the hardware adapter opener
        // directly instead of being short-circuited by a blanket 128x128 check.
        for (width, height) in [
            (16u32, 16u32),
            (64, 64),
            (96, 64),
            (64, 128),
            (128, 64),
            (126, 126),
        ] {
            let mut probed = None;
            let mut fallback = None;
            let selected = select_hardware_h264_encoder(
                true,
                VideoRateControl::Auto,
                None,
                false,
                width,
                height,
                25,
                256,
                25,
                &mut fallback,
                |w, h, fps, br, gop| {
                    probed = Some((w, h, fps, br, gop));
                    Ok("hw-accepted")
                },
            );
            assert_eq!(selected, Some("hw-accepted"));
            assert_eq!(
                probed,
                Some((width as usize, height as usize, 25, 256, 25)),
                "{width}x{height} must be passed directly to the hardware adapter"
            );
            assert!(
                fallback.is_none(),
                "{width}x{height} accepted by hardware must not record a fallback reason"
            );

            // When a device's capability check rejects a sub-128 extent, CPU
            // fallback is used and the device's own rejection reason is recorded.
            let mut rejected_fallback = None;
            let rejected = select_hardware_h264_encoder::<&str, _>(
                true,
                VideoRateControl::Cbr,
                None,
                false,
                width,
                height,
                25,
                256,
                25,
                &mut rejected_fallback,
                |w, h, _, _, _| {
                    Err(format!(
                        "device capability check rejected {w}x{h} below min_coded_extent"
                    ))
                },
            );
            assert!(rejected.is_none());
            assert_eq!(
                rejected_fallback.as_deref(),
                Some(
                    format!(
                        "device capability check rejected {width}x{height} below min_coded_extent"
                    )
                    .as_str()
                )
            );
        }

        // Full-range video, incompatible rate controls, and disabled hardware
        // still avoid probing hardware and preserve truthful fallback reasons.
        let mut called = false;
        let mut full_range_reason = None;
        assert!(select_hardware_h264_encoder::<(), _>(
            true,
            VideoRateControl::Auto,
            None,
            true,
            64,
            64,
            25,
            256,
            25,
            &mut full_range_reason,
            |_, _, _, _, _| {
                called = true;
                Ok(())
            },
        )
        .is_none());
        assert!(!called);
        assert!(full_range_reason
            .as_deref()
            .is_some_and(|r| r.contains("limited-range")));

        let mut crf_reason = None;
        assert!(select_hardware_h264_encoder::<(), _>(
            true,
            VideoRateControl::Crf,
            Some(18),
            false,
            64,
            64,
            25,
            256,
            25,
            &mut crf_reason,
            |_, _, _, _, _| {
                called = true;
                Ok(())
            },
        )
        .is_none());
        assert!(!called);
        assert!(crf_reason.as_deref().is_some_and(|r| r.contains("CRF")));

        let mut disabled_reason = None;
        assert!(select_hardware_h264_encoder::<(), _>(
            false,
            VideoRateControl::Auto,
            None,
            false,
            64,
            64,
            25,
            256,
            25,
            &mut disabled_reason,
            |_, _, _, _, _| {
                called = true;
                Ok(())
            },
        )
        .is_none());
        assert!(!called);
        assert!(disabled_reason.is_none());

        // Real hardware adapter opener rejects sub-16 dimensions itself
        // without needing a blanket 128x128 precheck in timecode_slate_media.
        let mut sub16_reason = None;
        let sub16 = select_hardware_h264_encoder(
            true,
            VideoRateControl::Auto,
            None,
            false,
            12,
            12,
            25,
            128,
            25,
            &mut sub16_reason,
            LiveVideoEncoder::open_hardware_h264,
        );
        assert!(sub16.is_none());
        let reason = sub16_reason.expect("sub-16 rejection reason from hardware adapter");
        assert!(
            !reason.contains("requires dimensions >= 128x128"),
            "sub-16 rejection must come from adapter capability validation, got: {reason}"
        );
        assert!(
            reason.contains("12x12")
                || reason.contains("dimensions")
                || reason.contains("compiled"),
            "sub-16 rejection should report adapter dimension validation: {reason}"
        );
    }
}
