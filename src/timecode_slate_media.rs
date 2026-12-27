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
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Track, Mp4Writer},
    prores, MediaTags,
};

use super::render::{reserve_memory, try_zeroed_vec, AccountedVec, MemoryLease, Picture};
use super::{FrameRate, R, Settings};

/// What a finished export carries.
pub struct BurnOutcome {
    /// The container the export was written in.
    pub format: &'static str,
    /// The video codec written into the container (`"h264"` or `"png"`).
    pub codec: &'static str,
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
    /// Whether hardware accelerators were enabled by the active scheduling policy.
    pub accelerators_enabled: bool,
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

/// The rate a video track runs at.
pub fn source_frame_rate(path: &Path) -> R<FrameRate> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or_else(|| format!("The source at {} carries no video track", path.display()))?;
    track_frame_rate(video)
}

/// The rate a video track runs at, taken from the clock of the track and
/// reduced to lowest terms (e.g. `90000/3003` -> `30000/1001`, `1000/40` -> `25/1`).
fn track_frame_rate(video: &Mp4Track) -> R<FrameRate> {
    let timescale = video.timescale.max(1);
    let delta = video
        .sample_durations
        .iter()
        .copied()
        .find(|&duration| duration > 0)
        .unwrap_or(video.sample_delta);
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
    let byte_cap = usize::try_from(file_len)
        .map_err(|_| format!("The source picture at {} exceeds host address space", path.display()))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(byte_cap)
        .map_err(|error| format!("Could not allocate buffer to read {}: {error}", path.display()))?;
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
    /// 8-bit H.264 / AVC encoder.
    Avc(Box<RealH264Encoder>),
    /// Lossless 16-bit QuickTime PNG (`png `) encoder preserving 10/12/16-bit depth.
    LosslessPng,
}

/// Resolves whether hardware accelerators are enabled under the user's active
/// scheduling configuration (CLI `--accelerator` / `--cpu`, environment
/// `DISC_SOFTWARE` / `DISC_LIBRARY_DISABLE_ACCELERATORS`, persisted
/// `adv.accelerator`, `enc.force_software`, and `enc.device`).
///
/// Enabled by default (R20) unless the user explicitly disables accelerators.
pub(super) fn accelerators_enabled_by_policy() -> bool {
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
    let container = match extension(&settings.output).as_deref() {
        Some("mp4") => "mp4",
        Some("mov") => "mov",
        Some(other) => {
            return Err(format!(
                "The output at {} has unsupported extension '.{other}'; a video export needs a .mp4 or .mov output path",
                settings.output.display()
            ))
        }
        None => {
            return Err(format!(
                "The output at {} has no file extension; a video export needs a .mp4 or .mov output path",
                settings.output.display()
            ))
        }
    };

    let first_frame = settings.first_frame(rate)?;

    let tracks = mp4::read_tracks(source)?;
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
        ));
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
        ));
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
        "apch" | "apcn" | "apcs" | "apco" => (Source::ProRes, 10u8),
        "png " => (Source::Png, peek_png_track_depth(source, video)?),
        other => {
            return Err(format!(
                "The source video is coded as {other:?}, which the burn-in cannot read; it reads H.264, H.265, ProRes and QuickTime PNG video"
            ))
        }
    };

    let output_depth = settings.resolved_depth(Some(source_depth));
    let high_depth = output_depth > 8;
    if !high_depth && (width % 2 != 0 || height % 2 != 0) {
        return Err(format!(
            "The video track of the source is {} by {}, which is not an even size for H.264 4:2:0 encoding",
            width, height
        ));
    }
    if high_depth && container != "mov" {
        return Err(format!(
            "Preserving {output_depth}-bit video precision requires a .mov output path (H.264 .mp4 output supports 8-bit only); choose a .mov output path or set output_depth to 8"
        ));
    }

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
                ));
            }
        }
    }

    let mut topology = media_pipeline::active_topology(accelerators_enabled_by_policy());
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
    writer.set_picture_rate(media_timescale, default_delta)?;

    let (mut encoder, expected_fourcc, codec_name) = if high_depth {
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_video_codec(*b"png ", [0; 4], Vec::new());
        writer.set_video_sample_depth(48);
        if base_primaries.is_some() || base_transfer.is_some() {
            writer.set_color_info(
                base_primaries.unwrap_or(2),
                base_transfer.unwrap_or(2),
                0,
                true,
            );
        }
        (VideoEncoder::LosslessPng, "png ", "png")
    } else {
        let bitrate = (pixels * u64::from(rounded) / 4000).clamp(800, u32::MAX as u64) as u32;
        let mut config = H264EncoderConfig::new(width as usize, height as usize, rounded, bitrate);
        config.rate_control = RateControlMode::Crf { crf: 18 };
        config.color_primaries = base_primaries.and_then(|v| u8::try_from(v).ok());
        config.transfer_characteristics = base_transfer.and_then(|v| u8::try_from(v).ok());
        config.matrix_coefficients = u8::try_from(base_matrix).ok();
        config.full_range = base_full_range;
        let enc = RealH264Encoder::with_config(config);
        writer.set_video_config(enc.avcc_record());
        writer.set_color_info(
            base_primaries.unwrap_or(if base_matrix == 1 { 1 } else { 6 }),
            base_transfer.unwrap_or(if base_matrix == 1 { 1 } else { 6 }),
            base_matrix,
            base_full_range,
        );
        (VideoEncoder::Avc(Box::new(enc)), "avc1", "h264")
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
                ))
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
            write_video_frame(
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
                true,
            )?;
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
    let mut pending_avc: HashMap<usize, (media_pipeline::h264::DecodedYuvFrame, MemoryLease)> =
        HashMap::new();
    let mut ready_hevc: VecDeque<crate::legacy_footage::hevc::SignalPicture> = VecDeque::new();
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
                    let decoded = avc.decode_avcc_sample(&sample_buf)?;
                    let yuv_bytes = (decoded.y.capacity()
                        + decoded.u.capacity()
                        + decoded.v.capacity()) as u64;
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
                    ready_hevc.extend(hevc.push_signal(&sample_buf)?);
                    next += 1;
                }
                if ready_hevc.is_empty() {
                    ready_hevc.extend(hevc.flush_signal());
                }
                let signal = ready_hevc
                    .pop_front()
                    .ok_or_else(|| "The source video is missing a picture".to_string())?;
                if signal.depth > 8 && output_depth <= 8 && settings.output_depth.is_none() {
                    return Err(format!(
                        "Decoded HEVC picture carries {}-bit samples, which exceeds the 8-bit encoder",
                        signal.depth
                    ));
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
            Source::Png => {
                mp4::read_sample_into(&mut input, video, target, &mut sample_buf)?;
                let (frame, _) = crate::color_scopes::decode_still_picture(source, &sample_buf, false)?;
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
            ));
        }

        let reading = super::timecode_at(
            first_frame + u64::from(settings.slate_frames) + display_index as u64,
            rate,
            settings.drop_frame,
        );
        super::apply_overlays(&mut picture, settings, &reading, rate);
        // Encode AVC output frames using the output stream's declared matrix
        // and range so coded YUV levels always match the H.264 VUI and colr box.
        write_video_frame(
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
        elapsed_ticks = elapsed_ticks.saturating_add(u64::from(frame_duration));
        written += 1;
    }

    // Release presentation-order table and its memory reservation immediately
    // after the video loop completes.
    drop(order);

    // Transfer ownership of the duration vector and its live-capacity memory
    // reservation directly into the writer (zero copy; released when writer drops).
    let (durations_vec, durations_lease) = durations.into_parts();
    writer.take_video_durations(durations_vec, durations_lease, settings.yolo)?;

    // Stream compressed audio packets directly from source into output one
    // sample at a time (O(1) memory, zero generational re-encode loss).
    let mut audio_buf = Vec::new();
    for (track, &out_index) in audio_tracks.iter().zip(&out_audio_indices) {
        let default_spf = match track.codec.as_str() {
            "ac-3" => 1536,
            "alac" => 4096,
            _ => 1024,
        };
        let fallback_dur = track.sample_delta.max(default_spf);
        for sample_idx in 0..track.sizes.len() {
            mp4::read_sample_into(&mut input, track, sample_idx, &mut audio_buf)?;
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

    writer.finish()?;

    // Verify the finalized container (video and audio tracks) before publishing.
    let out_tracks = mp4::read_tracks(&staged)?;
    let out_video = out_tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or_else(|| "Finalized export is missing its video track".to_string())?;
    if out_video.codec != expected_fourcc
        || out_video.width != width
        || out_video.height != height
        || out_video.sizes.len() as u64 != written
        || out_video.sizes.contains(&0)
        || out_video.timescale != media_timescale
        || out_video.duration_ticks != elapsed_ticks
    {
        return Err(format!(
            "Finalized export video track failed integrity verification (codec={}, {}x{}, {} of {} frames, timescale={} expected {}, duration={} expected {})",
            out_video.codec,
            out_video.width,
            out_video.height,
            out_video.sizes.len(),
            written,
            out_video.timescale,
            media_timescale,
            out_video.duration_ticks,
            elapsed_ticks
        ));
    }
    let out_audio: Vec<&Mp4Track> = out_tracks.iter().filter(|t| t.is_audio()).collect();
    if out_audio.len() != audio_tracks.len() {
        return Err(format!(
            "Finalized export audio track count mismatch (got {}, expected {})",
            out_audio.len(),
            audio_tracks.len()
        ));
    }
    for (idx, (src_a, dst_a)) in audio_tracks.iter().zip(&out_audio).enumerate() {
        if dst_a.codec != src_a.codec
            || dst_a.sizes.len() != src_a.sizes.len()
            || dst_a.sizes.contains(&0)
        {
            return Err(format!(
                "Finalized export audio track {} failed integrity verification (codec={}, {} of {} samples)",
                idx,
                dst_a.codec,
                dst_a.sizes.len(),
                src_a.sizes.len()
            ));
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

    let first = super::timecode_at(first_frame, rate, settings.drop_frame);
    let last = super::timecode_at(
        first_frame + written.saturating_sub(1),
        rate,
        settings.drop_frame,
    );
    Ok(BurnOutcome {
        format: container,
        codec: codec_name,
        bit_depth: output_depth,
        width,
        height,
        frames: written,
        first_timecode: first.format_for(rate, settings.drop_frame),
        last_timecode: last.format_for(rate, settings.drop_frame),
        audio_tracks: audio_tracks.len(),
        accelerators_enabled: topology.accelerators_enabled,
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
                u_row[cx] = (128.0 + c_span * (cb_sum * 0.25))
                    .round()
                    .clamp(c_lo, c_hi) as u8;
                v_row[cx] = (128.0 + c_span * (cr_sum * 0.25))
                    .round()
                    .clamp(c_lo, c_hi) as u8;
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
/// duration on the source media clock.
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
) -> R<()> {
    match encoder {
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
            let pts_us = ((u128::from(elapsed_ticks) * 1_000_000) / scale)
                .min(u128::from(u64::MAX)) as u64;
            let (sample, _) = enc.encode_yuv420p(topology, &y, &u, &v, pts_us, keyframe);
            writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
        }
        VideoEncoder::LosslessPng => {
            let (frame, _lease) = picture_to_frame(picture, false, yolo)?;
            let png = crate::color_scopes::media::encode_png(&frame)?;
            writer.write_video_sample(&png, true)?;
        }
    }
    durations.push(frame_duration)?;
    Ok(())
}
