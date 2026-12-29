//! Owned measurements of decoded pictures.
//!
//! These are the readings the program used to ask an external program for.
//! The picture statistics are taken from the decoded planes, the small gray
//! pictures are made by averaging the area each one covers, and the pictures
//! of a finished file are decoded again with the owned H.264 decoder.

use std::path::Path;

use super::h264::BaselineH264Decoder;
use super::mp4;

type R<T> = Result<T, String>;

/// The readings taken from one picture.
#[derive(Debug, Clone, Copy, Default)]
pub struct SignalStats {
    /// The level below which one tenth of the luma samples fall.
    pub y_low: f64,
    /// The level below which nine tenths of the luma samples fall.
    pub y_high: f64,
    /// The mean luma level.
    pub y_avg: f64,
    /// The mean blue difference level.
    pub u_avg: f64,
    /// The mean red difference level.
    pub v_avg: f64,
    /// The mean colour saturation.
    pub sat_avg: f64,
    /// The mean change of luma from the picture before.
    pub y_dif: f64,
}

/// Take the readings of one picture.
///
/// The picture before is given so the change from it can be measured. When
/// there is no picture before, the change is zero.
pub fn signal_stats(y: &[u8], cb: &[u8], cr: &[u8], previous_y: Option<&[u8]>) -> SignalStats {
    if y.is_empty() {
        return SignalStats::default();
    }
    let mut histogram = [0u32; 256];
    let mut total: u64 = 0;
    for &sample in y {
        histogram[usize::from(sample)] += 1;
        total += u64::from(sample);
    }
    let count = y.len() as u64;
    let mut stats = SignalStats {
        y_avg: total as f64 / count as f64,
        ..SignalStats::default()
    };
    stats.y_low = percentile(&histogram, count, 10);
    stats.y_high = percentile(&histogram, count, 90);
    if !cb.is_empty() {
        let u: u64 = cb.iter().map(|&s| u64::from(s)).sum();
        stats.u_avg = u as f64 / cb.len() as f64;
    }
    if !cr.is_empty() {
        let v: u64 = cr.iter().map(|&s| u64::from(s)).sum();
        stats.v_avg = v as f64 / cr.len() as f64;
    }
    if !cb.is_empty() && !cr.is_empty() {
        let saturation: u64 = cb
            .iter()
            .zip(cr.iter())
            .map(|(&u, &v)| u64::from(u.abs_diff(v)))
            .sum();
        stats.sat_avg = saturation as f64 / cb.len() as f64;
    }
    if let Some(previous) = previous_y {
        if previous.len() == y.len() {
            let mut difference: u64 = 0;
            for (now, before) in y.iter().zip(previous.iter()) {
                difference += u64::from(now.abs_diff(*before));
            }
            stats.y_dif = difference as f64 / y.len() as f64;
        }
    }
    stats
}

/// The level below which the given share of the samples fall.
fn percentile(histogram: &[u32; 256], count: u64, share: u32) -> f64 {
    let wanted = (count * u64::from(share)) / 100;
    let mut seen = 0u64;
    for (level, &samples) in histogram.iter().enumerate() {
        seen += u64::from(samples);
        if seen >= wanted {
            return level as f64;
        }
    }
    255.0
}

/// Make a small gray picture from a luma plane.
///
/// Each part of the source is averaged, so the result holds the brightness of
/// the area it covers.
pub fn gray_plane(
    y: &[u8],
    width: usize,
    height: usize,
    out_width: usize,
    out_height: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; out_width * out_height];
    if width == 0 || height == 0 || out_width == 0 || out_height == 0 {
        return out;
    }
    for row in 0..out_height {
        let first = row * height / out_height;
        let last = ((row + 1) * height / out_height).max(first + 1).min(height);
        for column in 0..out_width {
            let first_column = column * width / out_width;
            let last_column = ((column + 1) * width / out_width)
                .max(first_column + 1)
                .min(width);
            let samples = ((last - first) * (last_column - first_column)) as u64;
            let mut total = 0u64;
            for line in first..last {
                let row_off = line * width;
                for &value in &y[row_off + first_column..row_off + last_column] {
                    total += u64::from(value);
                }
            }
            out[row * out_width + column] = if samples == 0 {
                0
            } else {
                (total / samples) as u8
            };
        }
    }
    out
}

/// The picture track of a file, and the decoder that reads it.
pub struct VideoTrack {
    /// The pictures the file holds.
    pub frames: Vec<super::h264::DecodedYuvFrame>,
    /// The width of the pictures.
    pub width: usize,
    /// The height of the pictures.
    pub height: usize,
}

/// Decode every picture of a file that holds H.264 or AV1 and deliver them in
/// display order without holding the entire track in memory.
pub fn stream_ordered_video_frames(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    mut on_frame: impl FnMut(usize, super::h264::DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    if video.codec == "av01" {
        let mut decoder = super::hardware_decode::Av1VideoDecoder::from_av1c(&video.avcc_record)?;
        let mut sample = Vec::new();
        let mut emitted = 0usize;
        for index in 0..video.sizes.len() {
            mp4::read_sample_into(file, video, index, &mut sample)?;
            for frame in decoder.decode_temporal_unit(&sample)? {
                let out_idx = emitted;
                emitted += 1;
                if !on_frame(out_idx, frame)? {
                    return Ok(());
                }
            }
        }
        return Ok(());
    }
    if matches!(video.codec.as_str(), "avc1" | "avc3") {
        return stream_ordered_avc_frames_from(file, video, 0, on_frame);
    }
    Err("The file does not hold H.264 or AV1 video".into())
}

/// Decode the H.264 samples of an MP4 track and deliver only their cropped
/// 8-bit luma planes in display order, skipping chroma reconstruction and
/// chroma deblocking on the CPU path.
pub fn stream_ordered_avc_luma(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    mut on_frame: impl FnMut(usize, &[u8], usize, usize) -> R<bool>,
) -> R<()> {
    if !matches!(video.codec.as_str(), "avc1" | "avc3") {
        return Err("The file does not hold H.264 video".into());
    }
    let has_reorder = {
        let mut decode_tick = 0i128;
        let mut prev_display = i128::MIN;
        let mut reordered = false;
        for index in 0..video.sizes.len() {
            let display = decode_tick
                + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
            if display < prev_display {
                reordered = true;
                break;
            }
            prev_display = display;
            let dur = video
                .sample_durations
                .get(index)
                .copied()
                .unwrap_or(video.sample_delta.max(1));
            decode_tick += i128::from(dur.max(1));
        }
        reordered
    };
    let mut decoder = super::hardware_decode::VideoDecoder::from_avcc(&video.avcc_record)?;
    let mut sample = Vec::new();
    if !has_reorder {
        for index in 0..video.sizes.len() {
            mp4::read_sample_into(file, video, index, &mut sample)?;
            let (y, width, height) = decoder.decode_avcc_sample_luma(&sample)?;
            if !on_frame(index, &y, width, height)? {
                return Ok(());
            }
        }
        return Ok(());
    }

    const REORDER_WINDOW: usize = 32;
    let mut window: Vec<(i128, usize, Vec<u8>, usize, usize)> =
        Vec::with_capacity(REORDER_WINDOW + 1);
    let mut decode_tick = 0i128;
    let mut emitted = 0usize;
    for index in 0..video.sizes.len() {
        mp4::read_sample_into(file, video, index, &mut sample)?;
        let (y, width, height) = decoder.decode_avcc_sample_luma(&sample)?;
        let display =
            decode_tick + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
        let dur = video
            .sample_durations
            .get(index)
            .copied()
            .unwrap_or(video.sample_delta.max(1));
        decode_tick += i128::from(dur.max(1));
        window.push((display, index, y, width, height));
        if window.len() > REORDER_WINDOW {
            let min_pos = window
                .iter()
                .enumerate()
                .min_by_key(|(_, (tick, idx, _, _, _))| (*tick, *idx))
                .map(|(pos, _)| pos)
                .unwrap_or(0);
            let (_, _, y, width, height) = window.swap_remove(min_pos);
            let out_idx = emitted;
            emitted += 1;
            if !on_frame(out_idx, &y, width, height)? {
                return Ok(());
            }
        }
    }
    window.sort_by_key(|(tick, idx, _, _, _)| (*tick, *idx));
    for (_, _, y, width, height) in window {
        let out_idx = emitted;
        emitted += 1;
        if !on_frame(out_idx, &y, width, height)? {
            return Ok(());
        }
    }
    Ok(())
}

/// Decode the H.264 samples of an MP4 track and deliver them in display order.
///
/// When the track carries B-frame composition offsets that reorder display
/// timestamps relative to decode order, a bounded 32-frame sliding window
/// restores exact display order without holding the entire track in memory.
pub fn stream_ordered_avc_frames(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    on_frame: impl FnMut(usize, super::h264::DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    stream_ordered_avc_frames_from(file, video, 0, on_frame)
}

/// Decode the H.264 samples starting at a keyframe sample.
///
/// A track without composition reordering can begin at any sync sample with a
/// fresh decoder, so only the pictures wanted from the tail of a film are
/// decoded. Tracks that reorder pictures are still decoded from the start.
pub fn stream_ordered_avc_frames_from(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    on_frame: impl FnMut(usize, super::h264::DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    stream_ordered_avc_frames_from_impl(file, video, start, true, on_frame)
}

/// Choose the sync-sample decode entry index for a reordered track when the
/// caller requests output beginning at `requested_start`.
///
/// Reordered tracks no longer decode from sample 0 when `requested_start > 0`:
/// decoding starts at the nearest sync sample at or before `requested_start`
/// and frames prior to `requested_start` are suppressed during reorder drain.
pub(crate) fn reordered_decode_start(video: &mp4::Mp4Track, requested_start: usize) -> usize {
    let clamped = requested_start.min(video.sizes.len());
    if clamped == 0 || clamped == video.sizes.len() {
        return clamped;
    }
    if video.sync_samples.is_empty() {
        return clamped;
    }
    video
        .sync_samples
        .iter()
        .filter_map(|&s| {
            let idx = s.saturating_sub(1) as usize;
            (idx <= clamped).then_some(idx)
        })
        .max()
        .unwrap_or(0)
}

/// Pure-Rust software H.264 baseline path for streaming ordered AVC frames.
pub fn stream_ordered_avc_frames_from_software(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    on_frame: impl FnMut(usize, super::h264::DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    stream_ordered_avc_frames_from_impl(file, video, start, false, on_frame)
}

enum AvcStreamDecoder {
    Hardware(super::hardware_decode::VideoDecoder),
    Software(BaselineH264Decoder),
}

impl AvcStreamDecoder {
    fn from_avcc(avcc: &[u8], allow_hardware: bool) -> R<Self> {
        if allow_hardware {
            Ok(Self::Hardware(
                super::hardware_decode::VideoDecoder::from_avcc(avcc)?,
            ))
        } else {
            Ok(Self::Software(BaselineH264Decoder::from_avcc(avcc)?))
        }
    }

    fn decode_avcc_sample(&mut self, sample: &[u8]) -> R<super::h264::DecodedYuvFrame> {
        match self {
            Self::Hardware(dec) => dec.decode_avcc_sample(sample),
            Self::Software(dec) => dec.decode_avcc_sample(sample),
        }
    }
}

fn stream_ordered_avc_frames_from_impl(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    allow_hardware: bool,
    mut on_frame: impl FnMut(usize, super::h264::DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    if !matches!(video.codec.as_str(), "avc1" | "avc3") {
        return Err("The file does not hold H.264 video".into());
    }
    let has_reorder = {
        let mut decode_tick = 0i128;
        let mut prev_display = i128::MIN;
        let mut reordered = false;
        for index in 0..video.sizes.len() {
            let display = decode_tick
                + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
            if display < prev_display {
                reordered = true;
                break;
            }
            prev_display = display;
            let dur = video
                .sample_durations
                .get(index)
                .copied()
                .unwrap_or(video.sample_delta.max(1));
            decode_tick += i128::from(dur.max(1));
        }
        reordered
    };
    let mut decoder = AvcStreamDecoder::from_avcc(&video.avcc_record, allow_hardware)?;
    let requested_start = start.min(video.sizes.len());
    if requested_start >= video.sizes.len() {
        return Ok(());
    }
    if !has_reorder {
        for index in requested_start..video.sizes.len() {
            let sample = mp4::read_sample(file, video, index)?;
            let frame = decoder.decode_avcc_sample(&sample)?;
            if !on_frame(index, frame)? {
                return Ok(());
            }
        }
        return Ok(());
    }

    const REORDER_WINDOW: usize = 32;
    let decode_start = reordered_decode_start(video, requested_start);
    let mut window: Vec<(i128, usize, super::h264::DecodedYuvFrame)> =
        Vec::with_capacity(REORDER_WINDOW + 1);
    let mut decode_tick = 0i128;
    for index in 0..decode_start {
        let dur = video
            .sample_durations
            .get(index)
            .copied()
            .unwrap_or(video.sample_delta.max(1));
        decode_tick += i128::from(dur.max(1));
    }
    let min_display_tick = if requested_start > decode_start {
        let mut req_tick = decode_tick;
        for index in decode_start..requested_start {
            let dur = video
                .sample_durations
                .get(index)
                .copied()
                .unwrap_or(video.sample_delta.max(1));
            req_tick += i128::from(dur.max(1));
        }
        req_tick
            + i128::from(
                video
                    .composition_offsets
                    .get(requested_start)
                    .copied()
                    .unwrap_or(0),
            )
    } else {
        i128::MIN
    };
    let mut emitted = 0usize;
    for index in decode_start..video.sizes.len() {
        let sample = mp4::read_sample(file, video, index)?;
        let frame = decoder.decode_avcc_sample(&sample)?;
        let display =
            decode_tick + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
        let dur = video
            .sample_durations
            .get(index)
            .copied()
            .unwrap_or(video.sample_delta.max(1));
        decode_tick += i128::from(dur.max(1));
        window.push((display, index, frame));
        if window.len() > REORDER_WINDOW {
            let min_pos = window
                .iter()
                .enumerate()
                .min_by_key(|(_, (tick, idx, _))| (*tick, *idx))
                .map(|(pos, _)| pos)
                .unwrap_or(0);
            let (frame_display, _, next_frame) = window.swap_remove(min_pos);
            if frame_display < min_display_tick {
                continue;
            }
            let out_idx = requested_start + emitted;
            emitted += 1;
            if !on_frame(out_idx, next_frame)? {
                return Ok(());
            }
        }
    }
    window.sort_by_key(|(tick, idx, _)| (*tick, *idx));
    for (frame_display, _, next_frame) in window {
        if frame_display < min_display_tick {
            continue;
        }
        let out_idx = requested_start + emitted;
        emitted += 1;
        if !on_frame(out_idx, next_frame)? {
            return Ok(());
        }
    }
    Ok(())
}

pub fn decode_video(path: &Path) -> R<VideoTrack> {
    decode_video_impl(path, true)
}

/// Pure-Rust CPU software baseline decode of an MP4 video track.
pub fn decode_video_software(path: &Path) -> R<VideoTrack> {
    decode_video_impl(path, false)
}

fn decode_video_impl(path: &Path, allow_hardware: bool) -> R<VideoTrack> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The file has no picture track")?;
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    if video.codec == "av01" {
        let mut frames = Vec::with_capacity(video.sizes.len());
        if allow_hardware {
            let mut decoder =
                super::hardware_decode::Av1VideoDecoder::from_av1c(&video.avcc_record)?;
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut file, video, index)?;
                frames.extend(decoder.decode_temporal_unit(&sample)?);
            }
        } else {
            let mut decoder = super::av1::SoftwareAv1Decoder::from_av1c(&video.avcc_record)?;
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut file, video, index)?;
                frames.extend(decoder.decode_temporal_unit(&sample)?);
            }
        }
        return Ok(VideoTrack {
            width: video.width as usize,
            height: video.height as usize,
            frames,
        });
    }
    let mut frames = Vec::with_capacity(video.sizes.len());
    stream_ordered_avc_frames_from_impl(&mut file, video, 0, allow_hardware, |_, frame| {
        frames.push(frame);
        Ok(true)
    })?;
    Ok(VideoTrack {
        width: video.width as usize,
        height: video.height as usize,
        frames,
    })
}

/// Count the pictures a file holds by decoding it.
///
/// The number of pictures is returned. A file that cannot be decoded is
/// reported, so a file that was never finished is not counted as finished.
pub fn count_decoded_frames(path: &Path) -> R<u64> {
    count_decoded_frames_with_progress(path, None, 0)
}

/// Count every decoded picture, optionally reporting progress to a file.
///
/// The progress file uses the same out_time_us line the queue already reads
/// during verification, so a long frame-by-frame check shows real movement
/// instead of staying at zero until it finishes.
pub fn count_decoded_frames_with_progress(
    path: &Path,
    progress: Option<&Path>,
    duration_us: u64,
) -> R<u64> {
    count_decoded_frames_with_progress_impl(path, progress, duration_us, true)
}

/// Pure-Rust multicore CPU software frame verification and count.
pub fn count_decoded_frames_software_with_progress(
    path: &Path,
    progress: Option<&Path>,
    duration_us: u64,
) -> R<u64> {
    count_decoded_frames_with_progress_impl(path, progress, duration_us, false)
}

fn count_decoded_frames_with_progress_impl(
    path: &Path,
    progress: Option<&Path>,
    duration_us: u64,
    allow_hardware: bool,
) -> R<u64> {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The file has no picture track")?;
    if video.codec == "av01" {
        let total = video.sizes.len();
        let mut file =
            std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
        let mut count = 0u64;
        let mut sample = Vec::new();
        if allow_hardware {
            let mut decoder =
                super::hardware_decode::Av1VideoDecoder::from_av1c(&video.avcc_record)?;
            for index in 0..total {
                mp4::read_sample_into(&mut file, video, index, &mut sample)?;
                count += decoder.decode_temporal_unit_checked(&sample)? as u64;
                if let Some(target) = progress {
                    if index % 64 == 63 {
                        let us = if total > 0 {
                            (u128::from(duration_us) * u128::from(count) / u128::from(total as u64))
                                as u64
                        } else {
                            0
                        };
                        let _ = std::fs::write(target, format!("out_time_us={us}\n"));
                    }
                }
            }
        } else {
            let mut decoder = super::av1::SoftwareAv1Decoder::from_av1c(&video.avcc_record)?;
            for index in 0..total {
                mp4::read_sample_into(&mut file, video, index, &mut sample)?;
                count += decoder.decode_temporal_unit(&sample)?.len() as u64;
                if let Some(target) = progress {
                    if index % 64 == 63 {
                        let us = if total > 0 {
                            (u128::from(duration_us) * u128::from(count) / u128::from(total as u64))
                                as u64
                        } else {
                            0
                        };
                        let _ = std::fs::write(target, format!("out_time_us={us}\n"));
                    }
                }
            }
        }
        if let Some(target) = progress {
            let _ = std::fs::write(target, format!("out_time_us={duration_us}\n"));
        }
        return Ok(count);
    }
    if !matches!(video.codec.as_str(), "avc1" | "avc3") {
        return Err("The file does not hold H.264 or AV1 video".into());
    }
    let total = video.sizes.len();
    let progress_path = progress.map(|p| p.to_path_buf());
    let report = |decoded: u64| {
        if let Some(target) = progress_path.as_deref() {
            let us = if total > 0 {
                (u128::from(duration_us) * u128::from(decoded) / u128::from(total as u64)) as u64
            } else {
                0
            };
            let _ = std::fs::write(target, format!("out_time_us={us}\n"));
        }
    };
    // Every keyframe starts a closed GOP in the delivered stream, so each
    // segment can be decoded on its own decoder in parallel. The pictures are
    // still counted one by one, and any error falls back to the full scan.
    let independent = total >= 256
        && video.sync_samples.first().copied() == Some(1)
        && video.composition_offsets.iter().all(|&offset| offset == 0)
        && video
            .sync_samples
            .iter()
            .all(|&sample| sample >= 1 && sample as usize <= total);
    if independent {
        let mut starts: Vec<usize> = video
            .sync_samples
            .iter()
            .map(|&sample| sample as usize - 1)
            .collect();
        starts.sort_unstable();
        starts.dedup();
        if starts.first() == Some(&0) {
            let mut segments = Vec::with_capacity(starts.len());
            for (index, &first) in starts.iter().enumerate() {
                let end = starts.get(index + 1).copied().unwrap_or(total);
                if first < end {
                    segments.push((first, end));
                }
            }
            let workers = std::thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(4)
                .min(segments.len())
                .min(12);
            if workers > 1 {
                let next = std::sync::atomic::AtomicUsize::new(0);
                let done = AtomicU64::new(0);
                let stop = AtomicBool::new(false);
                let results: Vec<Result<u64, String>> = std::thread::scope(|scope| {
                    let reporter = progress_path.clone().map(|target| {
                        let done = &done;
                        let stop = &stop;
                        scope.spawn(move || loop {
                            let decoded = done.load(Ordering::Relaxed);
                            let us = if total > 0 {
                                (u128::from(duration_us) * u128::from(decoded)
                                    / u128::from(total as u64))
                                    as u64
                            } else {
                                0
                            };
                            let _ = std::fs::write(&target, format!("out_time_us={us}\n"));
                            if stop.load(Ordering::Relaxed) {
                                break;
                            }
                            std::thread::sleep(std::time::Duration::from_millis(500));
                        })
                    });
                    let mut handles = Vec::with_capacity(workers);
                    for _ in 0..workers {
                        let next = &next;
                        let done = &done;
                        let segments = &segments;
                        handles.push(scope.spawn(move || -> Result<u64, String> {
                            let mut file = std::fs::File::open(path)
                                .map_err(|e| format!("Cannot read the file: {e}"))?;
                            let mut count = 0u64;
                            let mut sample = Vec::new();
                            loop {
                                let segment = next.fetch_add(1, Ordering::Relaxed);
                                let Some(&(first, end)) = segments.get(segment) else {
                                    break;
                                };
                                // Multi-threaded GOP verification intentionally uses per-worker
                                // pure-Rust decoders to avoid creating N concurrent Vulkan devices
                                // on one verification pass; single-stream scans use VideoDecoder.
                                let mut decoder =
                                    BaselineH264Decoder::from_avcc(&video.avcc_record)?;
                                for index in first..end {
                                    mp4::read_sample_into(&mut file, video, index, &mut sample)?;
                                    decoder.decode_avcc_sample_checked(&sample)?;
                                    count += 1;
                                    done.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            Ok(count)
                        }));
                    }
                    let results: Vec<Result<u64, String>> = handles
                        .into_iter()
                        .map(|handle| {
                            handle.join().unwrap_or_else(|_| {
                                Err("The picture check stopped unexpectedly".into())
                            })
                        })
                        .collect();
                    stop.store(true, Ordering::Relaxed);
                    if let Some(handle) = reporter {
                        let _ = handle.join();
                    }
                    results
                });
                let mut counted = 0u64;
                let mut ok = true;
                for result in results {
                    match result {
                        Ok(count) => counted += count,
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && counted == total as u64 {
                    report(counted);
                    return Ok(counted);
                }
            }
        }
    }
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut count = 0u64;
    let mut sample = Vec::new();
    if allow_hardware {
        let mut decoder = super::hardware_decode::VideoDecoder::from_avcc(&video.avcc_record)?;
        for index in 0..total {
            mp4::read_sample_into(&mut file, video, index, &mut sample)?;
            decoder.decode_avcc_sample_checked(&sample)?;
            count += 1;
            if index % 256 == 255 {
                report(count);
            }
        }
    } else {
        let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)?;
        for index in 0..total {
            mp4::read_sample_into(&mut file, video, index, &mut sample)?;
            decoder.decode_avcc_sample_checked(&sample)?;
            count += 1;
            if index % 256 == 255 {
                report(count);
            }
        }
    }
    report(count);
    Ok(count)
}

/// Count the pictures a file holds by reading its track table.
///
/// The count comes from the table of the picture track, so it is cheap and
/// it works for every codec.
pub fn count_pictures(path: &Path) -> R<u64> {
    if matches!(
        super::source::detect(path),
        Ok(super::source::SourceKind::Matroska)
    ) {
        return super::containers::count_matroska_video_frames(path);
    }
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The file has no picture track")?;
    Ok(video.sizes.len() as u64)
}

/// The digest of a Dolby Digital track, taken over the frames it holds.
///
/// The frames are read as they stand, so a track that was carried across
/// unchanged is recognised as the same sound.
pub fn ac3_digest(data: &[u8]) -> String {
    let split = super::ac3::split_syncframes(data);
    let mut frames = Vec::new();
    for frame in &split.frames {
        frames.extend_from_slice(frame);
    }
    super::ps::audio_digest(&frames)
}

/// The digest of every sound track a file holds.
///
/// The samples of each track are read back from the file and hashed as they
/// stand, so a track that was carried across unchanged is recognised as the
/// same sound.
pub fn audio_track_digests(path: &Path) -> R<Vec<String>> {
    use sha2::{Digest, Sha256};
    let tracks = mp4::read_tracks(path)?;
    let mut out = Vec::new();
    for track in tracks.iter().filter(|t| t.is_audio()) {
        let mut file =
            std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
        let mut hasher = Sha256::new();
        for index in 0..track.sizes.len() {
            let sample = mp4::read_sample(&mut file, track, index)?;
            hasher.update(&sample);
        }
        out.push(format!("SHA256={:x}", hasher.finalize()));
    }
    Ok(out)
}

/// The digest of the picture track of a file.
///
/// The samples are read back from the file and hashed as they stand, so a
/// picture track that was carried across unchanged is recognised as the same
/// picture.
pub fn video_track_digest(path: &Path) -> R<String> {
    use sha2::{Digest, Sha256};
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The file has no picture track")?;
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut hasher = Sha256::new();
    for index in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, index)?;
        hasher.update(&sample);
    }
    Ok(format!("SHA256={:x}", hasher.finalize()))
}

/// The small gray pictures at the end of a file.
///
/// The file is decoded and the last pictures are made small and gray, which
/// is what the ending check reads.
pub fn gray_tail(path: &Path, count: usize, width: usize, height: usize) -> R<Vec<u8>> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The file has no picture track")?;
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    // Start at the last keyframe that still leaves every wanted picture in
    // the tail, so a long film does not have to be decoded from its opening.
    let len = video.sizes.len();
    let mut start = 0usize;
    if len > count && !video.sync_samples.is_empty() {
        let last_start = len - count;
        for &sample in &video.sync_samples {
            let index = usize::try_from(sample.saturating_sub(1)).unwrap_or(usize::MAX);
            if index <= last_start {
                start = index;
            } else {
                break;
            }
        }
    }
    // Only the last pictures are held, so a long film does not have to fit
    // in memory to have its ending looked at.
    let mut kept: std::collections::VecDeque<super::h264::DecodedYuvFrame> =
        std::collections::VecDeque::with_capacity(count.max(1) + 1);
    stream_ordered_avc_frames_from(&mut file, video, start, |_, frame| {
        kept.push_back(frame);
        if kept.len() > count {
            kept.pop_front();
        }
        Ok(true)
    })?;
    let mut out = Vec::new();
    for frame in &kept {
        out.extend_from_slice(&gray_plane(
            &frame.y,
            frame.width,
            frame.height,
            width,
            height,
        ));
    }
    Ok(out)
}

/// Decode the pictures of a program stream, handing them out one at a time.
///
/// The reading starts at the given byte of the source, so a part of a film
/// can be looked at on its own. The callback is given each picture and
/// returns false to stop the reading.
pub fn program_pictures(
    path: &Path,
    offset: u64,
    mut picture: impl FnMut(&super::mpeg2::DecodedFrame) -> R<bool>,
) -> R<()> {
    let mut demuxer = super::ps::PsDemuxer::open_at(path, offset)?;
    let mut reader = super::mpeg2::Mpeg2Reader::new();
    while let Some(chunk) = demuxer.next_chunk()? {
        if chunk.kind != super::ps::EsKind::Video {
            continue;
        }
        reader.push(&chunk.data);
        if !hand_over(&mut reader, &mut picture)? {
            return Ok(());
        }
    }
    reader.finish();
    hand_over(&mut reader, &mut picture)?;
    Ok(())
}

/// Decode the pictures of a bare MPEG-2 stream, handing them out one at a
/// time.
///
/// The callback is given each picture and returns false to stop the reading.
pub fn elementary_pictures(
    path: &Path,
    mut picture: impl FnMut(&super::mpeg2::DecodedFrame) -> R<bool>,
) -> R<()> {
    let data = std::fs::read(path).map_err(|e| format!("Cannot read the source: {e}"))?;
    let mut reader = super::mpeg2::Mpeg2Reader::new();
    reader.push(&data);
    reader.finish();
    hand_over(&mut reader, &mut picture)?;
    Ok(())
}

/// Hand the pictures the reader holds to the caller, stopping when it says so.
fn hand_over(
    reader: &mut super::mpeg2::Mpeg2Reader,
    picture: &mut impl FnMut(&super::mpeg2::DecodedFrame) -> R<bool>,
) -> R<bool> {
    loop {
        let pictures = reader.next_pictures()?;
        if pictures.is_empty() {
            return Ok(true);
        }
        for frame in pictures {
            if !picture(&frame)? {
                return Ok(false);
            }
        }
    }
}

/// Take the readings of the pictures of a program stream.
///
/// The pictures before the given index are left out and every step-th
/// picture after that is left out as well, so the readings are spread
/// through the part of the film that is measured. The reading stops once
/// the given number of pictures has been read.
pub fn program_stats(
    path: &Path,
    offset: u64,
    first: usize,
    step: usize,
    count: usize,
) -> R<Vec<SignalStats>> {
    let mut readings = Vec::new();
    let mut index = 0usize;
    let mut previous: Option<Vec<u8>> = None;
    program_pictures(path, offset, |frame| {
        index += 1;
        let wanted = index > first && (step < 2 || index % step != 0);
        let reading = signal_stats(&frame.y, &frame.cb, &frame.cr, previous.as_deref());
        previous = Some(frame.y.clone());
        if wanted {
            readings.push(reading);
        }
        Ok(readings.len() < count.max(1))
    })?;
    Ok(readings)
}

/// The small gray pictures of a program stream.
///
/// The pictures are decoded and made small and gray, so a film can be
/// checked without holding all of it in memory.
pub fn program_gray(
    path: &Path,
    offset: u64,
    count: usize,
    width: usize,
    height: usize,
) -> R<Vec<u8>> {
    let mut out = Vec::new();
    let wanted = count * width * height;
    program_pictures(path, offset, |frame| {
        out.extend_from_slice(&gray_plane(
            &frame.y,
            frame.width,
            frame.height,
            width,
            height,
        ));
        Ok(out.len() < wanted)
    })?;
    out.truncate(wanted);
    Ok(out)
}

/// The small gray pictures at the end of a bare MPEG-2 stream.
///
/// Only the end of the stream is read, so a long film does not have to be
/// held in memory to look at its last pictures. The reading starts at the
/// last sequence header, because a picture cannot be decoded without the
/// header that describes it.
pub fn elementary_gray_tail(path: &Path, count: usize, width: usize, height: usize) -> R<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let size = std::fs::metadata(path)
        .map_err(|e| format!("Cannot read the source: {e}"))?
        .len();
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the source: {e}"))?;
    file.seek(SeekFrom::Start(size.saturating_sub(4 * 1024 * 1024)))
        .map_err(|e| format!("Cannot read the source: {e}"))?;
    let mut data = Vec::new();
    file.read_to_end(&mut data)
        .map_err(|e| format!("Cannot read the source: {e}"))?;
    let sequence = data
        .windows(4)
        .position(|window| window == [0, 0, 1, 179])
        .unwrap_or(0);
    let mut reader = super::mpeg2::Mpeg2Reader::new();
    reader.push(&data[sequence..]);
    reader.finish();
    let mut out = Vec::new();
    let wanted = count * width * height;
    let mut picture = |frame: &super::mpeg2::DecodedFrame| {
        out.extend_from_slice(&gray_plane(
            &frame.y,
            frame.width,
            frame.height,
            width,
            height,
        ));
        Ok(out.len() < wanted)
    };
    hand_over(&mut reader, &mut picture)?;
    let start = out.len().saturating_sub(wanted);
    Ok(out[start..].to_vec())
}

/// The small gray pictures at the end of a program stream.
///
/// The reading starts close to the end of the source, so the end of a film
/// can be checked without reading the whole of it.
pub fn program_gray_tail(
    path: &Path,
    seconds: u64,
    count: usize,
    width: usize,
    height: usize,
) -> R<Vec<u8>> {
    let size = std::fs::metadata(path)
        .map_err(|e| format!("Cannot read the source: {e}"))?
        .len();
    let ticks = super::ps::duration_ticks(path)?;
    let length = (ticks / 10_000).max(1);
    let rate = size / length.max(1);
    let tail = rate.saturating_mul(seconds).min(size);
    let offset = size.saturating_sub(tail);
    let mut out = Vec::new();
    let wanted = count * width * height;
    program_pictures(path, offset, |frame| {
        out.extend_from_slice(&gray_plane(
            &frame.y,
            frame.width,
            frame.height,
            width,
            height,
        ));
        Ok(out.len() < wanted)
    })?;
    // Only the pictures at the very end are wanted, so the ones that came
    // before them are dropped.
    let start = out.len().saturating_sub(wanted);
    Ok(out[start..].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_picture_reads_the_same_at_every_level() {
        let y = vec![128u8; 64];
        let stats = signal_stats(&y, &[128; 16], &[128; 16], None);
        assert_eq!(stats.y_avg, 128.0);
        assert_eq!(stats.y_low, 128.0);
        assert_eq!(stats.y_high, 128.0);
        assert_eq!(stats.u_avg, 128.0);
        assert_eq!(stats.v_avg, 128.0);
        assert_eq!(stats.y_dif, 0.0);
    }

    #[test]
    fn the_change_from_the_picture_before_is_measured() {
        let first = vec![10u8; 16];
        let second = vec![30u8; 16];
        let stats = signal_stats(&second, &[0; 4], &[0; 4], Some(&first));
        assert_eq!(stats.y_dif, 20.0);
    }

    #[test]
    fn a_small_gray_picture_holds_the_brightness_of_the_area_it_covers() {
        // Four quadrants: the first and the last are bright.
        let mut y = vec![0u8; 4 * 4];
        for row in 0..2 {
            for column in 0..2 {
                y[row * 4 + column] = 200;
            }
        }
        for row in 2..4 {
            for column in 2..4 {
                y[row * 4 + column] = 200;
            }
        }
        let gray = gray_plane(&y, 4, 4, 2, 2);
        assert_eq!(gray.len(), 4);
        assert_eq!(gray[0], 200);
        assert_eq!(gray[1], 0);
        assert_eq!(gray[2], 0);
        assert_eq!(gray[3], 200);
    }

    #[test]
    fn a_picture_that_is_all_black_reads_as_black() {
        let gray = gray_plane(&vec![0u8; 16], 4, 4, 2, 2);
        assert!(gray.iter().all(|&v| v == 0));
    }

    #[test]
    fn av1_mp4_roundtrip_decodes_via_analysis_pipeline() {
        use super::super::av1::RealAv1Encoder;
        use super::super::mp4::Mp4Writer;
        use super::super::types::MediaTags;

        let (w, h) = (64usize, 64usize);
        let mut enc = RealAv1Encoder::new(w, h, 30, 18, 0);
        let y0 = vec![144u8; w * h];
        let u0 = vec![112u8; (w / 2) * (h / 2)];
        let v0 = vec![148u8; (w / 2) * (h / 2)];
        let y1 = vec![96u8; w * h];
        let u1 = vec![140u8; (w / 2) * (h / 2)];
        let v1 = vec![104u8; (w / 2) * (h / 2)];

        let tu0 = enc.encode_yuv420p(&y0, &u0, &v0, true, true, 0xFF).unwrap();
        let tu1 = enc.encode_yuv420p(&y1, &u1, &v1, false, true, 1).unwrap();
        let tu2 = enc.encode_show_existing_frame(0);

        let dir = std::env::temp_dir().join(format!(
            "disc_library_av1_mp4_roundtrip_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let mp4_path = dir.join("av1_test.mp4");

        let mut writer = Mp4Writer::create(
            &mp4_path,
            w as u32,
            h as u32,
            30,
            &MediaTags::default(),
            &[],
        )
        .expect("create av01 MP4");
        writer.set_video_codec(*b"av01", *b"av1C", enc.av1c_record());
        writer
            .write_video_sample(&tu0, true)
            .expect("write keyframe");
        writer.write_video_sample(&tu1, false).expect("write inter");
        writer
            .write_video_sample(&tu2, false)
            .expect("write show_existing");
        writer.finish().expect("finish av01 MP4");

        let track = decode_video(&mp4_path).expect("decode_video decodes av01 MP4");
        assert_eq!(track.frames.len(), 3);
        assert_eq!((track.width, track.height), (w, h));
        assert!((f64::from(track.frames[0].y[0]) - 144.0).abs() < 4.0);
        assert!((f64::from(track.frames[1].y[0]) - 96.0).abs() < 4.0);
        assert!((f64::from(track.frames[2].y[0]) - 96.0).abs() < 4.0);

        let counted =
            count_decoded_frames(&mp4_path).expect("count_decoded_frames decodes av01 MP4");
        assert_eq!(counted, 3);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
