//! Decoding the picture track of a file with measured hardware-first routing.
//!
//! When the active accelerator policy enables GPU hardware video decoding and
//! the host adapter supports the stream, the operating system's hardware
//! decoder executes and records a measured execution receipt. Whenever hardware
//! is disabled (`--accelerator cpu`), over the active R16 memory budget, or
//! declines a stream, the product's own multicore CPU decoder runs and the
//! exact fallback reason and measured execution telemetry are preserved.

use std::path::Path;
use std::time::Instant;

use disc_os_ffi::d3d11va::{BitDepth, VideoCodec};

use super::analysis::{self, VideoTrack};
use super::h264::DecodedYuvFrame;
use super::hw_decode::{self, DecodeExecutionReceipt, DecoderChoice, HardwareH264};
use super::mp4;

type R<T> = Result<T, String>;

/// Decode the picture track of a file in display order.
pub fn decode_video(path: &Path) -> R<VideoTrack> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The file has no picture track")?;
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut frames = Vec::with_capacity(video.sizes.len());
    stream_ordered_avc_frames_from(&mut file, video, 0, |_, frame| {
        frames.push(frame);
        Ok(true)
    })?;
    Ok(VideoTrack {
        width: video.width as usize,
        height: video.height as usize,
        frames,
    })
}

/// Stream the H.264 pictures of an MP4 track in display order, preferring the
/// hardware decoder when enabled by policy and falling back truthfully to CPU.
pub fn stream_ordered_avc_frames(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    stream_ordered_avc_frames_from(file, video, 0, on_frame)
}

/// Stream the H.264 pictures of an MP4 track starting from `start` in display
/// order, preferring hardware decode when enabled by policy and preserving
/// exact fallback diagnostics and measured execution receipts.
pub fn stream_ordered_avc_frames_from(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    mut on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    if !matches!(video.codec.as_str(), "avc1" | "avc3") {
        return Err("The file does not hold H.264 video".into());
    }
    let plan = hw_decode::plan(VideoCodec::H264, BitDepth::Eight);
    if plan.choice == DecoderChoice::Hardware {
        let started = Instant::now();
        let mut emitted_by_hw = 0usize;
        match stream_ordered_hardware_frames_from(file, video, start, |idx, frame| {
            emitted_by_hw += 1;
            on_frame(idx, frame)
        }) {
            Ok(hw_stats) => {
                hw_decode::record_execution(DecodeExecutionReceipt {
                    codec: VideoCodec::H264.label().to_owned(),
                    planned_decoder: "hardware".to_owned(),
                    actual_decoder: "hardware".to_owned(),
                    adapter: hw_stats.adapter,
                    frames_decoded: hw_stats.frames_decoded,
                    bytes_read_back: hw_stats.bytes_read_back,
                    surface_pool_bytes: hw_stats.surface_pool_bytes,
                    unified_memory: hw_stats.unified_memory,
                    elapsed_ms: (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                    fallback_reason: None,
                });
                return Ok(());
            }
            Err(hw_err) => {
                // Fall back truthfully to the product's own software decoder,
                // skipping any frames already delivered to `on_frame` so the
                // consumer never receives duplicates.
                let sw_started = Instant::now();
                let mut sw_seen = 0usize;
                let mut sw_frames = 0u64;
                let sw_res =
                    analysis::stream_ordered_avc_frames_from_software(file, video, start, |idx, frame| {
                        sw_seen += 1;
                        if sw_seen <= emitted_by_hw {
                            return Ok(true);
                        }
                        sw_frames += 1;
                        on_frame(idx, frame)
                    });
                hw_decode::record_execution(DecodeExecutionReceipt {
                    codec: VideoCodec::H264.label().to_owned(),
                    planned_decoder: "hardware".to_owned(),
                    actual_decoder: "software".to_owned(),
                    adapter: String::new(),
                    frames_decoded: sw_frames.max(emitted_by_hw as u64),
                    bytes_read_back: 0,
                    surface_pool_bytes: 0,
                    unified_memory: false,
                    elapsed_ms: (sw_started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                    fallback_reason: Some(hw_err),
                });
                return sw_res;
            }
        }
    }

    let started = Instant::now();
    let mut sw_frames = 0u64;
    let sw_res =
        analysis::stream_ordered_avc_frames_from_software(file, video, start, |idx, frame| {
            sw_frames += 1;
            on_frame(idx, frame)
        });
    hw_decode::record_execution(DecodeExecutionReceipt {
        codec: VideoCodec::H264.label().to_owned(),
        planned_decoder: "software".to_owned(),
        actual_decoder: "software".to_owned(),
        adapter: String::new(),
        frames_decoded: sw_frames,
        bytes_read_back: 0,
        surface_pool_bytes: 0,
        unified_memory: false,
        elapsed_ms: (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
        fallback_reason: None,
    });
    sw_res
}

/// Count every decoded picture of an H.264 MP4 file, preferring hardware decode
/// when enabled by policy and falling back truthfully to multicore software.
pub fn count_decoded_frames(path: &Path) -> R<u64> {
    count_decoded_frames_with_progress(path, None, 0)
}

/// Count every decoded picture of an H.264 MP4 file, using hardware decode
/// when enabled by policy and falling back truthfully to multicore software.
pub fn count_decoded_frames_with_progress(
    path: &Path,
    progress: Option<&Path>,
    duration_us: u64,
) -> R<u64> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The file has no picture track")?;
    if !matches!(video.codec.as_str(), "avc1" | "avc3") {
        return Err("The file does not hold H.264 video".into());
    }
    let total = video.sizes.len();
    let plan = hw_decode::plan(VideoCodec::H264, BitDepth::Eight);
    if plan.choice == DecoderChoice::Hardware {
        let started = Instant::now();
        match count_hardware_frames(path, video, progress, duration_us) {
            Ok((counted, hw_stats)) if counted == total as u64 => {
                hw_decode::record_execution(DecodeExecutionReceipt {
                    codec: VideoCodec::H264.label().to_owned(),
                    planned_decoder: "hardware".to_owned(),
                    actual_decoder: "hardware".to_owned(),
                    adapter: hw_stats.adapter,
                    frames_decoded: hw_stats.frames_decoded,
                    bytes_read_back: hw_stats.bytes_read_back,
                    surface_pool_bytes: hw_stats.surface_pool_bytes,
                    unified_memory: hw_stats.unified_memory,
                    elapsed_ms: (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                    fallback_reason: None,
                });
                return Ok(counted);
            }
            Ok((counted, _)) => {
                let reason = format!(
                    "hardware decoder counted {counted} pictures, expected {total}; verifying in software"
                );
                let sw_started = Instant::now();
                let res = analysis::count_decoded_frames_software_with_progress(
                    path,
                    progress,
                    duration_us,
                );
                hw_decode::record_execution(DecodeExecutionReceipt {
                    codec: VideoCodec::H264.label().to_owned(),
                    planned_decoder: "hardware".to_owned(),
                    actual_decoder: "software".to_owned(),
                    adapter: String::new(),
                    frames_decoded: res.as_ref().copied().unwrap_or(0),
                    bytes_read_back: 0,
                    surface_pool_bytes: 0,
                    unified_memory: false,
                    elapsed_ms: (sw_started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                    fallback_reason: Some(reason),
                });
                return res;
            }
            Err(hw_err) => {
                let sw_started = Instant::now();
                let res = analysis::count_decoded_frames_software_with_progress(
                    path,
                    progress,
                    duration_us,
                );
                hw_decode::record_execution(DecodeExecutionReceipt {
                    codec: VideoCodec::H264.label().to_owned(),
                    planned_decoder: "hardware".to_owned(),
                    actual_decoder: "software".to_owned(),
                    adapter: String::new(),
                    frames_decoded: res.as_ref().copied().unwrap_or(0),
                    bytes_read_back: 0,
                    surface_pool_bytes: 0,
                    unified_memory: false,
                    elapsed_ms: (sw_started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                    fallback_reason: Some(hw_err),
                });
                return res;
            }
        }
    }

    let started = Instant::now();
    let res = analysis::count_decoded_frames_software_with_progress(path, progress, duration_us);
    hw_decode::record_execution(DecodeExecutionReceipt {
        codec: VideoCodec::H264.label().to_owned(),
        planned_decoder: "software".to_owned(),
        actual_decoder: "software".to_owned(),
        adapter: String::new(),
        frames_decoded: res.as_ref().copied().unwrap_or(0),
        bytes_read_back: 0,
        surface_pool_bytes: 0,
        unified_memory: false,
        elapsed_ms: (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
        fallback_reason: None,
    });
    res
}

struct HardwareRunStats {
    adapter: String,
    frames_decoded: u64,
    bytes_read_back: u64,
    surface_pool_bytes: u64,
    unified_memory: bool,
}

fn count_hardware_frames(
    path: &Path,
    video: &mp4::Mp4Track,
    progress: Option<&Path>,
    duration_us: u64,
) -> R<(u64, HardwareRunStats)> {
    let total = video.sizes.len();
    let mut decoder = HardwareH264::from_avcc(&video.avcc_record)?;
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut count = 0u64;
    let mut sample = Vec::new();
    for index in 0..total {
        mp4::read_sample_into(&mut file, video, index, &mut sample)?;
        if decoder.decode_avcc_sample(&sample)?.is_some() {
            count += 1;
        }
        if let Some(target) = progress {
            if index % 64 == 63 || index + 1 == total {
                let us = if total > 0 {
                    (u128::from(duration_us) * u128::from(count) / u128::from(total as u64)) as u64
                } else {
                    0
                };
                let _ = std::fs::write(target, format!("out_time_us={us}\n"));
            }
        }
    }
    Ok((
        count,
        HardwareRunStats {
            adapter: decoder.adapter().to_owned(),
            frames_decoded: decoder.frames_decoded(),
            bytes_read_back: decoder.bytes_read_back(),
            surface_pool_bytes: decoder.surface_pool_bytes(),
            unified_memory: decoder.unified_memory(),
        },
    ))
}

/// Decode the H.264 samples of an MP4 track with the operating system's
/// hardware decoder and deliver them in display order.
fn stream_ordered_hardware_frames_from(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    mut on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> R<HardwareRunStats> {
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
    let mut decoder = HardwareH264::from_avcc(&video.avcc_record)?;
    let start = if has_reorder {
        0
    } else {
        start.min(video.sizes.len())
    };
    if !has_reorder {
        for index in start..video.sizes.len() {
            let sample = mp4::read_sample(file, video, index)?;
            let Some(frame) = decoder.decode_avcc_sample(&sample)? else {
                continue;
            };
            if !on_frame(index, frame)? {
                break;
            }
        }
        return Ok(HardwareRunStats {
            adapter: decoder.adapter().to_owned(),
            frames_decoded: decoder.frames_decoded(),
            bytes_read_back: decoder.bytes_read_back(),
            surface_pool_bytes: decoder.surface_pool_bytes(),
            unified_memory: decoder.unified_memory(),
        });
    }

    const REORDER_WINDOW: usize = 32;
    let mut window: Vec<(i128, usize, DecodedYuvFrame)> = Vec::with_capacity(REORDER_WINDOW + 1);
    let mut decode_tick = 0i128;
    let mut emitted = 0usize;
    let mut stopped = false;
    for index in 0..video.sizes.len() {
        let sample = mp4::read_sample(file, video, index)?;
        let Some(frame) = decoder.decode_avcc_sample(&sample)? else {
            continue;
        };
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
            let (_, _, next_frame) = window.swap_remove(min_pos);
            let out_idx = emitted;
            emitted += 1;
            if !on_frame(out_idx, next_frame)? {
                stopped = true;
                break;
            }
        }
    }
    if !stopped {
        window.sort_by_key(|(tick, idx, _)| (*tick, *idx));
        for (_, _, next_frame) in window {
            let out_idx = emitted;
            emitted += 1;
            if !on_frame(out_idx, next_frame)? {
                break;
            }
        }
    }
    Ok(HardwareRunStats {
        adapter: decoder.adapter().to_owned(),
        frames_decoded: decoder.frames_decoded(),
        bytes_read_back: decoder.bytes_read_back(),
        surface_pool_bytes: decoder.surface_pool_bytes(),
        unified_memory: decoder.unified_memory(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_decoder_is_chosen_from_what_the_host_offers() {
        let plan = hw_decode::plan(VideoCodec::H264, BitDepth::Eight);
        assert!(!plan.reason.is_empty());
    }
}
