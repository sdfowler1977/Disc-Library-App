//! Decoding the picture track of a file.
//!
//! The operating system's hardware decoder takes the stream when the adapter
//! offers one and the stream is one it can take. The product's own decoder
//! runs otherwise, and also when the hardware decoder turns the stream down,
//! so a file is always decoded by a decoder that can decode it.

use std::path::Path;

use disc_os_ffi::d3d11va::{BitDepth, VideoCodec};

use super::analysis::{self, VideoTrack};
use super::h264::DecodedYuvFrame;
use super::hw_decode::{self, DecoderChoice, HardwareH264};
use super::mp4;

type R<T> = Result<T, String>;

/// Decode the picture track of a file.
///
/// The pictures are delivered in display order. The hardware decoder gives
/// its pictures in decode order, so the same bounded window that restores
/// display order for the product's own decoder is used here.
pub fn decode_video(path: &Path) -> R<VideoTrack> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The file has no picture track")?;
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut frames = Vec::with_capacity(video.sizes.len());
    let plan = hw_decode::plan(VideoCodec::H264, BitDepth::Eight);
    if plan.choice == DecoderChoice::Hardware {
        let hardware = stream_ordered_hardware_frames(&mut file, video, |_, frame| {
            frames.push(frame);
            Ok(true)
        });
        if hardware.is_ok() {
            return Ok(VideoTrack {
                width: video.width as usize,
                height: video.height as usize,
                frames,
            });
        }
    }
    analysis::decode_video(path)
}

/// Decode the H.264 samples of an MP4 track with the operating system's
/// hardware decoder and deliver them in display order.
fn stream_ordered_hardware_frames(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    mut on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    if !matches!(video.codec.as_str(), "avc1" | "avc3") {
        return Err("The file does not hold H.264 video".into());
    }
    let mut decoder = HardwareH264::from_avcc(&video.avcc_record)?;
    const REORDER_WINDOW: usize = 32;
    let mut window: Vec<(i128, usize, DecodedYuvFrame)> = Vec::with_capacity(REORDER_WINDOW + 1);
    let mut decode_tick = 0i128;
    let mut emitted = 0usize;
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
                return Ok(());
            }
        }
    }
    window.sort_by_key(|(tick, idx, _)| (*tick, *idx));
    for (_, _, next_frame) in window {
        let out_idx = emitted;
        emitted += 1;
        if !on_frame(out_idx, next_frame)? {
            return Ok(());
        }
    }
    Ok(())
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
