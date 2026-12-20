//! Quality and restoration choices are independent. Do all cleanup on the
//! source pixel grid, before resizing, with the same settings across a shot.
use crate::{
    disc::{Io, R},
    media,
};
use std::path::Path;
pub use crate::restoration::*;
/// Encode a source into an MP4 file with the in-process pipeline.
///
/// The pictures are decoded, cleaned up, scaled and encoded to H.264 without
/// any external program being started. The finished file is read back and
/// checked before it is accepted.
pub fn encode(
    input: &Path,
    out: &Path,
    info: &media::Info,
    height: u32,
    q: Quality,
    detail: bool,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    let (w, h) = media::target(info, height)?;
    let block = if q.cleanup() && info.size.0 >= 320 && info.size.1 >= 240 {
        crate::media_pipeline::calibrate_block(input)?
    } else {
        0
    };
    let mut cleanup = crate::media_pipeline::cleanup::Cleanup::from_settings(q.texture(), block);
    // No sharpening of noisy film, even when the detail pass is selected.
    if q.grain() {
        cleanup.sharpen = 0.0;
    }
    let mut request = crate::media_pipeline::EncodeRequest {
        source: input,
        output: out,
        height,
        bitrate_kbps: q.kbps(h, false),
        tags: crate::media_pipeline::MediaTags::default(),
        chapters: Vec::new(),
        cleanup,
        target: None,
        neural: None,
        grade: None,
        colour: None,
        deinterlace: None,
        resampler: crate::media_pipeline::scale::Resampler::Bicubic,
        frame_rate: None,
        detail: detail && !q.grain(),
        // The clean-up debands on the grid of the source and the scale
        // quantises the picture again at the size it is delivered at, so the
        // grainy film choice runs the delivery-size deband, grain and dither
        // over the picture the viewer sees.
        grain: q.grain().then(crate::grain_dither::Settings::default),
        audio_stream: None,
        audio_out: None,
        pad: None,
        progress: &mut progress,
    };
    crate::media_pipeline::encode(&mut request)?;
    let pictures = check(out, info, w, h)?;
    Ok(format!(
        "{w} × {h}  ·  {}  ·  {} Mbps target  ·  Checked {pictures} frames  ·  in process",
        TEXTURE_LABELS[q.texture_id],
        q.kbps(h, false) as f32 / 1000.,
    ))
}

/// Read the finished file back and check that it holds what was asked for.
///
/// The number of pictures in the file is returned.
fn check(out: &Path, info: &media::Info, w: u32, h: u32) -> R<u64> {
    let tracks = crate::media_pipeline::mp4::read_tracks(out)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The encoded file has no video track")?;
    if video.codec != "avc1" {
        return Err("The encoded file does not hold H.264 video".into());
    }
    if video.width != w || video.height != h {
        return Err("Check video dimensions, tracks or runtime".into());
    }
    if video.sizes.is_empty() {
        return Err("The encoded file holds no pictures".into());
    }
    let audio = tracks
        .iter()
        .find(|t| !t.is_video())
        .ok_or("The encoded file has no audio track")?;
    if !audio.is_ac3 && audio.codec != "mp4a" {
        return Err("The encoded file does not hold a supported soundtrack".into());
    }
    let ticks = (video.sizes.len() as u64 - 1) * u64::from(video.sample_delta) * 10_000_000
        / u64::from(video.timescale.max(1));
    if info.ticks > 0 && ticks.abs_diff(info.ticks) > 15_000_000 {
        return Err("Check video dimensions, tracks or runtime".into());
    }
    Ok(video.sizes.len() as u64)
}
