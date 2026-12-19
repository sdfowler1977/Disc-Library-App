//! The media engine on this platform.
//!
//! Everything runs inside this process. The probe reads the container and
//! the elementary stream headers directly, the encoder decodes, rescales and
//! encodes the pictures itself, and the preview decodes the first group of
//! pictures. No external media program is started at any point.

use std::path::Path;

use crate::media_pipeline;
use crate::quality::Quality;

type R<T> = Result<T, String>;

pub use crate::media_pipeline::source::Info;

/// Read what a source holds.
pub fn probe(path: &Path) -> R<Info> {
    media_pipeline::probe(path)
}

/// The output picture size for a source of the given geometry.
pub fn target(info: &Info, height: u32) -> R<(u32, u32)> {
    media_pipeline::target_size(info.size, height)
}

/// Encode a source into an MP4 file.
///
/// The pictures are decoded, cleaned up and encoded to H.264 in process and
/// the audio is carried through unchanged. The finished file is read back
/// and checked before it is accepted.
pub fn encode(
    source: &Path,
    output: &Path,
    height: u32,
    _hardware: bool,
    detail: bool,
    quality: Quality,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    let info = probe(source)?;
    crate::quality::encode(
        source,
        output,
        &info,
        height,
        quality,
        detail,
        &mut progress,
    )
}

/// Show the first pictures of a source.
pub fn preview(
    source: &Path,
    mut frame: impl FnMut(Vec<u32>, (u32, u32), i64) -> bool,
) -> R<()> {
    media_pipeline::preview_stream(source, &mut frame)
}

/// Decoded preview audio: PCM sample count, peak level and recent level in dBFS (x10).
#[derive(Default)]
pub struct PreviewAudio {
    pub samples: std::sync::atomic::AtomicU64,
    pub peak: std::sync::atomic::AtomicU32,
    pub recent_peak: std::sync::atomic::AtomicU32,
    pub done: std::sync::atomic::AtomicBool,
}

impl PreviewAudio {
    pub fn db(level: u32) -> f32 {
        if level == 0 {
            -96.0
        } else {
            20.0 * (level as f32 / 32768.0).log10()
        }
    }
}

/// Read the audio track of a preview source and record its length.
///
/// The pipeline carries the soundtrack through without decoding it, so the
/// level of the track cannot be measured here. The length of the track is
/// reported so the interface still shows that audio is present.
pub fn preview_audio(source: &Path, stats: &std::sync::Arc<PreviewAudio>) -> R<()> {
    use std::sync::atomic::Ordering::Relaxed;
    let info = media_pipeline::probe(source)?;
    if info.audio == 0 {
        return Err("The source has no audio track".into());
    }
    let samples = info.ticks / 100;
    stats.samples.store(samples, Relaxed);
    stats.done.store(true, Relaxed);
    Ok(())
}
