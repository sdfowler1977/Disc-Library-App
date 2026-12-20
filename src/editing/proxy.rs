//! Lower resolution copies of the media, for editing on.
//!
//! A proxy is a real file: the pictures of the source at a smaller size and
//! the sound of the source as it is. The edit is made on the proxies and
//! the finished file is rendered from the originals.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};

use super::media;
use super::{number, text};

/// The name a proxy of a file is given.
///
/// The proxy sits beside the file it stands for and carries the word proxy
/// in its name, so the file it stands for can always be found again.
pub fn proxy_for(path: &Path) -> PathBuf {
    let stem = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "media".to_string());
    path.with_file_name(format!("{stem}_proxy.mp4"))
}

/// The file an angle or a clip uses.
///
/// The proxy of the file is used when the caller asks for the edit to be
/// made on the proxies.
pub fn resolve(path: &Path, use_proxies: bool) -> PathBuf {
    if use_proxies {
        let proxy = proxy_for(path);
        if proxy.exists() {
            return proxy;
        }
    }
    path.to_path_buf()
}

/// The share of the size the proxies are made at.
///
/// The name the settings registry knows the share by.
pub fn share_of(name: &str) -> f64 {
    match name {
        "quarter" => 0.25,
        "half" => 0.5,
        "three_quarters" => 0.75,
        _ => 1.0,
    }
}

/// Make a proxy of a media file.
pub fn generate(x: &Value) -> Result<Value, String> {
    let source = text(x, "source").ok_or_else(|| "The input holds no source".to_string())?;
    let source_path = PathBuf::from(source);
    let share = number(x, "scale")
        .map(|value| value.clamp(0.05, 1.0))
        .unwrap_or_else(|| {
            share_of(&text(x, "resolution").unwrap_or_else(|| "half".to_string()))
        });
    let output = text(x, "output")
        .map(PathBuf::from)
        .unwrap_or_else(|| proxy_for(&source_path));

    let video = media::decode_video(&source_path)?;
    let tracks = media::read_tracks(&source_path)?;
    let audio_index = tracks
        .iter()
        .find(|track| !track.is_video && track.is_pcm)
        .map(|track| track.index);
    let source_track = tracks
        .iter()
        .find(|track| track.is_video)
        .map(|track| (track.width, track.height, track.fps, track.codec.clone()))
        .unwrap_or((video.width, video.height, video.fps, String::new()));
    let sound = match audio_index {
        Some(index) => Some(media::decode_sound(&source_path, index)?),
        None => None,
    };

    let width = ((f64::from(video.width) * share).round() as u32).max(2) & !1;
    let height = ((f64::from(video.height) * share).round() as u32).max(2) & !1;
    let pictures: Vec<media::Picture> = video
        .pictures
        .iter()
        .map(|picture| media::scale_picture(picture, video.width, video.height, width, height))
        .collect();
    let mut sounds = Vec::new();
    if let Some(sound) = sound.as_ref() {
        sounds.push(media::OutSound {
            name: "Program".to_string(),
            language: *b"eng",
            sample_rate: sound.sample_rate,
            channels: sound.channels.max(1),
            samples: sound.samples.clone(),
        });
    }
    media::write_mp4(
        &output,
        width,
        height,
        video.fps,
        &pictures,
        &sounds,
        &[],
    )?;

    Ok(json!({
        "output": output.to_string_lossy(),
        "source": source_path.to_string_lossy(),
        "width": width,
        "height": height,
        "frames": pictures.len(),
        "fps": video.fps,
        "audio_tracks": sounds.len(),
        "source_width": source_track.0,
        "source_height": source_track.1,
        "source_fps": source_track.2,
        "source_codec": source_track.3,
    }))
}
