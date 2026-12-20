//! Sequences that hold other sequences.
//!
//! A sequence is a list of clips laid end to end on one timeline. A clip
//! may hold a piece of a media file, and it may hold another sequence, in
//! which case the inner sequence is rendered and the outer takes a piece of
//! it. The nesting is worked through as far as it goes, and a sequence that
//! holds itself is refused by name.

use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;

use super::media::{self, OutSound, Picture};
use super::proxy;
use super::{number, text};

/// One clip of a sequence.
#[derive(Debug, Clone)]
pub struct Clip {
    pub name: String,
    /// The media file the clip holds, when it holds one.
    pub media: Option<PathBuf>,
    /// The sequence the clip holds, when it holds one.
    pub sequence: Option<String>,
    /// The place on the source the clip starts at.
    pub source_in_ms: u64,
    /// The place on the source the clip ends at.
    pub source_out_ms: u64,
    /// The speed the clip plays at.
    pub speed: f64,
    /// The share of the sequence size the clip's pictures are drawn at.
    pub scale: f64,
}

/// One mark on a sequence.
#[derive(Debug, Clone)]
pub struct Marker {
    pub name: String,
    pub time_ms: u64,
    pub color: String,
    pub comment: String,
}

/// One sequence: a list of clips and the marks on it.
#[derive(Debug, Clone)]
pub struct Sequence {
    pub id: String,
    pub clips: Vec<Clip>,
    pub markers: Vec<Marker>,
}

/// Read the sequences out of the caller's input.
fn read_sequences(x: &Value) -> Result<Vec<Sequence>, String> {
    let list = x
        .get("sequences")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "The input holds no sequences".to_string())?;
    if list.is_empty() {
        return Err("The input holds no sequences".into());
    }
    let use_proxies = x
        .get("use_proxies")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let mut out = Vec::with_capacity(list.len());
    for entry in list {
        let id = text(entry, "id").ok_or_else(|| "A sequence holds no name".to_string())?;
        let clips = entry
            .get("clips")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("The sequence {id} holds no clips"))?;
        let mut read_clips = Vec::with_capacity(clips.len());
        for clip in clips {
            let name = text(clip, "name").unwrap_or_else(|| "clip".to_string());
            let media = text(clip, "media").map(|path| proxy::resolve(&PathBuf::from(path), use_proxies));
            let sequence = text(clip, "sequence");
            if media.is_none() && sequence.is_none() {
                return Err(format!(
                    "The clip {name} holds neither media nor a sequence"
                ));
            }
            if media.is_some() && sequence.is_some() {
                return Err(format!(
                    "The clip {name} holds both media and a sequence, and it may hold one or the other"
                ));
            }
            let source_in_ms = number(clip, "source_in_ms").unwrap_or(0.0).max(0.0) as u64;
            let source_out_ms = number(clip, "source_out_ms").unwrap_or(0.0).max(0.0) as u64;
            let speed = number(clip, "speed").unwrap_or(1.0);
            if speed <= 0.0 {
                return Err(format!(
                    "The speed of the clip {name} must be above zero"
                ));
            }
            let scale = number(clip, "scale").unwrap_or(1.0);
            if scale <= 0.0 {
                return Err(format!(
                    "The scale of the clip {name} must be above zero"
                ));
            }
            read_clips.push(Clip {
                name,
                media,
                sequence,
                source_in_ms,
                source_out_ms,
                speed,
                scale,
            });
        }
        let mut markers = Vec::new();
        if let Some(list) = entry.get("markers").and_then(|v| v.as_array()) {
            for marker in list {
                markers.push(Marker {
                    name: text(marker, "name").unwrap_or_else(|| "marker".to_string()),
                    time_ms: number(marker, "time_ms").unwrap_or(0.0).max(0.0) as u64,
                    color: text(marker, "color").unwrap_or_else(|| "#ffcc00".to_string()),
                    comment: text(marker, "comment").unwrap_or_default(),
                });
            }
        }
        out.push(Sequence {
            id,
            clips: read_clips,
            markers,
        });
    }
    Ok(out)
}

/// The sequence with the given name, taken from the list.
fn sequence_by_id<'a>(sequences: &'a [Sequence], id: &str) -> Result<&'a Sequence, String> {
    sequences
        .iter()
        .find(|sequence| sequence.id == id)
        .ok_or_else(|| format!("The sequence {id} is not one of the sequences"))
}

/// The length of a clip on the timeline of the sequence that holds it.
///
/// A clip that names no place on its source takes the whole of it.
fn clip_duration(clip: &Clip, inner_duration: u64, media_duration: u64) -> u64 {
    let span = match (&clip.media, &clip.sequence) {
        (Some(_), _) => {
            let window = clip.source_out_ms.saturating_sub(clip.source_in_ms);
            if window > 0 {
                window
            } else {
                media_duration
            }
        }
        (None, Some(_)) => {
            let window = clip.source_out_ms.saturating_sub(clip.source_in_ms);
            if window > 0 {
                window
            } else {
                inner_duration
            }
        }
        _ => 0,
    };
    if clip.speed <= 0.0 {
        return span;
    }
    (span as f64 / clip.speed).round() as u64
}

/// The length of a media file, in milliseconds.
fn media_duration(library: &mut Library, path: &PathBuf) -> Result<u64, String> {
    let video = library.video(path)?;
    if video.fps == 0 {
        return Ok(0);
    }
    Ok(video.pictures.len() as u64 * 1_000 / u64::from(video.fps))
}

/// The length of a sequence on its own timeline.
///
/// The walk follows the sequences a sequence holds, and a sequence that holds
/// itself is refused by name rather than walked for ever.
fn sequence_duration(
    sequences: &[Sequence],
    library: &mut Library,
    id: &str,
    stack: &mut Vec<String>,
) -> Result<u64, String> {
    if stack.iter().any(|held| held == id) {
        let mut chain = stack.clone();
        chain.push(id.to_string());
        return Err(format!(
            "The sequence {id} holds itself: {}",
            chain.join(" holds ")
        ));
    }
    let sequence = sequence_by_id(sequences, id)?;
    stack.push(id.to_string());
    let mut total = 0u64;
    for clip in &sequence.clips {
        let inner = match &clip.sequence {
            Some(inner_id) => sequence_duration(sequences, library, inner_id, stack)?,
            None => 0,
        };
        let media = match &clip.media {
            Some(path) => media_duration(library, path)?,
            None => 0,
        };
        total += clip_duration(clip, inner, media);
    }
    stack.pop();
    Ok(total)
}

/// The whole sequence resolved into pictures and sound.
struct Resolved {
    pictures: Vec<Picture>,
    /// The sound of the sequence, mixed down to one channel.
    sound: Vec<f64>,
    sample_rate: u32,
    width: u32,
    height: u32,
    fps: u32,
    /// The marks on the sequence, on the timeline of the sequence.
    markers: Vec<Marker>,
}

/// Read the media of a file once and keep it.
struct Library {
    files: HashMap<PathBuf, media::Video>,
    sounds: HashMap<PathBuf, Option<media::Sound>>,
}

impl Library {
    fn new() -> Library {
        Library {
            files: HashMap::new(),
            sounds: HashMap::new(),
        }
    }

    fn video(&mut self, path: &PathBuf) -> Result<&media::Video, String> {
        if !self.files.contains_key(path) {
            let video = media::decode_video(path)?;
            self.files.insert(path.clone(), video);
        }
        self.files
            .get(path)
            .ok_or_else(|| "The media cannot be read".to_string())
    }

    fn sound(&mut self, path: &PathBuf) -> Result<Option<&media::Sound>, String> {
        if !self.sounds.contains_key(path) {
            let tracks = media::read_tracks(path)?;
            let index = tracks
                .iter()
                .find(|track| !track.is_video && track.is_pcm)
                .map(|track| track.index);
            let sound = match index {
                Some(index) => Some(media::decode_sound(path, index)?),
                None => None,
            };
            self.sounds.insert(path.clone(), sound);
        }
        Ok(self.sounds.get(path).and_then(|sound| sound.as_ref()))
    }
}

/// Work a sequence out into its pictures and its sound.
///
/// The window is the part of the sequence's own timeline that is wanted.
fn resolve(
    sequences: &[Sequence],
    library: &mut Library,
    id: &str,
    stack: &mut Vec<String>,
    window: Option<(u64, u64)>,
) -> Result<Resolved, String> {
    if stack.iter().any(|held| held == id) {
        let mut chain = stack.clone();
        chain.push(id.to_string());
        return Err(format!(
            "The sequence {id} holds itself: {}",
            chain.join(" holds ")
        ));
    }
    let sequence = sequence_by_id(sequences, id)?;
    stack.push(id.to_string());

    let mut pictures: Vec<Picture> = Vec::new();
    let mut sound: Vec<f64> = Vec::new();
    let mut sample_rate = 0u32;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut fps = 0u32;
    let mut markers: Vec<Marker> = Vec::new();

    let mut position = 0u64;
    for clip in &sequence.clips {
        let inner_duration = match &clip.sequence {
            Some(inner_id) => sequence_duration(sequences, library, inner_id, stack)?,
            None => 0,
        };
        let media_length = match &clip.media {
            Some(path) => media_duration(library, path)?,
            None => 0,
        };
        let duration = clip_duration(clip, inner_duration, media_length);
        let clip_start = position;
        let clip_end = position + duration;
        position = clip_end;

        // The part of the clip the window covers.
        let (take_from, take_to) = match window {
            Some((from, to)) => {
                let start = clip_start.max(from);
                let end = clip_end.min(to);
                if end <= start {
                    continue;
                }
                (start - clip_start, end - clip_start)
            }
            None => (0, duration),
        };

        match (&clip.media, &clip.sequence) {
            (Some(path), _) => {
                let video = library.video(path)?;
                if fps == 0 {
                    fps = video.fps;
                    width = video.width;
                    height = video.height;
                }
                let rate = f64::from(video.fps.max(1));
                // The place on the source the clip starts at, and the length
                // of the piece of the source the clip takes.
                let source_start = clip.source_in_ms as f64 + take_from as f64 * clip.speed;
                let source_span = (take_to - take_from) as f64 * clip.speed;
                let first = (source_start * rate / 1_000.0).round() as i64;
                let count = (source_span * rate / 1_000.0).round() as i64;
                let mut step = 0i64;
                while step < count {
                    let source = first + (step as f64 * clip.speed).round() as i64;
                    if source >= 0 && (source as usize) < video.pictures.len() {
                        pictures.push(media::place_scaled(
                            (width, height),
                            &video.pictures[source as usize],
                            video.width,
                            video.height,
                            clip.scale,
                        ));
                    }
                    step += 1;
                }
                // The sound of the clip, placed on the timeline.
                if let Some(clip_sound) = library.sound(path)? {
                    let rate = clip_sound.sample_rate.max(1);
                    if sample_rate == 0 {
                        sample_rate = rate;
                    }
                    let mono = clip_sound.mono();
                    let start_sample = (source_start * f64::from(rate) / 1_000.0).round() as i64;
                    let span_samples = (source_span * f64::from(rate) / 1_000.0).round() as i64;
                    let clip_start_sample =
                        (clip_start as f64 * f64::from(rate) / 1_000.0).round() as i64;
                    let mut offset = 0i64;
                    while offset < span_samples {
                        let source = start_sample + offset;
                        if source < 0 {
                            offset += 1;
                            continue;
                        }
                        if source as usize >= mono.len() {
                            break;
                        }
                        let at = clip_start_sample + (offset as f64 / clip.speed).round() as i64;
                        if at < 0 {
                            offset += 1;
                            continue;
                        }
                        let at = at as usize;
                        while sound.len() <= at {
                            sound.push(0.0);
                        }
                        sound[at] = mono[source as usize];
                        offset += 1;
                    }
                }
            }
            (None, Some(inner_id)) => {
                let inner_from = clip.source_in_ms + take_from;
                let inner_to = clip.source_in_ms + take_to;
                let inner = resolve(
                    sequences,
                    library,
                    inner_id,
                    stack,
                    Some((inner_from, inner_to)),
                )?;
                if fps == 0 {
                    fps = inner.fps;
                    width = inner.width;
                    height = inner.height;
                }
                if sample_rate == 0 {
                    sample_rate = inner.sample_rate;
                }
                let inner_first =
                    (inner_from as f64 * f64::from(inner.fps.max(1)) / 1_000.0).round() as usize;
                let inner_last =
                    (inner_to as f64 * f64::from(inner.fps.max(1)) / 1_000.0).round() as usize;
                for index in inner_first..inner_last.min(inner.pictures.len()) {
                    pictures.push(inner.pictures[index].clone());
                }
                let clip_start_sample =
                    (clip_start as f64 * f64::from(sample_rate.max(1)) / 1_000.0).round() as usize;
                let inner_start =
                    (inner_from as f64 * f64::from(inner.sample_rate.max(1)) / 1_000.0).round()
                        as usize;
                let inner_end =
                    (inner_to as f64 * f64::from(inner.sample_rate.max(1)) / 1_000.0).round() as usize;
                let inner_samples = inner.sound;
                while sound.len() < clip_start_sample {
                    sound.push(0.0);
                }
                for offset in 0..inner_end.saturating_sub(inner_start) {
                    let source = inner_start + offset;
                    if source >= inner_samples.len() {
                        break;
                    }
                    let at = clip_start_sample + offset;
                    if at >= sound.len() {
                        sound.push(inner_samples[source]);
                    } else {
                        sound[at] = inner_samples[source];
                    }
                }
                // The marks of the inner sequence ride on the outer one.
                for marker in &inner.markers {
                    if marker.time_ms >= inner_from && marker.time_ms < inner_to {
                        markers.push(Marker {
                            name: marker.name.clone(),
                            time_ms: clip_start + (marker.time_ms - inner_from),
                            color: marker.color.clone(),
                            comment: marker.comment.clone(),
                        });
                    }
                }
            }
            (None, None) => {}
        }
    }

    // The marks of this sequence itself.
    for marker in &sequence.markers {
        markers.push(marker.clone());
    }

    stack.pop();
    Ok(Resolved {
        pictures,
        sound,
        sample_rate,
        width,
        height,
        fps,
        markers,
    })
}

/// Render a sequence, with the sequences it holds inside it.
pub fn nest(x: &Value) -> Result<Value, String> {
    let sequences = read_sequences(x)?;
    let output = text(x, "output").ok_or_else(|| "The input holds no output".to_string())?;
    let top = match text(x, "sequence") {
        Some(id) => id,
        None => sequences[sequences.len() - 1].id.clone(),
    };
    let mut library = Library::new();
    let mut stack = Vec::new();
    let resolved = resolve(&sequences, &mut library, &top, &mut stack, None)?;

    if resolved.pictures.is_empty() {
        return Err(format!("The sequence {top} holds no pictures"));
    }
    let fps = resolved.fps.max(1);
    let samples: Vec<i16> = resolved
        .sound
        .iter()
        .map(|value| value.clamp(-32_768.0, 32_767.0) as i16)
        .collect();
    let out_sound = OutSound {
        name: "Program".to_string(),
        language: *b"eng",
        sample_rate: resolved.sample_rate.max(1),
        channels: 1,
        samples,
    };
    let chapters = media::chapters_from_markers(
        &resolved
            .markers
            .iter()
            .map(|marker| (marker.time_ms, marker.name.clone()))
            .collect::<Vec<(u64, String)>>(),
    );
    let target = PathBuf::from(output);
    media::write_mp4(
        &target,
        resolved.width,
        resolved.height,
        fps,
        &resolved.pictures,
        &[out_sound],
        &chapters,
    )?;

    Ok(json!({
        "output": target.to_string_lossy(),
        "sequence": top,
        "frames": resolved.pictures.len(),
        "duration_ms": (resolved.pictures.len() as u64 * 1_000 / u64::from(fps)),
        "fps": fps,
        "sequences": sequences.len(),
        "clips": sequences
            .iter()
            .map(|sequence| json!({
                "id": sequence.id,
                "clips": sequence.clips.iter().map(|clip| clip.name.clone()).collect::<Vec<String>>(),
            }))
            .collect::<Vec<Value>>(),
        "markers": resolved.markers.len(),
        "chapters": chapters.len(),
        "items": resolved.markers.iter().map(|marker| json!({
            "name": marker.name,
            "time_ms": marker.time_ms,
            "color": marker.color,
            "comment": marker.comment,
        })).collect::<Vec<Value>>(),
    }))
}
