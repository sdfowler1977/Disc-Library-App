//! The marks on a timeline and the chapters they become.
//!
//! A mark carries a name, a colour, a note and the place it sits at. The
//! marks of a timeline are kept in a file of their own, so they survive the
//! timeline being closed and opened again, and they can be turned into the
//! chapters of a finished file and read back out of it.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};

use crate::media_pipeline::mp4;

use super::media;
use super::{number, text};

/// One mark on a timeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mark {
    pub name: String,
    pub time_ms: u64,
    pub color: String,
    pub comment: String,
    /// The clip the mark belongs to, when it belongs to one.
    pub clip: String,
}

impl Mark {
    /// The mark as it is written in the file of marks.
    fn to_json(&self, fps: u32) -> Value {
        json!({
            "name": self.name,
            "time_ms": self.time_ms,
            "color": self.color,
            "comment": self.comment,
            "clip": self.clip,
            "timecode": timecode_of(self.time_ms, fps),
        })
    }

    /// Read a mark out of the file of marks.
    fn from_json(entry: &Value) -> Result<Mark, String> {
        let name = text(entry, "name").ok_or_else(|| "A mark holds no name".to_string())?;
        let time_ms = number(entry, "time_ms").unwrap_or(0.0).max(0.0) as u64;
        Ok(Mark {
            name,
            time_ms,
            color: text(entry, "color").unwrap_or_else(|| "#ffcc00".to_string()),
            comment: text(entry, "comment").unwrap_or_default(),
            clip: text(entry, "clip").unwrap_or_default(),
        })
    }
}

/// The timecode a place on the timeline is shown as.
pub fn timecode_of(time_ms: u64, fps: u32) -> String {
    let rate = fps.max(1);
    let total_frames = (time_ms * u64::from(rate)) / 1_000;
    let frames = total_frames % u64::from(rate);
    let total_seconds = total_frames / u64::from(rate);
    let seconds = total_seconds % 60;
    let minutes = (total_seconds / 60) % 60;
    let hours = total_seconds / 3_600;
    format!("{hours:02}:{minutes:02}:{seconds:02}:{frames:02}")
}

/// Read the marks out of the file of marks.
///
/// A timeline that has no file of marks yet holds no marks, so a file that
/// is not there is a timeline with nothing on it and not a fault.
fn read_marks(path: &Path) -> Result<(Vec<Mark>, u32), String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok((Vec::new(), 25)),
        Err(error) => return Err(format!("Cannot read the file of marks: {error}")),
    };
    let value: Value = serde_json::from_str(&text)
        .map_err(|e| format!("The file of marks cannot be read: {e}"))?;
    let fps = value
        .get("fps")
        .and_then(|v| v.as_u64())
        .unwrap_or(25)
        .clamp(1, 120) as u32;
    let mut marks = Vec::new();
    if let Some(list) = value.get("markers").and_then(|v| v.as_array()) {
        for entry in list {
            marks.push(Mark::from_json(entry)?);
        }
    }
    Ok((marks, fps))
}

/// Write the marks out to the file of marks.
fn write_marks(path: &Path, marks: &[Mark], fps: u32) -> Result<(), String> {
    let value = json!({
        "fps": fps,
        "markers": marks.iter().map(|mark| mark.to_json(fps)).collect::<Vec<Value>>(),
    });
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot make the folder of the file of marks: {e}"))?;
        }
    }
    let text = serde_json::to_string_pretty(&value)
        .map_err(|e| format!("The file of marks cannot be written: {e}"))?;
    std::fs::write(path, text)
        .map_err(|e| format!("Cannot write the file of marks: {e}"))
}

/// The file of marks the caller's input names.
fn marks_path(x: &Value) -> Result<PathBuf, String> {
    let path = text(x, "marks")
        .or_else(|| text(x, "timeline"))
        .ok_or_else(|| "The input holds no file of marks".to_string())?;
    Ok(PathBuf::from(path))
}

/// Add a mark to the file of marks.
pub fn add(x: &Value) -> Result<Value, String> {
    let path = marks_path(x)?;
    let (mut marks, fps) = read_marks(&path)?;
    let name = text(x, "name").ok_or_else(|| "The input holds no name for the mark".to_string())?;
    let time_ms = number(x, "time_ms").unwrap_or(0.0).max(0.0) as u64;
    let color = text(x, "color")
        .or_else(|| text(x, "default_color"))
        .unwrap_or_else(|| "#ffcc00".to_string());
    let comment = text(x, "comment").unwrap_or_default();
    let clip = text(x, "clip").unwrap_or_default();
    marks.push(Mark {
        name: name.clone(),
        time_ms,
        color,
        comment,
        clip,
    });
    write_marks(&path, &marks, fps)?;
    Ok(json!({
        "marks": path.to_string_lossy(),
        "added": name,
        "time_ms": time_ms,
        "timecode": timecode_of(time_ms, fps),
        "count": marks.len(),
    }))
}

/// List the marks of the file of marks.
pub fn list(x: &Value) -> Result<Value, String> {
    let path = marks_path(x)?;
    let (marks, fps) = read_marks(&path)?;
    let mut sorted = marks;
    sorted.sort_by_key(|mark| mark.time_ms);
    Ok(json!({
        "marks": path.to_string_lossy(),
        "fps": fps,
        "count": sorted.len(),
        "items": sorted.iter().map(|mark| mark.to_json(fps)).collect::<Vec<Value>>(),
    }))
}

/// Move a mark to another place.
pub fn move_mark(x: &Value) -> Result<Value, String> {
    let path = marks_path(x)?;
    let (mut marks, fps) = read_marks(&path)?;
    let name = text(x, "name").ok_or_else(|| "The input holds no name for the mark".to_string())?;
    let time_ms = number(x, "time_ms").unwrap_or(0.0).max(0.0) as u64;
    let mut moved = false;
    for mark in marks.iter_mut() {
        if mark.name == name {
            mark.time_ms = time_ms;
            moved = true;
        }
    }
    if !moved {
        return Err(format!("The file of marks holds no mark called {name}"));
    }
    write_marks(&path, &marks, fps)?;
    Ok(json!({
        "marks": path.to_string_lossy(),
        "moved": name,
        "time_ms": time_ms,
        "timecode": timecode_of(time_ms, fps),
    }))
}

/// Rename a mark.
pub fn rename(x: &Value) -> Result<Value, String> {
    let path = marks_path(x)?;
    let (mut marks, fps) = read_marks(&path)?;
    let name = text(x, "name").ok_or_else(|| "The input holds no name for the mark".to_string())?;
    let to = text(x, "to").ok_or_else(|| "The input holds no new name for the mark".to_string())?;
    let mut renamed = false;
    for mark in marks.iter_mut() {
        if mark.name == name {
            mark.name = to.clone();
            renamed = true;
        }
    }
    if !renamed {
        return Err(format!("The file of marks holds no mark called {name}"));
    }
    write_marks(&path, &marks, fps)?;
    Ok(json!({
        "marks": path.to_string_lossy(),
        "renamed": name,
        "to": to,
    }))
}

/// Remove a mark from the file of marks.
pub fn remove(x: &Value) -> Result<Value, String> {
    let path = marks_path(x)?;
    let (mut marks, fps) = read_marks(&path)?;
    let name = text(x, "name").ok_or_else(|| "The input holds no name for the mark".to_string())?;
    let before = marks.len();
    marks.retain(|mark| mark.name != name);
    if marks.len() == before {
        return Err(format!("The file of marks holds no mark called {name}"));
    }
    write_marks(&path, &marks, fps)?;
    Ok(json!({
        "marks": path.to_string_lossy(),
        "removed": name,
        "count": marks.len(),
    }))
}

/// The marks of the caller's input, from the file of marks or from the
/// marks the caller gives outright.
fn read_marks_from(x: &Value) -> Result<(Vec<Mark>, u32), String> {
    if let Some(path) = text(x, "marks").or_else(|| text(x, "timeline")) {
        return read_marks(&PathBuf::from(path));
    }
    let list = x
        .get("items")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "The input holds neither a file of marks nor any marks".to_string())?;
    let fps = x
        .get("fps")
        .and_then(|v| v.as_u64())
        .unwrap_or(25)
        .clamp(1, 120) as u32;
    let mut marks = Vec::with_capacity(list.len());
    for entry in list {
        marks.push(Mark::from_json(entry)?);
    }
    Ok((marks, fps))
}

/// Turn the marks into the chapters of a finished file.
///
/// The file is written with the chapters in the chapter box a player reads
/// for its chapter list, and the chapters are read back out of the file that
/// was written.
pub fn chapters_from_markers(x: &Value) -> Result<Value, String> {
    let (marks, _fps) = read_marks_from(x)?;
    let source = text(x, "source").ok_or_else(|| "The input holds no source".to_string())?;
    let output = text(x, "output").ok_or_else(|| "The input holds no output".to_string())?;
    let mut sorted = marks;
    sorted.sort_by_key(|mark| mark.time_ms);

    let source_path = PathBuf::from(source);
    let video = media::decode_video(&source_path)?;
    let tracks = media::read_tracks(&source_path)?;
    let audio_index = tracks
        .iter()
        .find(|track| !track.is_video && track.is_pcm)
        .map(|track| track.index);
    let sound = match audio_index {
        Some(index) => Some(media::decode_sound(&source_path, index)?),
        None => None,
    };

    let mut sounds = Vec::new();
    if let Some(sound) = sound.as_ref() {
        let language = tracks
            .iter()
            .find(|track| !track.is_video)
            .and_then(|track| track.language.clone())
            .unwrap_or_else(|| "eng".to_string());
        sounds.push(super::media::OutSound {
            name: "Program".to_string(),
            language: super::multicam::language_code(&language),
            sample_rate: sound.sample_rate,
            channels: sound.channels.max(1),
            samples: sound.samples.clone(),
        });
    }
    let chapters = media::chapters_from_markers(
        &sorted
            .iter()
            .map(|mark| (mark.time_ms, mark.name.clone()))
            .collect::<Vec<(u64, String)>>(),
    );
    let target = PathBuf::from(output);
    media::write_mp4(
        &target,
        video.width,
        video.height,
        video.fps,
        &video.pictures,
        &sounds,
        &chapters,
    )?;

    // The chapters are read back out of the file that was written.
    let read_back = mp4::read_chapters(&target)?;
    Ok(json!({
        "output": target.to_string_lossy(),
        "chapters": read_back.len(),
        "items": read_back.iter().map(|chapter| json!({
            "start_ms": chapter.start_ms,
            "title": chapter.title,
        })).collect::<Vec<Value>>(),
        "audio_tracks": sounds.len(),
    }))
}

/// Read the chapters of a file.
pub fn read_chapters(x: &Value) -> Result<Value, String> {
    let source = text(x, "source").ok_or_else(|| "The input holds no source".to_string())?;
    let chapters = mp4::read_chapters(&PathBuf::from(source))?;
    Ok(json!({
        "chapters": chapters.len(),
        "items": chapters.iter().map(|chapter| json!({
            "start_ms": chapter.start_ms,
            "title": chapter.title,
        })).collect::<Vec<Value>>(),
    }))
}
