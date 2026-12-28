//! The marker store: one sidecar document per media file that carries the
//! intro, recap, preview, and end-credits markers the player, the library,
//! and the chapter export read.
//!
//! The sidecar is plain JSON written beside the media file
//! (`<stem>.intro-markers.json`) so a marker survives container remuxes,
//! library rescan, and hand editing. Detection writes it, the `markers`
//! action edits it by hand, and `export` renders it as chapters and as
//! sidecar metadata. Nothing here touches the media file itself.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};

type R<T> = Result<T, String>;

/// The sidecar file name suffix, shared by every tool that reads markers.
pub const SIDECAR_SUFFIX: &str = "intro-markers.json";

/// The sidecar format tag, so a future shape change can be told apart.
pub const SIDECAR_FORMAT: &str = "disc-library.intro-markers/1";

/// The chapter export format tag.
pub const CHAPTERS_FORMAT: &str = "disc-library.chapters/1";

/// One marker on one media file.
#[derive(Debug, Clone, PartialEq)]
pub struct Marker {
    /// `intro`, `recap`, `preview`, or `end_credits`.
    pub kind: String,
    /// First millisecond of the marked span, inclusive.
    pub start_ms: u64,
    /// Last millisecond of the marked span, exclusive.
    pub end_ms: u64,
    /// Detection confidence in `0.0..=1.0`; manual markers carry `1.0`.
    pub confidence: f64,
    /// `detected` for engine findings, `manual` for hand-made markers.
    pub source: String,
    /// Per-detector evidence strings behind a detected marker.
    pub evidence: Vec<String>,
    /// A free-form note the owner may attach.
    pub note: String,
}

impl Marker {
    pub fn to_json(&self) -> Value {
        json!({
            "kind": self.kind,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "confidence": (self.confidence * 1000.0).round() / 1000.0,
            "source": self.source,
            "evidence": self.evidence,
            "note": self.note,
        })
    }

    pub fn from_value(value: &Value) -> R<Self> {
        let kind = value
            .get("kind")
            .and_then(Value::as_str)
            .ok_or("A marker needs a kind")?
            .to_owned();
        if !crate::intro_credits_markers::MARKER_KINDS.contains(&kind.as_str()) {
            return Err(format!("Unknown marker kind '{kind}'"));
        }
        let start_ms = value
            .get("start_ms")
            .and_then(Value::as_u64)
            .ok_or("A marker needs a start_ms")?;
        let end_ms = value
            .get("end_ms")
            .and_then(Value::as_u64)
            .ok_or("A marker needs an end_ms")?;
        if end_ms <= start_ms {
            return Err(format!(
                "The {kind} marker ends at {end_ms} ms which is not after its {start_ms} ms start"
            ));
        }
        let confidence = value
            .get("confidence")
            .and_then(Value::as_f64)
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        let source = value
            .get("source")
            .and_then(Value::as_str)
            .unwrap_or("manual")
            .to_owned();
        let evidence = value
            .get("evidence")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let note = value
            .get("note")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        Ok(Self {
            kind,
            start_ms,
            end_ms,
            confidence,
            source,
            evidence,
            note,
        })
    }
}

/// The marker document for one media file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MarkerStore {
    /// Absolute path of the media file the markers describe.
    pub source: String,
    /// The markers, kept sorted by start time.
    pub markers: Vec<Marker>,
    /// When the document was last written, in whole milliseconds since the epoch.
    pub updated_ms: u64,
}

impl MarkerStore {
    pub fn new(source: &Path) -> Self {
        Self {
            source: source.to_string_lossy().into_owned(),
            markers: Vec::new(),
            updated_ms: 0,
        }
    }

    /// Sorted markers, highest confidence first within one start time.
    pub fn sorted(&self) -> Vec<&Marker> {
        let mut markers: Vec<&Marker> = self.markers.iter().collect();
        markers.sort_by(|a, b| {
            a.start_ms
                .cmp(&b.start_ms)
                .then(
                    b.confidence
                        .partial_cmp(&a.confidence)
                        .unwrap_or(std::cmp::Ordering::Equal),
                )
        });
        markers
    }

    pub fn to_json(&self) -> Value {
        json!({
            "format": SIDECAR_FORMAT,
            "source": self.source,
            "updated_ms": self.updated_ms,
            "markers": self.markers.iter().map(Marker::to_json).collect::<Vec<_>>(),
        })
    }

    pub fn from_value(value: &Value) -> R<Self> {
        let source = value
            .get("source")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let updated_ms = value
            .get("updated_ms")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let mut markers = Vec::new();
        if let Some(items) = value.get("markers").and_then(Value::as_array) {
            for item in items {
                markers.push(Marker::from_value(item)?);
            }
        }
        Ok(Self {
            source,
            markers,
            updated_ms,
        })
    }

    /// Reads the sidecar at `path`; a missing file reads as an empty store
    /// so a first detection run never fails on absence.
    pub fn load(path: &Path) -> R<Self> {
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::new(
                    &path.parent().unwrap_or(Path::new(".")).join(
                        path.file_stem()
                            .map(|stem| stem.to_string_lossy().trim_end_matches(".intro-markers").to_owned())
                            .unwrap_or_default(),
                    ),
                ));
            }
            Err(error) => return Err(format!("Read {}: {error}", path.display())),
        };
        let value: Value =
            serde_json::from_slice(&bytes).map_err(|e| format!("Parse {}: {e}", path.display()))?;
        let format = value.get("format").and_then(Value::as_str).unwrap_or("");
        if format != SIDECAR_FORMAT {
            return Err(format!(
                "{} carries the unknown marker format '{format}'",
                path.display()
            ));
        }
        let store = Self::from_value(&value)?;
        Ok(store)
    }

    /// Writes the sidecar atomically through a staging file and a rename.
    pub fn save(&self, path: &Path, overwrite: bool) -> R<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Create {}: {e}", parent.display()))?;
            }
        }
        if path.exists() && !overwrite {
            return Err(format!(
                "{} already exists; pass overwrite to replace it",
                path.display()
            ));
        }
        let staged = path.with_file_name(format!(
            "{}.tmp",
            path.file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| "intro-markers.json".to_owned())
        ));
        let body = serde_json::to_vec_pretty(&self.to_json())
            .map_err(|e| format!("Render the marker document: {e}"))?;
        std::fs::write(&staged, body).map_err(|e| format!("Write {}: {e}", staged.display()))?;
        std::fs::rename(&staged, path)
            .map_err(|e| format!("Replace {}: {e}", path.display()))?;
        Ok(())
    }
}

/// The sidecar path that belongs to one media file: the file stem with the
/// marker suffix, in the same folder as the media.
pub fn sidecar_path_for(media: &Path) -> PathBuf {
    let stem = media
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "media".to_owned());
    media
        .parent()
        .unwrap_or(Path::new("."))
        .join(format!("{stem}.{SIDECAR_SUFFIX}"))
}

/// Loads the marker sidecar for one media file, when it carries one. The
/// player and the library use this to show markers without running a scan.
pub fn markers_for(media: &Path) -> Option<MarkerStore> {
    let sidecar = sidecar_path_for(media);
    if !sidecar.is_file() {
        return None;
    }
    MarkerStore::load(&sidecar).ok()
}

/// The millisecond a playhead inside an intro marker should skip to: the end
/// of the intro. `None` when the position sits outside every intro marker or
/// when skipping is disabled by the caller's policy.
pub fn skip_intro_target(store: &MarkerStore, position_ms: u64) -> Option<u64> {
    store
        .sorted()
        .into_iter()
        .find(|marker| {
            marker.kind == "intro" && position_ms >= marker.start_ms && position_ms < marker.end_ms
        })
        .map(|marker| marker.end_ms)
}

/// The millisecond a playhead should jump to for the first marker at or
/// after `position_ms`, used by the player's marker buttons.
pub fn next_marker_target(store: &MarkerStore, position_ms: u64) -> Option<u64> {
    store
        .sorted()
        .into_iter()
        .find(|marker| marker.start_ms >= position_ms)
        .map(|marker| marker.start_ms)
}

/// Renders one chapter list from a marker store. Gaps between markers become
/// `feature` chapters so the export is a complete, playable chapter map.
pub fn chapters_for(store: &MarkerStore, duration_ms: u64) -> Vec<Value> {
    let markers = store.sorted();
    let mut chapters: Vec<Value> = Vec::new();
    let mut cursor = 0u64;
    for marker in markers {
        if marker.start_ms > cursor {
            chapters.push(json!({
                "start_ms": cursor,
                "end_ms": marker.start_ms,
                "label": "Main feature",
                "kind": "feature",
            }));
        }
        chapters.push(json!({
            "start_ms": marker.start_ms,
            "end_ms": marker.end_ms.max(marker.start_ms.saturating_add(1)),
            "label": crate::intro_credits_markers::kind_label(&marker.kind),
            "kind": marker.kind,
            "confidence": (marker.confidence * 1000.0).round() / 1000.0,
            "source": marker.source,
        }));
        cursor = cursor.max(marker.end_ms);
    }
    let horizon = duration_ms.max(cursor);
    if horizon > cursor {
        chapters.push(json!({
            "start_ms": cursor,
            "end_ms": horizon,
            "label": "Main feature",
            "kind": "feature",
        }));
    }
    chapters
}

/// The human-readable chapter text export, one line per chapter.
pub fn chapters_txt(chapters: &[Value]) -> String {
    let mut text = String::from("# Disc Library intro/credits chapter markers\n");
    for chapter in chapters {
        let start = chapter["start_ms"].as_u64().unwrap_or(0);
        let end = chapter["end_ms"].as_u64().unwrap_or(start);
        let label = chapter["label"].as_str().unwrap_or("Chapter");
        text.push_str(&format!(
            "[{}] --> [{}]  {label}\n",
            timecode(start),
            timecode(end)
        ));
    }
    text
}

/// One millisecond position as `HH:MM:SS.mmm`.
pub fn timecode(ms: u64) -> String {
    let hours = ms / 3_600_000;
    let minutes = (ms % 3_600_000) / 60_000;
    let seconds = (ms % 60_000) / 1_000;
    let millis = ms % 1_000;
    format!("{hours:02}:{minutes:02}:{seconds:02}.{millis:03}")
}

/// Writes the chapter exports (text plus JSON) for one marker store. Returns
/// the paths written. `overwrite` guards every existing file.
pub fn export_chapters(
    store: &MarkerStore,
    base: &Path,
    duration_ms: u64,
    overwrite: bool,
) -> R<Vec<PathBuf>> {
    let chapters = chapters_for(store, duration_ms);
    let txt_path = base.with_extension("chapters.txt");
    let json_path = base.with_extension("chapters.json");
    let txt_body = chapters_txt(&chapters);
    let json_body = serde_json::to_vec_pretty(&json!({
        "format": CHAPTERS_FORMAT,
        "source": store.source,
        "duration_ms": duration_ms,
        "chapters": chapters,
    }))
    .map_err(|e| format!("Render the chapter document: {e}"))?;
    for (path, body) in [(&txt_path, txt_body.into_bytes()), (&json_path, json_body)] {
        if path.exists() && !overwrite {
            return Err(format!(
                "{} already exists; pass overwrite to replace it",
                path.display()
            ));
        }
        std::fs::write(path, &body)
            .map_err(|e| format!("Write {}: {e}", path.display()))?;
    }
    Ok(vec![txt_path, json_path])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_store() -> MarkerStore {
        MarkerStore {
            source: "/media/show.s01e01.mp4".to_owned(),
            markers: vec![
                Marker {
                    kind: "intro".to_owned(),
                    start_ms: 0,
                    end_ms: 38_000,
                    confidence: 0.93,
                    source: "detected".to_owned(),
                    evidence: vec!["audio_repeat:2".to_owned()],
                    note: String::new(),
                },
                Marker {
                    kind: "end_credits".to_owned(),
                    start_ms: 200_000,
                    end_ms: 240_000,
                    confidence: 0.8,
                    source: "detected".to_owned(),
                    evidence: vec!["credit_visual_run".to_owned()],
                    note: String::new(),
                },
            ],
            updated_ms: 1_700_000_000_000,
        }
    }

    #[test]
    fn sidecar_round_trips_through_json() {
        let store = sample_store();
        let value = store.to_json();
        let loaded = MarkerStore::from_value(&value).unwrap();
        assert_eq!(loaded, store);
    }

    #[test]
    fn sidecar_save_and_load_use_the_staged_file() {
        let dir = std::env::temp_dir().join(format!(
            "intro-markers-store-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sidecar = sidecar_path_for(&dir.join("episode.mp4"));
        assert_eq!(sidecar, dir.join("episode.intro-markers.json"));
        let store = sample_store();
        store.save(&sidecar, false).unwrap();
        assert!(sidecar.is_file());
        let loaded = MarkerStore::load(&sidecar).unwrap();
        assert_eq!(loaded, store);
        // A second save without overwrite is refused; with it, it succeeds.
        assert!(store.save(&sidecar, false).is_err());
        store.save(&sidecar, true).unwrap();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_missing_sidecar_reads_as_an_empty_store() {
        let store = MarkerStore::load(Path::new("/definitely/not/here.intro-markers.json")).unwrap();
        assert!(store.markers.is_empty());
    }

    #[test]
    fn chapters_fill_the_gaps_between_markers() {
        let store = sample_store();
        let chapters = chapters_for(&store, 250_000);
        let kinds: Vec<&str> = chapters
            .iter()
            .map(|chapter| chapter["kind"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, ["intro", "feature", "end_credits", "feature"]);
        assert_eq!(chapters[1]["start_ms"], json!(38_000));
        assert_eq!(chapters[3]["end_ms"], json!(250_000));
    }

    #[test]
    fn skip_and_next_targets_follow_the_markers() {
        let store = sample_store();
        assert_eq!(skip_intro_target(&store, 10_000), Some(38_000));
        assert_eq!(skip_intro_target(&store, 38_000), None);
        assert_eq!(skip_intro_target(&store, 90_000), None);
        assert_eq!(next_marker_target(&store, 50_000), Some(200_000));
        assert_eq!(next_marker_target(&store, 250_000), None);
    }

    #[test]
    fn chapter_text_renders_timecodes() {
        let store = sample_store();
        let chapters = chapters_for(&store, 250_000);
        let text = chapters_txt(&chapters);
        assert!(text.contains("[00:00:00.000] --> [00:00:38.000]  Intro"));
        assert!(text.contains("[00:03:20.000] --> [00:04:00.000]  End credits"));
    }

    #[test]
    fn a_damaged_marker_record_is_refused() {
        let mut value = sample_store().to_json();
        value["markers"][0]["end_ms"] = json!(0);
        assert!(MarkerStore::from_value(&value).is_err());
        value["markers"][0]["kind"] = json!("cold_open");
        assert!(MarkerStore::from_value(&value).is_err());
    }
}