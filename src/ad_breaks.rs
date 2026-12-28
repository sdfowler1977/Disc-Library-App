//! Offline ad review, lossless cuts and chapter export for finished recordings.
//! All supplied times are on the source timeline. Intervals are half-open.
pub(crate) mod analysis;
mod media;

use crate::interchange_atoms::Chapter;
use crate::settings_registry::AD_THRESHOLDS;
use crate::subtitles_chapters::{verify_boundaries, TimingEntry};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

type R<T> = Result<T, String>;

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Thresholds {
    pub silence_db: i32,
    pub silence_ms: u64,
    pub black_luma: u8,
    pub black_spread: u8,
    pub black_chroma: u8,
    pub black_ms: u64,
    pub chapter_ms: u64,
    pub scene_percent: u32,
    pub logo_percent: u32,
    pub level_db: u32,
    pub spectrum_percent: u32,
    pub repeat_ms: u64,
    pub min_ad_ms: u64,
    pub max_ad_ms: u64,
    pub score: u32,
    pub snap_ms: u64,
}

impl Default for Thresholds {
    fn default() -> Self {
        thresholds(&Map::new()).expect("built-in AD_THRESHOLDS defaults are valid")
    }
}

pub(crate) fn thresholds_from_registry(
    reg: Option<&crate::settings_registry::SettingsRegistry>,
) -> Thresholds {
    let Some(reg) = reg else {
        return Thresholds::default();
    };
    let mut map = Map::new();
    for &(key, _, _, default, min, max) in AD_THRESHOLDS {
        let field = key.trim_start_matches("ad_breaks.");
        let value = reg
            .get_int(key)
            .ok()
            .filter(|&n| n >= min && max.is_none_or(|hi| n <= hi))
            .unwrap_or(default);
        map.insert(field.into(), value.into());
    }
    thresholds(&map).unwrap_or_default()
}

fn thresholds(values: &Map<String, Value>) -> R<Thresholds> {
    let mut resolved = Map::new();
    for &(key, _, _, default, min, max) in AD_THRESHOLDS {
        let field = key.trim_start_matches("ad_breaks.");
        let number = match values.get(field) {
            Some(v) => v
                .as_i64()
                .filter(|&n| n >= min && max.is_none_or(|hi| n <= hi))
                .ok_or_else(|| match max {
                    Some(hi) => format!("{field} must be a whole number from {min} to {hi}"),
                    None => format!("{field} must be a whole number of at least {min}"),
                })?,
            None => default,
        };
        resolved.insert(field.into(), number.into());
    }
    let cfg: Thresholds =
        serde_json::from_value(Value::Object(resolved)).map_err(|e| e.to_string())?;
    if cfg.max_ad_ms > 0 && cfg.min_ad_ms > cfg.max_ad_ms {
        return Err("min_ad_ms exceeds max_ad_ms".into());
    }
    Ok(cfg)
}

fn threshold_key(key: &str) -> bool {
    AD_THRESHOLDS
        .iter()
        .any(|(name, ..)| name.strip_prefix("ad_breaks.") == Some(key))
}

pub(crate) fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    if let Some(key) = values.keys().find(|k| !threshold_key(k)) {
        return Err(format!(
            "Only detection thresholds can be saved. Remove {key}."
        ));
    }
    thresholds(values).map(|_| ())
}

pub(crate) fn properties() -> Value {
    let mut fields = json!({
        "input":{"type":["object","string"]},
        "action":{"type":"string","enum":["auto","analyze","chapters","export"]},
        "source":{"type":"string","minLength":1},
        "output":{"type":"string","minLength":1},
        "cuts":{"type":"array","description":"Replace all automatic removals. An empty list keeps everything.",
            "items":{"type":"object","required":["start_ms","end_ms"],"additionalProperties":false,
            "properties":{"start_ms":{"type":"integer","minimum":0},"end_ms":{"type":"integer","minimum":1}}}},
        "markers":{"type":"array","items":{"type":"object","required":["at_ms","label"],
            "additionalProperties":false,"properties":{"at_ms":{"type":"integer","minimum":0},"label":{"type":"string","minLength":1}}}}
    });
    for &(key, label, _, default, min, max) in AD_THRESHOLDS {
        let mut schema = json!({"type":"integer","description":label,"default":default,"minimum":min});
        if let Some(hi) = max {
            schema["maximum"] = json!(hi);
        }
        fields[key.trim_start_matches("ad_breaks.")] = schema;
    }
    fields
}

#[derive(Deserialize, Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Cut {
    start_ms: u64,
    end_ms: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manual {
    at_ms: u64,
    label: String,
}

fn validate_cuts(cuts: &mut [Cut], duration: u64) -> R<u64> {
    cuts.sort_by_key(|c| c.start_ms);
    let mut last = 0;
    let mut kept = duration;
    for c in cuts {
        if c.start_ms < last || c.end_ms <= c.start_ms || c.end_ms > duration {
            return Err(format!(
                "Invalid or overlapping interval {} to {} ms",
                c.start_ms, c.end_ms
            ));
        }
        last = c.end_ms;
        kept -= c.end_ms - c.start_ms;
    }
    if kept == 0 {
        return Err("No program remains after the selected cuts".into());
    }
    Ok(kept)
}

fn retained_time(time: u64, cuts: &[Cut]) -> Option<u64> {
    let mut answer = time;
    for c in cuts {
        if time < c.start_ms {
            break;
        }
        if time < c.end_ms {
            return None;
        }
        answer -= c.end_ms - c.start_ms;
    }
    Some(answer)
}

// The live recorder uses the stem for its scene journal. A chapter export
// appends to the complete filename, so streams with the same stem stay separate.
fn source_chapters(source: &Path) -> Vec<Chapter> {
    let read = |path: PathBuf| -> Option<Value> {
        let file = fs::File::open(path).ok()?;
        serde_json::from_reader(std::io::BufReader::new(file)).ok()
    };
    let mut chapters = Vec::new();
    if let Some(journal) = read(source.with_extension("chapters.json")) {
        if journal["recording"]
            .as_str()
            .is_some_and(|s| Some(s) == source.file_name().and_then(|v| v.to_str()))
        {
            for entry in journal["chapters"].as_array().into_iter().flatten() {
                if let (Some(start_ms), Some(label)) =
                    (entry["pts_ms"].as_u64(), entry["label"].as_str())
                {
                    chapters.push(Chapter {
                        start_ms,
                        label: label.into(),
                    });
                }
            }
        }
    }
    if let Ok(embedded) = crate::live_chapter_markers::read_chapters(source) {
        chapters.extend(embedded);
    }
    if let Some(index) = read(companion(source)) {
        for item in index["markers"].as_array().into_iter().flatten() {
            if let Ok(marker) = crate::live_chapter_markers::Marker::from_value(item) {
                chapters.push(Chapter {
                    start_ms: marker.at_ms,
                    label: marker.label,
                });
            }
        }
    }
    chapters
}

fn chapters(
    source: &Path,
    gaps: &[analysis::Gap],
    cuts: &[Cut],
    manual: Vec<Manual>,
    duration: u64,
    spacing: u64,
) -> R<Vec<Chapter>> {
    let mut labels = BTreeMap::from([(0, String::new())]);
    for cut in cuts {
        if let Some(t) = retained_time(cut.end_ms, cuts).filter(|&t| t < duration) {
            labels.entry(t).or_default();
        }
    }
    for g in gaps {
        if let Some(t) = retained_time(g.split_ms, cuts) {
            if t < duration
                && labels
                    .range(..=t)
                    .next_back()
                    .is_none_or(|(&start, _)| t - start >= spacing)
                && labels
                    .range(t..)
                    .next()
                    .is_none_or(|(&end, _)| end - t >= spacing)
                && duration - t >= spacing
            {
                labels.insert(t, String::new());
            }
        }
    }
    // Live markers take precedence over automatic starts. Missing journals
    // or chapter indexes have no bearing on the operation.
    for c in source_chapters(source) {
        if let Some(t) = retained_time(c.start_ms, cuts).filter(|&t| t < duration) {
            labels.insert(t, c.label);
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    for marker in manual {
        let t = retained_time(marker.at_ms, cuts)
            .filter(|&t| t < duration)
            .ok_or_else(|| {
                format!(
                    "Marker at {} ms is outside the retained recording",
                    marker.at_ms
                )
            })?;
        if marker.label.trim().is_empty()
            || marker.label.chars().any(char::is_control)
            || !seen.insert(t)
        {
            return Err("Enter a unique marker time and a nonempty, single-line label".into());
        }
        labels.insert(t, marker.label.trim().into());
    }
    let list: Vec<_> = labels
        .into_iter()
        .enumerate()
        .map(|(i, (start_ms, label))| Chapter {
            start_ms,
            label: if label.is_empty() {
                format!("Chapter {}", i + 1)
            } else {
                label
            },
        })
        .collect();
    let entries: Vec<_> = list
        .iter()
        .enumerate()
        .map(|(i, c)| TimingEntry {
            start_ms: c.start_ms,
            end_ms: list.get(i + 1).map_or(duration, |c| c.start_ms),
            label: c.label.clone(),
        })
        .collect();
    if let Some(issue) = verify_boundaries(&entries, None, 0)
        .iter()
        .find(|i| i.kind != "episode-split")
    {
        return Err(issue.detail.clone());
    }
    Ok(list)
}

fn companion(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".chapters.json");
    name.into()
}

/// Stage beside the destination. Exclusive publication protects the source,
/// other jobs and previous exports even if a name appears during analysis.
struct Stage(PathBuf);
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn publish_file(staged: &Path, destination: &Path) -> std::io::Result<()> {
    match fs::hard_link(staged, destination) {
        Ok(()) => return Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => return Err(e),
        // Removable media and some network volumes cannot create hard links.
        Err(_) => {}
    }
    let mut src = fs::File::open(staged)?;
    let mut dst = fs::File::create_new(destination)?;
    let result = std::io::copy(&mut src, &mut dst).and_then(|_| dst.sync_all());
    if result.is_err() {
        drop(dst);
        fs::remove_file(destination)?;
    }
    result
}

fn publish(
    output: Option<&Path>,
    sidecar: &Path,
    document: &Value,
    writer: impl FnOnce(&Path) -> R<()>,
) -> R<()> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    if sidecar.exists() || output.is_some_and(Path::exists) {
        return Err("Destination already exists. Choose a new output path.".into());
    }
    let parent = sidecar.parent().ok_or("Missing output directory")?;
    let dir = parent.join(format!(
        ".chapter-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).map_err(|e| format!("Cannot stage export: {e}"))?;
    let stage = Stage(dir);
    let staged = stage.0.join("markers.json");
    fs::write(
        &staged,
        serde_json::to_vec_pretty(document).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    if let Some(path) = output {
        let temp = stage.0.join(path.file_name().ok_or("Missing output name")?);
        writer(&temp)?;
        publish_file(&temp, path).map_err(|e| format!("Cannot publish recording: {e}"))?;
    }
    if let Err(e) = publish_file(&staged, sidecar) {
        if let Some(path) = output {
            fs::remove_file(path).map_err(|cleanup| {
                format!(
                    "Chapter export failed ({e}). Recording remains at {} ({cleanup})",
                    path.display()
                )
            })?;
        }
        return Err(format!("Cannot publish chapters: {e}"));
    }
    Ok(())
}

/// Capture has already finalized its original. A companion-file failure is
/// reported separately and cannot invalidate that recording.
pub(crate) fn capture_copy(source: &Path) -> R<Value> {
    let value = crate::engine_cli::operation(
        "ad_breaks",
        &json!({"source":source,"action":"auto"}).to_string(),
    )?;
    if !value["output"]
        .as_str()
        .is_some_and(|s| Path::new(s).is_file())
    {
        return Err("The clean recording was not saved".into());
    }
    Ok(value)
}

pub(crate) fn operation(input: &Value) -> R<Value> {
    let fields = input.as_object().ok_or("Expected recording parameters")?;
    let action = match fields.get("action") {
        None => "analyze",
        Some(v) => v.as_str().ok_or("Expected an action name")?,
    };
    if !matches!(action, "auto" | "analyze" | "export" | "chapters") {
        return Err(format!("Unknown ad_breaks action {action}"));
    }
    for key in fields.keys() {
        if !(threshold_key(key)
            || matches!(key.as_str(), "action" | "source")
            || key == "output" && action != "analyze"
            || key == "cuts" && action == "export"
            || key == "markers" && matches!(action, "export" | "chapters" | "analyze"))
        {
            return Err(format!("Unexpected {key} for {action}"));
        }
    }
    let path = |key: &str| {
        fields
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| format!("Enter a {key} file"))
    };
    let source = path("source")?;
    let output = fields
        .contains_key("output")
        .then(|| path("output"))
        .transpose()?;
    let cfg = thresholds(fields)?;
    let manual: Vec<Manual> =
        serde_json::from_value(fields.get("markers").cloned().unwrap_or_else(|| json!([])))
            .map_err(|e| format!("Invalid markers: {e}"))?;
    let reviewed: Option<Vec<Cut>> = fields
        .get("cuts")
        .map(|v| serde_json::from_value(v.clone()).map_err(|e| format!("Invalid cuts: {e}")))
        .transpose()?;
    let exporting = matches!(action, "auto" | "export");
    let mut media = media::Recording::read(&source, &cfg, exporting)?;
    let pictures = std::mem::take(&mut media.pictures);
    let audio_bins = media.audio_bins.take();
    let video = !pictures.is_empty();
    let (gaps, detected) = analysis::detect_binned(media.duration, audio_bins, pictures, &cfg);
    let proposed: Vec<_> = detected.iter().map(|d| d.cut).collect();
    let mut cuts = if exporting {
        reviewed.unwrap_or_else(|| proposed.clone())
    } else {
        vec![]
    };
    validate_cuts(&mut cuts, media.duration)?;
    media.align(&mut cuts, &gaps, &cfg)?;
    let duration = validate_cuts(&mut cuts, media.duration)?;
    let list = chapters(&source, &gaps, &cuts, manual, duration, cfg.chapter_ms)?;
    let markers: Vec<_> = list
        .iter()
        .enumerate()
        .map(|(i, c)| json!({"id":i+1,"at_ms":c.start_ms,"label":c.label}))
        .collect();
    let mut response = json!({"action":action,"source":source,"source_ms":media.duration,
        "duration_ms":duration,"audio":media.has_audio,"video":video,"streamed":media.streamed,
        "peak_working_bytes":media.peak_working_bytes,"thresholds":cfg,
        "gaps":gaps,"breaks":detected,"proposed_cuts":proposed,"cuts":cuts,"markers":markers});
    if action != "analyze" {
        let ext = media.extension(&source);
        let target = output.unwrap_or_else(|| {
            if exporting {
                source.with_extension(format!("clean.{ext}"))
            } else {
                companion(&source)
            }
        });
        let expected = if exporting { ext.as_str() } else { "json" };
        if !target
            .extension()
            .is_some_and(|v| v.eq_ignore_ascii_case(expected))
        {
            return Err(format!("Use a .{expected} output for this recording"));
        }
        let sidecar = if exporting {
            companion(&target)
        } else {
            target.clone()
        };
        let document = json!({"duration_ms":duration,"markers":markers});
        publish(
            exporting.then_some(target.as_path()),
            &sidecar,
            &document,
            |temp| media.write(&source, temp, &cuts, &list, duration),
        )?;
        response["sidecar"] = json!(sidecar);
        if exporting {
            response["output"] = json!(target);
        }
    }
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finished_capture_uses_saved_thresholds_and_keeps_the_original() {
        let _guard = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("finished-capture");
        let source = data.path.join("episode.wav");
        let input = crate::recorded_break::recording(&source, true);
        crate::engine_cli::settings_command(&[
            "--settings-set".into(),
            "ad_breaks.score=100".into(),
        ])
        .unwrap();
        let result = capture_copy(&source).unwrap();
        assert_eq!(result["thresholds"]["score"], 100);
        assert_eq!(result["cuts"], json!([]));
        assert!(Path::new(result["sidecar"].as_str().unwrap()).is_file());
        assert!(capture_copy(&source).is_err());
        assert_eq!(
            fs::read(data.path.join("episode.clean.wav")).unwrap(),
            input
        );
        assert_eq!(fs::read(source).unwrap(), input);
    }

    #[test]
    fn native_tape_keeps_fields_pcm_and_both_chapter_file_formats() {
        use crate::vhs_restore::{read_container, write_container, Clip, Container, FieldOrder};
        let _guard = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("chapter-tape");
        let source = data.path.join("fields.disctape");
        let mut tape = Container::new(64, 48, FieldOrder::BottomFieldFirst);
        tape.frames = (0..120)
            .map(|i| {
                let mut frame = Clip::new(64, 48, FieldOrder::BottomFieldFirst);
                frame.luma.fill(50 + i);
                frame.cb.fill(100 + i);
                frame
            })
            .collect();
        tape.channels = 2;
        tape.sample_rate = 8000;
        tape.samples = (0..4004 * 16).map(|n| (n as f32 * 0.01).sin()).collect();
        write_container(&source, &tape).unwrap();
        fs::write(
            source.with_extension("chapters.json"),
            json!({
                "recording":"fields.disctape",
                "chapters":[{"pts_ms":1500,"label":"Removed"},{"pts_ms":3003,"label":"Return"}]
            })
            .to_string(),
        )
        .unwrap();
        let response = operation(&json!({"action":"export","source":source,
            "cuts":[{"start_ms":1001,"end_ms":2002}]}))
        .unwrap();
        let target = Path::new(response["output"].as_str().unwrap());
        let kept = read_container(target).unwrap();
        assert_eq!(kept.frames.len(), 90);
        assert_eq!(kept.frames[30].field_order, FieldOrder::BottomFieldFirst);
        assert_eq!(kept.frames[30].luma, tape.frames[60].luma);
        assert_eq!(kept.frames[30].cb, tape.frames[60].cb);
        assert_eq!(kept.samples[..1001 * 16], tape.samples[..1001 * 16]);
        assert_eq!(kept.samples[1001 * 16..], tape.samples[2002 * 16..]);
        let scan = operation(&json!({"source":target})).unwrap();
        assert_eq!(scan["markers"], response["markers"]);
        assert_eq!(scan["markers"][2]["at_ms"], 2002);
        assert_eq!(scan["markers"][2]["label"], "Return");
    }

    #[test]
    fn competing_sidecar_rolls_back_only_our_own_recording() {
        let _guard = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("competing-export");
        let target = data.path.join("edited.wav");
        let sidecar = companion(&target);
        let source = data.path.join("source.wav");
        crate::recorded_break::recording(&source, false);
        let result = publish(Some(&target), &sidecar, &json!({"markers":[]}), |staged| {
            fs::copy(&source, staged).map_err(|e| e.to_string())?;
            fs::write(&sidecar, b"existing markers").map_err(|e| e.to_string())
        });
        assert!(result.unwrap_err().contains("publish chapters"));
        assert_eq!(fs::read(sidecar).unwrap(), b"existing markers");
        assert!(!target.exists());
        assert!(!fs::read_dir(&data.path)
            .unwrap()
            .flatten()
            .any(|f| f.file_name().to_string_lossy().starts_with(".chapter-")));
    }
}
