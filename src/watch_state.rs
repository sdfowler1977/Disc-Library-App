//! Local viewing history. The same transaction is used for explicit edits,
//! presented video frames and the disc player's measured clock.
use crate::preview_media_io::{read_source_frame, FrameSelector};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

type Result<T> = std::result::Result<T, String>;
pub const DEFAULT_PROFILE: &str = "Default";
pub const DEFAULT_THRESHOLD: f64 = 90.0;
pub const DEFAULT_CHECKPOINT_MS: u64 = 5000;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Item {
    pub source: PathBuf,
    /// Files use zero. Disc titles are numbered from one.
    pub title: u32,
    pub position_ms: u64,
    pub duration_ms: u64,
    pub watched: bool,
    pub last_watched_ms: Option<u64>,
}

impl Item {
    pub fn resume_ms(&self) -> u64 {
        if self.watched || self.position_ms >= self.duration_ms {
            0
        } else {
            self.position_ms
        }
    }

    fn progress(&mut self, position: u64, threshold: f64) -> Result<()> {
        if self.duration_ms == 0 || position > self.duration_ms {
            return Err(format!(
                "Position {position} ms is outside the {} ms item",
                self.duration_ms
            ));
        }
        self.position_ms = position;
        self.watched =
            position > 0 && (position as f64 * 100.0 >= self.duration_ms as f64 * threshold);
        self.last_watched_ms = Some(now()?);
        Ok(())
    }
}

fn now() -> Result<u64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_millis()
        .try_into()
        .map_err(|_| "Clock out of range".into())
}

#[derive(Serialize, Deserialize)]
struct Library {
    schema: u32,
    active: String,
    profiles: BTreeMap<String, Vec<Item>>,
}

impl Default for Library {
    fn default() -> Self {
        Self {
            schema: 1,
            active: DEFAULT_PROFILE.into(),
            profiles: BTreeMap::from([(DEFAULT_PROFILE.into(), Vec::new())]),
        }
    }
}

fn name(value: &str) -> Result<&str> {
    if value.trim().is_empty() || value.trim() != value || value.chars().any(char::is_control) {
        return Err("Choose a viewer name without surrounding spaces or control characters".into());
    }
    Ok(value)
}

impl Library {
    fn read(dir: &Path) -> Result<Self> {
        let path = dir.join("watch-state.json");
        let data = match fs::read(&path) {
            Ok(data) => data,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let library: Self =
            serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", path.display()))?;
        if library.schema != 1 || !library.profiles.contains_key(&library.active) {
            return Err(format!(
                "Unsupported or invalid viewing history at {}",
                path.display()
            ));
        }
        Ok(library)
    }

    fn edit<T>(dir: &Path, change: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        // A separate, stable inode protects read-modify-rename across processes.
        let lock = fs::File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(dir.join("watch-state.lock"))
            .map_err(|e| e.to_string())?;
        lock.lock().map_err(|e| e.to_string())?;
        let mut library = Self::read(dir)?;
        let result = change(&mut library)?;
        let data = serde_json::to_string(&library).map_err(|e| e.to_string())?;
        crate::render_queue::write_atomic(&dir.join("watch-state.json"), &data)?;
        Ok(result)
    }

    fn items(&self, profile: &str) -> Result<&[Item]> {
        self.profiles
            .get(name(profile)?)
            .map(Vec::as_slice)
            .ok_or_else(|| {
                format!("Unknown viewer {profile:?}. Select the name to create a profile.")
            })
    }

    fn find(&self, profile: &str, path: &Path, title: u32) -> Result<Option<&Item>> {
        Ok(self
            .items(profile)?
            .iter()
            .find(|i| i.source == path && i.title == title))
    }

    fn put(&mut self, profile: &str, item: Item) -> Result<()> {
        let items = self.profiles.get_mut(profile).ok_or("Unknown viewer")?;
        items.retain(|i| i.source != item.source || i.title != item.title);
        items.insert(0, item);
        Ok(())
    }
}

pub fn active_profile(dir: &Path) -> Result<String> {
    Ok(Library::read(dir)?.active)
}

/// Bind a running player to its original viewer, even if the selection changes
/// in a second window or process before the next checkpoint.
#[derive(Clone, Debug)]
pub struct Playback {
    dir: PathBuf,
    pub profile: String,
    pub item: Item,
    pub threshold_percent: f64,
}

impl Playback {
    pub fn open(
        dir: &Path,
        profile: Option<&str>,
        source: &Path,
        title: u32,
        duration_ms: u64,
        threshold_percent: f64,
    ) -> Result<Self> {
        threshold(threshold_percent)?;
        let library = Library::read(dir)?;
        let profile = profile.unwrap_or(&library.active);
        let source = canonical(source)?;
        let mut item = library
            .find(profile, &source, title)?
            .cloned()
            .unwrap_or_else(|| Item {
                source,
                title,
                ..Item::default()
            });
        if duration_ms > 0 {
            item.duration_ms = duration_ms;
        }
        Ok(Self {
            dir: dir.to_owned(),
            profile: profile.into(),
            item,
            threshold_percent,
        })
    }

    pub fn record(&mut self, position_ms: u64) -> Result<()> {
        let mut next = self.item.clone();
        next.progress(position_ms, self.threshold_percent)?;
        Library::edit(&self.dir, |lib| lib.put(&self.profile, next.clone()))?;
        self.item = next;
        Ok(())
    }
}

fn canonical(source: &Path) -> Result<PathBuf> {
    let path = fs::canonicalize(source).map_err(|e| format!("{}: {e}", source.display()))?;
    path.to_str().ok_or("A local item needs a Unicode path")?;
    Ok(path)
}

fn threshold(value: f64) -> Result<f64> {
    if !(0.0..=100.0).contains(&value) {
        return Err("Watched threshold must be between 0 and 100 percent".into());
    }
    Ok(value)
}

pub fn file_duration(path: &Path) -> Result<u64> {
    if !path.is_file() {
        return Err("Choose a media file or specify a disc title".into());
    }
    if let Ok(probe) = crate::media_pipeline::profile::profile(path) {
        if let Some(seconds) = probe.duration.filter(|s| s.is_finite() && *s > 0.0) {
            if probe.width > 0 && probe.height > 0 {
                return Ok((seconds * 1000.0).round() as u64);
            }
        }
    }
    let first = read_source_frame(path, &FrameSelector::default(), 0)?;
    if first.media.kind != "video" || first.media.duration_ms == 0 {
        return Err("This item has no timed video track".into());
    }
    Ok(first.media.duration_ms)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    action: String,
    profile: Option<String>,
    source: Option<PathBuf>,
    title: Option<u32>,
    position_ms: Option<u64>,
    threshold_percent: Option<f64>,
}

pub fn operation_in(input: &Value, dir: &Path) -> Result<Value> {
    operation_with_catalog(input, dir, std::iter::empty())
}

pub fn operation_with_catalog<'a>(
    input: &Value,
    dir: &Path,
    catalog: impl Iterator<Item = &'a str>,
) -> Result<Value> {
    let req: Request = serde_json::from_value(input.clone()).map_err(|e| e.to_string())?;
    let action = req.action.as_str();
    let percent = match req.threshold_percent {
        Some(value) => threshold(value)?,
        None => preferences(dir)?.threshold_percent,
    };
    let list = matches!(
        action,
        "profiles" | "select" | "continue" | "history" | "library"
    );
    if !list
        && !matches!(
            action,
            "status" | "update" | "resume" | "watched" | "unwatched"
        )
    {
        return Err(format!("Unknown watch state action {action:?}"));
    }
    if list && (req.source.is_some() || req.title.is_some()) {
        return Err(format!("{action} does not take a source or title"));
    }
    if req.title == Some(0) {
        return Err("Disc titles start at one. Omit title for a file.".into());
    }
    if req.position_ms.is_some() != (action == "update") {
        return Err("Only update takes a position_ms and it is required".into());
    }
    let mut library = if action == "select" {
        let viewer = name(req.profile.as_deref().ok_or("Choose a viewer name")?)?;
        let previous = Library::edit(dir, |lib| {
            lib.profiles.entry(viewer.into()).or_default();
            Ok(std::mem::replace(&mut lib.active, viewer.into()))
        })?;
        if previous != viewer {
            crate::dvd_remote::release_viewer(dir, &previous);
        }
        Library::read(dir)?
    } else {
        Library::read(dir)?
    };
    if req.profile.as_deref().unwrap_or(&library.active) == DEFAULT_PROFILE
        && (matches!(action, "history" | "continue") || req.title.is_some())
    {
        for (source, title, position_ms) in crate::dvd_remote::saved_positions(dir) {
            if library.find(DEFAULT_PROFILE, &source, title)?.is_some() {
                continue;
            }
            if let Ok(duration_ms) = crate::dvd_remote::watch_duration(&source, title) {
                if position_ms <= duration_ms {
                    library.put(
                        DEFAULT_PROFILE,
                        Item {
                            source,
                            title,
                            duration_ms,
                            position_ms,
                            watched: position_ms as f64 * 100.0 >= duration_ms as f64 * percent,
                            last_watched_ms: None,
                        },
                    )?;
                }
            }
        }
    }
    let profile = req.profile.as_deref().unwrap_or(&library.active);
    let items = library.items(profile)?;
    let mut result = json!({"operation":"watch_state", "action":action, "profile":profile,
        "active_profile":library.active, "threshold_percent":percent});
    if matches!(action, "profiles" | "select") {
        result["profiles"] = json!(library.profiles.keys().collect::<Vec<_>>());
        return Ok(result);
    }
    if action == "library" {
        let indexed = items
            .iter()
            .filter(|i| i.title == 0)
            .map(|i| (i.source.as_path(), i))
            .collect::<BTreeMap<_, _>>();
        let mut rows = Vec::new();
        for source in catalog {
            let source = fs::canonicalize(source).unwrap_or_else(|_| PathBuf::from(source));
            rows.push(
                indexed
                    .get(source.as_path())
                    .copied()
                    .cloned()
                    .unwrap_or_else(|| Item {
                        source,
                        ..Item::default()
                    }),
            );
        }
        result["items"] = json!(rows);
        return Ok(result);
    }
    if list {
        let mut rows: Vec<_> = items
            .iter()
            .filter(|item| action == "history" || item.resume_ms() > 0)
            .collect();
        // Stable ordering keeps the latest transaction first on clock ties.
        rows.sort_by_key(|i| std::cmp::Reverse(i.last_watched_ms));
        result["items"] = json!(rows);
        return Ok(result);
    }

    let path = canonical(req.source.as_deref().ok_or("Choose a local media source")?)?;
    let title = req.title.unwrap_or(0);
    let duration = if title > 0 {
        crate::dvd_remote::watch_duration(&path, title)?
    } else {
        file_duration(&path)?
    };
    if duration == 0 {
        return Err("The source has no measurable duration".into());
    }
    let mut item = library
        .find(profile, &path, title)?
        .cloned()
        .unwrap_or_else(|| Item {
            source: path.clone(),
            title,
            ..Item::default()
        });
    item.duration_ms = duration;
    let mut playback = Playback {
        dir: dir.to_owned(),
        profile: profile.to_owned(),
        item,
        threshold_percent: percent,
    };
    match action {
        "update" => playback.record(req.position_ms.ok_or("Provide position_ms")?)?,
        "watched" | "unwatched" => {
            playback.item = Library::edit(dir, |lib| {
                let mut item = lib
                    .find(profile, &path, title)?
                    .cloned()
                    .unwrap_or(playback.item);
                item.duration_ms = duration;
                item.watched = action == "watched";
                if item.watched {
                    item.last_watched_ms = Some(now()?);
                } else {
                    item.position_ms = 0;
                }
                lib.put(profile, item.clone())?;
                Ok(item)
            })?;
        }
        "resume" => {
            let start = playback.item.resume_ms();
            if title > 0 {
                result["playback"] =
                    crate::dvd_remote::resume_title(dir, profile, &path, title, start)?;
            } else {
                let selector = FrameSelector {
                    time_ms: Some(start),
                    ..Default::default()
                };
                let frame = read_source_frame(&path, &selector, 0)?;
                result["playback"] = frame.media.to_json();
                result["playback"]["width"] = json!(frame.width);
                result["playback"]["height"] = json!(frame.height);
            }
            result["start_ms"] = json!(start);
        }
        _ => {}
    }
    result["resume_ms"] = json!(playback.item.resume_ms());
    result["item"] = json!(playback.item);
    Ok(result)
}

pub struct Preferences {
    pub threshold_percent: f64,
    pub auto_resume: bool,
    pub checkpoint_ms: u64,
}

pub fn preferences(dir: &Path) -> Result<Preferences> {
    use crate::settings_registry::{parse_text_value, validate_descriptor_value, Origin};
    let mut settings = crate::dvd_remote::load_registry(dir)?;
    for key in [
        "watch_state.threshold_percent",
        "watch_state.auto_resume",
        "watch_state.checkpoint_ms",
    ] {
        if let Some((variable, raw)) = crate::overrides::studio_environment(key)? {
            let descriptor = settings.descriptor(key).ok_or("Missing watch setting")?;
            let value =
                parse_text_value(descriptor.kind, &raw).map_err(|e| format!("{variable}: {e}"))?;
            validate_descriptor_value(descriptor, &value).map_err(|e| e.to_string())?;
            settings
                .set_session(key, value)
                .map_err(|e| e.to_string())?;
        }
    }
    let (percent, origin) = settings
        .get_with_origin("watch_state.threshold_percent")
        .map_err(|e| e.to_string())?;
    let mut value = percent.as_float().ok_or("Invalid threshold")?;
    if origin == Origin::BuiltInDefault {
        let defaults: Value = serde_json::from_str(
            &settings
                .get_text("watch_state")
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        if let Some(saved) = defaults["threshold_percent"].as_f64() {
            value = saved;
        }
    }
    Ok(Preferences {
        threshold_percent: threshold(value)?,
        auto_resume: settings
            .get_bool("watch_state.auto_resume")
            .map_err(|e| e.to_string())?,
        checkpoint_ms: settings
            .get_int("watch_state.checkpoint_ms")
            .map_err(|e| e.to_string())?
            .try_into()
            .map_err(|_| "Invalid watch checkpoint interval")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_includes_boundary_and_restart_excludes_completed_items() {
        let mut item = Item {
            duration_ms: 2000,
            ..Default::default()
        };
        item.progress(1504, 75.25).unwrap();
        assert_eq!(item.resume_ms(), 1504);
        item.progress(1505, 75.25).unwrap();
        assert!(item.watched);
        assert_eq!(item.resume_ms(), 0);
        let saved = item.clone();
        assert!(item.progress(2001, 90.0).is_err());
        assert_eq!(item, saved);
        assert!(threshold(f64::NAN).is_err());
        assert!(threshold(-0.1).is_err());
        item.progress(0, 0.0).unwrap();
        assert!(!item.watched);
        item.progress(2000, 100.0).unwrap();
        assert!(item.watched);
    }

    #[test]
    fn concurrent_players_keep_their_bound_viewer_and_each_others_updates() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("watch-viewers");
        let mut players = Vec::new();
        for title in 1..=6 {
            players.push(Playback::open(&data.path, None, &data.path, title, 2000, 90.0).unwrap());
        }
        operation_in(&json!({"action":"select","profile":"Second"}), &data.path).unwrap();
        std::thread::scope(|scope| {
            for mut session in players {
                scope.spawn(move || session.record(session.item.title as u64 * 100).unwrap());
            }
        });
        let library = Library::read(&data.path).unwrap();
        assert!(library.items("Second").unwrap().is_empty());
        assert_eq!(library.items(DEFAULT_PROFILE).unwrap().len(), 6);
        for item in library.items(DEFAULT_PROFILE).unwrap() {
            assert_eq!(item.position_ms, u64::from(item.title) * 100);
        }
    }

    #[test]
    fn core_uses_local_settings_unless_a_request_overrides_them() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("watch-settings");
        fs::write(
            data.path.join("studio.json"),
            json!({"overrides":{"watch_state.threshold_percent":78.25}}).to_string(),
        )
        .unwrap();
        let list = json!({"action":"continue"});
        let custom = json!({"action":"continue","threshold_percent":64.5});
        assert_eq!(
            operation_in(&custom, &data.path).unwrap()["threshold_percent"],
            64.5
        );
        assert_eq!(
            operation_in(&list, &data.path).unwrap()["threshold_percent"],
            78.25
        );
        let bad_title = json!({"action":"status","source":data.path,"title":0});
        assert!(operation_in(&bad_title, &data.path)
            .unwrap_err()
            .contains("start at one"));
    }

    #[test]
    fn malformed_history_is_never_replaced_by_an_empty_library() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("watch-malformed");
        let path = data.path.join("watch-state.json");
        for bytes in ["{", r#"{"schema":88,"profiles":{},"active":"Unknown"}"#] {
            fs::write(&path, bytes).unwrap();
            assert!(
                operation_in(&json!({"action":"select","profile":"Second"}), &data.path).is_err()
            );
            assert_eq!(fs::read_to_string(&path).unwrap(), bytes);
        }
    }
}
