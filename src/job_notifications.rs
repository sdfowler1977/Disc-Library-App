//! Local notices for terminal job outcomes. Only the worker that owns the
//! result publishes a notice. Status readers and queue restores never replay it.
use crate::{
    overrides,
    settings_registry::{Origin, SettingsRegistry},
};
use disc_os_ffi::notifications::{self, LocalTime, ShortcutPolicy};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Preferences {
    pub success: bool,
    pub failure: bool,
    pub desktop: bool,
    pub sound: bool,
    pub quiet_enabled: bool,
    pub quiet_start: String,
    pub quiet_end: String,
    pub bus_timeout_ms: u64,
    pub shortcut_path_units: u64,
    pub shortcut_retries: u64,
    pub shortcut_retry_delay_ms: u64,
}

impl Default for Preferences {
    fn default() -> Self {
        let shortcut = ShortcutPolicy::default();
        Self {
            success: true,
            failure: true,
            desktop: false,
            sound: false,
            quiet_enabled: false,
            quiet_start: "22:00".into(),
            quiet_end: "07:00".into(),
            bus_timeout_ms: 5000,
            shortcut_path_units: shortcut.path_units,
            shortcut_retries: shortcut.retries,
            shortcut_retry_delay_ms: shortcut.retry_delay_ms,
        }
    }
}

pub fn minute_of_day(value: &str) -> Result<u16> {
    let error = "Use a local time in HH:MM format (00:00 through 23:59)";
    let [a, b, b':', c, d] = *value.as_bytes() else {
        return Err(error.into());
    };
    if ![a, b, c, d].iter().all(u8::is_ascii_digit) {
        return Err(error.into());
    }
    let hour = (a - b'0') * 10 + (b - b'0');
    let minute = (c - b'0') * 10 + (d - b'0');
    if hour >= 24 || minute >= 60 {
        return Err(error.into());
    }
    Ok(u16::from(hour) * 60 + u16::from(minute))
}

impl Preferences {
    fn shortcut_policy(&self) -> ShortcutPolicy {
        ShortcutPolicy {
            path_units: self.shortcut_path_units,
            retries: self.shortcut_retries,
            retry_delay_ms: self.shortcut_retry_delay_ms,
        }
    }

    pub fn parse(value: Value) -> Result<Self> {
        if !value.is_object() {
            return Err("Expected notification settings".into());
        }
        let settings: Self =
            serde_json::from_value(value).map_err(|e| format!("Job notifications: {e}"))?;
        minute_of_day(&settings.quiet_start)?;
        minute_of_day(&settings.quiet_end)?;
        if settings.bus_timeout_ms == 0 {
            return Err("The desktop bus timeout must be positive".into());
        }
        Ok(settings)
    }

    pub fn resolve(settings: &SettingsRegistry) -> Result<Self> {
        let raw = settings
            .get_text("job_notifications")
            .map_err(|e| e.to_string())?;
        let mut prefs: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let fields = prefs
            .as_object_mut()
            .ok_or("Expected notification settings")?;
        for d in settings.descriptors() {
            if let Some(name) = d.key.strip_prefix("job_notifications.") {
                let (v, origin) = settings.get_with_origin(d.key).map_err(|e| e.to_string())?;
                if origin != Origin::BuiltInDefault || !fields.contains_key(name) {
                    fields.insert(name.into(), v.to_json());
                }
            }
        }
        Self::parse(prefs)
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("studio.json");
        if fs::symlink_metadata(&path).is_ok_and(|meta| !meta.is_file()) {
            return Err("Notification settings require a regular settings file".into());
        }
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
        };
        // Read just this feature's layers. A broken unrelated device setting
        // must not change the user's quiet period or event selection.
        let mut document: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let map = document
            .as_object_mut()
            .ok_or("Invalid settings document")?;
        map.retain(|k, _| matches!(k.as_str(), "profile" | "overrides"));
        for layer in map.values_mut() {
            layer
                .as_object_mut()
                .ok_or("Invalid settings layer")?
                .retain(|k, _| k == "job_notifications" || k.starts_with("job_notifications."));
        }
        let settings = SettingsRegistry::from_json_value(&document).map_err(|e| e.to_string())?;
        Self::resolve(&settings)
    }

    // Start is inclusive, end is exclusive. Equal times deliberately mute
    // the whole day while the quiet switch is enabled.
    fn quiet(&self, minute: u16) -> bool {
        if !self.quiet_enabled {
            return false;
        }
        let (Ok(start), Ok(end)) = (
            minute_of_day(&self.quiet_start),
            minute_of_day(&self.quiet_end),
        ) else {
            return true;
        };
        if start < end {
            (start..end).contains(&minute)
        } else {
            minute >= start || minute < end
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Disc,
    Conversion,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Event {
    Success,
    Failure,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Delivery {
    HistoryOnly,
    Quiet,
    Submitted,
    Unavailable,
    SettingsUnavailable,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Notice {
    pub time_ms: u64,
    pub local_time: String,
    pub kind: Kind,
    pub event: Event,
    pub name: String,
    pub job_id: Option<String>,
    pub phase: String,
    pub delivery: Delivery,
    pub sound_requested: bool,
}

fn display_name(name: &str, kind: Kind) -> String {
    // Never copy full paths, error messages, command arguments or metadata into
    // desktop messages. Remove line breaks and bidirectional control characters.
    let name = name.rsplit(['/', '\\']).next().unwrap_or_default().replace(
        |c: char| c.is_control() || matches!(c, '\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}'),
        " ",
    );
    match (name.trim(), kind) {
        ("", Kind::Disc) => "Disc".into(),
        ("", Kind::Conversion) => "Conversion".into(),
        (s, _) => s.to_owned(),
    }
}

/// This is a side effect of a committed job result. Desktop or storage errors
/// cannot become a job error, a retry request or an eject decision.
pub fn finished(kind: Kind, event: Event, name: &str, job_id: Option<&str>, phase: &str) {
    let dir = overrides::unified_data_dir();
    let prefs = Preferences::load(&dir);
    let now = notifications::local_time();
    let Some(item) = notice(prefs.as_ref().ok(), now, kind, event, name, job_id, phase) else {
        return;
    };
    if let Err(e) = append(&dir, &item) {
        use std::io::Write;
        let _ = writeln!(io::stderr(), "Notification history unavailable: {e}");
    }
}

fn notice(
    prefs: Option<&Preferences>,
    now: Option<LocalTime>,
    kind: Kind,
    event: Event,
    name: &str,
    job_id: Option<&str>,
    phase: &str,
) -> Option<Notice> {
    let time_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let local_time = now
        .map(|t| {
            format!(
                "{:04}-{:02}-{:02} {:02}:{:02}",
                t.year, t.month, t.day, t.hour, t.minute
            )
        })
        .unwrap_or_default();
    let name = display_name(name, kind);
    let mut sound_requested = false;
    let delivery = match prefs {
        None => Delivery::SettingsUnavailable,
        Some(p) if event == Event::Success && !p.success => return None,
        Some(p) if event == Event::Failure && !p.failure => return None,
        Some(p) if !p.desktop => Delivery::HistoryOnly,
        Some(p) if p.quiet_enabled && now.is_none_or(|t| p.quiet(t.hour * 60 + t.minute)) => {
            Delivery::Quiet
        }
        Some(p) => {
            let title = match (kind, event) {
                (Kind::Disc, Event::Success) => "Disc job finished",
                (Kind::Disc, Event::Failure) => "Disc job failed",
                (Kind::Conversion, Event::Success) => "Conversion finished",
                (Kind::Conversion, Event::Failure) => "Conversion failed",
            };
            sound_requested = p.sound;
            match notifications::submit_with_policy(
                title,
                &name,
                p.sound,
                Duration::from_millis(p.bus_timeout_ms),
                p.shortcut_policy(),
            ) {
                Ok(()) => Delivery::Submitted,
                Err(_) => Delivery::Unavailable,
            }
        }
    };
    Some(Notice {
        time_ms,
        local_time,
        kind,
        event,
        name,
        job_id: job_id.map(str::to_owned),
        phase: phase.to_owned(),
        delivery,
        sound_requested,
    })
}

pub fn conversion<T>(source: &Path, outcome: &Result<T>) {
    let (event, phase) = match outcome {
        Err(e) if e.eq_ignore_ascii_case("cancelled") || e == "Stopped by user" => return,
        Err(_) => (Event::Failure, "Failed"),
        Ok(_) => (Event::Success, "Completed"),
    };
    finished(
        Kind::Conversion,
        event,
        &source.to_string_lossy(),
        None,
        phase,
    );
}

pub fn disc(input: &Value, outcome: &Result<Value>) {
    let name = [
        "source",
        "output",
        "image",
        "device",
        "path",
        "input",
        "output_dir",
    ]
    .iter()
    .find_map(|&k| input[k].as_str())
    .unwrap_or("Disc");
    let Some(event) = disc_event(input, outcome) else {
        return;
    };
    finished(
        Kind::Disc,
        event,
        name,
        None,
        input["action"].as_str().unwrap_or("dump"),
    );
}

fn disc_event(input: &Value, outcome: &Result<Value>) -> Option<Event> {
    Some(match outcome {
        Err(e) if e.eq_ignore_ascii_case("cancelled") || e == "Stopped by user" => return None,
        Err(_) => Event::Failure,
        // Audio extraction reports per-track failures in a successful response.
        Ok(v) if matches!(v["status"].as_str(), Some("partial" | "failed")) => Event::Failure,
        Ok(v)
            if v["matched"] == false
                || (v["verified"] == false
                    && (input["action"] == "verify" || input["verify_after_burn"] != false)) =>
        {
            Event::Failure
        }
        Ok(_) => Event::Success,
    })
}

fn folder(dir: &Path) -> Result<PathBuf> {
    let path = dir.join("notifications");
    if fs::symlink_metadata(&path).is_ok_and(|m| !m.is_dir()) {
        return Err("The notification folder must be a local directory".into());
    }
    Ok(path)
}

// Independent, atomically published records let concurrent workers finish in
// any process without holding a queue lock or rewriting the entire history.
fn append(dir: &Path, item: &Notice) -> Result<()> {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let folder = folder(dir)?;
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder
        .recursive(true)
        .create(&folder)
        .map_err(|e| e.to_string())?;
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let path = folder.join(format!(
        "{timestamp:039}-{}-{sequence:020}.json",
        std::process::id()
    ));
    overrides::write_atomic_settings(&path, &serde_json::to_vec(item).map_err(|e| e.to_string())?)
}

fn entries(dir: &Path) -> Result<Vec<PathBuf>> {
    let files = match fs::read_dir(folder(dir)?) {
        Ok(files) => files,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(vec![]),
        Err(e) => return Err(e.to_string()),
    };
    let mut paths = Vec::new();
    for entry in files {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        let Some(stem) = path.file_stem().and_then(|n| n.to_str()) else {
            continue;
        };
        let mut parts = stem.split('-');
        if path.extension().is_some_and(|ext| ext == "json")
            && parts.next().is_some_and(|s| s.len() == 39)
            && parts.next().is_some_and(|s| s.parse::<u32>().is_ok())
            && parts.next().is_some_and(|s| s.len() == 20)
            && parts.next().is_none()
            && stem
                .split('-')
                .all(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
            && entry.file_type().map_err(|e| e.to_string())?.is_file()
        {
            paths.push(path);
        }
    }
    paths.sort_unstable_by(|a, b| b.cmp(a));
    Ok(paths)
}

pub fn history(dir: &Path, offset: usize, limit: usize) -> Result<Value> {
    let paths = entries(dir)?;
    let total = paths.len();
    let mut items = Vec::new();
    let mut unreadable = 0usize;
    for path in paths
        .into_iter()
        .skip(offset)
        .take(if limit == 0 { usize::MAX } else { limit })
    {
        match fs::read(path)
            .ok()
            .and_then(|raw| serde_json::from_slice::<Notice>(&raw).ok())
        {
            Some(item) => items.push(item),
            None => unreadable += 1,
        }
    }
    Ok(json!({"entries":items,"total":total,"offset":offset,"unreadable":unreadable}))
}

pub fn clear(dir: &Path) -> Result<usize> {
    let mut cleared = 0;
    for path in entries(dir)? {
        match fs::remove_file(&path) {
            Ok(()) => cleared += 1,
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(cleared)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortcut_policy_resolves_older_settings_and_individual_overrides() {
        use crate::settings_registry::SettingValue;
        let old = Preferences::parse(json!({"sound": true})).unwrap();
        assert_eq!(old.shortcut_policy(), ShortcutPolicy::default());
        let mut settings = SettingsRegistry::new();
        settings
            .set_user(
                "job_notifications",
                SettingValue::Text(
                    json!({
                        "shortcut_path_units": 32769,
                        "shortcut_retries": 8,
                        "shortcut_retry_delay_ms": 19
                    })
                    .to_string(),
                ),
            )
            .unwrap();
        for key in [
            "shortcut_path_units",
            "shortcut_retries",
            "shortcut_retry_delay_ms",
        ] {
            let name = format!("job_notifications.{key}");
            assert!(settings.set_user(&name, SettingValue::Int(-1)).is_err());
            assert!(settings
                .set_user(&name, SettingValue::Int(i128::from(u64::MAX) + 1))
                .is_err());
        }
        settings
            .set_user(
                "job_notifications.shortcut_retries",
                SettingValue::Int(u64::MAX.into()),
            )
            .unwrap();
        settings
            .set_user(
                "job_notifications.shortcut_retry_delay_ms",
                SettingValue::Int(0),
            )
            .unwrap();
        let restored = SettingsRegistry::from_json(&settings.to_json_string()).unwrap();
        assert_eq!(
            Preferences::resolve(&restored).unwrap().shortcut_policy(),
            ShortcutPolicy {
                path_units: 32769,
                retries: u64::MAX,
                retry_delay_ms: 0,
            }
        );
    }

    #[test]
    fn partial_disc_results_and_failed_verification_are_failures() {
        for status in ["partial", "failed"] {
            assert_eq!(
                disc_event(&json!({"action":"rip"}), &Ok(json!({"status":status}))),
                Some(Event::Failure)
            );
        }
        let skipped = json!({"action":"master_iso","verify_after_burn":false});
        let failed = Ok(json!({"verified":false}));
        assert_eq!(disc_event(&skipped, &failed), Some(Event::Success));
        let verify = json!({"action":"verify"});
        assert_eq!(disc_event(&verify, &failed), Some(Event::Failure));
        assert_eq!(
            disc_event(&verify, &Ok(json!({"matched":false}))),
            Some(Event::Failure)
        );
        assert_eq!(disc_event(&verify, &Err("cancelled".into())), None);
    }

    #[test]
    fn quiet_periods_use_local_half_open_minutes_including_overnight() {
        let mut p = Preferences {
            quiet_enabled: true,
            ..Default::default()
        };
        for (time, expected) in [
            ("21:59", false),
            ("22:00", true),
            ("23:59", true),
            ("00:00", true),
            ("06:59", true),
            ("07:00", false),
        ] {
            assert_eq!(p.quiet(minute_of_day(time).unwrap()), expected, "{time}");
        }
        p.quiet_start = "05:00".into();
        assert!(!p.quiet(299));
        assert!(p.quiet(300));
        assert!(!p.quiet(420));
        p.quiet_start = p.quiet_end.clone();
        assert!((0..1440).all(|m| p.quiet(m)));
        p.quiet_enabled = false;
        assert!(!(0..1440).any(|m| p.quiet(m)));
        assert!(notifications::local_time().is_some_and(|t| t.hour < 24 && t.minute < 60));
    }

    #[test]
    fn invalid_fields_and_destructive_defaults_cannot_be_saved() {
        let mut registry = SettingsRegistry::new();
        use crate::settings_registry::SettingValue;
        for invalid in [
            "7:00", " 07:00", "12:60", "24:00", "aa:bb", "09:4", "00:00:00",
        ] {
            assert!(registry
                .set_user(
                    "job_notifications.quiet_end",
                    SettingValue::Text(invalid.into())
                )
                .is_err());
        }
        for invalid in [
            json!({"action":"clear","confirm_clear":true}),
            json!({"sound":1}),
            json!({"bus_timeout_ms":0}),
            json!({"url":"remote"}),
        ] {
            assert!(registry
                .set_user("job_notifications", SettingValue::Text(invalid.to_string()))
                .is_err());
        }
        assert!(registry
            .set_user("job_notifications.bus_timeout_ms", SettingValue::Int(0))
            .is_err());
    }

    #[test]
    fn quiet_and_filtered_notices_never_request_sound_or_expose_source_paths() {
        let mut prefs = Preferences {
            success: false,
            desktop: true,
            sound: true,
            quiet_enabled: true,
            ..Default::default()
        };
        let sample = |prefs: &Preferences, event| {
            notice(
                Some(prefs),
                None,
                Kind::Disc,
                event,
                "C:\\private\\Test\nDisc\u{202e}",
                Some("123"),
                "Attention",
            )
        };
        assert!(sample(&prefs, Event::Success).is_none());
        let failure = sample(&prefs, Event::Failure).unwrap();
        assert_eq!(failure.name, "Test Disc");
        assert_eq!(failure.delivery, Delivery::Quiet);
        assert!(!failure.sound_requested);
        prefs.failure = false;
        assert!(sample(&prefs, Event::Failure).is_none());
        prefs.success = true;
        prefs.desktop = false;
        let success = sample(&prefs, Event::Success).unwrap();
        assert_eq!(success.delivery, Delivery::HistoryOnly);
        assert!(!success.sound_requested);
    }

    #[test]
    fn concurrent_history_is_paged_and_clear_leaves_unrelated_files_alone() {
        let _guard = overrides::test_env_lock();
        let data = overrides::TestDataDir::new("notice-storage");
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    let item = notice(
                        Some(&Preferences::default()),
                        None,
                        Kind::Conversion,
                        Event::Success,
                        "chapter.wav",
                        None,
                        "Completed",
                    )
                    .unwrap();
                    append(&data.path, &item).unwrap();
                });
            }
        });
        let folder = folder(&data.path).unwrap();
        let other = folder.join("2026-12-25.json");
        fs::write(&other, "important").unwrap();
        assert_eq!(
            history(&data.path, 3, 2).unwrap()["entries"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(history(&data.path, 0, 0).unwrap()["total"], 8);
        fs::write(&entries(&data.path).unwrap()[0], "damaged").unwrap();
        let h = history(&data.path, 0, 0).unwrap();
        assert_eq!(h["unreadable"], 1);
        assert_eq!(h["entries"].as_array().unwrap().len(), 7);
        assert_eq!(clear(&data.path).unwrap(), 8);
        assert_eq!(fs::read_to_string(other).unwrap(), "important");
    }
}
