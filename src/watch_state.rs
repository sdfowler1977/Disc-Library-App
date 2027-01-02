//! Anonymous local Continue Watching and resume state. The same transaction is
//! used for explicit edits, presented video frames and the disc player's
//! measured clock.
use crate::preview_media_io::{read_source_frame, FrameSelector};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, String>;
pub const DEFAULT_THRESHOLD: f64 = 90.0;
pub const DEFAULT_CHECKPOINT_MS: u64 = 5000;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Item {
    pub source: PathBuf,
    /// Files use zero. Disc titles are numbered from one.
    pub title: u32,
    pub position_ms: u64,
    pub duration_ms: u64,
    pub watched: bool,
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
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Library {
    schema: u32,
    items: Vec<Item>,
}

impl Default for Library {
    fn default() -> Self {
        Self {
            schema: 1,
            items: Vec::new(),
        }
    }
}

impl Library {
    fn read(dir: &Path) -> Result<Self> {
        let path = fs_path(&dir.join("watch-state.json"));
        let data = match fs::read(&path) {
            Ok(data) => data,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        #[cfg_attr(not(windows), allow(unused_mut))]
        let mut library: Self =
            serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", path.display()))?;
        if library.schema != 1 {
            return Err(format!(
                "Unsupported or invalid resume state at {}",
                path.display()
            ));
        }
        #[cfg(windows)]
        library.normalize_loaded();
        Ok(library)
    }

    #[cfg(windows)]
    fn normalize_loaded(&mut self) {
        let mut normalized = Vec::with_capacity(self.items.len());
        for mut item in self.items.drain(..) {
            item.source = simplify_windows_path(item.source);
            if !normalized
                .iter()
                .any(|existing: &Item| existing.source == item.source && existing.title == item.title)
            {
                normalized.push(item);
            }
        }
        self.items = normalized;
    }

    fn edit<T>(dir: &Path, change: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let dir_fs = fs_path(dir);
        fs::create_dir_all(&dir_fs).map_err(|e| e.to_string())?;
        // A separate, stable inode protects read-modify-rename across processes.
        let lock = fs::File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(fs_path(&dir.join("watch-state.lock")))
            .map_err(|e| e.to_string())?;
        lock.lock().map_err(|e| e.to_string())?;
        let mut library = Self::read(dir)?;
        let result = change(&mut library)?;
        let data = serde_json::to_string(&library).map_err(|e| e.to_string())?;
        crate::render_queue::write_atomic(&fs_path(&dir.join("watch-state.json")), &data)?;
        Ok(result)
    }

    fn find(&self, path: &Path, title: u32) -> Option<&Item> {
        self.items
            .iter()
            .find(|i| i.source == path && i.title == title)
    }

    fn put(&mut self, item: Item) {
        self.items
            .retain(|i| i.source != item.source || i.title != item.title);
        self.items.insert(0, item);
    }

    fn update_in_place_or_put(&mut self, item: Item) {
        if let Some(existing) = self
            .items
            .iter_mut()
            .find(|i| i.source == item.source && i.title == item.title)
        {
            *existing = item;
        } else {
            self.items.insert(0, item);
        }
    }

    fn push_if_missing(&mut self, item: Item) {
        if self.find(&item.source, item.title).is_none() {
            self.items.push(item);
        }
    }

    fn remove(&mut self, path: &Path, title: u32) -> usize {
        let before = self.items.len();
        self.items
            .retain(|i| i.source != path || i.title != title);
        before - self.items.len()
    }

    fn clear(&mut self) -> usize {
        let count = self.items.len();
        self.items.clear();
        count
    }
}

/// Active local playback tracker for one media item.
#[derive(Clone, Debug)]
pub struct Playback {
    dir: PathBuf,
    pub item: Item,
    pub threshold_percent: f64,
}

impl Playback {
    pub fn open(
        dir: &Path,
        source: &Path,
        title: u32,
        duration_ms: u64,
        threshold_percent: f64,
    ) -> Result<Self> {
        threshold(threshold_percent)?;
        let library = Library::read(dir)?;
        let source = canonical(source)?;
        let mut item = library
            .find(&source, title)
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
            item,
            threshold_percent,
        })
    }

    pub fn record(&mut self, position_ms: u64) -> Result<()> {
        let mut next = self.item.clone();
        next.progress(position_ms, self.threshold_percent)?;
        Library::edit(&self.dir, |lib| {
            lib.put(next.clone());
            Ok(())
        })?;
        self.item = next;
        Ok(())
    }
}

pub(crate) fn canonical(source: &Path) -> Result<PathBuf> {
    let raw = canonicalize_path(source).map_err(|e| format!("{}: {e}", source.display()))?;
    let path = simplify_windows_path(raw);
    path.to_str().ok_or("A local item needs a Unicode path")?;
    Ok(path)
}

#[cfg(windows)]
fn canonicalize_path(source: &Path) -> std::io::Result<PathBuf> {
    match fs::canonicalize(source) {
        Ok(path) => Ok(path),
        Err(first_err) => {
            if let Some(extended) = windows_verbatim_path(source) {
                if let Ok(path) = fs::canonicalize(&extended) {
                    return Ok(path);
                }
            }
            Err(first_err)
        }
    }
}

#[cfg(not(windows))]
fn canonicalize_path(source: &Path) -> std::io::Result<PathBuf> {
    fs::canonicalize(source)
}

#[cfg(windows)]
fn fs_path(path: &Path) -> PathBuf {
    let Some(text) = path.to_str() else {
        return path.to_path_buf();
    };
    if text.starts_with(r"\\?\") || text.starts_with(r"\\.\") {
        return path.to_path_buf();
    }
    if text.encode_utf16().count() >= 248 {
        if let Some(extended) = windows_verbatim_path(path) {
            return extended;
        }
    }
    path.to_path_buf()
}

#[cfg(not(windows))]
fn fs_path(path: &Path) -> PathBuf {
    path.to_path_buf()
}

#[cfg(windows)]
fn windows_verbatim_path(path: &Path) -> Option<PathBuf> {
    if let Some(raw) = path.to_str() {
        if raw.starts_with(r"\\?\") || raw.starts_with(r"\\.\") {
            return None;
        }
    }
    let abs = std::path::absolute(path).ok()?;
    let abs_str = abs.to_str()?;
    to_windows_verbatim_str(abs_str).map(PathBuf::from)
}

#[cfg_attr(not(windows), allow(dead_code))]
fn to_windows_verbatim_str(abs: &str) -> Option<String> {
    if abs.starts_with(r"\\?\") || abs.starts_with(r"\\.\") {
        return Some(abs.to_owned());
    }
    if let Some(unc) = abs.strip_prefix(r"\\") {
        if unc.is_empty() || unc.starts_with('\\') {
            return None;
        }
        return Some(format!(r"\\?\UNC\{unc}"));
    }
    let bytes = abs.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && bytes[2] == b'\\'
    {
        return Some(format!(r"\\?\{abs}"));
    }
    None
}

#[cfg(windows)]
fn simplify_windows_path(path: PathBuf) -> PathBuf {
    let is_dir = path.is_dir();
    if let Some(raw) = path.to_str() {
        if let Some(clean) = strip_unnecessary_windows_verbatim(raw, is_dir) {
            return PathBuf::from(clean);
        }
    }
    path
}

#[cfg(not(windows))]
fn simplify_windows_path(path: PathBuf) -> PathBuf {
    path
}

/// Strip a Windows `\\?\` or `\\?\UNC\` verbatim prefix when the unprefixed
/// Win32 path is safe without extended-length syntax.
///
/// Preserves the verbatim prefix for extended-length paths (`>= 260` UTF-16
/// code units for files, `>= 248` for directories), volume/device namespaces,
/// and path components that Win32 would otherwise rewrite (trailing dots or
/// spaces, or reserved DOS device names).
#[cfg_attr(not(windows), allow(dead_code))]
fn strip_unnecessary_windows_verbatim(raw: &str, is_dir: bool) -> Option<String> {
    let candidate = if raw
        .get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(r"\\?\UNC\"))
    {
        let unc = &raw[8..];
        if unc.is_empty() || unc.starts_with('\\') {
            return None;
        }
        format!(r"\\{unc}")
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        let bytes = rest.as_bytes();
        if bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && bytes[2] == b'\\'
        {
            rest.to_owned()
        } else {
            return None;
        }
    } else {
        return None;
    };

    let limit = if is_dir { 248 } else { 260 };
    if candidate.encode_utf16().count() >= limit {
        return None;
    }

    let tail = if let Some(unc) = candidate.strip_prefix(r"\\") {
        let mut parts = unc.splitn(3, '\\');
        let server = parts.next().unwrap_or_default();
        let share = parts.next().unwrap_or_default();
        if server.is_empty() || share.is_empty() {
            return None;
        }
        parts.next().unwrap_or_default()
    } else {
        &candidate[3..]
    };

    for segment in tail.split('\\').filter(|s| !s.is_empty()) {
        if segment == "." || segment == ".." || segment.contains('/') {
            return None;
        }
        if segment.ends_with('.') || segment.ends_with(' ') {
            return None;
        }
        if is_windows_reserved_device_name(segment) {
            return None;
        }
    }

    Some(candidate)
}

#[cfg_attr(not(windows), allow(dead_code))]
fn is_windows_reserved_device_name(segment: &str) -> bool {
    let stem = segment.split('.').next().unwrap_or(segment);
    let stem = stem.trim_end_matches(' ');
    if stem.len() == 3 {
        stem.eq_ignore_ascii_case("CON")
            || stem.eq_ignore_ascii_case("PRN")
            || stem.eq_ignore_ascii_case("AUX")
            || stem.eq_ignore_ascii_case("NUL")
    } else if stem.len() == 4 {
        let bytes = stem.as_bytes();
        (b'1'..=b'9').contains(&bytes[3])
            && (stem[..3].eq_ignore_ascii_case("COM") || stem[..3].eq_ignore_ascii_case("LPT"))
    } else {
        false
    }
}

fn threshold(value: f64) -> Result<f64> {
    if !(0.0..=100.0).contains(&value) {
        return Err("Watched threshold must be between 0 and 100 percent".into());
    }
    Ok(value)
}

pub fn file_duration(path: &Path) -> Result<u64> {
    let path = canonical(path).unwrap_or_else(|_| path.to_path_buf());
    if !path.is_file() {
        return Err("Choose a media file or specify a disc title".into());
    }
    if let Ok(probe) = crate::media_pipeline::profile::profile(&path) {
        if let Some(seconds) = probe.duration.filter(|s| s.is_finite() && *s > 0.0) {
            if probe.width > 0 && probe.height > 0 {
                return Ok((seconds * 1000.0).round() as u64);
            }
        }
    }
    let first = read_source_frame(&path, &FrameSelector::default(), 0)?;
    if first.media.kind != "video" || first.media.duration_ms == 0 {
        return Err("This item has no timed video track".into());
    }
    Ok(first.media.duration_ms)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    action: String,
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
    let list = matches!(action, "continue" | "history" | "library");
    if !list
        && !matches!(
            action,
            "status" | "update" | "resume" | "watched" | "unwatched" | "clear"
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
    let mut result = json!({
        "operation": "watch_state",
        "action": action,
        "threshold_percent": percent,
    });
    if action == "clear" {
        if let Some(raw_source) = req.source.as_deref() {
            let path = canonical(raw_source)
                .unwrap_or_else(|_| simplify_windows_path(raw_source.to_path_buf()));
            let title = req.title.unwrap_or(0);
            let (cleared, items) = Library::edit(dir, |lib| {
                let removed = lib.remove(&path, title);
                Ok((removed, lib.items.clone()))
            })?;
            if title > 0 {
                crate::dvd_remote::clear_saved_positions(dir, Some((&path, title)))?;
            }
            result["cleared"] = json!(cleared);
            result["remaining"] = json!(items.len());
            result["items"] = json!(items);
            return Ok(result);
        }
        if req.title.is_some() {
            return Err("Choose a local media source".into());
        }
        let cleared = Library::edit(dir, |lib| Ok(lib.clear()))?;
        crate::dvd_remote::clear_saved_positions(dir, None)?;
        result["cleared"] = json!(cleared);
        result["remaining"] = json!(0);
        result["items"] = json!([]);
        return Ok(result);
    }

    let mut library = Library::read(dir)?;
    if matches!(action, "history" | "continue") || req.title.is_some() {
        for (source, title, position_ms) in crate::dvd_remote::saved_positions(dir) {
            let source = canonical(&source).unwrap_or_else(|_| simplify_windows_path(source));
            if library.find(&source, title).is_some() {
                continue;
            }
            if let Ok(duration_ms) = crate::dvd_remote::watch_duration(&source, title) {
                if position_ms <= duration_ms {
                    library.push_if_missing(Item {
                        source,
                        title,
                        duration_ms,
                        position_ms,
                        watched: position_ms as f64 * 100.0 >= duration_ms as f64 * percent,
                    });
                }
            }
        }
    }
    let items = library.items.as_slice();
    if action == "library" {
        let indexed = items
            .iter()
            .filter(|i| i.title == 0)
            .map(|i| (i.source.as_path(), i))
            .collect::<BTreeMap<_, _>>();
        let mut rows = Vec::new();
        for source in catalog {
            let source = canonical(Path::new(source))
                .unwrap_or_else(|_| simplify_windows_path(PathBuf::from(source)));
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
        let rows: Vec<_> = items
            .iter()
            .filter(|item| action == "history" || item.resume_ms() > 0)
            .collect();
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
        .find(&path, title)
        .cloned()
        .unwrap_or_else(|| Item {
            source: path.clone(),
            title,
            ..Item::default()
        });
    item.duration_ms = duration;
    let mut playback = Playback {
        dir: dir.to_owned(),
        item,
        threshold_percent: percent,
    };
    match action {
        "update" => playback.record(req.position_ms.ok_or("Provide position_ms")?)?,
        "watched" | "unwatched" => {
            playback.item = Library::edit(dir, |lib| {
                let mut item = lib
                    .find(&path, title)
                    .cloned()
                    .unwrap_or(playback.item);
                item.duration_ms = duration;
                item.watched = action == "watched";
                if item.watched {
                    lib.put(item.clone());
                } else {
                    item.position_ms = 0;
                    lib.update_in_place_or_put(item.clone());
                }
                Ok(item)
            })?;
        }
        "resume" => {
            let start = playback.item.resume_ms();
            if title > 0 {
                result["playback"] =
                    crate::dvd_remote::resume_title(dir, &path, title, start)?;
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
    let mut settings = crate::dvd_remote::load_registry(&fs_path(dir))?;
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

