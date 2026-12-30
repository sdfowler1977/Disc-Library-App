//! Unified radio and podcast catalog engine backing `stream_ingest::radio_catalog_operation`,
//! `stream_ingest::cli_radio_catalog`, and `stream_ingest::StreamSchedulerWorker`.
mod directory;
mod recording;
mod scheduler;
mod transport;
mod uri;
mod xml;

use crate::settings_registry::SettingsRegistry;
use crate::stream_ingest::{
    default_station_catalog_path, is_capturable_radio_url, RadioCatalogEntry, RadioCatalogQuery,
    RadioStationCatalog,
};
pub(crate) use directory::Entry;
pub(crate) use scheduler::{poll_due_jobs, Job as CatalogJob};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use transport::location;
use uri::RadioUrl;

type R<T> = Result<T, String>;

pub(super) fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

pub(super) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub(super) fn extension(url: &RadioUrl) -> String {
    Path::new(url.path())
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

pub(super) fn workers() -> usize {
    use crate::memory_budget::{shared_policy, ResourceMode};
    let limits = shared_policy().runtime_limits();
    match limits.mode {
        ResourceMode::Standard => limits.cpu_cores.min(limits.parallel_encodes).max(1),
        ResourceMode::Performance => limits
            .cpu_cores
            .div_ceil(2)
            .max(2)
            .min(limits.cpu_cores)
            .max(1),
        ResourceMode::Yolo => limits.cpu_cores.max(1),
    }
}

pub(super) fn civil_utc_components(unix_secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = unix_secs.div_euclid(86_400);
    let sec_of_day = unix_secs.rem_euclid(86_400) as u32;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (
        year,
        m,
        d,
        sec_of_day / 3600,
        (sec_of_day % 3600) / 60,
        sec_of_day % 60,
    )
}

pub(super) fn safe_unique_tag(seed: &str) -> String {
    // 21 lowercase letters without 'a' or digits so filenames never contain sequence numbers or A+digit patterns.
    const ALPHABET: &[u8] = b"bcdefghjkmnpqrstvwxyz";
    let digest = Sha256::digest(seed.as_bytes());
    let mut out = String::with_capacity(8);
    for &b in &digest[..8] {
        out.push(ALPHABET[(b as usize) % ALPHABET.len()] as char);
    }
    out
}

pub(super) fn fresh_attempt_token() -> String {
    const ALPHABET: &[u8] = b"bcdefghjkmnpqrstvwxyz";
    let mut rand = [0u8; 16];
    if getrandom::fill(&mut rand).is_err() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
            .to_le_bytes();
        rand.copy_from_slice(&nanos);
    }
    let mut out = String::with_capacity(16);
    for b in rand {
        out.push(ALPHABET[(b as usize) % ALPHABET.len()] as char);
    }
    out
}

pub(super) fn file_sha256_hex(path: &Path) -> R<String> {
    let mut file = File::open(path).map_err(err)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 32768];
    loop {
        let n = file.read(&mut buf).map_err(err)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    Ok(hex)
}

pub(super) fn next_catalog_id(data: &mut RadioStationCatalog) -> R<u64> {
    data.last_id = data
        .last_id
        .checked_add(1)
        .ok_or("Catalog identifier overflow")?;
    Ok(data.last_id)
}

pub(super) fn entry_from_catalog(row: &RadioCatalogEntry) -> Entry {
    let tags = if !row.raw_tags.is_empty() {
        row.raw_tags.clone()
    } else {
        let mut parts = Vec::new();
        for s in [&row.genre, &row.country, &row.language] {
            if !s.is_empty() {
                parts.push(s.as_str());
            }
        }
        for t in &row.tags {
            if !t.is_empty() && !parts.iter().any(|p| p.eq_ignore_ascii_case(t)) {
                parts.push(t.as_str());
            }
        }
        parts.join(" ")
    };
    Entry {
        id: row.catalog_id,
        kind: if row.kind.is_empty() {
            "station".into()
        } else {
            row.kind.clone()
        },
        title: row.name.clone(),
        url: row.url.clone(),
        tags,
        codec: row.codec.clone(),
        bitrate_kbps: row.bitrate_kbps as u64,
        feed: row.feed.clone(),
        guid: row.guid.clone(),
        published: row.published.clone(),
        duration: row.duration.clone(),
        favorite: row.favorite,
        subscribed: row.subscribed,
        country: row.country.clone(),
        language: row.language.clone(),
    }
}

fn catalog_entry_from(row: Entry, catalog_id: u64, existing_id: Option<String>) -> RadioCatalogEntry {
    let tag_tokens: Vec<String> = row
        .tags
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 2)
        .map(|t| t.to_lowercase())
        .collect();
    RadioCatalogEntry {
        id: existing_id.unwrap_or_else(|| format!("{}-{catalog_id}", row.kind)),
        name: row.title,
        url: row.url,
        genre: row.tags.clone(),
        country: row.country,
        language: row.language,
        codec: row.codec,
        bitrate_kbps: row.bitrate_kbps.min(u32::MAX as u64) as u32,
        tags: tag_tokens,
        favorite: row.favorite,
        homepage: None,
        catalog_id,
        kind: if row.kind.is_empty() {
            "station".into()
        } else {
            row.kind
        },
        feed: row.feed,
        guid: row.guid,
        published: row.published,
        duration: row.duration,
        subscribed: row.subscribed,
        raw_tags: row.tags,
    }
}

pub(super) fn merge_catalog_entries(
    data: &mut RadioStationCatalog,
    rows: Vec<Entry>,
    subscribe: bool,
) -> R<Vec<u64>> {
    data.ensure_catalog_ids()?;
    let mut guids = HashMap::new();
    let mut urls = HashMap::new();
    let index = |kind: &str, feed: &str, url: &str| {
        (
            if kind.is_empty() {
                "station".to_owned()
            } else {
                kind.to_owned()
            },
            feed.to_owned(),
            url.to_owned(),
        )
    };
    for (i, e) in data.entries.iter().enumerate() {
        urls.insert(index(&e.kind, &e.feed, &e.url), i);
        if !e.guid.is_empty() {
            guids.insert((e.feed.clone(), e.guid.clone()), i);
        }
    }
    let mut ids = Vec::new();
    for mut row in rows {
        if row.kind.is_empty() {
            row.kind = "station".into();
        }
        let guid = (row.feed.clone(), row.guid.clone());
        let url_key = index(&row.kind, &row.feed, &row.url);
        let found = if !guid.1.is_empty() {
            guids.get(&guid).or_else(|| urls.get(&url_key)).copied()
        } else {
            urls.get(&url_key).copied()
        };
        row.subscribed = subscribe && row.kind == "feed";
        let i = if let Some(i) = found {
            let old = &data.entries[i];
            let old_entry = entry_from_catalog(old);
            row.favorite = old.favorite;
            row.subscribed |= old.subscribed;
            let cid = old.catalog_id;
            let existing_str_id = old.id.clone();
            if row.guid.is_empty() {
                row.guid = old.guid.clone();
            }
            if row.title == row.url {
                row.title = old_entry.title;
            }
            if row.tags.is_empty() {
                row.tags = old_entry.tags;
            }
            if row.country.is_empty() {
                row.country = old.country.clone();
            }
            if row.language.is_empty() {
                row.language = old.language.clone();
            }
            urls.remove(&index(&old.kind, &old.feed, &old.url));
            data.entries[i] = catalog_entry_from(row, cid, Some(existing_str_id));
            i
        } else {
            let cid = next_catalog_id(data)?;
            data.entries.push(catalog_entry_from(row, cid, None));
            data.entries.len() - 1
        };
        urls.insert(url_key, i);
        if !guid.1.is_empty() {
            guids.insert(guid, i);
        }
        ids.push(data.entries[i].catalog_id);
    }
    ids.sort_unstable();
    ids.dedup();
    data.rebuild_index();
    Ok(ids)
}

pub(crate) fn import_text_with_base(
    data: &mut RadioStationCatalog,
    text: &str,
    base_url: Option<&str>,
) -> R<usize> {
    if text.trim().is_empty() {
        return Ok(0);
    }
    let base = match base_url.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => location(raw)?,
        None => directory::inline_base_url(),
    };
    let listing = directory::parse(text, &base, &base)?;
    let subscribe = listing.format == "opml";
    let before = data.entries.len();
    let ids = merge_catalog_entries(data, listing.rows, subscribe)?;
    data.recent = ids;
    Ok(data.entries.len().saturating_sub(before))
}

#[derive(Clone)]
pub(super) struct Store {
    path: PathBuf,
    data_dir: PathBuf,
}

impl Store {
    pub fn from_request(catalog_path: Option<&Path>) -> Self {
        let data_dir = crate::stream_ingest::default_radio_data_dir_pub();
        let path = match catalog_path {
            Some(p) => p.to_path_buf(),
            None => default_station_catalog_path(&data_dir),
        };
        Self { path, data_dir }
    }

    pub fn for_data_dir(data_dir: &Path) -> Self {
        let path = default_station_catalog_path(data_dir);
        Self {
            path,
            data_dir: data_dir.to_path_buf(),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn lock_dir(&self) -> PathBuf {
        self.path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.data_dir.clone())
    }

    pub fn default_recordings_dir(&self) -> PathBuf {
        self.data_dir.join("radio").join("Recordings")
    }

    pub fn read(&self) -> R<RadioStationCatalog> {
        RadioStationCatalog::load_from_path(&self.path)
    }

    pub fn update<T>(&self, edit: impl FnOnce(&mut RadioStationCatalog) -> R<T>) -> R<T> {
        let lock_dir = self.lock_dir();
        fs::create_dir_all(&lock_dir).map_err(err)?;
        let lock_path = self.path.with_extension("lock");
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(err)?;
        let start = Instant::now();
        loop {
            match lock.try_lock() {
                Ok(()) => break,
                Err(std::fs::TryLockError::WouldBlock)
                    if start.elapsed() < Duration::from_secs(10) =>
                {
                    thread::sleep(Duration::from_millis(20));
                }
                Err(e) => return Err(format!("Radio catalog lock: {e}")),
            }
        }
        let mut data = self.read()?;
        let result = edit(&mut data)?;
        data.save_to_path(&self.path)?;
        Ok(result)
    }
}

#[derive(Default)]
pub(super) struct Request {
    pub action: String,
    pub source: String,
    pub title: String,
    pub query: String,
    pub kind: String,
    pub id_num: Option<u64>,
    pub id_str: Option<String>,
    pub enabled: Option<bool>,
    pub start: Option<u64>,
    pub duration: Option<u64>,
    pub repeat_seconds: Option<u64>,
    pub completion: Option<Value>,
    pub workers: Option<usize>,
    pub timeout_ms: Option<u64>,
    pub folder: Option<PathBuf>,
    pub offset: usize,
    pub limit: Option<usize>,
    pub online: Option<bool>,
    pub catalog_path: Option<PathBuf>,
    // Master station catalog fields
    pub genre: Option<String>,
    pub country: Option<String>,
    pub language: Option<String>,
    pub codec: Option<String>,
    pub min_bitrate_kbps: Option<u32>,
    pub favorites_only: bool,
    pub text: Option<String>,
    pub file: Option<String>,
    pub url: Option<String>,
    pub name: Option<String>,
    pub bitrate_kbps: Option<u32>,
    pub homepage: Option<String>,
}

const KNOWN_FIELDS: &[&str] = &[
    "action",
    "source",
    "title",
    "query",
    "kind",
    "id",
    "enabled",
    "favorite",
    "start",
    "duration",
    "repeat_seconds",
    "completion",
    "workers",
    "timeout_ms",
    "folder",
    "offset",
    "limit",
    "online",
    "catalog_path",
    "genre",
    "country",
    "language",
    "codec",
    "min_bitrate_kbps",
    "favorites_only",
    "text",
    "file",
    "url",
    "name",
    "bitrate_kbps",
    "homepage",
];

impl Request {
    fn from_value(input: &Value) -> R<Self> {
        let obj = input
            .as_object()
            .ok_or("Radio catalog request must be a JSON object")?;
        for key in obj.keys() {
            if !KNOWN_FIELDS.contains(&key.as_str()) {
                return Err(format!("Unknown radio_catalog field `{key}`"));
            }
        }
        let opt_str = |k: &str| -> R<Option<String>> {
            match obj.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::String(s)) => Ok(Some(s.clone())),
                Some(_) => Err(format!("Field `{k}` must be a string")),
            }
        };
        let opt_u64 = |k: &str| -> R<Option<u64>> {
            match obj.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v
                    .as_u64()
                    .map(Some)
                    .ok_or_else(|| format!("Field `{k}` must be a non-negative integer")),
            }
        };
        let opt_bool = |k: &str| -> R<Option<bool>> {
            match obj.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v
                    .as_bool()
                    .map(Some)
                    .ok_or_else(|| format!("Field `{k}` must be a boolean")),
            }
        };
        let (id_num, id_str) = match obj.get("id") {
            None | Some(Value::Null) => (None, None),
            Some(Value::Number(n)) => (
                Some(n.as_u64().ok_or("Field `id` must be a non-negative integer")?),
                None,
            ),
            Some(Value::String(s)) => {
                let parsed = s.trim().parse::<u64>().ok();
                (parsed, Some(s.clone()))
            }
            Some(_) => return Err("Field `id` must be an integer or string".into()),
        };
        let action = opt_str("action")?.unwrap_or_else(|| "search".into());
        let completion = if let Some(plan) = obj.get("completion") {
            if action != "schedule" || obj.contains_key("catalog_path") {
                return Err("Completion actions require a schedule in the app catalog".into());
            }
            let actions = crate::stream_ingest::RECORDING_ACTIONS.get()
                .ok_or("Recording actions are unavailable in this host")?;
            Some((actions.prepare)(plan)?)
        } else {
            None
        };
        if obj.contains_key("workers") && action != "run_due" {
            return Err("Recording workers apply to run_due".into());
        }
        let enabled = match (opt_bool("enabled")?, opt_bool("favorite")?) {
            (Some(v), _) => Some(v),
            (None, Some(v)) => Some(v),
            (None, None) => None,
        };
        let timeout_ms = opt_u64("timeout_ms")?;
        if timeout_ms == Some(0) {
            return Err("Field `timeout_ms` must be greater than zero".into());
        }
        Ok(Self {
            action,
            source: opt_str("source")?.unwrap_or_default(),
            title: opt_str("title")?.unwrap_or_default(),
            query: opt_str("query")?.unwrap_or_default(),
            kind: opt_str("kind")?.unwrap_or_default(),
            id_num,
            id_str,
            enabled,
            start: opt_u64("start")?,
            duration: opt_u64("duration")?,
            repeat_seconds: opt_u64("repeat_seconds")?,
            completion,
            workers: opt_u64("workers")?.map(usize::try_from).transpose().map_err(err)?,
            timeout_ms,
            folder: opt_str("folder")?
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
            offset: opt_u64("offset")?.unwrap_or(0) as usize,
            limit: opt_u64("limit")?.map(|n| n as usize),
            online: opt_bool("online")?,
            catalog_path: opt_str("catalog_path")?
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from),
            genre: opt_str("genre")?,
            country: opt_str("country")?,
            language: opt_str("language")?,
            codec: opt_str("codec")?,
            min_bitrate_kbps: opt_u64("min_bitrate_kbps")?.map(|n| n as u32),
            favorites_only: opt_bool("favorites_only")?.unwrap_or(false),
            text: opt_str("text")?,
            file: opt_str("file")?,
            url: opt_str("url")?,
            name: opt_str("name")?,
            bitrate_kbps: opt_u64("bitrate_kbps")?.map(|n| n as u32),
            homepage: opt_str("homepage")?,
        })
    }

    pub fn numeric_id(&self) -> Option<u64> {
        self.id_num
    }

    pub fn require_numeric_id(&self) -> R<u64> {
        self.id_num
            .ok_or_else(|| "Select an entry or recording by id".into())
    }

    fn find_entry<'a>(&self, data: &'a RadioStationCatalog) -> R<Option<&'a RadioCatalogEntry>> {
        if let Some(id) = self.id_num {
            if let Some(found) = data.entries.iter().find(|v| v.catalog_id == id) {
                return Ok(Some(found));
            }
            if let Some(ref s) = self.id_str {
                if let Some(found) = data.entries.iter().find(|v| v.id == *s || v.url == *s) {
                    return Ok(Some(found));
                }
            }
            return Err(format!("No catalog entry {id}"));
        }
        if let Some(ref s) = self.id_str {
            if let Some(found) = data.entries.iter().find(|v| v.id == *s || v.url == *s) {
                return Ok(Some(found));
            }
            return Err(format!("No catalog entry {s}"));
        }
        Ok(None)
    }

    pub fn target(&self, store: &Store) -> R<Entry> {
        let src = if !self.source.is_empty() {
            self.source.as_str()
        } else {
            self.url.as_deref().unwrap_or("")
        };
        if self.id_num.is_some() || self.id_str.is_some() {
            if !src.is_empty() {
                return Err("Specify id or source, not both".into());
            }
            let data = store.read()?;
            let found = self
                .find_entry(&data)?
                .ok_or("Select an entry or recording by id")?;
            return Ok(entry_from_catalog(found));
        }
        Ok(Entry::new(
            if self.action == "subscribe" {
                "feed"
            } else {
                "station"
            },
            if !self.title.is_empty() {
                &self.title
            } else {
                self.name.as_deref().unwrap_or("")
            },
            &location(src)?,
        ))
    }

    fn browse(&self, data: &RadioStationCatalog, ids: Option<&[u64]>) -> R<Value> {
        let mut rows = Vec::new();
        let mut count = 0usize;
        if !matches!(
            self.kind.as_str(),
            "" | "station" | "feed" | "episode" | "favorite" | "subscription" | "recent"
        ) {
            return Err("Unknown directory filter".into());
        }
        let feed = self.find_entry(data)?;
        for raw in &data.entries {
            let row = entry_from_catalog(raw);
            if ids.is_some_and(|v| v.binary_search(&row.id).is_err()) {
                continue;
            }
            if !match self.kind.as_str() {
                "" => true,
                "favorite" => row.favorite,
                "recent" => data.recent.binary_search(&row.id).is_ok(),
                "subscription" => row.subscribed,
                kind => row.kind == kind,
            } {
                continue;
            }
            if feed.is_some_and(|f| row.feed != f.url) {
                continue;
            }
            if !self.query.is_empty() && !row.matches(&self.query) {
                continue;
            }
            if count >= self.offset && rows.len() < self.limit.unwrap_or(100) {
                rows.push(row);
            }
            count += 1;
        }
        Ok(json!({"total": count, "entries": rows, "offset": self.offset}))
    }
}

pub(super) fn resolve_timeout(
    request_timeout_ms: Option<u64>,
    reg: &SettingsRegistry,
) -> R<Duration> {
    if let Some(ms) = request_timeout_ms {
        if ms == 0 {
            return Err("Field `timeout_ms` must be greater than zero".into());
        }
        return Ok(Duration::from_millis(ms));
    }
    let ms = reg
        .get_int("radio.transport_timeout_ms")
        .ok()
        .and_then(|v| u64::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(transport::DEFAULT_TIMEOUT_MS);
    Ok(Duration::from_millis(ms))
}

pub(super) fn feed_rows(entry: &Entry, timeout: Duration) -> R<Vec<Entry>> {
    let doc = recording::listing(&location(&entry.url)?, timeout)?;
    if !matches!(doc.format, "atom" | "rss") {
        return Err("Expected a podcast feed".into());
    }
    Ok(doc.rows)
}

fn refresh(store: &Store, request: &Request, timeout: Duration) -> R<Value> {
    let data = store.read()?;
    let target_feed_id = request.find_entry(&data)?.map(|e| e.catalog_id);
    let feeds = data
        .entries
        .iter()
        .map(entry_from_catalog)
        .filter(|e| e.kind == "feed" && target_feed_id.map_or(e.subscribed, |id| e.id == id))
        .collect::<Vec<_>>();
    if feeds.is_empty() {
        return Err("Select a feed or subscribe first".into());
    }
    let mut results = Vec::new();
    // Parallel acquisition across bounded multicore workers, deterministic merge in subscription order.
    for batch in feeds.chunks(workers()) {
        let fetched = thread::scope(|scope| {
            let handles = batch
                .iter()
                .map(|entry| scope.spawn(move || feed_rows(entry, timeout)))
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| Err("Feed worker stopped".into()))
                })
                .collect::<Vec<_>>()
        });
        let mut updates = Vec::new();
        for (feed, result) in batch.iter().zip(fetched) {
            match result {
                Ok(rows) => {
                    results.push(json!({"id": feed.id, "parsed": rows.len()}));
                    updates.extend(rows);
                }
                Err(e) if feeds.len() == 1 => return Err(e),
                Err(e) => results.push(json!({"id": feed.id, "error": e})),
            }
        }
        if !updates.is_empty() {
            store.update(|data| merge_catalog_entries(data, updates, false))?;
        }
    }
    Ok(json!({"feeds": results}))
}

fn resolve_directory_source(raw: &str, reg: &SettingsRegistry) -> R<String> {
    match raw.trim() {
        "stations" => {
            let configured = reg
                .get_text("radio.station_directory_url")
                .unwrap_or_default();
            let trimmed = configured.trim();
            if trimmed.is_empty() {
                return Err(
                    "Configure radio.station_directory_url in Settings or provide a station directory file or URL"
                        .into(),
                );
            }
            Ok(trimmed.to_owned())
        }
        "podcasts" => {
            let configured = reg
                .get_text("radio.podcast_directory_url")
                .unwrap_or_default();
            let trimmed = configured.trim();
            if trimmed.is_empty() {
                return Err(
                    "Configure radio.podcast_directory_url in Settings or provide a podcast directory file or URL"
                        .into(),
                );
            }
            Ok(trimmed.to_owned())
        }
        other => Ok(other.to_owned()),
    }
}

pub(crate) fn operation_with_settings(input: &Value, reg: &SettingsRegistry) -> R<Value> {
    operation_with_cancel(input, reg, &std::sync::atomic::AtomicBool::new(false))
}

pub(crate) fn operation_with_cancel(
    input: &Value,
    reg: &SettingsRegistry,
    cancel: &std::sync::atomic::AtomicBool,
) -> R<Value> {
    let request = Request::from_value(input)?;
    let timeout = resolve_timeout(request.timeout_ms, reg)?;
    let store = Store::from_request(request.catalog_path.as_deref());
    let req = &request;
    match req.action.as_str() {
        "list" => {
            let data = store.read()?;
            let mut report = req.browse(&data, None)?;
            report["catalog_total"] = data.entries.len().into();
            report["catalog_path"] = store.path().display().to_string().into();
            report["catalog_loaded"] = store.path().is_file().into();
            Ok(report)
        }
        "search" => {
            if !matches!(
                req.kind.as_str(),
                "" | "station" | "feed" | "episode" | "favorite" | "subscription" | "recent"
            ) {
                return Err("Unknown directory filter".into());
            }
            let mut data = store.read()?;
            let feed_url = req.find_entry(&data)?.map(|f| f.url.clone());
            let query = RadioCatalogQuery {
                query: (!req.query.is_empty()).then(|| req.query.clone()),
                kind: (!req.kind.is_empty()).then(|| req.kind.clone()),
                feed: feed_url,
                genre: req.genre.clone(),
                country: req.country.clone(),
                language: req.language.clone(),
                codec: req.codec.clone(),
                min_bitrate_kbps: req.min_bitrate_kbps,
                favorites_only: req.favorites_only || req.kind == "favorite",
                limit: req.limit,
                offset: Some(req.offset),
            };
            let (total_matches, results) = data.search(&query);
            let entries: Vec<Entry> = results.iter().map(entry_from_catalog).collect();
            Ok(json!({
                "total": total_matches,
                "total_matches": total_matches,
                "offset": req.offset,
                "entries": entries,
                "results": results,
                "catalog_total": data.entries.len(),
                "catalog_path": store.path().display().to_string(),
                "catalog_loaded": store.path().is_file(),
            }))
        }
        "add" => {
            let url = req
                .url
                .as_deref()
                .or_else(|| (!req.source.is_empty()).then_some(req.source.as_str()))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("radio_catalog add requires `url`")?;
            if !is_capturable_radio_url(url) {
                return Err(format!(
                    "radio_catalog add requires a capturable http:// or https:// stream URL, got '{url}'"
                ));
            }
            let name = req
                .name
                .as_deref()
                .or_else(|| (!req.title.is_empty()).then_some(req.title.as_str()))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Radio Station")
                .to_owned();
            let genre = req.genre.as_deref().unwrap_or("").trim().to_owned();
            let country = req.country.as_deref().unwrap_or("").trim().to_owned();
            let language = req.language.as_deref().unwrap_or("").trim().to_owned();
            let codec = req
                .codec
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_else(|| crate::stream_ingest::radio_extension_for_url_pub(url));
            let bitrate_kbps = req.bitrate_kbps.unwrap_or(128);
            let id = req.id_str.as_deref().unwrap_or("").trim().to_owned();
            let tags: Vec<String> = genre
                .split(|c: char| !c.is_alphanumeric())
                .filter(|t| t.len() >= 2)
                .map(|t| t.to_ascii_lowercase())
                .collect();
            store.update(|data| {
                let cid = next_catalog_id(data)?;
                let idx = data.add_or_update(RadioCatalogEntry {
                    id,
                    name,
                    url: url.to_owned(),
                    genre: genre.clone(),
                    country,
                    language,
                    codec,
                    bitrate_kbps,
                    tags,
                    favorite: req.enabled.unwrap_or(false),
                    homepage: req.homepage.clone(),
                    catalog_id: cid,
                    kind: "station".into(),
                    feed: String::new(),
                    guid: String::new(),
                    published: String::new(),
                    duration: String::new(),
                    subscribed: false,
                    raw_tags: genre,
                });
                Ok(json!({
                    "entry": data.entries[idx],
                    "catalog_total": data.entries.len(),
                    "catalog_path": store.path().display().to_string(),
                }))
            })
        }
        "discover" | "import" => {
            let listing = if let Some(ref text) = req.text {
                let raw_base = if !req.source.is_empty() {
                    Some(req.source.as_str())
                } else if let Some(ref u) = req.url {
                    Some(u.as_str())
                } else {
                    req.file.as_deref()
                };
                let base = match raw_base.map(str::trim).filter(|s| !s.is_empty()) {
                    Some(raw) => location(&resolve_directory_source(raw, reg)?)?,
                    None => directory::inline_base_url(),
                };
                directory::parse(text, &base, &base)?
            } else {
                let raw_source = if !req.source.is_empty() {
                    req.source.as_str()
                } else if let Some(ref f) = req.file {
                    f.as_str()
                } else if let Some(ref u) = req.url {
                    u.as_str()
                } else if req.action == "import" {
                    return Err("radio_catalog import requires `source`, `text`, `file`, or `url`".into());
                } else {
                    ""
                };
                let resolved_source = resolve_directory_source(raw_source, reg)?;
                let url = location(&resolved_source)?;
                recording::listing(&url, timeout)?
            };
            let subscribe = req.action == "import" && listing.format == "opml";
            store.update(|data| {
                let before = data.entries.len();
                let ids = merge_catalog_entries(data, listing.rows, subscribe)?;
                let added = data.entries.len().saturating_sub(before);
                data.recent = ids;
                let mut report = req.browse(data, Some(&data.recent))?;
                report["format"] = listing.format.into();
                report["imported"] = data.recent.len().into();
                report["added"] = added.into();
                report["catalog_total"] = data.entries.len().into();
                report["catalog_path"] = store.path().display().to_string().into();
                Ok(report)
            })
        }
        "resolve" => {
            let entry = req.target(&store)?;
            let offline = !req.online.unwrap_or(!entry.url.starts_with("file:"));
            recording::resolve(entry, offline, timeout)
        }
        "favorite" => {
            let value = req.enabled.unwrap_or(true);
            // Support master's string id/url favorite toggle (returning updated=false when absent)
            // alongside catalog numeric id / source upsert favorite toggle.
            if req.id_num.is_none() && req.source.is_empty() {
                if let Some(target) = req.id_str.as_deref().or(req.url.as_deref()) {
                    return store.update(|data| {
                        let updated = data.set_favorite(target, value);
                        let entry = data
                            .entries
                            .iter()
                            .find(|e| e.id == target || e.url == target)
                            .map(entry_from_catalog);
                        Ok(json!({
                            "updated": updated,
                            "favorite": value,
                            "entry": entry,
                        }))
                    });
                }
            }
            let target = req.target(&store)?;
            store.update(|data| {
                let id = if target.id == 0 {
                    merge_catalog_entries(data, vec![target], false)?[0]
                } else {
                    target.id
                };
                let row = data
                    .entries
                    .iter_mut()
                    .find(|e| e.catalog_id == id)
                    .ok_or("Missing entry")?;
                row.favorite = value;
                let view = entry_from_catalog(row);
                Ok(json!({
                    "updated": true,
                    "favorite": value,
                    "entry": view,
                }))
            })
        }
        "subscribe" => {
            let target = req.target(&store)?;
            if target.kind != "feed" {
                return Err("Only feeds can be subscribed".into());
            }
            let value = req.enabled.unwrap_or(true);
            store.update(|data| {
                let id = if target.id == 0 {
                    merge_catalog_entries(data, vec![target], false)?[0]
                } else {
                    target.id
                };
                let row = data
                    .entries
                    .iter_mut()
                    .find(|e| e.catalog_id == id)
                    .ok_or("Missing entry")?;
                row.subscribed = value;
                let view = entry_from_catalog(row);
                Ok(json!({"entry": view}))
            })
        }
        "refresh" => refresh(&store, req, timeout),
        "schedule" | "record" | "jobs" | "run_due" | "cancel" | "retry" => {
            scheduler::operation(&store, req, reg, cancel)
        }
        other => Err(format!(
            "Unsupported radio_catalog action '{other}'. See --help for available actions"
        )),
    }
}

pub(crate) fn cli_dispatch(args: &[String], reg: &SettingsRegistry) -> R<String> {
    let tail = if args.len() >= 2 { &args[2..] } else { &[] };
    let input = match tail {
        [] => json!({"action": "search"}),
        [body] if body.trim_start().starts_with('{') => serde_json::from_str(body).map_err(err)?,
        [action] => json!({"action": action}),
        [action, body] if body.trim_start().starts_with('{') => {
            let mut input: Value = serde_json::from_str(body).map_err(err)?;
            let object = input.as_object_mut().ok_or("Expected a JSON object")?;
            if object.contains_key("action") {
                return Err("Specify action once".into());
            }
            object.insert("action".into(), json!(action));
            input
        }
        [action, rest @ ..] => {
            let mut obj = serde_json::Map::new();
            obj.insert("action".into(), json!(action));
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--query" if i + 1 < rest.len() => {
                        obj.insert("query".into(), json!(rest[i + 1]));
                        i += 2;
                    }
                    "--genre" if i + 1 < rest.len() => {
                        obj.insert("genre".into(), json!(rest[i + 1]));
                        i += 2;
                    }
                    "--country" if i + 1 < rest.len() => {
                        obj.insert("country".into(), json!(rest[i + 1]));
                        i += 2;
                    }
                    "--file" if i + 1 < rest.len() => {
                        obj.insert("file".into(), json!(rest[i + 1]));
                        i += 2;
                    }
                    "--url" if i + 1 < rest.len() => {
                        obj.insert("url".into(), json!(rest[i + 1]));
                        i += 2;
                    }
                    "--source" if i + 1 < rest.len() => {
                        obj.insert("source".into(), json!(rest[i + 1]));
                        i += 2;
                    }
                    "--kind" if i + 1 < rest.len() => {
                        obj.insert("kind".into(), json!(rest[i + 1]));
                        i += 2;
                    }
                    "--catalog" if i + 1 < rest.len() => {
                        obj.insert("catalog_path".into(), json!(rest[i + 1]));
                        i += 2;
                    }
                    "--folder" if i + 1 < rest.len() => {
                        obj.insert("folder".into(), json!(rest[i + 1]));
                        i += 2;
                    }
                    "--id" if i + 1 < rest.len() => {
                        if let Ok(n) = rest[i + 1].parse::<u64>() {
                            obj.insert("id".into(), json!(n));
                        } else {
                            obj.insert("id".into(), json!(rest[i + 1]));
                        }
                        i += 2;
                    }
                    "--duration" if i + 1 < rest.len() => {
                        let n = rest[i + 1]
                            .parse::<u64>()
                            .map_err(|_| "Invalid --duration")?;
                        obj.insert("duration".into(), json!(n));
                        i += 2;
                    }
                    "--start" if i + 1 < rest.len() => {
                        let n = rest[i + 1].parse::<u64>().map_err(|_| "Invalid --start")?;
                        obj.insert("start".into(), json!(n));
                        i += 2;
                    }
                    "--repeat-seconds" if i + 1 < rest.len() => {
                        let n = rest[i + 1]
                            .parse::<u64>()
                            .map_err(|_| "Invalid --repeat-seconds")?;
                        obj.insert("repeat_seconds".into(), json!(n));
                        i += 2;
                    }
                    "--timeout-ms" if i + 1 < rest.len() => {
                        let n = rest[i + 1]
                            .parse::<u64>()
                            .map_err(|_| "Invalid --timeout-ms")?;
                        obj.insert("timeout_ms".into(), json!(n));
                        i += 2;
                    }
                    other => {
                        return Err(format!("Unknown --radio-catalog flag `{other}`"));
                    }
                }
            }
            Value::Object(obj)
        }
    };
    let resp = operation_with_settings(&input, reg)?;
    serde_json::to_string_pretty(&resp).map_err(err)
}
