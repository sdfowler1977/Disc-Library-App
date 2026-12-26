//! One local directory, subscription and recording catalog shared by the desktop and server.
mod directory;
mod recording;
mod scheduler;
mod transport;

use crate::disc::R;
use directory::Entry;
use scheduler::Job;
pub(crate) use scheduler::Worker;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use transport::location;
use url::Url;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
fn extension(url: &Url) -> String {
    Path::new(url.path())
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}
fn workers() -> usize {
    use crate::memory_budget::{shared_policy, ResourceMode};
    let limits = shared_policy().runtime_limits();
    match limits.mode {
        ResourceMode::Standard => limits.cpu_cores.min(limits.parallel_encodes),
        ResourceMode::Performance => limits.cpu_cores.div_ceil(2).max(2).min(limits.cpu_cores),
        ResourceMode::Yolo => limits.cpu_cores,
    }
}

#[derive(Serialize, Deserialize)]
struct Catalog {
    schema: u32,
    last_id: u64,
    entries: Vec<Entry>,
    #[serde(default)]
    recent: Vec<u64>,
    jobs: Vec<Job>,
}
impl Catalog {
    fn id(&mut self) -> R<u64> {
        self.last_id = self
            .last_id
            .checked_add(1)
            .ok_or("Catalog identifier overflow")?;
        Ok(self.last_id)
    }
    fn entry(&self, id: u64) -> R<&Entry> {
        self.entries
            .iter()
            .find(|v| v.id == id)
            .ok_or_else(|| format!("No catalog entry {id}"))
    }
    fn merge(&mut self, rows: Vec<Entry>, subscribe: bool) -> R<Vec<u64>> {
        // GUIDs are scoped to one feed. A refreshed enclosure may have a new signed URL.
        let mut guids = HashMap::new();
        let mut urls = HashMap::new();
        let index = |e: &Entry| (e.kind.clone(), e.feed.clone(), e.url.clone());
        for (i, e) in self.entries.iter().enumerate() {
            urls.insert(index(e), i);
            if !e.guid.is_empty() {
                guids.insert((e.feed.clone(), e.guid.clone()), i);
            }
        }
        let mut ids = Vec::new();
        for mut row in rows {
            let guid = (row.feed.clone(), row.guid.clone());
            let url = index(&row);
            let found = guids.get(&guid).or_else(|| urls.get(&url)).copied();
            row.subscribed = subscribe && row.kind == "feed";
            let i = if let Some(i) = found {
                let old = &self.entries[i];
                row.favorite = old.favorite;
                row.subscribed |= old.subscribed;
                row.id = old.id;
                if row.guid.is_empty() {
                    row.guid = old.guid.clone();
                }
                if row.title == row.url {
                    row.title = old.title.clone();
                }
                if row.tags.is_empty() {
                    row.tags = old.tags.clone();
                }
                urls.remove(&index(old));
                self.entries[i] = row;
                i
            } else {
                row.id = self.id()?;
                self.entries.push(row);
                self.entries.len() - 1
            };
            urls.insert(url, i);
            if !guid.1.is_empty() {
                guids.insert(guid, i);
            }
            ids.push(self.entries[i].id);
        }
        ids.sort_unstable();
        ids.dedup();
        Ok(ids)
    }
}

#[derive(Clone)]
struct Store(PathBuf);
impl Store {
    fn current() -> Self {
        Self(crate::queue::home().join("radio"))
    }
    fn path(&self) -> PathBuf {
        self.0.join("catalog.json")
    }
    fn read(&self) -> R<Catalog> {
        match fs::read(self.path()) {
            Ok(bytes) => {
                let data: Catalog =
                    serde_json::from_slice(&bytes).map_err(|e| format!("Catalog read: {e}"))?;
                if data.schema != 1 {
                    return Err("Unsupported radio catalog schema".into());
                }
                Ok(data)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Catalog {
                schema: 1,
                last_id: 0,
                entries: Vec::new(),
                recent: Vec::new(),
                jobs: Vec::new(),
            }),
            Err(e) => Err(err(e)),
        }
    }
    fn update<T>(&self, edit: impl FnOnce(&mut Catalog) -> R<T>) -> R<T> {
        fs::create_dir_all(&self.0).map_err(err)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.0.join("catalog.lock"))
            .map_err(err)?;
        let start = Instant::now();
        loop {
            match lock.try_lock() {
                Ok(()) => break,
                Err(std::fs::TryLockError::WouldBlock)
                    if start.elapsed() < Duration::from_secs(10) =>
                {
                    thread::sleep(Duration::from_millis(20))
                }
                Err(e) => return Err(format!("Radio catalog lock: {e}")),
            }
        }
        let mut data = self.read()?;
        let result = edit(&mut data)?;
        crate::queue::save(&self.path(), &serde_json::to_string(&data).map_err(err)?)?;
        Ok(result)
    }
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields, default)]
struct Request {
    action: String,
    source: String,
    title: String,
    query: String,
    kind: String,
    id: Option<u64>,
    enabled: Option<bool>,
    start: Option<u64>,
    duration: Option<u64>,
    repeat_seconds: Option<u64>,
    folder: Option<PathBuf>,
    offset: usize,
    limit: Option<usize>,
    online: Option<bool>,
}

impl Request {
    fn id(&self) -> R<u64> {
        self.id
            .ok_or_else(|| "Select an entry or recording by id".into())
    }
    fn target(&self, store: &Store) -> R<Entry> {
        if let Some(id) = self.id {
            if !self.source.is_empty() {
                return Err("Specify id or source, not both".into());
            }
            return Ok(store.read()?.entry(id)?.clone());
        }
        Ok(Entry::new(
            if self.action == "subscribe" {
                "feed"
            } else {
                "station"
            },
            &self.title,
            &location(&self.source)?,
        ))
    }
    fn browse(&self, data: &Catalog, ids: Option<&[u64]>) -> R<Value> {
        let mut rows = Vec::new();
        let mut count = 0;
        if !matches!(
            self.kind.as_str(),
            "" | "station" | "feed" | "episode" | "favorite" | "subscription" | "recent"
        ) {
            return Err("Unknown directory filter".into());
        }
        let feed = self.id.map(|id| data.entry(id)).transpose()?;
        for row in &data.entries {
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
        Ok(json!({"total":count,"entries":rows,"offset":self.offset}))
    }
}

fn feed_rows(entry: &Entry) -> R<Vec<Entry>> {
    let doc = recording::listing(&location(&entry.url)?)?;
    if !matches!(doc.format, "atom" | "rss") {
        return Err("Expected a podcast feed".into());
    }
    Ok(doc.rows)
}

fn refresh(store: &Store, request: &Request) -> R<Value> {
    let feeds = store
        .read()?
        .entries
        .into_iter()
        .filter(|e| e.kind == "feed" && request.id.map_or(e.subscribed, |id| e.id == id))
        .collect::<Vec<_>>();
    if feeds.is_empty() {
        return Err("Select a feed or subscribe first".into());
    }
    let mut results = Vec::new();
    // Parallel acquisition, deterministic merge in subscription order.
    for batch in feeds.chunks(workers()) {
        let fetched = thread::scope(|scope| {
            let handles = batch
                .iter()
                .map(|entry| scope.spawn(move || feed_rows(entry)))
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
                    results.push(json!({"id":feed.id,"parsed":rows.len()}));
                    updates.extend(rows);
                }
                Err(e) if feeds.len() == 1 => return Err(e),
                Err(e) => results.push(json!({"id":feed.id,"error":e})),
            }
        }
        if !updates.is_empty() {
            store.update(|data| data.merge(updates, false))?;
        }
    }
    Ok(json!({"feeds":results}))
}

pub(crate) fn operation(input: &Value) -> R<Value> {
    let request: Request = serde_json::from_value(input.clone()).map_err(err)?;
    crate::engine_cli::sync_memory_budget_settings()?;
    let store = Store::current();
    let req = &request;
    match req.action.as_str() {
        "list" | "search" => req.browse(&store.read()?, None),
        "discover" | "import" => {
            let source = match req.source.as_str() {
                "stations" => directory::STATIONS,
                "podcasts" => directory::PODCASTS,
                other => other,
            };
            let url = location(source)?;
            let listing = recording::listing(&url)?;
            let subscribe = req.action == "import" && listing.format == "opml";
            store.update(|data| {
                let ids = data.merge(listing.rows, subscribe)?;
                data.recent = ids;
                let mut report = req.browse(data, Some(&data.recent))?;
                report["format"] = listing.format.into();
                report["imported"] = data.recent.len().into();
                Ok(report)
            })
        }
        "resolve" => {
            let entry = req.target(&store)?;
            let offline = !req.online.unwrap_or(!entry.url.starts_with("file:"));
            recording::resolve(entry, offline)
        }
        "favorite" | "subscribe" => {
            let target = req.target(&store)?;
            if req.action == "subscribe" && target.kind != "feed" {
                return Err("Only feeds can be subscribed".into());
            }
            store.update(|data| {
                let id = if target.id == 0 {
                    data.merge(vec![target], false)?[0]
                } else {
                    target.id
                };
                let row = data
                    .entries
                    .iter_mut()
                    .find(|e| e.id == id)
                    .ok_or("Missing entry")?;
                let value = req.enabled.unwrap_or(true);
                if req.action == "subscribe" {
                    row.subscribed = value;
                } else {
                    row.favorite = value;
                }
                Ok(json!({"entry":row}))
            })
        }
        "refresh" => refresh(&store, req),
        "schedule" | "record" | "jobs" | "run_due" | "cancel" | "retry" => {
            scheduler::operation(&store, req)
        }
        _ => Err("Unknown radio catalog action. See --help for available actions".into()),
    }
}

pub(crate) fn cli(args: &[String]) -> R<String> {
    let input = match args {
        [body] if body.trim_start().starts_with('{') => serde_json::from_str(body).map_err(err)?,
        [action] => json!({"action":action}),
        [action, body] => {
            let mut input: Value = serde_json::from_str(body).map_err(err)?;
            let object = input.as_object_mut().ok_or("Expected a JSON object")?;
            if object.contains_key("action") {
                return Err("Specify action once".into());
            }
            object.insert("action".into(), json!(action));
            input
        }
        _ => return Err("Use --radio-catalog ACTION [JSON]".into()),
    };
    operation(&input).map(|v| v.to_string())
}
