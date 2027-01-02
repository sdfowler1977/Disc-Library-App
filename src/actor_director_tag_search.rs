//! Actor and director tag search across the local media catalog with optional,
//! user-triggered online metadata lookup through configurable metadata sources,
//! streaming result emission, and conflict-safe credit application that never
//! overwrites existing user edits silently.

use crate::disc::R;
use crate::library_catalog::{Catalog, Config};
use crate::library_search::{
    field_selection_for, refresh_mode_for, SearchDoc, SearchIndex, INDEX_CACHE_FILE,
};
use disc_library::actor_director_search_core::{
    dedupe_names, encode_sources_json, expand_url_template, fetch_multiple_sources_concurrent,
    load_metadata_credentials, lock_metadata_credentials, metadata_source_secret_ref,
    name_matches, normalize_title_key, plan_apply_credits, read_nfo_credits_sidecar,
    redact_credential_text, save_metadata_credentials, split_credit_names,
    validate_conflict_policy, validate_match_mode, validate_role, validate_source_format,
    validate_source_url, validate_sources_json, write_nfo_credits_sidecar, ConcurrentFetchEvent,
    ConcurrentFetchStats, CreditEditRecord, CreditEntry, CreditsStore, MetadataFetchTask,
    MetadataSource, NfoSidecarError, OnlineTitleRecord, ProtectedCredential,
};
pub use disc_library::actor_director_search_core::{
    SearchStreamEvent, ACTIONS, CONFLICT_POLICIES, CREDITS_STORE_FILE, DEFAULT_TIMEOUT_MS,
    MATCH_MODES, NAME, ROLES, SORT_FIELDS, SOURCE_FORMATS,
};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

/// Allowed JSON fields per action. Shared across CLI, served RPC validation,
/// and the native Operations UI so every surface enforces the exact same contract.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    let allowed: &[&str] = match action {
        "search" => &[
            "action",
            "root",
            "directory",
            "digest",
            "workers",
            "refresh",
            "include_nfo",
            "actor",
            "director",
            "query",
            "text",
            "q",
            "title",
            "role",
            "match_mode",
            "year_min",
            "year_max",
            "sort",
            "limit",
            "offset",
            "online",
            "metadata_source",
            "metadata_sources",
            "source_url",
            "source_format",
            "source_auth_header",
            "source_auth_token",
            "timeout_ms",
            "source_workers",
            "stream",
        ],
        "online_search" => &[
            "action",
            "root",
            "directory",
            "actor",
            "director",
            "query",
            "text",
            "q",
            "title",
            "role",
            "match_mode",
            "year_min",
            "year_max",
            "metadata_source",
            "metadata_sources",
            "source_url",
            "source_format",
            "source_auth_header",
            "source_auth_token",
            "timeout_ms",
            "limit",
            "offset",
            "stream",
            "workers",
            "source_workers",
        ],
        "apply_credits" => &[
            "action",
            "root",
            "directory",
            "item",
            "path",
            "actors",
            "directors",
            "actor_credits",
            "metadata_source",
            "source_name",
            "conflict_policy",
            "confirm_overwrite",
            "write_nfo",
            "include_nfo",
            "workers",
        ],
        "edit_credits" => &[
            "action",
            "root",
            "directory",
            "item",
            "path",
            "actors",
            "directors",
            "actor_credits",
            "write_nfo",
            "include_nfo",
            "workers",
        ],
        "list_edits" => &["action", "root", "directory", "item", "path"],
        "clear_edits" => &["action", "root", "directory", "item", "path", "workers"],
        "sources" => &[
            "action",
            "source_action",
            "source_name",
            "name",
            "source_url",
            "url_template",
            "source_format",
            "format",
            "source_auth_header",
            "auth_header",
            "source_auth_token",
            "auth_token",
            "clear_auth_token",
            "timeout_ms",
            "enabled",
        ],
        "index" | "reindex" => &[
            "action",
            "root",
            "directory",
            "digest",
            "workers",
            "refresh",
            "include_nfo",
        ],
        other => {
            return Err(format!(
                "Unknown {NAME} action {other:?}; use {}",
                ACTIONS.join(", ")
            ))
        }
    };
    Ok(allowed)
}

/// Validate request fields for CLI / RPC / settings boundaries.
pub fn validate_request_fields(fields: &Map<String, Value>) -> R<()> {
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "search".to_owned());
    let allowed = allowed_fields_for_action(&action)?;
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("{NAME}: unknown field {key:?} for action {action}"));
        }
    }
    Ok(())
}

/// Resolve the worker count: explicit positive caller request is honored
/// verbatim (R16), then `library.credits.workers`, then the shared multicore
/// CPU scheduler (`library_search::resolve_workers`).
pub fn resolve_workers(requested: Option<usize>) -> usize {
    if let Some(count) = requested.filter(|c| *c > 0) {
        return count;
    }
    let configured = crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|s| s.get_int("library.credits.workers").ok())
        .and_then(|v| usize::try_from(v).ok())
        .filter(|c| *c > 0);
    if let Some(count) = configured {
        return count;
    }
    crate::library_search::resolve_workers(None)
}

/// Resolve the worker count for concurrent online metadata source fetching:
/// explicit positive `source_workers` is honored verbatim without capping,
/// then explicit positive `workers` on the request, then
/// `library.credits.source_workers`, then `resolve_workers(None)` (multicore
/// CPU default).
pub fn resolve_source_workers(
    requested_source_workers: Option<usize>,
    requested_workers: Option<usize>,
) -> usize {
    if let Some(count) = requested_source_workers.filter(|c| *c > 0) {
        return count;
    }
    if let Some(count) = requested_workers.filter(|c| *c > 0) {
        return count;
    }
    let configured_source = crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|s| s.get_int("library.credits.source_workers").ok())
        .and_then(|v| usize::try_from(v).ok())
        .filter(|c| *c > 0);
    if let Some(count) = configured_source {
        return count;
    }
    resolve_workers(None)
}

/// Load the credit edits store for one catalog directory.
pub fn load_credits_store(catalog_dir: &Path) -> R<CreditsStore> {
    CreditsStore::load(&catalog_dir.join(CREDITS_STORE_FILE))
}

/// Execute one actor/director tag search operation, returning its complete
/// JSON document (every matching result unless `limit` is explicitly set).
pub fn operation(input: &Value, config: &Config) -> R<Value> {
    operation_streaming(input, config, None, &mut |_| Ok(()))
}

/// Execute one actor/director tag search operation with cancellation support.
pub fn operation_cancellable(
    input: &Value,
    config: &Config,
    cancel: &AtomicBool,
) -> R<Value> {
    operation_streaming(input, config, Some(cancel), &mut |_| Ok(()))
}

/// Execute one actor/director tag search operation while streaming each
/// matching local/online result and summary event through `on_event` as soon
/// as it is produced.
pub fn operation_streaming(
    input: &Value,
    config: &Config,
    cancel: Option<&AtomicBool>,
    on_event: &mut dyn FnMut(&SearchStreamEvent) -> R<()>,
) -> R<Value> {
    let map = input
        .as_object()
        .ok_or_else(|| format!("{NAME}: expected a JSON object"))?;
    validate_request_fields(map)?;
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "search".to_owned());
    let request_secret = input
        .get("source_auth_token")
        .or_else(|| input.get("auth_token"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let outcome = match action.as_str() {
        "search" => search_action(input, config, cancel, on_event),
        "online_search" => online_search_action(input, config, cancel, on_event),
        "apply_credits" => apply_credits_action(input, config, false),
        "edit_credits" => apply_credits_action(input, config, true),
        "list_edits" => list_edits_action(input, config),
        "clear_edits" => clear_edits_action(input, config),
        "sources" => sources_action(input),
        "index" | "reindex" => index_action(input, config, action == "reindex", cancel),
        other => Err(format!(
            "Unknown {NAME} action {other:?}; use {}",
            ACTIONS.join(", ")
        )),
    };
    outcome.map_err(|err| match request_secret {
        Some(secret) => redact_credential_text(&err, &[secret]),
        None => err,
    })
}

fn check_cancel(cancel: Option<&AtomicBool>) -> R<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
        || disc_os_ffi::fs::shutdown_requested()
    {
        Err(format!("{NAME}: cancelled"))
    } else {
        Ok(())
    }
}

fn setting_bool(key: &str, fallback: bool) -> bool {
    crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|s| s.get_bool(key).ok())
        .unwrap_or(fallback)
}

fn setting_text(key: &str) -> String {
    crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|s| s.get_text(key).ok())
        .unwrap_or_default()
}

fn setting_u64(key: &str, fallback: u64) -> u64 {
    crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|s| s.get_u64(key).ok())
        .unwrap_or(fallback)
}

fn opt_str<'a>(input: &'a Value, key: &str) -> R<Option<&'a str>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            Ok((!trimmed.is_empty()).then_some(trimmed))
        }
        Some(_) => Err(format!("{NAME}: {key} must be text")),
    }
}

fn opt_bool(input: &Value, key: &str) -> R<Option<bool>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("{NAME}: {key} must be true or false")),
    }
}

fn opt_i64(input: &Value, key: &str) -> R<Option<i64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_i64()
            .map(Some)
            .ok_or_else(|| format!("{NAME}: {key} must be an integer")),
        Some(_) => Err(format!("{NAME}: {key} must be an integer")),
    }
}

fn opt_usize(input: &Value, key: &str) -> R<Option<usize>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            let v = n
                .as_u64()
                .ok_or_else(|| format!("{NAME}: {key} must be a non-negative integer"))?;
            usize::try_from(v)
                .map(Some)
                .map_err(|_| format!("{NAME}: {key} exceeds address space"))
        }
        Some(_) => Err(format!("{NAME}: {key} must be a non-negative integer")),
    }
}

fn opt_u64(input: &Value, key: &str) -> R<Option<u64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("{NAME}: {key} must be a non-negative integer")),
        Some(_) => Err(format!("{NAME}: {key} must be a non-negative integer")),
    }
}

fn catalog_dir_for(input: &Value, config: &Config) -> R<PathBuf> {
    match input.get("directory") {
        None | Some(Value::Null) => Ok(config.catalog_dir.clone()),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Err(format!("{NAME}: directory cannot be empty"))
            } else {
                Ok(PathBuf::from(trimmed))
            }
        }
        Some(_) => Err(format!("{NAME}: directory must be a text path")),
    }
}

fn resolve_root_optional(input: &Value) -> R<Option<PathBuf>> {
    if let Some(root) = input.get("root").filter(|v| !v.is_null()) {
        let root = root
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("{NAME}: root must be a folder path"))?;
        let path = PathBuf::from(root);
        if !path.is_dir() {
            return Err(format!("{NAME}: the root {} is not a folder", path.display()));
        }
        return Ok(Some(path));
    }
    let configured = setting_text("disc.movie_folder");
    let trimmed = configured.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let path = PathBuf::from(trimmed);
    if path.is_dir() {
        Ok(Some(path))
    } else {
        Ok(None)
    }
}

fn resolve_root_required(input: &Value) -> R<PathBuf> {
    if let Some(path) = resolve_root_optional(input)? {
        return Ok(path);
    }
    Err(format!(
        "{NAME}: name a library root folder with root or the movie folder setting"
    ))
}

#[derive(Clone, Debug)]
struct LocalItem {
    path: String,
    title: String,
    format: String,
    year: Option<i64>,
    genre: Option<String>,
    collection: Option<String>,
    actors: Vec<String>,
    directors: Vec<String>,
    actor_roles: BTreeMap<String, String>,
    people: Vec<String>,
    user_edited_actors: bool,
    user_edited_directors: bool,
    actors_source: String,
    directors_source: String,
}

impl LocalItem {
    fn to_json(&self, matched_actors: &[String], matched_directors: &[String], score: u32) -> Value {
        json!({
            "origin": "local",
            "path": self.path,
            "title": self.title,
            "format": self.format,
            "year": self.year,
            "genre": self.genre,
            "collection": self.collection,
            "actors": self.actors,
            "directors": self.directors,
            "actor_roles": self.actor_roles,
            "people": self.people,
            "matched_actors": matched_actors,
            "matched_directors": matched_directors,
            "user_edited_actors": self.user_edited_actors,
            "user_edited_directors": self.user_edited_directors,
            "actors_source": self.actors_source,
            "directors_source": self.directors_source,
            "match_score": score,
        })
    }
}

/// Build an enriched local item combining container tags, optional sibling NFO
/// credits, and persisted credit overrides (user edits take highest precedence).
/// Returns any scoped NFO parse/read error alongside the item without dropping
/// container metadata or user edits.
fn enrich_local_doc(
    doc: &SearchDoc,
    include_nfo: bool,
    allow_folder_movie_nfo: bool,
    override_record: Option<&CreditEditRecord>,
) -> (LocalItem, Option<NfoSidecarError>) {
    let mut actors = doc.actors.clone();
    let mut directors = doc.directors.clone();
    let mut actor_roles: BTreeMap<String, String> = BTreeMap::new();
    let mut actors_source = if !actors.is_empty() {
        "container".to_owned()
    } else {
        "none".to_owned()
    };
    let mut directors_source = if !directors.is_empty() {
        "container".to_owned()
    } else {
        "none".to_owned()
    };
    let mut nfo_error: Option<NfoSidecarError> = None;

    if include_nfo {
        match read_nfo_credits_sidecar(Path::new(&doc.path), allow_folder_movie_nfo) {
            Ok(Some((_nfo_path, nfo))) => {
                for a in nfo.actors {
                    if !actors.iter().any(|existing| existing.eq_ignore_ascii_case(&a)) {
                        actors.push(a);
                        if actors_source == "none" {
                            actors_source = "nfo".to_owned();
                        }
                    }
                }
                for d in nfo.directors {
                    if !directors
                        .iter()
                        .any(|existing| existing.eq_ignore_ascii_case(&d))
                    {
                        directors.push(d);
                        if directors_source == "none" {
                            directors_source = "nfo".to_owned();
                        }
                    }
                }
                for (k, v) in nfo.actor_roles {
                    actor_roles.entry(k).or_insert(v);
                }
            }
            Ok(None) => {}
            Err(err) => {
                nfo_error = Some(err);
            }
        }
    }

    let mut user_edited_actors = false;
    let mut user_edited_directors = false;
    if let Some(rec) = override_record {
        if !rec.actors.is_empty() || rec.user_edited_actors {
            actors = rec.actors.clone();
            user_edited_actors = rec.user_edited_actors;
            actors_source = if rec.actors_source.is_empty() {
                if rec.user_edited_actors {
                    "user".to_owned()
                } else {
                    "override".to_owned()
                }
            } else {
                rec.actors_source.clone()
            };
        }
        if !rec.directors.is_empty() || rec.user_edited_directors {
            directors = rec.directors.clone();
            user_edited_directors = rec.user_edited_directors;
            directors_source = if rec.directors_source.is_empty() {
                if rec.user_edited_directors {
                    "user".to_owned()
                } else {
                    "override".to_owned()
                }
            } else {
                rec.directors_source.clone()
            };
        }
        for (k, v) in &rec.actor_roles {
            actor_roles.insert(k.clone(), v.clone());
        }
    }

    let mut people = doc.people.clone();
    for person in actors.iter().chain(directors.iter()) {
        if !people.iter().any(|p| p.eq_ignore_ascii_case(person)) {
            people.push(person.clone());
        }
    }

    (
        LocalItem {
            path: doc.path.clone(),
            title: doc.title.clone(),
            format: doc.format.clone(),
            year: doc.year,
            genre: doc.genre.clone(),
            collection: doc.collection.clone(),
            actors: dedupe_names(&actors),
            directors: dedupe_names(&directors),
            actor_roles,
            people: dedupe_names(&people),
            user_edited_actors,
            user_edited_directors,
            actors_source,
            directors_source,
        },
        nfo_error,
    )
}

/// Synchronize the catalog and search index, then enrich all documents in
/// parallel across `effective_workers` (preserving deterministic order).
fn load_local_items(
    input: &Value,
    config: &Config,
    force_rebuild: bool,
    include_nfo: bool,
    workers: usize,
    cancel: Option<&AtomicBool>,
) -> R<(
    PathBuf,
    PathBuf,
    Vec<LocalItem>,
    usize,
    crate::library_search::SyncStats,
    Vec<NfoSidecarError>,
)> {
    check_cancel(cancel)?;
    let root = resolve_root_required(input)?;
    let catalog_dir = catalog_dir_for(input, config)?;
    let digest = opt_bool(input, "digest")?.unwrap_or(config.digest_content);
    let refresh = refresh_mode_for(input)?;
    let selection = field_selection_for(input)?;

    let mut catalog = Catalog::open(&catalog_dir)?;
    catalog
        .scan(&root, &config.scan)
        .map_err(|e| format!("{NAME}: scanning {}: {e}", root.display()))?;
    if digest {
        catalog
            .digest_missing()
            .map_err(|e| format!("{NAME}: digesting {}: {e}", root.display()))?;
    }
    catalog
        .persist()
        .map_err(|e| format!("{NAME}: persisting catalog: {e}"))?;

    let cache_path = catalog_dir.join(INDEX_CACHE_FILE);
    let mut index = SearchIndex::load_cache(&cache_path)
        .or_else(|err| if force_rebuild { Ok(None) } else { Err(err) })?
        .unwrap_or_default();
    if force_rebuild {
        index = SearchIndex::new();
    }
    let stats = index
        .sync_with_options(&catalog, Some(workers), refresh, &selection)
        .map_err(|e| format!("{NAME}: indexing {}: {e}", root.display()))?;

    // Persist container-probed documents without baking dynamic NFO sidecars
    // or ephemeral overrides into the cache.
    index
        .save_cache(&cache_path)
        .map_err(|e| format!("{NAME}: writing search index: {e}"))?;

    let store = load_credits_store(&catalog_dir)?;
    let docs_vec: Vec<SearchDoc> = index.all().cloned().collect();
    let (enriched, nfo_errors) =
        enrich_docs_parallel(&docs_vec, include_nfo, &store, workers, cancel)?;

    let indexed_files = catalog.entries().len();
    Ok((root, catalog_dir, enriched, indexed_files, stats, nfo_errors))
}

fn enrich_docs_parallel(
    docs: &[SearchDoc],
    include_nfo: bool,
    store: &CreditsStore,
    workers: usize,
    cancel: Option<&AtomicBool>,
) -> R<(Vec<LocalItem>, Vec<NfoSidecarError>)> {
    if docs.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut folder_movie_counts: HashMap<PathBuf, usize> = HashMap::new();
    for doc in docs {
        if doc.format == "movie" {
            if let Some(parent) = Path::new(&doc.path).parent() {
                *folder_movie_counts.entry(parent.to_path_buf()).or_insert(0) += 1;
            }
        }
    }
    let allow_folder: Vec<bool> = docs
        .iter()
        .map(|doc| {
            doc.format == "movie"
                && Path::new(&doc.path)
                    .parent()
                    .and_then(|p| folder_movie_counts.get(p))
                    .is_some_and(|count| *count == 1)
        })
        .collect();

    let pool = workers.max(1).min(docs.len());
    if pool <= 1 {
        let mut out = Vec::with_capacity(docs.len());
        let mut errors = Vec::new();
        for (idx, doc) in docs.iter().enumerate() {
            check_cancel(cancel)?;
            let (item, err) =
                enrich_local_doc(doc, include_nfo, allow_folder[idx], store.items.get(&doc.path));
            out.push(item);
            if let Some(err) = err {
                errors.push(err);
            }
        }
        return Ok((out, errors));
    }

    let next_index = AtomicUsize::new(0);
    let cancelled = AtomicBool::new(false);
    let local_budget = crate::memory_budget::local_config();
    let work = || -> Vec<(usize, LocalItem, Option<NfoSidecarError>)> {
        let _budget_guard = local_budget.map(crate::memory_budget::enter_local_config);
        let mut local = Vec::new();
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire))
                || disc_os_ffi::fs::shutdown_requested()
            {
                cancelled.store(true, Ordering::Release);
                break;
            }
            let idx = next_index.fetch_add(1, Ordering::Relaxed);
            if idx >= docs.len() {
                break;
            }
            let doc = &docs[idx];
            let (item, err) =
                enrich_local_doc(doc, include_nfo, allow_folder[idx], store.items.get(&doc.path));
            local.push((idx, item, err));
        }
        local
    };

    let mut collected: Vec<(usize, LocalItem, Option<NfoSidecarError>)> =
        Vec::with_capacity(docs.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(pool - 1);
        for _ in 1..pool {
            match std::thread::Builder::new().spawn_scoped(scope, work) {
                Ok(handle) => handles.push(handle),
                Err(_) => break,
            }
        }
        collected.extend(work());
        for handle in handles {
            if let Ok(part) = handle.join() {
                collected.extend(part);
            }
        }
    });
    if cancelled.load(Ordering::Acquire) {
        return Err(format!("{NAME}: cancelled"));
    }
    collected.sort_by_key(|(idx, _, _)| *idx);
    let mut items = Vec::with_capacity(collected.len());
    let mut errors = Vec::new();
    for (_, item, err) in collected {
        items.push(item);
        if let Some(err) = err {
            errors.push(err);
        }
    }
    Ok((items, errors))
}

#[derive(Clone, Debug)]
struct QueryCriteria {
    actor: Option<String>,
    director: Option<String>,
    query: Option<String>,
    title: Option<String>,
    role: String,
    match_mode: String,
    year_min: Option<i64>,
    year_max: Option<i64>,
    sort_field: String,
    sort_desc: bool,
    offset: usize,
    limit: Option<usize>,
}

impl QueryCriteria {
    fn from_input(input: &Value) -> R<Self> {
        let actor = opt_str(input, "actor")?.map(str::to_owned);
        let director = opt_str(input, "director")?.map(str::to_owned);
        let query = opt_str(input, "query")?
            .or(opt_str(input, "text")?)
            .or(opt_str(input, "q")?)
            .map(str::to_owned);
        let title = opt_str(input, "title")?.map(str::to_owned);
        let role = match opt_str(input, "role")? {
            Some(r) => validate_role(r)?.to_owned(),
            None => "any".to_owned(),
        };
        let match_mode = match opt_str(input, "match_mode")? {
            Some(m) => validate_match_mode(m)?.to_owned(),
            None => "contains".to_owned(),
        };
        let year_min = opt_i64(input, "year_min")?;
        let year_max = opt_i64(input, "year_max")?;
        if let (Some(lo), Some(hi)) = (year_min, year_max) {
            if lo > hi {
                return Err(format!("{NAME}: year_min ({lo}) cannot exceed year_max ({hi})"));
            }
        }
        let (sort_field, sort_desc) = match opt_str(input, "sort")? {
            None => ("title".to_owned(), false),
            Some(raw) => parse_sort(raw)?,
        };
        let offset = opt_usize(input, "offset")?.unwrap_or(0);
        let limit = opt_usize(input, "limit")?;
        Ok(Self {
            actor,
            director,
            query,
            title,
            role,
            match_mode,
            year_min,
            year_max,
            sort_field,
            sort_desc,
            offset,
            limit,
        })
    }

    fn matches_credits(
        &self,
        item_title: &str,
        item_year: Option<i64>,
        actors: &[String],
        directors: &[String],
        people: &[String],
    ) -> Option<(Vec<String>, Vec<String>, u32)> {
        if let Some(lo) = self.year_min {
            if item_year.is_none_or(|y| y < lo) {
                return None;
            }
        }
        if let Some(hi) = self.year_max {
            if item_year.is_none_or(|y| y > hi) {
                return None;
            }
        }
        if let Some(title_filter) = self.title.as_deref() {
            if !name_matches(item_title, title_filter, &self.match_mode) {
                return None;
            }
        }

        let mut matched_actors: Vec<String> = Vec::new();
        let mut matched_directors: Vec<String> = Vec::new();
        let mut score: u32 = 0;

        if let Some(actor_needle) = self.actor.as_deref() {
            for a in actors {
                if name_matches(a, actor_needle, &self.match_mode) {
                    matched_actors.push(a.clone());
                }
            }
            if matched_actors.is_empty() {
                return None;
            }
            score += 40 + (matched_actors.len().min(5) as u32) * 5;
        }

        if let Some(director_needle) = self.director.as_deref() {
            for d in directors {
                if name_matches(d, director_needle, &self.match_mode) {
                    matched_directors.push(d.clone());
                }
            }
            if matched_directors.is_empty() {
                return None;
            }
            score += 40 + (matched_directors.len().min(5) as u32) * 5;
        }

        if let Some(q) = self.query.as_deref() {
            let mut q_matched = false;
            if self.role == "any" || self.role == "actor" {
                for a in actors {
                    if name_matches(a, q, &self.match_mode) {
                        if !matched_actors.contains(a) {
                            matched_actors.push(a.clone());
                        }
                        q_matched = true;
                        score += 25;
                    }
                }
            }
            if self.role == "any" || self.role == "director" {
                for d in directors {
                    if name_matches(d, q, &self.match_mode) {
                        if !matched_directors.contains(d) {
                            matched_directors.push(d.clone());
                        }
                        q_matched = true;
                        score += 25;
                    }
                }
            }
            if self.role == "any" {
                if name_matches(item_title, q, &self.match_mode) {
                    q_matched = true;
                    score += 15;
                }
                if !q_matched
                    && people
                        .iter()
                        .any(|p| name_matches(p, q, &self.match_mode))
                {
                    q_matched = true;
                    score += 10;
                }
            }
            if !q_matched {
                return None;
            }
        } else {
            // Respect explicit role filter when no free-text query is given.
            if self.role == "actor" && actors.is_empty() {
                return None;
            }
            if self.role == "director" && directors.is_empty() {
                return None;
            }
            if score == 0 {
                score = 1;
            }
        }

        Some((matched_actors, matched_directors, score))
    }
}

fn parse_sort(raw: &str) -> R<(String, bool)> {
    let (field, dir) = match raw.split_once(':') {
        Some((f, d)) => (f.trim().to_ascii_lowercase(), d.trim().to_ascii_lowercase()),
        None => (raw.trim().to_ascii_lowercase(), String::new()),
    };
    if !SORT_FIELDS.contains(&field.as_str()) {
        return Err(format!(
            "{NAME}: unknown sort field {field:?}; use {}",
            SORT_FIELDS.join(", ")
        ));
    }
    let desc = match dir.as_str() {
        "" | "asc" | "ascending" => false,
        "desc" | "descending" => true,
        other => {
            return Err(format!(
                "{NAME}: unknown sort direction {other:?}; use asc or desc"
            ))
        }
    };
    Ok((field, desc))
}

fn parse_metadata_sources_input(input: &Value) -> R<Option<Vec<String>>> {
    match input.get("metadata_sources").filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(Value::String(s)) => {
            let parts: Vec<String> = s
                .split([',', ';', '|', '\n', '\r'])
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .map(str::to_owned)
                .collect();
            Ok((!parts.is_empty()).then_some(parts))
        }
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for entry in arr {
                let s = entry
                    .as_str()
                    .ok_or_else(|| format!("{NAME}: metadata_sources list entries must be text"))?;
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_owned());
                }
            }
            Ok((!out.is_empty()).then_some(out))
        }
        Some(_) => Err(format!("{NAME}: metadata_sources must be a list or text")),
    }
}

/// One resolved online metadata source plus any scoped credential error.
struct ResolvedOnlineSource {
    source: MetadataSource,
    credential_error: Option<String>,
}

/// Hydrate saved protected credentials from the encrypted vault onto
/// configured metadata sources. Any vault error or missing stored token is
/// scoped to the affected authenticated source(s) so unauthenticated sources
/// and local catalog search continue to work.
fn hydrate_resolved_sources(sources: Vec<MetadataSource>) -> Vec<ResolvedOnlineSource> {
    let needs_vault = sources
        .iter()
        .any(|s| s.auth_token.is_none() && (s.has_auth_token || s.auth_token_ref.is_some()));
    let vault_result = if needs_vault {
        let data_dir = crate::queue::home();
        lock_metadata_credentials(&data_dir)
            .and_then(|_lock| load_metadata_credentials(&data_dir))
    } else {
        Ok(BTreeMap::new())
    };
    sources
        .into_iter()
        .map(|mut source| {
            if source.auth_token.is_some()
                || (!source.has_auth_token && source.auth_token_ref.is_none())
            {
                return ResolvedOnlineSource {
                    source,
                    credential_error: None,
                };
            }
            match &vault_result {
                Ok(secrets) => {
                    let primary_ref = source.secret_ref_key();
                    let fallback_ref = metadata_source_secret_ref(&source.name);
                    if let Some(secret) = secrets
                        .get(&primary_ref)
                        .or_else(|| secrets.get(&fallback_ref))
                        .filter(|s| !s.is_empty())
                    {
                        source.auth_token = Some(ProtectedCredential::new(secret));
                        source.has_auth_token = true;
                        ResolvedOnlineSource {
                            source,
                            credential_error: None,
                        }
                    } else {
                        let name = source.name.clone();
                        ResolvedOnlineSource {
                            source,
                            credential_error: Some(format!(
                                "{NAME}: stored credential for metadata source {name:?} is missing from the protected credential store; save it again with action 'sources'"
                            )),
                        }
                    }
                }
                Err(err) => ResolvedOnlineSource {
                    source,
                    credential_error: Some(err.clone()),
                },
            }
        })
        .collect()
}

/// Resolve configured online metadata sources from request overrides, runtime
/// settings (`library.credits.sources_json`, `library.credits.metadata_source`),
/// an explicit per-request `metadata_sources` list, and the encrypted
/// credential vault.
fn resolve_online_sources(input: &Value) -> R<Vec<ResolvedOnlineSource>> {
    let configured = validate_sources_json(&setting_text("library.credits.sources_json"))?;
    let default_source_setting = setting_text("library.credits.metadata_source");
    let req_source_url = opt_str(input, "source_url")?;
    let req_source_name = opt_str(input, "metadata_source")?;
    let req_source_list = parse_metadata_sources_input(input)?;
    let req_format = match opt_str(input, "source_format")? {
        Some(f) => Some(validate_source_format(f)?.to_owned()),
        None => None,
    };
    let req_auth_header = opt_str(input, "source_auth_header")?.map(str::to_owned);
    let req_auth_token = match opt_str(input, "source_auth_token")? {
        Some(tok) => {
            if tok.chars().any(char::is_control) {
                return Err(format!(
                    "{NAME}: source_auth_token cannot contain control characters"
                ));
            }
            Some(ProtectedCredential::new(tok))
        }
        None => None,
    };
    let req_timeout_ms = opt_u64(input, "timeout_ms")?;
    if req_timeout_ms == Some(0) {
        return Err(format!("{NAME}: timeout_ms must be greater than zero"));
    }

    let resolve_selector = |selector: &str, fallback_name: String| -> R<MetadataSource> {
        if let Some(found) = configured
            .iter()
            .find(|src| src.name.eq_ignore_ascii_case(selector))
        {
            let mut src = found.clone();
            if let Some(fmt) = &req_format {
                src.format = fmt.clone();
            }
            if req_auth_header.is_some() {
                src.auth_header = req_auth_header.clone();
            }
            if let Some(token) = req_auth_token.clone() {
                src.has_auth_token = true;
                src.auth_token = Some(token);
            }
            if req_timeout_ms.is_some() {
                src.timeout_ms = req_timeout_ms;
            }
            return Ok(src);
        }
        if selector.starts_with("http://")
            || selector.starts_with("https://")
            || selector.starts_with("file://")
            || Path::new(selector).is_file()
        {
            validate_source_url(selector)?;
            return Ok(MetadataSource {
                name: fallback_name,
                url_template: selector.to_owned(),
                format: req_format.clone().unwrap_or_else(|| "auto".to_owned()),
                auth_header: req_auth_header.clone(),
                has_auth_token: req_auth_token.is_some(),
                auth_token_ref: None,
                auth_token: req_auth_token.clone(),
                timeout_ms: req_timeout_ms,
                enabled: true,
            });
        }
        Err(format!(
            "{NAME}: unknown metadata_source {selector:?}; configure it in library.credits.sources_json or supply source_url"
        ))
    };
    let push_unique =
        |source: MetadataSource,
         resolved: &mut Vec<MetadataSource>,
         seen: &mut std::collections::HashSet<String>| {
            let key = format!(
                "{}::{}",
                source.name.to_ascii_lowercase(),
                source.url_template
            );
            if seen.insert(key) {
                resolved.push(source);
            }
        };

    // 1. Explicit multi-source list in `metadata_sources` (names or direct URLs).
    if let Some(selectors) = req_source_list {
        let mut resolved: Vec<MetadataSource> = Vec::new();
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        if let Some(url) = req_source_url {
            validate_source_url(url)?;
            push_unique(
                MetadataSource {
                    name: req_source_name.unwrap_or("custom").to_owned(),
                    url_template: url.to_owned(),
                    format: req_format.clone().unwrap_or_else(|| "auto".to_owned()),
                    auth_header: req_auth_header.clone(),
                    has_auth_token: req_auth_token.is_some(),
                    auth_token_ref: None,
                    auth_token: req_auth_token.clone(),
                    timeout_ms: req_timeout_ms,
                    enabled: true,
                },
                &mut resolved,
                &mut seen,
            );
        } else if let Some(selector) = req_source_name {
            let src = resolve_selector(selector, "configured".to_owned())?;
            push_unique(src, &mut resolved, &mut seen);
        }
        for (idx, selector) in selectors.iter().enumerate() {
            let fallback = format!("source_{}", idx + 1);
            let src = resolve_selector(selector, fallback)?;
            push_unique(src, &mut resolved, &mut seen);
        }
        return Ok(hydrate_resolved_sources(resolved));
    }

    // 2. Explicit ad-hoc source_url in the request.
    if let Some(url) = req_source_url {
        validate_source_url(url)?;
        let has_auth_token = req_auth_token.is_some();
        return Ok(vec![ResolvedOnlineSource {
            source: MetadataSource {
                name: req_source_name.unwrap_or("custom").to_owned(),
                url_template: url.to_owned(),
                format: req_format.unwrap_or_else(|| "auto".to_owned()),
                auth_header: req_auth_header,
                has_auth_token,
                auth_token_ref: None,
                auth_token: req_auth_token,
                timeout_ms: req_timeout_ms,
                enabled: true,
            },
            credential_error: None,
        }]);
    }

    // 3. Named source (or direct URL) in request `metadata_source` or setting `library.credits.metadata_source`.
    let wanted = req_source_name.or_else(|| {
        let s = default_source_setting.trim();
        (!s.is_empty()).then_some(s)
    });
    if let Some(selector) = wanted {
        let src = resolve_selector(selector, "configured".to_owned())?;
        return Ok(hydrate_resolved_sources(vec![src]));
    }

    // 4. All enabled sources in `library.credits.sources_json`.
    let enabled: Vec<MetadataSource> = configured
        .into_iter()
        .filter(|src| src.enabled)
        .map(|mut src| {
            if let Some(t) = req_timeout_ms {
                src.timeout_ms = Some(t);
            }
            src
        })
        .collect();
    Ok(hydrate_resolved_sources(enabled))
}

#[allow(clippy::too_many_arguments)]
fn execute_online_sources_concurrent(
    sources: &[MetadataSource],
    criteria: &QueryCriteria,
    title_map: &HashMap<String, Vec<(String, Option<i64>)>>,
    timeout_ms: u64,
    source_workers: usize,
    cancel: Option<&AtomicBool>,
    streamed_count: &mut usize,
    on_event: &mut dyn FnMut(&SearchStreamEvent) -> R<()>,
) -> R<(Vec<String>, Vec<Value>, Vec<Value>, ConcurrentFetchStats)> {
    let queried_sources: Vec<String> = sources.iter().map(|s| s.name.clone()).collect();
    let tasks: Vec<MetadataFetchTask> = sources
        .iter()
        .map(|source| {
            let url = expand_url_template(
                &source.url_template,
                criteria.actor.as_deref(),
                criteria.director.as_deref(),
                criteria.query.as_deref(),
                criteria.title.as_deref(),
                criteria.year_min.or(criteria.year_max),
                &criteria.role,
            );
            let timeout = Duration::from_millis(source.timeout_ms.unwrap_or(timeout_ms));
            MetadataFetchTask {
                source: source.clone(),
                url,
                timeout,
            }
        })
        .collect();

    let mut indexed_results: Vec<(usize, usize, Value)> = Vec::new();
    let mut indexed_errors: Vec<(usize, Value)> = Vec::new();

    let fetch_stats = fetch_multiple_sources_concurrent(
        &tasks,
        source_workers,
        cancel,
        &mut |event| match event {
            ConcurrentFetchEvent::Record {
                source_index,
                record_index,
                record,
            } => {
                let actor_names = record.actor_names();
                let mut all_people = actor_names.clone();
                all_people.extend(record.directors.iter().cloned());
                if let Some((m_actors, m_dirs, score)) = criteria.matches_credits(
                    &record.title,
                    record.year,
                    &actor_names,
                    &record.directors,
                    &all_people,
                ) {
                    let local_matches = matching_local_paths(title_map, &record);
                    let mut row = record.to_json(&local_matches);
                    row["matched_actors"] = json!(m_actors);
                    row["matched_directors"] = json!(m_dirs);
                    row["match_score"] = json!(score);
                    on_event(&SearchStreamEvent::OnlineMatch { item: row.clone() })?;
                    *streamed_count += 1;
                    indexed_results.push((source_index, record_index, row));
                }
                Ok(())
            }
            ConcurrentFetchEvent::SourceError {
                source_index,
                source_name,
                error,
            } => {
                on_event(&SearchStreamEvent::SourceError {
                    source: source_name.clone(),
                    error: error.clone(),
                })?;
                indexed_errors.push((source_index, json!({"source": source_name, "error": error})));
                Ok(())
            }
        },
    )?;

    // Deterministic result and error ordering matching configured source order
    // and each source's stream order regardless of network completion order.
    indexed_results.sort_by_key(|(src_idx, rec_idx, _)| (*src_idx, *rec_idx));
    indexed_errors.sort_by_key(|(src_idx, _)| *src_idx);

    let online_results = indexed_results.into_iter().map(|(_, _, row)| row).collect();
    let source_errors = indexed_errors.into_iter().map(|(_, err)| err).collect();
    Ok((queried_sources, online_results, source_errors, fetch_stats))
}

fn search_action(
    input: &Value,
    config: &Config,
    cancel: Option<&AtomicBool>,
    on_event: &mut dyn FnMut(&SearchStreamEvent) -> R<()>,
) -> R<Value> {
    let criteria = QueryCriteria::from_input(input)?;
    let requested_workers = opt_usize(input, "workers")?;
    let requested_source_workers = opt_usize(input, "source_workers")?;
    let effective_workers = resolve_workers(requested_workers);
    let effective_source_workers =
        resolve_source_workers(requested_source_workers, requested_workers);
    let include_nfo = opt_bool(input, "include_nfo")?
        .unwrap_or_else(|| setting_bool("library.credits.include_nfo", true));
    // Local catalog is always the default; online search is optional and user-triggered.
    let online_requested = opt_bool(input, "online")?
        .unwrap_or_else(|| setting_bool("library.credits.online_enabled", false));
    let timeout_ms = opt_u64(input, "timeout_ms")?
        .unwrap_or_else(|| setting_u64("library.credits.timeout_ms", DEFAULT_TIMEOUT_MS));
    if timeout_ms == 0 {
        return Err(format!("{NAME}: timeout_ms must be greater than zero"));
    }

    let (root, catalog_dir, items, indexed_files, stats, nfo_errors) =
        load_local_items(input, config, false, include_nfo, effective_workers, cancel)?;

    // Parallel match evaluation across local items, assembled deterministically.
    let mut matched_local = evaluate_local_matches_parallel(&items, &criteria, effective_workers, cancel)?;
    sort_local_matches(&mut matched_local, &criteria.sort_field, criteria.sort_desc);

    let total_local_matched = matched_local.len();
    let offset = criteria.offset.min(total_local_matched);
    let end = criteria
        .limit
        .map(|lim| offset.saturating_add(lim).min(total_local_matched))
        .unwrap_or(total_local_matched);

    let mut local_results: Vec<Value> = Vec::with_capacity(end.saturating_sub(offset));
    let mut streamed_count = 0usize;
    for (item, matched_actors, matched_directors, score) in &matched_local[offset..end] {
        check_cancel(cancel)?;
        let row = item.to_json(matched_actors, matched_directors, *score);
        on_event(&SearchStreamEvent::LocalMatch { item: row.clone() })?;
        streamed_count += 1;
        local_results.push(row);
    }

    // Build normalized title index for cross-referencing optional online results.
    let title_map = build_local_title_map(&items);
    let mut online_results: Vec<Value> = Vec::new();
    let mut source_errors: Vec<Value> = Vec::new();
    let mut queried_sources: Vec<String> = Vec::new();
    let mut fetch_stats = ConcurrentFetchStats::default();
    let mut online_status = "disabled";

    if online_requested {
        match resolve_online_sources(input) {
            Ok(sources) if sources.is_empty() => {
                online_status = "unconfigured";
                let err_msg = format!(
                    "{NAME}: no online metadata source configured; set library.credits.sources_json, library.credits.metadata_source, or pass source_url"
                );
                on_event(&SearchStreamEvent::SourceError {
                    source: "none".to_owned(),
                    error: err_msg.clone(),
                })?;
                source_errors.push(json!({"source": "none", "error": err_msg}));
            }
            Ok(sources) => {
                let total_sources = sources.len();
                let mut fetchable: Vec<MetadataSource> = Vec::new();
                for resolved in sources {
                    let source = resolved.source;
                    if let Some(err_msg) = resolved.credential_error {
                        on_event(&SearchStreamEvent::SourceError {
                            source: source.name.clone(),
                            error: err_msg.clone(),
                        })?;
                        source_errors.push(json!({"source": source.name, "error": err_msg}));
                        continue;
                    }
                    fetchable.push(source);
                }
                let (queried, results, errors, stats_out) = execute_online_sources_concurrent(
                    &fetchable,
                    &criteria,
                    &title_map,
                    timeout_ms,
                    effective_source_workers,
                    cancel,
                    &mut streamed_count,
                    on_event,
                )?;
                queried_sources = queried;
                online_results = results;
                source_errors.extend(errors);
                fetch_stats = stats_out;
                online_status = if source_errors.is_empty() {
                    "queried"
                } else if source_errors.len() == total_sources && online_results.is_empty() {
                    "error"
                } else {
                    "partial"
                };
            }
            Err(err_msg) => {
                online_status = "error";
                on_event(&SearchStreamEvent::SourceError {
                    source: opt_str(input, "metadata_source")?.unwrap_or("configured").to_owned(),
                    error: err_msg.clone(),
                })?;
                source_errors.push(json!({"source": "configured", "error": err_msg}));
            }
        }
    }

    let payload = json!({
        "action": "search",
        "scope": if online_requested { "local+online" } else { "local" },
        "root": root.display().to_string(),
        "catalog_dir": catalog_dir.display().to_string(),
        "online_requested": online_requested,
        "online_status": online_status,
        "queried_sources": queried_sources,
        "workers": effective_workers,
        "source_workers": effective_source_workers,
        "active_source_workers": fetch_stats.worker_count,
        "peak_concurrent_sources": fetch_stats.peak_in_flight,
        "include_nfo": include_nfo,
        "indexed_files": indexed_files,
        "total_indexed": items.len(),
        "incremental": {
            "added": stats.added,
            "updated": stats.updated,
            "removed": stats.removed,
            "kept": stats.kept,
        },
        "matched": total_local_matched,
        "returned": local_results.len(),
        "online_matched": online_results.len(),
        "streamed_count": streamed_count,
        "stream_complete": true,
        "results": local_results,
        "online_results": online_results,
        "source_errors": source_errors,
        "nfo_errors": nfo_errors,
    });
    on_event(&SearchStreamEvent::Summary {
        payload: payload.clone(),
    })?;
    Ok(payload)
}

fn online_search_action(
    input: &Value,
    config: &Config,
    cancel: Option<&AtomicBool>,
    on_event: &mut dyn FnMut(&SearchStreamEvent) -> R<()>,
) -> R<Value> {
    let criteria = QueryCriteria::from_input(input)?;
    let requested_workers = opt_usize(input, "workers")?;
    let requested_source_workers = opt_usize(input, "source_workers")?;
    let effective_workers = resolve_workers(requested_workers);
    let effective_source_workers =
        resolve_source_workers(requested_source_workers, requested_workers);
    let timeout_ms = opt_u64(input, "timeout_ms")?
        .unwrap_or_else(|| setting_u64("library.credits.timeout_ms", DEFAULT_TIMEOUT_MS));
    if timeout_ms == 0 {
        return Err(format!("{NAME}: timeout_ms must be greater than zero"));
    }

    let sources = resolve_online_sources(input)?;
    if sources.is_empty() {
        return Err(format!(
            "{NAME}: online_search requires a configured metadata source; set library.credits.sources_json, library.credits.metadata_source, or pass source_url"
        ));
    }

    // Optional local cross-reference if a root or cached index is available.
    let local_items: Vec<LocalItem> = if resolve_root_optional(input)?.is_some() {
        let include_nfo = setting_bool("library.credits.include_nfo", true);
        load_local_items(input, config, false, include_nfo, effective_workers, cancel)
            .map(|(_, _, items, _, _, _)| items)
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let title_map = build_local_title_map(&local_items);

    let mut streamed_count = 0usize;
    let total_sources = sources.len();
    let mut source_errors: Vec<Value> = Vec::new();
    let mut fetchable: Vec<MetadataSource> = Vec::new();
    for resolved in sources {
        let source = resolved.source;
        if let Some(err_msg) = resolved.credential_error {
            on_event(&SearchStreamEvent::SourceError {
                source: source.name.clone(),
                error: err_msg.clone(),
            })?;
            source_errors.push(json!({"source": source.name, "error": err_msg}));
            continue;
        }
        fetchable.push(source);
    }
    let (queried_sources, online_results, fetch_errors, fetch_stats) =
        execute_online_sources_concurrent(
            &fetchable,
            &criteria,
            &title_map,
            timeout_ms,
            effective_source_workers,
            cancel,
            &mut streamed_count,
            on_event,
        )?;
    source_errors.extend(fetch_errors);

    // If every targeted online source failed, return a scoped error truthfully.
    if source_errors.len() == total_sources {
        let first_err = source_errors[0]["error"]
            .as_str()
            .unwrap_or("Online metadata source failed");
        return Err(first_err.to_owned());
    }

    let total_matched = online_results.len();
    let offset = criteria.offset.min(total_matched);
    let end = criteria
        .limit
        .map(|lim| offset.saturating_add(lim).min(total_matched))
        .unwrap_or(total_matched);
    let returned = online_results[offset..end].to_vec();
    let online_status = if source_errors.is_empty() {
        "queried"
    } else {
        "partial"
    };

    let payload = json!({
        "action": "online_search",
        "scope": "online",
        "online_status": online_status,
        "queried_sources": queried_sources,
        "workers": effective_workers,
        "source_workers": effective_source_workers,
        "active_source_workers": fetch_stats.worker_count,
        "peak_concurrent_sources": fetch_stats.peak_in_flight,
        "matched": total_matched,
        "returned": returned.len(),
        "streamed_count": streamed_count,
        "stream_complete": true,
        "results": returned,
        "online_results": online_results[offset..end],
        "source_errors": source_errors,
    });
    on_event(&SearchStreamEvent::Summary {
        payload: payload.clone(),
    })?;
    Ok(payload)
}

fn apply_credits_action(input: &Value, config: &Config, mark_user_edit: bool) -> R<Value> {
    let catalog_dir = catalog_dir_for(input, config)?;
    let root_opt = resolve_root_optional(input)?;
    let raw_item = opt_str(input, "item")?
        .or(opt_str(input, "path")?)
        .ok_or_else(|| format!("{NAME}: item (or path) is required"))?;
    let item_path = resolve_item_path(raw_item, root_opt.as_deref())?;
    let item_key = item_path.display().to_string();

    let selected_actors = parse_actors_input(input)?;
    let selected_directors = parse_directors_input(input)?;
    if selected_actors.is_none() && selected_directors.is_none() {
        return Err(format!(
            "{NAME}: provide actors, actor_credits, or directors to apply"
        ));
    }

    let default_policy = setting_text("library.credits.conflict_policy");
    let conflict_policy = match opt_str(input, "conflict_policy")? {
        Some(p) => validate_conflict_policy(p)?,
        None if !default_policy.trim().is_empty() => validate_conflict_policy(&default_policy)?,
        None => "preserve_user_edits",
    };
    let confirm_overwrite = opt_bool(input, "confirm_overwrite")?.unwrap_or(false);
    let write_nfo = opt_bool(input, "write_nfo")?
        .unwrap_or_else(|| setting_bool("library.credits.write_nfo", false));
    let include_nfo = opt_bool(input, "include_nfo")?
        .unwrap_or_else(|| setting_bool("library.credits.include_nfo", true));
    let source_name = if mark_user_edit {
        "user"
    } else {
        opt_str(input, "metadata_source")?
            .or(opt_str(input, "source_name")?)
            .unwrap_or("online")
    };

    let store_path = catalog_dir.join(CREDITS_STORE_FILE);
    let mut store = CreditsStore::load(&store_path)?;

    // Gather existing container/NFO baseline from index cache if present.
    let cache_path = catalog_dir.join(INDEX_CACHE_FILE);
    let cached_index = SearchIndex::load_cache(&cache_path)?.unwrap_or_default();
    let baseline_doc = cached_index.get(&item_key).cloned();
    let (baseline_actors, baseline_directors, title, year) = if let Some(doc) = &baseline_doc {
        let (enriched, _) = enrich_local_doc(doc, include_nfo, false, None);
        (enriched.actors, enriched.directors, doc.title.clone(), doc.year)
    } else {
        let mut base_a = Vec::new();
        let mut base_d = Vec::new();
        if include_nfo {
            if let Ok(Some((_, nfo))) = read_nfo_credits_sidecar(&item_path, false) {
                base_a = nfo.actors;
                base_d = nfo.directors;
            }
        }
        let stem = item_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| item_key.clone());
        (base_a, base_d, stem, None)
    };

    let outcome = plan_apply_credits(
        &item_key,
        store.items.get(&item_key),
        &baseline_actors,
        &baseline_directors,
        selected_actors.as_deref(),
        selected_directors.as_deref(),
        conflict_policy,
        confirm_overwrite,
        source_name,
        mark_user_edit,
    )?;

    if outcome.changed {
        store.items.insert(item_key.clone(), outcome.record.clone());
        store.save_atomic(&store_path)?;
    }

    let nfo_written = if write_nfo && outcome.changed {
        Some(
            write_nfo_credits_sidecar(&item_path, &title, year, &outcome.record)?
                .display()
                .to_string(),
        )
    } else {
        None
    };

    Ok(json!({
        "action": if mark_user_edit { "edit_credits" } else { "apply_credits" },
        "path": item_key,
        "title": title,
        "actors": outcome.record.actors,
        "directors": outcome.record.directors,
        "actor_roles": outcome.record.actor_roles,
        "user_edited_actors": outcome.record.user_edited_actors,
        "user_edited_directors": outcome.record.user_edited_directors,
        "actors_source": outcome.record.actors_source,
        "directors_source": outcome.record.directors_source,
        "applied_actors": outcome.applied_actors,
        "applied_directors": outcome.applied_directors,
        "preserved_actors": outcome.preserved_actors,
        "preserved_directors": outcome.preserved_directors,
        "conflicts": outcome.conflicts,
        "conflict_policy": conflict_policy,
        "confirm_overwrite": confirm_overwrite,
        "overwritten_user_edits": outcome.overwritten_user_edits,
        "requires_confirmation": outcome.requires_confirmation,
        "changed": outcome.changed,
        "nfo_path": nfo_written,
        "store_path": store_path.display().to_string(),
    }))
}

fn list_edits_action(input: &Value, config: &Config) -> R<Value> {
    let catalog_dir = catalog_dir_for(input, config)?;
    let store_path = catalog_dir.join(CREDITS_STORE_FILE);
    let store = CreditsStore::load(&store_path)?;
    if let Some(raw_item) = opt_str(input, "item")?.or(opt_str(input, "path")?) {
        let root_opt = resolve_root_optional(input)?;
        let item_key = resolve_item_path(raw_item, root_opt.as_deref())?
            .display()
            .to_string();
        let entry = store.items.get(&item_key).map(CreditEditRecord::to_json);
        return Ok(json!({
            "action": "list_edits",
            "store_path": store_path.display().to_string(),
            "path": item_key,
            "found": entry.is_some(),
            "edit": entry,
        }));
    }
    let edits: Vec<Value> = store.items.values().map(CreditEditRecord::to_json).collect();
    Ok(json!({
        "action": "list_edits",
        "store_path": store_path.display().to_string(),
        "count": edits.len(),
        "edits": edits,
    }))
}

fn clear_edits_action(input: &Value, config: &Config) -> R<Value> {
    let catalog_dir = catalog_dir_for(input, config)?;
    let root_opt = resolve_root_optional(input)?;
    let raw_item = opt_str(input, "item")?
        .or(opt_str(input, "path")?)
        .ok_or_else(|| format!("{NAME}: clear_edits requires item or path"))?;
    let item_key = resolve_item_path(raw_item, root_opt.as_deref())?
        .display()
        .to_string();
    let store_path = catalog_dir.join(CREDITS_STORE_FILE);
    let mut store = CreditsStore::load(&store_path)?;
    let removed = store.items.remove(&item_key).is_some();
    if removed {
        store.save_atomic(&store_path)?;
    }
    Ok(json!({
        "action": "clear_edits",
        "path": item_key,
        "removed": removed,
        "remaining": store.items.len(),
        "store_path": store_path.display().to_string(),
    }))
}

fn sources_action(input: &Value) -> R<Value> {
    let sub = opt_str(input, "source_action")?
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "list".to_owned());
    match sub.as_str() {
        "list" => {
            let sources = validate_sources_json(&setting_text("library.credits.sources_json"))?;
            Ok(json!({
                "action": "sources",
                "source_action": "list",
                "credential_protection": "encrypted_vault",
                "default_source": setting_text("library.credits.metadata_source"),
                "online_enabled_default": setting_bool("library.credits.online_enabled", false),
                "timeout_ms": setting_u64("library.credits.timeout_ms", DEFAULT_TIMEOUT_MS),
                "source_workers": setting_u64("library.credits.source_workers", 0),
                "count": sources.len(),
                "sources": sources.iter().map(MetadataSource::public_json).collect::<Vec<_>>(),
            }))
        }
        "add" | "upsert" => {
            let name = opt_str(input, "source_name")?
                .or(opt_str(input, "name")?)
                .ok_or_else(|| format!("{NAME}: sources add requires source_name (or name)"))?
                .to_owned();
            if name.chars().any(char::is_control) {
                return Err(format!("{NAME}: source_name cannot contain control characters"));
            }
            let url_template = opt_str(input, "source_url")?
                .or(opt_str(input, "url_template")?)
                .ok_or_else(|| {
                    format!("{NAME}: sources add requires source_url (or url_template)")
                })?
                .to_owned();
            validate_source_url(&url_template)?;
            let format = match opt_str(input, "source_format")?.or(opt_str(input, "format")?) {
                Some(f) => validate_source_format(f)?.to_owned(),
                None => "auto".to_owned(),
            };
            let auth_header = opt_str(input, "source_auth_header")?
                .or(opt_str(input, "auth_header")?)
                .map(str::to_owned);
            if let Some(ref h) = auth_header {
                if h.chars()
                    .any(|c| c.is_control() || c == ':' || c.is_whitespace())
                {
                    return Err(format!("{NAME}: source_auth_header is invalid"));
                }
            }
            let provided_token = match opt_str(input, "source_auth_token")?
                .or(opt_str(input, "auth_token")?)
            {
                Some(tok) => {
                    if tok.chars().any(char::is_control) {
                        return Err(format!(
                            "{NAME}: source_auth_token cannot contain control characters"
                        ));
                    }
                    Some(ProtectedCredential::new(tok))
                }
                None => None,
            };
            let clear_auth_token = opt_bool(input, "clear_auth_token")?.unwrap_or(false);
            let timeout_ms = opt_u64(input, "timeout_ms")?;
            if timeout_ms == Some(0) {
                return Err(format!("{NAME}: timeout_ms must be greater than zero"));
            }
            let enabled = opt_bool(input, "enabled")?.unwrap_or(true);

            // Hold studio.lock -> metadata_credentials.lock in canonical order
            // so concurrent CLI / RPC / GUI operations cannot race or deadlock.
            let _studio_lock = crate::engine_cli::lock_studio_settings()?;
            let data_dir = crate::queue::home();
            let mut reg = crate::engine_cli::runtime_settings()?;
            let mut sources = validate_sources_json(
                &reg.get_text("library.credits.sources_json")
                    .unwrap_or_default(),
            )?;
            let existing_pos = sources
                .iter()
                .position(|s| s.name.eq_ignore_ascii_case(&name));
            let existing_ref = existing_pos
                .and_then(|pos| sources[pos].auth_token_ref.clone())
                .filter(|r| !r.trim().is_empty());
            let canonical_ref = metadata_source_secret_ref(&name);
            let ref_key = existing_ref.unwrap_or_else(|| canonical_ref.clone());

            let (has_auth_token, auth_token_ref) = if clear_auth_token {
                let _cred_lock = lock_metadata_credentials(&data_dir)?;
                let mut secrets = load_metadata_credentials(&data_dir)?;
                let removed_primary = secrets.remove(&ref_key).is_some();
                let removed_canonical = secrets.remove(&canonical_ref).is_some();
                if removed_primary || removed_canonical {
                    save_metadata_credentials(&data_dir, &secrets)?;
                }
                (false, None)
            } else if let Some(ref token) = provided_token {
                let _cred_lock = lock_metadata_credentials(&data_dir)?;
                let mut secrets = load_metadata_credentials(&data_dir)?;
                secrets.insert(ref_key.clone(), token.expose().to_owned());
                save_metadata_credentials(&data_dir, &secrets)?;
                (true, Some(ref_key))
            } else if let Some(pos) = existing_pos {
                // Preserve any previously saved credential when updating source fields.
                if sources[pos].has_auth_token || sources[pos].auth_token_ref.is_some() {
                    (true, Some(ref_key))
                } else {
                    (false, None)
                }
            } else {
                (false, None)
            };

            let entry = MetadataSource {
                name: name.clone(),
                url_template,
                format,
                auth_header,
                has_auth_token,
                auth_token_ref,
                auth_token: None,
                timeout_ms,
                enabled,
            };
            if let Some(pos) = existing_pos {
                sources[pos] = entry;
            } else {
                sources.push(entry);
            }
            let encoded = encode_sources_json(&sources)?;
            // Validate round-trip before saving to the settings registry.
            let _ = validate_sources_json(&encoded)?;
            reg.set_user(
                "library.credits.sources_json",
                crate::settings_registry::SettingValue::Text(encoded),
            )
            .map_err(|e| e.to_string())?;
            crate::engine_cli::save_studio_settings_unlocked(&reg, &data_dir)?;
            Ok(json!({
                "action": "sources",
                "source_action": "add",
                "credential_protection": "encrypted_vault",
                "name": name,
                "count": sources.len(),
                "sources": sources.iter().map(MetadataSource::public_json).collect::<Vec<_>>(),
            }))
        }
        "remove" | "delete" => {
            let name = opt_str(input, "source_name")?
                .or(opt_str(input, "name")?)
                .ok_or_else(|| format!("{NAME}: sources remove requires source_name (or name)"))?;
            let _studio_lock = crate::engine_cli::lock_studio_settings()?;
            let data_dir = crate::queue::home();
            let mut reg = crate::engine_cli::runtime_settings()?;
            let mut sources = validate_sources_json(
                &reg.get_text("library.credits.sources_json")
                    .unwrap_or_default(),
            )?;
            let mut removed_refs = Vec::new();
            let before = sources.len();
            sources.retain(|s| {
                if s.name.eq_ignore_ascii_case(name) {
                    removed_refs.push(s.secret_ref_key());
                    removed_refs.push(metadata_source_secret_ref(&s.name));
                    false
                } else {
                    true
                }
            });
            if sources.len() == before {
                return Err(format!("{NAME}: no configured metadata source named {name:?}"));
            }
            let encoded = encode_sources_json(&sources)?;
            reg.set_user(
                "library.credits.sources_json",
                crate::settings_registry::SettingValue::Text(encoded),
            )
            .map_err(|e| e.to_string())?;
            crate::engine_cli::save_studio_settings_unlocked(&reg, &data_dir)?;
            // Best-effort vault cleanup; removing the source from settings succeeds
            // even if a separate vault file is damaged, avoiding cascading breakage.
            if let Ok(_cred_lock) = lock_metadata_credentials(&data_dir) {
                if let Ok(mut secrets) = load_metadata_credentials(&data_dir) {
                    let before_secrets = secrets.len();
                    for r in &removed_refs {
                        secrets.remove(r);
                    }
                    if secrets.len() != before_secrets {
                        let _ = save_metadata_credentials(&data_dir, &secrets);
                    }
                }
            }
            Ok(json!({
                "action": "sources",
                "source_action": "remove",
                "credential_protection": "encrypted_vault",
                "name": name,
                "count": sources.len(),
                "sources": sources.iter().map(MetadataSource::public_json).collect::<Vec<_>>(),
            }))
        }
        other => Err(format!(
            "{NAME}: unknown source_action {other:?}; use list, add, or remove"
        )),
    }
}

fn index_action(
    input: &Value,
    config: &Config,
    force_rebuild: bool,
    cancel: Option<&AtomicBool>,
) -> R<Value> {
    let requested_workers = opt_usize(input, "workers")?;
    let effective_workers = resolve_workers(requested_workers);
    let include_nfo = opt_bool(input, "include_nfo")?
        .unwrap_or_else(|| setting_bool("library.credits.include_nfo", true));
    let (root, catalog_dir, items, indexed_files, stats, nfo_errors) = load_local_items(
        input,
        config,
        force_rebuild,
        include_nfo,
        effective_workers,
        cancel,
    )?;
    let items_with_actors = items.iter().filter(|i| !i.actors.is_empty()).count();
    let items_with_directors = items.iter().filter(|i| !i.directors.is_empty()).count();
    Ok(json!({
        "action": if force_rebuild { "reindex" } else { "index" },
        "root": root.display().to_string(),
        "catalog_dir": catalog_dir.display().to_string(),
        "workers": effective_workers,
        "include_nfo": include_nfo,
        "nfo_errors": nfo_errors,
        "indexed_files": indexed_files,
        "documents": items.len(),
        "items_with_actors": items_with_actors,
        "items_with_directors": items_with_directors,
        "incremental": {
            "added": stats.added,
            "updated": stats.updated,
            "removed": stats.removed,
            "kept": stats.kept,
        },
    }))
}

fn evaluate_local_matches_parallel<'a>(
    items: &'a [LocalItem],
    criteria: &QueryCriteria,
    workers: usize,
    cancel: Option<&AtomicBool>,
) -> R<Vec<(&'a LocalItem, Vec<String>, Vec<String>, u32)>> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let pool = workers.max(1).min(items.len());
    if pool <= 1 || items.len() < 16 {
        let mut out = Vec::new();
        for item in items {
            check_cancel(cancel)?;
            if let Some((ma, md, score)) = criteria.matches_credits(
                &item.title,
                item.year,
                &item.actors,
                &item.directors,
                &item.people,
            ) {
                out.push((item, ma, md, score));
            }
        }
        return Ok(out);
    }

    let next_index = AtomicUsize::new(0);
    let cancelled = AtomicBool::new(false);
    let work = || -> Vec<(usize, &'a LocalItem, Vec<String>, Vec<String>, u32)> {
        let mut local = Vec::new();
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire))
                || disc_os_ffi::fs::shutdown_requested()
            {
                cancelled.store(true, Ordering::Release);
                break;
            }
            let idx = next_index.fetch_add(1, Ordering::Relaxed);
            if idx >= items.len() {
                break;
            }
            let item = &items[idx];
            if let Some((ma, md, score)) = criteria.matches_credits(
                &item.title,
                item.year,
                &item.actors,
                &item.directors,
                &item.people,
            ) {
                local.push((idx, item, ma, md, score));
            }
        }
        local
    };

    let mut collected = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(pool - 1);
        for _ in 1..pool {
            match std::thread::Builder::new().spawn_scoped(scope, work) {
                Ok(h) => handles.push(h),
                Err(_) => break,
            }
        }
        collected.extend(work());
        for h in handles {
            if let Ok(part) = h.join() {
                collected.extend(part);
            }
        }
    });
    if cancelled.load(Ordering::Acquire) {
        return Err(format!("{NAME}: cancelled"));
    }
    collected.sort_by_key(|(idx, _, _, _, _)| *idx);
    Ok(collected
        .into_iter()
        .map(|(_, item, ma, md, score)| (item, ma, md, score))
        .collect())
}

fn sort_local_matches(
    matches: &mut [(&LocalItem, Vec<String>, Vec<String>, u32)],
    field: &str,
    desc: bool,
) {
    matches.sort_by(|left, right| {
        let ord = match field {
            "year" => left.0.year.cmp(&right.0.year),
            "path" => left.0.path.cmp(&right.0.path),
            "source" => left
                .0
                .actors_source
                .cmp(&right.0.actors_source)
                .then_with(|| left.0.directors_source.cmp(&right.0.directors_source)),
            "match_score" => left.3.cmp(&right.3),
            _ => left
                .0
                .title
                .to_lowercase()
                .cmp(&right.0.title.to_lowercase()),
        };
        let ord = if desc { ord.reverse() } else { ord };
        ord.then_with(|| left.0.path.cmp(&right.0.path))
    });
}

fn build_local_title_map(items: &[LocalItem]) -> HashMap<String, Vec<(String, Option<i64>)>> {
    let mut map: HashMap<String, Vec<(String, Option<i64>)>> = HashMap::new();
    for item in items {
        let key = normalize_title_key(&item.title);
        if !key.is_empty() {
            map.entry(key)
                .or_default()
                .push((item.path.clone(), item.year));
        }
    }
    map
}

fn matching_local_paths(
    title_map: &HashMap<String, Vec<(String, Option<i64>)>>,
    record: &OnlineTitleRecord,
) -> Vec<String> {
    let key = normalize_title_key(&record.title);
    let Some(candidates) = title_map.get(&key) else {
        return Vec::new();
    };
    let mut matched = Vec::new();
    for (path, local_year) in candidates {
        let year_ok = match (record.year, local_year) {
            (Some(ry), Some(ly)) => (ry - ly).abs() <= 1,
            _ => true,
        };
        if year_ok {
            matched.push(path.clone());
        }
    }
    matched
}

fn resolve_item_path(raw: &str, root: Option<&Path>) -> R<PathBuf> {
    let path = Path::new(raw);
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "{NAME}: refusing item path {raw:?} because it contains '..'"
        ));
    }
    let resolved = if path.is_absolute() {
        path.to_path_buf()
    } else if let Some(root_dir) = root {
        root_dir.join(path)
    } else {
        path.to_path_buf()
    };
    if !resolved.is_file() {
        return Err(format!(
            "{NAME}: library item not found: {}",
            resolved.display()
        ));
    }
    Ok(resolved)
}

fn parse_actors_input(input: &Value) -> R<Option<Vec<CreditEntry>>> {
    if let Some(val) = input.get("actor_credits").filter(|v| !v.is_null()) {
        let arr = val
            .as_array()
            .ok_or_else(|| format!("{NAME}: actor_credits must be a list"))?;
        let mut out = Vec::new();
        for entry in arr {
            match entry {
                Value::String(s) => {
                    for name in split_credit_names(s) {
                        out.push(CreditEntry { name, role: None });
                    }
                }
                Value::Object(obj) => {
                    let name = obj
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            format!("{NAME}: every actor_credits object needs a non-empty name")
                        })?
                        .to_owned();
                    let role = obj
                        .get("role")
                        .or_else(|| obj.get("character"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned);
                    out.push(CreditEntry { name, role });
                }
                _ => {
                    return Err(format!(
                        "{NAME}: actor_credits entries must be strings or objects"
                    ))
                }
            }
        }
        return Ok(Some(out));
    }
    match input.get("actors").filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(
            split_credit_names(s)
                .into_iter()
                .map(|name| CreditEntry { name, role: None })
                .collect(),
        )),
        Some(Value::Array(arr)) => {
            let mut out = Vec::new();
            for entry in arr {
                match entry {
                    Value::String(s) => {
                        for name in split_credit_names(s) {
                            out.push(CreditEntry { name, role: None });
                        }
                    }
                    Value::Object(obj) => {
                        let name = obj
                            .get("name")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                format!("{NAME}: every actors object needs a non-empty name")
                            })?
                            .to_owned();
                        let role = obj
                            .get("role")
                            .or_else(|| obj.get("character"))
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned);
                        out.push(CreditEntry { name, role });
                    }
                    _ => {
                        return Err(format!(
                            "{NAME}: actors list entries must be strings or objects"
                        ))
                    }
                }
            }
            Ok(Some(out))
        }
        Some(_) => Err(format!("{NAME}: actors must be a list or text")),
    }
}

fn parse_directors_input(input: &Value) -> R<Option<Vec<String>>> {
    match input.get("directors").filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(split_credit_names(s))),
        Some(Value::Array(arr)) => {
            let mut out = Vec::new();
            for entry in arr {
                let s = entry
                    .as_str()
                    .ok_or_else(|| format!("{NAME}: directors list entries must be text"))?;
                out.extend(split_credit_names(s));
            }
            Ok(Some(dedupe_names(&out)))
        }
        Some(_) => Err(format!("{NAME}: directors must be a list or text")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library_catalog::ScanOptions;
    use sha2::{Digest, Sha256};

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "actor-director-unit-{tag}-{}-{}",
            std::process::id(),
            disc_library::actor_director_search_core::now_ns()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn multicore_workers_and_serial_search_produce_identical_actor_director_results() {
        let root = scratch_dir("multicore");
        let catalog_dir = root.join(".catalog");
        for i in 0..18 {
            let file = root.join(format!("Feature_{i:02} (202{}).mkv", i % 5));
            std::fs::write(&file, format!("payload-{i}")).unwrap();
            let nfo = file.with_extension("nfo");
            let director = if i % 2 == 0 {
                "Denis Villeneuve"
            } else {
                "Greta Gerwig"
            };
            let actor = if i % 3 == 0 {
                "Amy Adams"
            } else {
                "Rebecca Ferguson"
            };
            std::fs::write(
                &nfo,
                format!(
                    "<movie><title>Feature {i:02}</title><year>202{}</year><director>{director}</director><actor><name>{actor}</name><role>Lead</role></actor></movie>",
                    i % 5
                ),
            )
            .unwrap();
        }

        let cores = crate::memory_budget::host_cpu_cores();
        if cores > 1 {
            assert!(
                resolve_workers(None) >= 2,
                "multicore default must use >= 2 workers on {cores}-core host"
            );
        }
        assert_eq!(resolve_workers(Some(1)), 1);
        assert_eq!(resolve_workers(Some(19)), 19);

        let cfg = Config {
            catalog_dir: catalog_dir.clone(),
            scan: ScanOptions::default(),
            digest_content: false,
            auto_group_franchises: false,
        };

        let mut streamed_serial = Vec::new();
        let serial = operation_streaming(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "director": "Denis Villeneuve",
                "workers": 1,
            }),
            &cfg,
            None,
            &mut |ev| {
                streamed_serial.push(ev.clone());
                Ok(())
            },
        )
        .unwrap();

        let mut streamed_parallel = Vec::new();
        let parallel = operation_streaming(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "director": "Denis Villeneuve",
                "workers": 4,
            }),
            &cfg,
            None,
            &mut |ev| {
                streamed_parallel.push(ev.clone());
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(serial["workers"], 1);
        assert_eq!(parallel["workers"], 4);
        assert_eq!(serial["matched"], 9);
        assert_eq!(parallel["matched"], 9);
        assert_eq!(serial["results"], parallel["results"]);
        assert_eq!(serial["online_requested"], false);
        assert_eq!(serial["scope"], "local");
        // 9 LocalMatch events + 1 Summary event = 10 streamed events
        assert_eq!(streamed_serial.len(), 10);
        assert_eq!(streamed_parallel.len(), 10);

        // Role separation: searching actor="Denis Villeneuve" must return 0 matches.
        let role_check = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Denis Villeneuve",
                "workers": 2,
            }),
            &cfg,
        )
        .unwrap();
        assert_eq!(role_check["matched"], 0);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn operations_widget_declares_actor_director_tag_search_and_valid_digest() {
        let raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
        let doc: Value = serde_json::from_str(raw).expect("operations widget JSON");
        let declared = doc["content_digest"].as_str().expect("content_digest");
        let mut canonical = doc.clone();
        canonical.as_object_mut().unwrap().remove("content_digest");
        let computed = format!(
            "sha256:{:x}",
            Sha256::digest(serde_json::to_string(&canonical).unwrap().as_bytes())
        );
        assert_eq!(declared, computed, "operations widget content_digest mismatch");

        let control = &doc["controls"]["actor_director_tag_search"];
        let actions = control["actions"].as_array().expect("actions array");
        for action in ACTIONS {
            assert!(
                actions.iter().any(|a| a == action),
                "missing action {action} in operations.dzv3"
            );
        }
        let fields = control["fields"].as_array().expect("fields array");
        for spec in [
            "root:path",
            "actor:text",
            "director:text",
            "online:bool",
            "metadata_source:text",
            "metadata_sources:array",
            "source_url:text",
            "source_auth_header:text",
            "source_auth_token:secret",
            "clear_auth_token:bool",
            "item:path",
            "actors:array",
            "directors:array",
            "conflict_policy:text",
            "confirm_overwrite:bool",
            "stream:bool",
            "workers:uint",
            "source_workers:uint",
        ] {
            assert!(
                fields.iter().any(|f| f == spec),
                "missing field {spec} in actor_director_tag_search declaration"
            );
        }
    }

    #[test]
    fn concurrent_multi_source_fetch_preserves_order_honors_workers_and_isolates_failures() {
        use std::io::{Read as _, Write as _};
        use std::net::TcpListener;
        use std::sync::{Arc, Condvar, Mutex};

        // Verify resolve_source_workers honors explicit user counts verbatim without capping.
        let cores = crate::memory_budget::host_cpu_cores();
        if cores > 1 {
            assert!(
                resolve_source_workers(None, None) >= 2,
                "multicore default must use >= 2 source workers on {cores}-core host"
            );
        }
        assert_eq!(resolve_source_workers(Some(1), None), 1);
        assert_eq!(resolve_source_workers(Some(25), Some(2)), 25);
        assert_eq!(resolve_source_workers(None, Some(17)), 17);
        assert_eq!(resolve_source_workers(Some(3), Some(1)), 3);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let rv = Arc::new((Mutex::new((0usize, 0usize)), Condvar::new()));
        let rv_bg = rv.clone();

        let server = std::thread::spawn(move || {
            let mut handlers = Vec::new();
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let rv_conn = rv_bg.clone();
                        handlers.push(std::thread::spawn(move || {
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let mut buf = [0u8; 2048];
                            let n = stream.read(&mut buf).unwrap_or(0);
                            let req = String::from_utf8_lossy(&buf[..n]);
                            let path = req
                                .lines()
                                .next()
                                .and_then(|l| l.split_whitespace().nth(1))
                                .unwrap_or("/");
                            if path.starts_with("/fail") {
                                let resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 11\r\nConnection: close\r\n\r\nunavailable";
                                let _ = stream.write_all(resp.as_bytes());
                                return;
                            }
                            let is_barrier = path.starts_with("/barrier/");
                            if is_barrier {
                                let (lock, cvar) = &*rv_conn;
                                let mut g = lock.lock().unwrap();
                                g.0 += 1;
                                if g.0 > g.1 {
                                    g.1 = g.0;
                                }
                                cvar.notify_all();
                                let deadline = std::time::Instant::now() + Duration::from_secs(4);
                                while g.1 < 3 {
                                    let now = std::time::Instant::now();
                                    if now >= deadline {
                                        break;
                                    }
                                    let (next_g, _) =
                                        cvar.wait_timeout(g, deadline - now).unwrap();
                                    g = next_g;
                                }
                                let reached = g.1 >= 3;
                                drop(g);
                                if !reached {
                                    let resp = "HTTP/1.1 504 Gateway Timeout\r\nContent-Length: 7\r\nConnection: close\r\n\r\ntimeout";
                                    let _ = stream.write_all(resp.as_bytes());
                                    let mut g = lock.lock().unwrap();
                                    g.0 = g.0.saturating_sub(1);
                                    return;
                                }
                                // Stagger responses so source 3 arrives before source 1.
                                if path.contains("first") {
                                    std::thread::sleep(Duration::from_millis(50));
                                } else if path.contains("second") {
                                    std::thread::sleep(Duration::from_millis(20));
                                }
                            }
                            let title = if path.contains("first") {
                                "Arrival"
                            } else if path.contains("second") {
                                "Blade Runner 2049"
                            } else {
                                "Dune"
                            };
                            let body = json!({
                                "results": [{
                                    "title": title,
                                    "year": 2021,
                                    "directors": ["Denis Villeneuve"],
                                    "actors": [{"name": "Rebecca Ferguson", "role": "Lead"}]
                                }]
                            })
                            .to_string();
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            if is_barrier {
                                let (lock, _) = &*rv_conn;
                                let mut g = lock.lock().unwrap();
                                g.0 = g.0.saturating_sub(1);
                            }
                        }));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
            for h in handlers {
                let _ = h.join();
            }
        });

        let root = scratch_dir("concurrent-sources");
        let cfg = Config {
            catalog_dir: root.join(".catalog"),
            scan: ScanOptions::default(),
            digest_content: false,
            auto_group_franchises: false,
        };

        // 1. Concurrent fetch with 3 barrier sources + 1 failing source.
        let mut events = Vec::new();
        let concurrent = operation_streaming(
            &json!({
                "action": "online_search",
                "director": "Denis Villeneuve",
                "metadata_sources": [
                    format!("http://127.0.0.1:{port}/barrier/first"),
                    format!("http://127.0.0.1:{port}/fail"),
                    format!("http://127.0.0.1:{port}/barrier/second"),
                    format!("http://127.0.0.1:{port}/barrier/third")
                ],
                "source_workers": 4
            }),
            &cfg,
            None,
            &mut |ev| {
                events.push(ev.clone());
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(concurrent["online_status"], "partial");
        assert_eq!(concurrent["source_workers"], 4);
        assert_eq!(concurrent["active_source_workers"], 4);
        assert!(
            concurrent["peak_concurrent_sources"].as_u64().unwrap() >= 3,
            "expected >= 3 concurrent sources: {concurrent}"
        );
        assert_eq!(concurrent["matched"], 3);
        assert_eq!(concurrent["source_errors"].as_array().unwrap().len(), 1);
        let concurrent_titles: Vec<&str> = concurrent["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["title"].as_str().unwrap())
            .collect();
        assert_eq!(
            concurrent_titles,
            vec!["Arrival", "Blade Runner 2049", "Dune"],
            "deterministic source order must be preserved despite out-of-order HTTP responses"
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, SearchStreamEvent::OnlineMatch { .. }))
                .count(),
            3
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, SearchStreamEvent::SourceError { .. }))
                .count(),
            1
        );

        // 2. Compare serial (source_workers=1) vs concurrent (source_workers=3) on non-barrier routes:
        // results and source_errors must match identically.
        let non_barrier_sources = json!([
            format!("http://127.0.0.1:{port}/fast/first"),
            format!("http://127.0.0.1:{port}/fail"),
            format!("http://127.0.0.1:{port}/fast/second"),
            format!("http://127.0.0.1:{port}/fast/third")
        ]);
        let serial = operation(
            &json!({
                "action": "online_search",
                "director": "Denis Villeneuve",
                "metadata_sources": non_barrier_sources,
                "source_workers": 1
            }),
            &cfg,
        )
        .unwrap();
        let parallel = operation(
            &json!({
                "action": "online_search",
                "director": "Denis Villeneuve",
                "metadata_sources": non_barrier_sources,
                "source_workers": 3
            }),
            &cfg,
        )
        .unwrap();
        assert_eq!(serial["active_source_workers"], 1);
        assert_eq!(serial["peak_concurrent_sources"], 1);
        assert_eq!(parallel["active_source_workers"], 3);
        assert_eq!(serial["results"], parallel["results"]);
        assert_eq!(serial["source_errors"], parallel["source_errors"]);

        stop.store(true, Ordering::Relaxed);
        let _ = server.join();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn concurrent_metadata_fetch_accounts_aggregate_in_flight_memory_in_the_shared_budget() {
        use std::io::{Read as _, Write as _};
        use std::net::TcpListener;
        use std::sync::{Arc, Condvar, Mutex};

        // Serialize against every other test that mutates the shared budget.
        let _budget_guard = crate::memory_budget::SharedBudgetTestGuard::lock();
        let baseline = crate::memory_budget::shared_status().resident_system;
        let default_ceiling = crate::memory_budget::shared_policy().system_ceiling();

        // Each barrier source returns a ~512 KiB body of 512 records. The
        // shared ceiling holds one body plus a small margin, so the aggregate
        // draw of the concurrent workers must contend for it: every worker
        // draws from ONE shared reservation instead of each multiplying the
        // ceiling (the F1 repair).
        let body_records = 512usize;
        let body_estimate = (body_records * 1024) as u64;
        let headroom = body_estimate + body_estimate / 4;
        assert!(
            default_ceiling >= baseline + headroom,
            "host must offer enough budget headroom for the test: baseline={baseline}, ceiling={default_ceiling}"
        );
        let ceiling_total = baseline + headroom;
        let _ = crate::memory_budget::apply_shared_config(
            crate::memory_budget::BudgetConfig {
                mode: crate::memory_budget::ResourceMode::Standard,
                ceiling: crate::memory_budget::Ceiling::Bytes(ceiling_total),
                reserve: None,
            },
        );
        assert_eq!(
            crate::memory_budget::shared_policy().system_ceiling(),
            ceiling_total
        );

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let rv = Arc::new((Mutex::new((0usize, 0usize)), Condvar::new()));
        let rv_bg = rv.clone();

        let server = std::thread::spawn(move || {
            let mut handlers = Vec::new();
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let rv_conn = rv_bg.clone();
                        handlers.push(std::thread::spawn(move || {
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
                            let mut buf = [0u8; 2048];
                            let n = stream.read(&mut buf).unwrap_or(0);
                            let req = String::from_utf8_lossy(&buf[..n]);
                            let path = req
                                .lines()
                                .next()
                                .and_then(|l| l.split_whitespace().nth(1))
                                .unwrap_or("/");
                            if !path.starts_with("/barrier/") {
                                // The fast source answers immediately with a tiny body.
                                let body = json!({
                                    "results": [{
                                        "title": "Delta Film",
                                        "year": 2021,
                                        "actors": [{"name": "Amy Adams", "role": "Lead"}]
                                    }]
                                })
                                .to_string();
                                let resp = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                    body.len(),
                                    body
                                );
                                let _ = stream.write_all(resp.as_bytes());
                                return;
                            }
                            // Wait until all three barrier sources are connected so
                            // their workers read their large bodies simultaneously.
                            let (lock, cvar) = &*rv_conn;
                            let mut g = lock.lock().unwrap();
                            g.0 += 1;
                            if g.0 > g.1 {
                                g.1 = g.0;
                            }
                            cvar.notify_all();
                            let deadline = std::time::Instant::now() + Duration::from_secs(8);
                            while g.1 < 3 {
                                let now = std::time::Instant::now();
                                if now >= deadline {
                                    break;
                                }
                                let (next_g, _) = cvar.wait_timeout(g, deadline - now).unwrap();
                                g = next_g;
                            }
                            let reached = g.1 >= 3;
                            g.0 = g.0.saturating_sub(1);
                            drop(g);
                            if !reached {
                                let resp = "HTTP/1.1 504 Gateway Timeout\r\nContent-Length: 7\r\nConnection: close\r\n\r\ntimeout";
                                let _ = stream.write_all(resp.as_bytes());
                                return;
                            }
                            let results: Vec<Value> = (0..body_records)
                                .map(|i| {
                                    json!({
                                        "title": format!("Barrier Film {i:04}"),
                                        "year": 2021,
                                        "actors": [{"name": "Amy Adams", "role": "Lead"}],
                                        "plot": "x".repeat(900),
                                    })
                                })
                                .collect();
                            let body = json!({"results": results}).to_string();
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = stream.write_all(resp.as_bytes());
                        }));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
            for h in handlers {
                let _ = h.join();
            }
        });

        let make_task = |name: &str, route: &str| MetadataFetchTask {
            source: MetadataSource {
                name: name.to_owned(),
                url_template: format!("http://127.0.0.1:{port}{route}"),
                format: "json".to_owned(),
                auth_header: None,
                has_auth_token: false,
                auth_token_ref: None,
                auth_token: None,
                timeout_ms: Some(15_000),
                enabled: true,
            },
            url: format!("http://127.0.0.1:{port}{route}"),
            timeout: Duration::from_secs(15),
        };
        let tasks = vec![
            make_task("alpha", "/barrier/alpha"),
            make_task("beta", "/barrier/beta"),
            make_task("gamma", "/barrier/gamma"),
            make_task("delta", "/fast/delta"),
        ];

        let mut delivered = 0usize;
        let mut errors: Vec<(String, String)> = Vec::new();
        let stats = fetch_multiple_sources_concurrent(&tasks, 4, None, &mut |ev| {
            match ev {
                ConcurrentFetchEvent::Record { .. } => {
                    delivered += 1;
                    Ok(())
                }
                ConcurrentFetchEvent::SourceError {
                    source_name, error, ..
                } => {
                    errors.push((source_name, error));
                    Ok(())
                }
            }
        })
        .unwrap();

        stop.store(true, Ordering::Relaxed);
        let _ = server.join();

        // The explicit worker count is honored verbatim; the budget never caps
        // it, and the barrier still observes the sources running concurrently.
        assert_eq!(stats.total_sources, 4);
        assert_eq!(stats.worker_count, 4, "stats: {stats:?}");
        assert!(
            stats.peak_in_flight >= 3,
            "concurrency must be preserved under the shared budget: {stats:?}"
        );
        assert_eq!(stats.records_fetched, delivered);
        assert!(
            stats.failed_sources >= 2,
            "the aggregate budget must force contention among concurrent workers: {stats:?}"
        );
        assert!(stats.records_fetched >= 1);
        assert_eq!(errors.len(), stats.failed_sources);
        for (source_name, err) in &errors {
            assert!(
                err.contains("resident memory"),
                "source {source_name} must fail with a truthful aggregate budget error: {err}"
            );
        }

        // The single aggregate reservation is fully released when the run ends.
        let status = crate::memory_budget::shared_status();
        assert_eq!(
            status.resident_system, baseline,
            "the aggregate reservation must be fully released when the run ends"
        );
        assert!(
            !status
                .modules
                .iter()
                .any(|m| m.name.starts_with("actor-director-metadata-fetch")),
            "no aggregate reservation module may remain: {:?}",
            status.modules.iter().map(|m| &m.name).collect::<Vec<_>>()
        );
    }

    #[test]
    fn online_status_reports_partial_when_only_some_sources_fail_and_error_when_all_fail() {
        use std::io::{Read as _, Write as _};
        use std::net::TcpListener;
        use std::sync::Arc;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();

        let server = std::thread::spawn(move || {
            let mut handlers = Vec::new();
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        handlers.push(std::thread::spawn(move || {
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let mut buf = [0u8; 2048];
                            let n = stream.read(&mut buf).unwrap_or(0);
                            let req = String::from_utf8_lossy(&buf[..n]);
                            let path = req
                                .lines()
                                .next()
                                .and_then(|l| l.split_whitespace().nth(1))
                                .unwrap_or("/");
                            let resp = if path.starts_with("/good") {
                                let body = json!({
                                    "results": [{
                                        "title": "Unrelated Film",
                                        "year": 2020,
                                        "actors": [{"name": "Amy Adams", "role": "Lead"}]
                                    }]
                                })
                                .to_string();
                                format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                    body.len(),
                                    body
                                )
                            } else {
                                "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 11\r\nConnection: close\r\n\r\nunavailable".to_owned()
                            };
                            let _ = stream.write_all(resp.as_bytes());
                        }));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
            for h in handlers {
                let _ = h.join();
            }
        });

        let root = scratch_dir("online-status");
        let cfg = Config {
            catalog_dir: root.join(".catalog"),
            scan: ScanOptions::default(),
            digest_content: false,
            auto_group_franchises: false,
        };
        let good = format!("http://127.0.0.1:{port}/good/catalog");
        let bad_one = format!("http://127.0.0.1:{port}/bad/one");
        let bad_two = format!("http://127.0.0.1:{port}/bad/two");

        // search: one source succeeds with zero matches, one fails -> partial,
        // never "queried" (which would hide the failure) and never "error".
        // The request must ask for online explicitly: `library.credits.online_enabled`
        // defaults to false, so without `online: true` the run stays "disabled".
        let mixed = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Nobody Here",
                "online": true,
                "metadata_sources": [good.clone(), bad_one.clone()],
                "source_workers": 2,
            }),
            &cfg,
        )
        .unwrap();
        assert_eq!(mixed["online_status"], "partial");
        assert_eq!(mixed["online_matched"], 0);
        assert_eq!(mixed["source_errors"].as_array().unwrap().len(), 1);

        // search: every source fails with zero matches -> error.
        let all_bad = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Nobody Here",
                "online": true,
                "metadata_sources": [bad_one.clone(), bad_two.clone()],
                "source_workers": 2,
            }),
            &cfg,
        )
        .unwrap();
        assert_eq!(all_bad["online_status"], "error");
        assert_eq!(all_bad["online_matched"], 0);
        assert_eq!(all_bad["source_errors"].as_array().unwrap().len(), 2);

        // online_search: every source fails -> truthful scoped error.
        let online_all_bad = operation(
            &json!({
                "action": "online_search",
                "actor": "Nobody Here",
                "metadata_sources": [bad_one.clone()],
                "source_workers": 1,
            }),
            &cfg,
        );
        assert!(
            online_all_bad.is_err(),
            "all-failed online_search must return an error: {online_all_bad:?}"
        );

        // online_search: zero matches with one failing source -> partial.
        let online_mixed = operation(
            &json!({
                "action": "online_search",
                "actor": "Nobody Here",
                "metadata_sources": [good.clone(), bad_two.clone()],
                "source_workers": 2,
            }),
            &cfg,
        )
        .unwrap();
        assert_eq!(online_mixed["online_status"], "partial");
        assert_eq!(online_mixed["matched"], 0);
        assert_eq!(online_mixed["source_errors"].as_array().unwrap().len(), 1);

        stop.store(true, Ordering::Relaxed);
        let _ = server.join();
        let _ = std::fs::remove_dir_all(&root);
    }
}
