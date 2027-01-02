//! Pure-Rust core for actor and director tag search, configurable online
//! metadata sources, streaming result parsing, and conflict-safe credit
//! application that never overwrites existing user edits silently.
//!
//! No third-party runtime dependencies and no external subprocesses. Network
//! requests happen only when explicitly requested by the caller against a
//! user-configured metadata source, using the product's own HTTP/1.1 and
//! verified TLS transport without client-identifying User-Agent headers.

use base64::Engine as _;
use crate::memory_budget::BudgetLease;
use disc_os_ffi::pure_tls::{open_chacha20_poly1305, random_bytes, seal_chacha20_poly1305};
use disc_os_ffi::tls_http::TlsStream;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub type R<T> = Result<T, String>;

/// Operation identifier registered in the settings registry, CLI, RPC and UI.
pub const NAME: &str = "actor_director_tag_search";

/// Every action the operation accepts.
pub const ACTIONS: &[&str] = &[
    "search",
    "online_search",
    "apply_credits",
    "edit_credits",
    "list_edits",
    "clear_edits",
    "sources",
    "index",
    "reindex",
];

/// Credit role filter choices.
pub const ROLES: &[&str] = &["any", "actor", "director"];

/// Name matching strategies.
pub const MATCH_MODES: &[&str] = &["contains", "exact", "words"];

/// Conflict-handling policies when applying online credits to an item.
pub const CONFLICT_POLICIES: &[&str] = &[
    "preserve_user_edits",
    "merge_missing",
    "overwrite_confirmed",
];

/// Supported payload formats for configurable online metadata sources.
pub const SOURCE_FORMATS: &[&str] = &["auto", "json", "ndjson", "xml_nfo"];

/// Sort fields supported for actor/director search results.
pub const SORT_FIELDS: &[&str] = &["title", "year", "path", "source", "match_score"];

/// Default network timeout for optional online metadata searches, in ms.
pub const DEFAULT_TIMEOUT_MS: u64 = 15_000;

/// File name of the durable per-catalog credit-edits store.
pub const CREDITS_STORE_FILE: &str = "actor-director-credits.json";

/// Operation defaults that may be persisted under the `actor_director_tag_search`
/// settings key (paths, item selections and secrets are never persisted here).
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "online",
    "role",
    "match_mode",
    "conflict_policy",
    "include_nfo",
    "write_nfo",
    "timeout_ms",
    "workers",
    "source_workers",
    "metadata_source",
];

/// One credited actor (with an optional character/role name).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreditEntry {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
}

/// Directory under the product data folder holding protected credential files.
pub const METADATA_SECRETS_DIR: &str = "secrets";

/// Owner-only encryption key file for protected metadata credentials.
pub const METADATA_CREDENTIALS_KEY_FILE: &str = "metadata_credentials.key";

/// Authenticated-encrypted vault storing metadata source credentials.
pub const METADATA_CREDENTIALS_VAULT_FILE: &str = "metadata_credentials.vault";

/// Lock file serializing reads, migrations, and updates to the credential vault.
pub const METADATA_CREDENTIALS_LOCK_FILE: &str = "metadata_credentials.lock";

const METADATA_CREDENTIALS_AAD: &[u8] = b"disc-library:metadata-credentials";
const METADATA_CREDENTIALS_CIPHER: &str = "chacha20-poly1305";

/// In-memory credential wrapper that never prints its plaintext value in Debug
/// output and wipes its heap bytes when dropped.
#[derive(Clone, PartialEq, Eq)]
pub struct ProtectedCredential(Vec<u8>);

impl ProtectedCredential {
    pub fn new(value: impl AsRef<str>) -> Self {
        Self(value.as_ref().as_bytes().to_vec())
    }

    pub fn expose(&self) -> &str {
        std::str::from_utf8(&self.0).unwrap_or("")
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Debug for ProtectedCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[redacted]")
    }
}

impl Drop for ProtectedCredential {
    fn drop(&mut self) {
        for byte in &mut self.0 {
            *byte = 0;
        }
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
        self.0.clear();
        self.0.shrink_to_fit();
    }
}

/// Replace any occurrence of a non-empty secret inside `text` with `[redacted]`.
pub fn redact_credential_text(text: &str, secrets: &[&str]) -> String {
    let mut out = text.to_owned();
    for secret in secrets {
        if !secret.is_empty() {
            out = out.replace(secret, "[redacted]");
        }
    }
    out
}

/// Canonical non-secret vault reference key for a metadata source name.
pub fn metadata_source_secret_ref(name: &str) -> String {
    format!("metadata_source:{}", name.trim().to_ascii_lowercase())
}

fn is_false(flag: &bool) -> bool {
    !*flag
}

/// One user-configured online metadata source.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetadataSource {
    pub name: String,
    pub url_template: String,
    #[serde(default = "default_source_format")]
    pub format: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_header: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub has_auth_token: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_token_ref: Option<String>,
    /// Runtime-only hydrated credential; never serialized to settings, RPC, or logs.
    #[serde(skip)]
    pub auth_token: Option<ProtectedCredential>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl fmt::Debug for MetadataSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetadataSource")
            .field("name", &self.name)
            .field("url_template", &self.url_template)
            .field("format", &self.format)
            .field("auth_header", &self.auth_header)
            .field("has_auth_token", &self.has_credential())
            .field("auth_token_ref", &self.auth_token_ref)
            .field(
                "auth_token",
                &self.auth_token.as_ref().map(|_| "[redacted]"),
            )
            .field("timeout_ms", &self.timeout_ms)
            .field("enabled", &self.enabled)
            .finish()
    }
}

fn default_source_format() -> String {
    "auto".to_owned()
}

fn default_true() -> bool {
    true
}

impl MetadataSource {
    /// Vault key identifying this source's protected credential.
    pub fn secret_ref_key(&self) -> String {
        self.auth_token_ref
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| metadata_source_secret_ref(&self.name))
    }

    /// Whether a credential is stored or hydrated for this source.
    pub fn has_credential(&self) -> bool {
        self.has_auth_token
            || self
                .auth_token
                .as_ref()
                .is_some_and(|t| !t.expose().trim().is_empty())
    }

    /// Public view safe for UI and reports: indicates whether a protected auth
    /// token is configured without exposing the token value.
    pub fn public_json(&self) -> Value {
        json!({
            "name": self.name,
            "url_template": self.url_template,
            "format": self.format,
            "auth_header": self.auth_header,
            "has_auth_token": self.has_credential(),
            "auth_token_ref": self.auth_token_ref,
            "timeout_ms": self.timeout_ms.unwrap_or(DEFAULT_TIMEOUT_MS),
            "enabled": self.enabled,
        })
    }
}

/// One title and its actor/director credits returned by an online source.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OnlineTitleRecord {
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_id: Option<String>,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub year: Option<i64>,
    #[serde(default = "default_media_format")]
    pub format: String,
    #[serde(default)]
    pub actors: Vec<CreditEntry>,
    #[serde(default)]
    pub directors: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub genre: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plot: Option<String>,
}

fn default_media_format() -> String {
    "movie".to_owned()
}

impl OnlineTitleRecord {
    pub fn actor_names(&self) -> Vec<String> {
        dedupe_names(
            &self
                .actors
                .iter()
                .map(|entry| entry.name.clone())
                .collect::<Vec<_>>(),
        )
    }

    pub fn to_json(&self, matching_local_paths: &[String]) -> Value {
        json!({
            "origin": "online",
            "source": self.source,
            "external_id": self.external_id,
            "title": self.title,
            "year": self.year,
            "format": self.format,
            "actors": self.actor_names(),
            "actor_credits": self.actors,
            "directors": self.directors,
            "genre": self.genre,
            "plot": self.plot,
            "matching_local_paths": matching_local_paths,
        })
    }
}

/// Persisted credit overrides and user-edit provenance for one library item.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreditEditRecord {
    pub path: String,
    #[serde(default)]
    pub actors: Vec<String>,
    #[serde(default)]
    pub directors: Vec<String>,
    #[serde(default)]
    pub actor_roles: BTreeMap<String, String>,
    #[serde(default)]
    pub user_edited_actors: bool,
    #[serde(default)]
    pub user_edited_directors: bool,
    #[serde(default)]
    pub actors_source: String,
    #[serde(default)]
    pub directors_source: String,
    #[serde(default)]
    pub updated_ns: u64,
}

impl CreditEditRecord {
    pub fn to_json(&self) -> Value {
        json!({
            "path": self.path,
            "actors": self.actors,
            "directors": self.directors,
            "actor_roles": self.actor_roles,
            "user_edited_actors": self.user_edited_actors,
            "user_edited_directors": self.user_edited_directors,
            "actors_source": self.actors_source,
            "directors_source": self.directors_source,
            "updated_ns": self.updated_ns,
        })
    }
}

/// One detected conflict when applying online credits to an item with existing
/// user edits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreditConflict {
    pub field: String,
    pub existing: Vec<String>,
    pub proposed: Vec<String>,
    pub reason: String,
}

/// Planned outcome of applying selected online credits (or direct user edits)
/// to a library item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreditApplyOutcome {
    pub record: CreditEditRecord,
    pub applied_actors: Vec<String>,
    pub applied_directors: Vec<String>,
    pub preserved_actors: Vec<String>,
    pub preserved_directors: Vec<String>,
    pub conflicts: Vec<CreditConflict>,
    pub overwritten_user_edits: bool,
    pub requires_confirmation: bool,
    pub changed: bool,
}

/// One incremental event emitted while streaming search results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum SearchStreamEvent {
    LocalMatch { item: Value },
    OnlineMatch { item: Value },
    SourceError { source: String, error: String },
    Summary { payload: Value },
}

/// Durable per-catalog store of user credit edits and applied online credits.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CreditsStore {
    #[serde(default)]
    pub items: BTreeMap<String, CreditEditRecord>,
}

impl CreditsStore {
    pub fn load(path: &Path) -> R<Self> {
        if !path.is_file() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("{NAME}: reading {}: {e}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("{NAME}: parsing {}: {e}", path.display()))
    }

    pub fn save_atomic(&self, path: &Path) -> R<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("{NAME}: creating {}: {e}", parent.display()))?;
        }
        let encoded = serde_json::to_string_pretty(self)
            .map_err(|e| format!("{NAME}: serializing credits store: {e}"))?;
        let tmp = path.with_file_name(format!(
            ".{}.tmp-{}-{}",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("credits"),
            std::process::id(),
            now_ns()
        ));
        std::fs::write(&tmp, encoded.as_bytes())
            .map_err(|e| format!("{NAME}: writing {}: {e}", tmp.display()))?;
        if let Err(error) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("{NAME}: replacing {}: {error}", path.display()));
        }
        Ok(())
    }
}

pub fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

/// Normalize whitespace and deduplicate names case-insensitively while
/// preserving first-seen display spelling and order.
pub fn dedupe_names(names: &[String]) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for raw in names {
        let cleaned = raw
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if cleaned.is_empty() {
            continue;
        }
        let key = cleaned.to_lowercase();
        if seen.insert(key) {
            out.push(cleaned);
        }
    }
    out
}

/// Split a delimited credit string (commas, semicolons, slashes, pipes,
/// newlines) into individual names, preserving full names without truncation.
pub fn split_credit_names(raw: &str) -> Vec<String> {
    let parts: Vec<String> = raw
        .split([',', ';', '/', '|', '\n', '\r'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    dedupe_names(&parts)
}

/// Case-insensitive match of one candidate credit name against one query needle.
pub fn name_matches(candidate: &str, needle: &str, match_mode: &str) -> bool {
    let cand = candidate
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let query = needle
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    if query.is_empty() {
        return true;
    }
    match match_mode {
        "exact" => cand == query,
        "words" => query.split_whitespace().all(|word| {
            cand.split(|c: char| !c.is_alphanumeric())
                .any(|token| token == word)
        }),
        _ => query.split_whitespace().all(|word| cand.contains(word)),
    }
}

/// Normalize a title for cross-referencing online results with local library
/// items, stripping trailing parenthesized or bracketed 4-digit release years
/// such as `"Dune (2021)"` so untagged files still match `"Dune"`.
pub fn normalize_title_key(title: &str) -> String {
    let mut trimmed = title.trim();
    loop {
        let before = trimmed;
        if let Some(prefix) = trimmed.strip_suffix(')') {
            if let Some((head, inner)) = prefix.rsplit_once('(') {
                let year = inner.trim();
                if year.len() == 4 && year.bytes().all(|b| b.is_ascii_digit()) {
                    trimmed = head.trim_end();
                }
            }
        } else if let Some(prefix) = trimmed.strip_suffix(']') {
            if let Some((head, inner)) = prefix.rsplit_once('[') {
                let year = inner.trim();
                if year.len() == 4 && year.bytes().all(|b| b.is_ascii_digit()) {
                    trimmed = head.trim_end();
                }
            }
        }
        if trimmed == before {
            break;
        }
    }
    trimmed
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}

pub fn validate_role(value: &str) -> R<&'static str> {
    let lower = value.trim().to_ascii_lowercase();
    ROLES
        .iter()
        .copied()
        .find(|choice| *choice == lower)
        .ok_or_else(|| {
            format!(
                "{NAME}: unknown role {value:?}; use {}",
                ROLES.join(", ")
            )
        })
}

pub fn validate_match_mode(value: &str) -> R<&'static str> {
    let lower = value.trim().to_ascii_lowercase();
    MATCH_MODES
        .iter()
        .copied()
        .find(|choice| *choice == lower)
        .ok_or_else(|| {
            format!(
                "{NAME}: unknown match_mode {value:?}; use {}",
                MATCH_MODES.join(", ")
            )
        })
}

pub fn validate_conflict_policy(value: &str) -> R<&'static str> {
    let lower = value.trim().to_ascii_lowercase();
    CONFLICT_POLICIES
        .iter()
        .copied()
        .find(|choice| *choice == lower)
        .ok_or_else(|| {
            format!(
                "{NAME}: unknown conflict_policy {value:?}; use {}",
                CONFLICT_POLICIES.join(", ")
            )
        })
}

pub fn validate_source_format(value: &str) -> R<&'static str> {
    let lower = value.trim().to_ascii_lowercase();
    SOURCE_FORMATS
        .iter()
        .copied()
        .find(|choice| *choice == lower)
        .ok_or_else(|| {
            format!(
                "{NAME}: unknown source_format {value:?}; use {}",
                SOURCE_FORMATS.join(", ")
            )
        })
}

/// Validate a configured metadata source URL or local feed path.
pub fn validate_source_url(raw: &str) -> R<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{NAME}: metadata source URL cannot be empty"));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(format!(
            "{NAME}: metadata source URL cannot contain control characters"
        ));
    }
    if let Some(rest) = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
    {
        let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
        if authority.is_empty() || authority.contains('@') {
            return Err(format!(
                "{NAME}: metadata source URL {trimmed:?} must specify a valid host"
            ));
        }
        return Ok(());
    }
    if let Some(rest) = trimmed.strip_prefix("file://") {
        if rest.is_empty() {
            return Err(format!(
                "{NAME}: file:// metadata source URL must include a path"
            ));
        }
        return Ok(());
    }
    // Reject unknown schemes such as javascript:, data:, ftp:, etc.
    if let Some((scheme, _)) = trimmed.split_once("://") {
        return Err(format!(
            "{NAME}: unsupported metadata source scheme {scheme:?}; use http://, https://, file://, or a local file path"
        ));
    }
    if trimmed
        .split_once(':')
        .is_some_and(|(prefix, rest)| {
            prefix.len() > 1
                && prefix.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-')
                && !rest.starts_with('\\')
        })
    {
        return Err(format!(
            "{NAME}: unsupported metadata source URL {trimmed:?}; use http://, https://, file://, or a local file path"
        ));
    }
    Ok(())
}

/// Validate and decode `library.credits.sources_json` in strict mode.
///
/// Accepts an empty string (no configured sources), a JSON array of source
/// objects, or a JSON object mapping source names to source objects.
/// Plaintext `auth_token` / `source_auth_token` fields are refused so raw
/// credentials are never persisted in `studio.json`.
pub fn validate_sources_json(raw: &str) -> R<Vec<MetadataSource>> {
    let (sources, _, _) = parse_sources_json_inner(raw, false)?;
    Ok(sources)
}

/// Parse `library.credits.sources_json` while allowing legacy plaintext
/// `auth_token` / `source_auth_token` entries so existing saved credentials
/// can be migrated losslessly into the encrypted credential store.
///
/// Returns `(sanitized_sources, extracted_tokens_by_ref, had_legacy_plaintext_field)`.
pub fn parse_sources_json_for_migration(
    raw: &str,
) -> R<(Vec<MetadataSource>, BTreeMap<String, String>, bool)> {
    parse_sources_json_inner(raw, true)
}

/// Quick check whether a raw `library.credits.sources_json` string contains
/// legacy plaintext `auth_token` or `source_auth_token` keys.
pub fn has_legacy_plaintext_tokens(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let Ok(parsed) = serde_json::from_str::<Value>(trimmed) else {
        return false;
    };
    let entry_has_token = |v: &Value| {
        v.as_object().is_some_and(|obj| {
            obj.contains_key("auth_token") || obj.contains_key("source_auth_token")
        })
    };
    match &parsed {
        Value::Array(items) => items.iter().any(entry_has_token),
        Value::Object(map) => map.values().any(entry_has_token),
        _ => false,
    }
}

/// Defense-in-depth sanitizer for `library.credits.sources_json` text before
/// returning it through CLI `--settings-get`, `--settings-describe`, MCP
/// `settings_get` / `settings_set`, JSON-RPC `settings.*`, or the Settings UI.
pub fn sanitize_sources_json(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let Ok(mut parsed) = serde_json::from_str::<Value>(trimmed) else {
        return raw.to_owned();
    };
    let mut changed = false;
    let sanitize_entry = |entry: &mut Value, fallback_name: Option<&str>, changed: &mut bool| {
        if let Some(obj) = entry.as_object_mut() {
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .or(fallback_name)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let mut found_non_empty = false;
            for secret_key in ["auth_token", "source_auth_token"] {
                if let Some(removed) = obj.remove(secret_key) {
                    *changed = true;
                    if removed.as_str().is_some_and(|s| !s.is_empty()) {
                        found_non_empty = true;
                    }
                }
            }
            if found_non_empty {
                obj.insert("has_auth_token".into(), Value::Bool(true));
                if !obj
                    .get("auth_token_ref")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty())
                {
                    if let Some(name) = name {
                        obj.insert(
                            "auth_token_ref".into(),
                            Value::String(metadata_source_secret_ref(&name)),
                        );
                    }
                }
            }
        }
    };
    match &mut parsed {
        Value::Array(items) => {
            for item in items {
                sanitize_entry(item, None, &mut changed);
            }
        }
        Value::Object(map) => {
            let keys: Vec<String> = map.keys().cloned().collect();
            for key in keys {
                if let Some(item) = map.get_mut(&key) {
                    sanitize_entry(item, Some(&key), &mut changed);
                }
            }
        }
        _ => {}
    }
    if changed {
        parsed.to_string()
    } else {
        raw.to_owned()
    }
}

/// Encode configured metadata sources into `library.credits.sources_json`.
/// Never serializes in-memory `auth_token` values.
pub fn encode_sources_json(sources: &[MetadataSource]) -> R<String> {
    if sources.is_empty() {
        return Ok(String::new());
    }
    serde_json::to_string(sources)
        .map_err(|e| format!("{NAME}: encoding metadata sources: {e}"))
}

fn parse_sources_json_inner(
    raw: &str,
    allow_plaintext_tokens: bool,
) -> R<(Vec<MetadataSource>, BTreeMap<String, String>, bool)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok((Vec::new(), BTreeMap::new(), false));
    }
    let parsed: Value = serde_json::from_str(trimmed)
        .map_err(|e| format!("library.credits.sources_json is not valid JSON: {e}"))?;
    let mut out = Vec::new();
    let mut extracted_tokens = BTreeMap::new();
    let mut had_plaintext = false;
    let mut seen_names: HashSet<String> = HashSet::new();
    let parse_one = |fallback_name: Option<&str>,
                     entry: &Value,
                     extracted_tokens: &mut BTreeMap<String, String>,
                     had_plaintext: &mut bool|
     -> R<MetadataSource> {
        let obj = entry
            .as_object()
            .ok_or("Each configured metadata source must be a JSON object")?;
        for key in obj.keys() {
            if matches!(key.as_str(), "auth_token" | "source_auth_token") {
                if !allow_plaintext_tokens {
                    return Err(
                        "library.credits.sources_json must not store plaintext auth_token; use actor_director_tag_search action 'sources' to store credentials in the protected credential store"
                            .to_owned(),
                    );
                }
                continue;
            }
            if !matches!(
                key.as_str(),
                "name"
                    | "url_template"
                    | "url"
                    | "format"
                    | "auth_header"
                    | "has_auth_token"
                    | "auth_token_ref"
                    | "timeout_ms"
                    | "enabled"
            ) {
                return Err(format!(
                    "Unknown metadata source field {key:?}; expected name, url_template, format, auth_header, has_auth_token, auth_token_ref, timeout_ms, enabled"
                ));
            }
        }
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .or(fallback_name)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Each configured metadata source needs a non-empty name")?
            .to_owned();
        if name.chars().any(char::is_control) {
            return Err(format!(
                "Metadata source name {name:?} contains control characters"
            ));
        }
        let url_template = obj
            .get("url_template")
            .or_else(|| obj.get("url"))
            .and_then(Value::as_str)
            .map(str::trim)
            .ok_or_else(|| format!("Metadata source {name:?} requires a url_template"))?
            .to_owned();
        validate_source_url(&url_template)?;
        let format = match obj.get("format") {
            None | Some(Value::Null) => "auto".to_owned(),
            Some(Value::String(s)) => validate_source_format(s)?.to_owned(),
            Some(_) => return Err(format!("Metadata source {name:?} format must be text")),
        };
        let auth_header = match obj.get("auth_header") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let s = s.trim();
                if s.is_empty() {
                    None
                } else if s
                    .chars()
                    .any(|c| c.is_control() || c == ':' || c.is_whitespace())
                {
                    return Err(format!("Metadata source {name:?} auth_header is invalid"));
                } else {
                    Some(s.to_owned())
                }
            }
            Some(_) => return Err(format!("Metadata source {name:?} auth_header must be text")),
        };
        let mut has_auth_token = match obj.get("has_auth_token") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(flag)) => *flag,
            Some(_) => {
                return Err(format!(
                    "Metadata source {name:?} has_auth_token must be boolean"
                ))
            }
        };
        let mut auth_token_ref = match obj.get("auth_token_ref") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    None
                } else if trimmed.chars().any(char::is_control) {
                    return Err(format!(
                        "Metadata source {name:?} auth_token_ref cannot contain control characters"
                    ));
                } else {
                    Some(trimmed.to_owned())
                }
            }
            Some(_) => {
                return Err(format!(
                    "Metadata source {name:?} auth_token_ref must be text"
                ))
            }
        };
        if allow_plaintext_tokens {
            let legacy_val = obj
                .get("auth_token")
                .or_else(|| obj.get("source_auth_token"));
            if let Some(val) = legacy_val {
                *had_plaintext = true;
                match val {
                    Value::Null => {}
                    Value::String(s) => {
                        if s.chars().any(char::is_control) {
                            return Err(format!(
                                "Metadata source {name:?} auth_token cannot contain control characters"
                            ));
                        }
                        if !s.is_empty() {
                            let ref_key = auth_token_ref
                                .clone()
                                .unwrap_or_else(|| metadata_source_secret_ref(&name));
                            extracted_tokens.insert(ref_key.clone(), s.clone());
                            auth_token_ref = Some(ref_key);
                            has_auth_token = true;
                        }
                    }
                    _ => {
                        return Err(format!(
                            "Metadata source {name:?} auth_token must be text"
                        ))
                    }
                }
            }
        }
        if has_auth_token && auth_token_ref.is_none() {
            auth_token_ref = Some(metadata_source_secret_ref(&name));
        }
        let timeout_ms = match obj.get("timeout_ms") {
            None | Some(Value::Null) => None,
            Some(Value::Number(n)) => {
                let ms = n
                    .as_u64()
                    .filter(|v| *v > 0)
                    .ok_or_else(|| format!("Metadata source {name:?} timeout_ms must be > 0"))?;
                Some(ms)
            }
            Some(_) => {
                return Err(format!(
                    "Metadata source {name:?} timeout_ms must be a positive integer"
                ))
            }
        };
        let enabled = match obj.get("enabled") {
            None | Some(Value::Null) => true,
            Some(Value::Bool(flag)) => *flag,
            Some(_) => return Err(format!("Metadata source {name:?} enabled must be boolean")),
        };
        Ok(MetadataSource {
            name,
            url_template,
            format,
            auth_header,
            has_auth_token,
            auth_token_ref,
            auth_token: None,
            timeout_ms,
            enabled,
        })
    };

    match &parsed {
        Value::Array(items) => {
            for entry in items {
                let src = parse_one(None, entry, &mut extracted_tokens, &mut had_plaintext)?;
                if !seen_names.insert(src.name.to_ascii_lowercase()) {
                    return Err(format!(
                        "Duplicate metadata source name {:?} in library.credits.sources_json",
                        src.name
                    ));
                }
                out.push(src);
            }
        }
        Value::Object(map) => {
            for (name, entry) in map {
                let src = parse_one(Some(name), entry, &mut extracted_tokens, &mut had_plaintext)?;
                if !seen_names.insert(src.name.to_ascii_lowercase()) {
                    return Err(format!(
                        "Duplicate metadata source name {:?} in library.credits.sources_json",
                        src.name
                    ));
                }
                out.push(src);
            }
        }
        _ => {
            return Err(
                "library.credits.sources_json must be a JSON array or object of metadata sources"
                    .into(),
            )
        }
    }
    Ok((out, extracted_tokens, had_plaintext))
}

/// Directory storing encrypted metadata credentials inside `data_dir`.
pub fn metadata_secrets_dir(data_dir: &Path) -> PathBuf {
    data_dir.join(METADATA_SECRETS_DIR)
}

/// Path to the owner-only master key for metadata credentials.
pub fn metadata_credentials_key_path(data_dir: &Path) -> PathBuf {
    metadata_secrets_dir(data_dir).join(METADATA_CREDENTIALS_KEY_FILE)
}

/// Path to the encrypted metadata credentials vault file.
pub fn metadata_credentials_vault_path(data_dir: &Path) -> PathBuf {
    metadata_secrets_dir(data_dir).join(METADATA_CREDENTIALS_VAULT_FILE)
}

fn reject_symlink(path: &Path) -> R<()> {
    if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err(format!(
            "{NAME}: refusing symbolic link in credential store: {}",
            path.display()
        ));
    }
    Ok(())
}

fn ensure_secrets_dir(data_dir: &Path) -> R<PathBuf> {
    let dir = metadata_secrets_dir(data_dir);
    reject_symlink(&dir)?;
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("{NAME}: creating credential store directory: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
    }
    Ok(dir)
}

fn write_owner_only_atomic(dir: &Path, path: &Path, payload: &[u8]) -> R<()> {
    reject_symlink(path)?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("credentials");
    let tmp = dir.join(format!(
        ".{file_name}.tmp-{}-{}",
        std::process::id(),
        now_ns()
    ));
    reject_symlink(&tmp)?;
    let mut opts = File::options();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&tmp)
        .map_err(|e| format!("{NAME}: creating credential temp file: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    if let Err(e) = file.write_all(payload).and_then(|_| file.sync_all()) {
        drop(file);
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{NAME}: writing credential store: {e}"));
    }
    drop(file);
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{NAME}: committing credential store: {e}"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

/// Acquire an exclusive file lock protecting reads, migrations, and writes of
/// the metadata credential vault. Never conflicts with `studio.lock`.
pub fn lock_metadata_credentials(data_dir: &Path) -> R<File> {
    let dir = ensure_secrets_dir(data_dir)?;
    let lock_path = dir.join(METADATA_CREDENTIALS_LOCK_FILE);
    reject_symlink(&lock_path)?;
    let mut opts = File::options();
    opts.create(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts
        .open(&lock_path)
        .map_err(|e| format!("{NAME}: opening credential store lock: {e}"))?;
    file.lock()
        .map_err(|e| format!("{NAME}: locking credential store: {e}"))?;
    Ok(file)
}

fn load_master_key(data_dir: &Path, create_if_missing: bool) -> R<Option<[u8; 32]>> {
    let dir = metadata_secrets_dir(data_dir);
    let key_path = metadata_credentials_key_path(data_dir);
    reject_symlink(&dir)?;
    reject_symlink(&key_path)?;
    match std::fs::read(&key_path) {
        Ok(raw) => {
            #[cfg(windows)]
            let plain = disc_os_ffi::platform_win::dpapi_unprotect(&raw)
                .map_err(|e| format!("{NAME}: unprotecting credential key: {e}"))?;
            #[cfg(not(windows))]
            let plain = raw;
            let key: [u8; 32] = plain.try_into().map_err(|_| {
                format!("{NAME}: stored metadata credential key has invalid length")
            })?;
            Ok(Some(key))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if !create_if_missing {
                return Ok(None);
            }
            let dir = ensure_secrets_dir(data_dir)?;
            let mut key = [0u8; 32];
            random_bytes(&mut key)
                .map_err(|e| format!("{NAME}: generating credential key: {e}"))?;
            #[cfg(windows)]
            let encoded = disc_os_ffi::platform_win::dpapi_protect(&key)
                .map_err(|e| format!("{NAME}: protecting credential key: {e}"))?;
            #[cfg(not(windows))]
            let encoded = key.to_vec();
            write_owner_only_atomic(&dir, &key_path, &encoded)?;
            Ok(Some(key))
        }
        Err(e) => Err(format!("{NAME}: reading credential key: {e}")),
    }
}

/// Load and decrypt all protected metadata source credentials from the
/// authenticated vault in `data_dir/secrets/metadata_credentials.vault`.
pub fn load_metadata_credentials(data_dir: &Path) -> R<BTreeMap<String, String>> {
    let dir = metadata_secrets_dir(data_dir);
    let vault_path = metadata_credentials_vault_path(data_dir);
    reject_symlink(&dir)?;
    reject_symlink(&vault_path)?;
    let raw = match std::fs::read(&vault_path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(e) => return Err(format!("{NAME}: reading credential vault: {e}")),
    };
    if raw.is_empty() {
        return Ok(BTreeMap::new());
    }
    let key = load_master_key(data_dir, false)?.ok_or_else(|| {
        format!("{NAME}: stored metadata credentials cannot be decrypted because the credential key is missing")
    })?;
    let envelope: Value = serde_json::from_slice(&raw).map_err(|_| {
        format!("{NAME}: stored metadata credential vault is corrupted")
    })?;
    let cipher = envelope
        .get("cipher")
        .and_then(Value::as_str)
        .unwrap_or("");
    if cipher != METADATA_CREDENTIALS_CIPHER {
        return Err(format!(
            "{NAME}: stored metadata credential vault uses unsupported cipher"
        ));
    }
    let nonce_b64 = envelope
        .get("nonce")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{NAME}: stored metadata credential vault is missing nonce"))?;
    let ct_b64 = envelope
        .get("ciphertext")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            format!("{NAME}: stored metadata credential vault is missing ciphertext")
        })?;
    let nonce_bytes = base64::engine::general_purpose::STANDARD
        .decode(nonce_b64)
        .map_err(|_| format!("{NAME}: stored metadata credential vault has invalid nonce"))?;
    let nonce: [u8; 12] = nonce_bytes
        .try_into()
        .map_err(|_| format!("{NAME}: stored metadata credential vault has invalid nonce length"))?;
    let ct = base64::engine::general_purpose::STANDARD
        .decode(ct_b64)
        .map_err(|_| format!("{NAME}: stored metadata credential vault has invalid ciphertext"))?;
    let mut plaintext = open_chacha20_poly1305(&key, &nonce, METADATA_CREDENTIALS_AAD, &ct)
        .map_err(|_| {
            format!("{NAME}: stored metadata credentials could not be decrypted (authentication failed)")
        })?;
    let parsed: R<BTreeMap<String, String>> = serde_json::from_slice(&plaintext).map_err(|_| {
        format!("{NAME}: decrypted metadata credential payload is malformed")
    });
    for byte in &mut plaintext {
        *byte = 0;
    }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
    parsed
}

/// Encrypt and atomically save all protected metadata source credentials into
/// `data_dir/secrets/metadata_credentials.vault` with ChaCha20-Poly1305 and
/// owner-only file permissions.
pub fn save_metadata_credentials(
    data_dir: &Path,
    secrets: &BTreeMap<String, String>,
) -> R<()> {
    let dir = ensure_secrets_dir(data_dir)?;
    let vault_path = metadata_credentials_vault_path(data_dir);
    let key = load_master_key(data_dir, true)?.ok_or_else(|| {
        format!("{NAME}: failed to initialize metadata credential key")
    })?;
    let mut nonce = [0u8; 12];
    random_bytes(&mut nonce)
        .map_err(|e| format!("{NAME}: generating credential nonce: {e}"))?;
    let mut plaintext = serde_json::to_vec(secrets)
        .map_err(|e| format!("{NAME}: serializing metadata credentials: {e}"))?;
    let ct_res = seal_chacha20_poly1305(&key, &nonce, METADATA_CREDENTIALS_AAD, &plaintext);
    for byte in &mut plaintext {
        *byte = 0;
    }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
    let ct = ct_res.map_err(|e| format!("{NAME}: encrypting metadata credentials: {e}"))?;
    let envelope = json!({
        "cipher": METADATA_CREDENTIALS_CIPHER,
        "nonce": base64::engine::general_purpose::STANDARD.encode(nonce),
        "ciphertext": base64::engine::general_purpose::STANDARD.encode(ct),
    });
    let encoded = serde_json::to_vec(&envelope)
        .map_err(|e| format!("{NAME}: encoding credential vault: {e}"))?;
    write_owner_only_atomic(&dir, &vault_path, &encoded)
}

/// Remove any credentials in the vault not referenced by any configured source.
pub fn prune_metadata_credentials(data_dir: &Path, sources: &[MetadataSource]) -> R<usize> {
    let _lock = lock_metadata_credentials(data_dir)?;
    let mut secrets = load_metadata_credentials(data_dir)?;
    if secrets.is_empty() {
        return Ok(0);
    }
    let active_refs: HashSet<String> = sources
        .iter()
        .filter(|s| s.has_auth_token || s.auth_token_ref.is_some())
        .map(MetadataSource::secret_ref_key)
        .collect();
    let before = secrets.len();
    secrets.retain(|k, _| active_refs.contains(k));
    let removed = before.saturating_sub(secrets.len());
    if removed > 0 {
        save_metadata_credentials(data_dir, &secrets)?;
    }
    Ok(removed)
}

/// Migrate any legacy plaintext `auth_token` fields in `raw` (`library.credits.sources_json`)
/// into the encrypted credential vault under `data_dir/secrets/` without losing
/// any existing metadata sources.
///
/// Returns `Ok(Some(migrated_json))` when legacy plaintext tokens were migrated,
/// or `Ok(None)` when `raw` already contained no plaintext tokens.
pub fn migrate_sources_json_to_vault(raw: &str, data_dir: &Path) -> R<Option<String>> {
    if !has_legacy_plaintext_tokens(raw) {
        return Ok(None);
    }
    let (sources, extracted, had_plaintext) = parse_sources_json_for_migration(raw)?;
    if !had_plaintext {
        return Ok(None);
    }
    if !extracted.is_empty() {
        let _lock = lock_metadata_credentials(data_dir)?;
        let mut secrets = load_metadata_credentials(data_dir)?;
        for (ref_key, token) in extracted {
            secrets.insert(ref_key, token);
        }
        save_metadata_credentials(data_dir, &secrets)?;
    }
    let migrated = encode_sources_json(&sources)?;
    Ok(Some(migrated))
}

/// Validate persisted defaults for the `actor_director_tag_search` operation key.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "{NAME}: unknown field {key:?} in saved defaults; allowed: {}",
                SAVED_DEFAULT_FIELDS.join(", ")
            ));
        }
        if value.is_null() {
            return Err(format!("{NAME}: saved default {key:?} cannot be null"));
        }
        match key.as_str() {
            "online" | "include_nfo" | "write_nfo" => {
                if !value.is_boolean() {
                    return Err(format!("{NAME}: saved default {key:?} must be a boolean"));
                }
            }
            "role" => {
                let s = value
                    .as_str()
                    .ok_or_else(|| format!("{NAME}: saved default role must be text"))?;
                validate_role(s)?;
            }
            "match_mode" => {
                let s = value
                    .as_str()
                    .ok_or_else(|| format!("{NAME}: saved default match_mode must be text"))?;
                validate_match_mode(s)?;
            }
            "conflict_policy" => {
                let s = value.as_str().ok_or_else(|| {
                    format!("{NAME}: saved default conflict_policy must be text")
                })?;
                validate_conflict_policy(s)?;
            }
            "timeout_ms" => {
                let n = value
                    .as_u64()
                    .filter(|v| *v > 0)
                    .ok_or_else(|| format!("{NAME}: saved default timeout_ms must be > 0"))?;
                let _ = n;
            }
            "workers" | "source_workers" => {
                value
                    .as_u64()
                    .ok_or_else(|| format!("{NAME}: saved default {key} must be >= 0"))?;
            }
            "metadata_source" => {
                let s = value.as_str().ok_or_else(|| {
                    format!("{NAME}: saved default metadata_source must be text")
                })?;
                if s.chars().any(char::is_control) {
                    return Err(format!(
                        "{NAME}: saved default metadata_source cannot contain control characters"
                    ));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Plan applying selected credits to a library item while guaranteeing existing
/// user edits are NEVER overwritten silently.
#[allow(clippy::too_many_arguments)]
pub fn plan_apply_credits(
    item_path: &str,
    existing_record: Option<&CreditEditRecord>,
    baseline_actors: &[String],
    baseline_directors: &[String],
    selected_actors: Option<&[CreditEntry]>,
    selected_directors: Option<&[String]>,
    conflict_policy: &str,
    confirm_overwrite: bool,
    source_name: &str,
    mark_user_edit: bool,
) -> R<CreditApplyOutcome> {
    let policy = validate_conflict_policy(conflict_policy)?;
    let mut record = existing_record.cloned().unwrap_or_else(|| CreditEditRecord {
        path: item_path.to_owned(),
        actors: dedupe_names(baseline_actors),
        directors: dedupe_names(baseline_directors),
        actor_roles: BTreeMap::new(),
        user_edited_actors: false,
        user_edited_directors: false,
        actors_source: "catalog".to_owned(),
        directors_source: "catalog".to_owned(),
        updated_ns: 0,
    });
    if record.path.is_empty() {
        record.path = item_path.to_owned();
    }

    let mut applied_actors = Vec::new();
    let mut applied_directors = Vec::new();
    let mut preserved_actors = Vec::new();
    let mut preserved_directors = Vec::new();
    let mut conflicts = Vec::new();
    let mut overwritten_user_edits = false;
    let mut requires_confirmation = false;
    let mut changed = false;

    let same_list = |a: &[String], b: &[String]| -> bool {
        if a.len() != b.len() {
            return false;
        }
        a.iter()
            .zip(b.iter())
            .all(|(l, r)| l.eq_ignore_ascii_case(r))
    };

    if let Some(entries) = selected_actors {
        let proposed_names = dedupe_names(
            &entries
                .iter()
                .map(|entry| entry.name.clone())
                .collect::<Vec<_>>(),
        );
        if mark_user_edit {
            record.actors = proposed_names.clone();
            record.actor_roles.clear();
            for entry in entries {
                if let Some(role) = entry.role.as_deref().map(str::trim).filter(|r| !r.is_empty()) {
                    record
                        .actor_roles
                        .insert(entry.name.trim().to_owned(), role.to_owned());
                }
            }
            record.user_edited_actors = true;
            record.actors_source = "user".to_owned();
            applied_actors = proposed_names;
            changed = true;
        } else if record.user_edited_actors && !same_list(&record.actors, &proposed_names) {
            match policy {
                "merge_missing" => {
                    let mut merged = record.actors.clone();
                    let mut added = Vec::new();
                    for entry in entries {
                        let clean = entry.name.split_whitespace().collect::<Vec<_>>().join(" ");
                        if clean.is_empty() {
                            continue;
                        }
                        if !merged.iter().any(|existing| existing.eq_ignore_ascii_case(&clean)) {
                            merged.push(clean.clone());
                            added.push(clean.clone());
                            if let Some(role) = entry
                                .role
                                .as_deref()
                                .map(str::trim)
                                .filter(|r| !r.is_empty())
                            {
                                record.actor_roles.entry(clean).or_insert_with(|| role.to_owned());
                            }
                        }
                    }
                    preserved_actors = record.actors.clone();
                    if !added.is_empty() {
                        record.actors = merged;
                        applied_actors = added;
                        changed = true;
                    }
                }
                "overwrite_confirmed" if confirm_overwrite => {
                    record.actors = proposed_names.clone();
                    record.actor_roles.clear();
                    for entry in entries {
                        if let Some(role) = entry.role.as_deref().map(str::trim).filter(|r| !r.is_empty()) {
                            record
                                .actor_roles
                                .insert(entry.name.trim().to_owned(), role.to_owned());
                        }
                    }
                    record.user_edited_actors = false;
                    record.actors_source = source_name.to_owned();
                    applied_actors = proposed_names;
                    overwritten_user_edits = true;
                    changed = true;
                }
                _ => {
                    preserved_actors = record.actors.clone();
                    requires_confirmation = true;
                    conflicts.push(CreditConflict {
                        field: "actors".to_owned(),
                        existing: record.actors.clone(),
                        proposed: proposed_names,
                        reason: "Existing user-edited actors were preserved; use merge_missing or overwrite_confirmed with confirm_overwrite=true to replace them".to_owned(),
                    });
                }
            }
        } else {
            if !same_list(&record.actors, &proposed_names) {
                changed = true;
            }
            record.actors = proposed_names.clone();
            for entry in entries {
                if let Some(role) = entry.role.as_deref().map(str::trim).filter(|r| !r.is_empty()) {
                    record
                        .actor_roles
                        .insert(entry.name.trim().to_owned(), role.to_owned());
                    changed = true;
                }
            }
            record.actors_source = source_name.to_owned();
            applied_actors = proposed_names;
        }
    }

    if let Some(dirs) = selected_directors {
        let proposed_dirs = dedupe_names(dirs);
        if mark_user_edit {
            record.directors = proposed_dirs.clone();
            record.user_edited_directors = true;
            record.directors_source = "user".to_owned();
            applied_directors = proposed_dirs;
            changed = true;
        } else if record.user_edited_directors && !same_list(&record.directors, &proposed_dirs) {
            match policy {
                "merge_missing" => {
                    let mut merged = record.directors.clone();
                    let mut added = Vec::new();
                    for dir in &proposed_dirs {
                        if !merged.iter().any(|existing| existing.eq_ignore_ascii_case(dir)) {
                            merged.push(dir.clone());
                            added.push(dir.clone());
                        }
                    }
                    preserved_directors = record.directors.clone();
                    if !added.is_empty() {
                        record.directors = merged;
                        applied_directors = added;
                        changed = true;
                    }
                }
                "overwrite_confirmed" if confirm_overwrite => {
                    record.directors = proposed_dirs.clone();
                    record.user_edited_directors = false;
                    record.directors_source = source_name.to_owned();
                    applied_directors = proposed_dirs;
                    overwritten_user_edits = true;
                    changed = true;
                }
                _ => {
                    preserved_directors = record.directors.clone();
                    requires_confirmation = true;
                    conflicts.push(CreditConflict {
                        field: "directors".to_owned(),
                        existing: record.directors.clone(),
                        proposed: proposed_dirs,
                        reason: "Existing user-edited directors were preserved; use merge_missing or overwrite_confirmed with confirm_overwrite=true to replace them".to_owned(),
                    });
                }
            }
        } else {
            if !same_list(&record.directors, &proposed_dirs) {
                changed = true;
            }
            record.directors = proposed_dirs.clone();
            record.directors_source = source_name.to_owned();
            applied_directors = proposed_dirs;
        }
    }

    if changed {
        record.updated_ns = now_ns();
    }

    Ok(CreditApplyOutcome {
        record,
        applied_actors,
        applied_directors,
        preserved_actors,
        preserved_directors,
        conflicts,
        overwritten_user_edits,
        requires_confirmation,
        changed,
    })
}

/// RFC 3986 percent-encoding for query components.
pub fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Expand a configured metadata source URL template with query parameters.
pub fn expand_url_template(
    template: &str,
    actor: Option<&str>,
    director: Option<&str>,
    query: Option<&str>,
    title: Option<&str>,
    year: Option<i64>,
    role: &str,
) -> String {
    let q_fallback = query
        .or(title)
        .or(actor)
        .or(director)
        .unwrap_or("");
    let has_placeholder = template.contains("{query}")
        || template.contains("{actor}")
        || template.contains("{director}")
        || template.contains("{title}")
        || template.contains("{year}")
        || template.contains("{role}");
    if has_placeholder {
        return template
            .replace("{query}", &percent_encode(q_fallback))
            .replace("{actor}", &percent_encode(actor.unwrap_or("")))
            .replace("{director}", &percent_encode(director.unwrap_or("")))
            .replace("{title}", &percent_encode(title.unwrap_or("")))
            .replace(
                "{year}",
                &year.map(|y| y.to_string()).unwrap_or_default(),
            )
            .replace("{role}", &percent_encode(role));
    }
    if !(template.starts_with("http://") || template.starts_with("https://")) {
        return template.to_owned();
    }
    let mut params: Vec<String> = Vec::new();
    if let Some(v) = actor.filter(|s| !s.trim().is_empty()) {
        params.push(format!("actor={}", percent_encode(v.trim())));
    }
    if let Some(v) = director.filter(|s| !s.trim().is_empty()) {
        params.push(format!("director={}", percent_encode(v.trim())));
    }
    if let Some(v) = title.filter(|s| !s.trim().is_empty()) {
        params.push(format!("title={}", percent_encode(v.trim())));
    }
    if let Some(v) = query.filter(|s| !s.trim().is_empty()) {
        params.push(format!("query={}", percent_encode(v.trim())));
    }
    if let Some(y) = year {
        params.push(format!("year={y}"));
    }
    if role != "any" {
        params.push(format!("role={}", percent_encode(role)));
    }
    if params.is_empty() {
        template.to_owned()
    } else if template.contains('?') {
        format!("{template}&{}", params.join("&"))
    } else {
        format!("{template}?{}", params.join("&"))
    }
}

/// Actor and director credits extracted from a strictly validated XML NFO
/// sidecar document, keeping actor and director roles strictly separated.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NfoCredits {
    pub actors: Vec<String>,
    pub directors: Vec<String>,
    pub actor_roles: BTreeMap<String, String>,
}

/// Scoped failure recorded when one item's sibling NFO sidecar cannot be read
/// or fails XML validation. Does not prevent other library items from being
/// indexed or found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NfoSidecarError {
    pub path: String,
    pub nfo_path: String,
    pub error: String,
}

/// W3C Extensible Markup Language (XML) 1.0 (Fifth Edition), Section 2.2
/// Characters, production `[2] Char`:
/// `#x9 | #xA | #xD | [#x20-#xD7FF] | [#xE000-#xFFFD] | [#x10000-#x10FFFF]`.
fn xml_character(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\r' | '\u{20}'..='\u{d7ff}' | '\u{e000}'..='\u{fffd}' | '\u{10000}'..='\u{10ffff}'
    )
}

/// W3C Extensible Markup Language (XML) 1.0 (Fifth Edition), Section 2.3
/// Common Syntactic Constructs, production `[4] NameStartChar`:
/// `":" | [A-Z] | "_" | [a-z] | [#xC0-#xD6] | [#xD8-#xF6] | [#xF8-#x2FF] |`
/// `[#x370-#x37D] | [#x37F-#x1FFF] | [#x200C-#x200D] | [#x2070-#x218F] |`
/// `[#x2C00-#x2FEF] | [#x3001-#xD7FF] | [#xF900-#xFDCF] | [#xFDF0-#xFFFD] |`
/// `[#x10000-#xEFFFF]`.
fn xml_name_start_char(c: char) -> bool {
    matches!(
        c,
        ':' | 'A'..='Z'
            | '_'
            | 'a'..='z'
            | '\u{C0}'..='\u{D6}'
            | '\u{D8}'..='\u{F6}'
            | '\u{F8}'..='\u{2FF}'
            | '\u{370}'..='\u{37D}'
            | '\u{37F}'..='\u{1FFF}'
            | '\u{200C}'..='\u{200D}'
            | '\u{2070}'..='\u{218F}'
            | '\u{2C00}'..='\u{2FEF}'
            | '\u{3001}'..='\u{D7FF}'
            | '\u{F900}'..='\u{FDCF}'
            | '\u{FDF0}'..='\u{FFFD}'
            | '\u{10000}'..='\u{EFFFF}'
    )
}

/// W3C Extensible Markup Language (XML) 1.0 (Fifth Edition), Section 2.3
/// Common Syntactic Constructs, production `[4a] NameChar`:
/// `NameStartChar | "-" | "." | [0-9] | #xB7 | [#x0300-#x036F] | [#x203F-#x2040]`.
fn xml_name_char(c: char) -> bool {
    xml_name_start_char(c)
        || matches!(
            c,
            '-' | '.' | '0'..='9' | '\u{B7}' | '\u{0300}'..='\u{036F}' | '\u{203F}'..='\u{2040}'
        )
}

/// UTF-8 sequence byte length for a leading byte per RFC 3629 Section 3.
fn utf8_sequence_len(lead: u8) -> R<usize> {
    match lead {
        0x00..=0x7F => Ok(1),
        0xC2..=0xDF => Ok(2),
        0xE0..=0xEF => Ok(3),
        0xF0..=0xF4 => Ok(4),
        _ => Err("Invalid UTF-8 in XML".into()),
    }
}

/// Decode one XML entity reference body (between `&` and `;`) per W3C XML 1.0
/// (Fifth Edition) Section 4.1 (`[66] CharRef` and Section 4.6 predefined
/// entities).
fn decode_xml_entity_body(body: &str) -> R<char> {
    if let Some(number) = body.strip_prefix('#') {
        let code = if let Some(hex) = number.strip_prefix('x') {
            if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!("Malformed numeric character reference &#x{hex}"));
            }
            u32::from_str_radix(hex, 16)
                .map_err(|_| format!("Malformed numeric character reference &#x{hex}"))?
        } else {
            if number.is_empty() || !number.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!("Malformed numeric character reference &#{number}"));
            }
            number
                .parse::<u32>()
                .map_err(|_| format!("Malformed numeric character reference &#{number}"))?
        };
        char::from_u32(code)
            .filter(|c| xml_character(*c))
            .ok_or_else(|| format!("Numeric character reference &#{number} is not a character"))
    } else {
        match body {
            "amp" => Ok('&'),
            "lt" => Ok('<'),
            "gt" => Ok('>'),
            "quot" => Ok('"'),
            "apos" => Ok('\''),
            other => Err(format!("Unknown character reference &{other};")),
        }
    }
}

fn clean_credit_name(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Tracks dynamic resident heap allocations held by the streaming NFO parser
/// against the shared R16 residency ledger (`crate::memory_budget::BudgetLease`)
/// so arbitrarily large valid NFO sidecars stream in bounded memory without any
/// fixed file-size ceiling while still honoring the active R16 memory budget.
struct NfoStreamMemory {
    lease: crate::memory_budget::BudgetLease,
    live_bytes: u64,
    reserved_bytes: u64,
}

impl NfoStreamMemory {
    fn new() -> Self {
        Self {
            lease: crate::memory_budget::BudgetLease::empty(),
            live_bytes: 0,
            reserved_bytes: 0,
        }
    }

    fn add(&mut self, bytes: usize) -> R<()> {
        if bytes == 0 {
            return Ok(());
        }
        let next = self
            .live_bytes
            .checked_add(bytes as u64)
            .ok_or_else(|| "NFO sidecar memory accounting overflow".to_owned())?;
        if next > self.reserved_bytes {
            // Double the reservation to amortize ledger updates, falling back
            // to the exact required byte count if doubling would exceed the
            // active R16 budget.
            let doubled = next.max(self.reserved_bytes.saturating_mul(2));
            if self
                .lease
                .resize("nfo_sidecar_stream", doubled, false)
                .is_ok()
            {
                self.reserved_bytes = doubled;
            } else {
                self.lease.resize("nfo_sidecar_stream", next, false)?;
                self.reserved_bytes = next;
            }
        }
        self.live_bytes = next;
        Ok(())
    }

    fn sub(&mut self, bytes: usize) {
        self.live_bytes = self.live_bytes.saturating_sub(bytes as u64);
    }

    fn push_str(&mut self, target: &mut String, s: &str) -> R<()> {
        if s.is_empty() {
            return Ok(());
        }
        self.add(s.len())?;
        target
            .try_reserve(s.len())
            .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
        target.push_str(s);
        Ok(())
    }

    fn push_char(&mut self, target: &mut String, c: char) -> R<()> {
        let len = c.len_utf8();
        self.add(len)?;
        target
            .try_reserve(len)
            .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
        target.push(c);
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum XmlStreamEncoding {
    Utf8,
    Utf16Le,
    Utf16Be,
}

/// Incremental UTF-8 / UTF-16LE / UTF-16BE XML character stream over any
/// `io::Read`. Validates encoding and W3C XML 1.0 Section 2.2 characters on
/// every byte while retaining only a single reusable stream window in RAM.
struct StreamingXmlCursor<Rd: Read> {
    reader: BufReader<Rd>,
    encoding: XmlStreamEncoding,
    /// Undecoded bytes carried across buffer boundaries: at most 3 trailing
    /// bytes of a 4-byte UTF-8 sequence (RFC 3629 Section 3) or 3 trailing
    /// bytes of a 4-byte UTF-16 surrogate pair (RFC 2781 Section 2.1).
    carry: [u8; 4],
    carry_len: usize,
    chunk: String,
    chunk_accounted: usize,
    pos: usize,
    eof: bool,
}

impl<Rd: Read> StreamingXmlCursor<Rd> {
    fn new(reader: Rd, mem: &mut NfoStreamMemory) -> R<Self> {
        let mut buf_reader = match crate::memory_budget::shared_io_chunk_bytes() {
            Some(cap) => BufReader::with_capacity(cap, reader),
            None => BufReader::new(reader),
        };
        mem.add(buf_reader.capacity())?;

        // Inspect up to 3 leading bytes to detect a 3-byte UTF-8 BOM
        // (0xEF 0xBB 0xBF, Unicode Standard Section 23.8) or a 2-byte UTF-16
        // BOM (0xFF 0xFE / 0xFE 0xFF, RFC 2781 Section 3.2).
        let mut head = [0u8; 3];
        let mut head_len = 0usize;
        while head_len < head.len() {
            match buf_reader.read(&mut head[head_len..]) {
                Ok(0) => break,
                Ok(n) => head_len += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("cannot read NFO sidecar: {e}")),
            }
        }
        let mut carry = [0u8; 4];
        let (encoding, carry_len) = if head_len >= 2 && head[0] == 0xFF && head[1] == 0xFE {
            if head_len == 3 {
                carry[0] = head[2];
                (XmlStreamEncoding::Utf16Le, 1)
            } else {
                (XmlStreamEncoding::Utf16Le, 0)
            }
        } else if head_len >= 2 && head[0] == 0xFE && head[1] == 0xFF {
            if head_len == 3 {
                carry[0] = head[2];
                (XmlStreamEncoding::Utf16Be, 1)
            } else {
                (XmlStreamEncoding::Utf16Be, 0)
            }
        } else if head_len == 3 && head == [0xEF, 0xBB, 0xBF] {
            (XmlStreamEncoding::Utf8, 0)
        } else {
            carry[..head_len].copy_from_slice(&head[..head_len]);
            (XmlStreamEncoding::Utf8, head_len)
        };

        Ok(Self {
            reader: buf_reader,
            encoding,
            carry,
            carry_len,
            chunk: String::new(),
            chunk_accounted: 0,
            pos: 0,
            eof: false,
        })
    }

    fn sync_chunk_accounting(&mut self, mem: &mut NfoStreamMemory) -> R<()> {
        let cap = self.chunk.capacity();
        if cap > self.chunk_accounted {
            mem.add(cap - self.chunk_accounted)?;
            self.chunk_accounted = cap;
        }
        Ok(())
    }

    fn push_validated_utf8(&mut self, text: &str, mem: &mut NfoStreamMemory) -> R<()> {
        if !text.chars().all(xml_character) {
            return Err("Invalid XML character".into());
        }
        self.chunk
            .try_reserve(text.len())
            .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
        self.chunk.push_str(text);
        self.sync_chunk_accounting(mem)
    }

    fn refill_append(&mut self, mem: &mut NfoStreamMemory) -> R<bool> {
        if self.pos > 0 {
            if self.pos >= self.chunk.len() {
                self.chunk.clear();
            } else {
                self.chunk.drain(..self.pos);
            }
            self.pos = 0;
        }
        if self.eof {
            return Ok(false);
        }
        let prev_len = self.chunk.len();
        loop {
            let raw = loop {
                match self.reader.fill_buf() {
                    Ok(buf) => break buf,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(format!("cannot read NFO sidecar: {e}")),
                }
            };
            let raw_len = raw.len();
            if raw_len == 0 {
                self.eof = true;
                if self.carry_len == 0 {
                    return Ok(false);
                }
                match self.encoding {
                    XmlStreamEncoding::Utf8 => {
                        let tail = self.carry;
                        let tail_len = self.carry_len;
                        let text = std::str::from_utf8(&tail[..tail_len])
                            .map_err(|_| "Invalid UTF-8 in XML".to_owned())?;
                        self.carry_len = 0;
                        self.push_validated_utf8(text, mem)?;
                    }
                    XmlStreamEncoding::Utf16Le | XmlStreamEncoding::Utf16Be => {
                        if self.carry_len % 2 != 0 {
                            return Err("Truncated UTF-16 in XML".into());
                        }
                        let tail = self.carry;
                        let tail_len = self.carry_len;
                        let decode = if self.encoding == XmlStreamEncoding::Utf16Le {
                            u16::from_le_bytes
                        } else {
                            u16::from_be_bytes
                        };
                        let units = tail[..tail_len]
                            .chunks_exact(2)
                            .map(|pair| decode([pair[0], pair[1]]));
                        for decoded in char::decode_utf16(units) {
                            let c = decoded.map_err(|_| "Invalid UTF-16 in XML".to_owned())?;
                            if !xml_character(c) {
                                return Err("Invalid XML character".into());
                            }
                            self.chunk
                                .try_reserve(c.len_utf8())
                                .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
                            self.chunk.push(c);
                        }
                        self.carry_len = 0;
                        self.sync_chunk_accounting(mem)?;
                    }
                }
                return Ok(self.chunk.len() > prev_len);
            }

            // Copy raw slice ownership out of BufReader borrow by decoding directly
            // before calling `self.reader.consume(raw_len)`.
            match self.encoding {
                XmlStreamEncoding::Utf8 => {
                    let mut slice_offset = 0usize;
                    if self.carry_len > 0 {
                        let mut carry_copy = self.carry;
                        let mut carry_len = self.carry_len;
                        match std::str::from_utf8(&carry_copy[..carry_len]) {
                            Ok(s) => {
                                if !s.chars().all(xml_character) {
                                    return Err("Invalid XML character".into());
                                }
                                self.chunk
                                    .try_reserve(s.len())
                                    .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
                                self.chunk.push_str(s);
                                self.carry_len = 0;
                            }
                            Err(e) => {
                                let valid_up_to = e.valid_up_to();
                                if valid_up_to > 0 {
                                    let s = std::str::from_utf8(&carry_copy[..valid_up_to])
                                        .map_err(|_| "Invalid UTF-8 in XML".to_owned())?;
                                    if !s.chars().all(xml_character) {
                                        return Err("Invalid XML character".into());
                                    }
                                    self.chunk
                                        .try_reserve(s.len())
                                        .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
                                    self.chunk.push_str(s);
                                    carry_copy.copy_within(valid_up_to..carry_len, 0);
                                    carry_len -= valid_up_to;
                                }
                                if e.error_len().is_some() {
                                    return Err("Invalid UTF-8 in XML".into());
                                }
                                let expected = utf8_sequence_len(carry_copy[0])?;
                                let need = expected - carry_len;
                                if raw_len < need {
                                    carry_copy[carry_len..carry_len + raw_len].copy_from_slice(raw);
                                    self.carry = carry_copy;
                                    self.carry_len = carry_len + raw_len;
                                    self.reader.consume(raw_len);
                                    self.sync_chunk_accounting(mem)?;
                                    if self.chunk.len() > prev_len {
                                        return Ok(true);
                                    }
                                    continue;
                                }
                                carry_copy[carry_len..expected].copy_from_slice(&raw[..need]);
                                let s = std::str::from_utf8(&carry_copy[..expected])
                                    .map_err(|_| "Invalid UTF-8 in XML".to_owned())?;
                                if !s.chars().all(xml_character) {
                                    return Err("Invalid XML character".into());
                                }
                                self.chunk
                                    .try_reserve(s.len())
                                    .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
                                self.chunk.push_str(s);
                                self.carry_len = 0;
                                slice_offset = need;
                            }
                        }
                    }

                    let rem = &raw[slice_offset..];
                    match std::str::from_utf8(rem) {
                        Ok(s) => {
                            if !s.chars().all(xml_character) {
                                return Err("Invalid XML character".into());
                            }
                            self.chunk
                                .try_reserve(s.len())
                                .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
                            self.chunk.push_str(s);
                        }
                        Err(e) => {
                            let valid_up_to = e.valid_up_to();
                            if valid_up_to > 0 {
                                let s = std::str::from_utf8(&rem[..valid_up_to])
                                    .map_err(|_| "Invalid UTF-8 in XML".to_owned())?;
                                if !s.chars().all(xml_character) {
                                    return Err("Invalid XML character".into());
                                }
                                self.chunk
                                    .try_reserve(s.len())
                                    .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
                                self.chunk.push_str(s);
                            }
                            if e.error_len().is_some() {
                                return Err("Invalid UTF-8 in XML".into());
                            }
                            let tail = &rem[valid_up_to..];
                            self.carry[..tail.len()].copy_from_slice(tail);
                            self.carry_len = tail.len();
                        }
                    }
                    self.reader.consume(raw_len);
                    self.sync_chunk_accounting(mem)?;
                    if self.chunk.len() > prev_len {
                        return Ok(true);
                    }
                }
                XmlStreamEncoding::Utf16Le | XmlStreamEncoding::Utf16Be => {
                    let decode = if self.encoding == XmlStreamEncoding::Utf16Le {
                        u16::from_le_bytes
                    } else {
                        u16::from_be_bytes
                    };
                    let carry = self.carry;
                    let carry_len = self.carry_len;
                    let total = carry_len + raw_len;
                    let byte_at = |i: usize| -> u8 {
                        if i < carry_len {
                            carry[i]
                        } else {
                            raw[i - carry_len]
                        }
                    };
                    let mut pairs = total / 2;
                    if pairs > 0 {
                        let last = decode([byte_at((pairs - 1) * 2), byte_at((pairs - 1) * 2 + 1)]);
                        // UTF-16 high surrogate range 0xD800..=0xDBFF per RFC 2781 Section 2.1:
                        // defer decoding until the following chunk delivers the low surrogate.
                        if (0xD800..=0xDBFF).contains(&last) {
                            pairs -= 1;
                        }
                    }
                    let units = (0..pairs).map(|i| decode([byte_at(i * 2), byte_at(i * 2 + 1)]));
                    for decoded in char::decode_utf16(units) {
                        let c = decoded.map_err(|_| "Invalid UTF-16 in XML".to_owned())?;
                        if !xml_character(c) {
                            return Err("Invalid XML character".into());
                        }
                        self.chunk
                            .try_reserve(c.len_utf8())
                            .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
                        self.chunk.push(c);
                    }
                    let consumed_total = pairs * 2;
                    let rem_len = total - consumed_total;
                    let mut new_carry = [0u8; 4];
                    for (j, slot) in new_carry.iter_mut().take(rem_len).enumerate() {
                        *slot = byte_at(consumed_total + j);
                    }
                    self.carry = new_carry;
                    self.carry_len = rem_len;
                    self.reader.consume(raw_len);
                    self.sync_chunk_accounting(mem)?;
                    if self.chunk.len() > prev_len {
                        return Ok(true);
                    }
                }
            }
        }
    }

    fn ensure_bytes(&mut self, n: usize, mem: &mut NfoStreamMemory) -> R<bool> {
        while self.chunk.len().saturating_sub(self.pos) < n {
            if !self.refill_append(mem)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn peek_byte(&mut self, mem: &mut NfoStreamMemory) -> R<Option<u8>> {
        if self.pos < self.chunk.len() || self.refill_append(mem)? {
            Ok(Some(self.chunk.as_bytes()[self.pos]))
        } else {
            Ok(None)
        }
    }

    fn next_byte(&mut self, mem: &mut NfoStreamMemory) -> R<Option<u8>> {
        if let Some(b) = self.peek_byte(mem)? {
            self.pos += 1;
            Ok(Some(b))
        } else {
            Ok(None)
        }
    }

    fn expect_byte(&mut self, expected: u8, mem: &mut NfoStreamMemory) -> R<()> {
        match self.next_byte(mem)? {
            Some(b) if b == expected => Ok(()),
            _ => Err("Malformed markup".into()),
        }
    }

    fn consume_if_prefix(&mut self, prefix: &[u8], mem: &mut NfoStreamMemory) -> R<bool> {
        if self.ensure_bytes(prefix.len(), mem)?
            && self.chunk.as_bytes()[self.pos..].starts_with(prefix)
        {
            self.pos += prefix.len();
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn skip_whitespace(&mut self, mem: &mut NfoStreamMemory) -> R<bool> {
        let mut skipped = false;
        loop {
            let bytes = self.chunk.as_bytes();
            let start = self.pos;
            while self.pos < bytes.len() && matches!(bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
            {
                self.pos += 1;
            }
            if self.pos > start {
                skipped = true;
            }
            if self.pos < self.chunk.len() {
                return Ok(skipped);
            }
            if !self.refill_append(mem)? {
                return Ok(skipped);
            }
        }
    }

    fn peek_char(&mut self, mem: &mut NfoStreamMemory) -> R<Option<char>> {
        if self.pos < self.chunk.len() || self.refill_append(mem)? {
            Ok(self.chunk[self.pos..].chars().next())
        } else {
            Ok(None)
        }
    }

    fn read_name(&mut self, mem: &mut NfoStreamMemory) -> R<String> {
        let Some(first) = self.peek_char(mem)? else {
            return Err("Invalid XML name".into());
        };
        if !xml_name_start_char(first) {
            return Err("Invalid XML name".into());
        }
        let mut name = String::new();
        let first_len = first.len_utf8();
        if let Err(err) = mem.push_str(&mut name, &self.chunk[self.pos..self.pos + first_len]) {
            mem.sub(name.len());
            return Err(err);
        }
        self.pos += first_len;
        loop {
            let start = self.pos;
            for c in self.chunk[start..].chars() {
                if xml_name_char(c) {
                    self.pos += c.len_utf8();
                } else {
                    break;
                }
            }
            if self.pos > start {
                let part = &self.chunk[start..self.pos];
                if let Err(err) = mem.push_str(&mut name, part) {
                    mem.sub(name.len());
                    return Err(err);
                }
            }
            if self.pos < self.chunk.len() {
                break;
            }
            if !self.refill_append(mem)? {
                break;
            }
        }
        Ok(name)
    }

    fn skip_processing_instruction(&mut self, mem: &mut NfoStreamMemory) -> R<()> {
        let target = self.read_name(mem)?;
        mem.sub(target.len());
        if !self.consume_if_prefix(b"?>", mem)? {
            if !self.skip_whitespace(mem)? {
                return Err("Malformed processing instruction".into());
            }
            self.skip_until(b"?>", None, mem)?;
        }
        Ok(())
    }

    fn read_entity(&mut self, mem: &mut NfoStreamMemory) -> R<char> {
        let mut body = String::new();
        loop {
            if self.pos >= self.chunk.len() && !self.refill_append(mem)? {
                mem.sub(body.len());
                return Err("Unterminated character reference".into());
            }
            let bytes = self.chunk.as_bytes();
            let start = self.pos;
            while self.pos < bytes.len()
                && bytes[self.pos] != b';'
                && bytes[self.pos] != b'<'
                && bytes[self.pos] != b'&'
            {
                self.pos += 1;
            }
            if self.pos > start {
                let part = &self.chunk[start..self.pos];
                if let Err(err) = mem.push_str(&mut body, part) {
                    mem.sub(body.len());
                    return Err(err);
                }
            }
            if self.pos < self.chunk.len() {
                let stop = self.chunk.as_bytes()[self.pos];
                if stop == b';' {
                    self.pos += 1;
                    let result = decode_xml_entity_body(&body);
                    mem.sub(body.len());
                    return result;
                }
                mem.sub(body.len());
                return Err("Unterminated character reference".into());
            }
        }
    }

    fn read_quoted(
        &mut self,
        mut capture: Option<&mut String>,
        mem: &mut NfoStreamMemory,
    ) -> R<()> {
        let Some(quote) = self.peek_byte(mem)? else {
            return Err("Unterminated attribute value".into());
        };
        if quote != b'"' && quote != b'\'' {
            return Err("An attribute value is not quoted".into());
        }
        self.pos += 1;
        loop {
            if self.pos >= self.chunk.len() && !self.refill_append(mem)? {
                return Err("Unterminated attribute value".into());
            }
            let bytes = self.chunk.as_bytes();
            let start = self.pos;
            while self.pos < bytes.len()
                && bytes[self.pos] != quote
                && bytes[self.pos] != b'<'
                && bytes[self.pos] != b'&'
            {
                self.pos += 1;
            }
            if self.pos > start {
                if let Some(out) = capture.as_deref_mut() {
                    mem.push_str(out, &self.chunk[start..self.pos])?;
                }
            }
            if self.pos < self.chunk.len() {
                let stop = self.chunk.as_bytes()[self.pos];
                if stop == quote {
                    self.pos += 1;
                    return Ok(());
                }
                if stop == b'<' {
                    return Err("Invalid XML attribute".into());
                }
                self.pos += 1; // consume '&'
                let decoded = self.read_entity(mem)?;
                if let Some(out) = capture.as_deref_mut() {
                    mem.push_char(out, decoded)?;
                }
            }
        }
    }

    fn read_text_until_lt(
        &mut self,
        mut capture: Option<&mut String>,
        mem: &mut NfoStreamMemory,
    ) -> R<()> {
        loop {
            if self.pos >= self.chunk.len() && !self.refill_append(mem)? {
                return Ok(());
            }
            let bytes = self.chunk.as_bytes();
            let start = self.pos;
            while self.pos < bytes.len() && bytes[self.pos] != b'<' && bytes[self.pos] != b'&' {
                self.pos += 1;
            }
            if self.pos > start {
                if let Some(out) = capture.as_deref_mut() {
                    mem.push_str(out, &self.chunk[start..self.pos])?;
                }
            }
            if self.pos < self.chunk.len() {
                let stop = self.chunk.as_bytes()[self.pos];
                if stop == b'<' {
                    return Ok(());
                }
                self.pos += 1; // consume '&'
                let decoded = self.read_entity(mem)?;
                if let Some(out) = capture.as_deref_mut() {
                    mem.push_char(out, decoded)?;
                }
            }
        }
    }

    fn skip_until(
        &mut self,
        terminator: &[u8],
        mut capture: Option<&mut String>,
        mem: &mut NfoStreamMemory,
    ) -> R<()> {
        let tlen = terminator.len();
        loop {
            if !self.ensure_bytes(tlen, mem)? {
                return Err("Unterminated markup section".into());
            }
            let unread = &self.chunk.as_bytes()[self.pos..];
            if let Some(idx) = unread.windows(tlen).position(|w| w == terminator) {
                if idx > 0 {
                    if let Some(out) = capture.as_deref_mut() {
                        mem.push_str(out, &self.chunk[self.pos..self.pos + idx])?;
                    }
                }
                self.pos += idx + tlen;
                return Ok(());
            }
            // Keep the last `tlen - 1` bytes so a terminator split across a
            // chunk boundary is matched on the next refill. Advance past any
            // UTF-8 continuation bytes (`(b & 0xC0) == 0x80`, RFC 3629 §3) so
            // the cut stays on a UTF-8 boundary without skipping ASCII bytes.
            let mut cut = unread.len() - (tlen - 1);
            while cut < unread.len() && (unread[cut] & 0xC0) == 0x80 {
                cut += 1;
            }
            if cut > 0 {
                if let Some(out) = capture.as_deref_mut() {
                    mem.push_str(out, &self.chunk[self.pos..self.pos + cut])?;
                }
                self.pos += cut;
            }
            if !self.refill_append(mem)? {
                return Err("Unterminated markup section".into());
            }
        }
    }
}

struct DirectorCapture {
    child_names: Vec<String>,
    attr_names: Vec<String>,
    text: String,
}

struct ActorCapture {
    saw_name_child: bool,
    child_name: Option<String>,
    attr_name: Option<String>,
    saw_role_child: bool,
    child_role: Option<String>,
    attr_role: Option<String>,
    has_children: bool,
    text: String,
}

enum CaptureKind {
    Ignore,
    IgnoreSubtree,
    Director(DirectorCapture),
    Actor(ActorCapture),
    DirectorNameChild(String),
    ActorNameChild(String),
    ActorRoleChild(String),
}

struct ElementFrame {
    name: String,
    capture: CaptureKind,
}

impl ElementFrame {
    fn text_buf_mut(&mut self) -> Option<&mut String> {
        match &mut self.capture {
            CaptureKind::Director(d) => Some(&mut d.text),
            CaptureKind::Actor(a) => Some(&mut a.text),
            CaptureKind::DirectorNameChild(s)
            | CaptureKind::ActorNameChild(s)
            | CaptureKind::ActorRoleChild(s) => Some(s),
            CaptureKind::Ignore | CaptureKind::IgnoreSubtree => None,
        }
    }
}

struct StreamingNfoCollector {
    credits: NfoCredits,
    seen_actors: HashSet<String>,
    seen_directors: HashSet<String>,
}

impl StreamingNfoCollector {
    fn new() -> Self {
        Self {
            credits: NfoCredits::default(),
            seen_actors: HashSet::new(),
            seen_directors: HashSet::new(),
        }
    }

    fn push_director(&mut self, name: String, mem: &mut NfoStreamMemory) -> R<()> {
        if name.is_empty() {
            return Ok(());
        }
        let key = name.to_ascii_lowercase();
        if self.seen_directors.contains(&key) {
            return Ok(());
        }
        mem.add(name.len() + key.len())?;
        self.seen_directors
            .try_reserve(1)
            .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
        self.credits
            .directors
            .try_reserve(1)
            .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
        self.seen_directors.insert(key);
        self.credits.directors.push(name);
        Ok(())
    }

    fn push_actor(&mut self, name: String, role: Option<&str>, mem: &mut NfoStreamMemory) -> R<()> {
        if name.is_empty() {
            return Ok(());
        }
        let key = name.to_ascii_lowercase();
        if !self.seen_actors.contains(&key) {
            mem.add(name.len() + key.len())?;
            self.seen_actors
                .try_reserve(1)
                .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
            self.credits
                .actors
                .try_reserve(1)
                .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
            self.seen_actors.insert(key);
            self.credits.actors.push(name.clone());
        }
        if let Some(role_text) = role {
            if !self.credits.actor_roles.contains_key(&name) {
                mem.add(name.len() + role_text.len())?;
                self.credits.actor_roles.insert(name, role_text.to_owned());
            }
        }
        Ok(())
    }
}

fn open_nfo_element<Rd: Read>(
    cursor: &mut StreamingXmlCursor<Rd>,
    stack: &mut Vec<ElementFrame>,
    collector: &mut StreamingNfoCollector,
    mem: &mut NfoStreamMemory,
) -> R<()> {
    let name = cursor.read_name(mem)?;
    let capture = match stack.last_mut() {
        None
        | Some(ElementFrame {
            capture: CaptureKind::Ignore,
            ..
        }) => {
            if name.eq_ignore_ascii_case("director") {
                CaptureKind::Director(DirectorCapture {
                    child_names: Vec::new(),
                    attr_names: Vec::new(),
                    text: String::new(),
                })
            } else if name.eq_ignore_ascii_case("actor") || name == "Role" {
                CaptureKind::Actor(ActorCapture {
                    saw_name_child: false,
                    child_name: None,
                    attr_name: None,
                    saw_role_child: false,
                    child_role: None,
                    attr_role: None,
                    has_children: false,
                    text: String::new(),
                })
            } else {
                CaptureKind::Ignore
            }
        }
        Some(ElementFrame {
            capture: CaptureKind::Director(_),
            ..
        }) => {
            if name.eq_ignore_ascii_case("name") {
                CaptureKind::DirectorNameChild(String::new())
            } else {
                CaptureKind::IgnoreSubtree
            }
        }
        Some(ElementFrame {
            capture: CaptureKind::Actor(actor),
            ..
        }) => {
            actor.has_children = true;
            if name.eq_ignore_ascii_case("name") && !actor.saw_name_child {
                actor.saw_name_child = true;
                CaptureKind::ActorNameChild(String::new())
            } else if name.eq_ignore_ascii_case("role") && !actor.saw_role_child {
                actor.saw_role_child = true;
                CaptureKind::ActorRoleChild(String::new())
            } else {
                CaptureKind::IgnoreSubtree
            }
        }
        Some(_) => CaptureKind::IgnoreSubtree,
    };

    let mut frame = ElementFrame { name, capture };
    let mut seen_attrs: HashSet<String> = HashSet::new();
    let mut seen_attrs_bytes: usize = 0;

    let self_closing = loop {
        let had_ws = cursor.skip_whitespace(mem)?;
        let Some(b) = cursor.peek_byte(mem)? else {
            mem.sub(seen_attrs_bytes);
            return Err(format!("The <{}> element is not closed", frame.name));
        };
        if b == b'>' {
            cursor.pos += 1;
            break false;
        }
        if b == b'/' {
            cursor.pos += 1;
            cursor.expect_byte(b'>', mem)?;
            break true;
        }
        if !had_ws {
            mem.sub(seen_attrs_bytes);
            if seen_attrs.is_empty() {
                return Err("Invalid XML name".into());
            }
            return Err("Malformed markup".into());
        }
        let key = cursor.read_name(mem)?;
        if seen_attrs.contains(&key) {
            mem.sub(key.len());
            mem.sub(seen_attrs_bytes);
            return Err(format!("Duplicate attribute {key}"));
        }
        cursor.skip_whitespace(mem)?;
        cursor.expect_byte(b'=', mem)?;
        cursor.skip_whitespace(mem)?;

        match &mut frame.capture {
            CaptureKind::Director(d)
                if key.eq_ignore_ascii_case("tag") || key.eq_ignore_ascii_case("name") =>
            {
                let mut val = String::new();
                cursor.read_quoted(Some(&mut val), mem)?;
                if !val.trim().is_empty() {
                    d.attr_names
                        .try_reserve(1)
                        .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
                    d.attr_names.push(val);
                } else {
                    mem.sub(val.len());
                }
            }
            CaptureKind::Actor(a)
                if a.attr_name.is_none()
                    && (key.eq_ignore_ascii_case("tag") || key.eq_ignore_ascii_case("name")) =>
            {
                let mut val = String::new();
                cursor.read_quoted(Some(&mut val), mem)?;
                let cleaned = clean_credit_name(&val);
                mem.sub(val.len());
                if !cleaned.is_empty() {
                    mem.add(cleaned.len())?;
                    a.attr_name = Some(cleaned);
                }
            }
            CaptureKind::Actor(a) if a.attr_role.is_none() && key.eq_ignore_ascii_case("role") => {
                let mut val = String::new();
                cursor.read_quoted(Some(&mut val), mem)?;
                let cleaned = clean_credit_name(&val);
                mem.sub(val.len());
                if !cleaned.is_empty() {
                    mem.add(cleaned.len())?;
                    a.attr_role = Some(cleaned);
                }
            }
            _ => {
                cursor.read_quoted(None, mem)?;
            }
        }

        let key_len = key.len();
        seen_attrs
            .try_reserve(1)
            .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
        seen_attrs.insert(key);
        seen_attrs_bytes = seen_attrs_bytes.saturating_add(key_len);
    };

    drop(seen_attrs);
    mem.sub(seen_attrs_bytes);

    if self_closing {
        finish_nfo_element(frame, stack.last_mut(), collector, mem)?;
    } else {
        mem.add(std::mem::size_of::<ElementFrame>())?;
        stack
            .try_reserve(1)
            .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
        stack.push(frame);
    }
    Ok(())
}

fn finish_nfo_element(
    frame: ElementFrame,
    parent: Option<&mut ElementFrame>,
    collector: &mut StreamingNfoCollector,
    mem: &mut NfoStreamMemory,
) -> R<()> {
    mem.sub(frame.name.len());
    match frame.capture {
        CaptureKind::Ignore | CaptureKind::IgnoreSubtree => {}
        CaptureKind::DirectorNameChild(text) => {
            if !text.trim().is_empty() {
                if let Some(ElementFrame {
                    capture: CaptureKind::Director(d),
                    ..
                }) = parent
                {
                    d.child_names
                        .try_reserve(1)
                        .map_err(|_| "NFO sidecar allocation failed".to_owned())?;
                    d.child_names.push(text);
                } else {
                    mem.sub(text.len());
                }
            } else {
                mem.sub(text.len());
            }
        }
        CaptureKind::ActorNameChild(text) => {
            let cleaned = clean_credit_name(&text);
            mem.sub(text.len());
            if !cleaned.is_empty() {
                if let Some(ElementFrame {
                    capture: CaptureKind::Actor(a),
                    ..
                }) = parent
                {
                    mem.add(cleaned.len())?;
                    a.child_name = Some(cleaned);
                }
            }
        }
        CaptureKind::ActorRoleChild(text) => {
            let cleaned = clean_credit_name(&text);
            mem.sub(text.len());
            if !cleaned.is_empty() {
                if let Some(ElementFrame {
                    capture: CaptureKind::Actor(a),
                    ..
                }) = parent
                {
                    mem.add(cleaned.len())?;
                    a.child_role = Some(cleaned);
                }
            }
        }
        CaptureKind::Director(d) => {
            let released = d
                .child_names
                .iter()
                .map(String::len)
                .sum::<usize>()
                .saturating_add(d.attr_names.iter().map(String::len).sum::<usize>())
                .saturating_add(d.text.len());
            let raw_sources: Vec<String> = if !d.child_names.is_empty() {
                d.child_names
            } else if !d.attr_names.is_empty() {
                d.attr_names
            } else if !d.text.trim().is_empty() {
                vec![d.text]
            } else {
                Vec::new()
            };
            for raw in &raw_sources {
                for name in split_credit_names(raw) {
                    collector.push_director(name, mem)?;
                }
            }
            // Account for every captured string in `d` now being dropped.
            mem.sub(released);
        }
        CaptureKind::Actor(a) => {
            let role = a.child_role.as_deref().or(a.attr_role.as_deref());
            if let Some(name) = a.child_name.as_ref().or(a.attr_name.as_ref()) {
                collector.push_actor(name.clone(), role, mem)?;
            } else if !a.has_children && !a.text.trim().is_empty() {
                for name in split_credit_names(&a.text) {
                    collector.push_actor(name, role, mem)?;
                }
            }
            mem.sub(a.text.len());
            if let Some(s) = &a.child_name {
                mem.sub(s.len());
            }
            if let Some(s) = &a.attr_name {
                mem.sub(s.len());
            }
            if let Some(s) = &a.child_role {
                mem.sub(s.len());
            }
            if let Some(s) = &a.attr_role {
                mem.sub(s.len());
            }
        }
    }
    Ok(())
}

/// Stream and strictly parse an XML NFO document from any `io::Read`,
/// extracting distinct actor and director credits without loading the whole
/// file or building a full DOM tree in memory. Dynamic parser state and
/// extracted credits are accounted against the shared R16 memory budget.
///
/// Returns an error on malformed XML, invalid UTF-8/UTF-16, unclosed or
/// mismatched tags, duplicate attributes, or invalid character references so
/// callers can report a scoped failure without affecting other library items.
pub fn parse_nfo_credits_strict_reader<Rd: Read>(reader: Rd) -> R<NfoCredits> {
    let mut mem = NfoStreamMemory::new();
    let mut cursor = StreamingXmlCursor::new(reader, &mut mem)?;
    let mut collector = StreamingNfoCollector::new();
    let mut stack: Vec<ElementFrame> = Vec::new();
    let mut saw_root = false;

    loop {
        if stack.is_empty() {
            cursor.skip_whitespace(&mut mem)?;
            let Some(b) = cursor.peek_byte(&mut mem)? else {
                break;
            };
            if b != b'<' {
                return Err("Character data outside the document element".into());
            }
            cursor.pos += 1;
            if cursor.consume_if_prefix(b"?", &mut mem)? {
                cursor.skip_processing_instruction(&mut mem)?;
                continue;
            }
            if cursor.consume_if_prefix(b"!", &mut mem)? {
                if cursor.consume_if_prefix(b"--", &mut mem)? {
                    cursor.skip_until(b"-->", None, &mut mem)?;
                } else {
                    cursor.skip_until(b">", None, &mut mem)?;
                }
                continue;
            }
            if saw_root {
                let extra_name = cursor.read_name(&mut mem)?;
                return Err(format!(
                    "The document holds more than one element root at <{extra_name}>"
                ));
            }
            saw_root = true;
            open_nfo_element(&mut cursor, &mut stack, &mut collector, &mut mem)?;
        } else {
            let Some(b) = cursor.peek_byte(&mut mem)? else {
                let unclosed = stack.last().map(|f| f.name.as_str()).unwrap_or("");
                return Err(format!("The <{unclosed}> element is not closed"));
            };
            if b == b'<' {
                cursor.pos += 1;
                if cursor.consume_if_prefix(b"/", &mut mem)? {
                    let closing = cursor.read_name(&mut mem)?;
                    let frame = stack.pop().unwrap();
                    mem.sub(std::mem::size_of::<ElementFrame>());
                    let matches = closing == frame.name;
                    mem.sub(closing.len());
                    if !matches {
                        return Err(format!(
                            "The </{closing}> element does not close the <{}> element",
                            frame.name
                        ));
                    }
                    cursor.skip_whitespace(&mut mem)?;
                    cursor.expect_byte(b'>', &mut mem)?;
                    finish_nfo_element(frame, stack.last_mut(), &mut collector, &mut mem)?;
                    continue;
                }
                if cursor.consume_if_prefix(b"!--", &mut mem)? {
                    cursor.skip_until(b"-->", None, &mut mem)?;
                    continue;
                }
                if cursor.consume_if_prefix(b"![CDATA[", &mut mem)? {
                    let capture = stack.last_mut().and_then(ElementFrame::text_buf_mut);
                    cursor.skip_until(b"]]>", capture, &mut mem)?;
                    continue;
                }
                if cursor.consume_if_prefix(b"?", &mut mem)? {
                    cursor.skip_processing_instruction(&mut mem)?;
                    continue;
                }
                open_nfo_element(&mut cursor, &mut stack, &mut collector, &mut mem)?;
            } else {
                let capture = stack.last_mut().and_then(ElementFrame::text_buf_mut);
                cursor.read_text_until_lt(capture, &mut mem)?;
            }
        }
    }

    if !saw_root {
        return Err("The document holds no element".into());
    }
    Ok(collector.credits)
}

/// Strictly parse an XML NFO document and extract distinct actor and director
/// credits. Returns an error on malformed XML, invalid UTF-8/UTF-16, unclosed
/// or mismatched tags, or invalid entities so callers can report a scoped
/// failure without affecting other library items.
pub fn parse_nfo_credits_strict(bytes: &[u8]) -> R<NfoCredits> {
    parse_nfo_credits_strict_reader(io::Cursor::new(bytes))
}

/// Read and strictly validate the NFO credit sidecar associated with one media
/// file (`<stem>.nfo`, or `<folder>/movie.nfo` only when `allow_folder_movie_nfo`
/// is true and `<stem>.nfo` is absent) by streaming directly from disk.
///
/// Returns `Ok(None)` when no sidecar exists, `Ok(Some((nfo_path, credits)))`
/// when a valid sidecar was parsed, or `Err(NfoSidecarError)` when a sidecar
/// exists but cannot be read or is malformed XML.
pub fn read_nfo_credits_sidecar(
    media_path: &Path,
    allow_folder_movie_nfo: bool,
) -> Result<Option<(PathBuf, NfoCredits)>, NfoSidecarError> {
    let mut candidates: Vec<PathBuf> = Vec::with_capacity(2);
    let sibling = media_path.with_extension("nfo");
    if sibling != media_path {
        candidates.push(sibling);
    }
    if allow_folder_movie_nfo {
        if let Some(parent) = media_path.parent() {
            let folder_movie = parent.join("movie.nfo");
            if folder_movie != media_path && !candidates.contains(&folder_movie) {
                candidates.push(folder_movie);
            }
        }
    }

    for nfo_path in candidates {
        match std::fs::symlink_metadata(&nfo_path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                return Err(NfoSidecarError {
                    path: media_path.display().to_string(),
                    nfo_path: nfo_path.display().to_string(),
                    error: format!("cannot inspect NFO sidecar: {e}"),
                });
            }
            Ok(_) => {}
        }
        let meta = match std::fs::metadata(&nfo_path) {
            Ok(meta) => meta,
            Err(e) => {
                return Err(NfoSidecarError {
                    path: media_path.display().to_string(),
                    nfo_path: nfo_path.display().to_string(),
                    error: format!("cannot access NFO sidecar: {e}"),
                });
            }
        };
        if meta.is_dir() {
            continue;
        }
        let file = match File::open(&nfo_path) {
            Ok(file) => file,
            Err(e) => {
                return Err(NfoSidecarError {
                    path: media_path.display().to_string(),
                    nfo_path: nfo_path.display().to_string(),
                    error: format!("cannot read NFO sidecar: {e}"),
                });
            }
        };
        let credits = parse_nfo_credits_strict_reader(file).map_err(|error| NfoSidecarError {
            path: media_path.display().to_string(),
            nfo_path: nfo_path.display().to_string(),
            error,
        })?;
        return Ok(Some((nfo_path, credits)));
    }

    Ok(None)
}

/// Extract actor and director credits from a standard XML NFO document
/// (matching the schema produced by `library_export`).
pub fn parse_nfo_credits(xml: &str) -> (Vec<String>, Vec<String>, BTreeMap<String, String>) {
    let mut actors = Vec::new();
    let mut directors = Vec::new();
    let mut roles = BTreeMap::new();

    for raw in extract_xml_tag_bodies(xml, "director") {
        let decoded = decode_xml_entities(&raw);
        for name in split_credit_names(&decoded) {
            if !directors.iter().any(|d: &String| d.eq_ignore_ascii_case(&name)) {
                directors.push(name);
            }
        }
    }
    for tag in ["actor", "Role"] {
        for block in extract_xml_tag_bodies(xml, tag) {
            let name = extract_xml_tag_bodies(&block, "name")
                .into_iter()
                .next()
                .map(|s| decode_xml_entities(&s))
                .unwrap_or_else(|| decode_xml_entities(&strip_xml_tags(&block)));
            let clean_name = name.split_whitespace().collect::<Vec<_>>().join(" ");
            if clean_name.is_empty() {
                continue;
            }
            if !actors
                .iter()
                .any(|a: &String| a.eq_ignore_ascii_case(&clean_name))
            {
                actors.push(clean_name.clone());
            }
            if let Some(role_raw) = extract_xml_tag_bodies(&block, "role").into_iter().next() {
                let role = decode_xml_entities(&role_raw)
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
                if !role.is_empty() {
                    roles.entry(clean_name).or_insert(role);
                }
            }
        }
    }
    (actors, directors, roles)
}

/// Parse one or more `<movie>`, `<episodedetails>`, `<tvshow>`, or `<item>`
/// records from an XML/NFO metadata source response.
pub fn parse_online_xml_records(xml: &str, source_name: &str) -> Vec<OnlineTitleRecord> {
    let mut records = Vec::new();
    for (tag, format) in [
        ("movie", "movie"),
        ("episodedetails", "episode"),
        ("tvshow", "episode"),
        ("item", "movie"),
    ] {
        for body in extract_xml_tag_bodies(xml, tag) {
            let title = extract_xml_tag_bodies(&body, "title")
                .into_iter()
                .next()
                .map(|s| decode_xml_entities(&s).trim().to_owned())
                .unwrap_or_default();
            if title.is_empty() {
                continue;
            }
            let year = extract_xml_tag_bodies(&body, "year")
                .into_iter()
                .next()
                .and_then(|s| decode_xml_entities(&s).trim().parse::<i64>().ok());
            let external_id = extract_xml_tag_bodies(&body, "id")
                .into_iter()
                .next()
                .or_else(|| extract_xml_tag_bodies(&body, "uniqueid").into_iter().next())
                .map(|s| decode_xml_entities(&s).trim().to_owned())
                .filter(|s| !s.is_empty());
            let genre = extract_xml_tag_bodies(&body, "genre")
                .into_iter()
                .next()
                .map(|s| decode_xml_entities(&s).trim().to_owned())
                .filter(|s| !s.is_empty());
            let plot = extract_xml_tag_bodies(&body, "plot")
                .into_iter()
                .next()
                .or_else(|| extract_xml_tag_bodies(&body, "summary").into_iter().next())
                .map(|s| decode_xml_entities(&s).trim().to_owned())
                .filter(|s| !s.is_empty());
            let (actor_names, directors, roles) = parse_nfo_credits(&body);
            let actors = actor_names
                .into_iter()
                .map(|name| {
                    let role = roles.get(&name).cloned();
                    CreditEntry { name, role }
                })
                .collect();
            records.push(OnlineTitleRecord {
                source: source_name.to_owned(),
                external_id,
                title,
                year,
                format: format.to_owned(),
                actors,
                directors,
                genre,
                plot,
            });
        }
    }
    records
}

/// Parse one JSON object into an [`OnlineTitleRecord`].
pub fn parse_online_json_record(value: &Value, source_name: &str) -> Option<OnlineTitleRecord> {
    let obj = value.as_object()?;
    let title = obj
        .get("title")
        .or_else(|| obj.get("name"))
        .or_else(|| obj.get("original_title"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_owned();
    let year = obj
        .get("year")
        .or_else(|| obj.get("release_year"))
        .and_then(|v| {
            v.as_i64().or_else(|| {
                v.as_str()
                    .and_then(|s| s.trim().get(..4))
                    .and_then(|y| y.parse::<i64>().ok())
            })
        })
        .or_else(|| {
            obj.get("release_date")
                .or_else(|| obj.get("premiered"))
                .and_then(Value::as_str)
                .and_then(|s| s.trim().get(..4))
                .and_then(|y| y.parse::<i64>().ok())
        });
    let external_id = obj
        .get("external_id")
        .or_else(|| obj.get("id"))
        .map(|v| match v {
            Value::String(s) => s.trim().to_owned(),
            Value::Number(n) => n.to_string(),
            _ => String::new(),
        })
        .filter(|s| !s.is_empty());
    let format = obj
        .get("format")
        .or_else(|| obj.get("media_type"))
        .or_else(|| obj.get("type"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "movie".to_owned());
    let genre = obj
        .get("genre")
        .and_then(|v| match v {
            Value::String(s) => Some(s.trim().to_owned()),
            Value::Array(arr) => {
                let joined: Vec<&str> = arr
                    .iter()
                    .filter_map(|x| x.as_str().or_else(|| x.get("name").and_then(Value::as_str)))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                (!joined.is_empty()).then(|| joined.join(", "))
            }
            _ => None,
        })
        .filter(|s| !s.is_empty());
    let plot = obj
        .get("plot")
        .or_else(|| obj.get("overview"))
        .or_else(|| obj.get("summary"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let credits_obj = obj.get("credits").and_then(Value::as_object);
    let mut actors: Vec<CreditEntry> = Vec::new();
    let mut seen_actors: HashSet<String> = HashSet::new();
    let mut push_actor = |raw_name: &str, role: Option<String>| {
        let clean = raw_name.split_whitespace().collect::<Vec<_>>().join(" ");
        if clean.is_empty() {
            return;
        }
        if seen_actors.insert(clean.to_lowercase()) {
            actors.push(CreditEntry {
                name: clean,
                role: role
                    .map(|r| r.split_whitespace().collect::<Vec<_>>().join(" "))
                    .filter(|r| !r.is_empty()),
            });
        }
    };

    for actor_val in [
        obj.get("actors"),
        obj.get("cast"),
        obj.get("actor_credits"),
        credits_obj.and_then(|c| c.get("actors")),
        credits_obj.and_then(|c| c.get("cast")),
    ]
    .into_iter()
    .flatten()
    {
        match actor_val {
            Value::String(s) => {
                for name in split_credit_names(s) {
                    push_actor(&name, None);
                }
            }
            Value::Array(items) => {
                for item in items {
                    match item {
                        Value::String(s) => {
                            for name in split_credit_names(s) {
                                push_actor(&name, None);
                            }
                        }
                        Value::Object(m) => {
                            if let Some(name) = m.get("name").and_then(Value::as_str) {
                                let role = m
                                    .get("role")
                                    .or_else(|| m.get("character"))
                                    .and_then(Value::as_str)
                                    .map(str::to_owned);
                                push_actor(name, role);
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    let mut directors_raw: Vec<String> = Vec::new();
    for dir_val in [
        obj.get("directors"),
        obj.get("director"),
        credits_obj.and_then(|c| c.get("directors")),
        credits_obj.and_then(|c| c.get("director")),
    ]
    .into_iter()
    .flatten()
    {
        match dir_val {
            Value::String(s) => directors_raw.extend(split_credit_names(s)),
            Value::Array(items) => {
                for item in items {
                    match item {
                        Value::String(s) => directors_raw.extend(split_credit_names(s)),
                        Value::Object(m) => {
                            if let Some(name) = m.get("name").and_then(Value::as_str) {
                                directors_raw.push(name.to_owned());
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(crew) = obj
        .get("crew")
        .or_else(|| credits_obj.and_then(|c| c.get("crew")))
        .and_then(Value::as_array)
    {
        for member in crew {
            if let Some(m) = member.as_object() {
                let job = m
                    .get("job")
                    .or_else(|| m.get("role"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if job.eq_ignore_ascii_case("director") {
                    if let Some(name) = m.get("name").and_then(Value::as_str) {
                        directors_raw.push(name.to_owned());
                    }
                }
            }
        }
    }
    let directors = dedupe_names(&directors_raw);

    Some(OnlineTitleRecord {
        source: source_name.to_owned(),
        external_id,
        title,
        year,
        format,
        actors,
        directors,
        genre,
        plot,
    })
}

/// Extract online title records from any standard JSON payload (array,
/// `{results: [...]}`, `{items: [...]}`, `{titles: [...]}`, `{Search: [...]}`,
/// or a single object).
pub fn parse_online_json_records(value: &Value, source_name: &str) -> Vec<OnlineTitleRecord> {
    let mut out = Vec::new();
    match value {
        Value::Array(items) => {
            for item in items {
                if let Some(rec) = parse_online_json_record(item, source_name) {
                    out.push(rec);
                }
            }
        }
        Value::Object(map) => {
            for key in ["results", "items", "titles", "movies", "Search", "data"] {
                if let Some(Value::Array(items)) = map.get(key) {
                    for item in items {
                        if let Some(rec) = parse_online_json_record(item, source_name) {
                            out.push(rec);
                        }
                    }
                    return out;
                }
            }
            if let Some(rec) = parse_online_json_record(value, source_name) {
                out.push(rec);
            }
        }
        _ => {}
    }
    out
}

/// One configured metadata source fetch task for concurrent execution.
#[derive(Debug, Clone)]
pub struct MetadataFetchTask {
    pub source: MetadataSource,
    pub url: String,
    pub timeout: Duration,
}

/// Incremental event emitted while fetching multiple metadata sources concurrently.
#[derive(Debug, Clone)]
pub enum ConcurrentFetchEvent {
    Record {
        source_index: usize,
        record_index: usize,
        record: OnlineTitleRecord,
    },
    SourceError {
        source_index: usize,
        source_name: String,
        error: String,
    },
}

/// Measured execution summary of a concurrent multi-source metadata fetch run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConcurrentFetchStats {
    pub total_sources: usize,
    pub worker_count: usize,
    pub peak_in_flight: usize,
    pub records_fetched: usize,
    pub failed_sources: usize,
}

/// Cancel/progress polling interval for the concurrent-fetch consumer loop.
///
/// The consumer wakes on this interval while workers are still fetching so a
/// cancellation request is noticed promptly instead of waiting for the next
/// event. This reuses the codebase's existing cited cancellation interval:
/// the 20 ms (1/50 s) real-time frame pace that `bitcrusher_media.rs` paces
/// hardware playback by — the "RFC 6716 standard 20 ms interactive audio
/// frame duration" — documented in `docs/audio-bitcrusher.md`.
const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Aggregate in-flight metadata memory for one concurrent fetch run, charged
/// against the existing shared R16 memory budget as a single [`BudgetLease`].
///
/// Every concurrent worker draws from this one shared reservation instead of
/// each multiplying the system ceiling: raw response bytes held by workers and
/// parsed records queued for the caller are accounted together, so the
/// aggregate of concurrently resident metadata bytes stays inside the shared
/// budget at any worker count. The explicit user worker count is never capped
/// by the budget; a worker that cannot draw enough budget fails with a
/// truthful scoped error while the other sources continue.
pub struct AggregateMetadataBudget {
    state: Mutex<AggregateMetadataState>,
}

struct AggregateMetadataState {
    lease: BudgetLease,
    raw_bytes: u64,
    queued_bytes: u64,
}

impl AggregateMetadataBudget {
    /// Ledger scope identifying this run's aggregate reservation.
    const SCOPE: &'static str = "actor-director-metadata-fetch";

    /// An empty aggregate reservation; workers draw from it as they read.
    pub fn new() -> Self {
        Self {
            state: Mutex::new(AggregateMetadataState {
                lease: BudgetLease::empty(),
                raw_bytes: 0,
                queued_bytes: 0,
            }),
        }
    }

    /// Charge `bytes` of raw response memory held by a concurrent worker
    /// against the aggregate reservation. Returns a truthful scoped error
    /// when the aggregate exceeds the active shared memory budget.
    pub fn charge_raw(&self, bytes: u64) -> Result<(), String> {
        self.charge(true, bytes)
    }

    /// Charge `bytes` of parsed-record memory queued for the caller against
    /// the same aggregate reservation.
    pub fn charge_queued(&self, bytes: u64) -> Result<(), String> {
        self.charge(false, bytes)
    }

    /// Release `bytes` of raw response memory once the owning source finished.
    pub fn release_raw(&self, bytes: u64) {
        self.release(true, bytes)
    }

    /// Release `bytes` of queued parsed-record memory once the caller
    /// consumed them.
    pub fn release_queued(&self, bytes: u64) {
        self.release(false, bytes)
    }

    fn charge(&self, raw: bool, bytes: u64) -> Result<(), String> {
        let mut state = self.lock_state();
        if raw {
            state.raw_bytes = state.raw_bytes.saturating_add(bytes);
        } else {
            state.queued_bytes = state.queued_bytes.saturating_add(bytes);
        }
        let total = state.raw_bytes.saturating_add(state.queued_bytes);
        if let Err(err) = state.lease.resize(Self::SCOPE, total, false) {
            // Roll the counters back so they mirror the retained reservation.
            if raw {
                state.raw_bytes = state.raw_bytes.saturating_sub(bytes);
            } else {
                state.queued_bytes = state.queued_bytes.saturating_sub(bytes);
            }
            return Err(err);
        }
        Ok(())
    }

    fn release(&self, raw: bool, bytes: u64) {
        let mut state = self.lock_state();
        if raw {
            state.raw_bytes = state.raw_bytes.saturating_sub(bytes);
        } else {
            state.queued_bytes = state.queued_bytes.saturating_sub(bytes);
        }
        let total = state.raw_bytes.saturating_add(state.queued_bytes);
        let _ = state.lease.resize(Self::SCOPE, total, false);
    }

    fn lock_state(&self) -> MutexGuard<'_, AggregateMetadataState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Default for AggregateMetadataBudget {
    fn default() -> Self {
        Self::new()
    }
}

/// Tracks one source's raw response bytes inside the [`AggregateMetadataBudget`]
/// and releases exactly those bytes when the source finishes (success or
/// failure), so a failing source never leaks its draw on the shared budget.
struct SourceRawCharge<'a> {
    budget: &'a AggregateMetadataBudget,
    bytes: u64,
}

impl<'a> SourceRawCharge<'a> {
    fn new(budget: &'a AggregateMetadataBudget) -> Self {
        Self { budget, bytes: 0 }
    }

    /// Charge `bytes` just read for this source against the aggregate budget.
    fn charge(&mut self, bytes: u64) -> Result<(), String> {
        self.budget.charge_raw(bytes)?;
        self.bytes = self.bytes.saturating_add(bytes);
        Ok(())
    }
}

impl Drop for SourceRawCharge<'_> {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.budget.release_raw(self.bytes);
        }
    }
}

/// Approximate in-flight heap bytes of one parsed record queued for the
/// caller: the record struct itself plus every owned string field's UTF-8
/// length and each actor entry.
fn record_in_flight_bytes(record: &OnlineTitleRecord) -> u64 {
    let mut bytes = std::mem::size_of::<OnlineTitleRecord>() as u64;
    bytes += record.source.len() as u64;
    bytes += record.title.len() as u64;
    bytes += record.format.len() as u64;
    if let Some(id) = &record.external_id {
        bytes += id.len() as u64;
    }
    for entry in &record.actors {
        bytes += entry.name.len() as u64;
        if let Some(role) = &entry.role {
            bytes += role.len() as u64;
        }
    }
    for director in &record.directors {
        bytes += director.len() as u64;
    }
    if let Some(genre) = &record.genre {
        bytes += genre.len() as u64;
    }
    if let Some(plot) = &record.plot {
        bytes += plot.len() as u64;
    }
    bytes
}

/// Fetch multiple metadata sources concurrently across up to `requested_workers`
/// threads (honoring explicit user worker counts without capping them to CPU
/// core count, bounded only by the number of source tasks; a zero-worker
/// request still runs one worker because the pool is never empty).
///
/// Records and per-source errors are streamed to `on_event` on the caller's
/// thread as soon as they arrive. One failing source emits a scoped
/// [`ConcurrentFetchEvent::SourceError`] and never discards results from other
/// sources.
///
/// The aggregate in-flight metadata memory of the whole run — raw response
/// bytes held by every worker plus records queued for the caller — is charged
/// against the existing shared R16 memory budget as a single
/// [`AggregateMetadataBudget`] reservation, so the aggregate stays inside the
/// shared budget at any worker count instead of each worker multiplying the
/// system ceiling.
pub fn fetch_multiple_sources_concurrent(
    tasks: &[MetadataFetchTask],
    requested_workers: usize,
    cancel: Option<&AtomicBool>,
    on_event: &mut dyn FnMut(ConcurrentFetchEvent) -> R<()>,
) -> R<ConcurrentFetchStats> {
    if tasks.is_empty() {
        return Ok(ConcurrentFetchStats::default());
    }
    check_cancelled(cancel)?;

    // The worker pool is never empty: even a zero-worker request runs one
    // worker, and the pool is bounded only by the number of source tasks.
    let pool = requested_workers.max(1).min(tasks.len());
    if pool <= 1 {
        // A single worker still draws from the same shared-budget reservation
        // so the serial path accounts its in-flight metadata identically.
        let budget = AggregateMetadataBudget::new();
        let mut records_fetched = 0usize;
        let mut failed_sources = 0usize;
        for (source_index, task) in tasks.iter().enumerate() {
            check_cancelled(cancel)?;
            let mut record_index = 0usize;
            let mut callback_err: Option<String> = None;
            let res = fetch_online_records_streaming(
                &task.source,
                &task.url,
                task.timeout,
                cancel,
                &mut |record| {
                    let seq = record_index;
                    record_index += 1;
                    records_fetched += 1;
                    if let Err(err) = on_event(ConcurrentFetchEvent::Record {
                        source_index,
                        record_index: seq,
                        record,
                    }) {
                        callback_err = Some(err.clone());
                        return Err(err);
                    }
                    Ok(())
                },
                Some(&budget),
            );
            if let Some(err) = callback_err {
                return Err(err);
            }
            if let Err(err_msg) = res {
                check_cancelled(cancel)?;
                failed_sources += 1;
                on_event(ConcurrentFetchEvent::SourceError {
                    source_index,
                    source_name: task.source.name.clone(),
                    error: err_msg,
                })?;
            }
        }
        return Ok(ConcurrentFetchStats {
            total_sources: tasks.len(),
            worker_count: 1,
            peak_in_flight: 1,
            records_fetched,
            failed_sources,
        });
    }

    let next_index = AtomicUsize::new(0);
    let in_flight = AtomicUsize::new(0);
    let peak_in_flight = AtomicUsize::new(0);
    let effective_cancel =
        AtomicBool::new(cancel.is_some_and(|flag| flag.load(Ordering::Acquire)));
    let (tx, rx) = mpsc::channel::<ConcurrentFetchEvent>();

    // One aggregate reservation in the existing shared R16 memory budget
    // covers the in-flight metadata of every concurrent worker, including
    // the records queued for the caller, so the aggregate stays inside the
    // shared budget instead of each worker multiplying the system ceiling.
    let budget = AggregateMetadataBudget::new();

    let mut spawned = 0usize;
    let mut records_fetched = 0usize;
    let mut failed_sources = 0usize;
    let mut callback_err: Option<String> = None;

    std::thread::scope(|scope| {
        for _ in 0..pool {
            let tx_worker = tx.clone();
            let tasks_ref = tasks;
            let next_ref = &next_index;
            let in_flight_ref = &in_flight;
            let peak_ref = &peak_in_flight;
            let cancel_ref = &effective_cancel;
            let budget_ref = &budget;
            let ext_cancel = cancel;
            let spawn_result = std::thread::Builder::new()
                .name("metadata-fetch".to_owned())
                .spawn_scoped(scope, move || loop {
                    if cancel_ref.load(Ordering::Acquire)
                        || ext_cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
                        || disc_os_ffi::fs::shutdown_requested()
                    {
                        break;
                    }
                    let source_index = next_ref.fetch_add(1, Ordering::Relaxed);
                    if source_index >= tasks_ref.len() {
                        break;
                    }
                    let active = in_flight_ref.fetch_add(1, Ordering::AcqRel) + 1;
                    peak_ref.fetch_max(active, Ordering::AcqRel);

                    let task = &tasks_ref[source_index];
                    let mut record_index = 0usize;
                    let res = fetch_online_records_streaming(
                        &task.source,
                        &task.url,
                        task.timeout,
                        Some(cancel_ref),
                        &mut |record| {
                            let seq = record_index;
                            record_index += 1;
                            // The parsed record occupies memory from the moment
                            // it is queued for the caller until it is delivered,
                            // so draw it from the shared aggregate budget too.
                            budget_ref
                                .charge_queued(record_in_flight_bytes(&record))
                                .map_err(|err| {
                                    format!(
                                        "{NAME}: queued metadata records from {}: {err}",
                                        task.source.name
                                    )
                                })?;
                            tx_worker
                                .send(ConcurrentFetchEvent::Record {
                                    source_index,
                                    record_index: seq,
                                    record,
                                })
                                .map_err(|_| format!("{NAME}: cancelled"))
                        },
                        Some(budget_ref),
                    );
                    in_flight_ref.fetch_sub(1, Ordering::AcqRel);

                    if let Err(err_msg) = res {
                        let is_cancelled = cancel_ref.load(Ordering::Acquire)
                            || ext_cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
                            || disc_os_ffi::fs::shutdown_requested();
                        if !is_cancelled {
                            let _ = tx_worker.send(ConcurrentFetchEvent::SourceError {
                                source_index,
                                source_name: task.source.name.clone(),
                                error: err_msg,
                            });
                        }
                    }
                });
            if spawn_result.is_ok() {
                spawned += 1;
            } else {
                break;
            }
        }
        drop(tx);

        if spawned == 0 {
            drop(rx);
            // Graceful fallback to sequential execution on the caller thread
            // if the OS refused every worker thread spawn.
            for (source_index, task) in tasks.iter().enumerate() {
                if let Err(err) = check_cancelled(cancel) {
                    callback_err = Some(err);
                    break;
                }
                let mut record_index = 0usize;
                let mut local_cb_err: Option<String> = None;
                let res = fetch_online_records_streaming(
                    &task.source,
                    &task.url,
                    task.timeout,
                    cancel,
                    &mut |record| {
                        let seq = record_index;
                        record_index += 1;
                        records_fetched += 1;
                        if let Err(err) = on_event(ConcurrentFetchEvent::Record {
                            source_index,
                            record_index: seq,
                            record,
                        }) {
                            local_cb_err = Some(err.clone());
                            return Err(err);
                        }
                        Ok(())
                    },
                    Some(&budget),
                );
                if let Some(err) = local_cb_err {
                    callback_err = Some(err);
                    break;
                }
                if let Err(err_msg) = res {
                    if let Err(err) = check_cancelled(cancel) {
                        callback_err = Some(err);
                        break;
                    }
                    failed_sources += 1;
                    if let Err(err) = on_event(ConcurrentFetchEvent::SourceError {
                        source_index,
                        source_name: task.source.name.clone(),
                        error: err_msg,
                    }) {
                        callback_err = Some(err);
                        break;
                    }
                }
            }
            peak_in_flight.store(1, Ordering::Release);
            spawned = 1;
            return;
        }

        loop {
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
                || disc_os_ffi::fs::shutdown_requested()
            {
                effective_cancel.store(true, Ordering::Release);
                callback_err = Some(format!("{NAME}: cancelled"));
                break;
            }
            match rx.recv_timeout(CANCEL_POLL_INTERVAL) {
                Ok(event) => {
                    let queued_bytes = match &event {
                        ConcurrentFetchEvent::Record { record, .. } => {
                            records_fetched += 1;
                            Some(record_in_flight_bytes(record))
                        }
                        ConcurrentFetchEvent::SourceError { .. } => {
                            failed_sources += 1;
                            None
                        }
                    };
                    if let Err(err) = on_event(event) {
                        effective_cancel.store(true, Ordering::Release);
                        callback_err = Some(err);
                        break;
                    }
                    // The record left the queue and is now owned by the
                    // caller, so release its draw on the aggregate budget.
                    if let Some(bytes) = queued_bytes {
                        budget.release_queued(bytes);
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        drop(rx);
    });

    if let Some(err) = callback_err {
        return Err(err);
    }
    check_cancelled(cancel)?;

    Ok(ConcurrentFetchStats {
        total_sources: tasks.len(),
        worker_count: spawned,
        peak_in_flight: peak_in_flight.load(Ordering::Acquire),
        records_fetched,
        failed_sources,
    })
}

/// Fetch records from a configured online metadata source (`http://`,
/// `https://`, `file://`, or local path) and stream every parsed record to
/// `on_record` as it arrives. Any returned error is redacted so the source
/// auth token can never leak into responses or logs.
pub fn fetch_online_records_streaming(
    source: &MetadataSource,
    url: &str,
    timeout: Duration,
    cancel: Option<&AtomicBool>,
    on_record: &mut dyn FnMut(OnlineTitleRecord) -> R<()>,
    budget: Option<&AggregateMetadataBudget>,
) -> R<usize> {
    let secret_slice = source
        .auth_token
        .as_ref()
        .map(ProtectedCredential::expose)
        .filter(|s| !s.is_empty());
    let result =
        fetch_online_records_streaming_inner(source, url, timeout, cancel, on_record, budget);
    result.map_err(|err| match secret_slice {
        Some(secret) => redact_credential_text(&err, &[secret]),
        None => err,
    })
}

fn fetch_online_records_streaming_inner(
    source: &MetadataSource,
    url: &str,
    timeout: Duration,
    cancel: Option<&AtomicBool>,
    on_record: &mut dyn FnMut(OnlineTitleRecord) -> R<()>,
    budget: Option<&AggregateMetadataBudget>,
) -> R<usize> {
    validate_source_url(url)?;
    check_cancelled(cancel)?;
    // This source's raw response bytes are charged against the shared
    // aggregate budget and released exactly when this function returns,
    // whether it succeeds or fails.
    let mut raw_charge = budget.map(|b| SourceRawCharge::new(b));
    let (mime, mut reader) = open_metadata_stream(source, url, timeout, cancel)?;
    let format = resolve_effective_format(&source.format, &mime, url);
    let mut count = 0usize;

    if format == "ndjson" {
        let mut line = String::new();
        let ceiling = crate::memory_budget::shared_policy().system_ceiling();
        let mut total_bytes = 0u64;
        loop {
            check_cancelled(cancel)?;
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| format!("{NAME}: reading stream from {}: {e}", source.name))?;
            if n == 0 {
                break;
            }
            total_bytes = total_bytes.saturating_add(n as u64);
            if total_bytes > ceiling {
                return Err(format!(
                    "{NAME}: online metadata response from {} exceeded active memory budget",
                    source.name
                ));
            }
            if let Some(charge) = raw_charge.as_mut() {
                charge.charge(n as u64).map_err(|err| {
                    format!("{NAME}: reading stream from {}: {err}", source.name)
                })?;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let parsed: Value = serde_json::from_str(trimmed).map_err(|e| {
                format!("{NAME}: invalid NDJSON line from {}: {e}", source.name)
            })?;
            for rec in parse_online_json_records(&parsed, &source.name) {
                check_cancelled(cancel)?;
                on_record(rec)?;
                count += 1;
            }
        }
        return Ok(count);
    }

    let bytes = read_bounded_stream(&mut reader, &source.name, cancel, raw_charge.as_mut())?;
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("{NAME}: metadata source {} returned non-UTF-8 data", source.name))?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(0);
    }
    if format == "xml_nfo" || (format == "auto" && trimmed.starts_with('<')) {
        for rec in parse_online_xml_records(trimmed, &source.name) {
            check_cancelled(cancel)?;
            on_record(rec)?;
            count += 1;
        }
        return Ok(count);
    }

    // Try standard JSON first; if that fails and the text has multiple lines,
    // fall back to NDJSON automatically in `auto` mode.
    match serde_json::from_str::<Value>(trimmed) {
        Ok(value) => {
            for rec in parse_online_json_records(&value, &source.name) {
                check_cancelled(cancel)?;
                on_record(rec)?;
                count += 1;
            }
            Ok(count)
        }
        Err(json_err) if format == "auto" => {
            let mut parsed_any = false;
            for line in trimmed.lines() {
                let l = line.trim();
                if l.is_empty() {
                    continue;
                }
                let val: Value = serde_json::from_str(l).map_err(|_| {
                    format!(
                        "{NAME}: metadata source {} returned invalid JSON: {json_err}",
                        source.name
                    )
                })?;
                parsed_any = true;
                for rec in parse_online_json_records(&val, &source.name) {
                    check_cancelled(cancel)?;
                    on_record(rec)?;
                    count += 1;
                }
            }
            if !parsed_any {
                return Err(format!(
                    "{NAME}: metadata source {} returned invalid JSON: {json_err}",
                    source.name
                ));
            }
            Ok(count)
        }
        Err(json_err) => Err(format!(
            "{NAME}: metadata source {} returned invalid JSON: {json_err}",
            source.name
        )),
    }
}

fn check_cancelled(cancel: Option<&AtomicBool>) -> R<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
        || disc_os_ffi::fs::shutdown_requested()
    {
        Err(format!("{NAME}: cancelled"))
    } else {
        Ok(())
    }
}

fn resolve_effective_format(configured: &str, mime: &str, url: &str) -> &'static str {
    match configured {
        "json" => "json",
        "ndjson" => "ndjson",
        "xml_nfo" => "xml_nfo",
        _ => {
            let mime_lower = mime.to_ascii_lowercase();
            let path_part = url.split(['?', '#']).next().unwrap_or(url).to_ascii_lowercase();
            if mime_lower.contains("ndjson")
                || mime_lower.contains("jsonl")
                || path_part.ends_with(".ndjson")
                || path_part.ends_with(".jsonl")
            {
                "ndjson"
            } else if mime_lower.contains("xml")
                || path_part.ends_with(".xml")
                || path_part.ends_with(".nfo")
            {
                "xml_nfo"
            } else {
                "auto"
            }
        }
    }
}

fn read_bounded_stream(
    reader: &mut dyn Read,
    source_name: &str,
    cancel: Option<&AtomicBool>,
    mut charge: Option<&mut SourceRawCharge>,
) -> R<Vec<u8>> {
    let ceiling = crate::memory_budget::shared_policy().system_ceiling();
    let mut out = Vec::new();
    let mut buf = [0u8; 16_384];
    loop {
        check_cancelled(cancel)?;
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("{NAME}: reading response from {source_name}: {e}"))?;
        if n == 0 {
            break;
        }
        if (out.len() as u64).saturating_add(n as u64) > ceiling {
            return Err(format!(
                "{NAME}: response from {source_name} exceeded active memory budget"
            ));
        }
        // Draw these bytes from the shared aggregate budget as they arrive so
        // the run fails truthfully instead of reading past the budget.
        if let Some(charge) = charge.as_mut() {
            charge.charge(n as u64).map_err(|err| {
                format!("{NAME}: reading response from {source_name}: {err}")
            })?;
        }
        out.extend_from_slice(&buf[..n]);
    }
    Ok(out)
}

trait StreamSocket: Read + Write {}
impl<T: Read + Write> StreamSocket for T {}

fn read_http_line(reader: &mut impl BufRead) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    reader.take(65_536).read_until(b'\n', &mut out)?;
    if !out.ends_with(b"\n") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Missing or oversized HTTP line",
        ));
    }
    Ok(out)
}

struct HttpBodyReader<R> {
    reader: R,
    left: Option<u64>,
    chunked: bool,
    finished: bool,
}

impl<R: BufRead> Read for HttpBodyReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        use io::{Error, ErrorKind};
        if buf.is_empty() || self.finished {
            return Ok(0);
        }
        if self.left == Some(0) {
            if !self.chunked {
                return Ok(0);
            }
            let header = read_http_line(&mut self.reader)?;
            let size = String::from_utf8_lossy(&header);
            let len = u64::from_str_radix(size.split(';').next().unwrap_or("").trim(), 16)
                .map_err(|_| Error::new(ErrorKind::InvalidData, "Invalid HTTP chunk length"))?;
            if len == 0 {
                self.finished = true;
                while read_http_line(&mut self.reader)? != b"\r\n" {}
                return Ok(0);
            }
            self.left = Some(len);
        }
        let take = buf.len().min(self.left.unwrap_or(u64::MAX) as usize);
        let n = self.reader.read(&mut buf[..take])?;
        if let Some(left) = &mut self.left {
            if n == 0 {
                return Err(Error::new(ErrorKind::UnexpectedEof, "Truncated HTTP body"));
            }
            *left -= n as u64;
            if self.chunked && *left == 0 && read_http_line(&mut self.reader)? != b"\r\n" {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    "Invalid HTTP chunk delimiter",
                ));
            }
        }
        Ok(n)
    }
}

fn open_metadata_stream(
    source: &MetadataSource,
    initial_url: &str,
    timeout: Duration,
    cancel: Option<&AtomicBool>,
) -> R<(String, BufReader<Box<dyn Read>>)> {
    if timeout.is_zero() {
        return Err(format!("{NAME}: timeout_ms must be greater than zero"));
    }
    if !(initial_url.starts_with("http://") || initial_url.starts_with("https://")) {
        let path = if let Some(rest) = initial_url.strip_prefix("file://") {
            let decoded = percent_decode(rest);
            #[cfg(windows)]
            let p = PathBuf::from(decoded.strip_prefix('/').unwrap_or(&decoded));
            #[cfg(not(windows))]
            let p = PathBuf::from(decoded);
            p
        } else {
            PathBuf::from(initial_url)
        };
        if !path.is_file() {
            return Err(format!(
                "{NAME}: metadata source file unavailable: {}",
                path.display()
            ));
        }
        let file = File::open(&path)
            .map_err(|e| format!("{NAME}: opening {}: {e}", path.display()))?;
        return Ok((String::new(), BufReader::new(Box::new(file))));
    }

    let mut current = initial_url.to_owned();
    let mut visited: HashSet<String> = HashSet::new();
    for _ in 0..=8 {
        check_cancelled(cancel)?;
        if !visited.insert(current.clone()) {
            return Err(format!("{NAME}: HTTP redirect loop from {}", source.name));
        }
        let (https, host, port, authority, target) = parse_http_url(&current)?;
        let mut stream: Box<dyn StreamSocket> = if https {
            let tls = TlsStream::connect(&host, port, timeout, false)
                .map_err(|e| format!("{NAME}: TLS connection to {host}:{port} failed: {e}"))?;
            let _ = tls.set_read_timeout(Some(timeout));
            Box::new(tls)
        } else {
            let mut connected = Err(format!("{NAME}: no reachable address for {host}:{port}"));
            let addrs: Vec<_> = (host.as_str(), port)
                .to_socket_addrs()
                .map_err(|e| format!("{NAME}: DNS resolution failed for {host}: {e}"))?
                .collect();
            for addr in addrs {
                match TcpStream::connect_timeout(&addr, timeout) {
                    Ok(tcp) => {
                        connected = Ok(tcp);
                        break;
                    }
                    Err(e) => {
                        connected = Err(format!("{NAME}: connection to {host}:{port} failed: {e}"));
                    }
                }
            }
            let tcp = connected?;
            tcp.set_read_timeout(Some(timeout))
                .map_err(|e| format!("{NAME}: read timeout: {e}"))?;
            tcp.set_write_timeout(Some(timeout))
                .map_err(|e| format!("{NAME}: write timeout: {e}"))?;
            Box::new(tcp)
        };

        let mut req_headers = format!(
            "GET {target} HTTP/1.1\r\nHost: {authority}\r\nAccept: application/x-ndjson, application/json, application/xml, text/xml, */*\r\nAccept-Encoding: identity\r\nConnection: close\r\n"
        );
        if let (Some(header), Some(token)) = (&source.auth_header, &source.auth_token) {
            let exposed = token.expose();
            if !header.is_empty() && !exposed.is_empty() {
                req_headers.push_str(&format!("{header}: {exposed}\r\n"));
            }
        }
        req_headers.push_str("\r\n");
        let mut req_bytes = req_headers.into_bytes();
        let write_res = stream
            .write_all(&req_bytes)
            .map_err(|e| format!("{NAME}: sending request to {host}: {e}"))
            .and_then(|_| {
                stream
                    .flush()
                    .map_err(|e| format!("{NAME}: flushing request to {host}: {e}"))
            });
        for byte in &mut req_bytes {
            *byte = 0;
        }
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
        write_res?;

        let mut reader = BufReader::new(stream);
        let mut raw = read_http_line(&mut reader)
            .map_err(|e| format!("{NAME}: reading status from {host}: {e}"))?;
        loop {
            let line = read_http_line(&mut reader)
                .map_err(|e| format!("{NAME}: reading headers from {host}: {e}"))?;
            raw.extend_from_slice(&line);
            if raw.len() > 65_536 {
                return Err(format!("{NAME}: oversized HTTP headers from {host}"));
            }
            if line == b"\r\n" || line == b"\n" {
                break;
            }
        }
        let mut parsed_headers = [httparse::EMPTY_HEADER; 128];
        let mut response = httparse::Response::new(&mut parsed_headers);
        if response
            .parse(&raw)
            .map_err(|e| format!("{NAME}: malformed HTTP response from {host}: {e}"))?
            .is_partial()
        {
            return Err(format!("{NAME}: truncated HTTP headers from {host}"));
        }
        let header = |name: &str| -> String {
            response
                .headers
                .iter()
                .find(|h| h.name.eq_ignore_ascii_case(name))
                .map(|h| String::from_utf8_lossy(h.value).trim().to_owned())
                .unwrap_or_default()
        };
        let code = response
            .code
            .ok_or_else(|| format!("{NAME}: missing HTTP status from {host}"))?;
        if matches!(code, 301 | 302 | 303 | 307 | 308) {
            let loc = header("location");
            if loc.is_empty() {
                return Err(format!("{NAME}: redirect without Location header from {host}"));
            }
            current = resolve_redirect(&current, &loc)?;
            continue;
        }
        if code != 200 {
            return Err(format!(
                "{NAME}: metadata source {} returned HTTP {code}",
                source.name
            ));
        }
        let chunked = match header("transfer-encoding").to_ascii_lowercase().as_str() {
            "" | "identity" => false,
            "chunked" => true,
            other => {
                return Err(format!(
                    "{NAME}: unsupported Transfer-Encoding {other:?} from {}",
                    source.name
                ))
            }
        };
        let length = header("content-length");
        let left = if chunked {
            Some(0)
        } else if length.is_empty() {
            None
        } else {
            Some(
                length
                    .parse::<u64>()
                    .map_err(|e| format!("{NAME}: invalid Content-Length from {host}: {e}"))?,
            )
        };
        let mime = header("content-type")
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let body: Box<dyn Read> = Box::new(HttpBodyReader {
            reader,
            left,
            chunked,
            finished: false,
        });
        return Ok((mime, BufReader::new(body)));
    }
    Err(format!("{NAME}: too many HTTP redirects from {}", source.name))
}

fn parse_http_url(url: &str) -> R<(bool, String, u16, String, String)> {
    let (https, rest, default_port) = if let Some(r) = url.strip_prefix("https://") {
        (true, r, 443u16)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r, 80u16)
    } else {
        return Err(format!("{NAME}: expected http:// or https:// URL"));
    };
    let no_frag = rest.split('#').next().unwrap_or(rest);
    let (authority, target) = match no_frag.find(['/', '?']) {
        Some(idx) => {
            let auth = &no_frag[..idx];
            let tail = &no_frag[idx..];
            let path = if tail.starts_with('?') {
                format!("/{tail}")
            } else {
                tail.to_owned()
            };
            (auth, path)
        }
        None => (no_frag, "/".to_owned()),
    };
    if authority.is_empty() {
        return Err(format!("{NAME}: URL missing host"));
    }
    let (host, port) = if let Some(bracket_end) = authority.find(']') {
        if !authority.starts_with('[') {
            return Err(format!("{NAME}: invalid IPv6 host in URL"));
        }
        let host = authority[1..bracket_end].to_owned();
        let rest_port = &authority[bracket_end + 1..];
        let port = if let Some(p) = rest_port.strip_prefix(':') {
            p.parse::<u16>()
                .map_err(|_| format!("{NAME}: invalid port in URL"))?
        } else if rest_port.is_empty() {
            default_port
        } else {
            return Err(format!("{NAME}: invalid host/port syntax in URL"));
        };
        (host, port)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        let port = p
            .parse::<u16>()
            .map_err(|_| format!("{NAME}: invalid port in URL"))?;
        (h.to_owned(), port)
    } else {
        (authority.to_owned(), default_port)
    };
    Ok((https, host, port, authority.to_owned(), target))
}

fn resolve_redirect(base: &str, location: &str) -> R<String> {
    if location.starts_with("http://") || location.starts_with("https://") {
        validate_source_url(location)?;
        return Ok(location.to_owned());
    }
    let (https, _host, _port, authority, _target) = parse_http_url(base)?;
    let scheme = if https { "https" } else { "http" };
    if location.starts_with('/') {
        Ok(format!("{scheme}://{authority}{location}"))
    } else {
        Ok(format!("{scheme}://{authority}/{location}"))
    }
}

fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn extract_xml_tag_bodies(xml: &str, tag: &str) -> Vec<String> {
    let open_prefix = format!("<{tag}");
    let close_tag = format!("</{tag}>");
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(pos) = rest.find(&open_prefix) {
        let after_name = &rest[pos + open_prefix.len()..];
        let next_char = after_name.chars().next();
        if !matches!(next_char, Some('>' | ' ' | '\t' | '\n' | '\r' | '/')) {
            rest = after_name;
            continue;
        }
        let Some(open_end) = after_name.find('>') else {
            break;
        };
        if after_name[..open_end].trim_end().ends_with('/') {
            rest = &after_name[open_end + 1..];
            continue;
        }
        let content_start = &after_name[open_end + 1..];
        let Some(close_pos) = content_start.find(&close_tag) else {
            break;
        };
        out.push(content_start[..close_pos].to_owned());
        rest = &content_start[close_pos + close_tag.len()..];
    }
    out
}

fn strip_xml_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn decode_xml_entities(raw: &str) -> String {
    raw.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

/// Write or update `<director>` and `<actor>` entries in a sibling `.nfo`
/// XML file while preserving all other tags in an existing NFO file.
pub fn write_nfo_credits_sidecar(
    media_path: &Path,
    title: &str,
    year: Option<i64>,
    record: &CreditEditRecord,
) -> R<PathBuf> {
    let nfo_path = media_path.with_extension("nfo");
    let escape = |text: &str| -> String {
        text.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
            .replace('\'', "&apos;")
    };
    let mut credit_lines = String::new();
    for director in &record.directors {
        credit_lines.push_str(&format!("  <director>{}</director>\n", escape(director)));
    }
    for actor in &record.actors {
        credit_lines.push_str("  <actor>\n");
        credit_lines.push_str(&format!("    <name>{}</name>\n", escape(actor)));
        if let Some(role) = record.actor_roles.get(actor) {
            credit_lines.push_str(&format!("    <role>{}</role>\n", escape(role)));
        }
        credit_lines.push_str("  </actor>\n");
    }

    let content = if nfo_path.is_file() {
        let existing = std::fs::read_to_string(&nfo_path)
            .map_err(|e| format!("{NAME}: reading {}: {e}", nfo_path.display()))?;
        let stripped = remove_xml_elements(&remove_xml_elements(&existing, "director"), "actor");
        if let Some(pos) = stripped
            .rfind("</movie>")
            .or_else(|| stripped.rfind("</episodedetails>"))
            .or_else(|| stripped.rfind("</tvshow>"))
        {
            format!("{}{}{}", &stripped[..pos], credit_lines, &stripped[pos..])
        } else {
            format!("{stripped}\n{credit_lines}")
        }
    } else {
        let mut doc = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<movie>\n");
        doc.push_str(&format!("  <title>{}</title>\n", escape(title)));
        if let Some(y) = year {
            doc.push_str(&format!("  <year>{y}</year>\n"));
        }
        doc.push_str(&credit_lines);
        doc.push_str("</movie>\n");
        doc
    };

    let tmp = nfo_path.with_file_name(format!(
        ".{}.nfo-tmp-{}-{}",
        nfo_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("item"),
        std::process::id(),
        now_ns()
    ));
    std::fs::write(&tmp, content.as_bytes())
        .map_err(|e| format!("{NAME}: writing {}: {e}", tmp.display()))?;
    if let Err(error) = std::fs::rename(&tmp, &nfo_path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{NAME}: replacing {}: {error}", nfo_path.display()));
    }
    Ok(nfo_path)
}

fn remove_xml_elements(xml: &str, tag: &str) -> String {
    let open_prefix = format!("<{tag}");
    let close_tag = format!("</{tag}>");
    let mut out = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(pos) = rest.find(&open_prefix) {
        let after_name = &rest[pos + open_prefix.len()..];
        if !matches!(
            after_name.chars().next(),
            Some('>' | ' ' | '\t' | '\n' | '\r' | '/')
        ) {
            out.push_str(&rest[..pos + open_prefix.len()]);
            rest = after_name;
            continue;
        }
        let Some(open_end) = after_name.find('>') else {
            break;
        };
        // Trim leading spaces on the line before the removed tag.
        let prefix = &rest[..pos];
        let trimmed_prefix = prefix.trim_end_matches([' ', '\t']);
        out.push_str(trimmed_prefix);
        if after_name[..open_end].trim_end().ends_with('/') {
            let tail = &after_name[open_end + 1..];
            rest = tail.strip_prefix("\r\n").or_else(|| tail.strip_prefix('\n')).unwrap_or(tail);
            continue;
        }
        let content_start = &after_name[open_end + 1..];
        let Some(close_pos) = content_start.find(&close_tag) else {
            out.push_str(&rest[trimmed_prefix.len()..]);
            return out;
        };
        let tail = &content_start[close_pos + close_tag.len()..];
        rest = tail.strip_prefix("\r\n").or_else(|| tail.strip_prefix('\n')).unwrap_or(tail);
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_apply_credits_preserves_user_edits_by_default_and_merges_or_confirms_explicitly() {
        let user_edit = plan_apply_credits(
            "/library/Dune (2021).mkv",
            None,
            &[],
            &[],
            Some(&[CreditEntry {
                name: "Timothée Chalamet".into(),
                role: Some("Paul Atreides".into()),
            }]),
            Some(&["Denis Villeneuve".into()]),
            "preserve_user_edits",
            false,
            "user",
            true,
        )
        .unwrap();
        assert!(user_edit.record.user_edited_actors);
        assert!(user_edit.record.user_edited_directors);

        let online_actors = vec![
            CreditEntry {
                name: "Timothée Chalamet".into(),
                role: Some("Paul".into()),
            },
            CreditEntry {
                name: "Zendaya".into(),
                role: Some("Chani".into()),
            },
        ];
        let online_directors = vec!["Other Director".into()];

        // Default preserve_user_edits must NOT silently overwrite existing user edits.
        let preserved = plan_apply_credits(
            "/library/Dune (2021).mkv",
            Some(&user_edit.record),
            &[],
            &[],
            Some(&online_actors),
            Some(&online_directors),
            "preserve_user_edits",
            false,
            "catalog_api",
            false,
        )
        .unwrap();
        assert!(preserved.requires_confirmation);
        assert_eq!(preserved.conflicts.len(), 2);
        assert_eq!(preserved.record.actors, vec!["Timothée Chalamet"]);
        assert_eq!(preserved.record.directors, vec!["Denis Villeneuve"]);
        assert!(!preserved.changed);

        // merge_missing keeps user edits intact and appends only missing online names.
        let merged = plan_apply_credits(
            "/library/Dune (2021).mkv",
            Some(&user_edit.record),
            &[],
            &[],
            Some(&online_actors),
            Some(&online_directors),
            "merge_missing",
            false,
            "catalog_api",
            false,
        )
        .unwrap();
        assert!(!merged.requires_confirmation);
        assert_eq!(merged.record.actors, vec!["Timothée Chalamet", "Zendaya"]);
        assert_eq!(
            merged.record.directors,
            vec!["Denis Villeneuve", "Other Director"]
        );
        assert!(merged.record.user_edited_actors);
        assert!(merged.record.user_edited_directors);

        // overwrite_confirmed without confirm_overwrite=true still refuses silent overwrite.
        let unconfirmed = plan_apply_credits(
            "/library/Dune (2021).mkv",
            Some(&user_edit.record),
            &[],
            &[],
            Some(&online_actors),
            Some(&online_directors),
            "overwrite_confirmed",
            false,
            "catalog_api",
            false,
        )
        .unwrap();
        assert!(unconfirmed.requires_confirmation);
        assert_eq!(unconfirmed.record.directors, vec!["Denis Villeneuve"]);

        // overwrite_confirmed WITH confirm_overwrite=true applies cleanly.
        let confirmed = plan_apply_credits(
            "/library/Dune (2021).mkv",
            Some(&user_edit.record),
            &[],
            &[],
            Some(&online_actors),
            Some(&online_directors),
            "overwrite_confirmed",
            true,
            "catalog_api",
            false,
        )
        .unwrap();
        assert!(!confirmed.requires_confirmation);
        assert!(confirmed.overwritten_user_edits);
        assert_eq!(confirmed.record.actors, vec!["Timothée Chalamet", "Zendaya"]);
        assert_eq!(confirmed.record.directors, vec!["Other Director"]);
    }

    #[test]
    fn sources_json_validator_accepts_array_or_object_and_rejects_bad_schemes() {
        let array = r#"[{"name":"film_index","url_template":"https://example.invalid/search?actor={actor}&director={director}","format":"json"}]"#;
        let sources = validate_sources_json(array).unwrap();
        assert_eq!(sources.len(), 1);
        assert_eq!(sources[0].name, "film_index");

        let obj = r#"{"nfo_feed":{"url_template":"file:///tmp/catalog.xml","format":"xml_nfo"}}"#;
        let sources = validate_sources_json(obj).unwrap();
        assert_eq!(sources.len(), 1);
        assert_eq!(sources[0].format, "xml_nfo");

        assert!(validate_sources_json(r#"[{"name":"bad","url_template":"javascript:alert(1)"}]"#).is_err());
        assert!(validate_sources_json(r#"[{"name":"bad","url_template":"https://example.invalid/api","unknown":1}]"#).is_err());
    }

    #[test]
    fn xml_nfo_parser_and_writer_round_trip_actors_and_directors() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<movies>
  <movie>
    <title>Arrival</title>
    <year>2016</year>
    <director>Denis Villeneuve</director>
    <actor><name>Amy Adams</name><role>Louise Banks</role></actor>
    <actor><name>Jeremy Renner</name><role>Ian Donnelly</role></actor>
  </movie>
</movies>"#;
        let records = parse_online_xml_records(xml, "nfo_source");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].title, "Arrival");
        assert_eq!(records[0].year, Some(2016));
        assert_eq!(records[0].directors, vec!["Denis Villeneuve"]);
        assert_eq!(records[0].actors.len(), 2);
        assert_eq!(records[0].actors[0].name, "Amy Adams");
        assert_eq!(records[0].actors[0].role.as_deref(), Some("Louise Banks"));
    }

    #[test]
    fn validate_defaults_accepts_source_workers_and_rejects_invalid() {
        let mut ok = Map::new();
        ok.insert("source_workers".into(), json!(0));
        ok.insert("workers".into(), json!(12));
        validate_defaults(&ok).unwrap();

        let mut uncapped = Map::new();
        uncapped.insert("source_workers".into(), json!(64));
        validate_defaults(&uncapped).unwrap();

        let mut neg = Map::new();
        neg.insert("source_workers".into(), json!(-1));
        assert!(validate_defaults(&neg).is_err());

        let mut bad_type = Map::new();
        bad_type.insert("source_workers".into(), json!("fast"));
        assert!(validate_defaults(&bad_type).is_err());
    }

    #[test]
    fn fetch_multiple_sources_concurrent_runs_in_parallel_and_isolates_failures() {
        use std::net::TcpListener;
        use std::sync::{Arc, Condvar, Mutex};

        struct Rendezvous {
            state: Mutex<(usize, usize)>, // (active, max_active)
            cvar: Condvar,
        }

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let rendezvous = Arc::new(Rendezvous {
            state: Mutex::new((0, 0)),
            cvar: Condvar::new(),
        });
        let rv_bg = rendezvous.clone();

        let server = std::thread::spawn(move || {
            let mut handlers = Vec::new();
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let rv = rv_bg.clone();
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
                                let resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\nfail";
                                let _ = stream.write_all(resp.as_bytes());
                                return;
                            }
                            if path.starts_with("/barrier/") {
                                let mut guard = rv.state.lock().unwrap();
                                guard.0 += 1;
                                if guard.0 > guard.1 {
                                    guard.1 = guard.0;
                                }
                                rv.cvar.notify_all();
                                let deadline = std::time::Instant::now() + Duration::from_secs(4);
                                while guard.1 < 3 {
                                    let now = std::time::Instant::now();
                                    if now >= deadline {
                                        break;
                                    }
                                    let (g, _) = rv
                                        .cvar
                                        .wait_timeout(guard, deadline - now)
                                        .unwrap();
                                    guard = g;
                                }
                                let reached = guard.1 >= 3;
                                drop(guard);
                                if !reached {
                                    let resp = "HTTP/1.1 504 Gateway Timeout\r\nContent-Length: 14\r\nConnection: close\r\n\r\nnot concurrent";
                                    let _ = stream.write_all(resp.as_bytes());
                                    let mut guard = rv.state.lock().unwrap();
                                    guard.0 = guard.0.saturating_sub(1);
                                    return;
                                }
                                // Stagger completion so gamma finishes before alpha, proving out-of-order safety.
                                let delay_ms = if path.contains("alpha") {
                                    45
                                } else if path.contains("beta") {
                                    20
                                } else {
                                    0
                                };
                                if delay_ms > 0 {
                                    std::thread::sleep(Duration::from_millis(delay_ms));
                                }
                                let title = if path.contains("alpha") {
                                    "Alpha Film"
                                } else if path.contains("beta") {
                                    "Beta Film"
                                } else {
                                    "Gamma Film"
                                };
                                let body = json!({
                                    "results": [{
                                        "title": title,
                                        "year": 2021,
                                        "directors": ["Denis Villeneuve"],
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
                                let mut guard = rv.state.lock().unwrap();
                                guard.0 = guard.0.saturating_sub(1);
                            }
                        }));
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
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
                timeout_ms: Some(5000),
                enabled: true,
            },
            url: format!("http://127.0.0.1:{port}{route}"),
            timeout: Duration::from_secs(5),
        };

        let tasks = vec![
            make_task("alpha", "/barrier/alpha"),
            make_task("broken", "/fail"),
            make_task("beta", "/barrier/beta"),
            make_task("gamma", "/barrier/gamma"),
        ];

        let mut records: Vec<(usize, usize, String)> = Vec::new();
        let mut errors: Vec<(usize, String)> = Vec::new();
        let stats = fetch_multiple_sources_concurrent(&tasks, 4, None, &mut |ev| {
            match ev {
                ConcurrentFetchEvent::Record {
                    source_index,
                    record_index,
                    record,
                } => records.push((source_index, record_index, record.title)),
                ConcurrentFetchEvent::SourceError {
                    source_index,
                    source_name,
                    ..
                } => errors.push((source_index, source_name)),
            }
            Ok(())
        })
        .unwrap();

        stop.store(true, Ordering::Relaxed);
        let _ = server.join();

        let observed_max = rendezvous.state.lock().unwrap().1;
        assert!(
            observed_max >= 3,
            "server must observe >= 3 simultaneous in-flight fetches, got {observed_max}"
        );
        assert_eq!(stats.total_sources, 4);
        assert_eq!(stats.worker_count, 4);
        assert!(stats.peak_in_flight >= 3, "stats: {stats:?}");
        assert_eq!(stats.records_fetched, 3);
        assert_eq!(stats.failed_sources, 1);

        records.sort_by_key(|(si, ri, _)| (*si, *ri));
        let titles: Vec<&str> = records.iter().map(|(_, _, t)| t.as_str()).collect();
        assert_eq!(titles, vec!["Alpha Film", "Beta Film", "Gamma Film"]);
        assert_eq!(errors, vec![(1, "broken".to_owned())]);
    }

    #[test]
    fn aggregate_metadata_budget_accounts_in_flight_metadata_in_the_shared_budget() {
        use crate::memory_budget::{
            enter_local_config, shared_policy, shared_status, BudgetConfig, Ceiling,
            ResourceMode, SharedBudgetTestGuard,
        };

        // Serialize against every other test that mutates the shared budget.
        let _guard = SharedBudgetTestGuard::lock();
        let baseline = shared_status().resident_system;
        // The same exact-fit headroom pattern the shared ledger tests use: a
        // configured ceiling leaves room for one small draw and no more.
        let headroom = 32 * 1024u64;
        let _local = enter_local_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(baseline + headroom),
            reserve: None,
        });
        assert_eq!(shared_policy().system_ceiling(), baseline + headroom);

        let budget = AggregateMetadataBudget::new();

        // Two independent draws — the raw stream bytes one worker holds plus
        // a queued record another worker sent — together consume the entire
        // shared headroom. This is the F1 repair: every worker draws from ONE
        // aggregate reservation, so N workers account for N draws against the
        // shared ceiling instead of N workers each multiplying it.
        let first = headroom / 2;
        let second = headroom - first;
        budget.charge_raw(first).unwrap();
        budget.charge_queued(second).unwrap();

        // A third draw past the ceiling fails truthfully, and its counters
        // roll back so they mirror the retained reservation.
        let err = budget.charge_raw(1).unwrap_err();
        assert!(
            err.contains("bytes of resident memory") && err.contains("allows"),
            "failure must state the requested and allowed bytes: {err}"
        );
        assert!(
            err.contains(&(baseline + headroom).to_string()),
            "failure must name the active ceiling: {err}"
        );

        // The aggregate reservation is visible in the shared ledger under the
        // run's scope while it holds memory.
        let status = shared_status();
        assert!(
            status
                .modules
                .iter()
                .any(|m| m.name.starts_with(AggregateMetadataBudget::SCOPE)),
            "aggregate reservation must appear in the shared ledger: {:?}",
            status.modules.iter().map(|m| &m.name).collect::<Vec<_>>()
        );
        assert!(status.resident_system >= baseline + headroom);

        // Releasing every draw restores the baseline and leaves no scope
        // module behind.
        budget.release_raw(first);
        budget.release_queued(second);
        let status = shared_status();
        assert_eq!(status.resident_system, baseline);
        assert!(
            !status
                .modules
                .iter()
                .any(|m| m.name.starts_with(AggregateMetadataBudget::SCOPE)),
            "released aggregate reservation must leave the shared ledger"
        );
    }

    #[test]
    fn protected_credential_vault_roundtrip_encryption_redaction_and_tamper_failure() {
        let dir = std::env::temp_dir().join(format!(
            "metadata-cred-vault-unit-{}-{}",
            std::process::id(),
            now_ns()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let token = "tok_ultra_secret_98412";
        let ref_key = metadata_source_secret_ref("Auth_Catalog");
        assert_eq!(ref_key, "metadata_source:auth_catalog");

        // Save to encrypted vault and confirm plaintext never hits disk.
        let mut secrets = BTreeMap::new();
        secrets.insert(ref_key.clone(), token.to_owned());
        save_metadata_credentials(&dir, &secrets).unwrap();

        let vault_path = metadata_credentials_vault_path(&dir);
        let key_path = metadata_credentials_key_path(&dir);
        let vault_bytes = std::fs::read(&vault_path).unwrap();
        let key_bytes = std::fs::read(&key_path).unwrap();
        assert!(
            !String::from_utf8_lossy(&vault_bytes).contains(token),
            "encrypted vault must not contain plaintext token"
        );
        assert!(
            !String::from_utf8_lossy(&key_bytes).contains(token),
            "master key file must not contain plaintext token"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = std::fs::metadata(metadata_secrets_dir(&dir))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            let key_mode = std::fs::metadata(&key_path).unwrap().permissions().mode() & 0o777;
            let vault_mode = std::fs::metadata(&vault_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
            assert_eq!(key_mode, 0o600);
            assert_eq!(vault_mode, 0o600);
        }

        // Reload decrypts cleanly to exact original token.
        let loaded = load_metadata_credentials(&dir).unwrap();
        assert_eq!(loaded.get(&ref_key).map(String::as_str), Some(token));

        // Debug & JSON serialization never leak the token.
        let src = MetadataSource {
            name: "auth_catalog".to_owned(),
            url_template: "https://example.invalid/auth".to_owned(),
            format: "json".to_owned(),
            auth_header: Some("X-Catalog-Token".to_owned()),
            has_auth_token: true,
            auth_token_ref: Some(ref_key.clone()),
            auth_token: Some(ProtectedCredential::new(token)),
            timeout_ms: Some(5000),
            enabled: true,
        };
        let dbg_str = format!("{src:?}");
        assert!(!dbg_str.contains(token), "Debug leaked token: {dbg_str}");
        assert!(dbg_str.contains("[redacted]"));
        let encoded = encode_sources_json(&[src.clone()]).unwrap();
        assert!(!encoded.contains(token), "encoded sources_json leaked token");
        assert!(encoded.contains("\"has_auth_token\":true"));
        assert!(!src.public_json().to_string().contains(token));

        // Strict validation refuses plaintext auth_token and never echoes it.
        let bad = format!(
            r#"[{{"name":"auth_catalog","url_template":"https://example.invalid/auth","auth_token":"{token}"}}]"#
        );
        let err = validate_sources_json(&bad).unwrap_err();
        assert!(!err.contains(token), "validation error echoed token: {err}");
        let bad_alias = format!(
            r#"[{{"name":"auth_catalog","url_template":"https://example.invalid/auth","source_auth_token":"{token}"}}]"#
        );
        let err_alias = validate_sources_json(&bad_alias).unwrap_err();
        assert!(
            !err_alias.contains(token),
            "validation error echoed source_auth_token: {err_alias}"
        );

        // Defense-in-depth sanitizer strips plaintext tokens from array & object forms.
        let sanitized = sanitize_sources_json(&bad);
        assert!(!sanitized.contains(token));
        assert!(sanitized.contains("\"has_auth_token\":true"));

        // Tampering with ciphertext produces a scoped decryption error without leaking token.
        let mut tampered: Value = serde_json::from_slice(&vault_bytes).unwrap();
        let mut ct_bytes = base64::engine::general_purpose::STANDARD
            .decode(tampered["ciphertext"].as_str().unwrap())
            .unwrap();
        ct_bytes[0] ^= 0xFF;
        tampered["ciphertext"] =
            Value::String(base64::engine::general_purpose::STANDARD.encode(ct_bytes));
        std::fs::write(&vault_path, serde_json::to_vec(&tampered).unwrap()).unwrap();
        let tamper_err = load_metadata_credentials(&dir).unwrap_err();
        assert!(
            tamper_err.contains("authentication failed"),
            "unexpected tamper error: {tamper_err}"
        );
        assert!(!tamper_err.contains(token));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn migrate_legacy_sources_json_preserves_all_sources_and_moves_tokens_to_vault() {
        let dir = std::env::temp_dir().join(format!(
            "metadata-cred-migrate-unit-{}-{}",
            std::process::id(),
            now_ns()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let legacy_token_a = "legacy_tok_alpha_111";
        let legacy_token_b = "legacy_tok_beta_222";
        let legacy_json = json!([
            {
                "name": "public_feed",
                "url_template": "https://public.example.invalid/feed?actor={actor}",
                "format": "ndjson",
                "timeout_ms": 4000,
                "enabled": true
            },
            {
                "name": "auth_alpha",
                "url_template": "https://alpha.example.invalid/search?director={director}",
                "format": "json",
                "auth_header": "X-Alpha-Key",
                "auth_token": legacy_token_a,
                "timeout_ms": 7500,
                "enabled": true
            },
            {
                "name": "auth_beta",
                "url_template": "https://beta.example.invalid/search",
                "format": "xml_nfo",
                "auth_header": "Authorization",
                "source_auth_token": legacy_token_b,
                "enabled": false
            }
        ])
        .to_string();

        let migrated = migrate_sources_json_to_vault(&legacy_json, &dir)
            .unwrap()
            .expect("legacy plaintext tokens must trigger migration");
        assert!(!migrated.contains(legacy_token_a));
        assert!(!migrated.contains(legacy_token_b));

        // Strict validation passes on migrated JSON and preserves every source & field.
        let sources = validate_sources_json(&migrated).unwrap();
        assert_eq!(sources.len(), 3);
        assert_eq!(sources[0].name, "public_feed");
        assert!(!sources[0].has_auth_token);
        assert_eq!(sources[0].timeout_ms, Some(4000));
        assert_eq!(sources[1].name, "auth_alpha");
        assert!(sources[1].has_auth_token);
        assert_eq!(
            sources[1].auth_token_ref.as_deref(),
            Some("metadata_source:auth_alpha")
        );
        assert_eq!(sources[1].auth_header.as_deref(), Some("X-Alpha-Key"));
        assert_eq!(sources[2].name, "auth_beta");
        assert!(sources[2].has_auth_token);
        assert!(!sources[2].enabled);

        // Second migration call is a clean idempotent no-op.
        assert!(migrate_sources_json_to_vault(&migrated, &dir)
            .unwrap()
            .is_none());

        // Vault holds both migrated credentials encrypted at rest.
        let vault = load_metadata_credentials(&dir).unwrap();
        assert_eq!(
            vault.get("metadata_source:auth_alpha").map(String::as_str),
            Some(legacy_token_a)
        );
        assert_eq!(
            vault.get("metadata_source:auth_beta").map(String::as_str),
            Some(legacy_token_b)
        );

        // Pruning drops credentials for removed sources while preserving remaining ones.
        let remaining = vec![sources[0].clone(), sources[1].clone()];
        let removed = prune_metadata_credentials(&dir, &remaining).unwrap();
        assert_eq!(removed, 1);
        let vault_after = load_metadata_credentials(&dir).unwrap();
        assert_eq!(
            vault_after
                .get("metadata_source:auth_alpha")
                .map(String::as_str),
            Some(legacy_token_a)
        );
        assert!(!vault_after.contains_key("metadata_source:auth_beta"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_nfo_credits_strict_separates_roles_and_rejects_malformed_xml() {
        let valid = br#"<?xml version="1.0" encoding="UTF-8"?>
<movie>
  <title>Dune</title>
  <director>Denis Villeneuve</director>
  <credits>Jon Spaihts</credits>
  <actor>
    <name>Timoth&#xE9;e Chalamet</name>
    <role>Paul Atreides</role>
  </actor>
  <Role tag="Zendaya" role="Chani" />
</movie>"#;
        let parsed = parse_nfo_credits_strict(valid).expect("valid NFO must parse");
        assert_eq!(parsed.directors, vec!["Denis Villeneuve"]);
        assert_eq!(parsed.actors, vec!["Timothée Chalamet", "Zendaya"]);
        assert_eq!(
            parsed.actor_roles.get("Timothée Chalamet").map(String::as_str),
            Some("Paul Atreides")
        );
        assert_eq!(
            parsed.actor_roles.get("Zendaya").map(String::as_str),
            Some("Chani")
        );
        assert!(
            !parsed.actors.iter().any(|a| a.contains("Villeneuve")),
            "director must never appear in actors"
        );
        assert!(
            !parsed.directors.iter().any(|d| d.contains("Spaihts") || d.contains("Zendaya")),
            "writer or actor must never appear in directors"
        );

        // Malformed NFO cases must fail strictly instead of silently yielding partial credits.
        for bad in [
            &b"<movie><director>Denis Villeneuve</actor></movie>"[..],
            &b"<movie><actor><name>Unclosed"[..],
            &b"not xml at all"[..],
            &b""[..],
            &[0xFF, 0xFE, 0x00],
        ] {
            assert!(
                parse_nfo_credits_strict(bad).is_err(),
                "malformed NFO input must return Err"
            );
        }
    }

    #[test]
    fn read_nfo_credits_sidecar_returns_none_when_absent_and_scoped_error_when_malformed() {
        let dir = std::env::temp_dir().join(format!(
            "nfo-sidecar-unit-{}-{}",
            std::process::id(),
            now_ns()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let no_nfo = dir.join("Clean.mkv");
        std::fs::write(&no_nfo, b"media").unwrap();
        assert!(read_nfo_credits_sidecar(&no_nfo, false).unwrap().is_none());

        let good = dir.join("Valid.mkv");
        std::fs::write(&good, b"media").unwrap();
        std::fs::write(
            good.with_extension("nfo"),
            "<movie><director>Greta Gerwig</director><actor><name>Saoirse Ronan</name></actor></movie>",
        )
        .unwrap();
        let (path, credits) = read_nfo_credits_sidecar(&good, false)
            .unwrap()
            .expect("valid sidecar should load");
        assert_eq!(path, good.with_extension("nfo"));
        assert_eq!(credits.directors, vec!["Greta Gerwig"]);
        assert_eq!(credits.actors, vec!["Saoirse Ronan"]);

        let broken = dir.join("Broken.mkv");
        std::fs::write(&broken, b"media").unwrap();
        std::fs::write(
            broken.with_extension("nfo"),
            "<movie><director>Broken Name</actor></movie>",
        )
        .unwrap();
        let err = read_nfo_credits_sidecar(&broken, false).unwrap_err();
        assert_eq!(err.path, broken.display().to_string());
        assert_eq!(err.nfo_path, broken.with_extension("nfo").display().to_string());
        assert!(!err.error.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_nfo_credits_strict_reader_streams_over_16_mib_utf16_and_r16_budget() {
        use std::io::BufWriter;

        /// Forces arbitrary small reads to exercise UTF-8/UTF-16 multi-byte,
        /// surrogate-pair, entity, comment, and CDATA chunk boundaries.
        struct TinyChunkReader<'a> {
            data: &'a [u8],
            pos: usize,
            step: usize,
        }
        impl<'a> Read for TinyChunkReader<'a> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                let n = buf.len().min(self.step).min(self.data.len() - self.pos);
                buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
                self.pos += n;
                Ok(n)
            }
        }

        // 1. UTF-8 with multi-byte chars, entities, CDATA, comments, attributes,
        // and nested credit-subtree isolation across tiny 1-byte and 7-byte reads.
        let xml = concat!(
            "\u{FEFF}<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
            "<!-- leading comment with é & non-entity -->\n",
            "<movie note=\"A &amp; B\">\n",
            "  <plot><![CDATA[Raw & unescaped <director>Ignored</director> text]]></plot>\n",
            "  <director><name>C\u{00E9}line Sciamma</name></director>\n",
            "  <actor>\n",
            "    <name>Timoth&#xE9;e Chalamet</name>\n",
            "    <role>Paul &amp; Muad&#39;Dib</role>\n",
            "    <other><director>Nested Must Not Leak</director></other>\n",
            "  </actor>\n",
            "  <Role tag=\"Zendaya\" role=\"Chani\" />\n",
            "</movie>\n"
        );
        for step in [1usize, 3, 7] {
            let parsed = parse_nfo_credits_strict_reader(TinyChunkReader {
                data: xml.as_bytes(),
                pos: 0,
                step,
            })
            .expect("chunked UTF-8 NFO must parse");
            assert_eq!(parsed.directors, vec!["Céline Sciamma"]);
            assert_eq!(parsed.actors, vec!["Timothée Chalamet", "Zendaya"]);
            assert_eq!(
                parsed
                    .actor_roles
                    .get("Timothée Chalamet")
                    .map(String::as_str),
                Some("Paul & Muad'Dib")
            );
            assert_eq!(
                parsed.actor_roles.get("Zendaya").map(String::as_str),
                Some("Chani")
            );
        }

        // 2. UTF-16 LE and UTF-16 BE with surrogate pairs (U+1F3AC) across 3-byte reads.
        let utf16_xml = "<movie><plot>\u{1F3AC} Cinema</plot><director>Agn\u{00E8}s Varda</director><actor><name>Sandrine Bonnaire</name></actor></movie>";
        let mut utf16_le = vec![0xFF, 0xFE];
        let mut utf16_be = vec![0xFE, 0xFF];
        for unit in utf16_xml.encode_utf16() {
            utf16_le.extend_from_slice(&unit.to_le_bytes());
            utf16_be.extend_from_slice(&unit.to_be_bytes());
        }
        for payload in [&utf16_le, &utf16_be] {
            let parsed = parse_nfo_credits_strict_reader(TinyChunkReader {
                data: payload,
                pos: 0,
                step: 3,
            })
            .expect("chunked UTF-16 NFO with surrogate pair must parse");
            assert_eq!(parsed.directors, vec!["Agnès Varda"]);
            assert_eq!(parsed.actors, vec!["Sandrine Bonnaire"]);
        }

        // 3. Strict rejections: duplicate attribute, bare '&', unknown entity,
        // invalid XML 1.0 control byte, second root, lone UTF-16 surrogate.
        let mut lone_surrogate = vec![0xFF, 0xFE];
        lone_surrogate.extend_from_slice(&0xD83Du16.to_le_bytes());
        for bad in [
            &b"<movie a=\"1\" a=\"2\"/>"[..],
            &b"<movie><plot>Tom & Jerry</plot></movie>"[..],
            &b"<movie><plot>&bogus;</plot></movie>"[..],
            &b"<movie><plot>\x00</plot></movie>"[..],
            &b"<movie/><extra/>"[..],
            lone_surrogate.as_slice(),
        ] {
            assert!(
                parse_nfo_credits_strict(bad).is_err(),
                "malformed XML must be rejected"
            );
        }

        // 4. Real > 16 MiB NFO sidecar on disk succeeds even under a 1 MiB
        // thread-local R16 budget, proving true streaming without whole-file buffering.
        let dir = std::env::temp_dir().join(format!(
            "nfo-sidecar-streaming-over16m-{}-{}",
            std::process::id(),
            now_ns()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let large_media = dir.join("Epic_Over_16MiB.mkv");
        std::fs::write(&large_media, b"media").unwrap();
        let large_nfo = large_media.with_extension("nfo");
        {
            let mut w = BufWriter::new(File::create(&large_nfo).unwrap());
            w.write_all(
                b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<movie>\n<title>Epic</title>\n<plot>",
            )
            .unwrap();
            let filler = vec![b'A'; 64 * 1024];
            for _ in 0..272 {
                w.write_all(&filler).unwrap();
            }
            w.write_all(
                b"</plot>\n<director>Denis Villeneuve</director>\n<actor><name>Timoth&#xE9;e Chalamet</name><role>Paul Atreides</role></actor>\n</movie>\n",
            )
            .unwrap();
            w.flush().unwrap();
        }
        let nfo_len = std::fs::metadata(&large_nfo).unwrap().len();
        assert!(
            nfo_len > 16 * 1024 * 1024,
            "test fixture must exceed 16 MiB, got {nfo_len} bytes"
        );

        {
            let _tight_budget =
                crate::memory_budget::enter_local_config(crate::memory_budget::BudgetConfig {
                    mode: crate::memory_budget::ResourceMode::Standard,
                    ceiling: crate::memory_budget::Ceiling::Bytes(1024 * 1024),
                    reserve: None,
                });
            let (found_path, credits) = read_nfo_credits_sidecar(&large_media, false)
                .expect("streaming >16 MiB NFO must succeed under 1 MiB budget")
                .expect("sidecar must be present");
            assert_eq!(found_path, large_nfo);
            assert_eq!(credits.directors, vec!["Denis Villeneuve"]);
            assert_eq!(credits.actors, vec!["Timothée Chalamet"]);
            assert_eq!(
                credits
                    .actor_roles
                    .get("Timothée Chalamet")
                    .map(String::as_str),
                Some("Paul Atreides")
            );
        }

        // 5. Malformed > 16 MiB NFO (unclosed tag at tail) still fails cleanly.
        let bad_large_media = dir.join("Broken_Over_16MiB.mkv");
        std::fs::write(&bad_large_media, b"media").unwrap();
        {
            let mut w =
                BufWriter::new(File::create(bad_large_media.with_extension("nfo")).unwrap());
            w.write_all(b"<movie><actor><name>Before Error</name></actor><plot>")
                .unwrap();
            let filler = vec![b'B'; 64 * 1024];
            for _ in 0..272 {
                w.write_all(&filler).unwrap();
            }
            w.write_all(b"</plot><unclosed></movie>").unwrap();
            w.flush().unwrap();
        }
        let bad_err = read_nfo_credits_sidecar(&bad_large_media, false).unwrap_err();
        assert_eq!(bad_err.path, bad_large_media.display().to_string());
        assert!(bad_err.error.contains("does not close"));

        // 6. Retained-credit R16 memory accounting: a file whose retained actor
        // credits exceed a tiny Standard budget returns a scoped error, while
        // YOLO mode lifts the software cap and parses the exact same file.
        let credit_heavy = dir.join("CreditHeavy.mkv");
        std::fs::write(&credit_heavy, b"media").unwrap();
        {
            let mut w = BufWriter::new(File::create(credit_heavy.with_extension("nfo")).unwrap());
            w.write_all(b"<movie>").unwrap();
            for i in 0..2000 {
                writeln!(
                    w,
                    "<actor><name>Actor Number {i:05} Extended Name</name></actor>"
                )
                .unwrap();
            }
            w.write_all(b"</movie>").unwrap();
            w.flush().unwrap();
        }
        {
            let _tiny_standard =
                crate::memory_budget::enter_local_config(crate::memory_budget::BudgetConfig {
                    mode: crate::memory_budget::ResourceMode::Standard,
                    ceiling: crate::memory_budget::Ceiling::Bytes(16 * 1024),
                    reserve: None,
                });
            let budget_err = read_nfo_credits_sidecar(&credit_heavy, false).unwrap_err();
            assert!(
                budget_err.error.contains("memory budget"),
                "expected R16 memory budget refusal, got: {}",
                budget_err.error
            );
        }
        {
            let _yolo =
                crate::memory_budget::enter_local_config(crate::memory_budget::BudgetConfig {
                    mode: crate::memory_budget::ResourceMode::Yolo,
                    ceiling: crate::memory_budget::Ceiling::Bytes(16 * 1024),
                    reserve: None,
                });
            let (_, credits) = read_nfo_credits_sidecar(&credit_heavy, false)
                .expect("YOLO mode must lift software budget caps")
                .expect("sidecar present");
            assert_eq!(credits.actors.len(), 2000);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_nfo_credits_strict_reader_enforces_xml_1_0_name_rules() {
        struct TinyChunkReader<'a> {
            data: &'a [u8],
            pos: usize,
            step: usize,
        }
        impl<'a> Read for TinyChunkReader<'a> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                let n = buf.len().min(self.step).min(self.data.len() - self.pos);
                buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
                self.pos += n;
                Ok(n)
            }
        }

        // Exact audit defect case: U+200B is not a valid XML 1.0 NameStartChar or NameChar.
        let zwsp_start = "<movie><\u{200B}actor><name>Ghost Person</name></\u{200B}actor></movie>";
        for step in [1usize, 3, zwsp_start.len()] {
            let err = parse_nfo_credits_strict_reader(TinyChunkReader {
                data: zwsp_start.as_bytes(),
                pos: 0,
                step,
            })
            .expect_err("U+200B name-start must be rejected");
            assert!(
                err.contains("Invalid XML name"),
                "expected Invalid XML name, got: {err}"
            );
        }

        // UTF-16LE and UTF-16BE encoding of the same malformed name must also fail.
        let mut zwsp_utf16_le = vec![0xFF, 0xFE];
        let mut zwsp_utf16_be = vec![0xFE, 0xFF];
        for unit in zwsp_start.encode_utf16() {
            zwsp_utf16_le.extend_from_slice(&unit.to_le_bytes());
            zwsp_utf16_be.extend_from_slice(&unit.to_be_bytes());
        }
        assert!(parse_nfo_credits_strict(&zwsp_utf16_le).is_err());
        assert!(parse_nfo_credits_strict(&zwsp_utf16_be).is_err());

        // Malformed XML 1.0 NameStartChar and NameChar boundaries across elements,
        // attributes, closing tags, and processing instruction targets.
        let invalid_cases = [
            // Invalid NameStartChar: NameChar-only code points and excluded Unicode gaps.
            "<movie><\u{00B7}tag/></movie>",
            "<movie><\u{0300}tag/></movie>",
            "<movie><\u{0301}tag/></movie>",
            "<movie><\u{203F}tag/></movie>",
            "<movie><\u{00A0}tag/></movie>",
            "<movie><\u{00D7}tag/></movie>",
            "<movie><\u{00F7}tag/></movie>",
            "<movie><\u{037E}tag/></movie>",
            "<movie><\u{2605}tag/></movie>",
            "<movie><\u{3000}tag/></movie>",
            "<movie><\u{FDD0}tag/></movie>",
            "<movie><\u{F0000}tag/></movie>",
            "<movie><0tag/></movie>",
            "<movie><-tag/></movie>",
            "<movie><.tag/></movie>",
            // Invalid NameChar in continuation position.
            "<movie><actor\u{200B}><name>Ghost</name></actor\u{200B}></movie>",
            "<movie><actor\u{00D7}/></movie>",
            "<movie><actor\u{3000}/></movie>",
            "<movie><actor\u{F0000}/></movie>",
            // Invalid attribute names and missing whitespace between attributes.
            "<movie><actor \u{200B}name=\"Ghost\"/></movie>",
            "<movie><actor name\u{200B}=\"Ghost\"/></movie>",
            "<movie><actor a=\"1\"b=\"2\"/></movie>",
            // Invalid closing tag names.
            "<movie><actor></\u{200B}actor></movie>",
            "<movie><actor></actor\u{200B}></movie>",
            // Invalid processing instruction targets.
            "<?\u{200B}pi data?><movie/>",
            "<?pi\u{200B} data?><movie/>",
            "<??><movie/>",
            // Invalid uppercase hex prefix in XML 1.0 CharRef.
            "<movie><director>&#X41;</director></movie>",
        ];
        for bad in invalid_cases {
            assert!(
                parse_nfo_credits_strict(bad.as_bytes()).is_err(),
                "expected XML 1.0 name/syntax rejection for: {bad:?}"
            );
        }

        // Valid XML 1.0 NameStartChar and NameChar boundaries must be accepted,
        // including across 1-byte chunk boundaries, while extracting credits.
        let valid_unicode = concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>",
            "<movie>",
            "<\u{00C0}\u{00D6}\u{00D8}\u{00F6}\u{00F8}\u{02FF}/>",
            "<\u{0370}\u{037D}\u{037F}\u{1FFF}\u{200C}\u{200D}/>",
            "<\u{2070}\u{218F}\u{2C00}\u{2FEF}\u{3001}\u{D7FF}/>",
            "<\u{F900}\u{FDCF}\u{FDF0}\u{FFFD}\u{10000}\u{EFFFF}/>",
            "<e\u{0301}-\u{00B7}.\u{0300}\u{036F}\u{203F}\u{2040}09 attr_\u{00E9}=\"ok\"/>",
            "<director>C\u{00E9}line Sciamma</director>",
            "<actor><name>No\u{00E9}mie Merlant</name></actor>",
            "</movie>"
        );
        for step in [1usize, 3, valid_unicode.len()] {
            let credits = parse_nfo_credits_strict_reader(TinyChunkReader {
                data: valid_unicode.as_bytes(),
                pos: 0,
                step,
            })
            .expect("valid XML 1.0 Unicode names must parse");
            assert_eq!(credits.directors, vec!["Céline Sciamma"]);
            assert_eq!(credits.actors, vec!["Noémie Merlant"]);
        }

        // Sidecar reader returns a scoped NfoSidecarError for malformed names.
        let dir = std::env::temp_dir().join(format!(
            "nfo-xml-name-rules-{}-{}",
            std::process::id(),
            now_ns()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bad_media = dir.join("Ghost.mkv");
        std::fs::write(&bad_media, b"media").unwrap();
        std::fs::write(bad_media.with_extension("nfo"), zwsp_start).unwrap();
        let err = read_nfo_credits_sidecar(&bad_media, false)
            .expect_err("malformed XML name sidecar must return scoped NfoSidecarError");
        assert_eq!(err.path, bad_media.display().to_string());
        assert_eq!(
            err.nfo_path,
            bad_media.with_extension("nfo").display().to_string()
        );
        assert!(err.error.contains("Invalid XML name"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
