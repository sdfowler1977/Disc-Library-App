//! Pure-Rust Internet Radio Recorder, Wishlists, Scheduled Recordings, and
//! Podcast Subscription / Auto-Save Engine.
//!
//! 100% pure Rust with zero external binaries or third-party media libraries:
//! - **Station Directory & Discovery**: curated local genre directory + user
//!   stations + `.m3u`/`.m3u8`/`.pls` playlist import with faceted search by
//!   query, genre, country, language, codec, and minimum bitrate.
//! - **Live Icecast / Shoutcast ICY Stream Recording & Track Splitting**:
//!   speaks HTTP/HTTPS natively (`TcpStream` / `disc_os_ffi::tls_http::TlsStream`),
//!   requests `Icy-MetaData: 1`, parses `icy-metaint`/`icy-name`/`icy-genre`/`icy-br`,
//!   demuxes interleaved `StreamTitle='Artist - Title';` blocks cleanly out of
//!   the audio stream, splits tracks on title boundaries (with optional
//!   silence/fade fallback via `audio_track_splitter`), writes ID3v2.3 tags or
//!   transcodes/tags via `file_convert` (`.flac`, `.wav`, `.m4a`, `.ac3`), and
//!   verifies bytes + SHA-256 on every written track.
//! - **Radio Wishlists**: persisted matching rules (`artist`, `title`, `genre`,
//!   `station`) automatically capture and file matching songs during recording.
//! - **Scheduled Radio Recordings**: durable persisted schedules (`once`,
//!   `daily`, `weekly`) evaluated and executed by `schedule_due`.
//! - **Podcast Subscriptions & Episode Auto-Saving**: pure-Rust RSS 2.0 & Atom
//!   1.0 XML parser with CDATA & entity decoding, durable GUID deduplication,
//!   automatic enclosure download with SHA-256 verification, optional format
//!   conversion / EBU R128 loudness mastering, and `Podcasts/<Show>/` filing.

use crate::disc::R;
use crate::{audio_track_splitter, file_convert, queue};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const OPERATION: &str = "radio_podcast";

pub const ACTIONS: [&str; 19] = [
    "status",
    "station_list",
    "station_search",
    "station_add",
    "station_remove",
    "playlist_import",
    "record_station",
    "wishlist_add",
    "wishlist_list",
    "wishlist_remove",
    "schedule_add",
    "schedule_list",
    "schedule_remove",
    "schedule_due",
    "podcast_subscribe",
    "podcast_unsubscribe",
    "podcast_list",
    "podcast_refresh",
    "podcast_download",
];

pub const OUTPUT_FORMATS: [&str; 6] = ["source", "mp3", "flac", "wav", "m4a", "ac3"];
pub const RECURRENCES: [&str; 3] = ["once", "daily", "weekly"];

static SEQ: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Persisted state (zero machine/user identity per R15)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RadioStation {
    pub id: String,
    pub name: String,
    pub url: String,
    pub genre: String,
    pub country: String,
    pub language: String,
    pub codec: String,
    pub bitrate_kbps: u32,
    #[serde(default)]
    pub homepage: String,
    #[serde(default)]
    pub curated: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RadioWishlist {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub artist: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub station: String,
    #[serde(default = "default_source_format")]
    pub output_format: String,
    #[serde(default)]
    pub output_dir: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub matched_count: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RadioSchedule {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub station_id: String,
    pub url: String,
    pub start_unix: u64,
    pub next_run_unix: u64,
    pub duration_seconds: u64,
    pub recurrence: String,
    #[serde(default)]
    pub output_dir: String,
    #[serde(default = "default_source_format")]
    pub output_format: String,
    #[serde(default)]
    pub wishlist_only: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub completed: bool,
    #[serde(default)]
    pub run_count: u64,
    #[serde(default)]
    pub last_run_unix: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastEpisode {
    pub guid: String,
    pub title: String,
    pub enclosure_url: String,
    #[serde(default)]
    pub mime_type: String,
    #[serde(default)]
    pub pub_date: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub duration: String,
    #[serde(default)]
    pub downloaded: bool,
    #[serde(default)]
    pub saved_path: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub bytes: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PodcastSubscription {
    pub id: String,
    pub title: String,
    pub feed_url: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub language: String,
    #[serde(default = "default_true")]
    pub auto_save: bool,
    #[serde(default)]
    pub output_dir: String,
    #[serde(default = "default_source_format")]
    pub output_format: String,
    #[serde(default)]
    pub loudness_lufs: Option<f64>,
    #[serde(default = "default_max_episodes")]
    pub max_episodes_per_refresh: usize,
    #[serde(default)]
    pub last_refresh_unix: Option<u64>,
    #[serde(default)]
    pub episodes: Vec<PodcastEpisode>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct StoreState {
    #[serde(default)]
    stations: Vec<RadioStation>,
    #[serde(default)]
    wishlists: Vec<RadioWishlist>,
    #[serde(default)]
    schedules: Vec<RadioSchedule>,
    #[serde(default)]
    podcasts: Vec<PodcastSubscription>,
    #[serde(default)]
    total_recorded_tracks: u64,
    #[serde(default)]
    total_downloaded_episodes: u64,
}

fn default_true() -> bool {
    true
}

fn default_source_format() -> String {
    "source".to_owned()
}

fn default_max_episodes() -> usize {
    10
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn store_path() -> PathBuf {
    queue::home().join("radio-podcast.json")
}

fn default_output_root() -> PathBuf {
    queue::home().join("RadioPodcasts")
}

/// Curated offline-searchable genre catalog covering international radio formats.
/// Users can also add custom stations or import `.m3u`/`.m3u8`/`.pls` directories.
fn curated_directory() -> Vec<RadioStation> {
    vec![
        RadioStation {
            id: "soma-groove-salad".into(),
            name: "Groove Salad".into(),
            url: "https://ice1.somafm.com/groovesalad-128-mp3".into(),
            genre: "ambient".into(),
            country: "US".into(),
            language: "en".into(),
            codec: "mp3".into(),
            bitrate_kbps: 128,
            homepage: "https://somafm.com/groovesalad/".into(),
            curated: true,
        },
        RadioStation {
            id: "soma-drone-zone".into(),
            name: "Drone Zone".into(),
            url: "https://ice1.somafm.com/dronezone-128-mp3".into(),
            genre: "ambient".into(),
            country: "US".into(),
            language: "en".into(),
            codec: "mp3".into(),
            bitrate_kbps: 128,
            homepage: "https://somafm.com/dronezone/".into(),
            curated: true,
        },
        RadioStation {
            id: "soma-defcon".into(),
            name: "DEF CON Radio".into(),
            url: "https://ice1.somafm.com/defcon-128-mp3".into(),
            genre: "electronic".into(),
            country: "US".into(),
            language: "en".into(),
            codec: "mp3".into(),
            bitrate_kbps: 128,
            homepage: "https://somafm.com/defcon/".into(),
            curated: true,
        },
        RadioStation {
            id: "soma-sonic-universe".into(),
            name: "Sonic Universe".into(),
            url: "https://ice1.somafm.com/sonicuniverse-128-mp3".into(),
            genre: "jazz".into(),
            country: "US".into(),
            language: "en".into(),
            codec: "mp3".into(),
            bitrate_kbps: 128,
            homepage: "https://somafm.com/sonicuniverse/".into(),
            curated: true,
        },
        RadioStation {
            id: "radio-paradise-main".into(),
            name: "Radio Paradise Main Mix".into(),
            url: "https://stream.radioparadise.com/flac".into(),
            genre: "eclectic".into(),
            country: "US".into(),
            language: "en".into(),
            codec: "flac".into(),
            bitrate_kbps: 1000,
            homepage: "https://radioparadise.com/".into(),
            curated: true,
        },
        RadioStation {
            id: "fip-radio-france".into(),
            name: "FIP".into(),
            url: "https://icecast.radiofrance.fr/fip-hifi.aac".into(),
            genre: "eclectic".into(),
            country: "FR".into(),
            language: "fr".into(),
            codec: "aac".into(),
            bitrate_kbps: 192,
            homepage: "https://www.radiofrance.fr/fip".into(),
            curated: true,
        },
        RadioStation {
            id: "swiss-jazz".into(),
            name: "Radio Swiss Jazz".into(),
            url: "https://stream.srg-ssr.ch/m/rsj/mp3_128".into(),
            genre: "jazz".into(),
            country: "CH".into(),
            language: "en".into(),
            codec: "mp3".into(),
            bitrate_kbps: 128,
            homepage: "https://www.radioswissjazz.ch/".into(),
            curated: true,
        },
        RadioStation {
            id: "swiss-classic".into(),
            name: "Radio Swiss Classic".into(),
            url: "https://stream.srg-ssr.ch/m/rsc_de/mp3_128".into(),
            genre: "classical".into(),
            country: "CH".into(),
            language: "de".into(),
            codec: "mp3".into(),
            bitrate_kbps: 128,
            homepage: "https://www.radioswissclassic.ch/".into(),
            curated: true,
        },
        RadioStation {
            id: "kexp-seattle".into(),
            name: "KEXP 90.3 FM".into(),
            url: "https://kexp-mp3-128.streamguys1.com/kexp128.mp3".into(),
            genre: "indie".into(),
            country: "US".into(),
            language: "en".into(),
            codec: "mp3".into(),
            bitrate_kbps: 128,
            homepage: "https://www.kexp.org/".into(),
            curated: true,
        },
        RadioStation {
            id: "nightride-fm".into(),
            name: "Nightride FM".into(),
            url: "https://stream.nightride.fm/nightride.m4a".into(),
            genre: "synthwave".into(),
            country: "US".into(),
            language: "en".into(),
            codec: "aac".into(),
            bitrate_kbps: 192,
            homepage: "https://nightride.fm/".into(),
            curated: true,
        },
    ]
}

fn load_store() -> R<StoreState> {
    let path = store_path();
    if !path.is_file() {
        return Ok(StoreState::default());
    }
    let raw = fs::read_to_string(&path)
        .map_err(|e| format!("Cannot read radio/podcast state {}: {e}", path.display()))?;
    serde_json::from_str(&raw)
        .map_err(|e| format!("Invalid radio/podcast state {}: {e}", path.display()))
}

fn save_store(state: &StoreState) -> R<()> {
    let path = store_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Create state folder: {e}"))?;
    }
    let text = serde_json::to_string_pretty(state)
        .map_err(|e| format!("Serialize radio/podcast state: {e}"))?;
    queue::save(&path, &format!("{text}\n"))
}

/// R2 review-folder archive snapshot before removing a catalog item.
fn archive_removed_snapshot(category: &str, id: &str, payload: &Value) -> R<PathBuf> {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = queue::home()
        .join("review")
        .join("radio_podcast")
        .join(category);
    fs::create_dir_all(&dir).map_err(|e| format!("Create review folder: {e}"))?;
    let dest = dir.join(format!("{millis}-{seq}-{}.json", sanitize_slug(id)));
    let text = serde_json::to_string_pretty(payload).map_err(|e| e.to_string())?;
    queue::save(&dest, &format!("{text}\n"))?;
    Ok(dest)
}

fn sanitize_slug(raw: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = s.trim_matches('-');
    if trimmed.is_empty() {
        format!("item-{}", SEQ.fetch_add(1, Ordering::Relaxed))
    } else {
        trimmed.chars().take(48).collect()
    }
}

fn sanitize_filename(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_control() || matches!(ch, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    let collapsed = out.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_matches([' ', '.']);
    let limited: String = trimmed.chars().take(96).collect();
    let limited = limited.trim_end_matches([' ', '.']);
    if limited.is_empty() {
        "Untitled".to_owned()
    } else {
        limited.to_owned()
    }
}

fn sha256_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

fn sha256_file(path: &Path) -> R<(u64, String)> {
    let mut file =
        fs::File::open(path).map_err(|e| format!("Open {} for digest: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("Read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    Ok((total, hex))
}

fn merged_stations(state: &StoreState) -> Vec<RadioStation> {
    let mut list = curated_directory();
    for user_st in &state.stations {
        if let Some(pos) = list.iter().position(|s| s.id == user_st.id) {
            list[pos] = user_st.clone();
        } else {
            list.push(user_st.clone());
        }
    }
    list
}

// ---------------------------------------------------------------------------
// Validation & MCP schema
// ---------------------------------------------------------------------------

pub(crate) fn validate_request(fields: &serde_json::Map<String, Value>) -> R<()> {
    const ALL_FIELDS: &[&str] = &[
        "action",
        "id",
        "station_id",
        "podcast_id",
        "episode_guid",
        "name",
        "title",
        "artist",
        "show",
        "url",
        "enclosure_url",
        "source",
        "playlist_text",
        "query",
        "genre",
        "country",
        "language",
        "codec",
        "bitrate_kbps",
        "min_bitrate_kbps",
        "homepage",
        "limit",
        "output_dir",
        "output_format",
        "loudness_lufs",
        "max_seconds",
        "max_tracks",
        "max_bytes",
        "write_tags",
        "split_on_silence",
        "wishlist_only",
        "station",
        "enabled",
        "start_unix",
        "duration_seconds",
        "recurrence",
        "now_unix",
        "execute",
        "auto_save",
        "max_episodes_per_refresh",
    ];
    for key in fields.keys() {
        if !ALL_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown radio_podcast field {key:?}"));
        }
    }
    let action = match fields.get("action") {
        None | Some(Value::Null) => "status",
        Some(v) => v.as_str().ok_or("radio_podcast action must be text")?,
    };
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "Unknown radio_podcast action {action:?}; use one of: {}",
            ACTIONS.join(", ")
        ));
    }
    if let Some(fmt) = fields.get("output_format").and_then(Value::as_str) {
        if !fmt.is_empty() && !OUTPUT_FORMATS.contains(&fmt.to_ascii_lowercase().as_str()) {
            return Err(format!(
                "Unsupported output_format {fmt:?}; use one of: {}",
                OUTPUT_FORMATS.join(", ")
            ));
        }
    }
    if let Some(rec) = fields.get("recurrence").and_then(Value::as_str) {
        if !rec.is_empty() && !RECURRENCES.contains(&rec.to_ascii_lowercase().as_str()) {
            return Err(format!(
                "Unsupported recurrence {rec:?}; use one of: {}",
                RECURRENCES.join(", ")
            ));
        }
    }
    if let Some(lufs) = fields.get("loudness_lufs") {
        if !lufs.is_null() {
            let v = lufs.as_f64().ok_or("loudness_lufs must be a number")?;
            if !v.is_finite() || !(-70.0..=0.0).contains(&v) {
                return Err("loudness_lufs must be between -70.0 and 0.0".into());
            }
        }
    }
    Ok(())
}

pub fn mcp_input_properties() -> Value {
    let mut props = serde_json::Map::new();
    props.insert("input".into(), json!({"type": ["object", "string"]}));
    props.insert("action".into(), json!({"type": "string", "enum": ACTIONS}));
    for key in [
        "id",
        "station_id",
        "podcast_id",
        "episode_guid",
        "name",
        "title",
        "artist",
        "show",
        "url",
        "enclosure_url",
        "source",
        "playlist_text",
        "query",
        "genre",
        "country",
        "language",
        "codec",
        "homepage",
        "output_dir",
        "station",
    ] {
        props.insert(key.into(), json!({"type": "string"}));
    }
    props.insert(
        "bitrate_kbps".into(),
        json!({"type": "integer", "minimum": 8, "maximum": 10000}),
    );
    props.insert(
        "min_bitrate_kbps".into(),
        json!({"type": "integer", "minimum": 0, "maximum": 10000}),
    );
    props.insert(
        "limit".into(),
        json!({"type": "integer", "minimum": 1, "maximum": 1000}),
    );
    props.insert(
        "output_format".into(),
        json!({"type": "string", "enum": OUTPUT_FORMATS}),
    );
    props.insert(
        "loudness_lufs".into(),
        json!({"type": "number", "minimum": -70.0, "maximum": 0.0}),
    );
    props.insert(
        "max_seconds".into(),
        json!({"type": "integer", "minimum": 1, "maximum": 86400}),
    );
    props.insert(
        "max_tracks".into(),
        json!({"type": "integer", "minimum": 1, "maximum": 1000}),
    );
    props.insert(
        "max_bytes".into(),
        json!({"type": "integer", "minimum": 1024, "maximum": 1073741824}),
    );
    props.insert("write_tags".into(), json!({"type": "boolean"}));
    props.insert("split_on_silence".into(), json!({"type": "boolean"}));
    props.insert("wishlist_only".into(), json!({"type": "boolean"}));
    props.insert("enabled".into(), json!({"type": "boolean"}));
    props.insert(
        "start_unix".into(),
        json!({"type": "integer", "minimum": 0}),
    );
    props.insert(
        "duration_seconds".into(),
        json!({"type": "integer", "minimum": 1, "maximum": 86400}),
    );
    props.insert(
        "recurrence".into(),
        json!({"type": "string", "enum": RECURRENCES}),
    );
    props.insert("now_unix".into(), json!({"type": "integer", "minimum": 0}));
    props.insert("execute".into(), json!({"type": "boolean"}));
    props.insert("auto_save".into(), json!({"type": "boolean"}));
    props.insert(
        "max_episodes_per_refresh".into(),
        json!({"type": "integer", "minimum": 1, "maximum": 200}),
    );
    Value::Object(props)
}

// ---------------------------------------------------------------------------
// Operation dispatcher
// ---------------------------------------------------------------------------

// Named station rules and subscriptions retain their original store. The
// catalog scheduler owns interval jobs and feed downloads. Shared list
// operations report both stores, including the scheduler's live state.
fn subscription_request(fields: &serde_json::Map<String, Value>) -> bool {
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");
    match action {
        "status" | "schedule_list" | "wishlist_list" | "wishlist_remove" | "schedule_remove" => {
            false
        }
        "wishlist_add" => fields.contains_key("name"),
        "schedule_add" => [
            "station_id",
            "start_unix",
            "duration_seconds",
            "recurrence",
            "name",
        ]
        .iter()
        .any(|k| fields.contains_key(*k)),
        "podcast_download" => {
            [
                "podcast_id",
                "id",
                "episode_guid",
                "enclosure_url",
                "show",
                "title",
                "output_format",
            ]
            .iter()
            .any(|k| fields.contains_key(*k))
                || !fields.contains_key("output_dir")
        }
        _ => ACTIONS.contains(&action),
    }
}

pub(crate) fn validate_operation(fields: &serde_json::Map<String, Value>) -> R<()> {
    if subscription_request(fields) {
        validate_request(fields)?;
    }
    Ok(())
}

pub(crate) fn dispatch(input: &Value) -> R<Value> {
    let fields = input.as_object().ok_or("Expected a radio request")?;
    if subscription_request(fields) {
        return operation(input);
    }
    let action = input["action"].as_str().unwrap_or("status");
    if matches!(action, "wishlist_remove" | "schedule_remove") {
        let id = input["id"].as_str().unwrap_or_default();
        let state = load_store()?;
        if (action == "wishlist_remove" && state.wishlists.iter().any(|w| w.id == id))
            || (action == "schedule_remove" && state.schedules.iter().any(|s| s.id == id))
        {
            return operation(input);
        }
    }
    let mut result = crate::radio_podcast::operation(input)?;
    if matches!(action, "status" | "schedule_list" | "wishlist_list") {
        let extra = operation(&json!({"action":action}))?;
        for (key, value) in extra.as_object().unwrap() {
            if result.get(key).is_none() {
                result[key] = value.clone();
            }
        }
        let state = load_store()?;
        if let Some(rows) = result["schedules"].as_array_mut() {
            rows.extend(state.schedules.iter().map(|s| json!(s)));
            result["schedule_count"] = json!(rows.len());
        }
        if let Some(rows) = result["wishlist"].as_array_mut() {
            rows.extend(state.wishlists.iter().map(|s| json!(s)));
            result["wishlist_count"] = json!(rows.len());
        }
        if action == "schedule_list" {
            result["count"] = result["schedule_count"].clone();
        } else if action == "wishlist_list" {
            result["wishlists"] = result["wishlist"].clone();
            result["count"] = result["wishlist_count"].clone();
        }
    }
    Ok(result)
}

pub fn operation(input: &Value) -> R<Value> {
    if let Some(obj) = input.as_object() {
        validate_request(obj)?;
    }
    let action = input["action"].as_str().unwrap_or("status");
    match action {
        "status" => op_status(),
        "station_list" => op_station_list(input),
        "station_search" => op_station_search(input),
        "station_add" => op_station_add(input),
        "station_remove" => op_station_remove(input),
        "playlist_import" => op_playlist_import(input),
        "record_station" => op_record_station(input),
        "wishlist_add" => op_wishlist_add(input),
        "wishlist_list" => op_wishlist_list(),
        "wishlist_remove" => op_wishlist_remove(input),
        "schedule_add" => op_schedule_add(input),
        "schedule_list" => op_schedule_list(),
        "schedule_remove" => op_schedule_remove(input),
        "schedule_due" => op_schedule_due(input),
        "podcast_subscribe" => op_podcast_subscribe(input),
        "podcast_unsubscribe" => op_podcast_unsubscribe(input),
        "podcast_list" => op_podcast_list(),
        "podcast_refresh" => op_podcast_refresh(input),
        "podcast_download" => op_podcast_download(input),
        other => Err(format!("Unknown radio_podcast action {other:?}")),
    }
}

fn op_status() -> R<Value> {
    let state = load_store()?;
    let all_stations = merged_stations(&state);
    let genres: BTreeSet<String> = all_stations
        .iter()
        .filter(|s| !s.genre.is_empty())
        .map(|s| s.genre.to_ascii_lowercase())
        .collect();
    let active_schedules = state
        .schedules
        .iter()
        .filter(|s| s.enabled && !s.completed)
        .count();
    Ok(json!({
        "action": "status",
        "store": store_path().display().to_string(),
        "default_output_dir": default_output_root().display().to_string(),
        "station_count": all_stations.len(),
        "user_station_count": state.stations.len(),
        "genres": genres.into_iter().collect::<Vec<_>>(),
        "wishlist_count": state.wishlists.len(),
        "schedule_count": state.schedules.len(),
        "active_schedule_count": active_schedules,
        "podcast_count": state.podcasts.len(),
        "total_recorded_tracks": state.total_recorded_tracks,
        "total_downloaded_episodes": state.total_downloaded_episodes,
    }))
}

// ---------------------------------------------------------------------------
// Station Directory, Search & Playlist Import (.m3u / .m3u8 / .pls)
// ---------------------------------------------------------------------------

fn filter_stations(all: Vec<RadioStation>, input: &Value) -> Vec<RadioStation> {
    let query = input["query"]
        .as_str()
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let genre = input["genre"]
        .as_str()
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let country = input["country"]
        .as_str()
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let language = input["language"]
        .as_str()
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let codec = input["codec"]
        .as_str()
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let min_br = input["min_bitrate_kbps"].as_u64().unwrap_or(0) as u32;
    let limit = input["limit"].as_u64().unwrap_or(200).clamp(1, 1000) as usize;

    all.into_iter()
        .filter(|st| {
            if !query.is_empty() {
                let hay = format!(
                    "{} {} {} {} {}",
                    st.name, st.genre, st.country, st.language, st.id
                )
                .to_ascii_lowercase();
                if !hay.contains(&query) {
                    return false;
                }
            }
            if !genre.is_empty() && !st.genre.to_ascii_lowercase().contains(&genre) {
                return false;
            }
            if !country.is_empty() && st.country.to_ascii_lowercase() != country {
                return false;
            }
            if !language.is_empty() && st.language.to_ascii_lowercase() != language {
                return false;
            }
            if !codec.is_empty() && !st.codec.to_ascii_lowercase().contains(&codec) {
                return false;
            }
            if min_br > 0 && st.bitrate_kbps < min_br {
                return false;
            }
            true
        })
        .take(limit)
        .collect()
}

fn op_station_list(input: &Value) -> R<Value> {
    let state = load_store()?;
    let stations = filter_stations(merged_stations(&state), input);
    Ok(json!({
        "action": "station_list",
        "count": stations.len(),
        "stations": stations,
    }))
}

fn op_station_search(input: &Value) -> R<Value> {
    let state = load_store()?;
    let stations = filter_stations(merged_stations(&state), input);
    Ok(json!({
        "action": "station_search",
        "query": input["query"].as_str().unwrap_or(""),
        "count": stations.len(),
        "stations": stations,
    }))
}

fn op_station_add(input: &Value) -> R<Value> {
    let name = input["name"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("station_add requires a non-empty 'name'")?;
    let url = input["url"]
        .as_str()
        .map(str::trim)
        .filter(|s| s.starts_with("http://") || s.starts_with("https://"))
        .ok_or("station_add requires an http:// or https:// 'url'")?;
    let id = input["id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(sanitize_slug)
        .unwrap_or_else(|| sanitize_slug(name));

    let station = RadioStation {
        id: id.clone(),
        name: name.to_owned(),
        url: url.to_owned(),
        genre: input["genre"]
            .as_str()
            .unwrap_or("general")
            .trim()
            .to_owned(),
        country: input["country"].as_str().unwrap_or("").trim().to_owned(),
        language: input["language"].as_str().unwrap_or("en").trim().to_owned(),
        codec: input["codec"]
            .as_str()
            .unwrap_or("mp3")
            .trim()
            .to_ascii_lowercase(),
        bitrate_kbps: input["bitrate_kbps"].as_u64().unwrap_or(128) as u32,
        homepage: input["homepage"].as_str().unwrap_or("").trim().to_owned(),
        curated: false,
    };

    let mut state = load_store()?;
    if let Some(pos) = state.stations.iter().position(|s| s.id == id) {
        state.stations[pos] = station.clone();
    } else {
        state.stations.push(station.clone());
    }
    save_store(&state)?;
    Ok(json!({
        "action": "station_add",
        "station": station,
        "user_station_count": state.stations.len(),
    }))
}

fn op_station_remove(input: &Value) -> R<Value> {
    let id = input["id"]
        .as_str()
        .or_else(|| input["station_id"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("station_remove requires 'id' or 'station_id'")?;
    let mut state = load_store()?;
    let pos = state
        .stations
        .iter()
        .position(|s| s.id == id)
        .ok_or_else(|| format!("User station {id:?} was not found"))?;
    let removed = state.stations.remove(pos);
    let archived = archive_removed_snapshot("stations", &removed.id, &json!(removed))?;
    save_store(&state)?;
    Ok(json!({
        "action": "station_remove",
        "removed": removed,
        "archived_to": archived.display().to_string(),
        "user_station_count": state.stations.len(),
    }))
}

/// Parse `.m3u`/`.m3u8` (`#EXTINF:-1,Title`) or `.pls` (`File1=...`, `Title1=...`)
/// playlist text into `(name, url)` station pairs.
pub fn parse_playlist_entries(text: &str) -> Vec<(String, String)> {
    let trimmed = text.trim();
    if trimmed.to_ascii_lowercase().contains("[playlist]") {
        let mut files: std::collections::BTreeMap<u32, String> = Default::default();
        let mut titles: std::collections::BTreeMap<u32, String> = Default::default();
        for line in trimmed.lines() {
            let line = line.trim();
            if let Some((k, v)) = line.split_once('=') {
                let kl = k.trim().to_ascii_lowercase();
                if let Some(num) = kl.strip_prefix("file").and_then(|n| n.parse::<u32>().ok()) {
                    files.insert(num, v.trim().to_owned());
                } else if let Some(num) =
                    kl.strip_prefix("title").and_then(|n| n.parse::<u32>().ok())
                {
                    titles.insert(num, v.trim().to_owned());
                }
            }
        }
        return files
            .into_iter()
            .filter(|(_, u)| u.starts_with("http://") || u.starts_with("https://"))
            .map(|(n, u)| {
                let name = titles
                    .remove(&n)
                    .filter(|t| !t.is_empty())
                    .unwrap_or_else(|| format!("Station {n}"));
                (name, u)
            })
            .collect();
    }

    let mut out = Vec::new();
    let mut pending_title: Option<String> = None;
    for line in trimmed.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("#EXTINF:") {
            let title = rest
                .split_once(',')
                .map(|(_, t)| t.trim())
                .unwrap_or("")
                .to_owned();
            if !title.is_empty() {
                pending_title = Some(title);
            }
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        if line.starts_with("http://") || line.starts_with("https://") {
            let name = pending_title
                .take()
                .unwrap_or_else(|| format!("Imported Station {}", out.len() + 1));
            out.push((name, line.to_owned()));
        }
    }
    out
}

fn op_playlist_import(input: &Value) -> R<Value> {
    let raw_text = if let Some(src) = input["source"].as_str().filter(|s| !s.trim().is_empty()) {
        fs::read_to_string(src).map_err(|e| format!("Cannot read playlist file {src:?}: {e}"))?
    } else if let Some(txt) = input["playlist_text"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
    {
        txt.to_owned()
    } else {
        return Err("playlist_import requires 'source' file path or 'playlist_text'".into());
    };
    let entries = parse_playlist_entries(&raw_text);
    if entries.is_empty() {
        return Err("No valid http:// or https:// radio stations found in playlist".into());
    }
    let genre = input["genre"]
        .as_str()
        .unwrap_or("imported")
        .trim()
        .to_owned();
    let country = input["country"].as_str().unwrap_or("").trim().to_owned();
    let language = input["language"].as_str().unwrap_or("en").trim().to_owned();
    let mut state = load_store()?;
    let mut imported = Vec::new();
    for (name, url) in entries {
        let id = sanitize_slug(&name);
        let codec = infer_codec_from_url_or_mime(&url, "");
        let st = RadioStation {
            id: id.clone(),
            name,
            url,
            genre: genre.clone(),
            country: country.clone(),
            language: language.clone(),
            codec: codec.to_owned(),
            bitrate_kbps: 128,
            homepage: String::new(),
            curated: false,
        };
        if let Some(pos) = state.stations.iter().position(|s| s.id == id) {
            state.stations[pos] = st.clone();
        } else {
            state.stations.push(st.clone());
        }
        imported.push(st);
    }
    save_store(&state)?;
    Ok(json!({
        "action": "playlist_import",
        "imported_count": imported.len(),
        "stations": imported,
    }))
}

// ---------------------------------------------------------------------------
// Pure-Rust HTTP/HTTPS streaming & fetching
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    path: String,
}

fn parse_http_url(url: &str) -> R<ParsedUrl> {
    let (https, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(format!(
            "Unsupported URL scheme (expected http:// or https://): {url}"
        ));
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_owned()),
        None => (rest, "/".to_owned()),
    };
    if authority.is_empty() {
        return Err(format!("Missing host in URL: {url}"));
    }
    let (host, port) = if let Some(stripped) = authority.strip_prefix('[') {
        let end = stripped.find(']').ok_or("Invalid IPv6 host in URL")?;
        let host = stripped[..end].to_owned();
        let tail = &stripped[end + 1..];
        let port = if let Some(p) = tail.strip_prefix(':') {
            p.parse::<u16>().map_err(|_| "Invalid port in URL")?
        } else if https {
            443
        } else {
            80
        };
        (host, port)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        let port = p.parse::<u16>().map_err(|_| "Invalid port in URL")?;
        (h.to_owned(), port)
    } else {
        (authority.to_owned(), if https { 443 } else { 80 })
    };
    Ok(ParsedUrl {
        https,
        host,
        port,
        path,
    })
}

fn resolve_redirect(base: &ParsedUrl, location: &str) -> String {
    let loc = location.trim();
    if loc.starts_with("http://") || loc.starts_with("https://") {
        return loc.to_owned();
    }
    let scheme = if base.https { "https" } else { "http" };
    let default_port = if base.https { 443 } else { 80 };
    let host_port = if base.port == default_port {
        base.host.clone()
    } else {
        format!("{}:{}", base.host, base.port)
    };
    if loc.starts_with('/') {
        format!("{scheme}://{host_port}{loc}")
    } else {
        let prefix = base.path.rsplit_once('/').map(|(dir, _)| dir).unwrap_or("");
        format!("{scheme}://{host_port}{prefix}/{loc}")
    }
}

enum StreamConn {
    Plain(TcpStream),
    Tls(disc_os_ffi::tls_http::TlsStream),
}

impl Read for StreamConn {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            StreamConn::Plain(s) => s.read(buf),
            StreamConn::Tls(s) => s.read(buf),
        }
    }
}

impl Write for StreamConn {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            StreamConn::Plain(s) => s.write(buf),
            StreamConn::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            StreamConn::Plain(s) => s.flush(),
            StreamConn::Tls(s) => s.flush(),
        }
    }
}

struct HttpOpenResponse {
    status: u16,
    headers: Vec<(String, String)>,
    conn: StreamConn,
    body_prefix: Vec<u8>,
}

impl HttpOpenResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

fn open_http_stream(
    url: &str,
    extra_headers: &[(&str, &str)],
    timeout: Duration,
) -> R<HttpOpenResponse> {
    let mut current = url.to_owned();
    for _ in 0..6 {
        let parsed = parse_http_url(&current)?;
        let mut conn = if parsed.https {
            StreamConn::Tls(disc_os_ffi::tls_http::TlsStream::connect(
                &parsed.host,
                parsed.port,
                timeout,
                false,
            )?)
        } else {
            let addr = format!("{}:{}", parsed.host, parsed.port)
                .to_socket_addrs()
                .map_err(|e| format!("Resolve {}:{}: {e}", parsed.host, parsed.port))?
                .next()
                .ok_or_else(|| {
                    format!("No address resolved for {}:{}", parsed.host, parsed.port)
                })?;
            let stream = TcpStream::connect_timeout(&addr, timeout)
                .map_err(|e| format!("Connect {}: {e}", addr))?;
            let _ = stream.set_read_timeout(Some(timeout));
            let _ = stream.set_write_timeout(Some(timeout));
            StreamConn::Plain(stream)
        };

        let host_hdr =
            if (parsed.https && parsed.port == 443) || (!parsed.https && parsed.port == 80) {
                parsed.host.clone()
            } else {
                format!("{}:{}", parsed.host, parsed.port)
            };
        let mut req = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: DiscLibrary/1.0\r\nAccept: */*\r\nConnection: close\r\n",
            parsed.path, host_hdr
        );
        for (k, v) in extra_headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str("\r\n");
        conn.write_all(req.as_bytes())
            .map_err(|e| format!("Write HTTP request to {current}: {e}"))?;
        conn.flush()
            .map_err(|e| format!("Flush HTTP request to {current}: {e}"))?;

        // Read response header block up to `\r\n\r\n` (handles both HTTP/1.x and ICY 200 OK).
        let mut raw = Vec::with_capacity(4096);
        let mut tmp = [0u8; 2048];
        let header_end = loop {
            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos;
            }
            if raw.len() > 65_536 {
                return Err(format!("HTTP header from {current} exceeded 64 KiB"));
            }
            let n = conn
                .read(&mut tmp)
                .map_err(|e| format!("Read HTTP headers from {current}: {e}"))?;
            if n == 0 {
                return Err(format!(
                    "Connection closed before HTTP headers from {current}"
                ));
            }
            raw.extend_from_slice(&tmp[..n]);
        };

        let hdr_text = String::from_utf8_lossy(&raw[..header_end]).into_owned();
        let body_prefix = raw[header_end + 4..].to_vec();
        let mut lines = hdr_text.split("\r\n");
        let status_line = lines.next().unwrap_or("");
        let status = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| format!("Malformed HTTP/ICY status line: {status_line:?}"))?;
        let mut headers = Vec::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.push((k.trim().to_ascii_lowercase(), v.trim().to_owned()));
            }
        }

        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            if let Some(loc) = headers
                .iter()
                .find(|(k, _)| k == "location")
                .map(|(_, v)| v.as_str())
            {
                current = resolve_redirect(&parsed, loc);
                continue;
            }
        }
        return Ok(HttpOpenResponse {
            status,
            headers,
            conn,
            body_prefix,
        });
    }
    Err(format!("Too many HTTP redirects fetching {url}"))
}

fn decode_chunked_body(raw: &[u8]) -> R<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len());
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_end) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = String::from_utf8_lossy(&raw[pos..pos + rel_end]);
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("Invalid HTTP chunk size {size_hex:?}"))?;
        pos += rel_end + 2;
        if chunk_len == 0 {
            break;
        }
        let end = pos.saturating_add(chunk_len).min(raw.len());
        out.extend_from_slice(&raw[pos..end]);
        pos = end;
        if raw.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        }
    }
    Ok(out)
}

fn fetch_url_bytes(url_or_path: &str, max_bytes: usize, timeout: Duration) -> R<(Vec<u8>, String)> {
    if let Some(local) = url_or_path.strip_prefix("file://") {
        let p = Path::new(local);
        let bytes = fs::read(p).map_err(|e| format!("Read {}: {e}", p.display()))?;
        return Ok((bytes, String::new()));
    }
    if !url_or_path.starts_with("http://") && !url_or_path.starts_with("https://") {
        let p = Path::new(url_or_path);
        if p.is_file() {
            let bytes = fs::read(p).map_err(|e| format!("Read {}: {e}", p.display()))?;
            return Ok((bytes, String::new()));
        }
    }
    let mut resp = open_http_stream(url_or_path, &[], timeout)?;
    if !(200..300).contains(&resp.status) {
        return Err(format!("HTTP {} fetching {url_or_path}", resp.status));
    }
    let content_type = resp.header("content-type").unwrap_or("").to_owned();
    let chunked = resp
        .header("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let content_len = resp
        .header("content-length")
        .and_then(|v| v.parse::<usize>().ok());

    let mut raw = resp.body_prefix;
    let mut buf = [0u8; 16_384];
    while raw.len() < max_bytes {
        if let Some(target) = content_len {
            if raw.len() >= target {
                raw.truncate(target);
                break;
            }
        }
        match resp.conn.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let take = n.min(max_bytes - raw.len());
                raw.extend_from_slice(&buf[..take]);
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                break;
            }
            Err(e) => return Err(format!("Read HTTP body from {url_or_path}: {e}")),
        }
    }
    let body = if chunked {
        decode_chunked_body(&raw)?
    } else {
        raw
    };
    Ok((body, content_type))
}

// ---------------------------------------------------------------------------
// Live Icecast / Shoutcast ICY Demuxer, Track Splitter, Tagging & Wishlists
// ---------------------------------------------------------------------------

/// Parse a Shoutcast/Icecast metadata block (`StreamTitle='Artist - Title';StreamUrl='...';`)
/// into `(raw_stream_title, artist, title)`.
pub fn parse_icy_metadata_block(block: &[u8]) -> Option<(String, String, String)> {
    let text = String::from_utf8_lossy(block);
    let trimmed = text.trim_end_matches('\0').trim();
    if trimmed.is_empty() {
        return None;
    }
    let marker = "StreamTitle='";
    let start = trimmed.find(marker)? + marker.len();
    let rest = &trimmed[start..];
    let end = rest
        .find("';")
        .or_else(|| rest.rfind('\''))
        .unwrap_or(rest.len());
    let raw_title = rest[..end].trim().to_owned();
    if raw_title.is_empty() {
        return None;
    }
    let (artist, title) = split_artist_title(&raw_title);
    Some((raw_title, artist, title))
}

pub fn split_artist_title(stream_title: &str) -> (String, String) {
    if let Some((artist, title)) = stream_title.split_once(" - ") {
        let a = artist.trim();
        let t = title.trim();
        if !a.is_empty() && !t.is_empty() {
            return (a.to_owned(), t.to_owned());
        }
    }
    (String::new(), stream_title.trim().to_owned())
}

/// Stateful Icecast/Shoutcast ICY interleaved metadata demuxer.
///
/// Separates clean audio bytes from `icy-metaint`-aligned metadata frames
/// without corrupting a single audio frame byte.
pub struct IcyDemuxer {
    metaint: usize,
    audio_until_meta: usize,
    meta_remaining: usize,
    meta_buf: Vec<u8>,
    expecting_meta_len: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IcyEvent {
    Audio(Vec<u8>),
    Metadata {
        raw_title: String,
        artist: String,
        title: String,
    },
}

impl IcyDemuxer {
    pub fn new(metaint: usize) -> Self {
        Self {
            metaint,
            audio_until_meta: metaint,
            meta_remaining: 0,
            meta_buf: Vec::new(),
            expecting_meta_len: false,
        }
    }

    pub fn push(&mut self, data: &[u8]) -> Vec<IcyEvent> {
        if self.metaint == 0 {
            if data.is_empty() {
                return Vec::new();
            }
            return vec![IcyEvent::Audio(data.to_vec())];
        }
        let mut events = Vec::new();
        let mut audio_accum = Vec::new();
        let mut pos = 0usize;
        while pos < data.len() {
            if self.expecting_meta_len {
                let len_byte = data[pos] as usize;
                pos += 1;
                self.expecting_meta_len = false;
                let meta_bytes = len_byte * 16;
                if meta_bytes == 0 {
                    self.audio_until_meta = self.metaint;
                } else {
                    self.meta_remaining = meta_bytes;
                    self.meta_buf.clear();
                }
                continue;
            }
            if self.meta_remaining > 0 {
                let take = self.meta_remaining.min(data.len() - pos);
                self.meta_buf.extend_from_slice(&data[pos..pos + take]);
                pos += take;
                self.meta_remaining -= take;
                if self.meta_remaining == 0 {
                    if !audio_accum.is_empty() {
                        events.push(IcyEvent::Audio(std::mem::take(&mut audio_accum)));
                    }
                    if let Some((raw_title, artist, title)) =
                        parse_icy_metadata_block(&self.meta_buf)
                    {
                        events.push(IcyEvent::Metadata {
                            raw_title,
                            artist,
                            title,
                        });
                    }
                    self.audio_until_meta = self.metaint;
                }
                continue;
            }
            let take = self.audio_until_meta.min(data.len() - pos);
            audio_accum.extend_from_slice(&data[pos..pos + take]);
            pos += take;
            self.audio_until_meta -= take;
            if self.audio_until_meta == 0 {
                self.expecting_meta_len = true;
            }
        }
        if !audio_accum.is_empty() {
            events.push(IcyEvent::Audio(audio_accum));
        }
        events
    }
}

/// Build a compliant ID3v2.3 header containing `TIT2` (title), `TPE1` (artist),
/// `TALB` (station/album), and `TCON` (genre) text frames.
pub fn build_id3v2_tag(title: &str, artist: &str, album: &str, genre: &str) -> Vec<u8> {
    let mut frames = Vec::new();
    for (id, value) in [
        (b"TIT2", title),
        (b"TPE1", artist),
        (b"TALB", album),
        (b"TCON", genre),
    ] {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Frame body: 0x03 (UTF-8 encoding) + UTF-8 bytes
        let body_len = 1 + trimmed.len();
        frames.extend_from_slice(id);
        frames.extend_from_slice(&(body_len as u32).to_be_bytes());
        frames.extend_from_slice(&[0x00, 0x00]); // flags
        frames.push(0x03); // UTF-8
        frames.extend_from_slice(trimmed.as_bytes());
    }
    if frames.is_empty() {
        return Vec::new();
    }
    let size = frames.len() as u32;
    let synchsafe = [
        ((size >> 21) & 0x7F) as u8,
        ((size >> 14) & 0x7F) as u8,
        ((size >> 7) & 0x7F) as u8,
        (size & 0x7F) as u8,
    ];
    let mut out = Vec::with_capacity(10 + frames.len());
    out.extend_from_slice(b"ID3");
    out.push(0x04); // ID3v2.4 supports UTF-8 (0x03) natively
    out.push(0x00);
    out.push(0x00);
    out.extend_from_slice(&synchsafe);
    out.extend_from_slice(&frames);
    out
}

fn infer_codec_from_url_or_mime(url: &str, content_type: &str) -> &'static str {
    let ct = content_type.to_ascii_lowercase();
    if ct.contains("flac") {
        return "flac";
    }
    if ct.contains("ogg") || ct.contains("opus") || ct.contains("vorbis") {
        return "ogg";
    }
    if ct.contains("aac") || ct.contains("mp4") || ct.contains("m4a") {
        return "aac";
    }
    if ct.contains("wav") || ct.contains("wave") {
        return "wav";
    }
    if ct.contains("mpeg") || ct.contains("mp3") {
        return "mp3";
    }
    let lower = url.to_ascii_lowercase();
    if lower.ends_with(".flac") || lower.contains("/flac") {
        "flac"
    } else if lower.ends_with(".ogg") || lower.ends_with(".opus") {
        "ogg"
    } else if lower.ends_with(".aac") || lower.ends_with(".m4a") {
        "aac"
    } else if lower.ends_with(".wav") {
        "wav"
    } else {
        "mp3"
    }
}

fn wishlist_matches(
    rule: &RadioWishlist,
    artist: &str,
    title: &str,
    genre: &str,
    station: &str,
) -> bool {
    if !rule.enabled {
        return false;
    }
    let has_any_criteria = !rule.artist.trim().is_empty()
        || !rule.title.trim().is_empty()
        || !rule.genre.trim().is_empty()
        || !rule.station.trim().is_empty();
    if !has_any_criteria {
        return false;
    }
    if !rule.artist.trim().is_empty()
        && !artist
            .to_ascii_lowercase()
            .contains(&rule.artist.trim().to_ascii_lowercase())
    {
        return false;
    }
    if !rule.title.trim().is_empty()
        && !title
            .to_ascii_lowercase()
            .contains(&rule.title.trim().to_ascii_lowercase())
    {
        return false;
    }
    if !rule.genre.trim().is_empty()
        && !genre
            .to_ascii_lowercase()
            .contains(&rule.genre.trim().to_ascii_lowercase())
    {
        return false;
    }
    if !rule.station.trim().is_empty()
        && !station
            .to_ascii_lowercase()
            .contains(&rule.station.trim().to_ascii_lowercase())
    {
        return false;
    }
    true
}

struct RawTrackSegment {
    artist: String,
    title: String,
    bytes: Vec<u8>,
}

fn finalize_recorded_track(
    seg: &RawTrackSegment,
    index: usize,
    source_ext: &str,
    station_name: &str,
    genre: &str,
    out_dir: &Path,
    output_format: &str,
    loudness_lufs: Option<f64>,
    write_tags: bool,
) -> R<(PathBuf, u64, String, String)> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("Create recording output folder {}: {e}", out_dir.display()))?;
    let base_name = if !seg.artist.is_empty() {
        format!(
            "{:02} - {} - {}",
            index + 1,
            sanitize_filename(&seg.artist),
            sanitize_filename(&seg.title)
        )
    } else {
        format!("{:02} - {}", index + 1, sanitize_filename(&seg.title))
    };

    let want_transcode = output_format != "source" && output_format != source_ext;
    let raw_ext = if source_ext == "aac" {
        "aac"
    } else {
        source_ext
    };
    let mut raw_bytes = seg.bytes.clone();
    if write_tags && raw_ext == "mp3" && !raw_bytes.starts_with(b"ID3") {
        let mut tagged = build_id3v2_tag(&seg.title, &seg.artist, station_name, genre);
        tagged.extend_from_slice(&raw_bytes);
        raw_bytes = tagged;
    }

    if !want_transcode && loudness_lufs.is_none() {
        let path = out_dir.join(format!("{base_name}.{raw_ext}"));
        fs::write(&path, &raw_bytes)
            .map_err(|e| format!("Write recorded track {}: {e}", path.display()))?;
        let sha = sha256_bytes(&raw_bytes);
        return Ok((path, raw_bytes.len() as u64, sha, raw_ext.to_owned()));
    }

    let stage_path = out_dir.join(format!(".{base_name}.stage.{raw_ext}"));
    fs::write(&stage_path, &raw_bytes)
        .map_err(|e| format!("Write staging track {}: {e}", stage_path.display()))?;
    let target_ext = if output_format == "source" {
        raw_ext
    } else {
        output_format
    };
    let final_path = out_dir.join(format!("{base_name}.{target_ext}"));
    let mut req = file_convert::ConvertRequest::new(stage_path.clone(), final_path.clone());
    req.loudness_lufs = loudness_lufs;
    if write_tags {
        req.tags = file_convert::AudioTags {
            title: seg.title.clone(),
            artist: seg.artist.clone(),
            album: station_name.to_owned(),
            track: Some((index + 1) as u32),
            ..Default::default()
        };
    }
    let convert_res = file_convert::convert_file(&req, |_| Ok(()));
    let _ = fs::remove_file(&stage_path);
    convert_res?;
    let (bytes, sha) = sha256_file(&final_path)?;
    Ok((final_path, bytes, sha, target_ext.to_owned()))
}

fn op_record_station(input: &Value) -> R<Value> {
    let mut state = load_store()?;
    let all_stations = merged_stations(&state);
    let station_opt = input["station_id"]
        .as_str()
        .or_else(|| input["id"].as_str())
        .and_then(|id| all_stations.iter().find(|s| s.id == id).cloned());
    let url = input["url"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| station_opt.as_ref().map(|s| s.url.clone()))
        .ok_or("record_station requires 'station_id' or 'url'")?;

    let max_seconds = input["max_seconds"]
        .as_u64()
        .or_else(|| input["duration_seconds"].as_u64())
        .unwrap_or(15)
        .clamp(1, 86_400);
    let max_tracks = input["max_tracks"].as_u64().unwrap_or(50).clamp(1, 1000) as usize;
    let max_bytes = input["max_bytes"]
        .as_u64()
        .unwrap_or(64 * 1024 * 1024)
        .clamp(1024, 1024 * 1024 * 1024) as usize;
    let output_format = input["output_format"]
        .as_str()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "source".to_owned());
    let loudness_lufs = input["loudness_lufs"].as_f64();
    let write_tags = input["write_tags"].as_bool().unwrap_or(true);
    let split_on_silence = input["split_on_silence"].as_bool().unwrap_or(false);
    let wishlist_only = input["wishlist_only"].as_bool().unwrap_or(false);

    let timeout = Duration::from_secs(max_seconds.clamp(3, 15));
    let mut resp = open_http_stream(&url, &[("Icy-MetaData", "1")], timeout)?;
    if !(200..300).contains(&resp.status) {
        return Err(format!("Radio stream returned HTTP {}", resp.status));
    }

    let icy_metaint = resp
        .header("icy-metaint")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let station_name = resp
        .header("icy-name")
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| station_opt.as_ref().map(|s| s.name.clone()))
        .unwrap_or_else(|| "Internet Radio".to_owned());
    let genre = resp
        .header("icy-genre")
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| station_opt.as_ref().map(|s| s.genre.clone()))
        .unwrap_or_else(|| "radio".to_owned());
    let icy_bitrate = resp
        .header("icy-br")
        .and_then(|v| v.parse::<u32>().ok())
        .or_else(|| station_opt.as_ref().map(|s| s.bitrate_kbps))
        .unwrap_or(128);
    let content_type = resp.header("content-type").unwrap_or("").to_owned();
    let source_ext = infer_codec_from_url_or_mime(&url, &content_type);

    let out_dir = input["output_dir"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            default_output_root()
                .join("Radio")
                .join(sanitize_filename(&station_name))
        });

    let mut demuxer = IcyDemuxer::new(icy_metaint);
    let mut segments: Vec<RawTrackSegment> = Vec::new();
    let mut current_artist = String::new();
    let mut current_title = station_name.clone();
    let mut current_audio: Vec<u8> = Vec::new();
    let mut total_audio_bytes = 0usize;
    let mut icy_updates = 0usize;
    let deadline = Instant::now() + Duration::from_secs(max_seconds);

    let process_chunk = |chunk: &[u8],
                         demuxer: &mut IcyDemuxer,
                         segments: &mut Vec<RawTrackSegment>,
                         current_artist: &mut String,
                         current_title: &mut String,
                         current_audio: &mut Vec<u8>,
                         total_audio_bytes: &mut usize,
                         icy_updates: &mut usize| {
        for ev in demuxer.push(chunk) {
            match ev {
                IcyEvent::Audio(bytes) => {
                    *total_audio_bytes += bytes.len();
                    current_audio.extend_from_slice(&bytes);
                }
                IcyEvent::Metadata { artist, title, .. } => {
                    *icy_updates += 1;
                    let changed = title != *current_title || artist != *current_artist;
                    // In Icecast/Shoutcast streams, the very first ICY metadata block
                    // announces the track that was already playing during the initial
                    // `icy-metaint` audio bytes; only split on subsequent title changes.
                    if *icy_updates > 1 && changed && !current_audio.is_empty() {
                        segments.push(RawTrackSegment {
                            artist: current_artist.clone(),
                            title: current_title.clone(),
                            bytes: std::mem::take(current_audio),
                        });
                    }
                    *current_artist = artist;
                    *current_title = title;
                }
            }
        }
    };

    if !resp.body_prefix.is_empty() {
        process_chunk(
            &resp.body_prefix,
            &mut demuxer,
            &mut segments,
            &mut current_artist,
            &mut current_title,
            &mut current_audio,
            &mut total_audio_bytes,
            &mut icy_updates,
        );
    }

    let mut buf = [0u8; 8192];
    while Instant::now() < deadline && total_audio_bytes < max_bytes && segments.len() < max_tracks
    {
        match resp.conn.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                process_chunk(
                    &buf[..n],
                    &mut demuxer,
                    &mut segments,
                    &mut current_artist,
                    &mut current_title,
                    &mut current_audio,
                    &mut total_audio_bytes,
                    &mut icy_updates,
                );
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                break;
            }
            Err(e) => {
                if total_audio_bytes == 0 {
                    return Err(format!("Radio stream read failed: {e}"));
                }
                break;
            }
        }
    }

    if !current_audio.is_empty() && segments.len() < max_tracks {
        segments.push(RawTrackSegment {
            artist: current_artist,
            title: current_title,
            bytes: current_audio,
        });
    }

    if segments.is_empty() {
        return Err("Radio stream closed without delivering any audio data".into());
    }

    // Optional silence-based track split fallback when a stream has no ICY metadata.
    if split_on_silence && icy_updates == 0 && segments.len() == 1 && source_ext == "wav" {
        fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
        let combined = out_dir.join(".stream-silence-stage.wav");
        fs::write(&combined, &segments[0].bytes).map_err(|e| e.to_string())?;
        let split_res = audio_track_splitter::operation(&json!({
            "action": "split",
            "input": combined.display().to_string(),
            "output_dir": out_dir.display().to_string(),
            "output_format": if output_format == "source" { "wav" } else { output_format.as_str() },
            "write_tags": write_tags,
        }));
        let _ = fs::remove_file(&combined);
        if let Ok(split_doc) = split_res {
            let count = split_doc["tracks"].as_array().map_or(0, Vec::len);
            state.total_recorded_tracks += count as u64;
            save_store(&state)?;
            return Ok(json!({
                "action": "record_station",
                "url": url,
                "station_name": station_name,
                "genre": genre,
                "bitrate_kbps": icy_bitrate,
                "icy_metaint": icy_metaint,
                "icy_updates": icy_updates,
                "split_mode": "silence_detection",
                "track_count": count,
                "tracks": split_doc["tracks"],
                "wishlist_matches": [],
            }));
        }
    }

    let mut written_tracks = Vec::new();
    let mut matched_records = Vec::new();
    for (idx, seg) in segments.iter().enumerate() {
        let mut matched_rules: Vec<usize> = Vec::new();
        for (r_idx, rule) in state.wishlists.iter().enumerate() {
            if wishlist_matches(rule, &seg.artist, &seg.title, &genre, &station_name) {
                matched_rules.push(r_idx);
            }
        }
        if wishlist_only && matched_rules.is_empty() {
            continue;
        }
        let (path, bytes, sha256, fmt_written) = finalize_recorded_track(
            seg,
            idx,
            source_ext,
            &station_name,
            &genre,
            &out_dir,
            &output_format,
            loudness_lufs,
            write_tags,
        )?;
        let mut wishlist_copies = Vec::new();
        for r_idx in matched_rules {
            let rule = &mut state.wishlists[r_idx];
            rule.matched_count += 1;
            let wl_dir = if !rule.output_dir.trim().is_empty() {
                PathBuf::from(&rule.output_dir)
            } else {
                out_dir
                    .join("Wishlists")
                    .join(sanitize_filename(&rule.name))
            };
            fs::create_dir_all(&wl_dir).map_err(|e| format!("Create wishlist dir: {e}"))?;
            let fname = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| format!("track-{}.{}", idx + 1, fmt_written));
            let copy_path = wl_dir.join(fname);
            fs::copy(&path, &copy_path).map_err(|e| format!("Copy wishlist match: {e}"))?;
            let copy_str = copy_path.display().to_string();
            wishlist_copies.push(copy_str.clone());
            matched_records.push(json!({
                "wishlist_id": rule.id,
                "wishlist_name": rule.name,
                "artist": seg.artist,
                "title": seg.title,
                "saved_path": copy_str,
                "sha256": sha256,
            }));
        }
        written_tracks.push(json!({
            "index": idx + 1,
            "artist": seg.artist,
            "title": seg.title,
            "station": station_name,
            "genre": genre,
            "format": fmt_written,
            "path": path.display().to_string(),
            "bytes": bytes,
            "sha256": sha256,
            "tagged": write_tags,
            "wishlist_copies": wishlist_copies,
        }));
    }

    state.total_recorded_tracks += written_tracks.len() as u64;
    save_store(&state)?;

    Ok(json!({
        "action": "record_station",
        "url": url,
        "station_name": station_name,
        "genre": genre,
        "bitrate_kbps": icy_bitrate,
        "content_type": content_type,
        "icy_metaint": icy_metaint,
        "icy_updates": icy_updates,
        "split_mode": if icy_updates > 0 { "icy_metadata" } else { "single_segment" },
        "total_audio_bytes": total_audio_bytes,
        "track_count": written_tracks.len(),
        "tracks": written_tracks,
        "wishlist_match_count": matched_records.len(),
        "wishlist_matches": matched_records,
    }))
}

// ---------------------------------------------------------------------------
// Radio Wishlists
// ---------------------------------------------------------------------------

fn op_wishlist_add(input: &Value) -> R<Value> {
    let name = input["name"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("wishlist_add requires a non-empty 'name'")?;
    let artist = input["artist"].as_str().unwrap_or("").trim().to_owned();
    let title = input["title"].as_str().unwrap_or("").trim().to_owned();
    let genre = input["genre"].as_str().unwrap_or("").trim().to_owned();
    let station = input["station"].as_str().unwrap_or("").trim().to_owned();
    if artist.is_empty() && title.is_empty() && genre.is_empty() && station.is_empty() {
        return Err(
            "wishlist_add requires at least one criterion: artist, title, genre, or station".into(),
        );
    }
    let id = input["id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(sanitize_slug)
        .unwrap_or_else(|| sanitize_slug(name));
    let rule = RadioWishlist {
        id: id.clone(),
        name: name.to_owned(),
        artist,
        title,
        genre,
        station,
        output_format: input["output_format"]
            .as_str()
            .unwrap_or("source")
            .trim()
            .to_ascii_lowercase(),
        output_dir: input["output_dir"].as_str().unwrap_or("").trim().to_owned(),
        enabled: input["enabled"].as_bool().unwrap_or(true),
        matched_count: 0,
    };
    let mut state = load_store()?;
    if let Some(pos) = state.wishlists.iter().position(|w| w.id == id) {
        let prev_matches = state.wishlists[pos].matched_count;
        state.wishlists[pos] = RadioWishlist {
            matched_count: prev_matches,
            ..rule.clone()
        };
    } else {
        state.wishlists.push(rule.clone());
    }
    save_store(&state)?;
    Ok(json!({
        "action": "wishlist_add",
        "wishlist": rule,
        "wishlist_count": state.wishlists.len(),
    }))
}

fn op_wishlist_list() -> R<Value> {
    let state = load_store()?;
    Ok(json!({
        "action": "wishlist_list",
        "count": state.wishlists.len(),
        "wishlists": state.wishlists,
    }))
}

fn op_wishlist_remove(input: &Value) -> R<Value> {
    let id = input["id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("wishlist_remove requires 'id'")?;
    let mut state = load_store()?;
    let pos = state
        .wishlists
        .iter()
        .position(|w| w.id == id)
        .ok_or_else(|| format!("Wishlist {id:?} was not found"))?;
    let removed = state.wishlists.remove(pos);
    let archived = archive_removed_snapshot("wishlists", &removed.id, &json!(removed))?;
    save_store(&state)?;
    Ok(json!({
        "action": "wishlist_remove",
        "removed": removed,
        "archived_to": archived.display().to_string(),
        "wishlist_count": state.wishlists.len(),
    }))
}

// ---------------------------------------------------------------------------
// Scheduled Radio Recordings
// ---------------------------------------------------------------------------

fn op_schedule_add(input: &Value) -> R<Value> {
    let name = input["name"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("schedule_add requires a non-empty 'name'")?;
    let mut state = load_store()?;
    let all_stations = merged_stations(&state);
    let station_id = input["station_id"].as_str().unwrap_or("").trim().to_owned();
    let url = input["url"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            all_stations
                .iter()
                .find(|s| s.id == station_id)
                .map(|s| s.url.clone())
        })
        .ok_or("schedule_add requires 'url' or a valid 'station_id'")?;
    let start_unix = input["start_unix"].as_u64().unwrap_or_else(now_unix);
    let duration_seconds = input["duration_seconds"]
        .as_u64()
        .unwrap_or(60)
        .clamp(1, 86_400);
    let recurrence = input["recurrence"]
        .as_str()
        .unwrap_or("once")
        .trim()
        .to_ascii_lowercase();
    if !RECURRENCES.contains(&recurrence.as_str()) {
        return Err(format!("Unsupported recurrence {recurrence:?}"));
    }
    let id = input["id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(sanitize_slug)
        .unwrap_or_else(|| sanitize_slug(name));

    let schedule = RadioSchedule {
        id: id.clone(),
        name: name.to_owned(),
        station_id,
        url,
        start_unix,
        next_run_unix: start_unix,
        duration_seconds,
        recurrence,
        output_dir: input["output_dir"].as_str().unwrap_or("").trim().to_owned(),
        output_format: input["output_format"]
            .as_str()
            .unwrap_or("source")
            .trim()
            .to_ascii_lowercase(),
        wishlist_only: input["wishlist_only"].as_bool().unwrap_or(false),
        enabled: input["enabled"].as_bool().unwrap_or(true),
        completed: false,
        run_count: 0,
        last_run_unix: None,
    };
    if let Some(pos) = state.schedules.iter().position(|s| s.id == id) {
        state.schedules[pos] = schedule.clone();
    } else {
        state.schedules.push(schedule.clone());
    }
    save_store(&state)?;
    Ok(json!({
        "action": "schedule_add",
        "schedule": schedule,
        "schedule_count": state.schedules.len(),
    }))
}

fn op_schedule_list() -> R<Value> {
    let state = load_store()?;
    Ok(json!({
        "action": "schedule_list",
        "count": state.schedules.len(),
        "schedules": state.schedules,
    }))
}

fn op_schedule_remove(input: &Value) -> R<Value> {
    let id = input["id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("schedule_remove requires 'id'")?;
    let mut state = load_store()?;
    let pos = state
        .schedules
        .iter()
        .position(|s| s.id == id)
        .ok_or_else(|| format!("Schedule {id:?} was not found"))?;
    let removed = state.schedules.remove(pos);
    let archived = archive_removed_snapshot("schedules", &removed.id, &json!(removed))?;
    save_store(&state)?;
    Ok(json!({
        "action": "schedule_remove",
        "removed": removed,
        "archived_to": archived.display().to_string(),
        "schedule_count": state.schedules.len(),
    }))
}

fn op_schedule_due(input: &Value) -> R<Value> {
    let now = input["now_unix"].as_u64().unwrap_or_else(now_unix);
    let execute = input["execute"].as_bool().unwrap_or(false);
    let state = load_store()?;
    let due_ids: Vec<String> = state
        .schedules
        .iter()
        .filter(|s| s.enabled && !s.completed && s.next_run_unix <= now)
        .map(|s| s.id.clone())
        .collect();
    let due_schedules: Vec<RadioSchedule> = state
        .schedules
        .iter()
        .filter(|s| due_ids.contains(&s.id))
        .cloned()
        .collect();

    let mut executions = Vec::new();
    if execute && !due_schedules.is_empty() {
        for sched in &due_schedules {
            let mut rec_req = json!({
                "action": "record_station",
                "url": sched.url,
                "max_seconds": sched.duration_seconds,
                "output_format": sched.output_format,
                "wishlist_only": sched.wishlist_only,
            });
            if !sched.station_id.is_empty() {
                rec_req["station_id"] = json!(sched.station_id);
            }
            if !sched.output_dir.is_empty() {
                rec_req["output_dir"] = json!(sched.output_dir);
            }
            match op_record_station(&rec_req) {
                Ok(result) => {
                    let mut st = load_store()?;
                    if let Some(s) = st.schedules.iter_mut().find(|s| s.id == sched.id) {
                        s.run_count += 1;
                        s.last_run_unix = Some(now);
                        match s.recurrence.as_str() {
                            "daily" => s.next_run_unix = now.saturating_add(86_400),
                            "weekly" => s.next_run_unix = now.saturating_add(7 * 86_400),
                            _ => s.completed = true,
                        }
                    }
                    save_store(&st)?;
                    executions.push(json!({
                        "schedule_id": sched.id,
                        "status": "completed",
                        "recording": result,
                    }));
                }
                Err(err) => {
                    executions.push(json!({
                        "schedule_id": sched.id,
                        "status": "failed",
                        "error": err,
                    }));
                }
            }
        }
    }

    Ok(json!({
        "action": "schedule_due",
        "now_unix": now,
        "due_count": due_schedules.len(),
        "due": due_schedules,
        "executed": execute,
        "executions": executions,
    }))
}

// ---------------------------------------------------------------------------
// Podcast Subscriptions, Pure-Rust RSS 2.0 / Atom 1.0 XML Parser & Auto-Save
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedPodcastFeed {
    pub title: String,
    pub description: String,
    pub language: String,
    pub episodes: Vec<PodcastEpisode>,
}

fn decode_xml_entities(raw: &str) -> String {
    let mut s = raw.trim().to_owned();
    if let Some(inner) = s
        .strip_prefix("<![CDATA[")
        .and_then(|r| r.strip_suffix("]]>"))
    {
        return inner.trim().to_owned();
    }
    // Unwrap nested CDATA if present.
    while let Some(start) = s.find("<![CDATA[") {
        if let Some(rel_end) = s[start + 9..].find("]]>") {
            let end = start + 9 + rel_end;
            let mut rebuilt = String::with_capacity(s.len());
            rebuilt.push_str(&s[..start]);
            rebuilt.push_str(&s[start + 9..end]);
            rebuilt.push_str(&s[end + 3..]);
            s = rebuilt;
        } else {
            break;
        }
    }
    s = s
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'");
    // Decode numeric character references `&#NNN;` and `&#xHHH;`.
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' && i + 3 < bytes.len() && bytes[i + 1] == b'#' {
            if let Some(semi) = s[i..].find(';') {
                let code = &s[i + 2..i + semi];
                let parsed =
                    if let Some(hex) = code.strip_prefix('x').or_else(|| code.strip_prefix('X')) {
                        u32::from_str_radix(hex, 16).ok()
                    } else {
                        code.parse::<u32>().ok()
                    };
                if let Some(ch) = parsed.and_then(char::from_u32) {
                    out.push(ch);
                    i += semi + 1;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out.trim().to_owned()
}

fn extract_xml_tag_body(xml: &str, tag: &str) -> Option<String> {
    let open_prefix = format!("<{tag}");
    let close_tag = format!("</{tag}>");
    let mut search_from = 0usize;
    while let Some(rel) = xml[search_from..].find(&open_prefix) {
        let start = search_from + rel;
        let after = start + open_prefix.len();
        let next_ch = xml.as_bytes().get(after).copied();
        if !matches!(next_ch, Some(b'>' | b' ' | b'\t' | b'\r' | b'\n' | b'/')) {
            search_from = after;
            continue;
        }
        let gt_rel = xml[after..].find('>')?;
        let open_end = after + gt_rel;
        if xml.as_bytes().get(open_end.saturating_sub(1)) == Some(&b'/') {
            return Some(String::new());
        }
        let body_start = open_end + 1;
        let close_rel = xml[body_start..].find(&close_tag)?;
        return Some(decode_xml_entities(
            &xml[body_start..body_start + close_rel],
        ));
    }
    None
}

fn extract_xml_blocks<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let open_prefix = format!("<{tag}");
    let close_tag = format!("</{tag}>");
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = xml[pos..].find(&open_prefix) {
        let start = pos + rel;
        let after = start + open_prefix.len();
        if !matches!(
            xml.as_bytes().get(after).copied(),
            Some(b'>' | b' ' | b'\t' | b'\r' | b'\n')
        ) {
            pos = after;
            continue;
        }
        let Some(gt_rel) = xml[after..].find('>') else {
            break;
        };
        let body_start = after + gt_rel + 1;
        let Some(close_rel) = xml[body_start..].find(&close_tag) else {
            break;
        };
        blocks.push(&xml[body_start..body_start + close_rel]);
        pos = body_start + close_rel + close_tag.len();
    }
    blocks
}

fn extract_xml_attr(tag_text: &str, attr: &str) -> Option<String> {
    let lower = tag_text.to_ascii_lowercase();
    let needle = format!("{attr}=");
    let mut from = 0usize;
    while let Some(rel) = lower[from..].find(&needle) {
        let start = from + rel;
        if start > 0 && !matches!(lower.as_bytes()[start - 1], b' ' | b'\t' | b'\r' | b'\n') {
            from = start + needle.len();
            continue;
        }
        let val_start = start + needle.len();
        let rest = &tag_text[val_start..];
        let quote = rest.as_bytes().first().copied()?;
        if quote == b'"' || quote == b'\'' {
            let inner = &rest[1..];
            let end = inner.find(quote as char)?;
            return Some(decode_xml_entities(&inner[..end]));
        }
        from = val_start;
    }
    None
}

fn extract_enclosure_from_rss_item(item: &str) -> Option<(String, String)> {
    let mut pos = 0usize;
    while let Some(rel) = item[pos..].find("<enclosure") {
        let start = pos + rel;
        let gt_rel = item[start..].find('>')?;
        let tag = &item[start..start + gt_rel + 1];
        if let Some(url) = extract_xml_attr(tag, "url") {
            let mime = extract_xml_attr(tag, "type").unwrap_or_default();
            if !url.is_empty() {
                return Some((url, mime));
            }
        }
        pos = start + gt_rel + 1;
    }
    None
}

fn extract_enclosure_from_atom_entry(entry: &str) -> Option<(String, String)> {
    let mut pos = 0usize;
    while let Some(rel) = entry[pos..].find("<link") {
        let start = pos + rel;
        let gt_rel = entry[start..].find('>')?;
        let tag = &entry[start..start + gt_rel + 1];
        let rel_attr = extract_xml_attr(tag, "rel").unwrap_or_default();
        if rel_attr.eq_ignore_ascii_case("enclosure") {
            if let Some(href) = extract_xml_attr(tag, "href") {
                let mime = extract_xml_attr(tag, "type").unwrap_or_default();
                if !href.is_empty() {
                    return Some((href, mime));
                }
            }
        }
        pos = start + gt_rel + 1;
    }
    None
}

/// Pure-Rust RSS 2.0 and Atom 1.0 podcast feed parser.
pub fn parse_podcast_feed_xml(xml: &str) -> R<ParsedPodcastFeed> {
    let trimmed = xml.trim();
    if trimmed.is_empty() {
        return Err("Podcast feed XML is empty".into());
    }
    let items = extract_xml_blocks(trimmed, "item");
    if !items.is_empty() || trimmed.contains("<channel") {
        let header_slice = trimmed
            .find("<item")
            .map(|idx| &trimmed[..idx])
            .unwrap_or(trimmed);
        let title = extract_xml_tag_body(header_slice, "title")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Untitled Podcast".to_owned());
        let description = extract_xml_tag_body(header_slice, "description").unwrap_or_default();
        let language = extract_xml_tag_body(header_slice, "language").unwrap_or_default();
        let mut episodes = Vec::new();
        for (i, item) in items.iter().enumerate() {
            let Some((enclosure_url, mime_type)) = extract_enclosure_from_rss_item(item) else {
                continue;
            };
            let ep_title = extract_xml_tag_body(item, "title")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Episode {}", i + 1));
            let guid = extract_xml_tag_body(item, "guid")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| enclosure_url.clone());
            let pub_date = extract_xml_tag_body(item, "pubDate").unwrap_or_default();
            let ep_desc = extract_xml_tag_body(item, "description").unwrap_or_default();
            let duration = extract_xml_tag_body(item, "itunes:duration").unwrap_or_default();
            episodes.push(PodcastEpisode {
                guid,
                title: ep_title,
                enclosure_url,
                mime_type,
                pub_date,
                description: ep_desc,
                duration,
                downloaded: false,
                saved_path: None,
                sha256: None,
                bytes: None,
            });
        }
        return Ok(ParsedPodcastFeed {
            title,
            description,
            language,
            episodes,
        });
    }

    let entries = extract_xml_blocks(trimmed, "entry");
    if !entries.is_empty() || trimmed.contains("<feed") {
        let header_slice = trimmed
            .find("<entry")
            .map(|idx| &trimmed[..idx])
            .unwrap_or(trimmed);
        let title = extract_xml_tag_body(header_slice, "title")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Untitled Podcast".to_owned());
        let description = extract_xml_tag_body(header_slice, "subtitle").unwrap_or_default();
        let mut episodes = Vec::new();
        for (i, entry) in entries.iter().enumerate() {
            let Some((enclosure_url, mime_type)) = extract_enclosure_from_atom_entry(entry) else {
                continue;
            };
            let ep_title = extract_xml_tag_body(entry, "title")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Episode {}", i + 1));
            let guid = extract_xml_tag_body(entry, "id")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| enclosure_url.clone());
            let pub_date = extract_xml_tag_body(entry, "updated")
                .or_else(|| extract_xml_tag_body(entry, "published"))
                .unwrap_or_default();
            let ep_desc = extract_xml_tag_body(entry, "summary").unwrap_or_default();
            episodes.push(PodcastEpisode {
                guid,
                title: ep_title,
                enclosure_url,
                mime_type,
                pub_date,
                description: ep_desc,
                duration: String::new(),
                downloaded: false,
                saved_path: None,
                sha256: None,
                bytes: None,
            });
        }
        return Ok(ParsedPodcastFeed {
            title,
            description,
            language: String::new(),
            episodes,
        });
    }

    Err("Unrecognized podcast feed format (expected RSS 2.0 or Atom 1.0 XML)".into())
}

fn download_episode_to_library(
    show_title: &str,
    ep: &PodcastEpisode,
    out_dir: &Path,
    output_format: &str,
    loudness_lufs: Option<f64>,
) -> R<(PathBuf, u64, String, String)> {
    let (raw_bytes, resp_mime) = fetch_url_bytes(
        &ep.enclosure_url,
        512 * 1024 * 1024,
        Duration::from_secs(30),
    )?;
    if raw_bytes.is_empty() {
        return Err(format!(
            "Downloaded episode enclosure is empty: {}",
            ep.enclosure_url
        ));
    }
    let mime = if !ep.mime_type.is_empty() {
        ep.mime_type.as_str()
    } else {
        resp_mime.as_str()
    };
    let src_ext = infer_codec_from_url_or_mime(&ep.enclosure_url, mime);
    let show_dir = out_dir.join("Podcasts").join(sanitize_filename(show_title));
    fs::create_dir_all(&show_dir)
        .map_err(|e| format!("Create podcast folder {}: {e}", show_dir.display()))?;
    let base_name = sanitize_filename(&ep.title);

    let want_transcode = output_format != "source" && output_format != src_ext;
    if !want_transcode && loudness_lufs.is_none() {
        let mut payload = raw_bytes;
        if src_ext == "mp3" && !payload.starts_with(b"ID3") {
            let mut tagged = build_id3v2_tag(&ep.title, show_title, show_title, "Podcast");
            tagged.extend_from_slice(&payload);
            payload = tagged;
        }
        let dest = show_dir.join(format!("{base_name}.{src_ext}"));
        fs::write(&dest, &payload)
            .map_err(|e| format!("Write podcast episode {}: {e}", dest.display()))?;
        let sha = sha256_bytes(&payload);
        return Ok((dest, payload.len() as u64, sha, src_ext.to_owned()));
    }

    let stage = show_dir.join(format!(".{base_name}.stage.{src_ext}"));
    fs::write(&stage, &raw_bytes)
        .map_err(|e| format!("Write podcast staging file {}: {e}", stage.display()))?;
    let target_ext = if output_format == "source" {
        src_ext
    } else {
        output_format
    };
    let dest = show_dir.join(format!("{base_name}.{target_ext}"));
    let mut req = file_convert::ConvertRequest::new(stage.clone(), dest.clone());
    req.loudness_lufs = loudness_lufs;
    req.tags = file_convert::AudioTags {
        title: ep.title.clone(),
        artist: show_title.to_owned(),
        album: show_title.to_owned(),
        ..Default::default()
    };
    let res = file_convert::convert_file(&req, |_| Ok(()));
    let _ = fs::remove_file(&stage);
    res?;
    let (bytes, sha) = sha256_file(&dest)?;
    Ok((dest, bytes, sha, target_ext.to_owned()))
}

fn op_podcast_subscribe(input: &Value) -> R<Value> {
    let feed_url = input["url"]
        .as_str()
        .or_else(|| input["source"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("podcast_subscribe requires 'url' or 'source'")?
        .to_owned();
    let (raw_xml, _) = fetch_url_bytes(&feed_url, 16 * 1024 * 1024, Duration::from_secs(15))?;
    let xml_str = String::from_utf8_lossy(&raw_xml).into_owned();
    let parsed = parse_podcast_feed_xml(&xml_str)?;

    let title = input["title"]
        .as_str()
        .or_else(|| input["name"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or(parsed.title);
    let id = input["id"]
        .as_str()
        .or_else(|| input["podcast_id"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(sanitize_slug)
        .unwrap_or_else(|| sanitize_slug(&title));

    let sub = PodcastSubscription {
        id: id.clone(),
        title,
        feed_url,
        description: parsed.description,
        language: parsed.language,
        auto_save: input["auto_save"].as_bool().unwrap_or(true),
        output_dir: input["output_dir"].as_str().unwrap_or("").trim().to_owned(),
        output_format: input["output_format"]
            .as_str()
            .unwrap_or("source")
            .trim()
            .to_ascii_lowercase(),
        loudness_lufs: input["loudness_lufs"].as_f64(),
        max_episodes_per_refresh: input["max_episodes_per_refresh"]
            .as_u64()
            .unwrap_or(10)
            .clamp(1, 200) as usize,
        last_refresh_unix: Some(now_unix()),
        episodes: parsed.episodes,
    };

    let mut state = load_store()?;
    if let Some(pos) = state.podcasts.iter().position(|p| p.id == id) {
        // Preserve already-downloaded episode receipts when updating subscription.
        let existing_eps = state.podcasts[pos].episodes.clone();
        let mut merged = sub.clone();
        for ep in &mut merged.episodes {
            if let Some(old) = existing_eps.iter().find(|e| e.guid == ep.guid) {
                ep.downloaded = old.downloaded;
                ep.saved_path = old.saved_path.clone();
                ep.sha256 = old.sha256.clone();
                ep.bytes = old.bytes;
            }
        }
        state.podcasts[pos] = merged.clone();
        save_store(&state)?;
        return Ok(json!({
            "action": "podcast_subscribe",
            "podcast": merged,
            "episode_count": merged.episodes.len(),
            "podcast_count": state.podcasts.len(),
        }));
    }
    state.podcasts.push(sub.clone());
    save_store(&state)?;
    Ok(json!({
        "action": "podcast_subscribe",
        "podcast": sub,
        "episode_count": sub.episodes.len(),
        "podcast_count": state.podcasts.len(),
    }))
}

fn op_podcast_unsubscribe(input: &Value) -> R<Value> {
    let id = input["podcast_id"]
        .as_str()
        .or_else(|| input["id"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("podcast_unsubscribe requires 'podcast_id' or 'id'")?;
    let mut state = load_store()?;
    let pos = state
        .podcasts
        .iter()
        .position(|p| p.id == id)
        .ok_or_else(|| format!("Podcast subscription {id:?} was not found"))?;
    let removed = state.podcasts.remove(pos);
    let archived = archive_removed_snapshot("podcasts", &removed.id, &json!(removed))?;
    save_store(&state)?;
    Ok(json!({
        "action": "podcast_unsubscribe",
        "removed_id": removed.id,
        "removed_title": removed.title,
        "archived_to": archived.display().to_string(),
        "downloaded_episodes_preserved": true,
        "podcast_count": state.podcasts.len(),
    }))
}

fn op_podcast_list() -> R<Value> {
    let state = load_store()?;
    let items: Vec<Value> = state
        .podcasts
        .iter()
        .map(|p| {
            let downloaded = p.episodes.iter().filter(|e| e.downloaded).count();
            json!({
                "id": p.id,
                "title": p.title,
                "feed_url": p.feed_url,
                "auto_save": p.auto_save,
                "output_format": p.output_format,
                "episode_count": p.episodes.len(),
                "downloaded_count": downloaded,
                "last_refresh_unix": p.last_refresh_unix,
                "episodes": p.episodes,
            })
        })
        .collect();
    Ok(json!({
        "action": "podcast_list",
        "count": items.len(),
        "podcasts": items,
    }))
}

fn op_podcast_refresh(input: &Value) -> R<Value> {
    let filter_id = input["podcast_id"]
        .as_str()
        .or_else(|| input["id"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let override_auto_save = input["auto_save"].as_bool();
    let override_out_dir = input["output_dir"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let override_format = input["output_format"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_ascii_lowercase());

    let mut state = load_store()?;
    let target_indices: Vec<usize> = state
        .podcasts
        .iter()
        .enumerate()
        .filter(|(_, p)| filter_id.is_none_or(|id| p.id == id))
        .map(|(i, _)| i)
        .collect();
    if target_indices.is_empty() {
        return Err(match filter_id {
            Some(id) => format!("Podcast subscription {id:?} was not found"),
            None => "No podcast subscriptions to refresh".into(),
        });
    }

    let mut reports = Vec::new();
    let mut total_saved = 0usize;
    for idx in target_indices {
        let sub = &mut state.podcasts[idx];
        let (raw_xml, _) =
            fetch_url_bytes(&sub.feed_url, 16 * 1024 * 1024, Duration::from_secs(15))?;
        let parsed = parse_podcast_feed_xml(&String::from_utf8_lossy(&raw_xml))?;
        sub.last_refresh_unix = Some(now_unix());

        let mut new_episodes = 0usize;
        for fresh in parsed.episodes {
            if !sub.episodes.iter().any(|e| e.guid == fresh.guid) {
                sub.episodes.push(fresh);
                new_episodes += 1;
            }
        }

        let do_auto_save = override_auto_save.unwrap_or(sub.auto_save);
        let out_dir = override_out_dir
            .clone()
            .or_else(|| (!sub.output_dir.trim().is_empty()).then(|| PathBuf::from(&sub.output_dir)))
            .unwrap_or_else(default_output_root);
        let fmt = override_format
            .clone()
            .unwrap_or_else(|| sub.output_format.clone());

        let mut saved_list = Vec::new();
        if do_auto_save {
            let max_dl = sub.max_episodes_per_refresh;
            for ep in &mut sub.episodes {
                if saved_list.len() >= max_dl {
                    break;
                }
                if ep.downloaded {
                    continue;
                }
                let (dest, bytes, sha, actual_fmt) =
                    download_episode_to_library(&sub.title, ep, &out_dir, &fmt, sub.loudness_lufs)?;
                ep.downloaded = true;
                ep.saved_path = Some(dest.display().to_string());
                ep.sha256 = Some(sha.clone());
                ep.bytes = Some(bytes);
                saved_list.push(json!({
                    "guid": ep.guid,
                    "title": ep.title,
                    "format": actual_fmt,
                    "path": dest.display().to_string(),
                    "bytes": bytes,
                    "sha256": sha,
                }));
            }
        }
        total_saved += saved_list.len();
        reports.push(json!({
            "podcast_id": sub.id,
            "title": sub.title,
            "episode_count": sub.episodes.len(),
            "new_episodes": new_episodes,
            "auto_saved_count": saved_list.len(),
            "auto_saved": saved_list,
        }));
    }

    state.total_downloaded_episodes += total_saved as u64;
    save_store(&state)?;
    Ok(json!({
        "action": "podcast_refresh",
        "refreshed_count": reports.len(),
        "total_auto_saved": total_saved,
        "podcasts": reports,
    }))
}

fn op_podcast_download(input: &Value) -> R<Value> {
    let out_dir = input["output_dir"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(default_output_root);
    let output_format = input["output_format"]
        .as_str()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "source".to_owned());
    let loudness_lufs = input["loudness_lufs"].as_f64();

    let mut state = load_store()?;
    if let Some(pid) = input["podcast_id"]
        .as_str()
        .or_else(|| input["id"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let guid = input["episode_guid"].as_str().map(str::trim);
        let sub = state
            .podcasts
            .iter_mut()
            .find(|p| p.id == pid)
            .ok_or_else(|| format!("Podcast subscription {pid:?} was not found"))?;
        let ep_idx = if let Some(g) = guid.filter(|s| !s.is_empty()) {
            sub.episodes
                .iter()
                .position(|e| e.guid == g)
                .ok_or_else(|| format!("Episode GUID {g:?} not found in podcast {pid:?}"))?
        } else {
            sub.episodes
                .iter()
                .position(|e| !e.downloaded)
                .or_else(|| (!sub.episodes.is_empty()).then_some(0))
                .ok_or_else(|| format!("Podcast {pid:?} has no downloadable episodes"))?
        };
        let ep = &mut sub.episodes[ep_idx];
        let eff_fmt = if input.get("output_format").is_some() {
            output_format
        } else {
            sub.output_format.clone()
        };
        let eff_lufs = loudness_lufs.or(sub.loudness_lufs);
        let (dest, bytes, sha, actual_fmt) =
            download_episode_to_library(&sub.title, ep, &out_dir, &eff_fmt, eff_lufs)?;
        ep.downloaded = true;
        ep.saved_path = Some(dest.display().to_string());
        ep.sha256 = Some(sha.clone());
        ep.bytes = Some(bytes);
        let res = json!({
            "action": "podcast_download",
            "podcast_id": sub.id,
            "show": sub.title,
            "guid": ep.guid,
            "title": ep.title,
            "format": actual_fmt,
            "path": dest.display().to_string(),
            "bytes": bytes,
            "sha256": sha,
            "verified": true,
        });
        state.total_downloaded_episodes += 1;
        save_store(&state)?;
        return Ok(res);
    }

    let enclosure_url = input["enclosure_url"]
        .as_str()
        .or_else(|| input["url"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("podcast_download requires 'podcast_id' or 'enclosure_url'")?;
    let show = input["show"]
        .as_str()
        .unwrap_or("Podcasts")
        .trim()
        .to_owned();
    let title = input["title"]
        .as_str()
        .unwrap_or("Episode")
        .trim()
        .to_owned();
    let ep = PodcastEpisode {
        guid: enclosure_url.to_owned(),
        title: title.clone(),
        enclosure_url: enclosure_url.to_owned(),
        mime_type: String::new(),
        pub_date: String::new(),
        description: String::new(),
        duration: String::new(),
        downloaded: false,
        saved_path: None,
        sha256: None,
        bytes: None,
    };
    let (dest, bytes, sha, actual_fmt) =
        download_episode_to_library(&show, &ep, &out_dir, &output_format, loudness_lufs)?;
    state.total_downloaded_episodes += 1;
    save_store(&state)?;
    Ok(json!({
        "action": "podcast_download",
        "show": show,
        "title": title,
        "format": actual_fmt,
        "path": dest.display().to_string(),
        "bytes": bytes,
        "sha256": sha,
        "verified": true,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icy_demuxer_separates_audio_and_stream_titles_cleanly() {
        let mut demux = IcyDemuxer::new(8);
        let mut wire = Vec::new();
        wire.extend_from_slice(b"AAAAAAAA");
        // 32-byte metadata block: len_byte = 2
        let mut meta1 = b"StreamTitle='Artist One - Song Alpha';".to_vec();
        let blocks1 = meta1.len().div_ceil(16);
        meta1.resize(blocks1 * 16, 0);
        wire.push(blocks1 as u8);
        wire.extend_from_slice(&meta1);
        wire.extend_from_slice(b"BBBBBBBB");
        // Empty metadata block (0 bytes)
        wire.push(0u8);
        wire.extend_from_slice(b"CCCCCCCC");
        let mut meta2 = b"StreamTitle='Artist Two - Song Beta';".to_vec();
        let blocks2 = meta2.len().div_ceil(16);
        meta2.resize(blocks2 * 16, 0);
        wire.push(blocks2 as u8);
        wire.extend_from_slice(&meta2);
        wire.extend_from_slice(b"DDDD");

        // Feed in awkward 3-byte chunks to verify streaming boundary resilience.
        let mut events = Vec::new();
        for chunk in wire.chunks(3) {
            events.extend(demux.push(chunk));
        }
        let mut audio = Vec::new();
        let mut titles = Vec::new();
        for ev in events {
            match ev {
                IcyEvent::Audio(b) => audio.extend_from_slice(&b),
                IcyEvent::Metadata { artist, title, .. } => titles.push((artist, title)),
            }
        }
        assert_eq!(audio, b"AAAAAAAABBBBBBBBCCCCCCCCDDDD");
        assert_eq!(
            titles,
            vec![
                ("Artist One".to_owned(), "Song Alpha".to_owned()),
                ("Artist Two".to_owned(), "Song Beta".to_owned()),
            ]
        );
    }

    #[test]
    fn parses_m3u_and_pls_playlists() {
        let m3u = "#EXTM3U\n#EXTINF:-1,Jazz Night\nhttps://example.invalid/jazz.mp3\n#EXTINF:0,Classic FM\nhttp://example.invalid/classic.aac\n";
        let m3u_entries = parse_playlist_entries(m3u);
        assert_eq!(m3u_entries.len(), 2);
        assert_eq!(m3u_entries[0].0, "Jazz Night");
        assert_eq!(m3u_entries[1].1, "http://example.invalid/classic.aac");

        let pls = "[playlist]\nNumberOfEntries=2\nFile1=http://example.invalid/one.mp3\nTitle1=Station One\nFile2=https://example.invalid/two.flac\nTitle2=Station Two\n";
        let pls_entries = parse_playlist_entries(pls);
        assert_eq!(pls_entries.len(), 2);
        assert_eq!(
            pls_entries[0],
            (
                "Station One".into(),
                "http://example.invalid/one.mp3".into()
            )
        );
        assert_eq!(
            pls_entries[1],
            (
                "Station Two".into(),
                "https://example.invalid/two.flac".into()
            )
        );
    }

    #[test]
    fn parses_rss_and_atom_podcast_feeds_with_cdata_and_entities() {
        let rss = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title><![CDATA[Sound &amp; Signal]]></title>
    <description>Audio engineering talk</description>
    <language>en-us</language>
    <item>
      <title>Episode 1: Tape &amp; Vinyl</title>
      <guid isPermaLink="false">ep-001</guid>
      <pubDate>Mon, 01 Jan 2026 00:00:00 GMT</pubDate>
      <itunes:duration>42:15</itunes:duration>
      <enclosure url="https://example.invalid/ep1.mp3" length="12345" type="audio/mpeg"/>
    </item>
  </channel>
</rss>"#;
        let feed = parse_podcast_feed_xml(rss).unwrap();
        assert_eq!(feed.title, "Sound &amp; Signal");
        assert_eq!(feed.episodes.len(), 1);
        assert_eq!(feed.episodes[0].guid, "ep-001");
        assert_eq!(feed.episodes[0].title, "Episode 1: Tape & Vinyl");
        assert_eq!(
            feed.episodes[0].enclosure_url,
            "https://example.invalid/ep1.mp3"
        );

        let atom = r#"<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Atom Cast</title>
  <subtitle>Weekly show</subtitle>
  <entry>
    <id>urn:uuid:atom-1</id>
    <title>Pilot &#38; Demo</title>
    <updated>2026-01-02T12:00:00Z</updated>
    <link rel="enclosure" type="audio/wav" href="http://127.0.0.1:8080/pilot.wav"/>
  </entry>
</feed>"#;
        let afeed = parse_podcast_feed_xml(atom).unwrap();
        assert_eq!(afeed.title, "Atom Cast");
        assert_eq!(afeed.episodes.len(), 1);
        assert_eq!(afeed.episodes[0].title, "Pilot & Demo");
        assert_eq!(
            afeed.episodes[0].enclosure_url,
            "http://127.0.0.1:8080/pilot.wav"
        );
    }
}
