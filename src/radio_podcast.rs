//! Internet radio (Icecast / SHOUTcast ICY) capture, searchable station
//! directory, multi-rule wishlist recording, timed recording scheduler, and
//! RSS 2.0 / Atom podcast subscription & automatic refresh in pure Rust.
//!
//! Zero external programs, zero hosted services, and zero `unsafe`: plain HTTP
//! runs over `std::net::TcpStream` and HTTPS runs over the workspace's OS
//! `disc_os_ffi::tls_http` transport. Transcoding and metadata tagging reuse
//! `crate::audio_track_splitter::{stream, tags}` and `crate::audio_codecs`.
//! Parallel multi-station capture is governed by R4 bounded multicore worker
//! pools and R16 Standard / Performance / YOLO aggregate memory budgets.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::audio_track_splitter::stream::{
    decode_input, detect_format, render_output, OutputFormat,
};
use crate::audio_track_splitter::tags::{prepend_id3v2, TrackTags};
use crate::memory_budget::{self, Ceiling, ResourceMode, UNBOUNDED_CEILING};

type R<T> = Result<T, String>;

pub const OPERATION: &str = "radio_podcast";

pub const ACTIONS: &[&str] = &[
    "capture_radio",
    "plan_add",
    "plan_list",
    "plan_remove",
    "plan_run",
    "wishlist_add",
    "wishlist_list",
    "wishlist_remove",
    "wishlist_run",
    "directory_search",
    "directory_add",
    "directory_import",
    "directory_genres",
    "scheduler_status",
    "scheduler_tick",
    "scheduler_run_loop",
    "podcast_subscribe",
    "podcast_unsubscribe",
    "podcast_list",
    "podcast_refresh",
    "podcast_episodes",
    "podcast_download",
    "status",
];

pub const OUTPUT_FORMAT_CHOICES: &[&str] = &[
    "source", "wav", "flac", "mp3", "mp2", "ogg", "opus", "m4a", "alac", "aiff",
];

pub const ALLOWED_FIELDS: &[&str] = &[
    "action",
    "url",
    "stations",
    "station_ids",
    "station_name",
    "output_dir",
    "output_format",
    "bitrate_kbps",
    "write_tags",
    "skip_duplicates",
    "artist_filter",
    "title_filter",
    "genre_filter",
    "artist_filters",
    "title_filters",
    "genre_filters",
    "max_tracks",
    "max_bytes",
    "max_duration_seconds",
    "max_stations",
    "timeout_ms",
    "plan_id",
    "wishlist_id",
    "name",
    "enabled",
    "cadence_seconds",
    "start_at_unix",
    "stop_at_unix",
    "now_unix",
    "run_for_seconds",
    "max_ticks",
    "poll_interval_ms",
    "query",
    "genre",
    "country",
    "language",
    "tags",
    "min_bitrate_kbps",
    "offset",
    "limit",
    "station_id",
    "import_source",
    "import_format",
    "feed_url",
    "subscription_id",
    "auto_refresh",
    "refresh_interval_seconds",
    "auto_download",
    "max_auto_episodes",
    "guid",
    "episode_index",
    "enclosure_url",
    "max_episodes",
    "sync_all",
    "overwrite",
    "catalog_path",
];

const DEFAULT_TIMEOUT_MS: u64 = 15_000;
const DEFAULT_MAX_BYTES: usize = 32 * 1024 * 1024;
const MAX_FEED_BYTES: usize = 16 * 1024 * 1024;
const MAX_DIRECTORY_IMPORT_BYTES: usize = 64 * 1024 * 1024;
const MAX_REDIRECTS: usize = 5;
const MAX_SIMULTANEOUS_STATIONS: usize = 100;
const STANDARD_DEFAULT_AGGREGATE_CAP: u64 = 256 * 1024 * 1024;
const PERFORMANCE_DEFAULT_AGGREGATE_CAP: u64 = 1024 * 1024 * 1024;
const SCHEDULER_LEASE_SECONDS: u64 = 300;
const USER_AGENT_NAME: &str = "DiscLibrary";

pub fn validate_fields(fields: &Map<String, Value>) -> R<()> {
    for key in fields.keys() {
        if !ALLOWED_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown radio_podcast field {key:?}"));
        }
    }
    if let Some(action) = fields.get("action") {
        let s = action
            .as_str()
            .ok_or_else(|| "Invalid action: expected string".to_string())?;
        if !ACTIONS.contains(&s) {
            return Err(format!(
                "Unknown radio_podcast action {s:?}; expected one of {}",
                ACTIONS.join(", ")
            ));
        }
    }
    if let Some(fmt) = fields.get("output_format") {
        let s = fmt
            .as_str()
            .ok_or_else(|| "Invalid output_format: expected string".to_string())?;
        if !OUTPUT_FORMAT_CHOICES.contains(&s.to_ascii_lowercase().as_str()) {
            return Err(format!(
                "Unsupported radio_podcast output_format {s:?}; supported: {}",
                OUTPUT_FORMAT_CHOICES.join(", ")
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Persistent Catalog State (Recording Plans + Podcast Subscriptions)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct DirectoryStation {
    pub id: String,
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub country: String,
    #[serde(default)]
    pub language: String,
    #[serde(default = "default_bitrate_kbps")]
    pub bitrate_kbps: u32,
    #[serde(default)]
    pub codec: String,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WishlistRule {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub artists: Vec<String>,
    #[serde(default)]
    pub titles: Vec<String>,
    #[serde(default)]
    pub genres: Vec<String>,
    #[serde(default)]
    pub stations: Vec<String>,
    pub output_dir: String,
    #[serde(default = "default_source_format")]
    pub output_format: String,
    #[serde(default = "default_bitrate_kbps")]
    pub bitrate_kbps: u32,
    #[serde(default = "default_max_tracks")]
    pub max_tracks: usize,
    #[serde(default = "default_max_duration_seconds")]
    pub max_duration_seconds: u64,
    #[serde(default = "default_max_stations")]
    pub max_stations: usize,
    #[serde(default = "default_true")]
    pub skip_duplicates: bool,
    #[serde(default = "default_true")]
    pub write_tags: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub tracks_matched: u64,
    #[serde(default)]
    pub last_run_unix: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecordingPlan {
    pub id: String,
    pub name: String,
    pub stations: Vec<String>,
    #[serde(default)]
    pub artist_filter: String,
    #[serde(default)]
    pub title_filter: String,
    #[serde(default)]
    pub genre_filter: String,
    #[serde(default)]
    pub artist_filters: Vec<String>,
    #[serde(default)]
    pub title_filters: Vec<String>,
    #[serde(default)]
    pub genre_filters: Vec<String>,
    pub output_dir: String,
    #[serde(default = "default_source_format")]
    pub output_format: String,
    #[serde(default = "default_bitrate_kbps")]
    pub bitrate_kbps: u32,
    #[serde(default = "default_max_tracks")]
    pub max_tracks: usize,
    #[serde(default = "default_max_duration_seconds")]
    pub max_duration_seconds: u64,
    #[serde(default)]
    pub max_bytes: usize,
    #[serde(default = "default_true")]
    pub skip_duplicates: bool,
    #[serde(default = "default_true")]
    pub write_tags: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub cadence_seconds: u64,
    #[serde(default)]
    pub start_at_unix: u64,
    #[serde(default)]
    pub stop_at_unix: u64,
    #[serde(default)]
    pub next_run_unix: u64,
    #[serde(default)]
    pub last_run_unix: u64,
    #[serde(default)]
    pub tracks_captured: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastEpisode {
    pub guid: String,
    pub title: String,
    #[serde(default)]
    pub pub_date: String,
    #[serde(default)]
    pub duration: String,
    pub enclosure_url: String,
    #[serde(default)]
    pub mime_type: String,
    #[serde(default)]
    pub length_bytes: u64,
    #[serde(default)]
    pub description: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PodcastSubscription {
    pub id: String,
    pub feed_url: String,
    pub title: String,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub output_dir: String,
    #[serde(default)]
    pub episodes: Vec<PodcastEpisode>,
    #[serde(default)]
    pub downloaded_guids: BTreeSet<String>,
    #[serde(default = "default_true")]
    pub auto_refresh: bool,
    #[serde(default = "default_refresh_interval_seconds")]
    pub refresh_interval_seconds: u64,
    #[serde(default)]
    pub auto_download: bool,
    #[serde(default = "default_max_auto_episodes")]
    pub max_auto_episodes: usize,
    #[serde(default)]
    pub next_refresh_unix: u64,
    #[serde(default)]
    pub last_refreshed_unix: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RadioPodcastCatalog {
    #[serde(default)]
    pub plans: Vec<RecordingPlan>,
    #[serde(default)]
    pub wishlists: Vec<WishlistRule>,
    #[serde(default)]
    pub directory_stations: Vec<DirectoryStation>,
    #[serde(default)]
    pub subscriptions: Vec<PodcastSubscription>,
    #[serde(default)]
    pub captured_track_keys: BTreeSet<String>,
    #[serde(default)]
    pub total_radio_tracks: u64,
    #[serde(default)]
    pub total_podcast_downloads: u64,
    #[serde(default)]
    pub scheduler_lock_until_unix: u64,
    #[serde(default)]
    pub scheduler_last_tick_unix: u64,
    #[serde(default)]
    pub scheduler_ticks_completed: u64,
}

fn default_source_format() -> String {
    "source".to_owned()
}
fn default_bitrate_kbps() -> u32 {
    192
}
fn default_max_tracks() -> usize {
    10
}
fn default_max_duration_seconds() -> u64 {
    60
}
fn default_max_stations() -> usize {
    16
}
fn default_refresh_interval_seconds() -> u64 {
    3600
}
fn default_max_auto_episodes() -> usize {
    3
}
fn default_true() -> bool {
    true
}

/// Curated self-contained station directory covering major genres and formats.
/// Users can extend it to 100,000+ entries via `directory_add` and `directory_import`
/// (JSON, M3U/M3U8, PLS, OPML) without any hosted service requirement.
pub fn builtin_station_directory() -> Vec<DirectoryStation> {
    let entries: &[(&str, &str, &str, &str, &str, &str, u32, &str, &[&str])] = &[
        ("dir-soma-groove", "Groove Salad", "https://ice1.somafm.com/groovesalad-128-mp3", "Ambient", "US", "en", 128, "mp3", &["chill", "downtempo", "ambient"]),
        ("dir-soma-drone", "Drone Zone", "https://ice1.somafm.com/dronezone-128-mp3", "Ambient", "US", "en", 128, "mp3", &["atmospheric", "space", "ambient"]),
        ("dir-soma-defcon", "DEF CON Radio", "https://ice1.somafm.com/defcon-128-mp3", "Electronic", "US", "en", 128, "mp3", &["electronic", "techno", "synth"]),
        ("dir-soma-indie", "Indie Pop Rocks!", "https://ice1.somafm.com/indiepop-128-mp3", "Indie", "US", "en", 128, "mp3", &["indie", "rock", "alternative"]),
        ("dir-soma-lush", "Lush", "https://ice1.somafm.com/lush-128-mp3", "Electronic", "US", "en", 128, "mp3", &["vocals", "electronica", "mellow"]),
        ("dir-soma-secret", "Secret Agent", "https://ice1.somafm.com/secretagent-128-mp3", "Jazz", "US", "en", 128, "mp3", &["lounge", "downtempo", "cinematic"]),
        ("dir-soma-folk", "Folk Forward", "https://ice1.somafm.com/folkfwd-128-mp3", "Folk", "US", "en", 128, "mp3", &["folk", "acoustic", "indie"]),
        ("dir-soma-metal", "Metal Detector", "https://ice1.somafm.com/metal-128-mp3", "Metal", "US", "en", 128, "mp3", &["metal", "heavy", "rock"]),
        ("dir-soma-vapor", "Vaporwaves", "https://ice1.somafm.com/vaporwaves-128-mp3", "Synthwave", "US", "en", 128, "mp3", &["synthwave", "retro", "chill"]),
        ("dir-soma-boot", "Boot Liquor", "https://ice1.somafm.com/bootliquor-128-mp3", "Country", "US", "en", 128, "mp3", &["americana", "country", "roots"]),
        ("dir-rp-main", "Radio Paradise Main Mix", "https://stream.radioparadise.com/aac-320", "Rock", "US", "en", 320, "aac", &["eclectic", "rock", "world"]),
        ("dir-rp-mellow", "Radio Paradise Mellow Mix", "https://stream.radioparadise.com/mellow-320", "Acoustic", "US", "en", 320, "aac", &["mellow", "acoustic", "indie"]),
        ("dir-rp-rock", "Radio Paradise Rock Mix", "https://stream.radioparadise.com/rock-320", "Rock", "US", "en", 320, "aac", &["classic rock", "modern rock"]),
        ("dir-rp-global", "Radio Paradise Global Mix", "https://stream.radioparadise.com/global-320", "World", "US", "en", 320, "aac", &["world", "global", "roots"]),
        ("dir-kexp", "KEXP 90.3 FM Seattle", "https://kexp-mp3-128.streamguys1.com/kexp128.mp3", "Indie", "US", "en", 128, "mp3", &["public radio", "indie", "alternative"]),
        ("dir-wnyc", "WNYC 93.9 FM", "https://fm939.wnyc.org/wnycfm", "News", "US", "en", 128, "mp3", &["news", "talk", "public radio"]),
        ("dir-wqxr", "WQXR Classical", "https://stream.wqxr.org/wqxr", "Classical", "US", "en", 128, "mp3", &["classical", "orchestral", "chamber"]),
        ("dir-wcpe", "The Classical Station WCPE", "https://audio-mp3.ibiblio.org/wcpe.mp3", "Classical", "US", "en", 128, "mp3", &["classical", "symphony"]),
        ("dir-wbgo", "WBGO Jazz 88.3", "https://wbgo.streamguys1.com/wbgo128", "Jazz", "US", "en", 128, "mp3", &["jazz", "blues", "public radio"]),
        ("dir-kcrw", "KCRW Eclectic 24", "https://kcrw.streamguys1.com/kcrw_192k_mp3_e24", "Pop", "US", "en", 192, "mp3", &["eclectic", "pop", "electronic"]),
        ("dir-fip", "FIP Radio", "https://icecast.radiofrance.fr/fip-hifi.aac", "Jazz", "FR", "fr", 192, "aac", &["eclectic", "jazz", "world", "groove"]),
        ("dir-fip-rock", "FIP Rock", "https://icecast.radiofrance.fr/fiprock-hifi.aac", "Rock", "FR", "fr", 192, "aac", &["rock", "indie", "punk"]),
        ("dir-fip-electro", "FIP Electro", "https://icecast.radiofrance.fr/fipelectro-hifi.aac", "Electronic", "FR", "fr", 192, "aac", &["electronic", "house", "techno"]),
        ("dir-fip-hiphop", "FIP Hip-Hop", "https://icecast.radiofrance.fr/fiphiphop-hifi.aac", "Hip-Hop", "FR", "fr", 192, "aac", &["hip-hop", "rap", "beats"]),
        ("dir-swiss-jazz", "Radio Swiss Jazz", "https://stream.srg-ssr.ch/m/rsj/mp3_128", "Jazz", "CH", "en", 128, "mp3", &["jazz", "soul", "blues"]),
        ("dir-swiss-classic", "Radio Swiss Classic", "https://stream.srg-ssr.ch/m/rsc_de/mp3_128", "Classical", "CH", "de", 128, "mp3", &["classical", "opera", "piano"]),
        ("dir-swiss-pop", "Radio Swiss Pop", "https://stream.srg-ssr.ch/m/rsp/mp3_128", "Pop", "CH", "en", 128, "mp3", &["pop", "hits", "contemporary"]),
        ("dir-bbc-world", "World Service News Stream", "https://stream.live.vc.bbcmedia.co.uk/bbc_world_service", "News", "GB", "en", 96, "mp3", &["news", "world", "talk"]),
        ("dir-lofi-chill", "Nightride Synthwave", "https://stream.nightride.fm/nightride.m4a", "Synthwave", "US", "en", 192, "aac", &["synthwave", "lofi", "retrowave"]),
        ("dir-blues-roots", "WWOZ New Orleans 90.7", "https://wwoz-sc.streamguys1.com/wwoz-hi.mp3", "Blues", "US", "en", 128, "mp3", &["blues", "jazz", "funk", "roots"]),
        ("dir-soundtrack", "Cinemix Soundtracks", "https://kathy.torontocast.com:1825/stream", "Soundtrack", "CA", "en", 128, "mp3", &["soundtrack", "film", "orchestral"]),
        ("dir-talk-science", "Science & Tech Public Talk", "https://stream.live.vc.bbcmedia.co.uk/bbc_radio_fourfm", "Talk", "GB", "en", 128, "mp3", &["talk", "comedy", "documentary"]),
    ];
    entries
        .iter()
        .map(|&(id, name, url, genre, country, language, bitrate_kbps, codec, tags)| {
            DirectoryStation {
                id: id.to_owned(),
                name: name.to_owned(),
                url: url.to_owned(),
                genre: genre.to_owned(),
                country: country.to_owned(),
                language: language.to_owned(),
                bitrate_kbps,
                codec: codec.to_owned(),
                tags: tags.iter().map(|t| (*t).to_owned()).collect(),
            }
        })
        .collect()
}

fn combined_directory(catalog: &RadioPodcastCatalog) -> Vec<DirectoryStation> {
    let mut by_id: BTreeMap<String, DirectoryStation> = BTreeMap::new();
    for st in builtin_station_directory() {
        by_id.insert(st.id.clone(), st);
    }
    for st in &catalog.directory_stations {
        by_id.insert(st.id.clone(), st.clone());
    }
    by_id.into_values().collect()
}

/// Parse M3U/M3U8, PLS, OPML, or JSON station directory payloads into [`DirectoryStation`] entries.
pub fn parse_station_directory_import(raw: &str, format_hint: &str) -> R<Vec<DirectoryStation>> {
    let trimmed = raw.trim();
    let fmt = format_hint.trim().to_ascii_lowercase();
    if fmt == "json" || (fmt.is_empty() && (trimmed.starts_with('[') || trimmed.starts_with('{'))) {
        let val: Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("Invalid JSON station directory: {e}"))?;
        let arr = if let Some(a) = val.as_array() {
            a
        } else if let Some(a) = val.get("stations").and_then(Value::as_array) {
            a
        } else {
            return Err("JSON station directory must be an array or object with 'stations' array".into());
        };
        let mut out = Vec::with_capacity(arr.len());
        for (idx, item) in arr.iter().enumerate() {
            let Some(url) = item
                .get("url")
                .or_else(|| item.get("url_resolved"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            if parse_http_url(url).is_err() {
                continue;
            }
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Radio Station")
                .to_owned();
            let id = item
                .get("id")
                .or_else(|| item.get("stationuuid"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| slug_id("dir", &format!("{name}:{url}:{idx}")));
            let genre = item
                .get("genre")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let country = item
                .get("country")
                .or_else(|| item.get("countrycode"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let language = item
                .get("language")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let bitrate_kbps = item
                .get("bitrate_kbps")
                .or_else(|| item.get("bitrate"))
                .and_then(Value::as_u64)
                .unwrap_or(128) as u32;
            let codec = item
                .get("codec")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let tags: Vec<String> = if let Some(ta) = item.get("tags").and_then(Value::as_array) {
                ta.iter()
                    .filter_map(Value::as_str)
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect()
            } else if let Some(ts) = item.get("tags").and_then(Value::as_str) {
                ts.split(',')
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect()
            } else {
                Vec::new()
            };
            out.push(DirectoryStation {
                id,
                name,
                url: url.to_owned(),
                genre,
                country,
                language,
                bitrate_kbps,
                codec,
                tags,
            });
        }
        return Ok(out);
    }

    if fmt == "pls" || trimmed.to_ascii_lowercase().contains("[playlist]") {
        let mut urls: BTreeMap<usize, String> = BTreeMap::new();
        let mut titles: BTreeMap<usize, String> = BTreeMap::new();
        for line in trimmed.lines() {
            let line = line.trim();
            if let Some((k, v)) = line.split_once('=') {
                let kl = k.trim().to_ascii_lowercase();
                if let Some(num) = kl.strip_prefix("file").and_then(|n| n.parse::<usize>().ok()) {
                    urls.insert(num, v.trim().to_owned());
                } else if let Some(num) = kl.strip_prefix("title").and_then(|n| n.parse::<usize>().ok()) {
                    titles.insert(num, v.trim().to_owned());
                }
            }
        }
        let mut out = Vec::new();
        for (idx, url) in urls {
            if parse_http_url(&url).is_err() {
                continue;
            }
            let name = titles
                .get(&idx)
                .cloned()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Station {idx}"));
            out.push(DirectoryStation {
                id: slug_id("dir", &format!("{name}:{url}")),
                name,
                url,
                genre: String::new(),
                country: String::new(),
                language: String::new(),
                bitrate_kbps: 128,
                codec: String::new(),
                tags: Vec::new(),
            });
        }
        return Ok(out);
    }

    if fmt == "opml" || trimmed.contains("<opml") || trimmed.contains("<outline") {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while let Some(rel) = trimmed[pos..].find("<outline") {
            let start = pos + rel;
            let Some(gt) = trimmed[start..].find('>') else {
                break;
            };
            let tag = &trimmed[start..=start + gt];
            pos = start + gt + 1;
            let url = extract_xml_attr(tag, "url")
                .or_else(|| extract_xml_attr(tag, "xmlUrl"))
                .or_else(|| extract_xml_attr(tag, "htmlUrl"));
            let Some(url) = url.filter(|u| parse_http_url(u).is_ok()) else {
                continue;
            };
            let name = extract_xml_attr(tag, "text")
                .or_else(|| extract_xml_attr(tag, "title"))
                .unwrap_or_else(|| "Imported Station".to_owned());
            let genre = extract_xml_attr(tag, "genre")
                .or_else(|| extract_xml_attr(tag, "category"))
                .unwrap_or_default();
            out.push(DirectoryStation {
                id: slug_id("dir", &format!("{name}:{url}")),
                name,
                url,
                genre,
                country: String::new(),
                language: String::new(),
                bitrate_kbps: 128,
                codec: String::new(),
                tags: Vec::new(),
            });
        }
        return Ok(out);
    }

    // Default: M3U / M3U8 playlist (`#EXTINF:-1 group-title="Genre",Station Name` + URL line).
    let mut out = Vec::new();
    let mut pending_name = String::new();
    let mut pending_genre = String::new();
    for line in trimmed.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if l.starts_with("#EXTINF:") {
            if let Some(g) = extract_xml_attr(l, "group-title") {
                pending_genre = g;
            }
            if let Some((_, title)) = l.split_once(',') {
                pending_name = title.trim().to_owned();
            }
            continue;
        }
        if l.starts_with('#') {
            continue;
        }
        if parse_http_url(l).is_ok() {
            let name = if pending_name.is_empty() {
                parse_http_url(l).map(|u| u.host).unwrap_or_else(|_| "Radio Station".to_owned())
            } else {
                std::mem::take(&mut pending_name)
            };
            let genre = std::mem::take(&mut pending_genre);
            out.push(DirectoryStation {
                id: slug_id("dir", &format!("{name}:{l}")),
                name,
                url: l.to_owned(),
                genre,
                country: String::new(),
                language: String::new(),
                bitrate_kbps: 128,
                codec: String::new(),
                tags: Vec::new(),
            });
        }
    }
    Ok(out)
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn default_catalog_path() -> PathBuf {
    if let Some(dir) = std::env::var_os("DISC_LIBRARY_DATA").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir).join("radio_podcast_catalog.json");
    }
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".disc-library").join("radio_podcast_catalog.json")
}

fn resolve_catalog_path(input: &Value) -> PathBuf {
    input
        .get("catalog_path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(default_catalog_path)
}

fn load_catalog(path: &Path) -> R<RadioPodcastCatalog> {
    if !path.exists() {
        return Ok(RadioPodcastCatalog::default());
    }
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Cannot read radio/podcast catalog {}: {e}", path.display()))?;
    serde_json::from_str(&raw)
        .map_err(|e| format!("Corrupt radio/podcast catalog {}: {e}", path.display()))
}

fn save_catalog(path: &Path, catalog: &RadioPodcastCatalog) -> R<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create catalog directory {}: {e}", parent.display()))?;
    }
    let bytes = serde_json::to_vec_pretty(catalog)
        .map_err(|e| format!("Cannot serialize radio/podcast catalog: {e}"))?;
    write_atomic(path, &bytes)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> R<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create directory {}: {e}", parent.display()))?;
    }
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = path.with_extension(format!("tmp.{}.{stamp}", std::process::id()));
    {
        let mut f = fs::File::create(&tmp)
            .map_err(|e| format!("Cannot create {}: {e}", tmp.display()))?;
        f.write_all(bytes)
            .map_err(|e| format!("Cannot write {}: {e}", tmp.display()))?;
        let _ = f.sync_all();
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Cannot commit {}: {e}", path.display())
    })
}

pub fn sanitize_filename(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(120));
    for ch in raw.chars() {
        if ch.is_control() || matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
            out.push('_');
        } else {
            out.push(ch);
        }
        if out.len() >= 110 {
            break;
        }
    }
    let trimmed = out.trim().trim_matches('.');
    if trimmed.is_empty() {
        "untitled".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn slug_id(prefix: &str, seed: &str) -> String {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in seed.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{prefix}-{h:012x}")
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust HTTP / HTTPS Client + ICY Stream Transport
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    path: String,
}

fn parse_http_url(raw: &str) -> R<ParsedUrl> {
    let trimmed = raw.trim();
    let (https, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(format!("Unsupported URL scheme in {raw:?}; expected http:// or https://"));
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_owned()),
        None => (rest, "/".to_owned()),
    };
    if authority.is_empty() {
        return Err(format!("Missing host in URL {raw:?}"));
    }
    let default_port = if https { 443 } else { 80 };
    let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let end = after_bracket
            .find(']')
            .ok_or_else(|| format!("Invalid IPv6 host in URL {raw:?}"))?;
        let host = after_bracket[..end].to_owned();
        let tail = &after_bracket[end + 1..];
        let port = if let Some(p) = tail.strip_prefix(':') {
            p.parse::<u16>()
                .map_err(|_| format!("Invalid port {p:?} in URL {raw:?}"))?
        } else {
            default_port
        };
        (host, port)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        let port = p
            .parse::<u16>()
            .map_err(|_| format!("Invalid port {p:?} in URL {raw:?}"))?;
        (h.to_owned(), port)
    } else {
        (authority.to_owned(), default_port)
    };
    if host.is_empty() {
        return Err(format!("Empty host in URL {raw:?}"));
    }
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
    let host_part = if base.host.contains(':') {
        format!("[{}]:{}", base.host, base.port)
    } else {
        format!("{}:{}", base.host, base.port)
    };
    if loc.starts_with('/') {
        format!("{scheme}://{host_part}{loc}")
    } else {
        format!("{scheme}://{host_part}/{loc}")
    }
}

enum RawStream {
    Plain(TcpStream),
    Tls(disc_os_ffi::tls_http::TlsStream),
}

impl Read for RawStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for RawStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::Tls(s) => s.flush(),
        }
    }
}

struct OpenedHttpStream {
    status: u16,
    headers: BTreeMap<String, String>,
    stream: RawStream,
    buffered: Vec<u8>,
}

fn open_http_stream(
    url: &str,
    extra_headers: &[(&str, &str)],
    timeout: Duration,
) -> R<OpenedHttpStream> {
    let mut current = url.to_owned();
    for _ in 0..=MAX_REDIRECTS {
        let parsed = parse_http_url(&current)?;
        let mut stream = if parsed.https {
            RawStream::Tls(disc_os_ffi::tls_http::TlsStream::connect(
                &parsed.host,
                parsed.port,
                timeout,
                false,
            )?)
        } else {
            let addr = (parsed.host.as_str(), parsed.port)
                .to_socket_addrs()
                .map_err(|e| format!("Cannot resolve {}:{}: {e}", parsed.host, parsed.port))?
                .next()
                .ok_or_else(|| format!("No addresses for {}:{}", parsed.host, parsed.port))?;
            let tcp = TcpStream::connect_timeout(&addr, timeout)
                .map_err(|e| format!("Cannot connect to {addr}: {e}"))?;
            let _ = tcp.set_read_timeout(Some(timeout));
            let _ = tcp.set_write_timeout(Some(timeout));
            RawStream::Plain(tcp)
        };

        let host_hdr = if (parsed.https && parsed.port == 443) || (!parsed.https && parsed.port == 80) {
            parsed.host.clone()
        } else {
            format!("{}:{}", parsed.host, parsed.port)
        };
        let mut req = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: {}\r\nAccept: */*\r\nConnection: close\r\n",
            parsed.path, host_hdr, USER_AGENT_NAME
        );
        for (k, v) in extra_headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str("\r\n");
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("Cannot send request to {current}: {e}"))?;
        let _ = stream.flush();

        // Read response headers until `\r\n\r\n` or `\n\n`.
        let mut raw_hdr = Vec::with_capacity(2048);
        let mut chunk = [0u8; 1024];
        let split_pos;
        let sep_len;
        loop {
            if let Some(pos) = raw_hdr.windows(4).position(|w| w == b"\r\n\r\n") {
                split_pos = pos;
                sep_len = 4;
                break;
            }
            if let Some(pos) = raw_hdr.windows(2).position(|w| w == b"\n\n") {
                split_pos = pos;
                sep_len = 2;
                break;
            }
            if raw_hdr.len() > 65_536 {
                return Err(format!("Response headers from {current} exceeded 64 KiB"));
            }
            let n = stream
                .read(&mut chunk)
                .map_err(|e| format!("Cannot read response headers from {current}: {e}"))?;
            if n == 0 {
                return Err(format!("Connection closed before HTTP headers from {current}"));
            }
            raw_hdr.extend_from_slice(&chunk[..n]);
        }

        let header_text = String::from_utf8_lossy(&raw_hdr[..split_pos]).into_owned();
        let buffered = raw_hdr[split_pos + sep_len..].to_vec();
        let mut lines = header_text.lines();
        let status_line = lines.next().unwrap_or("");
        let status = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| format!("Invalid HTTP/ICY status line from {current}: {status_line:?}"))?;
        let mut headers = BTreeMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
            }
        }
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            if let Some(loc) = headers.get("location") {
                current = resolve_redirect(&parsed, loc);
                continue;
            }
        }
        if !(200..300).contains(&status) {
            return Err(format!("Server returned HTTP {status} for {current}"));
        }
        return Ok(OpenedHttpStream {
            status,
            headers,
            stream,
            buffered,
        });
    }
    Err(format!("Too many HTTP redirects fetching {url}"))
}

fn decode_chunked_body(raw: &[u8]) -> R<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_end) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = std::str::from_utf8(&raw[pos..pos + rel_end])
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(size_line, 16)
            .map_err(|_| format!("Invalid HTTP chunk size {size_line:?}"))?;
        pos += rel_end + 2;
        if chunk_len == 0 {
            break;
        }
        if pos + chunk_len > raw.len() {
            out.extend_from_slice(&raw[pos..]);
            break;
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len;
        if raw.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        }
    }
    Ok(out)
}

fn read_local_file_bounded(path: &Path, max_bytes: usize, label: &str) -> R<Vec<u8>> {
    let meta = fs::metadata(path).map_err(|e| format!("Cannot read {label}: {e}"))?;
    if meta.len() > max_bytes as u64 {
        return Err(format!(
            "Local resource {label} ({} bytes) exceeds {max_bytes} byte limit",
            meta.len()
        ));
    }
    let file = fs::File::open(path).map_err(|e| format!("Cannot open {label}: {e}"))?;
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(max_bytes));
    file.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| format!("Cannot read {label}: {e}"))?;
    if bytes.len() > max_bytes {
        return Err(format!("Local resource {label} exceeds {max_bytes} byte limit"));
    }
    Ok(bytes)
}

fn fetch_url_bytes(url: &str, timeout: Duration, max_bytes: usize) -> R<(Vec<u8>, BTreeMap<String, String>)> {
    if let Some(path_str) = url.strip_prefix("file://") {
        let bytes = read_local_file_bounded(Path::new(path_str), max_bytes, url)?;
        return Ok((bytes, BTreeMap::new()));
    }
    if !url.starts_with("http://") && !url.starts_with("https://") {
        let p = Path::new(url);
        if p.exists() {
            let bytes = read_local_file_bounded(p, max_bytes, &p.display().to_string())?;
            return Ok((bytes, BTreeMap::new()));
        }
        return Err(format!("Unsupported URL or missing local file: {url:?}"));
    }

    // Use WinHTTP / system TLS directly for standard HTTPS GET requests.
    if url.starts_with("https://") {
        let mut current = url.to_owned();
        for _ in 0..=MAX_REDIRECTS {
            let parsed = parse_http_url(&current)?;
            let reply = disc_os_ffi::tls_http::send(&disc_os_ffi::tls_http::Request {
                verb: "GET",
                host: &parsed.host,
                port: parsed.port,
                path: &parsed.path,
                headers: &[("User-Agent", USER_AGENT_NAME), ("Accept", "*/*")],
                body: &[],
                connect_timeout: timeout,
                timeout,
                max_reply: max_bytes,
            })?;
            let mut hdrs = BTreeMap::new();
            for (k, v) in reply.headers {
                hdrs.insert(k.to_ascii_lowercase(), v);
            }
            if matches!(reply.code, 301 | 302 | 303 | 307 | 308) {
                if let Some(loc) = hdrs.get("location") {
                    current = resolve_redirect(&parsed, loc);
                    continue;
                }
            }
            if !(200..300).contains(&reply.code) {
                return Err(format!("HTTPS server returned {} for {current}", reply.code));
            }
            return Ok((reply.body, hdrs));
        }
        return Err(format!("Too many redirects fetching {url}"));
    }

    let mut opened = open_http_stream(url, &[], timeout)?;
    let _ = opened.status;
    let mut raw = opened.buffered;
    let content_len = opened
        .headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok());
    let mut buf = [0u8; 8192];
    while raw.len() < max_bytes {
        if let Some(expected) = content_len {
            if raw.len() >= expected {
                raw.truncate(expected);
                break;
            }
        }
        match opened.stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                break;
            }
            Err(e) => return Err(format!("Error reading response body from {url}: {e}")),
        }
    }
    if raw.len() > max_bytes {
        raw.truncate(max_bytes);
    }
    let body = if opened
        .headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
    {
        decode_chunked_body(&raw)?
    } else {
        raw
    };
    Ok((body, opened.headers))
}

// ---------------------------------------------------------------------------
// ICY Stream Metadata De-interleaver & Track Splitting
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IcyMeta {
    pub stream_title: String,
    pub artist: String,
    pub title: String,
    pub stream_url: String,
}

/// Parse an ICY metadata block such as `StreamTitle='Artist - Song';StreamUrl='...';`.
pub fn parse_icy_metadata_block(block: &[u8]) -> IcyMeta {
    let text = String::from_utf8_lossy(block);
    let trimmed = text.trim_end_matches('\0');
    let extract = |key: &str| -> String {
        let needle = format!("{key}='");
        let Some(start) = trimmed.find(&needle) else {
            return String::new();
        };
        let rest = &trimmed[start + needle.len()..];
        let end = rest
            .find("';")
            .or_else(|| rest.rfind('\''))
            .unwrap_or(rest.len());
        rest[..end].trim().to_owned()
    };
    let stream_title = extract("StreamTitle");
    let stream_url = extract("StreamUrl");
    let (artist, title) = split_artist_title(&stream_title);
    IcyMeta {
        stream_title,
        artist,
        title,
        stream_url,
    }
}

pub fn split_artist_title(stream_title: &str) -> (String, String) {
    let s = stream_title.trim();
    if let Some((a, t)) = s.split_once(" - ") {
        (a.trim().to_owned(), t.trim().to_owned())
    } else if let Some((a, t)) = s.split_once(" – ") {
        (a.trim().to_owned(), t.trim().to_owned())
    } else {
        (String::new(), s.to_owned())
    }
}

fn mime_to_extension(content_type: &str, bytes: &[u8]) -> &'static str {
    let ct = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match ct.as_str() {
        "audio/mpeg" | "audio/mp3" => "mp3",
        "audio/aac" | "audio/aacp" => "aac",
        "audio/mp4" | "audio/x-m4a" => "m4a",
        "audio/ogg" | "application/ogg" => "ogg",
        "audio/flac" | "audio/x-flac" => "flac",
        "audio/wav" | "audio/x-wav" | "audio/wave" => "wav",
        "audio/opus" => "opus",
        _ => {
            if let Some(fmt) = detect_format(bytes) {
                match fmt.name() {
                    "wav" => "wav",
                    "flac" => "flac",
                    "mp3" => "mp3",
                    "mp2" => "mp2",
                    "ogg" => "ogg",
                    "opus" => "opus",
                    "m4a" | "alac" => "m4a",
                    "aiff" => "aiff",
                    _ => "mp3",
                }
            } else {
                "mp3"
            }
        }
    }
}

struct CapturedSegment {
    meta: IcyMeta,
    bytes: Vec<u8>,
}

struct BufferedReader {
    stream: RawStream,
    buf: Vec<u8>,
    pos: usize,
    total_read: usize,
}

impl BufferedReader {
    fn new(stream: RawStream, initial: Vec<u8>) -> Self {
        Self {
            stream,
            buf: initial,
            pos: 0,
            total_read: 0,
        }
    }

    fn read_exact_or_eof(&mut self, dst: &mut [u8], deadline: Instant) -> R<usize> {
        let mut filled = 0usize;
        while filled < dst.len() {
            if Instant::now() >= deadline {
                break;
            }
            if self.pos < self.buf.len() {
                let avail = (self.buf.len() - self.pos).min(dst.len() - filled);
                dst[filled..filled + avail].copy_from_slice(&self.buf[self.pos..self.pos + avail]);
                self.pos += avail;
                filled += avail;
                self.total_read += avail;
                continue;
            }
            let mut tmp = [0u8; 4096];
            match self.stream.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => {
                    self.buf.clear();
                    self.buf.extend_from_slice(&tmp[..n]);
                    self.pos = 0;
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    break;
                }
                Err(e) => return Err(format!("Radio stream read failed: {e}")),
            }
        }
        Ok(filled)
    }
}

#[derive(Clone, Debug)]
struct RadioCaptureRequest {
    url: String,
    station_name_override: String,
    output_dir: PathBuf,
    output_format: String,
    bitrate_kbps: u32,
    write_tags: bool,
    skip_duplicates: bool,
    artist_filters: Vec<String>,
    title_filters: Vec<String>,
    genre_filters: Vec<String>,
    max_tracks: usize,
    max_bytes: usize,
    max_duration_seconds: u64,
    timeout_ms: u64,
}

fn collect_filters(single: &str, multi: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let s = single.trim();
    if !s.is_empty() {
        out.push(s.to_owned());
    }
    for m in multi {
        let t = m.trim();
        if !t.is_empty() && !out.iter().any(|x| x.eq_ignore_ascii_case(t)) {
            out.push(t.to_owned());
        }
    }
    out
}

fn read_str_list(input: &Value, key: &str) -> Vec<String> {
    input
        .get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn matches_wishlist(
    station_genre: &str,
    meta: &IcyMeta,
    artist_filters: &[String],
    title_filters: &[String],
    genre_filters: &[String],
) -> bool {
    let matches_any = |hay: &str, needles: &[String]| -> bool {
        if needles.is_empty() {
            return true;
        }
        let hay_l = hay.to_ascii_lowercase();
        needles
            .iter()
            .any(|n| hay_l.contains(&n.to_ascii_lowercase()))
    };
    let artist_hay = if meta.artist.is_empty() {
        &meta.stream_title
    } else {
        &meta.artist
    };
    let title_hay = if meta.title.is_empty() {
        &meta.stream_title
    } else {
        &meta.title
    };
    matches_any(station_genre, genre_filters)
        && matches_any(artist_hay, artist_filters)
        && matches_any(title_hay, title_filters)
}

/// R4 bounded multicore + R16 Standard/Performance/YOLO aggregate budget for radio batches.
#[derive(Clone, Copy, Debug)]
struct RadioBatchBudget {
    mode: ResourceMode,
    workers: usize,
    per_station_max_bytes: usize,
    aggregate_budget_bytes: u64,
}

fn compute_radio_batch_budget(
    station_count: usize,
    requested_max_bytes: Option<usize>,
) -> R<RadioBatchBudget> {
    let policy = memory_budget::shared_policy();
    let cores = memory_budget::host_cpu_cores();
    let stations = station_count.max(1);
    if stations > MAX_SIMULTANEOUS_STATIONS && !policy.mode.is_yolo() {
        return Err(format!(
            "Radio capture batch of {stations} stations exceeds the {MAX_SIMULTANEOUS_STATIONS}-station ceiling in {} mode",
            policy.mode.label()
        ));
    }

    let aggregate_budget_bytes = match policy.mode {
        ResourceMode::Yolo => UNBOUNDED_CEILING,
        ResourceMode::Performance => match policy.ceiling {
            Ceiling::Bytes(b) => b,
            Ceiling::Uncapped => UNBOUNDED_CEILING,
            Ceiling::Auto => {
                let sys = policy.system_ceiling();
                if sys == UNBOUNDED_CEILING {
                    PERFORMANCE_DEFAULT_AGGREGATE_CAP
                } else {
                    (sys / 2).min(PERFORMANCE_DEFAULT_AGGREGATE_CAP)
                }
            }
        },
        ResourceMode::Standard => match policy.ceiling {
            Ceiling::Bytes(b) => b,
            Ceiling::Uncapped => STANDARD_DEFAULT_AGGREGATE_CAP,
            Ceiling::Auto => {
                let sys = policy.system_ceiling();
                if sys == UNBOUNDED_CEILING {
                    STANDARD_DEFAULT_AGGREGATE_CAP
                } else {
                    (sys / 4).min(STANDARD_DEFAULT_AGGREGATE_CAP)
                }
            }
        },
    };

    if aggregate_budget_bytes != UNBOUNDED_CEILING && aggregate_budget_bytes < 4096 {
        return Err(format!(
            "Active {} mode memory budget ceiling ({aggregate_budget_bytes} bytes) is too small for radio stream capture",
            policy.mode.label()
        ));
    }

    let per_station_max_bytes = match requested_max_bytes {
        Some(explicit) => {
            if aggregate_budget_bytes != UNBOUNDED_CEILING
                && (explicit as u64) > aggregate_budget_bytes
            {
                return Err(format!(
                    "Requested per-station max_bytes ({explicit}) exceeds active {} mode aggregate memory budget ceiling ({aggregate_budget_bytes} bytes)",
                    policy.mode.label()
                ));
            }
            explicit.max(1024)
        }
        None => {
            if aggregate_budget_bytes == UNBOUNDED_CEILING {
                DEFAULT_MAX_BYTES
            } else {
                (DEFAULT_MAX_BYTES as u64).min(aggregate_budget_bytes).max(1024) as usize
            }
        }
    };

    let mode_worker_cap = match policy.mode {
        ResourceMode::Yolo => MAX_SIMULTANEOUS_STATIONS,
        ResourceMode::Performance => cores.saturating_mul(2).clamp(4, 64),
        ResourceMode::Standard => cores.clamp(2, 16),
    };
    let mem_worker_cap = if aggregate_budget_bytes == UNBOUNDED_CEILING {
        mode_worker_cap
    } else {
        (aggregate_budget_bytes / (per_station_max_bytes.max(1) as u64)).max(1) as usize
    };
    let workers = stations.min(mode_worker_cap).min(mem_worker_cap).max(1);

    Ok(RadioBatchBudget {
        mode: policy.mode,
        workers,
        per_station_max_bytes,
        aggregate_budget_bytes,
    })
}

fn try_reserve_aggregate_bytes(
    used: &AtomicUsize,
    budget_bytes: u64,
    delta: usize,
) -> bool {
    if budget_bytes == UNBOUNDED_CEILING {
        used.fetch_add(delta, Ordering::Relaxed);
        return true;
    }
    let cap = usize::try_from(budget_bytes).unwrap_or(usize::MAX);
    loop {
        let cur = used.load(Ordering::Relaxed);
        let next = cur.saturating_add(delta);
        if next > cap {
            return false;
        }
        if used
            .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return true;
        }
    }
}

fn capture_single_station(
    req: &RadioCaptureRequest,
    known_keys: &Mutex<BTreeSet<String>>,
    aggregate_bytes_used: &AtomicUsize,
    aggregate_budget_bytes: u64,
) -> R<Value> {
    let timeout = Duration::from_millis(req.timeout_ms.clamp(500, 120_000));
    let opened = open_http_stream(&req.url, &[("Icy-MetaData", "1")], timeout)?;
    let station_name = if !req.station_name_override.trim().is_empty() {
        req.station_name_override.trim().to_owned()
    } else {
        opened
            .headers
            .get("icy-name")
            .cloned()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                parse_http_url(&req.url)
                    .map(|u| u.host)
                    .unwrap_or_else(|_| "Radio Station".to_owned())
            })
    };
    let station_genre = opened.headers.get("icy-genre").cloned().unwrap_or_default();
    let station_bitrate = opened
        .headers
        .get("icy-br")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    let metaint = opened
        .headers
        .get("icy-metaint")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let content_type = opened
        .headers
        .get("content-type")
        .cloned()
        .unwrap_or_else(|| "audio/mpeg".to_owned());

    let deadline = Instant::now() + Duration::from_secs(req.max_duration_seconds.max(1));
    let mut reader = BufferedReader::new(opened.stream, opened.buffered);
    let mut segments: Vec<CapturedSegment> = Vec::new();
    let mut current_meta = IcyMeta::default();
    let mut current_bytes: Vec<u8> = Vec::new();
    let mut total_audio_bytes = 0usize;

    if metaint > 0 {
        let mut audio_chunk = vec![0u8; metaint];
        while total_audio_bytes < req.max_bytes && Instant::now() < deadline {
            let n = reader.read_exact_or_eof(&mut audio_chunk, deadline)?;
            if n == 0 {
                break;
            }
            if !try_reserve_aggregate_bytes(aggregate_bytes_used, aggregate_budget_bytes, n) {
                break;
            }
            current_bytes.extend_from_slice(&audio_chunk[..n]);
            total_audio_bytes += n;
            if n < metaint {
                break;
            }
            let mut len_byte = [0u8; 1];
            if reader.read_exact_or_eof(&mut len_byte, deadline)? < 1 {
                break;
            }
            let meta_len = usize::from(len_byte[0]) * 16;
            if meta_len > 0 {
                let mut meta_buf = vec![0u8; meta_len];
                let got = reader.read_exact_or_eof(&mut meta_buf, deadline)?;
                let parsed = parse_icy_metadata_block(&meta_buf[..got]);
                if !parsed.stream_title.is_empty() && parsed.stream_title != current_meta.stream_title {
                    if !current_bytes.is_empty() && !current_meta.stream_title.is_empty() {
                        segments.push(CapturedSegment {
                            meta: current_meta.clone(),
                            bytes: std::mem::take(&mut current_bytes),
                        });
                        if segments.len() >= req.max_tracks {
                            break;
                        }
                    } else if !current_bytes.is_empty() && current_meta.stream_title.is_empty() {
                        // Initial pre-title bytes belong to the first announced track if short,
                        // or start cleanly with the first announced title.
                        current_meta = parsed;
                        continue;
                    }
                    current_meta = parsed;
                }
            }
        }
    } else {
        let mut chunk = [0u8; 8192];
        while total_audio_bytes < req.max_bytes && Instant::now() < deadline {
            let want = chunk.len().min(req.max_bytes - total_audio_bytes);
            let n = reader.read_exact_or_eof(&mut chunk[..want], deadline)?;
            if n == 0 {
                break;
            }
            if !try_reserve_aggregate_bytes(aggregate_bytes_used, aggregate_budget_bytes, n) {
                break;
            }
            current_bytes.extend_from_slice(&chunk[..n]);
            total_audio_bytes += n;
        }
    }

    if !current_bytes.is_empty() && segments.len() < req.max_tracks {
        if current_meta.stream_title.is_empty() {
            current_meta.stream_title = format!("{station_name} Capture");
            current_meta.title = current_meta.stream_title.clone();
        }
        segments.push(CapturedSegment {
            meta: current_meta,
            bytes: current_bytes,
        });
    }

    let station_dir = req.output_dir.join("Radio").join(sanitize_filename(&station_name));
    fs::create_dir_all(&station_dir)
        .map_err(|e| format!("Cannot create station output directory {}: {e}", station_dir.display()))?;

    let target_fmt = req.output_format.trim().to_ascii_lowercase();
    let mut written_tracks = Vec::new();
    let mut skipped_tracks = 0usize;

    for (idx, seg) in segments.into_iter().enumerate() {
        if !matches_wishlist(
            &station_genre,
            &seg.meta,
            &req.artist_filters,
            &req.title_filters,
            &req.genre_filters,
        ) {
            skipped_tracks += 1;
            continue;
        }
        let dedup_key = format!(
            "{}::{}",
            seg.meta.artist.to_ascii_lowercase(),
            seg.meta.title.to_ascii_lowercase()
        );
        if req.skip_duplicates && !seg.meta.title.is_empty() {
            let guard = known_keys
                .lock()
                .map_err(|_| "Shared captured-track keyset lock poisoned".to_string())?;
            if guard.contains(&dedup_key) {
                skipped_tracks += 1;
                continue;
            }
        }

        let tags = TrackTags {
            title: (!seg.meta.title.is_empty()).then(|| seg.meta.title.clone()),
            artist: (!seg.meta.artist.is_empty()).then(|| seg.meta.artist.clone()),
            album: Some(station_name.clone()),
            genre: (!station_genre.is_empty()).then(|| station_genre.clone()),
            track_number: Some((idx + 1).min(u16::MAX as usize) as u16),
            ..TrackTags::default()
        };

        let (ext, final_bytes) = if target_fmt == "source" || target_fmt.is_empty() {
            let ext = mime_to_extension(&content_type, &seg.bytes);
            let out_bytes = if req.write_tags && matches!(ext, "mp3" | "mp2" | "aac") && !tags.is_empty() {
                prepend_id3v2(seg.bytes, &tags)
            } else {
                seg.bytes
            };
            (ext.to_owned(), out_bytes)
        } else {
            let out_fmt = OutputFormat::from_option(&target_fmt)?;
            let in_fmt = detect_format(&seg.bytes)
                .ok_or_else(|| format!("Cannot detect radio stream codec for transcode to {target_fmt}"))?;
            let pcm = decode_input(in_fmt, &seg.bytes, Path::new("stream"))?;
            let empty_tags = TrackTags::default();
            let rendered = render_output(
                out_fmt,
                &pcm,
                if req.write_tags { &tags } else { &empty_tags },
                req.bitrate_kbps,
            )?;
            (out_fmt.extension().to_owned(), rendered)
        };

        let label = if seg.meta.artist.is_empty() {
            seg.meta.title.clone()
        } else {
            format!("{} - {}", seg.meta.artist, seg.meta.title)
        };
        let filename = format!("{:02} - {}.{}", idx + 1, sanitize_filename(&label), ext);
        let out_path = station_dir.join(filename);
        write_atomic(&out_path, &final_bytes)?;
        if !seg.meta.title.is_empty() {
            if let Ok(mut guard) = known_keys.lock() {
                guard.insert(dedup_key);
            }
        }
        written_tracks.push(json!({
            "path": out_path,
            "artist": seg.meta.artist,
            "title": seg.meta.title,
            "stream_title": seg.meta.stream_title,
            "bytes": final_bytes.len(),
            "format": ext,
        }));
    }

    Ok(json!({
        "url": req.url,
        "station": station_name,
        "genre": station_genre,
        "bitrate_kbps": station_bitrate,
        "icy_metaint": metaint,
        "content_type": content_type,
        "bytes_received": total_audio_bytes,
        "tracks_written": written_tracks.len(),
        "tracks_skipped": skipped_tracks,
        "tracks": written_tracks,
    }))
}

/// Bounded R4 multicore worker-pool executor for multi-station radio capture.
/// Spawns at most `budget.workers` OS threads regardless of how many stations
/// are queued, shares one deduplication keyset with zero per-worker cloning,
/// enforces `budget.aggregate_budget_bytes`, and assembles results deterministically.
struct StationBatchReport {
    budget: RadioBatchBudget,
    succeeded: Vec<Value>,
    failed: Vec<Value>,
    total_written: u64,
    aggregate_bytes_received: usize,
}

fn execute_station_batch(
    requests: &[RadioCaptureRequest],
    known_keys: &Mutex<BTreeSet<String>>,
    requested_max_bytes: Option<usize>,
) -> R<StationBatchReport> {
    if requests.is_empty() {
        return Err("No stations supplied for radio batch capture".into());
    }
    let budget = compute_radio_batch_budget(requests.len(), requested_max_bytes)?;
    let aggregate_bytes_used = AtomicUsize::new(0);
    let next_idx = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<R<Value>>>> = (0..requests.len())
        .map(|_| Mutex::new(None))
        .collect();

    std::thread::scope(|scope| {
        for _ in 0..budget.workers {
            let next_ref = &next_idx;
            let results_ref = &results;
            let used_ref = &aggregate_bytes_used;
            scope.spawn(move || {
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= requests.len() {
                        break;
                    }
                    let mut req = requests[idx].clone();
                    req.max_bytes = req.max_bytes.min(budget.per_station_max_bytes);
                    let res = capture_single_station(
                        &req,
                        known_keys,
                        used_ref,
                        budget.aggregate_budget_bytes,
                    );
                    if let Ok(mut slot) = results_ref[idx].lock() {
                        *slot = Some(res);
                    }
                }
            });
        }
    });

    let mut succeeded = Vec::new();
    let mut failed = Vec::new();
    let mut total_written = 0u64;
    for (req, slot) in requests.iter().zip(results) {
        let res = slot
            .into_inner()
            .ok()
            .flatten()
            .unwrap_or_else(|| Err("Radio capture worker did not return a result".into()));
        match res {
            Ok(report) => {
                total_written += report["tracks_written"].as_u64().unwrap_or(0);
                succeeded.push(report);
            }
            Err(err) => failed.push(json!({"url": req.url, "error": err})),
        }
    }
    Ok(StationBatchReport {
        budget,
        succeeded,
        failed,
        total_written,
        aggregate_bytes_received: aggregate_bytes_used.load(Ordering::Relaxed),
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust RSS 2.0 / Atom Podcast Feed Parser
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ParsedFeed {
    pub title: String,
    pub author: String,
    pub description: String,
    pub episodes: Vec<PodcastEpisode>,
}

fn decode_xml_entities(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp + 1..];
        if let Some(semi) = rest.find(';') {
            let entity = &rest[..semi];
            match entity {
                "amp" => out.push('&'),
                "lt" => out.push('<'),
                "gt" => out.push('>'),
                "quot" => out.push('"'),
                "apos" => out.push('\''),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    if let Ok(cp) = u32::from_str_radix(&entity[2..], 16) {
                        if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                    }
                }
                _ if entity.starts_with('#') => {
                    if let Ok(cp) = entity[1..].parse::<u32>() {
                        if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                    }
                }
                _ => {
                    out.push('&');
                    out.push_str(entity);
                    out.push(';');
                }
            }
            rest = &rest[semi + 1..];
        } else {
            out.push('&');
            break;
        }
    }
    out.push_str(rest);
    out
}

fn strip_cdata(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed
        .strip_prefix("<![CDATA[")
        .and_then(|s| s.strip_suffix("]]>"))
    {
        return inner.trim().to_owned();
    }
    decode_xml_entities(trimmed)
}

fn extract_tag_blocks<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let mut blocks = Vec::new();
    let open_prefix = format!("<{tag}");
    let close_tag = format!("</{tag}>");
    let mut pos = 0usize;
    while let Some(rel) = xml[pos..].find(&open_prefix) {
        let start = pos + rel;
        let after_name = start + open_prefix.len();
        let next_ch = xml[after_name..].chars().next();
        if !matches!(next_ch, Some('>' | ' ' | '\t' | '\r' | '\n' | '/')) {
            pos = after_name;
            continue;
        }
        let Some(gt_rel) = xml[after_name..].find('>') else {
            break;
        };
        let gt = after_name + gt_rel;
        if xml.as_bytes().get(gt.saturating_sub(1)) == Some(&b'/') {
            pos = gt + 1;
            continue;
        }
        let body_start = gt + 1;
        let Some(end_rel) = xml[body_start..].find(&close_tag) else {
            break;
        };
        blocks.push(&xml[body_start..body_start + end_rel]);
        pos = body_start + end_rel + close_tag.len();
    }
    blocks
}

fn first_tag_text(xml: &str, tags: &[&str]) -> String {
    for tag in tags {
        if let Some(body) = extract_tag_blocks(xml, tag).into_iter().next() {
            let text = strip_cdata(body);
            if !text.is_empty() {
                return text;
            }
        }
    }
    String::new()
}

fn extract_xml_attr(tag_str: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let pat = format!("{attr}={quote}");
        if let Some(idx) = tag_str.find(&pat) {
            let rest = &tag_str[idx + pat.len()..];
            if let Some(end) = rest.find(quote) {
                return Some(decode_xml_entities(&rest[..end]));
            }
        }
    }
    None
}

fn find_enclosure(item_xml: &str) -> Option<(String, String, u64)> {
    // RSS 2.0 `<enclosure url="..." type="..." length="..." />`
    let mut pos = 0usize;
    while let Some(rel) = item_xml[pos..].find("<enclosure") {
        let start = pos + rel;
        if let Some(gt) = item_xml[start..].find('>') {
            let tag = &item_xml[start..=start + gt];
            if let Some(url) = extract_xml_attr(tag, "url") {
                let mime = extract_xml_attr(tag, "type").unwrap_or_default();
                let len = extract_xml_attr(tag, "length")
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                return Some((url, mime, len));
            }
            pos = start + gt + 1;
        } else {
            break;
        }
    }
    // Atom `<link rel="enclosure" href="..." type="..." length="..." />`
    pos = 0;
    while let Some(rel) = item_xml[pos..].find("<link") {
        let start = pos + rel;
        if let Some(gt) = item_xml[start..].find('>') {
            let tag = &item_xml[start..=start + gt];
            if extract_xml_attr(tag, "rel").as_deref() == Some("enclosure") {
                if let Some(url) = extract_xml_attr(tag, "href") {
                    let mime = extract_xml_attr(tag, "type").unwrap_or_default();
                    let len = extract_xml_attr(tag, "length")
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(0);
                    return Some((url, mime, len));
                }
            }
            pos = start + gt + 1;
        } else {
            break;
        }
    }
    None
}

/// Parse an RSS 2.0 or Atom XML podcast feed into show metadata and episodes.
pub fn parse_podcast_feed(xml: &str) -> R<ParsedFeed> {
    let is_rss = xml.contains("<channel") || xml.contains("<rss");
    let is_atom = xml.contains("<feed");
    if !is_rss && !is_atom {
        return Err("Document is neither an RSS 2.0 nor an Atom podcast feed".into());
    }

    let (header_scope, item_blocks) = if is_rss {
        let channel = extract_tag_blocks(xml, "channel")
            .into_iter()
            .next()
            .unwrap_or(xml);
        let head = channel
            .find("<item")
            .map(|i| &channel[..i])
            .unwrap_or(channel);
        (head, extract_tag_blocks(channel, "item"))
    } else {
        let feed = extract_tag_blocks(xml, "feed")
            .into_iter()
            .next()
            .unwrap_or(xml);
        let head = feed.find("<entry").map(|i| &feed[..i]).unwrap_or(feed);
        (head, extract_tag_blocks(feed, "entry"))
    };

    let title = first_tag_text(header_scope, &["title"]);
    let author = first_tag_text(header_scope, &["itunes:author", "author", "name"]);
    let description = first_tag_text(header_scope, &["description", "subtitle", "summary"]);
    let mut episodes = Vec::new();
    for (idx, block) in item_blocks.into_iter().enumerate() {
        let Some((enclosure_url, mime_type, length_bytes)) = find_enclosure(block) else {
            continue;
        };
        let ep_title = first_tag_text(block, &["title"]);
        let guid = {
            let g = first_tag_text(block, &["guid", "id"]);
            if g.is_empty() {
                enclosure_url.clone()
            } else {
                g
            }
        };
        let pub_date = first_tag_text(block, &["pubDate", "published", "updated"]);
        let duration = first_tag_text(block, &["itunes:duration", "duration"]);
        let desc = first_tag_text(block, &["description", "summary"]);
        episodes.push(PodcastEpisode {
            guid,
            title: if ep_title.is_empty() {
                format!("Episode {}", idx + 1)
            } else {
                ep_title
            },
            pub_date,
            duration,
            enclosure_url,
            mime_type,
            length_bytes,
            description: desc,
        });
    }

    if title.is_empty() && episodes.is_empty() {
        return Err("Podcast feed contains no show title or playable episodes".into());
    }
    Ok(ParsedFeed {
        title: if title.is_empty() {
            "Untitled Podcast".to_owned()
        } else {
            title
        },
        author,
        description,
        episodes,
    })
}

fn extension_from_url_or_mime(url: &str, mime: &str, bytes: &[u8]) -> &'static str {
    let clean_path = url.split('?').next().unwrap_or(url);
    if let Some(ext) = Path::new(clean_path).extension().and_then(|e| e.to_str()) {
        match ext.to_ascii_lowercase().as_str() {
            "mp3" => return "mp3",
            "m4a" | "mp4" => return "m4a",
            "ogg" | "oga" => return "ogg",
            "opus" => return "opus",
            "flac" => return "flac",
            "wav" => return "wav",
            "aac" => return "aac",
            "aiff" | "aif" => return "aiff",
            _ => {}
        }
    }
    mime_to_extension(mime, bytes)
}

// ---------------------------------------------------------------------------
// Operation Entrypoint
// ---------------------------------------------------------------------------

pub fn operation(input: &Value) -> R<Value> {
    let map = input
        .as_object()
        .ok_or_else(|| "radio_podcast input must be a JSON object".to_string())?;
    validate_fields(map)?;

    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");
    let catalog_path = resolve_catalog_path(input);
    let timeout_ms = input
        .get("timeout_ms")
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_TIMEOUT_MS);
    let timeout = Duration::from_millis(timeout_ms.clamp(500, 120_000));

    match action {
        "status" => {
            let catalog = load_catalog(&catalog_path)?;
            let policy = memory_budget::shared_policy();
            let builtin_count = builtin_station_directory().len();
            Ok(json!({
                "operation": OPERATION,
                "action": "status",
                "catalog_path": catalog_path,
                "plans_count": catalog.plans.len(),
                "wishlists_count": catalog.wishlists.len(),
                "directory_builtin_count": builtin_count,
                "directory_custom_count": catalog.directory_stations.len(),
                "subscriptions_count": catalog.subscriptions.len(),
                "total_radio_tracks": catalog.total_radio_tracks,
                "total_podcast_downloads": catalog.total_podcast_downloads,
                "scheduler_last_tick_unix": catalog.scheduler_last_tick_unix,
                "scheduler_ticks_completed": catalog.scheduler_ticks_completed,
                "resource_mode": policy.mode.key(),
                "max_simultaneous_stations": MAX_SIMULTANEOUS_STATIONS,
                "actions": ACTIONS,
                "output_formats": OUTPUT_FORMAT_CHOICES,
            }))
        }
        "directory_search" => {
            let catalog = load_catalog(&catalog_path)?;
            let query = input
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let genre = input
                .get("genre")
                .or_else(|| input.get("genre_filter"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let country = input
                .get("country")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let language = input
                .get("language")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let min_bitrate = input
                .get("min_bitrate_kbps")
                .and_then(Value::as_u64)
                .unwrap_or(0) as u32;
            let offset = input.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize;
            let limit = input
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(50)
                .clamp(1, 500) as usize;

            let all = combined_directory(&catalog);
            let builtin_count = builtin_station_directory().len();
            let matched: Vec<DirectoryStation> = all
                .into_iter()
                .filter(|st| {
                    if !genre.is_empty()
                        && !st.genre.to_ascii_lowercase().contains(&genre)
                        && !st.tags.iter().any(|t| t.to_ascii_lowercase().contains(&genre))
                    {
                        return false;
                    }
                    if !country.is_empty() && !st.country.to_ascii_lowercase().contains(&country) {
                        return false;
                    }
                    if !language.is_empty() && !st.language.to_ascii_lowercase().contains(&language) {
                        return false;
                    }
                    if st.bitrate_kbps < min_bitrate {
                        return false;
                    }
                    if !query.is_empty() {
                        let hit = st.name.to_ascii_lowercase().contains(&query)
                            || st.genre.to_ascii_lowercase().contains(&query)
                            || st.id.to_ascii_lowercase().contains(&query)
                            || st.tags.iter().any(|t| t.to_ascii_lowercase().contains(&query));
                        if !hit {
                            return false;
                        }
                    }
                    true
                })
                .collect();
            let total_matches = matched.len();
            let page: Vec<DirectoryStation> = matched.into_iter().skip(offset).take(limit).collect();
            Ok(json!({
                "operation": OPERATION,
                "action": "directory_search",
                "total_matches": total_matches,
                "returned": page.len(),
                "offset": offset,
                "limit": limit,
                "builtin_count": builtin_count,
                "custom_count": catalog.directory_stations.len(),
                "stations": page,
            }))
        }
        "directory_genres" => {
            let catalog = load_catalog(&catalog_path)?;
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            for st in combined_directory(&catalog) {
                let g = if st.genre.trim().is_empty() {
                    "Uncategorized".to_owned()
                } else {
                    st.genre
                };
                *counts.entry(g).or_insert(0) += 1;
            }
            let genres: Vec<Value> = counts
                .into_iter()
                .map(|(genre, count)| json!({"genre": genre, "count": count}))
                .collect();
            Ok(json!({
                "operation": OPERATION,
                "action": "directory_genres",
                "genre_count": genres.len(),
                "genres": genres,
            }))
        }
        "directory_add" => {
            let name = input
                .get("name")
                .or_else(|| input.get("station_name"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing name for directory_add")?;
            let url = input
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing url for directory_add")?;
            let _ = parse_http_url(url)?;
            let id = input
                .get("station_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| slug_id("dir", &format!("{name}:{url}")));
            let st = DirectoryStation {
                id: id.clone(),
                name: name.to_owned(),
                url: url.to_owned(),
                genre: input.get("genre").and_then(Value::as_str).unwrap_or("").trim().to_owned(),
                country: input.get("country").and_then(Value::as_str).unwrap_or("").trim().to_owned(),
                language: input.get("language").and_then(Value::as_str).unwrap_or("").trim().to_owned(),
                bitrate_kbps: input.get("bitrate_kbps").and_then(Value::as_u64).unwrap_or(128) as u32,
                codec: input.get("output_format").and_then(Value::as_str).unwrap_or("").trim().to_owned(),
                tags: read_str_list(input, "tags"),
            };
            let mut catalog = load_catalog(&catalog_path)?;
            catalog.directory_stations.retain(|s| s.id != id);
            catalog.directory_stations.push(st.clone());
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "directory_add",
                "station": st,
                "custom_count": catalog.directory_stations.len(),
            }))
        }
        "directory_import" => {
            let source = input
                .get("import_source")
                .or_else(|| input.get("url"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing import_source (file path or URL) for directory_import")?;
            let format_hint = input
                .get("import_format")
                .and_then(Value::as_str)
                .unwrap_or("");
            let max_bytes = input
                .get("max_bytes")
                .and_then(Value::as_u64)
                .map(|v| (v as usize).min(MAX_DIRECTORY_IMPORT_BYTES))
                .unwrap_or(MAX_DIRECTORY_IMPORT_BYTES);
            let (raw_bytes, _) = fetch_url_bytes(source, timeout, max_bytes)?;
            let parsed = parse_station_directory_import(&String::from_utf8_lossy(&raw_bytes), format_hint)?;
            if parsed.is_empty() {
                return Err(format!("No valid radio stations found in {source:?}"));
            }
            let mut catalog = load_catalog(&catalog_path)?;
            let mut by_id: BTreeMap<String, DirectoryStation> = catalog
                .directory_stations
                .drain(..)
                .map(|s| (s.id.clone(), s))
                .collect();
            let imported_count = parsed.len();
            for st in parsed {
                by_id.insert(st.id.clone(), st);
            }
            catalog.directory_stations = by_id.into_values().collect();
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "directory_import",
                "imported_count": imported_count,
                "custom_count": catalog.directory_stations.len(),
            }))
        }
        "capture_radio" => {
            let url = input
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing url for capture_radio")?;
            let output_dir = input
                .get("output_dir")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .ok_or("Missing output_dir for capture_radio")?;
            let explicit_max_bytes = input.get("max_bytes").and_then(Value::as_u64).map(|v| v as usize);
            let budget = compute_radio_batch_budget(1, explicit_max_bytes)?;
            let req = RadioCaptureRequest {
                url: url.to_owned(),
                station_name_override: input
                    .get("station_name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                output_dir,
                output_format: input
                    .get("output_format")
                    .and_then(Value::as_str)
                    .unwrap_or("source")
                    .to_owned(),
                bitrate_kbps: input
                    .get("bitrate_kbps")
                    .and_then(Value::as_u64)
                    .unwrap_or(192) as u32,
                write_tags: input.get("write_tags").and_then(Value::as_bool).unwrap_or(true),
                skip_duplicates: input
                    .get("skip_duplicates")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                artist_filters: collect_filters(
                    input.get("artist_filter").and_then(Value::as_str).unwrap_or(""),
                    &read_str_list(input, "artist_filters"),
                ),
                title_filters: collect_filters(
                    input.get("title_filter").and_then(Value::as_str).unwrap_or(""),
                    &read_str_list(input, "title_filters"),
                ),
                genre_filters: collect_filters(
                    input.get("genre_filter").and_then(Value::as_str).unwrap_or(""),
                    &read_str_list(input, "genre_filters"),
                ),
                max_tracks: input
                    .get("max_tracks")
                    .and_then(Value::as_u64)
                    .unwrap_or(10)
                    .max(1) as usize,
                max_bytes: budget.per_station_max_bytes,
                max_duration_seconds: input
                    .get("max_duration_seconds")
                    .and_then(Value::as_u64)
                    .unwrap_or(30)
                    .max(1),
                timeout_ms,
            };
            let mut catalog = load_catalog(&catalog_path)?;
            let shared_keys = Mutex::new(std::mem::take(&mut catalog.captured_track_keys));
            let agg_used = AtomicUsize::new(0);
            let report = capture_single_station(
                &req,
                &shared_keys,
                &agg_used,
                budget.aggregate_budget_bytes,
            )?;
            let written = report["tracks_written"].as_u64().unwrap_or(0);
            catalog.captured_track_keys = shared_keys.into_inner().unwrap_or_default();
            catalog.total_radio_tracks = catalog.total_radio_tracks.saturating_add(written);
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "capture_radio",
                "resource_mode": budget.mode.key(),
                "result": report,
            }))
        }
        "plan_add" => {
            let name = input
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing name for plan_add")?;
            let output_dir = input
                .get("output_dir")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing output_dir for plan_add")?;
            let mut catalog = load_catalog(&catalog_path)?;
            let dir = combined_directory(&catalog);
            let mut stations: Vec<String> = Vec::new();
            if let Some(arr) = input.get("stations").and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        if let Some(found) = dir.iter().find(|d| d.id == s) {
                            if !stations.iter().any(|x| x == &found.url) {
                                stations.push(found.url.clone());
                            }
                        } else if !stations.iter().any(|x| x == s) {
                            stations.push(s.to_owned());
                        }
                    }
                }
            }
            for sid in read_str_list(input, "station_ids") {
                let found = dir
                    .iter()
                    .find(|d| d.id == sid)
                    .ok_or_else(|| format!("Directory station_id {sid:?} not found"))?;
                if !stations.iter().any(|x| x == &found.url) {
                    stations.push(found.url.clone());
                }
            }
            if let Some(u) = input.get("url").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
                if !stations.iter().any(|s| s == u) {
                    stations.push(u.to_owned());
                }
            }
            let artist_filter = input.get("artist_filter").and_then(Value::as_str).unwrap_or("").to_owned();
            let title_filter = input.get("title_filter").and_then(Value::as_str).unwrap_or("").to_owned();
            let genre_filter = input.get("genre_filter").and_then(Value::as_str).unwrap_or("").to_owned();
            let artist_filters = read_str_list(input, "artist_filters");
            let title_filters = read_str_list(input, "title_filters");
            let genre_filters = read_str_list(input, "genre_filters");
            let max_stations = input
                .get("max_stations")
                .and_then(Value::as_u64)
                .map(|v| (v as usize).clamp(1, MAX_SIMULTANEOUS_STATIONS))
                .unwrap_or(16);

            // Allow directory auto-population by genre when caller omits explicit station URLs.
            if stations.is_empty() {
                let wanted_genres = collect_filters(&genre_filter, &genre_filters);
                if !wanted_genres.is_empty() {
                    for st in &dir {
                        let gl = st.genre.to_ascii_lowercase();
                        if wanted_genres.iter().any(|g| {
                            let glw = g.to_ascii_lowercase();
                            gl.contains(&glw) || st.tags.iter().any(|t| t.to_ascii_lowercase().contains(&glw))
                        }) {
                            stations.push(st.url.clone());
                            if stations.len() >= max_stations {
                                break;
                            }
                        }
                    }
                }
            }
            if stations.is_empty() {
                return Err(
                    "plan_add requires at least one station URL in stations/url, station_ids, or a matching genre_filter in the station directory"
                        .into(),
                );
            }
            if stations.len() > MAX_SIMULTANEOUS_STATIONS {
                return Err(format!(
                    "plan_add accepts at most {MAX_SIMULTANEOUS_STATIONS} stations per plan"
                ));
            }
            for st in &stations {
                let _ = parse_http_url(st)?;
            }
            let cadence_seconds = input.get("cadence_seconds").and_then(Value::as_u64).unwrap_or(0);
            let start_at_unix = input.get("start_at_unix").and_then(Value::as_u64).unwrap_or(0);
            let stop_at_unix = input.get("stop_at_unix").and_then(Value::as_u64).unwrap_or(0);
            if stop_at_unix > 0 && start_at_unix > 0 && stop_at_unix < start_at_unix {
                return Err("stop_at_unix must be >= start_at_unix".into());
            }
            let enabled = input.get("enabled").and_then(Value::as_bool).unwrap_or(true);
            let next_run_unix = if start_at_unix > 0 {
                start_at_unix
            } else if cadence_seconds > 0 {
                now_unix()
            } else {
                0
            };
            let id = input
                .get("plan_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| slug_id("plan", &format!("{name}:{}", stations.join(","))));
            let plan = RecordingPlan {
                id: id.clone(),
                name: name.to_owned(),
                stations,
                artist_filter,
                title_filter,
                genre_filter,
                artist_filters,
                title_filters,
                genre_filters,
                output_dir: output_dir.to_owned(),
                output_format: input
                    .get("output_format")
                    .and_then(Value::as_str)
                    .unwrap_or("source")
                    .to_owned(),
                bitrate_kbps: input.get("bitrate_kbps").and_then(Value::as_u64).unwrap_or(192) as u32,
                max_tracks: input.get("max_tracks").and_then(Value::as_u64).unwrap_or(10).max(1) as usize,
                max_duration_seconds: input
                    .get("max_duration_seconds")
                    .and_then(Value::as_u64)
                    .unwrap_or(30)
                    .max(1),
                max_bytes: input
                    .get("max_bytes")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize)
                    .unwrap_or(0),
                skip_duplicates: input.get("skip_duplicates").and_then(Value::as_bool).unwrap_or(true),
                write_tags: input.get("write_tags").and_then(Value::as_bool).unwrap_or(true),
                enabled,
                cadence_seconds,
                start_at_unix,
                stop_at_unix,
                next_run_unix,
                last_run_unix: 0,
                tracks_captured: 0,
            };
            catalog.plans.retain(|p| p.id != id);
            catalog.plans.push(plan.clone());
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "plan_add",
                "plan": plan,
            }))
        }
        "plan_list" => {
            let catalog = load_catalog(&catalog_path)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "plan_list",
                "plans": catalog.plans,
            }))
        }
        "plan_remove" => {
            let plan_id = input
                .get("plan_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing plan_id for plan_remove")?;
            let mut catalog = load_catalog(&catalog_path)?;
            let before = catalog.plans.len();
            catalog.plans.retain(|p| p.id != plan_id);
            if catalog.plans.len() == before {
                return Err(format!("Recording plan {plan_id:?} not found"));
            }
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "plan_remove",
                "plan_id": plan_id,
                "removed": true,
            }))
        }
        "plan_run" => {
            let plan_id = input
                .get("plan_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing plan_id for plan_run")?;
            let mut catalog = load_catalog(&catalog_path)?;
            let plan = catalog
                .plans
                .iter()
                .find(|p| p.id == plan_id)
                .cloned()
                .ok_or_else(|| format!("Recording plan {plan_id:?} not found"))?;
            let explicit_max_bytes = input
                .get("max_bytes")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .or_else(|| (plan.max_bytes > 0).then_some(plan.max_bytes));
            let artist_filters = collect_filters(&plan.artist_filter, &plan.artist_filters);
            let title_filters = collect_filters(&plan.title_filter, &plan.title_filters);
            let genre_filters = collect_filters(&plan.genre_filter, &plan.genre_filters);
            let requests: Vec<RadioCaptureRequest> = plan
                .stations
                .iter()
                .map(|url| RadioCaptureRequest {
                    url: url.clone(),
                    station_name_override: String::new(),
                    output_dir: PathBuf::from(&plan.output_dir),
                    output_format: plan.output_format.clone(),
                    bitrate_kbps: plan.bitrate_kbps,
                    write_tags: plan.write_tags,
                    skip_duplicates: plan.skip_duplicates,
                    artist_filters: artist_filters.clone(),
                    title_filters: title_filters.clone(),
                    genre_filters: genre_filters.clone(),
                    max_tracks: plan.max_tracks,
                    max_bytes: explicit_max_bytes.unwrap_or(DEFAULT_MAX_BYTES),
                    max_duration_seconds: plan.max_duration_seconds,
                    timeout_ms,
                })
                .collect();

            let shared_keys = Mutex::new(std::mem::take(&mut catalog.captured_track_keys));
            let batch = execute_station_batch(&requests, &shared_keys, explicit_max_bytes)?;
            catalog.captured_track_keys = shared_keys.into_inner().unwrap_or_default();
            if batch.succeeded.is_empty() && !batch.failed.is_empty() {
                return Err(format!(
                    "All stations in plan {plan_id:?} failed: {}",
                    batch.failed[0]["error"].as_str().unwrap_or("unknown error")
                ));
            }
            let run_now = now_unix();
            catalog.total_radio_tracks = catalog.total_radio_tracks.saturating_add(batch.total_written);
            if let Some(p) = catalog.plans.iter_mut().find(|p| p.id == plan_id) {
                p.last_run_unix = run_now;
                p.tracks_captured = p.tracks_captured.saturating_add(batch.total_written);
                if p.cadence_seconds > 0 {
                    p.next_run_unix = run_now.saturating_add(p.cadence_seconds);
                }
            }
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "plan_run",
                "plan_id": plan_id,
                "resource_mode": batch.budget.mode.key(),
                "workers_used": batch.budget.workers,
                "aggregate_budget_bytes": batch.budget.aggregate_budget_bytes,
                "aggregate_bytes_received": batch.aggregate_bytes_received,
                "stations_attempted": plan.stations.len(),
                "tracks_written": batch.total_written,
                "stations": batch.succeeded,
                "errors": batch.failed,
            }))
        }
        "wishlist_add" => {
            let name = input
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing name for wishlist_add")?;
            let output_dir = input
                .get("output_dir")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing output_dir for wishlist_add")?;
            let artists = collect_filters(
                input.get("artist_filter").and_then(Value::as_str).unwrap_or(""),
                &read_str_list(input, "artist_filters"),
            );
            let titles = collect_filters(
                input.get("title_filter").and_then(Value::as_str).unwrap_or(""),
                &read_str_list(input, "title_filters"),
            );
            let genres = collect_filters(
                input.get("genre_filter").and_then(Value::as_str).unwrap_or(""),
                &read_str_list(input, "genre_filters"),
            );
            if artists.is_empty() && titles.is_empty() && genres.is_empty() {
                return Err("wishlist_add requires at least one artist, title, or genre filter".into());
            }
            let mut stations = read_str_list(input, "stations");
            if let Some(u) = input.get("url").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
                if !stations.iter().any(|s| s == u) {
                    stations.push(u.to_owned());
                }
            }
            for st in &stations {
                let _ = parse_http_url(st)?;
            }
            let id = input
                .get("wishlist_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| slug_id("wish", &format!("{name}:{}:{}", artists.join(","), titles.join(","))));
            let rule = WishlistRule {
                id: id.clone(),
                name: name.to_owned(),
                artists,
                titles,
                genres,
                stations,
                output_dir: output_dir.to_owned(),
                output_format: input.get("output_format").and_then(Value::as_str).unwrap_or("source").to_owned(),
                bitrate_kbps: input.get("bitrate_kbps").and_then(Value::as_u64).unwrap_or(192) as u32,
                max_tracks: input.get("max_tracks").and_then(Value::as_u64).unwrap_or(10).max(1) as usize,
                max_duration_seconds: input.get("max_duration_seconds").and_then(Value::as_u64).unwrap_or(30).max(1),
                max_stations: input
                    .get("max_stations")
                    .and_then(Value::as_u64)
                    .map(|v| (v as usize).clamp(1, MAX_SIMULTANEOUS_STATIONS))
                    .unwrap_or(16),
                skip_duplicates: input.get("skip_duplicates").and_then(Value::as_bool).unwrap_or(true),
                write_tags: input.get("write_tags").and_then(Value::as_bool).unwrap_or(true),
                enabled: input.get("enabled").and_then(Value::as_bool).unwrap_or(true),
                tracks_matched: 0,
                last_run_unix: 0,
            };
            let mut catalog = load_catalog(&catalog_path)?;
            catalog.wishlists.retain(|w| w.id != id);
            catalog.wishlists.push(rule.clone());
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "wishlist_add",
                "wishlist": rule,
            }))
        }
        "wishlist_list" => {
            let catalog = load_catalog(&catalog_path)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "wishlist_list",
                "wishlists": catalog.wishlists,
            }))
        }
        "wishlist_remove" => {
            let wid = input
                .get("wishlist_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing wishlist_id for wishlist_remove")?;
            let mut catalog = load_catalog(&catalog_path)?;
            let before = catalog.wishlists.len();
            catalog.wishlists.retain(|w| w.id != wid);
            if catalog.wishlists.len() == before {
                return Err(format!("Wishlist {wid:?} not found"));
            }
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "wishlist_remove",
                "wishlist_id": wid,
                "removed": true,
            }))
        }
        "wishlist_run" => {
            let wid = input
                .get("wishlist_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing wishlist_id for wishlist_run")?;
            let mut catalog = load_catalog(&catalog_path)?;
            let rule = catalog
                .wishlists
                .iter()
                .find(|w| w.id == wid)
                .cloned()
                .ok_or_else(|| format!("Wishlist {wid:?} not found"))?;
            let mut target_stations = rule.stations.clone();
            if target_stations.is_empty() {
                for st in combined_directory(&catalog) {
                    let matched = rule.genres.is_empty()
                        || rule.genres.iter().any(|g| {
                            let gl = g.to_ascii_lowercase();
                            st.genre.to_ascii_lowercase().contains(&gl)
                                || st.tags.iter().any(|t| t.to_ascii_lowercase().contains(&gl))
                        });
                    if matched {
                        target_stations.push(st.url);
                        if target_stations.len() >= rule.max_stations {
                            break;
                        }
                    }
                }
            }
            if target_stations.is_empty() {
                return Err(format!("Wishlist {wid:?} matched no stations in the directory"));
            }
            let explicit_max_bytes = input.get("max_bytes").and_then(Value::as_u64).map(|v| v as usize);
            let requests: Vec<RadioCaptureRequest> = target_stations
                .iter()
                .map(|url| RadioCaptureRequest {
                    url: url.clone(),
                    station_name_override: String::new(),
                    output_dir: PathBuf::from(&rule.output_dir),
                    output_format: rule.output_format.clone(),
                    bitrate_kbps: rule.bitrate_kbps,
                    write_tags: rule.write_tags,
                    skip_duplicates: rule.skip_duplicates,
                    artist_filters: rule.artists.clone(),
                    title_filters: rule.titles.clone(),
                    genre_filters: rule.genres.clone(),
                    max_tracks: rule.max_tracks,
                    max_bytes: explicit_max_bytes.unwrap_or(DEFAULT_MAX_BYTES),
                    max_duration_seconds: rule.max_duration_seconds,
                    timeout_ms,
                })
                .collect();
            let shared_keys = Mutex::new(std::mem::take(&mut catalog.captured_track_keys));
            let batch = execute_station_batch(&requests, &shared_keys, explicit_max_bytes)?;
            catalog.captured_track_keys = shared_keys.into_inner().unwrap_or_default();
            if batch.succeeded.is_empty() && !batch.failed.is_empty() {
                return Err(format!(
                    "All stations for wishlist {wid:?} failed: {}",
                    batch.failed[0]["error"].as_str().unwrap_or("unknown error")
                ));
            }
            catalog.total_radio_tracks = catalog.total_radio_tracks.saturating_add(batch.total_written);
            if let Some(w) = catalog.wishlists.iter_mut().find(|w| w.id == wid) {
                w.last_run_unix = now_unix();
                w.tracks_matched = w.tracks_matched.saturating_add(batch.total_written);
            }
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "wishlist_run",
                "wishlist_id": wid,
                "resource_mode": batch.budget.mode.key(),
                "workers_used": batch.budget.workers,
                "stations_attempted": target_stations.len(),
                "tracks_written": batch.total_written,
                "stations": batch.succeeded,
                "errors": batch.failed,
            }))
        }
        "scheduler_status" => {
            let catalog = load_catalog(&catalog_path)?;
            let now = input.get("now_unix").and_then(Value::as_u64).unwrap_or_else(now_unix);
            let scheduled_plans: Vec<Value> = catalog
                .plans
                .iter()
                .map(|p| {
                    let due = plan_is_due(p, now);
                    json!({
                        "id": p.id,
                        "name": p.name,
                        "enabled": p.enabled,
                        "cadence_seconds": p.cadence_seconds,
                        "start_at_unix": p.start_at_unix,
                        "stop_at_unix": p.stop_at_unix,
                        "next_run_unix": p.next_run_unix,
                        "last_run_unix": p.last_run_unix,
                        "due_now": due,
                    })
                })
                .collect();
            let scheduled_podcasts: Vec<Value> = catalog
                .subscriptions
                .iter()
                .map(|s| {
                    let due = podcast_is_due(s, now);
                    json!({
                        "id": s.id,
                        "title": s.title,
                        "auto_refresh": s.auto_refresh,
                        "refresh_interval_seconds": s.refresh_interval_seconds,
                        "auto_download": s.auto_download,
                        "next_refresh_unix": s.next_refresh_unix,
                        "last_refreshed_unix": s.last_refreshed_unix,
                        "due_now": due,
                    })
                })
                .collect();
            Ok(json!({
                "operation": OPERATION,
                "action": "scheduler_status",
                "execution_model": "durable_tick_and_bounded_loop",
                "now_unix": now,
                "lease_active": catalog.scheduler_lock_until_unix > now,
                "lease_until_unix": catalog.scheduler_lock_until_unix,
                "last_tick_unix": catalog.scheduler_last_tick_unix,
                "ticks_completed": catalog.scheduler_ticks_completed,
                "plans": scheduled_plans,
                "podcasts": scheduled_podcasts,
            }))
        }
        "scheduler_tick" => {
            let now = input.get("now_unix").and_then(Value::as_u64).unwrap_or_else(now_unix);
            let max_bytes = input.get("max_bytes").and_then(Value::as_u64).map(|v| v as usize);
            run_scheduler_tick(&catalog_path, now, timeout, timeout_ms, max_bytes)
        }
        "scheduler_run_loop" => {
            let run_for_seconds = input
                .get("run_for_seconds")
                .and_then(Value::as_u64)
                .unwrap_or(5)
                .clamp(1, 3600);
            let max_ticks = input
                .get("max_ticks")
                .and_then(Value::as_u64)
                .unwrap_or(3)
                .clamp(1, 1000);
            let poll_interval_ms = input
                .get("poll_interval_ms")
                .and_then(Value::as_u64)
                .unwrap_or(200)
                .clamp(25, 60_000);
            let max_bytes = input.get("max_bytes").and_then(Value::as_u64).map(|v| v as usize);
            let started = Instant::now();
            let deadline = started + Duration::from_secs(run_for_seconds);
            let mut ticks = Vec::new();
            for tick_idx in 0..max_ticks {
                let tick_now = input
                    .get("now_unix")
                    .and_then(Value::as_u64)
                    .map(|base| base.saturating_add(tick_idx))
                    .unwrap_or_else(now_unix);
                let res = run_scheduler_tick(&catalog_path, tick_now, timeout, timeout_ms, max_bytes)?;
                ticks.push(res);
                if tick_idx + 1 >= max_ticks || Instant::now() >= deadline {
                    break;
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                std::thread::sleep(Duration::from_millis(poll_interval_ms).min(remaining));
            }
            Ok(json!({
                "operation": OPERATION,
                "action": "scheduler_run_loop",
                "execution_model": "bounded_in_process_loop",
                "ticks_executed": ticks.len(),
                "elapsed_ms": started.elapsed().as_millis() as u64,
                "ticks": ticks,
            }))
        }
        "podcast_subscribe" => {
            let feed_url = input
                .get("feed_url")
                .or_else(|| input.get("url"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing feed_url for podcast_subscribe")?;
            let (raw_xml, _) = fetch_url_bytes(feed_url, timeout, MAX_FEED_BYTES)?;
            let xml = String::from_utf8_lossy(&raw_xml);
            let parsed = parse_podcast_feed(&xml)?;
            let mut catalog = load_catalog(&catalog_path)?;
            let id = input
                .get("subscription_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| slug_id("pod", feed_url));
            let existing_downloaded = catalog
                .subscriptions
                .iter()
                .find(|s| s.id == id)
                .map(|s| s.downloaded_guids.clone())
                .unwrap_or_default();
            let output_dir = input
                .get("output_dir")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("")
                .to_owned();
            let auto_refresh = input.get("auto_refresh").and_then(Value::as_bool).unwrap_or(true);
            let refresh_interval_seconds = input
                .get("refresh_interval_seconds")
                .and_then(Value::as_u64)
                .unwrap_or_else(default_refresh_interval_seconds);
            let auto_download = input.get("auto_download").and_then(Value::as_bool).unwrap_or(false);
            let max_auto_episodes = input
                .get("max_auto_episodes")
                .and_then(Value::as_u64)
                .unwrap_or(3)
                .max(1) as usize;
            let subscribed_now = now_unix();
            let next_refresh_unix = if auto_refresh && refresh_interval_seconds > 0 {
                subscribed_now.saturating_add(refresh_interval_seconds)
            } else {
                0
            };
            let sub = PodcastSubscription {
                id: id.clone(),
                feed_url: feed_url.to_owned(),
                title: parsed.title,
                author: parsed.author,
                description: parsed.description,
                output_dir,
                episodes: parsed.episodes,
                downloaded_guids: existing_downloaded,
                auto_refresh,
                refresh_interval_seconds,
                auto_download,
                max_auto_episodes,
                next_refresh_unix,
                last_refreshed_unix: subscribed_now,
            };
            catalog.subscriptions.retain(|s| s.id != id);
            catalog.subscriptions.push(sub.clone());
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "podcast_subscribe",
                "subscription": {
                    "id": sub.id,
                    "feed_url": sub.feed_url,
                    "title": sub.title,
                    "author": sub.author,
                    "auto_refresh": sub.auto_refresh,
                    "refresh_interval_seconds": sub.refresh_interval_seconds,
                    "auto_download": sub.auto_download,
                    "next_refresh_unix": sub.next_refresh_unix,
                    "episode_count": sub.episodes.len(),
                    "episodes": sub.episodes,
                }
            }))
        }
        "podcast_unsubscribe" => {
            let sub_id = input
                .get("subscription_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing subscription_id for podcast_unsubscribe")?;
            let mut catalog = load_catalog(&catalog_path)?;
            let before = catalog.subscriptions.len();
            catalog.subscriptions.retain(|s| s.id != sub_id);
            if catalog.subscriptions.len() == before {
                return Err(format!("Podcast subscription {sub_id:?} not found"));
            }
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "podcast_unsubscribe",
                "subscription_id": sub_id,
                "removed": true,
            }))
        }
        "podcast_list" => {
            let catalog = load_catalog(&catalog_path)?;
            let summary: Vec<Value> = catalog
                .subscriptions
                .iter()
                .map(|s| {
                    json!({
                        "id": s.id,
                        "feed_url": s.feed_url,
                        "title": s.title,
                        "author": s.author,
                        "output_dir": s.output_dir,
                        "episode_count": s.episodes.len(),
                        "downloaded_count": s.downloaded_guids.len(),
                        "last_refreshed_unix": s.last_refreshed_unix,
                    })
                })
                .collect();
            Ok(json!({
                "operation": OPERATION,
                "action": "podcast_list",
                "subscriptions": summary,
            }))
        }
        "podcast_refresh" => {
            let target_id = input
                .get("subscription_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let mut catalog = load_catalog(&catalog_path)?;
            let mut refreshed = Vec::new();
            for sub in &mut catalog.subscriptions {
                if let Some(tid) = target_id {
                    if sub.id != tid {
                        continue;
                    }
                }
                let (raw_xml, _) = fetch_url_bytes(&sub.feed_url, timeout, MAX_FEED_BYTES)?;
                let parsed = parse_podcast_feed(&String::from_utf8_lossy(&raw_xml))?;
                let old_guids: BTreeSet<String> =
                    sub.episodes.iter().map(|e| e.guid.clone()).collect();
                let new_count = parsed
                    .episodes
                    .iter()
                    .filter(|e| !old_guids.contains(&e.guid))
                    .count();
                sub.title = parsed.title;
                sub.author = parsed.author;
                sub.description = parsed.description;
                sub.episodes = parsed.episodes;
                sub.last_refreshed_unix = now_unix();
                refreshed.push(json!({
                    "id": sub.id,
                    "title": sub.title,
                    "episode_count": sub.episodes.len(),
                    "new_episodes": new_count,
                }));
            }
            if target_id.is_some() && refreshed.is_empty() {
                return Err(format!(
                    "Podcast subscription {:?} not found",
                    target_id.unwrap()
                ));
            }
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "podcast_refresh",
                "refreshed": refreshed,
            }))
        }
        "podcast_episodes" => {
            let sub_id = input
                .get("subscription_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Missing subscription_id for podcast_episodes")?;
            let catalog = load_catalog(&catalog_path)?;
            let sub = catalog
                .subscriptions
                .iter()
                .find(|s| s.id == sub_id)
                .ok_or_else(|| format!("Podcast subscription {sub_id:?} not found"))?;
            let eps: Vec<Value> = sub
                .episodes
                .iter()
                .enumerate()
                .map(|(i, e)| {
                    json!({
                        "index": i,
                        "guid": e.guid,
                        "title": e.title,
                        "pub_date": e.pub_date,
                        "duration": e.duration,
                        "enclosure_url": e.enclosure_url,
                        "mime_type": e.mime_type,
                        "length_bytes": e.length_bytes,
                        "downloaded": sub.downloaded_guids.contains(&e.guid),
                    })
                })
                .collect();
            Ok(json!({
                "operation": OPERATION,
                "action": "podcast_episodes",
                "subscription_id": sub.id,
                "title": sub.title,
                "episodes": eps,
            }))
        }
        "podcast_download" => {
            let mut catalog = load_catalog(&catalog_path)?;
            let sync_all = input.get("sync_all").and_then(Value::as_bool).unwrap_or(false);
            let overwrite = input.get("overwrite").and_then(Value::as_bool).unwrap_or(false);
            let output_format = input
                .get("output_format")
                .and_then(Value::as_str)
                .unwrap_or("source")
                .to_ascii_lowercase();
            let bitrate_kbps = input
                .get("bitrate_kbps")
                .and_then(Value::as_u64)
                .unwrap_or(192) as u32;
            let write_tags = input.get("write_tags").and_then(Value::as_bool).unwrap_or(true);
            let max_episodes = input
                .get("max_episodes")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .max(1) as usize;
            let max_bytes = input
                .get("max_bytes")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(256 * 1024 * 1024);
            let explicit_out_dir = input
                .get("output_dir")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from);
            let direct_enclosure = input
                .get("enclosure_url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());

            let mut downloaded = Vec::new();
            let mut skipped = 0usize;

            if let Some(enclosure) = direct_enclosure {
                let out_dir = explicit_out_dir
                    .ok_or("Missing output_dir for direct enclosure_url download")?;
                let (raw_bytes, hdrs) = fetch_url_bytes(enclosure, timeout, max_bytes)?;
                let mime = hdrs.get("content-type").map(String::as_str).unwrap_or("");
                let title = input
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("Episode")
                    .to_owned();
                let (ext, final_bytes) =
                    finalize_podcast_bytes(raw_bytes, enclosure, mime, &output_format, bitrate_kbps, write_tags, &title, "", "")?;
                let dest_dir = out_dir.join("Podcasts").join("Direct");
                let out_path = dest_dir.join(format!("{}.{}", sanitize_filename(&title), ext));
                write_atomic(&out_path, &final_bytes)?;
                catalog.total_podcast_downloads = catalog.total_podcast_downloads.saturating_add(1);
                save_catalog(&catalog_path, &catalog)?;
                downloaded.push(json!({
                    "title": title,
                    "enclosure_url": enclosure,
                    "path": out_path,
                    "bytes": final_bytes.len(),
                    "format": ext,
                }));
                return Ok(json!({
                    "operation": OPERATION,
                    "action": "podcast_download",
                    "downloaded_count": downloaded.len(),
                    "skipped_count": 0,
                    "downloads": downloaded,
                }));
            }

            let target_sub_id = input
                .get("subscription_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let target_guid = input
                .get("guid")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let target_index = input
                .get("episode_index")
                .and_then(Value::as_u64)
                .map(|i| i as usize);

            if !sync_all && target_sub_id.is_none() {
                return Err(
                    "podcast_download requires subscription_id, enclosure_url, or sync_all=true"
                        .into(),
                );
            }

            let mut matched_sub = false;
            for sub in &mut catalog.subscriptions {
                if !sync_all && target_sub_id != Some(sub.id.as_str()) {
                    continue;
                }
                matched_sub = true;
                let base_dir = explicit_out_dir
                    .clone()
                    .or_else(|| (!sub.output_dir.is_empty()).then(|| PathBuf::from(&sub.output_dir)))
                    .ok_or("Missing output_dir on podcast_download request or subscription")?;
                let show_dir = base_dir.join("Podcasts").join(sanitize_filename(&sub.title));
                let mut picked: Vec<PodcastEpisode> = Vec::new();
                if let Some(g) = target_guid {
                    if let Some(ep) = sub.episodes.iter().find(|e| e.guid == g) {
                        picked.push(ep.clone());
                    } else {
                        return Err(format!("Episode guid {g:?} not found in subscription {}", sub.id));
                    }
                } else if let Some(idx) = target_index {
                    if let Some(ep) = sub.episodes.get(idx) {
                        picked.push(ep.clone());
                    } else {
                        return Err(format!("Episode index {idx} out of range for subscription {}", sub.id));
                    }
                } else {
                    for ep in &sub.episodes {
                        if !overwrite && sub.downloaded_guids.contains(&ep.guid) {
                            skipped += 1;
                            continue;
                        }
                        picked.push(ep.clone());
                        if picked.len() >= max_episodes {
                            break;
                        }
                    }
                }

                for ep in picked {
                    if !overwrite && sub.downloaded_guids.contains(&ep.guid) {
                        skipped += 1;
                        continue;
                    }
                    let (raw_bytes, hdrs) = fetch_url_bytes(&ep.enclosure_url, timeout, max_bytes)?;
                    let mime = if !ep.mime_type.is_empty() {
                        ep.mime_type.as_str()
                    } else {
                        hdrs.get("content-type").map(String::as_str).unwrap_or("")
                    };
                    let (ext, final_bytes) = finalize_podcast_bytes(
                        raw_bytes,
                        &ep.enclosure_url,
                        mime,
                        &output_format,
                        bitrate_kbps,
                        write_tags,
                        &ep.title,
                        &sub.author,
                        &sub.title,
                    )?;
                    let out_path = show_dir.join(format!("{}.{}", sanitize_filename(&ep.title), ext));
                    write_atomic(&out_path, &final_bytes)?;
                    sub.downloaded_guids.insert(ep.guid.clone());
                    catalog.total_podcast_downloads = catalog.total_podcast_downloads.saturating_add(1);
                    downloaded.push(json!({
                        "subscription_id": sub.id,
                        "show": sub.title,
                        "guid": ep.guid,
                        "title": ep.title,
                        "path": out_path,
                        "bytes": final_bytes.len(),
                        "format": ext,
                    }));
                }
            }
            if !matched_sub {
                return Err(format!(
                    "Podcast subscription {:?} not found",
                    target_sub_id.unwrap_or("")
                ));
            }
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "podcast_download",
                "downloaded_count": downloaded.len(),
                "skipped_count": skipped,
                "downloads": downloaded,
            }))
        }
        other => Err(format!("Unsupported radio_podcast action {other:?}")),
    }
}

fn plan_is_due(plan: &RecordingPlan, now: u64) -> bool {
    if !plan.enabled {
        return false;
    }
    if plan.cadence_seconds == 0 && plan.start_at_unix == 0 {
        return false;
    }
    if plan.start_at_unix > 0 && now < plan.start_at_unix {
        return false;
    }
    if plan.stop_at_unix > 0 && now > plan.stop_at_unix {
        return false;
    }
    if plan.cadence_seconds == 0 {
        // One-shot scheduled timer: due once `start_at_unix` is reached and not yet run.
        return plan.last_run_unix == 0;
    }
    plan.next_run_unix <= now
}

fn podcast_is_due(sub: &PodcastSubscription, now: u64) -> bool {
    sub.auto_refresh && sub.refresh_interval_seconds > 0 && sub.next_refresh_unix <= now
}

fn run_scheduler_tick(
    catalog_path: &Path,
    now: u64,
    timeout: Duration,
    timeout_ms: u64,
    explicit_max_bytes: Option<usize>,
) -> R<Value> {
    let mut catalog = load_catalog(catalog_path)?;
    if catalog.scheduler_lock_until_unix > now {
        return Err(format!(
            "Radio/podcast scheduler lease is held until unix timestamp {}",
            catalog.scheduler_lock_until_unix
        ));
    }
    // Acquire bounded expiring ownership lease (R21).
    catalog.scheduler_lock_until_unix = now.saturating_add(SCHEDULER_LEASE_SECONDS);
    save_catalog(catalog_path, &catalog)?;

    let mut plans_executed = Vec::new();
    let mut plan_errors = Vec::new();
    let mut podcasts_refreshed = Vec::new();
    let mut podcast_downloads = Vec::new();
    let mut podcast_errors = Vec::new();

    // 1. Execute all due scheduled recording plans through the bounded R4/R16 worker pool.
    let due_plan_ids: Vec<String> = catalog
        .plans
        .iter()
        .filter(|p| plan_is_due(p, now))
        .map(|p| p.id.clone())
        .collect();
    for pid in due_plan_ids {
        let Some(plan) = catalog.plans.iter().find(|p| p.id == pid).cloned() else {
            continue;
        };
        let eff_max_bytes = explicit_max_bytes.or_else(|| (plan.max_bytes > 0).then_some(plan.max_bytes));
        let artist_filters = collect_filters(&plan.artist_filter, &plan.artist_filters);
        let title_filters = collect_filters(&plan.title_filter, &plan.title_filters);
        let genre_filters = collect_filters(&plan.genre_filter, &plan.genre_filters);
        let requests: Vec<RadioCaptureRequest> = plan
            .stations
            .iter()
            .map(|url| RadioCaptureRequest {
                url: url.clone(),
                station_name_override: String::new(),
                output_dir: PathBuf::from(&plan.output_dir),
                output_format: plan.output_format.clone(),
                bitrate_kbps: plan.bitrate_kbps,
                write_tags: plan.write_tags,
                skip_duplicates: plan.skip_duplicates,
                artist_filters: artist_filters.clone(),
                title_filters: title_filters.clone(),
                genre_filters: genre_filters.clone(),
                max_tracks: plan.max_tracks,
                max_bytes: eff_max_bytes.unwrap_or(DEFAULT_MAX_BYTES),
                max_duration_seconds: plan.max_duration_seconds,
                timeout_ms,
            })
            .collect();
        let shared_keys = Mutex::new(std::mem::take(&mut catalog.captured_track_keys));
        let batch_res = execute_station_batch(&requests, &shared_keys, eff_max_bytes);
        catalog.captured_track_keys = shared_keys.into_inner().unwrap_or_default();
        match batch_res {
            Ok(batch) => {
                catalog.total_radio_tracks = catalog.total_radio_tracks.saturating_add(batch.total_written);
                if let Some(p) = catalog.plans.iter_mut().find(|p| p.id == pid) {
                    p.last_run_unix = now;
                    p.tracks_captured = p.tracks_captured.saturating_add(batch.total_written);
                    p.next_run_unix = if p.cadence_seconds > 0 {
                        now.saturating_add(p.cadence_seconds)
                    } else {
                        u64::MAX
                    };
                }
                plans_executed.push(json!({
                    "plan_id": pid,
                    "name": plan.name,
                    "workers_used": batch.budget.workers,
                    "tracks_written": batch.total_written,
                    "stations_succeeded": batch.succeeded.len(),
                    "stations_failed": batch.failed.len(),
                }));
            }
            Err(err) => {
                plan_errors.push(json!({"plan_id": pid, "error": err}));
            }
        }
    }

    // 2. Refresh all due auto-refresh podcast subscriptions (and auto-download if enabled).
    let download_cap = explicit_max_bytes.unwrap_or(256 * 1024 * 1024);
    for sub in &mut catalog.subscriptions {
        if !podcast_is_due(sub, now) {
            continue;
        }
        match fetch_url_bytes(&sub.feed_url, timeout, MAX_FEED_BYTES)
            .and_then(|(raw_xml, _)| parse_podcast_feed(&String::from_utf8_lossy(&raw_xml)))
        {
            Ok(parsed) => {
                let old_guids: BTreeSet<String> = sub.episodes.iter().map(|e| e.guid.clone()).collect();
                let new_eps: Vec<PodcastEpisode> = parsed
                    .episodes
                    .iter()
                    .filter(|e| !old_guids.contains(&e.guid))
                    .cloned()
                    .collect();
                sub.title = parsed.title;
                sub.author = parsed.author;
                sub.description = parsed.description;
                sub.episodes = parsed.episodes;
                sub.last_refreshed_unix = now;
                sub.next_refresh_unix = now.saturating_add(sub.refresh_interval_seconds);
                podcasts_refreshed.push(json!({
                    "subscription_id": sub.id,
                    "title": sub.title,
                    "episode_count": sub.episodes.len(),
                    "new_episodes": new_eps.len(),
                    "next_refresh_unix": sub.next_refresh_unix,
                }));
                if sub.auto_download && !sub.output_dir.trim().is_empty() {
                    let show_dir = PathBuf::from(&sub.output_dir)
                        .join("Podcasts")
                        .join(sanitize_filename(&sub.title));
                    let mut fetched = 0usize;
                    for ep in sub.episodes.clone() {
                        if fetched >= sub.max_auto_episodes {
                            break;
                        }
                        if sub.downloaded_guids.contains(&ep.guid) {
                            continue;
                        }
                        match fetch_url_bytes(&ep.enclosure_url, timeout, download_cap).and_then(
                            |(raw_bytes, hdrs)| {
                                let mime = if !ep.mime_type.is_empty() {
                                    ep.mime_type.as_str()
                                } else {
                                    hdrs.get("content-type").map(String::as_str).unwrap_or("")
                                };
                                finalize_podcast_bytes(
                                    raw_bytes,
                                    &ep.enclosure_url,
                                    mime,
                                    "source",
                                    192,
                                    true,
                                    &ep.title,
                                    &sub.author,
                                    &sub.title,
                                )
                            },
                        ) {
                            Ok((ext, final_bytes)) => {
                                let out_path = show_dir.join(format!("{}.{}", sanitize_filename(&ep.title), ext));
                                if write_atomic(&out_path, &final_bytes).is_ok() {
                                    sub.downloaded_guids.insert(ep.guid.clone());
                                    catalog.total_podcast_downloads =
                                        catalog.total_podcast_downloads.saturating_add(1);
                                    fetched += 1;
                                    podcast_downloads.push(json!({
                                        "subscription_id": sub.id,
                                        "guid": ep.guid,
                                        "title": ep.title,
                                        "path": out_path,
                                        "bytes": final_bytes.len(),
                                    }));
                                }
                            }
                            Err(err) => {
                                podcast_errors.push(json!({
                                    "subscription_id": sub.id,
                                    "guid": ep.guid,
                                    "error": err,
                                }));
                            }
                        }
                    }
                }
            }
            Err(err) => {
                podcast_errors.push(json!({"subscription_id": sub.id, "error": err}));
            }
        }
    }

    // Release expiring lease and record durable scheduler state.
    catalog.scheduler_lock_until_unix = 0;
    catalog.scheduler_last_tick_unix = now;
    catalog.scheduler_ticks_completed = catalog.scheduler_ticks_completed.saturating_add(1);
    save_catalog(catalog_path, &catalog)?;

    Ok(json!({
        "operation": OPERATION,
        "action": "scheduler_tick",
        "now_unix": now,
        "ticks_completed": catalog.scheduler_ticks_completed,
        "plans_executed": plans_executed,
        "plan_errors": plan_errors,
        "podcasts_refreshed": podcasts_refreshed,
        "podcast_downloads": podcast_downloads,
        "podcast_errors": podcast_errors,
    }))
}

#[allow(clippy::too_many_arguments)]
fn finalize_podcast_bytes(
    raw_bytes: Vec<u8>,
    enclosure_url: &str,
    mime: &str,
    output_format: &str,
    bitrate_kbps: u32,
    write_tags: bool,
    title: &str,
    author: &str,
    show: &str,
) -> R<(String, Vec<u8>)> {
    let tags = TrackTags {
        title: (!title.is_empty()).then(|| title.to_owned()),
        artist: (!author.is_empty()).then(|| author.to_owned()),
        album: (!show.is_empty()).then(|| show.to_owned()),
        genre: Some("Podcast".to_owned()),
        ..TrackTags::default()
    };
    if output_format == "source" || output_format.is_empty() {
        let ext = extension_from_url_or_mime(enclosure_url, mime, &raw_bytes);
        let final_bytes = if write_tags && matches!(ext, "mp3" | "mp2" | "aac") && !tags.is_empty() {
            prepend_id3v2(raw_bytes, &tags)
        } else {
            raw_bytes
        };
        Ok((ext.to_owned(), final_bytes))
    } else {
        let out_fmt = OutputFormat::from_option(output_format)?;
        let in_fmt = detect_format(&raw_bytes)
            .ok_or_else(|| format!("Cannot detect podcast episode audio codec for transcode to {output_format}"))?;
        let pcm = decode_input(in_fmt, &raw_bytes, Path::new("episode"))?;
        let empty_tags = TrackTags::default();
        let rendered = render_output(
            out_fmt,
            &pcm,
            if write_tags { &tags } else { &empty_tags },
            bitrate_kbps,
        )?;
        Ok((out_fmt.extension().to_owned(), rendered))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_icy_stream_title_artist_and_song() {
        let block = b"StreamTitle='Pink Floyd - Time';StreamUrl='https://example.invalid';\0\0\0";
        let meta = parse_icy_metadata_block(block);
        assert_eq!(meta.stream_title, "Pink Floyd - Time");
        assert_eq!(meta.artist, "Pink Floyd");
        assert_eq!(meta.title, "Time");
        assert_eq!(meta.stream_url, "https://example.invalid");
    }

    #[test]
    fn bare_local_path_and_file_url_both_enforce_max_bytes() {
        let dir = std::env::temp_dir().join(format!("disc-radio-limit-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let big = dir.join("oversize.xml");
        fs::write(&big, vec![b'x'; 2048]).expect("write test file");

        let bare_err = fetch_url_bytes(&big.display().to_string(), Duration::from_secs(2), 512)
            .expect_err("bare local path must enforce max_bytes");
        assert!(bare_err.contains("limit"), "{bare_err}");

        let url = format!("file://{}", big.display());
        let file_err = fetch_url_bytes(&url, Duration::from_secs(2), 512)
            .expect_err("file:// URL must enforce max_bytes");
        assert!(file_err.contains("limit"), "{file_err}");

        let ok = fetch_url_bytes(&big.display().to_string(), Duration::from_secs(2), 4096)
            .expect("within limit succeeds");
        assert_eq!(ok.0.len(), 2048);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn radio_batch_budget_bounds_workers_and_memory_in_standard_and_lifts_in_yolo() {
        let mut std_cfg = memory_budget::BudgetConfig::new(ResourceMode::Standard);
        std_cfg.ceiling = Ceiling::Bytes(16 * 1024 * 1024);
        let prev = memory_budget::set_shared_config(std_cfg);
        // 50 stations in Standard mode must never spawn 50 workers.
        let b = compute_radio_batch_budget(50, Some(4 * 1024 * 1024)).expect("valid budget");
        assert!(b.workers <= 4, "16 MiB / 4 MiB = max 4 concurrent workers, got {}", b.workers);
        // Oversized per-station request exceeding ceiling must be refused truthfully.
        assert!(compute_radio_batch_budget(2, Some(32 * 1024 * 1024)).is_err());
        // Over 100 stations in Standard mode is refused.
        assert!(compute_radio_batch_budget(101, Some(1024 * 1024)).is_err());

        // YOLO mode lifts software memory cap and supports up to 100 simultaneous stations.
        memory_budget::set_shared_config(memory_budget::BudgetConfig::new(ResourceMode::Yolo));
        let y = compute_radio_batch_budget(100, Some(64 * 1024 * 1024)).expect("YOLO 100 stations");
        assert_eq!(y.workers, 100);
        assert_eq!(y.aggregate_budget_bytes, UNBOUNDED_CEILING);
        memory_budget::set_shared_config(prev);
    }

    #[test]
    fn builtin_directory_and_multi_format_imports_parse_cleanly() {
        let dir = builtin_station_directory();
        assert!(dir.len() >= 25, "built-in station directory must cover diverse genres");
        let m3u = "#EXTM3U\n#EXTINF:-1 group-title=\"Jazz\",Midnight Jazz FM\nhttp://127.0.0.1:8080/jazz\n";
        let from_m3u = parse_station_directory_import(m3u, "m3u").expect("M3U import");
        assert_eq!(from_m3u.len(), 1);
        assert_eq!(from_m3u[0].name, "Midnight Jazz FM");
        assert_eq!(from_m3u[0].genre, "Jazz");

        let pls = "[playlist]\nNumberOfEntries=1\nFile1=http://127.0.0.1:8080/rock\nTitle1=Classic Rock HD\n";
        let from_pls = parse_station_directory_import(pls, "pls").expect("PLS import");
        assert_eq!(from_pls.len(), 1);
        assert_eq!(from_pls[0].name, "Classic Rock HD");

        let opml = r#"<opml><body><outline text="Ambient Lab" genre="Ambient" url="http://127.0.0.1:8080/amb" /></body></opml>"#;
        let from_opml = parse_station_directory_import(opml, "opml").expect("OPML import");
        assert_eq!(from_opml.len(), 1);
        assert_eq!(from_opml[0].genre, "Ambient");

        let json_list = r#"[{"name":"Synth City","url":"http://127.0.0.1:8080/synth","genre":"Synthwave","bitrate_kbps":320}]"#;
        let from_json = parse_station_directory_import(json_list, "json").expect("JSON import");
        assert_eq!(from_json.len(), 1);
        assert_eq!(from_json[0].bitrate_kbps, 320);
    }

    #[test]
    fn user_agent_contains_no_version_label() {
        assert_eq!(USER_AGENT_NAME, "DiscLibrary");
        assert!(!USER_AGENT_NAME.contains('/'));
        assert!(!USER_AGENT_NAME.chars().any(|c| c.is_ascii_digit()));
    }

    #[test]
    fn parses_rss2_and_atom_podcast_feeds() {
        let rss = r#"<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
          <channel>
            <title><![CDATA[Rust & Audio Engineering]]></title>
            <itunes:author>Studio Host</itunes:author>
            <description>Weekly mastering show</description>
            <item>
              <title>Episode 1: Tape Calibration</title>
              <guid>ep-001</guid>
              <pubDate>Mon, 01 Dec 2026 12:00:00 GMT</pubDate>
              <itunes:duration>42:15</itunes:duration>
              <enclosure url="http://127.0.0.1:9999/ep1.wav" length="12345" type="audio/wav" />
            </item>
          </channel>
        </rss>"#;
        let feed = parse_podcast_feed(rss).expect("parse RSS 2.0");
        assert_eq!(feed.title, "Rust & Audio Engineering");
        assert_eq!(feed.author, "Studio Host");
        assert_eq!(feed.episodes.len(), 1);
        assert_eq!(feed.episodes[0].guid, "ep-001");
        assert_eq!(feed.episodes[0].enclosure_url, "http://127.0.0.1:9999/ep1.wav");
        assert_eq!(feed.episodes[0].length_bytes, 12345);

        let atom = r#"<?xml version="1.0" encoding="utf-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <title>Atom Audio Show</title>
          <author><name>Jane Doe</name></author>
          <entry>
            <title>Pilot &amp; Intro</title>
            <id>urn:uuid:atom-1</id>
            <link rel="enclosure" href="http://127.0.0.1:9999/pilot.flac" type="audio/flac" length="9876" />
          </entry>
        </feed>"#;
        let atom_feed = parse_podcast_feed(atom).expect("parse Atom");
        assert_eq!(atom_feed.title, "Atom Audio Show");
        assert_eq!(atom_feed.episodes.len(), 1);
        assert_eq!(atom_feed.episodes[0].title, "Pilot & Intro");
        assert_eq!(atom_feed.episodes[0].guid, "urn:uuid:atom-1");
        assert_eq!(atom_feed.episodes[0].mime_type, "audio/flac");
    }
}
