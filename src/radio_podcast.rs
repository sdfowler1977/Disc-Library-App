//! Pure-Rust Internet Radio & Podcast Capture Engine.
//!
//! Covers live Internet radio recording, parallel multi-station capture,
//! inline Icecast/Shoutcast ICY track splitting and tagging, song wish-list
//! matching and auto-recording, station playlist parsing (PLS / M3U / XSPF),
//! and RSS 2.0 / Atom / iTunes podcast subscriptions and episode saving.
//!
//! Zero external binaries, zero `unsafe`, zero provenance or tracking metadata.
//! Honors R16 Standard / Performance / YOLO resource budgets for parallel
//! station concurrency and working memory accounting.

use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::audio_track_splitter::stream::{
    decode_input, detect_format, render_output, OutputFormat,
};
use crate::audio_track_splitter::tags::{prepend_id3v2, TrackTags};
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::types::MemoryPolicy;
use crate::memory_budget::{self, ResourceMode};
use crate::stream_ingest::{fetch_url, resolve_url, ParsedUrl};

pub type R<T> = Result<T, String>;

const DEFAULT_TIMEOUT_SECS: u64 = 15;
const DEFAULT_MAX_BYTES_PER_STATION: usize = 32 * 1024 * 1024;
const DEFAULT_MIN_TRACK_BYTES: usize = 256;
const MAX_ICY_METAINT: usize = 1024 * 1024;
const MAX_FEED_BYTES: usize = 16 * 1024 * 1024;
const MAX_EPISODE_BYTES: usize = 512 * 1024 * 1024;

static BUDGET_SEQ: AtomicU64 = AtomicU64::new(1);

struct RadioBudgetGuard(String);

impl RadioBudgetGuard {
    fn acquire(phase: &str, bytes: u64) -> R<Self> {
        let seq = BUDGET_SEQ.fetch_add(1, Ordering::Relaxed);
        let name = format!("radio_podcast.{phase}.{seq}");
        memory_budget::load_shared(&name, bytes.max(1), 0).map_err(|failure| {
            format!(
                "radio_podcast: {phase} requires {} bytes which exceeds the active memory budget ceiling ({} bytes); raise ceiling or select Performance/YOLO mode",
                failure.system_bytes, failure.ceiling
            )
        })?;
        Ok(Self(name))
    }
}

impl Drop for RadioBudgetGuard {
    fn drop(&mut self) {
        let _ = memory_budget::unload_shared(&self.0);
    }
}

fn active_memory_policy() -> MemoryPolicy {
    match memory_budget::shared_policy().mode {
        ResourceMode::Standard => MemoryPolicy::Standard,
        ResourceMode::Performance => MemoryPolicy::Performance,
        ResourceMode::Yolo => MemoryPolicy::Yolo,
    }
}

/// Effective maximum parallel station workers for the active R16 resource mode.
pub fn parallel_station_limit(requested: Option<usize>, station_count: usize) -> usize {
    let policy = memory_budget::shared_policy();
    let count = station_count.max(1);
    if policy.mode.is_yolo() {
        return requested.filter(|&n| n > 0).unwrap_or(count).min(count).max(1);
    }
    let topo = ComputeTopology::discover(active_memory_policy(), crate::overrides::accelerators_enabled());
    let mode_default = topo.default_workers.max(2);
    requested
        .filter(|&n| n > 0)
        .unwrap_or(mode_default)
        .min(count)
        .max(1)
}

// ===========================================================================
// Persistent Catalog State (Stations, Song Wish List, Podcast Subscriptions)
// ===========================================================================

/// A saved Internet radio station entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RadioStation {
    pub id: String,
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub bitrate_kbps: u32,
    #[serde(default)]
    pub format: String,
}

/// A song wish-list rule used to selectively capture matching radio tracks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SongWish {
    pub id: String,
    #[serde(default)]
    pub artist: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub max_matches: Option<u32>,
    #[serde(default)]
    pub fulfilled_count: u32,
}

fn default_true() -> bool {
    true
}

impl SongWish {
    /// True when the wish is enabled, below any `max_matches` limit, and every
    /// populated criterion matches `(artist, title, genre)` case-insensitively.
    pub fn matches(&self, artist: &str, title: &str, genre: &str) -> bool {
        if !self.enabled {
            return false;
        }
        if let Some(cap) = self.max_matches {
            if self.fulfilled_count >= cap {
                return false;
            }
        }
        let has_any = !self.artist.trim().is_empty()
            || !self.title.trim().is_empty()
            || !self.genre.trim().is_empty();
        if !has_any {
            return false;
        }
        let contains_ci = |haystack: &str, needle: &str| -> bool {
            let n = needle.trim();
            if n.is_empty() {
                return true;
            }
            haystack.to_ascii_lowercase().contains(&n.to_ascii_lowercase())
        };
        let combined = format!("{artist} {title}");
        let artist_ok =
            contains_ci(artist, &self.artist) || contains_ci(&combined, &self.artist);
        let title_ok = contains_ci(title, &self.title) || contains_ci(&combined, &self.title);
        let genre_ok = contains_ci(genre, &self.genre);
        artist_ok && title_ok && genre_ok
    }
}

/// One discovered podcast episode from an RSS 2.0 or Atom feed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PodcastEpisode {
    pub guid: String,
    pub title: String,
    pub audio_url: String,
    #[serde(default)]
    pub mime_type: String,
    #[serde(default)]
    pub published: String,
    #[serde(default)]
    pub duration: String,
    #[serde(default)]
    pub byte_length: Option<u64>,
    #[serde(default)]
    pub downloaded_path: Option<String>,
}

/// A persisted podcast feed subscription and its discovered/downloaded episodes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PodcastSubscription {
    pub id: String,
    pub feed_url: String,
    pub title: String,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub episodes: Vec<PodcastEpisode>,
    #[serde(default)]
    pub downloaded_guids: BTreeSet<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct RadioPodcastStore {
    #[serde(default)]
    stations: Vec<RadioStation>,
    #[serde(default)]
    wishlist: Vec<SongWish>,
    #[serde(default)]
    podcasts: Vec<PodcastSubscription>,
}

fn validate_safe_path(path: &Path, label: &str) -> R<()> {
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(format!(
                "radio_podcast: refusing {label} {} because it contains '..'",
                path.display()
            ));
        }
    }
    Ok(())
}

fn store_path(state_dir: &Path) -> PathBuf {
    state_dir.join("radio_podcast_catalog.json")
}

fn load_store(state_dir: &Path) -> R<RadioPodcastStore> {
    let path = store_path(state_dir);
    if !path.exists() {
        return Ok(RadioPodcastStore::default());
    }
    let text = fs::read_to_string(&path)
        .map_err(|e| format!("radio_podcast: cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|e| format!("radio_podcast: malformed {}: {e}", path.display()))
}

fn save_store(state_dir: &Path, store: &RadioPodcastStore) -> R<()> {
    fs::create_dir_all(state_dir)
        .map_err(|e| format!("radio_podcast: cannot create {}: {e}", state_dir.display()))?;
    let path = store_path(state_dir);
    let tmp = state_dir.join(format!("radio_podcast_catalog.{}.tmp", std::process::id()));
    let body = serde_json::to_string_pretty(store)
        .map_err(|e| format!("radio_podcast: serialize catalog failed: {e}"))?;
    fs::write(&tmp, body)
        .map_err(|e| format!("radio_podcast: write {} failed: {e}", tmp.display()))?;
    fs::rename(&tmp, &path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("radio_podcast: replace {} failed: {e}", path.display())
    })
}

fn sanitize_filename(name: &str, fallback: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => ' ',
            c if c.is_control() => ' ',
            c => c,
        })
        .collect();
    let collapsed = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim().trim_matches('.');
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.chars().take(120).collect()
    }
}

fn slug_id(raw: &str, prefix: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    let slug = slug.trim_matches('-');
    if slug.is_empty() {
        format!("{prefix}-{}", BUDGET_SEQ.fetch_add(1, Ordering::Relaxed))
    } else {
        slug.to_owned()
    }
}

// ===========================================================================
// Station Playlist Parser (PLS, M3U/M3U8, XSPF)
// ===========================================================================

/// Parse station entries from PLS, M3U/M3U8, or XSPF playlist text.
pub fn parse_station_playlist(text: &str) -> Vec<RadioStation> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("[playlist]") {
        return parse_pls(trimmed);
    }
    if lower.contains("<playlist") && lower.contains("<location") {
        return parse_xspf(trimmed);
    }
    parse_m3u(trimmed)
}

fn parse_pls(text: &str) -> Vec<RadioStation> {
    let mut files: std::collections::BTreeMap<u32, String> = std::collections::BTreeMap::new();
    let mut titles: std::collections::BTreeMap<u32, String> = std::collections::BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let kl = k.trim().to_ascii_lowercase();
        let val = v.trim().to_owned();
        if let Some(num) = kl.strip_prefix("file").and_then(|n| n.parse::<u32>().ok()) {
            if !val.is_empty() {
                files.insert(num, val);
            }
        } else if let Some(num) = kl.strip_prefix("title").and_then(|n| n.parse::<u32>().ok()) {
            if !val.is_empty() {
                titles.insert(num, val);
            }
        }
    }
    files
        .into_iter()
        .map(|(idx, url)| {
            let name = titles
                .remove(&idx)
                .unwrap_or_else(|| format!("Station {idx}"));
            RadioStation {
                id: slug_id(&name, "station"),
                name,
                url,
                genre: String::new(),
                bitrate_kbps: 0,
                format: String::new(),
            }
        })
        .collect()
}

fn parse_m3u(text: &str) -> Vec<RadioStation> {
    let mut out = Vec::new();
    let mut pending_title: Option<String> = None;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("#EXTINF:") {
            if let Some((_, title)) = rest.split_once(',') {
                let t = title.trim();
                if !t.is_empty() {
                    pending_title = Some(t.to_owned());
                }
            }
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        if line.starts_with("http://") || line.starts_with("https://") {
            let idx = out.len() + 1;
            let name = pending_title
                .take()
                .unwrap_or_else(|| format!("Station {idx}"));
            out.push(RadioStation {
                id: slug_id(&name, "station"),
                name,
                url: line.to_owned(),
                genre: String::new(),
                bitrate_kbps: 0,
                format: String::new(),
            });
        }
    }
    out
}

fn parse_xspf(text: &str) -> Vec<RadioStation> {
    let mut out = Vec::new();
    for block in extract_xml_blocks(text, "track") {
        let Some(url) = extract_xml_text(block, "location") else {
            continue;
        };
        let url = url.trim().to_owned();
        if !url.starts_with("http://") && !url.starts_with("https://") {
            continue;
        }
        let name = extract_xml_text(block, "title")
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Station {}", out.len() + 1));
        out.push(RadioStation {
            id: slug_id(&name, "station"),
            name,
            url,
            genre: String::new(),
            bitrate_kbps: 0,
            format: String::new(),
        });
    }
    out
}

// ===========================================================================
// Icecast / Shoutcast ICY Radio Stream Capture & Track Splitting
// ===========================================================================

/// Parsed Icecast / Shoutcast ICY metadata frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IcyTrackMeta {
    pub raw_title: String,
    pub artist: String,
    pub title: String,
}

/// Parse an ICY inline metadata payload (`StreamTitle='Artist - Song';StreamUrl='...';`).
pub fn parse_icy_metadata(payload: &[u8]) -> Option<IcyTrackMeta> {
    let text = String::from_utf8_lossy(payload);
    let clean = text.trim_end_matches('\0').trim();
    if clean.is_empty() {
        return None;
    }
    let marker = "StreamTitle='";
    let start = clean
        .to_ascii_lowercase()
        .find(&marker.to_ascii_lowercase())?
        + marker.len();
    let rest = &clean[start..];
    let end = rest
        .find("';")
        .or_else(|| rest.rfind('\''))
        .unwrap_or(rest.len());
    let raw_title = rest[..end].trim().to_owned();
    if raw_title.is_empty() {
        return None;
    }
    let (artist, title) = split_artist_title(&raw_title);
    Some(IcyTrackMeta {
        raw_title,
        artist,
        title,
    })
}

fn split_artist_title(raw: &str) -> (String, String) {
    if let Some((a, t)) = raw.split_once(" - ") {
        let a = a.trim();
        let t = t.trim();
        if !a.is_empty() && !t.is_empty() {
            return (a.to_owned(), t.to_owned());
        }
    }
    if let Some((a, t)) = raw.split_once(" — ") {
        let a = a.trim();
        let t = t.trim();
        if !a.is_empty() && !t.is_empty() {
            return (a.to_owned(), t.to_owned());
        }
    }
    (String::new(), raw.trim().to_owned())
}

/// Configuration for capturing one live radio station stream.
#[derive(Clone, Debug)]
pub struct RadioRecordConfig {
    pub output_dir: PathBuf,
    pub output_format: String,
    pub split_on_metadata: bool,
    pub write_tags: bool,
    pub wishlist_only: bool,
    pub min_track_bytes: usize,
    pub max_bytes: usize,
    pub max_tracks: Option<usize>,
    pub timeout: Duration,
}

impl Default for RadioRecordConfig {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from("."),
            output_format: "source".to_owned(),
            split_on_metadata: true,
            write_tags: true,
            wishlist_only: false,
            min_track_bytes: DEFAULT_MIN_TRACK_BYTES,
            max_bytes: DEFAULT_MAX_BYTES_PER_STATION,
            max_tracks: None,
            timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
        }
    }
}

/// Summary of one saved radio track file.
#[derive(Clone, Debug, Serialize)]
pub struct SavedRadioTrack {
    pub path: String,
    pub artist: String,
    pub title: String,
    pub station: String,
    pub genre: String,
    pub format: String,
    pub bytes: u64,
    pub matched_wish_ids: Vec<String>,
}

/// Summary of one recorded radio station session.
#[derive(Clone, Debug, Serialize)]
pub struct StationCaptureReport {
    pub station_id: String,
    pub station_name: String,
    pub url: String,
    pub genre: String,
    pub bitrate_kbps: u32,
    pub content_type: String,
    pub icy_metaint: Option<usize>,
    pub bytes_received: u64,
    pub metadata_events: usize,
    pub tracks_saved: Vec<SavedRadioTrack>,
    pub tracks_skipped_wishlist: usize,
    pub tracks_skipped_short: usize,
}

fn infer_stream_ext(content_type: &str, url: &str) -> &'static str {
    let ct = content_type.to_ascii_lowercase();
    if ct.contains("mpeg") || ct.contains("mp3") {
        return "mp3";
    }
    if ct.contains("aacp") || ct.contains("aac") {
        return "aac";
    }
    if ct.contains("ogg") || ct.contains("vorbis") {
        return "ogg";
    }
    if ct.contains("opus") {
        return "opus";
    }
    if ct.contains("flac") {
        return "flac";
    }
    if ct.contains("wav") {
        return "wav";
    }
    let path_no_q = url.split('?').next().unwrap_or(url).to_ascii_lowercase();
    if path_no_q.ends_with(".aac") {
        "aac"
    } else if path_no_q.ends_with(".ogg") || path_no_q.ends_with(".oga") {
        "ogg"
    } else if path_no_q.ends_with(".opus") {
        "opus"
    } else if path_no_q.ends_with(".flac") {
        "flac"
    } else if path_no_q.ends_with(".wav") {
        "wav"
    } else {
        "mp3"
    }
}

fn connect_icy_stream(
    url: &str,
    timeout: Duration,
) -> R<(TcpStream, Vec<(String, String)>, Vec<u8>)> {
    let mut current = url.to_owned();
    for _hop in 0..6 {
        let parsed = ParsedUrl::parse(&current)?;
        if parsed.scheme != "http" {
            return Err(format!(
                "radio_podcast: direct ICY TCP capture currently uses http://; use fetch_url for https ({current})"
            ));
        }
        let clean_host = parsed.host.trim_start_matches('[').trim_end_matches(']');
        let addr = (clean_host, parsed.port)
            .to_socket_addrs()
            .map_err(|e| format!("radio_podcast: resolve {}:{}: {e}", parsed.host, parsed.port))?
            .next()
            .ok_or_else(|| format!("radio_podcast: host {} resolved to no addresses", parsed.host))?;
        let mut stream = TcpStream::connect_timeout(&addr, timeout)
            .map_err(|e| format!("radio_podcast: connect {}:{}: {e}", parsed.host, parsed.port))?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));

        let req = format!(
            "GET {} HTTP/1.1\r\nHost: {}:{}\r\nUser-Agent: DiscLibraryRadio\r\nIcy-MetaData: 1\r\nConnection: close\r\n\r\n",
            parsed.path, parsed.host, parsed.port
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("radio_podcast: HTTP request write failed: {e}"))?;

        // Read response headers (handling both HTTP/1.x and ICY 200 OK).
        let mut head = Vec::with_capacity(2048);
        let mut byte = [0u8; 1];
        let sep_pos = loop {
            match stream.read(&mut byte) {
                Ok(0) => {
                    return Err("radio_podcast: connection closed before HTTP/ICY headers completed".into());
                }
                Ok(_) => {
                    head.push(byte[0]);
                    if head.len() > 32 * 1024 {
                        return Err("radio_podcast: HTTP/ICY response header exceeds 32 KiB".into());
                    }
                    if head.len() >= 4 && &head[head.len() - 4..] == b"\r\n\r\n" {
                        break head.len() - 4;
                    }
                    if head.len() >= 2 && &head[head.len() - 2..] == b"\n\n" {
                        break head.len() - 2;
                    }
                }
                Err(e) => return Err(format!("radio_podcast: header read failed: {e}")),
            }
        };
        let hdr_text = String::from_utf8_lossy(&head[..sep_pos]);
        let mut lines = hdr_text.lines();
        let status_line = lines.next().ok_or("radio_podcast: empty response status line")?;
        let code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| format!("radio_podcast: malformed status line {status_line:?}"))?;
        let mut headers = Vec::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.push((k.trim().to_owned(), v.trim().to_owned()));
            }
        }
        if matches!(code, 301 | 302 | 303 | 307 | 308) {
            if let Some((_, loc)) = headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("location"))
            {
                current = resolve_url(&current, loc)?;
                continue;
            }
        }
        if !(200..300).contains(&code) {
            return Err(format!("radio_podcast: HTTP {code} from {current}"));
        }
        return Ok((stream, headers, Vec::new()));
    }
    Err(format!("radio_podcast: too many redirects for {url}"))
}

fn fetch_icy_stream_chunks(
    url: &str,
    timeout: Duration,
    max_bytes: usize,
) -> R<(Vec<(String, String)>, Vec<u8>)> {
    let parsed = ParsedUrl::parse(url)?;
    if parsed.scheme == "https" {
        // OS-native verified TLS HTTPS request with Icy-MetaData: 1 header.
        let reply = disc_os_ffi::tls_http::send(&disc_os_ffi::tls_http::Request {
            verb: "GET",
            host: &parsed.host,
            port: parsed.port,
            path: &parsed.path,
            headers: &[("Icy-MetaData", "1")],
            body: &[],
            connect_timeout: timeout,
            timeout,
            max_reply: max_bytes.min(MAX_EPISODE_BYTES),
        })?;
        if !(200..300).contains(&reply.code) {
            return Err(format!("radio_podcast: HTTPS {} from {url}", reply.code));
        }
        return Ok((reply.headers, reply.body));
    }
    let (mut stream, headers, mut buf) = connect_icy_stream(url, timeout)?;
    let mut chunk = [0u8; 8192];
    while buf.len() < max_bytes {
        let want = chunk.len().min(max_bytes - buf.len());
        match stream.read(&mut chunk[..want]) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                break;
            }
            Err(e) => {
                if buf.is_empty() {
                    return Err(format!("radio_podcast: stream read failed: {e}"));
                }
                break;
            }
        }
    }
    Ok((headers, buf))
}

fn unique_output_path(dir: &Path, stem: &str, ext: &str) -> PathBuf {
    let base = dir.join(format!("{stem}.{ext}"));
    if !base.exists() {
        return base;
    }
    for n in 2..10_000 {
        let candidate = dir.join(format!("{stem} ({n}).{ext}"));
        if !candidate.exists() {
            return candidate;
        }
    }
    dir.join(format!(
        "{stem}-{}.{ext}",
        BUDGET_SEQ.fetch_add(1, Ordering::Relaxed)
    ))
}

fn write_tagged_audio_track(
    raw_bytes: &[u8],
    source_ext: &str,
    output_format: &str,
    output_dir: &Path,
    stem: &str,
    tags: &TrackTags,
    write_tags: bool,
) -> R<(PathBuf, String, u64)> {
    fs::create_dir_all(output_dir)
        .map_err(|e| format!("radio_podcast: cannot create {}: {e}", output_dir.display()))?;
    let target_fmt = OutputFormat::from_option(output_format)
        .map_err(|e| format!("radio_podcast: {e}"))?;

    if target_fmt == OutputFormat::Source {
        let final_bytes = if write_tags && !tags.is_empty() && source_ext == "mp3" {
            prepend_id3v2(raw_bytes.to_vec(), tags)
        } else {
            raw_bytes.to_vec()
        };
        let path = unique_output_path(output_dir, stem, source_ext);
        fs::write(&path, &final_bytes)
            .map_err(|e| format!("radio_podcast: write {} failed: {e}", path.display()))?;
        return Ok((path, source_ext.to_owned(), final_bytes.len() as u64));
    }

    let in_fmt = detect_format(raw_bytes).ok_or_else(|| {
        format!(
            "radio_podcast: cannot transcode unrecognized audio payload (source_ext={source_ext}) to {output_format}; use output_format \"source\" for raw stream passthrough"
        )
    })?;
    let dummy_path = output_dir.join(format!("{stem}.{source_ext}"));
    let pcm = decode_input(in_fmt, raw_bytes, &dummy_path)
        .map_err(|e| format!("radio_podcast: decode failed for transcode: {e}"))?;
    let effective_tags = if write_tags { tags } else { &TrackTags::default() };
    let rendered = render_output(target_fmt, &pcm, effective_tags, 0)
        .map_err(|e| format!("radio_podcast: transcode failed: {e}"))?;
    let ext = target_fmt.extension();
    let path = unique_output_path(output_dir, stem, ext);
    fs::write(&path, &rendered)
        .map_err(|e| format!("radio_podcast: write {} failed: {e}", path.display()))?;
    Ok((path, target_fmt.name().to_owned(), rendered.len() as u64))
}

/// Capture a live Icecast/Shoutcast radio stream, demuxing ICY inline metadata,
/// splitting at track changes, applying song wish-list filtering when active,
/// and writing playback-only tagged audio files.
pub fn record_station(
    station: &RadioStation,
    cfg: &RadioRecordConfig,
    wishlist: &mut [SongWish],
) -> R<StationCaptureReport> {
    validate_safe_path(&cfg.output_dir, "output_dir")?;
    let reserve_bytes = (cfg.max_bytes as u64).saturating_mul(2).max(64 * 1024);
    let _budget = RadioBudgetGuard::acquire("record_station", reserve_bytes)?;

    let (headers, raw_stream) =
        fetch_icy_stream_chunks(&station.url, cfg.timeout, cfg.max_bytes)?;

    let find_hdr = |key: &str| -> Option<String> {
        headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.clone())
    };
    let icy_name = find_hdr("icy-name")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| station.name.clone());
    let icy_genre = find_hdr("icy-genre")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| station.genre.clone());
    let icy_br = find_hdr("icy-br")
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(station.bitrate_kbps);
    let content_type = find_hdr("content-type").unwrap_or_else(|| "audio/mpeg".to_owned());
    let icy_metaint = find_hdr("icy-metaint")
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0 && n <= MAX_ICY_METAINT);
    let source_ext = infer_stream_ext(&content_type, &station.url);

    // Demux ICY inline metadata frames into ordered `(meta, audio_bytes)` segments.
    let mut segments: Vec<(IcyTrackMeta, Vec<u8>)> = Vec::new();
    let mut current_meta = IcyTrackMeta {
        raw_title: icy_name.clone(),
        artist: String::new(),
        title: icy_name.clone(),
    };
    let mut current_audio: Vec<u8> = Vec::new();
    let mut metadata_events = 0usize;

    if let Some(metaint) = icy_metaint {
        let mut cursor = 0usize;
        while cursor < raw_stream.len() {
            let audio_take = metaint.min(raw_stream.len() - cursor);
            current_audio.extend_from_slice(&raw_stream[cursor..cursor + audio_take]);
            cursor += audio_take;
            if audio_take < metaint || cursor >= raw_stream.len() {
                break;
            }
            let meta_len = usize::from(raw_stream[cursor]) * 16;
            cursor += 1;
            if meta_len > 0 && cursor + meta_len <= raw_stream.len() {
                let meta_bytes = &raw_stream[cursor..cursor + meta_len];
                cursor += meta_len;
                if let Some(parsed_meta) = parse_icy_metadata(meta_bytes) {
                    metadata_events += 1;
                    if cfg.split_on_metadata
                        && parsed_meta.raw_title != current_meta.raw_title
                    {
                        if !current_audio.is_empty() {
                            segments.push((
                                current_meta.clone(),
                                std::mem::take(&mut current_audio),
                            ));
                        }
                        current_meta = parsed_meta;
                    } else if current_meta.raw_title == icy_name {
                        current_meta = parsed_meta;
                    }
                }
            } else {
                cursor = (cursor + meta_len).min(raw_stream.len());
            }
        }
    } else {
        current_audio.extend_from_slice(&raw_stream);
    }
    if !current_audio.is_empty() {
        segments.push((current_meta, current_audio));
    }

    let station_dir = cfg
        .output_dir
        .join("Radio")
        .join(sanitize_filename(&icy_name, "Station"));
    let mut tracks_saved = Vec::new();
    let mut tracks_skipped_wishlist = 0usize;
    let mut tracks_skipped_short = 0usize;

    for (idx, (meta, audio_bytes)) in segments.into_iter().enumerate() {
        if let Some(limit) = cfg.max_tracks {
            if tracks_saved.len() >= limit {
                break;
            }
        }
        if audio_bytes.len() < cfg.min_track_bytes {
            tracks_skipped_short += 1;
            continue;
        }
        let mut matched_wish_ids = Vec::new();
        for wish in wishlist.iter_mut() {
            if wish.matches(&meta.artist, &meta.title, &icy_genre) {
                matched_wish_ids.push(wish.id.clone());
            }
        }
        if cfg.wishlist_only && matched_wish_ids.is_empty() {
            tracks_skipped_wishlist += 1;
            continue;
        }
        for wish in wishlist.iter_mut() {
            if matched_wish_ids.contains(&wish.id) {
                wish.fulfilled_count = wish.fulfilled_count.saturating_add(1);
            }
        }
        let track_num = (tracks_saved.len() + 1) as u16;
        let tags = TrackTags {
            title: Some(meta.title.clone()).filter(|s| !s.is_empty()),
            artist: Some(meta.artist.clone()).filter(|s| !s.is_empty()),
            album: Some(icy_name.clone()).filter(|s| !s.is_empty()),
            genre: Some(icy_genre.clone()).filter(|s| !s.is_empty()),
            track_number: Some(track_num),
            ..TrackTags::default()
        };
        let label = if !meta.artist.is_empty() && !meta.title.is_empty() {
            format!("{:02} - {} - {}", idx + 1, meta.artist, meta.title)
        } else if !meta.title.is_empty() {
            format!("{:02} - {}", idx + 1, meta.title)
        } else {
            format!("{:02} - {}", idx + 1, icy_name)
        };
        let stem = sanitize_filename(&label, &format!("track-{:02}", idx + 1));
        let (path, fmt, bytes) = write_tagged_audio_track(
            &audio_bytes,
            source_ext,
            &cfg.output_format,
            &station_dir,
            &stem,
            &tags,
            cfg.write_tags,
        )?;
        tracks_saved.push(SavedRadioTrack {
            path: path.display().to_string(),
            artist: meta.artist,
            title: meta.title,
            station: icy_name.clone(),
            genre: icy_genre.clone(),
            format: fmt,
            bytes,
            matched_wish_ids,
        });
    }

    Ok(StationCaptureReport {
        station_id: station.id.clone(),
        station_name: icy_name,
        url: station.url.clone(),
        genre: icy_genre,
        bitrate_kbps: icy_br,
        content_type,
        icy_metaint,
        bytes_received: raw_stream.len() as u64,
        metadata_events,
        tracks_saved,
        tracks_skipped_wishlist,
        tracks_skipped_short,
    })
}

/// Record multiple radio stations concurrently with bounded parallelism and
/// strict per-station failure isolation.
pub fn record_stations_parallel(
    stations: &[RadioStation],
    cfg: &RadioRecordConfig,
    wishlist: &mut [SongWish],
    max_parallel: Option<usize>,
) -> R<(Vec<StationCaptureReport>, Vec<(String, String)>, usize)> {
    if stations.is_empty() {
        return Err("radio_podcast: supply at least one station to record".into());
    }
    let workers = parallel_station_limit(max_parallel, stations.len());
    let shared_wish = std::sync::Mutex::new(wishlist.to_vec());
    let results: std::sync::Mutex<Vec<Result<StationCaptureReport, (String, String)>>> =
        std::sync::Mutex::new(Vec::with_capacity(stations.len()));

    for chunk in stations.chunks(workers) {
        std::thread::scope(|scope| {
            for st in chunk {
                let st_clone = st.clone();
                let cfg_clone = cfg.clone();
                let wish_ref = &shared_wish;
                let res_ref = &results;
                scope.spawn(move || {
                    let mut local_wish = wish_ref
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone();
                    let outcome = record_station(&st_clone, &cfg_clone, &mut local_wish);
                    match outcome {
                        Ok(rep) => {
                            let mut guard = wish_ref.lock().unwrap_or_else(|e| e.into_inner());
                            for saved in &rep.tracks_saved {
                                for wid in &saved.matched_wish_ids {
                                    if let Some(w) = guard.iter_mut().find(|w| &w.id == wid) {
                                        w.fulfilled_count = w.fulfilled_count.saturating_add(1);
                                    }
                                }
                            }
                            drop(guard);
                            res_ref
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .push(Ok(rep));
                        }
                        Err(err) => {
                            res_ref
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .push(Err((st_clone.id.clone(), err)));
                        }
                    }
                });
            }
        });
    }

    let updated_wish = shared_wish.into_inner().unwrap_or_else(|e| e.into_inner());
    for (dst, src) in wishlist.iter_mut().zip(updated_wish.into_iter()) {
        dst.fulfilled_count = src.fulfilled_count;
    }

    let mut reports = Vec::new();
    let mut errors = Vec::new();
    for item in results.into_inner().unwrap_or_else(|e| e.into_inner()) {
        match item {
            Ok(rep) => reports.push(rep),
            Err(err) => errors.push(err),
        }
    }
    reports.sort_by(|a, b| a.station_id.cmp(&b.station_id));
    errors.sort_by(|a, b| a.0.cmp(&b.0));
    Ok((reports, errors, workers))
}

// ===========================================================================
// Pure-Rust RSS 2.0 / Atom / iTunes Podcast Feed Parser & Episode Downloader
// ===========================================================================

fn decode_xml_entities(raw: &str) -> String {
    let mut s = raw.trim().to_owned();
    if let Some(inner) = s
        .strip_prefix("<![CDATA[")
        .and_then(|t| t.strip_suffix("]]>"))
    {
        return inner.trim().to_owned();
    }
    s = s
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'");
    s
}

fn extract_xml_blocks<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let mut blocks = Vec::new();
    let open_prefix = format!("<{tag}");
    let close_tag = format!("</{tag}>");
    let mut pos = 0usize;
    while let Some(rel) = xml[pos..].find(&open_prefix) {
        let start = pos + rel;
        let after_name = start + open_prefix.len();
        let next_ch = xml.as_bytes().get(after_name).copied();
        if !matches!(next_ch, Some(b'>' | b' ' | b'\t' | b'\r' | b'\n')) {
            pos = after_name;
            continue;
        }
        let Some(gt_rel) = xml[after_name..].find('>') else {
            break;
        };
        let body_start = after_name + gt_rel + 1;
        let Some(end_rel) = xml[body_start..].find(&close_tag) else {
            break;
        };
        blocks.push(&xml[body_start..body_start + end_rel]);
        pos = body_start + end_rel + close_tag.len();
    }
    blocks
}

fn extract_xml_text(xml: &str, tag: &str) -> Option<String> {
    extract_xml_blocks(xml, tag)
        .into_iter()
        .next()
        .map(decode_xml_entities)
        .filter(|s| !s.is_empty())
}

fn extract_xml_attr(tag_text: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{attr}={quote}");
        if let Some(start) = tag_text.find(&needle) {
            let rest = &tag_text[start + needle.len()..];
            if let Some(end) = rest.find(quote) {
                return Some(decode_xml_entities(&rest[..end]));
            }
        }
    }
    None
}

fn extract_enclosure(item_xml: &str) -> Option<(String, String, Option<u64>)> {
    // RSS 2.0 <enclosure url="..." type="..." length="..."/>
    if let Some(pos) = item_xml.find("<enclosure") {
        if let Some(gt) = item_xml[pos..].find('>') {
            let tag = &item_xml[pos..pos + gt + 1];
            if let Some(url) = extract_xml_attr(tag, "url") {
                let mime = extract_xml_attr(tag, "type").unwrap_or_default();
                let len = extract_xml_attr(tag, "length").and_then(|s| s.parse::<u64>().ok());
                return Some((url, mime, len));
            }
        }
    }
    // Atom <link rel="enclosure" href="..." type="..." length="..."/>
    let mut cur = 0usize;
    while let Some(rel) = item_xml[cur..].find("<link") {
        let start = cur + rel;
        let Some(gt) = item_xml[start..].find('>') else {
            break;
        };
        let tag = &item_xml[start..start + gt + 1];
        if extract_xml_attr(tag, "rel").as_deref() == Some("enclosure") {
            if let Some(url) = extract_xml_attr(tag, "href") {
                let mime = extract_xml_attr(tag, "type").unwrap_or_default();
                let len = extract_xml_attr(tag, "length").and_then(|s| s.parse::<u64>().ok());
                return Some((url, mime, len));
            }
        }
        cur = start + gt + 1;
    }
    None
}

/// Parse an RSS 2.0 or Atom podcast feed XML document into a subscription record.
pub fn parse_podcast_feed(feed_url: &str, xml: &str) -> R<PodcastSubscription> {
    let trimmed = xml.trim();
    if trimmed.is_empty() {
        return Err("radio_podcast: empty podcast feed document".into());
    }
    let is_atom = trimmed.contains("<feed") && !trimmed.contains("<channel");
    let header_region = if is_atom {
        trimmed.split("<entry").next().unwrap_or(trimmed)
    } else {
        let ch = extract_xml_blocks(trimmed, "channel")
            .into_iter()
            .next()
            .unwrap_or(trimmed);
        ch.split("<item").next().unwrap_or(ch)
    };
    let show_title = extract_xml_text(header_region, "title")
        .ok_or("radio_podcast: podcast feed has no <title>")?;
    let author = extract_xml_text(header_region, "itunes:author")
        .or_else(|| extract_xml_text(header_region, "author"))
        .or_else(|| extract_xml_text(header_region, "name"))
        .unwrap_or_default();
    let description = extract_xml_text(header_region, "description")
        .or_else(|| extract_xml_text(header_region, "subtitle"))
        .unwrap_or_default();
    let category = if let Some(pos) = header_region.find("<itunes:category") {
        header_region[pos..]
            .find('>')
            .and_then(|gt| extract_xml_attr(&header_region[pos..pos + gt + 1], "text"))
            .unwrap_or_default()
    } else {
        extract_xml_text(header_region, "category").unwrap_or_default()
    };

    let item_blocks = if is_atom {
        extract_xml_blocks(trimmed, "entry")
    } else {
        extract_xml_blocks(trimmed, "item")
    };

    let mut episodes = Vec::new();
    for (idx, block) in item_blocks.into_iter().enumerate() {
        let Some((raw_url, mime_type, byte_length)) = extract_enclosure(block) else {
            continue;
        };
        let audio_url = resolve_url(feed_url, &raw_url).unwrap_or(raw_url);
        let title = extract_xml_text(block, "title")
            .unwrap_or_else(|| format!("Episode {}", idx + 1));
        let guid = extract_xml_text(block, "guid")
            .or_else(|| extract_xml_text(block, "id"))
            .unwrap_or_else(|| audio_url.clone());
        let published = extract_xml_text(block, "pubDate")
            .or_else(|| extract_xml_text(block, "published"))
            .or_else(|| extract_xml_text(block, "updated"))
            .unwrap_or_default();
        let duration = extract_xml_text(block, "itunes:duration").unwrap_or_default();
        episodes.push(PodcastEpisode {
            guid,
            title,
            audio_url,
            mime_type,
            published,
            duration,
            byte_length,
            downloaded_path: None,
        });
    }

    Ok(PodcastSubscription {
        id: slug_id(&show_title, "podcast"),
        feed_url: feed_url.to_owned(),
        title: show_title,
        author,
        category,
        description,
        episodes,
        downloaded_guids: BTreeSet::new(),
    })
}

fn fetch_feed_xml(feed_url: &str, timeout: Duration) -> R<String> {
    let bytes = if feed_url.starts_with("http://") || feed_url.starts_with("https://") {
        fetch_url(feed_url, &[], timeout)?
    } else {
        let path = Path::new(feed_url);
        validate_safe_path(path, "feed_url")?;
        fs::read(path)
            .map_err(|e| format!("radio_podcast: cannot read feed {}: {e}", path.display()))?
    };
    if bytes.len() > MAX_FEED_BYTES {
        return Err("radio_podcast: podcast feed exceeds 16 MiB limit".into());
    }
    String::from_utf8(bytes)
        .map_err(|_| "radio_podcast: podcast feed is not valid UTF-8 XML".to_owned())
}

/// Download new or requested episodes of a subscribed podcast with playback-only
/// metadata tagging and optional audio format conversion.
pub fn download_podcast_episodes(
    sub: &mut PodcastSubscription,
    output_dir: &Path,
    output_format: &str,
    write_tags: bool,
    max_episodes: Option<usize>,
    episode_guid: Option<&str>,
    overwrite: bool,
    timeout: Duration,
) -> R<Vec<Value>> {
    validate_safe_path(output_dir, "output_dir")?;
    let show_dir = output_dir
        .join("Podcasts")
        .join(sanitize_filename(&sub.title, "Podcast"));
    let mut saved = Vec::new();
    let limit = max_episodes.unwrap_or(sub.episodes.len());

    for ep in &mut sub.episodes {
        if saved.len() >= limit {
            break;
        }
        if let Some(target_guid) = episode_guid {
            if ep.guid != target_guid {
                continue;
            }
        } else if !overwrite && sub.downloaded_guids.contains(&ep.guid) {
            continue;
        }

        let est_bytes = ep.byte_length.unwrap_or(4 * 1024 * 1024).min(MAX_EPISODE_BYTES as u64);
        let _guard = RadioBudgetGuard::acquire("podcast_download", est_bytes.saturating_mul(2))?;

        let raw_bytes = fetch_url(&ep.audio_url, &[], timeout)?;
        let src_ext = infer_stream_ext(&ep.mime_type, &ep.audio_url);
        let tags = TrackTags {
            title: Some(ep.title.clone()).filter(|s| !s.is_empty()),
            artist: Some(sub.author.clone()).filter(|s| !s.is_empty()),
            album: Some(sub.title.clone()).filter(|s| !s.is_empty()),
            genre: Some(if sub.category.is_empty() {
                "Podcast".to_owned()
            } else {
                sub.category.clone()
            }),
            ..TrackTags::default()
        };
        let stem = sanitize_filename(&ep.title, "Episode");
        let (path, fmt, bytes) = write_tagged_audio_track(
            &raw_bytes,
            src_ext,
            output_format,
            &show_dir,
            &stem,
            &tags,
            write_tags,
        )?;
        let path_str = path.display().to_string();
        ep.downloaded_path = Some(path_str.clone());
        sub.downloaded_guids.insert(ep.guid.clone());
        saved.push(json!({
            "guid": ep.guid,
            "title": ep.title,
            "show": sub.title,
            "path": path_str,
            "format": fmt,
            "bytes": bytes,
        }));
    }
    Ok(saved)
}

// ===========================================================================
// Public Operation Dispatch (`radio_podcast`)
// ===========================================================================

pub const RADIO_PODCAST_ACTIONS: &[&str] = &[
    "status",
    "parse_playlist",
    "station_add",
    "station_remove",
    "station_list",
    "record_station",
    "record_parallel",
    "wishlist_add",
    "wishlist_remove",
    "wishlist_list",
    "podcast_subscribe",
    "podcast_unsubscribe",
    "podcast_list",
    "podcast_refresh",
    "podcast_download",
];

pub const OUTPUT_FORMAT_CHOICES: &[&str] = crate::audio_track_splitter::OUTPUT_FORMAT_CHOICES;

pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "output_format",
    "max_parallel",
    "split_on_metadata",
    "write_tags",
    "wishlist_only",
    "min_track_bytes",
    "max_bytes",
    "timeout_seconds",
];

pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    match field {
        "output_format" => {
            let s = value
                .as_str()
                .ok_or("radio_podcast: output_format must be text")?;
            OutputFormat::from_option(s)
                .map(|_| ())
                .map_err(|e| format!("radio_podcast: {e}"))
        }
        "max_parallel" => {
            let n = value
                .as_u64()
                .ok_or("radio_podcast: max_parallel must be a positive whole number")?;
            if !(1..=256).contains(&n) {
                return Err("radio_podcast: max_parallel must be between 1 and 256".into());
            }
            Ok(())
        }
        "split_on_metadata" | "write_tags" | "wishlist_only" => {
            if value.is_boolean() {
                Ok(())
            } else {
                Err(format!("radio_podcast: {field} must be a boolean"))
            }
        }
        "min_track_bytes" => {
            let n = value
                .as_u64()
                .ok_or("radio_podcast: min_track_bytes must be a positive whole number")?;
            if !(1..=(64 * 1024 * 1024)).contains(&n) {
                return Err(
                    "radio_podcast: min_track_bytes must be between 1 and 67108864".into(),
                );
            }
            Ok(())
        }
        "max_bytes" => {
            let n = value
                .as_u64()
                .ok_or("radio_podcast: max_bytes must be a positive whole number")?;
            if !(64..=(MAX_EPISODE_BYTES as u64)).contains(&n) {
                return Err(format!(
                    "radio_podcast: max_bytes must be between 64 and {MAX_EPISODE_BYTES}"
                ));
            }
            Ok(())
        }
        "timeout_seconds" => {
            let n = value
                .as_u64()
                .ok_or("radio_podcast: timeout_seconds must be a positive whole number")?;
            if !(1..=600).contains(&n) {
                return Err("radio_podcast: timeout_seconds must be between 1 and 600".into());
            }
            Ok(())
        }
        other => Err(format!("Unknown radio_podcast default field {other:?}")),
    }
}

pub fn validate_defaults(map: &serde_json::Map<String, Value>) -> R<()> {
    for (k, v) in map {
        validate_default_field(k, v.clone())?;
    }
    Ok(())
}

pub fn allowed_fields_for_action(action: &str) -> Option<&'static [&'static str]> {
    Some(match action {
        "status" | "station_list" | "wishlist_list" | "podcast_list" => &["action"],
        "parse_playlist" => &["action", "source", "url", "playlist_text", "timeout_seconds"],
        "station_add" => &["action", "id", "name", "url", "genre", "bitrate_kbps", "format"],
        "station_remove" | "wishlist_remove" | "podcast_unsubscribe" => &["action", "id"],
        "wishlist_add" => &["action", "id", "artist", "title", "genre", "enabled", "max_matches"],
        "record_station" => &[
            "action",
            "id",
            "name",
            "url",
            "genre",
            "output_dir",
            "output_format",
            "split_on_metadata",
            "write_tags",
            "wishlist_only",
            "min_track_bytes",
            "max_bytes",
            "max_tracks",
            "timeout_seconds",
        ],
        "record_parallel" => &[
            "action",
            "stations",
            "max_parallel",
            "output_dir",
            "output_format",
            "split_on_metadata",
            "write_tags",
            "wishlist_only",
            "min_track_bytes",
            "max_bytes",
            "max_tracks",
            "timeout_seconds",
        ],
        "podcast_subscribe" => &["action", "id", "feed_url", "url", "timeout_seconds"],
        "podcast_refresh" => &["action", "id", "timeout_seconds"],
        "podcast_download" => &[
            "action",
            "id",
            "output_dir",
            "output_format",
            "write_tags",
            "overwrite",
            "max_episodes",
            "episode_guid",
            "timeout_seconds",
        ],
        _ => return None,
    })
}

pub fn validate_request_fields(fields: &serde_json::Map<String, Value>) -> R<()> {
    let action = match fields.get("action") {
        None => "status",
        Some(v) => v
            .as_str()
            .ok_or("radio_podcast: action must be text")?,
    };
    let allowed = allowed_fields_for_action(action).ok_or_else(|| {
        format!(
            "radio_podcast: unknown action {action:?}; expected one of {}",
            RADIO_PODCAST_ACTIONS.join(", ")
        )
    })?;
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "radio_podcast: unknown field {key:?} for action {action:?}"
            ));
        }
    }
    Ok(())
}

fn opt_nonempty_str<'a>(v: &'a Value, key: &str) -> R<Option<&'a str>> {
    match v.get(key) {
        None => Ok(None),
        Some(Value::String(s)) if !s.trim().is_empty() => Ok(Some(s.trim())),
        Some(_) => Err(format!("radio_podcast: {key} must be a non-empty string")),
    }
}

fn opt_bool(v: &Value, key: &str, default: bool) -> R<bool> {
    match v.get(key) {
        None => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("radio_podcast: {key} must be a boolean")),
    }
}

fn opt_u64(v: &Value, key: &str, min: u64, max: u64) -> R<Option<u64>> {
    let Some(val) = v.get(key) else {
        return Ok(None);
    };
    let n = val
        .as_u64()
        .ok_or_else(|| format!("radio_podcast: {key} must be a whole number"))?;
    if n < min || n > max {
        return Err(format!("radio_podcast: {key} must be between {min} and {max}"));
    }
    Ok(Some(n))
}

fn record_config_from(x: &Value, default_output_dir: &Path) -> R<RadioRecordConfig> {
    let output_dir = match opt_nonempty_str(x, "output_dir")? {
        Some(p) => PathBuf::from(p),
        None => default_output_dir.to_path_buf(),
    };
    validate_safe_path(&output_dir, "output_dir")?;
    let output_format = opt_nonempty_str(x, "output_format")?
        .unwrap_or("source")
        .to_owned();
    OutputFormat::from_option(&output_format).map_err(|e| format!("radio_podcast: {e}"))?;
    let split_on_metadata = opt_bool(x, "split_on_metadata", true)?;
    let write_tags = opt_bool(x, "write_tags", true)?;
    let wishlist_only = opt_bool(x, "wishlist_only", false)?;
    let min_track_bytes = opt_u64(x, "min_track_bytes", 1, 64 * 1024 * 1024)?
        .map(|n| n as usize)
        .unwrap_or(DEFAULT_MIN_TRACK_BYTES);
    let max_bytes = opt_u64(x, "max_bytes", 64, MAX_EPISODE_BYTES as u64)?
        .map(|n| n as usize)
        .unwrap_or(DEFAULT_MAX_BYTES_PER_STATION);
    let max_tracks = opt_u64(x, "max_tracks", 1, 10_000)?.map(|n| n as usize);
    let timeout_secs = opt_u64(x, "timeout_seconds", 1, 600)?.unwrap_or(DEFAULT_TIMEOUT_SECS);
    Ok(RadioRecordConfig {
        output_dir,
        output_format,
        split_on_metadata,
        write_tags,
        wishlist_only,
        min_track_bytes,
        max_bytes,
        max_tracks,
        timeout: Duration::from_secs(timeout_secs),
    })
}

/// Authoritative operation entry point shared by CLI, MCP/ACP/A2A, and GUI.
pub fn operation(x: &Value, state_dir: &Path, default_output_dir: &Path) -> R<Value> {
    let action = match x.get("action") {
        None => "status",
        Some(Value::String(s)) if RADIO_PODCAST_ACTIONS.contains(&s.as_str()) => s.as_str(),
        Some(other) => {
            return Err(format!(
                "radio_podcast: unknown action {other}; expected one of {}",
                RADIO_PODCAST_ACTIONS.join(", ")
            ));
        }
    };

    match action {
        "status" => {
            let store = load_store(state_dir)?;
            let policy = memory_budget::shared_policy();
            let downloaded_total: usize = store
                .podcasts
                .iter()
                .map(|p| p.downloaded_guids.len())
                .sum();
            Ok(json!({
                "operation": "radio_podcast",
                "action": "status",
                "station_count": store.stations.len(),
                "wishlist_count": store.wishlist.len(),
                "active_wishlist_count": store.wishlist.iter().filter(|w| w.enabled).count(),
                "podcast_count": store.podcasts.len(),
                "downloaded_episode_count": downloaded_total,
                "resource_mode": policy.mode.key(),
                "default_parallel_stations": parallel_station_limit(None, 8),
                "supported_playlists": ["pls", "m3u", "m3u8", "xspf"],
                "supported_feeds": ["rss", "atom"],
            }))
        }
        "parse_playlist" => {
            let text = if let Some(raw) = opt_nonempty_str(x, "playlist_text")? {
                raw.to_owned()
            } else if let Some(path_str) = opt_nonempty_str(x, "source")? {
                let path = Path::new(path_str);
                validate_safe_path(path, "source")?;
                fs::read_to_string(path)
                    .map_err(|e| format!("radio_podcast: cannot read {}: {e}", path.display()))?
            } else if let Some(url) = opt_nonempty_str(x, "url")? {
                let timeout = Duration::from_secs(
                    opt_u64(x, "timeout_seconds", 1, 600)?.unwrap_or(DEFAULT_TIMEOUT_SECS),
                );
                let bytes = fetch_url(url, &[], timeout)?;
                String::from_utf8(bytes)
                    .map_err(|_| "radio_podcast: playlist is not valid UTF-8".to_owned())?
            } else {
                return Err("radio_podcast: parse_playlist requires source, url, or playlist_text".into());
            };
            let stations = parse_station_playlist(&text);
            Ok(json!({
                "operation": "radio_podcast",
                "action": "parse_playlist",
                "station_count": stations.len(),
                "stations": stations,
            }))
        }
        "station_add" => {
            let url = opt_nonempty_str(x, "url")?
                .ok_or("radio_podcast: station_add requires url")?;
            let _ = ParsedUrl::parse(url)?;
            let name = opt_nonempty_str(x, "name")?
                .ok_or("radio_podcast: station_add requires name")?;
            let id = opt_nonempty_str(x, "id")?
                .map(str::to_owned)
                .unwrap_or_else(|| slug_id(name, "station"));
            let genre = opt_nonempty_str(x, "genre")?.unwrap_or("").to_owned();
            let bitrate_kbps = opt_u64(x, "bitrate_kbps", 0, 10_000)?.unwrap_or(0) as u32;
            let format = opt_nonempty_str(x, "format")?.unwrap_or("").to_owned();
            let station = RadioStation {
                id: id.clone(),
                name: name.to_owned(),
                url: url.to_owned(),
                genre,
                bitrate_kbps,
                format,
            };
            let mut store = load_store(state_dir)?;
            store.stations.retain(|s| s.id != id);
            store.stations.push(station.clone());
            save_store(state_dir, &store)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "station_add",
                "station": station,
                "station_count": store.stations.len(),
            }))
        }
        "station_remove" => {
            let id = opt_nonempty_str(x, "id")?
                .ok_or("radio_podcast: station_remove requires id")?;
            let mut store = load_store(state_dir)?;
            let before = store.stations.len();
            store.stations.retain(|s| s.id != id);
            if store.stations.len() == before {
                return Err(format!("radio_podcast: station {id:?} not found"));
            }
            save_store(state_dir, &store)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "station_remove",
                "removed": id,
                "station_count": store.stations.len(),
            }))
        }
        "station_list" => {
            let store = load_store(state_dir)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "station_list",
                "station_count": store.stations.len(),
                "stations": store.stations,
            }))
        }
        "wishlist_add" => {
            let artist = opt_nonempty_str(x, "artist")?.unwrap_or("").to_owned();
            let title = opt_nonempty_str(x, "title")?.unwrap_or("").to_owned();
            let genre = opt_nonempty_str(x, "genre")?.unwrap_or("").to_owned();
            if artist.is_empty() && title.is_empty() && genre.is_empty() {
                return Err(
                    "radio_podcast: wishlist_add requires at least one of artist, title, or genre"
                        .into(),
                );
            }
            let default_label = format!("{artist}-{title}-{genre}");
            let id = opt_nonempty_str(x, "id")?
                .map(str::to_owned)
                .unwrap_or_else(|| slug_id(&default_label, "wish"));
            let max_matches = opt_u64(x, "max_matches", 1, 10_000)?.map(|n| n as u32);
            let wish = SongWish {
                id: id.clone(),
                artist,
                title,
                genre,
                enabled: opt_bool(x, "enabled", true)?,
                max_matches,
                fulfilled_count: 0,
            };
            let mut store = load_store(state_dir)?;
            store.wishlist.retain(|w| w.id != id);
            store.wishlist.push(wish.clone());
            save_store(state_dir, &store)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "wishlist_add",
                "wish": wish,
                "wishlist_count": store.wishlist.len(),
            }))
        }
        "wishlist_remove" => {
            let id = opt_nonempty_str(x, "id")?
                .ok_or("radio_podcast: wishlist_remove requires id")?;
            let mut store = load_store(state_dir)?;
            let before = store.wishlist.len();
            store.wishlist.retain(|w| w.id != id);
            if store.wishlist.len() == before {
                return Err(format!("radio_podcast: wish {id:?} not found"));
            }
            save_store(state_dir, &store)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "wishlist_remove",
                "removed": id,
                "wishlist_count": store.wishlist.len(),
            }))
        }
        "wishlist_list" => {
            let store = load_store(state_dir)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "wishlist_list",
                "wishlist_count": store.wishlist.len(),
                "wishlist": store.wishlist,
            }))
        }
        "record_station" => {
            let cfg = record_config_from(x, default_output_dir)?;
            let mut store = load_store(state_dir)?;
            let station = if let Some(id) = opt_nonempty_str(x, "id")? {
                store
                    .stations
                    .iter()
                    .find(|s| s.id == id)
                    .cloned()
                    .ok_or_else(|| format!("radio_podcast: station {id:?} not found"))?
            } else if let Some(url) = opt_nonempty_str(x, "url")? {
                let _ = ParsedUrl::parse(url)?;
                let name = opt_nonempty_str(x, "name")?.unwrap_or("Radio Station");
                RadioStation {
                    id: slug_id(name, "station"),
                    name: name.to_owned(),
                    url: url.to_owned(),
                    genre: opt_nonempty_str(x, "genre")?.unwrap_or("").to_owned(),
                    bitrate_kbps: 0,
                    format: String::new(),
                }
            } else {
                return Err("radio_podcast: record_station requires id or url".into());
            };
            let report = record_station(&station, &cfg, &mut store.wishlist)?;
            save_store(state_dir, &store)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "record_station",
                "report": report,
            }))
        }
        "record_parallel" => {
            let cfg = record_config_from(x, default_output_dir)?;
            let max_parallel = opt_u64(x, "max_parallel", 1, 256)?.map(|n| n as usize);
            let mut store = load_store(state_dir)?;
            let target_stations: Vec<RadioStation> = if let Some(arr) =
                x.get("stations").and_then(Value::as_array)
            {
                let mut list = Vec::with_capacity(arr.len());
                for item in arr {
                    if let Some(id) = item.as_str() {
                        let st = store
                            .stations
                            .iter()
                            .find(|s| s.id == id)
                            .cloned()
                            .ok_or_else(|| format!("radio_podcast: station {id:?} not found"))?;
                        list.push(st);
                    } else if let Some(obj) = item.as_object() {
                        let url = obj
                            .get("url")
                            .and_then(Value::as_str)
                            .filter(|s| !s.trim().is_empty())
                            .ok_or("radio_podcast: inline station object requires url")?;
                        let _ = ParsedUrl::parse(url)?;
                        let name = obj
                            .get("name")
                            .and_then(Value::as_str)
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or("Radio Station");
                        let id = obj
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.trim().is_empty())
                            .map(str::to_owned)
                            .unwrap_or_else(|| slug_id(name, "station"));
                        let genre = obj
                            .get("genre")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        list.push(RadioStation {
                            id,
                            name: name.to_owned(),
                            url: url.to_owned(),
                            genre,
                            bitrate_kbps: 0,
                            format: String::new(),
                        });
                    } else {
                        return Err("radio_podcast: stations entries must be station IDs or objects".into());
                    }
                }
                list
            } else {
                store.stations.clone()
            };
            let (reports, errors, workers) = record_stations_parallel(
                &target_stations,
                &cfg,
                &mut store.wishlist,
                max_parallel,
            )?;
            save_store(state_dir, &store)?;
            let total_tracks: usize = reports.iter().map(|r| r.tracks_saved.len()).sum();
            Ok(json!({
                "operation": "radio_podcast",
                "action": "record_parallel",
                "workers_used": workers,
                "stations_attempted": target_stations.len(),
                "stations_succeeded": reports.len(),
                "stations_failed": errors.len(),
                "total_tracks_saved": total_tracks,
                "reports": reports,
                "errors": errors.into_iter().map(|(id, error)| json!({"station_id": id, "error": error})).collect::<Vec<_>>(),
            }))
        }
        "podcast_subscribe" => {
            let feed_url = opt_nonempty_str(x, "feed_url")?
                .or(opt_nonempty_str(x, "url")?)
                .ok_or("radio_podcast: podcast_subscribe requires feed_url or url")?;
            let timeout = Duration::from_secs(
                opt_u64(x, "timeout_seconds", 1, 600)?.unwrap_or(DEFAULT_TIMEOUT_SECS),
            );
            let xml = fetch_feed_xml(feed_url, timeout)?;
            let mut sub = parse_podcast_feed(feed_url, &xml)?;
            if let Some(custom_id) = opt_nonempty_str(x, "id")? {
                sub.id = custom_id.to_owned();
            }
            let mut store = load_store(state_dir)?;
            if let Some(existing) = store.podcasts.iter().find(|p| p.id == sub.id) {
                sub.downloaded_guids = existing.downloaded_guids.clone();
            }
            store.podcasts.retain(|p| p.id != sub.id);
            store.podcasts.push(sub.clone());
            save_store(state_dir, &store)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "podcast_subscribe",
                "podcast": {
                    "id": sub.id,
                    "title": sub.title,
                    "author": sub.author,
                    "category": sub.category,
                    "feed_url": sub.feed_url,
                    "episode_count": sub.episodes.len(),
                },
                "podcast_count": store.podcasts.len(),
            }))
        }
        "podcast_unsubscribe" => {
            let id = opt_nonempty_str(x, "id")?
                .ok_or("radio_podcast: podcast_unsubscribe requires id")?;
            let mut store = load_store(state_dir)?;
            let before = store.podcasts.len();
            store.podcasts.retain(|p| p.id != id);
            if store.podcasts.len() == before {
                return Err(format!("radio_podcast: podcast {id:?} not found"));
            }
            save_store(state_dir, &store)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "podcast_unsubscribe",
                "removed": id,
                "podcast_count": store.podcasts.len(),
            }))
        }
        "podcast_list" => {
            let store = load_store(state_dir)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "podcast_list",
                "podcast_count": store.podcasts.len(),
                "podcasts": store.podcasts,
            }))
        }
        "podcast_refresh" => {
            let target_id = opt_nonempty_str(x, "id")?;
            let timeout = Duration::from_secs(
                opt_u64(x, "timeout_seconds", 1, 600)?.unwrap_or(DEFAULT_TIMEOUT_SECS),
            );
            let mut store = load_store(state_dir)?;
            let mut refreshed = Vec::new();
            let mut errors = Vec::new();
            for sub in &mut store.podcasts {
                if let Some(id) = target_id {
                    if sub.id != id {
                        continue;
                    }
                }
                match fetch_feed_xml(&sub.feed_url, timeout)
                    .and_then(|xml| parse_podcast_feed(&sub.feed_url, &xml))
                {
                    Ok(fresh) => {
                        let old_guids: BTreeSet<String> =
                            sub.episodes.iter().map(|e| e.guid.clone()).collect();
                        let new_episodes = fresh
                            .episodes
                            .iter()
                            .filter(|e| !old_guids.contains(&e.guid))
                            .count();
                        sub.title = fresh.title;
                        sub.author = fresh.author;
                        sub.category = fresh.category;
                        sub.description = fresh.description;
                        sub.episodes = fresh.episodes;
                        refreshed.push(json!({
                            "id": sub.id,
                            "title": sub.title,
                            "episode_count": sub.episodes.len(),
                            "new_episodes": new_episodes,
                        }));
                    }
                    Err(err) => {
                        errors.push(json!({"id": sub.id, "error": err}));
                    }
                }
            }
            if target_id.is_some() && refreshed.is_empty() && errors.is_empty() {
                return Err(format!(
                    "radio_podcast: podcast {:?} not found",
                    target_id.unwrap()
                ));
            }
            save_store(state_dir, &store)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "podcast_refresh",
                "refreshed": refreshed,
                "errors": errors,
            }))
        }
        "podcast_download" => {
            let id = opt_nonempty_str(x, "id")?
                .ok_or("radio_podcast: podcast_download requires id")?;
            let output_dir = match opt_nonempty_str(x, "output_dir")? {
                Some(p) => PathBuf::from(p),
                None => default_output_dir.to_path_buf(),
            };
            let output_format = opt_nonempty_str(x, "output_format")?
                .unwrap_or("source")
                .to_owned();
            let write_tags = opt_bool(x, "write_tags", true)?;
            let overwrite = opt_bool(x, "overwrite", false)?;
            let max_episodes = opt_u64(x, "max_episodes", 1, 10_000)?.map(|n| n as usize);
            let episode_guid = opt_nonempty_str(x, "episode_guid")?;
            let timeout = Duration::from_secs(
                opt_u64(x, "timeout_seconds", 1, 600)?.unwrap_or(DEFAULT_TIMEOUT_SECS),
            );
            let mut store = load_store(state_dir)?;
            let sub = store
                .podcasts
                .iter_mut()
                .find(|p| p.id == id)
                .ok_or_else(|| format!("radio_podcast: podcast {id:?} not found"))?;
            let episodes = download_podcast_episodes(
                sub,
                &output_dir,
                &output_format,
                write_tags,
                max_episodes,
                episode_guid,
                overwrite,
                timeout,
            )?;
            let show_title = sub.title.clone();
            save_store(state_dir, &store)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "podcast_download",
                "podcast_id": id,
                "show": show_title,
                "downloaded_count": episodes.len(),
                "episodes": episodes,
            }))
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_track_splitter::audio_codecs::PcmTrack;
    use crate::audio_track_splitter::stream::write_wav;
    use crate::audio_track_splitter::tags::parse_id3v2;
    use std::net::TcpListener;

    fn make_icy_payload(chunks: &[(&str, &[u8])], metaint: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for (title, audio) in chunks {
            let mut pos = 0usize;
            let mut emitted_meta = false;
            while pos < audio.len() {
                let end = (pos + metaint).min(audio.len());
                out.extend_from_slice(&audio[pos..end]);
                if end - pos < metaint {
                    out.resize(out.len() + (metaint - (end - pos)), 0xAA);
                }
                pos = end;
                if !emitted_meta {
                    let meta_str = format!("StreamTitle='{title}';");
                    let blocks = meta_str.len().div_ceil(16).max(1);
                    out.push(blocks as u8);
                    out.extend_from_slice(meta_str.as_bytes());
                    out.resize(out.len() + (blocks * 16 - meta_str.len()), 0);
                    emitted_meta = true;
                } else {
                    out.push(0);
                }
            }
        }
        out
    }

    fn spawn_test_server(
        routes: Vec<(String, Vec<u8>, Vec<(String, String)>)>,
        accept_count: usize,
    ) -> (u16, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            for _ in 0..accept_count {
                let Ok((mut s, _)) = listener.accept() else {
                    break;
                };
                let mut req = [0u8; 2048];
                let n = s.read(&mut req).unwrap_or(0);
                let first = String::from_utf8_lossy(&req[..n])
                    .lines()
                    .next()
                    .unwrap_or("")
                    .to_owned();
                let path = first.split_whitespace().nth(1).unwrap_or("/");
                if let Some((_, body, extra_hdrs)) = routes.iter().find(|(p, _, _)| p == path) {
                    let mut hdr = String::from("HTTP/1.1 200 OK\r\nConnection: close\r\n");
                    for (k, v) in extra_hdrs {
                        hdr.push_str(&format!("{k}: {v}\r\n"));
                    }
                    hdr.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
                    let _ = s.write_all(hdr.as_bytes());
                    let _ = s.write_all(body);
                } else {
                    let _ = s.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
            }
        });
        (port, handle)
    }

    #[test]
    fn parses_pls_m3u_and_xspf_station_playlists() {
        let pls = "[playlist]\nNumberOfEntries=2\nFile1=http://radio.example/jazz\nTitle1=Jazz FM\nFile2=http://radio.example/rock\nTitle2=Rock FM\n";
        let p = parse_station_playlist(pls);
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].name, "Jazz FM");
        assert_eq!(p[1].url, "http://radio.example/rock");

        let m3u = "#EXTM3U\n#EXTINF:-1,Ambient Wave\nhttp://radio.example/ambient.mp3\n";
        let m = parse_station_playlist(m3u);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].name, "Ambient Wave");

        let xspf = "<playlist><trackList><track><title>Classical 24</title><location>http://radio.example/classic</location></track></trackList></playlist>";
        let x = parse_station_playlist(xspf);
        assert_eq!(x.len(), 1);
        assert_eq!(x[0].name, "Classical 24");
    }

    #[test]
    fn icy_radio_splits_tracks_tags_id3v2_and_honors_wishlist_and_parallel_isolation() {
        let metaint = 512usize;
        let song_a = vec![0xFFu8; 600];
        let song_b = vec![0xEEu8; 600];
        let stream_a = make_icy_payload(
            &[
                ("Miles Davis - So What", &song_a),
                ("John Coltrane - Blue Train", &song_b),
            ],
            metaint,
        );
        let stream_b = make_icy_payload(&[("Bill Evans - Waltz for Debby", &song_a)], metaint);
        let (port, srv) = spawn_test_server(
            vec![
                (
                    "/jazz".into(),
                    stream_a,
                    vec![
                        ("Content-Type".into(), "audio/mpeg".into()),
                        ("icy-name".into(), "Blue Note Radio".into()),
                        ("icy-genre".into(), "Jazz".into()),
                        ("icy-br".into(), "320".into()),
                        ("icy-metaint".into(), metaint.to_string()),
                    ],
                ),
                (
                    "/piano".into(),
                    stream_b,
                    vec![
                        ("Content-Type".into(), "audio/mpeg".into()),
                        ("icy-name".into(), "Piano Lounge".into()),
                        ("icy-genre".into(), "Jazz".into()),
                        ("icy-br".into(), "192".into()),
                        ("icy-metaint".into(), metaint.to_string()),
                    ],
                ),
            ],
            3, // /jazz, /piano, and /missing (404)
        );

        let dir = crate::media_pipeline::scratch_dir("radio-podcast", "icy");
        let state = dir.join("state");
        let out = dir.join("out");

        // Add wish for "Coltrane" and record both healthy stations + one failing station in parallel.
        operation(
            &json!({"action": "wishlist_add", "id": "w-coltrane", "artist": "Coltrane"}),
            &state,
            &out,
        )
        .unwrap();

        let rep = operation(
            &json!({
                "action": "record_parallel",
                "output_dir": out.display().to_string(),
                "wishlist_only": true,
                "min_track_bytes": 128,
                "max_bytes": 16384,
                "stations": [
                    {"id": "st-jazz", "name": "Jazz", "url": format!("http://127.0.0.1:{port}/jazz")},
                    {"id": "st-piano", "name": "Piano", "url": format!("http://127.0.0.1:{port}/piano")},
                    {"id": "st-dead", "name": "Dead", "url": format!("http://127.0.0.1:{port}/missing")}
                ]
            }),
            &state,
            &out,
        )
        .unwrap();
        assert_eq!(rep["stations_succeeded"], 2);
        assert_eq!(rep["stations_failed"], 1);
        assert_eq!(rep["total_tracks_saved"], 1);

        let saved_path = rep["reports"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|r| r["tracks_saved"].as_array().unwrap())
            .next()
            .unwrap()["path"]
            .as_str()
            .unwrap();
        let saved_bytes = fs::read(saved_path).unwrap();
        let tags = parse_id3v2(&saved_bytes).expect("saved MP3 must carry playback-only ID3v2 tags");
        assert_eq!(tags.artist.as_deref(), Some("John Coltrane"));
        assert_eq!(tags.title.as_deref(), Some("Blue Train"));
        assert_eq!(tags.album.as_deref(), Some("Blue Note Radio"));
        assert_eq!(tags.genre.as_deref(), Some("Jazz"));

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn podcast_subscribe_refresh_incremental_download_and_transcode_work_e2e() {
        let wav_bytes = write_wav(&PcmTrack::new(22_050, 1, vec![0.25f32; 2205])).unwrap();
        let rss = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>Signal &amp; Sound</title>
    <itunes:author>Studio Host</itunes:author>
    <itunes:category text="Technology"/>
    <item>
      <guid>ep-001</guid>
      <title><![CDATA[Episode 1: Broadcast Mastering]]></title>
      <pubDate>Fri, 25 Dec 2026 12:00:00 GMT</pubDate>
      <itunes:duration>00:10:00</itunes:duration>
      <enclosure url="/audio/ep1.wav" type="audio/wav" length="4500"/>
    </item>
  </channel>
</rss>"#;
        let (port, srv) = spawn_test_server(
            vec![
                (
                    "/feed.xml".into(),
                    rss.as_bytes().to_vec(),
                    vec![("Content-Type".into(), "application/rss+xml".into())],
                ),
                (
                    "/audio/ep1.wav".into(),
                    wav_bytes,
                    vec![("Content-Type".into(), "audio/wav".into())],
                ),
            ],
            3, // subscribe + refresh + download
        );

        let dir = crate::media_pipeline::scratch_dir("radio-podcast", "rss");
        let state = dir.join("state");
        let out = dir.join("out");

        let sub = operation(
            &json!({
                "action": "podcast_subscribe",
                "id": "signal-sound",
                "feed_url": format!("http://127.0.0.1:{port}/feed.xml")
            }),
            &state,
            &out,
        )
        .unwrap();
        assert_eq!(sub["podcast"]["title"], "Signal & Sound");
        assert_eq!(sub["podcast"]["episode_count"], 1);

        let refreshed = operation(
            &json!({"action": "podcast_refresh", "id": "signal-sound"}),
            &state,
            &out,
        )
        .unwrap();
        assert_eq!(refreshed["refreshed"][0]["episode_count"], 1);

        let dl = operation(
            &json!({
                "action": "podcast_download",
                "id": "signal-sound",
                "output_dir": out.display().to_string(),
                "output_format": "flac"
            }),
            &state,
            &out,
        )
        .unwrap();
        assert_eq!(dl["downloaded_count"], 1);
        let ep_path = PathBuf::from(dl["episodes"][0]["path"].as_str().unwrap());
        assert!(ep_path.is_file());
        assert_eq!(&fs::read(&ep_path).unwrap()[..4], b"fLaC");

        // Second download without overwrite is a clean incremental no-op (0 duplicates).
        let dl2 = operation(
            &json!({
                "action": "podcast_download",
                "id": "signal-sound",
                "output_dir": out.display().to_string(),
                "output_format": "flac"
            }),
            &state,
            &out,
        )
        .unwrap();
        assert_eq!(dl2["downloaded_count"], 0);

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
