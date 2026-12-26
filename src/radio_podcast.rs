//! Internet radio (Icecast / SHOUTcast ICY) capture, wishlist recording plans,
//! and RSS 2.0 / Atom podcast subscription & episode capture in pure Rust.
//!
//! Zero external programs, zero hosted services, and zero `unsafe`: plain HTTP
//! runs over `std::net::TcpStream` and HTTPS runs over the workspace's OS-native
//! `disc_os_ffi::tls_http` transport. Transcoding and metadata tagging reuse
//! `crate::audio_track_splitter::{stream, tags}` and `crate::audio_codecs`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::audio_track_splitter::stream::{
    decode_input, detect_format, render_output, OutputFormat,
};
use crate::audio_track_splitter::tags::{prepend_id3v2, TrackTags};

type R<T> = Result<T, String>;

pub const OPERATION: &str = "radio_podcast";

pub const ACTIONS: &[&str] = &[
    "capture_radio",
    "plan_add",
    "plan_list",
    "plan_remove",
    "plan_run",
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
    "station_name",
    "output_dir",
    "output_format",
    "bitrate_kbps",
    "write_tags",
    "skip_duplicates",
    "artist_filter",
    "title_filter",
    "genre_filter",
    "max_tracks",
    "max_bytes",
    "max_duration_seconds",
    "timeout_ms",
    "plan_id",
    "name",
    "feed_url",
    "subscription_id",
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
const MAX_REDIRECTS: usize = 5;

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
    pub output_dir: String,
    #[serde(default = "default_source_format")]
    pub output_format: String,
    #[serde(default = "default_bitrate_kbps")]
    pub bitrate_kbps: u32,
    #[serde(default = "default_max_tracks")]
    pub max_tracks: usize,
    #[serde(default = "default_max_duration_seconds")]
    pub max_duration_seconds: u64,
    #[serde(default = "default_true")]
    pub skip_duplicates: bool,
    #[serde(default = "default_true")]
    pub write_tags: bool,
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
    #[serde(default)]
    pub last_refreshed_unix: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RadioPodcastCatalog {
    #[serde(default)]
    pub plans: Vec<RecordingPlan>,
    #[serde(default)]
    pub subscriptions: Vec<PodcastSubscription>,
    #[serde(default)]
    pub captured_track_keys: BTreeSet<String>,
    #[serde(default)]
    pub total_radio_tracks: u64,
    #[serde(default)]
    pub total_podcast_downloads: u64,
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
fn default_true() -> bool {
    true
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
            "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: DiscLibrary/1.0\r\nAccept: */*\r\nConnection: close\r\n",
            parsed.path, host_hdr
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

fn fetch_url_bytes(url: &str, timeout: Duration, max_bytes: usize) -> R<(Vec<u8>, BTreeMap<String, String>)> {
    if let Some(path_str) = url.strip_prefix("file://") {
        let bytes = fs::read(path_str)
            .map_err(|e| format!("Cannot read local file URL {url}: {e}"))?;
        if bytes.len() > max_bytes {
            return Err(format!("Local resource exceeds {max_bytes} byte limit"));
        }
        return Ok((bytes, BTreeMap::new()));
    }
    if !url.starts_with("http://") && !url.starts_with("https://") {
        let p = Path::new(url);
        if p.exists() {
            let bytes = fs::read(p).map_err(|e| format!("Cannot read {}: {e}", p.display()))?;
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
                headers: &[("User-Agent", "DiscLibrary/1.0"), ("Accept", "*/*")],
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
    artist_filter: String,
    title_filter: String,
    genre_filter: String,
    max_tracks: usize,
    max_bytes: usize,
    max_duration_seconds: u64,
    timeout_ms: u64,
}

fn matches_wishlist(
    station_genre: &str,
    meta: &IcyMeta,
    artist_filter: &str,
    title_filter: &str,
    genre_filter: &str,
) -> bool {
    let contains_ci = |hay: &str, needle: &str| -> bool {
        let n = needle.trim();
        if n.is_empty() {
            return true;
        }
        hay.to_ascii_lowercase().contains(&n.to_ascii_lowercase())
    };
    contains_ci(station_genre, genre_filter)
        && contains_ci(
            if meta.artist.is_empty() {
                &meta.stream_title
            } else {
                &meta.artist
            },
            artist_filter,
        )
        && contains_ci(
            if meta.title.is_empty() {
                &meta.stream_title
            } else {
                &meta.title
            },
            title_filter,
        )
}

fn capture_single_station(
    req: &RadioCaptureRequest,
    known_keys: &mut BTreeSet<String>,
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
            &req.artist_filter,
            &req.title_filter,
            &req.genre_filter,
        ) {
            skipped_tracks += 1;
            continue;
        }
        let dedup_key = format!(
            "{}::{}",
            seg.meta.artist.to_ascii_lowercase(),
            seg.meta.title.to_ascii_lowercase()
        );
        if req.skip_duplicates && !seg.meta.title.is_empty() && known_keys.contains(&dedup_key) {
            skipped_tracks += 1;
            continue;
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
            known_keys.insert(dedup_key);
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
            Ok(json!({
                "operation": OPERATION,
                "action": "status",
                "catalog_path": catalog_path,
                "plans_count": catalog.plans.len(),
                "subscriptions_count": catalog.subscriptions.len(),
                "total_radio_tracks": catalog.total_radio_tracks,
                "total_podcast_downloads": catalog.total_podcast_downloads,
                "actions": ACTIONS,
                "output_formats": OUTPUT_FORMAT_CHOICES,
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
                artist_filter: input
                    .get("artist_filter")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                title_filter: input
                    .get("title_filter")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                genre_filter: input
                    .get("genre_filter")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                max_tracks: input
                    .get("max_tracks")
                    .and_then(Value::as_u64)
                    .unwrap_or(10)
                    .max(1) as usize,
                max_bytes: input
                    .get("max_bytes")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize)
                    .unwrap_or(DEFAULT_MAX_BYTES),
                max_duration_seconds: input
                    .get("max_duration_seconds")
                    .and_then(Value::as_u64)
                    .unwrap_or(30)
                    .max(1),
                timeout_ms,
            };
            let mut catalog = load_catalog(&catalog_path)?;
            let mut keys = catalog.captured_track_keys.clone();
            let report = capture_single_station(&req, &mut keys)?;
            let written = report["tracks_written"].as_u64().unwrap_or(0);
            catalog.captured_track_keys = keys;
            catalog.total_radio_tracks = catalog.total_radio_tracks.saturating_add(written);
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "capture_radio",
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
            let mut stations: Vec<String> = Vec::new();
            if let Some(arr) = input.get("stations").and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        stations.push(s.to_owned());
                    }
                }
            }
            if let Some(u) = input.get("url").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
                if !stations.iter().any(|s| s == u) {
                    stations.push(u.to_owned());
                }
            }
            if stations.is_empty() {
                return Err("plan_add requires at least one station URL in stations or url".into());
            }
            for st in &stations {
                let _ = parse_http_url(st)?;
            }
            let mut catalog = load_catalog(&catalog_path)?;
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
                artist_filter: input.get("artist_filter").and_then(Value::as_str).unwrap_or("").to_owned(),
                title_filter: input.get("title_filter").and_then(Value::as_str).unwrap_or("").to_owned(),
                genre_filter: input.get("genre_filter").and_then(Value::as_str).unwrap_or("").to_owned(),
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
                skip_duplicates: input.get("skip_duplicates").and_then(Value::as_bool).unwrap_or(true),
                write_tags: input.get("write_tags").and_then(Value::as_bool).unwrap_or(true),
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
            let max_bytes = input
                .get("max_bytes")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(DEFAULT_MAX_BYTES);
            let shared_keys = std::sync::Mutex::new(catalog.captured_track_keys.clone());
            let mut station_results: Vec<R<Value>> = Vec::with_capacity(plan.stations.len());
            std::thread::scope(|scope| {
                let handles: Vec<_> = plan
                    .stations
                    .iter()
                    .map(|url| {
                        let req = RadioCaptureRequest {
                            url: url.clone(),
                            station_name_override: String::new(),
                            output_dir: PathBuf::from(&plan.output_dir),
                            output_format: plan.output_format.clone(),
                            bitrate_kbps: plan.bitrate_kbps,
                            write_tags: plan.write_tags,
                            skip_duplicates: plan.skip_duplicates,
                            artist_filter: plan.artist_filter.clone(),
                            title_filter: plan.title_filter.clone(),
                            genre_filter: plan.genre_filter.clone(),
                            max_tracks: plan.max_tracks,
                            max_bytes,
                            max_duration_seconds: plan.max_duration_seconds,
                            timeout_ms,
                        };
                        let keys_ref = &shared_keys;
                        scope.spawn(move || {
                            let mut local_keys = keys_ref.lock().unwrap().clone();
                            let res = capture_single_station(&req, &mut local_keys);
                            if res.is_ok() {
                                let mut guard = keys_ref.lock().unwrap();
                                for k in local_keys {
                                    guard.insert(k);
                                }
                            }
                            res
                        })
                    })
                    .collect();
                for h in handles {
                    station_results.push(
                        h.join()
                            .unwrap_or_else(|_| Err("Radio capture worker panicked".into())),
                    );
                }
            });

            let mut succeeded = Vec::new();
            let mut failed = Vec::new();
            let mut total_written = 0u64;
            for (url, res) in plan.stations.iter().zip(station_results) {
                match res {
                    Ok(report) => {
                        total_written += report["tracks_written"].as_u64().unwrap_or(0);
                        succeeded.push(report);
                    }
                    Err(err) => failed.push(json!({"url": url, "error": err})),
                }
            }
            if succeeded.is_empty() && !failed.is_empty() {
                return Err(format!(
                    "All stations in plan {plan_id:?} failed: {}",
                    failed[0]["error"].as_str().unwrap_or("unknown error")
                ));
            }
            catalog.captured_track_keys = shared_keys.into_inner().unwrap();
            catalog.total_radio_tracks = catalog.total_radio_tracks.saturating_add(total_written);
            if let Some(p) = catalog.plans.iter_mut().find(|p| p.id == plan_id) {
                p.last_run_unix = now_unix();
                p.tracks_captured = p.tracks_captured.saturating_add(total_written);
            }
            save_catalog(&catalog_path, &catalog)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "plan_run",
                "plan_id": plan_id,
                "stations_attempted": plan.stations.len(),
                "tracks_written": total_written,
                "stations": succeeded,
                "errors": failed,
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
            let sub = PodcastSubscription {
                id: id.clone(),
                feed_url: feed_url.to_owned(),
                title: parsed.title,
                author: parsed.author,
                description: parsed.description,
                output_dir,
                episodes: parsed.episodes,
                downloaded_guids: existing_downloaded,
                last_refreshed_unix: now_unix(),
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
