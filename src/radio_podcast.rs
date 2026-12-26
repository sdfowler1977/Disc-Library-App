//! Internet radio discovery, ICY metadata stream capture with automatic track
//! splitting and ad filtering, parallel multi-station recording, RSS/Atom
//! podcast feed capture, and one-shot/recurring capture scheduling.
//!
//! Implemented in owned Rust without external tools or runtime network
//! requirements. Local files, loopback HTTP streams, and live HTTP/HTTPS
//! radio/podcast endpoints all share the same deterministic path.

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub type R<T> = Result<T, String>;

pub const OPERATION: &str = "radio_podcast";

/// Default maximum bytes per capture when neither `max_bytes` nor `duration_seconds`
/// is constrained by caller (protects against unbounded runaway reads).
const DEFAULT_MAX_CAPTURE_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_TIMEOUT_MS: u64 = 10_000;
const MAX_REDIRECTS: usize = 4;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RadioStation {
    pub id: String,
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub country: String,
    #[serde(default)]
    pub language: String,
    #[serde(default)]
    pub codec: String,
    #[serde(default)]
    pub bitrate_kbps: u32,
    #[serde(default = "default_true")]
    pub icy_metadata: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastFeed {
    pub id: String,
    pub name: String,
    pub feed_url: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub language: String,
    #[serde(default = "default_true")]
    pub auto_download: bool,
    #[serde(default = "default_max_episodes")]
    pub max_episodes: u32,
    #[serde(default)]
    pub downloaded_guids: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CaptureSchedule {
    pub id: String,
    pub name: String,
    /// `"station"` or `"podcast"`.
    pub target_kind: String,
    pub target_id: String,
    /// `"once"`, `"daily"`, or `"weekly"`.
    pub mode: String,
    /// Unix epoch seconds for `"once"` schedules (or earliest start for recurring).
    #[serde(default)]
    pub start_epoch_s: u64,
    /// UTC wall-clock time `"HH:MM"` for `"daily"` and `"weekly"` schedules.
    #[serde(default)]
    pub time_of_day_utc: String,
    /// UTC weekdays (`0=Sun..=6=Sat`) for `"weekly"` schedules.
    #[serde(default)]
    pub weekdays: Vec<u8>,
    /// Recording duration cap in seconds for station captures.
    #[serde(default = "default_schedule_duration")]
    pub duration_seconds: u32,
    /// Optional per-capture byte limit (useful for deterministic bounded captures).
    #[serde(default)]
    pub max_bytes: Option<u64>,
    pub output_dir: String,
    #[serde(default = "default_format_auto")]
    pub output_format: String,
    #[serde(default = "default_true")]
    pub split_tracks: bool,
    #[serde(default)]
    pub skip_ads: bool,
    #[serde(default)]
    pub ad_keywords: Vec<String>,
    #[serde(default = "default_min_track_bytes")]
    pub min_track_bytes: usize,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub last_run_epoch_s: Option<u64>,
    #[serde(default)]
    pub runs_completed: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RadioPodcastCatalog {
    #[serde(default)]
    pub stations: Vec<RadioStation>,
    #[serde(default)]
    pub podcasts: Vec<PodcastFeed>,
    #[serde(default)]
    pub schedules: Vec<CaptureSchedule>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastEpisode {
    pub title: String,
    pub guid: String,
    pub enclosure_url: String,
    pub mime_type: String,
    pub length_bytes: Option<u64>,
    pub pub_date: String,
    pub duration: String,
    pub description: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParsedPodcastFeed {
    pub title: String,
    pub description: String,
    pub language: String,
    pub episodes: Vec<PodcastEpisode>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecordedTrack {
    pub index: usize,
    pub path: String,
    pub title: String,
    pub artist: String,
    pub bytes: usize,
    pub skipped: bool,
    pub skip_reason: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StationCaptureReceipt {
    pub ok: bool,
    pub station_id: String,
    pub url: String,
    pub icy_name: Option<String>,
    pub icy_genre: Option<String>,
    pub icy_bitrate_kbps: Option<u32>,
    pub icy_metaint: Option<usize>,
    pub content_type: Option<String>,
    pub output_format: String,
    pub bytes_captured: usize,
    pub tracks_written: Vec<RecordedTrack>,
    pub tracks_skipped: Vec<RecordedTrack>,
    pub icy_titles_seen: Vec<String>,
    pub elapsed_ms: u64,
    pub error: Option<String>,
}

fn default_true() -> bool {
    true
}
fn default_max_episodes() -> u32 {
    5
}
fn default_schedule_duration() -> u32 {
    300
}
fn default_format_auto() -> String {
    "auto".into()
}
fn default_min_track_bytes() -> usize {
    128
}

fn now_epoch_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn default_store_path() -> PathBuf {
    if let Some(dir) = std::env::var_os("DISC_LIBRARY_DATA") {
        if !dir.is_empty() {
            return PathBuf::from(dir).join("radio-podcast.json");
        }
    }
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        if !home.is_empty() {
            return PathBuf::from(home)
                .join(".disc-library")
                .join("radio-podcast.json");
        }
    }
    std::env::temp_dir().join("disc-library-radio-podcast.json")
}

fn store_path_from(obj: &Map<String, Value>) -> R<PathBuf> {
    if let Some(v) = obj.get("store_path") {
        let s = v
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("radio_podcast.store_path must be a nonblank path")?;
        return Ok(PathBuf::from(s));
    }
    Ok(default_store_path())
}

fn load_catalog(path: &Path) -> R<RadioPodcastCatalog> {
    match fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text)
            .map_err(|e| format!("Invalid radio/podcast catalog {}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(RadioPodcastCatalog::default()),
        Err(e) => Err(format!("Cannot read catalog {}: {e}", path.display())),
    }
}

fn save_catalog(path: &Path, catalog: &RadioPodcastCatalog) -> R<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create catalog folder {}: {e}", parent.display()))?;
        }
    }
    let bytes = serde_json::to_vec_pretty(catalog).map_err(|e| e.to_string())?;
    let mut nonce = [0u8; 8];
    getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
    let tmp = path.with_file_name(format!(
        ".radio-podcast-{:016x}.tmp",
        u64::from_ne_bytes(nonce)
    ));
    {
        let mut f = File::create_new(&tmp)
            .map_err(|e| format!("Cannot stage catalog {}: {e}", tmp.display()))?;
        f.write_all(&bytes)
            .and_then(|_| f.sync_all())
            .map_err(|e| format!("Cannot write catalog {}: {e}", tmp.display()))?;
    }
    #[cfg(windows)]
    {
        if path.exists() {
            let _ = fs::remove_file(path);
        }
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Cannot commit catalog {}: {e}", path.display())
    })
}

fn validate_id(raw: &str, kind: &str) -> R<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 96 {
        return Err(format!("{kind} id must be 1..=96 characters"));
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(format!(
            "{kind} id {trimmed:?} may contain ASCII letters, digits, '-', '_', and '.' only"
        ));
    }
    Ok(trimmed.to_owned())
}

fn validate_url_or_path(raw: &str, label: &str) -> R<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{label} must not be blank"));
    }
    if trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("file://")
        || Path::new(trimmed).exists()
        || Path::new(trimmed).is_absolute()
    {
        Ok(trimmed.to_owned())
    } else {
        Err(format!(
            "{label} {trimmed:?} must be an http://, https://, file:// URL, or local path"
        ))
    }
}

fn sanitize_filename(name: &str, fallback: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '_' | '.' | '(' | ')') {
                c
            } else {
                '_'
            }
        })
        .collect::<String>()
        .trim()
        .trim_matches('.')
        .chars()
        .take(96)
        .collect();
    if cleaned.is_empty() {
        fallback.to_owned()
    } else {
        cleaned
    }
}

fn create_exclusive_file(dir: &Path, stem: &str, ext: &str) -> R<(PathBuf, File)> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("Cannot create output folder {}: {e}", dir.display()))?;
    let clean_stem = sanitize_filename(stem, "capture");
    let clean_ext = ext.trim_start_matches('.').to_ascii_lowercase();
    let clean_ext = if clean_ext.is_empty() { "bin" } else { clean_ext.as_str() };
    for n in 0u32..10_000 {
        let candidate = if n == 0 {
            dir.join(format!("{clean_stem}.{clean_ext}"))
        } else {
            dir.join(format!("{clean_stem}-{n}.{clean_ext}"))
        };
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "Cannot create exclusive output {}: {e}",
                    candidate.display()
                ));
            }
        }
    }
    Err(format!(
        "Exhausted unique filenames for {clean_stem}.{clean_ext} in {}",
        dir.display()
    ))
}

// ---------------------------------------------------------------------------
// Pure-Rust HTTP/HTTPS/file stream reader + Icecast/Shoutcast ICY demuxer
// ---------------------------------------------------------------------------

struct StreamMeta {
    icy_name: Option<String>,
    icy_genre: Option<String>,
    icy_bitrate_kbps: Option<u32>,
    icy_metaint: Option<usize>,
    content_type: Option<String>,
    chunked: bool,
}

enum ByteSource {
    Http {
        reader: BufReader<TcpStream>,
        chunked: bool,
        chunk_remaining: usize,
        chunk_eof: bool,
    },
    Memory {
        data: Vec<u8>,
        pos: usize,
    },
}

impl ByteSource {
    fn read_some(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            ByteSource::Memory { data, pos } => {
                if *pos >= data.len() {
                    return Ok(0);
                }
                let n = (data.len() - *pos).min(buf.len());
                buf[..n].copy_from_slice(&data[*pos..*pos + n]);
                *pos += n;
                Ok(n)
            }
            ByteSource::Http {
                reader,
                chunked,
                chunk_remaining,
                chunk_eof,
            } => {
                if !*chunked {
                    return reader.read(buf);
                }
                if *chunk_eof {
                    return Ok(0);
                }
                if *chunk_remaining == 0 {
                    let mut size_line = String::new();
                    let read = reader.read_line(&mut size_line)?;
                    if read == 0 {
                        *chunk_eof = true;
                        return Ok(0);
                    }
                    let hex = size_line.split(';').next().unwrap_or("").trim();
                    let len = usize::from_str_radix(hex, 16).map_err(|_| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "Malformed HTTP chunk length",
                        )
                    })?;
                    if len == 0 {
                        *chunk_eof = true;
                        return Ok(0);
                    }
                    *chunk_remaining = len;
                }
                let take = buf.len().min(*chunk_remaining);
                let n = reader.read(&mut buf[..take])?;
                *chunk_remaining -= n;
                if *chunk_remaining == 0 {
                    let mut crlf = [0u8; 2];
                    let _ = reader.read_exact(&mut crlf);
                }
                Ok(n)
            }
        }
    }
}

fn parse_http_url(url: &str) -> R<(bool, String, u16, String)> {
    let (https, rest) = if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else {
        return Err(format!("Unsupported URL scheme in {url:?}"));
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err(format!("Missing host in URL {url:?}"));
    }
    let default_port = if https { 443 } else { 80 };
    let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let end = after_bracket
            .find(']')
            .ok_or_else(|| format!("Malformed IPv6 host in {url:?}"))?;
        let h = &after_bracket[..end];
        let rem = &after_bracket[end + 1..];
        let p = if let Some(ps) = rem.strip_prefix(':') {
            ps.parse::<u16>()
                .map_err(|_| format!("Invalid port in {url:?}"))?
        } else {
            default_port
        };
        (h.to_owned(), p)
    } else if let Some((h, ps)) = authority.rsplit_once(':') {
        let p = ps
            .parse::<u16>()
            .map_err(|_| format!("Invalid port in {url:?}"))?;
        (h.to_owned(), p)
    } else {
        (authority.to_owned(), default_port)
    };
    Ok((https, host, port, path.to_owned()))
}

fn open_stream_source(
    url: &str,
    request_icy: bool,
    timeout_ms: u64,
    max_bytes_hint: usize,
) -> R<(StreamMeta, ByteSource)> {
    let mut current = url.to_owned();
    for _ in 0..=MAX_REDIRECTS {
        if let Some(file_path) = current.strip_prefix("file://") {
            let p = Path::new(file_path);
            let data = fs::read(p)
                .map_err(|e| format!("Cannot open local stream {}: {e}", p.display()))?;
            return Ok((
                StreamMeta {
                    icy_name: p.file_stem().map(|s| s.to_string_lossy().into_owned()),
                    icy_genre: None,
                    icy_bitrate_kbps: None,
                    icy_metaint: None,
                    content_type: guess_content_type_from_path(p),
                    chunked: false,
                },
                ByteSource::Memory { data, pos: 0 },
            ));
        }
        if !current.starts_with("http://") && !current.starts_with("https://") {
            let p = Path::new(&current);
            let data = fs::read(p)
                .map_err(|e| format!("Cannot open local source {}: {e}", p.display()))?;
            return Ok((
                StreamMeta {
                    icy_name: p.file_stem().map(|s| s.to_string_lossy().into_owned()),
                    icy_genre: None,
                    icy_bitrate_kbps: None,
                    icy_metaint: None,
                    content_type: guess_content_type_from_path(p),
                    chunked: false,
                },
                ByteSource::Memory { data, pos: 0 },
            ));
        }
        let (https, host, port, path) = parse_http_url(&current)?;
        if https {
            if !disc_os_ffi::tls_http::available() {
                return Err("HTTPS transport is unavailable on this host".into());
            }
            let icy_headers: &[(&str, &str)] = if request_icy {
                &[("Icy-MetaData", "1")]
            } else {
                &[]
            };
            let timeout = Duration::from_millis(timeout_ms.max(1000));
            let resp = disc_os_ffi::tls_http::send(&disc_os_ffi::tls_http::Request {
                verb: "GET",
                host: &host,
                port,
                path: &path,
                headers: icy_headers,
                body: &[],
                connect_timeout: timeout,
                timeout,
                max_reply: max_bytes_hint.max(1024 * 1024),
            })
            .map_err(|e| format!("HTTPS stream request failed for {current}: {e}"))?;
            if matches!(resp.code, 301 | 302 | 303 | 307 | 308) {
                if let Some(next) = resp.header("location") {
                    current = next.to_owned();
                    continue;
                }
            }
            if !(200..300).contains(&resp.code) {
                return Err(format!("HTTPS endpoint {current} returned HTTP {}", resp.code));
            }
            return Ok((
                StreamMeta {
                    icy_name: resp.header("icy-name").map(str::to_owned),
                    icy_genre: resp.header("icy-genre").map(str::to_owned),
                    icy_bitrate_kbps: resp
                        .header("icy-br")
                        .and_then(|v| v.trim().parse::<u32>().ok()),
                    icy_metaint: resp
                        .header("icy-metaint")
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .filter(|&n| n > 0),
                    content_type: resp
                        .header("content-type")
                        .map(str::to_owned)
                        .or_else(|| guess_content_type_from_path(Path::new(&path))),
                    chunked: false,
                },
                ByteSource::Memory {
                    data: resp.body,
                    pos: 0,
                },
            ));
        }

        let addr = (host.as_str(), port)
            .to_socket_addrs()
            .map_err(|e| format!("Cannot resolve {host}:{port}: {e}"))?
            .next()
            .ok_or_else(|| format!("No socket address resolved for {host}:{port}"))?;
        let timeout = Duration::from_millis(timeout_ms.max(500));
        let mut stream = TcpStream::connect_timeout(&addr, timeout)
            .map_err(|e| format!("Cannot connect to {current}: {e}"))?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        let icy_hdr = if request_icy {
            "Icy-MetaData: 1\r\n"
        } else {
            ""
        };
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUser-Agent: DiscLibrary/Stream\r\nAccept: */*\r\nConnection: close\r\n{icy_hdr}\r\n"
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("Failed sending HTTP request to {current}: {e}"))?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        let n = reader
            .read_line(&mut status_line)
            .map_err(|e| format!("Failed reading HTTP status from {current}: {e}"))?;
        if n == 0 {
            return Err(format!("Empty HTTP response from {current}"));
        }
        let status_code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| format!("Malformed HTTP/ICY status line from {current}: {status_line:?}"))?;

        let mut meta = StreamMeta {
            icy_name: None,
            icy_genre: None,
            icy_bitrate_kbps: None,
            icy_metaint: None,
            content_type: None,
            chunked: false,
        };
        let mut location: Option<String> = None;
        loop {
            let mut line = String::new();
            let read = reader
                .read_line(&mut line)
                .map_err(|e| format!("Failed reading HTTP headers from {current}: {e}"))?;
            if read == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                match key.as_str() {
                    "location" => location = Some(val.to_owned()),
                    "content-type" => meta.content_type = Some(val.to_owned()),
                    "transfer-encoding" if val.to_ascii_lowercase().contains("chunked") => {
                        meta.chunked = true;
                    }
                    "icy-name" if !val.is_empty() => meta.icy_name = Some(val.to_owned()),
                    "icy-genre" if !val.is_empty() => meta.icy_genre = Some(val.to_owned()),
                    "icy-br" => meta.icy_bitrate_kbps = val.parse::<u32>().ok(),
                    "icy-metaint" => {
                        meta.icy_metaint = val.parse::<usize>().ok().filter(|&n| n > 0);
                    }
                    _ => {}
                }
            }
        }
        if matches!(status_code, 301 | 302 | 303 | 307 | 308) {
            if let Some(next) = location {
                current = next;
                continue;
            }
        }
        if !(200..300).contains(&status_code) {
            return Err(format!("Stream endpoint {current} returned HTTP {status_code}"));
        }
        let chunked = meta.chunked;
        return Ok((
            meta,
            ByteSource::Http {
                reader,
                chunked,
                chunk_remaining: 0,
                chunk_eof: false,
            },
        ));
    }
    Err(format!("Too many HTTP redirects while opening {url}"))
}

fn fetch_all_bytes(url: &str, timeout_ms: u64, max_bytes: usize) -> R<(StreamMeta, Vec<u8>)> {
    let (meta, mut src) = open_stream_source(url, false, timeout_ms, max_bytes)?;
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        match src.read_some(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let remaining = max_bytes.saturating_sub(out.len());
                if remaining == 0 {
                    break;
                }
                let take = n.min(remaining);
                out.extend_from_slice(&buf[..take]);
                if out.len() >= max_bytes {
                    break;
                }
            }
            Err(e) if matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock) => {
                if !out.is_empty() {
                    break;
                }
                return Err(format!("Timed out reading {url}: {e}"));
            }
            Err(e) => return Err(format!("Read error from {url}: {e}")),
        }
    }
    Ok((meta, out))
}

fn guess_content_type_from_path(path: &Path) -> Option<String> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    Some(
        match ext.as_str() {
            "mp3" => "audio/mpeg",
            "aac" | "m4a" => "audio/aac",
            "ogg" | "oga" => "audio/ogg",
            "opus" => "audio/opus",
            "flac" => "audio/flac",
            "wav" => "audio/wav",
            "xml" | "rss" => "application/rss+xml",
            _ => return None,
        }
        .to_owned(),
    )
}

fn extension_for_stream(requested_format: &str, content_type: Option<&str>, url: &str) -> String {
    let req = requested_format.trim().to_ascii_lowercase();
    if !req.is_empty() && req != "auto" {
        return match req.as_str() {
            "mp3" | "aac" | "m4a" | "ogg" | "opus" | "flac" | "wav" | "raw" => req,
            _ => "mp3".into(),
        };
    }
    if let Some(ct) = content_type {
        let low = ct.to_ascii_lowercase();
        if low.contains("mpeg") || low.contains("mp3") {
            return "mp3".into();
        }
        if low.contains("aac") || low.contains("mp4") {
            return "aac".into();
        }
        if low.contains("flac") {
            return "flac".into();
        }
        if low.contains("opus") {
            return "opus".into();
        }
        if low.contains("ogg") {
            return "ogg".into();
        }
        if low.contains("wav") || low.contains("wave") {
            return "wav".into();
        }
    }
    let clean_url = url.split('?').next().unwrap_or(url);
    if let Some(ext) = Path::new(clean_url).extension().and_then(|e| e.to_str()) {
        let low = ext.to_ascii_lowercase();
        if matches!(low.as_str(), "mp3" | "aac" | "m4a" | "ogg" | "opus" | "flac" | "wav") {
            return low;
        }
    }
    "mp3".into()
}

/// Parse an Icecast/Shoutcast `StreamTitle='Artist - Title';` metadata block.
pub fn parse_icy_stream_title(block: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(block);
    let key = "StreamTitle='";
    let start = text.find(key)? + key.len();
    let rest = &text[start..];
    let end = rest.find("';").or_else(|| rest.find('\''))?;
    let title = rest[..end].trim();
    if title.is_empty() {
        None
    } else {
        Some(title.to_owned())
    }
}

fn split_artist_title(stream_title: &str) -> (String, String) {
    if let Some((artist, title)) = stream_title.split_once(" - ") {
        (artist.trim().to_owned(), title.trim().to_owned())
    } else {
        (String::new(), stream_title.trim().to_owned())
    }
}

/// Build a playback-only ID3v2.3 header containing only TIT2 (title) and TPE1
/// (artist), with zero tool/encoder provenance frames.
fn build_playback_id3v2_tag(artist: &str, title: &str) -> Vec<u8> {
    let mut frames = Vec::new();
    let mut push_text = |id: &[u8; 4], val: &str| {
        if val.is_empty() {
            return;
        }
        let mut payload = Vec::with_capacity(1 + val.len());
        payload.push(3); // UTF-8 encoding
        payload.extend_from_slice(val.as_bytes());
        frames.extend_from_slice(id);
        frames.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        frames.extend_from_slice(&[0, 0]);
        frames.extend_from_slice(&payload);
    };
    push_text(b"TIT2", title);
    push_text(b"TPE1", artist);
    if frames.is_empty() {
        return Vec::new();
    }
    let sz = frames.len() as u32;
    let syncsafe = [
        ((sz >> 21) & 0x7F) as u8,
        ((sz >> 14) & 0x7F) as u8,
        ((sz >> 7) & 0x7F) as u8,
        (sz & 0x7F) as u8,
    ];
    let mut tag = Vec::with_capacity(10 + frames.len());
    tag.extend_from_slice(b"ID3");
    tag.extend_from_slice(&[3, 0, 0]);
    tag.extend_from_slice(&syncsafe);
    tag.extend_from_slice(&frames);
    tag
}

struct CaptureParams {
    station_id: String,
    url: String,
    output_dir: PathBuf,
    output_format: String,
    duration_seconds: u32,
    max_bytes: usize,
    timeout_ms: u64,
    split_tracks: bool,
    skip_ads: bool,
    ad_keywords: Vec<String>,
    min_track_bytes: usize,
    icy_metadata: bool,
}

fn should_skip_track(
    title: &str,
    bytes: usize,
    skip_ads: bool,
    ad_keywords: &[String],
    min_track_bytes: usize,
) -> Option<String> {
    if !skip_ads {
        return None;
    }
    if bytes < min_track_bytes {
        return Some(format!(
            "Segment shorter than min_track_bytes ({bytes} < {min_track_bytes})"
        ));
    }
    let low = title.to_ascii_lowercase();
    let defaults = ["commercial", "advertisement", "ad break", "sponsor", "station id"];
    for kw in defaults.iter().copied().chain(ad_keywords.iter().map(String::as_str)) {
        let kw_low = kw.trim().to_ascii_lowercase();
        if !kw_low.is_empty() && low.contains(&kw_low) {
            return Some(format!("Matched ad/jingle filter keyword {kw:?}"));
        }
    }
    None
}

fn flush_segment(
    dir: &Path,
    station_id: &str,
    ext: &str,
    index: usize,
    stream_title: &str,
    audio: &[u8],
    skip_ads: bool,
    ad_keywords: &[String],
    min_track_bytes: usize,
    written: &mut Vec<RecordedTrack>,
    skipped: &mut Vec<RecordedTrack>,
) -> R<()> {
    if audio.is_empty() {
        return Ok(());
    }
    let (artist, title) = if stream_title.is_empty() {
        (String::new(), format!("{station_id}-segment-{index:02}"))
    } else {
        split_artist_title(stream_title)
    };
    if let Some(reason) = should_skip_track(
        stream_title,
        audio.len(),
        skip_ads,
        ad_keywords,
        min_track_bytes,
    ) {
        skipped.push(RecordedTrack {
            index,
            path: String::new(),
            title,
            artist,
            bytes: audio.len(),
            skipped: true,
            skip_reason: Some(reason),
        });
        return Ok(());
    }
    let stem = if !artist.is_empty() {
        format!("{index:02} - {artist} - {title}")
    } else if !title.is_empty() {
        format!("{index:02} - {title}")
    } else {
        format!("{station_id}-{index:02}")
    };
    let (path, mut file) = create_exclusive_file(dir, &stem, ext)?;
    let mut written_bytes = 0usize;
    if ext == "mp3" && !stream_title.is_empty() && !audio.starts_with(b"ID3") {
        let tag = build_playback_id3v2_tag(&artist, &title);
        if !tag.is_empty() {
            file.write_all(&tag)
                .map_err(|e| format!("Cannot write track tags to {}: {e}", path.display()))?;
            written_bytes += tag.len();
        }
    }
    file.write_all(audio)
        .and_then(|_| file.sync_all())
        .map_err(|e| format!("Cannot write captured audio to {}: {e}", path.display()))?;
    written_bytes += audio.len();
    written.push(RecordedTrack {
        index,
        path: path.to_string_lossy().into_owned(),
        title,
        artist,
        bytes: written_bytes,
        skipped: false,
        skip_reason: None,
    });
    Ok(())
}

fn capture_station_once(params: &CaptureParams) -> StationCaptureReceipt {
    let started = Instant::now();
    let run = || -> R<StationCaptureReceipt> {
        let (meta, mut src) = open_stream_source(
            &params.url,
            params.icy_metadata,
            params.timeout_ms,
            params.max_bytes,
        )?;
        let ext = extension_for_stream(
            &params.output_format,
            meta.content_type.as_deref(),
            &params.url,
        );
        let deadline = (params.duration_seconds > 0)
            .then(|| started + Duration::from_secs(u64::from(params.duration_seconds)));
        let metaint = meta.icy_metaint;
        let mut bytes_until_meta = metaint.unwrap_or(usize::MAX);
        let mut reading_meta_len = false;
        let mut meta_bytes_left = 0usize;
        let mut meta_buf = Vec::new();

        let mut total_audio_bytes = 0usize;
        let mut cur_audio = Vec::new();
        let mut cur_title = String::new();
        let mut icy_titles_seen = Vec::new();
        let mut tracks_written = Vec::new();
        let mut tracks_skipped = Vec::new();
        let mut next_index = 1usize;

        let mut chunk = [0u8; 4096];
        loop {
            if let Some(dl) = deadline {
                if Instant::now() >= dl {
                    break;
                }
            }
            if total_audio_bytes >= params.max_bytes {
                break;
            }
            let n = match src.read_some(&mut chunk) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                    ) =>
                {
                    if total_audio_bytes > 0 {
                        break;
                    }
                    return Err(format!("Timed out capturing {}: {e}", params.url));
                }
                Err(e) => return Err(format!("Stream read error on {}: {e}", params.url)),
            };

            let mut pos = 0usize;
            while pos < n && total_audio_bytes < params.max_bytes {
                if reading_meta_len {
                    meta_bytes_left = usize::from(chunk[pos]) * 16;
                    meta_buf.clear();
                    reading_meta_len = false;
                    pos += 1;
                    if meta_bytes_left == 0 {
                        bytes_until_meta = metaint.unwrap_or(usize::MAX);
                    }
                    continue;
                }
                if meta_bytes_left > 0 {
                    let take = (n - pos).min(meta_bytes_left);
                    meta_buf.extend_from_slice(&chunk[pos..pos + take]);
                    pos += take;
                    meta_bytes_left -= take;
                    if meta_bytes_left == 0 {
                        if let Some(new_title) = parse_icy_stream_title(&meta_buf) {
                            if icy_titles_seen.last().map(String::as_str) != Some(new_title.as_str())
                            {
                                icy_titles_seen.push(new_title.clone());
                            }
                            if params.split_tracks && !cur_audio.is_empty() && new_title != cur_title
                            {
                                flush_segment(
                                    &params.output_dir,
                                    &params.station_id,
                                    &ext,
                                    next_index,
                                    &cur_title,
                                    &cur_audio,
                                    params.skip_ads,
                                    &params.ad_keywords,
                                    params.min_track_bytes,
                                    &mut tracks_written,
                                    &mut tracks_skipped,
                                )?;
                                next_index += 1;
                                cur_audio.clear();
                            }
                            cur_title = new_title;
                        }
                        bytes_until_meta = metaint.unwrap_or(usize::MAX);
                    }
                    continue;
                }
                let budget_left = params.max_bytes - total_audio_bytes;
                let take = (n - pos).min(bytes_until_meta).min(budget_left);
                cur_audio.extend_from_slice(&chunk[pos..pos + take]);
                total_audio_bytes += take;
                pos += take;
                if metaint.is_some() {
                    bytes_until_meta -= take;
                    if bytes_until_meta == 0 {
                        reading_meta_len = true;
                    }
                }
            }
        }

        if total_audio_bytes == 0 {
            return Err(format!("Stream {} yielded zero audio bytes", params.url));
        }
        flush_segment(
            &params.output_dir,
            &params.station_id,
            &ext,
            next_index,
            &cur_title,
            &cur_audio,
            params.skip_ads,
            &params.ad_keywords,
            params.min_track_bytes,
            &mut tracks_written,
            &mut tracks_skipped,
        )?;
        Ok(StationCaptureReceipt {
            ok: true,
            station_id: params.station_id.clone(),
            url: params.url.clone(),
            icy_name: meta.icy_name,
            icy_genre: meta.icy_genre,
            icy_bitrate_kbps: meta.icy_bitrate_kbps,
            icy_metaint: meta.icy_metaint,
            content_type: meta.content_type,
            output_format: ext,
            bytes_captured: total_audio_bytes,
            tracks_written,
            tracks_skipped,
            icy_titles_seen,
            elapsed_ms: started.elapsed().as_millis() as u64,
            error: None,
        })
    };

    match run() {
        Ok(receipt) => receipt,
        Err(err) => StationCaptureReceipt {
            ok: false,
            station_id: params.station_id.clone(),
            url: params.url.clone(),
            icy_name: None,
            icy_genre: None,
            icy_bitrate_kbps: None,
            icy_metaint: None,
            content_type: None,
            output_format: params.output_format.clone(),
            bytes_captured: 0,
            tracks_written: Vec::new(),
            tracks_skipped: Vec::new(),
            icy_titles_seen: Vec::new(),
            elapsed_ms: started.elapsed().as_millis() as u64,
            error: Some(err),
        },
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust M3U / PLS station playlist importer
// ---------------------------------------------------------------------------

pub fn parse_station_playlist(text: &str) -> Vec<RadioStation> {
    let mut out = Vec::new();
    let trimmed = text.trim();
    if trimmed.starts_with('[') && trimmed.to_ascii_lowercase().contains("[playlist]") {
        let mut urls = std::collections::BTreeMap::<usize, String>::new();
        let mut titles = std::collections::BTreeMap::<usize, String>::new();
        for line in trimmed.lines() {
            let line = line.trim();
            if let Some((k, v)) = line.split_once('=') {
                let kl = k.trim().to_ascii_lowercase();
                if let Some(num) = kl.strip_prefix("file").and_then(|s| s.parse::<usize>().ok()) {
                    urls.insert(num, v.trim().to_owned());
                } else if let Some(num) = kl.strip_prefix("title").and_then(|s| s.parse::<usize>().ok()) {
                    titles.insert(num, v.trim().to_owned());
                }
            }
        }
        for (idx, url) in urls {
            let name = titles
                .remove(&idx)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Station {idx}"));
            let id = sanitize_filename(&name, &format!("station-{idx}"))
                .to_ascii_lowercase()
                .replace(' ', "-");
            out.push(RadioStation {
                id,
                name,
                url,
                genre: String::new(),
                country: String::new(),
                language: String::new(),
                codec: String::new(),
                bitrate_kbps: 0,
                icy_metadata: true,
            });
        }
        return out;
    }

    // M3U / EXTM3U format
    let mut pending_title: Option<String> = None;
    let mut seq = 1usize;
    for raw in trimmed.lines() {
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
        let name = pending_title
            .take()
            .unwrap_or_else(|| format!("Station {seq}"));
        let id = sanitize_filename(&name, &format!("station-{seq}"))
            .to_ascii_lowercase()
            .replace(' ', "-");
        out.push(RadioStation {
            id,
            name,
            url: line.to_owned(),
            genre: String::new(),
            country: String::new(),
            language: String::new(),
            codec: String::new(),
            bitrate_kbps: 0,
            icy_metadata: true,
        });
        seq += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Pure-Rust RSS 2.0 & Atom XML podcast feed parser
// ---------------------------------------------------------------------------

fn unescape_xml(raw: &str) -> String {
    let stripped = if let Some(inner) = raw.trim().strip_prefix("<![CDATA[") {
        inner.strip_suffix("]]>").unwrap_or(inner)
    } else {
        raw
    };
    let mut out = String::with_capacity(stripped.len());
    let mut i = 0usize;
    let bytes = stripped.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(semi) = stripped[i..].find(';') {
                let ent = &stripped[i + 1..i + semi];
                let decoded = match ent {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    s if s.starts_with("#x") || s.starts_with("#X") => {
                        u32::from_str_radix(&s[2..], 16).ok().and_then(char::from_u32)
                    }
                    s if s.starts_with('#') => s[1..].parse::<u32>().ok().and_then(char::from_u32),
                    _ => None,
                };
                if let Some(ch) = decoded {
                    out.push(ch);
                    i += semi + 1;
                    continue;
                }
            }
        }
        let ch = stripped[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out.trim().to_owned()
}

fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut pos = 0usize;
    while let Some(rel) = xml[pos..].find(&open) {
        let start = pos + rel;
        let after = start + open.len();
        let next = xml.as_bytes().get(after).copied();
        if !matches!(next, Some(b'>' | b' ' | b'\t' | b'\r' | b'\n' | b'/')) {
            pos = after;
            continue;
        }
        let gt = xml[after..].find('>')? + after;
        if xml.as_bytes().get(gt.saturating_sub(1)) == Some(&b'/') {
            return Some(String::new());
        }
        let content_start = gt + 1;
        let end = xml[content_start..].find(&close)? + content_start;
        return Some(unescape_xml(&xml[content_start..end]));
    }
    None
}

fn extract_xml_blocks<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = xml[pos..].find(&open) {
        let start = pos + rel;
        let after = start + open.len();
        let next = xml.as_bytes().get(after).copied();
        if !matches!(next, Some(b'>' | b' ' | b'\t' | b'\r' | b'\n')) {
            pos = after;
            continue;
        }
        let Some(gt_rel) = xml[after..].find('>') else {
            break;
        };
        let content_start = after + gt_rel + 1;
        let Some(end_rel) = xml[content_start..].find(&close) else {
            break;
        };
        let content_end = content_start + end_rel;
        blocks.push(&xml[content_start..content_end]);
        pos = content_end + close.len();
    }
    blocks
}

fn extract_xml_attr(tag_text: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{attr}={quote}");
        if let Some(pos) = tag_text.find(&needle) {
            let val_start = pos + needle.len();
            if let Some(end) = tag_text[val_start..].find(quote) {
                return Some(unescape_xml(&tag_text[val_start..val_start + end]));
            }
        }
    }
    None
}

fn extract_enclosure(item_xml: &str) -> Option<(String, String, Option<u64>)> {
    if let Some(pos) = item_xml.find("<enclosure") {
        let end = item_xml[pos..].find('>')? + pos;
        let tag = &item_xml[pos..=end];
        let url = extract_xml_attr(tag, "url")?;
        let mime = extract_xml_attr(tag, "type").unwrap_or_else(|| "audio/mpeg".into());
        let length = extract_xml_attr(tag, "length").and_then(|s| s.parse::<u64>().ok());
        return Some((url, mime, length));
    }
    // Atom `<link rel="enclosure" href="..." type="..." length="..."/>`
    let mut pos = 0usize;
    while let Some(rel) = item_xml[pos..].find("<link") {
        let start = pos + rel;
        let Some(end_rel) = item_xml[start..].find('>') else {
            break;
        };
        let tag = &item_xml[start..=start + end_rel];
        if extract_xml_attr(tag, "rel").as_deref() == Some("enclosure") {
            if let Some(href) = extract_xml_attr(tag, "href") {
                let mime = extract_xml_attr(tag, "type").unwrap_or_else(|| "audio/mpeg".into());
                let length = extract_xml_attr(tag, "length").and_then(|s| s.parse::<u64>().ok());
                return Some((href, mime, length));
            }
        }
        pos = start + end_rel + 1;
    }
    None
}

/// Parse an RSS 2.0 or Atom XML podcast feed into channel metadata and episodes.
pub fn parse_podcast_feed_xml(xml: &str) -> R<ParsedPodcastFeed> {
    let is_rss = xml.contains("<item") && (xml.contains("<channel") || xml.contains("<rss"));
    let is_atom = xml.contains("<feed") && xml.contains("<entry");
    if !is_rss && !is_atom {
        return Err("Document is neither a valid RSS 2.0 nor Atom podcast feed".into());
    }
    let header_end = xml
        .find(if is_rss { "<item" } else { "<entry" })
        .unwrap_or(xml.len());
    let header = &xml[..header_end];
    let title = extract_xml_tag(header, "title").unwrap_or_else(|| "Untitled Podcast".into());
    let description = extract_xml_tag(header, "description")
        .or_else(|| extract_xml_tag(header, "subtitle"))
        .unwrap_or_default();
    let language = extract_xml_tag(header, "language").unwrap_or_default();

    let blocks = extract_xml_blocks(xml, if is_rss { "item" } else { "entry" });
    let mut episodes = Vec::new();
    for (idx, block) in blocks.into_iter().enumerate() {
        let Some((enclosure_url, mime_type, length_bytes)) = extract_enclosure(block) else {
            continue;
        };
        let ep_title =
            extract_xml_tag(block, "title").unwrap_or_else(|| format!("Episode {}", idx + 1));
        let guid = extract_xml_tag(block, "guid")
            .or_else(|| extract_xml_tag(block, "id"))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| enclosure_url.clone());
        let pub_date = extract_xml_tag(block, "pubDate")
            .or_else(|| extract_xml_tag(block, "published"))
            .or_else(|| extract_xml_tag(block, "updated"))
            .unwrap_or_default();
        let duration = extract_xml_tag(block, "itunes:duration").unwrap_or_default();
        let ep_desc = extract_xml_tag(block, "description")
            .or_else(|| extract_xml_tag(block, "summary"))
            .unwrap_or_default();
        episodes.push(PodcastEpisode {
            title: ep_title,
            guid,
            enclosure_url,
            mime_type,
            length_bytes,
            pub_date,
            duration,
            description: ep_desc,
        });
    }
    Ok(ParsedPodcastFeed {
        title,
        description,
        language,
        episodes,
    })
}

// ---------------------------------------------------------------------------
// Schedule calendar arithmetic (pure Rust, zero external date crates)
// ---------------------------------------------------------------------------

fn parse_hhmm(raw: &str) -> R<(u32, u32)> {
    let (h_str, m_str) = raw
        .trim()
        .split_once(':')
        .ok_or_else(|| format!("Invalid time_of_day_utc {raw:?}; expected HH:MM"))?;
    let h: u32 = h_str
        .parse()
        .map_err(|_| format!("Invalid hour in time_of_day_utc {raw:?}"))?;
    let m: u32 = m_str
        .parse()
        .map_err(|_| format!("Invalid minute in time_of_day_utc {raw:?}"))?;
    if h >= 24 || m >= 60 {
        return Err(format!("time_of_day_utc {raw:?} out of range (00:00..23:59)"));
    }
    Ok((h, m))
}

/// UTC weekday (`0 = Sunday ..= 6 = Saturday`) and minute-of-day (`0..1440`)
/// derived directly from Unix epoch seconds (1970-01-01 was Thursday = 4).
fn utc_weekday_and_slot_epoch(epoch_s: u64, hh: u32, mm: u32) -> (u8, u64) {
    let day = epoch_s / 86_400;
    let weekday = ((day + 4) % 7) as u8;
    let slot_start = day * 86_400 + u64::from(hh) * 3600 + u64::from(mm) * 60;
    (weekday, slot_start)
}

/// True when `schedule` is due to run at `now_s` and has not already run for
/// this scheduled occurrence.
pub fn is_schedule_due(schedule: &CaptureSchedule, now_s: u64) -> bool {
    if !schedule.enabled {
        return false;
    }
    match schedule.mode.as_str() {
        "once" => {
            schedule.runs_completed == 0
                && schedule.last_run_epoch_s.is_none()
                && now_s >= schedule.start_epoch_s
        }
        "daily" => {
            if now_s < schedule.start_epoch_s {
                return false;
            }
            let Ok((hh, mm)) = parse_hhmm(&schedule.time_of_day_utc) else {
                return false;
            };
            let (_, slot_start) = utc_weekday_and_slot_epoch(now_s, hh, mm);
            now_s >= slot_start
                && schedule
                    .last_run_epoch_s
                    .is_none_or(|last| last < slot_start)
        }
        "weekly" => {
            if now_s < schedule.start_epoch_s {
                return false;
            }
            let Ok((hh, mm)) = parse_hhmm(&schedule.time_of_day_utc) else {
                return false;
            };
            let (wd, slot_start) = utc_weekday_and_slot_epoch(now_s, hh, mm);
            schedule.weekdays.contains(&wd)
                && now_s >= slot_start
                && schedule
                    .last_run_epoch_s
                    .is_none_or(|last| last < slot_start)
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Public operation dispatcher (CLI, MCP/ACP/A2A bridge, and UI Operations tab)
// ---------------------------------------------------------------------------

fn opt_str<'a>(obj: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    obj.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn opt_u64(obj: &Map<String, Value>, key: &str) -> R<Option<u64>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("radio_podcast.{key} must be a non-negative integer")),
    }
}

fn opt_bool(obj: &Map<String, Value>, key: &str, default: bool) -> R<bool> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("radio_podcast.{key} must be boolean")),
    }
}

fn string_list(obj: &Map<String, Value>, key: &str) -> R<Vec<String>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|v| {
                v.as_str()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| format!("radio_podcast.{key} items must be nonblank strings"))
            })
            .collect(),
        Some(Value::String(csv)) => Ok(csv
            .split(',')
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect()),
        Some(_) => Err(format!("radio_podcast.{key} must be an array or comma-separated string")),
    }
}

fn resolve_parallel_workers(requested: Option<u64>, jobs: usize) -> usize {
    let jobs = jobs.max(1);
    let policy = crate::memory_budget::shared_policy();
    let host_cores = crate::memory_budget::host_cpu_cores().max(1);
    let max_workers = if policy.mode.is_yolo() {
        jobs.max(host_cores)
    } else {
        host_cores.max(2)
    };
    match requested {
        Some(n) if n > 0 => (n as usize).min(jobs).min(max_workers).max(1),
        _ => jobs.min(max_workers).max(1),
    }
}

fn sync_one_podcast(
    feed: &mut PodcastFeed,
    output_dir: &Path,
    output_format: &str,
    timeout_ms: u64,
    max_bytes: usize,
) -> Value {
    let fetched = fetch_all_bytes(&feed.feed_url, timeout_ms, 8 * 1024 * 1024).and_then(|(_, raw)| {
        let xml = String::from_utf8_lossy(&raw).into_owned();
        parse_podcast_feed_xml(&xml)
    });
    let parsed = match fetched {
        Ok(p) => p,
        Err(err) => {
            return json!({
                "ok": false,
                "podcast_id": feed.id,
                "feed_url": feed.feed_url,
                "downloaded": [],
                "skipped_existing": 0,
                "error": err,
            });
        }
    };
    let mut seen: BTreeSet<String> = feed.downloaded_guids.iter().cloned().collect();
    let mut downloaded = Vec::new();
    let mut skipped_existing = 0usize;
    let mut errors = Vec::new();
    let pod_dir = output_dir.join(sanitize_filename(&feed.id, "podcast"));
    let limit = feed.max_episodes.max(1) as usize;

    for ep in parsed.episodes.iter().take(limit) {
        if seen.contains(&ep.guid) {
            skipped_existing += 1;
            continue;
        }
        match fetch_all_bytes(&ep.enclosure_url, timeout_ms, max_bytes) {
            Ok((meta, bytes)) if !bytes.is_empty() => {
                let ct = if !ep.mime_type.is_empty() {
                    Some(ep.mime_type.as_str())
                } else {
                    meta.content_type.as_deref()
                };
                let ext = extension_for_stream(output_format, ct, &ep.enclosure_url);
                match create_exclusive_file(&pod_dir, &ep.title, &ext) {
                    Ok((path, mut file)) => {
                        if let Err(e) = file.write_all(&bytes).and_then(|_| file.sync_all()) {
                            errors.push(format!("{}: write error {e}", ep.title));
                        } else {
                            seen.insert(ep.guid.clone());
                            feed.downloaded_guids.push(ep.guid.clone());
                            downloaded.push(json!({
                                "title": ep.title,
                                "guid": ep.guid,
                                "path": path.to_string_lossy(),
                                "bytes": bytes.len(),
                                "mime_type": ep.mime_type,
                            }));
                        }
                    }
                    Err(e) => errors.push(format!("{}: {e}", ep.title)),
                }
            }
            Ok(_) => errors.push(format!("{}: empty enclosure", ep.title)),
            Err(e) => errors.push(format!("{}: {e}", ep.title)),
        }
    }
    json!({
        "ok": errors.is_empty(),
        "podcast_id": feed.id,
        "feed_title": parsed.title,
        "episodes_in_feed": parsed.episodes.len(),
        "downloaded": downloaded,
        "skipped_existing": skipped_existing,
        "errors": errors,
    })
}

/// Strict JSON Schema for MCP / ACP / A2A interoperability tools.
pub fn input_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "status",
                    "add_station",
                    "remove_station",
                    "list_stations",
                    "discover_stations",
                    "record_station",
                    "record_parallel",
                    "subscribe_podcast",
                    "remove_podcast",
                    "list_podcasts",
                    "fetch_feed",
                    "download_episode",
                    "sync_podcasts",
                    "schedule_add",
                    "schedule_list",
                    "schedule_remove",
                    "schedule_due",
                    "schedule_run_due"
                ]
            },
            "store_path": {"type": "string", "minLength": 1},
            "id": {"type": "string", "minLength": 1},
            "station_id": {"type": "string", "minLength": 1},
            "station_ids": {"type": ["array", "string"]},
            "podcast_id": {"type": "string", "minLength": 1},
            "name": {"type": "string", "minLength": 1},
            "url": {"type": "string", "minLength": 1},
            "feed_url": {"type": "string", "minLength": 1},
            "directory_url": {"type": "string", "minLength": 1},
            "import_discovered": {"type": "boolean"},
            "query": {"type": "string"},
            "genre": {"type": "string"},
            "country": {"type": "string"},
            "language": {"type": "string"},
            "codec": {"type": "string"},
            "bitrate_kbps": {"type": "integer", "minimum": 0},
            "min_bitrate_kbps": {"type": "integer", "minimum": 0},
            "icy_metadata": {"type": "boolean"},
            "auto_download": {"type": "boolean"},
            "max_episodes": {"type": "integer", "minimum": 1},
            "episode_index": {"type": "integer", "minimum": 0},
            "guid": {"type": "string"},
            "output_dir": {"type": "string", "minLength": 1},
            "output_format": {"type": "string", "enum": ["auto", "mp3", "aac", "m4a", "ogg", "opus", "flac", "wav", "raw"]},
            "duration_seconds": {"type": "integer", "minimum": 0},
            "max_bytes": {"type": "integer", "minimum": 1},
            "timeout_ms": {"type": "integer", "minimum": 100},
            "split_tracks": {"type": "boolean"},
            "skip_ads": {"type": "boolean"},
            "ad_keywords": {"type": ["array", "string"]},
            "min_track_bytes": {"type": "integer", "minimum": 1},
            "max_workers": {"type": "integer", "minimum": 1},
            "target_kind": {"type": "string", "enum": ["station", "podcast"]},
            "target_id": {"type": "string", "minLength": 1},
            "mode": {"type": "string", "enum": ["once", "daily", "weekly"]},
            "start_epoch_s": {"type": "integer", "minimum": 0},
            "time_of_day_utc": {"type": "string"},
            "weekdays": {"type": ["array", "string"]},
            "enabled": {"type": "boolean"},
            "now_epoch_s": {"type": "integer", "minimum": 0}
        }
    })
}

/// Execute one `radio_podcast` operation request (CLI, headless RPC, or UI).
pub fn operation(input: &Value) -> R<Value> {
    let obj = input
        .as_object()
        .ok_or("radio_podcast expects a JSON object")?;
    let action = opt_str(obj, "action").unwrap_or("status");
    let store = store_path_from(obj)?;

    match action {
        "status" => {
            let catalog = load_catalog(&store)?;
            let policy = crate::memory_budget::shared_policy();
            Ok(json!({
                "action": "status",
                "store_path": store.to_string_lossy(),
                "stations": catalog.stations.len(),
                "podcasts": catalog.podcasts.len(),
                "schedules": catalog.schedules.len(),
                "enabled_schedules": catalog.schedules.iter().filter(|s| s.enabled).count(),
                "protocols": ["http", "https", "file"],
                "formats": ["auto", "mp3", "aac", "m4a", "ogg", "opus", "flac", "wav", "raw"],
                "features": [
                    "icy_metadata_track_splitting",
                    "ad_jingle_filtering",
                    "parallel_multicore_station_capture",
                    "rss2_and_atom_podcast_feeds",
                    "m3u_and_pls_station_import",
                    "one_shot_daily_weekly_schedules"
                ],
                "worker_budget": resolve_parallel_workers(None, crate::memory_budget::host_cpu_cores()),
                "resource_mode": policy.mode.key(),
            }))
        }

        "add_station" => {
            let id = validate_id(
                opt_str(obj, "id")
                    .or_else(|| opt_str(obj, "station_id"))
                    .ok_or("add_station requires id or station_id")?,
                "station",
            )?;
            let name = opt_str(obj, "name")
                .map(str::to_owned)
                .unwrap_or_else(|| id.clone());
            let url = validate_url_or_path(
                opt_str(obj, "url").ok_or("add_station requires url")?,
                "station url",
            )?;
            let station = RadioStation {
                id: id.clone(),
                name,
                url,
                genre: opt_str(obj, "genre").unwrap_or("").to_owned(),
                country: opt_str(obj, "country").unwrap_or("").to_owned(),
                language: opt_str(obj, "language").unwrap_or("").to_owned(),
                codec: opt_str(obj, "codec").unwrap_or("").to_ascii_lowercase(),
                bitrate_kbps: opt_u64(obj, "bitrate_kbps")?.unwrap_or(0) as u32,
                icy_metadata: opt_bool(obj, "icy_metadata", true)?,
            };
            let mut catalog = load_catalog(&store)?;
            if let Some(existing) = catalog.stations.iter_mut().find(|s| s.id == id) {
                *existing = station.clone();
            } else {
                catalog.stations.push(station.clone());
            }
            save_catalog(&store, &catalog)?;
            Ok(json!({
                "action": "add_station",
                "station": station,
                "total_stations": catalog.stations.len(),
            }))
        }

        "remove_station" => {
            let id = opt_str(obj, "id")
                .or_else(|| opt_str(obj, "station_id"))
                .ok_or("remove_station requires id or station_id")?;
            let mut catalog = load_catalog(&store)?;
            let before = catalog.stations.len();
            catalog.stations.retain(|s| s.id != id);
            if catalog.stations.len() == before {
                return Err(format!("No station named {id:?}"));
            }
            save_catalog(&store, &catalog)?;
            Ok(json!({
                "action": "remove_station",
                "removed": id,
                "total_stations": catalog.stations.len(),
            }))
        }

        "list_stations" => {
            let catalog = load_catalog(&store)?;
            Ok(json!({
                "action": "list_stations",
                "stations": catalog.stations,
                "count": catalog.stations.len(),
            }))
        }

        "discover_stations" => {
            let mut catalog = load_catalog(&store)?;
            let mut pool = catalog.stations.clone();
            let mut imported = 0usize;
            if let Some(dir_url) = opt_str(obj, "directory_url") {
                let timeout_ms = opt_u64(obj, "timeout_ms")?.unwrap_or(DEFAULT_TIMEOUT_MS);
                let (_, raw) = fetch_all_bytes(dir_url, timeout_ms, 4 * 1024 * 1024)?;
                let text = String::from_utf8_lossy(&raw);
                let parsed: Vec<RadioStation> =
                    if let Ok(list) = serde_json::from_str::<Vec<RadioStation>>(&text) {
                        list
                    } else if let Ok(v) = serde_json::from_str::<Value>(&text) {
                        v.get("stations")
                            .and_then(|s| serde_json::from_value::<Vec<RadioStation>>(s.clone()).ok())
                            .unwrap_or_default()
                    } else {
                        parse_station_playlist(&text)
                    };
                let persist = opt_bool(obj, "import_discovered", false)?;
                for st in parsed {
                    if !pool.iter().any(|e| e.id == st.id) {
                        pool.push(st.clone());
                        if persist {
                            catalog.stations.push(st);
                            imported += 1;
                        }
                    }
                }
                if persist && imported > 0 {
                    save_catalog(&store, &catalog)?;
                }
            }
            let q = opt_str(obj, "query").map(|s| s.to_ascii_lowercase());
            let genre = opt_str(obj, "genre").map(|s| s.to_ascii_lowercase());
            let country = opt_str(obj, "country").map(|s| s.to_ascii_lowercase());
            let language = opt_str(obj, "language").map(|s| s.to_ascii_lowercase());
            let codec = opt_str(obj, "codec").map(|s| s.to_ascii_lowercase());
            let min_br = opt_u64(obj, "min_bitrate_kbps")?.unwrap_or(0) as u32;
            let matches: Vec<RadioStation> = pool
                .into_iter()
                .filter(|s| {
                    q.as_ref().is_none_or(|q| {
                        s.name.to_ascii_lowercase().contains(q)
                            || s.id.to_ascii_lowercase().contains(q)
                            || s.genre.to_ascii_lowercase().contains(q)
                    }) && genre
                        .as_ref()
                        .is_none_or(|g| s.genre.to_ascii_lowercase().contains(g))
                        && country
                            .as_ref()
                            .is_none_or(|c| s.country.to_ascii_lowercase() == *c)
                        && language
                            .as_ref()
                            .is_none_or(|l| s.language.to_ascii_lowercase() == *l)
                        && codec
                            .as_ref()
                            .is_none_or(|c| s.codec.to_ascii_lowercase() == *c)
                        && s.bitrate_kbps >= min_br
                })
                .collect();
            Ok(json!({
                "action": "discover_stations",
                "imported": imported,
                "count": matches.len(),
                "stations": matches,
            }))
        }

        "record_station" => {
            let catalog = load_catalog(&store)?;
            let output_dir = PathBuf::from(
                opt_str(obj, "output_dir").ok_or("record_station requires output_dir")?,
            );
            let (station_id, url, icy_default) = if let Some(sid) =
                opt_str(obj, "station_id").or_else(|| opt_str(obj, "id"))
            {
                let st = catalog
                    .stations
                    .iter()
                    .find(|s| s.id == sid)
                    .ok_or_else(|| format!("Unknown radio station {sid:?}"))?;
                (st.id.clone(), st.url.clone(), st.icy_metadata)
            } else if let Some(u) = opt_str(obj, "url") {
                let valid = validate_url_or_path(u, "url")?;
                ("direct-station".to_owned(), valid, true)
            } else {
                return Err("record_station requires station_id or url".into());
            };
            let params = CaptureParams {
                station_id,
                url,
                output_dir,
                output_format: opt_str(obj, "output_format").unwrap_or("auto").to_owned(),
                duration_seconds: opt_u64(obj, "duration_seconds")?.unwrap_or(30) as u32,
                max_bytes: opt_u64(obj, "max_bytes")?
                    .map(|n| n as usize)
                    .unwrap_or(DEFAULT_MAX_CAPTURE_BYTES),
                timeout_ms: opt_u64(obj, "timeout_ms")?.unwrap_or(DEFAULT_TIMEOUT_MS),
                split_tracks: opt_bool(obj, "split_tracks", true)?,
                skip_ads: opt_bool(obj, "skip_ads", false)?,
                ad_keywords: string_list(obj, "ad_keywords")?,
                min_track_bytes: opt_u64(obj, "min_track_bytes")?.unwrap_or(128) as usize,
                icy_metadata: opt_bool(obj, "icy_metadata", icy_default)?,
            };
            let receipt = capture_station_once(&params);
            if !receipt.ok {
                return Err(receipt
                    .error
                    .unwrap_or_else(|| "Station capture failed".into()));
            }
            Ok(json!({
                "action": "record_station",
                "receipt": receipt,
            }))
        }

        "record_parallel" => {
            let catalog = load_catalog(&store)?;
            let output_dir = PathBuf::from(
                opt_str(obj, "output_dir").ok_or("record_parallel requires output_dir")?,
            );
            let ids = string_list(obj, "station_ids")?;
            if ids.is_empty() {
                return Err("record_parallel requires at least one entry in station_ids".into());
            }
            let output_format = opt_str(obj, "output_format").unwrap_or("auto").to_owned();
            let duration_seconds = opt_u64(obj, "duration_seconds")?.unwrap_or(30) as u32;
            let max_bytes = opt_u64(obj, "max_bytes")?
                .map(|n| n as usize)
                .unwrap_or(DEFAULT_MAX_CAPTURE_BYTES);
            let timeout_ms = opt_u64(obj, "timeout_ms")?.unwrap_or(DEFAULT_TIMEOUT_MS);
            let split_tracks = opt_bool(obj, "split_tracks", true)?;
            let skip_ads = opt_bool(obj, "skip_ads", false)?;
            let ad_keywords = string_list(obj, "ad_keywords")?;
            let min_track_bytes = opt_u64(obj, "min_track_bytes")?.unwrap_or(128) as usize;
            let workers = resolve_parallel_workers(opt_u64(obj, "max_workers")?, ids.len());

            let mut tasks: Vec<Result<CaptureParams, StationCaptureReceipt>> =
                Vec::with_capacity(ids.len());
            for sid in &ids {
                if let Some(st) = catalog.stations.iter().find(|s| s.id == *sid) {
                    tasks.push(Ok(CaptureParams {
                        station_id: st.id.clone(),
                        url: st.url.clone(),
                        output_dir: output_dir.join(sanitize_filename(&st.id, "station")),
                        output_format: output_format.clone(),
                        duration_seconds,
                        max_bytes,
                        timeout_ms,
                        split_tracks,
                        skip_ads,
                        ad_keywords: ad_keywords.clone(),
                        min_track_bytes,
                        icy_metadata: st.icy_metadata,
                    }));
                } else {
                    tasks.push(Err(StationCaptureReceipt {
                        ok: false,
                        station_id: sid.clone(),
                        url: String::new(),
                        icy_name: None,
                        icy_genre: None,
                        icy_bitrate_kbps: None,
                        icy_metaint: None,
                        content_type: None,
                        output_format: output_format.clone(),
                        bytes_captured: 0,
                        tracks_written: Vec::new(),
                        tracks_skipped: Vec::new(),
                        icy_titles_seen: Vec::new(),
                        elapsed_ms: 0,
                        error: Some(format!("Unknown radio station {sid:?}")),
                    }));
                }
            }

            let results: Vec<StationCaptureReceipt> = std::thread::scope(|scope| {
                let mut out = vec![None; tasks.len()];
                let mut idx = 0usize;
                while idx < tasks.len() {
                    let end = (idx + workers).min(tasks.len());
                    let mut handles = Vec::with_capacity(end - idx);
                    for slot in idx..end {
                        let task = &tasks[slot];
                        handles.push((
                            slot,
                            scope.spawn(move || match task {
                                Ok(p) => capture_station_once(p),
                                Err(r) => r.clone(),
                            }),
                        ));
                    }
                    for (slot, handle) in handles {
                        out[slot] = Some(handle.join().unwrap_or_else(|_| StationCaptureReceipt {
                            ok: false,
                            station_id: ids[slot].clone(),
                            url: String::new(),
                            icy_name: None,
                            icy_genre: None,
                            icy_bitrate_kbps: None,
                            icy_metaint: None,
                            content_type: None,
                            output_format: output_format.clone(),
                            bytes_captured: 0,
                            tracks_written: Vec::new(),
                            tracks_skipped: Vec::new(),
                            icy_titles_seen: Vec::new(),
                            elapsed_ms: 0,
                            error: Some("Parallel station worker panicked".into()),
                        }));
                    }
                    idx = end;
                }
                out.into_iter().map(|r| r.unwrap()).collect()
            });

            let succeeded = results.iter().filter(|r| r.ok).count();
            let failed = results.len() - succeeded;
            Ok(json!({
                "action": "record_parallel",
                "workers": workers,
                "requested": results.len(),
                "succeeded": succeeded,
                "failed": failed,
                "results": results,
            }))
        }

        "subscribe_podcast" => {
            let id = validate_id(
                opt_str(obj, "id")
                    .or_else(|| opt_str(obj, "podcast_id"))
                    .ok_or("subscribe_podcast requires id or podcast_id")?,
                "podcast",
            )?;
            let feed_url = validate_url_or_path(
                opt_str(obj, "feed_url")
                    .or_else(|| opt_str(obj, "url"))
                    .ok_or("subscribe_podcast requires feed_url or url")?,
                "podcast feed_url",
            )?;
            let name = opt_str(obj, "name")
                .map(str::to_owned)
                .unwrap_or_else(|| id.clone());
            let mut catalog = load_catalog(&store)?;
            let prev_guids = catalog
                .podcasts
                .iter()
                .find(|p| p.id == id)
                .map(|p| p.downloaded_guids.clone())
                .unwrap_or_default();
            let pod = PodcastFeed {
                id: id.clone(),
                name,
                feed_url,
                genre: opt_str(obj, "genre").unwrap_or("").to_owned(),
                language: opt_str(obj, "language").unwrap_or("").to_owned(),
                auto_download: opt_bool(obj, "auto_download", true)?,
                max_episodes: opt_u64(obj, "max_episodes")?.unwrap_or(5).max(1) as u32,
                downloaded_guids: prev_guids,
            };
            if let Some(existing) = catalog.podcasts.iter_mut().find(|p| p.id == id) {
                *existing = pod.clone();
            } else {
                catalog.podcasts.push(pod.clone());
            }
            save_catalog(&store, &catalog)?;
            Ok(json!({
                "action": "subscribe_podcast",
                "podcast": pod,
                "total_podcasts": catalog.podcasts.len(),
            }))
        }

        "remove_podcast" => {
            let id = opt_str(obj, "id")
                .or_else(|| opt_str(obj, "podcast_id"))
                .ok_or("remove_podcast requires id or podcast_id")?;
            let mut catalog = load_catalog(&store)?;
            let before = catalog.podcasts.len();
            catalog.podcasts.retain(|p| p.id != id);
            if catalog.podcasts.len() == before {
                return Err(format!("No podcast subscription named {id:?}"));
            }
            save_catalog(&store, &catalog)?;
            Ok(json!({
                "action": "remove_podcast",
                "removed": id,
                "total_podcasts": catalog.podcasts.len(),
            }))
        }

        "list_podcasts" => {
            let catalog = load_catalog(&store)?;
            Ok(json!({
                "action": "list_podcasts",
                "podcasts": catalog.podcasts,
                "count": catalog.podcasts.len(),
            }))
        }

        "fetch_feed" => {
            let catalog = load_catalog(&store)?;
            let feed_url = if let Some(pid) = opt_str(obj, "podcast_id").or_else(|| opt_str(obj, "id")) {
                catalog
                    .podcasts
                    .iter()
                    .find(|p| p.id == pid)
                    .map(|p| p.feed_url.clone())
                    .ok_or_else(|| format!("Unknown podcast {pid:?}"))?
            } else if let Some(u) = opt_str(obj, "feed_url").or_else(|| opt_str(obj, "url")) {
                validate_url_or_path(u, "feed_url")?
            } else {
                return Err("fetch_feed requires podcast_id or feed_url".into());
            };
            let timeout_ms = opt_u64(obj, "timeout_ms")?.unwrap_or(DEFAULT_TIMEOUT_MS);
            let (_, raw) = fetch_all_bytes(&feed_url, timeout_ms, 8 * 1024 * 1024)?;
            let parsed = parse_podcast_feed_xml(&String::from_utf8_lossy(&raw))?;
            Ok(json!({
                "action": "fetch_feed",
                "feed_url": feed_url,
                "feed": parsed,
                "episode_count": parsed.episodes.len(),
            }))
        }

        "download_episode" => {
            let mut catalog = load_catalog(&store)?;
            let output_dir = PathBuf::from(
                opt_str(obj, "output_dir").ok_or("download_episode requires output_dir")?,
            );
            let output_format = opt_str(obj, "output_format").unwrap_or("auto");
            let timeout_ms = opt_u64(obj, "timeout_ms")?.unwrap_or(DEFAULT_TIMEOUT_MS);
            let max_bytes = opt_u64(obj, "max_bytes")?
                .map(|n| n as usize)
                .unwrap_or(DEFAULT_MAX_CAPTURE_BYTES);

            let (ep_title, ep_guid, ep_url, ep_mime, pod_id) =
                if let Some(pid) = opt_str(obj, "podcast_id").or_else(|| opt_str(obj, "id")) {
                    let feed_url = catalog
                        .podcasts
                        .iter()
                        .find(|p| p.id == pid)
                        .map(|p| p.feed_url.clone())
                        .ok_or_else(|| format!("Unknown podcast {pid:?}"))?;
                    let (_, raw) = fetch_all_bytes(&feed_url, timeout_ms, 8 * 1024 * 1024)?;
                    let parsed = parse_podcast_feed_xml(&String::from_utf8_lossy(&raw))?;
                    let ep = if let Some(guid) = opt_str(obj, "guid") {
                        parsed
                            .episodes
                            .into_iter()
                            .find(|e| e.guid == guid)
                            .ok_or_else(|| format!("No episode with guid {guid:?}"))?
                    } else {
                        let idx = opt_u64(obj, "episode_index")?.unwrap_or(0) as usize;
                        parsed
                            .episodes
                            .into_iter()
                            .nth(idx)
                            .ok_or_else(|| format!("Episode index {idx} out of range"))?
                    };
                    (
                        ep.title,
                        ep.guid,
                        ep.enclosure_url,
                        ep.mime_type,
                        Some(pid.to_owned()),
                    )
                } else if let Some(u) = opt_str(obj, "url") {
                    let valid = validate_url_or_path(u, "url")?;
                    let title = opt_str(obj, "name").unwrap_or("podcast-episode").to_owned();
                    (title, valid.clone(), valid, String::new(), None)
                } else {
                    return Err("download_episode requires podcast_id or url".into());
                };

            let (meta, bytes) = fetch_all_bytes(&ep_url, timeout_ms, max_bytes)?;
            if bytes.is_empty() {
                return Err(format!("Episode enclosure {ep_url} returned zero bytes"));
            }
            let ct = if !ep_mime.is_empty() {
                Some(ep_mime.as_str())
            } else {
                meta.content_type.as_deref()
            };
            let ext = extension_for_stream(output_format, ct, &ep_url);
            let (path, mut file) = create_exclusive_file(&output_dir, &ep_title, &ext)?;
            file.write_all(&bytes)
                .and_then(|_| file.sync_all())
                .map_err(|e| format!("Cannot save episode {}: {e}", path.display()))?;
            if let Some(pid) = pod_id {
                if let Some(pod) = catalog.podcasts.iter_mut().find(|p| p.id == pid) {
                    if !pod.downloaded_guids.contains(&ep_guid) {
                        pod.downloaded_guids.push(ep_guid.clone());
                        save_catalog(&store, &catalog)?;
                    }
                }
            }
            Ok(json!({
                "action": "download_episode",
                "title": ep_title,
                "guid": ep_guid,
                "path": path.to_string_lossy(),
                "bytes": bytes.len(),
                "format": ext,
            }))
        }

        "sync_podcasts" => {
            let mut catalog = load_catalog(&store)?;
            let output_dir = PathBuf::from(
                opt_str(obj, "output_dir").ok_or("sync_podcasts requires output_dir")?,
            );
            let output_format = opt_str(obj, "output_format").unwrap_or("auto");
            let timeout_ms = opt_u64(obj, "timeout_ms")?.unwrap_or(DEFAULT_TIMEOUT_MS);
            let max_bytes = opt_u64(obj, "max_bytes")?
                .map(|n| n as usize)
                .unwrap_or(DEFAULT_MAX_CAPTURE_BYTES);
            let filter_id = opt_str(obj, "podcast_id").or_else(|| opt_str(obj, "id"));
            let mut results = Vec::new();
            for pod in &mut catalog.podcasts {
                if let Some(fid) = filter_id {
                    if pod.id != fid {
                        continue;
                    }
                } else if !pod.auto_download {
                    continue;
                }
                results.push(sync_one_podcast(
                    pod,
                    &output_dir,
                    output_format,
                    timeout_ms,
                    max_bytes,
                ));
            }
            save_catalog(&store, &catalog)?;
            let succeeded = results.iter().filter(|r| r["ok"] == true).count();
            Ok(json!({
                "action": "sync_podcasts",
                "synced_feeds": results.len(),
                "succeeded": succeeded,
                "failed": results.len() - succeeded,
                "results": results,
            }))
        }

        "schedule_add" => {
            let id = validate_id(
                opt_str(obj, "id").ok_or("schedule_add requires id")?,
                "schedule",
            )?;
            let target_kind = opt_str(obj, "target_kind")
                .ok_or("schedule_add requires target_kind ('station' or 'podcast')")?
                .to_ascii_lowercase();
            if !matches!(target_kind.as_str(), "station" | "podcast") {
                return Err(format!(
                    "Unsupported target_kind {target_kind:?}; expected station or podcast"
                ));
            }
            let target_id = opt_str(obj, "target_id")
                .ok_or("schedule_add requires target_id")?
                .to_owned();
            let mut catalog = load_catalog(&store)?;
            let target_exists = match target_kind.as_str() {
                "station" => catalog.stations.iter().any(|s| s.id == target_id),
                _ => catalog.podcasts.iter().any(|p| p.id == target_id),
            };
            if !target_exists {
                return Err(format!(
                    "Scheduled {target_kind} {target_id:?} does not exist in catalog"
                ));
            }
            let mode = opt_str(obj, "mode").unwrap_or("once").to_ascii_lowercase();
            if !matches!(mode.as_str(), "once" | "daily" | "weekly") {
                return Err(format!(
                    "Unsupported schedule mode {mode:?}; expected once, daily, or weekly"
                ));
            }
            let start_epoch_s = opt_u64(obj, "start_epoch_s")?.unwrap_or(0);
            let time_of_day_utc = opt_str(obj, "time_of_day_utc").unwrap_or("").to_owned();
            if matches!(mode.as_str(), "daily" | "weekly") {
                parse_hhmm(&time_of_day_utc)?;
            }
            let weekdays: Vec<u8> = match obj.get("weekdays") {
                None | Some(Value::Null) => Vec::new(),
                Some(Value::Array(arr)) => arr
                    .iter()
                    .map(|v| {
                        v.as_u64()
                            .filter(|&d| d <= 6)
                            .map(|d| d as u8)
                            .ok_or_else(|| "weekdays entries must be 0 (Sun) through 6 (Sat)".to_owned())
                    })
                    .collect::<R<Vec<_>>>()?,
                Some(Value::String(csv)) => csv
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| {
                        s.trim()
                            .parse::<u8>()
                            .ok()
                            .filter(|&d| d <= 6)
                            .ok_or_else(|| "weekdays entries must be 0 (Sun) through 6 (Sat)".to_owned())
                    })
                    .collect::<R<Vec<_>>>()?,
                Some(_) => return Err("weekdays must be an array of integers 0..=6".into()),
            };
            if mode == "weekly" && weekdays.is_empty() {
                return Err("weekly schedule requires at least one weekday (0=Sun..=6=Sat)".into());
            }
            let output_dir = opt_str(obj, "output_dir")
                .ok_or("schedule_add requires output_dir")?
                .to_owned();
            let duration_seconds = opt_u64(obj, "duration_seconds")?.unwrap_or(300) as u32;
            if target_kind == "station" && duration_seconds == 0 {
                return Err("Station schedule requires positive duration_seconds".into());
            }
            let schedule = CaptureSchedule {
                id: id.clone(),
                name: opt_str(obj, "name")
                    .map(str::to_owned)
                    .unwrap_or_else(|| id.clone()),
                target_kind,
                target_id,
                mode,
                start_epoch_s,
                time_of_day_utc,
                weekdays,
                duration_seconds,
                max_bytes: opt_u64(obj, "max_bytes")?,
                output_dir,
                output_format: opt_str(obj, "output_format").unwrap_or("auto").to_owned(),
                split_tracks: opt_bool(obj, "split_tracks", true)?,
                skip_ads: opt_bool(obj, "skip_ads", false)?,
                ad_keywords: string_list(obj, "ad_keywords")?,
                min_track_bytes: opt_u64(obj, "min_track_bytes")?.unwrap_or(128) as usize,
                enabled: opt_bool(obj, "enabled", true)?,
                last_run_epoch_s: None,
                runs_completed: 0,
            };
            if let Some(existing) = catalog.schedules.iter_mut().find(|s| s.id == id) {
                *existing = schedule.clone();
            } else {
                catalog.schedules.push(schedule.clone());
            }
            save_catalog(&store, &catalog)?;
            Ok(json!({
                "action": "schedule_add",
                "schedule": schedule,
                "total_schedules": catalog.schedules.len(),
            }))
        }

        "schedule_list" => {
            let catalog = load_catalog(&store)?;
            Ok(json!({
                "action": "schedule_list",
                "schedules": catalog.schedules,
                "count": catalog.schedules.len(),
            }))
        }

        "schedule_remove" => {
            let id = opt_str(obj, "id").ok_or("schedule_remove requires id")?;
            let mut catalog = load_catalog(&store)?;
            let before = catalog.schedules.len();
            catalog.schedules.retain(|s| s.id != id);
            if catalog.schedules.len() == before {
                return Err(format!("No schedule named {id:?}"));
            }
            save_catalog(&store, &catalog)?;
            Ok(json!({
                "action": "schedule_remove",
                "removed": id,
                "total_schedules": catalog.schedules.len(),
            }))
        }

        "schedule_due" => {
            let catalog = load_catalog(&store)?;
            let now_s = opt_u64(obj, "now_epoch_s")?.unwrap_or_else(now_epoch_s);
            let due: Vec<&CaptureSchedule> = catalog
                .schedules
                .iter()
                .filter(|s| is_schedule_due(s, now_s))
                .collect();
            Ok(json!({
                "action": "schedule_due",
                "evaluated_at_epoch_s": now_s,
                "due_count": due.len(),
                "due": due,
            }))
        }

        "schedule_run_due" => {
            let mut catalog = load_catalog(&store)?;
            let now_s = opt_u64(obj, "now_epoch_s")?.unwrap_or_else(now_epoch_s);
            let timeout_ms = opt_u64(obj, "timeout_ms")?.unwrap_or(DEFAULT_TIMEOUT_MS);
            let due_indices: Vec<usize> = catalog
                .schedules
                .iter()
                .enumerate()
                .filter_map(|(i, s)| is_schedule_due(s, now_s).then_some(i))
                .collect();
            if due_indices.is_empty() {
                return Ok(json!({
                    "action": "schedule_run_due",
                    "evaluated_at_epoch_s": now_s,
                    "due_count": 0,
                    "executed": 0,
                    "succeeded": 0,
                    "failed": 0,
                    "results": [],
                }));
            }

            // Execute due station captures in parallel across bounded multicore workers.
            let mut station_jobs: Vec<(usize, CaptureParams)> = Vec::new();
            let mut podcast_jobs: Vec<usize> = Vec::new();
            let mut results: Vec<Value> = Vec::new();
            for &idx in &due_indices {
                let sched = &catalog.schedules[idx];
                if sched.target_kind == "station" {
                    if let Some(st) = catalog.stations.iter().find(|s| s.id == sched.target_id) {
                        station_jobs.push((
                            idx,
                            CaptureParams {
                                station_id: st.id.clone(),
                                url: st.url.clone(),
                                output_dir: PathBuf::from(&sched.output_dir)
                                    .join(sanitize_filename(&sched.id, "schedule")),
                                output_format: sched.output_format.clone(),
                                duration_seconds: sched.duration_seconds,
                                max_bytes: sched
                                    .max_bytes
                                    .map(|n| n as usize)
                                    .unwrap_or(DEFAULT_MAX_CAPTURE_BYTES),
                                timeout_ms,
                                split_tracks: sched.split_tracks,
                                skip_ads: sched.skip_ads,
                                ad_keywords: sched.ad_keywords.clone(),
                                min_track_bytes: sched.min_track_bytes,
                                icy_metadata: st.icy_metadata,
                            },
                        ));
                    } else {
                        results.push(json!({
                            "ok": false,
                            "schedule_id": sched.id,
                            "target_kind": "station",
                            "target_id": sched.target_id,
                            "error": format!("Scheduled station {:?} not found", sched.target_id),
                        }));
                    }
                } else {
                    podcast_jobs.push(idx);
                }
            }

            let workers = resolve_parallel_workers(
                opt_u64(obj, "max_workers")?,
                station_jobs.len().max(1),
            );
            let station_outcomes: Vec<(usize, StationCaptureReceipt)> = std::thread::scope(|scope| {
                let mut out = Vec::with_capacity(station_jobs.len());
                let mut pos = 0usize;
                while pos < station_jobs.len() {
                    let end = (pos + workers).min(station_jobs.len());
                    let mut handles = Vec::with_capacity(end - pos);
                    for (sched_idx, params) in &station_jobs[pos..end] {
                        let sidx = *sched_idx;
                        handles.push((sidx, scope.spawn(move || capture_station_once(params))));
                    }
                    for (sidx, handle) in handles {
                        if let Ok(rec) = handle.join() {
                            out.push((sidx, rec));
                        }
                    }
                    pos = end;
                }
                out
            });
            for (sidx, rec) in station_outcomes {
                let sched = &mut catalog.schedules[sidx];
                if rec.ok {
                    sched.last_run_epoch_s = Some(now_s);
                    sched.runs_completed = sched.runs_completed.saturating_add(1);
                }
                results.push(json!({
                    "ok": rec.ok,
                    "schedule_id": sched.id,
                    "target_kind": "station",
                    "target_id": sched.target_id,
                    "receipt": rec,
                }));
            }

            for sidx in podcast_jobs {
                let (sched_id, target_id, out_dir, fmt, max_b) = {
                    let s = &catalog.schedules[sidx];
                    (
                        s.id.clone(),
                        s.target_id.clone(),
                        PathBuf::from(&s.output_dir),
                        s.output_format.clone(),
                        s.max_bytes
                            .map(|n| n as usize)
                            .unwrap_or(DEFAULT_MAX_CAPTURE_BYTES),
                    )
                };
                if let Some(pod) = catalog.podcasts.iter_mut().find(|p| p.id == target_id) {
                    let res = sync_one_podcast(pod, &out_dir, &fmt, timeout_ms, max_b);
                    let ok = res["ok"] == true;
                    if ok {
                        let s = &mut catalog.schedules[sidx];
                        s.last_run_epoch_s = Some(now_s);
                        s.runs_completed = s.runs_completed.saturating_add(1);
                    }
                    results.push(json!({
                        "ok": ok,
                        "schedule_id": sched_id,
                        "target_kind": "podcast",
                        "target_id": target_id,
                        "result": res,
                    }));
                } else {
                    results.push(json!({
                        "ok": false,
                        "schedule_id": sched_id,
                        "target_kind": "podcast",
                        "target_id": target_id,
                        "error": format!("Scheduled podcast {target_id:?} not found"),
                    }));
                }
            }

            save_catalog(&store, &catalog)?;
            let succeeded = results.iter().filter(|r| r["ok"] == true).count();
            Ok(json!({
                "action": "schedule_run_due",
                "evaluated_at_epoch_s": now_s,
                "workers": workers,
                "due_count": due_indices.len(),
                "executed": results.len(),
                "succeeded": succeeded,
                "failed": results.len() - succeeded,
                "results": results,
            }))
        }

        other => Err(format!("Unknown radio_podcast action {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_icy_stream_title_and_rss_atom_feeds() {
        assert_eq!(
            parse_icy_stream_title(b"StreamTitle='Miles Davis - So What';StreamUrl='';\0\0"),
            Some("Miles Davis - So What".into())
        );
        let rss = r#"<?xml version="1.0"?>
        <rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
          <channel>
            <title>Broadcast Lab &amp; Audio</title>
            <description>Weekly engineering notes</description>
            <language>en-us</language>
            <item>
              <title><![CDATA[Episode 1: Mastering]]></title>
              <guid>ep-001</guid>
              <pubDate>Mon, 21 Dec 2026 10:00:00 GMT</pubDate>
              <itunes:duration>1800</itunes:duration>
              <enclosure url="http://127.0.0.1:9999/ep1.mp3" length="1024" type="audio/mpeg"/>
            </item>
          </channel>
        </rss>"#;
        let feed = parse_podcast_feed_xml(rss).unwrap();
        assert_eq!(feed.title, "Broadcast Lab & Audio");
        assert_eq!(feed.episodes.len(), 1);
        assert_eq!(feed.episodes[0].title, "Episode 1: Mastering");
        assert_eq!(feed.episodes[0].guid, "ep-001");
        assert_eq!(feed.episodes[0].enclosure_url, "http://127.0.0.1:9999/ep1.mp3");
    }

    #[test]
    fn parses_m3u_and_pls_playlists() {
        let m3u = "#EXTM3U\n#EXTINF:-1,Jazz FM\nhttp://127.0.0.1:8000/jazz.mp3\n";
        let list = parse_station_playlist(m3u);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "Jazz FM");
        assert_eq!(list[0].url, "http://127.0.0.1:8000/jazz.mp3");

        let pls = "[playlist]\nFile1=http://127.0.0.1:8000/news.aac\nTitle1=World News\nNumberOfEntries=1\n";
        let plist = parse_station_playlist(pls);
        assert_eq!(plist.len(), 1);
        assert_eq!(plist[0].name, "World News");
        assert_eq!(plist[0].url, "http://127.0.0.1:8000/news.aac");
    }

    #[test]
    fn evaluates_once_daily_and_weekly_schedules() {
        let mut once = CaptureSchedule {
            id: "s1".into(),
            name: "One Shot".into(),
            target_kind: "station".into(),
            target_id: "jazz".into(),
            mode: "once".into(),
            start_epoch_s: 1_700_000_000,
            time_of_day_utc: String::new(),
            weekdays: Vec::new(),
            duration_seconds: 60,
            max_bytes: None,
            output_dir: "/tmp".into(),
            output_format: "auto".into(),
            split_tracks: true,
            skip_ads: false,
            ad_keywords: Vec::new(),
            min_track_bytes: 128,
            enabled: true,
            last_run_epoch_s: None,
            runs_completed: 0,
        };
        assert!(!is_schedule_due(&once, 1_699_999_999));
        assert!(is_schedule_due(&once, 1_700_000_000));
        once.last_run_epoch_s = Some(1_700_000_000);
        once.runs_completed = 1;
        assert!(!is_schedule_due(&once, 1_700_000_100));

        // 1970-01-01 08:30 UTC (Thursday = weekday 4) -> epoch 30600
        let weekly = CaptureSchedule {
            mode: "weekly".into(),
            start_epoch_s: 0,
            time_of_day_utc: "08:30".into(),
            weekdays: vec![4],
            last_run_epoch_s: None,
            runs_completed: 0,
            ..once.clone()
        };
        assert!(!is_schedule_due(&weekly, 30_599));
        assert!(is_schedule_due(&weekly, 30_600));
        // Next day (Friday = weekday 5) is not due.
        assert!(!is_schedule_due(&weekly, 86_400 + 30_600));
    }
}
