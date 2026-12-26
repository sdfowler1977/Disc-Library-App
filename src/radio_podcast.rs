//! Streaming Internet Radio (Icecast/Shoutcast ICY), Podcast (RSS/Atom),
//! Requested-Track Wishlist, and Unattended Station Recording Scheduler in pure Rust.
//!
//! Zero external binaries, zero `unsafe` blocks, zero outside runtime engines:
//! - **Icecast / Shoutcast ICY capture (HTTP + native TLS HTTPS)**: connects
//!   over plain TCP or OS-native verified TLS 1.2/1.3 (`disc_os_ffi::tls_http::TlsStream`)
//!   with `Icy-MetaData: 1`, parses `icy-name`, `icy-genre`, `icy-br`,
//!   `icy-metaint`, and `Content-Type`, de-interleaves metadata blocks cleanly
//!   from the audio payload, splits tracks automatically on `StreamTitle`
//!   transitions, writes real ID3v2.3 tags on MP3 streams, and records multiple
//!   stations concurrently across bounded threads.
//! - **Requested-track wishlist**: persists artist/title/station match rules and
//!   automatically captures matching tracks during live station recording while
//!   tracking fulfilled requests without overwriting existing files.
//! - **Podcast RSS 2.0 / Atom capture (HTTP + HTTPS)**: parses podcast feeds
//!   and episode enclosures (`title`, `url`, `type`, `length`, `pubDate`,
//!   `itunes:duration`), downloads episodes over HTTP or HTTPS (including
//!   chunked encoding and cross-scheme redirects), verifies integrity, and
//!   organizes episodes into `<output_dir>/Podcasts/<Show>/`.
//! - **Unattended recording scheduler**: persists one-shot and recurring
//!   station/podcast jobs with expiring ownership leases, automatically starts
//!   with the desktop UI and headless `--serve` daemon to execute due jobs
//!   unattended at their scheduled time, and reports live scheduler cadence
//!   and execution history truthfully.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

type R<T> = Result<T, String>;

const MAX_REDIRECTS: usize = 5;
const DEFAULT_TIMEOUT_MS: u64 = 15_000;
const READ_CHUNK_BYTES: usize = 16_384;
/// Default unattended scheduler polling cadence (1 second for crisp timer starts).
pub const DEFAULT_SCHEDULER_POLL_MS: u64 = 1_000;
const MIN_SCHEDULER_POLL_MS: u64 = 100;
const MAX_SCHEDULER_POLL_MS: u64 = 60_000;
const MAX_HISTORY_RECORDS: usize = 100;

// ---------------------------------------------------------------------------
// URL & HTTP/HTTPS/ICY Client (TCP + Native OS Verified TLS 1.2/1.3)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct HttpUrl {
    https: bool,
    host: String,
    port: u16,
    path: String,
}

impl HttpUrl {
    fn parse(raw: &str) -> R<Self> {
        let trimmed = raw.trim();
        if trimmed.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            return Err("URL contains illegal control characters".into());
        }
        let lower_prefix: String = trimmed.chars().take(8).collect::<String>().to_ascii_lowercase();
        let (https, rest) = if lower_prefix.starts_with("https://") {
            (true, &trimmed[8..])
        } else if lower_prefix.starts_with("http://") {
            (false, &trimmed[7..])
        } else {
            return Err(format!(
                "Unsupported radio/podcast URL scheme (expected http:// or https://): {trimmed}"
            ));
        };
        let default_port = if https { 443 } else { 80 };
        let (authority, path) = match rest.find('/') {
            Some(pos) => (&rest[..pos], &rest[pos..]),
            None => (rest, "/"),
        };
        if authority.is_empty() {
            return Err(format!("URL is missing a host: {trimmed}"));
        }
        let (host, port) = if let Some(stripped) = authority.strip_prefix('[') {
            let end = stripped
                .find(']')
                .ok_or_else(|| format!("Malformed IPv6 host in URL: {trimmed}"))?;
            let host = &stripped[..end];
            let after = &stripped[end + 1..];
            let port = if let Some(p) = after.strip_prefix(':') {
                p.parse::<u16>()
                    .map_err(|_| format!("Invalid port in URL: {trimmed}"))?
            } else {
                default_port
            };
            (host.to_owned(), port)
        } else if let Some((h, p)) = authority.rsplit_once(':') {
            let port = p
                .parse::<u16>()
                .map_err(|_| format!("Invalid port in URL: {trimmed}"))?;
            (h.to_owned(), port)
        } else {
            (authority.to_owned(), default_port)
        };
        if host.is_empty() || host.bytes().any(|b| b.is_ascii_whitespace()) {
            return Err(format!("URL host is invalid: {trimmed}"));
        }
        Ok(Self {
            https,
            host,
            port,
            path: if path.is_empty() {
                "/".to_owned()
            } else {
                path.to_owned()
            },
        })
    }

    fn default_port(&self) -> u16 {
        if self.https { 443 } else { 80 }
    }

    fn resolve_relative(&self, location: &str) -> R<Self> {
        let loc = location.trim();
        let lower = loc.to_ascii_lowercase();
        if lower.starts_with("http://") || lower.starts_with("https://") {
            return Self::parse(loc);
        }
        if let Some(rest) = loc.strip_prefix("//") {
            let scheme = if self.https { "https://" } else { "http://" };
            return Self::parse(&format!("{scheme}{rest}"));
        }
        let path = if loc.starts_with('/') {
            loc.to_owned()
        } else {
            let base = self.path.rsplit_once('/').map_or("", |(dir, _)| dir);
            format!("{base}/{loc}")
        };
        Ok(Self {
            https: self.https,
            host: self.host.clone(),
            port: self.port,
            path,
        })
    }
}

enum TransportStream {
    Plain(TcpStream),
    Tls(disc_os_ffi::tls_http::TlsStream),
}

impl Read for TransportStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for TransportStream {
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

impl Drop for TransportStream {
    fn drop(&mut self) {
        if let Self::Tls(s) = self {
            s.shutdown();
        }
    }
}

struct HttpResponse {
    headers: BTreeMap<String, String>,
    reader: BufReader<TransportStream>,
}

fn open_http_stream(url_str: &str, request_icy_meta: bool, timeout: Duration) -> R<HttpResponse> {
    let mut current = HttpUrl::parse(url_str)?;
    for _ in 0..=MAX_REDIRECTS {
        let addr_text = format!("{}:{}", current.host, current.port);
        let mut stream = if current.https {
            TransportStream::Tls(disc_os_ffi::tls_http::TlsStream::connect(
                &current.host,
                current.port,
                timeout,
                false,
            )?)
        } else {
            let addrs: Vec<_> = addr_text
                .to_socket_addrs()
                .map_err(|e| format!("Cannot resolve {addr_text}: {e}"))?
                .collect();
            if addrs.is_empty() {
                return Err(format!("No socket address resolved for {addr_text}"));
            }
            let deadline = std::time::Instant::now() + timeout;
            let mut last_err = None;
            let mut connected = None;
            for (idx, addr) in addrs.iter().enumerate() {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let left = (addrs.len() - idx) as u32;
                let attempt_timeout = (remaining / left)
                    .max(Duration::from_millis(250))
                    .min(remaining);
                match TcpStream::connect_timeout(addr, attempt_timeout) {
                    Ok(s) => {
                        connected = Some(s);
                        break;
                    }
                    Err(e) => last_err = Some(e),
                }
            }
            let tcp = connected.ok_or_else(|| {
                let msg = last_err
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "timed out".to_owned());
                format!("Cannot connect to {addr_text}: {msg}")
            })?;
            let _ = tcp.set_read_timeout(Some(timeout));
            let _ = tcp.set_write_timeout(Some(timeout));
            TransportStream::Plain(tcp)
        };
        let host_header = if current.port == current.default_port() {
            current.host.clone()
        } else {
            format!("{}:{}", current.host, current.port)
        };
        let mut req = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: DiscLibrary-StreamCapture\r\nAccept: */*\r\nConnection: close\r\n",
            current.path, host_header
        );
        if request_icy_meta {
            req.push_str("Icy-MetaData: 1\r\n");
        }
        req.push_str("\r\n");
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("Failed sending HTTP request to {addr_text}: {e}"))?;
        let _ = stream.flush();

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        let n = reader
            .read_line(&mut status_line)
            .map_err(|e| format!("Failed reading HTTP/ICY response from {addr_text}: {e}"))?;
        if n == 0 {
            return Err(format!("Empty response from {addr_text}"));
        }
        let status_parts: Vec<&str> = status_line.trim().split_whitespace().collect();
        let status = status_parts
            .get(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| format!("Malformed HTTP/ICY status line: {}", status_line.trim()))?;

        let mut headers = BTreeMap::new();
        loop {
            let mut line = String::new();
            let got = reader
                .read_line(&mut line)
                .map_err(|e| format!("Failed reading HTTP headers: {e}"))?;
            if got == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
            }
        }
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            if let Some(loc) = headers.get("location") {
                current = current.resolve_relative(loc)?;
                continue;
            }
        }
        if !(200..300).contains(&status) {
            return Err(format!("HTTP error {status} from {url_str}"));
        }
        return Ok(HttpResponse { headers, reader });
    }
    Err(format!("Too many HTTP redirects for {url_str}"))
}

fn read_http_body_bounded(resp: &mut HttpResponse, max_bytes: usize) -> R<Vec<u8>> {
    let chunked = resp
        .headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let expected_len = resp
        .headers
        .get("content-length")
        .and_then(|v| v.parse::<u64>().ok());
    if let Some(len) = expected_len {
        crate::tape_media::check_tape_allocation_budget(len, "HTTP response body")?;
    }
    let mut out = Vec::new();
    if chunked {
        loop {
            let mut size_line = String::new();
            let got = resp
                .reader
                .read_line(&mut size_line)
                .map_err(|e| format!("Chunked read error: {e}"))?;
            if got == 0 {
                break;
            }
            let hex = size_line.trim().split(';').next().unwrap_or("");
            let chunk_len = usize::from_str_radix(hex, 16)
                .map_err(|_| format!("Invalid HTTP chunk size {hex:?}"))?;
            if chunk_len == 0 {
                break;
            }
            let next_total = out.len().saturating_add(chunk_len);
            if next_total > max_bytes {
                return Err(format!("HTTP body exceeds bounded limit of {max_bytes} bytes"));
            }
            crate::tape_media::check_tape_allocation_budget(next_total as u64, "HTTP chunked body")?;
            let start = out.len();
            out.resize(next_total, 0);
            resp.reader
                .read_exact(&mut out[start..])
                .map_err(|e| format!("Truncated HTTP chunk: {e}"))?;
            let mut crlf = [0u8; 2];
            let _ = resp.reader.read_exact(&mut crlf);
        }
    } else {
        let mut buf = [0u8; READ_CHUNK_BYTES];
        loop {
            let n = resp
                .reader
                .read(&mut buf)
                .map_err(|e| format!("HTTP read error: {e}"))?;
            if n == 0 {
                break;
            }
            let next_total = out.len().saturating_add(n);
            if next_total > max_bytes {
                return Err(format!("HTTP body exceeds bounded limit of {max_bytes} bytes"));
            }
            crate::tape_media::check_tape_allocation_budget(next_total as u64, "HTTP body")?;
            out.extend_from_slice(&buf[..n]);
        }
        if let Some(len) = expected_len {
            if out.len() as u64 != len {
                return Err(format!(
                    "Truncated HTTP body: expected {len} bytes, received {}",
                    out.len()
                ));
            }
        }
    }
    Ok(out)
}

fn stream_http_body_to_file(resp: &mut HttpResponse, path: &Path) -> R<u64> {
    crate::tape_media::validate_new_output_path(path, None)?;
    let expected_len = resp
        .headers
        .get("content-length")
        .and_then(|v| v.parse::<u64>().ok());
    let chunked = resp
        .headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut written = 0u64;
    let res: R<()> = (|| {
        if chunked {
            loop {
                let mut size_line = String::new();
                let got = resp
                    .reader
                    .read_line(&mut size_line)
                    .map_err(|e| format!("Chunked download error: {e}"))?;
                if got == 0 {
                    break;
                }
                let hex = size_line.trim().split(';').next().unwrap_or("");
                let mut rem = usize::from_str_radix(hex, 16)
                    .map_err(|_| format!("Invalid HTTP chunk size {hex:?}"))?;
                if rem == 0 {
                    break;
                }
                let mut buf = [0u8; READ_CHUNK_BYTES];
                while rem > 0 {
                    let take = rem.min(buf.len());
                    resp.reader
                        .read_exact(&mut buf[..take])
                        .map_err(|e| format!("Truncated HTTP download chunk: {e}"))?;
                    file.write_all(&buf[..take])
                        .map_err(|e| format!("write {}: {e}", path.display()))?;
                    written += take as u64;
                    rem -= take;
                }
                let mut crlf = [0u8; 2];
                let _ = resp.reader.read_exact(&mut crlf);
            }
        } else {
            let mut buf = [0u8; READ_CHUNK_BYTES];
            loop {
                let n = resp
                    .reader
                    .read(&mut buf)
                    .map_err(|e| format!("Download read error: {e}"))?;
                if n == 0 {
                    break;
                }
                file.write_all(&buf[..n])
                    .map_err(|e| format!("write {}: {e}", path.display()))?;
                written += n as u64;
            }
            if let Some(len) = expected_len {
                if written != len {
                    return Err(format!(
                        "Truncated episode download: expected {len} bytes, received {written}"
                    ));
                }
            }
        }
        file.flush()
            .map_err(|e| format!("flush {}: {e}", path.display()))?;
        Ok(())
    })();
    if let Err(err) = res {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(err);
    }
    if written == 0 {
        drop(file);
        let _ = fs::remove_file(path);
        return Err("Remote episode payload was empty".into());
    }
    Ok(written)
}

// ---------------------------------------------------------------------------
// ICY Metadata Parsing, Sanitization & ID3v2.3 Tagging
// ---------------------------------------------------------------------------

fn audio_extension_from_content_type(content_type: &str) -> R<&'static str> {
    let base = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match base.as_str() {
        "audio/mpeg" | "audio/mp3" | "audio/mpeg3" => Ok("mp3"),
        "audio/aac" | "audio/aacp" | "audio/x-aac" => Ok("aac"),
        "audio/ogg" | "application/ogg" | "audio/opus" => Ok("ogg"),
        "audio/flac" | "audio/x-flac" => Ok("flac"),
        "audio/wav" | "audio/x-wav" | "audio/wave" => Ok("wav"),
        "" => Ok("mp3"),
        other => Err(format!(
            "Unsupported radio audio content type {other:?}; refusing to write a mismatched file"
        )),
    }
}

/// Parse `StreamTitle='Artist - Title';` from an ICY metadata block.
pub fn parse_icy_stream_title(meta_bytes: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(meta_bytes);
    let trimmed = text.trim_end_matches('\0');
    let key = "StreamTitle='";
    let start = trimmed.find(key)? + key.len();
    let rest = &trimmed[start..];
    let end = rest.find("';").or_else(|| rest.rfind('\''))?;
    let title = rest[..end].trim();
    if title.is_empty() {
        None
    } else {
        Some(title.to_owned())
    }
}

/// Split `"Artist - Title"` into `(artist, title)`.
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

fn sanitize_filename(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => '_',
            c if c.is_control() => ' ',
            _ => c,
        })
        .collect();
    let compact = cleaned
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_matches('.')
        .trim()
        .to_owned();
    if compact.is_empty() {
        fallback.to_owned()
    } else {
        compact.chars().take(120).collect()
    }
}

/// Build a minimal valid ID3v2.3 tag header (`TIT2`, `TPE1`, `TALB`, `TCON`).
fn build_id3v23_tag(title: &str, artist: &str, album: &str, genre: &str) -> Vec<u8> {
    let mut frames = Vec::new();
    let mut push_frame = |id: &[u8; 4], value: &str| {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            return;
        }
        let body_len = 1 + trimmed.len();
        frames.extend_from_slice(id);
        frames.extend_from_slice(&(body_len as u32).to_be_bytes());
        frames.extend_from_slice(&[0u8; 2]); // flags
        frames.push(0x03); // UTF-8 encoding
        frames.extend_from_slice(trimmed.as_bytes());
    };
    push_frame(b"TIT2", title);
    push_frame(b"TPE1", artist);
    push_frame(b"TALB", album);
    push_frame(b"TCON", genre);
    if frames.is_empty() {
        return Vec::new();
    }
    let size = frames.len() as u32;
    let syncsafe = [
        ((size >> 21) & 0x7F) as u8,
        ((size >> 14) & 0x7F) as u8,
        ((size >> 7) & 0x7F) as u8,
        (size & 0x7F) as u8,
    ];
    let mut out = Vec::with_capacity(10 + frames.len());
    out.extend_from_slice(b"ID3");
    out.push(3); // v2.3
    out.push(0);
    out.push(0); // flags
    out.extend_from_slice(&syncsafe);
    out.extend_from_slice(&frames);
    out
}

fn unique_track_path(dir: &Path, stem: &str, ext: &str) -> R<PathBuf> {
    for suffix in 0..1000u32 {
        let name = if suffix == 0 {
            format!("{stem}.{ext}")
        } else {
            format!("{stem} ({suffix}).{ext}")
        };
        let candidate = dir.join(name);
        if fs::symlink_metadata(&candidate).is_err() {
            crate::tape_media::validate_new_output_path(&candidate, None)?;
            return Ok(candidate);
        }
    }
    Err(format!(
        "Exhausted unique output file names for {stem}.{ext} in {}",
        dir.display()
    ))
}

// ---------------------------------------------------------------------------
// Persistent Wishlist & Recording Schedule Stores
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct WishlistEntry {
    pub id: String,
    pub artist: String,
    pub title: String,
    pub station_filter: String,
    pub fulfilled_count: u64,
    pub last_output: Option<String>,
}

impl WishlistEntry {
    pub fn matches(&self, artist: &str, title: &str, station: &str) -> bool {
        let a_ok = self.artist.trim().is_empty()
            || artist
                .to_ascii_lowercase()
                .contains(&self.artist.trim().to_ascii_lowercase());
        let t_ok = self.title.trim().is_empty()
            || title
                .to_ascii_lowercase()
                .contains(&self.title.trim().to_ascii_lowercase())
            || format!("{artist} - {title}")
                .to_ascii_lowercase()
                .contains(&self.title.trim().to_ascii_lowercase());
        let s_ok = self.station_filter.trim().is_empty()
            || station
                .to_ascii_lowercase()
                .contains(&self.station_filter.trim().to_ascii_lowercase());
        a_ok && t_ok && s_ok
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScheduleEntry {
    pub id: String,
    pub label: String,
    pub kind: String, // "radio" | "podcast"
    pub url: String,
    pub output_dir: String,
    pub next_run_epoch_secs: u64,
    pub interval_minutes: u64,
    pub max_bytes: Option<u64>,
    pub max_episodes: Option<usize>,
    pub wishlist_only: bool,
    pub enabled: bool,
    pub last_run_epoch_secs: Option<u64>,
    #[serde(default)]
    pub last_status: Option<String>,
    #[serde(default)]
    pub last_error: Option<String>,
    #[serde(default)]
    pub run_count: u64,
    #[serde(default)]
    pub in_progress_until_epoch_secs: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScheduleRunRecord {
    pub id: String,
    pub label: String,
    pub kind: String,
    pub trigger: String, // "unattended" | "manual"
    pub started_epoch_secs: u64,
    pub finished_epoch_secs: u64,
    pub status: String, // "completed" | "failed"
    pub items_captured: usize,
    pub output_dir: String,
    pub error: Option<String>,
}

fn store_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn atomic_write_json(path: &Path, text: &str) -> R<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!(
        "json.tmp.{}.{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
    file.write_all(text.as_bytes())
        .map_err(|e| format!("write {}: {e}", tmp.display()))?;
    file.flush()
        .map_err(|e| format!("flush {}: {e}", tmp.display()))?;
    drop(file);
    if fs::rename(&tmp, path).is_err() {
        // On Windows, rename over an existing target may fail; remove destination then rename.
        let _ = fs::remove_file(path);
        if let Err(err) = fs::rename(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("Cannot replace {}: {err}", path.display()));
        }
    }
    Ok(())
}

fn data_dir_for(input: &Value) -> PathBuf {
    if let Some(dir) = input.get("data_dir").and_then(Value::as_str) {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }
    crate::overrides::resolve_data_dir(&crate::overrides::load_extra_settings()).value
}

fn wishlist_file(data_dir: &Path) -> PathBuf {
    data_dir.join("radio_wishlist.json")
}

fn schedule_file(data_dir: &Path) -> PathBuf {
    data_dir.join("radio_schedules.json")
}

fn schedule_history_file(data_dir: &Path) -> PathBuf {
    data_dir.join("radio_schedule_history.json")
}

fn load_wishlist(data_dir: &Path) -> R<Vec<WishlistEntry>> {
    let path = wishlist_file(data_dir);
    match fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str(&text)
            .map_err(|e| format!("Invalid wishlist store {}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("Cannot read wishlist store {}: {e}", path.display())),
    }
}

fn save_wishlist(data_dir: &Path, items: &[WishlistEntry]) -> R<()> {
    let path = wishlist_file(data_dir);
    let text = serde_json::to_string_pretty(items)
        .map_err(|e| format!("Cannot serialize wishlist: {e}"))?;
    atomic_write_json(&path, &format!("{text}\n"))
}

fn load_schedules(data_dir: &Path) -> R<Vec<ScheduleEntry>> {
    let path = schedule_file(data_dir);
    match fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str(&text)
            .map_err(|e| format!("Invalid schedule store {}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("Cannot read schedule store {}: {e}", path.display())),
    }
}

fn save_schedules(data_dir: &Path, items: &[ScheduleEntry]) -> R<()> {
    let path = schedule_file(data_dir);
    let text = serde_json::to_string_pretty(items)
        .map_err(|e| format!("Cannot serialize schedules: {e}"))?;
    atomic_write_json(&path, &format!("{text}\n"))
}

fn load_schedule_history(data_dir: &Path) -> R<Vec<ScheduleRunRecord>> {
    let path = schedule_history_file(data_dir);
    match fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str(&text)
            .map_err(|e| format!("Invalid schedule history {}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("Cannot read schedule history {}: {e}", path.display())),
    }
}

fn save_schedule_history(data_dir: &Path, items: &[ScheduleRunRecord]) -> R<()> {
    let path = schedule_history_file(data_dir);
    let trimmed = if items.len() > MAX_HISTORY_RECORDS {
        &items[items.len() - MAX_HISTORY_RECORDS..]
    } else {
        items
    };
    let text = serde_json::to_string_pretty(trimmed)
        .map_err(|e| format!("Cannot serialize schedule history: {e}"))?;
    atomic_write_json(&path, &format!("{text}\n"))
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Unattended Background Recording Scheduler (Lease-Safe, Durable, Auto-Start)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct SchedulerStats {
    ticks: AtomicU64,
    last_tick_epoch_secs: AtomicU64,
    unattended_runs_completed: AtomicU64,
    unattended_runs_failed: AtomicU64,
    active_jobs: AtomicU64,
}

struct RunningScheduler {
    data_dir: PathBuf,
    poll_interval_ms: u64,
    started_epoch_secs: u64,
    stop: Arc<(Mutex<bool>, Condvar)>,
    stats: Arc<SchedulerStats>,
    handle: Option<std::thread::JoinHandle<()>>,
    holders: usize,
}

fn scheduler_slot() -> &'static Mutex<Option<RunningScheduler>> {
    static SLOT: OnceLock<Mutex<Option<RunningScheduler>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

/// Execute all currently due schedules in `data_dir` using atomic expiring
/// ownership leases so concurrent scheduler ticks or manual runs never
/// double-record the same job.
pub fn execute_due_schedules(
    data_dir: &Path,
    now: u64,
    timeout_ms: u64,
    trigger: &str,
) -> R<Vec<Value>> {
    let lease_secs = (timeout_ms / 1000).max(5).saturating_add(60);
    let (claimed, wishlist_snapshot) = {
        let _guard = store_lock().lock().unwrap_or_else(|p| p.into_inner());
        let mut schedules = load_schedules(data_dir)?;
        let wishlist = load_wishlist(data_dir)?;
        let mut claimed = Vec::new();
        for sched in schedules.iter_mut() {
            if !sched.enabled || sched.next_run_epoch_secs > now {
                continue;
            }
            if sched
                .in_progress_until_epoch_secs
                .is_some_and(|exp| exp > now)
            {
                continue;
            }
            sched.in_progress_until_epoch_secs = Some(now.saturating_add(lease_secs));
            sched.last_status = Some("running".to_owned());
            claimed.push(sched.clone());
        }
        if !claimed.is_empty() {
            save_schedules(data_dir, &schedules)?;
        }
        (claimed, wishlist)
    };

    if claimed.is_empty() {
        return Ok(Vec::new());
    }

    // Execute claimed due jobs concurrently when multiple stations/podcasts are due at once.
    let outcomes: Vec<(ScheduleEntry, u64, u64, R<Value>, Vec<WishlistEntry>)> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = claimed
                .into_iter()
                .map(|sched| {
                    let mut local_wl = wishlist_snapshot.clone();
                    scope.spawn(move || {
                        let started = now_epoch_secs().max(now);
                        let outcome = if sched.kind == "podcast" {
                            download_podcast_episodes(
                                &sched.url,
                                Path::new(&sched.output_dir),
                                sched.max_episodes.unwrap_or(1),
                                timeout_ms,
                            )
                        } else {
                            let cfg = RadioCaptureConfig {
                                url: sched.url.clone(),
                                output_dir: PathBuf::from(&sched.output_dir),
                                station_name: Some(sched.label.clone()),
                                split_on_metadata: true,
                                write_tags: true,
                                wishlist_only: sched.wishlist_only,
                                max_bytes: sched.max_bytes,
                                max_tracks: None,
                                timeout_ms,
                            };
                            capture_radio_station(&cfg, &mut local_wl).map(|r| json!(r))
                        };
                        let finished = now_epoch_secs().max(started);
                        (sched, started, finished, outcome, local_wl)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        (
                            ScheduleEntry {
                                id: "unknown".into(),
                                label: "unknown".into(),
                                kind: "radio".into(),
                                url: String::new(),
                                output_dir: String::new(),
                                next_run_epoch_secs: now,
                                interval_minutes: 0,
                                max_bytes: None,
                                max_episodes: None,
                                wishlist_only: false,
                                enabled: false,
                                last_run_epoch_secs: None,
                                last_status: None,
                                last_error: None,
                                run_count: 0,
                                in_progress_until_epoch_secs: None,
                            },
                            now,
                            now,
                            Err("Scheduled capture worker panicked".into()),
                            Vec::new(),
                        )
                    })
                })
                .collect()
        });

    let mut runs = Vec::with_capacity(outcomes.len());
    {
        let _guard = store_lock().lock().unwrap_or_else(|p| p.into_inner());
        let mut schedules = load_schedules(data_dir)?;
        let mut wishlist = load_wishlist(data_dir)?;
        let mut history = load_schedule_history(data_dir).unwrap_or_default();

        for (claimed_sched, started, finished, outcome, local_wl) in outcomes {
            // Merge wishlist fulfillments cleanly without overwriting concurrent edits.
            for src in &local_wl {
                if let Some(dst) = wishlist.iter_mut().find(|w| w.id == src.id) {
                    let prev_snap = wishlist_snapshot
                        .iter()
                        .find(|w| w.id == src.id)
                        .map_or(0, |w| w.fulfilled_count);
                    let delta = src.fulfilled_count.saturating_sub(prev_snap);
                    if delta > 0 {
                        dst.fulfilled_count = dst.fulfilled_count.saturating_add(delta);
                        if src.last_output.is_some() {
                            dst.last_output = src.last_output.clone();
                        }
                    }
                }
            }

            let effective_ts = if trigger == "manual" { now } else { finished };
            match outcome {
                Ok(result) => {
                    let items_captured = if claimed_sched.kind == "podcast" {
                        result["episodes_downloaded"].as_u64().unwrap_or(0) as usize
                    } else {
                        result["tracks"].as_array().map_or(0, Vec::len)
                    };
                    if let Some(sched) = schedules.iter_mut().find(|s| s.id == claimed_sched.id) {
                        sched.in_progress_until_epoch_secs = None;
                        sched.last_run_epoch_secs = Some(effective_ts);
                        sched.last_status = Some("completed".to_owned());
                        sched.last_error = None;
                        sched.run_count = sched.run_count.saturating_add(1);
                        if sched.interval_minutes > 0 {
                            sched.next_run_epoch_secs = effective_ts
                                .saturating_add(sched.interval_minutes.saturating_mul(60));
                        } else {
                            sched.enabled = false;
                        }
                    }
                    history.push(ScheduleRunRecord {
                        id: claimed_sched.id.clone(),
                        label: claimed_sched.label.clone(),
                        kind: claimed_sched.kind.clone(),
                        trigger: trigger.to_owned(),
                        started_epoch_secs: started,
                        finished_epoch_secs: finished,
                        status: "completed".to_owned(),
                        items_captured,
                        output_dir: claimed_sched.output_dir.clone(),
                        error: None,
                    });
                    runs.push(json!({
                        "id": claimed_sched.id,
                        "status": "completed",
                        "trigger": trigger,
                        "items_captured": items_captured,
                        "result": result,
                    }));
                }
                Err(err) => {
                    if let Some(sched) = schedules.iter_mut().find(|s| s.id == claimed_sched.id) {
                        sched.in_progress_until_epoch_secs = None;
                        sched.last_run_epoch_secs = Some(effective_ts);
                        sched.last_status = Some("failed".to_owned());
                        sched.last_error = Some(err.clone());
                        if trigger == "unattended" {
                            let backoff = if sched.interval_minutes > 0 {
                                sched.interval_minutes.saturating_mul(60)
                            } else {
                                60
                            };
                            sched.next_run_epoch_secs = effective_ts.saturating_add(backoff);
                        }
                    }
                    history.push(ScheduleRunRecord {
                        id: claimed_sched.id.clone(),
                        label: claimed_sched.label.clone(),
                        kind: claimed_sched.kind.clone(),
                        trigger: trigger.to_owned(),
                        started_epoch_secs: started,
                        finished_epoch_secs: finished,
                        status: "failed".to_owned(),
                        items_captured: 0,
                        output_dir: claimed_sched.output_dir.clone(),
                        error: Some(err.clone()),
                    });
                    runs.push(json!({
                        "id": claimed_sched.id,
                        "status": "failed",
                        "trigger": trigger,
                        "error": err,
                    }));
                }
            }
        }
        save_schedules(data_dir, &schedules)?;
        save_wishlist(data_dir, &wishlist)?;
        save_schedule_history(data_dir, &history)?;
    }

    Ok(runs)
}

fn spawn_scheduler_thread(
    data_dir: PathBuf,
    poll_interval_ms: u64,
    stop: Arc<(Mutex<bool>, Condvar)>,
    stats: Arc<SchedulerStats>,
) -> std::thread::JoinHandle<()> {
    let builder = std::thread::Builder::new().name("radio-podcast-scheduler".into());
    let work = move || {
        loop {
            {
                let (lock, _) = &*stop;
                if *lock.lock().unwrap_or_else(|p| p.into_inner()) {
                    break;
                }
            }
            let now = now_epoch_secs();
            stats.ticks.fetch_add(1, Ordering::Relaxed);
            stats.last_tick_epoch_secs.store(now, Ordering::Relaxed);

            stats.active_jobs.fetch_add(1, Ordering::Relaxed);
            let run_res = execute_due_schedules(&data_dir, now, DEFAULT_TIMEOUT_MS, "unattended");
            stats.active_jobs.fetch_sub(1, Ordering::Relaxed);
            if let Ok(runs) = run_res {
                for r in &runs {
                    if r["status"].as_str() == Some("completed") {
                        stats.unattended_runs_completed.fetch_add(1, Ordering::Relaxed);
                    } else {
                        stats.unattended_runs_failed.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }

            // Compute exact sleep interval: wake at poll_interval_ms or sooner if a schedule is imminent.
            let mut wait_ms = poll_interval_ms;
            if let Ok(schedules) = load_schedules(&data_dir) {
                let cur = now_epoch_secs();
                if let Some(soonest) = schedules
                    .iter()
                    .filter(|s| s.enabled && s.in_progress_until_epoch_secs.is_none_or(|e| e <= cur))
                    .map(|s| s.next_run_epoch_secs)
                    .min()
                {
                    let delta_ms = soonest.saturating_sub(cur).saturating_mul(1_000);
                    wait_ms = wait_ms.min(delta_ms.max(MIN_SCHEDULER_POLL_MS));
                }
            }
            let (lock, cvar) = &*stop;
            let guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            if *guard {
                break;
            }
            let _ = cvar.wait_timeout(guard, Duration::from_millis(wait_ms));
        }
    };
    builder
        .spawn(work)
        .unwrap_or_else(|_| std::thread::spawn(|| {}))
}

/// Start (or attach to) the unattended background recording scheduler for `data_dir`.
pub fn ensure_background_scheduler_started(data_dir: PathBuf, poll_interval_ms: u64) -> Value {
    let clamped_poll = poll_interval_ms.clamp(MIN_SCHEDULER_POLL_MS, MAX_SCHEDULER_POLL_MS);
    let mut old_to_join: Option<std::thread::JoinHandle<()>> = None;
    {
        let mut slot = scheduler_slot().lock().unwrap_or_else(|p| p.into_inner());
        let needs_restart = match slot.as_ref() {
            Some(running) => {
                running.data_dir != data_dir || running.poll_interval_ms != clamped_poll
            }
            None => true,
        };
        if !needs_restart {
            if let Some(running) = slot.as_mut() {
                running.holders = running.holders.saturating_add(1);
                let (_, cvar) = &*running.stop;
                cvar.notify_all();
            }
        } else {
            if let Some(mut prev) = slot.take() {
                let (lock, cvar) = &*prev.stop;
                *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
                cvar.notify_all();
                old_to_join = prev.handle.take();
            }
            let stop = Arc::new((Mutex::new(false), Condvar::new()));
            let stats = Arc::new(SchedulerStats::default());
            let handle = spawn_scheduler_thread(
                data_dir.clone(),
                clamped_poll,
                Arc::clone(&stop),
                Arc::clone(&stats),
            );
            *slot = Some(RunningScheduler {
                data_dir: data_dir.clone(),
                poll_interval_ms: clamped_poll,
                started_epoch_secs: now_epoch_secs(),
                stop,
                stats,
                handle: Some(handle),
                holders: 1,
            });
        }
    }
    if let Some(h) = old_to_join {
        let _ = h.join();
    }
    background_scheduler_status(&data_dir)
}

/// Wake the running background scheduler immediately (called when a schedule is added/updated).
pub fn notify_scheduler() {
    let slot = scheduler_slot().lock().unwrap_or_else(|p| p.into_inner());
    if let Some(running) = slot.as_ref() {
        let (_, cvar) = &*running.stop;
        cvar.notify_all();
    }
}

/// Stop the background recording scheduler cleanly and join its worker thread.
pub fn stop_background_scheduler() -> Value {
    let (data_dir, handle) = {
        let mut slot = scheduler_slot().lock().unwrap_or_else(|p| p.into_inner());
        if let Some(mut running) = slot.take() {
            let (lock, cvar) = &*running.stop;
            *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
            cvar.notify_all();
            (running.data_dir, running.handle.take())
        } else {
            (
                crate::overrides::resolve_data_dir(&crate::overrides::load_extra_settings()).value,
                None,
            )
        }
    };
    if let Some(h) = handle {
        let _ = h.join();
    }
    background_scheduler_status(&data_dir)
}

/// Return truthful live status for the unattended recording scheduler.
pub fn background_scheduler_status(data_dir: &Path) -> Value {
    let schedules = load_schedules(data_dir).unwrap_or_default();
    let history = load_schedule_history(data_dir).unwrap_or_default();
    let now = now_epoch_secs();
    let due_count = schedules
        .iter()
        .filter(|s| s.enabled && s.next_run_epoch_secs <= now)
        .count();
    let next_due = schedules
        .iter()
        .filter(|s| s.enabled)
        .map(|s| s.next_run_epoch_secs)
        .min();
    let recent_runs: Vec<ScheduleRunRecord> = history.into_iter().rev().take(10).collect();

    let slot = scheduler_slot().lock().unwrap_or_else(|p| p.into_inner());
    if let Some(running) = slot.as_ref() {
        let last_tick = running.stats.last_tick_epoch_secs.load(Ordering::Relaxed);
        json!({
            "running": true,
            "data_dir": running.data_dir.to_string_lossy(),
            "poll_interval_ms": running.poll_interval_ms,
            "started_epoch_secs": running.started_epoch_secs,
            "ticks": running.stats.ticks.load(Ordering::Relaxed),
            "last_tick_epoch_secs": (last_tick > 0).then_some(last_tick),
            "unattended_runs_completed": running.stats.unattended_runs_completed.load(Ordering::Relaxed),
            "unattended_runs_failed": running.stats.unattended_runs_failed.load(Ordering::Relaxed),
            "active_jobs": running.stats.active_jobs.load(Ordering::Relaxed),
            "schedules_due": due_count,
            "next_due_epoch_secs": next_due,
            "recent_runs": recent_runs,
        })
    } else {
        json!({
            "running": false,
            "data_dir": data_dir.to_string_lossy(),
            "poll_interval_ms": DEFAULT_SCHEDULER_POLL_MS,
            "started_epoch_secs": Value::Null,
            "ticks": 0,
            "last_tick_epoch_secs": Value::Null,
            "unattended_runs_completed": 0,
            "unattended_runs_failed": 0,
            "active_jobs": 0,
            "schedules_due": due_count,
            "next_due_epoch_secs": next_due,
            "recent_runs": recent_runs,
        })
    }
}

/// RAII lifecycle guard that keeps the unattended recording scheduler running
/// for the lifetime of the desktop app or headless `--serve` server and stops
/// it cleanly when dropped.
pub struct SchedulerGuard {
    active: bool,
}

impl SchedulerGuard {
    pub fn start(data_dir: PathBuf, poll_interval_ms: u64) -> Self {
        let _ = ensure_background_scheduler_started(data_dir, poll_interval_ms);
        Self { active: true }
    }
}

impl Drop for SchedulerGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let handle = {
            let mut slot = scheduler_slot().lock().unwrap_or_else(|p| p.into_inner());
            if let Some(running) = slot.as_mut() {
                running.holders = running.holders.saturating_sub(1);
                if running.holders == 0 {
                    let mut taken = slot.take().unwrap();
                    let (lock, cvar) = &*taken.stop;
                    *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
                    cvar.notify_all();
                    taken.handle.take()
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(h) = handle {
            let _ = h.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Live Radio Capture & Song Splitting
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct RadioCaptureConfig {
    pub url: String,
    pub output_dir: PathBuf,
    pub station_name: Option<String>,
    pub split_on_metadata: bool,
    pub write_tags: bool,
    pub wishlist_only: bool,
    pub max_bytes: Option<u64>,
    pub max_tracks: Option<usize>,
    pub timeout_ms: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct CapturedRadioTrack {
    pub station: String,
    pub genre: String,
    pub artist: String,
    pub title: String,
    pub path: String,
    pub format: String,
    pub bytes: u64,
    pub matched_wishlist_ids: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RadioCaptureReport {
    pub url: String,
    pub station: String,
    pub genre: String,
    pub bitrate_kbps: Option<u32>,
    pub icy_metaint: usize,
    pub format: String,
    pub total_audio_bytes: u64,
    pub metadata_events: usize,
    pub tracks: Vec<CapturedRadioTrack>,
}

struct ActiveTrackWriter {
    path: PathBuf,
    file: File,
    artist: String,
    title: String,
    bytes: u64,
    matched_wishlist_ids: Vec<String>,
}

/// Capture an Icecast / Shoutcast ICY radio stream, cleanly de-interleaving
/// `icy-metaint` metadata blocks, splitting songs on `StreamTitle` changes,
/// tagging MP3 outputs with ID3v2.3 metadata, and fulfilling wishlist matches.
pub fn capture_radio_station(
    cfg: &RadioCaptureConfig,
    wishlist: &mut [WishlistEntry],
) -> R<RadioCaptureReport> {
    crate::tape_media::validate_no_parent_or_control(&cfg.output_dir, "output_dir")?;
    fs::create_dir_all(&cfg.output_dir)
        .map_err(|e| format!("create {}: {e}", cfg.output_dir.display()))?;
    let timeout = Duration::from_millis(cfg.timeout_ms.max(500));
    let mut resp = open_http_stream(&cfg.url, true, timeout)?;
    let content_type = resp
        .headers
        .get("content-type")
        .cloned()
        .unwrap_or_default();
    let ext = audio_extension_from_content_type(&content_type)?;
    let station = cfg
        .station_name
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| resp.headers.get("icy-name").cloned())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "Internet Radio".to_owned());
    let genre = resp
        .headers
        .get("icy-genre")
        .cloned()
        .unwrap_or_default();
    let bitrate_kbps = resp
        .headers
        .get("icy-br")
        .and_then(|s| s.parse::<u32>().ok());
    let metaint = resp
        .headers
        .get("icy-metaint")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);

    let mut total_audio_bytes = 0u64;
    let mut metadata_events = 0usize;
    let mut tracks: Vec<CapturedRadioTrack> = Vec::new();
    let mut current_title = String::new();
    let mut current_artist = String::new();
    let mut active: Option<ActiveTrackWriter> = None;
    let mut track_seq = 0usize;

    let open_track = |artist: &str,
                      title: &str,
                      station: &str,
                      genre: &str,
                      seq: usize,
                      wishlist: &[WishlistEntry]|
     -> R<Option<ActiveTrackWriter>> {
        let matched: Vec<String> = wishlist
            .iter()
            .filter(|w| w.matches(artist, title, station))
            .map(|w| w.id.clone())
            .collect();
        if cfg.wishlist_only && matched.is_empty() {
            return Ok(None);
        }
        let raw_stem = if !artist.is_empty() && !title.is_empty() {
            format!("{artist} - {title}")
        } else if !title.is_empty() {
            title.to_owned()
        } else {
            format!("{station} Track {:03}", seq + 1)
        };
        let stem = sanitize_filename(&raw_stem, "radio_track");
        let path = unique_track_path(&cfg.output_dir, &stem, ext)?;
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut written = 0u64;
        if cfg.write_tags && ext == "mp3" {
            let tag = build_id3v23_tag(
                if title.is_empty() { &stem } else { title },
                artist,
                station,
                genre,
            );
            if !tag.is_empty() {
                file.write_all(&tag)
                    .map_err(|e| format!("write {}: {e}", path.display()))?;
                written += tag.len() as u64;
            }
        }
        Ok(Some(ActiveTrackWriter {
            path,
            file,
            artist: artist.to_owned(),
            title: if title.is_empty() { stem } else { title.to_owned() },
            bytes: written,
            matched_wishlist_ids: matched,
        }))
    };

    let finish_track = |writer: ActiveTrackWriter,
                        tracks: &mut Vec<CapturedRadioTrack>,
                        wishlist: &mut [WishlistEntry]|
     -> R<()> {
        let ActiveTrackWriter {
            path,
            mut file,
            artist,
            title,
            bytes,
            matched_wishlist_ids,
        } = writer;
        file.flush()
            .map_err(|e| format!("flush {}: {e}", path.display()))?;
        drop(file);
        if bytes == 0 {
            let _ = fs::remove_file(&path);
            return Ok(());
        }
        let path_str = path.to_string_lossy().into_owned();
        for id in &matched_wishlist_ids {
            if let Some(entry) = wishlist.iter_mut().find(|w| &w.id == id) {
                entry.fulfilled_count += 1;
                entry.last_output = Some(path_str.clone());
            }
        }
        tracks.push(CapturedRadioTrack {
            station: station.clone(),
            genre: genre.clone(),
            artist,
            title,
            path: path_str,
            format: ext.to_owned(),
            bytes,
            matched_wishlist_ids,
        });
        Ok(())
    };

    let mut until_meta = metaint;
    let mut buf = [0u8; READ_CHUNK_BYTES];
    loop {
        if let Some(limit) = cfg.max_bytes {
            if total_audio_bytes >= limit {
                break;
            }
        }
        if let Some(max_t) = cfg.max_tracks {
            if tracks.len() >= max_t {
                break;
            }
        }
        let max_read = if metaint > 0 {
            buf.len().min(until_meta.max(1))
        } else {
            buf.len()
        };
        let max_read = match cfg.max_bytes {
            Some(limit) => max_read.min((limit - total_audio_bytes) as usize),
            None => max_read,
        };
        if max_read == 0 {
            break;
        }
        let n = match resp.reader.read(&mut buf[..max_read]) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) && total_audio_bytes > 0 =>
            {
                break;
            }
            Err(e) => {
                if let Some(w) = active.take() {
                    let _ = finish_track(w, &mut tracks, wishlist);
                }
                return Err(format!("Radio stream read error: {e}"));
            }
        };
        if active.is_none() && (!cfg.wishlist_only || !current_title.is_empty()) {
            active = open_track(
                &current_artist,
                &current_title,
                &station,
                &genre,
                track_seq,
                wishlist,
            )?;
            if active.is_some() {
                track_seq += 1;
            }
        }
        if let Some(w) = active.as_mut() {
            w.file
                .write_all(&buf[..n])
                .map_err(|e| format!("write {}: {e}", w.path.display()))?;
            w.bytes += n as u64;
        }
        total_audio_bytes += n as u64;
        if metaint > 0 {
            until_meta = until_meta.saturating_sub(n);
            if until_meta == 0 {
                let mut len_byte = [0u8; 1];
                match resp.reader.read_exact(&mut len_byte) {
                    Ok(()) => {}
                    Err(_) => break,
                }
                let meta_len = usize::from(len_byte[0]) * 16;
                if meta_len > 0 {
                    let mut meta_buf = vec![0u8; meta_len];
                    if resp.reader.read_exact(&mut meta_buf).is_err() {
                        break;
                    }
                    if let Some(stream_title) = parse_icy_stream_title(&meta_buf) {
                        metadata_events += 1;
                        let (artist, title) = split_artist_title(&stream_title);
                        let changed = artist != current_artist || title != current_title;
                        if changed {
                            current_artist = artist;
                            current_title = title;
                            if cfg.split_on_metadata {
                                if let Some(w) = active.take() {
                                    finish_track(w, &mut tracks, wishlist)?;
                                }
                                if cfg.max_tracks.is_some_and(|m| tracks.len() >= m) {
                                    break;
                                }
                                active = open_track(
                                    &current_artist,
                                    &current_title,
                                    &station,
                                    &genre,
                                    track_seq,
                                    wishlist,
                                )?;
                                if active.is_some() {
                                    track_seq += 1;
                                }
                            }
                        }
                    }
                }
                until_meta = metaint;
            }
        }
    }

    if let Some(w) = active.take() {
        finish_track(w, &mut tracks, wishlist)?;
    }
    if total_audio_bytes == 0 {
        return Err(format!("Radio stream {0} delivered zero audio bytes", cfg.url));
    }

    Ok(RadioCaptureReport {
        url: cfg.url.clone(),
        station,
        genre,
        bitrate_kbps,
        icy_metaint: metaint,
        format: ext.to_owned(),
        total_audio_bytes,
        metadata_events,
        tracks,
    })
}

/// Capture multiple radio stations in parallel across bounded worker threads.
pub fn capture_radio_parallel(
    configs: &[RadioCaptureConfig],
    wishlist: &mut [WishlistEntry],
) -> R<Vec<RadioCaptureReport>> {
    if configs.is_empty() {
        return Err("Provide at least one station to capture in parallel".into());
    }
    let snapshot: Vec<WishlistEntry> = wishlist.to_vec();
    let results: Vec<R<(RadioCaptureReport, Vec<WishlistEntry>)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = configs
            .iter()
            .map(|cfg| {
                let mut local_wishlist = snapshot.clone();
                scope.spawn(move || {
                    let report = capture_radio_station(cfg, &mut local_wishlist)?;
                    Ok((report, local_wishlist))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().map_err(|_| "Station capture worker panicked".to_owned())?)
            .collect()
    });
    let mut reports = Vec::with_capacity(results.len());
    for res in results {
        let (report, local_wl) = res?;
        for (dst, src) in wishlist.iter_mut().zip(local_wl.iter()) {
            let delta = src.fulfilled_count.saturating_sub(dst.fulfilled_count);
            if delta > 0 {
                dst.fulfilled_count += delta;
                if src.last_output.is_some() {
                    dst.last_output = src.last_output.clone();
                }
            }
        }
        reports.push(report);
    }
    Ok(reports)
}

// ---------------------------------------------------------------------------
// Podcast RSS 2.0 / Atom Feed Parser & Episode Downloader
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct PodcastEpisode {
    pub title: String,
    pub enclosure_url: String,
    pub mime_type: String,
    pub declared_length: Option<u64>,
    pub pub_date: String,
    pub duration: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct PodcastFeed {
    pub title: String,
    pub feed_url: String,
    pub episodes: Vec<PodcastEpisode>,
}

fn decode_xml_entities(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        rest = &rest[pos + 1..];
        if let Some(end) = rest.find(';') {
            let ent = &rest[..end];
            match ent {
                "amp" => out.push('&'),
                "lt" => out.push('<'),
                "gt" => out.push('>'),
                "quot" => out.push('"'),
                "apos" => out.push('\''),
                _ if ent.starts_with('#') => {
                    let code = if let Some(hex) = ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X")) {
                        u32::from_str_radix(hex, 16).ok()
                    } else {
                        ent[1..].parse::<u32>().ok()
                    };
                    if let Some(ch) = code.and_then(char::from_u32) {
                        out.push(ch);
                    }
                }
                _ => {
                    out.push('&');
                    out.push_str(ent);
                    out.push(';');
                }
            }
            rest = &rest[end + 1..];
        } else {
            out.push('&');
            break;
        }
    }
    out.push_str(rest);
    out
}

fn extract_tag_text(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut search = xml;
    while let Some(start) = search.find(&open) {
        let after = &search[start + open.len()..];
        let next = after.as_bytes().first().copied();
        if !matches!(next, Some(b'>' | b' ' | b'\t' | b'\r' | b'\n')) {
            search = after;
            continue;
        }
        let gt = after.find('>')?;
        let body_start = &after[gt + 1..];
        let end = body_start.find(&close)?;
        let raw = body_start[..end].trim();
        let unboxed = if let Some(cdata) = raw.strip_prefix("<![CDATA[").and_then(|s| s.strip_suffix("]]>")) {
            cdata.trim().to_owned()
        } else {
            decode_xml_entities(raw)
        };
        return Some(unboxed);
    }
    None
}

fn extract_attr(tag_text: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{attr}={quote}");
        if let Some(pos) = tag_text.find(&needle) {
            let rest = &tag_text[pos + needle.len()..];
            if let Some(end) = rest.find(quote) {
                return Some(decode_xml_entities(&rest[..end]));
            }
        }
    }
    None
}

/// Parse an RSS 2.0 or Atom podcast XML document into its show title and episodes.
pub fn parse_podcast_feed_xml(xml: &str, feed_url: &str) -> R<PodcastFeed> {
    let is_rss = xml.contains("<rss") || xml.contains("<channel");
    let is_atom = xml.contains("<feed");
    if !is_rss && !is_atom {
        return Err("Document is neither an RSS 2.0 nor an Atom podcast feed".into());
    }
    let show_title = extract_tag_text(xml, "title")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "Podcast".to_owned());
    let mut episodes = Vec::new();
    let item_tag = if is_rss { "item" } else { "entry" };
    let open_needle = format!("<{item_tag}");
    let close_needle = format!("</{item_tag}>");
    let mut cursor = xml;
    while let Some(pos) = cursor.find(&open_needle) {
        let after = &cursor[pos + open_needle.len()..];
        if !matches!(
            after.as_bytes().first().copied(),
            Some(b'>' | b' ' | b'\t' | b'\r' | b'\n')
        ) {
            cursor = after;
            continue;
        }
        let Some(gt) = after.find('>') else { break };
        let body = &after[gt + 1..];
        let Some(end) = body.find(&close_needle) else { break };
        let chunk = &body[..end];
        cursor = &body[end + close_needle.len()..];

        let title = extract_tag_text(chunk, "title")
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("Episode {}", episodes.len() + 1));
        let pub_date = extract_tag_text(chunk, "pubDate")
            .or_else(|| extract_tag_text(chunk, "published"))
            .or_else(|| extract_tag_text(chunk, "updated"))
            .unwrap_or_default();
        let duration = extract_tag_text(chunk, "itunes:duration").unwrap_or_default();

        // RSS <enclosure url="..." type="..." length="..."/> or Atom <link rel="enclosure" href="..."/>
        let mut enclosure_url = None;
        let mut mime_type = String::new();
        let mut declared_length = None;
        if let Some(enc_pos) = chunk.find("<enclosure") {
            if let Some(enc_end) = chunk[enc_pos..].find('>') {
                let tag = &chunk[enc_pos..enc_pos + enc_end + 1];
                enclosure_url = extract_attr(tag, "url");
                mime_type = extract_attr(tag, "type").unwrap_or_default();
                declared_length = extract_attr(tag, "length").and_then(|s| s.parse::<u64>().ok());
            }
        }
        if enclosure_url.is_none() {
            let mut lcur = chunk;
            while let Some(lp) = lcur.find("<link") {
                let Some(le) = lcur[lp..].find('>') else { break };
                let tag = &lcur[lp..lp + le + 1];
                if extract_attr(tag, "rel").as_deref() == Some("enclosure") {
                    enclosure_url = extract_attr(tag, "href");
                    mime_type = extract_attr(tag, "type").unwrap_or_default();
                    declared_length = extract_attr(tag, "length").and_then(|s| s.parse::<u64>().ok());
                    break;
                }
                lcur = &lcur[lp + le + 1..];
            }
        }
        if let Some(url) = enclosure_url.filter(|u| !u.trim().is_empty()) {
            episodes.push(PodcastEpisode {
                title,
                enclosure_url: url,
                mime_type,
                declared_length,
                pub_date,
                duration,
            });
        }
    }
    Ok(PodcastFeed {
        title: show_title,
        feed_url: feed_url.to_owned(),
        episodes,
    })
}

pub fn probe_podcast_feed(feed_url: &str, timeout_ms: u64) -> R<PodcastFeed> {
    let mut resp = open_http_stream(feed_url, false, Duration::from_millis(timeout_ms.max(500)))?;
    let bytes = read_http_body_bounded(&mut resp, 16 << 20)?;
    let xml = String::from_utf8_lossy(&bytes);
    parse_podcast_feed_xml(&xml, feed_url)
}

fn extension_for_episode(ep: &PodcastEpisode) -> &'static str {
    if let Ok(ext) = audio_extension_from_content_type(&ep.mime_type) {
        if !ep.mime_type.trim().is_empty() {
            return ext;
        }
    }
    let path_part = ep.enclosure_url.split('?').next().unwrap_or("");
    let ext = Path::new(path_part)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "m4a" | "mp4" => "m4a",
        "aac" => "aac",
        "ogg" | "opus" => "ogg",
        "flac" => "flac",
        "wav" => "wav",
        _ => "mp3",
    }
}

pub fn download_podcast_episodes(
    feed_url: &str,
    output_dir: &Path,
    max_episodes: usize,
    timeout_ms: u64,
) -> R<Value> {
    crate::tape_media::validate_no_parent_or_control(output_dir, "output_dir")?;
    let feed = probe_podcast_feed(feed_url, timeout_ms)?;
    if feed.episodes.is_empty() {
        return Err(format!("Podcast feed {} lists no downloadable episodes", feed_url));
    }
    let show_folder = output_dir
        .join("Podcasts")
        .join(sanitize_filename(&feed.title, "Podcast"));
    fs::create_dir_all(&show_folder)
        .map_err(|e| format!("create {}: {e}", show_folder.display()))?;
    let timeout = Duration::from_millis(timeout_ms.max(500));
    let mut downloaded = Vec::new();
    let take_count = max_episodes.max(1).min(feed.episodes.len());
    for ep in feed.episodes.iter().take(take_count) {
        let ext = extension_for_episode(ep);
        let stem = sanitize_filename(&ep.title, "episode");
        let dest = unique_track_path(&show_folder, &stem, ext)?;
        let mut resp = open_http_stream(&ep.enclosure_url, false, timeout)?;
        let bytes = stream_http_body_to_file(&mut resp, &dest)?;
        downloaded.push(json!({
            "title": ep.title,
            "url": ep.enclosure_url,
            "path": dest.to_string_lossy(),
            "format": ext,
            "bytes": bytes,
            "pub_date": ep.pub_date,
            "duration": ep.duration,
        }));
    }
    Ok(json!({
        "action": "podcast_download",
        "show": feed.title,
        "feed_url": feed.feed_url,
        "output_dir": show_folder.to_string_lossy(),
        "episodes_found": feed.episodes.len(),
        "episodes_downloaded": downloaded.len(),
        "episodes": downloaded,
    }))
}

// ---------------------------------------------------------------------------
// Public CLI / RPC / UI Operation Dispatch
// ---------------------------------------------------------------------------

/// Execute a radio capture, podcast capture, wishlist, or station scheduling operation.
pub fn operation(input: &Value) -> R<Value> {
    let obj = input
        .as_object()
        .ok_or("radio_podcast requires a JSON object input")?;
    let action = obj
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status")
        .trim()
        .to_ascii_lowercase();
    let data_dir = data_dir_for(input);
    let timeout_ms = obj
        .get("timeout_ms")
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_TIMEOUT_MS);

    match action.as_str() {
        "status" => {
            let wishlist = load_wishlist(&data_dir)?;
            let schedules = load_schedules(&data_dir)?;
            let now = now_epoch_secs();
            let due = schedules
                .iter()
                .filter(|s| s.enabled && s.next_run_epoch_secs <= now)
                .count();
            Ok(json!({
                "action": "status",
                "https_supported": disc_os_ffi::tls_http::available(),
                "wishlist_count": wishlist.len(),
                "schedule_count": schedules.len(),
                "schedules_due": due,
                "scheduler": background_scheduler_status(&data_dir),
                "wishlist": wishlist,
                "schedules": schedules,
            }))
        }
        "scheduler_start" => {
            let poll_ms = obj
                .get("poll_interval_ms")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_SCHEDULER_POLL_MS);
            let status = ensure_background_scheduler_started(data_dir, poll_ms);
            Ok(json!({
                "action": "scheduler_start",
                "scheduler": status,
            }))
        }
        "scheduler_stop" => {
            let status = stop_background_scheduler();
            Ok(json!({
                "action": "scheduler_stop",
                "scheduler": status,
            }))
        }
        "scheduler_status" => {
            let status = background_scheduler_status(&data_dir);
            Ok(json!({
                "action": "scheduler_status",
                "scheduler": status,
            }))
        }
        "capture_station" => {
            let url = obj
                .get("url")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("capture_station requires a non-empty url")?;
            let output_dir = obj
                .get("output_dir")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("capture_station requires output_dir")?;
            let cfg = RadioCaptureConfig {
                url: url.to_owned(),
                output_dir: PathBuf::from(output_dir),
                station_name: obj.get("station").and_then(Value::as_str).map(str::to_owned),
                split_on_metadata: obj
                    .get("split_on_metadata")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                write_tags: obj.get("write_tags").and_then(Value::as_bool).unwrap_or(true),
                wishlist_only: obj
                    .get("wishlist_only")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                max_bytes: obj.get("max_bytes").and_then(Value::as_u64),
                max_tracks: obj
                    .get("max_tracks")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize),
                timeout_ms,
            };
            let mut wishlist = load_wishlist(&data_dir)?;
            let report = capture_radio_station(&cfg, &mut wishlist)?;
            save_wishlist(&data_dir, &wishlist)?;
            Ok(json!({
                "action": "capture_station",
                "report": report,
            }))
        }
        "capture_parallel" => {
            let stations = obj
                .get("stations")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
                .ok_or("capture_parallel requires a non-empty stations array")?;
            let default_out = obj.get("output_dir").and_then(Value::as_str);
            let split_default = obj
                .get("split_on_metadata")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let tags_default = obj.get("write_tags").and_then(Value::as_bool).unwrap_or(true);
            let wl_default = obj
                .get("wishlist_only")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let max_bytes_default = obj.get("max_bytes").and_then(Value::as_u64);
            let max_tracks_default = obj
                .get("max_tracks")
                .and_then(Value::as_u64)
                .map(|n| n as usize);
            let mut cfgs = Vec::with_capacity(stations.len());
            for (idx, item) in stations.iter().enumerate() {
                let st = item
                    .as_object()
                    .ok_or("Every station entry must be an object")?;
                let url = st
                    .get("url")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or("Each station requires url")?;
                let out_dir = st
                    .get("output_dir")
                    .and_then(Value::as_str)
                    .or(default_out)
                    .ok_or("Each station requires output_dir")?;
                let station_name = st.get("station").and_then(Value::as_str).map(str::to_owned);
                let station_dir = if st.get("output_dir").is_some() {
                    PathBuf::from(out_dir)
                } else {
                    let sub = sanitize_filename(
                        station_name.as_deref().unwrap_or(&format!("station_{}", idx + 1)),
                        "station",
                    );
                    PathBuf::from(out_dir).join(sub)
                };
                cfgs.push(RadioCaptureConfig {
                    url: url.to_owned(),
                    output_dir: station_dir,
                    station_name,
                    split_on_metadata: st
                        .get("split_on_metadata")
                        .and_then(Value::as_bool)
                        .unwrap_or(split_default),
                    write_tags: st
                        .get("write_tags")
                        .and_then(Value::as_bool)
                        .unwrap_or(tags_default),
                    wishlist_only: st
                        .get("wishlist_only")
                        .and_then(Value::as_bool)
                        .unwrap_or(wl_default),
                    max_bytes: st.get("max_bytes").and_then(Value::as_u64).or(max_bytes_default),
                    max_tracks: st
                        .get("max_tracks")
                        .and_then(Value::as_u64)
                        .map(|n| n as usize)
                        .or(max_tracks_default),
                    timeout_ms,
                });
            }
            let mut wishlist = load_wishlist(&data_dir)?;
            let reports = capture_radio_parallel(&cfgs, &mut wishlist)?;
            save_wishlist(&data_dir, &wishlist)?;
            let total_tracks: usize = reports.iter().map(|r| r.tracks.len()).sum();
            Ok(json!({
                "action": "capture_parallel",
                "stations_captured": reports.len(),
                "total_tracks": total_tracks,
                "reports": reports,
            }))
        }
        "wishlist_add" => {
            let artist = obj
                .get("artist")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let title = obj
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            if artist.is_empty() && title.is_empty() {
                return Err("wishlist_add requires artist or title".into());
            }
            let station_filter = obj
                .get("station")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let mut wishlist = load_wishlist(&data_dir)?;
            let id = obj
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("wl-{}-{}", now_epoch_secs(), wishlist.len() + 1));
            if wishlist.iter().any(|w| w.id == id) {
                return Err(format!("Wishlist id {id:?} already exists"));
            }
            let entry = WishlistEntry {
                id: id.clone(),
                artist,
                title,
                station_filter,
                fulfilled_count: 0,
                last_output: None,
            };
            wishlist.push(entry.clone());
            save_wishlist(&data_dir, &wishlist)?;
            Ok(json!({
                "action": "wishlist_add",
                "entry": entry,
                "wishlist_count": wishlist.len(),
            }))
        }
        "wishlist_list" => {
            let wishlist = load_wishlist(&data_dir)?;
            Ok(json!({
                "action": "wishlist_list",
                "wishlist_count": wishlist.len(),
                "wishlist": wishlist,
            }))
        }
        "wishlist_remove" => {
            let id = obj
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("wishlist_remove requires id")?;
            let mut wishlist = load_wishlist(&data_dir)?;
            let before = wishlist.len();
            wishlist.retain(|w| w.id != id);
            if wishlist.len() == before {
                return Err(format!("Wishlist id {id:?} not found"));
            }
            save_wishlist(&data_dir, &wishlist)?;
            Ok(json!({
                "action": "wishlist_remove",
                "removed": id,
                "wishlist_count": wishlist.len(),
            }))
        }
        "podcast_probe" => {
            let url = obj
                .get("url")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("podcast_probe requires url")?;
            let feed = probe_podcast_feed(url, timeout_ms)?;
            Ok(json!({
                "action": "podcast_probe",
                "show": feed.title,
                "feed_url": feed.feed_url,
                "episode_count": feed.episodes.len(),
                "episodes": feed.episodes,
            }))
        }
        "podcast_download" => {
            let url = obj
                .get("url")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("podcast_download requires url")?;
            let output_dir = obj
                .get("output_dir")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("podcast_download requires output_dir")?;
            let max_episodes = obj
                .get("max_episodes")
                .and_then(Value::as_u64)
                .unwrap_or(1) as usize;
            download_podcast_episodes(url, Path::new(output_dir), max_episodes, timeout_ms)
        }
        "schedule_add" => {
            let kind = obj
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("radio")
                .trim()
                .to_ascii_lowercase();
            if !matches!(kind.as_str(), "radio" | "podcast") {
                return Err(format!("Invalid schedule kind {kind:?} (expected radio or podcast)"));
            }
            let url = obj
                .get("url")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("schedule_add requires url")?;
            let _ = HttpUrl::parse(url)?;
            let output_dir = obj
                .get("output_dir")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("schedule_add requires output_dir")?;
            crate::tape_media::validate_no_parent_or_control(Path::new(output_dir), "output_dir")?;
            let entry = {
                let _guard = store_lock().lock().unwrap_or_else(|p| p.into_inner());
                let mut schedules = load_schedules(&data_dir)?;
                let id = obj
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("sched-{}-{}", now_epoch_secs(), schedules.len() + 1));
                if schedules.iter().any(|s| s.id == id) {
                    return Err(format!("Schedule id {id:?} already exists"));
                }
                let entry = ScheduleEntry {
                    id,
                    label: obj
                        .get("label")
                        .and_then(Value::as_str)
                        .unwrap_or("Scheduled capture")
                        .to_owned(),
                    kind,
                    url: url.to_owned(),
                    output_dir: output_dir.to_owned(),
                    next_run_epoch_secs: obj
                        .get("start_epoch_secs")
                        .and_then(Value::as_u64)
                        .unwrap_or_else(now_epoch_secs),
                    interval_minutes: obj
                        .get("interval_minutes")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                    max_bytes: obj.get("max_bytes").and_then(Value::as_u64),
                    max_episodes: obj
                        .get("max_episodes")
                        .and_then(Value::as_u64)
                        .map(|n| n as usize),
                    wishlist_only: obj
                        .get("wishlist_only")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    enabled: obj.get("enabled").and_then(Value::as_bool).unwrap_or(true),
                    last_run_epoch_secs: None,
                    last_status: None,
                    last_error: None,
                    run_count: 0,
                    in_progress_until_epoch_secs: None,
                };
                schedules.push(entry.clone());
                save_schedules(&data_dir, &schedules)?;
                (entry, schedules.len())
            };
            notify_scheduler();
            let sched_status = background_scheduler_status(&data_dir);
            Ok(json!({
                "action": "schedule_add",
                "schedule": entry.0,
                "schedule_count": entry.1,
                "scheduler_running": sched_status["running"],
            }))
        }
        "schedule_list" => {
            let schedules = load_schedules(&data_dir)?;
            Ok(json!({
                "action": "schedule_list",
                "schedule_count": schedules.len(),
                "schedules": schedules,
                "scheduler": background_scheduler_status(&data_dir),
            }))
        }
        "schedule_remove" => {
            let id = obj
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("schedule_remove requires id")?;
            let remaining = {
                let _guard = store_lock().lock().unwrap_or_else(|p| p.into_inner());
                let mut schedules = load_schedules(&data_dir)?;
                let before = schedules.len();
                schedules.retain(|s| s.id != id);
                if schedules.len() == before {
                    return Err(format!("Schedule id {id:?} not found"));
                }
                save_schedules(&data_dir, &schedules)?;
                schedules.len()
            };
            Ok(json!({
                "action": "schedule_remove",
                "removed": id,
                "schedule_count": remaining,
            }))
        }
        "schedule_run" => {
            let now = obj
                .get("now_epoch_secs")
                .and_then(Value::as_u64)
                .unwrap_or_else(now_epoch_secs);
            let runs = execute_due_schedules(&data_dir, now, timeout_ms, "manual")?;
            Ok(json!({
                "action": "schedule_run",
                "executed": runs.len(),
                "runs": runs,
            }))
        }
        other => Err(format!(
            "Unknown radio_podcast action {other:?}; expected status, capture_station, capture_parallel, wishlist_add, wishlist_list, wishlist_remove, podcast_probe, podcast_download, schedule_add, schedule_list, schedule_remove, schedule_run, scheduler_start, scheduler_stop, or scheduler_status"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn icy_meta_block(title: &str) -> Vec<u8> {
        let payload = format!("StreamTitle='{title}';");
        let blocks = payload.len().div_ceil(16).max(1);
        let mut out = vec![0u8; 1 + blocks * 16];
        out[0] = blocks as u8;
        out[1..1 + payload.len()].copy_from_slice(payload.as_bytes());
        out
    }

    fn spawn_icy_station(station: &'static str, metaint: usize, tracks: Vec<(&'static str, Vec<u8>)>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req_buf = [0u8; 1024];
                let _ = stream.read(&mut req_buf);
                let header = format!(
                    "ICY 200 OK\r\nicy-name: {station}\r\nicy-genre: Electronic\r\nicy-br: 192\r\nicy-metaint: {metaint}\r\nContent-Type: audio/mpeg\r\n\r\n"
                );
                let _ = stream.write_all(header.as_bytes());
                for (title, audio) in tracks {
                    let mut pos = 0usize;
                    let mut sent_meta = false;
                    while pos < audio.len() {
                        let chunk = (audio.len() - pos).min(metaint);
                        let _ = stream.write_all(&audio[pos..pos + chunk]);
                        pos += chunk;
                        if chunk == metaint {
                            if !sent_meta {
                                let _ = stream.write_all(&icy_meta_block(title));
                                sent_meta = true;
                            } else {
                                let _ = stream.write_all(&[0u8]);
                            }
                        }
                    }
                }
                let _ = stream.flush();
            }
        });
        format!("http://127.0.0.1:{port}/live")
    }

    #[test]
    fn radio_icy_capture_splits_songs_tags_id3_and_fulfills_wishlist() {
        let dir = std::env::temp_dir().join(format!("radio-icy-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let audio_a = vec![0xFF, 0xFB, 0x90, 0x64].repeat(64); // 256 bytes
        let audio_b = vec![0xFF, 0xFB, 0x90, 0x44].repeat(64); // 256 bytes
        let url = spawn_icy_station(
            "Nightwave FM",
            64,
            vec![
                ("Synth Runner - Neon Highway", audio_a.clone()),
                ("Starlight Trio - Midnight Pulse", audio_b.clone()),
            ],
        );
        let mut wishlist = vec![WishlistEntry {
            id: "wl-1".into(),
            artist: "Starlight".into(),
            title: "Midnight Pulse".into(),
            station_filter: String::new(),
            fulfilled_count: 0,
            last_output: None,
        }];
        let cfg = RadioCaptureConfig {
            url,
            output_dir: dir.clone(),
            station_name: None,
            split_on_metadata: true,
            write_tags: true,
            wishlist_only: false,
            max_bytes: None,
            max_tracks: None,
            timeout_ms: 5_000,
        };
        let report = capture_radio_station(&cfg, &mut wishlist).unwrap();
        assert_eq!(report.station, "Nightwave FM");
        assert_eq!(report.icy_metaint, 64);
        assert!(report.tracks.len() >= 2, "expected song split: {:?}", report.tracks);
        assert_eq!(wishlist[0].fulfilled_count, 1);
        let matched = report
            .tracks
            .iter()
            .find(|t| t.title == "Midnight Pulse")
            .expect("wishlist track recorded");
        assert_eq!(matched.matched_wishlist_ids, vec!["wl-1".to_owned()]);
        let raw = fs::read(&matched.path).unwrap();
        assert_eq!(&raw[..3], b"ID3");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn podcast_rss_parse_and_download_verified_episode() {
        let dir = std::env::temp_dir().join(format!("podcast-rss-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let episode_payload = b"ID3\x03\x00\x00\x00\x00\x00\x00PODCAST_EPISODE_BYTES_0123456789".to_vec();
        let ep_copy = episode_payload.clone();
        std::thread::spawn(move || {
            for _ in 0..2 {
                if let Ok((mut stream, _)) = listener.accept() {
                    let mut buf = [0u8; 2048];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    if req.starts_with("GET /feed.xml ") {
                        let xml = format!(
                            "<?xml version=\"1.0\"?><rss version=\"2.0\"><channel><title>Audio Craft Weekly</title><item><title>Mastering Tape &amp; Vinyl</title><pubDate>Mon, 01 Dec 2025 10:00:00 GMT</pubDate><enclosure url=\"http://127.0.0.1:{port}/ep1.mp3\" length=\"{}\" type=\"audio/mpeg\"/></item></channel></rss>",
                            ep_copy.len()
                        );
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/rss+xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            xml.len(),
                            xml
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    } else if req.starts_with("GET /ep1.mp3 ") {
                        let head = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            ep_copy.len()
                        );
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(&ep_copy);
                    }
                    let _ = stream.flush();
                }
            }
        });
        let result = download_podcast_episodes(
            &format!("http://127.0.0.1:{port}/feed.xml"),
            &dir,
            1,
            5_000,
        )
        .unwrap();
        assert_eq!(result["show"], json!("Audio Craft Weekly"));
        assert_eq!(result["episodes_downloaded"], json!(1));
        let path = result["episodes"][0]["path"].as_str().unwrap();
        assert_eq!(fs::read(path).unwrap(), episode_payload);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn https_url_parsing_and_relative_resolution() {
        let u = HttpUrl::parse("https://stream.example.org/radio/live").unwrap();
        assert!(u.https);
        assert_eq!(u.host, "stream.example.org");
        assert_eq!(u.port, 443);
        assert_eq!(u.path, "/radio/live");

        let u2 = HttpUrl::parse("HTTPS://[::1]:8443/feed.xml").unwrap();
        assert!(u2.https);
        assert_eq!(u2.host, "::1");
        assert_eq!(u2.port, 8443);

        let r1 = u.resolve_relative("//cdn.example.org/ep1.mp3").unwrap();
        assert!(r1.https);
        assert_eq!(r1.host, "cdn.example.org");
        assert_eq!(r1.port, 443);
        assert_eq!(r1.path, "/ep1.mp3");

        let r2 = u.resolve_relative("next.mp3").unwrap();
        assert!(r2.https);
        assert_eq!(r2.path, "/radio/next.mp3");

        assert!(HttpUrl::parse("ftp://example.org/file").is_err());
        assert!(HttpUrl::parse("https://example.org/a\r\nX-Bad: 1").is_err());
    }

    #[test]
    fn unattended_scheduler_executes_due_job_and_honors_lease() {
        let dir = std::env::temp_dir().join(format!("radio-unattended-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let data_dir = dir.join("data");
        let out_dir = dir.join("out");
        let audio = vec![0xFF, 0xFB, 0x90, 0x64].repeat(64);
        let url = spawn_icy_station("Timer FM", 64, vec![("Clock - Pulse", audio)]);
        let now = now_epoch_secs();

        // Seed one leased job (must NOT run while lease is active) and one due job.
        let schedules = vec![
            ScheduleEntry {
                id: "leased-job".into(),
                label: "Leased FM".into(),
                kind: "radio".into(),
                url: url.clone(),
                output_dir: out_dir.join("leased").display().to_string(),
                next_run_epoch_secs: now.saturating_sub(10),
                interval_minutes: 0,
                max_bytes: None,
                max_episodes: None,
                wishlist_only: false,
                enabled: true,
                last_run_epoch_secs: None,
                last_status: Some("running".into()),
                last_error: None,
                run_count: 0,
                in_progress_until_epoch_secs: Some(now + 600),
            },
            ScheduleEntry {
                id: "due-job".into(),
                label: "Timer FM".into(),
                kind: "radio".into(),
                url,
                output_dir: out_dir.join("due").display().to_string(),
                next_run_epoch_secs: now,
                interval_minutes: 0,
                max_bytes: None,
                max_episodes: None,
                wishlist_only: false,
                enabled: true,
                last_run_epoch_secs: None,
                last_status: None,
                last_error: None,
                run_count: 0,
                in_progress_until_epoch_secs: None,
            },
        ];
        save_schedules(&data_dir, &schedules).unwrap();

        let _guard = SchedulerGuard::start(data_dir.clone(), 150);
        let deadline = std::time::Instant::now() + Duration::from_secs(8);
        let mut completed = false;
        while std::time::Instant::now() < deadline {
            let loaded = load_schedules(&data_dir).unwrap();
            if loaded
                .iter()
                .any(|s| s.id == "due-job" && s.run_count == 1 && s.last_status.as_deref() == Some("completed"))
            {
                // Leased job must still have run_count == 0.
                let leased = loaded.iter().find(|s| s.id == "leased-job").unwrap();
                assert_eq!(leased.run_count, 0);
                completed = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        drop(_guard);
        assert!(completed, "unattended scheduler must execute due job cleanly");
        let _ = fs::remove_dir_all(&dir);
    }
}
