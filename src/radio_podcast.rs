//! Pure-Rust Internet Radio (SHOUTcast/Icecast ICY) & Podcast RSS/Atom
//! Discovery, Scheduling, Wishlist Matching, Multi-Station Streaming Capture,
//! Tagging, and Library Organization.
//!
//! Zero external binaries, zero third-party HTTP/XML crates, zero `unsafe`, and
//! strict R16 shared memory budgeting (`crate::memory_budget`):
//! - **Streaming R16-Budgeted I/O (zero whole-episode / whole-track RAM buffering)**:
//!   - Live ICY radio streams write audio directly into temporary `.part` files
//!     on disk through a fixed 64 KiB R16-budgeted I/O buffer, prepending ID3v2.3
//!     tags via chunked copy when finalizing split tracks.
//!   - Podcast episodes stream directly from HTTP/HTTPS sockets to disk through
//!     a fixed 64 KiB R16-budgeted buffer (`http_stream_to_file`), handling raw
//!     and `Transfer-Encoding: chunked` payloads without holding episodes in RAM.
//!   - Metadata fetches (RSS/Atom XML, M3U/PLS/XSPF playlists, online directory
//!     JSON) enforce explicit byte ceilings reserved through `memory_budget`.
//! - **Audials-Floor Radio & Podcast Workflow**:
//!   - Multi-genre station catalog (`StationCatalog`) with search/filter,
//!     favorites, persistent JSON store, M3U/PLS/XSPF playlist import, and
//!     online station directory JSON discovery (`parse_radio_browser_json`,
//!     `discover_stations_online`).
//!   - Persistent track wishlist (`RadioWishlist`) automatically matched and
//!     fulfilled live during single-station or concurrent multi-station capture.
//!   - Persistent recording scheduler (`RecordingSchedule`) supporting one-shot,
//!     daily, weekly, and weekday recurring timers.
//!   - Live concurrent multi-station recording controller (`MultiStationSession`)
//!     with per-station telemetry and independent/global stop flags.
//!   - Persistent podcast subscription manager (`PodcastSubscriptionStore`) with
//!     bounded parallel sync and GUID deduplication.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::json;

pub type R<T> = Result<T, String>;

/// Fixed streaming I/O buffer size (64 KiB) reserved against R16 `memory_budget`.
pub const STREAM_IO_CHUNK_BYTES: usize = 64 * 1024;
/// Upper cap for metadata documents (RSS/Atom feeds, JSON catalogs, playlists).
pub const MAX_METADATA_FETCH_BYTES: usize = 4 * 1024 * 1024;

/// Bounded worker concurrency for radio/podcast fan-out governed by R16
/// resource modes (`Standard` caps worker threads to `runtime_limits.parallel_encodes`
/// clamped to `2..=4`; `Performance` scales across all usable CPU cores with no
/// artificial fixed upper cap; `YOLO` lifts software worker caps so all
/// requested items run concurrently).
pub fn radio_worker_limit(requested: usize) -> usize {
    let policy = crate::memory_budget::shared_system_policy();
    let limits = policy.runtime_limits();
    radio_worker_limit_for(
        requested,
        policy.mode,
        limits.parallel_encodes,
        limits.cpu_cores,
    )
}

/// Pure worker-count resolution for a given R16 resource mode and measured
/// host concurrency limits.
pub fn radio_worker_limit_for(
    requested: usize,
    mode: crate::memory_budget::ResourceMode,
    parallel_encodes: usize,
    cpu_cores: usize,
) -> usize {
    if requested == 0 {
        return 0;
    }
    let cap = match mode {
        crate::memory_budget::ResourceMode::Standard => parallel_encodes.clamp(2, 4),
        crate::memory_budget::ResourceMode::Performance => cpu_cores.max(1),
        crate::memory_budget::ResourceMode::Yolo => requested,
    };
    requested.min(cap).max(1)
}

/// Execute `items` across at most `radio_worker_limit(items.len())` threads and
/// return outputs in exact input order.
fn run_bounded_parallel<T, U, F>(items: Vec<T>, worker_fn: F) -> Vec<U>
where
    T: Send + 'static,
    U: Send + 'static,
    F: Fn(T) -> U + Send + Sync + 'static,
{
    let total = items.len();
    if total == 0 {
        return Vec::new();
    }
    let worker_count = radio_worker_limit(total);
    if worker_count <= 1 || total == 1 {
        return items.into_iter().map(worker_fn).collect();
    }
    let queue: Arc<Mutex<Vec<(usize, T)>>> = Arc::new(Mutex::new(
        items.into_iter().enumerate().rev().collect(),
    ));
    let results: Arc<Mutex<Vec<Option<U>>>> =
        Arc::new(Mutex::new((0..total).map(|_| None).collect()));
    let func = Arc::new(worker_fn);
    let mut handles = Vec::with_capacity(worker_count);
    for _ in 0..worker_count {
        let q = queue.clone();
        let res = results.clone();
        let f = func.clone();
        handles.push(thread::spawn(move || loop {
            let next = q.lock().unwrap_or_else(|e| e.into_inner()).pop();
            let Some((idx, item)) = next else {
                break;
            };
            let out = f(item);
            res.lock().unwrap_or_else(|e| e.into_inner())[idx] = Some(out);
        }));
    }
    for h in handles {
        let _ = h.join();
    }
    let mut guard = results.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .drain(..)
        .map(|slot| slot.expect("bounded radio worker produced result"))
        .collect()
}

static NEXT_RADIO_BUDGET_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_PART_FILE_ID: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// R16 Shared Memory Budget Guard
// ---------------------------------------------------------------------------

struct RadioBudgetGuard {
    name: String,
    bytes: u64,
}

impl RadioBudgetGuard {
    fn reserve(kind: &str, bytes: u64) -> R<Self> {
        let id = NEXT_RADIO_BUDGET_ID.fetch_add(1, Ordering::Relaxed);
        let name = format!("radio_podcast:{kind}:{id}");
        if bytes > 0 {
            crate::memory_budget::load_shared(&name, bytes, 0).map_err(|fail| {
                format!(
                    "R16 memory budget refused {kind} buffer of {bytes} bytes (ceiling={} bytes, resident={} bytes)",
                    fail.ceiling, fail.resident
                )
            })?;
        }
        Ok(Self { name, bytes })
    }
}

impl Drop for RadioBudgetGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let _ = crate::memory_budget::unload_shared(&self.name);
            self.bytes = 0;
        }
    }
}

/// Ensures temporary `.part` staging files are cleaned up on early exit or error.
struct TempPartCleanup(PathBuf);

impl Drop for TempPartCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

// ---------------------------------------------------------------------------
// Shared Sanitization, Streaming HTTP Fetching & Pure-Rust ID3v2.3 Tagger
// ---------------------------------------------------------------------------

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn sanitize_path_component(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => ' ',
            c if c.is_control() => ' ',
            c => c,
        })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_matches(|c| c == '.' || c == ' ');
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.chars().take(120).collect()
    }
}

/// Split an ICY `StreamTitle` such as `"Miles Davis - So What"` into `(artist, title)`.
pub fn split_artist_title(stream_title: &str) -> (String, String) {
    let trimmed = stream_title.trim();
    if let Some((a, t)) = trimmed.split_once(" - ") {
        let artist = a.trim();
        let title = t.trim();
        if !artist.is_empty() && !title.is_empty() {
            return (artist.to_owned(), title.to_owned());
        }
    }
    if let Some((a, t)) = trimmed.split_once(" – ") {
        let artist = a.trim();
        let title = t.trim();
        if !artist.is_empty() && !title.is_empty() {
            return (artist.to_owned(), title.to_owned());
        }
    }
    (String::new(), trimmed.to_owned())
}

/// Build an exact ID3v2.3 header block (`ID3\x03\x00`) carrying UTF-16LE text
/// frames (`TIT2`, `TPE1`, `TALB`, `TCON`, `TRCK`) with zero provenance or
/// tool-signature frames.
pub fn build_id3v23_tag(
    title: &str,
    artist: &str,
    album: &str,
    genre: &str,
    track_num: Option<u32>,
) -> Vec<u8> {
    let mut frames = Vec::new();
    let push_frame = |buf: &mut Vec<u8>, id: &[u8; 4], text: &str| {
        let t = text.trim();
        if t.is_empty() {
            return;
        }
        let mut payload = Vec::with_capacity(3 + t.len() * 2);
        payload.push(0x01); // UTF-16 with BOM
        payload.push(0xFF);
        payload.push(0xFE);
        for unit in t.encode_utf16() {
            payload.extend_from_slice(&unit.to_le_bytes());
        }
        buf.extend_from_slice(id);
        buf.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        buf.extend_from_slice(&[0x00, 0x00]); // flags
        buf.extend_from_slice(&payload);
    };
    push_frame(&mut frames, b"TIT2", title);
    push_frame(&mut frames, b"TPE1", artist);
    push_frame(&mut frames, b"TALB", album);
    push_frame(&mut frames, b"TCON", genre);
    if let Some(n) = track_num {
        push_frame(&mut frames, b"TRCK", &n.to_string());
    }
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
    let mut out = Vec::with_capacity(10 + frames.len());
    out.extend_from_slice(b"ID3");
    out.push(3); // ID3v2.3
    out.push(0); // revision 0
    out.push(0); // flags
    out.extend_from_slice(&syncsafe);
    out.extend_from_slice(&frames);
    out
}

fn extension_for_audio_mime(mime: &str, url: &str) -> &'static str {
    let m = mime.to_ascii_lowercase();
    if m.contains("flac") {
        "flac"
    } else if m.contains("ogg") || m.contains("opus") || m.contains("vorbis") {
        "ogg"
    } else if m.contains("wav") {
        "wav"
    } else if m.contains("aac") || m.contains("mp4") || m.contains("m4a") {
        "aac"
    } else if m.contains("mpeg") || m.contains("mp3") {
        "mp3"
    } else {
        let lower = url.split('?').next().unwrap_or(url).to_ascii_lowercase();
        if lower.ends_with(".m4a") {
            "m4a"
        } else if lower.ends_with(".aac") {
            "aac"
        } else if lower.ends_with(".ogg") || lower.ends_with(".opus") {
            "ogg"
        } else if lower.ends_with(".flac") {
            "flac"
        } else if lower.ends_with(".wav") {
            "wav"
        } else {
            "mp3"
        }
    }
}

struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    path_and_query: String,
}

fn parse_http_url(raw: &str) -> R<ParsedUrl> {
    let trimmed = raw.trim();
    let (https, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        (false, r)
    } else if let Some(r) = trimmed.strip_prefix("icy://") {
        (false, r)
    } else {
        return Err(format!(
            "Unsupported URL scheme (expected http://, https://, or icy://): {raw}"
        ));
    };
    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_owned()),
        None => (rest, "/".to_owned()),
    };
    let default_port = if https { 443 } else { 80 };
    let (host, port) = if let Some((h, p)) = authority.rsplit_once(':') {
        if let Ok(parsed) = p.parse::<u16>() {
            (h.to_owned(), parsed)
        } else {
            (authority.to_owned(), default_port)
        }
    } else {
        (authority.to_owned(), default_port)
    };
    if host.is_empty() {
        return Err(format!("URL carries an empty host: {raw}"));
    }
    Ok(ParsedUrl {
        https,
        host,
        port,
        path_and_query,
    })
}

/// R16-budgeted bounded HTTP/HTTPS GET for metadata payloads (XML feeds,
/// directory JSON, M3U/PLS playlists). Reserves `max_bytes` against the shared
/// R16 memory budget before reading and enforces `max_bytes` strictly.
pub fn http_get_bytes_bounded(
    url: &str,
    timeout: Duration,
    extra_headers: &[(String, String)],
    max_bytes: usize,
) -> R<(String, Vec<u8>)> {
    let cap = max_bytes.max(1024);
    let _budget = RadioBudgetGuard::reserve("http_metadata", cap as u64)?;
    let parsed = parse_http_url(url)?;
    if parsed.https {
        let mut hdrs: Vec<(&str, &str)> = Vec::with_capacity(extra_headers.len());
        for (k, v) in extra_headers {
            hdrs.push((k.as_str(), v.as_str()));
        }
        let req = disc_os_ffi::tls_http::Request {
            verb: "GET",
            host: &parsed.host,
            port: parsed.port,
            path: &parsed.path_and_query,
            headers: &hdrs,
            body: &[],
            connect_timeout: timeout,
            timeout,
            max_reply: cap,
        };
        let resp = disc_os_ffi::tls_http::send(&req)?;
        if resp.code < 200 || resp.code >= 300 {
            return Err(format!("HTTP {} fetching {url}", resp.code));
        }
        let ct = resp.header("content-type").unwrap_or("").to_owned();
        return Ok((ct, resp.body));
    }

    let addr = (parsed.host.as_str(), parsed.port)
        .to_socket_addrs()
        .map_err(|e| format!("Resolve {}:{}: {e}", parsed.host, parsed.port))?
        .next()
        .ok_or_else(|| format!("No address resolved for {}", parsed.host))?;
    let mut stream =
        TcpStream::connect_timeout(&addr, timeout).map_err(|e| format!("Connect {url}: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let mut req = format!(
        "GET {} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\nAccept: */*\r\n",
        parsed.path_and_query, parsed.host, parsed.port
    );
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Write request {url}: {e}"))?;

    let mut raw = Vec::new();
    let mut chunk = vec![0u8; STREAM_IO_CHUNK_BYTES.min(cap)];
    let hard_limit = cap.saturating_add(64 * 1024);
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if raw.len().saturating_add(n) > hard_limit {
                    return Err(format!(
                        "HTTP response from {url} exceeded bounded metadata cap of {cap} bytes"
                    ));
                }
                raw.extend_from_slice(&chunk[..n]);
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                break;
            }
            Err(e) => return Err(format!("Read response {url}: {e}")),
        }
    }
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| format!("Malformed HTTP response from {url}"))?;
    let header_str = String::from_utf8_lossy(&raw[..split]);
    let status_line = header_str.lines().next().unwrap_or("");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if !(200..300).contains(&status_code) {
        return Err(format!("HTTP {status_code} fetching {url}"));
    }
    let mut content_type = String::new();
    let mut is_chunked = false;
    for line in header_str.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-type") {
                content_type = v.trim().to_owned();
            } else if k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
    }
    let body_raw = &raw[split + 4..];
    let body = if is_chunked {
        decode_http_chunked(body_raw)
    } else {
        body_raw.to_vec()
    };
    if body.len() > cap {
        return Err(format!(
            "HTTP response body from {url} ({} bytes) exceeded cap of {cap} bytes",
            body.len()
        ));
    }
    Ok((content_type, body))
}

/// Stream an HTTP/HTTPS audio resource directly to `out_path` using a fixed
/// 64 KiB R16-budgeted I/O buffer (never buffers whole podcast episodes in RAM).
/// Optionally writes `prepend_header` (e.g. ID3v2.3 tags) first, and supports
/// both standard and `Transfer-Encoding: chunked` HTTP responses plus redirects
/// (up to 3 hops). Returns `(content_type, audio_bytes_written)`.
pub fn http_stream_to_file(
    url: &str,
    timeout: Duration,
    extra_headers: &[(String, String)],
    out_path: &Path,
    prepend_header: &[u8],
    stop: &AtomicBool,
) -> R<(String, u64)> {
    http_stream_to_file_depth(url, timeout, extra_headers, out_path, prepend_header, stop, 0)
}

fn http_stream_to_file_depth(
    url: &str,
    timeout: Duration,
    extra_headers: &[(String, String)],
    out_path: &Path,
    prepend_header: &[u8],
    stop: &AtomicBool,
    depth: u8,
) -> R<(String, u64)> {
    if depth > 3 {
        return Err(format!("Too many HTTP redirects fetching {url}"));
    }
    let parsed = parse_http_url(url)?;

    if parsed.https {
        // Reserve against active R16 headroom before TLS transfer and stream
        // directly to disk before dropping the reservation.
        let headroom = crate::memory_budget::shared_status().headroom_system;
        let max_tls = (headroom / 2).clamp(1024 * 1024, 64 * 1024 * 1024) as usize;
        let _budget = RadioBudgetGuard::reserve("https_stream", max_tls as u64)?;
        let mut hdrs: Vec<(&str, &str)> = Vec::with_capacity(extra_headers.len());
        for (k, v) in extra_headers {
            hdrs.push((k.as_str(), v.as_str()));
        }
        let req = disc_os_ffi::tls_http::Request {
            verb: "GET",
            host: &parsed.host,
            port: parsed.port,
            path: &parsed.path_and_query,
            headers: &hdrs,
            body: &[],
            connect_timeout: timeout,
            timeout,
            max_reply: max_tls,
        };
        let resp = disc_os_ffi::tls_http::send(&req)?;
        if (300..400).contains(&resp.code) {
            if let Some(loc) = resp.header("location") {
                return http_stream_to_file_depth(
                    loc,
                    timeout,
                    extra_headers,
                    out_path,
                    prepend_header,
                    stop,
                    depth + 1,
                );
            }
        }
        if resp.code < 200 || resp.code >= 300 {
            return Err(format!("HTTP {} fetching {url}", resp.code));
        }
        let ct = resp.header("content-type").unwrap_or("").to_owned();
        let mut f = File::create(out_path)
            .map_err(|e| format!("Create output file {}: {e}", out_path.display()))?;
        if !prepend_header.is_empty() {
            f.write_all(prepend_header).map_err(|e| e.to_string())?;
        }
        let mut written = 0u64;
        for chunk in resp.body.chunks(STREAM_IO_CHUNK_BYTES) {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            f.write_all(chunk).map_err(|e| e.to_string())?;
            written += chunk.len() as u64;
        }
        return Ok((ct, written));
    }

    // Reserve only ONE fixed 64 KiB R16-budgeted I/O buffer for the entire stream.
    let _budget = RadioBudgetGuard::reserve("http_stream", STREAM_IO_CHUNK_BYTES as u64)?;

    let addr = (parsed.host.as_str(), parsed.port)
        .to_socket_addrs()
        .map_err(|e| format!("Resolve {}:{}: {e}", parsed.host, parsed.port))?
        .next()
        .ok_or_else(|| format!("No address resolved for {}", parsed.host))?;
    let mut stream =
        TcpStream::connect_timeout(&addr, timeout).map_err(|e| format!("Connect {url}: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let mut req = format!(
        "GET {} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\nAccept: */*\r\n",
        parsed.path_and_query, parsed.host, parsed.port
    );
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Write request {url}: {e}"))?;

    // Read response headers (capped at 64 KiB) without buffering the body.
    let mut hdr_buf = Vec::with_capacity(2048);
    let mut tmp = vec![0u8; 4096];
    let hdr_end = loop {
        let n = stream
            .read(&mut tmp)
            .map_err(|e| format!("Read headers {url}: {e}"))?;
        if n == 0 {
            return Err(format!("Server closed connection before headers for {url}"));
        }
        hdr_buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = hdr_buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if hdr_buf.len() > 64 * 1024 {
            return Err(format!("HTTP headers exceeded 64 KiB for {url}"));
        }
    };
    let header_str = String::from_utf8_lossy(&hdr_buf[..hdr_end]);
    let status_line = header_str.lines().next().unwrap_or("");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let mut content_type = String::new();
    let mut is_chunked = false;
    let mut location: Option<String> = None;
    for line in header_str.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-type") {
                content_type = v.trim().to_owned();
            } else if k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if k.trim().eq_ignore_ascii_case("location") {
                location = Some(v.trim().to_owned());
            }
        }
    }
    if (300..400).contains(&status_code) {
        if let Some(loc) = location {
            drop(stream);
            return http_stream_to_file_depth(
                &loc,
                timeout,
                extra_headers,
                out_path,
                prepend_header,
                stop,
                depth + 1,
            );
        }
    }
    if !(200..300).contains(&status_code) {
        return Err(format!("HTTP {status_code} fetching {url}"));
    }

    let mut out_file = File::create(out_path)
        .map_err(|e| format!("Create output file {}: {e}", out_path.display()))?;
    if !prepend_header.is_empty() {
        out_file.write_all(prepend_header).map_err(|e| e.to_string())?;
    }

    let initial_body = &hdr_buf[hdr_end + 4..];
    let mut written = 0u64;
    let mut io_buf = vec![0u8; STREAM_IO_CHUNK_BYTES];

    if !is_chunked {
        if !initial_body.is_empty() {
            out_file.write_all(initial_body).map_err(|e| e.to_string())?;
            written += initial_body.len() as u64;
        }
        loop {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            match stream.read(&mut io_buf) {
                Ok(0) => break,
                Ok(n) => {
                    out_file.write_all(&io_buf[..n]).map_err(|e| e.to_string())?;
                    written += n as u64;
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    break;
                }
                Err(e) => return Err(format!("Stream read {url}: {e}")),
            }
        }
    } else {
        // Streaming HTTP/1.1 chunked transfer decoder using bounded ring slice.
        let mut pending = initial_body.to_vec();
        let mut done = false;
        while !done && !stop.load(Ordering::Relaxed) {
            // Wait for chunk-size CRLF
            let crlf = loop {
                if let Some(pos) = pending.windows(2).position(|w| w == b"\r\n") {
                    break Some(pos);
                }
                match stream.read(&mut io_buf) {
                    Ok(0) => break None,
                    Ok(n) => pending.extend_from_slice(&io_buf[..n]),
                    Err(_) => break None,
                }
            };
            let Some(pos) = crlf else { break };
            let hex = String::from_utf8_lossy(&pending[..pos])
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_owned();
            pending.drain(..pos + 2);
            let Ok(mut chunk_rem) = usize::from_str_radix(&hex, 16) else {
                break;
            };
            if chunk_rem == 0 {
                break;
            }
            while chunk_rem > 0 && !stop.load(Ordering::Relaxed) {
                if !pending.is_empty() {
                    let take = pending.len().min(chunk_rem);
                    out_file
                        .write_all(&pending[..take])
                        .map_err(|e| e.to_string())?;
                    pending.drain(..take);
                    written += take as u64;
                    chunk_rem -= take;
                } else {
                    let want = chunk_rem.min(io_buf.len());
                    match stream.read(&mut io_buf[..want]) {
                        Ok(0) => {
                            done = true;
                            break;
                        }
                        Ok(n) => {
                            out_file
                                .write_all(&io_buf[..n])
                                .map_err(|e| e.to_string())?;
                            written += n as u64;
                            chunk_rem -= n;
                        }
                        Err(_) => {
                            done = true;
                            break;
                        }
                    }
                }
            }
            // Consume trailing `\r\n` after chunk body
            while pending.len() < 2 && !done {
                match stream.read(&mut io_buf[..64]) {
                    Ok(0) | Err(_) => {
                        done = true;
                        break;
                    }
                    Ok(n) => pending.extend_from_slice(&io_buf[..n]),
                }
            }
            if pending.starts_with(b"\r\n") {
                pending.drain(..2);
            }
        }
    }

    Ok((content_type, written))
}

fn decode_http_chunked(mut data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while !data.is_empty() {
        let Some(pos) = data.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let len_str = String::from_utf8_lossy(&data[..pos]);
        let hex = len_str.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(hex, 16) else {
            break;
        };
        data = &data[pos + 2..];
        if chunk_len == 0 || chunk_len > data.len() {
            break;
        }
        out.extend_from_slice(&data[..chunk_len]);
        data = &data[chunk_len..];
        if data.starts_with(b"\r\n") {
            data = &data[2..];
        }
    }
    out
}

/// Stream-copy `src_path` onto `dst` in bounded 64 KiB chunks without allocating
/// the full file in RAM.
fn stream_copy_file_chunked(src_path: &Path, dst: &mut File, buf: &mut [u8]) -> R<u64> {
    let mut src = File::open(src_path)
        .map_err(|e| format!("Open staged radio part {}: {e}", src_path.display()))?;
    let mut copied = 0u64;
    loop {
        let n = src
            .read(buf)
            .map_err(|e| format!("Read staged radio part: {e}"))?;
        if n == 0 {
            break;
        }
        dst.write_all(&buf[..n])
            .map_err(|e| format!("Write finalized radio track: {e}"))?;
        copied += n as u64;
    }
    Ok(copied)
}

// ===========================================================================
// 1. STATION DISCOVERY, CATALOG & PLAYLIST IMPORT (M3U / PLS / XSPF / API)
// ===========================================================================

/// One internet radio station entry in the local catalog or online directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StationEntry {
    pub id: String,
    pub name: String,
    pub stream_url: String,
    pub genre: String,
    pub country: String,
    pub codec: String,
    pub bitrate_kbps: u32,
    pub favorite: bool,
}

/// Query filter for searching the local catalog or an online station directory.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StationFilter {
    pub query: Option<String>,
    pub genre: Option<String>,
    pub country: Option<String>,
    pub min_bitrate_kbps: Option<u32>,
    pub favorites_only: bool,
}

/// Persistent multi-genre radio station catalog (`<library_root>/Radio/radio_catalog.json`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StationCatalog {
    pub stations: Vec<StationEntry>,
}

impl StationCatalog {
    pub fn catalog_path(library_root: &Path) -> PathBuf {
        library_root.join("Radio").join("radio_catalog.json")
    }

    /// Built-in curated starter catalog spanning diverse genres & codecs so
    /// discovery works out of the box even offline.
    pub fn built_in_defaults() -> Self {
        let seed = |id: &str, name: &str, url: &str, genre: &str, country: &str, codec: &str, br: u32| StationEntry {
            id: id.into(),
            name: name.into(),
            stream_url: url.into(),
            genre: genre.into(),
            country: country.into(),
            codec: codec.into(),
            bitrate_kbps: br,
            favorite: false,
        };
        Self {
            stations: vec![
                seed("soma-groove", "Groove Salad", "http://ice1.somafm.com/groovesalad-256-mp3", "Ambient", "US", "MP3", 256),
                seed("soma-drone", "Drone Zone", "http://ice1.somafm.com/dronezone-256-mp3", "Ambient", "US", "MP3", 256),
                seed("soma-defcon", "DEF CON Radio", "http://ice1.somafm.com/defcon-256-mp3", "Electronic", "US", "MP3", 256),
                seed("soma-secret", "Secret Agent", "http://ice1.somafm.com/secretagent-128-mp3", "Lounge", "US", "MP3", 128),
                seed("soma-lush", "Lush", "http://ice1.somafm.com/lush-128-mp3", "Electronic", "US", "MP3", 128),
                seed("soma-folk", "Folk Forward", "http://ice1.somafm.com/folkfwd-128-mp3", "Folk", "US", "MP3", 128),
                seed("soma-indie", "Indie Pop Rocks!", "http://ice1.somafm.com/indiepop-128-mp3", "Indie Rock", "US", "MP3", 128),
                seed("soma-70s", "Left Coast 70s", "http://ice1.somafm.com/seventies-320-mp3", "Classic Rock", "US", "MP3", 320),
                seed("soma-80s", "Underground 80s", "http://ice1.somafm.com/u80s-256-mp3", "80s", "US", "MP3", 256),
                seed("soma-sonic", "Sonic Universe", "http://ice1.somafm.com/sonicuniverse-256-mp3", "Jazz", "US", "MP3", 256),
                seed("soma-metal", "Metal Detector", "http://ice1.somafm.com/metal-128-mp3", "Metal", "US", "MP3", 128),
                seed("soma-boot", "Boot Liquor", "http://ice1.somafm.com/bootliquor-320-mp3", "Americana", "US", "MP3", 320),
                seed("wcpe-classic", "The Classical Station", "http://audio-mp3.ibiblio.org:8000/wcpe.mp3", "Classical", "US", "MP3", 128),
                seed("kexp-seattle", "KEXP 90.3 FM", "http://kexp-mp3-128.streamguys1.com/kexp128.mp3", "Alternative", "US", "MP3", 128),
                seed("fip-paris", "FIP Radio", "http://icecast.radiofrance.fr/fip-midfi.mp3", "Eclectic", "FR", "MP3", 128),
                seed("radioparadise", "Radio Paradise Main", "http://stream.radioparadise.com/aac-320", "Eclectic Rock", "US", "AAC", 320),
            ],
        }
    }

    pub fn load_from_library(library_root: &Path) -> Self {
        let path = Self::catalog_path(library_root);
        if let Ok(text) = fs::read_to_string(&path) {
            if let Ok(parsed) = serde_json::from_str::<Self>(&text) {
                if !parsed.stations.is_empty() {
                    return parsed;
                }
            }
        }
        Self::built_in_defaults()
    }

    pub fn save_to_library(&self, library_root: &Path) -> R<PathBuf> {
        let path = Self::catalog_path(library_root);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(&path, json).map_err(|e| e.to_string())?;
        Ok(path)
    }

    pub fn add_or_update(&mut self, entry: StationEntry) {
        if let Some(existing) = self
            .stations
            .iter_mut()
            .find(|s| s.id == entry.id || s.stream_url.eq_ignore_ascii_case(&entry.stream_url))
        {
            *existing = entry;
        } else {
            self.stations.push(entry);
        }
    }

    pub fn remove(&mut self, id_or_url: &str) -> bool {
        let before = self.stations.len();
        self.stations
            .retain(|s| s.id != id_or_url && !s.stream_url.eq_ignore_ascii_case(id_or_url));
        self.stations.len() != before
    }

    pub fn toggle_favorite(&mut self, id_or_url: &str) -> Option<bool> {
        let st = self
            .stations
            .iter_mut()
            .find(|s| s.id == id_or_url || s.stream_url.eq_ignore_ascii_case(id_or_url))?;
        st.favorite = !st.favorite;
        Some(st.favorite)
    }

    pub fn genres(&self) -> Vec<String> {
        let mut set: Vec<String> = self
            .stations
            .iter()
            .map(|s| s.genre.trim().to_owned())
            .filter(|g| !g.is_empty())
            .collect();
        set.sort();
        set.dedup_by(|a, b| a.eq_ignore_ascii_case(b));
        set
    }

    pub fn search(&self, filter: &StationFilter) -> Vec<StationEntry> {
        let q = filter.query.as_deref().map(|s| s.trim().to_ascii_lowercase());
        let g = filter.genre.as_deref().map(|s| s.trim().to_ascii_lowercase());
        let c = filter.country.as_deref().map(|s| s.trim().to_ascii_lowercase());
        self.stations
            .iter()
            .filter(|s| {
                if filter.favorites_only && !s.favorite {
                    return false;
                }
                if let Some(min_br) = filter.min_bitrate_kbps {
                    if s.bitrate_kbps < min_br {
                        return false;
                    }
                }
                if let Some(ref gq) = g {
                    if !gq.is_empty() && !s.genre.to_ascii_lowercase().contains(gq) {
                        return false;
                    }
                }
                if let Some(ref cq) = c {
                    if !cq.is_empty() && !s.country.to_ascii_lowercase().contains(cq) {
                        return false;
                    }
                }
                if let Some(ref qq) = q {
                    if !qq.is_empty() {
                        let hay = format!(
                            "{} {} {} {}",
                            s.name, s.genre, s.country, s.stream_url
                        )
                        .to_ascii_lowercase();
                        if !hay.contains(qq) {
                            return false;
                        }
                    }
                }
                true
            })
            .cloned()
            .collect()
    }

    /// Parse M3U/M3U8, PLS, or XSPF playlist text and merge imported stations into the catalog.
    pub fn import_playlist_text(&mut self, text: &str, default_genre: &str) -> usize {
        let parsed = parse_station_playlist(text, default_genre);
        let count = parsed.len();
        for st in parsed {
            self.add_or_update(st);
        }
        count
    }
}

/// Parse M3U/M3U8 (`#EXTINF`), PLS (`File1=`/`Title1=`), or XSPF (`<track>`)
/// internet radio playlists into [`StationEntry`] items.
pub fn parse_station_playlist(text: &str, default_genre: &str) -> Vec<StationEntry> {
    let mut out = Vec::new();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return out;
    }
    let genre = if default_genre.trim().is_empty() {
        "Radio".to_owned()
    } else {
        default_genre.trim().to_owned()
    };

    // PLS format (`[playlist]`)
    if trimmed.to_ascii_lowercase().contains("[playlist]") {
        let mut urls: std::collections::BTreeMap<u32, String> = Default::default();
        let mut titles: std::collections::BTreeMap<u32, String> = Default::default();
        for line in trimmed.lines() {
            let l = line.trim();
            if let Some((k, v)) = l.split_once('=') {
                let kl = k.trim().to_ascii_lowercase();
                if let Some(num) = kl.strip_prefix("file").and_then(|n| n.parse::<u32>().ok()) {
                    urls.insert(num, v.trim().to_owned());
                } else if let Some(num) = kl.strip_prefix("title").and_then(|n| n.parse::<u32>().ok()) {
                    titles.insert(num, v.trim().to_owned());
                }
            }
        }
        for (idx, url) in urls {
            let name = titles
                .get(&idx)
                .cloned()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Station {idx}"));
            out.push(StationEntry {
                id: format!("pls-{idx}-{}", sanitize_path_component(&name, "station").to_ascii_lowercase()),
                name,
                stream_url: url,
                genre: genre.clone(),
                country: String::new(),
                codec: "MP3".into(),
                bitrate_kbps: 128,
                favorite: false,
            });
        }
        return out;
    }

    // XSPF XML format (`<track><location>...`)
    if trimmed.contains("<track") && trimmed.contains("<location") {
        let mut cursor = trimmed;
        let mut idx = 0usize;
        while let Some(pos) = cursor.find("<track") {
            let rest = &cursor[pos..];
            let Some(end) = rest.find("</track>") else { break };
            let block = &rest[..end + 8];
            if let Some(loc) = extract_xml_tag(block, "location") {
                idx += 1;
                let title = extract_xml_tag(block, "title")
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("Station {idx}"));
                out.push(StationEntry {
                    id: format!("xspf-{idx}-{}", sanitize_path_component(&title, "station").to_ascii_lowercase()),
                    name: title,
                    stream_url: loc,
                    genre: genre.clone(),
                    country: String::new(),
                    codec: "MP3".into(),
                    bitrate_kbps: 128,
                    favorite: false,
                });
            }
            cursor = &rest[end + 8..];
        }
        return out;
    }

    // M3U / M3U8 / plain URL lines
    let mut pending_title: Option<String> = None;
    for (idx, line) in trimmed.lines().enumerate() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if let Some(info) = l.strip_prefix("#EXTINF:") {
            if let Some((_, title)) = info.split_once(',') {
                let t = title.trim();
                if !t.is_empty() {
                    pending_title = Some(t.to_owned());
                }
            }
            continue;
        }
        if l.starts_with('#') {
            continue;
        }
        if l.starts_with("http://") || l.starts_with("https://") || l.starts_with("icy://") {
            let name = pending_title
                .take()
                .unwrap_or_else(|| format!("Station {}", idx + 1));
            out.push(StationEntry {
                id: format!("m3u-{}-{}", out.len() + 1, sanitize_path_component(&name, "station").to_ascii_lowercase()),
                name,
                stream_url: l.to_owned(),
                genre: genre.clone(),
                country: String::new(),
                codec: extension_for_audio_mime("", l).to_ascii_uppercase(),
                bitrate_kbps: 128,
                favorite: false,
            });
        }
    }
    out
}

/// Parse an online Radio-Browser style JSON array (`[{stationuuid, name, url_resolved, tags, countrycode, codec, bitrate}]`).
pub fn parse_radio_browser_json(json_text: &str) -> R<Vec<StationEntry>> {
    let val: serde_json::Value =
        serde_json::from_str(json_text).map_err(|e| format!("Parse station directory JSON: {e}"))?;
    let arr = val
        .as_array()
        .ok_or("Station directory JSON must be an array of station objects")?;
    let mut out = Vec::new();
    for (idx, item) in arr.iter().enumerate() {
        let url = item
            .get("url_resolved")
            .or_else(|| item.get("url"))
            .or_else(|| item.get("stream_url"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("");
        if url.is_empty() {
            continue;
        }
        let name = item
            .get("name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Internet Radio")
            .to_owned();
        let id = item
            .get("stationuuid")
            .or_else(|| item.get("id"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("dir-{}", idx + 1));
        let genre = item
            .get("tags")
            .or_else(|| item.get("genre"))
            .and_then(|v| v.as_str())
            .and_then(|t| t.split(',').next())
            .map(str::trim)
            .unwrap_or("Radio")
            .to_owned();
        let country = item
            .get("countrycode")
            .or_else(|| item.get("country"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_owned();
        let codec = item
            .get("codec")
            .and_then(|v| v.as_str())
            .unwrap_or("MP3")
            .trim()
            .to_ascii_uppercase();
        let bitrate_kbps = item
            .get("bitrate")
            .or_else(|| item.get("bitrate_kbps"))
            .and_then(|v| v.as_u64())
            .unwrap_or(128) as u32;
        out.push(StationEntry {
            id,
            name,
            stream_url: url.to_owned(),
            genre,
            country,
            codec,
            bitrate_kbps,
            favorite: false,
        });
    }
    Ok(out)
}

/// Query an online radio directory endpoint (R16-budgeted bounded fetch) and
/// filter the discovered stations.
pub fn discover_stations_online(
    directory_url: &str,
    filter: &StationFilter,
    timeout: Duration,
) -> R<Vec<StationEntry>> {
    let (_, body) = http_get_bytes_bounded(directory_url, timeout, &[], MAX_METADATA_FETCH_BYTES)?;
    let txt = String::from_utf8_lossy(&body);
    let parsed = parse_radio_browser_json(&txt)?;
    let cat = StationCatalog { stations: parsed };
    Ok(cat.search(filter))
}

// ===========================================================================
// 2. TRACK WISHLIST & AUTOMATIC FULFILLMENT
// ===========================================================================

/// One wanted artist/track/genre entry monitored automatically across live
/// radio recordings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WishlistItem {
    pub id: String,
    pub artist: String,
    pub title: String,
    pub genre: String,
    pub fulfilled: bool,
    pub fulfilled_path: Option<String>,
    pub fulfilled_station: Option<String>,
    pub fulfilled_epoch_secs: Option<u64>,
}

/// Record of one live radio track matching and fulfilling a wishlist entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WishlistMatch {
    pub wishlist_id: String,
    pub artist: String,
    pub title: String,
    pub station_name: String,
    pub path: PathBuf,
}

/// Persistent radio wishlist store (`<library_root>/Radio/radio_wishlist.json`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RadioWishlist {
    pub items: Vec<WishlistItem>,
}

impl RadioWishlist {
    pub fn wishlist_path(library_root: &Path) -> PathBuf {
        library_root.join("Radio").join("radio_wishlist.json")
    }

    pub fn load_from_library(library_root: &Path) -> Self {
        let path = Self::wishlist_path(library_root);
        fs::read_to_string(&path)
            .ok()
            .and_then(|txt| serde_json::from_str::<Self>(&txt).ok())
            .unwrap_or_default()
    }

    pub fn save_to_library(&self, library_root: &Path) -> R<PathBuf> {
        let path = Self::wishlist_path(library_root);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(&path, json).map_err(|e| e.to_string())?;
        Ok(path)
    }

    pub fn add(&mut self, artist: &str, title: &str, genre: &str) -> WishlistItem {
        let id = format!(
            "wish-{}-{}",
            self.items.len() + 1,
            now_epoch_secs() % 1_000_000
        );
        let item = WishlistItem {
            id,
            artist: artist.trim().to_owned(),
            title: title.trim().to_owned(),
            genre: genre.trim().to_owned(),
            fulfilled: false,
            fulfilled_path: None,
            fulfilled_station: None,
            fulfilled_epoch_secs: None,
        };
        self.items.push(item.clone());
        item
    }

    pub fn remove(&mut self, id: &str) -> bool {
        let before = self.items.len();
        self.items.retain(|i| i.id != id);
        self.items.len() != before
    }

    /// Match a newly recorded track against all pending wishlist items and
    /// mark every matching entry fulfilled.
    pub fn check_and_fulfill(
        &mut self,
        artist: &str,
        title: &str,
        genre: &str,
        station_name: &str,
        path: &Path,
    ) -> Vec<WishlistMatch> {
        let al = artist.trim().to_ascii_lowercase();
        let tl = title.trim().to_ascii_lowercase();
        let gl = genre.trim().to_ascii_lowercase();
        let now = now_epoch_secs();
        let mut hits = Vec::new();
        for item in &mut self.items {
            if item.fulfilled {
                continue;
            }
            let wa = item.artist.trim().to_ascii_lowercase();
            let wt = item.title.trim().to_ascii_lowercase();
            let wg = item.genre.trim().to_ascii_lowercase();
            if wa.is_empty() && wt.is_empty() && wg.is_empty() {
                continue;
            }
            let artist_ok = wa.is_empty() || al.contains(&wa) || tl.contains(&wa);
            let title_ok = wt.is_empty() || tl.contains(&wt);
            let genre_ok = wg.is_empty() || gl.contains(&wg);
            if artist_ok && title_ok && genre_ok {
                item.fulfilled = true;
                item.fulfilled_path = Some(path.display().to_string());
                item.fulfilled_station = Some(station_name.to_owned());
                item.fulfilled_epoch_secs = Some(now);
                hits.push(WishlistMatch {
                    wishlist_id: item.id.clone(),
                    artist: artist.to_owned(),
                    title: title.to_owned(),
                    station_name: station_name.to_owned(),
                    path: path.to_path_buf(),
                });
            }
        }
        hits
    }
}

// ===========================================================================
// 3. RECORDING SCHEDULER (ONCE / DAILY / WEEKLY / WEEKDAYS)
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScheduleRecurrence {
    Once,
    Daily,
    Weekly,
    Weekdays,
}

impl ScheduleRecurrence {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "daily" => ScheduleRecurrence::Daily,
            "weekly" => ScheduleRecurrence::Weekly,
            "weekdays" => ScheduleRecurrence::Weekdays,
            _ => ScheduleRecurrence::Once,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ScheduleRecurrence::Once => "Once",
            ScheduleRecurrence::Daily => "Daily",
            ScheduleRecurrence::Weekly => "Weekly",
            ScheduleRecurrence::Weekdays => "Weekdays",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduledRecording {
    pub id: String,
    pub station_name: String,
    pub station_url: String,
    pub start_epoch_secs: u64,
    pub duration_secs: u64,
    pub recurrence: ScheduleRecurrence,
    pub enabled: bool,
    pub auto_split_tracks: bool,
    pub last_run_epoch_secs: Option<u64>,
    pub next_run_epoch_secs: u64,
}

/// Persistent radio timer schedule (`<library_root>/Radio/radio_schedules.json`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RecordingSchedule {
    pub entries: Vec<ScheduledRecording>,
}

impl RecordingSchedule {
    pub fn schedule_path(library_root: &Path) -> PathBuf {
        library_root.join("Radio").join("radio_schedules.json")
    }

    pub fn load_from_library(library_root: &Path) -> Self {
        let path = Self::schedule_path(library_root);
        fs::read_to_string(&path)
            .ok()
            .and_then(|txt| serde_json::from_str::<Self>(&txt).ok())
            .unwrap_or_default()
    }

    pub fn save_to_library(&self, library_root: &Path) -> R<PathBuf> {
        let path = Self::schedule_path(library_root);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(&path, json).map_err(|e| e.to_string())?;
        Ok(path)
    }

    pub fn add(
        &mut self,
        station_name: &str,
        station_url: &str,
        start_epoch_secs: u64,
        duration_secs: u64,
        recurrence: ScheduleRecurrence,
        auto_split_tracks: bool,
    ) -> ScheduledRecording {
        let id = format!(
            "sched-{}-{}",
            self.entries.len() + 1,
            start_epoch_secs % 1_000_000
        );
        let entry = ScheduledRecording {
            id,
            station_name: station_name.trim().to_owned(),
            station_url: station_url.trim().to_owned(),
            start_epoch_secs,
            duration_secs: duration_secs.max(1),
            recurrence,
            enabled: true,
            auto_split_tracks,
            last_run_epoch_secs: None,
            next_run_epoch_secs: start_epoch_secs,
        };
        self.entries.push(entry.clone());
        entry
    }

    pub fn remove(&mut self, id: &str) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| e.id != id);
        self.entries.len() != before
    }

    pub fn set_enabled(&mut self, id: &str, enabled: bool) -> bool {
        if let Some(e) = self.entries.iter_mut().find(|e| e.id == id) {
            e.enabled = enabled;
            true
        } else {
            false
        }
    }

    pub fn due_schedules(&self, now_secs: u64) -> Vec<ScheduledRecording> {
        self.entries
            .iter()
            .filter(|e| e.enabled && e.next_run_epoch_secs <= now_secs)
            .cloned()
            .collect()
    }

    /// Record execution of `id` at `now_secs` and advance `next_run_epoch_secs`
    /// according to its recurrence rule (disabling `Once` entries).
    pub fn mark_executed(&mut self, id: &str, now_secs: u64) {
        let Some(entry) = self.entries.iter_mut().find(|e| e.id == id) else {
            return;
        };
        entry.last_run_epoch_secs = Some(now_secs);
        match entry.recurrence {
            ScheduleRecurrence::Once => {
                entry.enabled = false;
            }
            ScheduleRecurrence::Daily => {
                let mut next = entry.next_run_epoch_secs;
                while next <= now_secs {
                    next = next.saturating_add(86_400);
                }
                entry.next_run_epoch_secs = next;
            }
            ScheduleRecurrence::Weekly => {
                let mut next = entry.next_run_epoch_secs;
                while next <= now_secs {
                    next = next.saturating_add(7 * 86_400);
                }
                entry.next_run_epoch_secs = next;
            }
            ScheduleRecurrence::Weekdays => {
                let mut next = entry.next_run_epoch_secs;
                loop {
                    next = next.saturating_add(86_400);
                    // 1970-01-01 was Thursday (day 4). Mon=1..Fri=5, Sat=6, Sun=0.
                    let dow = ((next / 86_400) + 4) % 7;
                    if next > now_secs && (1..=5).contains(&dow) {
                        break;
                    }
                }
                entry.next_run_epoch_secs = next;
            }
        }
    }

    /// Execute all currently due scheduled recordings with R16-bounded
    /// concurrency (each bounded by its `duration_secs` and shared `stop` flag)
    /// and persist updated state.
    pub fn run_due_schedules(
        &mut self,
        now_secs: u64,
        library_root: &Path,
        stop: Arc<AtomicBool>,
    ) -> Vec<(String, R<RadioRecordSummary>)> {
        let due = self.due_schedules(now_secs);
        if due.is_empty() {
            return Vec::new();
        }
        let tasks: Vec<(String, String, RadioRecordConfig, Arc<AtomicBool>)> = due
            .iter()
            .map(|sched| {
                let id = sched.id.clone();
                let url = sched.station_url.clone();
                let mut cfg = RadioRecordConfig::new(library_root.to_path_buf());
                if !sched.station_name.is_empty() {
                    cfg.station_name = Some(sched.station_name.clone());
                }
                cfg.auto_split_tracks = sched.auto_split_tracks;
                cfg.max_duration = Some(Duration::from_secs(sched.duration_secs));
                (id, url, cfg, stop.clone())
            })
            .collect();
        let results = run_bounded_parallel(tasks, |(id, url, cfg, s)| {
            let res = record_radio_stream(&url, &cfg, &s);
            (id, res)
        });
        for (id, _) in &results {
            self.mark_executed(id, now_secs);
        }
        let _ = self.save_to_library(library_root);
        results
    }
}

// ===========================================================================
// 4. STREAMING INTERNET RADIO RECORDER (SHOUTcast / Icecast ICY, R16-Budgeted)
// ===========================================================================

/// Configuration for recording an internet radio stream with ICY track splitting.
#[derive(Clone, Debug)]
pub struct RadioRecordConfig {
    /// Root library directory (`<library_root>/Radio/<Station>/` created underneath).
    pub library_root: PathBuf,
    /// Optional explicit station override name (falls back to `icy-name` header).
    pub station_name: Option<String>,
    /// Automatically split output into separate tagged tracks whenever `StreamTitle` changes.
    pub auto_split_tracks: bool,
    /// Embed ID3v2.3 metadata tags (`TIT2`, `TPE1`, `TALB`, `TCON`, `TRCK`) on MP3/AAC tracks.
    pub embed_id3_tags: bool,
    /// Skip writing duplicate track titles already recorded in this session.
    pub skip_duplicates: bool,
    /// Minimum audio payload bytes before finalizing a split track.
    pub min_track_bytes: usize,
    /// Optional hard cap on total audio bytes captured (`None` = until stream ends or stop flag).
    pub max_bytes: Option<usize>,
    /// Optional cap on total completed tracks captured (`None` = unlimited).
    pub max_tracks: Option<usize>,
    /// Optional wall-clock recording duration cap (used by scheduled recordings).
    pub max_duration: Option<Duration>,
    /// Socket connect & read timeout.
    pub timeout: Duration,
}

impl RadioRecordConfig {
    pub fn new(library_root: PathBuf) -> Self {
        Self {
            library_root,
            station_name: None,
            auto_split_tracks: true,
            embed_id3_tags: true,
            skip_duplicates: false,
            min_track_bytes: 1,
            max_bytes: None,
            max_tracks: None,
            max_duration: None,
            timeout: Duration::from_secs(15),
        }
    }
}

/// One recorded radio track written and tagged in the library.
#[derive(Clone, Debug)]
pub struct RecordedRadioTrack {
    pub track_number: u32,
    pub artist: String,
    pub title: String,
    pub path: PathBuf,
    pub audio_bytes: usize,
    pub tagged: bool,
}

/// Summary returned after an internet radio recording session finishes.
#[derive(Clone, Debug)]
pub struct RadioRecordSummary {
    pub url: String,
    pub station_name: String,
    pub genre: String,
    pub bitrate_kbps: Option<u32>,
    pub content_type: String,
    pub icy_metaint: usize,
    pub tracks: Vec<RecordedRadioTrack>,
    pub total_audio_bytes: u64,
    pub metadata_updates: usize,
    pub wishlist_matches: Vec<WishlistMatch>,
}

/// Live telemetry snapshot for one station inside [`MultiStationSession`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StationSessionStatus {
    pub station_name: String,
    pub url: String,
    pub running: bool,
    pub current_track: String,
    pub tracks_recorded: usize,
    pub audio_bytes: u64,
    pub wishlist_hits: usize,
    pub last_error: Option<String>,
}

/// Parse an ICY inline metadata block such as `StreamTitle='Miles Davis - So What';StreamUrl='';`.
pub fn parse_icy_stream_title(meta: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(meta);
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

/// Record a live SHOUTcast/Icecast internet radio stream to disk using a fixed
/// 64 KiB R16-budgeted I/O buffer (zero unbounded track RAM buffering), demuxing
/// inline ICY metadata blocks, splitting automatically on track transitions,
/// tagging tracks with ID3v2.3 metadata, and organizing under `<root>/Radio/<Station>/`.
pub fn record_radio_stream(
    url: &str,
    config: &RadioRecordConfig,
    stop: &AtomicBool,
) -> R<RadioRecordSummary> {
    record_radio_stream_internal(url, config, stop, None, None)
}

/// Record a live radio stream while automatically matching and fulfilling items
/// from a shared [`RadioWishlist`].
pub fn record_radio_stream_with_wishlist(
    url: &str,
    config: &RadioRecordConfig,
    stop: &AtomicBool,
    wishlist: Arc<Mutex<RadioWishlist>>,
) -> R<RadioRecordSummary> {
    record_radio_stream_internal(url, config, stop, Some(wishlist), None)
}

fn record_radio_stream_internal(
    url: &str,
    config: &RadioRecordConfig,
    stop: &AtomicBool,
    wishlist: Option<Arc<Mutex<RadioWishlist>>>,
    live_status: Option<Arc<Mutex<StationSessionStatus>>>,
) -> R<RadioRecordSummary> {
    let parsed = parse_http_url(url)?;
    if parsed.https {
        // HTTPS radio streams stream directly into disk under R16 budget.
        let station_name = config
            .station_name
            .clone()
            .unwrap_or_else(|| parsed.host.clone());
        let station_dir = config
            .library_root
            .join("Radio")
            .join(sanitize_path_component(&station_name, "Internet Radio"));
        fs::create_dir_all(&station_dir).map_err(|e| e.to_string())?;
        let part_id = NEXT_PART_FILE_ID.fetch_add(1, Ordering::Relaxed);
        let part_path = station_dir.join(format!(".https-{}-{part_id}.part", std::process::id()));
        let _cleanup = TempPartCleanup(part_path.clone());
        let hdrs = vec![("Icy-MetaData".to_owned(), "1".to_owned())];
        let (ct, written) =
            http_stream_to_file(url, config.timeout, &hdrs, &part_path, &[], stop)?;
        return finalize_streamed_part_radio(url, config, &station_name, &station_dir, &ct, &part_path, written);
    }

    // Reserve fixed 64 KiB R16 I/O buffer for the entire live stream lifetime.
    let _budget = RadioBudgetGuard::reserve("radio_stream", STREAM_IO_CHUNK_BYTES as u64)?;
    let started = std::time::Instant::now();

    let addr = (parsed.host.as_str(), parsed.port)
        .to_socket_addrs()
        .map_err(|e| format!("Resolve {}:{}: {e}", parsed.host, parsed.port))?
        .next()
        .ok_or_else(|| format!("No address resolved for {}", parsed.host))?;
    let mut stream = TcpStream::connect_timeout(&addr, config.timeout)
        .map_err(|e| format!("Connect radio stream {url}: {e}"))?;
    let _ = stream.set_read_timeout(Some(config.timeout));
    let _ = stream.set_write_timeout(Some(config.timeout));

    let req = format!(
        "GET {} HTTP/1.1\r\nHost: {}:{}\r\nIcy-MetaData: 1\r\nConnection: close\r\nAccept: */*\r\n\r\n",
        parsed.path_and_query, parsed.host, parsed.port
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Send radio request: {e}"))?;

    // Read response headers up to `\r\n\r\n` without losing initial audio bytes.
    let mut header_buf = Vec::with_capacity(2048);
    let mut tmp = [0u8; 1024];
    let header_end = loop {
        let n = stream
            .read(&mut tmp)
            .map_err(|e| format!("Read radio response headers: {e}"))?;
        if n == 0 {
            return Err("Radio server closed connection before headers completed".into());
        }
        header_buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = header_buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if header_buf.len() > 64 * 1024 {
            return Err("Radio response headers exceeded 64 KiB".into());
        }
    };

    let hdr_text = String::from_utf8_lossy(&header_buf[..header_end]);
    let status_line = hdr_text.lines().next().unwrap_or("");
    let ok_status = status_line.contains(" 200 ")
        || status_line.starts_with("ICY 200")
        || status_line.ends_with(" 200");
    if !ok_status {
        return Err(format!("Radio stream refused connection: {status_line}"));
    }

    let mut icy_name = String::new();
    let mut icy_genre = String::new();
    let mut icy_br: Option<u32> = None;
    let mut icy_metaint = 0usize;
    let mut content_type = "audio/mpeg".to_owned();

    for line in hdr_text.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "icy-name" => icy_name = val.to_owned(),
                "icy-genre" => icy_genre = val.to_owned(),
                "icy-br" => icy_br = val.parse().ok(),
                "icy-metaint" => icy_metaint = val.parse().unwrap_or(0),
                "content-type" => content_type = val.to_owned(),
                _ => {}
            }
        }
    }

    let station_name = config
        .station_name
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| (!icy_name.is_empty()).then_some(icy_name))
        .unwrap_or_else(|| parsed.host.clone());
    let ext = extension_for_audio_mime(&content_type, url);
    let station_dir = config
        .library_root
        .join("Radio")
        .join(sanitize_path_component(&station_name, "Internet Radio"));
    fs::create_dir_all(&station_dir)
        .map_err(|e| format!("Create radio folder {}: {e}", station_dir.display()))?;

    if let Some(ref st) = live_status {
        if let Ok(mut g) = st.lock() {
            g.station_name = station_name.clone();
            g.running = true;
        }
    }

    let part_id = NEXT_PART_FILE_ID.fetch_add(1, Ordering::Relaxed);
    let part_path = station_dir.join(format!(".live-{}-{part_id}.part", std::process::id()));
    let _part_cleanup = TempPartCleanup(part_path.clone());
    let mut part_file = File::create(&part_path)
        .map_err(|e| format!("Create radio staging file {}: {e}", part_path.display()))?;
    let mut part_bytes: u64 = 0;

    let mut buffered = header_buf[header_end + 4..].to_vec();
    let mut buf_pos = 0usize;
    let mut io_scratch = vec![0u8; STREAM_IO_CHUNK_BYTES];

    // Stream `wanted` bytes directly from socket/remainder into `dst_file` in bounded chunks.
    let stream_audio_to_part = |stream: &mut TcpStream,
                                buffered: &mut Vec<u8>,
                                buf_pos: &mut usize,
                                dst: &mut File,
                                scratch: &mut [u8],
                                wanted: usize,
                                stop: &AtomicBool|
     -> R<usize> {
        let mut written = 0usize;
        while written < wanted {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            if *buf_pos < buffered.len() {
                let avail = buffered.len() - *buf_pos;
                let take = avail.min(wanted - written);
                dst.write_all(&buffered[*buf_pos..*buf_pos + take])
                    .map_err(|e| format!("Write staged radio audio: {e}"))?;
                *buf_pos += take;
                written += take;
                continue;
            }
            buffered.clear();
            *buf_pos = 0;
            let want_now = (wanted - written).min(scratch.len());
            match stream.read(&mut scratch[..want_now]) {
                Ok(0) => break,
                Ok(n) => {
                    dst.write_all(&scratch[..n])
                        .map_err(|e| format!("Write staged radio audio: {e}"))?;
                    written += n;
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    break;
                }
                Err(e) => return Err(format!("Read radio audio stream: {e}")),
            }
        }
        Ok(written)
    };

    // Read short inline ICY metadata block (at most 255 * 16 = 4080 bytes).
    let read_meta_bytes = |stream: &mut TcpStream,
                           buffered: &mut Vec<u8>,
                           buf_pos: &mut usize,
                           wanted: usize,
                           stop: &AtomicBool|
     -> R<Vec<u8>> {
        let mut out = Vec::with_capacity(wanted);
        while out.len() < wanted {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            if *buf_pos < buffered.len() {
                let avail = buffered.len() - *buf_pos;
                let take = avail.min(wanted - out.len());
                out.extend_from_slice(&buffered[*buf_pos..*buf_pos + take]);
                *buf_pos += take;
                continue;
            }
            buffered.clear();
            *buf_pos = 0;
            let mut chunk = [0u8; 4096];
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => buffered.extend_from_slice(&chunk[..n]),
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    break;
                }
                Err(e) => return Err(format!("Read ICY metadata: {e}")),
            }
        }
        Ok(out)
    };

    let mut tracks: Vec<RecordedRadioTrack> = Vec::new();
    let mut wishlist_matches: Vec<WishlistMatch> = Vec::new();
    let mut seen_titles: HashSet<String> = HashSet::new();
    let mut current_title = String::new();
    let mut total_audio_bytes = 0u64;
    let mut metadata_updates = 0usize;

    let mut flush_track = |tracks: &mut Vec<RecordedRadioTrack>,
                           wishlist_matches: &mut Vec<WishlistMatch>,
                           title_raw: &str,
                           part_file: &mut File,
                           part_bytes: &mut u64,
                           copy_buf: &mut [u8]|
     -> R<bool> {
        let staged_len = *part_bytes;
        let _ = part_file.flush();
        if staged_len < config.min_track_bytes as u64 {
            *part_file = File::create(&part_path)
                .map_err(|e| format!("Reset radio part file: {e}"))?;
            *part_bytes = 0;
            return Ok(false);
        }
        let (artist, title) = if title_raw.trim().is_empty() {
            (
                station_name.clone(),
                format!("Track {:02}", tracks.len() + 1),
            )
        } else {
            split_artist_title(title_raw)
        };
        let dedup_key = format!(
            "{}::{}",
            artist.to_ascii_lowercase(),
            title.to_ascii_lowercase()
        );
        if config.skip_duplicates && !seen_titles.insert(dedup_key) {
            *part_file = File::create(&part_path)
                .map_err(|e| format!("Reset radio part file: {e}"))?;
            *part_bytes = 0;
            return Ok(false);
        }
        let track_num = (tracks.len() + 1) as u32;
        let stem = if artist.is_empty() {
            format!("{track_num:02} - {}", sanitize_path_component(&title, "Track"))
        } else {
            format!(
                "{track_num:02} - {} - {}",
                sanitize_path_component(&artist, "Unknown"),
                sanitize_path_component(&title, "Track")
            )
        };
        let out_path = station_dir.join(format!("{stem}.{ext}"));
        let mut final_file = File::create(&out_path)
            .map_err(|e| format!("Create radio track {}: {e}", out_path.display()))?;
        let mut tagged = false;
        if config.embed_id3_tags && matches!(ext, "mp3" | "aac") {
            let tag = build_id3v23_tag(&title, &artist, &station_name, &icy_genre, Some(track_num));
            if !tag.is_empty() {
                final_file.write_all(&tag).map_err(|e| e.to_string())?;
                tagged = true;
            }
        }
        let copied = stream_copy_file_chunked(&part_path, &mut final_file, copy_buf)?;
        *part_file = File::create(&part_path)
            .map_err(|e| format!("Reset radio part file: {e}"))?;
        *part_bytes = 0;

        if let Some(ref wl) = wishlist {
            if let Ok(mut guard) = wl.lock() {
                let hits = guard.check_and_fulfill(
                    &artist,
                    &title,
                    &icy_genre,
                    &station_name,
                    &out_path,
                );
                if !hits.is_empty() {
                    let _ = guard.save_to_library(&config.library_root);
                    wishlist_matches.extend(hits);
                }
            }
        }

        tracks.push(RecordedRadioTrack {
            track_number: track_num,
            artist,
            title,
            path: out_path,
            audio_bytes: copied as usize,
            tagged,
        });
        if let Some(ref st) = live_status {
            if let Ok(mut g) = st.lock() {
                g.tracks_recorded = tracks.len();
                g.wishlist_hits = wishlist_matches.len();
            }
        }
        Ok(true)
    };

    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        if let Some(max_dur) = config.max_duration {
            if started.elapsed() >= max_dur {
                break;
            }
        }
        if let Some(limit) = config.max_bytes {
            if total_audio_bytes >= limit as u64 {
                break;
            }
        }
        if let Some(max_t) = config.max_tracks {
            if tracks.len() >= max_t {
                break;
            }
        }

        let want_audio = if icy_metaint > 0 {
            icy_metaint
        } else {
            STREAM_IO_CHUNK_BYTES
        };
        let clamped_want = match config.max_bytes {
            Some(limit) => want_audio.min((limit as u64).saturating_sub(total_audio_bytes) as usize),
            None => want_audio,
        };
        if clamped_want == 0 {
            break;
        }

        let got = stream_audio_to_part(
            &mut stream,
            &mut buffered,
            &mut buf_pos,
            &mut part_file,
            &mut io_scratch,
            clamped_want,
            stop,
        )?;
        if got == 0 {
            break;
        }
        total_audio_bytes = total_audio_bytes.saturating_add(got as u64);
        part_bytes = part_bytes.saturating_add(got as u64);
        if let Some(ref st) = live_status {
            if let Ok(mut g) = st.lock() {
                g.audio_bytes = total_audio_bytes;
            }
        }

        if icy_metaint > 0 && got == icy_metaint {
            let len_byte = read_meta_bytes(&mut stream, &mut buffered, &mut buf_pos, 1, stop)?;
            if len_byte.is_empty() {
                break;
            }
            let meta_len = usize::from(len_byte[0]) * 16;
            if meta_len > 0 {
                let meta_bytes =
                    read_meta_bytes(&mut stream, &mut buffered, &mut buf_pos, meta_len, stop)?;
                if let Some(new_title) = parse_icy_stream_title(&meta_bytes) {
                    metadata_updates += 1;
                    if let Some(ref st) = live_status {
                        if let Ok(mut g) = st.lock() {
                            g.current_track = new_title.clone();
                        }
                    }
                    if current_title.is_empty() {
                        current_title = new_title;
                    } else if config.auto_split_tracks && new_title != current_title {
                        let _ = flush_track(
                            &mut tracks,
                            &mut wishlist_matches,
                            &current_title,
                            &mut part_file,
                            &mut part_bytes,
                            &mut io_scratch,
                        )?;
                        current_title = new_title;
                    }
                }
            }
        }
    }

    if part_bytes > 0
        && config
            .max_tracks
            .map_or(true, |max_t| tracks.len() < max_t)
    {
        let _ = flush_track(
            &mut tracks,
            &mut wishlist_matches,
            &current_title,
            &mut part_file,
            &mut part_bytes,
            &mut io_scratch,
        )?;
    }

    if let Some(ref st) = live_status {
        if let Ok(mut g) = st.lock() {
            g.running = false;
            g.tracks_recorded = tracks.len();
            g.audio_bytes = total_audio_bytes;
            g.wishlist_hits = wishlist_matches.len();
        }
    }

    Ok(RadioRecordSummary {
        url: url.to_owned(),
        station_name,
        genre: icy_genre,
        bitrate_kbps: icy_br,
        content_type,
        icy_metaint,
        tracks,
        total_audio_bytes,
        metadata_updates,
        wishlist_matches,
    })
}

fn finalize_streamed_part_radio(
    url: &str,
    config: &RadioRecordConfig,
    station_name: &str,
    station_dir: &Path,
    content_type: &str,
    part_path: &Path,
    written: u64,
) -> R<RadioRecordSummary> {
    let ext = extension_for_audio_mime(content_type, url);
    let out_path = station_dir.join(format!("01 - Recording.{ext}"));
    let mut dst = File::create(&out_path).map_err(|e| e.to_string())?;
    let mut tagged = false;
    if config.embed_id3_tags && matches!(ext, "mp3" | "aac") {
        let tag = build_id3v23_tag("Recording", station_name, station_name, "Radio", Some(1));
        if !tag.is_empty() {
            dst.write_all(&tag).map_err(|e| e.to_string())?;
            tagged = true;
        }
    }
    let mut buf = vec![0u8; STREAM_IO_CHUNK_BYTES];
    let limit = config.max_bytes.map(|b| b as u64).unwrap_or(written);
    let mut src = File::open(part_path).map_err(|e| e.to_string())?;
    let mut remaining = written.min(limit);
    let mut copied = 0u64;
    while remaining > 0 {
        let want = (remaining as usize).min(buf.len());
        let n = src.read(&mut buf[..want]).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        dst.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        copied += n as u64;
        remaining -= n as u64;
    }
    Ok(RadioRecordSummary {
        url: url.to_owned(),
        station_name: station_name.to_owned(),
        genre: String::new(),
        bitrate_kbps: None,
        content_type: content_type.to_owned(),
        icy_metaint: 0,
        tracks: vec![RecordedRadioTrack {
            track_number: 1,
            artist: station_name.to_owned(),
            title: "Recording".to_owned(),
            path: out_path,
            audio_bytes: copied as usize,
            tagged,
        }],
        total_audio_bytes: copied,
        metadata_updates: 0,
        wishlist_matches: Vec::new(),
    })
}

/// Record multiple internet radio stations concurrently across a bounded R16
/// worker pool (parallel multi-station capture, R4 multicore baseline, R16
/// Standard/Performance/YOLO worker limits and streaming disk I/O).
pub fn record_radio_stations_parallel(
    stations: &[(String, RadioRecordConfig)],
    stop: Arc<AtomicBool>,
) -> Vec<R<RadioRecordSummary>> {
    let tasks: Vec<(String, RadioRecordConfig, Arc<AtomicBool>)> = stations
        .iter()
        .map(|(url, cfg)| (url.clone(), cfg.clone(), stop.clone()))
        .collect();
    run_bounded_parallel(tasks, |(u, c, s)| record_radio_stream(&u, &c, &s))
}

/// Live multi-station concurrent recording controller with per-station stop
/// controls, R16-bounded worker concurrency, live telemetry snapshots, and
/// automatic wishlist fulfillment.
pub struct MultiStationSession {
    global_stop: Arc<AtomicBool>,
    stations: Vec<MultiStationSlot>,
    pool_handles: Vec<JoinHandle<()>>,
    results: Arc<Mutex<Vec<Option<R<RadioRecordSummary>>>>>,
}

struct MultiStationSlot {
    stop: Arc<AtomicBool>,
    status: Arc<Mutex<StationSessionStatus>>,
}

impl MultiStationSession {
    pub fn start(
        stations: Vec<(String, RadioRecordConfig)>,
        wishlist: Option<Arc<Mutex<RadioWishlist>>>,
    ) -> Self {
        let global_stop = Arc::new(AtomicBool::new(false));
        let total = stations.len();
        let worker_count = radio_worker_limit(total);
        let mut slots = Vec::with_capacity(total);
        let mut jobs = Vec::with_capacity(total);
        for (idx, (url, cfg)) in stations.into_iter().enumerate() {
            let station_stop = Arc::new(AtomicBool::new(false));
            let combined_name = cfg
                .station_name
                .clone()
                .unwrap_or_else(|| url.clone());
            let status = Arc::new(Mutex::new(StationSessionStatus {
                station_name: combined_name,
                url: url.clone(),
                running: idx < worker_count,
                ..StationSessionStatus::default()
            }));
            slots.push(MultiStationSlot {
                stop: station_stop.clone(),
                status: status.clone(),
            });
            jobs.push((idx, url, cfg, station_stop, status));
        }

        let results: Arc<Mutex<Vec<Option<R<RadioRecordSummary>>>>> =
            Arc::new(Mutex::new((0..total).map(|_| None).collect()));
        let queue = Arc::new(Mutex::new(jobs.into_iter().rev().collect::<Vec<_>>()));
        let active_workers = Arc::new(AtomicUsize::new(0));
        let mut pool_handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let q = queue.clone();
            let res_slots = results.clone();
            let g_stop = global_stop.clone();
            let wl = wishlist.clone();
            let active = active_workers.clone();
            pool_handles.push(thread::spawn(move || loop {
                let next = q.lock().unwrap_or_else(|e| e.into_inner()).pop();
                let Some((idx, url, cfg, station_stop, status)) = next else {
                    break;
                };
                if g_stop.load(Ordering::Relaxed) || station_stop.load(Ordering::Relaxed) {
                    if let Ok(mut g) = status.lock() {
                        g.running = false;
                    }
                    res_slots.lock().unwrap_or_else(|e| e.into_inner())[idx] =
                        Some(Err("Recording stopped before start".into()));
                    continue;
                }
                active.fetch_add(1, Ordering::Relaxed);
                if let Ok(mut g) = status.lock() {
                    g.running = true;
                }
                let res = record_radio_stream_internal(
                    &url,
                    &cfg,
                    &station_stop,
                    wl.clone(),
                    Some(status.clone()),
                );
                active.fetch_sub(1, Ordering::Relaxed);
                if let Ok(mut g) = status.lock() {
                    g.running = false;
                    if let Err(ref err) = res {
                        g.last_error = Some(err.clone());
                    }
                }
                res_slots.lock().unwrap_or_else(|e| e.into_inner())[idx] = Some(res);
            }));
        }
        Self {
            global_stop,
            stations: slots,
            pool_handles,
            results,
        }
    }

    /// Number of worker threads spawned for this session (bounded by R16 mode).
    pub fn worker_count(&self) -> usize {
        self.pool_handles.len()
    }

    pub fn active_count(&self) -> usize {
        self.stations
            .iter()
            .filter(|w| w.status.lock().map(|g| g.running).unwrap_or(false))
            .count()
    }

    pub fn statuses(&self) -> Vec<StationSessionStatus> {
        self.stations
            .iter()
            .filter_map(|w| w.status.lock().ok().map(|g| g.clone()))
            .collect()
    }

    pub fn stop_station(&self, idx: usize) {
        if let Some(w) = self.stations.get(idx) {
            w.stop.store(true, Ordering::Relaxed);
        }
    }

    pub fn stop_all(&self) {
        self.global_stop.store(true, Ordering::Relaxed);
        for w in &self.stations {
            w.stop.store(true, Ordering::Relaxed);
        }
    }

    pub fn join_all(mut self) -> Vec<R<RadioRecordSummary>> {
        for h in self.pool_handles.drain(..) {
            let _ = h.join();
        }
        let mut guard = self.results.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .drain(..)
            .map(|slot| slot.unwrap_or_else(|| Err("Multi-station worker exited without result".into())))
            .collect()
    }
}

impl Drop for MultiStationSession {
    fn drop(&mut self) {
        self.stop_all();
    }
}

// ===========================================================================
// 5. PODCAST RSS 2.0 / ATOM / iTUNES FEED PARSER, SUBSCRIPTIONS & STREAMING SYNC
// ===========================================================================

/// Parsed podcast episode metadata extracted from an RSS 2.0 or Atom feed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PodcastEpisode {
    pub title: String,
    pub guid: String,
    pub enclosure_url: String,
    pub mime_type: String,
    pub pub_date: String,
    pub duration: String,
    pub episode_number: Option<u32>,
}

/// Parsed podcast feed catalog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PodcastFeed {
    pub title: String,
    pub author: String,
    pub description: String,
    pub image_url: Option<String>,
    pub episodes: Vec<PodcastEpisode>,
}

fn unescape_xml(raw: &str) -> String {
    let stripped = if let Some(inner) = raw.trim().strip_prefix("<![CDATA[") {
        inner.strip_suffix("]]>").unwrap_or(inner)
    } else {
        raw.trim()
    };
    stripped
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'")
}

fn extract_xml_tag(block: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let start_idx = block.find(&open)?;
    let after_name = &block[start_idx + open.len()..];
    let first_ch = after_name.chars().next()?;
    if first_ch != '>' && !first_ch.is_whitespace() {
        return None;
    }
    let gt = after_name.find('>')?;
    if after_name[..gt].ends_with('/') {
        return None;
    }
    let content_start = start_idx + open.len() + gt + 1;
    let close = format!("</{tag}>");
    let content_end = block[content_start..].find(&close)? + content_start;
    Some(unescape_xml(&block[content_start..content_end]))
}

fn extract_xml_attr(tag_text: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{attr}={quote}");
        if let Some(pos) = tag_text.find(&needle) {
            let rest = &tag_text[pos + needle.len()..];
            if let Some(end) = rest.find(quote) {
                return Some(unescape_xml(&rest[..end]));
            }
        }
    }
    None
}

fn extract_enclosure(item: &str) -> Option<(String, String)> {
    if let Some(pos) = item.find("<enclosure") {
        let rest = &item[pos..];
        let end = rest.find('>')?;
        let tag = &rest[..=end];
        let url = extract_xml_attr(tag, "url")?;
        let mime = extract_xml_attr(tag, "type").unwrap_or_else(|| "audio/mpeg".to_owned());
        return Some((url, mime));
    }
    let mut search = item;
    while let Some(pos) = search.find("<link") {
        let rest = &search[pos..];
        let Some(end) = rest.find('>') else { break };
        let tag = &rest[..=end];
        if extract_xml_attr(tag, "rel").as_deref() == Some("enclosure") {
            if let Some(href) = extract_xml_attr(tag, "href") {
                let mime = extract_xml_attr(tag, "type").unwrap_or_else(|| "audio/mpeg".to_owned());
                return Some((href, mime));
            }
        }
        search = &rest[end + 1..];
    }
    None
}

/// Parse an RSS 2.0 / iTunes or Atom podcast feed XML document in pure Rust.
pub fn parse_podcast_feed(xml: &str) -> R<PodcastFeed> {
    let is_atom = xml.contains("<feed") && xml.contains("<entry");
    let item_open = if is_atom { "<entry" } else { "<item" };
    let item_close = if is_atom { "</entry>" } else { "</item>" };

    let header_block = match xml.find(item_open) {
        Some(idx) => &xml[..idx],
        None => xml,
    };

    let title = extract_xml_tag(header_block, "title")
        .filter(|s| !s.is_empty())
        .ok_or("Podcast feed carries no <title>")?;
    let author = extract_xml_tag(header_block, "itunes:author")
        .or_else(|| extract_xml_tag(header_block, "author"))
        .or_else(|| extract_xml_tag(header_block, "name"))
        .unwrap_or_default();
    let description = extract_xml_tag(header_block, "description")
        .or_else(|| extract_xml_tag(header_block, "subtitle"))
        .unwrap_or_default();
    let image_url = header_block.find("<itunes:image").and_then(|pos| {
        let rest = &header_block[pos..];
        let end = rest.find('>')?;
        extract_xml_attr(&rest[..=end], "href")
    });

    let mut episodes = Vec::new();
    let mut cursor = xml;
    while let Some(pos) = cursor.find(item_open) {
        let rest = &cursor[pos..];
        let after_tag = &rest[item_open.len()..];
        if !after_tag.starts_with('>') && !after_tag.starts_with(char::is_whitespace) {
            cursor = after_tag;
            continue;
        }
        let Some(end) = rest.find(item_close) else {
            break;
        };
        let block = &rest[..end + item_close.len()];
        if let Some((enclosure_url, mime_type)) = extract_enclosure(block) {
            let ep_title = extract_xml_tag(block, "title")
                .unwrap_or_else(|| format!("Episode {}", episodes.len() + 1));
            let guid = extract_xml_tag(block, "guid")
                .or_else(|| extract_xml_tag(block, "id"))
                .unwrap_or_else(|| enclosure_url.clone());
            let pub_date = extract_xml_tag(block, "pubDate")
                .or_else(|| extract_xml_tag(block, "published"))
                .unwrap_or_default();
            let duration = extract_xml_tag(block, "itunes:duration").unwrap_or_default();
            let episode_number = extract_xml_tag(block, "itunes:episode")
                .and_then(|s| s.trim().parse::<u32>().ok());
            episodes.push(PodcastEpisode {
                title: ep_title,
                guid,
                enclosure_url,
                mime_type,
                pub_date,
                duration,
                episode_number,
            });
        }
        cursor = &rest[end + item_close.len()..];
    }

    Ok(PodcastFeed {
        title,
        author,
        description,
        image_url,
        episodes,
    })
}

/// Configuration for streaming podcast episodes from an RSS/Atom feed.
#[derive(Clone, Debug)]
pub struct PodcastRecordConfig {
    /// Root library directory (`<library_root>/Podcasts/<Show>/` created underneath).
    pub library_root: PathBuf,
    /// Maximum number of episodes to download (`None` = all matching episodes).
    pub max_episodes: Option<usize>,
    /// Optional case-insensitive substring filter matching episode titles.
    pub episode_filter: Option<String>,
    /// Embed ID3v2.3 metadata tags (`TIT2`, `TPE1`, `TALB`, `TRCK`) on MP3/AAC episodes.
    pub embed_id3_tags: bool,
    /// Skip episodes whose GUID already exists in `<Show>/episodes.json`.
    pub skip_already_downloaded: bool,
    /// HTTP connect/read timeout per request.
    pub timeout: Duration,
}

impl PodcastRecordConfig {
    pub fn new(library_root: PathBuf) -> Self {
        Self {
            library_root,
            max_episodes: None,
            episode_filter: None,
            embed_id3_tags: true,
            skip_already_downloaded: true,
            timeout: Duration::from_secs(20),
        }
    }
}

/// One recorded podcast episode stored in the library.
#[derive(Clone, Debug)]
pub struct RecordedPodcastEpisode {
    pub title: String,
    pub guid: String,
    pub path: PathBuf,
    pub bytes_written: usize,
    pub tagged: bool,
}

/// Summary returned after syncing/recording a podcast feed.
#[derive(Clone, Debug)]
pub struct PodcastRecordSummary {
    pub feed_url: String,
    pub show_title: String,
    pub author: String,
    pub total_in_feed: usize,
    pub downloaded: Vec<RecordedPodcastEpisode>,
    pub skipped_existing: usize,
}

/// Fetch a podcast RSS/Atom feed (bounded via R16 `memory_budget`), stream new
/// matching episodes directly to disk in 64 KiB R16-budgeted chunks (zero
/// whole-episode RAM buffering), embed clean ID3v2.3 tags, persist GUID
/// deduplication (`episodes.json`), and organize under `<root>/Podcasts/<Show>/`.
pub fn record_podcast_feed(
    feed_url: &str,
    config: &PodcastRecordConfig,
    stop: &AtomicBool,
) -> R<PodcastRecordSummary> {
    let (_, xml_bytes) =
        http_get_bytes_bounded(feed_url, config.timeout, &[], MAX_METADATA_FETCH_BYTES)?;
    let xml = String::from_utf8_lossy(&xml_bytes);
    let feed = parse_podcast_feed(&xml)?;

    let show_dir = config
        .library_root
        .join("Podcasts")
        .join(sanitize_path_component(&feed.title, "Podcast"));
    fs::create_dir_all(&show_dir)
        .map_err(|e| format!("Create podcast folder {}: {e}", show_dir.display()))?;

    let state_path = show_dir.join("episodes.json");
    let mut recorded_guids: HashSet<String> = fs::read_to_string(&state_path)
        .ok()
        .and_then(|txt| serde_json::from_str::<serde_json::Value>(&txt).ok())
        .and_then(|v| {
            v.get("recorded_guids").and_then(|a| a.as_array()).map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(str::to_owned))
                    .collect()
            })
        })
        .unwrap_or_default();

    let mut downloaded = Vec::new();
    let mut skipped_existing = 0usize;

    for (idx, ep) in feed.episodes.iter().enumerate() {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        if let Some(ref query) = config.episode_filter {
            if !ep
                .title
                .to_ascii_lowercase()
                .contains(&query.trim().to_ascii_lowercase())
            {
                continue;
            }
        }
        if config.skip_already_downloaded && recorded_guids.contains(&ep.guid) {
            skipped_existing += 1;
            continue;
        }
        if let Some(max_ep) = config.max_episodes {
            if downloaded.len() >= max_ep {
                break;
            }
        }

        let ext = extension_for_audio_mime(&ep.mime_type, &ep.enclosure_url);
        let ep_num = ep.episode_number.unwrap_or((idx + 1) as u32);
        let file_name = format!(
            "{ep_num:03} - {}.{ext}",
            sanitize_path_component(&ep.title, "Episode")
        );
        let out_path = show_dir.join(&file_name);
        let id3_prefix = if config.embed_id3_tags && matches!(ext, "mp3" | "aac") {
            build_id3v23_tag(&ep.title, &feed.author, &feed.title, "Podcast", Some(ep_num))
        } else {
            Vec::new()
        };
        let tagged = !id3_prefix.is_empty();
        let (_ct, bytes_written) = http_stream_to_file(
            &ep.enclosure_url,
            config.timeout,
            &[],
            &out_path,
            &id3_prefix,
            stop,
        )?;
        recorded_guids.insert(ep.guid.clone());
        downloaded.push(RecordedPodcastEpisode {
            title: ep.title.clone(),
            guid: ep.guid.clone(),
            path: out_path,
            bytes_written: bytes_written as usize,
            tagged,
        });
    }

    let mut guids_sorted: Vec<String> = recorded_guids.into_iter().collect();
    guids_sorted.sort();
    let state_doc = json!({
        "show_title": feed.title,
        "author": feed.author,
        "recorded_guids": guids_sorted,
    });
    let _ = fs::write(
        &state_path,
        serde_json::to_string_pretty(&state_doc).unwrap_or_default(),
    );

    Ok(PodcastRecordSummary {
        feed_url: feed_url.to_owned(),
        show_title: feed.title,
        author: feed.author,
        total_in_feed: feed.episodes.len(),
        downloaded,
        skipped_existing,
    })
}

/// One subscribed podcast feed persisted for automatic sync.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PodcastSubscription {
    pub feed_url: String,
    pub title: String,
    pub enabled: bool,
    pub max_episodes_per_sync: Option<usize>,
    pub last_synced_epoch_secs: Option<u64>,
}

/// Persistent podcast subscription store (`<library_root>/Podcasts/podcast_subscriptions.json`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PodcastSubscriptionStore {
    pub subscriptions: Vec<PodcastSubscription>,
}

impl PodcastSubscriptionStore {
    pub fn store_path(library_root: &Path) -> PathBuf {
        library_root.join("Podcasts").join("podcast_subscriptions.json")
    }

    pub fn load_from_library(library_root: &Path) -> Self {
        let path = Self::store_path(library_root);
        fs::read_to_string(&path)
            .ok()
            .and_then(|txt| serde_json::from_str::<Self>(&txt).ok())
            .unwrap_or_default()
    }

    pub fn save_to_library(&self, library_root: &Path) -> R<PathBuf> {
        let path = Self::store_path(library_root);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(&path, json).map_err(|e| e.to_string())?;
        Ok(path)
    }

    pub fn subscribe(
        &mut self,
        feed_url: &str,
        title: Option<&str>,
        max_episodes_per_sync: Option<usize>,
    ) -> PodcastSubscription {
        let trimmed = feed_url.trim().to_owned();
        let entry = PodcastSubscription {
            feed_url: trimmed.clone(),
            title: title
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Podcast Feed")
                .to_owned(),
            enabled: true,
            max_episodes_per_sync,
            last_synced_epoch_secs: None,
        };
        if let Some(existing) = self
            .subscriptions
            .iter_mut()
            .find(|s| s.feed_url.eq_ignore_ascii_case(&trimmed))
        {
            *existing = entry.clone();
        } else {
            self.subscriptions.push(entry.clone());
        }
        entry
    }

    pub fn unsubscribe(&mut self, feed_url: &str) -> bool {
        let before = self.subscriptions.len();
        self.subscriptions
            .retain(|s| !s.feed_url.eq_ignore_ascii_case(feed_url.trim()));
        self.subscriptions.len() != before
    }

    /// Sync all enabled podcast subscriptions with R16-bounded parallelism and
    /// streaming disk I/O, updating feed titles & last-sync timestamps on disk.
    pub fn sync_all(
        &mut self,
        library_root: &Path,
        stop: Arc<AtomicBool>,
    ) -> Vec<(String, R<PodcastRecordSummary>)> {
        let active: Vec<(String, PodcastRecordConfig, Arc<AtomicBool>)> = self
            .subscriptions
            .iter()
            .filter(|s| s.enabled)
            .map(|sub| {
                let mut cfg = PodcastRecordConfig::new(library_root.to_path_buf());
                cfg.max_episodes = sub.max_episodes_per_sync;
                (sub.feed_url.clone(), cfg, stop.clone())
            })
            .collect();
        let results = run_bounded_parallel(active, |(url, cfg, s)| {
            let res = record_podcast_feed(&url, &cfg, &s);
            (url, res)
        });
        let now = now_epoch_secs();
        for (url, res) in &results {
            if let Ok(ref sum) = res {
                if let Some(sub) = self
                    .subscriptions
                    .iter_mut()
                    .find(|s| s.feed_url.eq_ignore_ascii_case(url))
                {
                    if !sum.show_title.trim().is_empty() {
                        sub.title = sum.show_title.clone();
                    }
                    sub.last_synced_epoch_secs = Some(now);
                }
            }
        }
        let _ = self.save_to_library(library_root);
        results
    }
}

// ===========================================================================
// 6. CLI ENTRYPOINTS (RADIO, MULTI-STATION, CATALOG, WISHLIST, SCHEDULE, PODCASTS)
// ===========================================================================

fn radio_summary_json(summary: &RadioRecordSummary) -> serde_json::Value {
    json!({
        "url": summary.url,
        "station_name": summary.station_name,
        "genre": summary.genre,
        "bitrate_kbps": summary.bitrate_kbps,
        "content_type": summary.content_type,
        "icy_metaint": summary.icy_metaint,
        "total_audio_bytes": summary.total_audio_bytes,
        "metadata_updates": summary.metadata_updates,
        "wishlist_matches": summary.wishlist_matches.iter().map(|m| json!({
            "wishlist_id": m.wishlist_id,
            "artist": m.artist,
            "title": m.title,
            "station_name": m.station_name,
            "path": m.path.display().to_string(),
        })).collect::<Vec<_>>(),
        "tracks": summary.tracks.iter().map(|t| json!({
            "track_number": t.track_number,
            "artist": t.artist,
            "title": t.title,
            "path": t.path.display().to_string(),
            "audio_bytes": t.audio_bytes,
            "tagged": t.tagged,
        })).collect::<Vec<_>>(),
    })
}

/// CLI entrypoint (`--radio-record <url> [--out <dir>] [--station <name>] [--max-bytes <n>] [--max-tracks <n>]`).
pub fn cli_radio(args: &[String]) -> R<String> {
    let url = args
        .get(2)
        .filter(|s| !s.starts_with("--"))
        .ok_or("Usage: disc-library --radio-record <url> [--out <library_dir>] [--station <name>] [--max-bytes <n>] [--max-tracks <n>]")?;
    let mut out_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut cfg = RadioRecordConfig::new(out_dir.clone());
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                cfg.library_root = out_dir.clone();
                i += 2;
            }
            "--station" if i + 1 < args.len() => {
                cfg.station_name = Some(args[i + 1].clone());
                i += 2;
            }
            "--max-bytes" if i + 1 < args.len() => {
                cfg.max_bytes = args[i + 1].parse().ok();
                i += 2;
            }
            "--max-tracks" if i + 1 < args.len() => {
                cfg.max_tracks = args[i + 1].parse().ok();
                i += 2;
            }
            "--duration" if i + 1 < args.len() => {
                cfg.max_duration = args[i + 1].parse::<u64>().ok().map(Duration::from_secs);
                i += 2;
            }
            _ => i += 1,
        }
    }
    let wl = Arc::new(Mutex::new(RadioWishlist::load_from_library(&out_dir)));
    let stop = AtomicBool::new(false);
    let summary = record_radio_stream_with_wishlist(url, &cfg, &stop, wl)?;
    Ok(radio_summary_json(&summary).to_string())
}

/// CLI entrypoint (`--radio-multi <url1> [url2 ...] [--out <dir>] [--max-bytes <n>] [--max-tracks <n>]`).
pub fn cli_radio_multi(args: &[String]) -> R<String> {
    let mut urls = Vec::new();
    let mut out_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut max_bytes = None;
    let mut max_tracks = None;
    let mut max_duration = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--max-bytes" if i + 1 < args.len() => {
                max_bytes = args[i + 1].parse().ok();
                i += 2;
            }
            "--max-tracks" if i + 1 < args.len() => {
                max_tracks = args[i + 1].parse().ok();
                i += 2;
            }
            "--duration" if i + 1 < args.len() => {
                max_duration = args[i + 1].parse::<u64>().ok().map(Duration::from_secs);
                i += 2;
            }
            s if !s.starts_with("--") => {
                urls.push(s.to_owned());
                i += 1;
            }
            _ => i += 1,
        }
    }
    if urls.is_empty() {
        return Err("Usage: disc-library --radio-multi <url1> [url2 ...] [--out <dir>] [--max-bytes <n>] [--max-tracks <n>]".into());
    }
    let stations: Vec<(String, RadioRecordConfig)> = urls
        .into_iter()
        .map(|u| {
            let mut cfg = RadioRecordConfig::new(out_dir.clone());
            cfg.max_bytes = max_bytes;
            cfg.max_tracks = max_tracks;
            cfg.max_duration = max_duration;
            (u, cfg)
        })
        .collect();
    let wl = Arc::new(Mutex::new(RadioWishlist::load_from_library(&out_dir)));
    let session = MultiStationSession::start(stations, Some(wl));
    let results = session.join_all();
    let items: Vec<serde_json::Value> = results
        .into_iter()
        .map(|r| match r {
            Ok(sum) => json!({ "ok": true, "summary": radio_summary_json(&sum) }),
            Err(e) => json!({ "ok": false, "error": e }),
        })
        .collect();
    Ok(json!({ "stations": items }).to_string())
}

/// CLI entrypoint (`--radio-catalog [list|search|add|import|discover] [--out <dir>] ...`).
pub fn cli_radio_catalog(args: &[String]) -> R<String> {
    let sub = args.get(2).map(String::as_str).unwrap_or("list");
    let mut out_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut filter = StationFilter::default();
    let mut name = String::new();
    let mut url = String::new();
    let mut genre = "Radio".to_owned();
    let mut import_path: Option<PathBuf> = None;
    let mut dir_url = String::new();
    let mut i = if matches!(sub, "list" | "search" | "add" | "import" | "discover") {
        3
    } else {
        2
    };
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--query" if i + 1 < args.len() => {
                filter.query = Some(args[i + 1].clone());
                i += 2;
            }
            "--genre" if i + 1 < args.len() => {
                filter.genre = Some(args[i + 1].clone());
                genre = args[i + 1].clone();
                i += 2;
            }
            "--country" if i + 1 < args.len() => {
                filter.country = Some(args[i + 1].clone());
                i += 2;
            }
            "--min-bitrate" if i + 1 < args.len() => {
                filter.min_bitrate_kbps = args[i + 1].parse().ok();
                i += 2;
            }
            "--favorites" => {
                filter.favorites_only = true;
                i += 1;
            }
            "--name" if i + 1 < args.len() => {
                name = args[i + 1].clone();
                i += 2;
            }
            "--url" if i + 1 < args.len() => {
                url = args[i + 1].clone();
                dir_url = args[i + 1].clone();
                i += 2;
            }
            "--file" if i + 1 < args.len() => {
                import_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mut cat = StationCatalog::load_from_library(&out_dir);
    match sub {
        "add" => {
            if url.trim().is_empty() {
                return Err("Usage: --radio-catalog add --name <name> --url <stream_url> [--genre <genre>] [--out <dir>]".into());
            }
            let st = StationEntry {
                id: format!("custom-{}", sanitize_path_component(&name, "station").to_ascii_lowercase()),
                name: if name.trim().is_empty() { url.clone() } else { name },
                stream_url: url,
                genre,
                country: String::new(),
                codec: "MP3".into(),
                bitrate_kbps: 128,
                favorite: false,
            };
            cat.add_or_update(st.clone());
            cat.save_to_library(&out_dir)?;
            Ok(json!({ "added": st, "total": cat.stations.len() }).to_string())
        }
        "import" => {
            let p = import_path.ok_or("Usage: --radio-catalog import --file <playlist.m3u|pls|xspf> [--out <dir>]")?;
            let txt = fs::read_to_string(&p).map_err(|e| e.to_string())?;
            let n = cat.import_playlist_text(&txt, &genre);
            cat.save_to_library(&out_dir)?;
            Ok(json!({ "imported": n, "total": cat.stations.len() }).to_string())
        }
        "discover" => {
            let endpoint = if dir_url.trim().is_empty() {
                "https://de1.api.radio-browser.info/json/stations/topvote/50".to_owned()
            } else {
                dir_url
            };
            let found = discover_stations_online(&endpoint, &filter, Duration::from_secs(12))?;
            Ok(json!({ "count": found.len(), "stations": found }).to_string())
        }
        _ => {
            let found = cat.search(&filter);
            Ok(json!({ "count": found.len(), "genres": cat.genres(), "stations": found }).to_string())
        }
    }
}

/// CLI entrypoint (`--radio-wishlist [list|add|remove] [--out <dir>] [--artist <a>] [--title <t>] [--genre <g>] [--id <id>]`).
pub fn cli_radio_wishlist(args: &[String]) -> R<String> {
    let sub = args.get(2).map(String::as_str).unwrap_or("list");
    let mut out_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut artist = String::new();
    let mut title = String::new();
    let mut genre = String::new();
    let mut id = String::new();
    let mut i = if matches!(sub, "list" | "add" | "remove") { 3 } else { 2 };
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--artist" if i + 1 < args.len() => {
                artist = args[i + 1].clone();
                i += 2;
            }
            "--title" if i + 1 < args.len() => {
                title = args[i + 1].clone();
                i += 2;
            }
            "--genre" if i + 1 < args.len() => {
                genre = args[i + 1].clone();
                i += 2;
            }
            "--id" if i + 1 < args.len() => {
                id = args[i + 1].clone();
                i += 2;
            }
            _ => i += 1,
        }
    }
    let mut wl = RadioWishlist::load_from_library(&out_dir);
    match sub {
        "add" => {
            if artist.trim().is_empty() && title.trim().is_empty() && genre.trim().is_empty() {
                return Err("Usage: --radio-wishlist add [--artist <name>] [--title <song>] [--genre <genre>] [--out <dir>]".into());
            }
            let item = wl.add(&artist, &title, &genre);
            wl.save_to_library(&out_dir)?;
            Ok(json!({ "added": item, "total": wl.items.len() }).to_string())
        }
        "remove" => {
            let removed = wl.remove(&id);
            wl.save_to_library(&out_dir)?;
            Ok(json!({ "removed": removed, "total": wl.items.len() }).to_string())
        }
        _ => Ok(json!({ "count": wl.items.len(), "items": wl.items }).to_string()),
    }
}

/// CLI entrypoint (`--radio-schedule [list|add|remove|run-due] [--out <dir>] ...`).
pub fn cli_radio_schedule(args: &[String]) -> R<String> {
    let sub = args.get(2).map(String::as_str).unwrap_or("list");
    let mut out_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut name = String::new();
    let mut url = String::new();
    let mut start_secs = now_epoch_secs();
    let mut duration_secs = 60u64;
    let mut recurrence = ScheduleRecurrence::Once;
    let mut id = String::new();
    let mut i = if matches!(sub, "list" | "add" | "remove" | "run-due") { 3 } else { 2 };
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--name" if i + 1 < args.len() => {
                name = args[i + 1].clone();
                i += 2;
            }
            "--url" if i + 1 < args.len() => {
                url = args[i + 1].clone();
                i += 2;
            }
            "--start" if i + 1 < args.len() => {
                start_secs = args[i + 1].parse().unwrap_or(start_secs);
                i += 2;
            }
            "--duration" if i + 1 < args.len() => {
                duration_secs = args[i + 1].parse().unwrap_or(60);
                i += 2;
            }
            "--recurrence" if i + 1 < args.len() => {
                recurrence = ScheduleRecurrence::parse(&args[i + 1]);
                i += 2;
            }
            "--id" if i + 1 < args.len() => {
                id = args[i + 1].clone();
                i += 2;
            }
            _ => i += 1,
        }
    }
    let mut sched = RecordingSchedule::load_from_library(&out_dir);
    match sub {
        "add" => {
            if url.trim().is_empty() {
                return Err("Usage: --radio-schedule add --url <stream_url> [--name <station>] [--start <epoch_secs>] [--duration <secs>] [--recurrence once|daily|weekly|weekdays]".into());
            }
            let entry = sched.add(&name, &url, start_secs, duration_secs, recurrence, true);
            sched.save_to_library(&out_dir)?;
            Ok(json!({ "added": entry, "total": sched.entries.len() }).to_string())
        }
        "remove" => {
            let removed = sched.remove(&id);
            sched.save_to_library(&out_dir)?;
            Ok(json!({ "removed": removed, "total": sched.entries.len() }).to_string())
        }
        "run-due" => {
            let stop = Arc::new(AtomicBool::new(false));
            let ran = sched.run_due_schedules(now_epoch_secs(), &out_dir, stop);
            let out: Vec<serde_json::Value> = ran
                .into_iter()
                .map(|(sid, r)| match r {
                    Ok(sum) => json!({ "id": sid, "ok": true, "summary": radio_summary_json(&sum) }),
                    Err(e) => json!({ "id": sid, "ok": false, "error": e }),
                })
                .collect();
            Ok(json!({ "executed": out }).to_string())
        }
        _ => Ok(json!({ "count": sched.entries.len(), "entries": sched.entries }).to_string()),
    }
}

/// CLI entrypoint (`--podcast-record <feed_url> [--out <dir>] [--max-episodes <n>] [--episode <filter>]`).
pub fn cli_podcast(args: &[String]) -> R<String> {
    let url = args
        .get(2)
        .filter(|s| !s.starts_with("--"))
        .ok_or("Usage: disc-library --podcast-record <feed_url> [--out <library_dir>] [--max-episodes <n>] [--episode <filter>]")?;
    let mut cfg = PodcastRecordConfig::new(
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    );
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                cfg.library_root = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--max-episodes" if i + 1 < args.len() => {
                cfg.max_episodes = args[i + 1].parse().ok();
                i += 2;
            }
            "--episode" if i + 1 < args.len() => {
                cfg.episode_filter = Some(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }
    let stop = AtomicBool::new(false);
    let summary = record_podcast_feed(url, &cfg, &stop)?;
    Ok(json!({
        "feed_url": summary.feed_url,
        "show_title": summary.show_title,
        "author": summary.author,
        "total_in_feed": summary.total_in_feed,
        "skipped_existing": summary.skipped_existing,
        "downloaded": summary.downloaded.iter().map(|e| json!({
            "title": e.title,
            "guid": e.guid,
            "path": e.path.display().to_string(),
            "bytes_written": e.bytes_written,
            "tagged": e.tagged,
        })).collect::<Vec<_>>(),
    })
    .to_string())
}

/// CLI entrypoint (`--podcast-subscribe <feed_url> [--out <dir>] [--title <name>] [--max-episodes <n>]`).
pub fn cli_podcast_subscribe(args: &[String]) -> R<String> {
    let url = args
        .get(2)
        .filter(|s| !s.starts_with("--"))
        .ok_or("Usage: disc-library --podcast-subscribe <feed_url> [--out <dir>] [--title <name>] [--max-episodes <n>]")?;
    let mut out_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut title: Option<String> = None;
    let mut max_ep: Option<usize> = None;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--title" if i + 1 < args.len() => {
                title = Some(args[i + 1].clone());
                i += 2;
            }
            "--max-episodes" if i + 1 < args.len() => {
                max_ep = args[i + 1].parse().ok();
                i += 2;
            }
            _ => i += 1,
        }
    }
    let mut store = PodcastSubscriptionStore::load_from_library(&out_dir);
    let sub = store.subscribe(url, title.as_deref(), max_ep);
    store.save_to_library(&out_dir)?;
    Ok(json!({ "subscribed": sub, "total": store.subscriptions.len() }).to_string())
}

/// CLI entrypoint (`--podcast-sync [--out <dir>]`).
pub fn cli_podcast_sync(args: &[String]) -> R<String> {
    let mut out_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--out" && i + 1 < args.len() {
            out_dir = PathBuf::from(&args[i + 1]);
            i += 2;
        } else {
            i += 1;
        }
    }
    let mut store = PodcastSubscriptionStore::load_from_library(&out_dir);
    let stop = Arc::new(AtomicBool::new(false));
    let results = store.sync_all(&out_dir, stop);
    let items: Vec<serde_json::Value> = results
        .into_iter()
        .map(|(u, r)| match r {
            Ok(sum) => json!({
                "feed_url": u,
                "ok": true,
                "show_title": sum.show_title,
                "downloaded": sum.downloaded.len(),
                "skipped_existing": sum.skipped_existing,
            }),
            Err(e) => json!({ "feed_url": u, "ok": false, "error": e }),
        })
        .collect();
    Ok(json!({ "synced": items }).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::net::TcpListener;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "disc-lib-radio-podcast-{}-{tag}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_icy_meta_block(title: &str) -> Vec<u8> {
        let text = format!("StreamTitle='{title}';");
        let blocks = text.len().div_ceil(16);
        let mut out = vec![blocks as u8];
        out.extend_from_slice(text.as_bytes());
        out.resize(1 + blocks * 16, 0);
        out
    }

    #[test]
    fn icy_radio_stream_demuxes_metadata_splits_tracks_and_tags_id3v23_e2e() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let track1_audio = vec![0xAAu8; 64];
        let track2_audio = vec![0xBBu8; 64];
        let t1 = track1_audio.clone();
        let t2 = track2_audio.clone();

        let srv = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut req = [0u8; 1024];
            let n = s.read(&mut req).unwrap_or(0);
            let req_str = String::from_utf8_lossy(&req[..n]);
            assert!(
                req_str.contains("Icy-MetaData: 1"),
                "radio client must request ICY metadata"
            );
            let hdr = concat!(
                "ICY 200 OK\r\n",
                "icy-name: Classic Jazz FM\r\n",
                "icy-genre: Jazz\r\n",
                "icy-br: 192\r\n",
                "icy-metaint: 64\r\n",
                "content-type: audio/mpeg\r\n",
                "\r\n"
            );
            s.write_all(hdr.as_bytes()).unwrap();
            s.write_all(&t1).unwrap();
            s.write_all(&make_icy_meta_block("Miles Davis - So What")).unwrap();
            s.write_all(&t1).unwrap();
            s.write_all(&make_icy_meta_block("John Coltrane - Blue Train")).unwrap();
            s.write_all(&t2).unwrap();
        });

        let dir = temp_dir("icy");
        let cfg = RadioRecordConfig::new(dir.clone());
        let stop = AtomicBool::new(false);
        let summary =
            record_radio_stream(&format!("http://127.0.0.1:{port}/stream"), &cfg, &stop)
                .expect("record radio stream");

        assert_eq!(summary.station_name, "Classic Jazz FM");
        assert_eq!(summary.genre, "Jazz");
        assert_eq!(summary.bitrate_kbps, Some(192));
        assert_eq!(summary.icy_metaint, 64);
        assert_eq!(summary.metadata_updates, 2);
        assert_eq!(summary.tracks.len(), 2);

        assert_eq!(summary.tracks[0].artist, "Miles Davis");
        assert_eq!(summary.tracks[0].title, "So What");
        assert!(summary.tracks[0].tagged);
        let bytes0 = fs::read(&summary.tracks[0].path).unwrap();
        assert!(bytes0.starts_with(b"ID3\x03\x00"), "track 0 must carry ID3v2.3 tag");
        assert!(bytes0.ends_with(&[0xAAu8; 128]));

        assert_eq!(summary.tracks[1].artist, "John Coltrane");
        assert_eq!(summary.tracks[1].title, "Blue Train");
        let bytes1 = fs::read(&summary.tracks[1].path).unwrap();
        assert!(bytes1.starts_with(b"ID3\x03\x00"));
        assert!(bytes1.ends_with(&[0xBBu8; 64]));

        // Verify temporary `.part` staging files were cleaned up cleanly.
        let part_leftovers = fs::read_dir(summary.tracks[0].path.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .any(|e| e.file_name().to_string_lossy().ends_with(".part"));
        assert!(!part_leftovers, "temporary .part staging files must be deleted");

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn podcast_rss_feed_streams_to_disk_tags_and_deduplicates_episodes_e2e() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let rss = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>Audio Engineering Weekly</title>
    <itunes:author>Studio Desk</itunes:author>
    <description>Deep dives into mastering and acoustics.</description>
    <item>
      <title><![CDATA[Mastering Dynamics & Loudness]]></title>
      <guid>ep-guid-001</guid>
      <itunes:episode>1</itunes:episode>
      <itunes:duration>42:15</itunes:duration>
      <enclosure url="http://127.0.0.1:{port}/ep1.mp3" type="audio/mpeg" length="128"/>
    </item>
    <item>
      <title>Tape Calibration Basics</title>
      <guid>ep-guid-002</guid>
      <itunes:episode>2</itunes:episode>
      <enclosure url="http://127.0.0.1:{port}/ep2.mp3" type="audio/mpeg" length="96"/>
    </item>
  </channel>
</rss>"#
        );

        let mut routes: HashMap<String, (&str, Vec<u8>)> = HashMap::new();
        routes.insert("/feed.xml".into(), ("application/rss+xml", rss.into_bytes()));
        // Serve ep1 larger than STREAM_IO_CHUNK_BYTES (192 KiB) to exercise multi-chunk streaming!
        routes.insert("/ep1.mp3".into(), ("audio/mpeg", vec![0x11u8; 192 * 1024]));
        routes.insert("/ep2.mp3".into(), ("audio/mpeg", vec![0x22u8; 96]));

        let srv = thread::spawn(move || {
            for _ in 0..4 {
                let Ok((mut s, _)) = listener.accept() else { break };
                let mut req = [0u8; 1024];
                let n = s.read(&mut req).unwrap_or(0);
                let first = String::from_utf8_lossy(&req[..n])
                    .lines()
                    .next()
                    .unwrap_or("")
                    .to_owned();
                let path = first.split_whitespace().nth(1).unwrap_or("/").to_owned();
                if let Some((ct, body)) = routes.get(&path) {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = s.write_all(hdr.as_bytes());
                    let _ = s.write_all(body);
                } else {
                    let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                }
            }
        });

        let dir = temp_dir("podcast");
        let cfg = PodcastRecordConfig::new(dir.clone());
        let stop = AtomicBool::new(false);
        let url = format!("http://127.0.0.1:{port}/feed.xml");
        let summary = record_podcast_feed(&url, &cfg, &stop).expect("record podcast");
        assert_eq!(summary.show_title, "Audio Engineering Weekly");
        assert_eq!(summary.author, "Studio Desk");
        assert_eq!(summary.total_in_feed, 2);
        assert_eq!(summary.downloaded.len(), 2);
        assert_eq!(summary.skipped_existing, 0);
        assert_eq!(summary.downloaded[0].bytes_written, 192 * 1024);
        assert!(summary.downloaded[0].path.to_string_lossy().contains("Podcasts"));
        assert!(summary.downloaded[0].tagged);
        let ep1_bytes = fs::read(&summary.downloaded[0].path).unwrap();
        assert!(ep1_bytes.starts_with(b"ID3\x03\x00"));
        assert!(ep1_bytes.ends_with(&[0x11u8; 256]));

        // Second sync must deduplicate cleanly using recorded GUIDs.
        let second = record_podcast_feed(&url, &cfg, &stop).expect("resync podcast");
        assert_eq!(second.downloaded.len(), 0);
        assert_eq!(second.skipped_existing, 2);

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn catalog_discovery_playlist_import_wishlist_scheduler_and_multi_station_e2e() {
        let dir = temp_dir("workflow");

        // 1. StationCatalog search, favorites, persistence, M3U/PLS/XSPF import & online JSON discovery
        let mut cat = StationCatalog::load_from_library(&dir);
        assert!(cat.stations.len() >= 12);
        let jazz = cat.search(&StationFilter {
            genre: Some("jazz".into()),
            ..StationFilter::default()
        });
        assert!(!jazz.is_empty());

        let m3u = "#EXTM3U\n#EXTINF:-1,Late Night Vinyl\nhttp://127.0.0.1:9991/vinyl.mp3\n";
        let pls = "[playlist]\nNumberOfEntries=1\nFile1=http://127.0.0.1:9992/synth.mp3\nTitle1=Analog Synth FM\n";
        let xspf = "<playlist><trackList><track><title>Baroque Strings</title><location>http://127.0.0.1:9993/baroque.mp3</location></track></trackList></playlist>";
        assert_eq!(cat.import_playlist_text(m3u, "Vinyl"), 1);
        assert_eq!(cat.import_playlist_text(pls, "Synth"), 1);
        assert_eq!(cat.import_playlist_text(xspf, "Classical"), 1);
        cat.toggle_favorite("http://127.0.0.1:9991/vinyl.mp3");
        cat.save_to_library(&dir).unwrap();
        let reloaded = StationCatalog::load_from_library(&dir);
        let favs = reloaded.search(&StationFilter {
            favorites_only: true,
            ..StationFilter::default()
        });
        assert_eq!(favs.len(), 1);
        assert_eq!(favs[0].name, "Late Night Vinyl");

        // Online directory JSON discovery against local mock HTTP server
        let dir_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let dir_port = dir_listener.local_addr().unwrap().port();
        let dir_srv = thread::spawn(move || {
            let (mut s, _) = dir_listener.accept().unwrap();
            let mut req = [0u8; 512];
            let _ = s.read(&mut req);
            let body = r#"[{"stationuuid":"u1","name":"Berlin Techno","url_resolved":"http://127.0.0.1:1/t.mp3","tags":"techno,electronic","countrycode":"DE","codec":"MP3","bitrate":256},{"stationuuid":"u2","name":"Tokyo Jazz","url_resolved":"http://127.0.0.1:2/j.aac","tags":"jazz","countrycode":"JP","codec":"AAC","bitrate":192}]"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = s.write_all(resp.as_bytes());
        });
        let discovered = discover_stations_online(
            &format!("http://127.0.0.1:{dir_port}/stations"),
            &StationFilter {
                country: Some("JP".into()),
                min_bitrate_kbps: Some(128),
                ..StationFilter::default()
            },
            Duration::from_secs(5),
        )
        .expect("discover online stations");
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].name, "Tokyo Jazz");
        dir_srv.join().unwrap();

        // 2. Concurrent multi-station recording + live automatic Wishlist fulfillment
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let p1 = l1.local_addr().unwrap().port();
        let l2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let p2 = l2.local_addr().unwrap().port();
        let spawn_icy = |listener: TcpListener, name: &'static str, genre: &'static str, song: &'static str, fill: u8| {
            thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                let mut req = [0u8; 512];
                let _ = s.read(&mut req);
                let hdr = format!(
                    "ICY 200 OK\r\nicy-name: {name}\r\nicy-genre: {genre}\r\nicy-br: 128\r\nicy-metaint: 32\r\ncontent-type: audio/mpeg\r\n\r\n"
                );
                let _ = s.write_all(hdr.as_bytes());
                let _ = s.write_all(&vec![fill; 32]);
                let _ = s.write_all(&make_icy_meta_block(song));
                let _ = s.write_all(&vec![fill; 32]);
            })
        };
        let s1 = spawn_icy(l1, "Station Alpha", "Jazz", "Bill Evans - Waltz for Debby", 0x33);
        let s2 = spawn_icy(l2, "Station Beta", "Electronic", "Vangelis - Chariots", 0x44);

        let mut wl = RadioWishlist::default();
        let witem = wl.add("Bill Evans", "Waltz", "");
        wl.save_to_library(&dir).unwrap();
        let wl_arc = Arc::new(Mutex::new(wl));

        let session = MultiStationSession::start(
            vec![
                (format!("http://127.0.0.1:{p1}/s1"), RadioRecordConfig::new(dir.clone())),
                (format!("http://127.0.0.1:{p2}/s2"), RadioRecordConfig::new(dir.clone())),
            ],
            Some(wl_arc.clone()),
        );
        let results = session.join_all();
        assert_eq!(results.len(), 2);
        let r0 = results[0].as_ref().expect("station 1 ok");
        let r1 = results[1].as_ref().expect("station 2 ok");
        assert_eq!(r0.tracks.len(), 1);
        assert_eq!(r1.tracks.len(), 1);
        assert_eq!(r0.wishlist_matches.len(), 1);
        assert_eq!(r0.wishlist_matches[0].wishlist_id, witem.id);
        let saved_wl = RadioWishlist::load_from_library(&dir);
        assert!(saved_wl.items[0].fulfilled, "wishlist fulfillment must persist on disk");
        s1.join().unwrap();
        s2.join().unwrap();

        // 3. Scheduler recurrence & due execution
        let l3 = TcpListener::bind("127.0.0.1:0").unwrap();
        let p3 = l3.local_addr().unwrap().port();
        let s3 = spawn_icy(l3, "Morning Classical", "Classical", "Bach - Cello Suite", 0x55);
        let mut sched = RecordingSchedule::default();
        let now = 1_700_000_000u64;
        let e_once = sched.add("Morning Classical", &format!("http://127.0.0.1:{p3}/c"), now - 10, 5, ScheduleRecurrence::Daily, true);
        let _e_future = sched.add("Later Show", "http://127.0.0.1:1/later", now + 3600, 30, ScheduleRecurrence::Once, true);
        assert_eq!(sched.due_schedules(now).len(), 1);
        let ran = sched.run_due_schedules(now, &dir, Arc::new(AtomicBool::new(false)));
        assert_eq!(ran.len(), 1);
        assert!(ran[0].1.is_ok());
        let updated = sched.entries.iter().find(|e| e.id == e_once.id).unwrap();
        assert!(updated.enabled && updated.next_run_epoch_secs > now, "daily schedule must advance next_run");
        s3.join().unwrap();

        // 4. PodcastSubscriptionStore persistence
        let mut subs = PodcastSubscriptionStore::default();
        subs.subscribe("http://127.0.0.1:1/feed.xml", Some("Tech Cast"), Some(3));
        subs.save_to_library(&dir).unwrap();
        let subs_reloaded = PodcastSubscriptionStore::load_from_library(&dir);
        assert_eq!(subs_reloaded.subscriptions.len(), 1);
        assert_eq!(subs_reloaded.subscriptions[0].title, "Tech Cast");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn radio_worker_pool_caps_standard_concurrency_and_lifts_cap_in_yolo() {
        use crate::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};
        let prev = memory_budget::shared_config();

        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Auto,
            reserve: None,
        });
        let std_limit = radio_worker_limit(12);
        assert!(
            (2..=4).contains(&std_limit),
            "Standard mode must bound radio/podcast worker fan-out to 2..=4, got {std_limit}"
        );

        let peak = Arc::new(AtomicUsize::new(0));
        let active = Arc::new(AtomicUsize::new(0));
        let p = peak.clone();
        let a = active.clone();
        let outputs = run_bounded_parallel((0..12usize).collect(), move |idx| {
            let cur = a.fetch_add(1, Ordering::SeqCst) + 1;
            p.fetch_max(cur, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(8));
            a.fetch_sub(1, Ordering::SeqCst);
            idx * 10
        });
        assert_eq!(outputs, (0..12usize).map(|i| i * 10).collect::<Vec<_>>());
        assert!(
            peak.load(Ordering::SeqCst) <= std_limit,
            "Standard mode peak concurrent workers ({}) exceeded limit ({std_limit})",
            peak.load(Ordering::SeqCst)
        );

        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Auto,
            reserve: None,
        });
        assert_eq!(
            radio_worker_limit(12),
            12,
            "YOLO mode must lift software radio worker cap"
        );

        memory_budget::apply_shared_config(prev);
    }

    #[test]
    fn radio_worker_pool_performance_mode_scales_past_16_cores() {
        use crate::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};

        // Performance mode must scale to all usable CPU cores with no fixed 16-worker cap.
        assert_eq!(radio_worker_limit_for(0, ResourceMode::Performance, 2, 64), 0);
        assert_eq!(radio_worker_limit_for(12, ResourceMode::Performance, 2, 1), 1);
        assert_eq!(radio_worker_limit_for(12, ResourceMode::Performance, 2, 32), 12);
        assert_eq!(radio_worker_limit_for(24, ResourceMode::Performance, 2, 24), 24);
        assert_eq!(radio_worker_limit_for(64, ResourceMode::Performance, 2, 32), 32);
        assert_eq!(radio_worker_limit_for(128, ResourceMode::Performance, 2, 64), 64);

        // Standard mode remains bounded to 2..=4 and YOLO remains uncapped.
        assert_eq!(radio_worker_limit_for(64, ResourceMode::Standard, 2, 64), 2);
        assert_eq!(radio_worker_limit_for(64, ResourceMode::Standard, 8, 64), 4);
        assert_eq!(radio_worker_limit_for(128, ResourceMode::Yolo, 2, 16), 128);

        // Verify live shared-policy Performance resolution matches host CPU cores.
        let prev = memory_budget::shared_config();
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Performance,
            ceiling: Ceiling::Auto,
            reserve: None,
        });
        let limits = memory_budget::shared_system_policy().runtime_limits();
        let requested = limits.cpu_cores.saturating_add(32);
        assert_eq!(
            radio_worker_limit(requested),
            limits.cpu_cores.max(1),
            "Performance mode must scale to all host CPU cores without an artificial cap"
        );
        memory_budget::apply_shared_config(prev);
    }
}

pub mod operation_engine {
// Streaming Internet Radio (Icecast/Shoutcast ICY), Podcast (RSS/Atom),
// Requested-Track Wishlist, and Unattended Station Recording Scheduler in pure Rust.
//
// Zero external binaries, zero `unsafe` blocks, zero outside runtime engines:
// - **Icecast / Shoutcast ICY capture (HTTP + native TLS HTTPS)**: connects
//   over plain TCP or OS-native verified TLS 1.2/1.3 (`disc_os_ffi::tls_http::TlsStream`)
//   with `Icy-MetaData: 1`, parses `icy-name`, `icy-genre`, `icy-br`,
//   `icy-metaint`, and `Content-Type`, de-interleaves metadata blocks cleanly
//   from the audio payload, splits tracks automatically on `StreamTitle`
//   transitions, writes real ID3v2.3 tags on MP3 streams, and records multiple
//   stations concurrently across bounded threads.
// - **Requested-track wishlist**: persists artist/title/station match rules and
//   automatically captures matching tracks during live station recording while
//   tracking fulfilled requests without overwriting existing files.
// - **Podcast RSS 2.0 / Atom capture (HTTP + HTTPS)**: parses podcast feeds
//   and episode enclosures (`title`, `url`, `type`, `length`, `pubDate`,
//   `itunes:duration`), downloads episodes over HTTP or HTTPS (including
//   chunked encoding and cross-scheme redirects), verifies integrity, and
//   organizes episodes into `<output_dir>/Podcasts/<Show>/`.
// - **Unattended recording scheduler**: persists one-shot and recurring
//   station/podcast jobs with expiring ownership leases, automatically starts
//   with the desktop UI and headless `--serve` daemon to execute due jobs
//   unattended at their scheduled time, and reports live scheduler cadence
//   and execution history truthfully.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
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
/// Estimated resident working set per active radio/podcast worker (TLS buffers,
/// socket framing, ID3/ICY track buffer, and thread stack).
pub const RADIO_WORKER_ESTIMATED_BYTES: u64 = 4 * 1024 * 1024;
/// Admission cap for persisted schedules in Standard resource mode.
pub const STANDARD_MAX_SCHEDULES: usize = 64;
/// Admission cap for persisted schedules in Performance resource mode.
pub const PERFORMANCE_MAX_SCHEDULES: usize = 256;
/// Admission cap for parallel station capture batch size in Standard mode.
pub const STANDARD_MAX_PARALLEL_STATIONS: usize = 32;
/// Admission cap for parallel station capture batch size in Performance mode.
pub const PERFORMANCE_MAX_PARALLEL_STATIONS: usize = 128;

static RADIO_ACTIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);
static RADIO_PEAK_WORKERS: AtomicUsize = AtomicUsize::new(0);

/// Bounded concurrency and admission limits derived from CPU topology (R4)
/// and the active R16 resource mode (`Standard`, `Performance`, or `YOLO`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RadioConcurrencyBudget {
    pub resource_mode: &'static str,
    pub cpu_cores: usize,
    pub max_workers: usize,
    pub schedule_cap: Option<usize>,
    pub parallel_station_cap: Option<usize>,
    pub memory_ceiling_bytes: Option<u64>,
}

/// Compute bounded worker count and admission caps from active R4/R16 policy.
pub fn radio_concurrency_budget() -> RadioConcurrencyBudget {
    let policy = crate::memory_budget::shared_system_policy();
    let cpu_cores = crate::memory_budget::host_cpu_cores().max(1);
    let ceiling = if policy.bounded() {
        let limit = policy.system_ceiling();
        if limit > 0 && limit != crate::memory_budget::UNBOUNDED_CEILING {
            Some(limit)
        } else {
            None
        }
    } else {
        None
    };

    let (cpu_cap, schedule_cap, parallel_station_cap) = match policy.mode {
        crate::memory_budget::ResourceMode::Standard => (
            cpu_cores.clamp(1, 16),
            Some(STANDARD_MAX_SCHEDULES),
            Some(STANDARD_MAX_PARALLEL_STATIONS),
        ),
        crate::memory_budget::ResourceMode::Performance => (
            cpu_cores.saturating_mul(2).clamp(1, 32),
            Some(PERFORMANCE_MAX_SCHEDULES),
            Some(PERFORMANCE_MAX_PARALLEL_STATIONS),
        ),
        crate::memory_budget::ResourceMode::Yolo => {
            // YOLO lifts software schedule/station admission caps while keeping
            // a pooled worker ceiling scaled to host cores so massive lists never
            // exhaust OS thread stacks.
            (cpu_cores.saturating_mul(4).clamp(1, 64), None, None)
        }
    };

    let mem_cap = match ceiling {
        Some(limit) => (limit / RADIO_WORKER_ESTIMATED_BYTES)
            .min(usize::MAX as u64) as usize,
        None => cpu_cap,
    };
    let max_workers = if ceiling.is_some() && mem_cap == 0 {
        0
    } else {
        cpu_cap.min(mem_cap.max(1)).max(1)
    };

    RadioConcurrencyBudget {
        resource_mode: policy.mode.label(),
        cpu_cores,
        max_workers,
        schedule_cap,
        parallel_station_cap,
        memory_ceiling_bytes: ceiling,
    }
}

struct ActiveWorkerGuard;

impl ActiveWorkerGuard {
    fn enter() -> Self {
        let now = RADIO_ACTIVE_WORKERS.fetch_add(1, Ordering::SeqCst) + 1;
        let mut prev = RADIO_PEAK_WORKERS.load(Ordering::Relaxed);
        while now > prev {
            match RADIO_PEAK_WORKERS.compare_exchange_weak(
                prev,
                now,
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(cur) => prev = cur,
            }
        }
        Self
    }
}

impl Drop for ActiveWorkerGuard {
    fn drop(&mut self) {
        RADIO_ACTIVE_WORKERS.fetch_sub(1, Ordering::SeqCst);
    }
}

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
    status: u16,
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
        return Ok(HttpResponse { status, headers, reader });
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

/// Execute currently due schedules in `data_dir` using atomic expiring
/// ownership leases and a bounded multicore worker pool sized by R4/R16 policy.
pub fn execute_due_schedules(
    data_dir: &Path,
    now: u64,
    timeout_ms: u64,
    trigger: &str,
) -> R<Vec<Value>> {
    let budget = radio_concurrency_budget();
    if budget.max_workers == 0 {
        return Err(format!(
            "Scheduled capture worker requires {RADIO_WORKER_ESTIMATED_BYTES} bytes, exceeding the {} resource mode ceiling of {} bytes",
            budget.resource_mode,
            budget.memory_ceiling_bytes.unwrap_or(0)
        ));
    }
    execute_due_schedules_bounded(data_dir, now, timeout_ms, trigger, budget.max_workers)
}

fn execute_due_schedules_bounded(
    data_dir: &Path,
    now: u64,
    timeout_ms: u64,
    trigger: &str,
    max_workers: usize,
) -> R<Vec<Value>> {
    let worker_limit = max_workers.max(1);
    let lease_secs = (timeout_ms / 1000).max(5).saturating_add(60);
    let (claimed, wishlist_snapshot) = {
        let _guard = store_lock().lock().unwrap_or_else(|p| p.into_inner());
        let mut schedules = load_schedules(data_dir)?;
        let wishlist = load_wishlist(data_dir)?;
        let mut claimed = Vec::new();
        for sched in schedules.iter_mut() {
            if claimed.len() >= worker_limit {
                break;
            }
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

    // Execute claimed due jobs across a fixed bounded worker pool (never spawning
    // more threads than `worker_limit`) with deterministic result assembly.
    let job_count = claimed.len();
    let pool_size = job_count.min(worker_limit).max(1);
    let next_idx = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<(ScheduleEntry, u64, u64, R<Value>, Vec<WishlistEntry>)>>> =
        (0..job_count).map(|_| Mutex::new(None)).collect();

    std::thread::scope(|scope| {
        for _ in 0..pool_size {
            let claimed_ref = &claimed;
            let wishlist_ref = &wishlist_snapshot;
            let next_ref = &next_idx;
            let slots_ref = &slots;
            scope.spawn(move || {
                let _worker_guard = ActiveWorkerGuard::enter();
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= claimed_ref.len() {
                        break;
                    }
                    let sched = claimed_ref[idx].clone();
                    let mut local_wl = wishlist_ref.clone();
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
                    *slots_ref[idx].lock().unwrap_or_else(|p| p.into_inner()) =
                        Some((sched, started, finished, outcome, local_wl));
                }
            });
        }
    });

    let outcomes: Vec<(ScheduleEntry, u64, u64, R<Value>, Vec<WishlistEntry>)> = slots
        .into_iter()
        .zip(claimed.into_iter())
        .map(|(slot, sched)| {
            slot.into_inner()
                .ok()
                .flatten()
                .unwrap_or_else(|| {
                    (
                        sched,
                        now,
                        now,
                        Err("Scheduled capture worker did not complete".into()),
                        Vec::new(),
                    )
                })
        })
        .collect();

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

    let budget = radio_concurrency_budget();
    let active_workers = RADIO_ACTIVE_WORKERS.load(Ordering::Relaxed);
    let peak_workers = RADIO_PEAK_WORKERS.load(Ordering::Relaxed);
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
            "resource_mode": budget.resource_mode,
            "max_workers": budget.max_workers,
            "active_workers": active_workers,
            "peak_workers": peak_workers,
            "schedule_limit": budget.schedule_cap,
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
            "resource_mode": budget.resource_mode,
            "max_workers": budget.max_workers,
            "active_workers": active_workers,
            "peak_workers": peak_workers,
            "schedule_limit": budget.schedule_cap,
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

/// Capture multiple radio stations in parallel across a fixed bounded worker
/// pool governed by CPU topology (R4) and the active R16 memory policy.
pub fn capture_radio_parallel(
    configs: &[RadioCaptureConfig],
    wishlist: &mut [WishlistEntry],
) -> R<Vec<RadioCaptureReport>> {
    let budget = radio_concurrency_budget();
    if budget.max_workers == 0 {
        return Err(format!(
            "Parallel radio capture requires {RADIO_WORKER_ESTIMATED_BYTES} bytes per worker, exceeding the {} resource mode ceiling of {} bytes",
            budget.resource_mode,
            budget.memory_ceiling_bytes.unwrap_or(0)
        ));
    }
    if let Some(cap) = budget.parallel_station_cap {
        if configs.len() > cap {
            return Err(format!(
                "capture_parallel received {} stations, exceeding the {} resource mode admission cap of {cap} stations (reduce batch size or switch to Performance/YOLO mode)",
                configs.len(),
                budget.resource_mode
            ));
        }
    }
    capture_radio_parallel_bounded(configs, wishlist, budget.max_workers)
}

fn capture_radio_parallel_bounded(
    configs: &[RadioCaptureConfig],
    wishlist: &mut [WishlistEntry],
    max_workers: usize,
) -> R<Vec<RadioCaptureReport>> {
    if configs.is_empty() {
        return Err("Provide at least one station to capture in parallel".into());
    }
    let snapshot: Vec<WishlistEntry> = wishlist.to_vec();
    let pool_size = configs.len().min(max_workers.max(1)).max(1);
    let next_idx = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<R<(RadioCaptureReport, Vec<WishlistEntry>)>>>> =
        (0..configs.len()).map(|_| Mutex::new(None)).collect();

    std::thread::scope(|scope| {
        for _ in 0..pool_size {
            let next_ref = &next_idx;
            let slots_ref = &slots;
            let snap_ref = &snapshot;
            scope.spawn(move || {
                let _worker_guard = ActiveWorkerGuard::enter();
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= configs.len() {
                        break;
                    }
                    let mut local_wishlist = snap_ref.clone();
                    let res = capture_radio_station(&configs[idx], &mut local_wishlist)
                        .map(|report| (report, local_wishlist));
                    *slots_ref[idx].lock().unwrap_or_else(|p| p.into_inner()) = Some(res);
                }
            });
        }
    });

    let mut reports = Vec::with_capacity(configs.len());
    for slot in slots {
        let res = slot
            .into_inner()
            .ok()
            .flatten()
            .unwrap_or_else(|| Err("Station capture worker did not complete".to_owned()));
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
// Audials-Parity Station Directory, Search, Import & Live ICY Probe
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CatalogStation {
    pub id: String,
    pub name: String,
    pub url: String,
    pub genre: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub country: String,
    #[serde(default)]
    pub language: String,
    #[serde(default)]
    pub codec: String,
    #[serde(default)]
    pub bitrate_kbps: u32,
    #[serde(default)]
    pub homepage: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub favorite: bool,
}

#[derive(Clone, Debug, Default)]
pub struct CatalogQuery {
    pub query: Option<String>,
    pub genre: Option<String>,
    pub country: Option<String>,
    pub language: Option<String>,
    pub codec: Option<String>,
    pub min_bitrate_kbps: Option<u32>,
    pub favorites_only: bool,
    pub limit: usize,
    pub offset: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct StationProbeReport {
    pub url: String,
    pub station_id: Option<String>,
    pub reachable: bool,
    pub status_code: u16,
    pub station: String,
    pub genre: String,
    pub bitrate_kbps: Option<u32>,
    pub content_type: String,
    pub format: String,
    pub icy_metaint: Option<usize>,
    pub current_title: Option<String>,
    pub current_artist: Option<String>,
    pub current_track: Option<String>,
}

fn catalog_file(data_dir: &Path) -> PathBuf {
    data_dir.join("radio_catalog.json")
}

/// Curated self-contained station directory covering major genres, countries,
/// languages, and codecs (works 100% offline with zero external API required).
pub fn builtin_station_catalog() -> Vec<CatalogStation> {
    let entries: &[(&str, &str, &str, &str, &[&str], &str, &str, &str, u32)] = &[
        ("somafm-groovesalad", "SomaFM Groove Salad", "https://ice2.somafm.com/groovesalad-256-mp3", "Ambient", &["ambient", "downtempo", "chill", "electronic"], "US", "English", "mp3", 256),
        ("somafm-dronezone", "SomaFM Drone Zone", "https://ice2.somafm.com/dronezone-256-mp3", "Ambient", &["ambient", "space", "drone", "atmospheric"], "US", "English", "mp3", 256),
        ("somafm-defcon", "SomaFM DEF CON Radio", "https://ice2.somafm.com/defcon-256-mp3", "Electronic", &["electronic", "techno", "industrial", "cyber"], "US", "English", "mp3", 256),
        ("somafm-vaporwaves", "SomaFM Vaporwaves", "https://ice2.somafm.com/vaporwaves-128-mp3", "Synthwave", &["synthwave", "vaporwave", "retro", "electronic"], "US", "English", "mp3", 128),
        ("somafm-lush", "SomaFM Lush", "https://ice2.somafm.com/lush-128-mp3", "Chillout", &["chillout", "vocals", "electronica", "mellow"], "US", "English", "mp3", 128),
        ("somafm-spacestation", "SomaFM Space Station", "https://ice2.somafm.com/spacestation-128-mp3", "Electronic", &["space", "ambient", "electronica", "midtempo"], "US", "English", "mp3", 128),
        ("somafm-secretagent", "SomaFM Secret Agent", "https://ice2.somafm.com/secretagent-128-mp3", "Lounge", &["lounge", "downtempo", "soundtrack", "jazz"], "US", "English", "mp3", 128),
        ("somafm-indiepop", "SomaFM Indie Pop Rocks", "https://ice2.somafm.com/indiepop-128-mp3", "Indie", &["indie", "alternative", "rock", "pop"], "US", "English", "mp3", 128),
        ("somafm-folkfwd", "SomaFM Folk Forward", "https://ice2.somafm.com/folkfwd-128-mp3", "Folk", &["folk", "indie-folk", "acoustic", "americana"], "US", "English", "mp3", 128),
        ("somafm-bootliquor", "SomaFM Boot Liquor", "https://ice2.somafm.com/bootliquor-320-mp3", "Country", &["americana", "roots", "country", "alt-country"], "US", "English", "mp3", 320),
        ("somafm-heavy", "SomaFM Heavy Detector", "https://ice2.somafm.com/metal-128-mp3", "Heavy Rock", &["heavy", "rock", "hard-rock", "guitar"], "US", "English", "mp3", 128),
        ("somafm-7soul", "SomaFM Seven Inch Soul", "https://ice2.somafm.com/7soul-128-mp3", "Soul & Funk", &["soul", "funk", "vintage", "rnb"], "US", "English", "mp3", 128),
        ("somafm-sonicuniverse", "SomaFM Sonic Universe", "https://ice2.somafm.com/sonicuniverse-256-mp3", "Jazz", &["jazz", "nu-jazz", "avant-garde", "fusion"], "US", "English", "mp3", 256),
        ("radioparadise-main-flac", "Radio Paradise Main Mix (FLAC)", "https://stream.radioparadise.com/flac", "Eclectic Rock", &["eclectic", "rock", "indie", "lossless", "flac"], "US", "English", "flac", 960),
        ("radioparadise-mellow", "Radio Paradise Mellow Mix", "https://stream.radioparadise.com/mellow-320", "Chillout", &["mellow", "acoustic", "soft-rock", "chill"], "US", "English", "aac", 320),
        ("radioparadise-rock", "Radio Paradise Rock Mix", "https://stream.radioparadise.com/rock-320", "Rock", &["classic-rock", "modern-rock", "alternative"], "US", "English", "aac", 320),
        ("radioparadise-world", "Radio Paradise Global Mix", "https://stream.radioparadise.com/world-etc-320", "World", &["world", "global", "eclectic", "roots"], "US", "English", "aac", 320),
        ("fip-main", "FIP Radio France", "https://icecast.radiofrance.fr/fip-hifi.aac", "Eclectic", &["eclectic", "jazz", "world", "groove", "chanson"], "FR", "French", "aac", 192),
        ("fip-jazz", "FIP Jazz", "https://icecast.radiofrance.fr/fipjazz-hifi.aac", "Jazz", &["jazz", "bebop", "swing", "modern-jazz"], "FR", "French", "aac", 192),
        ("fip-electro", "FIP Electro", "https://icecast.radiofrance.fr/fipelectro-hifi.aac", "Electronic", &["electro", "house", "techno", "synth"], "FR", "French", "aac", 192),
        ("fip-rock", "FIP Rock", "https://icecast.radiofrance.fr/fiprock-hifi.aac", "Rock", &["rock", "indie", "punk", "garage"], "FR", "French", "aac", 192),
        ("fip-groove", "FIP Groove", "https://icecast.radiofrance.fr/fipgroove-hifi.aac", "Soul & Funk", &["groove", "funk", "soul", "disco"], "FR", "French", "aac", 192),
        ("fip-world", "FIP Monde", "https://icecast.radiofrance.fr/fipworld-hifi.aac", "World", &["world", "afrobeat", "latin", "reggae"], "FR", "French", "aac", 192),
        ("france-musique", "France Musique Classique", "https://icecast.radiofrance.fr/francemusique-hifi.aac", "Classical", &["classical", "orchestral", "symphony", "chamber"], "FR", "French", "aac", 192),
        ("swiss-jazz", "Radio Swiss Jazz", "https://stream.srg-ssr.ch/m/rsj/mp3_128", "Jazz", &["jazz", "soul", "blues", "smooth-jazz"], "CH", "English", "mp3", 128),
        ("swiss-classic", "Radio Swiss Classic", "https://stream.srg-ssr.ch/m/rsc_de/mp3_128", "Classical", &["classical", "baroque", "piano", "symphony"], "CH", "German", "mp3", 128),
        ("swiss-pop", "Radio Swiss Pop", "https://stream.srg-ssr.ch/m/rsp/mp3_128", "Pop", &["pop", "adult-contemporary", "hits"], "CH", "English", "mp3", 128),
        ("kexp-seattle", "KEXP 90.3 FM Seattle", "https://kexp-mp3-128.streamguys1.com/kexp128.mp3", "Indie", &["indie", "alternative", "live", "public-radio"], "US", "English", "mp3", 128),
        ("wbgo-jazz", "WBGO 88.3 FM Jazz", "https://wbgo.streamguys1.com/wbgo128", "Jazz", &["jazz", "newark", "public-radio", "swing"], "US", "English", "mp3", 128),
        ("wqxr-classical", "WQXR 105.9 FM Classical", "https://stream.wqxr.org/wqxr", "Classical", &["classical", "opera", "orchestra", "public-radio"], "US", "English", "mp3", 128),
        ("npr-program", "NPR 24 Hour Program Stream", "https://npr-ice.streamguys1.com/live.mp3", "News & Talk", &["news", "talk", "journalism", "public-radio"], "US", "English", "mp3", 128),
        ("bbc-world-service", "BBC World Service", "https://stream.live.vc.bbcmedia.co.uk/bbc_world_service", "News & Talk", &["news", "international", "talk", "current-affairs"], "GB", "English", "mp3", 128),
        ("nightride-synthwave", "Nightride FM Synthwave", "https://stream.nightride.fm/nightride.m4a", "Synthwave", &["synthwave", "retrowave", "outrun", "80s"], "US", "English", "aac", 192),
        ("nightride-chillsynth", "Nightride FM Chillsynth", "https://stream.nightride.fm/chillsynth.m4a", "Lo-Fi", &["chillsynth", "lofi", "ambient", "study"], "US", "English", "aac", 192),
        ("fluxfm-berlin", "FluxFM Berlin", "https://streams.fluxfm.de/live/mp3-320/audio/", "Alternative", &["alternative", "indie", "electro", "berlin"], "DE", "German", "mp3", 320),
        ("dlf-kultur", "Deutschlandfunk Kultur", "https://st02.sslstream.dlf.de/dlf/02/128/mp3/stream.mp3", "News & Talk", &["culture", "news", "talk", "arts"], "DE", "German", "mp3", 128),
        ("klassik-radio", "Klassik Radio", "https://stream.klassikradio.de/live/mp3-192/", "Classical", &["classical", "film-score", "soundtrack", "piano"], "DE", "German", "mp3", 192),
        ("jpop-sakura", "Asia Dream Radio J-Pop Sakura", "https://cast1.torontocast.com:2170/stream", "Pop", &["jpop", "japanese", "pop", "hits"], "JP", "Japanese", "mp3", 128),
        ("blues-radio-uk", "Blues Radio UK", "https://streaming.radio.co/s937ac5492/listen", "Blues", &["blues", "electric-blues", "delta-blues", "guitar"], "GB", "English", "mp3", 128),
        ("reggae-141", "Reggae 141 Classic Roots", "https://hestia2.cdnstream.com/1301_128", "Reggae", &["reggae", "roots", "dub", "ska"], "US", "English", "mp3", 128),
        ("deep-house-lounge", "Deep House Lounge", "https://198.15.94.34:8006/stream", "Dance & House", &["deep-house", "house", "dance", "club"], "US", "English", "mp3", 128),
        ("cinemix-soundtrack", "Cinemix Film Scores", "https://kathy.torontocast.com:1825/stream", "Soundtrack", &["soundtrack", "film-scores", "orchestral", "cinema"], "CA", "English", "mp3", 128),
    ];
    entries
        .iter()
        .map(
            |(id, name, url, genre, tags, country, language, codec, bitrate)| CatalogStation {
                id: (*id).to_owned(),
                name: (*name).to_owned(),
                url: (*url).to_owned(),
                genre: (*genre).to_owned(),
                tags: tags.iter().map(|t| (*t).to_owned()).collect(),
                country: (*country).to_owned(),
                language: (*language).to_owned(),
                codec: (*codec).to_owned(),
                bitrate_kbps: *bitrate,
                homepage: String::new(),
                source: "builtin".to_owned(),
                favorite: false,
            },
        )
        .collect()
}

fn load_user_catalog(data_dir: &Path) -> R<Vec<CatalogStation>> {
    let path = catalog_file(data_dir);
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let text = fs::read_to_string(&path)
        .map_err(|e| format!("Cannot read station catalog {}: {e}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|e| format!("Invalid station catalog JSON {}: {e}", path.display()))
}

fn save_user_catalog(data_dir: &Path, items: &[CatalogStation]) -> R<()> {
    let text = serde_json::to_string_pretty(items)
        .map_err(|e| format!("Serialize station catalog: {e}"))?;
    atomic_write_json(&catalog_file(data_dir), &text)
}

/// Return the merged built-in + persisted user/imported radio station directory.
pub fn load_station_catalog(data_dir: &Path) -> R<Vec<CatalogStation>> {
    let mut by_id: BTreeMap<String, CatalogStation> = BTreeMap::new();
    for st in builtin_station_catalog() {
        by_id.insert(st.id.clone(), st);
    }
    for user_st in load_user_catalog(data_dir)? {
        by_id.insert(user_st.id.clone(), user_st);
    }
    Ok(by_id.into_values().collect())
}

/// Search and rank stations from the directory by text query, genre, country,
/// language, codec, minimum bitrate, and favorite flag.
pub fn search_station_catalog(
    stations: &[CatalogStation],
    q: &CatalogQuery,
) -> (usize, Vec<CatalogStation>) {
    let query_tokens: Vec<String> = q
        .query
        .as_deref()
        .unwrap_or("")
        .split_whitespace()
        .map(|t| t.to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    let genre_f = q
        .genre
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let country_f = q
        .country
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let lang_f = q
        .language
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let codec_f = q
        .codec
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    let mut scored: Vec<(u32, &CatalogStation)> = Vec::new();
    for st in stations {
        if q.favorites_only && !st.favorite {
            continue;
        }
        if let Some(min_br) = q.min_bitrate_kbps {
            if st.bitrate_kbps < min_br {
                continue;
            }
        }
        if let Some(ref g) = genre_f {
            let g_match = st.genre.to_ascii_lowercase().contains(g)
                || st.tags.iter().any(|t| t.to_ascii_lowercase().contains(g));
            if !g_match {
                continue;
            }
        }
        if let Some(ref c) = country_f {
            if !st.country.to_ascii_lowercase().contains(c) {
                continue;
            }
        }
        if let Some(ref l) = lang_f {
            if !st.language.to_ascii_lowercase().contains(l) {
                continue;
            }
        }
        if let Some(ref cd) = codec_f {
            if !st.codec.to_ascii_lowercase().contains(cd) {
                continue;
            }
        }

        let mut score = if st.favorite { 20u32 } else { 0u32 };
        if !query_tokens.is_empty() {
            let name_l = st.name.to_ascii_lowercase();
            let id_l = st.id.to_ascii_lowercase();
            let genre_l = st.genre.to_ascii_lowercase();
            let country_l = st.country.to_ascii_lowercase();
            let lang_l = st.language.to_ascii_lowercase();
            let tags_l: Vec<String> = st.tags.iter().map(|t| t.to_ascii_lowercase()).collect();
            let mut matched_all = true;
            for tok in &query_tokens {
                if name_l == *tok || id_l == *tok {
                    score += 100;
                } else if name_l.starts_with(tok) {
                    score += 60;
                } else if name_l.contains(tok) {
                    score += 40;
                } else if genre_l.contains(tok) {
                    score += 30;
                } else if tags_l.iter().any(|t| t.contains(tok)) {
                    score += 25;
                } else if country_l.contains(tok) || lang_l.contains(tok) {
                    score += 15;
                } else {
                    matched_all = false;
                    break;
                }
            }
            if !matched_all {
                continue;
            }
        }
        score += (st.bitrate_kbps / 64).min(15);
        scored.push((score, st));
    }

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
    let total = scored.len();
    let limit = if q.limit == 0 { 50 } else { q.limit.min(500) };
    let page = scored
        .into_iter()
        .skip(q.offset)
        .take(limit)
        .map(|(_, st)| st.clone())
        .collect();
    (total, page)
}

pub fn catalog_taxonomy(stations: &[CatalogStation]) -> Value {
    let mut genres: BTreeMap<String, usize> = BTreeMap::new();
    let mut countries: BTreeMap<String, usize> = BTreeMap::new();
    let mut languages: BTreeMap<String, usize> = BTreeMap::new();
    let mut codecs: BTreeMap<String, usize> = BTreeMap::new();
    for st in stations {
        if !st.genre.trim().is_empty() {
            *genres.entry(st.genre.clone()).or_insert(0) += 1;
        }
        if !st.country.trim().is_empty() {
            *countries.entry(st.country.clone()).or_insert(0) += 1;
        }
        if !st.language.trim().is_empty() {
            *languages.entry(st.language.clone()).or_insert(0) += 1;
        }
        if !st.codec.trim().is_empty() {
            *codecs.entry(st.codec.to_ascii_lowercase()).or_insert(0) += 1;
        }
    }
    json!({
        "total_stations": stations.len(),
        "genres": genres,
        "countries": countries,
        "languages": languages,
        "codecs": codecs,
    })
}

fn make_station_id(name: &str, url: &str, idx: usize) -> String {
    let base: String = name
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let slug = base.trim_matches('-').to_owned();
    if slug.is_empty() {
        format!("station-{}-{}", idx + 1, url.len())
    } else {
        format!("custom-{slug}")
    }
}

/// Parse stations from M3U/M3U8, PLS, XSPF, Icecast YP XML, or JSON directory payloads.
pub fn parse_station_directory_payload(raw: &str, default_genre: &str) -> R<Vec<CatalogStation>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Empty station directory payload".into());
    }
    let mut out = Vec::new();

    if trimmed.starts_with('[') || trimmed.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            let arr = val
                .as_array()
                .or_else(|| val.get("stations").and_then(Value::as_array));
            if let Some(items) = arr {
                for (i, item) in items.iter().enumerate() {
                    let Some(obj) = item.as_object() else { continue };
                    let url = obj
                        .get("url_resolved")
                        .or_else(|| obj.get("url"))
                        .or_else(|| obj.get("listen_url"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    if HttpUrl::parse(url).is_err() {
                        continue;
                    }
                    let name = obj
                        .get("name")
                        .or_else(|| obj.get("server_name"))
                        .and_then(Value::as_str)
                        .unwrap_or("Imported Station")
                        .trim()
                        .to_owned();
                    let genre = obj
                        .get("genre")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or(default_genre)
                        .trim()
                        .to_owned();
                    let tags: Vec<String> = match obj.get("tags") {
                        Some(Value::Array(a)) => a
                            .iter()
                            .filter_map(Value::as_str)
                            .map(|s| s.trim().to_owned())
                            .filter(|s| !s.is_empty())
                            .collect(),
                        Some(Value::String(s)) => s
                            .split(',')
                            .map(|t| t.trim().to_owned())
                            .filter(|t| !t.is_empty())
                            .collect(),
                        _ => Vec::new(),
                    };
                    let id = obj
                        .get("id")
                        .or_else(|| obj.get("stationuuid"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .map(str::to_owned)
                        .unwrap_or_else(|| make_station_id(&name, url, i));
                    out.push(CatalogStation {
                        id,
                        name,
                        url: url.to_owned(),
                        genre,
                        tags,
                        country: obj
                            .get("countrycode")
                            .or_else(|| obj.get("country"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_owned(),
                        language: obj
                            .get("language")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_owned(),
                        codec: obj
                            .get("codec")
                            .and_then(Value::as_str)
                            .unwrap_or("mp3")
                            .trim()
                            .to_ascii_lowercase(),
                        bitrate_kbps: obj
                            .get("bitrate_kbps")
                            .or_else(|| obj.get("bitrate"))
                            .and_then(Value::as_u64)
                            .unwrap_or(128) as u32,
                        homepage: obj
                            .get("homepage")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_owned(),
                        source: "imported".to_owned(),
                        favorite: false,
                    });
                }
                if !out.is_empty() {
                    return Ok(out);
                }
            }
        }
    }

    if trimmed.contains("<entry") && trimmed.contains("<listen_url") {
        let mut cursor = trimmed;
        let mut idx = 0usize;
        while let Some(pos) = cursor.find("<entry") {
            let after = &cursor[pos + 6..];
            let Some(gt) = after.find('>') else { break };
            let body = &after[gt + 1..];
            let Some(end) = body.find("</entry>") else { break };
            let chunk = &body[..end];
            cursor = &body[end + 8..];
            let url = extract_tag_text(chunk, "listen_url").unwrap_or_default();
            if HttpUrl::parse(&url).is_err() {
                continue;
            }
            let name = extract_tag_text(chunk, "server_name")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Station {}", idx + 1));
            let genre = extract_tag_text(chunk, "genre")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| default_genre.to_owned());
            let bitrate = extract_tag_text(chunk, "bitrate")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(128);
            let stype = extract_tag_text(chunk, "server_type").unwrap_or_default();
            let codec = audio_extension_from_content_type(&stype)
                .unwrap_or("mp3")
                .to_owned();
            out.push(CatalogStation {
                id: make_station_id(&name, &url, idx),
                name,
                url,
                genre,
                tags: Vec::new(),
                country: String::new(),
                language: String::new(),
                codec,
                bitrate_kbps: bitrate,
                homepage: String::new(),
                source: "imported".to_owned(),
                favorite: false,
            });
            idx += 1;
        }
        if !out.is_empty() {
            return Ok(out);
        }
    }

    if trimmed.contains("<track") && trimmed.contains("<location") {
        let mut cursor = trimmed;
        let mut idx = 0usize;
        while let Some(pos) = cursor.find("<track") {
            let after = &cursor[pos + 6..];
            let Some(gt) = after.find('>') else { break };
            let body = &after[gt + 1..];
            let Some(end) = body.find("</track>") else { break };
            let chunk = &body[..end];
            cursor = &body[end + 8..];
            let url = extract_tag_text(chunk, "location").unwrap_or_default();
            if HttpUrl::parse(&url).is_err() {
                continue;
            }
            let name = extract_tag_text(chunk, "title")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Station {}", idx + 1));
            out.push(CatalogStation {
                id: make_station_id(&name, &url, idx),
                name,
                url,
                genre: default_genre.to_owned(),
                tags: Vec::new(),
                country: String::new(),
                language: String::new(),
                codec: "mp3".to_owned(),
                bitrate_kbps: 128,
                homepage: String::new(),
                source: "imported".to_owned(),
                favorite: false,
            });
            idx += 1;
        }
        if !out.is_empty() {
            return Ok(out);
        }
    }

    if trimmed.to_ascii_lowercase().contains("[playlist]") {
        let mut files: BTreeMap<usize, String> = BTreeMap::new();
        let mut titles: BTreeMap<usize, String> = BTreeMap::new();
        for line in trimmed.lines() {
            let l = line.trim();
            if let Some((k, v)) = l.split_once('=') {
                let kl = k.trim().to_ascii_lowercase();
                if let Some(n) = kl.strip_prefix("file").and_then(|s| s.parse::<usize>().ok()) {
                    files.insert(n, v.trim().to_owned());
                } else if let Some(n) = kl.strip_prefix("title").and_then(|s| s.parse::<usize>().ok()) {
                    titles.insert(n, v.trim().to_owned());
                }
            }
        }
        for (idx, url) in files {
            if HttpUrl::parse(&url).is_err() {
                continue;
            }
            let name = titles
                .get(&idx)
                .cloned()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Station {idx}"));
            out.push(CatalogStation {
                id: make_station_id(&name, &url, idx),
                name,
                url,
                genre: default_genre.to_owned(),
                tags: Vec::new(),
                country: String::new(),
                language: String::new(),
                codec: "mp3".to_owned(),
                bitrate_kbps: 128,
                homepage: String::new(),
                source: "imported".to_owned(),
                favorite: false,
            });
        }
        if !out.is_empty() {
            return Ok(out);
        }
    }

    let mut pending_name: Option<String> = None;
    let mut pending_genre: Option<String> = None;
    let mut pending_country: Option<String> = None;
    for line in trimmed.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if let Some(info) = l.strip_prefix("#EXTINF:") {
            pending_genre = extract_attr(info, "group-title");
            pending_country = extract_attr(info, "tvg-country");
            if let Some((_, title)) = info.split_once(',') {
                let clean = title.trim();
                if !clean.is_empty() {
                    pending_name = Some(clean.to_owned());
                }
            }
            continue;
        }
        if l.starts_with('#') {
            continue;
        }
        if HttpUrl::parse(l).is_ok() {
            let idx = out.len();
            let name = pending_name
                .take()
                .unwrap_or_else(|| format!("Station {}", idx + 1));
            let genre = pending_genre
                .take()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| default_genre.to_owned());
            let country = pending_country.take().unwrap_or_default();
            out.push(CatalogStation {
                id: make_station_id(&name, l, idx),
                name,
                url: l.to_owned(),
                genre,
                tags: Vec::new(),
                country,
                language: String::new(),
                codec: "mp3".to_owned(),
                bitrate_kbps: 128,
                homepage: String::new(),
                source: "imported".to_owned(),
                favorite: false,
            });
        }
    }
    if out.is_empty() {
        return Err("No valid http(s):// radio stations found in directory payload".into());
    }
    Ok(out)
}

/// Live-probe an internet radio stream over HTTP or verified HTTPS to read its
/// ICY headers, audio format, bitrate, and current `StreamTitle` without writing files.
pub fn probe_radio_station(
    url: &str,
    station_id: Option<String>,
    timeout_ms: u64,
) -> R<StationProbeReport> {
    let timeout = Duration::from_millis(timeout_ms.max(500));
    let mut resp = open_http_stream(url, true, timeout)?;
    if !(200..300).contains(&resp.status) {
        return Err(format!("Station probe returned HTTP status {}", resp.status));
    }
    let content_type = resp
        .headers
        .get("content-type")
        .cloned()
        .unwrap_or_else(|| "audio/mpeg".to_owned());
    let format = audio_extension_from_content_type(&content_type)
        .unwrap_or("mp3")
        .to_owned();
    let station = resp
        .headers
        .get("icy-name")
        .cloned()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "Internet Radio".to_owned());
    let genre = resp.headers.get("icy-genre").cloned().unwrap_or_default();
    let bitrate_kbps = resp
        .headers
        .get("icy-br")
        .and_then(|s| s.trim().parse::<u32>().ok());
    let metaint = resp
        .headers
        .get("icy-metaint")
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0);

    let mut current_title: Option<String> = None;
    if let Some(interval) = metaint {
        if interval <= 256 * 1024 {
            let mut skipped = 0usize;
            let mut scratch = [0u8; 4096];
            while skipped < interval {
                let want = (interval - skipped).min(scratch.len());
                match resp.reader.read(&mut scratch[..want]) {
                    Ok(0) => break,
                    Ok(n) => skipped += n,
                    Err(_) => break,
                }
            }
            if skipped == interval {
                let mut len_b = [0u8; 1];
                if resp.reader.read_exact(&mut len_b).is_ok() {
                    let meta_len = usize::from(len_b[0]) * 16;
                    if meta_len > 0 {
                        let mut meta = vec![0u8; meta_len];
                        if resp.reader.read_exact(&mut meta).is_ok() {
                            current_title = parse_icy_stream_title(&meta);
                        }
                    }
                }
            }
        }
    }
    let (current_artist, current_track) = match current_title.as_deref() {
        Some(t) => {
            let (a, tr) = split_artist_title(t);
            (Some(a), Some(tr))
        }
        None => (None, None),
    };
    Ok(StationProbeReport {
        url: url.to_owned(),
        station_id,
        reachable: true,
        status_code: resp.status,
        station,
        genre,
        bitrate_kbps,
        content_type,
        format,
        icy_metaint: metaint,
        current_title,
        current_artist,
        current_track,
    })
}

// ---------------------------------------------------------------------------
// Public CLI / RPC / UI Operation Dispatch
// ---------------------------------------------------------------------------

/// Validate persisted `radio_podcast` operation defaults.
///
/// Rejects request-only path/URL/target fields so saved defaults cannot redirect
/// capture destinations or stream endpoints, rejects unknown keys, and validates
/// types and bounds for every supported default preference.
pub fn validate_defaults(input: &Value) -> R<()> {
    let fields = input
        .as_object()
        .ok_or("radio_podcast defaults must be a JSON object")?;
    for request_only in [
        "action",
        "url",
        "path",
        "output_dir",
        "data_dir",
        "station_id",
        "station",
        "name",
        "stations",
        "id",
        "artist",
        "title",
        "label",
        "query",
        "start_epoch_secs",
        "now_epoch_secs",
    ] {
        if fields.contains_key(request_only) {
            return Err(format!(
                "Provide {request_only} with the operation, not as a saved default"
            ));
        }
    }
    for (key, value) in fields {
        if value.is_null() {
            return Err(format!("radio_podcast default {key:?} cannot be null"));
        }
        match key.as_str() {
            "split_on_metadata" | "write_tags" | "wishlist_only" | "favorites_only"
            | "enabled" => {
                if !value.is_boolean() {
                    return Err(format!("radio_podcast default {key:?} must be a boolean"));
                }
            }
            "timeout_ms" | "poll_interval_ms" | "max_bytes" | "max_tracks" | "max_episodes"
            | "limit" => {
                let n = value
                    .as_u64()
                    .ok_or_else(|| format!("radio_podcast default {key:?} must be a positive integer"))?;
                if n == 0 {
                    return Err(format!("radio_podcast default {key:?} must be greater than zero"));
                }
            }
            "min_bitrate_kbps" => {
                let n = value
                    .as_u64()
                    .ok_or("radio_podcast default \"min_bitrate_kbps\" must be an integer")?;
                if n > 10_000 {
                    return Err("radio_podcast default \"min_bitrate_kbps\" is out of range".into());
                }
            }
            "interval_minutes" | "offset" => {
                if value.as_u64().is_none() {
                    return Err(format!("radio_podcast default {key:?} must be a non-negative integer"));
                }
            }
            "genre" | "country" | "language" | "codec" => {
                let s = value
                    .as_str()
                    .ok_or_else(|| format!("radio_podcast default {key:?} must be a string"))?;
                if s.chars().any(|c| c.is_control()) {
                    return Err(format!("radio_podcast default {key:?} contains control characters"));
                }
            }
            "kind" => {
                let k = value
                    .as_str()
                    .ok_or("radio_podcast default \"kind\" must be a string")?
                    .trim()
                    .to_ascii_lowercase();
                if !matches!(k.as_str(), "radio" | "podcast") {
                    return Err(format!(
                        "radio_podcast default \"kind\" must be \"radio\" or \"podcast\", got {k:?}"
                    ));
                }
            }
            other => {
                return Err(format!("Unknown radio_podcast default {other:?}"));
            }
        }
    }
    Ok(())
}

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
            let catalog = load_station_catalog(&data_dir)?;
            let budget = radio_concurrency_budget();
            let now = now_epoch_secs();
            let due = schedules
                .iter()
                .filter(|s| s.enabled && s.next_run_epoch_secs <= now)
                .count();
            Ok(json!({
                "action": "status",
                "https_supported": disc_os_ffi::tls_http::available(),
                "catalog_count": catalog.len(),
                "wishlist_count": wishlist.len(),
                "schedule_count": schedules.len(),
                "schedules_due": due,
                "resource_mode": budget.resource_mode,
                "max_workers": budget.max_workers,
                "schedule_limit": budget.schedule_cap,
                "scheduler": background_scheduler_status(&data_dir),
                "wishlist": wishlist,
                "schedules": schedules,
            }))
        }
        "catalog_search" => {
            let catalog = load_station_catalog(&data_dir)?;
            let query = CatalogQuery {
                query: obj.get("query").and_then(Value::as_str).map(str::to_owned),
                genre: obj.get("genre").and_then(Value::as_str).map(str::to_owned),
                country: obj.get("country").and_then(Value::as_str).map(str::to_owned),
                language: obj.get("language").and_then(Value::as_str).map(str::to_owned),
                codec: obj.get("codec").and_then(Value::as_str).map(str::to_owned),
                min_bitrate_kbps: obj
                    .get("min_bitrate_kbps")
                    .and_then(Value::as_u64)
                    .map(|n| n as u32),
                favorites_only: obj
                    .get("favorites_only")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                limit: obj.get("limit").and_then(Value::as_u64).unwrap_or(50) as usize,
                offset: obj.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize,
            };
            let (total_matches, matches) = search_station_catalog(&catalog, &query);
            Ok(json!({
                "action": "catalog_search",
                "catalog_count": catalog.len(),
                "total_matches": total_matches,
                "returned": matches.len(),
                "stations": matches,
            }))
        }
        "catalog_genres" => {
            let catalog = load_station_catalog(&data_dir)?;
            let mut taxonomy = catalog_taxonomy(&catalog);
            if let Some(m) = taxonomy.as_object_mut() {
                m.insert("action".into(), json!("catalog_genres"));
            }
            Ok(taxonomy)
        }
        "catalog_add" => {
            let name = obj
                .get("station")
                .or_else(|| obj.get("name"))
                .or_else(|| obj.get("label"))
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("catalog_add requires station/name")?
                .trim()
                .to_owned();
            let url = obj
                .get("url")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("catalog_add requires url")?
                .trim()
                .to_owned();
            let _ = HttpUrl::parse(&url)?;
            let genre = obj
                .get("genre")
                .and_then(Value::as_str)
                .unwrap_or("Internet Radio")
                .trim()
                .to_owned();
            let tags: Vec<String> = match obj.get("tags") {
                Some(Value::Array(a)) => a
                    .iter()
                    .filter_map(Value::as_str)
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect(),
                Some(Value::String(s)) => s
                    .split(',')
                    .map(|t| t.trim().to_owned())
                    .filter(|t| !t.is_empty())
                    .collect(),
                _ => Vec::new(),
            };
            let id = obj
                .get("station_id")
                .or_else(|| obj.get("id"))
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| make_station_id(&name, &url, 0));
            let entry = CatalogStation {
                id: id.clone(),
                name,
                url,
                genre,
                tags,
                country: obj
                    .get("country")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned(),
                language: obj
                    .get("language")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned(),
                codec: obj
                    .get("codec")
                    .and_then(Value::as_str)
                    .unwrap_or("mp3")
                    .trim()
                    .to_ascii_lowercase(),
                bitrate_kbps: obj
                    .get("bitrate_kbps")
                    .and_then(Value::as_u64)
                    .unwrap_or(128) as u32,
                homepage: obj
                    .get("homepage")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned(),
                source: "user".to_owned(),
                favorite: obj.get("favorite").and_then(Value::as_bool).unwrap_or(false),
            };
            {
                let _guard = store_lock().lock().unwrap_or_else(|p| p.into_inner());
                let mut user_items = load_user_catalog(&data_dir)?;
                if let Some(existing) = user_items.iter_mut().find(|s| s.id == id) {
                    *existing = entry.clone();
                } else {
                    user_items.push(entry.clone());
                }
                save_user_catalog(&data_dir, &user_items)?;
            }
            let total = load_station_catalog(&data_dir)?.len();
            Ok(json!({
                "action": "catalog_add",
                "station": entry,
                "catalog_count": total,
            }))
        }
        "catalog_remove" => {
            let id = obj
                .get("station_id")
                .or_else(|| obj.get("id"))
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("catalog_remove requires id or station_id")?;
            {
                let _guard = store_lock().lock().unwrap_or_else(|p| p.into_inner());
                let mut user_items = load_user_catalog(&data_dir)?;
                let before = user_items.len();
                user_items.retain(|s| s.id != id);
                if user_items.len() == before {
                    return Err(format!("Custom catalog station id {id:?} not found"));
                }
                save_user_catalog(&data_dir, &user_items)?;
            }
            let total = load_station_catalog(&data_dir)?.len();
            Ok(json!({
                "action": "catalog_remove",
                "removed": id,
                "catalog_count": total,
            }))
        }
        "catalog_import" => {
            let default_genre = obj
                .get("genre")
                .and_then(Value::as_str)
                .unwrap_or("Internet Radio");
            let raw_payload = if let Some(inline) = obj.get("playlist_text").and_then(Value::as_str) {
                inline.to_owned()
            } else if let Some(path) = obj
                .get("path")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                fs::read_to_string(path)
                    .map_err(|e| format!("Cannot read playlist {path}: {e}"))?
            } else if let Some(url) = obj
                .get("url")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                let mut resp = open_http_stream(url, false, Duration::from_millis(timeout_ms))?;
                if !(200..300).contains(&resp.status) {
                    return Err(format!("Directory URL returned HTTP status {}", resp.status));
                }
                let bytes = read_http_body_bounded(&mut resp, 8 * 1024 * 1024)?;
                String::from_utf8_lossy(&bytes).into_owned()
            } else {
                return Err("catalog_import requires playlist_text, path, or url".into());
            };
            let imported = parse_station_directory_payload(&raw_payload, default_genre)?;
            let imported_count = imported.len();
            {
                let _guard = store_lock().lock().unwrap_or_else(|p| p.into_inner());
                let mut user_items = load_user_catalog(&data_dir)?;
                for st in &imported {
                    if let Some(existing) = user_items.iter_mut().find(|u| u.id == st.id) {
                        *existing = st.clone();
                    } else {
                        user_items.push(st.clone());
                    }
                }
                save_user_catalog(&data_dir, &user_items)?;
            }
            let total = load_station_catalog(&data_dir)?.len();
            Ok(json!({
                "action": "catalog_import",
                "imported": imported_count,
                "catalog_count": total,
                "stations": imported,
            }))
        }
        "catalog_probe" => {
            let station_id = obj
                .get("station_id")
                .or_else(|| obj.get("id"))
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned);
            let url = if let Some(u) = obj
                .get("url")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                u.to_owned()
            } else if let Some(ref sid) = station_id {
                let catalog = load_station_catalog(&data_dir)?;
                catalog
                    .into_iter()
                    .find(|s| s.id == *sid)
                    .ok_or_else(|| format!("Station id {sid:?} not found in catalog"))?
                    .url
            } else {
                return Err("catalog_probe requires station_id or url".into());
            };
            let report = probe_radio_station(&url, station_id, timeout_ms)?;
            Ok(json!({
                "action": "catalog_probe",
                "probe": report,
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
            let (url, default_name) = if let Some(u) = obj
                .get("url")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                (u.to_owned(), None)
            } else if let Some(sid) = obj
                .get("station_id")
                .or_else(|| obj.get("id"))
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                let catalog = load_station_catalog(&data_dir)?;
                let found = catalog
                    .into_iter()
                    .find(|s| s.id == sid)
                    .ok_or_else(|| format!("Station id {sid:?} not found in catalog"))?;
                (found.url, Some(found.name))
            } else {
                return Err("capture_station requires a non-empty url or station_id".into());
            };
            let output_dir = obj
                .get("output_dir")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("capture_station requires output_dir")?;
            let cfg = RadioCaptureConfig {
                url,
                output_dir: PathBuf::from(output_dir),
                station_name: obj
                    .get("station")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .or(default_name),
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
            let budget = radio_concurrency_budget();
            let mut wishlist = load_wishlist(&data_dir)?;
            let reports = capture_radio_parallel(&cfgs, &mut wishlist)?;
            save_wishlist(&data_dir, &wishlist)?;
            let total_tracks: usize = reports.iter().map(|r| r.tracks.len()).sum();
            Ok(json!({
                "action": "capture_parallel",
                "stations_captured": reports.len(),
                "total_tracks": total_tracks,
                "worker_limit": budget.max_workers,
                "workers_used": cfgs.len().min(budget.max_workers),
                "resource_mode": budget.resource_mode,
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
            let budget = radio_concurrency_budget();
            let entry = {
                let _guard = store_lock().lock().unwrap_or_else(|p| p.into_inner());
                let mut schedules = load_schedules(&data_dir)?;
                if let Some(cap) = budget.schedule_cap {
                    if schedules.len() >= cap {
                        return Err(format!(
                            "Schedule list reached the {} resource mode admission cap of {cap} schedules (remove old schedules or switch to Performance/YOLO mode)",
                            budget.resource_mode
                        ));
                    }
                }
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
            "Unknown radio_podcast action {other:?}; expected status, catalog_search, catalog_genres, catalog_add, catalog_remove, catalog_import, catalog_probe, capture_station, capture_parallel, wishlist_add, wishlist_list, wishlist_remove, podcast_probe, podcast_download, schedule_add, schedule_list, schedule_remove, schedule_run, scheduler_start, scheduler_stop, or scheduler_status"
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

    #[test]
    fn bounded_worker_pool_and_schedule_admission_cap_prevent_unbounded_spawning() {
        let dir = std::env::temp_dir().join(format!(
            "dl-radio-bounded-{}-{}",
            std::process::id(),
            now_epoch_secs()
        ));
        let data_dir = dir.join("data");
        let out_dir = dir.join("out");
        fs::create_dir_all(&data_dir).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        // 1. Spawn 5 stations and run parallel capture with explicit worker cap = 2.
        let mut cfgs = Vec::new();
        for i in 0..5 {
            let url = spawn_icy_station(
                "Bounded FM",
                256,
                vec![("Artist - Track", vec![0xFFu8, 0xFB, 0x90, 0x00].repeat(128))],
            );
            cfgs.push(RadioCaptureConfig {
                url,
                output_dir: out_dir.join(format!("st_{i}")),
                station_name: Some(format!("Station {i}")),
                split_on_metadata: true,
                write_tags: true,
                wishlist_only: false,
                max_bytes: None,
                max_tracks: None,
                timeout_ms: 5_000,
            });
        }
        RADIO_PEAK_WORKERS.store(0, Ordering::SeqCst);
        let mut wl = Vec::new();
        let reports = capture_radio_parallel_bounded(&cfgs, &mut wl, 2).unwrap();
        assert_eq!(reports.len(), 5, "all 5 stations must complete in deterministic order");
        for (i, r) in reports.iter().enumerate() {
            assert_eq!(r.station, format!("Station {i}"));
        }
        assert!(
            RADIO_PEAK_WORKERS.load(Ordering::SeqCst) <= 2,
            "bounded worker pool must never exceed max_workers=2"
        );

        // 2. Claiming due schedules respects worker cap per batch.
        let now = now_epoch_secs();
        let mut scheds = Vec::new();
        for i in 0..5 {
            let url = spawn_icy_station(
                "Batch FM",
                256,
                vec![("Batch - Song", vec![0xFFu8, 0xFB, 0x90, 0x00].repeat(128))],
            );
            scheds.push(ScheduleEntry {
                id: format!("b-{i}"),
                label: format!("Batch {i}"),
                kind: "radio".into(),
                url,
                output_dir: out_dir.join(format!("batch_{i}")).display().to_string(),
                next_run_epoch_secs: now.saturating_sub(5),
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
            });
        }
        save_schedules(&data_dir, &scheds).unwrap();
        let pass1 = execute_due_schedules_bounded(&data_dir, now, 5_000, "manual", 2).unwrap();
        assert_eq!(pass1.len(), 2, "one bounded pass claims at most max_workers=2 due schedules");
        let pass2 = execute_due_schedules_bounded(&data_dir, now, 5_000, "manual", 2).unwrap();
        assert_eq!(pass2.len(), 2);
        let pass3 = execute_due_schedules_bounded(&data_dir, now, 5_000, "manual", 2).unwrap();
        assert_eq!(pass3.len(), 1);

        // 3. Schedule admission cap in Standard mode refuses excess entries cleanly.
        let mut full = Vec::new();
        for i in 0..STANDARD_MAX_SCHEDULES {
            full.push(ScheduleEntry {
                id: format!("cap-{i}"),
                label: "Cap".into(),
                kind: "radio".into(),
                url: "http://127.0.0.1:9/stream".into(),
                output_dir: out_dir.display().to_string(),
                next_run_epoch_secs: now + 3600,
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
            });
        }
        save_schedules(&data_dir, &full).unwrap();
        let refused = operation(&json!({
            "action": "schedule_add",
            "data_dir": data_dir.display().to_string(),
            "url": "http://127.0.0.1:9/overflow",
            "output_dir": out_dir.display().to_string(),
        }));
        assert!(refused.is_err(), "Standard mode must cap schedule_add admission");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn station_catalog_search_browse_import_probe_and_capture_by_id() {
        let dir = std::env::temp_dir().join(format!(
            "dl-radio-catalog-{}-{}",
            std::process::id(),
            now_epoch_secs()
        ));
        let data_dir = dir.join("data");
        let out_dir = dir.join("out");
        fs::create_dir_all(&data_dir).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        // 1. Search built-in curated directory by genre & query & bitrate.
        let jazz = operation(&json!({
            "action": "catalog_search",
            "data_dir": data_dir.display().to_string(),
            "genre": "jazz",
            "min_bitrate_kbps": 128,
        }))
        .unwrap();
        assert!(jazz["total_matches"].as_u64().unwrap() >= 3);

        let genres = operation(&json!({
            "action": "catalog_genres",
            "data_dir": data_dir.display().to_string(),
        }))
        .unwrap();
        assert!(genres["total_stations"].as_u64().unwrap() >= 30);
        assert!(genres["genres"]["Jazz"].as_u64().unwrap() >= 3);

        // 2. Import M3U + PLS + Icecast XML + JSON playlists.
        let m3u = "#EXTM3U\n#EXTINF:-1 group-title=\"Synthwave\" tvg-country=\"US\",Neon Pulse FM\nhttp://127.0.0.1:9999/neon\n";
        let imported = operation(&json!({
            "action": "catalog_import",
            "data_dir": data_dir.display().to_string(),
            "playlist_text": m3u,
        }))
        .unwrap();
        assert_eq!(imported["imported"], json!(1));

        // 3. Add a live local ICY station to catalog, probe it by station_id, and capture by station_id!
        let url_probe = spawn_icy_station(
            "Catalog Live FM",
            256,
            vec![("Miles Davis - So What", vec![0xFFu8, 0xFB, 0x90, 0x00].repeat(128))],
        );
        let added = operation(&json!({
            "action": "catalog_add",
            "data_dir": data_dir.display().to_string(),
            "station_id": "local-jazz-probe",
            "station": "Catalog Live FM",
            "url": url_probe,
            "genre": "Jazz",
            "country": "US",
            "bitrate_kbps": 192,
            "favorite": true,
        }))
        .unwrap();
        assert_eq!(added["station"]["id"], json!("local-jazz-probe"));

        let probed = operation(&json!({
            "action": "catalog_probe",
            "data_dir": data_dir.display().to_string(),
            "station_id": "local-jazz-probe",
        }))
        .unwrap();
        assert_eq!(probed["probe"]["reachable"], json!(true));
        assert_eq!(probed["probe"]["station"], json!("Catalog Live FM"));
        assert_eq!(probed["probe"]["current_title"], json!("Miles Davis - So What"));

        let url_cap = spawn_icy_station(
            "Catalog Capture FM",
            256,
            vec![("Bill Evans - Waltz", vec![0xFFu8, 0xFB, 0x90, 0x00].repeat(128))],
        );
        let _ = operation(&json!({
            "action": "catalog_add",
            "data_dir": data_dir.display().to_string(),
            "station_id": "local-jazz-cap",
            "station": "Catalog Capture FM",
            "url": url_cap,
            "genre": "Jazz",
        }))
        .unwrap();
        let captured = operation(&json!({
            "action": "capture_station",
            "data_dir": data_dir.display().to_string(),
            "station_id": "local-jazz-cap",
            "output_dir": out_dir.display().to_string(),
        }))
        .unwrap();
        let tracks = captured["report"]["tracks"].as_array().unwrap();
        assert!(!tracks.is_empty(), "expected captured track(s): {captured}");
        assert!(
            tracks
                .iter()
                .any(|t| t["artist"] == json!("Bill Evans") && t["title"] == json!("Waltz")),
            "expected tagged track Bill Evans - Waltz: {tracks:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
}

pub use operation_engine::{
    background_scheduler_status, builtin_station_catalog, capture_radio_parallel,
    capture_radio_station, catalog_taxonomy, download_podcast_episodes,
    ensure_background_scheduler_started, execute_due_schedules, load_station_catalog,
    notify_scheduler, operation, parse_podcast_feed_xml, parse_station_directory_payload,
    probe_podcast_feed, probe_radio_station, radio_concurrency_budget, search_station_catalog,
    stop_background_scheduler, validate_defaults, CapturedRadioTrack, CatalogQuery,
    CatalogStation, PodcastEpisode as OperationPodcastEpisode,
    PodcastFeed as OperationPodcastFeed, RadioCaptureConfig, RadioCaptureReport,
    RadioConcurrencyBudget, ScheduleEntry, ScheduleRunRecord, SchedulerGuard,
    StationProbeReport, WishlistEntry, DEFAULT_SCHEDULER_POLL_MS,
    PERFORMANCE_MAX_PARALLEL_STATIONS, PERFORMANCE_MAX_SCHEDULES,
    RADIO_WORKER_ESTIMATED_BYTES, STANDARD_MAX_PARALLEL_STATIONS, STANDARD_MAX_SCHEDULES,
};
