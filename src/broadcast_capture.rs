//! Pure-Rust Broadcast Radio, Podcast, Recording Timer, and Wish-List Capture Engine.
//!
//! 100% owned Rust with zero external runtime binaries:
//! - **Internet radio recording (Shoutcast / Icecast HTTP & HTTPS)**:
//!   - Sends `Icy-MetaData: 1`, negotiates `icy-metaint`, demuxes inline ICY
//!     `StreamTitle='Artist - Title';` blocks without corrupting a single audio
//!     frame byte, automatically splits tracks at title transitions, embeds
//!     ID3v2.3 tags on MP3 streams (or re-encodes via `audio_codecs` when a
//!     target audio format is chosen), and supports simultaneous parallel
//!     multi-station recording across CPU cores.
//! - **Recording timers & scheduler**:
//!   - Persists one-shot and recurring (`once`, `daily`, `weekly`, `weekdays`,
//!     `weekends`) timers for radio stations and podcast feeds and executes due
//!     schedules deterministically.
//! - **Podcast RSS 2.0 / Atom capture & organization**:
//!   - Parses RSS 2.0 and Atom feeds in pure Rust, deduplicates episodes by
//!     GUID, downloads enclosures over HTTP or OS-native HTTPS, and organizes
//!     finished files into `Podcasts/<Show>/<Date> - <Episode>.<ext>`.
//! - **Wish-list auto-capture**:
//!   - Evaluates artist/title/genre/keyword + minimum-bitrate rules against
//!     live radio ICY tracks and podcast episodes, copying fulfilled captures
//!     into `Wishlist/` with deduplication and fulfillment caps.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::memory_budget::{self, ResourceMode};

pub type R<T> = Result<T, String>;

/// Every action accepted by the `broadcast_capture` operation across CLI, GUI,
/// and MCP/ACP/A2A.
pub const ACTIONS: &[&str] = &[
    "status",
    "station_add",
    "station_remove",
    "station_list",
    "radio_record",
    "timer_add",
    "timer_remove",
    "timer_list",
    "timer_run_due",
    "podcast_subscribe",
    "podcast_unsubscribe",
    "podcast_list",
    "podcast_sync",
    "wishlist_add",
    "wishlist_remove",
    "wishlist_list",
    "wishlist_match",
];

pub const ALLOWED_FIELDS: &[&str] = &[
    "action",
    "data_dir",
    "output_dir",
    "output_format",
    "id",
    "name",
    "url",
    "urls",
    "stations",
    "genre",
    "bitrate_kbps",
    "favorite",
    "duration_seconds",
    "max_bytes",
    "max_tracks",
    "split_tracks",
    "write_tags",
    "timeout_seconds",
    "max_parallel_stations",
    "kind",
    "target",
    "schedule",
    "start_epoch_secs",
    "now_epoch_secs",
    "enabled",
    "dry_run",
    "max_episodes",
    "artist",
    "title",
    "keyword",
    "min_bitrate_kbps",
    "max_captures",
];

// ---------------------------------------------------------------------------
// Persisted state model
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RadioStation {
    pub id: String,
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub bitrate_kbps: u32,
    #[serde(default)]
    pub favorite: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecordingTimer {
    pub id: String,
    pub name: String,
    /// `"radio"` or `"podcast"`
    pub kind: String,
    /// Station/subscription ID or direct URL.
    pub target: String,
    /// `"once"`, `"daily"`, `"weekly"`, `"weekdays"`, or `"weekends"`.
    pub schedule: String,
    pub start_epoch_secs: u64,
    pub duration_seconds: u64,
    #[serde(default)]
    pub output_dir: String,
    #[serde(default)]
    pub output_format: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub last_run_epoch_secs: Option<u64>,
    #[serde(default)]
    pub runs_completed: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastSubscription {
    pub id: String,
    pub name: String,
    pub feed_url: String,
    #[serde(default)]
    pub output_dir: String,
    #[serde(default)]
    pub downloaded_guids: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct WishlistRule {
    pub id: String,
    #[serde(default)]
    pub artist: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub keyword: String,
    #[serde(default)]
    pub min_bitrate_kbps: u32,
    #[serde(default)]
    pub output_format: String,
    #[serde(default)]
    pub max_captures: u32,
    #[serde(default)]
    pub captures_count: u32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub captured_keys: Vec<String>,
    #[serde(default)]
    pub captured_files: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BroadcastStore {
    #[serde(default)]
    pub stations: Vec<RadioStation>,
    #[serde(default)]
    pub timers: Vec<RecordingTimer>,
    #[serde(default)]
    pub podcasts: Vec<PodcastSubscription>,
    #[serde(default)]
    pub wishlist: Vec<WishlistRule>,
}

fn default_true() -> bool {
    true
}

impl BroadcastStore {
    pub fn store_path(data_dir: &Path) -> PathBuf {
        data_dir.join("broadcast_capture.json")
    }

    pub fn load(data_dir: &Path) -> R<Self> {
        let path = Self::store_path(data_dir);
        if !path.is_file() {
            return Ok(Self::default());
        }
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("Malformed broadcast store {}: {e}", path.display()))
    }

    pub fn save(&self, data_dir: &Path) -> R<()> {
        fs::create_dir_all(data_dir).map_err(|e| e.to_string())?;
        let path = Self::store_path(data_dir);
        let tmp = data_dir.join("broadcast_capture.json.tmp");
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(&tmp, text).map_err(|e| e.to_string())?;
        if path.exists() {
            let _ = fs::remove_file(&path);
        }
        fs::rename(&tmp, &path).map_err(|e| e.to_string())
    }
}

// ---------------------------------------------------------------------------
// Memory budget guard (R16) & filesystem sanitizers
// ---------------------------------------------------------------------------

fn check_capture_memory_budget(requested_bytes: u64, purpose: &str) -> R<()> {
    let policy = memory_budget::shared_policy();
    if policy.mode == ResourceMode::Yolo {
        return Ok(());
    }
    let ceiling = policy.system_ceiling();
    if ceiling > 0 && requested_bytes > ceiling {
        return Err(format!(
            "{purpose} requires {requested_bytes} bytes which exceeds the active {:?} memory ceiling ({ceiling} bytes)",
            policy.mode
        ));
    }
    Ok(())
}

fn sanitize_filename(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        let bad = matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')
            || ch.is_control();
        if bad {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    let collapsed: String = out.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_matches(|c: char| c == '.' || c == ' ');
    let limited: String = trimmed.chars().take(120).collect();
    if limited.is_empty() {
        fallback.to_owned()
    } else {
        limited
    }
}

fn slug_id(raw: &str, fallback: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.chars().take(48).collect()
    }
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

// ---------------------------------------------------------------------------
// Pure-Rust HTTP / OS-native HTTPS Client & Streaming Reader
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    path_and_query: String,
}

fn parse_http_url(url: &str) -> R<ParsedUrl> {
    let trimmed = url.trim();
    let (https, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(format!("Unsupported URL scheme (expected http:// or https://): {url}"));
    };
    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err(format!("Missing host in URL: {url}"));
    }
    let default_port = if https { 443 } else { 80 };
    let (host, port) = if let Some(bracket_end) = authority.rfind(']') {
        let h = &authority[1..bracket_end];
        let p = authority[bracket_end + 1..]
            .strip_prefix(':')
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(default_port);
        (h.to_owned(), p)
    } else if let Some(colon) = authority.rfind(':') {
        let h = &authority[..colon];
        let p = authority[colon + 1..]
            .parse::<u16>()
            .map_err(|_| format!("Invalid port in URL: {url}"))?;
        (h.to_owned(), p)
    } else {
        (authority.to_owned(), default_port)
    };
    Ok(ParsedUrl {
        https,
        host,
        port,
        path_and_query: path_and_query.to_owned(),
    })
}

enum HttpByteStream {
    Plain(TcpStream),
    Tls(disc_os_ffi::tls_http::TlsStream),
}

impl Read for HttpByteStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for HttpByteStream {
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

struct OpenHttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    buffered_body: Vec<u8>,
    stream: HttpByteStream,
}

impl OpenHttpResponse {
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
    redirects_left: usize,
) -> R<OpenHttpResponse> {
    let parsed = parse_http_url(url)?;
    let mut stream = if parsed.https {
        HttpByteStream::Tls(disc_os_ffi::tls_http::TlsStream::connect(
            &parsed.host,
            parsed.port,
            timeout,
            false,
        )?)
    } else {
        let addr = format!("{}:{}", parsed.host, parsed.port)
            .to_socket_addrs()
            .map_err(|e| format!("DNS resolution failed for {}: {e}", parsed.host))?
            .next()
            .ok_or_else(|| format!("No socket address resolved for {}", parsed.host))?;
        let tcp = TcpStream::connect_timeout(&addr, timeout)
            .map_err(|e| format!("Connect failed for {url}: {e}"))?;
        let _ = tcp.set_read_timeout(Some(timeout));
        let _ = tcp.set_write_timeout(Some(timeout));
        HttpByteStream::Plain(tcp)
    };

    let host_header = if (parsed.https && parsed.port == 443) || (!parsed.https && parsed.port == 80) {
        parsed.host.clone()
    } else {
        format!("{}:{}", parsed.host, parsed.port)
    };
    let mut req = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: DiscLibraryBroadcast/1.0\r\nAccept: */*\r\nConnection: close\r\n",
        parsed.path_and_query, host_header
    );
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("HTTP request write failed for {url}: {e}"))?;
    stream
        .flush()
        .map_err(|e| format!("HTTP request flush failed for {url}: {e}"))?;

    // Read headers up to `\r\n\r\n` (accepting Shoutcast `ICY 200 OK` as well as `HTTP/1.x`).
    let mut head = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let split = loop {
        let n = stream
            .read(&mut chunk)
            .map_err(|e| format!("HTTP header read failed for {url}: {e}"))?;
        if n == 0 {
            return Err(format!("Peer closed connection before completing response headers: {url}"));
        }
        head.extend_from_slice(&chunk[..n]);
        if let Some(pos) = head.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if head.len() > 64 * 1024 {
            return Err(format!("HTTP response headers exceeded 64 KiB for {url}"));
        }
    };

    let header_text = String::from_utf8_lossy(&head[..split]);
    let mut lines = header_text.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("Invalid HTTP/ICY status line from {url}: {status_line:?}"))?;

    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_owned(), v.trim().to_owned()));
        }
    }

    if matches!(status, 301 | 302 | 303 | 307 | 308) {
        if redirects_left == 0 {
            return Err(format!("Too many HTTP redirects for {url}"));
        }
        if let Some((_, loc)) = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("location"))
        {
            let next_url = if loc.starts_with("http://") || loc.starts_with("https://") {
                loc.clone()
            } else {
                let scheme = if parsed.https { "https" } else { "http" };
                format!("{scheme}://{host_header}/{}", loc.trim_start_matches('/'))
            };
            return open_http_stream(&next_url, extra_headers, timeout, redirects_left - 1);
        }
    }

    Ok(OpenHttpResponse {
        status,
        headers,
        buffered_body: head[split + 4..].to_vec(),
        stream,
    })
}

fn fetch_http_bytes(url: &str, timeout: Duration, max_bytes: usize) -> R<(Vec<(String, String)>, Vec<u8>)> {
    check_capture_memory_budget(max_bytes as u64, "HTTP payload fetch")?;
    let mut resp = open_http_stream(url, &[], timeout, 5)?;
    if !(200..300).contains(&resp.status) {
        return Err(format!("HTTP {} fetching {url}", resp.status));
    }
    let chunked = resp
        .header("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let mut raw = std::mem::take(&mut resp.buffered_body);
    let mut buf = [0u8; 8192];
    loop {
        if raw.len() >= max_bytes {
            break;
        }
        match resp.stream.read(&mut buf) {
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
            Err(e) => return Err(format!("HTTP body read failed for {url}: {e}")),
        }
    }
    let body = if chunked {
        decode_http_chunked(&raw)?
    } else {
        raw
    };
    Ok((resp.headers, body))
}

fn decode_http_chunked(raw: &[u8]) -> R<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len());
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(crlf) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = std::str::from_utf8(&raw[pos..pos + crlf])
            .unwrap_or("0")
            .split(';')
            .next()
            .unwrap_or("0")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|_| format!("Malformed HTTP chunk size {size_str:?}"))?;
        pos += crlf + 2;
        if size == 0 {
            break;
        }
        if pos + size > raw.len() {
            out.extend_from_slice(&raw[pos..]);
            break;
        }
        out.extend_from_slice(&raw[pos..pos + size]);
        pos += size;
        if raw.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Shoutcast / Icecast ICY Inline Metadata Demuxer & ID3v2.3 Tagger
// ---------------------------------------------------------------------------

/// Stateful byte-exact ICY inline metadata demuxer.
///
/// Separates interleaved audio bytes and `L * 16`-byte metadata blocks at exact
/// `icy-metaint` intervals regardless of TCP packet framing boundaries.
#[derive(Debug)]
pub struct IcyStreamDemuxer {
    metaint: usize,
    audio_until_meta: usize,
    state: IcyState,
    meta_buf: Vec<u8>,
}

#[derive(Debug)]
enum IcyState {
    Audio,
    MetaLen,
    MetaPayload { remaining: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IcyEvent {
    Audio(Vec<u8>),
    StreamTitle(String),
}

impl IcyStreamDemuxer {
    pub fn new(metaint: usize) -> Self {
        Self {
            metaint,
            audio_until_meta: metaint,
            state: IcyState::Audio,
            meta_buf: Vec::new(),
        }
    }

    /// Feed arbitrary chunk bytes from the network socket and emit clean audio
    /// byte runs + decoded `StreamTitle` transitions.
    pub fn push(&mut self, data: &[u8]) -> Vec<IcyEvent> {
        if self.metaint == 0 {
            if data.is_empty() {
                return Vec::new();
            }
            return vec![IcyEvent::Audio(data.to_vec())];
        }
        let mut events = Vec::new();
        let mut cursor = 0usize;
        while cursor < data.len() {
            match self.state {
                IcyState::Audio => {
                    let take = (data.len() - cursor).min(self.audio_until_meta);
                    if take > 0 {
                        events.push(IcyEvent::Audio(data[cursor..cursor + take].to_vec()));
                        cursor += take;
                        self.audio_until_meta -= take;
                    }
                    if self.audio_until_meta == 0 {
                        self.state = IcyState::MetaLen;
                    }
                }
                IcyState::MetaLen => {
                    let meta_len = usize::from(data[cursor]) * 16;
                    cursor += 1;
                    if meta_len == 0 {
                        self.audio_until_meta = self.metaint;
                        self.state = IcyState::Audio;
                    } else {
                        self.meta_buf.clear();
                        self.meta_buf.reserve(meta_len);
                        self.state = IcyState::MetaPayload {
                            remaining: meta_len,
                        };
                    }
                }
                IcyState::MetaPayload { remaining } => {
                    let take = (data.len() - cursor).min(remaining);
                    self.meta_buf.extend_from_slice(&data[cursor..cursor + take]);
                    cursor += take;
                    let left = remaining - take;
                    if left == 0 {
                        if let Some(title) = parse_icy_stream_title(&self.meta_buf) {
                            events.push(IcyEvent::StreamTitle(title));
                        }
                        self.meta_buf.clear();
                        self.audio_until_meta = self.metaint;
                        self.state = IcyState::Audio;
                    } else {
                        self.state = IcyState::MetaPayload { remaining: left };
                    }
                }
            }
        }
        events
    }
}

/// Extract `StreamTitle` from an ICY metadata block (e.g. `StreamTitle='Artist - Song';`).
pub fn parse_icy_stream_title(raw: &[u8]) -> Option<String> {
    let trimmed = raw
        .iter()
        .copied()
        .take_while(|&b| b != 0)
        .collect::<Vec<u8>>();
    let text = String::from_utf8_lossy(&trimmed);
    let lower = text.to_ascii_lowercase();
    let idx = lower.find("streamtitle='")?;
    let after = &text[idx + "streamtitle='".len()..];
    let end = after.find("';").or_else(|| after.rfind('\''))?;
    let title = after[..end].trim();
    if title.is_empty() {
        None
    } else {
        Some(title.to_owned())
    }
}

/// Split `"Artist - Title"` (common radio convention) into `(artist, title)`.
pub fn split_artist_title(stream_title: &str) -> (String, String) {
    if let Some((a, t)) = stream_title.split_once(" - ") {
        let a = a.trim();
        let t = t.trim();
        if !a.is_empty() && !t.is_empty() {
            return (a.to_owned(), t.to_owned());
        }
    }
    (String::new(), stream_title.trim().to_owned())
}

/// Build an ID3v2.3 tag header carrying UTF-8/ISO-8859-1 `TIT2`, `TPE1`,
/// `TALB`, and `TCON` frames for MP3/AAC streams.
pub fn build_id3v23_tag(title: &str, artist: &str, album: &str, genre: &str) -> Vec<u8> {
    let mut frames = Vec::new();
    let push_text_frame = |dst: &mut Vec<u8>, id: &[u8; 4], val: &str| {
        if val.trim().is_empty() {
            return;
        }
        let mut payload = Vec::with_capacity(1 + val.len());
        // Encoding byte 0x03 = UTF-8 (ID3v2.4) / 0x00 = ISO-8859-1; use 0x00 for ASCII, 0x03 for UTF-8
        if val.is_ascii() {
            payload.push(0x00);
            payload.extend_from_slice(val.as_bytes());
        } else {
            payload.push(0x03);
            payload.extend_from_slice(val.as_bytes());
        }
        dst.extend_from_slice(id);
        dst.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        dst.extend_from_slice(&[0x00, 0x00]); // frame flags
        dst.extend_from_slice(&payload);
    };
    push_text_frame(&mut frames, b"TIT2", title);
    push_text_frame(&mut frames, b"TPE1", artist);
    push_text_frame(&mut frames, b"TALB", album);
    push_text_frame(&mut frames, b"TCON", genre);
    if frames.is_empty() {
        return Vec::new();
    }
    let sz = frames.len() as u32;
    let synchsafe = [
        ((sz >> 21) & 0x7F) as u8,
        ((sz >> 14) & 0x7F) as u8,
        ((sz >> 7) & 0x7F) as u8,
        (sz & 0x7F) as u8,
    ];
    let mut tag = Vec::with_capacity(10 + frames.len());
    tag.extend_from_slice(b"ID3");
    tag.extend_from_slice(&[0x03, 0x00, 0x00]); // ID3v2.3.0, flags=0
    tag.extend_from_slice(&synchsafe);
    tag.extend_from_slice(&frames);
    tag
}

fn extension_for_content_type(content_type: &str, url: &str) -> &'static str {
    let ct = content_type.to_ascii_lowercase();
    if ct.contains("mpeg") || ct.contains("mp3") {
        "mp3"
    } else if ct.contains("aac") || ct.contains("mp4") {
        "aac"
    } else if ct.contains("ogg") || ct.contains("opus") || ct.contains("vorbis") {
        "ogg"
    } else if ct.contains("flac") {
        "flac"
    } else if ct.contains("wav") || ct.contains("wave") {
        "wav"
    } else {
        let lower = url.to_ascii_lowercase();
        let clean = lower.split('?').next().unwrap_or(&lower);
        if clean.ends_with(".aac") || clean.ends_with(".m4a") {
            "aac"
        } else if clean.ends_with(".ogg") || clean.ends_with(".opus") {
            "ogg"
        } else if clean.ends_with(".flac") {
            "flac"
        } else if clean.ends_with(".wav") {
            "wav"
        } else {
            "mp3"
        }
    }
}

// ---------------------------------------------------------------------------
// Internet Radio Recorder (single & parallel multi-station)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct RadioRecordConfig {
    pub url: String,
    pub station_name: String,
    pub output_dir: PathBuf,
    pub output_format: String,
    pub duration_seconds: u64,
    pub max_bytes: u64,
    pub max_tracks: usize,
    pub split_tracks: bool,
    pub write_tags: bool,
    pub timeout_seconds: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecordedTrack {
    pub index: usize,
    pub station: String,
    pub stream_title: String,
    pub artist: String,
    pub title: String,
    pub genre: String,
    pub bitrate_kbps: u32,
    pub bytes: u64,
    pub path: String,
    pub format: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadioRecordResult {
    pub station: String,
    pub url: String,
    pub genre: String,
    pub bitrate_kbps: u32,
    pub icy_metaint: usize,
    pub content_type: String,
    pub total_audio_bytes: u64,
    pub tracks: Vec<RecordedTrack>,
}

pub fn record_radio_station(cfg: &RadioRecordConfig) -> R<RadioRecordResult> {
    if cfg.url.trim().is_empty() {
        return Err("Radio recording requires a non-empty station URL".into());
    }
    fs::create_dir_all(&cfg.output_dir).map_err(|e| e.to_string())?;
    let timeout = Duration::from_secs(cfg.timeout_seconds.clamp(1, 120));
    let mut resp = open_http_stream(&cfg.url, &[("Icy-MetaData", "1")], timeout, 5)?;
    if !(200..300).contains(&resp.status) {
        return Err(format!("Radio server returned HTTP {} for {}", resp.status, cfg.url));
    }
    let icy_metaint = resp
        .header("icy-metaint")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let station_name = resp
        .header("icy-name")
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| {
            if cfg.station_name.trim().is_empty() {
                "Radio Stream".to_owned()
            } else {
                cfg.station_name.clone()
            }
        });
    let genre = resp.header("icy-genre").unwrap_or("").to_owned();
    let bitrate_kbps = resp
        .header("icy-br")
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let content_type = resp
        .header("content-type")
        .unwrap_or("audio/mpeg")
        .to_owned();
    let native_ext = extension_for_content_type(&content_type, &cfg.url);

    let station_dir = cfg
        .output_dir
        .join("Radio")
        .join(sanitize_filename(&station_name, "Radio"));
    fs::create_dir_all(&station_dir).map_err(|e| e.to_string())?;

    let mut demux = IcyStreamDemuxer::new(icy_metaint);
    let mut current_title = String::new();
    let mut current_audio: Vec<u8> = Vec::new();
    let mut tracks: Vec<RecordedTrack> = Vec::new();
    let mut total_audio_bytes = 0u64;
    let deadline = if cfg.duration_seconds > 0 {
        Some(std::time::Instant::now() + Duration::from_secs(cfg.duration_seconds))
    } else {
        None
    };

    let flush_track = |title_str: &str,
                       buf: &mut Vec<u8>,
                       tracks: &mut Vec<RecordedTrack>|
     -> R<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let track_idx = tracks.len() + 1;
        let display_title = if title_str.trim().is_empty() {
            format!("{station_name} - Track {track_idx:02}")
        } else {
            title_str.to_owned()
        };
        let (artist, title) = split_artist_title(&display_title);
        let safe_stem = sanitize_filename(
            &format!("{track_idx:02} - {display_title}"),
            &format!("track_{track_idx:02}"),
        );
        let out_fmt = cfg.output_format.trim().to_ascii_lowercase();
        let want_convert = !out_fmt.is_empty() && out_fmt != "source" && out_fmt != native_ext;
        let final_path: PathBuf;
        let final_ext: String;
        let final_bytes: u64;

        if want_convert {
            let conv_path = station_dir.join(format!("{safe_stem}.{out_fmt}"));
            let converted = crate::audio_track_splitter::stream::detect_format(buf)
                .and_then(|in_fmt| {
                    crate::audio_track_splitter::stream::decode_input(in_fmt, buf, &conv_path).ok()
                })
                .and_then(|pcm| {
                    let target_fmt =
                        crate::audio_track_splitter::stream::OutputFormat::from_option(&out_fmt)
                            .ok()?;
                    let mut tags = crate::audio_track_splitter::tags::TrackTags::default();
                    if cfg.write_tags {
                        tags.title = (!title.is_empty()).then(|| title.clone());
                        tags.artist = (!artist.is_empty()).then(|| artist.clone());
                        tags.album = Some(station_name.clone());
                        tags.genre = (!genre.is_empty()).then(|| genre.clone());
                    }
                    crate::audio_track_splitter::stream::render_output(
                        target_fmt,
                        &pcm,
                        &tags,
                        bitrate_kbps.max(192),
                    )
                    .ok()
                });
            if let Some(rendered) = converted {
                fs::write(&conv_path, &rendered).map_err(|e| e.to_string())?;
                final_bytes = rendered.len() as u64;
                final_path = conv_path;
                final_ext = out_fmt;
            } else {
                // Stream codec cannot be transcoded directly (e.g., partial live frames);
                // keep native losslessly captured stream with optional ID3 tags.
                final_path = station_dir.join(format!("{safe_stem}.{native_ext}"));
                let mut f = File::create(&final_path).map_err(|e| e.to_string())?;
                if cfg.write_tags && native_ext == "mp3" {
                    let tag = build_id3v23_tag(&title, &artist, &station_name, &genre);
                    if !tag.is_empty() {
                        f.write_all(&tag).map_err(|e| e.to_string())?;
                    }
                }
                f.write_all(buf).map_err(|e| e.to_string())?;
                final_bytes = f.metadata().map(|m| m.len()).unwrap_or(buf.len() as u64);
                final_ext = native_ext.to_owned();
            }
        } else {
            final_path = station_dir.join(format!("{safe_stem}.{native_ext}"));
            let mut f = File::create(&final_path).map_err(|e| e.to_string())?;
            if cfg.write_tags && native_ext == "mp3" {
                let tag = build_id3v23_tag(&title, &artist, &station_name, &genre);
                if !tag.is_empty() {
                    f.write_all(&tag).map_err(|e| e.to_string())?;
                }
            }
            f.write_all(buf).map_err(|e| e.to_string())?;
            final_bytes = f.metadata().map(|m| m.len()).unwrap_or(buf.len() as u64);
            final_ext = native_ext.to_owned();
        }
        buf.clear();
        tracks.push(RecordedTrack {
            index: track_idx,
            station: station_name.clone(),
            stream_title: display_title,
            artist,
            title,
            genre: genre.clone(),
            bitrate_kbps,
            bytes: final_bytes,
            path: final_path.display().to_string(),
            format: final_ext,
        });
        Ok(())
    };

    let mut process_chunk = |bytes: &[u8],
                             cur_title: &mut String,
                             cur_audio: &mut Vec<u8>,
                             total_bytes: &mut u64,
                             tracks: &mut Vec<RecordedTrack>|
     -> R<bool> {
        for ev in demux.push(bytes) {
            match ev {
                IcyEvent::Audio(chunk) => {
                    let take = if cfg.max_bytes > 0 {
                        let remain = cfg.max_bytes.saturating_sub(*total_bytes) as usize;
                        chunk.len().min(remain)
                    } else {
                        chunk.len()
                    };
                    if take > 0 {
                        check_capture_memory_budget(
                            (cur_audio.len() + take) as u64,
                            "Radio track capture buffer",
                        )?;
                        cur_audio.extend_from_slice(&chunk[..take]);
                        *total_bytes += take as u64;
                    }
                    if cfg.max_bytes > 0 && *total_bytes >= cfg.max_bytes {
                        return Ok(true);
                    }
                }
                IcyEvent::StreamTitle(new_title) => {
                    if cfg.split_tracks && !cur_audio.is_empty() && new_title != *cur_title {
                        flush_track(cur_title, cur_audio, tracks)?;
                        if cfg.max_tracks > 0 && tracks.len() >= cfg.max_tracks {
                            *cur_title = new_title;
                            return Ok(true);
                        }
                    }
                    *cur_title = new_title;
                }
            }
        }
        Ok(false)
    };

    let initial = std::mem::take(&mut resp.buffered_body);
    let mut stop = process_chunk(
        &initial,
        &mut current_title,
        &mut current_audio,
        &mut total_audio_bytes,
        &mut tracks,
    )?;

    let mut read_buf = [0u8; 8192];
    while !stop {
        if let Some(end) = deadline {
            if std::time::Instant::now() >= end {
                break;
            }
        }
        match resp.stream.read(&mut read_buf) {
            Ok(0) => break,
            Ok(n) => {
                stop = process_chunk(
                    &read_buf[..n],
                    &mut current_title,
                    &mut current_audio,
                    &mut total_audio_bytes,
                    &mut tracks,
                )?;
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                break;
            }
            Err(e) => return Err(format!("Radio stream read error for {}: {e}", cfg.url)),
        }
    }

    if !current_audio.is_empty() && (cfg.max_tracks == 0 || tracks.len() < cfg.max_tracks) {
        flush_track(&current_title, &mut current_audio, &mut tracks)?;
    }

    Ok(RadioRecordResult {
        station: station_name,
        url: cfg.url.clone(),
        genre,
        bitrate_kbps,
        icy_metaint,
        content_type,
        total_audio_bytes,
        tracks,
    })
}

/// Record multiple radio stations simultaneously across worker threads (R4 multicore).
pub fn record_radio_stations_parallel(
    configs: &[RadioRecordConfig],
    max_parallel: usize,
) -> Vec<R<RadioRecordResult>> {
    if configs.is_empty() {
        return Vec::new();
    }
    let parallelism = max_parallel
        .max(1)
        .min(configs.len())
        .min(std::thread::available_parallelism().map_or(2, |n| n.get()).max(2) * 2);
    let mut all_results: Vec<R<RadioRecordResult>> = Vec::with_capacity(configs.len());
    for batch in configs.chunks(parallelism) {
        let batch_out: Vec<R<RadioRecordResult>> = std::thread::scope(|s| {
            let handles: Vec<_> = batch
                .iter()
                .map(|cfg| s.spawn(move || record_radio_station(cfg)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("Radio worker thread panicked".into()))
                })
                .collect()
        });
        all_results.extend(batch_out);
    }
    all_results
}

// ---------------------------------------------------------------------------
// Pure-Rust Podcast RSS 2.0 / Atom Parser & Episode Capture / Organizer
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastEpisode {
    pub guid: String,
    pub title: String,
    pub show_title: String,
    pub enclosure_url: String,
    pub media_type: String,
    pub pub_date: String,
    pub duration: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedPodcastFeed {
    pub title: String,
    pub episodes: Vec<PodcastEpisode>,
}

fn unescape_xml(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("<![CDATA[")
        .and_then(|s| s.strip_suffix("]]>"))
        .unwrap_or(trimmed);
    stripped
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'")
        .trim()
        .to_owned()
}

fn extract_xml_tag_body(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut search_from = 0usize;
    while let Some(rel) = xml[search_from..].find(&open) {
        let start = search_from + rel;
        let after_name = start + open.len();
        let next_ch = xml[after_name..].chars().next();
        if !matches!(next_ch, Some('>' | ' ' | '\t' | '\r' | '\n' | '/')) {
            search_from = after_name;
            continue;
        }
        let gt = xml[after_name..].find('>')? + after_name;
        if xml.as_bytes().get(gt.saturating_sub(1)) == Some(&b'/') {
            return Some(String::new());
        }
        let end = xml[gt + 1..].find(&close)? + gt + 1;
        return Some(unescape_xml(&xml[gt + 1..end]));
    }
    None
}

fn extract_xml_attr(tag_slice: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{attr}={quote}");
        if let Some(pos) = tag_slice.find(&needle) {
            let rest = &tag_slice[pos + needle.len()..];
            if let Some(end) = rest.find(quote) {
                return Some(unescape_xml(&rest[..end]));
            }
        }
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
        let next_ch = xml[after..].chars().next();
        if !matches!(next_ch, Some('>' | ' ' | '\t' | '\r' | '\n')) {
            pos = after;
            continue;
        }
        let Some(gt_rel) = xml[after..].find('>') else {
            break;
        };
        let body_start = after + gt_rel + 1;
        let Some(end_rel) = xml[body_start..].find(&close) else {
            break;
        };
        let body_end = body_start + end_rel;
        blocks.push(&xml[body_start..body_end]);
        pos = body_end + close.len();
    }
    blocks
}

fn normalize_pub_date(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.len() >= 10
        && trimmed.as_bytes()[4] == b'-'
        && trimmed.as_bytes()[7] == b'-'
        && trimmed[..4].chars().all(|c| c.is_ascii_digit())
    {
        return trimmed[..10].to_owned();
    }
    // Parse RFC 2822 dates such as `Mon, 26 Dec 2026 12:00:00 GMT`
    let tokens: Vec<&str> = trimmed
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .collect();
    for i in 0..tokens.len().saturating_sub(2) {
        let Ok(day) = tokens[i].parse::<u32>() else {
            continue;
        };
        let month = match tokens[i + 1].to_ascii_lowercase().as_str() {
            "jan" => Some(1u32),
            "feb" => Some(2),
            "mar" => Some(3),
            "apr" => Some(4),
            "may" => Some(5),
            "jun" => Some(6),
            "jul" => Some(7),
            "aug" => Some(8),
            "sep" => Some(9),
            "oct" => Some(10),
            "nov" => Some(11),
            "dec" => Some(12),
            _ => None,
        };
        let Ok(year) = tokens[i + 2].parse::<u32>() else {
            continue;
        };
        if let Some(m) = month {
            if (1..=31).contains(&day) && (1970..=2999).contains(&year) {
                return format!("{year:04}-{m:02}-{day:02}");
            }
        }
    }
    "undated".to_owned()
}

/// Parse an RSS 2.0 or Atom 1.0 podcast XML feed in pure Rust.
pub fn parse_podcast_feed(xml: &str) -> R<ParsedPodcastFeed> {
    let items = extract_xml_blocks(xml, "item");
    if !items.is_empty() {
        let head = xml.split("<item").next().unwrap_or(xml);
        let show_title = extract_xml_tag_body(head, "title")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Podcast".to_owned());
        let mut episodes = Vec::new();
        for (idx, item) in items.iter().enumerate() {
            let Some(enc_pos) = item.find("<enclosure") else {
                continue;
            };
            let enc_rest = &item[enc_pos..];
            let Some(enc_end) = enc_rest.find('>') else {
                continue;
            };
            let enc_tag = &enc_rest[..=enc_end];
            let Some(enclosure_url) = extract_xml_attr(enc_tag, "url") else {
                continue;
            };
            if enclosure_url.is_empty() {
                continue;
            }
            let media_type = extract_xml_attr(enc_tag, "type").unwrap_or_else(|| "audio/mpeg".into());
            let title = extract_xml_tag_body(item, "title")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Episode {}", idx + 1));
            let guid = extract_xml_tag_body(item, "guid")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| enclosure_url.clone());
            let pub_date = extract_xml_tag_body(item, "pubDate")
                .map(|d| normalize_pub_date(&d))
                .unwrap_or_else(|| "undated".to_owned());
            let duration = extract_xml_tag_body(item, "itunes:duration").unwrap_or_default();
            episodes.push(PodcastEpisode {
                guid,
                title,
                show_title: show_title.clone(),
                enclosure_url,
                media_type,
                pub_date,
                duration,
            });
        }
        return Ok(ParsedPodcastFeed {
            title: show_title,
            episodes,
        });
    }

    // Atom 1.0 fallback (`<feed>` / `<entry>` / `<link rel="enclosure" .../>`).
    let entries = extract_xml_blocks(xml, "entry");
    if !entries.is_empty() {
        let head = xml.split("<entry").next().unwrap_or(xml);
        let show_title = extract_xml_tag_body(head, "title")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Podcast".to_owned());
        let mut episodes = Vec::new();
        for (idx, entry) in entries.iter().enumerate() {
            let mut pos = 0usize;
            let mut found_enclosure = None;
            while let Some(rel) = entry[pos..].find("<link") {
                let s = pos + rel;
                let Some(e) = entry[s..].find('>') else {
                    break;
                };
                let tag = &entry[s..=s + e];
                if extract_xml_attr(tag, "rel").as_deref() == Some("enclosure") {
                    if let Some(href) = extract_xml_attr(tag, "href") {
                        let mtype = extract_xml_attr(tag, "type")
                            .unwrap_or_else(|| "audio/mpeg".into());
                        found_enclosure = Some((href, mtype));
                        break;
                    }
                }
                pos = s + e + 1;
            }
            let Some((enclosure_url, media_type)) = found_enclosure else {
                continue;
            };
            let title = extract_xml_tag_body(entry, "title")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Episode {}", idx + 1));
            let guid = extract_xml_tag_body(entry, "id")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| enclosure_url.clone());
            let pub_date = extract_xml_tag_body(entry, "published")
                .or_else(|| extract_xml_tag_body(entry, "updated"))
                .map(|d| normalize_pub_date(&d))
                .unwrap_or_else(|| "undated".to_owned());
            episodes.push(PodcastEpisode {
                guid,
                title,
                show_title: show_title.clone(),
                enclosure_url,
                media_type,
                pub_date,
                duration: String::new(),
            });
        }
        return Ok(ParsedPodcastFeed {
            title: show_title,
            episodes,
        });
    }

    Err("Feed contains neither RSS <item> nor Atom <entry> podcast episodes".into())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DownloadedEpisode {
    pub guid: String,
    pub show: String,
    pub title: String,
    pub pub_date: String,
    pub bytes: u64,
    pub path: String,
}

pub fn sync_podcast_subscription(
    sub: &mut PodcastSubscription,
    default_output_dir: &Path,
    output_format: &str,
    max_episodes: usize,
    timeout: Duration,
) -> R<Vec<DownloadedEpisode>> {
    let (_, feed_bytes) = fetch_http_bytes(&sub.feed_url, timeout, 8 * 1024 * 1024)?;
    let xml = String::from_utf8_lossy(&feed_bytes);
    let parsed = parse_podcast_feed(&xml)?;
    if sub.name.trim().is_empty() {
        sub.name = parsed.title.clone();
    }
    let show_name = if sub.name.trim().is_empty() {
        parsed.title.as_str()
    } else {
        sub.name.as_str()
    };
    let root_dir = if sub.output_dir.trim().is_empty() {
        default_output_dir.to_path_buf()
    } else {
        PathBuf::from(&sub.output_dir)
    };
    let show_dir = root_dir
        .join("Podcasts")
        .join(sanitize_filename(show_name, "Podcast"));
    fs::create_dir_all(&show_dir).map_err(|e| e.to_string())?;

    let mut seen: BTreeSet<String> = sub.downloaded_guids.iter().cloned().collect();
    let mut downloaded = Vec::new();
    let limit = if max_episodes == 0 {
        parsed.episodes.len()
    } else {
        max_episodes
    };

    for ep in parsed.episodes {
        if downloaded.len() >= limit {
            break;
        }
        if seen.contains(&ep.guid) {
            continue;
        }
        let (hdrs, body) = fetch_http_bytes(&ep.enclosure_url, timeout, 256 * 1024 * 1024)?;
        let ct = hdrs
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
            .map(|(_, v)| v.as_str())
            .unwrap_or(&ep.media_type);
        let native_ext = extension_for_content_type(ct, &ep.enclosure_url);
        let stem = sanitize_filename(
            &format!("{} - {}", ep.pub_date, ep.title),
            "episode",
        );
        let target_fmt = output_format.trim().to_ascii_lowercase();
        let final_path: PathBuf;
        let final_bytes: u64;

        if !target_fmt.is_empty() && target_fmt != "source" && target_fmt != native_ext {
            let out_path = show_dir.join(format!("{stem}.{target_fmt}"));
            let converted = crate::audio_track_splitter::stream::detect_format(&body)
                .and_then(|in_fmt| {
                    crate::audio_track_splitter::stream::decode_input(in_fmt, &body, &out_path).ok()
                })
                .and_then(|pcm| {
                    let fmt =
                        crate::audio_track_splitter::stream::OutputFormat::from_option(&target_fmt)
                            .ok()?;
                    let mut tags = crate::audio_track_splitter::tags::TrackTags::default();
                    tags.title = Some(ep.title.clone());
                    tags.album = Some(show_name.to_owned());
                    crate::audio_track_splitter::stream::render_output(fmt, &pcm, &tags, 192).ok()
                });
            if let Some(rendered) = converted {
                fs::write(&out_path, &rendered).map_err(|e| e.to_string())?;
                final_bytes = rendered.len() as u64;
                final_path = out_path;
            } else {
                final_path = show_dir.join(format!("{stem}.{native_ext}"));
                fs::write(&final_path, &body).map_err(|e| e.to_string())?;
                final_bytes = body.len() as u64;
            }
        } else {
            final_path = show_dir.join(format!("{stem}.{native_ext}"));
            fs::write(&final_path, &body).map_err(|e| e.to_string())?;
            final_bytes = body.len() as u64;
        }

        seen.insert(ep.guid.clone());
        sub.downloaded_guids.push(ep.guid.clone());
        downloaded.push(DownloadedEpisode {
            guid: ep.guid,
            show: show_name.to_owned(),
            title: ep.title,
            pub_date: ep.pub_date,
            bytes: final_bytes,
            path: final_path.display().to_string(),
        });
    }

    Ok(downloaded)
}

// ---------------------------------------------------------------------------
// Recording Timer Schedule Evaluator
// ---------------------------------------------------------------------------

/// Return whether `timer` is due to fire at `now_epoch_secs`.
pub fn timer_is_due(timer: &RecordingTimer, now_epoch_secs: u64) -> bool {
    if !timer.enabled || now_epoch_secs < timer.start_epoch_secs {
        return false;
    }
    let last = timer.last_run_epoch_secs;
    match timer.schedule.as_str() {
        "once" => last.is_none(),
        "daily" => match last {
            None => true,
            Some(prev) => now_epoch_secs.saturating_sub(prev) >= 86_400,
        },
        "weekly" => match last {
            None => true,
            Some(prev) => now_epoch_secs.saturating_sub(prev) >= 7 * 86_400,
        },
        "weekdays" => {
            // Unix epoch 1970-01-01 was Thursday (day_of_week: 0=Thu..6=Wed -> Mon..Fri = 4,5,6,0,1).
            let dow = (now_epoch_secs / 86_400 + 4) % 7; // 0=Sun, 1=Mon..5=Fri, 6=Sat
            let is_weekday = (1..=5).contains(&dow);
            is_weekday
                && match last {
                    None => true,
                    Some(prev) => (now_epoch_secs / 86_400) > (prev / 86_400),
                }
        }
        "weekends" => {
            let dow = (now_epoch_secs / 86_400 + 4) % 7;
            let is_weekend = dow == 0 || dow == 6;
            is_weekend
                && match last {
                    None => true,
                    Some(prev) => (now_epoch_secs / 86_400) > (prev / 86_400),
                }
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Wish-List Auto-Capture Matcher
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WishlistFulfillment {
    pub rule_id: String,
    pub artist: String,
    pub title: String,
    pub source_path: String,
    pub saved_path: String,
}

fn contains_ci(haystack: &str, needle: &str) -> bool {
    let n = needle.trim();
    if n.is_empty() {
        return true;
    }
    haystack.to_ascii_lowercase().contains(&n.to_ascii_lowercase())
}

/// Evaluate wish-list rules against a captured radio track or podcast episode
/// and automatically copy matching files into `<output_dir>/Wishlist/`.
pub fn evaluate_wishlist_for_capture(
    rules: &mut [WishlistRule],
    artist: &str,
    title: &str,
    genre: &str,
    bitrate_kbps: u32,
    source_path: &Path,
    output_dir: &Path,
) -> R<Vec<WishlistFulfillment>> {
    let mut hits = Vec::new();
    let combined = format!("{artist} {title} {genre}");
    let dedup_key = format!(
        "{}|{}",
        artist.trim().to_ascii_lowercase(),
        title.trim().to_ascii_lowercase()
    );

    for rule in rules.iter_mut() {
        if !rule.enabled {
            continue;
        }
        if rule.max_captures > 0 && rule.captures_count >= rule.max_captures {
            continue;
        }
        if rule.min_bitrate_kbps > 0 && bitrate_kbps > 0 && bitrate_kbps < rule.min_bitrate_kbps {
            continue;
        }
        if rule.artist.trim().is_empty()
            && rule.title.trim().is_empty()
            && rule.genre.trim().is_empty()
            && rule.keyword.trim().is_empty()
        {
            continue;
        }
        let artist_ok = contains_ci(artist, &rule.artist) || contains_ci(title, &rule.artist);
        let title_ok = contains_ci(title, &rule.title);
        let genre_ok = contains_ci(genre, &rule.genre);
        let kw_ok = contains_ci(&combined, &rule.keyword);
        if !(artist_ok && title_ok && genre_ok && kw_ok) {
            continue;
        }
        if rule.captured_keys.contains(&dedup_key) {
            continue;
        }

        let wl_dir = output_dir.join("Wishlist");
        fs::create_dir_all(&wl_dir).map_err(|e| e.to_string())?;
        let ext = source_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("mp3");
        let label = if artist.trim().is_empty() {
            title.to_owned()
        } else {
            format!("{artist} - {title}")
        };
        let safe_name = sanitize_filename(&label, "wishlist_track");
        let dest = wl_dir.join(format!("{safe_name}.{ext}"));
        if source_path.is_file() {
            fs::copy(source_path, &dest).map_err(|e| e.to_string())?;
        }
        rule.captures_count += 1;
        rule.captured_keys.push(dedup_key.clone());
        rule.captured_files.push(dest.display().to_string());
        hits.push(WishlistFulfillment {
            rule_id: rule.id.clone(),
            artist: artist.to_owned(),
            title: title.to_owned(),
            source_path: source_path.display().to_string(),
            saved_path: dest.display().to_string(),
        });
    }
    Ok(hits)
}

// ---------------------------------------------------------------------------
// Unified Operation Entry Point (CLI / GUI / MCP / ACP / A2A)
// ---------------------------------------------------------------------------

fn default_data_dir(map: &Map<String, Value>) -> PathBuf {
    if let Some(dir) = map.get("data_dir").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
        return PathBuf::from(dir);
    }
    if let Ok(env_dir) = std::env::var("DISC_LIBRARY_DATA") {
        if !env_dir.trim().is_empty() {
            return PathBuf::from(env_dir);
        }
    }
    std::env::temp_dir().join("disc-library-broadcast")
}

fn resolve_output_dir(map: &Map<String, Value>, data_dir: &Path) -> PathBuf {
    if let Some(dir) = map
        .get("output_dir")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        return PathBuf::from(dir);
    }
    data_dir.join("BroadcastCaptures")
}

fn validate_fields(map: &Map<String, Value>) -> R<()> {
    for key in map.keys() {
        if !ALLOWED_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown broadcast_capture field {key:?}"));
        }
    }
    Ok(())
}

/// Execute one `broadcast_capture` request (radio recording, recording timers,
/// podcast RSS/Atom sync, and wish-list auto-capture).
pub fn operation(input: &Value) -> R<Value> {
    let map = input
        .as_object()
        .ok_or("broadcast_capture expects a JSON object")?;
    validate_fields(map)?;
    let action = map
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "Unsupported broadcast_capture action {action:?} (expected one of: {})",
            ACTIONS.join(", ")
        ));
    }

    let data_dir = default_data_dir(map);
    let output_dir = resolve_output_dir(map, &data_dir);
    let output_format = map
        .get("output_format")
        .and_then(Value::as_str)
        .unwrap_or("source")
        .to_owned();
    let timeout_seconds = map
        .get("timeout_seconds")
        .and_then(Value::as_u64)
        .unwrap_or(15)
        .clamp(1, 120);

    let mut store = BroadcastStore::load(&data_dir)?;

    match action {
        "status" => Ok(json!({
            "action": "status",
            "data_dir": data_dir.display().to_string(),
            "output_dir": output_dir.display().to_string(),
            "station_count": store.stations.len(),
            "timer_count": store.timers.len(),
            "podcast_count": store.podcasts.len(),
            "wishlist_count": store.wishlist.len(),
            "capabilities": [
                "internet_radio_icy_recording",
                "icy_track_splitting_and_id3_tagging",
                "parallel_multi_station_recording",
                "recording_timers_and_scheduler",
                "podcast_rss_atom_capture_and_organization",
                "wishlist_auto_capture"
            ]
        })),

        "station_add" => {
            let url = map
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("station_add requires 'url'")?;
            let _ = parse_http_url(url)?;
            let name = map
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(url)
                .to_owned();
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| slug_id(&name, "station"));
            let station = RadioStation {
                id: id.clone(),
                name,
                url: url.to_owned(),
                genre: map
                    .get("genre")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                bitrate_kbps: map.get("bitrate_kbps").and_then(Value::as_u64).unwrap_or(0) as u32,
                favorite: map.get("favorite").and_then(Value::as_bool).unwrap_or(false),
            };
            store.stations.retain(|s| s.id != id);
            store.stations.push(station.clone());
            store.save(&data_dir)?;
            Ok(json!({
                "action": "station_add",
                "station": station,
                "station_count": store.stations.len(),
            }))
        }

        "station_remove" => {
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("station_remove requires 'id'")?;
            let before = store.stations.len();
            store.stations.retain(|s| s.id != id);
            store.save(&data_dir)?;
            Ok(json!({
                "action": "station_remove",
                "id": id,
                "removed": before - store.stations.len(),
                "station_count": store.stations.len(),
            }))
        }

        "station_list" => Ok(json!({
            "action": "station_list",
            "stations": store.stations,
            "station_count": store.stations.len(),
        })),

        "radio_record" => {
            let duration_seconds = map
                .get("duration_seconds")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let max_bytes = map
                .get("max_bytes")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let max_tracks = map
                .get("max_tracks")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let split_tracks = map
                .get("split_tracks")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let write_tags = map
                .get("write_tags")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let max_parallel = map
                .get("max_parallel_stations")
                .and_then(Value::as_u64)
                .unwrap_or(4)
                .clamp(1, 32) as usize;

            let mut targets: Vec<(String, String)> = Vec::new();
            if let Some(arr) = map.get("stations").and_then(Value::as_array) {
                for entry in arr {
                    if let Some(id_or_url) = entry.as_str() {
                        if let Some(st) = store.stations.iter().find(|s| s.id == id_or_url) {
                            targets.push((st.name.clone(), st.url.clone()));
                        } else {
                            targets.push((String::new(), id_or_url.to_owned()));
                        }
                    } else if let Some(obj) = entry.as_object() {
                        let u = obj
                            .get("url")
                            .and_then(Value::as_str)
                            .ok_or("Each entry in 'stations' must include 'url'")?;
                        let n = obj.get("name").and_then(Value::as_str).unwrap_or("");
                        targets.push((n.to_owned(), u.to_owned()));
                    }
                }
            }
            if let Some(urls) = map.get("urls").and_then(Value::as_array) {
                for u in urls.iter().filter_map(Value::as_str) {
                    targets.push((String::new(), u.to_owned()));
                }
            }
            if targets.is_empty() {
                if let Some(url) = map.get("url").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                    let name = map.get("name").and_then(Value::as_str).unwrap_or("").to_owned();
                    targets.push((name, url.to_owned()));
                } else if let Some(id) = map.get("id").and_then(Value::as_str) {
                    let st = store
                        .stations
                        .iter()
                        .find(|s| s.id == id)
                        .ok_or_else(|| format!("Unknown radio station id {id:?}"))?;
                    targets.push((st.name.clone(), st.url.clone()));
                }
            }
            if targets.is_empty() {
                return Err("radio_record requires 'url', 'id', 'urls', or 'stations'".into());
            }

            let configs: Vec<RadioRecordConfig> = targets
                .into_iter()
                .map(|(station_name, url)| RadioRecordConfig {
                    url,
                    station_name,
                    output_dir: output_dir.clone(),
                    output_format: output_format.clone(),
                    duration_seconds,
                    max_bytes,
                    max_tracks,
                    split_tracks,
                    write_tags,
                    timeout_seconds,
                })
                .collect();

            let raw_results = if configs.len() == 1 {
                vec![record_radio_station(&configs[0])]
            } else {
                record_radio_stations_parallel(&configs, max_parallel)
            };

            let mut sessions = Vec::with_capacity(raw_results.len());
            let mut wishlist_hits = Vec::new();
            for res in raw_results {
                let rec = res?;
                for trk in &rec.tracks {
                    let hits = evaluate_wishlist_for_capture(
                        &mut store.wishlist,
                        &trk.artist,
                        &trk.title,
                        &trk.genre,
                        trk.bitrate_kbps,
                        Path::new(&trk.path),
                        &output_dir,
                    )?;
                    wishlist_hits.extend(hits);
                }
                sessions.push(rec);
            }
            if !wishlist_hits.is_empty() {
                store.save(&data_dir)?;
            }
            let total_tracks: usize = sessions.iter().map(|s| s.tracks.len()).sum();
            Ok(json!({
                "action": "radio_record",
                "parallel_stations": sessions.len(),
                "total_tracks": total_tracks,
                "sessions": sessions,
                "wishlist_matches": wishlist_hits,
            }))
        }

        "timer_add" => {
            let kind = map
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("radio")
                .to_ascii_lowercase();
            if !matches!(kind.as_str(), "radio" | "podcast") {
                return Err(format!("Unsupported timer kind {kind:?} (expected radio or podcast)"));
            }
            let target = map
                .get("target")
                .and_then(Value::as_str)
                .or_else(|| map.get("url").and_then(Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("timer_add requires 'target' (station/feed id or URL)")?
                .to_owned();
            let schedule = map
                .get("schedule")
                .and_then(Value::as_str)
                .unwrap_or("once")
                .to_ascii_lowercase();
            if !matches!(
                schedule.as_str(),
                "once" | "daily" | "weekly" | "weekdays" | "weekends"
            ) {
                return Err(format!(
                    "Unsupported timer schedule {schedule:?} (expected once, daily, weekly, weekdays, or weekends)"
                ));
            }
            let name = map
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(&target)
                .to_owned();
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| slug_id(&name, "timer"));
            let timer = RecordingTimer {
                id: id.clone(),
                name,
                kind,
                target,
                schedule,
                start_epoch_secs: map
                    .get("start_epoch_secs")
                    .and_then(Value::as_u64)
                    .unwrap_or_else(now_epoch_secs),
                duration_seconds: map
                    .get("duration_seconds")
                    .and_then(Value::as_u64)
                    .unwrap_or(60),
                output_dir: map
                    .get("output_dir")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                output_format,
                enabled: map.get("enabled").and_then(Value::as_bool).unwrap_or(true),
                last_run_epoch_secs: None,
                runs_completed: 0,
            };
            store.timers.retain(|t| t.id != id);
            store.timers.push(timer.clone());
            store.save(&data_dir)?;
            Ok(json!({
                "action": "timer_add",
                "timer": timer,
                "timer_count": store.timers.len(),
            }))
        }

        "timer_remove" => {
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("timer_remove requires 'id'")?;
            let before = store.timers.len();
            store.timers.retain(|t| t.id != id);
            store.save(&data_dir)?;
            Ok(json!({
                "action": "timer_remove",
                "id": id,
                "removed": before - store.timers.len(),
                "timer_count": store.timers.len(),
            }))
        }

        "timer_list" => Ok(json!({
            "action": "timer_list",
            "timers": store.timers,
            "timer_count": store.timers.len(),
        })),

        "timer_run_due" => {
            let now = map
                .get("now_epoch_secs")
                .and_then(Value::as_u64)
                .unwrap_or_else(now_epoch_secs);
            let dry_run = map.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
            let max_bytes = map.get("max_bytes").and_then(Value::as_u64).unwrap_or(0);
            let mut executed = Vec::new();
            let mut due_indices = Vec::new();
            for (idx, timer) in store.timers.iter().enumerate() {
                if timer_is_due(timer, now) {
                    due_indices.push(idx);
                }
            }
            for idx in due_indices {
                let timer_snapshot = store.timers[idx].clone();
                let timer_out_dir = if timer_snapshot.output_dir.trim().is_empty() {
                    output_dir.clone()
                } else {
                    PathBuf::from(&timer_snapshot.output_dir)
                };
                if dry_run {
                    executed.push(json!({
                        "timer_id": timer_snapshot.id,
                        "kind": timer_snapshot.kind,
                        "target": timer_snapshot.target,
                        "dry_run": true,
                    }));
                    continue;
                }
                match timer_snapshot.kind.as_str() {
                    "radio" => {
                        let url = store
                            .stations
                            .iter()
                            .find(|s| s.id == timer_snapshot.target)
                            .map(|s| s.url.clone())
                            .unwrap_or_else(|| timer_snapshot.target.clone());
                        let cfg = RadioRecordConfig {
                            url,
                            station_name: timer_snapshot.name.clone(),
                            output_dir: timer_out_dir.clone(),
                            output_format: timer_snapshot.output_format.clone(),
                            duration_seconds: timer_snapshot.duration_seconds,
                            max_bytes,
                            max_tracks: 0,
                            split_tracks: true,
                            write_tags: true,
                            timeout_seconds,
                        };
                        let rec = record_radio_station(&cfg)?;
                        for trk in &rec.tracks {
                            let _ = evaluate_wishlist_for_capture(
                                &mut store.wishlist,
                                &trk.artist,
                                &trk.title,
                                &trk.genre,
                                trk.bitrate_kbps,
                                Path::new(&trk.path),
                                &timer_out_dir,
                            )?;
                        }
                        executed.push(json!({
                            "timer_id": timer_snapshot.id,
                            "kind": "radio",
                            "tracks_recorded": rec.tracks.len(),
                            "bytes": rec.total_audio_bytes,
                        }));
                    }
                    "podcast" => {
                        let sub_idx = store
                            .podcasts
                            .iter()
                            .position(|p| p.id == timer_snapshot.target || p.feed_url == timer_snapshot.target);
                        let downloaded = if let Some(si) = sub_idx {
                            sync_podcast_subscription(
                                &mut store.podcasts[si],
                                &timer_out_dir,
                                &timer_snapshot.output_format,
                                10,
                                Duration::from_secs(timeout_seconds),
                            )?
                        } else {
                            let mut adhoc = PodcastSubscription {
                                id: timer_snapshot.id.clone(),
                                name: timer_snapshot.name.clone(),
                                feed_url: timer_snapshot.target.clone(),
                                output_dir: timer_out_dir.display().to_string(),
                                downloaded_guids: Vec::new(),
                            };
                            sync_podcast_subscription(
                                &mut adhoc,
                                &timer_out_dir,
                                &timer_snapshot.output_format,
                                10,
                                Duration::from_secs(timeout_seconds),
                            )?
                        };
                        executed.push(json!({
                            "timer_id": timer_snapshot.id,
                            "kind": "podcast",
                            "episodes_downloaded": downloaded.len(),
                        }));
                    }
                    _ => {}
                }
                let t = &mut store.timers[idx];
                t.last_run_epoch_secs = Some(now);
                t.runs_completed += 1;
                if t.schedule == "once" {
                    t.enabled = false;
                }
            }
            if !dry_run && !executed.is_empty() {
                store.save(&data_dir)?;
            }
            Ok(json!({
                "action": "timer_run_due",
                "now_epoch_secs": now,
                "dry_run": dry_run,
                "executed_count": executed.len(),
                "executed": executed,
            }))
        }

        "podcast_subscribe" => {
            let feed_url = map
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("podcast_subscribe requires 'url'")?;
            let _ = parse_http_url(feed_url)?;
            let name = map
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| slug_id(if name.is_empty() { feed_url } else { &name }, "podcast"));
            let sub = PodcastSubscription {
                id: id.clone(),
                name,
                feed_url: feed_url.to_owned(),
                output_dir: map
                    .get("output_dir")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                downloaded_guids: Vec::new(),
            };
            store.podcasts.retain(|p| p.id != id);
            store.podcasts.push(sub.clone());
            store.save(&data_dir)?;
            Ok(json!({
                "action": "podcast_subscribe",
                "subscription": sub,
                "podcast_count": store.podcasts.len(),
            }))
        }

        "podcast_unsubscribe" => {
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("podcast_unsubscribe requires 'id'")?;
            let before = store.podcasts.len();
            store.podcasts.retain(|p| p.id != id);
            store.save(&data_dir)?;
            Ok(json!({
                "action": "podcast_unsubscribe",
                "id": id,
                "removed": before - store.podcasts.len(),
                "podcast_count": store.podcasts.len(),
            }))
        }

        "podcast_list" => Ok(json!({
            "action": "podcast_list",
            "subscriptions": store.podcasts,
            "podcast_count": store.podcasts.len(),
        })),

        "podcast_sync" => {
            let max_episodes = map
                .get("max_episodes")
                .and_then(Value::as_u64)
                .unwrap_or(10) as usize;
            let timeout = Duration::from_secs(timeout_seconds);
            let mut all_downloaded = Vec::new();
            let mut wishlist_hits = Vec::new();

            if let Some(url) = map
                .get("url")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                let mut adhoc = PodcastSubscription {
                    id: slug_id(url, "podcast"),
                    name: map.get("name").and_then(Value::as_str).unwrap_or("").to_owned(),
                    feed_url: url.to_owned(),
                    output_dir: output_dir.display().to_string(),
                    downloaded_guids: Vec::new(),
                };
                let eps = sync_podcast_subscription(
                    &mut adhoc,
                    &output_dir,
                    &output_format,
                    max_episodes,
                    timeout,
                )?;
                for ep in &eps {
                    wishlist_hits.extend(evaluate_wishlist_for_capture(
                        &mut store.wishlist,
                        &ep.show,
                        &ep.title,
                        "podcast",
                        0,
                        Path::new(&ep.path),
                        &output_dir,
                    )?);
                }
                all_downloaded.extend(eps);
            } else {
                let filter_id = map.get("id").and_then(Value::as_str);
                for sub in &mut store.podcasts {
                    if let Some(want) = filter_id {
                        if sub.id != want {
                            continue;
                        }
                    }
                    let eps = sync_podcast_subscription(
                        sub,
                        &output_dir,
                        &output_format,
                        max_episodes,
                        timeout,
                    )?;
                    for ep in &eps {
                        wishlist_hits.extend(evaluate_wishlist_for_capture(
                            &mut store.wishlist,
                            &ep.show,
                            &ep.title,
                            "podcast",
                            0,
                            Path::new(&ep.path),
                            &output_dir,
                        )?);
                    }
                    all_downloaded.extend(eps);
                }
            }
            store.save(&data_dir)?;
            Ok(json!({
                "action": "podcast_sync",
                "episodes_downloaded": all_downloaded.len(),
                "episodes": all_downloaded,
                "wishlist_matches": wishlist_hits,
            }))
        }

        "wishlist_add" => {
            let artist = map
                .get("artist")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let title = map
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let genre = map
                .get("genre")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let keyword = map
                .get("keyword")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            if artist.is_empty() && title.is_empty() && genre.is_empty() && keyword.is_empty() {
                return Err("wishlist_add requires at least one of 'artist', 'title', 'genre', or 'keyword'".into());
            }
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| slug_id(&format!("{artist}-{title}-{keyword}"), "wish"));
            let rule = WishlistRule {
                id: id.clone(),
                artist,
                title,
                genre,
                keyword,
                min_bitrate_kbps: map
                    .get("min_bitrate_kbps")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32,
                output_format,
                max_captures: map
                    .get("max_captures")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32,
                captures_count: 0,
                enabled: map.get("enabled").and_then(Value::as_bool).unwrap_or(true),
                captured_keys: Vec::new(),
                captured_files: Vec::new(),
            };
            store.wishlist.retain(|r| r.id != id);
            store.wishlist.push(rule.clone());
            store.save(&data_dir)?;
            Ok(json!({
                "action": "wishlist_add",
                "rule": rule,
                "wishlist_count": store.wishlist.len(),
            }))
        }

        "wishlist_remove" => {
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("wishlist_remove requires 'id'")?;
            let before = store.wishlist.len();
            store.wishlist.retain(|r| r.id != id);
            store.save(&data_dir)?;
            Ok(json!({
                "action": "wishlist_remove",
                "id": id,
                "removed": before - store.wishlist.len(),
                "wishlist_count": store.wishlist.len(),
            }))
        }

        "wishlist_list" => Ok(json!({
            "action": "wishlist_list",
            "rules": store.wishlist,
            "wishlist_count": store.wishlist.len(),
        })),

        "wishlist_match" => {
            let artist = map.get("artist").and_then(Value::as_str).unwrap_or("");
            let title = map.get("title").and_then(Value::as_str).unwrap_or("");
            let genre = map.get("genre").and_then(Value::as_str).unwrap_or("");
            let bitrate_kbps = map.get("bitrate_kbps").and_then(Value::as_u64).unwrap_or(0) as u32;
            let source_path = map
                .get("target")
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .unwrap_or_default();
            let hits = evaluate_wishlist_for_capture(
                &mut store.wishlist,
                artist,
                title,
                genre,
                bitrate_kbps,
                &source_path,
                &output_dir,
            )?;
            if !hits.is_empty() {
                store.save(&data_dir)?;
            }
            Ok(json!({
                "action": "wishlist_match",
                "matched": hits.len(),
                "matches": hits,
            }))
        }

        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "disc-broadcast-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn build_icy_payload(metaint: usize, segments: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(title, audio) in segments {
            let mut offset = 0usize;
            let mut title_sent = false;
            while offset < audio.len() {
                let take = (audio.len() - offset).min(metaint);
                out.extend_from_slice(&audio[offset..offset + take]);
                offset += take;
                if take == metaint {
                    if !title_sent {
                        let meta_str = format!("StreamTitle='{title}';");
                        let blocks = meta_str.len().div_ceil(16).max(1);
                        out.push(blocks as u8);
                        out.extend_from_slice(meta_str.as_bytes());
                        out.resize(out.len() + (blocks * 16 - meta_str.len()), 0);
                        title_sent = true;
                    } else {
                        out.push(0);
                    }
                }
            }
        }
        out
    }

    fn spawn_icy_radio_server(station_name: &str, genre: &str, bitrate: u32, metaint: usize, body: Vec<u8>) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let name = station_name.to_owned();
        let gen = genre.to_owned();
        let handle = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req = [0u8; 1024];
                let _ = stream.read(&mut req);
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: {name}\r\nicy-genre: {gen}\r\nicy-br: {bitrate}\r\nicy-metaint: {metaint}\r\nConnection: close\r\n\r\n"
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&body);
                let _ = stream.flush();
            }
        });
        (format!("http://127.0.0.1:{port}/live.mp3"), handle)
    }

    #[test]
    fn icy_demuxer_splits_audio_and_titles_across_arbitrary_chunk_boundaries() {
        let metaint = 32;
        let track1 = vec![0xAAu8; 64];
        let track2 = vec![0xBBu8; 64];
        let stream = build_icy_payload(
            metaint,
            &[("Alpha - Song One", &track1), ("Beta - Song Two", &track2)],
        );
        let mut demux = IcyStreamDemuxer::new(metaint);
        let mut audio = Vec::new();
        let mut titles = Vec::new();
        // Feed 7-byte odd chunks to stress cross-boundary state transitions!
        for chunk in stream.chunks(7) {
            for ev in demux.push(chunk) {
                match ev {
                    IcyEvent::Audio(b) => audio.extend_from_slice(&b),
                    IcyEvent::StreamTitle(t) => titles.push(t),
                }
            }
        }
        assert_eq!(audio.len(), 128);
        assert!(audio[..64].iter().all(|&b| b == 0xAA));
        assert!(audio[64..].iter().all(|&b| b == 0xBB));
        assert_eq!(titles, vec!["Alpha - Song One", "Beta - Song Two"]);
    }

    #[test]
    fn radio_parallel_multi_station_recording_splits_tags_and_fulfills_wishlist() {
        let dir = temp_dir("radio-parallel");
        let data_dir = dir.join("data");
        let out_dir = dir.join("out");

        let body1 = build_icy_payload(
            64,
            &[
                ("Neon Horizon - Midnight Drive", &[0x11u8; 128]),
                ("Glass Waves - Harbor Lights", &[0x22u8; 128]),
            ],
        );
        let body2 = build_icy_payload(
            64,
            &[
                ("Velvet Echo - City Rain", &[0x33u8; 128]),
                ("Solar Drift - Dawn Chorus", &[0x44u8; 128]),
            ],
        );
        let (url1, h1) = spawn_icy_radio_server("Synth FM", "Electronic", 192, 64, body1);
        let (url2, h2) = spawn_icy_radio_server("Ambient Radio", "Ambient", 256, 64, body2);

        // Register a wish-list rule for Neon Horizon at >= 128 kbps.
        let wl = operation(&json!({
            "action": "wishlist_add",
            "data_dir": data_dir,
            "artist": "Neon Horizon",
            "min_bitrate_kbps": 128,
            "max_captures": 2
        }))
        .unwrap();
        assert_eq!(wl["wishlist_count"], 1);

        // Record both stations simultaneously in parallel!
        let rec = operation(&json!({
            "action": "radio_record",
            "data_dir": data_dir,
            "output_dir": out_dir,
            "stations": [
                {"name": "Synth FM", "url": url1},
                {"name": "Ambient Radio", "url": url2}
            ],
            "split_tracks": true,
            "write_tags": true,
            "max_parallel_stations": 2
        }))
        .unwrap();
        h1.join().unwrap();
        h2.join().unwrap();

        assert_eq!(rec["parallel_stations"], 2);
        assert!(rec["total_tracks"].as_u64().unwrap() >= 4);
        assert_eq!(rec["wishlist_matches"].as_array().unwrap().len(), 1);
        let saved_wl = PathBuf::from(rec["wishlist_matches"][0]["saved_path"].as_str().unwrap());
        assert!(saved_wl.is_file(), "wish-list match file must exist on disk");
        let wl_bytes = fs::read(&saved_wl).unwrap();
        assert_eq!(&wl_bytes[0..3], b"ID3", "MP3 track must carry ID3v2.3 tags");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn podcast_rss_sync_organizes_deduplicates_and_timer_executes_due_schedule() {
        let dir = temp_dir("podcast-timer");
        let data_dir = dir.join("data");
        let out_dir = dir.join("out");

        // Local loopback HTTP server serving an RSS 2.0 podcast feed + 2 episode MP3 payloads.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let base = format!("http://127.0.0.1:{port}");
        let feed_xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>Signal &amp; Craft</title>
    <item>
      <title>Episode 01: Analog Mastering</title>
      <guid>ep-01</guid>
      <pubDate>Mon, 26 Dec 2026 10:00:00 GMT</pubDate>
      <enclosure url="{base}/ep1.mp3" type="audio/mpeg" length="16"/>
    </item>
    <item>
      <title>Episode 02: Tape Calibration</title>
      <guid>ep-02</guid>
      <pubDate>Tue, 27 Dec 2026 10:00:00 GMT</pubDate>
      <enclosure url="{base}/ep2.mp3" type="audio/mpeg" length="16"/>
    </item>
  </channel>
</rss>"#
        );
        let server = thread::spawn(move || {
            // Serve 4 HTTP requests: sync #1 (feed + ep1 + ep2) and timer run #2 (feed only -> deduped!)
            for _ in 0..4 {
                if let Ok((mut stream, _)) = listener.accept() {
                    let mut buf = [0u8; 1024];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req.split_whitespace().nth(1).unwrap_or("/");
                    let (ct, body): (&str, Vec<u8>) = match path {
                        "/feed.xml" => ("application/rss+xml", feed_xml.as_bytes().to_vec()),
                        "/ep1.mp3" => ("audio/mpeg", vec![0xFF, 0xFB, 0x90, 0x00, 1, 2, 3, 4]),
                        "/ep2.mp3" => ("audio/mpeg", vec![0xFF, 0xFB, 0x90, 0x00, 5, 6, 7, 8]),
                        _ => ("text/plain", b"not found".to_vec()),
                    };
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(&body);
                }
            }
        });

        // Subscribe to podcast feed.
        let sub = operation(&json!({
            "action": "podcast_subscribe",
            "data_dir": data_dir,
            "id": "signal-craft",
            "name": "Signal & Craft",
            "url": format!("{base}/feed.xml")
        }))
        .unwrap();
        assert_eq!(sub["podcast_count"], 1);

        // Add a one-shot timer scheduled at t = 1_700_000_000.
        let tadd = operation(&json!({
            "action": "timer_add",
            "data_dir": data_dir,
            "id": "sync-signal",
            "name": "Daily Signal Sync",
            "kind": "podcast",
            "target": "signal-craft",
            "schedule": "once",
            "start_epoch_secs": 1_700_000_000u64,
            "output_dir": out_dir
        }))
        .unwrap();
        assert_eq!(tadd["timer_count"], 1);

        // Before start time, timer must not fire.
        let early = operation(&json!({
            "action": "timer_run_due",
            "data_dir": data_dir,
            "now_epoch_secs": 1_699_999_999u64
        }))
        .unwrap();
        assert_eq!(early["executed_count"], 0);

        // At start time, timer executes and downloads both episodes organized under Podcasts/Signal & Craft/!
        let due = operation(&json!({
            "action": "timer_run_due",
            "data_dir": data_dir,
            "output_dir": out_dir,
            "now_epoch_secs": 1_700_000_010u64
        }))
        .unwrap();
        assert_eq!(due["executed_count"], 1);
        assert_eq!(due["executed"][0]["episodes_downloaded"], 2);

        let ep1 = out_dir
            .join("Podcasts")
            .join("Signal & Craft")
            .join("2026-12-26 - Episode 01 Analog Mastering.mp3");
        let ep2 = out_dir
            .join("Podcasts")
            .join("Signal & Craft")
            .join("2026-12-27 - Episode 02 Tape Calibration.mp3");
        assert!(ep1.is_file(), "episode 1 must be organized at {}", ep1.display());
        assert!(ep2.is_file(), "episode 2 must be organized at {}", ep2.display());

        // Subsequent manual sync deduplicates already-downloaded GUIDs (0 new downloads).
        let resync = operation(&json!({
            "action": "podcast_sync",
            "data_dir": data_dir,
            "output_dir": out_dir,
            "id": "signal-craft"
        }))
        .unwrap();
        assert_eq!(resync["episodes_downloaded"], 0);
        server.join().unwrap();

        let _ = fs::remove_dir_all(&dir);
    }
}
