//! Internet radio capture, parallel multi-station recording, ICY metadata song
//! splitting, RSS/Atom podcast feed subscriptions & automatic episode download,
//! and capture scheduling.
//!
//! Built 100% in safe Rust with zero external executables and zero third-party
//! libraries beyond the OS TLS transport in `disc-os-ffi`. All audio metadata
//! written to saved radio tracks and podcast episodes is strictly playback-only
//! (title, artist, show/station album, genre) with zero provenance markers.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub type R<T> = Result<T, String>;

const STATIONS_FILE: &str = "radio_stations.json";
const PODCASTS_FILE: &str = "podcast_subscriptions.json";
const PODCAST_HISTORY_FILE: &str = "podcast_history.json";
const SCHEDULES_FILE: &str = "capture_schedules.json";
const MAX_REDIRECTS: usize = 5;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const READ_TIMEOUT: Duration = Duration::from_secs(10);

// ---------------------------------------------------------------------------
// Data models & persistence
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
    #[serde(default = "default_true")]
    pub auto_split_songs: bool,
    #[serde(default = "default_min_song_seconds")]
    pub min_song_seconds: u64,
    #[serde(default)]
    pub output_dir: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SavedRadioTrack {
    pub path: String,
    pub artist: String,
    pub title: String,
    pub station: String,
    pub bytes: u64,
    pub tagged: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RadioRecordingReceipt {
    pub station_id: String,
    pub station_name: String,
    pub url: String,
    pub content_type: String,
    pub metaint: usize,
    pub bytes_received: u64,
    pub songs_saved: Vec<SavedRadioTrack>,
    pub active: bool,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastSubscription {
    pub id: String,
    pub name: String,
    pub feed_url: String,
    #[serde(default = "default_true")]
    pub auto_download: bool,
    #[serde(default = "default_max_episodes")]
    pub max_episodes_per_sync: usize,
    #[serde(default)]
    pub output_dir: Option<String>,
    #[serde(default)]
    pub last_synced_epoch_secs: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastEpisode {
    pub guid: String,
    pub title: String,
    pub enclosure_url: String,
    pub mime_type: String,
    pub pub_date: String,
    pub duration: String,
    pub length_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParsedPodcastFeed {
    pub show_title: String,
    pub description: String,
    pub episodes: Vec<PodcastEpisode>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct DownloadedEpisode {
    pub subscription_id: String,
    pub show_title: String,
    pub guid: String,
    pub title: String,
    pub path: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastHistory {
    pub downloaded_guids: BTreeSet<String>,
    pub episodes: Vec<DownloadedEpisode>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastSyncReceipt {
    pub subscription_id: String,
    pub show_title: String,
    pub feed_url: String,
    pub total_feed_episodes: usize,
    pub downloaded: Vec<DownloadedEpisode>,
    pub skipped_existing: usize,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ScheduleTargetKind {
    Radio,
    PodcastSync,
    StreamCapture,
}

impl ScheduleTargetKind {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "radio" | "station" => Some(Self::Radio),
            "podcast" | "podcast_sync" => Some(Self::PodcastSync),
            "stream" | "stream_capture" | "capture" => Some(Self::StreamCapture),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", content = "minutes", rename_all = "snake_case")]
pub enum ScheduleRecurrence {
    Once,
    Daily,
    Weekly,
    IntervalMinutes(u64),
}

impl ScheduleRecurrence {
    pub fn parse(kind: &str, interval_minutes: Option<u64>) -> R<Self> {
        match kind.trim().to_ascii_lowercase().as_str() {
            "" | "once" => Ok(Self::Once),
            "daily" => Ok(Self::Daily),
            "weekly" => Ok(Self::Weekly),
            "interval" | "interval_minutes" => {
                let mins = interval_minutes.unwrap_or(60).max(1);
                Ok(Self::IntervalMinutes(mins))
            }
            other => Err(format!(
                "Unsupported schedule recurrence {other:?} (expected once, daily, weekly, or interval)"
            )),
        }
    }

    pub fn advance(self, from_epoch_secs: u64) -> Option<u64> {
        match self {
            Self::Once => None,
            Self::Daily => Some(from_epoch_secs.saturating_add(86_400)),
            Self::Weekly => Some(from_epoch_secs.saturating_add(604_800)),
            Self::IntervalMinutes(m) => Some(from_epoch_secs.saturating_add(m.max(1) * 60)),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CaptureSchedule {
    pub id: String,
    pub name: String,
    pub target_kind: ScheduleTargetKind,
    pub target: String,
    pub recurrence: ScheduleRecurrence,
    pub next_run_epoch_secs: u64,
    #[serde(default = "default_schedule_duration")]
    pub duration_seconds: u64,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub output_dir: Option<String>,
    #[serde(default)]
    pub last_run_epoch_secs: Option<u64>,
    #[serde(default)]
    pub run_count: u64,
    #[serde(default)]
    pub last_status: Option<String>,
}

fn default_true() -> bool {
    true
}
fn default_min_song_seconds() -> u64 {
    15
}
fn default_max_episodes() -> usize {
    5
}
fn default_schedule_duration() -> u64 {
    60
}

pub fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn load_json_or_default<T: for<'de> Deserialize<'de> + Default>(path: &Path) -> R<T> {
    if !path.exists() {
        return Ok(T::default());
    }
    let text = fs::read_to_string(path).map_err(|e| format!("Read {}: {e}", path.display()))?;
    if text.trim().is_empty() {
        return Ok(T::default());
    }
    serde_json::from_str(&text).map_err(|e| format!("Parse {}: {e}", path.display()))
}

fn save_json_atomic<T: Serialize>(path: &Path, data: &T) -> R<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Create {}: {e}", parent.display()))?;
    }
    let text = serde_json::to_string_pretty(data).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, text).map_err(|e| format!("Write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("Commit {}: {e}", path.display()))
}

pub fn load_stations(root: &Path) -> R<Vec<RadioStation>> {
    load_json_or_default(&root.join(STATIONS_FILE))
}

pub fn save_stations(root: &Path, stations: &[RadioStation]) -> R<()> {
    save_json_atomic(&root.join(STATIONS_FILE), &stations)
}

pub fn load_subscriptions(root: &Path) -> R<Vec<PodcastSubscription>> {
    load_json_or_default(&root.join(PODCASTS_FILE))
}

pub fn save_subscriptions(root: &Path, subs: &[PodcastSubscription]) -> R<()> {
    save_json_atomic(&root.join(PODCASTS_FILE), &subs)
}

pub fn load_podcast_history(root: &Path) -> R<PodcastHistory> {
    load_json_or_default(&root.join(PODCAST_HISTORY_FILE))
}

pub fn save_podcast_history(root: &Path, hist: &PodcastHistory) -> R<()> {
    save_json_atomic(&root.join(PODCAST_HISTORY_FILE), hist)
}

pub fn load_schedules(root: &Path) -> R<Vec<CaptureSchedule>> {
    load_json_or_default(&root.join(SCHEDULES_FILE))
}

pub fn save_schedules(root: &Path, schedules: &[CaptureSchedule]) -> R<()> {
    save_json_atomic(&root.join(SCHEDULES_FILE), &schedules)
}

pub fn sanitize_filename(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.trim().chars() {
        if matches!(ch, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || ch.is_control() {
            out.push('_');
        } else {
            out.push(ch);
        }
    }
    let trimmed = out.trim().trim_matches('.').trim();
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.chars().take(120).collect()
    }
}

fn unique_path(dir: &Path, stem: &str, ext: &str) -> PathBuf {
    let clean_stem = sanitize_filename(stem, "track");
    let first = dir.join(format!("{clean_stem}.{ext}"));
    if !first.exists() {
        return first;
    }
    for n in 2..=9_999u32 {
        let candidate = dir.join(format!("{clean_stem} ({n}).{ext}"));
        if !candidate.exists() {
            return candidate;
        }
    }
    dir.join(format!("{clean_stem}_{}.{ext}", now_epoch_secs()))
}

// ---------------------------------------------------------------------------
// Pure-Rust HTTP / HTTPS Stream Transport (zero external binaries)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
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
        return Err(format!(
            "Unsupported stream or feed URL {raw:?} (expected http:// or https://)"
        ));
    };
    let (authority, path_part) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err(format!("URL {raw:?} carries no host"));
    }
    let default_port = if https { 443 } else { 80 };
    let (host, port) = if let Some(bracket_end) = authority.strip_prefix('[').and_then(|s| s.find(']')) {
        let h = &authority[1..=bracket_end];
        let after = &authority[bracket_end + 2..];
        let p = if let Some(ps) = after.strip_prefix(':') {
            ps.parse::<u16>()
                .map_err(|_| format!("Invalid port in URL {raw:?}"))?
        } else {
            default_port
        };
        (h.to_owned(), p)
    } else if let Some((h, ps)) = authority.rsplit_once(':') {
        let p = ps
            .parse::<u16>()
            .map_err(|_| format!("Invalid port in URL {raw:?}"))?;
        (h.to_owned(), p)
    } else {
        (authority.to_owned(), default_port)
    };
    Ok(ParsedUrl {
        https,
        host,
        port,
        path: if path_part.is_empty() {
            "/".into()
        } else {
            path_part.to_owned()
        },
    })
}

enum NetStream {
    Plain(TcpStream),
    Tls(disc_os_ffi::tls_http::TlsStream),
}

impl Read for NetStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for NetStream {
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

struct OpenedHttpResponse {
    final_url: String,
    status: u16,
    headers: BTreeMap<String, String>,
    initial_body: Vec<u8>,
    stream: NetStream,
}

fn open_http_response(url: &str, extra_headers: &[(&str, &str)]) -> R<OpenedHttpResponse> {
    let mut current_url = url.trim().to_owned();
    for _ in 0..=MAX_REDIRECTS {
        let parsed = parse_http_url(&current_url)?;
        let mut stream = if parsed.https {
            NetStream::Tls(disc_os_ffi::tls_http::TlsStream::connect(
                &parsed.host,
                parsed.port,
                CONNECT_TIMEOUT,
                false,
            )?)
        } else {
            let addr = (parsed.host.as_str(), parsed.port)
                .to_socket_addrs()
                .map_err(|e| format!("Resolve {}:{}: {e}", parsed.host, parsed.port))?
                .next()
                .ok_or_else(|| format!("No address for {}:{}", parsed.host, parsed.port))?;
            let tcp = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT)
                .map_err(|e| format!("Connect {current_url}: {e}"))?;
            let _ = tcp.set_read_timeout(Some(READ_TIMEOUT));
            let _ = tcp.set_write_timeout(Some(CONNECT_TIMEOUT));
            NetStream::Plain(tcp)
        };

        let host_hdr = if (parsed.https && parsed.port == 443)
            || (!parsed.https && parsed.port == 80)
        {
            parsed.host.clone()
        } else {
            format!("{}:{}", parsed.host, parsed.port)
        };
        let mut req = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: DiscLibrary-AudioStream/1.0\r\nAccept: */*\r\nConnection: close\r\n",
            parsed.path, host_hdr
        );
        for (k, v) in extra_headers {
            req.push_str(k);
            req.push_str(": ");
            req.push_str(v);
            req.push_str("\r\n");
        }
        req.push_str("\r\n");
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("Send HTTP request to {current_url}: {e}"))?;

        let mut header_buf = Vec::with_capacity(4096);
        let mut chunk = [0u8; 2048];
        let header_end = loop {
            if let Some(pos) = find_header_end(&header_buf) {
                break pos;
            }
            if header_buf.len() > 65_536 {
                return Err(format!("Response headers too large from {current_url}"));
            }
            let n = stream
                .read(&mut chunk)
                .map_err(|e| format!("Read HTTP headers from {current_url}: {e}"))?;
            if n == 0 {
                return Err(format!("Unexpected EOF reading headers from {current_url}"));
            }
            header_buf.extend_from_slice(&chunk[..n]);
        };

        let (head_bytes, sep_len) = header_end;
        let head_text = String::from_utf8_lossy(&header_buf[..head_bytes]);
        let initial_body = header_buf[head_bytes + sep_len..].to_vec();

        let mut lines = head_text.lines();
        let status_line = lines
            .next()
            .ok_or_else(|| format!("Missing HTTP status line from {current_url}"))?;
        let status = parse_status_code(status_line)
            .ok_or_else(|| format!("Invalid HTTP/ICY status line {status_line:?}"))?;

        let mut headers = BTreeMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
            }
        }

        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            if let Some(loc) = headers.get("location") {
                current_url = resolve_redirect_url(&parsed, loc);
                continue;
            }
        }
        return Ok(OpenedHttpResponse {
            final_url: current_url,
            status,
            headers,
            initial_body,
            stream,
        });
    }
    Err(format!("Too many HTTP redirects fetching {url}"))
}

fn find_header_end(buf: &[u8]) -> Option<(usize, usize)> {
    for i in 0..buf.len().saturating_sub(3) {
        if &buf[i..i + 4] == b"\r\n\r\n" {
            return Some((i, 4));
        }
    }
    for i in 0..buf.len().saturating_sub(1) {
        if &buf[i..i + 2] == b"\n\n" {
            return Some((i, 2));
        }
    }
    None
}

fn parse_status_code(status_line: &str) -> Option<u16> {
    let mut parts = status_line.split_whitespace();
    let _proto = parts.next()?; // HTTP/1.1, HTTP/1.0, or ICY
    parts.next()?.parse::<u16>().ok()
}

fn resolve_redirect_url(base: &ParsedUrl, location: &str) -> String {
    let loc = location.trim();
    if loc.starts_with("http://") || loc.starts_with("https://") {
        return loc.to_owned();
    }
    let scheme = if base.https { "https" } else { "http" };
    let port_part = if (base.https && base.port == 443) || (!base.https && base.port == 80) {
        String::new()
    } else {
        format!(":{}", base.port)
    };
    if loc.starts_with('/') {
        format!("{scheme}://{}{port_part}{loc}", base.host)
    } else {
        format!("{scheme}://{}{port_part}/{loc}", base.host)
    }
}

fn fetch_url_bytes(url: &str, max_bytes: usize) -> R<(String, Vec<u8>)> {
    let mut resp = open_http_response(url, &[])?;
    if !(200..300).contains(&resp.status) {
        return Err(format!("HTTP {} fetching {}", resp.status, resp.final_url));
    }
    let is_chunked = resp
        .headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let content_type = resp
        .headers
        .get("content-type")
        .cloned()
        .unwrap_or_default();
    let mut raw = resp.initial_body;
    let mut buf = [0u8; 8192];
    loop {
        if raw.len() > max_bytes {
            return Err(format!(
                "Response from {} exceeded limit of {max_bytes} bytes",
                resp.final_url
            ));
        }
        match resp.stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                break;
            }
            Err(e) => return Err(format!("Read body from {}: {e}", resp.final_url)),
        }
    }
    let body = if is_chunked {
        decode_http_chunked(&raw)?
    } else {
        raw
    };
    Ok((content_type, body))
}

fn decode_http_chunked(raw: &[u8]) -> R<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(crlf) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = String::from_utf8_lossy(&raw[pos..pos + crlf]);
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("Invalid HTTP chunk size {size_hex:?}"))?;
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
// ICY Shoutcast / Icecast Metadata Demuxer & Playback-Only ID3v2.3 Tagging
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IcyTrackMeta {
    pub raw_title: String,
    pub artist: String,
    pub title: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IcyEvent {
    Audio(Vec<u8>),
    Metadata(IcyTrackMeta),
}

enum IcyState {
    Audio { remaining: usize },
    MetaLen,
    MetaBody { remaining: usize, buf: Vec<u8> },
}

/// Exact byte-accurate ICY (`icy-metaint`) stream demuxer that splits audio
/// payload bytes from length-prefixed Shoutcast/Icecast metadata blocks even
/// across arbitrary TCP packet boundaries.
pub struct IcyDemuxer {
    metaint: usize,
    state: IcyState,
}

impl IcyDemuxer {
    pub fn new(metaint: usize) -> Self {
        Self {
            metaint,
            state: IcyState::Audio { remaining: metaint },
        }
    }

    pub fn push(&mut self, bytes: &[u8]) -> Vec<IcyEvent> {
        if self.metaint == 0 {
            return if bytes.is_empty() {
                Vec::new()
            } else {
                vec![IcyEvent::Audio(bytes.to_vec())]
            };
        }
        let mut events = Vec::new();
        let mut audio_accum = Vec::new();
        let mut i = 0usize;
        while i < bytes.len() {
            match &mut self.state {
                IcyState::Audio { remaining } => {
                    let take = (*remaining).min(bytes.len() - i);
                    audio_accum.extend_from_slice(&bytes[i..i + take]);
                    i += take;
                    *remaining -= take;
                    if *remaining == 0 {
                        if !audio_accum.is_empty() {
                            events.push(IcyEvent::Audio(std::mem::take(&mut audio_accum)));
                        }
                        self.state = IcyState::MetaLen;
                    }
                }
                IcyState::MetaLen => {
                    let meta_len = usize::from(bytes[i]) * 16;
                    i += 1;
                    if meta_len == 0 {
                        self.state = IcyState::Audio {
                            remaining: self.metaint,
                        };
                    } else {
                        self.state = IcyState::MetaBody {
                            remaining: meta_len,
                            buf: Vec::with_capacity(meta_len),
                        };
                    }
                }
                IcyState::MetaBody { remaining, buf } => {
                    let take = (*remaining).min(bytes.len() - i);
                    buf.extend_from_slice(&bytes[i..i + take]);
                    i += take;
                    *remaining -= take;
                    if *remaining == 0 {
                        let raw_meta = std::mem::take(buf);
                        if let Some(meta) = parse_icy_metadata_block(&raw_meta) {
                            events.push(IcyEvent::Metadata(meta));
                        }
                        self.state = IcyState::Audio {
                            remaining: self.metaint,
                        };
                    }
                }
            }
        }
        if !audio_accum.is_empty() {
            events.push(IcyEvent::Audio(audio_accum));
        }
        events
    }
}

/// Parse an ICY metadata block such as `StreamTitle='Artist - Song Title';StreamUrl='';`.
pub fn parse_icy_metadata_block(raw: &[u8]) -> Option<IcyTrackMeta> {
    let trimmed = raw
        .iter()
        .take_while(|&&b| b != 0)
        .copied()
        .collect::<Vec<u8>>();
    let text = String::from_utf8_lossy(&trimmed);
    let key_pos = text.find("StreamTitle=")?;
    let after = &text[key_pos + "StreamTitle=".len()..];
    let raw_title = if let Some(quoted) = after.strip_prefix('\'') {
        if let Some(end) = quoted.find("';") {
            quoted[..end].trim()
        } else if let Some(end) = quoted.rfind('\'') {
            quoted[..end].trim()
        } else {
            quoted.trim()
        }
    } else if let Some(end) = after.find(';') {
        after[..end].trim()
    } else {
        after.trim()
    };
    if raw_title.is_empty() {
        return None;
    }
    let (artist, title) = if let Some((a, t)) = raw_title.split_once(" - ") {
        (a.trim().to_owned(), t.trim().to_owned())
    } else {
        (String::new(), raw_title.to_owned())
    };
    Some(IcyTrackMeta {
        raw_title: raw_title.to_owned(),
        artist,
        title,
    })
}

/// Build a strictly playback-only ID3v2.3 header (`TIT2`, `TPE1`, `TALB`,
/// `TCON`). Writes zero encoder/software/provenance frames.
pub fn build_playback_only_id3v23(
    title: &str,
    artist: &str,
    album: &str,
    genre: &str,
) -> Vec<u8> {
    let mut frames = Vec::new();
    let push_text_frame = |out: &mut Vec<u8>, id: &[u8; 4], text: &str| {
        let t = text.trim();
        if t.is_empty() {
            return;
        }
        // Encoding byte 0x03 (UTF-8) / 0x00 (ISO-8859-1) — use UTF-16LE with BOM (0x01)
        // for full ID3v2.3 Unicode compatibility.
        let mut payload = Vec::with_capacity(3 + t.len() * 2);
        payload.push(0x01); // UTF-16 with BOM
        payload.extend_from_slice(&[0xFF, 0xFE]);
        for unit in t.encode_utf16() {
            payload.extend_from_slice(&unit.to_le_bytes());
        }
        out.extend_from_slice(id);
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(&[0x00, 0x00]); // flags
        out.extend_from_slice(&payload);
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
    let mut out = Vec::with_capacity(10 + frames.len());
    out.extend_from_slice(b"ID3");
    out.extend_from_slice(&[0x03, 0x00, 0x00]); // ID3v2.3.0, flags=0
    out.extend_from_slice(&synchsafe);
    out.extend_from_slice(&frames);
    out
}

fn extension_for_content_type(content_type: &str, url: &str) -> &'static str {
    let ct = content_type.to_ascii_lowercase();
    if ct.contains("mpeg") || ct.contains("mp3") {
        "mp3"
    } else if ct.contains("aac") {
        "aac"
    } else if ct.contains("ogg") || ct.contains("opus") {
        "ogg"
    } else if ct.contains("flac") {
        "flac"
    } else if ct.contains("wav") {
        "wav"
    } else if ct.contains("mp4") || ct.contains("m4a") {
        "m4a"
    } else {
        let low_url = url.to_ascii_lowercase();
        if low_url.contains(".aac") {
            "aac"
        } else if low_url.contains(".ogg") || low_url.contains(".opus") {
            "ogg"
        } else if low_url.contains(".flac") {
            "flac"
        } else if low_url.contains(".m4a") {
            "m4a"
        } else if low_url.contains(".wav") {
            "wav"
        } else {
            "mp3"
        }
    }
}

/// Resolve M3U/M3U8/PLS radio playlist URLs to the first concrete stream URL.
fn resolve_radio_playlist_url(url: &str) -> R<String> {
    let low = url.to_ascii_lowercase();
    if !(low.ends_with(".m3u") || low.ends_with(".m3u8") || low.ends_with(".pls")) {
        return Ok(url.to_owned());
    }
    let (_, body) = fetch_url_bytes(url, 512 * 1024)?;
    let text = String::from_utf8_lossy(&body);
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((_, val)) = trimmed.split_once('=') {
            let v = val.trim();
            if v.starts_with("http://") || v.starts_with("https://") {
                return Ok(v.to_owned());
            }
        } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            return Ok(trimmed.to_owned());
        }
    }
    Ok(url.to_owned())
}

/// Record one internet radio station until `stop` becomes true, `duration_seconds`
/// elapses (when > 0), or the server ends the stream. Splits automatically into
/// cleanly named and playback-only tagged song files whenever ICY `StreamTitle`
/// changes and `station.auto_split_songs` is enabled.
pub fn record_radio_station_blocking(
    station: &RadioStation,
    default_output_root: &Path,
    duration_seconds: u64,
    stop: &AtomicBool,
    progress: Option<&Arc<Mutex<RadioRecordingReceipt>>>,
) -> R<RadioRecordingReceipt> {
    let stream_url = resolve_radio_playlist_url(&station.url)?;
    let mut resp = open_http_response(&stream_url, &[("Icy-MetaData", "1")])?;
    if !(200..300).contains(&resp.status) {
        return Err(format!(
            "Radio station {} returned HTTP {}",
            station.name, resp.status
        ));
    }

    let content_type = resp
        .headers
        .get("content-type")
        .cloned()
        .unwrap_or_else(|| "audio/mpeg".into());
    let metaint = resp
        .headers
        .get("icy-metaint")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let server_station_name = resp
        .headers
        .get("icy-name")
        .filter(|s| !s.trim().is_empty())
        .cloned()
        .unwrap_or_else(|| station.name.clone());
    let server_genre = resp
        .headers
        .get("icy-genre")
        .filter(|s| !s.trim().is_empty())
        .cloned()
        .unwrap_or_else(|| station.genre.clone());
    let server_kbps = resp
        .headers
        .get("icy-br")
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(station.bitrate_kbps)
        .max(32);

    let ext = extension_for_content_type(&content_type, &resp.final_url);
    let base_dir = station
        .output_dir
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| default_output_root.join("Radio"));
    let station_dir = base_dir.join(sanitize_filename(&server_station_name, "Station"));
    fs::create_dir_all(&station_dir)
        .map_err(|e| format!("Create {}: {e}", station_dir.display()))?;

    // Minimum byte threshold corresponding to `min_song_seconds` (capped gently so
    // short test captures still save cleanly when min_song_seconds == 0).
    let min_song_bytes = if station.min_song_seconds == 0 {
        1usize
    } else {
        ((station.min_song_seconds as usize) * (server_kbps as usize) * 125).max(128)
    };

    let mut demuxer = IcyDemuxer::new(metaint);
    let mut current_meta: Option<IcyTrackMeta> = None;
    let mut current_buf: Vec<u8> = Vec::new();
    let mut bytes_received: u64 = 0;
    let mut songs_saved: Vec<SavedRadioTrack> = Vec::new();
    let mut track_seq: usize = 0;

    let flush_song = |buf: &mut Vec<u8>,
                      meta: &Option<IcyTrackMeta>,
                      saved: &mut Vec<SavedRadioTrack>,
                      seq: &mut usize|
     -> R<()> {
        if buf.len() < min_song_bytes {
            buf.clear();
            return Ok(());
        }
        *seq += 1;
        let (artist, title, stem) = match meta {
            Some(m) if !m.artist.is_empty() && !m.title.is_empty() => (
                m.artist.clone(),
                m.title.clone(),
                format!("{} - {}", m.artist, m.title),
            ),
            Some(m) if !m.title.is_empty() => (String::new(), m.title.clone(), m.title.clone()),
            _ => (
                String::new(),
                format!("{server_station_name} Track {:02}", *seq),
                format!("{server_station_name} - Track {:02}", *seq),
            ),
        };
        let path = unique_path(&station_dir, &stem, ext);
        let mut tagged = false;
        let mut out_file =
            fs::File::create(&path).map_err(|e| format!("Create {}: {e}", path.display()))?;
        if ext == "mp3" && !buf.starts_with(b"ID3") {
            let id3 = build_playback_only_id3v23(
                &title,
                &artist,
                &server_station_name,
                &server_genre,
            );
            if !id3.is_empty() {
                out_file
                    .write_all(&id3)
                    .map_err(|e| format!("Write ID3 {}: {e}", path.display()))?;
                tagged = true;
            }
        }
        out_file
            .write_all(buf)
            .map_err(|e| format!("Write audio {}: {e}", path.display()))?;
        let written = buf.len() as u64;
        buf.clear();
        saved.push(SavedRadioTrack {
            path: path.display().to_string(),
            artist,
            title,
            station: server_station_name.clone(),
            bytes: written,
            tagged,
        });
        Ok(())
    };

    let sync_progress = |active: bool,
                         bytes_received: u64,
                         songs_saved: &[SavedRadioTrack],
                         error: Option<String>| {
        if let Some(p) = progress {
            if let Ok(mut g) = p.lock() {
                g.station_name = server_station_name.clone();
                g.content_type = content_type.clone();
                g.metaint = metaint;
                g.bytes_received = bytes_received;
                g.songs_saved = songs_saved.to_vec();
                g.active = active;
                g.error = error;
            }
        }
    };

    let mut process_bytes = |data: &[u8]| -> R<()> {
        for ev in demuxer.push(data) {
            match ev {
                IcyEvent::Audio(chunk) => {
                    bytes_received = bytes_received.saturating_add(chunk.len() as u64);
                    current_buf.extend_from_slice(&chunk);
                }
                IcyEvent::Metadata(meta) => {
                    let changed = current_meta
                        .as_ref()
                        .is_none_or(|prev| prev.raw_title != meta.raw_title);
                    if changed {
                        if station.auto_split_songs && !current_buf.is_empty() {
                            flush_song(&mut current_buf, &current_meta, &mut songs_saved, &mut track_seq)?;
                        }
                        current_meta = Some(meta);
                    }
                }
            }
        }
        sync_progress(true, bytes_received, &songs_saved, None);
        Ok(())
    };

    if !resp.initial_body.is_empty() {
        process_bytes(&resp.initial_body)?;
    }

    let started = Instant::now();
    let mut read_buf = [0u8; 8192];
    while !stop.load(Ordering::Relaxed) {
        if duration_seconds > 0 && started.elapsed() >= Duration::from_secs(duration_seconds) {
            break;
        }
        match resp.stream.read(&mut read_buf) {
            Ok(0) => break,
            Ok(n) => process_bytes(&read_buf[..n])?,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                continue;
            }
            Err(e) => {
                if !current_buf.is_empty() {
                    let _ = flush_song(&mut current_buf, &current_meta, &mut songs_saved, &mut track_seq);
                }
                let msg = format!("Radio stream read error: {e}");
                sync_progress(false, bytes_received, &songs_saved, Some(msg.clone()));
                return Err(msg);
            }
        }
    }

    if !current_buf.is_empty() {
        flush_song(&mut current_buf, &current_meta, &mut songs_saved, &mut track_seq)?;
    }

    let receipt = RadioRecordingReceipt {
        station_id: station.id.clone(),
        station_name: server_station_name.clone(),
        url: station.url.clone(),
        content_type: content_type.clone(),
        metaint,
        bytes_received,
        songs_saved: songs_saved.clone(),
        active: false,
        error: None,
    };
    sync_progress(false, bytes_received, &songs_saved, None);
    Ok(receipt)
}

// ---------------------------------------------------------------------------
// Parallel Multi-Station Recording Manager
// ---------------------------------------------------------------------------

struct ActiveStationTask {
    stop: Arc<AtomicBool>,
    progress: Arc<Mutex<RadioRecordingReceipt>>,
    worker: Option<JoinHandle<R<RadioRecordingReceipt>>>,
}

#[derive(Default)]
pub struct ParallelStationManager {
    active: BTreeMap<String, ActiveStationTask>,
    completed: Vec<RadioRecordingReceipt>,
}

impl ParallelStationManager {
    fn global() -> &'static Mutex<ParallelStationManager> {
        static MANAGER: OnceLock<Mutex<ParallelStationManager>> = OnceLock::new();
        MANAGER.get_or_init(|| Mutex::new(ParallelStationManager::default()))
    }

    fn reap_finished(&mut self) {
        let finished_ids: Vec<String> = self
            .active
            .iter()
            .filter_map(|(id, task)| {
                task.worker
                    .as_ref()
                    .is_some_and(JoinHandle::is_finished)
                    .then(|| id.clone())
            })
            .collect();
        for id in finished_ids {
            if let Some(mut task) = self.active.remove(&id) {
                if let Some(handle) = task.worker.take() {
                    match handle.join() {
                        Ok(Ok(receipt)) => self.completed.push(receipt),
                        Ok(Err(err)) => {
                            let mut snap = task
                                .progress
                                .lock()
                                .map(|g| g.clone())
                                .unwrap_or(RadioRecordingReceipt {
                                    station_id: id,
                                    station_name: String::new(),
                                    url: String::new(),
                                    content_type: String::new(),
                                    metaint: 0,
                                    bytes_received: 0,
                                    songs_saved: Vec::new(),
                                    active: false,
                                    error: None,
                                });
                            snap.active = false;
                            snap.error = Some(err);
                            self.completed.push(snap);
                        }
                        Err(_) => {}
                    }
                }
            }
        }
    }

    pub fn start_station(
        &mut self,
        station: RadioStation,
        default_output_root: PathBuf,
        duration_seconds: u64,
        max_parallel: usize,
    ) -> R<RadioRecordingReceipt> {
        self.reap_finished();
        if self.active.contains_key(&station.id) {
            return Err(format!("Station {:?} is already recording", station.id));
        }
        let limit = max_parallel.max(1);
        if self.active.len() >= limit {
            return Err(format!(
                "Parallel radio recording cap reached ({limit} active station(s))"
            ));
        }
        let initial = RadioRecordingReceipt {
            station_id: station.id.clone(),
            station_name: station.name.clone(),
            url: station.url.clone(),
            content_type: String::new(),
            metaint: 0,
            bytes_received: 0,
            songs_saved: Vec::new(),
            active: true,
            error: None,
        };
        let stop = Arc::new(AtomicBool::new(false));
        let progress = Arc::new(Mutex::new(initial.clone()));
        let stop_c = stop.clone();
        let prog_c = progress.clone();
        let st_clone = station.clone();
        let worker = thread::spawn(move || {
            record_radio_station_blocking(
                &st_clone,
                &default_output_root,
                duration_seconds,
                &stop_c,
                Some(&prog_c),
            )
        });
        self.active.insert(
            station.id.clone(),
            ActiveStationTask {
                stop,
                progress,
                worker: Some(worker),
            },
        );
        Ok(initial)
    }

    pub fn stop_station(&mut self, station_id: &str) -> R<RadioRecordingReceipt> {
        self.reap_finished();
        let Some(mut task) = self.active.remove(station_id) else {
            if let Some(done) = self
                .completed
                .iter()
                .rev()
                .find(|r| r.station_id == station_id)
            {
                return Ok(done.clone());
            }
            return Err(format!("No active radio recording for {station_id:?}"));
        };
        task.stop.store(true, Ordering::SeqCst);
        let receipt = match task.worker.take() {
            Some(handle) => match handle.join() {
                Ok(Ok(r)) => r,
                Ok(Err(e)) => {
                    let mut snap = task.progress.lock().map(|g| g.clone()).unwrap_or(
                        RadioRecordingReceipt {
                            station_id: station_id.to_owned(),
                            station_name: String::new(),
                            url: String::new(),
                            content_type: String::new(),
                            metaint: 0,
                            bytes_received: 0,
                            songs_saved: Vec::new(),
                            active: false,
                            error: Some(e.clone()),
                        },
                    );
                    snap.active = false;
                    snap.error = Some(e);
                    snap
                }
                Err(_) => return Err(format!("Radio worker for {station_id:?} panicked")),
            },
            None => task
                .progress
                .lock()
                .map(|g| g.clone())
                .map_err(|_| "Progress lock poisoned".to_string())?,
        };
        self.completed.push(receipt.clone());
        Ok(receipt)
    }

    pub fn stop_all(&mut self) -> Vec<RadioRecordingReceipt> {
        self.reap_finished();
        let ids: Vec<String> = self.active.keys().cloned().collect();
        for task in self.active.values() {
            task.stop.store(true, Ordering::SeqCst);
        }
        let mut out = Vec::new();
        for id in ids {
            if let Ok(r) = self.stop_station(&id) {
                out.push(r);
            }
        }
        out
    }

    pub fn status(&mut self) -> (Vec<RadioRecordingReceipt>, Vec<RadioRecordingReceipt>) {
        self.reap_finished();
        let active = self
            .active
            .values()
            .filter_map(|t| t.progress.lock().ok().map(|g| g.clone()))
            .collect();
        (active, self.completed.clone())
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust RSS 2.0 & Atom Podcast Feed Parser + Auto-Downloader
// ---------------------------------------------------------------------------

fn decode_xml_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(semi) = input[i..].find(';') {
                let entity = &input[i + 1..i + semi];
                let decoded = match entity {
                    "amp" => Some("&".to_owned()),
                    "lt" => Some("<".to_owned()),
                    "gt" => Some(">".to_owned()),
                    "quot" => Some("\"".to_owned()),
                    "apos" => Some("'".to_owned()),
                    _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                        u32::from_str_radix(&entity[2..], 16)
                            .ok()
                            .and_then(char::from_u32)
                            .map(|c| c.to_string())
                    }
                    _ if entity.starts_with('#') => entity[1..]
                        .parse::<u32>()
                        .ok()
                        .and_then(char::from_u32)
                        .map(|c| c.to_string()),
                    _ => None,
                };
                if let Some(d) = decoded {
                    out.push_str(&d);
                    i += semi + 1;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn strip_cdata(s: &str) -> String {
    let t = s.trim();
    if let Some(inner) = t.strip_prefix("<![CDATA[").and_then(|r| r.strip_suffix("]]>")) {
        inner.trim().to_owned()
    } else {
        decode_xml_entities(t)
    }
}

fn extract_tag_text(xml: &str, tag: &str) -> Option<String> {
    let open_prefix = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut search = 0usize;
    while let Some(pos) = xml[search..].find(&open_prefix) {
        let abs = search + pos;
        let after_name = abs + open_prefix.len();
        let next = xml.as_bytes().get(after_name).copied();
        if !matches!(next, Some(b'>' | b' ' | b'\t' | b'\r' | b'\n' | b'/')) {
            search = after_name;
            continue;
        }
        let gt = xml[after_name..].find('>')? + after_name;
        if xml.as_bytes().get(gt.saturating_sub(1)) == Some(&b'/') {
            return Some(String::new());
        }
        let end = xml[gt + 1..].find(&close)? + gt + 1;
        return Some(strip_cdata(&xml[gt + 1..end]));
    }
    None
}

fn extract_blocks<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    while let Some(start_rel) = xml[pos..].find(&open) {
        let start = pos + start_rel;
        let after = start + open.len();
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
        let Some(end_rel) = xml[body_start..].find(&close) else {
            break;
        };
        blocks.push(&xml[body_start..body_start + end_rel]);
        pos = body_start + end_rel + close.len();
    }
    blocks
}

fn extract_attr(tag_text: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let pat = format!("{attr}={quote}");
        if let Some(pos) = tag_text.find(&pat) {
            let val_start = pos + pat.len();
            if let Some(end) = tag_text[val_start..].find(quote) {
                return Some(decode_xml_entities(&tag_text[val_start..val_start + end]));
            }
        }
    }
    None
}

fn extract_enclosure(block: &str) -> Option<(String, String, u64)> {
    // RSS 2.0 <enclosure url="..." type="..." length="..." />
    if let Some(pos) = block.find("<enclosure") {
        if let Some(end) = block[pos..].find('>') {
            let tag = &block[pos..pos + end + 1];
            if let Some(url) = extract_attr(tag, "url").filter(|u| !u.is_empty()) {
                let mime = extract_attr(tag, "type").unwrap_or_else(|| "audio/mpeg".into());
                let len = extract_attr(tag, "length")
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0);
                return Some((url, mime, len));
            }
        }
    }
    // Atom <link rel="enclosure" href="..." type="..." length="..." />
    let mut search = 0usize;
    while let Some(pos) = block[search..].find("<link") {
        let abs = search + pos;
        let Some(end) = block[abs..].find('>') else {
            break;
        };
        let tag = &block[abs..abs + end + 1];
        if extract_attr(tag, "rel").as_deref() == Some("enclosure") {
            if let Some(url) = extract_attr(tag, "href").filter(|u| !u.is_empty()) {
                let mime = extract_attr(tag, "type").unwrap_or_else(|| "audio/mpeg".into());
                let len = extract_attr(tag, "length")
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0);
                return Some((url, mime, len));
            }
        }
        search = abs + end + 1;
    }
    None
}

/// Parse an RSS 2.0 or Atom podcast feed XML document into show metadata and episodes.
pub fn parse_podcast_feed(xml: &str) -> R<ParsedPodcastFeed> {
    let is_rss = xml.contains("<channel") || xml.contains("<item");
    let is_atom = !is_rss && (xml.contains("<feed") || xml.contains("<entry"));
    if !is_rss && !is_atom {
        return Err("Document is neither an RSS 2.0 nor an Atom podcast feed".into());
    }

    let header_slice = if is_rss {
        xml.split("<item").next().unwrap_or(xml)
    } else {
        xml.split("<entry").next().unwrap_or(xml)
    };
    let show_title = extract_tag_text(header_slice, "title")
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Podcast".into());
    let description = extract_tag_text(header_slice, "description")
        .or_else(|| extract_tag_text(header_slice, "subtitle"))
        .unwrap_or_default();

    let blocks = if is_rss {
        extract_blocks(xml, "item")
    } else {
        extract_blocks(xml, "entry")
    };
    let mut episodes = Vec::new();
    for block in blocks {
        let Some((enclosure_url, mime_type, length_bytes)) = extract_enclosure(block) else {
            continue;
        };
        let title = extract_tag_text(block, "title")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Episode".into());
        let guid = extract_tag_text(block, "guid")
            .or_else(|| extract_tag_text(block, "id"))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| enclosure_url.clone());
        let pub_date = extract_tag_text(block, "pubDate")
            .or_else(|| extract_tag_text(block, "updated"))
            .or_else(|| extract_tag_text(block, "published"))
            .unwrap_or_default();
        let duration = extract_tag_text(block, "itunes:duration").unwrap_or_default();
        episodes.push(PodcastEpisode {
            guid,
            title,
            enclosure_url,
            mime_type,
            pub_date,
            duration,
            length_bytes,
        });
    }
    Ok(ParsedPodcastFeed {
        show_title,
        description,
        episodes,
    })
}

/// Sync one podcast subscription: fetch and parse the feed, skip already-downloaded
/// episode GUIDs, download up to `max_episodes_per_sync` new episodes into
/// `<output_dir>/Podcasts/<Show>/<Episode>.<ext>`, and persist the history ledger.
pub fn sync_podcast_subscription(
    root: &Path,
    sub: &PodcastSubscription,
    default_output_root: &Path,
    download_new: bool,
) -> R<PodcastSyncReceipt> {
    let (_, feed_bytes) = fetch_url_bytes(&sub.feed_url, 16 * 1024 * 1024)?;
    let xml = String::from_utf8_lossy(&feed_bytes);
    let parsed = parse_podcast_feed(&xml)?;
    let show_title = if sub.name.trim().is_empty() {
        parsed.show_title.clone()
    } else {
        sub.name.clone()
    };

    let mut history = load_podcast_history(root)?;
    let mut downloaded = Vec::new();
    let mut skipped_existing = 0usize;

    let base_dir = sub
        .output_dir
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| default_output_root.join("Podcasts"));
    let show_dir = base_dir.join(sanitize_filename(&show_title, "Podcast"));

    let max_dl = sub.max_episodes_per_sync.max(1);
    for ep in &parsed.episodes {
        if history.downloaded_guids.contains(&ep.guid) {
            skipped_existing += 1;
            continue;
        }
        if !download_new || downloaded.len() >= max_dl {
            continue;
        }
        fs::create_dir_all(&show_dir)
            .map_err(|e| format!("Create {}: {e}", show_dir.display()))?;
        let (ct, body) = fetch_url_bytes(&ep.enclosure_url, 512 * 1024 * 1024)?;
        let mime = if ct.is_empty() {
            ep.mime_type.as_str()
        } else {
            ct.as_str()
        };
        let ext = extension_for_content_type(mime, &ep.enclosure_url);
        let path = unique_path(&show_dir, &ep.title, ext);
        let mut out_file =
            fs::File::create(&path).map_err(|e| format!("Create {}: {e}", path.display()))?;
        if ext == "mp3" && !body.starts_with(b"ID3") {
            let id3 = build_playback_only_id3v23(&ep.title, &show_title, &show_title, "Podcast");
            if !id3.is_empty() {
                out_file
                    .write_all(&id3)
                    .map_err(|e| format!("Write ID3 {}: {e}", path.display()))?;
            }
        }
        out_file
            .write_all(&body)
            .map_err(|e| format!("Write episode {}: {e}", path.display()))?;
        let record = DownloadedEpisode {
            subscription_id: sub.id.clone(),
            show_title: show_title.clone(),
            guid: ep.guid.clone(),
            title: ep.title.clone(),
            path: path.display().to_string(),
            bytes: body.len() as u64,
        };
        history.downloaded_guids.insert(ep.guid.clone());
        history.episodes.push(record.clone());
        downloaded.push(record);
    }

    save_podcast_history(root, &history)?;
    let mut subs = load_subscriptions(root)?;
    if let Some(stored) = subs.iter_mut().find(|s| s.id == sub.id) {
        stored.last_synced_epoch_secs = Some(now_epoch_secs());
        if stored.name.trim().is_empty() {
            stored.name = show_title.clone();
        }
        save_subscriptions(root, &subs)?;
    }

    Ok(PodcastSyncReceipt {
        subscription_id: sub.id.clone(),
        show_title,
        feed_url: sub.feed_url.clone(),
        total_feed_episodes: parsed.episodes.len(),
        downloaded,
        skipped_existing,
    })
}

// ---------------------------------------------------------------------------
// Capture Scheduler (deterministic evaluation + honest non-daemon execution)
// ---------------------------------------------------------------------------

pub fn due_schedules<'a>(
    schedules: &'a [CaptureSchedule],
    now_secs: u64,
) -> Vec<&'a CaptureSchedule> {
    schedules
        .iter()
        .filter(|s| s.enabled && s.next_run_epoch_secs <= now_secs)
        .collect()
}

pub fn run_due_schedules(
    root: &Path,
    default_output_root: &Path,
    now_secs: u64,
) -> R<Vec<Value>> {
    let mut schedules = load_schedules(root)?;
    let stations = load_stations(root)?;
    let subs = load_subscriptions(root)?;
    let mut receipts = Vec::new();

    for sched in &mut schedules {
        if !sched.enabled || sched.next_run_epoch_secs > now_secs {
            continue;
        }
        let outcome = match sched.target_kind {
            ScheduleTargetKind::Radio => {
                let station = stations
                    .iter()
                    .find(|s| s.id == sched.target || s.url == sched.target)
                    .cloned()
                    .unwrap_or_else(|| RadioStation {
                        id: sched.id.clone(),
                        name: sched.name.clone(),
                        url: sched.target.clone(),
                        genre: String::new(),
                        bitrate_kbps: 128,
                        auto_split_songs: true,
                        min_song_seconds: 0,
                        output_dir: sched.output_dir.clone(),
                    });
                let stop = AtomicBool::new(false);
                record_radio_station_blocking(
                    &station,
                    default_output_root,
                    sched.duration_seconds.max(1),
                    &stop,
                    None,
                )
                .map(|r| serde_json::to_value(r).unwrap_or(json!({})))
            }
            ScheduleTargetKind::PodcastSync => {
                if sched.target.eq_ignore_ascii_case("all") || sched.target.trim().is_empty() {
                    let mut all_res = Vec::new();
                    for sub in &subs {
                        if sub.auto_download {
                            all_res.push(sync_podcast_subscription(
                                root,
                                sub,
                                default_output_root,
                                true,
                            )?);
                        }
                    }
                    Ok(json!({ "synced": all_res }))
                } else {
                    let sub = subs
                        .iter()
                        .find(|s| s.id == sched.target || s.feed_url == sched.target)
                        .cloned()
                        .unwrap_or_else(|| PodcastSubscription {
                            id: sched.id.clone(),
                            name: sched.name.clone(),
                            feed_url: sched.target.clone(),
                            auto_download: true,
                            max_episodes_per_sync: 5,
                            output_dir: sched.output_dir.clone(),
                            last_synced_epoch_secs: None,
                        });
                    sync_podcast_subscription(root, &sub, default_output_root, true)
                        .map(|r| serde_json::to_value(r).unwrap_or(json!({})))
                }
            }
            ScheduleTargetKind::StreamCapture => {
                // Capture direct HTTP/HTTPS audio/video stream URL to file for `duration_seconds`.
                let station = RadioStation {
                    id: sched.id.clone(),
                    name: sched.name.clone(),
                    url: sched.target.clone(),
                    genre: String::new(),
                    bitrate_kbps: 128,
                    auto_split_songs: false,
                    min_song_seconds: 0,
                    output_dir: sched.output_dir.clone(),
                };
                let stop = AtomicBool::new(false);
                record_radio_station_blocking(
                    &station,
                    default_output_root,
                    sched.duration_seconds.max(1),
                    &stop,
                    None,
                )
                .map(|r| serde_json::to_value(r).unwrap_or(json!({})))
            }
        };

        sched.last_run_epoch_secs = Some(now_secs);
        sched.run_count = sched.run_count.saturating_add(1);
        match sched.recurrence.advance(now_secs) {
            Some(next) => sched.next_run_epoch_secs = next,
            None => sched.enabled = false,
        }
        match outcome {
            Ok(detail) => {
                sched.last_status = Some("ok".into());
                receipts.push(json!({
                    "schedule_id": sched.id,
                    "name": sched.name,
                    "status": "ok",
                    "next_run_epoch_secs": sched.next_run_epoch_secs,
                    "enabled": sched.enabled,
                    "result": detail,
                }));
            }
            Err(err) => {
                sched.last_status = Some(format!("error: {err}"));
                receipts.push(json!({
                    "schedule_id": sched.id,
                    "name": sched.name,
                    "status": "error",
                    "error": err,
                    "next_run_epoch_secs": sched.next_run_epoch_secs,
                    "enabled": sched.enabled,
                }));
            }
        }
    }

    save_schedules(root, &schedules)?;
    Ok(receipts)
}

// ---------------------------------------------------------------------------
// Unified Backend Operation Surface (CLI, MCP, Standard UI, Professional UI)
// ---------------------------------------------------------------------------

pub const RADIO_PODCAST_ACTIONS: &[&str] = &[
    "status",
    "add_station",
    "remove_station",
    "list_stations",
    "record_station",
    "record_parallel",
    "stop_station",
    "stop_all",
    "radio_status",
    "subscribe_podcast",
    "unsubscribe_podcast",
    "list_podcasts",
    "refresh_podcast",
    "download_podcasts",
    "schedule_add",
    "schedule_remove",
    "schedule_list",
    "schedule_toggle",
    "schedule_run_due",
];

fn str_field<'a>(input: &'a Value, key: &str) -> Option<&'a str> {
    input
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn default_capture_root(root: &Path, input: &Value) -> PathBuf {
    if let Some(dir) = str_field(input, "output_dir") {
        return PathBuf::from(dir);
    }
    root.join("captures")
}

/// Execute any radio, parallel station recording, podcast subscription/download,
/// or capture scheduling action against persisted state under `root`.
pub fn operation(input: &Value, root: &Path) -> R<Value> {
    let action = str_field(input, "action")
        .unwrap_or("status")
        .to_ascii_lowercase();
    let capture_root = default_capture_root(root, input);

    match action.as_str() {
        "status" => {
            let stations = load_stations(root)?;
            let podcasts = load_subscriptions(root)?;
            let history = load_podcast_history(root)?;
            let schedules = load_schedules(root)?;
            let (active_radio, completed_radio) = ParallelStationManager::global()
                .lock()
                .map_err(|_| "Radio manager lock poisoned".to_string())?
                .status();
            let now = now_epoch_secs();
            let due_count = due_schedules(&schedules, now).len();
            Ok(json!({
                "operation": "radio_podcast",
                "action": "status",
                "station_count": stations.len(),
                "active_recordings": active_radio,
                "completed_recordings": completed_radio,
                "podcast_count": podcasts.len(),
                "downloaded_episodes_count": history.episodes.len(),
                "schedule_count": schedules.len(),
                "due_schedule_count": due_count,
                "daemon_mode": false,
                "scheduler_note": "Schedules execute while Disc Library is running or when triggered via schedule_run_due (no background OS daemon).",
            }))
        }
        "add_station" => {
            let url = str_field(input, "url")
                .ok_or("add_station requires a non-empty http:// or https:// url")?;
            let _ = parse_http_url(url)?;
            let name = str_field(input, "name").unwrap_or(url).to_owned();
            let id = str_field(input, "id")
                .map(str::to_owned)
                .unwrap_or_else(|| sanitize_filename(&name, "station").to_ascii_lowercase());
            let station = RadioStation {
                id: id.clone(),
                name,
                url: url.to_owned(),
                genre: str_field(input, "genre").unwrap_or_default().to_owned(),
                bitrate_kbps: input
                    .get("bitrate_kbps")
                    .and_then(Value::as_u64)
                    .unwrap_or(128) as u32,
                auto_split_songs: input
                    .get("auto_split_songs")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                min_song_seconds: input
                    .get("min_song_seconds")
                    .and_then(Value::as_u64)
                    .unwrap_or(15),
                output_dir: str_field(input, "output_dir").map(str::to_owned),
            };
            let mut stations = load_stations(root)?;
            stations.retain(|s| s.id != id);
            stations.push(station.clone());
            save_stations(root, &stations)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "add_station",
                "station": station,
                "station_count": stations.len(),
            }))
        }
        "remove_station" => {
            let id = str_field(input, "id").ok_or("remove_station requires id")?;
            let mut stations = load_stations(root)?;
            let before = stations.len();
            stations.retain(|s| s.id != id);
            if stations.len() == before {
                return Err(format!("Station {id:?} not found"));
            }
            save_stations(root, &stations)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "remove_station",
                "removed_id": id,
                "station_count": stations.len(),
            }))
        }
        "list_stations" => {
            let stations = load_stations(root)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "list_stations",
                "stations": stations,
            }))
        }
        "record_station" => {
            let stations = load_stations(root)?;
            let station = if let Some(id) = str_field(input, "id") {
                stations
                    .iter()
                    .find(|s| s.id == id)
                    .cloned()
                    .or_else(|| {
                        str_field(input, "url").map(|u| RadioStation {
                            id: id.to_owned(),
                            name: str_field(input, "name").unwrap_or(id).to_owned(),
                            url: u.to_owned(),
                            genre: str_field(input, "genre").unwrap_or_default().to_owned(),
                            bitrate_kbps: input
                                .get("bitrate_kbps")
                                .and_then(Value::as_u64)
                                .unwrap_or(128) as u32,
                            auto_split_songs: input
                                .get("auto_split_songs")
                                .and_then(Value::as_bool)
                                .unwrap_or(true),
                            min_song_seconds: input
                                .get("min_song_seconds")
                                .and_then(Value::as_u64)
                                .unwrap_or(0),
                            output_dir: str_field(input, "output_dir").map(str::to_owned),
                        })
                    })
                    .ok_or_else(|| format!("Station {id:?} not found (provide url or add_station first)"))?
            } else if let Some(url) = str_field(input, "url") {
                let name = str_field(input, "name").unwrap_or("Radio Station").to_owned();
                RadioStation {
                    id: sanitize_filename(&name, "station").to_ascii_lowercase(),
                    name,
                    url: url.to_owned(),
                    genre: str_field(input, "genre").unwrap_or_default().to_owned(),
                    bitrate_kbps: input
                        .get("bitrate_kbps")
                        .and_then(Value::as_u64)
                        .unwrap_or(128) as u32,
                    auto_split_songs: input
                        .get("auto_split_songs")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                    min_song_seconds: input
                        .get("min_song_seconds")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                    output_dir: str_field(input, "output_dir").map(str::to_owned),
                }
            } else {
                return Err("record_station requires id or url".into());
            };
            let duration_seconds = input
                .get("duration_seconds")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let blocking = input
                .get("blocking")
                .and_then(Value::as_bool)
                .unwrap_or(duration_seconds > 0);
            if blocking {
                let stop = AtomicBool::new(false);
                let receipt = record_radio_station_blocking(
                    &station,
                    &capture_root,
                    duration_seconds,
                    &stop,
                    None,
                )?;
                Ok(json!({
                    "operation": "radio_podcast",
                    "action": "record_station",
                    "blocking": true,
                    "receipt": receipt,
                }))
            } else {
                let max_parallel = input
                    .get("max_parallel")
                    .and_then(Value::as_u64)
                    .unwrap_or(4) as usize;
                let receipt = ParallelStationManager::global()
                    .lock()
                    .map_err(|_| "Radio manager lock poisoned".to_string())?
                    .start_station(station, capture_root, duration_seconds, max_parallel)?;
                Ok(json!({
                    "operation": "radio_podcast",
                    "action": "record_station",
                    "blocking": false,
                    "receipt": receipt,
                }))
            }
        }
        "record_parallel" => {
            let saved = load_stations(root)?;
            let mut targets: Vec<RadioStation> = Vec::new();
            if let Some(arr) = input.get("stations").and_then(Value::as_array) {
                for item in arr {
                    if let Some(id) = item.as_str() {
                        if let Some(st) = saved.iter().find(|s| s.id == id || s.url == id) {
                            targets.push(st.clone());
                        } else if id.starts_with("http://") || id.starts_with("https://") {
                            targets.push(RadioStation {
                                id: format!("station_{}", targets.len() + 1),
                                name: format!("Station {}", targets.len() + 1),
                                url: id.to_owned(),
                                genre: String::new(),
                                bitrate_kbps: 128,
                                auto_split_songs: true,
                                min_song_seconds: 0,
                                output_dir: str_field(input, "output_dir").map(str::to_owned),
                            });
                        } else {
                            return Err(format!("Unknown station {id:?} in record_parallel"));
                        }
                    } else if let Some(obj) = item.as_object() {
                        let url = obj
                            .get("url")
                            .and_then(Value::as_str)
                            .ok_or("Each station entry in record_parallel requires url")?;
                        let name = obj
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or(url)
                            .to_owned();
                        let id = obj
                            .get("id")
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                            .unwrap_or_else(|| sanitize_filename(&name, "station").to_ascii_lowercase());
                        targets.push(RadioStation {
                            id,
                            name,
                            url: url.to_owned(),
                            genre: obj
                                .get("genre")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_owned(),
                            bitrate_kbps: obj
                                .get("bitrate_kbps")
                                .and_then(Value::as_u64)
                                .unwrap_or(128) as u32,
                            auto_split_songs: obj
                                .get("auto_split_songs")
                                .and_then(Value::as_bool)
                                .unwrap_or(true),
                            min_song_seconds: obj
                                .get("min_song_seconds")
                                .and_then(Value::as_u64)
                                .unwrap_or(0),
                            output_dir: obj
                                .get("output_dir")
                                .and_then(Value::as_str)
                                .or_else(|| str_field(input, "output_dir"))
                                .map(str::to_owned),
                        });
                    }
                }
            } else {
                targets = saved;
            }
            if targets.is_empty() {
                return Err("record_parallel requires at least one station".into());
            }
            let duration_seconds = input
                .get("duration_seconds")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let max_parallel = input
                .get("max_parallel")
                .and_then(Value::as_u64)
                .unwrap_or(targets.len().max(4) as u64) as usize;
            let blocking = input
                .get("blocking")
                .and_then(Value::as_bool)
                .unwrap_or(duration_seconds > 0);
            if blocking {
                let mut handles = Vec::new();
                for st in targets.into_iter().take(max_parallel.max(1)) {
                    let root_c = capture_root.clone();
                    handles.push(thread::spawn(move || {
                        let stop = AtomicBool::new(false);
                        record_radio_station_blocking(&st, &root_c, duration_seconds, &stop, None)
                    }));
                }
                let mut receipts = Vec::new();
                for h in handles {
                    let r = h
                        .join()
                        .map_err(|_| "Parallel radio worker panicked".to_string())??;
                    receipts.push(r);
                }
                Ok(json!({
                    "operation": "radio_podcast",
                    "action": "record_parallel",
                    "blocking": true,
                    "parallel_count": receipts.len(),
                    "receipts": receipts,
                }))
            } else {
                let mut mgr = ParallelStationManager::global()
                    .lock()
                    .map_err(|_| "Radio manager lock poisoned".to_string())?;
                let mut started = Vec::new();
                for st in targets {
                    started.push(mgr.start_station(
                        st,
                        capture_root.clone(),
                        duration_seconds,
                        max_parallel,
                    )?);
                }
                Ok(json!({
                    "operation": "radio_podcast",
                    "action": "record_parallel",
                    "blocking": false,
                    "parallel_count": started.len(),
                    "receipts": started,
                }))
            }
        }
        "stop_station" => {
            let id = str_field(input, "id").ok_or("stop_station requires id")?;
            let receipt = ParallelStationManager::global()
                .lock()
                .map_err(|_| "Radio manager lock poisoned".to_string())?
                .stop_station(id)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "stop_station",
                "receipt": receipt,
            }))
        }
        "stop_all" => {
            let receipts = ParallelStationManager::global()
                .lock()
                .map_err(|_| "Radio manager lock poisoned".to_string())?
                .stop_all();
            Ok(json!({
                "operation": "radio_podcast",
                "action": "stop_all",
                "stopped_count": receipts.len(),
                "receipts": receipts,
            }))
        }
        "radio_status" => {
            let (active, completed) = ParallelStationManager::global()
                .lock()
                .map_err(|_| "Radio manager lock poisoned".to_string())?
                .status();
            Ok(json!({
                "operation": "radio_podcast",
                "action": "radio_status",
                "active": active,
                "completed": completed,
            }))
        }
        "subscribe_podcast" => {
            let feed_url = str_field(input, "feed_url")
                .or_else(|| str_field(input, "url"))
                .ok_or("subscribe_podcast requires feed_url")?;
            let _ = parse_http_url(feed_url)?;
            let name = str_field(input, "name").unwrap_or("").to_owned();
            let id = str_field(input, "id")
                .map(str::to_owned)
                .unwrap_or_else(|| {
                    sanitize_filename(if name.is_empty() { feed_url } else { &name }, "podcast")
                        .to_ascii_lowercase()
                });
            let sub = PodcastSubscription {
                id: id.clone(),
                name,
                feed_url: feed_url.to_owned(),
                auto_download: input
                    .get("auto_download")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                max_episodes_per_sync: input
                    .get("max_episodes_per_sync")
                    .and_then(Value::as_u64)
                    .unwrap_or(5) as usize,
                output_dir: str_field(input, "output_dir").map(str::to_owned),
                last_synced_epoch_secs: None,
            };
            let mut subs = load_subscriptions(root)?;
            subs.retain(|s| s.id != id);
            subs.push(sub.clone());
            save_subscriptions(root, &subs)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "subscribe_podcast",
                "subscription": sub,
                "podcast_count": subs.len(),
            }))
        }
        "unsubscribe_podcast" => {
            let id = str_field(input, "id").ok_or("unsubscribe_podcast requires id")?;
            let mut subs = load_subscriptions(root)?;
            let before = subs.len();
            subs.retain(|s| s.id != id);
            if subs.len() == before {
                return Err(format!("Podcast subscription {id:?} not found"));
            }
            save_subscriptions(root, &subs)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "unsubscribe_podcast",
                "removed_id": id,
                "podcast_count": subs.len(),
            }))
        }
        "list_podcasts" => {
            let subs = load_subscriptions(root)?;
            let history = load_podcast_history(root)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "list_podcasts",
                "subscriptions": subs,
                "downloaded_episodes": history.episodes,
            }))
        }
        "refresh_podcast" | "download_podcasts" => {
            let download_new = action == "download_podcasts"
                || input
                    .get("auto_download")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
            let subs = load_subscriptions(root)?;
            let selected: Vec<PodcastSubscription> = if let Some(id) = str_field(input, "id") {
                subs.into_iter()
                    .filter(|s| s.id == id || s.feed_url == id)
                    .collect()
            } else if let Some(url) = str_field(input, "feed_url").or_else(|| str_field(input, "url")) {
                vec![PodcastSubscription {
                    id: sanitize_filename(url, "podcast").to_ascii_lowercase(),
                    name: str_field(input, "name").unwrap_or("").to_owned(),
                    feed_url: url.to_owned(),
                    auto_download: download_new,
                    max_episodes_per_sync: input
                        .get("max_episodes_per_sync")
                        .and_then(Value::as_u64)
                        .unwrap_or(5) as usize,
                    output_dir: str_field(input, "output_dir").map(str::to_owned),
                    last_synced_epoch_secs: None,
                }]
            } else {
                subs
            };
            if selected.is_empty() {
                return Err("No matching podcast subscriptions found".into());
            }
            let mut receipts = Vec::new();
            for sub in &selected {
                receipts.push(sync_podcast_subscription(
                    root,
                    sub,
                    &capture_root,
                    download_new && sub.auto_download,
                )?);
            }
            Ok(json!({
                "operation": "radio_podcast",
                "action": action,
                "receipts": receipts,
            }))
        }
        "schedule_add" => {
            let target_kind_raw = str_field(input, "target_kind")
                .ok_or("schedule_add requires target_kind (radio, podcast_sync, or stream_capture)")?;
            let target_kind = ScheduleTargetKind::parse(target_kind_raw).ok_or_else(|| {
                format!("Invalid target_kind {target_kind_raw:?} (expected radio, podcast_sync, or stream_capture)")
            })?;
            let target = str_field(input, "target")
                .or_else(|| str_field(input, "url"))
                .ok_or("schedule_add requires target")?
                .to_owned();
            let name = str_field(input, "name").unwrap_or(&target).to_owned();
            let id = str_field(input, "id")
                .map(str::to_owned)
                .unwrap_or_else(|| {
                    format!(
                        "{}_{}",
                        sanitize_filename(&name, "sched").to_ascii_lowercase(),
                        now_epoch_secs()
                    )
                });
            let recurrence = ScheduleRecurrence::parse(
                str_field(input, "recurrence").unwrap_or("once"),
                input.get("interval_minutes").and_then(Value::as_u64),
            )?;
            let next_run_epoch_secs = input
                .get("run_at_epoch_secs")
                .or_else(|| input.get("next_run_epoch_secs"))
                .and_then(Value::as_u64)
                .unwrap_or_else(now_epoch_secs);
            let duration_seconds = input
                .get("duration_seconds")
                .and_then(Value::as_u64)
                .unwrap_or(60);
            let sched = CaptureSchedule {
                id: id.clone(),
                name,
                target_kind,
                target,
                recurrence,
                next_run_epoch_secs,
                duration_seconds,
                enabled: input
                    .get("enabled")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                output_dir: str_field(input, "output_dir").map(str::to_owned),
                last_run_epoch_secs: None,
                run_count: 0,
                last_status: None,
            };
            let mut schedules = load_schedules(root)?;
            schedules.retain(|s| s.id != id);
            schedules.push(sched.clone());
            save_schedules(root, &schedules)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "schedule_add",
                "schedule": sched,
                "schedule_count": schedules.len(),
                "daemon_mode": false,
            }))
        }
        "schedule_remove" => {
            let id = str_field(input, "id").ok_or("schedule_remove requires id")?;
            let mut schedules = load_schedules(root)?;
            let before = schedules.len();
            schedules.retain(|s| s.id != id);
            if schedules.len() == before {
                return Err(format!("Schedule {id:?} not found"));
            }
            save_schedules(root, &schedules)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "schedule_remove",
                "removed_id": id,
                "schedule_count": schedules.len(),
            }))
        }
        "schedule_list" => {
            let schedules = load_schedules(root)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "schedule_list",
                "schedules": schedules,
                "daemon_mode": false,
            }))
        }
        "schedule_toggle" => {
            let id = str_field(input, "id").ok_or("schedule_toggle requires id")?;
            let mut schedules = load_schedules(root)?;
            let sched = schedules
                .iter_mut()
                .find(|s| s.id == id)
                .ok_or_else(|| format!("Schedule {id:?} not found"))?;
            sched.enabled = input
                .get("enabled")
                .and_then(Value::as_bool)
                .unwrap_or(!sched.enabled);
            let updated = sched.clone();
            save_schedules(root, &schedules)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "schedule_toggle",
                "schedule": updated,
            }))
        }
        "schedule_run_due" => {
            let now = input
                .get("now_epoch_secs")
                .and_then(Value::as_u64)
                .unwrap_or_else(now_epoch_secs);
            let receipts = run_due_schedules(root, &capture_root, now)?;
            Ok(json!({
                "operation": "radio_podcast",
                "action": "schedule_run_due",
                "evaluated_epoch_secs": now,
                "executed_count": receipts.len(),
                "receipts": receipts,
                "daemon_mode": false,
            }))
        }
        other => Err(format!(
            "Unknown radio_podcast action {other:?}; expected one of: {}",
            RADIO_PODCAST_ACTIONS.join(", ")
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn make_icy_meta_frame(title: &str) -> Vec<u8> {
        let payload = format!("StreamTitle='{title}';");
        let blocks = payload.len().div_ceil(16).max(1);
        let mut out = vec![blocks as u8];
        out.extend_from_slice(payload.as_bytes());
        out.resize(1 + blocks * 16, 0);
        out
    }

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "disc_radio_podcast_{tag}_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn icy_demuxer_splits_audio_and_metadata_across_arbitrary_boundaries() {
        let metaint = 16usize;
        let audio1 = vec![0xAAu8; metaint];
        let meta1 = make_icy_meta_frame("Miles Davis - So What");
        let audio2 = vec![0xBBu8; metaint];
        let meta2 = make_icy_meta_frame("John Coltrane - Blue Train");
        let audio3 = vec![0xCCu8; 7];

        let mut wire = Vec::new();
        wire.extend_from_slice(&audio1);
        wire.extend_from_slice(&meta1);
        wire.extend_from_slice(&audio2);
        wire.extend_from_slice(&meta2);
        wire.extend_from_slice(&audio3);

        // Feed in weird 5-byte chunks to verify state-machine boundary safety.
        let mut demux = IcyDemuxer::new(metaint);
        let mut audio_out = Vec::new();
        let mut titles = Vec::new();
        for chunk in wire.chunks(5) {
            for ev in demux.push(chunk) {
                match ev {
                    IcyEvent::Audio(a) => audio_out.extend_from_slice(&a),
                    IcyEvent::Metadata(m) => titles.push((m.artist, m.title)),
                }
            }
        }
        assert_eq!(audio_out.len(), metaint * 2 + 7);
        assert!(audio_out[..metaint].iter().all(|&b| b == 0xAA));
        assert!(audio_out[metaint..metaint * 2].iter().all(|&b| b == 0xBB));
        assert!(audio_out[metaint * 2..].iter().all(|&b| b == 0xCC));
        assert_eq!(
            titles,
            vec![
                ("Miles Davis".into(), "So What".into()),
                ("John Coltrane".into(), "Blue Train".into()),
            ]
        );
    }

    #[test]
    fn parallel_radio_recording_with_icy_song_splitting_and_playback_only_tags() {
        // Spawn two real local loopback ICY radio servers sending 2 songs each.
        let spawn_icy_station = |station_name: &'static str, song_a: &'static str, song_b: &'static str| {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let addr = listener.local_addr().expect("local addr");
            let handle = thread::spawn(move || {
                if let Ok((mut sock, _)) = listener.accept() {
                    let mut req_buf = [0u8; 1024];
                    let _ = sock.read(&mut req_buf);
                    let metaint = 256usize;
                    let header = format!(
                        "ICY 200 OK\r\nicy-name: {station_name}\r\nicy-genre: Jazz\r\nicy-br: 128\r\nicy-metaint: {metaint}\r\ncontent-type: audio/mpeg\r\n\r\n"
                    );
                    let _ = sock.write_all(header.as_bytes());
                    // Fake MPEG frame sync bytes (0xFF 0xFB ...) separated by ICY metadata blocks.
                    let mut frame_a = vec![0xFFu8, 0xFB, 0x90, 0x64];
                    frame_a.resize(metaint, 0x11);
                    let mut frame_b = vec![0xFFu8, 0xFB, 0x90, 0x64];
                    frame_b.resize(metaint, 0x22);
                    let _ = sock.write_all(&frame_a);
                    let _ = sock.write_all(&make_icy_meta_frame(song_a));
                    let _ = sock.write_all(&frame_a);
                    let _ = sock.write_all(&make_icy_meta_frame(song_b));
                    let _ = sock.write_all(&frame_b);
                    let _ = sock.flush();
                }
            });
            (format!("http://{addr}/live"), handle)
        };

        let (url1, h1) = spawn_icy_station("Jazz FM", "Bill Evans - Waltz for Debby", "Chet Baker - Almost Blue");
        let (url2, h2) = spawn_icy_station("Classical FM", "Bach - Cello Suite", "Debussy - Clair de Lune");

        let root = temp_test_dir("parallel_radio");
        let res = operation(
            &json!({
                "action": "record_parallel",
                "blocking": true,
                "duration_seconds": 5,
                "output_dir": root.join("out").display().to_string(),
                "stations": [
                    {"id": "jazz", "name": "Jazz FM", "url": url1, "auto_split_songs": true, "min_song_seconds": 0},
                    {"id": "classical", "name": "Classical FM", "url": url2, "auto_split_songs": true, "min_song_seconds": 0}
                ]
            }),
            &root,
        )
        .expect("parallel radio capture");
        let _ = h1.join();
        let _ = h2.join();

        assert_eq!(res["parallel_count"].as_u64(), Some(2));
        let receipts = res["receipts"].as_array().expect("receipts array");
        assert_eq!(receipts.len(), 2);
        for receipt in receipts {
            let songs = receipt["songs_saved"].as_array().expect("songs_saved");
            assert!(
                songs.len() >= 2,
                "expected ICY song splitting into >= 2 files, got: {receipt}"
            );
            for song in songs {
                let p = Path::new(song["path"].as_str().unwrap());
                assert!(p.exists(), "saved song file missing: {}", p.display());
                let raw = fs::read(p).expect("read saved mp3");
                assert!(raw.starts_with(b"ID3"), "expected playback-only ID3v2.3 header");
                let text = String::from_utf8_lossy(&raw);
                assert!(!text.contains("TENC"), "forbidden provenance frame TENC");
                assert!(!text.contains("TSSE"), "forbidden provenance frame TSSE");
            }
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn podcast_subscription_rss_download_deduplication_and_scheduled_execution() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let ep1_url = format!("http://{addr}/ep1.mp3");
        let ep2_url = format!("http://{addr}/ep2.mp3");
        let feed_xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Audio Engineering Weekly</title>
    <description>Broadcast DSP &amp; Acoustics</description>
    <item>
      <title>Episode 1: True Peak Limiting</title>
      <guid>ep-guid-001</guid>
      <enclosure url="{ep1_url}" type="audio/mpeg" length="512" />
      <pubDate>Mon, 01 Dec 2026 10:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Episode 2: Linear Phase EQ</title>
      <guid>ep-guid-002</guid>
      <enclosure url="{ep2_url}" type="audio/mpeg" length="512" />
      <pubDate>Mon, 08 Dec 2026 10:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>"#
        );

        let stop_srv = Arc::new(AtomicBool::new(false));
        let stop_c = stop_srv.clone();
        let feed_c = feed_xml.clone();
        let srv = thread::spawn(move || {
            let _ = listener.set_nonblocking(true);
            while !stop_c.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut sock, _)) => {
                        let _ = sock.set_nonblocking(false);
                        let mut req = [0u8; 2048];
                        let n = sock.read(&mut req).unwrap_or(0);
                        let req_s = String::from_utf8_lossy(&req[..n]);
                        let path = req_s
                            .lines()
                            .next()
                            .and_then(|l| l.split_whitespace().nth(1))
                            .unwrap_or("/");
                        if path == "/feed.xml" {
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/rss+xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                feed_c.len(),
                                feed_c
                            );
                            let _ = sock.write_all(resp.as_bytes());
                        } else {
                            let mut payload = vec![0xFFu8, 0xFB, 0x90, 0x64];
                            payload.resize(512, 0x5A);
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                payload.len()
                            );
                            let _ = sock.write_all(hdr.as_bytes());
                            let _ = sock.write_all(&payload);
                        }
                        let _ = sock.flush();
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        let root = temp_test_dir("podcast_sched");
        let out_dir = root.join("captures");
        let feed_url = format!("http://{addr}/feed.xml");

        operation(
            &json!({
                "action": "subscribe_podcast",
                "id": "audio-weekly",
                "name": "Audio Engineering Weekly",
                "feed_url": feed_url,
                "auto_download": true,
                "max_episodes_per_sync": 5,
                "output_dir": out_dir.display().to_string(),
            }),
            &root,
        )
        .expect("subscribe podcast");

        // Schedule a daily podcast sync due at t=1_000_000.
        operation(
            &json!({
                "action": "schedule_add",
                "id": "daily-pod",
                "name": "Daily Podcast Sync",
                "target_kind": "podcast_sync",
                "target": "audio-weekly",
                "recurrence": "daily",
                "run_at_epoch_secs": 1_000_000,
                "output_dir": out_dir.display().to_string(),
            }),
            &root,
        )
        .expect("schedule add");

        // Trigger due schedules at t=1_000_005: downloads both episodes & advances next_run by +86400s!
        let run1 = operation(
            &json!({
                "action": "schedule_run_due",
                "now_epoch_secs": 1_000_005,
                "output_dir": out_dir.display().to_string(),
            }),
            &root,
        )
        .expect("run due schedules");
        assert_eq!(run1["executed_count"].as_u64(), Some(1));
        assert_eq!(run1["daemon_mode"].as_bool(), Some(false));
        let receipt = &run1["receipts"][0];
        assert_eq!(receipt["status"].as_str(), Some("ok"));
        assert_eq!(receipt["next_run_epoch_secs"].as_u64(), Some(1_086_405));
        let downloaded = receipt["result"]["downloaded"].as_array().expect("downloaded");
        assert_eq!(downloaded.len(), 2);
        for ep in downloaded {
            assert!(Path::new(ep["path"].as_str().unwrap()).exists());
        }

        // Running download_podcasts again deduplicates both episodes cleanly!
        let run2 = operation(
            &json!({
                "action": "download_podcasts",
                "id": "audio-weekly",
                "output_dir": out_dir.display().to_string(),
            }),
            &root,
        )
        .expect("second sync");
        assert_eq!(
            run2["receipts"][0]["downloaded"].as_array().unwrap().len(),
            0
        );
        assert_eq!(run2["receipts"][0]["skipped_existing"].as_u64(), Some(2));

        stop_srv.store(true, Ordering::SeqCst);
        let _ = srv.join();
        let _ = fs::remove_dir_all(&root);
    }
}
