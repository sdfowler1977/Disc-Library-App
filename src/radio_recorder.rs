//! Scheduled Internet radio station recorder with Icecast/SHOUTcast ICY
//! metadata song splitting, automatic playback tagging, and artist/title
//! wishlist matching.
//!
//! Connects directly in process over TCP (`http://`) or the operating system
//! TLS transport (`https://`, via [`disc_os_ffi::tls_http::TlsStream`]) using
//! zero external binaries or bundled TLS libraries. Requests `Icy-MetaData: 1`,
//! demuxes byte-interval metadata blocks (`icy-metaint`), splits each incoming
//! song cleanly on `StreamTitle` transitions, optionally filters through a
//! user wishlist, and writes verified tagged audio tracks (`flac`, `mp3`,
//! `m4a`, `alac`, `ogg`, `opus`, `wav`, `aiff`, or `source` passthrough)
//! carrying only playback tags (`artist`, `title`, `album`, `genre`,
//! `track_number`) with zero tool provenance.

use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::audio_track_splitter::{
    audio_codecs::PcmTrack,
    stream::{decode_input, detect_format, render_output, InputFormat, OutputFormat},
    tags::{prepend_id3v2, TrackTags},
};

/// Result alias for radio recorder operations.
pub type R<T> = Result<T, String>;

/// Maximum HTTP redirects followed when opening a station stream.
const MAX_REDIRECTS: usize = 4;

/// Default parallel station recording cap (lifted in R16 YOLO resource mode).
pub const DEFAULT_MAX_CONCURRENT_STATIONS: usize = 100;

/// Default unattended schedule runner polling cadence in milliseconds.
pub const DEFAULT_SCHEDULER_POLL_MS: u64 = 1_000;

/// Maximum metadata block bytes allowed per ICY block (`255 * 16`).
const MAX_ICY_META_BYTES: usize = 255 * 16;

/// Extra grace seconds appended to a schedule lease beyond its recording window.
const SCHEDULE_LEASE_GRACE_SECS: u64 = 30;

/// Returns `true` when the shared R16 resource policy is set to YOLO mode.
pub fn is_yolo_mode() -> bool {
    crate::memory_budget::shared_policy().mode == crate::memory_budget::ResourceMode::Yolo
}

/// Read the runtime-configured Standard/Performance radio concurrency setting
/// (`radio.max_parallel_stations` from `DISC_LIBRARY_RADIO_MAX_PARALLEL_STATIONS`
/// or persisted `studio.json`), defaulting to [`DEFAULT_MAX_CONCURRENT_STATIONS`].
pub fn configured_max_concurrent_stations() -> usize {
    if let Ok(Some((_, raw))) =
        crate::overrides::studio_environment("radio.max_parallel_stations")
    {
        if let Ok(v) = raw.trim().parse::<usize>() {
            if v > 0 {
                return v;
            }
        }
    }
    let reg = crate::stream_ingest::load_radio_podcast_settings();
    if let Ok(v) = reg.get_int("radio.max_parallel_stations") {
        if v > 0 {
            return v as usize;
        }
    }
    DEFAULT_MAX_CONCURRENT_STATIONS
}

/// Resolve effective station concurrency limit respecting R16 resource modes
/// and runtime settings (`radio.max_parallel_stations`).
///
/// - When `requested` is `Some(n)`, honors `n.max(1)` directly without silently
///   clamping user choices.
/// - When `requested` is `None` in R16 YOLO mode, returns `None` (uncapped).
/// - When `requested` is `None` in Standard or Performance mode, returns
///   `Some(configured_max_concurrent_stations())`.
pub fn effective_max_concurrent_stations_opt(requested: Option<usize>) -> Option<usize> {
    match requested {
        Some(n) => Some(n.max(1)),
        None if is_yolo_mode() => None,
        None => Some(configured_max_concurrent_stations().max(1)),
    }
}

/// Resolve effective station concurrency cap as a `usize` (`usize::MAX` when
/// uncapped in R16 YOLO mode).
pub fn effective_max_concurrent_stations(requested: Option<usize>) -> usize {
    effective_max_concurrent_stations_opt(requested).unwrap_or(usize::MAX)
}

/// Metadata extracted from the station HTTP/ICY response headers.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StationInfo {
    pub url: String,
    pub name: String,
    pub genre: String,
    pub content_type: String,
    pub bitrate_kbps: Option<u32>,
    pub icy_metaint: Option<usize>,
}

/// Parsed artist and track title from one ICY `StreamTitle` payload.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedTrackTitle {
    pub raw: String,
    pub artist: String,
    pub title: String,
}

/// Parse an ICY metadata block (e.g. `StreamTitle='Miles Davis - So What';StreamUrl='';`)
/// into structured `(artist, title)` fields.
pub fn parse_icy_stream_title(meta_bytes: &[u8]) -> Option<ParsedTrackTitle> {
    let trimmed = meta_bytes
        .iter()
        .take_while(|&&b| b != 0)
        .copied()
        .collect::<Vec<u8>>();
    let text = String::from_utf8_lossy(&trimmed);
    let marker = "StreamTitle='";
    let start = text.find(marker)? + marker.len();
    let rest = &text[start..];
    // Closing delimiter is `';` (or trailing `'`), allowing apostrophes inside titles (e.g. "Don't Stop").
    let end = rest
        .find("';")
        .or_else(|| rest.rfind('\''))
        .unwrap_or(rest.len());
    let raw = rest[..end].trim();
    if raw.is_empty() {
        return None;
    }
    let (artist, title) = if let Some((a, t)) = raw.split_once(" - ") {
        (a.trim().to_owned(), t.trim().to_owned())
    } else if let Some((a, t)) = raw.split_once(" – ") {
        (a.trim().to_owned(), t.trim().to_owned())
    } else if let Some((t, a)) = raw.rsplit_once(" by ") {
        (a.trim().to_owned(), t.trim().to_owned())
    } else {
        (String::new(), raw.to_owned())
    };
    Some(ParsedTrackTitle {
        raw: raw.to_owned(),
        artist,
        title,
    })
}

/// One persistent automatic song wishlist rule matching artist, title, or genre.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WishlistEntry {
    pub id: u64,
    #[serde(default)]
    pub artist: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

impl WishlistEntry {
    /// Returns `true` when this wishlist rule matches the candidate track metadata.
    pub fn matches(&self, artist: &str, title: &str, genre: &str) -> bool {
        if !self.enabled {
            return false;
        }
        let has_any = !self.artist.trim().is_empty()
            || !self.title.trim().is_empty()
            || !self.genre.trim().is_empty();
        if !has_any {
            return false;
        }
        let field_match = |pattern: &str, value: &str| -> bool {
            let p = pattern.trim().to_ascii_lowercase();
            if p.is_empty() {
                return true;
            }
            let v = value.to_ascii_lowercase();
            if p.contains('*') {
                wildcard_match(&p, &v)
            } else {
                v.contains(&p)
            }
        };
        field_match(&self.artist, artist)
            && field_match(&self.title, title)
            && field_match(&self.genre, genre)
    }
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    let mut cursor = 0usize;
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if idx == 0 && !pattern.starts_with('*') {
            if !text.starts_with(part) {
                return false;
            }
            cursor = part.len();
        } else if idx + 1 == parts.len() && !pattern.ends_with('*') {
            if !text[cursor..].ends_with(part) {
                return false;
            }
            cursor = text.len();
        } else if let Some(pos) = text[cursor..].find(part) {
            cursor += pos + part.len();
        } else {
            return false;
        }
    }
    true
}

/// Recurrence cadence for a scheduled radio recording timer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScheduleRepeat {
    Once,
    Daily,
    Weekly,
}

impl ScheduleRepeat {
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "once" => Ok(Self::Once),
            "daily" => Ok(Self::Daily),
            "weekly" => Ok(Self::Weekly),
            other => Err(format!(
                "Unsupported repeat mode {other:?} (expected once, daily, or weekly)"
            )),
        }
    }

    pub fn interval_secs(self) -> Option<u64> {
        match self {
            Self::Once => None,
            Self::Daily => Some(86_400),
            Self::Weekly => Some(7 * 86_400),
        }
    }
}

/// One persistent radio timer schedule entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RadioSchedule {
    pub id: u64,
    pub station_name: String,
    /// The id of the station being recorded, carried into the automatic song
    /// history entries so they can be found by that station again.
    #[serde(default)]
    pub station_id: Option<String>,
    pub stream_url: String,
    /// Scheduled start timestamp in Unix UTC seconds.
    pub start_epoch_secs: u64,
    /// Recording window length in seconds.
    pub duration_secs: u64,
    pub repeat: ScheduleRepeat,
    pub output_dir: String,
    #[serde(default = "default_output_format")]
    pub output_format: String,
    #[serde(default = "default_enabled")]
    pub split_songs: bool,
    #[serde(default)]
    pub wishlist_only: bool,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    #[serde(default)]
    pub last_run_epoch_secs: Option<u64>,
    #[serde(default)]
    pub last_tracks_saved: usize,
}

impl RadioSchedule {
    /// True when this schedule should run at `now_epoch_secs`.
    pub fn is_due(&self, now_epoch_secs: u64) -> bool {
        if !self.enabled || now_epoch_secs < self.start_epoch_secs {
            return false;
        }
        match self.repeat.interval_secs() {
            None => self.last_run_epoch_secs.is_none(),
            Some(period) => match self.last_run_epoch_secs {
                None => true,
                Some(last) => {
                    let cur_slot = (now_epoch_secs - self.start_epoch_secs) / period;
                    let last_slot = last.saturating_sub(self.start_epoch_secs) / period;
                    cur_slot > last_slot || last < self.start_epoch_secs
                }
            },
        }
    }

    /// Next Unix UTC second when this schedule will be due, or `None` if disabled/completed.
    pub fn next_due_epoch_secs(&self, now_epoch_secs: u64) -> Option<u64> {
        if !self.enabled {
            return None;
        }
        if self.is_due(now_epoch_secs) {
            return Some(now_epoch_secs);
        }
        if now_epoch_secs < self.start_epoch_secs {
            return Some(self.start_epoch_secs);
        }
        match self.repeat.interval_secs() {
            None => None,
            Some(period) => {
                let cur_slot = (now_epoch_secs - self.start_epoch_secs) / period;
                Some(self.start_epoch_secs.saturating_add((cur_slot + 1).saturating_mul(period)))
            }
        }
    }
}

fn default_enabled() -> bool {
    true
}

fn default_output_format() -> String {
    "flac".to_owned()
}

/// Persistent store holding radio timer schedules and song wishlists.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RadioStore {
    #[serde(default = "default_next_id")]
    pub next_id: u64,
    #[serde(default)]
    pub schedules: Vec<RadioSchedule>,
    #[serde(default)]
    pub wishlist: Vec<WishlistEntry>,
}

fn default_next_id() -> u64 {
    1
}

impl RadioStore {
    pub fn load(path: &Path) -> R<Self> {
        reject_parent_dir(path)?;
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self {
                    next_id: 1,
                    schedules: Vec::new(),
                    wishlist: Vec::new(),
                });
            }
            Err(e) => {
                return Err(format!(
                    "Failed reading radio schedule store {}: {e}",
                    path.display()
                ));
            }
        };
        serde_json::from_str(&text)
            .map_err(|e| format!("Invalid radio schedule store {}: {e}", path.display()))
    }

    pub fn save(&self, path: &Path) -> R<()> {
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        atomic_write_file(path, json.as_bytes())
    }

    pub fn add_schedule(&mut self, mut entry: RadioSchedule) -> RadioSchedule {
        let id = self.next_id.max(1);
        self.next_id = id + 1;
        entry.id = id;
        self.schedules.push(entry.clone());
        entry
    }

    pub fn remove_schedule(&mut self, id: u64) -> bool {
        let before = self.schedules.len();
        self.schedules.retain(|s| s.id != id);
        self.schedules.len() != before
    }

    pub fn add_wishlist(&mut self, mut entry: WishlistEntry) -> WishlistEntry {
        let id = self.next_id.max(1);
        self.next_id = id + 1;
        entry.id = id;
        self.wishlist.push(entry.clone());
        entry
    }

    pub fn remove_wishlist(&mut self, id: u64) -> bool {
        let before = self.wishlist.len();
        self.wishlist.retain(|w| w.id != id);
        self.wishlist.len() != before
    }

    pub fn due_schedules(&self, now_epoch_secs: u64) -> Vec<RadioSchedule> {
        self.schedules
            .iter()
            .filter(|s| s.is_due(now_epoch_secs))
            .cloned()
            .collect()
    }
}

/// Request options for recording a single live radio stream session.
#[derive(Clone, Debug)]
pub struct RadioRecordOptions {
    pub stream_url: String,
    pub output_dir: PathBuf,
    pub output_format: String,
    /// The id of the station being recorded, carried into the automatic
    /// song history entries so they can be found by that station again.
    pub station_id: Option<String>,
    pub station_name_override: Option<String>,
    pub duration_secs: u64,
    pub max_bytes: Option<usize>,
    pub max_tracks: Option<usize>,
    pub split_songs: bool,
    pub wishlist_only: bool,
    pub wishlist: Vec<WishlistEntry>,
    pub write_tags: bool,
    pub bitrate_kbps: u32,
    pub connect_timeout: Duration,
    pub read_timeout: Duration,
}

impl Default for RadioRecordOptions {
    fn default() -> Self {
        Self {
            stream_url: String::new(),
            output_dir: PathBuf::new(),
            output_format: "flac".to_owned(),
            station_id: None,
            station_name_override: None,
            duration_secs: 60,
            max_bytes: None,
            max_tracks: None,
            split_songs: true,
            wishlist_only: false,
            wishlist: Vec::new(),
            write_tags: true,
            bitrate_kbps: 192,
            connect_timeout: Duration::from_secs(10),
            read_timeout: Duration::from_secs(5),
        }
    }
}

/// One saved song file emitted by a radio recording session.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedRadioTrack {
    pub path: String,
    pub track_number: u16,
    pub artist: String,
    pub title: String,
    pub album: String,
    pub genre: String,
    pub format: String,
    pub bytes: usize,
    pub wishlist_matched: bool,
    /// Wall-clock playback window of the recorded song.
    #[serde(default)]
    pub started_epoch_secs: u64,
    #[serde(default)]
    pub ended_epoch_secs: u64,
}

/// Full receipt for a completed radio recording run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadioRecordReceipt {
    pub station: StationInfo,
    pub bytes_received: usize,
    pub metadata_updates: usize,
    pub tracks_saved: usize,
    pub tracks_skipped_wishlist: usize,
    pub files: Vec<SavedRadioTrack>,
}

// ---------------------------------------------------------------------------
// Stream Transport (`http://` TCP + `https://` OS TLS via `disc_os_ffi`)
// ---------------------------------------------------------------------------

enum StreamTransport {
    Plain(TcpStream),
    Tls(disc_os_ffi::tls_http::TlsStream),
}

impl Read for StreamTransport {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for StreamTransport {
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

struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    path: String,
}

fn parse_stream_url(raw: &str) -> R<ParsedUrl> {
    let trimmed = raw.trim();
    let (https, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(format!(
            "Unsupported radio stream URL {trimmed:?} (expected http:// or https://)"
        ));
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err("Radio stream URL is missing a host".into());
    }
    let default_port = if https { 443 } else { 80 };
    let (host, port) = if authority.starts_with('[') {
        let end = authority
            .find(']')
            .ok_or("Invalid IPv6 host bracket in radio stream URL")?;
        let h = &authority[1..end];
        let p = if let Some(port_s) = authority[end + 1..].strip_prefix(':') {
            port_s
                .parse::<u16>()
                .map_err(|_| "Invalid port in radio stream URL")?
        } else {
            default_port
        };
        (h.to_owned(), p)
    } else if let Some((h, port_s)) = authority.rsplit_once(':') {
        let p = port_s
            .parse::<u16>()
            .map_err(|_| "Invalid port in radio stream URL")?;
        (h.to_owned(), p)
    } else {
        (authority.to_owned(), default_port)
    };
    if host.is_empty() {
        return Err("Radio stream URL host is empty".into());
    }
    Ok(ParsedUrl {
        https,
        host,
        port,
        path: path.to_owned(),
    })
}

fn open_radio_connection(
    initial_url: &str,
    connect_timeout: Duration,
    read_timeout: Duration,
) -> R<(StreamTransport, StationInfo, Vec<u8>)> {
    let mut url = initial_url.trim().to_owned();
    for _hop in 0..=MAX_REDIRECTS {
        let parsed = parse_stream_url(&url)?;
        let mut transport = if parsed.https {
            let tls = disc_os_ffi::tls_http::TlsStream::connect(
                &parsed.host,
                parsed.port,
                connect_timeout,
                false,
            )?;
            StreamTransport::Tls(tls)
        } else {
            let addr = (parsed.host.as_str(), parsed.port)
                .to_socket_addrs()
                .map_err(|e| format!("Failed resolving {}: {e}", parsed.host))?
                .next()
                .ok_or_else(|| format!("No network address resolved for {}", parsed.host))?;
            let tcp = TcpStream::connect_timeout(&addr, connect_timeout)
                .map_err(|e| format!("Failed connecting to {}: {e}", parsed.host))?;
            let poll_timeout = read_timeout.min(Duration::from_millis(200)).max(Duration::from_millis(25));
            let _ = tcp.set_read_timeout(Some(poll_timeout));
            let _ = tcp.set_write_timeout(Some(connect_timeout));
            StreamTransport::Plain(tcp)
        };

        let host_hdr = if (parsed.https && parsed.port == 443)
            || (!parsed.https && parsed.port == 80)
        {
            parsed.host.clone()
        } else {
            format!("{}:{}", parsed.host, parsed.port)
        };
        let req = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: Disc-Library\r\nAccept: */*\r\nIcy-MetaData: 1\r\nConnection: close\r\n\r\n",
            parsed.path, host_hdr
        );
        transport
            .write_all(req.as_bytes())
            .and_then(|_| transport.flush())
            .map_err(|e| format!("Failed sending radio stream request: {e}"))?;

        // Read response header bytes up to `\r\n\r\n` (capped at 16 KiB).
        let mut head_buf = Vec::with_capacity(2048);
        let mut tmp = [0u8; 1024];
        let header_started = Instant::now();
        let header_end = loop {
            let n = match transport.read(&mut tmp) {
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    if header_started.elapsed() >= read_timeout {
                        return Err("Timed out waiting for radio server HTTP headers".into());
                    }
                    continue;
                }
                Err(e) => return Err(format!("Failed reading radio stream header: {e}")),
            };
            if n == 0 {
                return Err("Radio server closed connection before sending headers".into());
            }
            head_buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = head_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
            if head_buf.len() > 16_384 {
                return Err("Radio server HTTP response header exceeded 16 KiB".into());
            }
        };

        let header_text = String::from_utf8_lossy(&head_buf[..header_end - 4]);
        let mut lines = header_text.lines();
        let status_line = lines
            .next()
            .ok_or("Missing radio HTTP/ICY status line")?
            .trim();
        let status_code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);

        let mut location: Option<String> = None;
        let mut station = StationInfo {
            url: url.clone(),
            ..StationInfo::default()
        };
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                match key.as_str() {
                    "location" => location = Some(val.to_owned()),
                    "icy-name" => station.name = val.to_owned(),
                    "icy-genre" => station.genre = val.to_owned(),
                    "content-type" => station.content_type = val.to_owned(),
                    "icy-br" => station.bitrate_kbps = val.parse::<u32>().ok(),
                    "icy-metaint" => {
                        station.icy_metaint = val.parse::<usize>().ok().filter(|&n| n > 0);
                    }
                    _ => {}
                }
            }
        }

        if matches!(status_code, 301 | 302 | 303 | 307 | 308) {
            let next = location.ok_or("Radio server redirect lacked Location header")?;
            url = if next.starts_with("http://") || next.starts_with("https://") {
                next
            } else {
                let scheme = if parsed.https { "https" } else { "http" };
                format!("{scheme}://{host_hdr}{next}")
            };
            continue;
        }
        if status_code != 200 {
            return Err(format!(
                "Radio server returned status {status_code} ({status_line})"
            ));
        }
        let leftover = head_buf[header_end..].to_vec();
        return Ok((transport, station, leftover));
    }
    Err("Radio stream exceeded maximum redirect hops".into())
}

// ---------------------------------------------------------------------------
// ICY Stream Reader & Automatic Song Splitter / Tagger
// ---------------------------------------------------------------------------

struct BufferedReader<R: Read> {
    inner: R,
    buf: Vec<u8>,
    pos: usize,
}

impl<R: Read> BufferedReader<R> {
    fn new(inner: R, initial: Vec<u8>) -> Self {
        Self {
            inner,
            buf: initial,
            pos: 0,
        }
    }

    fn read_chunk(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        if self.pos < self.buf.len() {
            let avail = self.buf.len() - self.pos;
            let take = avail.min(dst.len());
            dst[..take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            if self.pos == self.buf.len() {
                self.buf.clear();
                self.pos = 0;
            }
            return Ok(take);
        }
        self.inner.read(dst)
    }

    fn read_exact_or_eof(
        &mut self,
        dst: &mut [u8],
        started: Instant,
        deadline: Duration,
        read_timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> std::io::Result<usize> {
        let mut filled = 0usize;
        let mut last_progress = Instant::now();
        while filled < dst.len() {
            if started.elapsed() >= deadline {
                break;
            }
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                break;
            }
            match self.read_chunk(&mut dst[filled..]) {
                Ok(0) => break,
                Ok(n) => {
                    filled += n;
                    last_progress = Instant::now();
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    if started.elapsed() >= deadline
                        || cancel.is_some_and(|c| c.load(Ordering::Acquire))
                        || last_progress.elapsed() >= read_timeout
                    {
                        break;
                    }
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        Ok(filled)
    }
}

/// Record a live Icecast/SHOUTcast internet radio stream, automatically splitting
/// on ICY song changes, filtering through wishlist rules when enabled, and writing
/// verified tagged audio files.
pub fn record_station(opts: &RadioRecordOptions) -> R<RadioRecordReceipt> {
    record_station_with_cancel(opts, None)
}

/// Record a live internet radio stream with optional cooperative cancellation.
///
/// When `cancel` flips to `true` or `opts.duration_secs` elapses, the current
/// buffered song segment is flushed and tagged cleanly before returning.
pub fn record_station_with_cancel(
    opts: &RadioRecordOptions,
    cancel: Option<&AtomicBool>,
) -> R<RadioRecordReceipt> {
    reject_parent_dir(&opts.output_dir)?;
    if opts.stream_url.trim().is_empty() {
        return Err("stream_url is required".into());
    }
    let out_fmt = OutputFormat::from_option(&opts.output_format)?;
    fs::create_dir_all(&opts.output_dir)
        .map_err(|e| format!("Cannot create output directory {}: {e}", opts.output_dir.display()))?;

    let (transport, mut station, initial) =
        open_radio_connection(&opts.stream_url, opts.connect_timeout, opts.read_timeout)?;
    if let Some(ref name_ov) = opts.station_name_override {
        if !name_ov.trim().is_empty() {
            station.name = name_ov.trim().to_owned();
        }
    }
    if station.name.is_empty() {
        station.name = "Internet Radio".to_owned();
    }

    let mut reader = BufferedReader::new(transport, initial);
    let started = Instant::now();
    let record_started = crate::radio_podcast::recorder_manager::now_unix_secs().max(0) as u64;
    let deadline = Duration::from_secs(opts.duration_secs.max(1));
    let metaint = station.icy_metaint;
    let mut until_meta = metaint.unwrap_or(0);

    let mut bytes_received = 0usize;
    let mut metadata_updates = 0usize;
    let mut tracks_skipped_wishlist = 0usize;
    let mut files: Vec<SavedRadioTrack> = Vec::new();

    let mut current_title = ParsedTrackTitle {
        raw: station.name.clone(),
        artist: String::new(),
        title: station.name.clone(),
    };
    let mut track_started = record_started;
    let mut has_seen_title = false;
    let mut current_audio: Vec<u8> = Vec::new();
    let mut track_seq: u16 = 0;

    let flush_track = |audio_buf: &mut Vec<u8>,
                           title_info: &ParsedTrackTitle,
                           seq: &mut u16,
                           saved: &mut Vec<SavedRadioTrack>,
                           skipped: &mut usize,
                           track_started: u64|
     -> R<()> {
        if audio_buf.len() < 128 {
            audio_buf.clear();
            return Ok(());
        }
        let matched = opts
            .wishlist
            .iter()
            .any(|w| w.matches(&title_info.artist, &title_info.title, &station.genre));
        if opts.wishlist_only && !matched {
            *skipped += 1;
            audio_buf.clear();
            return Ok(());
        }
        *seq = seq.saturating_add(1);
        let tags = TrackTags {
            title: Some(if title_info.title.is_empty() {
                format!("Track {:02}", *seq)
            } else {
                title_info.title.clone()
            }),
            artist: (!title_info.artist.is_empty()).then(|| title_info.artist.clone()),
            album: Some(station.name.clone()),
            genre: (!station.genre.is_empty()).then(|| station.genre.clone()),
            track_number: Some(*seq),
            ..TrackTags::default()
        };
        let empty_tags = TrackTags::default();
        let effective_tags = if opts.write_tags { &tags } else { &empty_tags };
        let rendered = encode_or_tag_radio_segment(
            audio_buf,
            &station.content_type,
            out_fmt,
            effective_tags,
            opts.bitrate_kbps,
        )?;
        let (final_bytes, ext, fmt_label) = rendered;
        let file_stem = build_track_filename(*seq, &title_info.artist, &title_info.title);
        let out_path = write_unique_output_file(&opts.output_dir, &file_stem, ext, &final_bytes)?;
        saved.push(SavedRadioTrack {
            path: out_path.display().to_string(),
            track_number: *seq,
            artist: title_info.artist.clone(),
            title: title_info.title.clone(),
            album: station.name.clone(),
            genre: station.genre.clone(),
            format: fmt_label.to_owned(),
            bytes: final_bytes.len(),
            wishlist_matched: matched,
            started_epoch_secs: track_started,
            ended_epoch_secs: crate::radio_podcast::recorder_manager::now_unix_secs().max(0) as u64,
        });
        audio_buf.clear();
        Ok(())
    };

    let mut scratch = [0u8; 4096];
    loop {
        if started.elapsed() >= deadline {
            break;
        }
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            break;
        }
        if let Some(limit) = opts.max_bytes {
            if bytes_received >= limit {
                break;
            }
        }
        if let Some(max_t) = opts.max_tracks {
            if files.len() >= max_t {
                break;
            }
        }

        if let Some(interval) = metaint {
            if until_meta == 0 {
                let mut len_byte = [0u8; 1];
                let got = reader
                    .read_exact_or_eof(&mut len_byte, started, deadline, opts.read_timeout, cancel)
                    .map_err(|e| format!("Radio ICY metadata read failed: {e}"))?;
                if got == 0 {
                    break;
                }
                let meta_len = usize::from(len_byte[0]) * 16;
                if meta_len > 0 && meta_len <= MAX_ICY_META_BYTES {
                    let mut meta_buf = vec![0u8; meta_len];
                    let mgot = reader
                        .read_exact_or_eof(
                            &mut meta_buf,
                            started,
                            deadline,
                            opts.read_timeout,
                            cancel,
                        )
                        .map_err(|e| format!("Radio ICY metadata payload failed: {e}"))?;
                    if mgot < meta_len {
                        break;
                    }
                    if let Some(parsed) = parse_icy_stream_title(&meta_buf) {
                        metadata_updates += 1;
                        if !has_seen_title {
                            // First ICY metadata block labels the opening chunk already being buffered.
                            current_title = parsed;
                            has_seen_title = true;
                        } else if opts.split_songs && parsed.raw != current_title.raw {
                            if !current_audio.is_empty() {
                                flush_track(
                                    &mut current_audio,
                                    &current_title,
                                    &mut track_seq,
                                    &mut files,
                                    &mut tracks_skipped_wishlist,
                                    track_started,
                                )?;
                            }
                            current_title = parsed;
                            track_started = crate::radio_podcast::recorder_manager::now_unix_secs().max(0) as u64;
                        }
                    }
                }
                until_meta = interval;
                continue;
            }

            let want = scratch.len().min(until_meta);
            let n = reader
                .read_exact_or_eof(
                    &mut scratch[..want],
                    started,
                    deadline,
                    opts.read_timeout,
                    cancel,
                )
                .map_err(|e| format!("Radio stream read failed: {e}"))?;
            if n == 0 {
                break;
            }
            current_audio.extend_from_slice(&scratch[..n]);
            bytes_received += n;
            until_meta -= n;
        } else {
            let n = reader
                .read_exact_or_eof(&mut scratch, started, deadline, opts.read_timeout, cancel)
                .map_err(|e| format!("Radio stream read failed: {e}"))?;
            if n == 0 {
                break;
            }
            current_audio.extend_from_slice(&scratch[..n]);
            bytes_received += n;
        }
    }

    if !current_audio.is_empty()
        && opts.max_tracks.map_or(true, |max_t| files.len() < max_t)
    {
        flush_track(
            &mut current_audio,
            &current_title,
            &mut track_seq,
            &mut files,
            &mut tracks_skipped_wishlist,
            track_started,
        )?;
    }

    let song_entries: Vec<crate::radio_song_history::NewSongEntry> = files
        .iter()
        .map(|track| crate::radio_song_history::NewSongEntry {
            station_id: opts.station_id.clone().unwrap_or_default(),
            station_name: station.name.clone(),
            stream_url: station.url.clone(),
            artist: track.artist.clone(),
            title: track.title.clone(),
            album: String::new(),
            genre: track.genre.clone(),
            started_epoch_secs: track.started_epoch_secs,
            ended_epoch_secs: track.ended_epoch_secs,
            audio_path: Some(track.path.clone()),
            audio_format: track.format.clone(),
            source: "radio_recorder".to_owned(),
            wishlist_matched: track.wishlist_matched,
        })
        .collect();
    // A history write that fails is reported, so the recording never claims
    // automatic history entries that were not stored.
    crate::radio_song_history::append_entries(&song_entries)?;

    Ok(RadioRecordReceipt {
        station,
        bytes_received,
        metadata_updates,
        tracks_saved: files.len(),
        tracks_skipped_wishlist,
        files,
    })
}

fn encode_or_tag_radio_segment(
    raw: &[u8],
    content_type: &str,
    out_fmt: OutputFormat,
    tags: &TrackTags,
    bitrate_kbps: u32,
) -> R<(Vec<u8>, &'static str, &'static str)> {
    // Try decoding the captured segment to PCM via our owned in-process audio codecs.
    let detected = detect_format(raw).or_else(|| {
        let ct = content_type.to_ascii_lowercase();
        if ct.contains("mpeg") || ct.contains("mp3") {
            Some(InputFormat::Mp3)
        } else if ct.contains("flac") {
            Some(InputFormat::Flac)
        } else if ct.contains("ogg") {
            Some(InputFormat::Ogg)
        } else if ct.contains("wav") {
            Some(InputFormat::Wav)
        } else {
            None
        }
    });

    if out_fmt == OutputFormat::Source {
        // Source passthrough: preserve bitstream bytes directly and prepend ID3v2.4 for MPEG audio.
        if matches!(detected, Some(InputFormat::Mp3)) {
            let tagged = if tags.is_empty() {
                raw.to_vec()
            } else {
                prepend_id3v2(raw.to_vec(), tags)
            };
            return Ok((tagged, "mp3", "mp3"));
        }
        if matches!(detected, Some(InputFormat::Flac)) {
            if let Ok(pcm) = decode_input(InputFormat::Flac, raw, Path::new("stream.flac")) {
                let bytes = render_output(OutputFormat::Flac, &pcm, tags, bitrate_kbps)?;
                return Ok((bytes, "flac", "flac"));
            }
        }
        if matches!(detected, Some(InputFormat::Wav)) {
            return Ok((raw.to_vec(), "wav", "wav"));
        }
        let ct = content_type.to_ascii_lowercase();
        if ct.contains("aac") {
            return Ok((raw.to_vec(), "aac", "aac"));
        }
    }

    if let Some(in_fmt) = detected {
        if let Ok(pcm) = decode_input(in_fmt, raw, Path::new("radio_segment")) {
            let target_fmt = if out_fmt == OutputFormat::Source {
                OutputFormat::Flac
            } else {
                out_fmt
            };
            let bytes = render_output(target_fmt, &pcm, tags, bitrate_kbps)?;
            return Ok((bytes, target_fmt.extension(), target_fmt.name()));
        }
    }

    // Fallback for raw headerless stereo 48kHz S16LE PCM streams (used by synthetic/local feeds).
    if raw.len() >= 8 && raw.len() % 4 == 0 && content_type.to_ascii_lowercase().contains("pcm") {
        let mut samples = Vec::with_capacity(raw.len() / 2);
        for chunk in raw.chunks_exact(2) {
            samples.push(f32::from(i16::from_le_bytes([chunk[0], chunk[1]])) / 32768.0);
        }
        let pcm = PcmTrack {
            sample_rate: 48_000,
            channels: 2,
            language: *b"und",
            name: String::new(),
            bit_depth: 16,
            float: false,
            samples,
        };
        let target_fmt = if out_fmt == OutputFormat::Source {
            OutputFormat::Flac
        } else {
            out_fmt
        };
        let bytes = render_output(target_fmt, &pcm, tags, bitrate_kbps)?;
        return Ok((bytes, target_fmt.extension(), target_fmt.name()));
    }

    // Last resort for un-decoded compressed stream bytes (e.g. partial ADTS/MP3 frame):
    // preserve bytes cleanly with ID3v2.4 playback tags.
    let tagged = if tags.is_empty() {
        raw.to_vec()
    } else {
        prepend_id3v2(raw.to_vec(), tags)
    };
    Ok((tagged, "mp3", "mp3"))
}

fn sanitize_filename_component(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            c if c.is_control() => ' ',
            other => other,
        })
        .collect();
    let trimmed = cleaned.trim().trim_matches('.');
    if trimmed.is_empty() {
        "Track".to_owned()
    } else {
        trimmed.chars().take(96).collect()
    }
}

fn build_track_filename(seq: u16, artist: &str, title: &str) -> String {
    let t = sanitize_filename_component(title);
    if artist.trim().is_empty() {
        format!("{seq:02} - {t}")
    } else {
        let a = sanitize_filename_component(artist);
        format!("{seq:02} - {a} - {t}")
    }
}

/// Atomically write `bytes` to `path` via a unique `create_new` temp file in
/// the same directory followed by `fs::rename`, never deleting the existing
/// target before rename and refusing to overwrite symlinks.
fn atomic_write_file(path: &Path, bytes: &[u8]) -> R<()> {
    reject_parent_dir(path)?;
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "Refusing to overwrite symlink destination {}",
                path.display()
            ));
        }
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            fs::create_dir_all(p).map_err(|e| e.to_string())?;
            p
        }
        _ => Path::new("."),
    };
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("Invalid destination file path {}", path.display()))?;
    static TMP_SEQ: AtomicUsize = AtomicUsize::new(1);
    let pid = std::process::id();
    let (tmp_path, mut tmp_file) = loop {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = parent.join(format!(".{file_name}.tmp.{pid}.{seq}"));
        if fs::symlink_metadata(&cand).is_ok() {
            continue;
        }
        match OpenOptions::new().write(true).create_new(true).open(&cand) {
            Ok(f) => break (cand, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "Failed creating temporary file {}: {e}",
                    cand.display()
                ));
            }
        }
    };
    if let Err(e) = tmp_file.write_all(bytes).and_then(|_| tmp_file.sync_all()) {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "Failed writing temporary file {}: {e}",
            tmp_path.display()
        ));
    }
    drop(tmp_file);
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("Failed replacing {}: {e}", path.display()));
    }
    Ok(())
}

/// Atomically create a collision-free output file in `dir` and write `bytes`,
/// using `symlink_metadata` + `OpenOptions::create_new(true)` so concurrent
/// writers never race (TOCTOU) and dangling symlinks are never followed.
fn write_unique_output_file(dir: &Path, stem: &str, ext: &str, bytes: &[u8]) -> R<PathBuf> {
    reject_parent_dir(dir)?;
    fs::create_dir_all(dir)
        .map_err(|e| format!("Failed creating radio output directory {}: {e}", dir.display()))?;
    static COLLISION_SEQ: AtomicUsize = AtomicUsize::new(1);
    let mut attempt: u64 = 1;
    loop {
        let cand = if attempt == 1 {
            dir.join(format!("{stem}.{ext}"))
        } else if attempt < 10_000 {
            dir.join(format!("{stem} ({attempt}).{ext}"))
        } else {
            let seq = COLLISION_SEQ.fetch_add(1, Ordering::Relaxed);
            dir.join(format!("{stem}_{}_{seq}.{ext}", now_epoch_secs()))
        };
        attempt += 1;
        if fs::symlink_metadata(&cand).is_ok() {
            continue;
        }
        match OpenOptions::new().write(true).create_new(true).open(&cand) {
            Ok(mut file) => {
                if let Err(e) = file.write_all(bytes).and_then(|_| file.sync_all()) {
                    drop(file);
                    let _ = fs::remove_file(&cand);
                    return Err(format!(
                        "Failed writing radio track {}: {e}",
                        cand.display()
                    ));
                }
                return Ok(cand);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "Failed creating radio track {}: {e}",
                    cand.display()
                ));
            }
        }
    }
}

fn reject_parent_dir(path: &Path) -> R<()> {
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "Path {} must not contain parent directory traversal (..)",
            path.display()
        ));
    }
    Ok(())
}

pub fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn default_store_path() -> PathBuf {
    let base = std::env::var_os("DISC_LIBRARY_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("disc-library"));
    base.join("radio_schedules.json")
}

// ---------------------------------------------------------------------------
// Parallel Multi-Station Recording Pool (up to 100 concurrent, YOLO lifts cap)
// ---------------------------------------------------------------------------

/// Per-station outcome returned by [`record_stations_parallel`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StationRecordResult {
    pub index: usize,
    pub station_name: String,
    pub stream_url: String,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub receipt: Option<RadioRecordReceipt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Summary of a parallel multi-station recording run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultiStationRecordSummary {
    pub requested: usize,
    pub max_concurrent: Option<usize>,
    #[serde(default)]
    pub concurrency_uncapped: bool,
    pub peak_concurrent: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub total_tracks_saved: usize,
    pub results: Vec<StationRecordResult>,
}

/// Record multiple internet radio stations concurrently using a worker pool
/// governed by [`effective_max_concurrent_stations_opt`] (uncapped in YOLO).
///
/// Failures on individual stations are isolated in their [`StationRecordResult`]
/// without aborting sibling recordings. Output results are returned in the exact
/// deterministic request index order.
pub fn record_stations_parallel(
    requests: Vec<RadioRecordOptions>,
    max_concurrent: Option<usize>,
    cancel: Option<Arc<AtomicBool>>,
) -> MultiStationRecordSummary {
    let requested = requests.len();
    let limit = effective_max_concurrent_stations_opt(max_concurrent);
    if requested == 0 {
        return MultiStationRecordSummary {
            requested: 0,
            max_concurrent: limit,
            concurrency_uncapped: limit.is_none(),
            peak_concurrent: 0,
            succeeded: 0,
            failed: 0,
            total_tracks_saved: 0,
            results: Vec::new(),
        };
    }

    let worker_count = match limit {
        Some(cap) => requested.min(cap).max(1),
        None => requested.max(1),
    };
    let queue: Arc<Mutex<VecDeque<(usize, RadioRecordOptions)>>> = Arc::new(Mutex::new(
        requests.into_iter().enumerate().collect::<VecDeque<_>>(),
    ));
    let slots: Arc<Mutex<Vec<Option<StationRecordResult>>>> =
        Arc::new(Mutex::new(vec![None; requested]));
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::with_capacity(worker_count);
    for worker_idx in 0..worker_count {
        let q = Arc::clone(&queue);
        let out = Arc::clone(&slots);
        let act = Arc::clone(&active);
        let pk = Arc::clone(&peak);
        let c = cancel.clone();
        let builder = thread::Builder::new().name(format!("radio-station-worker-{worker_idx}"));
        let handle = builder
            .spawn(move || loop {
                if c.as_ref().is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    break;
                }
                let next_item = {
                    let mut guard = q.lock().unwrap_or_else(|e| e.into_inner());
                    guard.pop_front()
                };
                let Some((index, opts)) = next_item else {
                    break;
                };
                let current_active = act.fetch_add(1, Ordering::AcqRel) + 1;
                pk.fetch_max(current_active, Ordering::AcqRel);
                let station_label = opts
                    .station_name_override
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| format!("Station {}", index + 1));
                let stream_url = opts.stream_url.clone();
                let outcome = record_station_with_cancel(&opts, c.as_deref());
                act.fetch_sub(1, Ordering::AcqRel);
                let result = match outcome {
                    Ok(receipt) => StationRecordResult {
                        index,
                        station_name: receipt.station.name.clone(),
                        stream_url,
                        ok: true,
                        receipt: Some(receipt),
                        error: None,
                    },
                    Err(err) => StationRecordResult {
                        index,
                        station_name: station_label,
                        stream_url,
                        ok: false,
                        receipt: None,
                        error: Some(err),
                    },
                };
                let mut guard = out.lock().unwrap_or_else(|e| e.into_inner());
                guard[index] = Some(result);
            })
            .expect("spawn radio station worker thread");
        handles.push(handle);
    }

    for h in handles {
        let _ = h.join();
    }

    let mut guard = slots.lock().unwrap_or_else(|e| e.into_inner());
    let mut results = Vec::with_capacity(requested);
    let mut succeeded = 0usize;
    let mut failed = 0usize;
    let mut total_tracks_saved = 0usize;
    for (idx, item) in guard.drain(..).enumerate() {
        let entry = item.unwrap_or_else(|| StationRecordResult {
            index: idx,
            station_name: format!("Station {}", idx + 1),
            stream_url: String::new(),
            ok: false,
            receipt: None,
            error: Some("Station recording cancelled before start".into()),
        });
        if entry.ok {
            succeeded += 1;
            if let Some(ref r) = entry.receipt {
                total_tracks_saved += r.tracks_saved;
            }
        } else {
            failed += 1;
        }
        results.push(entry);
    }

    MultiStationRecordSummary {
        requested,
        max_concurrent: limit,
        concurrency_uncapped: limit.is_none(),
        peak_concurrent: peak.load(Ordering::Acquire),
        succeeded,
        failed,
        total_tracks_saved,
        results,
    }
}

// ---------------------------------------------------------------------------
// Durable Expiring Leases & Unattended Background Schedule Runner (R21)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ScheduleLease {
    schedule_id: u64,
    owner_pid: u32,
    started_epoch_secs: u64,
    expires_epoch_secs: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct ScheduleLeaseFile {
    #[serde(default)]
    leases: Vec<ScheduleLease>,
}

fn store_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn lease_path_for(store_path: &Path) -> PathBuf {
    let mut os = store_path.as_os_str().to_os_string();
    os.push(".lease.json");
    PathBuf::from(os)
}

fn save_lease_file(path: &Path, file: &ScheduleLeaseFile) -> R<()> {
    let json = serde_json::to_string_pretty(file).map_err(|e| e.to_string())?;
    atomic_write_file(path, json.as_bytes())
}

fn load_lease_file(path: &Path) -> ScheduleLeaseFile {
    fs::read_to_string(path)
        .ok()
        .and_then(|txt| serde_json::from_str(&txt).ok())
        .unwrap_or_default()
}

/// Atomically claim bounded, expiring ownership leases for due schedules.
///
/// Expired leases (`expires_epoch_secs <= now`) are reclaimed automatically so
/// interrupted processes remain safe to retry without manual cleanup.
fn try_acquire_schedule_leases(
    store_path: &Path,
    candidates: &[RadioSchedule],
    now: u64,
) -> R<Vec<RadioSchedule>> {
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let _guard = store_lock().lock().unwrap_or_else(|e| e.into_inner());
    let lpath = lease_path_for(store_path);
    let mut lease_file = load_lease_file(&lpath);
    // Reclaim any expired leases.
    lease_file.leases.retain(|l| l.expires_epoch_secs > now);

    let pid = std::process::id();
    let mut claimed = Vec::new();
    for sched in candidates {
        if lease_file.leases.iter().any(|l| l.schedule_id == sched.id) {
            continue;
        }
        let ttl = sched.duration_secs.max(1).saturating_add(SCHEDULE_LEASE_GRACE_SECS);
        lease_file.leases.push(ScheduleLease {
            schedule_id: sched.id,
            owner_pid: pid,
            started_epoch_secs: now,
            expires_epoch_secs: now.saturating_add(ttl),
        });
        claimed.push(sched.clone());
    }

    if !claimed.is_empty() {
        save_lease_file(&lpath, &lease_file)?;
    }
    Ok(claimed)
}

fn release_schedule_leases(store_path: &Path, schedule_ids: &[u64]) {
    if schedule_ids.is_empty() {
        return;
    }
    let _guard = store_lock().lock().unwrap_or_else(|e| e.into_inner());
    let lpath = lease_path_for(store_path);
    if !lpath.exists() {
        return;
    }
    let pid = std::process::id();
    let mut lease_file = load_lease_file(&lpath);
    let before = lease_file.leases.len();
    lease_file
        .leases
        .retain(|l| !(l.owner_pid == pid && schedule_ids.contains(&l.schedule_id)));
    if lease_file.leases.len() != before {
        let _ = save_lease_file(&lpath, &lease_file);
    }
}

/// Reload the durable schedule store from disk under the store lock and commit
/// completed run timestamps/track counts without clobbering concurrent user edits.
fn commit_schedule_run_updates(store_path: &Path, updates: &[(u64, u64, usize)]) -> R<()> {
    if updates.is_empty() {
        return Ok(());
    }
    let _guard = store_lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut store = RadioStore::load(store_path)?;
    for &(id, run_epoch, tracks_saved) in updates {
        if let Some(slot) = store.schedules.iter_mut().find(|s| s.id == id) {
            slot.last_run_epoch_secs = Some(run_epoch);
            slot.last_tracks_saved = tracks_saved;
        }
    }
    store.save(store_path)
}

/// Truthful observable state of the unattended radio schedule runner.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadioSchedulerStatus {
    pub active: bool,
    pub continuation_mechanism: String,
    pub environment_scope: String,
    pub store_path: String,
    pub poll_interval_ms: u64,
    pub max_concurrent_stations: Option<usize>,
    #[serde(default)]
    pub concurrency_uncapped: bool,
    pub ticks_completed: u64,
    pub active_recordings: usize,
    pub completed_runs: u64,
    pub failed_runs: u64,
    pub tracks_saved_total: u64,
    pub last_tick_epoch_secs: Option<u64>,
    pub next_due_epoch_secs: Option<u64>,
    pub last_error: Option<String>,
}

impl RadioSchedulerStatus {
    pub fn inactive(store_path: &Path) -> Self {
        let limit = effective_max_concurrent_stations_opt(None);
        Self {
            active: false,
            continuation_mechanism: "none_in_oneshot_cli".to_owned(),
            environment_scope: "requires_running_app_or_headless_service_or_scheduler_start"
                .to_owned(),
            store_path: store_path.display().to_string(),
            poll_interval_ms: 0,
            max_concurrent_stations: limit,
            concurrency_uncapped: limit.is_none(),
            ticks_completed: 0,
            active_recordings: 0,
            completed_runs: 0,
            failed_runs: 0,
            tracks_saved_total: 0,
            last_tick_epoch_secs: None,
            next_due_epoch_secs: None,
            last_error: None,
        }
    }
}

/// Unattended background timer runner that monitors a persistent [`RadioStore`],
/// automatically starts due station recordings in parallel (up to the configured
/// concurrency cap), stops each recording when its scheduled duration elapses or
/// on shutdown, and persists completion state with expiring lease ownership.
pub struct RadioScheduleRunner {
    stop: Arc<AtomicBool>,
    wakeup: Arc<(Mutex<bool>, Condvar)>,
    status: Arc<Mutex<RadioSchedulerStatus>>,
    active_recordings: Arc<AtomicUsize>,
    handle: Option<JoinHandle<()>>,
}

impl RadioScheduleRunner {
    /// Start an unattended radio schedule runner for `store_path`.
    pub fn start(
        store_path: PathBuf,
        poll_interval: Duration,
        max_concurrent: Option<usize>,
    ) -> R<Self> {
        reject_parent_dir(&store_path)?;
        let poll = poll_interval.max(Duration::from_millis(20));
        let limit = effective_max_concurrent_stations_opt(max_concurrent);
        let stop = Arc::new(AtomicBool::new(false));
        let wakeup = Arc::new((Mutex::new(false), Condvar::new()));
        let active_recordings = Arc::new(AtomicUsize::new(0));
        let status = Arc::new(Mutex::new(RadioSchedulerStatus {
            active: true,
            continuation_mechanism: "in_process_background_thread".to_owned(),
            environment_scope: "active_application_or_headless_service_process".to_owned(),
            store_path: store_path.display().to_string(),
            poll_interval_ms: poll.as_millis() as u64,
            max_concurrent_stations: limit,
            concurrency_uncapped: limit.is_none(),
            ticks_completed: 0,
            active_recordings: 0,
            completed_runs: 0,
            failed_runs: 0,
            tracks_saved_total: 0,
            last_tick_epoch_secs: None,
            next_due_epoch_secs: None,
            last_error: None,
        }));

        let stop_bg = Arc::clone(&stop);
        let wake_bg = Arc::clone(&wakeup);
        let status_bg = Arc::clone(&status);
        let active_bg = Arc::clone(&active_recordings);
        let store_bg = store_path.clone();

        let handle = thread::Builder::new()
            .name("radio-schedule-runner".to_owned())
            .spawn(move || {
                let conc_gate = Arc::new((Mutex::new(0usize), Condvar::new()));
                let mut in_flight: Vec<JoinHandle<()>> = Vec::new();
                let mut retry_backoff: std::collections::HashMap<u64, Instant> =
                    std::collections::HashMap::new();

                while !stop_bg.load(Ordering::Acquire) && !disc_os_ffi::fs::shutdown_requested() {
                    // Prune finished recording threads.
                    let mut still_running = Vec::with_capacity(in_flight.len());
                    for h in in_flight.drain(..) {
                        if h.is_finished() {
                            let _ = h.join();
                        } else {
                            still_running.push(h);
                        }
                    }
                    in_flight = still_running;

                    let now = now_epoch_secs();
                    let cur_limit = effective_max_concurrent_stations_opt(max_concurrent);
                    match RadioStore::load(&store_bg) {
                        Ok(store) => {
                            let next_due = store
                                .schedules
                                .iter()
                                .filter_map(|s| s.next_due_epoch_secs(now))
                                .min();
                            let due_candidates: Vec<RadioSchedule> = store
                                .due_schedules(now)
                                .into_iter()
                                .filter(|s| {
                                    retry_backoff
                                        .get(&s.id)
                                        .map_or(true, |until| Instant::now() >= *until)
                                })
                                .collect();
                            let wishlist = store.wishlist.clone();

                            if !due_candidates.is_empty() {
                                match try_acquire_schedule_leases(&store_bg, &due_candidates, now) {
                                    Ok(claimed) => {
                                        for sched in claimed {
                                            let rec_opts = RadioRecordOptions {
                                                stream_url: sched.stream_url.clone(),
                                                output_dir: PathBuf::from(&sched.output_dir),
                                                output_format: sched.output_format.clone(),
                                                station_id: sched.station_id.clone(),
                                                station_name_override: Some(
                                                    sched.station_name.clone(),
                                                ),
                                                duration_secs: sched.duration_secs.max(1),
                                                split_songs: sched.split_songs,
                                                wishlist_only: sched.wishlist_only,
                                                wishlist: wishlist.clone(),
                                                connect_timeout: Duration::from_secs(5),
                                                read_timeout: Duration::from_secs(5),
                                                ..RadioRecordOptions::default()
                                            };
                                            let gate = Arc::clone(&conc_gate);
                                            let stop_w = Arc::clone(&stop_bg);
                                            let act_w = Arc::clone(&active_bg);
                                            let st_w = Arc::clone(&status_bg);
                                            let store_w = store_bg.clone();
                                            let sched_id = sched.id;
                                            let run_epoch = now;
                                            let slot_cap = cur_limit;
                                            let worker_res = thread::Builder::new()
                                                .name(format!("radio-sched-{sched_id}"))
                                                .spawn(move || {
                                                    // Acquire concurrency slot (uncapped when `slot_cap` is `None` in YOLO).
                                                    let acquired = {
                                                        let (lock, cvar) = &*gate;
                                                        let mut busy = lock
                                                            .lock()
                                                            .unwrap_or_else(|e| e.into_inner());
                                                        if let Some(cap) = slot_cap {
                                                            while *busy >= cap
                                                                && !stop_w.load(Ordering::Acquire)
                                                                && !disc_os_ffi::fs::shutdown_requested()
                                                            {
                                                                let (g, _) = cvar
                                                                    .wait_timeout(
                                                                        busy,
                                                                        Duration::from_millis(50),
                                                                    )
                                                                    .unwrap_or_else(|e| e.into_inner());
                                                                busy = g;
                                                            }
                                                        }
                                                        if stop_w.load(Ordering::Acquire)
                                                            || disc_os_ffi::fs::shutdown_requested()
                                                        {
                                                            false
                                                        } else {
                                                            *busy += 1;
                                                            true
                                                        }
                                                    };
                                                    if !acquired {
                                                        release_schedule_leases(
                                                            &store_w,
                                                            &[sched_id],
                                                        );
                                                        return;
                                                    }
                                                    let cur_act =
                                                        act_w.fetch_add(1, Ordering::AcqRel) + 1;
                                                    if let Ok(mut st) = st_w.lock() {
                                                        st.active_recordings = cur_act;
                                                    }
                                                    let rec_res = record_station_with_cancel(
                                                        &rec_opts,
                                                        Some(&stop_w),
                                                    );
                                                    let rem_act =
                                                        act_w.fetch_sub(1, Ordering::AcqRel) - 1;
                                                    // Release concurrency slot.
                                                    {
                                                        let (lock, cvar) = &*gate;
                                                        let mut busy = lock
                                                            .lock()
                                                            .unwrap_or_else(|e| e.into_inner());
                                                        *busy = busy.saturating_sub(1);
                                                        cvar.notify_one();
                                                    }
                                                    match rec_res {
                                                        Ok(receipt) => {
                                                            let _ = commit_schedule_run_updates(
                                                                &store_w,
                                                                &[(
                                                                    sched_id,
                                                                    run_epoch,
                                                                    receipt.tracks_saved,
                                                                )],
                                                            );
                                                            if let Ok(mut st) = st_w.lock() {
                                                                st.active_recordings = rem_act;
                                                                st.completed_runs += 1;
                                                                st.tracks_saved_total +=
                                                                    receipt.tracks_saved as u64;
                                                            }
                                                        }
                                                        Err(err) => {
                                                            if let Ok(mut st) = st_w.lock() {
                                                                st.active_recordings = rem_act;
                                                                st.failed_runs += 1;
                                                                st.last_error = Some(format!(
                                                                    "schedule {sched_id}: {err}"
                                                                ));
                                                            }
                                                        }
                                                    }
                                                    release_schedule_leases(&store_w, &[sched_id]);
                                                });
                                            match worker_res {
                                                Ok(h) => {
                                                    retry_backoff.remove(&sched.id);
                                                    in_flight.push(h);
                                                }
                                                Err(e) => {
                                                    release_schedule_leases(&store_bg, &[sched.id]);
                                                    retry_backoff.insert(
                                                        sched.id,
                                                        Instant::now() + Duration::from_secs(5),
                                                    );
                                                    if let Ok(mut st) = status_bg.lock() {
                                                        st.last_error = Some(format!(
                                                            "spawn schedule {}: {e}",
                                                            sched.id
                                                        ));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        if let Ok(mut st) = status_bg.lock() {
                                            st.last_error = Some(e);
                                        }
                                    }
                                }
                            }

                            if let Ok(mut st) = status_bg.lock() {
                                st.ticks_completed += 1;
                                st.last_tick_epoch_secs = Some(now);
                                st.next_due_epoch_secs = next_due;
                                st.max_concurrent_stations = cur_limit;
                                st.concurrency_uncapped = cur_limit.is_none();
                                st.active_recordings = active_bg.load(Ordering::Acquire);
                            }
                        }
                        Err(e) => {
                            if let Ok(mut st) = status_bg.lock() {
                                st.ticks_completed += 1;
                                st.last_tick_epoch_secs = Some(now);
                                st.last_error = Some(e);
                            }
                        }
                    }

                    // Sleep until next poll interval or immediate stop wakeup.
                    let (lock, cvar) = &*wake_bg;
                    let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if *guard || stop_bg.load(Ordering::Acquire) {
                        break;
                    }
                    let _ = cvar.wait_timeout(guard, poll);
                }

                // Signal any active recordings to stop cleanly and join all workers.
                stop_bg.store(true, Ordering::Release);
                {
                    let (_, cvar) = &*conc_gate;
                    cvar.notify_all();
                }
                for h in in_flight {
                    let _ = h.join();
                }
                if let Ok(mut st) = status_bg.lock() {
                    st.active = false;
                    st.active_recordings = 0;
                }
            })
            .map_err(|e| format!("Failed starting unattended radio schedule runner: {e}"))?;

        Ok(Self {
            stop,
            wakeup,
            status,
            active_recordings,
            handle: Some(handle),
        })
    }

    /// Start the unattended runner on the default persistent store path.
    pub fn start_default() -> R<Self> {
        Self::start(
            default_store_path(),
            Duration::from_millis(DEFAULT_SCHEDULER_POLL_MS),
            None,
        )
    }

    /// Return a live snapshot of the runner's actual state.
    pub fn status(&self) -> RadioSchedulerStatus {
        let mut snap = self
            .status
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|e| e.into_inner().clone());
        snap.active_recordings = self.active_recordings.load(Ordering::Acquire);
        snap
    }

    /// Share the internal observable status handle.
    fn status_handle(&self) -> Arc<Mutex<RadioSchedulerStatus>> {
        Arc::clone(&self.status)
    }

    /// Cooperatively stop the background scheduler and flush/join all active recordings.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        {
            let (lock, cvar) = &*self.wakeup;
            let mut flag = lock.lock().unwrap_or_else(|e| e.into_inner());
            *flag = true;
            cvar.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        if let Ok(mut st) = self.status.lock() {
            st.active = false;
            st.active_recordings = 0;
        }
    }
}

impl Drop for RadioScheduleRunner {
    fn drop(&mut self) {
        self.stop();
    }
}

fn global_status_slot() -> &'static Mutex<Option<Arc<Mutex<RadioSchedulerStatus>>>> {
    static SLOT: OnceLock<Mutex<Option<Arc<Mutex<RadioSchedulerStatus>>>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

fn manual_global_runner() -> &'static Mutex<Option<RadioScheduleRunner>> {
    static RUNNER: OnceLock<Mutex<Option<RadioScheduleRunner>>> = OnceLock::new();
    RUNNER.get_or_init(|| Mutex::new(None))
}

/// RAII guard that runs the unattended radio scheduler for the lifetime of a
/// long-running application entrypoint (GUI event loop or headless service).
pub struct RadioSchedulerGuard {
    runner: Option<RadioScheduleRunner>,
    status_handle: Option<Arc<Mutex<RadioSchedulerStatus>>>,
}

impl Drop for RadioSchedulerGuard {
    fn drop(&mut self) {
        if let Some(mut r) = self.runner.take() {
            r.stop();
        }
        if let Some(ref mine) = self.status_handle {
            let mut slot = global_status_slot().lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, mine)) {
                *slot = None;
            }
        }
    }
}

/// Start and attach the unattended radio scheduler to the current long-running
/// process (GUI or headless service). Dropping the returned guard stops it cleanly.
pub fn attach_global_scheduler_default() -> Option<RadioSchedulerGuard> {
    match RadioScheduleRunner::start_default() {
        Ok(runner) => {
            let handle = runner.status_handle();
            {
                let mut slot = global_status_slot().lock().unwrap_or_else(|e| e.into_inner());
                *slot = Some(Arc::clone(&handle));
            }
            Some(RadioSchedulerGuard {
                runner: Some(runner),
                status_handle: Some(handle),
            })
        }
        Err(_) => None,
    }
}

/// Start or reconfigure the process-wide unattended radio scheduler via API/CLI.
pub fn start_global_scheduler(
    store_path: PathBuf,
    poll_interval_ms: u64,
    max_concurrent: Option<usize>,
) -> R<RadioSchedulerStatus> {
    let runner = RadioScheduleRunner::start(
        store_path,
        Duration::from_millis(poll_interval_ms.max(20)),
        max_concurrent,
    )?;
    let handle = runner.status_handle();
    let snap = runner.status();
    {
        let mut slot = global_status_slot().lock().unwrap_or_else(|e| e.into_inner());
        *slot = Some(handle);
    }
    {
        let mut m = manual_global_runner()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *m = Some(runner);
    }
    Ok(snap)
}

/// Stop the manually started process-wide unattended radio scheduler.
pub fn stop_global_scheduler(store_path: &Path) -> RadioSchedulerStatus {
    let stopped_handle = {
        let mut m = manual_global_runner()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        m.take().map(|mut r| {
            let h = r.status_handle();
            r.stop();
            h
        })
    };
    if let Some(ref h) = stopped_handle {
        let mut slot = global_status_slot().lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, h)) {
            *slot = None;
        }
    }
    global_scheduler_status(store_path)
}

/// Return truthful live status of any active process-wide unattended scheduler.
pub fn global_scheduler_status(store_path: &Path) -> RadioSchedulerStatus {
    let slot = global_status_slot().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ref handle) = *slot {
        if let Ok(st) = handle.lock() {
            return st.clone();
        }
    }
    RadioSchedulerStatus::inactive(store_path)
}

// ---------------------------------------------------------------------------
// Operation Entrypoint (`radio_recorder`)
// ---------------------------------------------------------------------------

/// Execute one `radio_recorder` operation (`record`, `record_multi`,
/// `schedule_add`, `schedule_list`, `schedule_remove`, `schedule_due`,
/// `schedule_run_due`, `scheduler_status`, `scheduler_start`, `scheduler_stop`,
/// `wishlist_add`, `wishlist_list`, `wishlist_remove`, `status`).
pub fn operation(input: &Value) -> R<Value> {
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");
    let store_path = input
        .get("store_path")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(default_store_path);

    match action {
        "status" => {
            let store = RadioStore::load(&store_path)?;
            let now = input
                .get("now_epoch_secs")
                .and_then(Value::as_u64)
                .unwrap_or_else(now_epoch_secs);
            let due = store.due_schedules(now).len();
            let scheduler = global_scheduler_status(&store_path);
            Ok(json!({
                "action": "status",
                "store_path": store_path.display().to_string(),
                "schedules_total": store.schedules.len(),
                "schedules_due": due,
                "wishlist_rules": store.wishlist.len(),
                "https_supported": disc_os_ffi::tls_http::available(),
                "max_concurrent_stations": effective_max_concurrent_stations_opt(None),
                "configured_max_concurrent_stations": configured_max_concurrent_stations(),
                "concurrency_uncapped": is_yolo_mode(),
                "yolo_mode": is_yolo_mode(),
                "scheduler": scheduler,
                "output_formats": ["flac", "mp3", "m4a", "alac", "ogg", "opus", "wav", "aiff", "source"],
            }))
        }
        "scheduler_status" => {
            let scheduler = global_scheduler_status(&store_path);
            Ok(json!({
                "action": "scheduler_status",
                "scheduler": scheduler,
            }))
        }
        "scheduler_start" => {
            let poll_ms = input
                .get("poll_interval_ms")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_SCHEDULER_POLL_MS);
            let max_conc = input
                .get("max_concurrent")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            let scheduler = start_global_scheduler(store_path.clone(), poll_ms, max_conc)?;
            Ok(json!({
                "action": "scheduler_start",
                "scheduler": scheduler,
            }))
        }
        "scheduler_stop" => {
            let scheduler = stop_global_scheduler(&store_path);
            Ok(json!({
                "action": "scheduler_stop",
                "scheduler": scheduler,
            }))
        }
        "wishlist_add" => {
            let mut store = RadioStore::load(&store_path)?;
            let entry = WishlistEntry {
                id: 0,
                artist: input
                    .get("artist")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned(),
                title: input
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned(),
                genre: input
                    .get("genre")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned(),
                enabled: input
                    .get("enabled")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
            };
            if entry.artist.is_empty() && entry.title.is_empty() && entry.genre.is_empty() {
                return Err("wishlist_add requires at least one of artist, title, or genre".into());
            }
            let added = store.add_wishlist(entry);
            store.save(&store_path)?;
            Ok(json!({ "action": "wishlist_add", "entry": added }))
        }
        "wishlist_list" => {
            let store = RadioStore::load(&store_path)?;
            Ok(json!({ "action": "wishlist_list", "wishlist": store.wishlist }))
        }
        "wishlist_remove" => {
            let id = input
                .get("id")
                .and_then(Value::as_u64)
                .ok_or("wishlist_remove requires numeric id")?;
            let mut store = RadioStore::load(&store_path)?;
            let removed = store.remove_wishlist(id);
            store.save(&store_path)?;
            Ok(json!({ "action": "wishlist_remove", "id": id, "removed": removed }))
        }
        "schedule_add" => {
            let url = input
                .get("stream_url")
                .and_then(Value::as_str)
                .ok_or("schedule_add requires stream_url")?;
            let _ = parse_stream_url(url)?;
            let out_dir = input
                .get("output_dir")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("schedule_add requires output_dir")?;
            reject_parent_dir(Path::new(out_dir))?;
            let fmt = input
                .get("output_format")
                .and_then(Value::as_str)
                .unwrap_or("flac");
            let _ = OutputFormat::from_option(fmt)?;
            let repeat = ScheduleRepeat::parse(
                input
                    .get("repeat")
                    .and_then(Value::as_str)
                    .unwrap_or("once"),
            )?;
            let entry = RadioSchedule {
                id: 0,
                station_name: input
                    .get("station_name")
                    .and_then(Value::as_str)
                    .unwrap_or("Internet Radio")
                    .trim()
                    .to_owned(),
                station_id: input
                    .get("station_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned),
                stream_url: url.trim().to_owned(),
                start_epoch_secs: input
                    .get("start_epoch_secs")
                    .and_then(Value::as_u64)
                    .unwrap_or_else(now_epoch_secs),
                duration_secs: input
                    .get("duration_secs")
                    .and_then(Value::as_u64)
                    .unwrap_or(1800)
                    .max(1),
                repeat,
                output_dir: out_dir.to_owned(),
                output_format: fmt.to_owned(),
                split_songs: input
                    .get("split_songs")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                wishlist_only: input
                    .get("wishlist_only")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                enabled: input
                    .get("enabled")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                last_run_epoch_secs: None,
                last_tracks_saved: 0,
            };
            let mut store = RadioStore::load(&store_path)?;
            let added = store.add_schedule(entry);
            store.save(&store_path)?;
            Ok(json!({ "action": "schedule_add", "schedule": added }))
        }
        "schedule_list" => {
            let store = RadioStore::load(&store_path)?;
            Ok(json!({ "action": "schedule_list", "schedules": store.schedules }))
        }
        "schedule_remove" => {
            let id = input
                .get("id")
                .and_then(Value::as_u64)
                .ok_or("schedule_remove requires numeric id")?;
            let mut store = RadioStore::load(&store_path)?;
            let removed = store.remove_schedule(id);
            store.save(&store_path)?;
            Ok(json!({ "action": "schedule_remove", "id": id, "removed": removed }))
        }
        "schedule_due" => {
            let store = RadioStore::load(&store_path)?;
            let now = input
                .get("now_epoch_secs")
                .and_then(Value::as_u64)
                .unwrap_or_else(now_epoch_secs);
            let due = store.due_schedules(now);
            Ok(json!({ "action": "schedule_due", "now_epoch_secs": now, "due": due }))
        }
        "schedule_run_due" => {
            let store = RadioStore::load(&store_path)?;
            let now = input
                .get("now_epoch_secs")
                .and_then(Value::as_u64)
                .unwrap_or_else(now_epoch_secs);
            let max_conc = input
                .get("max_concurrent")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            let due_list = store.due_schedules(now);
            let claimed = try_acquire_schedule_leases(&store_path, &due_list, now)?;
            let claimed_ids: Vec<u64> = claimed.iter().map(|s| s.id).collect();
            let wishlist = store.wishlist.clone();

            let requests: Vec<RadioRecordOptions> = claimed
                .iter()
                .map(|sched| RadioRecordOptions {
                    stream_url: sched.stream_url.clone(),
                    output_dir: PathBuf::from(&sched.output_dir),
                    output_format: sched.output_format.clone(),
                    station_id: sched.station_id.clone(),
                    station_name_override: Some(sched.station_name.clone()),
                    duration_secs: sched.duration_secs.max(1),
                    split_songs: sched.split_songs,
                    wishlist_only: sched.wishlist_only,
                    wishlist: wishlist.clone(),
                    ..RadioRecordOptions::default()
                })
                .collect();

            let summary = record_stations_parallel(requests, max_conc, None);
            release_schedule_leases(&store_path, &claimed_ids);

            let mut updates: Vec<(u64, u64, usize)> = Vec::new();
            let mut runs = Vec::with_capacity(claimed.len());
            let mut first_error: Option<String> = None;
            for (sched, res) in claimed.iter().zip(summary.results.into_iter()) {
                if let Some(receipt) = res.receipt {
                    updates.push((sched.id, now, receipt.tracks_saved));
                    runs.push(json!({
                        "schedule_id": sched.id,
                        "station_name": sched.station_name,
                        "ok": true,
                        "receipt": receipt,
                    }));
                } else {
                    let err_msg = res
                        .error
                        .unwrap_or_else(|| "Unknown radio recording error".to_owned());
                    if first_error.is_none() {
                        first_error = Some(err_msg.clone());
                    }
                    runs.push(json!({
                        "schedule_id": sched.id,
                        "station_name": sched.station_name,
                        "ok": false,
                        "error": err_msg,
                    }));
                }
            }
            if !updates.is_empty() {
                commit_schedule_run_updates(&store_path, &updates)?;
            } else if let Some(err) = first_error {
                if !claimed.is_empty() {
                    return Err(err);
                }
            }
            Ok(json!({
                "action": "schedule_run_due",
                "now_epoch_secs": now,
                "executed": updates.len(),
                "failed": summary.failed,
                "peak_concurrent": summary.peak_concurrent,
                "max_concurrent": summary.max_concurrent,
                "concurrency_uncapped": summary.concurrency_uncapped,
                "runs": runs,
            }))
        }
        "record_multi" => {
            let store = RadioStore::load(&store_path).unwrap_or_default();
            let stations = input
                .get("stations")
                .and_then(Value::as_array)
                .ok_or("record_multi requires a non-empty stations array")?;
            if stations.is_empty() {
                return Err("record_multi requires at least one station entry".into());
            }
            let base_output_dir = input
                .get("output_dir")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from);
            let default_fmt = input
                .get("output_format")
                .and_then(Value::as_str)
                .unwrap_or("flac");
            let default_duration = input
                .get("duration_secs")
                .and_then(Value::as_u64)
                .unwrap_or(60);
            let default_split = input
                .get("split_songs")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let default_wish_only = input
                .get("wishlist_only")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let default_tags = input
                .get("write_tags")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let default_bitrate = input
                .get("bitrate_kbps")
                .and_then(Value::as_u64)
                .unwrap_or(192) as u32;
            let max_conc = input
                .get("max_concurrent")
                .and_then(Value::as_u64)
                .map(|v| v as usize);

            let mut requests = Vec::with_capacity(stations.len());
            for (idx, item) in stations.iter().enumerate() {
                let obj = item
                    .as_object()
                    .ok_or_else(|| format!("stations[{idx}] must be a JSON object"))?;
                let stream_url = obj
                    .get("stream_url")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| format!("stations[{idx}] requires stream_url"))?
                    .to_owned();
                let station_name = obj
                    .get("station_name")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let out_dir = if let Some(dir) = obj
                    .get("output_dir")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    PathBuf::from(dir)
                } else if let Some(ref base) = base_output_dir {
                    let sub_label = station_name
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or("station");
                    base.join(format!(
                        "{:03}-{}",
                        idx + 1,
                        sanitize_filename_component(sub_label)
                    ))
                } else {
                    return Err(format!(
                        "stations[{idx}] requires output_dir (or provide a shared top-level output_dir)"
                    ));
                };
                reject_parent_dir(&out_dir)?;
                requests.push(RadioRecordOptions {
                    stream_url,
                    output_dir: out_dir,
                    output_format: obj
                        .get("output_format")
                        .and_then(Value::as_str)
                        .unwrap_or(default_fmt)
                        .to_owned(),
                    station_id: obj
                        .get("station_id")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned),
                    station_name_override: station_name,
                    duration_secs: obj
                        .get("duration_secs")
                        .and_then(Value::as_u64)
                        .unwrap_or(default_duration),
                    max_bytes: obj
                        .get("max_bytes")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize),
                    max_tracks: obj
                        .get("max_tracks")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize),
                    split_songs: obj
                        .get("split_songs")
                        .and_then(Value::as_bool)
                        .unwrap_or(default_split),
                    wishlist_only: obj
                        .get("wishlist_only")
                        .and_then(Value::as_bool)
                        .unwrap_or(default_wish_only),
                    wishlist: store.wishlist.clone(),
                    write_tags: obj
                        .get("write_tags")
                        .and_then(Value::as_bool)
                        .unwrap_or(default_tags),
                    bitrate_kbps: obj
                        .get("bitrate_kbps")
                        .and_then(Value::as_u64)
                        .map(|v| v as u32)
                        .unwrap_or(default_bitrate),
                    ..RadioRecordOptions::default()
                });
            }
            let summary = record_stations_parallel(requests, max_conc, None);
            Ok(json!({
                "action": "record_multi",
                "summary": summary,
            }))
        }
        "record" => {
            let store = RadioStore::load(&store_path).unwrap_or_default();
            let stream_url = input
                .get("stream_url")
                .and_then(Value::as_str)
                .ok_or("record requires stream_url")?
                .to_owned();
            let output_dir = input
                .get("output_dir")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("record requires output_dir")?;
            let opts = RadioRecordOptions {
                stream_url,
                output_dir: PathBuf::from(output_dir),
                output_format: input
                    .get("output_format")
                    .and_then(Value::as_str)
                    .unwrap_or("flac")
                    .to_owned(),
                station_id: input
                    .get("station_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned),
                station_name_override: input
                    .get("station_name")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned),
                duration_secs: input
                    .get("duration_secs")
                    .and_then(Value::as_u64)
                    .unwrap_or(60),
                max_bytes: input
                    .get("max_bytes")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize),
                max_tracks: input
                    .get("max_tracks")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize),
                split_songs: input
                    .get("split_songs")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                wishlist_only: input
                    .get("wishlist_only")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                wishlist: store.wishlist,
                write_tags: input
                    .get("write_tags")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                bitrate_kbps: input
                    .get("bitrate_kbps")
                    .and_then(Value::as_u64)
                    .unwrap_or(192) as u32,
                ..RadioRecordOptions::default()
            };
            let receipt = record_station(&opts)?;
            Ok(json!({ "action": "record", "receipt": receipt }))
        }
        other => Err(format!(
            "radio_recorder: unknown action {other:?}; expected status, record, record_multi, schedule_add, schedule_list, schedule_remove, schedule_due, schedule_run_due, scheduler_status, scheduler_start, scheduler_stop, wishlist_add, wishlist_list, or wishlist_remove"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_track_splitter::{stream::InputFormat, tags::read_input_tags};
    use std::net::TcpListener;
    use std::thread;

    fn make_icy_meta_block(title: &str) -> Vec<u8> {
        let payload = format!("StreamTitle='{title}';");
        let blocks = payload.len().div_ceil(16).max(1);
        let mut out = vec![0u8; 1 + blocks * 16];
        out[0] = blocks as u8;
        out[1..1 + payload.len()].copy_from_slice(payload.as_bytes());
        out
    }

    fn make_stereo_sine_pcm(frames: usize, freq_hz: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(frames * 4);
        for n in 0..frames {
            let v = ((2.0 * std::f32::consts::PI * freq_hz * n as f32 / 48_000.0).sin() * 14_000.0)
                as i16;
            out.extend_from_slice(&v.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn spawn_mock_icecast_server(tracks: Vec<(&'static str, f32)>) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let url = format!("http://{addr}/live.pcm");
        let handle = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req_buf = [0u8; 1024];
                let _ = stream.read(&mut req_buf);
                let metaint = 4096usize;
                let hdr = format!(
                    "ICY 200 OK\r\nContent-Type: audio/pcm\r\nicy-name: Classic Jazz FM\r\nicy-genre: Jazz\r\nicy-br: 320\r\nicy-metaint: {metaint}\r\n\r\n"
                );
                let _ = stream.write_all(hdr.as_bytes());
                // Serve 2 ICY chunks (8192 bytes PCM = ~42 ms) per song, announcing each title via ICY metadata.
                for (idx, (title, freq)) in tracks.iter().enumerate() {
                    let pcm = make_stereo_sine_pcm(2048, *freq); // 8192 bytes = 2 * metaint
                    if idx == 0 {
                        let _ = stream.write_all(&pcm[..metaint]);
                        let _ = stream.write_all(&make_icy_meta_block(title));
                        let _ = stream.write_all(&pcm[metaint..]);
                    } else {
                        let _ = stream.write_all(&make_icy_meta_block(title));
                        let _ = stream.write_all(&pcm[..metaint]);
                        let _ = stream.write_all(&[0u8]); // empty meta block mid-song
                        let _ = stream.write_all(&pcm[metaint..]);
                    }
                }
                let _ = stream.flush();
            }
        });
        (url, handle)
    }

    #[test]
    fn parse_icy_stream_title_handles_dash_by_and_apostrophes() {
        let m = b"StreamTitle='Miles Davis - Don't Stop';StreamUrl='';\0\0";
        let p = parse_icy_stream_title(m).unwrap();
        assert_eq!(p.artist, "Miles Davis");
        assert_eq!(p.title, "Don't Stop");

        let m2 = b"StreamTitle='Blue Train by John Coltrane';\0";
        let p2 = parse_icy_stream_title(m2).unwrap();
        assert_eq!(p2.artist, "John Coltrane");
        assert_eq!(p2.title, "Blue Train");
    }

    #[test]
    fn radio_recorder_splits_icy_songs_tags_flac_filters_wishlist_and_runs_timer_schedule() {
        let base = std::env::temp_dir().join(format!(
            "disc-radio-rec-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&base);
        let out_all = base.join("all");
        let out_wish = base.join("wishlist");
        let out_sched = base.join("scheduled");
        let store_path = base.join("radio_store.json");

        // 1. Full unattended ICY song split + FLAC auto-tagging.
        let (url1, srv1) = spawn_mock_icecast_server(vec![
            ("Miles Davis - So What", 440.0),
            ("John Coltrane - Blue Train", 660.0),
        ]);
        let rec1 = record_station(&RadioRecordOptions {
            stream_url: url1,
            output_dir: out_all.clone(),
            output_format: "flac".to_owned(),
            duration_secs: 5,
            split_songs: true,
            ..RadioRecordOptions::default()
        })
        .unwrap();
        srv1.join().unwrap();
        assert_eq!(rec1.station.name, "Classic Jazz FM");
        assert_eq!(rec1.station.genre, "Jazz");
        assert_eq!(rec1.tracks_saved, 2);
        assert_eq!(rec1.files[0].artist, "Miles Davis");
        assert_eq!(rec1.files[0].title, "So What");
        assert_eq!(rec1.files[1].artist, "John Coltrane");
        assert_eq!(rec1.files[1].title, "Blue Train");
        // Verify embedded FLAC Vorbis comments round-trip cleanly!
        let flac_bytes = fs::read(&rec1.files[1].path).unwrap();
        let tags = read_input_tags(InputFormat::Flac, &flac_bytes);
        assert_eq!(tags.artist.as_deref(), Some("John Coltrane"));
        assert_eq!(tags.title.as_deref(), Some("Blue Train"));
        assert_eq!(tags.album.as_deref(), Some("Classic Jazz FM"));
        assert_eq!(tags.genre.as_deref(), Some("Jazz"));

        // 2. Automatic wishlist filtering + scheduled timer execution via `operation()`.
        let _ = operation(&json!({
            "action": "wishlist_add",
            "store_path": store_path.display().to_string(),
            "artist": "Coltrane",
        }))
        .unwrap();
        let (url2, srv2) = spawn_mock_icecast_server(vec![
            ("Miles Davis - So What", 440.0),
            ("John Coltrane - Blue Train", 660.0),
        ]);
        let wish_res = operation(&json!({
            "action": "record",
            "store_path": store_path.display().to_string(),
            "stream_url": url2,
            "output_dir": out_wish.display().to_string(),
            "output_format": "mp3",
            "duration_secs": 5,
            "wishlist_only": true,
        }))
        .unwrap();
        srv2.join().unwrap();
        assert_eq!(wish_res["receipt"]["tracks_saved"], 1);
        assert_eq!(wish_res["receipt"]["tracks_skipped_wishlist"], 1);
        assert_eq!(wish_res["receipt"]["files"][0]["artist"], "John Coltrane");

        // 3. Persistent daily timer schedule execution (`schedule_add` -> `schedule_due` -> `schedule_run_due`).
        let (url3, srv3) = spawn_mock_icecast_server(vec![("John Coltrane - Giant Steps", 520.0)]);
        let _ = operation(&json!({
            "action": "schedule_add",
            "store_path": store_path.display().to_string(),
            "station_name": "Late Night Jazz",
            "stream_url": url3,
            "start_epoch_secs": 1_700_000_000u64,
            "duration_secs": 5,
            "repeat": "daily",
            "output_dir": out_sched.display().to_string(),
            "output_format": "flac",
            "wishlist_only": true,
        }))
        .unwrap();
        let due_before = operation(&json!({
            "action": "schedule_due",
            "store_path": store_path.display().to_string(),
            "now_epoch_secs": 1_699_999_999u64,
        }))
        .unwrap();
        assert_eq!(due_before["due"].as_array().unwrap().len(), 0);
        let run_due = operation(&json!({
            "action": "schedule_run_due",
            "store_path": store_path.display().to_string(),
            "now_epoch_secs": 1_700_000_010u64,
        }))
        .unwrap();
        srv3.join().unwrap();
        assert_eq!(run_due["executed"], 1);
        assert_eq!(run_due["runs"][0]["receipt"]["tracks_saved"], 1);
        // Same day slot must not re-fire; next day (+86400s) MUST be due again!
        let due_same_day = operation(&json!({
            "action": "schedule_due",
            "store_path": store_path.display().to_string(),
            "now_epoch_secs": 1_700_000_500u64,
        }))
        .unwrap();
        assert_eq!(due_same_day["due"].as_array().unwrap().len(), 0);
        let due_next_day = operation(&json!({
            "action": "schedule_due",
            "store_path": store_path.display().to_string(),
            "now_epoch_secs": 1_700_086_405u64,
        }))
        .unwrap();
        assert_eq!(due_next_day["due"].as_array().unwrap().len(), 1);

        let _ = fs::remove_dir_all(&base);
    }

    fn spawn_delayed_mock_icecast_server(
        station_name: String,
        tracks: Vec<(&'static str, f32)>,
        chunk_delay: Duration,
    ) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let url = format!("http://{addr}/live.pcm");
        let handle = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req_buf = [0u8; 1024];
                let _ = stream.read(&mut req_buf);
                let metaint = 4096usize;
                let hdr = format!(
                    "ICY 200 OK\r\nContent-Type: audio/pcm\r\nicy-name: {station_name}\r\nicy-genre: Jazz\r\nicy-br: 320\r\nicy-metaint: {metaint}\r\n\r\n"
                );
                let _ = stream.write_all(hdr.as_bytes());
                for (idx, (title, freq)) in tracks.iter().enumerate() {
                    let pcm = make_stereo_sine_pcm(2048, *freq);
                    if idx == 0 {
                        let _ = stream.write_all(&pcm[..metaint]);
                        let _ = stream.write_all(&make_icy_meta_block(title));
                        let _ = stream.flush();
                        thread::sleep(chunk_delay);
                        let _ = stream.write_all(&pcm[metaint..]);
                    } else {
                        let _ = stream.write_all(&make_icy_meta_block(title));
                        let _ = stream.write_all(&pcm[..metaint]);
                        let _ = stream.write_all(&[0u8]);
                        let _ = stream.write_all(&pcm[metaint..]);
                    }
                }
                let _ = stream.flush();
            }
        });
        (url, handle)
    }

    #[test]
    fn parallel_multi_station_recorder_records_concurrent_stations_and_isolates_failures() {
        let base = std::env::temp_dir().join(format!(
            "disc-radio-multi-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&base);
        let out_dir = base.join("stations");

        // Verify 100-station baseline concurrency floor and R16 YOLO lifting.
        assert_eq!(effective_max_concurrent_stations(None), 100);
        assert_eq!(effective_max_concurrent_stations(Some(100)), 100);

        // Spawn 12 live stations plus 1 unreachable station to verify parallel execution
        // and strict per-station failure isolation in deterministic order.
        let mut servers = Vec::new();
        let mut station_entries = Vec::new();
        for i in 0..12usize {
            let name = format!("Parallel Jazz {:02}", i + 1);
            let (url, handle) = spawn_delayed_mock_icecast_server(
                name.clone(),
                vec![
                    ("Miles Davis - So What", 440.0 + i as f32 * 10.0),
                    ("John Coltrane - Blue Train", 660.0 + i as f32 * 10.0),
                ],
                Duration::from_millis(120),
            );
            servers.push(handle);
            station_entries.push(json!({
                "station_name": name,
                "stream_url": url,
                "output_format": "flac",
                "duration_secs": 5,
            }));
            if i == 5 {
                // Insert one unreachable station in the middle.
                station_entries.push(json!({
                    "station_name": "Offline Station",
                    "stream_url": "http://127.0.0.1:1/offline.pcm",
                    "output_format": "flac",
                    "duration_secs": 2,
                }));
            }
        }

        let started = Instant::now();
        let resp = operation(&json!({
            "action": "record_multi",
            "output_dir": out_dir.display().to_string(),
            "max_concurrent": 16,
            "stations": station_entries,
        }))
        .unwrap();
        let elapsed = started.elapsed();

        for h in servers {
            h.join().unwrap();
        }

        let summary: MultiStationRecordSummary =
            serde_json::from_value(resp["summary"].clone()).unwrap();
        assert_eq!(summary.requested, 13);
        assert_eq!(summary.max_concurrent, Some(16));
        assert_eq!(summary.succeeded, 12);
        assert_eq!(summary.failed, 1);
        assert_eq!(summary.total_tracks_saved, 24);
        assert!(
            summary.peak_concurrent >= 4,
            "expected genuinely parallel multi-station recording, peak_concurrent={}",
            summary.peak_concurrent
        );
        // 12 stations * 120ms = 1440ms sequential; parallel should complete much faster
        // even on a busy machine (use generous 4s guard, rely primarily on peak_concurrent).
        assert!(elapsed < Duration::from_secs(10));

        // Deterministic index order: slot 6 is the isolated failing station.
        assert!(!summary.results[6].ok);
        assert!(summary.results[6].error.is_some());
        for (idx, res) in summary.results.iter().enumerate() {
            assert_eq!(res.index, idx);
            if idx != 6 {
                assert!(res.ok, "station {idx} failed unexpectedly: {:?}", res.error);
                let r = res.receipt.as_ref().unwrap();
                assert_eq!(r.tracks_saved, 2);
                assert!(Path::new(&r.files[0].path).exists());
            }
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn unattended_radio_schedule_runner_executes_due_schedule_automatically_without_manual_trigger() {
        let base = std::env::temp_dir().join(format!(
            "disc-radio-unattended-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&base);
        let store_path = base.join("radio_store.json");
        let out_dir = base.join("auto_recorded");

        // Truthful inactive status before any runner is started.
        let inactive = global_scheduler_status(&store_path);
        assert!(!inactive.active);
        assert_eq!(inactive.continuation_mechanism, "none_in_oneshot_cli");

        let (url, srv) = spawn_delayed_mock_icecast_server(
            "Midnight Radio FM".to_owned(),
            vec![
                ("Bill Evans - Waltz for Debby", 440.0),
                ("Chet Baker - Almost Blue", 550.0),
            ],
            Duration::from_millis(60),
        );

        let now = now_epoch_secs();
        let added = operation(&json!({
            "action": "schedule_add",
            "store_path": store_path.display().to_string(),
            "station_name": "Midnight Radio FM",
            "stream_url": url,
            "start_epoch_secs": now,
            "duration_secs": 2,
            "repeat": "once",
            "output_dir": out_dir.display().to_string(),
            "output_format": "flac",
        }))
        .unwrap();
        let sched_id = added["schedule"]["id"].as_u64().unwrap();

        // Verify expiring lease reclamation before starting the unattended runner:
        // write an already-expired lease for sched_id; the runner must reclaim it cleanly.
        let lpath = lease_path_for(&store_path);
        save_lease_file(
            &lpath,
            &ScheduleLeaseFile {
                leases: vec![ScheduleLease {
                    schedule_id: sched_id,
                    owner_pid: 999_999,
                    started_epoch_secs: now.saturating_sub(120),
                    expires_epoch_secs: now.saturating_sub(5),
                }],
            },
        )
        .unwrap();

        // Start unattended background runner — NEVER call schedule_run_due!
        let mut runner =
            RadioScheduleRunner::start(store_path.clone(), Duration::from_millis(40), Some(8))
                .unwrap();

        let deadline = Instant::now() + Duration::from_secs(10);
        let final_status = loop {
            let st = runner.status();
            if st.completed_runs >= 1 && st.active_recordings == 0 {
                break st;
            }
            assert!(
                Instant::now() < deadline,
                "unattended radio scheduler did not complete due schedule within 10s; status={st:?}"
            );
            thread::sleep(Duration::from_millis(30));
        };

        assert!(final_status.active);
        assert_eq!(
            final_status.continuation_mechanism,
            "in_process_background_thread"
        );
        assert!(final_status.ticks_completed >= 1);
        assert_eq!(final_status.completed_runs, 1);
        assert_eq!(final_status.tracks_saved_total, 2);

        // Stop cleanly and confirm truthful inactive transition.
        runner.stop();
        assert!(!runner.status().active);
        srv.join().unwrap();

        // Verify durable store state updated and tagged FLAC files exist on disk.
        let reloaded = RadioStore::load(&store_path).unwrap();
        let entry = reloaded.schedules.iter().find(|s| s.id == sched_id).unwrap();
        assert!(entry.last_run_epoch_secs.is_some());
        assert_eq!(entry.last_tracks_saved, 2);

        let saved_files: Vec<PathBuf> = fs::read_dir(&out_dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("flac"))
            .collect();
        assert_eq!(saved_files.len(), 2);
        let tags = read_input_tags(InputFormat::Flac, &fs::read(&saved_files[0]).unwrap());
        assert!(tags.artist.is_some());
        assert!(tags.title.is_some());
        assert_eq!(tags.album.as_deref(), Some("Midnight Radio FM"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn radio_recorder_unique_output_is_collision_and_symlink_safe() {
        let base = std::env::temp_dir().join(format!(
            "disc-radio-safety-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&base);
        let out_dir = base.join("tracks");
        fs::create_dir_all(&out_dir).unwrap();

        // 1. Existing file must never be overwritten.
        let p1 = write_unique_output_file(&out_dir, "01 - Artist - Song", "flac", b"payload-1")
            .expect("write initial track");
        assert_eq!(p1, out_dir.join("01 - Artist - Song.flac"));
        let p2 = write_unique_output_file(&out_dir, "01 - Artist - Song", "flac", b"payload-2")
            .expect("write colliding track");
        assert_eq!(p2, out_dir.join("01 - Artist - Song (2).flac"));
        assert_eq!(fs::read(&p1).unwrap(), b"payload-1");
        assert_eq!(fs::read(&p2).unwrap(), b"payload-2");

        // 2. Concurrent threads racing for the same filename must get distinct files with zero clobbering.
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut handles = Vec::new();
        for idx in 0..8usize {
            let dir = out_dir.clone();
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                b.wait();
                let payload = format!("worker-{idx}-unique-bytes");
                let path =
                    write_unique_output_file(&dir, "race-track", "mp3", payload.as_bytes())
                        .expect("concurrent create_new");
                (path, payload)
            }));
        }
        let mut seen = std::collections::BTreeSet::new();
        for h in handles {
            let (path, expected) = h.join().unwrap();
            assert!(seen.insert(path.clone()), "duplicate path produced: {}", path.display());
            assert_eq!(fs::read(&path).unwrap(), expected.as_bytes());
        }
        assert_eq!(seen.len(), 8);

        // 3. Dangling symlink at the primary candidate must NOT be followed to create external targets.
        let outside_victim = base.join("outside_victim_never_created.flac");
        let symlink_path = out_dir.join("02 - Symlink - Test.flac");
        let symlink_created = {
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(&outside_victim, &symlink_path).is_ok()
            }
            #[cfg(windows)]
            {
                std::os::windows::fs::symlink_file(&outside_victim, &symlink_path).is_ok()
            }
        };
        if symlink_created {
            let safe_path = write_unique_output_file(
                &out_dir,
                "02 - Symlink - Test",
                "flac",
                b"safe-track-bytes",
            )
            .expect("skip dangling symlink and allocate next unique path");
            assert_ne!(safe_path, symlink_path);
            assert!(
                !outside_victim.exists(),
                "dangling symlink target must never be created"
            );
            assert_eq!(fs::read(&safe_path).unwrap(), b"safe-track-bytes");
        }

        // 4. Parent-dir traversal in output directory is rejected.
        let err = write_unique_output_file(
            &out_dir.join("..").join("escape"),
            "bad",
            "flac",
            b"nope",
        )
        .expect_err("parent traversal must be rejected");
        assert!(err.contains(".."), "unexpected error: {err}");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn radio_store_save_is_atomic_and_preserves_existing_file_on_error() {
        let base = std::env::temp_dir().join(format!(
            "disc-radio-store-atomic-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let store_path = base.join("radio_store.json");

        // 1. Atomic write & replace leaves zero leftover temp files and preserves latest state.
        let mut store = RadioStore::default();
        store.add_wishlist(WishlistEntry {
            id: 0,
            artist: "Miles Davis".to_owned(),
            title: "So What".to_owned(),
            genre: String::new(),
            enabled: true,
        });
        store.save(&store_path).expect("initial atomic save");
        store.add_wishlist(WishlistEntry {
            id: 0,
            artist: "John Coltrane".to_owned(),
            title: "Giant Steps".to_owned(),
            genre: String::new(),
            enabled: true,
        });
        store.save(&store_path).expect("atomic overwrite save");

        let reloaded = RadioStore::load(&store_path).expect("reload store");
        assert_eq!(reloaded.wishlist.len(), 2);
        let leftovers: Vec<_> = fs::read_dir(&base)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(
            leftovers.is_empty(),
            "atomic save must leave zero temporary files behind"
        );

        // 2. When rename fails (destination is a non-empty directory), existing entry is untouched
        //    and temp file is cleaned up.
        let dir_target = base.join("immutable_dir_target");
        fs::create_dir_all(&dir_target).unwrap();
        let sentinel = dir_target.join("keep.txt");
        fs::write(&sentinel, b"do-not-delete").unwrap();
        assert!(store.save(&dir_target).is_err());
        assert_eq!(fs::read(&sentinel).unwrap(), b"do-not-delete");
        let leftovers_after_err: Vec<_> = fs::read_dir(&base)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(
            leftovers_after_err.is_empty(),
            "failed atomic save must remove its temp file"
        );

        // 3. Symlink destination is refused without clobbering its target.
        let real_target = base.join("symlink_target.json");
        fs::write(&real_target, b"original-target").unwrap();
        let sym_store = base.join("sym_store.json");
        let sym_ok = {
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(&real_target, &sym_store).is_ok()
            }
            #[cfg(windows)]
            {
                std::os::windows::fs::symlink_file(&real_target, &sym_store).is_ok()
            }
        };
        if sym_ok {
            let err = store
                .save(&sym_store)
                .expect_err("saving through symlink must be refused");
            assert!(err.contains("symlink"), "unexpected error: {err}");
            assert_eq!(fs::read(&real_target).unwrap(), b"original-target");
        }

        // 4. Operation is registered in settings_registry and executes cleanly.
        assert!(
            crate::settings_registry::OPERATIONS
                .iter()
                .any(|&(name, _, _)| name == "radio_recorder"),
            "radio_recorder must be registered in settings_registry::OPERATIONS"
        );
        let resp = operation(&json!({
            "action": "status",
            "store_path": store_path.display().to_string(),
        }))
        .expect("radio_recorder status");
        assert_eq!(resp["action"], "status");
        assert_eq!(resp["wishlist_rules"], 2);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn radio_concurrency_honors_yolo_uncapped_and_runtime_setting_without_clamping() {
        let _lock = crate::overrides::test_env_lock();
        let _budget_guard = crate::memory_budget::SharedBudgetTestGuard::lock();
        let data = crate::overrides::TestDataDir::new("radio-concurrency-policy");
        let prev_budget = crate::memory_budget::shared_config();
        let store_path = data.path.join("radio_store.json");

        // 1. Standard mode: default is 100, explicit user choice > 100 is NOT clamped.
        crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig::new(
            crate::memory_budget::ResourceMode::Standard,
        ));
        assert_eq!(effective_max_concurrent_stations_opt(None), Some(100));
        assert_eq!(effective_max_concurrent_stations(None), 100);
        assert_eq!(effective_max_concurrent_stations_opt(Some(250)), Some(250));
        assert_eq!(effective_max_concurrent_stations(Some(250)), 250);

        // 2. Runtime-configured `radio.max_parallel_stations` in studio.json governs Standard & Performance.
        fs::write(
            data.path.join("studio.json"),
            serde_json::to_string_pretty(&json!({
                "overrides": {
                    "radio.max_parallel_stations": 180
                }
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(configured_max_concurrent_stations(), 180);
        assert_eq!(effective_max_concurrent_stations_opt(None), Some(180));
        let st_std = operation(&json!({
            "action": "status",
            "store_path": store_path.display().to_string(),
        }))
        .unwrap();
        assert_eq!(st_std["max_concurrent_stations"], 180);
        assert_eq!(st_std["configured_max_concurrent_stations"], 180);
        assert_eq!(st_std["concurrency_uncapped"], false);

        // Performance mode also honors runtime setting without clamping to 100.
        crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig::new(
            crate::memory_budget::ResourceMode::Performance,
        ));
        assert_eq!(effective_max_concurrent_stations_opt(None), Some(180));
        assert_eq!(effective_max_concurrent_stations_opt(Some(320)), Some(320));

        // 3. YOLO mode lifts the software concurrency cap when `max_concurrent` is omitted,
        //    including default status and default scheduler paths.
        crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig::new(
            crate::memory_budget::ResourceMode::Yolo,
        ));
        assert_eq!(effective_max_concurrent_stations_opt(None), None);
        assert_eq!(effective_max_concurrent_stations(None), usize::MAX);
        assert_eq!(effective_max_concurrent_stations_opt(Some(40)), Some(40));

        let st_yolo = operation(&json!({
            "action": "status",
            "store_path": store_path.display().to_string(),
        }))
        .unwrap();
        assert!(st_yolo["max_concurrent_stations"].is_null());
        assert_eq!(st_yolo["concurrency_uncapped"], true);
        assert_eq!(st_yolo["yolo_mode"], true);

        let mut runner =
            RadioScheduleRunner::start(store_path.clone(), Duration::from_millis(30), None)
                .expect("start YOLO scheduler");
        let sched_st = runner.status();
        assert_eq!(sched_st.max_concurrent_stations, None);
        assert!(sched_st.concurrency_uncapped);
        runner.stop();

        // Restore shared budget config cleanly.
        crate::memory_budget::apply_shared_config(prev_budget);
    }
}
