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

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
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

/// Maximum metadata block bytes allowed per ICY block (`255 * 16`).
const MAX_ICY_META_BYTES: usize = 255 * 16;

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

/// One persistent Audials-style wishlist rule matching artist, title, or genre.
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
        if !path.exists() {
            return Ok(Self {
                next_id: 1,
                schedules: Vec::new(),
                wishlist: Vec::new(),
            });
        }
        let text = fs::read_to_string(path)
            .map_err(|e| format!("Failed reading radio schedule store {}: {e}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("Invalid radio schedule store {}: {e}", path.display()))
    }

    pub fn save(&self, path: &Path) -> R<()> {
        reject_parent_dir(path)?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        {
            let mut file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp)
                .map_err(|e| e.to_string())?;
            file.write_all(json.as_bytes()).map_err(|e| e.to_string())?;
            file.sync_all().map_err(|e| e.to_string())?;
        }
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        fs::rename(&tmp, path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            e.to_string()
        })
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
            let _ = tcp.set_read_timeout(Some(read_timeout));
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
        let header_end = loop {
            let n = transport
                .read(&mut tmp)
                .map_err(|e| format!("Failed reading radio stream header: {e}"))?;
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

    fn read_exact_or_eof(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        let mut filled = 0usize;
        while filled < dst.len() {
            match self.read_chunk(&mut dst[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    break;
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
    let mut has_seen_title = false;
    let mut current_audio: Vec<u8> = Vec::new();
    let mut track_seq: u16 = 0;

    let flush_track = |audio_buf: &mut Vec<u8>,
                           title_info: &ParsedTrackTitle,
                           seq: &mut u16,
                           saved: &mut Vec<SavedRadioTrack>,
                           skipped: &mut usize|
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
        let out_path = unique_output_path(&opts.output_dir, &file_stem, ext);
        fs::write(&out_path, &final_bytes)
            .map_err(|e| format!("Failed writing radio track {}: {e}", out_path.display()))?;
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
        });
        audio_buf.clear();
        Ok(())
    };

    let mut scratch = [0u8; 4096];
    loop {
        if started.elapsed() >= deadline {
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
                    .read_exact_or_eof(&mut len_byte)
                    .map_err(|e| format!("Radio ICY metadata read failed: {e}"))?;
                if got == 0 {
                    break;
                }
                let meta_len = usize::from(len_byte[0]) * 16;
                if meta_len > 0 && meta_len <= MAX_ICY_META_BYTES {
                    let mut meta_buf = vec![0u8; meta_len];
                    let mgot = reader
                        .read_exact_or_eof(&mut meta_buf)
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
                                )?;
                            }
                            current_title = parsed;
                        }
                    }
                }
                until_meta = interval;
                continue;
            }

            let want = scratch.len().min(until_meta);
            let n = reader
                .read_exact_or_eof(&mut scratch[..want])
                .map_err(|e| format!("Radio stream read failed: {e}"))?;
            if n == 0 {
                break;
            }
            current_audio.extend_from_slice(&scratch[..n]);
            bytes_received += n;
            until_meta -= n;
        } else {
            let n = reader
                .read_exact_or_eof(&mut scratch)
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
        )?;
    }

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

fn unique_output_path(dir: &Path, stem: &str, ext: &str) -> PathBuf {
    let base = dir.join(format!("{stem}.{ext}"));
    if !base.exists() {
        return base;
    }
    for n in 2..10_000u32 {
        let cand = dir.join(format!("{stem} ({n}).{ext}"));
        if !cand.exists() {
            return cand;
        }
    }
    dir.join(format!("{stem}_{}.{ext}", now_epoch_secs()))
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

fn default_store_path() -> PathBuf {
    let base = std::env::var_os("DISC_LIBRARY_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("disc-library"));
    base.join("radio_schedules.json")
}

// ---------------------------------------------------------------------------
// Operation Entrypoint (`radio_recorder`)
// ---------------------------------------------------------------------------

/// Execute one `radio_recorder` operation (`record`, `schedule_add`,
/// `schedule_list`, `schedule_remove`, `schedule_due`, `schedule_run_due`,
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
            Ok(json!({
                "action": "status",
                "store_path": store_path.display().to_string(),
                "schedules_total": store.schedules.len(),
                "schedules_due": due,
                "wishlist_rules": store.wishlist.len(),
                "https_supported": disc_os_ffi::tls_http::available(),
                "output_formats": ["flac", "mp3", "m4a", "alac", "ogg", "opus", "wav", "aiff", "source"],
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
            let mut store = RadioStore::load(&store_path)?;
            let now = input
                .get("now_epoch_secs")
                .and_then(Value::as_u64)
                .unwrap_or_else(now_epoch_secs);
            let due_ids: Vec<u64> = store.due_schedules(now).into_iter().map(|s| s.id).collect();
            let wishlist = store.wishlist.clone();
            let mut runs = Vec::new();
            for id in due_ids {
                let Some(sched) = store.schedules.iter().find(|s| s.id == id).cloned() else {
                    continue;
                };
                let rec_opts = RadioRecordOptions {
                    stream_url: sched.stream_url.clone(),
                    output_dir: PathBuf::from(&sched.output_dir),
                    output_format: sched.output_format.clone(),
                    station_name_override: Some(sched.station_name.clone()),
                    duration_secs: sched.duration_secs,
                    split_songs: sched.split_songs,
                    wishlist_only: sched.wishlist_only,
                    wishlist: wishlist.clone(),
                    ..RadioRecordOptions::default()
                };
                let receipt = record_station(&rec_opts)?;
                if let Some(slot) = store.schedules.iter_mut().find(|s| s.id == id) {
                    slot.last_run_epoch_secs = Some(now);
                    slot.last_tracks_saved = receipt.tracks_saved;
                }
                runs.push(json!({
                    "schedule_id": id,
                    "station_name": sched.station_name,
                    "receipt": receipt,
                }));
            }
            store.save(&store_path)?;
            Ok(json!({
                "action": "schedule_run_due",
                "now_epoch_secs": now,
                "executed": runs.len(),
                "runs": runs,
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
            "radio_recorder: unknown action {other:?}; expected status, record, schedule_add, schedule_list, schedule_remove, schedule_due, schedule_run_due, wishlist_add, wishlist_list, or wishlist_remove"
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

        // 2. Audials-style Wishlist filtering + Scheduled Timer execution via `operation()`.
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
}
