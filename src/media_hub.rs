//! First-class Internet Radio, Podcast, and Audiobook media hub in pure Rust.
//!
//! Provides complete, self-contained streaming audio and spoken-word workflows:
//! - **Internet Radio**: station catalog & search, favorites, custom stations,
//!   real HTTP/ICY (Shoutcast/Icecast) stream receiver and in-band `icy-metaint`
//!   demuxer, automatic `StreamTitle` + acoustic silence song splitting,
//!   ad/jingle filtering, playback-only ID3v2.3 / FLAC / WAV / M4A / Ogg tagging,
//!   bounded multicore multi-station recording, music wishlist auto-capture, and
//!   durable scheduled recordings.
//! - **Podcasts**: pure-Rust RSS 2.0 / Atom / iTunes / Podlove Simple Chapters
//!   feed parser, subscription catalog, episode discovery and search, direct and
//!   scheduled auto-downloads with format conversion and playback-only tags.
//! - **Audiobooks**: acoustic silence or explicit chapter detection, numbered
//!   chapter splitting with playback metadata, and chapter-marked `.m4b` ISO BMFF
//!   audiobook packaging with `chpl` chapter atoms.
//!
//! Zero `unsafe` code, zero external binaries, and zero provenance metadata.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::audio_track_splitter::audio_codecs::PcmTrack;
use crate::audio_track_splitter::stream::{
    decode_input, detect_format, render_output, OutputFormat,
};
use crate::audio_track_splitter::tags::TrackTags;

pub type R<T> = Result<T, String>;

/// Supported audio output formats across radio, podcast, and audiobook exports.
pub const MEDIA_HUB_OUTPUT_FORMATS: &[&str] =
    &["source", "mp3", "flac", "wav", "m4a", "m4b", "ogg"];

/// The folder the media hub keeps its state in when no other folder is
/// named.
pub fn default_data_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("DISC_LIBRARY_DATA") {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    std::env::temp_dir().join("disc-library-media-hub")
}

fn resolve_data_dir(input: &Value) -> R<PathBuf> {
    if let Some(dir) = input.get("data_dir").and_then(Value::as_str) {
        let p = PathBuf::from(dir.trim());
        validate_safe_path(&p)?;
        return Ok(p);
    }
    Ok(default_data_dir())
}

fn validate_safe_path(path: &Path) -> R<()> {
    if path.as_os_str().is_empty() {
        return Err("Path must not be empty".into());
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "Path {} must not contain parent directory traversal (..)",
            path.display()
        ));
    }
    Ok(())
}

fn sanitize_filename(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') {
                '_'
            } else {
                c
            }
        })
        .collect();
    let trimmed = cleaned.trim().trim_matches('.');
    if trimmed.is_empty() {
        "track".to_owned()
    } else {
        trimmed.chars().take(120).collect()
    }
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> R<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
    }
    let tmp = path.with_extension("json.tmp");
    let body = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    fs::write(&tmp, body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path).map_err(|e| format!("commit {}: {e}", path.display()))
}

// ===========================================================================
// Minimal Pure-Rust ID3v2.3 Playback-Only Tagger (TIT2, TPE1, TALB, TCON, TRCK)
// ===========================================================================

/// Build a playback-only ID3v2.3 tag header (`TIT2`, `TPE1`, `TALB`, `TCON`, `TRCK`).
/// Contains zero provenance, encoder, or creator fields.
pub fn build_id3v23_playback_tag(tags: &TrackTags) -> Vec<u8> {
    let mut frames = Vec::new();
    let push_text_frame = |out: &mut Vec<u8>, id: &[u8; 4], text: &str| {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        // UTF-16 with BOM (encoding byte 0x01) for full Unicode fidelity in ID3v2.3.
        let mut payload = Vec::with_capacity(3 + trimmed.len() * 2);
        payload.push(0x01);
        payload.push(0xFF);
        payload.push(0xFE);
        for unit in trimmed.encode_utf16() {
            payload.extend_from_slice(&unit.to_le_bytes());
        }
        out.extend_from_slice(id);
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(&[0x00, 0x00]); // flags
        out.extend_from_slice(&payload);
    };
    if let Some(ref t) = tags.title {
        push_text_frame(&mut frames, b"TIT2", t);
    }
    if let Some(ref a) = tags.artist {
        push_text_frame(&mut frames, b"TPE1", a);
    }
    if let Some(ref al) = tags.album {
        push_text_frame(&mut frames, b"TALB", al);
    }
    if let Some(ref g) = tags.genre {
        push_text_frame(&mut frames, b"TCON", g);
    }
    if let Some(tr) = tags.track_number {
        let s = match tags.track_total {
            Some(tot) => format!("{tr}/{tot}"),
            None => tr.to_string(),
        };
        push_text_frame(&mut frames, b"TRCK", &s);
    }
    if let Some(yr) = tags.year {
        push_text_frame(&mut frames, b"TYER", &format!("{yr:04}"));
    }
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
    out.push(3); // ID3v2.3
    out.push(0);
    out.push(0);
    out.extend_from_slice(&synchsafe);
    out.extend_from_slice(&frames);
    out
}

// ===========================================================================
// Pure-Rust HTTP / ICY Fetch & Streaming Helpers
// ===========================================================================

fn parse_http_url(url: &str) -> R<(bool, String, u16, String)> {
    let trimmed = url.trim();
    let (tls, rest) = if let Some(r) = trimmed.strip_prefix("http://") {
        (false, r)
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        (true, r)
    } else {
        return Err(format!(
            "Unsupported URL scheme in {url:?} (expected http:// or https://)"
        ));
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_owned()),
        None => (rest, "/".to_owned()),
    };
    if authority.is_empty() {
        return Err(format!("URL {url:?} has an empty host"));
    }
    let default_port = if tls { 443 } else { 80 };
    let (host, port) = if let Some(colon) = authority.rfind(':') {
        let p = authority[colon + 1..]
            .parse::<u16>()
            .map_err(|_| format!("Invalid port in URL {url:?}"))?;
        (authority[..colon].to_owned(), p)
    } else {
        (authority.to_owned(), default_port)
    };
    Ok((tls, host, port, path))
}

/// Fetch bytes from a local path, `file://` URL, or `http://`/`https://` URL.
pub fn fetch_bytes(url_or_path: &str, timeout: Duration) -> R<Vec<u8>> {
    let trimmed = url_or_path.trim();
    if let Some(file_path) = trimmed.strip_prefix("file://") {
        let p = Path::new(file_path);
        validate_safe_path(p)?;
        return fs::read(p).map_err(|e| format!("read {}: {e}", p.display()));
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return crate::stream_ingest::fetch_url(trimmed, &[], timeout);
    }
    let p = Path::new(trimmed);
    validate_safe_path(p)?;
    fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))
}

// ===========================================================================
// PART 1: INTERNET RADIO CATALOG, ICY DEMUXER, SONG SPLITTER, WISHLIST & SCHEDULES
// ===========================================================================

/// One internet radio station entry in the user's catalog.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RadioStation {
    pub id: String,
    pub name: String,
    pub stream_url: String,
    pub genre: String,
    pub country: String,
    pub language: String,
    pub bitrate_kbps: u32,
    pub codec: String,
    #[serde(default)]
    pub favorite: bool,
    #[serde(default)]
    pub custom: bool,
}

/// Built-in curated genre directory entries (user can add/edit/remove any station).
pub fn default_radio_stations() -> Vec<RadioStation> {
    vec![
        RadioStation {
            id: "classical-concert-hall".into(),
            name: "Concert Hall Classical".into(),
            stream_url: "https://streams.classical-example.invalid/concert-320.mp3".into(),
            genre: "Classical".into(),
            country: "US".into(),
            language: "en".into(),
            bitrate_kbps: 320,
            codec: "mp3".into(),
            favorite: false,
            custom: false,
        },
        RadioStation {
            id: "midnight-jazz-fm".into(),
            name: "Midnight Jazz FM".into(),
            stream_url: "https://streams.jazz-example.invalid/midnight-256.aac".into(),
            genre: "Jazz".into(),
            country: "US".into(),
            language: "en".into(),
            bitrate_kbps: 256,
            codec: "aac".into(),
            favorite: false,
            custom: false,
        },
        RadioStation {
            id: "ambient-drift-radio".into(),
            name: "Ambient Drift Radio".into(),
            stream_url: "https://streams.ambient-example.invalid/drift.flac".into(),
            genre: "Ambient".into(),
            country: "DE".into(),
            language: "en".into(),
            bitrate_kbps: 960,
            codec: "flac".into(),
            favorite: false,
            custom: false,
        },
        RadioStation {
            id: "synthwave-pulse".into(),
            name: "Electronic Pulse Radio".into(),
            stream_url: "https://streams.electronic-example.invalid/pulse-320.mp3".into(),
            genre: "Electronic".into(),
            country: "GB".into(),
            language: "en".into(),
            bitrate_kbps: 320,
            codec: "mp3".into(),
            favorite: false,
            custom: false,
        },
        RadioStation {
            id: "acoustic-sessions".into(),
            name: "Acoustic Sessions Live".into(),
            stream_url: "https://streams.acoustic-example.invalid/sessions-192.ogg".into(),
            genre: "Acoustic".into(),
            country: "CA".into(),
            language: "en".into(),
            bitrate_kbps: 192,
            codec: "ogg".into(),
            favorite: false,
            custom: false,
        },
        RadioStation {
            id: "world-talk-news".into(),
            name: "World News & Public Talk".into(),
            stream_url: "https://streams.news-example.invalid/live-128.mp3".into(),
            genre: "News & Talk".into(),
            country: "US".into(),
            language: "en".into(),
            bitrate_kbps: 128,
            codec: "mp3".into(),
            favorite: false,
            custom: false,
        },
        RadioStation {
            id: "cinema-soundtracks".into(),
            name: "Cinema Soundtracks FM".into(),
            stream_url: "https://streams.soundtrack-example.invalid/scores-320.mp3".into(),
            genre: "Soundtrack".into(),
            country: "GB".into(),
            language: "en".into(),
            bitrate_kbps: 320,
            codec: "mp3".into(),
            favorite: false,
            custom: false,
        },
        RadioStation {
            id: "classic-rock-vault".into(),
            name: "Rock Vault Stereo".into(),
            stream_url: "https://streams.rock-example.invalid/vault-256.mp3".into(),
            genre: "Rock".into(),
            country: "US".into(),
            language: "en".into(),
            bitrate_kbps: 256,
            codec: "mp3".into(),
            favorite: false,
            custom: false,
        },
    ]
}

/// Persistent radio station catalog.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadioCatalog {
    pub stations: Vec<RadioStation>,
}

impl Default for RadioCatalog {
    fn default() -> Self {
        Self {
            stations: default_radio_stations(),
        }
    }
}

impl RadioCatalog {
    pub fn load(data_dir: &Path) -> Self {
        let path = data_dir.join("radio-catalog.json");
        if let Ok(text) = fs::read_to_string(&path) {
            if let Ok(cat) = serde_json::from_str::<Self>(&text) {
                return cat;
            }
        }
        Self::default()
    }

    pub fn save(&self, data_dir: &Path) -> R<()> {
        write_json_atomic(&data_dir.join("radio-catalog.json"), self)
    }

    pub fn search(
        &self,
        query: Option<&str>,
        genre: Option<&str>,
        country: Option<&str>,
        min_bitrate_kbps: Option<u32>,
        favorites_only: bool,
    ) -> Vec<RadioStation> {
        let q = query
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let g = genre
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let c = country
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        self.stations
            .iter()
            .filter(|st| {
                if favorites_only && !st.favorite {
                    return false;
                }
                if let Some(min_br) = min_bitrate_kbps {
                    if st.bitrate_kbps < min_br {
                        return false;
                    }
                }
                if let Some(ref genre_q) = g {
                    if !st.genre.to_ascii_lowercase().contains(genre_q) {
                        return false;
                    }
                }
                if let Some(ref country_q) = c {
                    if !st.country.to_ascii_lowercase().eq(country_q) {
                        return false;
                    }
                }
                if let Some(ref text_q) = q {
                    let hay = format!(
                        "{} {} {} {} {}",
                        st.id, st.name, st.genre, st.country, st.codec
                    )
                    .to_ascii_lowercase();
                    if !hay.contains(text_q) {
                        return false;
                    }
                }
                true
            })
            .cloned()
            .collect()
    }
}

/// Parsed ICY HTTP response headers from a Shoutcast/Icecast/HTTP radio server.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IcyHeaders {
    pub station_name: String,
    pub genre: String,
    pub bitrate_kbps: u32,
    pub metaint: usize,
    pub content_type: String,
}

/// Parse ICY / HTTP response headers (supports both `ICY 200 OK` and `HTTP/1.x 200 OK`).
pub fn parse_icy_headers(raw_header_block: &str) -> R<IcyHeaders> {
    let mut lines = raw_header_block.lines();
    let status = lines.next().ok_or("Empty radio server response")?.trim();
    if !(status.contains(" 200") || status.starts_with("ICY 200")) {
        return Err(format!("Radio stream server refused request: {status}"));
    }
    let mut out = IcyHeaders::default();
    for line in lines {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim();
        match key.as_str() {
            "icy-name" => out.station_name = val.to_owned(),
            "icy-genre" => out.genre = val.to_owned(),
            "icy-br" => out.bitrate_kbps = val.parse::<u32>().unwrap_or(0),
            "icy-metaint" => out.metaint = val.parse::<usize>().unwrap_or(0),
            "content-type" => out.content_type = val.to_ascii_lowercase(),
            _ => {}
        }
    }
    Ok(out)
}

/// Parse an ICY in-band metadata block (`StreamTitle='Artist - Title';StreamUrl='...';`).
pub fn parse_icy_stream_title(meta_block: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(meta_block);
    let trimmed = text.trim_matches('\0');
    let marker = "StreamTitle='";
    let start = trimmed.find(marker)? + marker.len();
    let rest = &trimmed[start..];
    let end = rest.find("';").or_else(|| rest.rfind('\''))?;
    let title = rest[..end].trim();
    if title.is_empty() {
        None
    } else {
        Some(title.to_owned())
    }
}

/// Split an ICY `StreamTitle` into `(artist, title)`.
pub fn split_artist_title(stream_title: &str) -> (Option<String>, String) {
    let clean = stream_title.trim();
    if let Some((artist, title)) = clean.split_once(" - ") {
        let a = artist.trim();
        let t = title.trim();
        if !a.is_empty() && !t.is_empty() {
            return (Some(a.to_owned()), t.to_owned());
        }
    }
    (None, clean.to_owned())
}

/// State-machine demuxer that strips interleaved ICY metadata blocks from raw stream bytes
/// at exact `icy-metaint` intervals and yields clean audio chunks + metadata transition events.
#[derive(Clone, Debug)]
pub struct IcyStreamDemuxer {
    metaint: usize,
    audio_until_meta: usize,
    reading_meta_len: bool,
    meta_remaining: usize,
    meta_buf: Vec<u8>,
}

/// One event emitted by [`IcyStreamDemuxer::push`].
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
            reading_meta_len: false,
            meta_remaining: 0,
            meta_buf: Vec::new(),
        }
    }

    pub fn push(&mut self, chunk: &[u8]) -> Vec<IcyEvent> {
        if self.metaint == 0 {
            if chunk.is_empty() {
                return Vec::new();
            }
            return vec![IcyEvent::Audio(chunk.to_vec())];
        }
        let mut events = Vec::new();
        let mut pos = 0usize;
        let mut audio_accum = Vec::new();
        while pos < chunk.len() {
            if self.reading_meta_len {
                let len = usize::from(chunk[pos]) * 16;
                pos += 1;
                self.reading_meta_len = false;
                if len == 0 {
                    self.audio_until_meta = self.metaint;
                } else {
                    self.meta_remaining = len;
                    self.meta_buf.clear();
                    self.meta_buf.reserve(len);
                }
            } else if self.meta_remaining > 0 {
                let take = self.meta_remaining.min(chunk.len() - pos);
                self.meta_buf.extend_from_slice(&chunk[pos..pos + take]);
                pos += take;
                self.meta_remaining -= take;
                if self.meta_remaining == 0 {
                    if !audio_accum.is_empty() {
                        events.push(IcyEvent::Audio(std::mem::take(&mut audio_accum)));
                    }
                    if let Some(title) = parse_icy_stream_title(&self.meta_buf) {
                        events.push(IcyEvent::StreamTitle(title));
                    }
                    self.audio_until_meta = self.metaint;
                }
            } else {
                let take = self.audio_until_meta.min(chunk.len() - pos);
                audio_accum.extend_from_slice(&chunk[pos..pos + take]);
                pos += take;
                self.audio_until_meta -= take;
                if self.audio_until_meta == 0 {
                    if !audio_accum.is_empty() {
                        events.push(IcyEvent::Audio(std::mem::take(&mut audio_accum)));
                    }
                    self.reading_meta_len = true;
                }
            }
        }
        if !audio_accum.is_empty() {
            events.push(IcyEvent::Audio(audio_accum));
        }
        events
    }
}

/// Default ad / commercial / station-ID keywords filtered when `skip_ads = true`.
const DEFAULT_AD_KEYWORDS: &[&str] = &[
    "advertisement",
    "commercial",
    "station id",
    "jingle",
    "sponsor",
    "promo",
    "ad break",
];

fn is_ad_title(title: &str, custom_keywords: &[String]) -> bool {
    let low = title.trim().to_ascii_lowercase();
    if low.is_empty() {
        return true;
    }
    DEFAULT_AD_KEYWORDS.iter().any(|k| low.contains(k))
        || custom_keywords
            .iter()
            .any(|k| !k.trim().is_empty() && low.contains(&k.trim().to_ascii_lowercase()))
}

/// One wishlist rule for automatic capture of desired artists, songs, or genres.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RadioWishlistEntry {
    pub id: String,
    #[serde(default)]
    pub artist: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default = "default_max_matches")]
    pub max_matches: u32,
    #[serde(default)]
    pub fulfilled_count: u32,
    #[serde(default)]
    pub captured_keys: Vec<String>,
}

fn default_max_matches() -> u32 {
    10
}

impl RadioWishlistEntry {
    pub fn matches(&self, artist: Option<&str>, title: &str, genre: &str) -> bool {
        if self.fulfilled_count >= self.max_matches {
            return false;
        }
        let has_rule = !self.artist.trim().is_empty()
            || !self.title.trim().is_empty()
            || !self.genre.trim().is_empty();
        if !has_rule {
            return false;
        }
        if !self.artist.trim().is_empty() {
            let a = artist.unwrap_or("").to_ascii_lowercase();
            if !a.contains(&self.artist.trim().to_ascii_lowercase()) {
                return false;
            }
        }
        if !self.title.trim().is_empty() {
            if !title
                .to_ascii_lowercase()
                .contains(&self.title.trim().to_ascii_lowercase())
            {
                return false;
            }
        }
        if !self.genre.trim().is_empty() {
            if !genre
                .to_ascii_lowercase()
                .contains(&self.genre.trim().to_ascii_lowercase())
            {
                return false;
            }
        }
        true
    }
}

/// Persistent radio wishlist.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RadioWishlist {
    pub entries: Vec<RadioWishlistEntry>,
}

impl RadioWishlist {
    pub fn load(data_dir: &Path) -> Self {
        let path = data_dir.join("radio-wishlist.json");
        fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, data_dir: &Path) -> R<()> {
        write_json_atomic(&data_dir.join("radio-wishlist.json"), self)
    }
}

/// Scheduled radio recording job.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RadioSchedule {
    pub id: String,
    pub station_id: String,
    pub stream_url: String,
    pub start_epoch_secs: u64,
    pub duration_seconds: u64,
    /// `"once"`, `"daily"`, or `"weekly"`.
    pub recurrence: String,
    pub output_dir: String,
    pub output_format: String,
    pub split_songs: bool,
    pub skip_ads: bool,
    pub enabled: bool,
    #[serde(default)]
    pub last_run_epoch_secs: Option<u64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RadioScheduleStore {
    pub schedules: Vec<RadioSchedule>,
}

impl RadioScheduleStore {
    pub fn load(data_dir: &Path) -> Self {
        let path = data_dir.join("radio-schedules.json");
        fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, data_dir: &Path) -> R<()> {
        write_json_atomic(&data_dir.join("radio-schedules.json"), self)
    }

    pub fn due_schedules(&self, now: u64) -> Vec<RadioSchedule> {
        self.schedules
            .iter()
            .filter(|s| {
                if !s.enabled || now < s.start_epoch_secs {
                    return false;
                }
                match s.last_run_epoch_secs {
                    None => true,
                    Some(last) => match s.recurrence.as_str() {
                        "daily" => now.saturating_sub(last) >= 86_400,
                        "weekly" => now.saturating_sub(last) >= 7 * 86_400,
                        _ => false,
                    },
                }
            })
            .cloned()
            .collect()
    }
}

/// Configuration for a live radio stream recording session.
#[derive(Clone, Debug)]
pub struct RadioRecordRequest {
    pub stream_url: String,
    pub station_name: String,
    pub genre: String,
    pub output_dir: PathBuf,
    pub output_format: String,
    pub max_bytes: usize,
    pub max_duration_secs: u64,
    pub split_songs: bool,
    pub skip_ads: bool,
    pub min_track_bytes: usize,
    pub ad_keywords: Vec<String>,
    pub wishlist_dir: Option<PathBuf>,
}

/// Summary of one saved radio track.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedRadioTrack {
    pub path: String,
    pub artist: Option<String>,
    pub title: String,
    pub album: String,
    pub genre: String,
    pub bytes: usize,
    pub wishlist_matched: bool,
}

/// Summary of one radio stream recording session.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadioRecordSummary {
    pub station_name: String,
    pub genre: String,
    pub metaint: usize,
    pub content_type: String,
    pub total_audio_bytes: usize,
    pub skipped_ads: usize,
    pub skipped_short: usize,
    pub tracks: Vec<SavedRadioTrack>,
}

fn extension_for_content_type(ct: &str) -> &'static str {
    if ct.contains("flac") {
        "flac"
    } else if ct.contains("ogg") || ct.contains("opus") {
        "ogg"
    } else if ct.contains("wav") || ct.contains("wave") {
        "wav"
    } else if ct.contains("aac") || ct.contains("mp4") {
        "m4a"
    } else {
        "mp3"
    }
}

/// Record from a live HTTP/ICY radio stream, demuxing interleaved `icy-metaint` metadata,
/// splitting songs, filtering commercials/jingles, matching wishlist entries, and tagging files.
pub fn record_radio_stream(req: &RadioRecordRequest, data_dir: &Path) -> R<RadioRecordSummary> {
    validate_safe_path(&req.output_dir)?;
    fs::create_dir_all(&req.output_dir)
        .map_err(|e| format!("create {}: {e}", req.output_dir.display()))?;

    let (tls, host, port, path) = parse_http_url(&req.stream_url)?;
    if tls {
        return Err(
            "Direct ICY TLS socket streaming requires an HTTP stream or HLS playlist; use stream_ingest for HTTPS playlists"
                .into(),
        );
    }

    let addr = format!("{host}:{port}");
    let mut stream =
        TcpStream::connect(&addr).map_err(|e| format!("connect radio stream {addr}: {e}"))?;
    let timeout = Duration::from_secs(req.max_duration_secs.clamp(2, 60));
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUser-Agent: DiscLibrary\r\nIcy-MetaData: 1\r\nConnection: close\r\n\r\n"
    );
    stream
        .write_all(request.as_bytes())
        .map_err(|e| format!("write radio request: {e}"))?;

    // Read headers up to `\r\n\r\n`.
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    let header_end = loop {
        let n = stream
            .read(&mut buf)
            .map_err(|e| format!("read radio headers: {e}"))?;
        if n == 0 {
            return Err("Radio stream closed before sending headers".into());
        }
        raw.extend_from_slice(&buf[..n]);
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if raw.len() > 32 * 1024 {
            return Err("Radio response headers exceeded 32 KiB limit".into());
        }
    };

    let header_text = String::from_utf8_lossy(&raw[..header_end]).into_owned();
    let icy = parse_icy_headers(&header_text)?;
    let station_name = if !icy.station_name.is_empty() {
        icy.station_name.clone()
    } else if !req.station_name.is_empty() {
        req.station_name.clone()
    } else {
        host.clone()
    };
    let genre = if !icy.genre.is_empty() {
        icy.genre.clone()
    } else {
        req.genre.clone()
    };

    let mut demux = IcyStreamDemuxer::new(icy.metaint);
    let mut segments: Vec<(String, Vec<u8>)> = Vec::new();
    let mut current_title = String::new();
    let mut current_audio: Vec<u8> = Vec::new();
    let mut total_audio_bytes = 0usize;
    let max_bytes = req.max_bytes.max(1024);
    let started = std::time::Instant::now();
    let max_dur = Duration::from_secs(req.max_duration_secs.max(1));

    let mut feed_events = |events: Vec<IcyEvent>, total_bytes: &mut usize| {
        for ev in events {
            match ev {
                IcyEvent::Audio(bytes) => {
                    *total_bytes += bytes.len();
                    current_audio.extend_from_slice(&bytes);
                }
                IcyEvent::StreamTitle(new_title) => {
                    if current_title.is_empty() {
                        // In Shoutcast/Icecast ICY framing, the first `icy-metaint` audio bytes
                        // precede the first metadata block announcing the currently playing track.
                        current_title = new_title;
                    } else if req.split_songs && new_title != current_title {
                        if !current_audio.is_empty() {
                            segments
                                .push((current_title.clone(), std::mem::take(&mut current_audio)));
                        }
                        current_title = new_title;
                    }
                }
            }
        }
    };

    // Process leftover body bytes already read with the headers.
    if header_end + 4 < raw.len() {
        let evs = demux.push(&raw[header_end + 4..]);
        feed_events(evs, &mut total_audio_bytes);
    }

    while total_audio_bytes < max_bytes && started.elapsed() < max_dur {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let evs = demux.push(&buf[..n]);
                feed_events(evs, &mut total_audio_bytes);
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                break;
            }
            Err(e) => return Err(format!("read radio stream: {e}")),
        }
    }

    if !current_audio.is_empty() {
        let label = if current_title.is_empty() {
            station_name.clone()
        } else {
            current_title
        };
        segments.push((label, current_audio));
    }

    let mut wishlist = RadioWishlist::load(data_dir);
    let mut wishlist_dirty = false;
    let src_ext = extension_for_content_type(&icy.content_type);
    let requested_fmt = req.output_format.trim().to_ascii_lowercase();
    let mut skipped_ads = 0usize;
    let mut skipped_short = 0usize;
    let mut saved_tracks = Vec::new();

    for (idx, (raw_title, audio_bytes)) in segments.into_iter().enumerate() {
        if req.skip_ads && is_ad_title(&raw_title, &req.ad_keywords) {
            skipped_ads += 1;
            continue;
        }
        if audio_bytes.len() < req.min_track_bytes {
            skipped_short += 1;
            continue;
        }
        let (artist, title) = split_artist_title(&raw_title);
        let tags = TrackTags {
            title: Some(title.clone()),
            artist: artist.clone(),
            album: Some(station_name.clone()),
            track_number: Some((idx + 1).min(u16::MAX as usize) as u16),
            genre: if genre.is_empty() {
                None
            } else {
                Some(genre.clone())
            },
            ..Default::default()
        };

        let out_ext = if requested_fmt.is_empty() || requested_fmt == "source" {
            src_ext
        } else {
            requested_fmt.as_str()
        };
        let file_stem = match &artist {
            Some(a) => sanitize_filename(&format!("{:02} - {} - {}", idx + 1, a, title)),
            None => sanitize_filename(&format!("{:02} - {}", idx + 1, title)),
        };
        let out_path = req.output_dir.join(format!("{file_stem}.{out_ext}"));

        let final_bytes = if out_ext != src_ext {
            // Only publish a converted track after decoding and encoding it.
            // Passing source bytes through here would mislabel them as the requested format.
            let target = OutputFormat::from_option(out_ext)?;
            let input = detect_format(&audio_bytes)
                .ok_or_else(|| format!("Cannot identify radio audio for {out_ext} conversion"))?;
            let virtual_src = PathBuf::from(format!("track.{src_ext}"));
            let pcm = decode_input(input, &audio_bytes, &virtual_src)?;
            render_output(target, &pcm, &tags, 0)?
        } else if out_ext == "mp3" {
            let id3 = build_id3v23_playback_tag(&tags);
            let mut tagged = Vec::with_capacity(id3.len() + audio_bytes.len());
            tagged.extend_from_slice(&id3);
            tagged.extend_from_slice(&audio_bytes);
            tagged
        } else {
            audio_bytes
        };

        fs::write(&out_path, &final_bytes)
            .map_err(|e| format!("write {}: {e}", out_path.display()))?;

        // Check wishlist auto-capture rules with deduplication.
        let dedup_key = format!(
            "{}::{}",
            artist.as_deref().unwrap_or("").to_ascii_lowercase(),
            title.to_ascii_lowercase()
        );
        let mut matched_wishlist = false;
        for rule in &mut wishlist.entries {
            if !rule.captured_keys.contains(&dedup_key)
                && rule.matches(artist.as_deref(), &title, &genre)
            {
                rule.fulfilled_count = rule.fulfilled_count.saturating_add(1);
                rule.captured_keys.push(dedup_key.clone());
                matched_wishlist = true;
                wishlist_dirty = true;
                if let Some(ref wdir) = req.wishlist_dir {
                    validate_safe_path(wdir)?;
                    fs::create_dir_all(wdir).map_err(|e| e.to_string())?;
                    let wpath = wdir.join(format!("{file_stem}.{out_ext}"));
                    fs::write(&wpath, &final_bytes).map_err(|e| e.to_string())?;
                }
            }
        }

        saved_tracks.push(SavedRadioTrack {
            path: out_path.display().to_string(),
            artist,
            title,
            album: station_name.clone(),
            genre: genre.clone(),
            bytes: final_bytes.len(),
            wishlist_matched: matched_wishlist,
        });
    }

    if wishlist_dirty {
        wishlist.save(data_dir)?;
    }

    Ok(RadioRecordSummary {
        station_name,
        genre,
        metaint: icy.metaint,
        content_type: icy.content_type,
        total_audio_bytes,
        skipped_ads,
        skipped_short,
        tracks: saved_tracks,
    })
}

/// Record multiple radio stations concurrently using bounded multicore CPU workers (R4/R16),
/// returning deterministic per-station results in input order.
pub fn record_stations_parallel(
    requests: &[RadioRecordRequest],
    data_dir: &Path,
) -> Vec<Result<RadioRecordSummary, String>> {
    if requests.is_empty() {
        return Vec::new();
    }
    let max_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .min(requests.len())
        .max(1);
    let mut results: Vec<Option<Result<RadioRecordSummary, String>>> =
        (0..requests.len()).map(|_| None).collect();
    for chunk_start in (0..requests.len()).step_by(max_workers) {
        let chunk_end = (chunk_start + max_workers).min(requests.len());
        let slice = &requests[chunk_start..chunk_end];
        let mut chunk_out: Vec<Result<RadioRecordSummary, String>> = std::thread::scope(|s| {
            let handles: Vec<_> = slice
                .iter()
                .map(|req| s.spawn(move || record_radio_stream(req, data_dir)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("Radio worker panicked".into()))
                })
                .collect()
        });
        for (i, res) in chunk_out.drain(..).enumerate() {
            results[chunk_start + i] = Some(res);
        }
    }
    results
        .into_iter()
        .map(|o| o.unwrap_or_else(|| Err("Missing radio worker result".into())))
        .collect()
}

// ===========================================================================
// PART 2: PODCAST FEED PARSER (RSS 2.0 / ATOM / PODLOVE CHAPTERS) & SUBSCRIPTIONS
// ===========================================================================

/// One chapter cue inside a podcast episode or audiobook.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct MediaChapter {
    pub title: String,
    pub start_ms: u64,
    #[serde(default)]
    pub end_ms: Option<u64>,
}

/// One episode discovered from a podcast RSS 2.0 or Atom feed.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastEpisode {
    pub guid: String,
    pub title: String,
    pub description: String,
    pub published: String,
    pub audio_url: String,
    pub mime_type: String,
    pub length_bytes: u64,
    pub duration_seconds: u64,
    #[serde(default)]
    pub episode_number: Option<u32>,
    #[serde(default)]
    pub season_number: Option<u32>,
    #[serde(default)]
    pub chapters: Vec<MediaChapter>,
    #[serde(default)]
    pub downloaded_path: Option<String>,
    #[serde(default)]
    pub played: bool,
}

/// One subscribed podcast feed.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastSubscription {
    pub id: String,
    pub feed_url: String,
    pub title: String,
    pub author: String,
    pub description: String,
    pub language: String,
    pub auto_download: bool,
    pub keep_latest: usize,
    pub refresh_interval_minutes: u64,
    pub output_format: String,
    pub last_refreshed_epoch_secs: u64,
    pub episodes: Vec<PodcastEpisode>,
}

/// Persistent podcast subscription library.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PodcastLibrary {
    pub subscriptions: Vec<PodcastSubscription>,
}

impl PodcastLibrary {
    pub fn load(data_dir: &Path) -> Self {
        let path = data_dir.join("podcasts.json");
        fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, data_dir: &Path) -> R<()> {
        write_json_atomic(&data_dir.join("podcasts.json"), self)
    }
}

fn decode_xml_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp + 1..];
        let Some(semi) = rest.find(';') else {
            out.push('&');
            break;
        };
        let entity = &rest[..semi];
        rest = &rest[semi + 1..];
        match entity {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            e if e.starts_with("#x") || e.starts_with("#X") => {
                if let Ok(cp) = u32::from_str_radix(&e[2..], 16) {
                    if let Some(ch) = char::from_u32(cp) {
                        out.push(ch);
                    }
                }
            }
            e if e.starts_with('#') => {
                if let Ok(cp) = e[1..].parse::<u32>() {
                    if let Some(ch) = char::from_u32(cp) {
                        out.push(ch);
                    }
                }
            }
            other => {
                out.push('&');
                out.push_str(other);
                out.push(';');
            }
        }
    }
    out.push_str(rest);
    out
}

fn strip_cdata(raw: &str) -> String {
    let t = raw.trim();
    if let Some(inner) = t
        .strip_prefix("<![CDATA[")
        .and_then(|s| s.strip_suffix("]]>"))
    {
        return inner.trim().to_owned();
    }
    decode_xml_entities(t)
}

fn extract_tag_text(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut search = xml;
    while let Some(start) = search.find(&open) {
        let after = &search[start + open.len()..];
        let next_ch = after.chars().next();
        if !matches!(
            next_ch,
            Some('>') | Some(' ') | Some('\t') | Some('\n') | Some('\r')
        ) {
            search = after;
            continue;
        }
        let gt = after.find('>')?;
        if after[..gt].ends_with('/') {
            return None;
        }
        let body = &after[gt + 1..];
        let end = body.find(&close)?;
        return Some(strip_cdata(&body[..end]));
    }
    None
}

fn extract_attr(tag_slice: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let pat = format!("{attr}={quote}");
        if let Some(idx) = tag_slice.find(&pat) {
            let rest = &tag_slice[idx + pat.len()..];
            if let Some(end) = rest.find(quote) {
                return Some(decode_xml_entities(&rest[..end]));
            }
        }
    }
    None
}

fn parse_hms_to_ms(raw: &str) -> u64 {
    let clean = raw.trim();
    if clean.is_empty() {
        return 0;
    }
    let parts: Vec<&str> = clean.split(':').collect();
    let parse_sec = |s: &str| -> u64 {
        let f = s.trim().parse::<f64>().unwrap_or(0.0);
        if f.is_finite() && f >= 0.0 {
            (f * 1000.0).round() as u64
        } else {
            0
        }
    };
    match parts.len() {
        1 => parse_sec(parts[0]),
        2 => {
            let m = parts[0].trim().parse::<u64>().unwrap_or(0);
            m * 60_000 + parse_sec(parts[1])
        }
        3 => {
            let h = parts[0].trim().parse::<u64>().unwrap_or(0);
            let m = parts[1].trim().parse::<u64>().unwrap_or(0);
            h * 3_600_000 + m * 60_000 + parse_sec(parts[2])
        }
        _ => 0,
    }
}

fn extract_blocks<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = xml[pos..].find(&open) {
        let start = pos + rel;
        let after = &xml[start + open.len()..];
        let next = after.chars().next();
        if !matches!(
            next,
            Some('>') | Some(' ') | Some('\t') | Some('\n') | Some('\r')
        ) {
            pos = start + open.len();
            continue;
        }
        let Some(gt) = after.find('>') else { break };
        let body_start = start + open.len() + gt + 1;
        let Some(end_rel) = xml[body_start..].find(&close) else {
            break;
        };
        out.push(&xml[body_start..body_start + end_rel]);
        pos = body_start + end_rel + close.len();
    }
    out
}

fn extract_podlove_chapters(item_xml: &str) -> Vec<MediaChapter> {
    let mut chapters = Vec::new();
    let mut rest = item_xml;
    while let Some(idx) = rest.find("<psc:chapter") {
        let after = &rest[idx..];
        let Some(end) = after.find('>') else { break };
        let tag = &after[..end + 1];
        if let (Some(start), Some(title)) = (extract_attr(tag, "start"), extract_attr(tag, "title"))
        {
            chapters.push(MediaChapter {
                title,
                start_ms: parse_hms_to_ms(&start),
                end_ms: None,
            });
        }
        rest = &after[end + 1..];
    }
    chapters.sort_by_key(|c| c.start_ms);
    chapters
}

/// Parsed podcast feed metadata + episodes.
#[derive(Clone, Debug)]
pub struct ParsedPodcastFeed {
    pub title: String,
    pub author: String,
    pub description: String,
    pub language: String,
    pub episodes: Vec<PodcastEpisode>,
}

/// Parse an RSS 2.0 or Atom podcast feed in pure Rust (including iTunes tags & Podlove chapters).
pub fn parse_podcast_feed(xml: &str) -> R<ParsedPodcastFeed> {
    let is_atom = xml.contains("<feed") && !xml.contains("<channel");
    let (header_scope, items) = if is_atom {
        let first_entry = xml.find("<entry").unwrap_or(xml.len());
        (&xml[..first_entry], extract_blocks(xml, "entry"))
    } else {
        let channel = extract_blocks(xml, "channel")
            .into_iter()
            .next()
            .unwrap_or(xml);
        let first_item = channel.find("<item").unwrap_or(channel.len());
        (&channel[..first_item], extract_blocks(channel, "item"))
    };

    let title = extract_tag_text(header_scope, "title")
        .filter(|s| !s.is_empty())
        .ok_or("Podcast feed missing <title>")?;
    let author = extract_tag_text(header_scope, "itunes:author")
        .or_else(|| extract_tag_text(header_scope, "author"))
        .or_else(|| extract_tag_text(header_scope, "name"))
        .unwrap_or_default();
    let description = extract_tag_text(header_scope, "description")
        .or_else(|| extract_tag_text(header_scope, "subtitle"))
        .unwrap_or_default();
    let language = extract_tag_text(header_scope, "language").unwrap_or_else(|| "en".into());

    let mut episodes = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let ep_title =
            extract_tag_text(item, "title").unwrap_or_else(|| format!("Episode {}", idx + 1));
        let ep_desc = extract_tag_text(item, "description")
            .or_else(|| extract_tag_text(item, "summary"))
            .unwrap_or_default();
        let published = extract_tag_text(item, "pubDate")
            .or_else(|| extract_tag_text(item, "published"))
            .or_else(|| extract_tag_text(item, "updated"))
            .unwrap_or_default();

        // Enclosure: RSS `<enclosure url="..." type="..." length="..."/>` or Atom `<link rel="enclosure" href="..."/>`.
        let (audio_url, mime_type, length_bytes) = if let Some(enc_idx) = item.find("<enclosure") {
            let tag_end = item[enc_idx..].find('>').unwrap_or(0);
            let tag = &item[enc_idx..enc_idx + tag_end + 1];
            (
                extract_attr(tag, "url").unwrap_or_default(),
                extract_attr(tag, "type").unwrap_or_else(|| "audio/mpeg".into()),
                extract_attr(tag, "length")
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0),
            )
        } else {
            let mut found = (String::new(), "audio/mpeg".to_owned(), 0u64);
            let mut rest = *item;
            while let Some(li) = rest.find("<link") {
                let end = rest[li..].find('>').unwrap_or(0);
                let tag = &rest[li..li + end + 1];
                if extract_attr(tag, "rel").as_deref() == Some("enclosure") {
                    found = (
                        extract_attr(tag, "href").unwrap_or_default(),
                        extract_attr(tag, "type").unwrap_or_else(|| "audio/mpeg".into()),
                        extract_attr(tag, "length")
                            .and_then(|s| s.parse::<u64>().ok())
                            .unwrap_or(0),
                    );
                    break;
                }
                rest = &rest[li + end + 1..];
            }
            found
        };

        if audio_url.is_empty() {
            continue;
        }
        let guid = extract_tag_text(item, "guid")
            .or_else(|| extract_tag_text(item, "id"))
            .unwrap_or_else(|| audio_url.clone());
        let duration_seconds = extract_tag_text(item, "itunes:duration")
            .map(|s| parse_hms_to_ms(&s) / 1000)
            .unwrap_or(0);
        let episode_number = extract_tag_text(item, "itunes:episode").and_then(|s| s.parse().ok());
        let season_number = extract_tag_text(item, "itunes:season").and_then(|s| s.parse().ok());
        let chapters = extract_podlove_chapters(item);

        episodes.push(PodcastEpisode {
            guid,
            title: ep_title,
            description: ep_desc,
            published,
            audio_url,
            mime_type,
            length_bytes,
            duration_seconds,
            episode_number,
            season_number,
            chapters,
            downloaded_path: None,
            played: false,
        });
    }

    Ok(ParsedPodcastFeed {
        title,
        author,
        description,
        language,
        episodes,
    })
}

fn stable_slug(text: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for c in text.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-').to_owned();
    if trimmed.is_empty() {
        "feed".into()
    } else {
        trimmed.chars().take(64).collect()
    }
}

/// Download one podcast episode to `output_dir`, converting format if requested and embedding playback tags.
pub fn download_podcast_episode(
    sub: &PodcastSubscription,
    ep: &PodcastEpisode,
    output_dir: &Path,
    output_format: &str,
) -> R<(PathBuf, usize)> {
    validate_safe_path(output_dir)?;
    fs::create_dir_all(output_dir).map_err(|e| format!("create {}: {e}", output_dir.display()))?;
    let raw = fetch_bytes(&ep.audio_url, Duration::from_secs(30))?;
    if raw.is_empty() {
        return Err(format!(
            "Podcast episode {:?} returned zero bytes",
            ep.title
        ));
    }

    let src_ext = if ep.mime_type.contains("wav") || ep.audio_url.ends_with(".wav") {
        "wav"
    } else if ep.mime_type.contains("flac") || ep.audio_url.ends_with(".flac") {
        "flac"
    } else if ep.mime_type.contains("ogg") || ep.audio_url.ends_with(".ogg") {
        "ogg"
    } else if ep.mime_type.contains("mp4")
        || ep.mime_type.contains("aac")
        || ep.audio_url.ends_with(".m4a")
    {
        "m4a"
    } else {
        "mp3"
    };
    let req_fmt = output_format.trim().to_ascii_lowercase();
    let out_ext = if req_fmt.is_empty() || req_fmt == "source" {
        src_ext
    } else {
        req_fmt.as_str()
    };

    let tags = TrackTags {
        title: Some(ep.title.clone()),
        artist: if sub.author.is_empty() {
            None
        } else {
            Some(sub.author.clone())
        },
        album: Some(sub.title.clone()),
        track_number: ep.episode_number.map(|n| n.min(u32::from(u16::MAX)) as u16),
        genre: Some("Podcast".into()),
        ..Default::default()
    };

    let show_dir = output_dir.join(sanitize_filename(&sub.title));
    fs::create_dir_all(&show_dir).map_err(|e| e.to_string())?;
    let base_name = match ep.episode_number {
        Some(n) => sanitize_filename(&format!("E{n:03} - {}", ep.title)),
        None => sanitize_filename(&ep.title),
    };
    let out_path = show_dir.join(format!("{base_name}.{out_ext}"));

    let out_bytes = if out_ext != src_ext {
        let in_fmt =
            detect_format(&raw).ok_or("Could not detect podcast enclosure audio format")?;
        let virtual_src = PathBuf::from(format!("ep.{src_ext}"));
        let pcm = decode_input(in_fmt, &raw, &virtual_src)?;
        if out_ext == "m4b" {
            package_m4b_bytes(&pcm, &tags, &ep.chapters)?
        } else {
            let target = OutputFormat::from_option(out_ext)?;
            render_output(target, &pcm, &tags, 0)?
        }
    } else if out_ext == "mp3" && !raw.starts_with(b"ID3") {
        let id3 = build_id3v23_playback_tag(&tags);
        let mut combined = Vec::with_capacity(id3.len() + raw.len());
        combined.extend_from_slice(&id3);
        combined.extend_from_slice(&raw);
        combined
    } else {
        raw
    };

    fs::write(&out_path, &out_bytes).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    Ok((out_path, out_bytes.len()))
}

// ===========================================================================
// PART 3: AUDIOBOOK CHAPTER DETECTION, SPLITTING & .M4B PACKAGING
// ===========================================================================

/// Detect audiobook chapter spans by finding long quiet pauses in PCM audio.
pub fn detect_audiobook_chapters(
    pcm: &PcmTrack,
    silence_threshold_db: f64,
    min_silence_seconds: f64,
) -> Vec<MediaChapter> {
    let ch = pcm.channels.max(1);
    let sr = pcm.sample_rate.max(1);
    let total_frames = pcm.frames();
    let total_ms = (total_frames as u64 * 1000) / u64::from(sr);
    if total_frames == 0 {
        return Vec::new();
    }
    let thresh = 10.0f64.powf(silence_threshold_db / 20.0);
    let win_frames = ((sr as usize) / 20).max(256); // 50 ms windows
    let min_silent_wins = ((min_silence_seconds * f64::from(sr)) / (win_frames as f64))
        .ceil()
        .max(1.0) as usize;

    let mut cut_points_ms: Vec<u64> = vec![0];
    let mut silent_run = 0usize;
    let mut silent_start_frame = 0usize;
    let mut frame = 0usize;
    while frame < total_frames {
        let end = (frame + win_frames).min(total_frames);
        let mut sum_sq = 0.0f64;
        let mut n = 0usize;
        for f in frame..end {
            for c in 0..ch {
                let s = f64::from(pcm.samples[f * ch + c]);
                sum_sq += s * s;
                n += 1;
            }
        }
        let rms = (sum_sq / (n.max(1) as f64)).sqrt();
        if rms <= thresh {
            if silent_run == 0 {
                silent_start_frame = frame;
            }
            silent_run += 1;
        } else {
            if silent_run >= min_silent_wins && silent_start_frame > 0 {
                let mid_frame = silent_start_frame + (frame - silent_start_frame) / 2;
                let mid_ms = (mid_frame as u64 * 1000) / u64::from(sr);
                if mid_ms > *cut_points_ms.last().unwrap_or(&0) + 500 && mid_ms + 500 < total_ms {
                    cut_points_ms.push(mid_ms);
                }
            }
            silent_run = 0;
        }
        frame = end;
    }

    let mut chapters = Vec::with_capacity(cut_points_ms.len());
    for (i, &start_ms) in cut_points_ms.iter().enumerate() {
        let end_ms = cut_points_ms.get(i + 1).copied().unwrap_or(total_ms);
        chapters.push(MediaChapter {
            title: format!("Chapter {}", i + 1),
            start_ms,
            end_ms: Some(end_ms),
        });
    }
    chapters
}

/// Package PCM audio + playback tags + chapter table into a real ISO BMFF `.m4b` audiobook
/// containing AAC-LC audio, `chpl` chapter markers, and `ilst` playback-only metadata.
pub fn package_m4b_bytes(
    pcm: &PcmTrack,
    tags: &TrackTags,
    chapters: &[MediaChapter],
) -> R<Vec<u8>> {
    let base_m4b = render_output(OutputFormat::M4b, pcm, tags, 128)?;
    if chapters.is_empty() {
        return Ok(base_m4b);
    }
    inject_chpl_into_mp4(&base_m4b, chapters)
}

/// Append a Nero/QuickTime `chpl` chapter atom inside `moov/udta` of an ISO BMFF `.m4a`/`.m4b`
/// while preserving all existing atoms and adjusting `moov`/`udta` box sizes cleanly.
fn inject_chpl_into_mp4(mp4: &[u8], chapters: &[MediaChapter]) -> R<Vec<u8>> {
    // Build `chpl` full-box payload: version(1)=1, flags(3)=0, reserved(1)=0, count(4 BE),
    // entries: start_100ns(8 BE) + title_len(1) + utf8_title.
    let mut chpl_body = Vec::new();
    chpl_body.extend_from_slice(&[1, 0, 0, 0, 0]);
    let count = chapters.len().min(255) as u32;
    chpl_body.extend_from_slice(&count.to_be_bytes());
    for ch in chapters.iter().take(255) {
        let start_100ns = ch.start_ms.saturating_mul(10_000);
        chpl_body.extend_from_slice(&start_100ns.to_be_bytes());
        let title_bytes = ch.title.as_bytes();
        let tlen = title_bytes.len().min(255);
        chpl_body.push(tlen as u8);
        chpl_body.extend_from_slice(&title_bytes[..tlen]);
    }
    let chpl_box = make_iso_box(b"chpl", &chpl_body);

    // Find top-level `moov` box.
    let mut pos = 0usize;
    while pos + 8 <= mp4.len() {
        let size = u32::from_be_bytes(mp4[pos..pos + 4].try_into().unwrap()) as usize;
        if size < 8 || pos + size > mp4.len() {
            break;
        }
        if &mp4[pos + 4..pos + 8] == b"moov" {
            let moov_body = &mp4[pos + 8..pos + size];
            let mut new_moov_body = Vec::with_capacity(moov_body.len() + chpl_box.len() + 16);
            let mut udta_patched = false;
            let mut mpos = 0usize;
            while mpos + 8 <= moov_body.len() {
                let csize =
                    u32::from_be_bytes(moov_body[mpos..mpos + 4].try_into().unwrap()) as usize;
                if csize < 8 || mpos + csize > moov_body.len() {
                    new_moov_body.extend_from_slice(&moov_body[mpos..]);
                    break;
                }
                if &moov_body[mpos + 4..mpos + 8] == b"udta" && !udta_patched {
                    let mut udta_inner = moov_body[mpos + 8..mpos + csize].to_vec();
                    udta_inner.extend_from_slice(&chpl_box);
                    new_moov_body.extend_from_slice(&make_iso_box(b"udta", &udta_inner));
                    udta_patched = true;
                } else {
                    new_moov_body.extend_from_slice(&moov_body[mpos..mpos + csize]);
                }
                mpos += csize;
            }
            if !udta_patched {
                new_moov_body.extend_from_slice(&make_iso_box(b"udta", &chpl_box));
            }
            let new_moov = make_iso_box(b"moov", &new_moov_body);
            // If `mdat` comes after `moov`, update `stco` chunk offsets by delta.
            let delta = new_moov.len() as i64 - size as i64;
            let mut out = Vec::with_capacity(mp4.len() + chpl_box.len() + 16);
            out.extend_from_slice(&mp4[..pos]);
            let mdat_after_moov = mp4[pos + size..].windows(4).any(|w| w == b"mdat");
            let mut moov_final = new_moov;
            if mdat_after_moov && delta != 0 {
                shift_stco_offsets_in_box(&mut moov_final, delta);
            }
            out.extend_from_slice(&moov_final);
            out.extend_from_slice(&mp4[pos + size..]);
            return Ok(out);
        }
        pos += size;
    }
    Ok(mp4.to_vec())
}

fn make_iso_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

fn shift_stco_offsets_in_box(data: &mut [u8], delta: i64) {
    let mut pos = 8usize;
    while pos + 8 <= data.len() {
        let size = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        if size < 8 || pos + size > data.len() {
            break;
        }
        let fourcc = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        if matches!(&fourcc, b"trak" | b"mdia" | b"minf" | b"stbl") {
            shift_stco_offsets_in_box(&mut data[pos..pos + size], delta);
        } else if &fourcc == b"stco" && size >= 16 {
            let count = u32::from_be_bytes(data[pos + 12..pos + 16].try_into().unwrap()) as usize;
            for i in 0..count {
                let off = pos + 16 + i * 4;
                if off + 4 > pos + size {
                    break;
                }
                let old = u32::from_be_bytes(data[off..off + 4].try_into().unwrap()) as i64;
                let updated = (old + delta).max(0) as u32;
                data[off..off + 4].copy_from_slice(&updated.to_be_bytes());
            }
        }
        pos += size;
    }
}

// ===========================================================================
// UNIFIED OPERATIONS FOR CLI, MCP, ACP, A2A, AND NATIVE UI
// ===========================================================================

/// Execute one `radio_hub` operation (`catalog_list`, `catalog_search`, `station_add`,
/// `station_remove`, `station_favorite`, `record_stream`, `record_parallel`,
/// `wishlist_list`, `wishlist_add`, `wishlist_remove`, `schedule_list`, `schedule_add`,
/// `schedule_remove`, `schedule_run`, `status`).
pub fn radio_operation(input: &Value) -> R<Value> {
    let data_dir = resolve_data_dir(input)?;
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");

    match action {
        "status" => {
            let cat = RadioCatalog::load(&data_dir);
            let wl = RadioWishlist::load(&data_dir);
            let sch = RadioScheduleStore::load(&data_dir);
            let favorites = cat.stations.iter().filter(|s| s.favorite).count();
            let genres: BTreeSet<String> = cat.stations.iter().map(|s| s.genre.clone()).collect();
            Ok(json!({
                "status": "ready",
                "stations": cat.stations.len(),
                "favorites": favorites,
                "genres": genres.into_iter().collect::<Vec<_>>(),
                "wishlist_rules": wl.entries.len(),
                "schedules": sch.schedules.len(),
                "output_formats": MEDIA_HUB_OUTPUT_FORMATS,
            }))
        }
        "catalog_list" => {
            let cat = RadioCatalog::load(&data_dir);
            Ok(json!({ "stations": cat.stations }))
        }
        "catalog_search" => {
            let cat = RadioCatalog::load(&data_dir);
            let hits = cat.search(
                input.get("query").and_then(Value::as_str),
                input.get("genre").and_then(Value::as_str),
                input.get("country").and_then(Value::as_str),
                input
                    .get("min_bitrate_kbps")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32),
                input
                    .get("favorites_only")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            );
            Ok(json!({ "count": hits.len(), "stations": hits }))
        }
        "station_add" => {
            let name = input
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Provide station name")?;
            let stream_url = input
                .get("stream_url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Provide stream_url")?;
            let id = input
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| stable_slug(name));
            let mut cat = RadioCatalog::load(&data_dir);
            let station = RadioStation {
                id: id.clone(),
                name: name.to_owned(),
                stream_url: stream_url.to_owned(),
                genre: input
                    .get("genre")
                    .and_then(Value::as_str)
                    .unwrap_or("General")
                    .to_owned(),
                country: input
                    .get("country")
                    .and_then(Value::as_str)
                    .unwrap_or("US")
                    .to_owned(),
                language: input
                    .get("language")
                    .and_then(Value::as_str)
                    .unwrap_or("en")
                    .to_owned(),
                bitrate_kbps: input
                    .get("bitrate_kbps")
                    .and_then(Value::as_u64)
                    .unwrap_or(192) as u32,
                codec: input
                    .get("codec")
                    .and_then(Value::as_str)
                    .unwrap_or("mp3")
                    .to_owned(),
                favorite: input
                    .get("favorite")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                custom: true,
            };
            cat.stations.retain(|s| s.id != id);
            cat.stations.push(station.clone());
            cat.save(&data_dir)?;
            Ok(json!({ "added": station, "total": cat.stations.len() }))
        }
        "station_remove" => {
            let id = input
                .get("id")
                .and_then(Value::as_str)
                .ok_or("Provide station id")?;
            let mut cat = RadioCatalog::load(&data_dir);
            let before = cat.stations.len();
            cat.stations.retain(|s| s.id != id);
            if cat.stations.len() == before {
                return Err(format!("No radio station with id {id:?}"));
            }
            cat.save(&data_dir)?;
            Ok(json!({ "removed": id, "total": cat.stations.len() }))
        }
        "station_favorite" => {
            let id = input
                .get("id")
                .and_then(Value::as_str)
                .ok_or("Provide station id")?;
            let fav = input
                .get("favorite")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let mut cat = RadioCatalog::load(&data_dir);
            let st = cat
                .stations
                .iter_mut()
                .find(|s| s.id == id)
                .ok_or_else(|| format!("No radio station with id {id:?}"))?;
            st.favorite = fav;
            let updated = st.clone();
            cat.save(&data_dir)?;
            Ok(json!({ "station": updated }))
        }
        "record_stream" => {
            let cat = RadioCatalog::load(&data_dir);
            let station_from_id = input
                .get("station_id")
                .and_then(Value::as_str)
                .and_then(|id| cat.stations.iter().find(|s| s.id == id).cloned());
            let stream_url = input
                .get("stream_url")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .or_else(|| station_from_id.as_ref().map(|s| s.stream_url.clone()))
                .ok_or("Provide stream_url or station_id")?;
            let output_dir = input
                .get("output_dir")
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .ok_or("Provide output_dir")?;
            let req = RadioRecordRequest {
                stream_url,
                station_name: input
                    .get("station_name")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
                    .or_else(|| station_from_id.as_ref().map(|s| s.name.clone()))
                    .unwrap_or_default(),
                genre: input
                    .get("genre")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
                    .or_else(|| station_from_id.as_ref().map(|s| s.genre.clone()))
                    .unwrap_or_default(),
                output_dir,
                output_format: input
                    .get("output_format")
                    .and_then(Value::as_str)
                    .unwrap_or("source")
                    .to_owned(),
                max_bytes: input
                    .get("max_bytes")
                    .and_then(Value::as_u64)
                    .unwrap_or(8 * 1024 * 1024) as usize,
                max_duration_secs: input
                    .get("duration_seconds")
                    .and_then(Value::as_u64)
                    .unwrap_or(15),
                split_songs: input
                    .get("split_songs")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                skip_ads: input
                    .get("skip_ads")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                min_track_bytes: input
                    .get("min_track_bytes")
                    .and_then(Value::as_u64)
                    .unwrap_or(128) as usize,
                ad_keywords: input
                    .get("ad_keywords")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(ToOwned::to_owned)
                            .collect()
                    })
                    .unwrap_or_default(),
                wishlist_dir: input
                    .get("wishlist_dir")
                    .and_then(Value::as_str)
                    .map(PathBuf::from),
            };
            let summary = record_radio_stream(&req, &data_dir)?;
            serde_json::to_value(summary).map_err(|e| e.to_string())
        }
        "record_parallel" => {
            let items = input
                .get("stations")
                .and_then(Value::as_array)
                .ok_or("Provide stations array for parallel recording")?;
            let base_out = input
                .get("output_dir")
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .ok_or("Provide output_dir")?;
            let cat = RadioCatalog::load(&data_dir);
            let mut reqs = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let st_id = item.get("station_id").and_then(Value::as_str);
                let found = st_id.and_then(|id| cat.stations.iter().find(|s| s.id == id).cloned());
                let url = item
                    .get("stream_url")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
                    .or_else(|| found.as_ref().map(|s| s.stream_url.clone()))
                    .ok_or("Each parallel station item needs stream_url or station_id")?;
                let name = item
                    .get("station_name")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
                    .or_else(|| found.as_ref().map(|s| s.name.clone()))
                    .unwrap_or_else(|| format!("station-{}", idx + 1));
                let sub_dir = base_out.join(sanitize_filename(&name));
                reqs.push(RadioRecordRequest {
                    stream_url: url,
                    station_name: name,
                    genre: item
                        .get("genre")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned)
                        .or_else(|| found.as_ref().map(|s| s.genre.clone()))
                        .unwrap_or_default(),
                    output_dir: sub_dir,
                    output_format: input
                        .get("output_format")
                        .and_then(Value::as_str)
                        .unwrap_or("source")
                        .to_owned(),
                    max_bytes: input
                        .get("max_bytes")
                        .and_then(Value::as_u64)
                        .unwrap_or(4 * 1024 * 1024) as usize,
                    max_duration_secs: input
                        .get("duration_seconds")
                        .and_then(Value::as_u64)
                        .unwrap_or(15),
                    split_songs: input
                        .get("split_songs")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                    skip_ads: input
                        .get("skip_ads")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                    min_track_bytes: input
                        .get("min_track_bytes")
                        .and_then(Value::as_u64)
                        .unwrap_or(128) as usize,
                    ad_keywords: Vec::new(),
                    wishlist_dir: input
                        .get("wishlist_dir")
                        .and_then(Value::as_str)
                        .map(PathBuf::from),
                });
            }
            let outcomes = record_stations_parallel(&reqs, &data_dir);
            let mut results = Vec::with_capacity(outcomes.len());
            let mut succeeded = 0usize;
            for res in outcomes {
                match res {
                    Ok(sum) => {
                        succeeded += 1;
                        results.push(json!({ "ok": true, "summary": sum }));
                    }
                    Err(e) => results.push(json!({ "ok": false, "error": e })),
                }
            }
            Ok(json!({
                "requested": reqs.len(),
                "succeeded": succeeded,
                "results": results,
            }))
        }
        "wishlist_list" => {
            let wl = RadioWishlist::load(&data_dir);
            Ok(json!({ "entries": wl.entries }))
        }
        "wishlist_add" => {
            let artist = input
                .get("artist")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let title = input
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let genre = input
                .get("genre")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            if artist.is_empty() && title.is_empty() && genre.is_empty() {
                return Err("Wishlist rule needs at least one of artist, title, or genre".into());
            }
            let id = input
                .get("id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| stable_slug(&format!("{artist}-{title}-{genre}")));
            let mut wl = RadioWishlist::load(&data_dir);
            let entry = RadioWishlistEntry {
                id: id.clone(),
                artist,
                title,
                genre,
                max_matches: input
                    .get("max_matches")
                    .and_then(Value::as_u64)
                    .unwrap_or(10) as u32,
                fulfilled_count: 0,
                captured_keys: Vec::new(),
            };
            wl.entries.retain(|e| e.id != id);
            wl.entries.push(entry.clone());
            wl.save(&data_dir)?;
            Ok(json!({ "added": entry, "total": wl.entries.len() }))
        }
        "wishlist_remove" => {
            let id = input
                .get("id")
                .and_then(Value::as_str)
                .ok_or("Provide wishlist id")?;
            let mut wl = RadioWishlist::load(&data_dir);
            let before = wl.entries.len();
            wl.entries.retain(|e| e.id != id);
            if wl.entries.len() == before {
                return Err(format!("No wishlist entry with id {id:?}"));
            }
            wl.save(&data_dir)?;
            Ok(json!({ "removed": id, "total": wl.entries.len() }))
        }
        "schedule_list" => {
            let store = RadioScheduleStore::load(&data_dir);
            Ok(json!({ "schedules": store.schedules }))
        }
        "schedule_add" => {
            let cat = RadioCatalog::load(&data_dir);
            let station_id = input
                .get("station_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let stream_url = input
                .get("stream_url")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .or_else(|| {
                    cat.stations
                        .iter()
                        .find(|s| s.id == station_id)
                        .map(|s| s.stream_url.clone())
                })
                .ok_or("Provide stream_url or valid station_id")?;
            let output_dir = input
                .get("output_dir")
                .and_then(Value::as_str)
                .ok_or("Provide output_dir")?
                .to_owned();
            validate_safe_path(Path::new(&output_dir))?;
            let id = input
                .get("id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("sched-{}", now_epoch_secs()));
            let recurrence = input
                .get("recurrence")
                .and_then(Value::as_str)
                .unwrap_or("once")
                .to_owned();
            if !matches!(recurrence.as_str(), "once" | "daily" | "weekly") {
                return Err(format!(
                    "Invalid recurrence {recurrence:?} (use once, daily, or weekly)"
                ));
            }
            let sched = RadioSchedule {
                id: id.clone(),
                station_id,
                stream_url,
                start_epoch_secs: input
                    .get("start_epoch_secs")
                    .and_then(Value::as_u64)
                    .unwrap_or_else(now_epoch_secs),
                duration_seconds: input
                    .get("duration_seconds")
                    .and_then(Value::as_u64)
                    .unwrap_or(60)
                    .max(1),
                recurrence,
                output_dir,
                output_format: input
                    .get("output_format")
                    .and_then(Value::as_str)
                    .unwrap_or("source")
                    .to_owned(),
                split_songs: input
                    .get("split_songs")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                skip_ads: input
                    .get("skip_ads")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                enabled: input
                    .get("enabled")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                last_run_epoch_secs: None,
            };
            let mut store = RadioScheduleStore::load(&data_dir);
            store.schedules.retain(|s| s.id != id);
            store.schedules.push(sched.clone());
            store.save(&data_dir)?;
            Ok(json!({ "added": sched, "total": store.schedules.len() }))
        }
        "schedule_remove" => {
            let id = input
                .get("id")
                .and_then(Value::as_str)
                .ok_or("Provide schedule id")?;
            let mut store = RadioScheduleStore::load(&data_dir);
            let before = store.schedules.len();
            store.schedules.retain(|s| s.id != id);
            if store.schedules.len() == before {
                return Err(format!("No radio schedule with id {id:?}"));
            }
            store.save(&data_dir)?;
            Ok(json!({ "removed": id, "total": store.schedules.len() }))
        }
        "schedule_run" => {
            let now = input
                .get("now_epoch_secs")
                .and_then(Value::as_u64)
                .unwrap_or_else(now_epoch_secs);
            let mut store = RadioScheduleStore::load(&data_dir);
            let due = store.due_schedules(now);
            let mut executed = Vec::new();
            for sched in due {
                let req = RadioRecordRequest {
                    stream_url: sched.stream_url.clone(),
                    station_name: sched.station_id.clone(),
                    genre: String::new(),
                    output_dir: PathBuf::from(&sched.output_dir),
                    output_format: sched.output_format.clone(),
                    max_bytes: 8 * 1024 * 1024,
                    max_duration_secs: sched.duration_seconds,
                    split_songs: sched.split_songs,
                    skip_ads: sched.skip_ads,
                    min_track_bytes: 128,
                    ad_keywords: Vec::new(),
                    wishlist_dir: None,
                };
                match record_radio_stream(&req, &data_dir) {
                    Ok(sum) => {
                        if let Some(entry) = store.schedules.iter_mut().find(|s| s.id == sched.id) {
                            entry.last_run_epoch_secs = Some(now);
                            if entry.recurrence == "once" {
                                entry.enabled = false;
                            }
                        }
                        executed
                            .push(json!({ "schedule_id": sched.id, "ok": true, "summary": sum }));
                    }
                    Err(e) => {
                        executed.push(json!({ "schedule_id": sched.id, "ok": false, "error": e }));
                    }
                }
            }
            store.save(&data_dir)?;
            Ok(json!({ "now_epoch_secs": now, "executed": executed }))
        }
        other => Err(format!("Unknown radio_hub action {other:?}")),
    }
}

/// Execute one `podcast_hub` operation (`subscribe`, `unsubscribe`, `list`, `refresh`,
/// `episodes`, `search`, `download`, `scheduled_sync`, `status`).
pub fn podcast_operation(input: &Value) -> R<Value> {
    let data_dir = resolve_data_dir(input)?;
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");

    match action {
        "status" => {
            let lib = PodcastLibrary::load(&data_dir);
            let total_episodes: usize = lib.subscriptions.iter().map(|s| s.episodes.len()).sum();
            let downloaded: usize = lib
                .subscriptions
                .iter()
                .flat_map(|s| s.episodes.iter())
                .filter(|e| e.downloaded_path.is_some())
                .count();
            Ok(json!({
                "status": "ready",
                "subscriptions": lib.subscriptions.len(),
                "total_episodes": total_episodes,
                "downloaded_episodes": downloaded,
                "output_formats": MEDIA_HUB_OUTPUT_FORMATS,
            }))
        }
        "list" => {
            let lib = PodcastLibrary::load(&data_dir);
            Ok(json!({ "subscriptions": lib.subscriptions }))
        }
        "subscribe" => {
            let feed_url = input
                .get("feed_url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("Provide feed_url")?;
            let xml_bytes = fetch_bytes(feed_url, Duration::from_secs(15))?;
            let xml = String::from_utf8_lossy(&xml_bytes);
            let parsed = parse_podcast_feed(&xml)?;
            let id = input
                .get("id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| stable_slug(&parsed.title));
            let sub = PodcastSubscription {
                id: id.clone(),
                feed_url: feed_url.to_owned(),
                title: parsed.title,
                author: parsed.author,
                description: parsed.description,
                language: parsed.language,
                auto_download: input
                    .get("auto_download")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                keep_latest: input
                    .get("keep_latest")
                    .and_then(Value::as_u64)
                    .unwrap_or(5) as usize,
                refresh_interval_minutes: input
                    .get("refresh_interval_minutes")
                    .and_then(Value::as_u64)
                    .unwrap_or(60)
                    .max(1),
                output_format: input
                    .get("output_format")
                    .and_then(Value::as_str)
                    .unwrap_or("source")
                    .to_owned(),
                last_refreshed_epoch_secs: now_epoch_secs(),
                episodes: parsed.episodes,
            };
            let mut lib = PodcastLibrary::load(&data_dir);
            lib.subscriptions.retain(|s| s.id != id);
            lib.subscriptions.push(sub.clone());
            lib.save(&data_dir)?;
            Ok(json!({
                "subscribed": sub.id,
                "title": sub.title,
                "episodes_discovered": sub.episodes.len(),
                "subscription": sub,
            }))
        }
        "unsubscribe" => {
            let id = input
                .get("id")
                .and_then(Value::as_str)
                .ok_or("Provide podcast subscription id")?;
            let mut lib = PodcastLibrary::load(&data_dir);
            let before = lib.subscriptions.len();
            lib.subscriptions.retain(|s| s.id != id);
            if lib.subscriptions.len() == before {
                return Err(format!("No podcast subscription with id {id:?}"));
            }
            lib.save(&data_dir)?;
            Ok(json!({ "unsubscribed": id, "remaining": lib.subscriptions.len() }))
        }
        "refresh" => {
            let target_id = input.get("id").and_then(Value::as_str);
            let mut lib = PodcastLibrary::load(&data_dir);
            let mut updated = Vec::new();
            for sub in &mut lib.subscriptions {
                if let Some(tid) = target_id {
                    if sub.id != tid {
                        continue;
                    }
                }
                let xml_bytes = fetch_bytes(&sub.feed_url, Duration::from_secs(15))?;
                let parsed = parse_podcast_feed(&String::from_utf8_lossy(&xml_bytes))?;
                let existing: BTreeMap<String, (Option<String>, bool)> = sub
                    .episodes
                    .iter()
                    .map(|e| (e.guid.clone(), (e.downloaded_path.clone(), e.played)))
                    .collect();
                let mut new_count = 0usize;
                let mut merged = Vec::with_capacity(parsed.episodes.len());
                for mut ep in parsed.episodes {
                    if let Some((dl, played)) = existing.get(&ep.guid) {
                        ep.downloaded_path = dl.clone();
                        ep.played = *played;
                    } else {
                        new_count += 1;
                    }
                    merged.push(ep);
                }
                sub.episodes = merged;
                sub.last_refreshed_epoch_secs = now_epoch_secs();
                updated.push(json!({
                    "id": sub.id,
                    "title": sub.title,
                    "total_episodes": sub.episodes.len(),
                    "new_episodes": new_count,
                }));
            }
            lib.save(&data_dir)?;
            Ok(json!({ "refreshed": updated }))
        }
        "episodes" => {
            let id = input
                .get("id")
                .and_then(Value::as_str)
                .ok_or("Provide podcast id")?;
            let lib = PodcastLibrary::load(&data_dir);
            let sub = lib
                .subscriptions
                .iter()
                .find(|s| s.id == id)
                .ok_or_else(|| format!("No podcast subscription with id {id:?}"))?;
            Ok(json!({ "id": sub.id, "title": sub.title, "episodes": sub.episodes }))
        }
        "search" => {
            let q = input
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let lib = PodcastLibrary::load(&data_dir);
            let mut matches = Vec::new();
            for sub in &lib.subscriptions {
                for ep in &sub.episodes {
                    let hay = format!(
                        "{} {} {} {}",
                        sub.title, sub.author, ep.title, ep.description
                    )
                    .to_ascii_lowercase();
                    if q.is_empty() || hay.contains(&q) {
                        matches.push(json!({
                            "subscription_id": sub.id,
                            "podcast_title": sub.title,
                            "episode": ep,
                        }));
                    }
                }
            }
            Ok(json!({ "count": matches.len(), "matches": matches }))
        }
        "download" => {
            let id = input
                .get("id")
                .and_then(Value::as_str)
                .ok_or("Provide podcast id")?;
            let guid = input.get("guid").and_then(Value::as_str);
            let output_dir = input
                .get("output_dir")
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .unwrap_or_else(|| data_dir.join("podcasts"));
            let mut lib = PodcastLibrary::load(&data_dir);
            let sub = lib
                .subscriptions
                .iter_mut()
                .find(|s| s.id == id)
                .ok_or_else(|| format!("No podcast subscription with id {id:?}"))?;
            let fmt = input
                .get("output_format")
                .and_then(Value::as_str)
                .unwrap_or(&sub.output_format)
                .to_owned();
            let ep_idx = if let Some(g) = guid {
                sub.episodes
                    .iter()
                    .position(|e| e.guid == g)
                    .ok_or_else(|| format!("No episode with guid {g:?}"))?
            } else {
                0
            };
            if sub.episodes.is_empty() {
                return Err("Podcast subscription has no episodes".into());
            }
            let sub_snap = sub.clone();
            let ep_snap = sub.episodes[ep_idx].clone();
            let (path, bytes) = download_podcast_episode(&sub_snap, &ep_snap, &output_dir, &fmt)?;
            sub.episodes[ep_idx].downloaded_path = Some(path.display().to_string());
            let title = sub.episodes[ep_idx].title.clone();
            let chapters_count = sub.episodes[ep_idx].chapters.len();
            lib.save(&data_dir)?;
            Ok(json!({
                "downloaded": true,
                "podcast_id": id,
                "title": title,
                "path": path.display().to_string(),
                "bytes": bytes,
                "chapters": chapters_count,
            }))
        }
        "scheduled_sync" => {
            let now = input
                .get("now_epoch_secs")
                .and_then(Value::as_u64)
                .unwrap_or_else(now_epoch_secs);
            let output_dir = input
                .get("output_dir")
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .unwrap_or_else(|| data_dir.join("podcasts"));
            let force = input.get("force").and_then(Value::as_bool).unwrap_or(false);
            let mut lib = PodcastLibrary::load(&data_dir);
            let mut downloads = Vec::new();
            for sub in &mut lib.subscriptions {
                if !sub.auto_download {
                    continue;
                }
                let due = force
                    || now.saturating_sub(sub.last_refreshed_epoch_secs)
                        >= sub.refresh_interval_minutes.saturating_mul(60);
                if !due {
                    continue;
                }
                if let Ok(xml_bytes) = fetch_bytes(&sub.feed_url, Duration::from_secs(15)) {
                    if let Ok(parsed) = parse_podcast_feed(&String::from_utf8_lossy(&xml_bytes)) {
                        let existing: BTreeMap<String, (Option<String>, bool)> = sub
                            .episodes
                            .iter()
                            .map(|e| (e.guid.clone(), (e.downloaded_path.clone(), e.played)))
                            .collect();
                        sub.episodes = parsed
                            .episodes
                            .into_iter()
                            .map(|mut ep| {
                                if let Some((dl, played)) = existing.get(&ep.guid) {
                                    ep.downloaded_path = dl.clone();
                                    ep.played = *played;
                                }
                                ep
                            })
                            .collect();
                        sub.last_refreshed_epoch_secs = now;
                    }
                }
                let limit = sub.keep_latest.max(1);
                let sub_snap = sub.clone();
                let fmt = sub.output_format.clone();
                for ep in sub.episodes.iter_mut().take(limit) {
                    if ep.downloaded_path.is_none() {
                        match download_podcast_episode(&sub_snap, ep, &output_dir, &fmt) {
                            Ok((path, bytes)) => {
                                ep.downloaded_path = Some(path.display().to_string());
                                downloads.push(json!({
                                    "podcast_id": sub_snap.id,
                                    "guid": ep.guid,
                                    "title": ep.title,
                                    "path": path.display().to_string(),
                                    "bytes": bytes,
                                }));
                            }
                            Err(e) => {
                                downloads.push(json!({
                                    "podcast_id": sub_snap.id,
                                    "guid": ep.guid,
                                    "error": e,
                                }));
                            }
                        }
                    }
                }
            }
            lib.save(&data_dir)?;
            Ok(json!({
                "now_epoch_secs": now,
                "downloaded_count": downloads.len(),
                "downloads": downloads,
            }))
        }
        other => Err(format!("Unknown podcast_hub action {other:?}")),
    }
}

/// Execute one `audiobook_hub` operation (`analyze_chapters`, `split`, `package_m4b`, `status`).
pub fn audiobook_operation(input: &Value) -> R<Value> {
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");

    if action == "status" {
        return Ok(json!({
            "status": "ready",
            "supported_outputs": ["m4b", "m4a", "flac", "wav", "mp3", "ogg", "alac", "aiff"],
            "default_chapter_silence_db": -45.0,
            "default_chapter_min_silence_seconds": 1.2,
        }));
    }

    let source_str = input
        .get("source")
        .or_else(|| input.get("input"))
        .and_then(Value::as_str)
        .ok_or("Provide source audio path")?;
    let source = Path::new(source_str);
    validate_safe_path(source)?;
    let raw = fs::read(source).map_err(|e| format!("read {}: {e}", source.display()))?;
    let in_fmt = detect_format(&raw)
        .ok_or_else(|| format!("Unsupported audio source format for {}", source.display()))?;
    let pcm = decode_input(in_fmt, &raw, source)?;

    let silence_db = input
        .get("silence_threshold_db")
        .and_then(Value::as_f64)
        .unwrap_or(-45.0);
    let min_silence_s = input
        .get("min_silence_seconds")
        .and_then(Value::as_f64)
        .unwrap_or(1.2);

    let explicit_chapters: Option<Vec<MediaChapter>> =
        input.get("chapters").and_then(Value::as_array).map(|arr| {
            arr.iter()
                .enumerate()
                .map(|(i, item)| MediaChapter {
                    title: item
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or(&format!("Chapter {}", i + 1))
                        .to_owned(),
                    start_ms: item.get("start_ms").and_then(Value::as_u64).unwrap_or(0),
                    end_ms: item.get("end_ms").and_then(Value::as_u64),
                })
                .collect()
        });
    let chapters = explicit_chapters
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| detect_audiobook_chapters(&pcm, silence_db, min_silence_s));

    let book_title = input
        .get("book_title")
        .or_else(|| input.get("album"))
        .and_then(Value::as_str)
        .unwrap_or("Audiobook")
        .to_owned();
    let author = input
        .get("author")
        .or_else(|| input.get("artist"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let narrator = input
        .get("narrator")
        .and_then(Value::as_str)
        .map(|n| format!("Narrated by {n}"));

    match action {
        "analyze_chapters" => {
            let total_ms = (pcm.frames() as u64 * 1000) / u64::from(pcm.sample_rate.max(1));
            Ok(json!({
                "source": source.display().to_string(),
                "sample_rate": pcm.sample_rate,
                "channels": pcm.channels,
                "duration_ms": total_ms,
                "chapter_count": chapters.len(),
                "chapters": chapters,
            }))
        }
        "split" => {
            let out_dir = input
                .get("output_dir")
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .ok_or("Provide output_dir for audiobook split")?;
            validate_safe_path(&out_dir)?;
            fs::create_dir_all(&out_dir)
                .map_err(|e| format!("create {}: {e}", out_dir.display()))?;
            let fmt_str = input
                .get("output_format")
                .and_then(Value::as_str)
                .unwrap_or("flac");
            let out_fmt = OutputFormat::from_option(fmt_str)?;
            let ch_count = pcm.channels.max(1);
            let total_frames = pcm.frames();
            let total_ms = (total_frames as u64 * 1000) / u64::from(pcm.sample_rate.max(1));

            let mut written = Vec::with_capacity(chapters.len());
            for (idx, chapter) in chapters.iter().enumerate() {
                let start_frame = ((chapter.start_ms * u64::from(pcm.sample_rate)) / 1000)
                    .min(total_frames as u64) as usize;
                let end_ms = chapter
                    .end_ms
                    .or_else(|| chapters.get(idx + 1).map(|c| c.start_ms))
                    .unwrap_or(total_ms);
                let end_frame = ((end_ms * u64::from(pcm.sample_rate)) / 1000)
                    .min(total_frames as u64) as usize;
                if end_frame <= start_frame {
                    continue;
                }
                let slice_pcm = PcmTrack::new(
                    pcm.sample_rate,
                    pcm.channels,
                    pcm.samples[start_frame * ch_count..end_frame * ch_count].to_vec(),
                );
                let tags = TrackTags {
                    title: Some(chapter.title.clone()),
                    artist: author.clone(),
                    album: Some(book_title.clone()),
                    track_number: Some((idx + 1).min(u16::MAX as usize) as u16),
                    track_total: Some(chapters.len().min(u16::MAX as usize) as u16),
                    genre: Some("Audiobook".into()),
                    comment: narrator.clone(),
                    ..Default::default()
                };
                let rendered = render_output(out_fmt, &slice_pcm, &tags, 0)?;
                let fname = format!(
                    "{:02} - {}.{}",
                    idx + 1,
                    sanitize_filename(&chapter.title),
                    out_fmt.extension()
                );
                let out_path = out_dir.join(fname);
                fs::write(&out_path, &rendered)
                    .map_err(|e| format!("write {}: {e}", out_path.display()))?;
                written.push(json!({
                    "chapter": idx + 1,
                    "title": chapter.title,
                    "start_ms": chapter.start_ms,
                    "end_ms": end_ms,
                    "path": out_path.display().to_string(),
                    "bytes": rendered.len(),
                }));
            }
            Ok(json!({
                "book_title": book_title,
                "chapter_count": written.len(),
                "files": written,
            }))
        }
        "package_m4b" => {
            let out_str = input
                .get("output")
                .and_then(Value::as_str)
                .ok_or("Provide output .m4b path")?;
            let out_path = Path::new(out_str);
            validate_safe_path(out_path)?;
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            let tags = TrackTags {
                title: Some(book_title.clone()),
                artist: author,
                album: Some(book_title.clone()),
                genre: Some("Audiobook".into()),
                comment: narrator,
                ..Default::default()
            };
            let bytes = package_m4b_bytes(&pcm, &tags, &chapters)?;
            fs::write(out_path, &bytes)
                .map_err(|e| format!("write {}: {e}", out_path.display()))?;
            Ok(json!({
                "output": out_path.display().to_string(),
                "bytes": bytes.len(),
                "chapter_count": chapters.len(),
                "chapters": chapters,
                "has_chpl_atom": bytes.windows(4).any(|w| w == b"chpl"),
            }))
        }
        other => Err(format!("Unknown audiobook_hub action {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icy_demuxer_strips_exact_metadata_blocks_without_corrupting_audio() {
        let mut raw = Vec::new();
        // Metaint = 16 bytes of audio between metadata blocks.
        let seg1 = b"0123456789ABCDEF";
        let mut meta1 = b"StreamTitle='Nova Quartet - Blue Horizon';".to_vec();
        let pad1 = (16 - (meta1.len() % 16)) % 16;
        meta1.resize(meta1.len() + pad1, 0);
        let seg2 = b"GHIJKLMNOPQRSTUV";
        let mut meta2 = b"StreamTitle='Commercial Break';".to_vec();
        let pad2 = (16 - (meta2.len() % 16)) % 16;
        meta2.resize(meta2.len() + pad2, 0);

        raw.extend_from_slice(seg1);
        raw.push((meta1.len() / 16) as u8);
        raw.extend_from_slice(&meta1);
        raw.extend_from_slice(seg2);
        raw.push((meta2.len() / 16) as u8);
        raw.extend_from_slice(&meta2);

        let mut demux = IcyStreamDemuxer::new(16);
        let mut audio = Vec::new();
        let mut titles = Vec::new();
        // Feed 7 bytes at a time to stress chunk boundaries.
        for chunk in raw.chunks(7) {
            for ev in demux.push(chunk) {
                match ev {
                    IcyEvent::Audio(b) => audio.extend_from_slice(&b),
                    IcyEvent::StreamTitle(t) => titles.push(t),
                }
            }
        }
        assert_eq!(audio, b"0123456789ABCDEFGHIJKLMNOPQRSTUV");
        assert_eq!(
            titles,
            vec!["Nova Quartet - Blue Horizon", "Commercial Break"]
        );
    }

    #[test]
    fn podcast_feed_parser_handles_rss_itunes_and_podlove_chapters() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" xmlns:psc="http://podlove.org/simple-chapters">
  <channel>
    <title>Signal &amp; Craft</title>
    <itunes:author>Studio Desk</itunes:author>
    <description><![CDATA[Weekly engineering & audio craft.]]></description>
    <language>en-us</language>
    <item>
      <guid>ep-001</guid>
      <title>Episode 1: Analog Tape Restoration</title>
      <pubDate>Sat, 26 Dec 2026 12:00:00 GMT</pubDate>
      <itunes:duration>00:42:15</itunes:duration>
      <itunes:episode>1</itunes:episode>
      <enclosure url="http://127.0.0.1/ep1.wav" type="audio/wav" length="123456"/>
      <psc:chapters>
        <psc:chapter start="00:00:00" title="Intro"/>
        <psc:chapter start="00:12:30" title="Line-Lock TBC"/>
      </psc:chapters>
    </item>
  </channel>
</rss>"#;
        let parsed = parse_podcast_feed(xml).expect("parse RSS podcast");
        assert_eq!(parsed.title, "Signal & Craft");
        assert_eq!(parsed.author, "Studio Desk");
        assert_eq!(parsed.episodes.len(), 1);
        let ep = &parsed.episodes[0];
        assert_eq!(ep.guid, "ep-001");
        assert_eq!(ep.duration_seconds, 42 * 60 + 15);
        assert_eq!(ep.episode_number, Some(1));
        assert_eq!(ep.chapters.len(), 2);
        assert_eq!(ep.chapters[1].title, "Line-Lock TBC");
        assert_eq!(ep.chapters[1].start_ms, (12 * 60 + 30) * 1000);
    }
}
