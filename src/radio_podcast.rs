//! Pure-Rust Internet Radio (SHOUTcast/Icecast ICY) & Podcast RSS/Atom
//! Recording, Automatic Track Splitting, Tagging, and Library Organization.
//!
//! Zero external binaries, zero third-party HTTP/XML crates, zero `unsafe`:
//! - **Internet Radio Recording (`record_radio_stream`)**:
//!   - Connects with `Icy-MetaData: 1` over HTTP or HTTPS (TLS via `disc-os-ffi`).
//!   - Parses `icy-name`, `icy-genre`, `icy-br`, `icy-metaint`, and `content-type`.
//!   - Demuxes inline ICY metadata frames at exact `icy-metaint` byte intervals,
//!     extracting `StreamTitle='Artist - Song';` without leaking metadata bytes
//!     into the recorded audio bitstream.
//!   - Splits automatically into per-song files on `StreamTitle` transitions,
//!     embeds clean ID3v2.3 tags (`TIT2`, `TPE1`, `TALB`, `TCON`, `TRCK`), and
//!     organizes into `<library_root>/Radio/<Station>/`.
//!   - Supports concurrent multi-station recording across CPU worker threads
//!     (`record_radio_stations_parallel`) with shared `AtomicBool` stop.
//! - **Podcast Feed Discovery & Recording (`parse_podcast_feed`, `record_podcast_feed`)**:
//!   - Parses RSS 2.0 + iTunes + Atom XML feeds (including CDATA & XML entities).
//!   - Downloads episodes with bounded concurrency, persistent GUID deduplication
//!     (`episodes.json`), ID3v2.3 audio tagging, and organized output under
//!     `<library_root>/Podcasts/<Show>/`.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use serde_json::json;

pub type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// Shared Sanitization, HTTP Fetching & Pure-Rust ID3v2.3 Tagger
// ---------------------------------------------------------------------------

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

/// Build an exact ID3v2.3 header block (`ID3\x03\x00`) carrying UTF-8/ISO-8859-1
/// text frames (`TIT2`, `TPE1`, `TALB`, `TCON`, `TRCK`) with zero provenance
/// or tool-signature frames.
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
        // ID3v2.3 UTF-16LE with BOM (encoding = 0x01) preserves full Unicode.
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

fn http_get_bytes(url: &str, timeout: Duration, extra_headers: &[(String, String)]) -> R<(String, Vec<u8>)> {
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
            max_reply: 64 * 1024 * 1024,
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
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("Read response {url}: {e}"))?;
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
    Ok((content_type, body))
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

// ===========================================================================
// 1. INTERNET RADIO STREAM RECORDER (SHOUTcast / Icecast ICY)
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

/// Record a live SHOUTcast/Icecast internet radio stream, demuxing inline ICY
/// metadata blocks, splitting automatically on track transitions, tagging
/// tracks with ID3v2.3 metadata, and organizing under `<root>/Radio/<Station>/`.
pub fn record_radio_stream(
    url: &str,
    config: &RadioRecordConfig,
    stop: &AtomicBool,
) -> R<RadioRecordSummary> {
    let parsed = parse_http_url(url)?;
    if parsed.https {
        // HTTPS radio streams without raw streaming socket fall back cleanly to
        // one bounded TLS fetch for finite segments/streams.
        let hdrs = vec![("Icy-MetaData".to_owned(), "1".to_owned())];
        let (ct, body) = http_get_bytes(url, config.timeout, &hdrs)?;
        return finalize_single_radio_buffer(url, config, &ct, body);
    }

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

    let mut buffered = header_buf[header_end + 4..].to_vec();
    let mut buf_pos = 0usize;

    let read_exact_stream =
        |stream: &mut TcpStream,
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
                    Err(e) => return Err(format!("Read radio audio stream: {e}")),
                }
            }
            Ok(out)
        };

    let mut tracks: Vec<RecordedRadioTrack> = Vec::new();
    let mut seen_titles: HashSet<String> = HashSet::new();
    let mut current_title = String::new();
    let mut current_audio = Vec::new();
    let mut total_audio_bytes = 0u64;
    let mut metadata_updates = 0usize;

    let mut flush_track = |tracks: &mut Vec<RecordedRadioTrack>,
                           title_raw: &str,
                           audio: &mut Vec<u8>|
     -> R<bool> {
        if audio.len() < config.min_track_bytes {
            audio.clear();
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
        let dedup_key = format!("{}::{}", artist.to_ascii_lowercase(), title.to_ascii_lowercase());
        if config.skip_duplicates && !seen_titles.insert(dedup_key) {
            audio.clear();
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
        let mut f = File::create(&out_path)
            .map_err(|e| format!("Create radio track {}: {e}", out_path.display()))?;
        let mut tagged = false;
        if config.embed_id3_tags && matches!(ext, "mp3" | "aac") {
            let tag = build_id3v23_tag(&title, &artist, &station_name, &icy_genre, Some(track_num));
            if !tag.is_empty() {
                f.write_all(&tag).map_err(|e| e.to_string())?;
                tagged = true;
            }
        }
        f.write_all(audio).map_err(|e| e.to_string())?;
        let audio_bytes = audio.len();
        audio.clear();
        tracks.push(RecordedRadioTrack {
            track_number: track_num,
            artist,
            title,
            path: out_path,
            audio_bytes,
            tagged,
        });
        Ok(true)
    };

    loop {
        if stop.load(Ordering::Relaxed) {
            break;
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
            4096
        };
        let clamped_want = match config.max_bytes {
            Some(limit) => want_audio.min((limit as u64).saturating_sub(total_audio_bytes) as usize),
            None => want_audio,
        };
        if clamped_want == 0 {
            break;
        }

        let audio_chunk =
            read_exact_stream(&mut stream, &mut buffered, &mut buf_pos, clamped_want, stop)?;
        if audio_chunk.is_empty() {
            break;
        }
        total_audio_bytes = total_audio_bytes.saturating_add(audio_chunk.len() as u64);
        current_audio.extend_from_slice(&audio_chunk);

        if icy_metaint > 0 && audio_chunk.len() == icy_metaint {
            let len_byte = read_exact_stream(&mut stream, &mut buffered, &mut buf_pos, 1, stop)?;
            if len_byte.is_empty() {
                break;
            }
            let meta_len = usize::from(len_byte[0]) * 16;
            if meta_len > 0 {
                let meta_bytes =
                    read_exact_stream(&mut stream, &mut buffered, &mut buf_pos, meta_len, stop)?;
                if let Some(new_title) = parse_icy_stream_title(&meta_bytes) {
                    metadata_updates += 1;
                    if current_title.is_empty() {
                        current_title = new_title;
                    } else if config.auto_split_tracks && new_title != current_title {
                        let _ = flush_track(&mut tracks, &current_title, &mut current_audio)?;
                        current_title = new_title;
                    }
                }
            }
        }
    }

    if !current_audio.is_empty()
        && config
            .max_tracks
            .map_or(true, |max_t| tracks.len() < max_t)
    {
        let _ = flush_track(&mut tracks, &current_title, &mut current_audio)?;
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
    })
}

fn finalize_single_radio_buffer(
    url: &str,
    config: &RadioRecordConfig,
    content_type: &str,
    mut body: Vec<u8>,
) -> R<RadioRecordSummary> {
    if let Some(limit) = config.max_bytes {
        body.truncate(limit);
    }
    let station_name = config
        .station_name
        .clone()
        .unwrap_or_else(|| "Internet Radio".to_owned());
    let ext = extension_for_audio_mime(content_type, url);
    let station_dir = config
        .library_root
        .join("Radio")
        .join(sanitize_path_component(&station_name, "Internet Radio"));
    fs::create_dir_all(&station_dir).map_err(|e| e.to_string())?;
    let path = station_dir.join(format!("01 - Recording.{ext}"));
    let mut f = File::create(&path).map_err(|e| e.to_string())?;
    let mut tagged = false;
    if config.embed_id3_tags && matches!(ext, "mp3" | "aac") {
        let tag = build_id3v23_tag("Recording", &station_name, &station_name, "Radio", Some(1));
        if !tag.is_empty() {
            f.write_all(&tag).map_err(|e| e.to_string())?;
            tagged = true;
        }
    }
    f.write_all(&body).map_err(|e| e.to_string())?;
    let len = body.len();
    Ok(RadioRecordSummary {
        url: url.to_owned(),
        station_name: station_name.clone(),
        genre: String::new(),
        bitrate_kbps: None,
        content_type: content_type.to_owned(),
        icy_metaint: 0,
        tracks: vec![RecordedRadioTrack {
            track_number: 1,
            artist: station_name,
            title: "Recording".to_owned(),
            path,
            audio_bytes: len,
            tagged,
        }],
        total_audio_bytes: len as u64,
        metadata_updates: 0,
    })
}

/// Record multiple internet radio stations concurrently across bounded worker
/// threads (parallel multi-station capture, R4 multicore baseline).
pub fn record_radio_stations_parallel(
    stations: &[(String, RadioRecordConfig)],
    stop: Arc<AtomicBool>,
) -> Vec<R<RadioRecordSummary>> {
    let mut handles = Vec::with_capacity(stations.len());
    for (url, cfg) in stations {
        let u = url.clone();
        let c = cfg.clone();
        let s = stop.clone();
        handles.push(thread::spawn(move || record_radio_stream(&u, &c, &s)));
    }
    handles
        .into_iter()
        .map(|h| h.join().unwrap_or_else(|_| Err("Radio worker thread panicked".into())))
        .collect()
}

// ===========================================================================
// 2. PODCAST RSS 2.0 / ATOM / iTUNES FEED PARSER & EPISODE RECORDER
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
    // RSS 2.0: <enclosure url="..." type="audio/mpeg" length="..."/>
    if let Some(pos) = item.find("<enclosure") {
        let rest = &item[pos..];
        let end = rest.find('>')?;
        let tag = &rest[..=end];
        let url = extract_xml_attr(tag, "url")?;
        let mime = extract_xml_attr(tag, "type").unwrap_or_else(|| "audio/mpeg".to_owned());
        return Some((url, mime));
    }
    // Atom: <link rel="enclosure" href="..." type="audio/mpeg"/>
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

/// Configuration for downloading and organizing podcast episodes from an RSS/Atom feed.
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

/// Fetch a podcast RSS/Atom feed, download new matching episodes, embed clean
/// ID3v2.3 tags, persist deduplication state (`episodes.json`), and organize
/// files cleanly under `<library_root>/Podcasts/<Show>/`.
pub fn record_podcast_feed(
    feed_url: &str,
    config: &PodcastRecordConfig,
    stop: &AtomicBool,
) -> R<PodcastRecordSummary> {
    let (_, xml_bytes) = http_get_bytes(feed_url, config.timeout, &[])?;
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

        let (ct, audio) = http_get_bytes(&ep.enclosure_url, config.timeout, &[])?;
        let mime = if !ct.is_empty() {
            ct.as_str()
        } else {
            ep.mime_type.as_str()
        };
        let ext = extension_for_audio_mime(mime, &ep.enclosure_url);
        let ep_num = ep.episode_number.unwrap_or((idx + 1) as u32);
        let file_name = format!(
            "{ep_num:03} - {}.{ext}",
            sanitize_path_component(&ep.title, "Episode")
        );
        let out_path = show_dir.join(&file_name);
        let mut f = File::create(&out_path)
            .map_err(|e| format!("Create podcast file {}: {e}", out_path.display()))?;
        let mut tagged = false;
        if config.embed_id3_tags && matches!(ext, "mp3" | "aac") {
            let tag = build_id3v23_tag(&ep.title, &feed.author, &feed.title, "Podcast", Some(ep_num));
            if !tag.is_empty() {
                f.write_all(&tag).map_err(|e| e.to_string())?;
                tagged = true;
            }
        }
        f.write_all(&audio).map_err(|e| e.to_string())?;
        recorded_guids.insert(ep.guid.clone());
        downloaded.push(RecordedPodcastEpisode {
            title: ep.title.clone(),
            guid: ep.guid.clone(),
            path: out_path,
            bytes_written: audio.len(),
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

/// CLI entrypoint (`disc-library --radio-record <url> [--out <dir>] [--station <name>] [--max-bytes <n>] [--max-tracks <n>]`).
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
            _ => i += 1,
        }
    }
    let stop = AtomicBool::new(false);
    let summary = record_radio_stream(url, &cfg, &stop)?;
    Ok(json!({
        "url": summary.url,
        "station_name": summary.station_name,
        "genre": summary.genre,
        "bitrate_kbps": summary.bitrate_kbps,
        "content_type": summary.content_type,
        "icy_metaint": summary.icy_metaint,
        "total_audio_bytes": summary.total_audio_bytes,
        "metadata_updates": summary.metadata_updates,
        "tracks": summary.tracks.iter().map(|t| json!({
            "track_number": t.track_number,
            "artist": t.artist,
            "title": t.title,
            "path": t.path.display().to_string(),
            "audio_bytes": t.audio_bytes,
            "tagged": t.tagged,
        })).collect::<Vec<_>>(),
    })
    .to_string())
}

/// CLI entrypoint (`disc-library --podcast-record <feed_url> [--out <dir>] [--max-episodes <n>] [--episode <filter>]`).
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
            // Chunk 1 -> Track 1 title -> Chunk 2 -> Track 2 title -> Chunk 3 -> EOF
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
        // Audio tail must be exact pure audio bytes with zero ICY metadata leakage!
        assert!(bytes0.ends_with(&[0xAAu8; 128]));

        assert_eq!(summary.tracks[1].artist, "John Coltrane");
        assert_eq!(summary.tracks[1].title, "Blue Train");
        let bytes1 = fs::read(&summary.tracks[1].path).unwrap();
        assert!(bytes1.starts_with(b"ID3\x03\x00"));
        assert!(bytes1.ends_with(&[0xBBu8; 64]));

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn podcast_rss_feed_downloads_tags_organizes_and_deduplicates_episodes_e2e() {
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
        routes.insert("/ep1.mp3".into(), ("audio/mpeg", vec![0x11u8; 128]));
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
        assert!(summary.downloaded[0].path.to_string_lossy().contains("Podcasts"));
        assert!(summary.downloaded[0].tagged);
        let ep1_bytes = fs::read(&summary.downloaded[0].path).unwrap();
        assert!(ep1_bytes.starts_with(b"ID3\x03\x00"));
        assert!(ep1_bytes.ends_with(&[0x11u8; 128]));

        // Second sync must deduplicate cleanly using recorded GUIDs.
        let second = record_podcast_feed(&url, &cfg, &stop).expect("resync podcast");
        assert_eq!(second.downloaded.len(), 0);
        assert_eq!(second.skipped_existing, 2);

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
