//! Stream resolution, ICY metadata stripping, HLS segment capture, and unique sequence-free recording filenames.
use super::*;
use crate::stream_ingest::{self, HlsKeyMethod};
use directory::Media;
use scheduler::Job;
use std::io::{BufRead, Read, Write};
use transport::{open, Response};
use uri::RadioUrl;

enum Input {
    Direct(Response),
    Segments(Media),
    Reference,
}

struct Resolved {
    entry: Entry,
    input: Input,
    format: String,
}

fn media_format(r: &mut Response) -> R<Option<String>> {
    let ext = extension(&r.url);
    if r.mime.contains("mpegurl")
        || r.mime.contains("scpls")
        || r.mime.contains("xml")
        || r.mime.contains("json")
        || r.mime.starts_with("text/")
        || matches!(
            ext.as_str(),
            "m3u" | "m3u8" | "pls" | "xml" | "rss" | "opml" | "atom" | "json" | "xspf"
        ) && !r.mime.starts_with("audio/")
    {
        return Ok(None);
    }
    let buf = r.body.fill_buf().map_err(err)?;
    if buf.is_empty() {
        return Err("Empty stream".into());
    }
    if buf.starts_with(b"#EXT") || buf.starts_with(b"[playlist]") || buf.starts_with(b"<") {
        return Ok(None);
    }
    let signature = crate::media_organizer::probe_magic(buf);
    let kind = match r.mime.as_str() {
        "audio/mpeg" | "audio/mp3" => "mp3",
        "audio/aac" | "audio/aacp" | "audio/x-aac" => "aac",
        "audio/ogg" | "application/ogg" => "ogg",
        "audio/opus" => "opus",
        "audio/x-flac" | "audio/flac" => "flac",
        "audio/mp4" | "audio/x-m4a" => "m4a",
        "audio/wav" | "audio/x-wav" => "wav",
        "video/mp4" => "mp4",
        "video/mp2t" => "ts",
        _ => match signature {
            Some(s)
                if matches!(
                    s.canonical_extension(),
                    "mp3"
                        | "aac"
                        | "flac"
                        | "ogg"
                        | "wav"
                        | "mp4"
                        | "mkv"
                        | "ts"
                        | "aiff"
                        | "wv"
                        | "ape"
                ) =>
            {
                s.canonical_extension()
            }
            _ if r.mime.starts_with("audio/") => {
                return Err(format!("Unsupported audio type {}", r.mime))
            }
            _ => return Ok(None),
        },
    };
    Ok(Some(kind.into()))
}

pub(super) fn listing(source: &RadioUrl, timeout: Duration) -> R<directory::Listing> {
    let mut response = open(source.clone(), timeout)?;
    if let Some(format) = media_format(&mut response)? {
        let mut row = Entry::new("station", &response.station, source);
        row.codec = format;
        row.tags = response.genre;
        row.bitrate_kbps = response.bitrate;
        return Ok(directory::Listing {
            format: "stream",
            rows: vec![row],
            media: None,
        });
    }
    let base = response.url.clone();
    directory::parse(&response.text()?, &base, source)
}

fn follow(
    mut entry: Entry,
    offline: bool,
    timeout: Duration,
    chain: &mut Vec<String>,
    remaining: &mut usize,
    stop: &mut impl FnMut() -> R<bool>,
) -> R<Resolved> {
    if stop()? {
        return Err("Recording window ended during resolution".into());
    }
    if chain.contains(&entry.url) {
        return Err("Playlist loop detected".into());
    }
    if chain.len() >= 12 || *remaining == 0 {
        return Err("Too many nested playlist requests".into());
    }
    let url = location(&entry.url)?;
    if offline && url.scheme() != "file" {
        return Ok(Resolved {
            entry,
            input: Input::Reference,
            format: "reference".into(),
        });
    }
    *remaining -= 1;
    let mut r = open(url.clone(), timeout)?;
    entry.url = r.url.to_string();
    if let Some(format) = media_format(&mut r)? {
        if !r.station.is_empty() {
            entry.title = r.station.clone();
        }
        if !r.genre.is_empty() {
            entry.tags = r.genre.clone();
        }
        if r.bitrate > 0 {
            entry.bitrate_kbps = r.bitrate;
        }
        return Ok(Resolved {
            entry,
            input: Input::Direct(r),
            format,
        });
    }
    let base = r.url.clone();
    let mut doc = directory::parse(&r.text()?, &base, &url)?;
    if let Some(media) = doc.media {
        return Ok(Resolved {
            entry,
            input: Input::Segments(media),
            format: "hls".into(),
        });
    }
    if !matches!(doc.format, "m3u" | "pls" | "hls_master" | "atom" | "rss" | "xspf") {
        return Err("Browse this directory and select a station or feed first".into());
    }
    if matches!(doc.format, "m3u" | "pls" | "xspf") {
        doc.rows
            .sort_by_key(|r| std::cmp::Reverse((r.bitrate_kbps, r.url.starts_with("https:"))));
    }
    chain.push(entry.url.clone());
    let mut failure = "No playable episode or stream".to_string();
    for mut row in doc.rows.into_iter().filter(|r| r.kind != "feed") {
        if row.title == row.url {
            row.title = entry.title.clone();
        }
        match follow(row, offline, timeout, chain, remaining, stop) {
            Ok(found) => return Ok(found),
            Err(e) => failure = e,
        }
        if *remaining == 0 || matches!(doc.format, "atom" | "rss") {
            break;
        }
    }
    chain.pop();
    Err(failure)
}

pub(super) fn resolve(entry: Entry, offline: bool, timeout: Duration) -> R<Value> {
    let resolved = follow(
        entry,
        offline,
        timeout,
        &mut Vec::new(),
        &mut 64,
        &mut || Ok(false),
    )?;
    let details = match &resolved.input {
        Input::Reference => json!({"opened":false}),
        Input::Direct(r) => json!({"opened":true,"content_type":r.mime,"icy_metaint":r.interval}),
        Input::Segments(Media {
            target_duration,
            endlist,
            segments,
            ..
        }) => {
            json!({"opened":true,"target_duration":target_duration,"live":!endlist,"segments":segments.len(),"first_segment":segments[0].data.uri})
        }
    };
    Ok(json!({"entry":resolved.entry,"format":resolved.format,"details":details}))
}

#[derive(Default, Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Output {
    pub path: PathBuf,
    pub bytes: u64,
    pub segments: u64,
    pub station: String,
    pub titles: Vec<(u64, String)>,
}

fn direct(
    mut r: Response,
    file: &mut File,
    output: &mut Output,
    format: &str,
    episode: bool,
    stop: &mut impl FnMut() -> R<bool>,
) -> R<()> {
    let interval = r.interval.unwrap_or(usize::MAX);
    let mut remaining = interval;
    output.station = r.station;
    let policy = crate::memory_budget::shared_policy();
    let size = crate::memory_budget::delivery_chunk_bytes(
        &policy,
        if policy.mode == crate::memory_budget::ResourceMode::Performance {
            512 * 1024
        } else {
            64 * 1024
        },
    );
    let mut buf = Vec::new();
    buf.try_reserve_exact(size).map_err(err)?;
    buf.resize(size, 0);
    let mut prefix = Vec::new();
    loop {
        if stop()? {
            if episode {
                return Err("Episode download exceeded its recording window".into());
            }
            break;
        }
        if remaining == 0 {
            let mut n = [0];
            r.body
                .read_exact(&mut n)
                .map_err(|e| format!("Missing ICY metadata length: {e}"))?;
            let mut meta = vec![0; n[0] as usize * 16];
            r.body
                .read_exact(&mut meta)
                .map_err(|e| format!("Truncated ICY metadata: {e}"))?;
            let text = String::from_utf8(meta)
                .unwrap_or_else(|e| e.as_bytes().iter().map(|&c| char::from(c)).collect());
            if let Some((_, rest)) = text.split_once("StreamTitle='") {
                if let Some((title, _)) = rest.split_once("';") {
                    if !title.is_empty()
                        && output.titles.last().is_none_or(|(_, last)| last != title)
                    {
                        output.titles.push((output.bytes, title.to_owned()));
                    }
                }
            }
            remaining = interval;
        }
        let n = r.body.read(&mut buf[..remaining.min(size)]).map_err(err)?;
        if n == 0 {
            break;
        }
        if prefix.len() < 65536 {
            prefix.extend_from_slice(&buf[..n.min(65536 - prefix.len())]);
        }
        file.write_all(&buf[..n]).map_err(err)?;
        output.bytes += n as u64;
        remaining -= n;
    }
    let recognized = match format {
        "mp3" | "aac" => {
            prefix.starts_with(b"ID3")
                || prefix
                    .windows(4)
                    .any(|w| w[0] == 0xff && w[1] & 0xe0 == 0xe0)
        }
        "ogg" | "opus" => prefix.windows(4).any(|w| w == b"OggS"),
        "ts" => prefix.windows(189).any(|w| w[0] == 0x47 && w[188] == 0x47),
        _ => crate::media_organizer::probe_magic(&prefix).is_some(),
    };
    if !recognized {
        return Err(format!("No recognizable {format} media in stream"));
    }
    Ok(())
}

fn segments(
    url: &str,
    mut media: Media,
    file: &mut File,
    output: &mut Output,
    duration: u64,
    timeout: Duration,
    stop: &mut impl FnMut() -> R<bool>,
) -> R<String> {
    let mut next = None;
    let mut elapsed = 0.0;
    let mut init = None;
    let mut cached_key: Option<(String, [u8; 16])> = None;
    let mut format = String::new();
    loop {
        let Media {
            segments,
            endlist,
            target_duration,
            ..
        } = media;
        for part in segments {
            let seg = part.data;
            if next.is_some_and(|n| seg.sequence < n) {
                continue;
            }
            if next.is_some_and(|n| seg.sequence > n) {
                return Err("HLS window skipped a segment".into());
            }
            if stop()? || elapsed >= duration as f64 {
                return Ok(format);
            }
            if let Some(map) = &seg.map_uri {
                let identity = (map.clone(), part.init_range.clone());
                if init.as_ref() != Some(&identity) {
                    if !matches!(seg.key, HlsKeyMethod::None) {
                        return Err("Encrypted HLS initialization maps are unsupported".into());
                    }
                    let bytes =
                        transport::resource(location(map)?, part.init_range.as_ref(), timeout)?;
                    file.write_all(&bytes).map_err(err)?;
                    output.bytes += bytes.len() as u64;
                    init = Some(identity);
                }
            }
            let uri = location(&seg.uri)?;
            let raw = transport::resource(uri.clone(), part.range.as_ref(), timeout)?;
            let bytes = match seg.key {
                HlsKeyMethod::None => raw,
                HlsKeyMethod::DrmUnsupported(reason) => return Err(reason),
                HlsKeyMethod::Aes128 { uri, iv } => {
                    let key = match &cached_key {
                        Some((path, key)) if *path == uri => *key,
                        _ => {
                            let key: [u8; 16] = open(location(&uri)?, timeout)?
                                .bytes()?
                                .try_into()
                                .map_err(|_| "Invalid HLS key length")?;
                            cached_key = Some((uri, key));
                            key
                        }
                    };
                    stream_ingest::aes128_cbc_decrypt(
                        &raw,
                        &key,
                        &iv.unwrap_or((seg.sequence as u128).to_be_bytes()),
                    )?
                }
            };
            if bytes.is_empty() || bytes.first() == Some(&b'<') {
                return Err("Invalid HLS segment".into());
            }
            let ext = if seg.map_uri.is_some() {
                if !bytes.windows(4).any(|v| v == b"moof" || v == b"mdat") {
                    return Err("Missing fragmented MP4 media".into());
                }
                "mp4".into()
            } else {
                match crate::media_organizer::probe_magic(&bytes) {
                    Some(crate::media_organizer::MediaSignature::AacAdts) => "aac".into(),
                    Some(crate::media_organizer::MediaSignature::Mp3)
                        if extension(&uri) == "aac" =>
                    {
                        "aac".into()
                    }
                    Some(crate::media_organizer::MediaSignature::Mp3) => "mp3".into(),
                    _ if bytes.starts_with(&[0x0b, 0x77]) => "ac3".into(),
                    _ if bytes.len() >= 188 && bytes[0] == 0x47 => {
                        stream_ingest::check_mpegts_scrambling(&bytes)?;
                        "ts".into()
                    }
                    _ => return Err("Unrecognized HLS media segment".into()),
                }
            };
            if !format.is_empty() && format != ext {
                return Err("HLS container changed during recording".into());
            }
            format = ext;
            file.write_all(&bytes).map_err(err)?;
            output.bytes += bytes.len() as u64;
            output.segments += 1;
            elapsed += seg.duration_secs;
            next = Some(seg.sequence.checked_add(1).ok_or("HLS sequence overflow")?);
        }
        if endlist || elapsed >= duration as f64 {
            break;
        }
        let since = Instant::now();
        while since.elapsed().as_secs_f64() < target_duration / 2.0 {
            if stop()? {
                return Ok(format);
            }
            thread::sleep(Duration::from_millis(100));
        }
        media = listing(&location(url)?, timeout)?
            .media
            .ok_or("Lost HLS media playlist")?;
    }
    Ok(format)
}

/// Build a unique, sequence-free filename using sanitized title, UTC date/time,
/// and a deterministic alphabetic uniqueness tag derived from the job attempt.
pub(super) fn build_recording_stem(job: &Job) -> String {
    let label = if job.entry.title == job.entry.url {
        "Recording"
    } else {
        &job.entry.title
    };
    let title: String = label
        .chars()
        .take(60)
        .map(|c| {
            if c.is_alphanumeric() || " -_".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect();
    let clean_title = title.trim();
    let clean_title = if clean_title.is_empty() {
        "Recording"
    } else {
        clean_title
    };
    let (year, month, day, hour, minute, second) =
        civil_utc_components(job.start.min(253_402_300_799) as i64);
    let tag = safe_unique_tag(&format!("{}|{}|{}", job.entry.url, job.start, job.attempt));
    format!(
        "{clean_title}__{year:04}-{month:02}-{day:02}__{hour:02}-{minute:02}-{second:02}Z__{tag}"
    )
}

pub(super) fn record(job: &Job, timeout: Duration, mut stop: impl FnMut() -> R<bool>) -> R<Output> {
    let resolved = follow(
        job.entry.clone(),
        false,
        timeout,
        &mut Vec::new(),
        &mut 64,
        &mut stop,
    )?;
    fs::create_dir_all(&job.folder).map_err(err)?;
    let stem = build_recording_stem(job);
    let temp = job.temporary();
    let mut file = File::create_new(&temp).map_err(err)?;
    let mut output = Output::default();
    let format = match resolved.input {
        Input::Direct(r) => {
            direct(
                r,
                &mut file,
                &mut output,
                &resolved.format,
                job.entry.kind == "episode",
                &mut stop,
            )?;
            resolved.format
        }
        Input::Segments(media) => segments(
            &resolved.entry.url,
            media,
            &mut file,
            &mut output,
            job.duration,
            timeout,
            &mut stop,
        )?,
        Input::Reference => return Err("Unopened recording source".into()),
    };
    if output.bytes == 0 || format.is_empty() {
        return Err("No media recorded".into());
    }
    file.sync_all().map_err(err)?;
    drop(file);
    output.path = job.folder.join(format!("{stem}.{format}"));
    Ok(output)
}
