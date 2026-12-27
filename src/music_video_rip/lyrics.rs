//! The lyrics of a ripped clip: where they come from, how the
//! time-synced form is read, and how they are written back.
//!
//! Lyrics are read, never invented. Three places hold them: a lyrics tag
//! inside the source recording, a sidecar `.lrc` file beside the source, and
//! a sidecar `.txt` file that holds plain words with no times. A
//! time-synced document keeps its times, so a clip cut out of the middle of
//! a song carries lyrics whose times have moved with the clip. When no
//! lyrics exist the product says so and writes none.
//!
//! The time-synced form is the one the product reads: a line may carry
//! several times, and the document may carry metadata tags such as `ar` or
//! `ti`. A time is written `[mm:ss.xx]` or `[mm:ss]`, and a time of two
//! hours and more is written `[hh:mm:ss]`. A time of three colon-separated
//! parts whose last part is above fifty-nine is read as minutes, seconds
//! and hundredths, which is the other form of the same notation.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::Path;

use super::R;
use crate::memory_budget::BudgetPolicy;

/// The words of a song and where they were read from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Found {
    /// The words themselves.
    pub lyrics: Lyrics,
    /// Where they were read from: `embedded_tags`, `sidecar` or `none`.
    pub source: &'static str,
}

/// One timed line of a lyrics document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimedLine {
    /// When the line is sung, in milliseconds from the start of the song.
    pub time_ms: i64,
    /// The words of the line.
    pub text: String,
}

/// A lyrics document: the lines it holds, with or without times.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lyrics {
    /// The lines that carry a time, in time order.
    pub lines: Vec<TimedLine>,
    /// The lines that carry no time, in the order they were read.
    pub plain: Vec<String>,
    /// The metadata the document carries, such as `ar` or `ti`.
    pub metadata: BTreeMap<String, String>,
}

impl Lyrics {
    /// True when the document holds no words at all.
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty() && self.plain.is_empty()
    }

    /// True when the document carries times on its lines.
    pub fn is_timed(&self) -> bool {
        !self.lines.is_empty()
    }

    /// The words of the document as one block of text, the timed lines
    /// first in time order and the untimed lines after them.
    pub fn plain_text(&self) -> String {
        let mut out = Vec::new();
        for line in &self.lines {
            out.push(line.text.clone());
        }
        for line in &self.plain {
            out.push(line.clone());
        }
        out.retain(|line| !line.trim().is_empty());
        out.join("\n")
    }

    /// The words of the document in the form a tag carries them.
    ///
    /// A document that carries times keeps them, written in the time-synced
    /// form, so a player that reads the tag shows the words in time. A
    /// document that carries no times keeps none.
    pub fn tag_text(&self) -> Option<String> {
        if self.is_timed() {
            let text = format_lrc(self);
            if text.trim().is_empty() {
                None
            } else {
                Some(text)
            }
        } else {
            let text = self.plain_text();
            if text.trim().is_empty() {
                None
            } else {
                Some(text)
            }
        }
    }

    /// The document with every time moved by `offset_ms`.
    ///
    /// A clip cut out of the middle of a song starts later than the song
    /// does, so the times of its lines are moved back by the moment the
    /// clip starts. Earlier superseded lines are dropped; only a line that
    /// is still active across `offset_ms` is retained at time zero.
    pub fn shifted(&self, offset_ms: i64) -> Lyrics {
        self.for_clip_with_silences(offset_ms, i64::MAX, &[])
    }

    /// The slice of this document that belongs to a clip spanning
    /// `[start_ms, end_ms)`.
    ///
    /// Lines starting at or after `end_ms` belong to later clips and are
    /// dropped. Lines starting before `start_ms` are dropped except for the
    /// single immediately preceding non-empty line when it actually continues
    /// across `start_ms` (not cleared by an empty timestamp, not replaced by a
    /// line at `start_ms`, and not terminated by an intervening silence).
    pub fn for_clip(&self, start_ms: i64, end_ms: i64) -> Lyrics {
        self.for_clip_with_silences(start_ms, end_ms, &[])
    }

    /// The slice of this document belonging to `[start_ms, end_ms)`, using
    /// detected `(silence_start_ms, silence_duration_ms)` runs to determine
    /// whether a lyric before `start_ms` ended before the clip began.
    pub fn for_clip_with_silences(
        &self,
        start_ms: i64,
        end_ms: i64,
        silence_runs: &[(u64, u64)],
    ) -> Lyrics {
        let mut out = Lyrics {
            lines: Vec::new(),
            plain: Vec::new(),
            metadata: self.metadata.clone(),
        };
        out.metadata
            .insert("offset".to_owned(), format!("{start_ms}"));
        if end_ms <= start_ms {
            return out;
        }
        if self.lines.is_empty() {
            if start_ms <= 0 {
                out.plain = self.plain.clone();
            }
            return out;
        }

        let mut ordered;
        let sorted = if self.lines.is_sorted_by_key(|line| line.time_ms) {
            self.lines.as_slice()
        } else {
            ordered = self.lines.clone();
            ordered.sort_by_key(|line| line.time_ms);
            ordered.as_slice()
        };
        let first = sorted.partition_point(|line| line.time_ms < start_ms);
        let last = sorted.partition_point(|line| line.time_ms < end_ms);

        // Any timestamped entry at the clip start — whether a new lyric or an
        // empty clear marker — terminates the preceding lyric and prevents
        // carry-in into the new clip.
        let has_event_at_start = sorted.get(first).is_some_and(|line| line.time_ms == start_ms);

        if !has_event_at_start {
            if let Some(prev) = sorted[..first].last() {
                let text_present = !prev.text.trim().is_empty();
                let ended_by_silence = silence_runs.iter().any(|&(sil_start, sil_dur)| {
                    if sil_dur == 0 {
                        return false;
                    }
                    let s = i64::try_from(sil_start).unwrap_or(i64::MAX);
                    let e = i64::try_from(sil_start.saturating_add(sil_dur)).unwrap_or(i64::MAX);
                    e > prev.time_ms && s < start_ms && (s >= prev.time_ms || e >= start_ms)
                });
                if text_present && !ended_by_silence {
                    out.lines.push(TimedLine {
                        time_ms: 0,
                        text: prev.text.clone(),
                    });
                }
            }
        }

        for line in &sorted[first..last] {
            if line.text.trim().is_empty() {
                if out
                    .lines
                    .last()
                    .is_some_and(|last| !last.text.trim().is_empty())
                {
                    out.lines.push(TimedLine {
                        time_ms: line.time_ms.saturating_sub(start_ms),
                        text: String::new(),
                    });
                }
                continue;
            }
            out.lines.push(TimedLine {
                time_ms: line.time_ms.saturating_sub(start_ms),
                text: line.text.clone(),
            });
        }

        if !out.lines.iter().any(|line| !line.text.trim().is_empty()) {
            out.lines.clear();
        }
        out
    }
}

/// Read a lyrics document.
///
/// A document that carries times on its lines is read as a time-synced
/// document; one that does not is read as plain words. The metadata tags of
/// a time-synced document are kept.
pub fn parse(text: &str) -> Lyrics {
    let mut lyrics = Lyrics::default();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let (times, rest, metadata) = split_tags(line);
        for (key, value) in metadata {
            lyrics.metadata.entry(key).or_insert(value);
        }
        if times.is_empty() {
            if !rest.is_empty() {
                lyrics.plain.push(rest.to_owned());
            }
            continue;
        }
        for time in times {
            lyrics.lines.push(TimedLine {
                time_ms: time,
                text: rest.to_owned(),
            });
        }
    }
    lyrics.lines.sort_by_key(|line| line.time_ms);
    lyrics
}

/// Read the times a line carries, the words that follow them and the
/// metadata tags among them.
///
/// A line may carry several times, as `[00:12.00][01:30.00]The words` does,
/// and each of them gives the same words a different place.
fn split_tags(line: &str) -> (Vec<i64>, String, Vec<(String, String)>) {
    let mut times = Vec::new();
    let mut metadata = Vec::new();
    let mut rest = line;
    while rest.starts_with('[') {
        let Some(end) = rest.find(']') else { break };
        let tag = &rest[1..end];
        match parse_timestamp(tag) {
            Some(time) => times.push(time),
            None => match tag.split_once(':') {
                Some((key, value)) => {
                    let key = key.trim().to_ascii_lowercase();
                    if key.is_empty()
                        || key.contains(char::is_whitespace)
                        || key.chars().all(|c| c.is_ascii_digit())
                    {
                        break;
                    }
                    metadata.push((key, value.trim().to_owned()));
                }
                None => break,
            },
        }
        rest = &rest[end + 1..];
        if times.len() > 8 {
            break;
        }
    }
    (times, rest.trim().to_owned(), metadata)
}

/// Read one time stamp, without its brackets.
///
/// The forms read are `mm:ss`, `mm:ss.xx`, `mm:ss:xx` and `hh:mm:ss`.
/// Unrepresentable timestamps that would overflow `i64` milliseconds are
/// rejected cleanly.
fn parse_timestamp(tag: &str) -> Option<i64> {
    let tag = tag.trim();
    if tag.is_empty() {
        return None;
    }
    let (main, fraction) = match tag.rsplit_once('.') {
        Some((main, fraction)) => (main, Some(fraction)),
        None => (tag, None),
    };
    let parts: Vec<&str> = main.split(':').collect();
    if parts.is_empty() || parts.len() > 3 {
        return None;
    }
    let mut values = Vec::with_capacity(parts.len());
    for part in &parts {
        let value = part.trim().parse::<i64>().ok()?;
        if value < 0 {
            return None;
        }
        values.push(value);
    }
    let mut millis = match values.len() {
        1 => values[0].checked_mul(1000)?,
        2 => values[0]
            .checked_mul(60)?
            .checked_add(values[1])?
            .checked_mul(1000)?,
        _ => {
            // Three parts are hours, minutes and seconds, unless the last
            // part is above fifty-nine, which no clock carries and which
            // therefore reads as hundredths of a second.
            if values[2] > 59 {
                let sec_ms = values[0]
                    .checked_mul(60)?
                    .checked_add(values[1])?
                    .checked_mul(1000)?;
                let frac_ms = values[2].checked_mul(10)?;
                sec_ms.checked_add(frac_ms)?
            } else {
                values[0]
                    .checked_mul(3600)?
                    .checked_add(values[1].checked_mul(60)?)?
                    .checked_add(values[2])?
                    .checked_mul(1000)?
            }
        }
    };
    if let Some(fraction) = fraction {
        let digits: String = fraction.chars().take_while(char::is_ascii_digit).collect();
        let scale = match digits.len() {
            1 => 100i64,
            2 => 10,
            3 => 1,
            _ => 0,
        };
        if scale > 0 {
            let value = digits.parse::<i64>().ok()?;
            let frac_ms = value.checked_mul(scale)?;
            millis = millis.checked_add(frac_ms)?;
        }
    }
    Some(millis)
}

/// Read a document's metadata tags.
///
/// A metadata tag is a line of the form `[ar:Artist]`. The tags are read
/// apart from the words so that a metadata line is never sung as a lyric.
pub fn parse_metadata(text: &str) -> BTreeMap<String, String> {
    let mut metadata = BTreeMap::new();
    for raw in text.lines() {
        let line = raw.trim();
        if !line.starts_with('[') {
            continue;
        }
        let Some(end) = line.find(']') else { continue };
        let tag = &line[1..end];
        let Some((key, value)) = tag.split_once(':') else { continue };
        let key = key.trim().to_ascii_lowercase();
        if key.is_empty()
            || key.contains(char::is_whitespace)
            || key.chars().all(|c| c.is_ascii_digit())
        {
            continue;
        }
        metadata.insert(key, value.trim().to_owned());
    }
    metadata
}

/// Write a document in the time-synced form.
///
/// The lines are written in time order, each with its time in brackets. The
/// metadata tags are written first, so a reader that meets them knows the
/// document before it meets the words.
pub fn format_lrc(lyrics: &Lyrics) -> String {
    let mut out = String::new();
    for (key, value) in &lyrics.metadata {
        if key == "offset" {
            continue;
        }
        out.push_str(&format!("[{key}:{value}]\n"));
    }
    let mut lines = lyrics.lines.clone();
    lines.sort_by_key(|line| line.time_ms);
    for line in lines {
        out.push_str(&format!("[{}]{}\n", format_timestamp(line.time_ms), line.text));
    }
    for line in &lyrics.plain {
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Write one time in the `[mm:ss.xx]` form.
pub fn format_timestamp(time_ms: i64) -> String {
    let time_ms = time_ms.max(0);
    let minutes = time_ms / 60_000;
    let seconds = (time_ms % 60_000) / 1000;
    let millis = time_ms % 1000;
    if millis % 10 == 0 {
        format!("{minutes:02}:{seconds:02}.{:02}", millis / 10)
    } else {
        format!("{minutes:02}:{seconds:02}.{millis:03}")
    }
}

/// The names a sidecar lyrics file may hold, in the order they are tried.
pub const SIDECAR_EXTENSIONS: [&str; 3] = ["lrc", "txt", "lyrics"];

/// Read the words of a song from the place the caller names.
///
/// `auto` reads the tags inside the recording first and the sidecar beside
/// it second. `embedded` reads only the tags, `sidecar` reads only the file
/// beside the recording, and `none` reads nothing at all. A place that
/// holds no words is reported as holding none; nothing is invented.
pub fn read_for(path: &Path, source: &str) -> R<Found> {
    let policy = crate::memory_budget::shared_system_policy();
    read_for_with_policy(path, source, &policy)
}

/// Read the words of a song under an explicit R16 [`BudgetPolicy`].
pub(crate) fn read_for_with_policy(
    path: &Path,
    source: &str,
    policy: &BudgetPolicy,
) -> R<Found> {
    match source {
        "none" => Ok(Found {
            lyrics: Lyrics::default(),
            source: "none",
        }),
        "embedded" => read_embedded(path),
        "sidecar" => read_sidecar(path, policy),
        "auto" => {
            let embedded = read_embedded(path)?;
            if !embedded.lyrics.is_empty() {
                return Ok(embedded);
            }
            read_sidecar(path, policy)
        }
        other => Err(format!(
            "music_video_rip: unknown lyrics_source {other:?}; expected auto, embedded, sidecar or none"
        )),
    }
}

/// The words the tags inside the recording carry.
///
/// The item list of an MP4 file is read from the movie header alone, and
/// the tag block of every other container sits at the head of the file, so
/// a recording of any length is read without being held in memory.
fn read_embedded(path: &Path) -> R<Found> {
    let empty = || Found {
        lyrics: Lyrics::default(),
        source: "embedded_tags",
    };
    let Some(format) = super::detect_file_format(path) else {
        return Ok(empty());
    };
    let tags = match format {
        crate::audio_track_splitter::stream::InputFormat::Mp4 => {
            let Ok(ilst) = read_item_list(path) else {
                return Ok(empty());
            };
            let mut tags = crate::audio_track_splitter::tags::TrackTags::default();
            crate::audio_track_splitter::mp4_audio::read_mp4_items(&mut tags, &ilst);
            tags
        }
        crate::audio_track_splitter::stream::InputFormat::Mkv => {
            let Ok(meta) = crate::media_pipeline::mkv::read_mkv_metadata(path) else {
                return Ok(empty());
            };
            let mut tags = crate::audio_track_splitter::tags::TrackTags::default();
            for (name, value) in &meta.tags {
                let key = name.trim().to_ascii_uppercase();
                if matches!(key.as_str(), "LYRICS" | "UNSYNCEDLYRICS") && !value.trim().is_empty() {
                    tags.lyrics = Some(value.clone());
                    break;
                }
            }
            tags
        }
        _ => crate::audio_track_splitter::tags::read_input_tags(format, &read_head(path)?),
    };
    let Some(text) = tags.lyrics else {
        return Ok(empty());
    };
    if text.trim().is_empty() {
        return Ok(empty());
    }
    Ok(Found {
        lyrics: parse(&text),
        source: "embedded_tags",
    })
}

/// The item list of a recording's metadata, read without holding the whole
/// file.
///
/// The item list holds the name, the artist, the words of a song and the
/// cover art of a recording. It lives inside the movie header, so only
/// that part of the file is read.
fn read_item_list(path: &Path) -> R<Vec<u8>> {
    use crate::media_pipeline::mp4;
    let moov = mp4::top_level_box(path, b"moov")?;
    let Some(udta) = mp4::find_box(&moov, b"udta") else {
        return Ok(Vec::new());
    };
    let Some(meta) = mp4::find_box(udta, b"meta") else {
        return Ok(Vec::new());
    };
    // The metadata box carries four bytes of its own before its children
    // begin: a version and a set of flags.
    let Some(children) = meta.get(4..) else {
        return Ok(Vec::new());
    };
    Ok(mp4::find_box(children, b"ilst").unwrap_or(&[]).to_vec())
}

/// The head of a file, read as one block.
///
/// The tag block of every container this product reads sits at the head of
/// the file, so the head is all the words need.
fn read_head(path: &Path) -> R<Vec<u8>> {
    use std::io::Read;
    const HEAD: usize = 1024 * 1024;
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut head = vec![0u8; HEAD];
    let mut filled = 0usize;
    while filled < HEAD {
        let read = file
            .read(&mut head[filled..])
            .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        if read == 0 {
            break;
        }
        filled += read;
    }
    head.truncate(filled);
    Ok(head)
}

/// Streaming read buffer sizing and incremental budget growth granularity for
/// sidecar lyrics files. These bound only the per-chunk I/O scratch buffer;
/// there is no artificial file-size cap and YOLO mode remains uncapped.
const SIDECAR_MIN_BUF_BYTES: usize = 512;
const SIDECAR_READ_BUF_BYTES: usize = 8 * 1024;
const SIDECAR_BUDGET_STEP_BYTES: u64 = 8 * 1024;
const SIDECAR_META_OVERHEAD_BYTES: u64 = 64;

/// The words the file beside the recording carries, streamed line by line
/// under the active R16 shared memory budget without preloading the entire
/// file into memory.
fn read_sidecar(path: &Path, policy: &BudgetPolicy) -> R<Found> {
    let empty = || Found {
        lyrics: Lyrics::default(),
        source: "sidecar",
    };
    let Some(sidecar) = sidecar_path(path) else {
        return Ok(empty());
    };
    let file = std::fs::File::open(&sidecar)
        .map_err(|e| format!("Cannot read {}: {e}", sidecar.display()))?;
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let read_buf_cap = if file_len == 0 {
        SIDECAR_MIN_BUF_BYTES
    } else {
        file_len.clamp(SIDECAR_MIN_BUF_BYTES as u64, SIDECAR_READ_BUF_BYTES as u64) as usize
    };

    // Reserve the streaming I/O buffer against the shared memory budget
    // BEFORE allocating the BufReader.
    let mut lease = super::acquire_budget(policy, "sidecar_lyrics", read_buf_cap as u64)?;
    let mut reader = BufReader::with_capacity(read_buf_cap, file);
    let mut line_bytes: Vec<u8> = Vec::new();
    let mut lyrics = Lyrics::default();
    let mut lyrics_bytes: u64 = 0;

    let ingest_line = |raw_bytes: &[u8],
                           line_buf_bytes: u64,
                           lease: &mut super::BudgetLease,
                           lyrics: &mut Lyrics,
                           lyrics_bytes: &mut u64|
     -> R<bool> {
        let Ok(raw) = std::str::from_utf8(raw_bytes) else {
            return Ok(false);
        };
        let line = raw.trim();
        if line.is_empty() {
            return Ok(true);
        }
        let (times, rest, metadata) = split_tags(line);
        for (key, value) in metadata {
            if !lyrics.metadata.contains_key(&key) {
                let entry_bytes = (key.len() as u64)
                    .saturating_add(value.len() as u64)
                    .saturating_add((std::mem::size_of::<String>() * 2) as u64)
                    .saturating_add(SIDECAR_META_OVERHEAD_BYTES);
                let next_lyrics = lyrics_bytes.saturating_add(entry_bytes);
                let needed = (read_buf_cap as u64)
                    .saturating_add(line_buf_bytes)
                    .saturating_add(next_lyrics);
                lease.ensure(policy, "sidecar_lyrics", needed, SIDECAR_BUDGET_STEP_BYTES)?;
                lyrics.metadata.insert(key, value);
                *lyrics_bytes = next_lyrics;
            }
        }
        if times.is_empty() {
            if !rest.is_empty() {
                let entry_bytes = (std::mem::size_of::<String>() as u64)
                    .saturating_mul(2)
                    .saturating_add(rest.len() as u64);
                let next_lyrics = lyrics_bytes.saturating_add(entry_bytes);
                let needed = (read_buf_cap as u64)
                    .saturating_add(line_buf_bytes)
                    .saturating_add(next_lyrics);
                lease.ensure(policy, "sidecar_lyrics", needed, SIDECAR_BUDGET_STEP_BYTES)?;
                lyrics
                    .plain
                    .try_reserve(1)
                    .map_err(|_| "music_video_rip: unable to allocate sidecar lyrics line".to_owned())?;
                lyrics.plain.push(rest);
                *lyrics_bytes = next_lyrics;
            }
            return Ok(true);
        }
        let added_count = times.len();
        let per_line_bytes = (std::mem::size_of::<TimedLine>() as u64)
            .saturating_mul(2)
            .saturating_add(rest.len() as u64);
        let entry_bytes = per_line_bytes.saturating_mul(added_count as u64);
        let next_lyrics = lyrics_bytes.saturating_add(entry_bytes);
        let needed = (read_buf_cap as u64)
            .saturating_add(line_buf_bytes)
            .saturating_add(next_lyrics);
        lease.ensure(policy, "sidecar_lyrics", needed, SIDECAR_BUDGET_STEP_BYTES)?;
        lyrics
            .lines
            .try_reserve(added_count)
            .map_err(|_| "music_video_rip: unable to allocate sidecar timed lyrics".to_owned())?;
        for time in times {
            lyrics.lines.push(TimedLine {
                time_ms: time,
                text: rest.clone(),
            });
        }
        *lyrics_bytes = next_lyrics;
        Ok(true)
    };

    loop {
        let chunk = reader.fill_buf().map_err(|e| format!("Cannot read {}: {e}", sidecar.display()))?;
        if chunk.is_empty() {
            if !line_bytes.is_empty() {
                let line_buf_bytes = line_bytes.capacity() as u64;
                if !ingest_line(&line_bytes, line_buf_bytes, &mut lease, &mut lyrics, &mut lyrics_bytes)? {
                    return Ok(empty());
                }
                line_bytes.clear();
            }
            break;
        }
        if let Some(nl_pos) = chunk.iter().position(|&b| b == b'\n') {
            if line_bytes.is_empty() {
                let piece = &chunk[..nl_pos];
                if !ingest_line(
                    piece,
                    line_bytes.capacity() as u64,
                    &mut lease,
                    &mut lyrics,
                    &mut lyrics_bytes,
                )? {
                    return Ok(empty());
                }
            } else {
                let add = nl_pos;
                let next_len = line_bytes.len().saturating_add(add);
                let next_cap = if next_len > line_bytes.capacity() {
                    next_len.max(line_bytes.capacity().saturating_mul(2))
                } else {
                    line_bytes.capacity()
                };
                let needed = (read_buf_cap as u64)
                    .saturating_add(next_cap as u64)
                    .saturating_add(lyrics_bytes);
                lease.ensure(policy, "sidecar_lyrics", needed, SIDECAR_BUDGET_STEP_BYTES)?;
                line_bytes
                    .try_reserve(add)
                    .map_err(|_| "music_video_rip: unable to allocate sidecar line buffer".to_owned())?;
                line_bytes.extend_from_slice(&chunk[..nl_pos]);
                let line_buf_bytes = line_bytes.capacity() as u64;
                if !ingest_line(&line_bytes, line_buf_bytes, &mut lease, &mut lyrics, &mut lyrics_bytes)? {
                    return Ok(empty());
                }
                line_bytes.clear();
            }
            reader.consume(nl_pos + 1);
        } else {
            let add = chunk.len();
            let next_len = line_bytes.len().saturating_add(add);
            let next_cap = if next_len > line_bytes.capacity() {
                next_len.max(line_bytes.capacity().saturating_mul(2))
            } else {
                line_bytes.capacity()
            };
            let needed = (read_buf_cap as u64)
                .saturating_add(next_cap as u64)
                .saturating_add(lyrics_bytes);
            lease.ensure(policy, "sidecar_lyrics", needed, SIDECAR_BUDGET_STEP_BYTES)?;
            line_bytes
                .try_reserve(add)
                .map_err(|_| "music_video_rip: unable to allocate sidecar line buffer".to_owned())?;
            line_bytes.extend_from_slice(chunk);
            reader.consume(add);
        }
    }

    lyrics.lines.sort_by_key(|line| line.time_ms);
    if lyrics.is_empty() && lyrics.metadata.is_empty() {
        return Ok(empty());
    }
    Ok(Found {
        lyrics,
        source: "sidecar",
    })
}

/// Find the sidecar lyrics file that belongs to a media file.///
/// The sidecar carries the same stem as the media file and one of the
/// lyrics suffixes. The `.lrc` name is tried first, then the `.txt` name,
/// then the `.lyrics` name.
pub fn sidecar_path(source: &std::path::Path) -> Option<std::path::PathBuf> {
    let stem = source.file_stem()?;
    let parent = source.parent().unwrap_or_else(|| std::path::Path::new("."));
    for extension in SIDECAR_EXTENSIONS {
        let candidate = parent.join(format!("{}.{extension}", stem.to_string_lossy()));
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_time_synced_document_keeps_its_times() {
        let lyrics = parse("[00:12.34]First line\n[01:05.00]Second line\n");
        assert_eq!(lyrics.lines.len(), 2);
        assert_eq!(lyrics.lines[0].time_ms, 12_340);
        assert_eq!(lyrics.lines[0].text, "First line");
        assert_eq!(lyrics.lines[1].time_ms, 65_000);
        assert_eq!(lyrics.lines[1].text, "Second line");
        assert!(lyrics.plain.is_empty());
    }

    #[test]
    fn one_line_may_carry_several_times() {
        let lyrics = parse("[00:10.00][01:20.00]The chorus\n");
        assert_eq!(lyrics.lines.len(), 2);
        assert_eq!(lyrics.lines[0].time_ms, 10_000);
        assert_eq!(lyrics.lines[1].time_ms, 80_000);
        assert!(lyrics.lines.iter().all(|line| line.text == "The chorus"));
    }

    #[test]
    fn a_plain_document_holds_words_without_times() {
        let lyrics = parse("First line\nSecond line\n");
        assert!(lyrics.lines.is_empty());
        assert_eq!(lyrics.plain, vec!["First line", "Second line"]);
        assert_eq!(lyrics.plain_text(), "First line\nSecond line");
    }

    #[test]
    fn the_metadata_tags_are_read_apart_from_the_words() {
        let metadata = parse_metadata("[ar:The Artist]\n[ti:The Title]\n[00:01.00]Words\n");
        assert_eq!(metadata.get("ar").map(String::as_str), Some("The Artist"));
        assert_eq!(metadata.get("ti").map(String::as_str), Some("The Title"));
        let lyrics = parse("[ar:The Artist]\n[ti:The Title]\n[00:01.00]Words\n");
        assert_eq!(lyrics.lines.len(), 1);
        assert_eq!(lyrics.lines[0].text, "Words");
    }

    #[test]
    fn a_time_of_three_parts_reads_as_hours_minutes_and_seconds() {
        assert_eq!(parse_timestamp("01:02:03"), Some(3_723_000));
        assert_eq!(parse_timestamp("00:12:34"), Some(754_000));
    }

    #[test]
    fn a_time_of_two_parts_reads_as_minutes_and_seconds() {
        assert_eq!(parse_timestamp("01:23"), Some(83_000));
        assert_eq!(parse_timestamp("01:23.45"), Some(83_450));
    }

    #[test]
    fn a_time_of_three_parts_above_fifty_nine_reads_as_hundredths() {
        assert_eq!(parse_timestamp("01:23:75"), Some(83_750));
    }

    #[test]
    fn a_time_that_is_not_a_time_is_refused() {
        assert_eq!(parse_timestamp(""), None);
        assert_eq!(parse_timestamp("ar:The Artist"), None);
        assert_eq!(parse_timestamp("aa:bb"), None);
    }

    #[test]
    fn shifting_moves_the_times_back_and_keeps_the_words() {
        let lyrics = parse("[00:30.00]Later line\n");
        let shifted = lyrics.shifted(20_000);
        assert_eq!(shifted.lines[0].time_ms, 10_000);
        assert_eq!(shifted.lines[0].text, "Later line");
    }

    #[test]
    fn a_line_before_the_start_of_the_clip_is_held_at_zero() {
        let lyrics = parse("[00:05.00]Early line\n");
        let shifted = lyrics.shifted(20_000);
        assert_eq!(shifted.lines.len(), 1);
        assert_eq!(shifted.lines[0].time_ms, 0);
        assert_eq!(shifted.lines[0].text, "Early line");
    }

    #[test]
    fn clip_slicing_keeps_only_the_clips_own_lines_and_a_continuing_line() {
        let lyrics = parse(
            "[00:01.00]Clip one first\n\
             [00:03.00]Clip one second\n\
             [00:07.00]Clip two line\n\
             [00:12.00]Clip three line\n",
        );
        let silences = [(4_000u64, 1_200u64), (9_200u64, 1_200u64)];

        let clip1 = lyrics.for_clip_with_silences(0, 5_200, &silences);
        assert_eq!(clip1.lines.len(), 2);
        assert_eq!(clip1.lines[0].time_ms, 1_000);
        assert_eq!(clip1.lines[1].time_ms, 3_000);

        let clip2 = lyrics.for_clip_with_silences(5_200, 10_400, &silences);
        assert_eq!(clip2.lines.len(), 1);
        assert_eq!(clip2.lines[0].time_ms, 1_800);
        assert_eq!(clip2.lines[0].text, "Clip two line");

        let clip3 = lyrics.for_clip_with_silences(10_400, 14_400, &silences);
        assert_eq!(clip3.lines.len(), 1);
        assert_eq!(clip3.lines[0].time_ms, 1_600);
        assert_eq!(clip3.lines[0].text, "Clip three line");

        // Without silence or a clear marker, only the single line active across
        // the boundary continues at zero; earlier superseded lines are dropped.
        let bridging = parse(
            "[00:01.00]Superseded line\n\
             [00:04.80]Continuing across start\n\
             [00:07.00]Inside clip\n\
             [00:12.00]After clip\n",
        );
        let sliced = bridging.for_clip(5_200, 10_400);
        assert_eq!(sliced.lines.len(), 2);
        assert_eq!(sliced.lines[0].time_ms, 0);
        assert_eq!(sliced.lines[0].text, "Continuing across start");
        assert_eq!(sliced.lines[1].time_ms, 1_800);
        assert_eq!(sliced.lines[1].text, "Inside clip");

        // An empty clear timestamp before clip start ends the preceding line.
        let cleared = parse(
            "[00:03.00]Ended line\n\
             [00:04.50]\n\
             [00:07.00]Inside clip\n",
        );
        let sliced_cleared = cleared.for_clip(5_200, 10_400);
        assert_eq!(sliced_cleared.lines.len(), 1);
        assert_eq!(sliced_cleared.lines[0].time_ms, 1_800);
        assert_eq!(sliced_cleared.lines[0].text, "Inside clip");
    }

    #[test]
    fn a_document_written_out_reads_back_the_same() {
        let lyrics = parse("[ar:The Artist]\n[00:12.34]First line\n[01:05.00]Second line\n");
        let written = format_lrc(&lyrics);
        let read = parse(&written);
        assert_eq!(read.lines.len(), 2);
        assert_eq!(read.lines[0].time_ms, 12_340);
        assert_eq!(read.lines[1].time_ms, 65_000);
        assert_eq!(read.lines[0].text, "First line");
    }

    #[test]
    fn the_metadata_of_a_document_survives_a_write_and_a_read() {
        let lyrics = parse("[ar:The Artist]\n[00:01.00]Words\n");
        let metadata = parse_metadata(&format_lrc(&lyrics));
        assert_eq!(metadata.get("ar").map(String::as_str), Some("The Artist"));
    }

    #[test]
    fn clear_marker_at_clip_start_prevents_carry_in() {
        let lyrics = parse(
            "[00:03.00]Ended line\n\
             [00:05.00]\n\
             [00:07.00]New clip line\n",
        );
        let clip = lyrics.for_clip(5_000, 10_000);
        assert_eq!(clip.lines.len(), 1, "clear marker at boundary must prevent carry-in: {:?}", clip.lines);
        assert_eq!(clip.lines[0].time_ms, 2_000);
        assert_eq!(clip.lines[0].text, "New clip line");

        // Clear marker at boundary with no subsequent lines yields empty clip lyrics.
        let only_ended = parse("[00:03.00]Ended line\n[00:05.00]\n");
        assert!(
            only_ended.for_clip(5_000, 10_000).lines.is_empty(),
            "ended lyric must not carry into clip starting at its clear marker"
        );

        // Whitespace-only clear marker followed by a new line at the boundary.
        let clear_then_new = parse("[00:03.00]Ended line\n[00:05.00]   \n[00:05.00]Start line\n");
        let clip_new = clear_then_new.for_clip(5_000, 10_000);
        assert_eq!(clip_new.lines.len(), 1);
        assert_eq!(clip_new.lines[0].time_ms, 0);
        assert_eq!(clip_new.lines[0].text, "Start line");
    }

    #[test]
    fn overflowing_timestamps_are_rejected_without_panic() {
        assert_eq!(parse_timestamp("153722867280912931:00"), None);
        assert_eq!(parse_timestamp("153722867280912930:00"), None);
        assert_eq!(parse_timestamp("9223372036854775807"), None);
        assert_eq!(parse_timestamp("2562047788015216:00:00"), None);
        assert_eq!(parse_timestamp("00:00:922337203685477581"), None);
        // Exact i64::MAX ms is representable; +1 ms overflows and is rejected.
        assert_eq!(parse_timestamp("153722867280912:55.807"), Some(i64::MAX));
        assert_eq!(parse_timestamp("153722867280912:55.808"), None);

        let doc = parse("[153722867280912931:00]overflow text\n[00:02.00]Valid line\n");
        assert_eq!(doc.lines.len(), 1);
        assert_eq!(doc.lines[0].time_ms, 2_000);
        assert_eq!(doc.lines[0].text, "Valid line");
        assert!(
            !doc.metadata.contains_key("153722867280912931"),
            "overflowing numeric timestamp must not pollute metadata: {:?}",
            doc.metadata
        );
    }

    #[test]
    fn sidecar_lyrics_respect_shared_memory_budget_and_keep_yolo_uncapped() {
        use crate::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};

        let saved = memory_budget::shared_config();
        struct Restore(BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(saved);

        let dir = std::env::temp_dir().join(format!(
            "dl_mvr_lyrics_budget_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let media = dir.join("song.mp4");
        let sidecar = dir.join("song.lrc");
        std::fs::write(&media, b"").unwrap();

        // Write a real multi-line LRC sidecar (~64 KiB).
        let mut content = String::new();
        for i in 0..1_600usize {
            let secs = i as u64;
            content.push_str(&format!(
                "[{:02}:{:02}.00]Line number {:04} with lyrics text\n",
                secs / 60,
                secs % 60,
                i
            ));
        }
        std::fs::write(&sidecar, &content).unwrap();

        // Tight Standard ceiling refuses BEFORE growing past the budget.
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(16_384),
            ..saved
        });
        let err = read_for(&media, "sidecar")
            .expect_err("large sidecar must be refused under 16 KiB Standard ceiling");
        assert!(err.contains("memory budget ceiling"), "unexpected error: {err}");
        assert!(
            !memory_budget::shared_status()
                .modules
                .iter()
                .any(|m| m.name.starts_with("music_video_rip.sidecar_lyrics")),
            "failed sidecar read must release its budget lease"
        );

        // Single huge line without newlines must also be refused before growing.
        let single_line_media = dir.join("single.mp4");
        let single_line_txt = dir.join("single.txt");
        std::fs::write(&single_line_media, b"").unwrap();
        std::fs::write(&single_line_txt, "a".repeat(48 * 1024)).unwrap();
        let err_single = read_for(&single_line_media, "sidecar")
            .expect_err("unbroken long line must be refused before growing past ceiling");
        assert!(err_single.contains("memory budget ceiling"), "{err_single}");

        // YOLO mode lifts software caps and reads both sidecars without any artificial cap.
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(16_384),
            ..saved
        });
        let found = read_for(&media, "sidecar").expect("YOLO reads multi-line sidecar uncapped");
        assert_eq!(found.source, "sidecar");
        assert_eq!(found.lyrics.lines.len(), 1_600);

        let found_single =
            read_for(&single_line_media, "sidecar").expect("YOLO reads single long line uncapped");
        assert_eq!(found_single.lyrics.plain.len(), 1);
        assert_eq!(found_single.lyrics.plain[0].len(), 48 * 1024);
        assert!(
            !memory_budget::shared_status()
                .modules
                .iter()
                .any(|m| m.name.starts_with("music_video_rip.sidecar_lyrics")),
            "completed sidecar read must release its budget lease"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
