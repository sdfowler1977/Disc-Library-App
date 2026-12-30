//! Every action publishes at most one new file. Finish and validate a private
//! sibling first. The final rename or exclusive link is the commit point.
use super::{check_cancel, Scan, Value, R};
use crate::interchange_atoms::{self, Chapter};
use crate::media_pipeline::mp4;
use crate::memory_budget::BudgetLease;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

fn io(e: std::io::Error) -> String {
    format!("Camcorder output: {e}")
}

pub(super) fn validate(source: &Path, path: &Path, overwrite: bool) -> R<()> {
    crate::tape_media::validate_output_path_precheck(path, Some(source))?;
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if !meta.is_file() {
                return Err("Output must be a regular file".into());
            }
            if !overwrite {
                return Err(format!("Output already exists: {}", path.display()));
            }
            if path.canonicalize().map_err(io)? == source.canonicalize().map_err(io)? {
                return Err("Output aliases the source video".into());
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                let input = source.metadata().map_err(io)?;
                if input.dev() == meta.dev() && input.ino() == meta.ino() {
                    return Err("Output is linked to the source video".into());
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(io(e)),
    }
    Ok(())
}

struct Stage(PathBuf);
impl Stage {
    fn create(output: &Path) -> R<(Self, File)> {
        static ID: AtomicU64 = AtomicU64::new(0);
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent).map_err(io)?;
        loop {
            let temp = parent.join(format!(
                ".camcorder-{}-{}.part",
                std::process::id(),
                ID.fetch_add(1, Ordering::Relaxed)
            ));
            if temp == output {
                continue;
            }
            let mut open = File::options();
            open.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                open.mode(0o600);
            }
            match open.open(&temp) {
                Ok(file) => return Ok((Self(temp), file)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(io(e)),
            }
        }
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn clock(ms: u64, sep: char) -> String {
    format!(
        "{:02}:{:02}:{:02}{sep}{:03}",
        ms / 3600000,
        ms / 60000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

fn chapters(scan: &Scan) -> R<String> {
    let mut text = String::new();
    for (i, (&ticks, title)) in scan.report.chapters.iter().enumerate() {
        let key = format!("CHAPTER{:02}", i + 1);
        text.push_str(&format!(
            "{key}={}\n{key}NAME={title}\n",
            clock(scan.ms(ticks), '.')
        ));
    }
    if text.is_empty() {
        return Err("No confirmed chapters to save".into());
    }
    Ok(text)
}

/// Sweep start/end events to give simultaneous clock, day and title lines
/// one cue. End a line when it disappears, including at the final picture.
fn subtitles(scan: &Scan) -> R<String> {
    let r = &scan.report;
    let mut events = BTreeMap::new();
    for (i, spans) in [&r.dates, &r.clocks, &r.titles].into_iter().enumerate() {
        for s in spans {
            events
                .entry(s.start.ticks)
                .or_insert_with(Vec::new)
                .push((i, s.value.as_str()));
            events.entry(s.end).or_insert_with(Vec::new).push((i, ""));
        }
    }
    let mut active = [""; 3];
    let (mut prior, mut count) = (0, 0);
    let mut output = String::new();
    for (ticks, changes) in events {
        let end = scan.ms(ticks);
        let text = active
            .iter()
            .filter(|s| !s.is_empty())
            .copied()
            .collect::<Vec<_>>()
            .join(" ");
        if prior < end && !text.is_empty() {
            count += 1;
            output.push_str(&format!(
                "{count}\n{} --> {}\n{text}\n\n",
                clock(prior, ','),
                clock(end, ',')
            ));
        }
        for (i, line) in changes {
            active[i] = line;
        }
        prior = end;
    }
    if output.is_empty() {
        return Err("No confirmed subtitles to save".into());
    }
    Ok(output)
}

// Rewrite just the named child of an ISO box. Unknown siblings (including
// playback metadata and nonstandard extensions) remain byte-for-byte intact.
fn replace<F>(body: &[u8], tag: &[u8; 4], edit: F) -> R<Vec<u8>>
where
    F: FnOnce(Option<&[u8]>) -> R<Vec<u8>>,
{
    replace_matching(body, tag, |_| true, edit)
}

fn replace_matching(
    body: &[u8],
    tag: &[u8; 4],
    matches: impl Fn(&[u8]) -> bool,
    edit: impl FnOnce(Option<&[u8]>) -> R<Vec<u8>>,
) -> R<Vec<u8>> {
    let mut rest = body;
    let mut range = None;
    while !rest.is_empty() {
        let header = rest.get(..8).ok_or("Truncated movie metadata")?;
        let size = u32::from_be_bytes(header[..4].try_into().unwrap());
        let (len, prefix) = match size {
            0 => (rest.len(), 8),
            1 => (
                usize::try_from(u64::from_be_bytes(
                    rest.get(8..16)
                        .ok_or("Truncated extended box")?
                        .try_into()
                        .unwrap(),
                ))
                .map_err(|_| "Oversize movie box")?,
                16,
            ),
            n => (n as usize, 8),
        };
        if len < prefix || len > rest.len() {
            return Err("Invalid movie metadata size".into());
        }
        if &header[4..8] == tag && matches(&rest[prefix..len]) {
            if range.is_some() {
                return Err("Duplicate movie metadata box".into());
            }
            let pos = body.len() - rest.len();
            range = Some((pos, pos + len, &rest[prefix..len]));
        } else if size == 0 && range.is_none() {
            return Err("Cannot append metadata after an open-ended box".into());
        }
        rest = &rest[len..];
    }
    let (start, end, old) = range.map_or((body.len(), body.len(), None), |(s, e, old)| {
        (s, e, Some(old))
    });
    let content = edit(old)?;
    let mut result = body[..start].to_vec();
    result.extend(atom(tag, &content)?);
    result.extend_from_slice(&body[end..]);
    Ok(result)
}

fn atom(tag: &[u8; 4], body: &[u8]) -> R<Vec<u8>> {
    let size =
        u32::try_from(body.len() + 8).map_err(|_| "Movie metadata too large for standard box")?;
    let mut v = Vec::with_capacity(size as usize);
    v.extend(size.to_be_bytes());
    v.extend(tag);
    v.extend(body);
    Ok(v)
}

fn date_items(udta: &[u8], date: &str, dates: &str) -> R<Vec<u8>> {
    replace(udta, b"meta", |meta| {
        let mut prefix = vec![0; 4];
        let mut children = Vec::new();
        if let Some(meta) = meta {
            prefix.copy_from_slice(meta.get(..4).ok_or("Invalid metadata header")?);
            children.extend_from_slice(&meta[4..]);
            if let Some(handler) = mp4::find_box(&children, b"hdlr") {
                if handler.get(8..12) != Some(b"mdir") {
                    return Err(
                        "This movie uses a different metadata scheme. Save a metadata sidecar."
                            .into(),
                    );
                }
            }
        } else {
            let mut handler = vec![0; 25];
            handler[8..12].copy_from_slice(b"mdir");
            children = atom(b"hdlr", &handler)?;
        }
        prefix.extend(replace(&children, b"ilst", |list| {
            let item = mp4::encode_ilst_text(b"\xa9day", date);
            let result = replace(list.unwrap_or_default(), b"\xa9day", |_| {
                Ok(item[8..].to_vec())
            })?;
            // Preserve unrelated freeform tags. Replace only the recording
            // date list this operation owns when a copy is processed again.
            let ours = |body: &[u8]| {
                mp4::find_box(body, b"mean").and_then(|s| s.get(4..)) == Some(b"recording")
                    && mp4::find_box(body, b"name").and_then(|s| s.get(4..)) == Some(b"dates")
            };
            replace_matching(&result, b"----", ours, |_| {
                Ok(mp4::encode_ilst_freeform("recording", "dates", dates)[8..].to_vec())
            })
        })?);
        Ok(prefix)
    })
}

fn merge_label(text: &mut String, label: &str) {
    if text != label && !text.strip_suffix(label).is_some_and(|s| s.ends_with(" · ")) {
        text.push_str(" · ");
        text.push_str(label);
    }
}

fn movie_header(header: &[u8], scan: &Scan, metadata: &Value) -> R<Vec<u8>> {
    let date = metadata["recording_date"].as_str();
    if date.is_none() && scan.report.chapters.is_empty() {
        return Err("No confirmed recording date or chapter to embed".into());
    }
    let body = replace(header, b"udta", |old| {
        let mut udta = old.unwrap_or_default().to_vec();
        if !scan.report.chapters.is_empty() {
            udta = replace(&udta, b"chpl", |old| {
                let mut entries = BTreeMap::new();
                if let Some(old) = old {
                    for chapter in interchange_atoms::parse_chpl(&atom(b"chpl", old)?)? {
                        entries.insert(chapter.start_ms, chapter.label);
                    }
                }
                for (&ticks, label) in &scan.report.chapters {
                    entries
                        .entry(scan.ms(ticks))
                        .and_modify(|text| merge_label(text, label))
                        .or_insert_with(|| label.clone());
                }
                let chapters = entries
                    .into_iter()
                    .map(|(start_ms, label)| Chapter { start_ms, label })
                    .collect::<Vec<_>>();
                let index = interchange_atoms::write_chpl(&chapters)?;
                Ok(index[8..].to_vec())
            })?;
        }
        if let Some(date) = date {
            let first = match metadata["recording_time"].as_str() {
                Some(t) => format!("{date}T{t}"),
                None => date.to_owned(),
            };
            udta = date_items(&udta, &first, &scan.report.recording_dates().join(", "))?;
        }
        Ok(udta)
    })?;
    atom(b"moov", &body)
}

fn movie(
    source: &Path,
    out: &mut File,
    scan: &Scan,
    metadata: &Value,
    cancel: Option<&AtomicBool>,
) -> R<()> {
    let mut file = File::open(source).map_err(io)?;
    let length = file.metadata().map_err(io)?.len();
    let atoms = mp4::scan_top_level_atoms(&mut file, length)?;
    let mut headers = atoms.iter().filter(|a| &a.tag == b"moov");
    let old = headers
        .next()
        .ok_or("Movie output requires an MP4 or MOV source")?;
    if headers.next().is_some() || atoms.iter().any(|a| &a.tag == b"moof") {
        return Err("Movie output requires a single, non-fragmented MP4 or MOV".into());
    }
    let bytes = old
        .size
        .checked_mul(6)
        .ok_or("Movie header size overflow")?;
    let _lease = BudgetLease::reserve("camcorder:movie", bytes, false)?;
    let header = mp4::top_level_box_budgeted(source, b"moov", false)?;
    let updated = movie_header(header.as_slice(), scan, metadata)?;
    // Retire the original header in place, then append the updated header.
    // Every mdat and every offset (including co64 and item extents) stays put.
    let trailing = old.pos + old.size == length;
    if !trailing {
        let last = atoms.last().unwrap();
        file.seek(SeekFrom::Start(last.pos)).map_err(io)?;
        let mut size = [0; 4];
        file.read_exact(&mut size).map_err(io)?;
        if size == [0; 4] {
            return Err("Cannot append a header after open-ended movie data".into());
        }
    }
    let mut buffer = vec![0; 128 * 1024];
    let mut copy = |start: u64, end: u64, out: &mut File| -> R<()> {
        file.seek(SeekFrom::Start(start)).map_err(io)?;
        let mut left = end - start;
        while left > 0 {
            check_cancel(cancel)?;
            let n = left.min(buffer.len() as u64) as usize;
            file.read_exact(&mut buffer[..n]).map_err(io)?;
            out.write_all(&buffer[..n]).map_err(io)?;
            left -= n as u64;
        }
        Ok(())
    };
    copy(0, old.pos, out)?;
    if !trailing {
        if old.header_len == 16 {
            out.write_all(&1u32.to_be_bytes()).map_err(io)?;
            out.write_all(b"free").map_err(io)?;
            out.write_all(&old.size.to_be_bytes()).map_err(io)?;
        } else {
            out.write_all(&(old.size as u32).to_be_bytes())
                .map_err(io)?;
            out.write_all(b"free").map_err(io)?;
        }
        out.seek(SeekFrom::Start(old.pos + old.size)).map_err(io)?;
        copy(old.pos + old.size, length, out)?;
    }
    out.write_all(&updated).map_err(io)
}

pub(super) fn save(
    source: &Path,
    path: &Path,
    scan: &Scan,
    answer: &Value,
    overwrite: bool,
    cancel: Option<&AtomicBool>,
) -> R<()> {
    let (stage, mut file) = Stage::create(path)?;
    let action = answer["action"].as_str().unwrap_or_default();
    match action {
        "movie" => movie(source, &mut file, scan, &answer["metadata"], cancel)?,
        "metadata" => writeln!(file, "{answer}").map_err(io)?,
        "chapters" => file.write_all(chapters(scan)?.as_bytes()).map_err(io)?,
        "subtitles" => file.write_all(subtitles(scan)?.as_bytes()).map_err(io)?,
        _ => return Err("Unknown camcorder output".into()),
    }
    file.sync_all().map_err(io)?;
    drop(file);
    if action == "movie" {
        let tracks = mp4::read_tracks_budgeted(&stage.0, false)?;
        if !tracks
            .iter()
            .any(|t| t.is_video() && t.sizes.len() == scan.frames)
        {
            return Err("Chaptered movie failed video verification".into());
        }
        let times = mp4::read_chapters(&stage.0)?
            .into_iter()
            .map(|ch| ch.start_ms)
            .collect::<BTreeSet<_>>();
        if scan
            .report
            .chapters
            .keys()
            .any(|t| !times.contains(&scan.ms(*t)))
        {
            return Err("Chaptered movie failed chapter verification".into());
        }
    }
    validate(source, path, overwrite)?;
    check_cancel(cancel)?;
    if overwrite {
        fs::rename(&stage.0, path)
    } else {
        fs::hard_link(&stage.0, path)
    }
    .map_err(io)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simultaneous_existing_and_detected_chapters_survive_repeated_exports() {
        let mut original = "Summer".to_string();
        for _ in 0..2 {
            merge_label(&mut original, "LAKE TRIP · 1998-03-14");
        }
        assert_eq!(original, "Summer · LAKE TRIP · 1998-03-14");
    }

    #[test]
    fn recording_date_update_preserves_other_tags_and_rejects_invalid_boxes() {
        let mut items = mp4::encode_ilst_freeform("archive", "dates", "Original text");
        items.extend(mp4::encode_ilst_freeform("recording", "note", "Tape"));
        let mut children = vec![0; 4];
        children.extend(atom(b"ilst", &items).unwrap());
        let udta = atom(b"meta", &children).unwrap();
        let first = date_items(&udta, "1992-03-04", "1992-03-04").unwrap();
        let second = date_items(&first, "1993-03-04", "1993-03-04").unwrap();
        assert_eq!(first.len(), second.len());
        let meta = mp4::find_box(&second, b"meta").unwrap();
        let list = mp4::find_box(&meta[4..], b"ilst").unwrap();
        assert!(list.starts_with(&items));
        assert!(list.ends_with(&mp4::encode_ilst_freeform(
            "recording",
            "dates",
            "1993-03-04"
        )));
        for bytes in [
            b"\0\0\0\x01meta".as_slice(),
            b"\0\0\0\x07meta",
            b"\0\0\0\0free",
        ] {
            assert!(date_items(bytes, "1993-03-04", "1993-03-04").is_err());
        }
    }
}
