//! Lossless selection of decode-order samples from a finalized movie.
//! Keep sample descriptions (including codec private data, colour, subtitle
//! styles/palettes, and geometry) verbatim. Rebuild tables, offsets, edit
//! lists, durations and chapter data on the new clock.
use super::*;
use disc_library::interchange_atoms::{write_chpl, Chapter};

/// One output sample for an MP4 track copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SampleEntry {
    /// Copy sample `index` from the source track, optionally overriding its
    /// `stts` duration (used when trimming subtitle intervals across cuts).
    Copy { index: usize, duration: Option<u32> },
    /// Write a synthetic sample payload (such as a 2-byte clear subtitle
    /// sample when every cue on a subtitle track was removed by cuts).
    Synthetic { data: Vec<u8>, duration: u32 },
}

/// Sample selection and recomputed `elst` timing for one MP4 track.
#[derive(Clone, Debug)]
pub struct TrackEdit {
    pub samples: Vec<SampleEntry>,
    /// Recomputed `elst` media start in track timescale ticks.
    pub media_start: u64,
    /// Recomputed `elst` empty-edit delay in movie timescale ticks (`mvhd`).
    pub delay_movie: u64,
}

fn required<'a>(data: &'a [u8], id: &[u8; 4]) -> R<&'a [u8]> {
    find_box(data, id).ok_or_else(|| format!("Missing {} in movie", String::from_utf8_lossy(id)))
}

fn timed_header(id: &[u8; 4], bytes: &[u8], duration: u64) -> R<Vec<u8>> {
    let mut body = bytes.to_vec();
    let wide = body.first() == Some(&1);
    let pos = if wide { 24 } else { 16 } + if id == b"tkhd" { 4 } else { 0 };
    let width = if wide { 8 } else { 4 };
    if !wide && duration > u32::MAX as u64 {
        return Err("Duration exceeds the source clock".into());
    }
    body.get_mut(pos..pos + width)
        .ok_or("Truncated movie header")?
        .copy_from_slice(&duration.to_be_bytes()[8 - width..]);
    // No creation or modification dates on the derivative.
    body[4..if wide { 20 } else { 12 }].fill(0);
    Ok(box_wrap(id, &body))
}

fn timing(id: &[u8; 4], version: u8, values: impl Iterator<Item = u32>) -> Vec<u8> {
    let mut body = vec![0; 4];
    let mut prev = None;
    let mut count = 0u32;
    for value in values {
        if prev != Some(value) {
            if let Some(last) = prev {
                body.extend(count.to_be_bytes());
                body.extend(u32::to_be_bytes(last));
            }
            prev = Some(value);
            count = 0;
        }
        count += 1;
    }
    if let Some(last) = prev {
        body.extend(count.to_be_bytes());
        body.extend(last.to_be_bytes());
    }
    let runs = ((body.len() - 4) / 8) as u32;
    body[..4].copy_from_slice(&runs.to_be_bytes());
    full_box(id, version, 0, &body)
}

/// Validate that a source `edts`/`elst` box (if present) represents a single
/// linear media edit (optionally preceded by one or more empty edits at 1.0x
/// rate) rather than a multi-segment non-linear edit list.
fn validate_source_elst(trak: &[u8]) -> R<()> {
    let Some(edts) = find_box(trak, b"edts") else {
        return Ok(());
    };
    let list = required(edts, b"elst")?;
    let count = u32::from_be_bytes(
        list.get(4..8)
            .ok_or("Invalid edit list")?
            .try_into()
            .unwrap(),
    ) as usize;
    if count == 0 {
        return Ok(());
    }
    let width = match list[0] {
        0 => 12,
        1 => 20,
        _ => return Err("Unsupported edit list version".into()),
    };
    let payload = list.get(8..).ok_or("Truncated edit list")?;
    if payload.len() < count * width {
        return Err("Truncated edit list".into());
    }
    let mut saw_media = false;
    for entry in payload.chunks_exact(width).take(count) {
        let (media_time, rate) = if width == 12 {
            (
                i64::from(i32::from_be_bytes(entry[4..8].try_into().unwrap())),
                u32::from_be_bytes(entry[8..12].try_into().unwrap()),
            )
        } else {
            (
                i64::from_be_bytes(entry[8..16].try_into().unwrap()),
                u32::from_be_bytes(entry[16..20].try_into().unwrap()),
            )
        };
        if media_time < 0 {
            if saw_media {
                return Err(
                    "Multiple source edits require a flattened movie before sample copying".into(),
                );
            }
        } else {
            if saw_media || rate != 0x0001_0000 {
                return Err(
                    "Multiple source edits require a flattened movie before sample copying".into(),
                );
            }
            saw_media = true;
        }
    }
    if !saw_media {
        return Err("Multiple source edits require a flattened movie before sample copying".into());
    }
    Ok(())
}

fn entry_duration(t: &Mp4Track, entry: &SampleEntry) -> R<u32> {
    let d = match *entry {
        SampleEntry::Copy { index, duration } => duration.unwrap_or(t.sample_durations[index]),
        SampleEntry::Synthetic { duration, .. } => duration,
    };
    if d == 0 {
        return Err("Sample has zero duration".into());
    }
    Ok(d)
}

fn entry_size(t: &Mp4Track, entry: &SampleEntry) -> R<u32> {
    match entry {
        SampleEntry::Copy { index, .. } => Ok(t.sizes[*index]),
        SampleEntry::Synthetic { data, .. } => {
            u32::try_from(data.len()).map_err(|_| "Synthetic sample exceeds 32-bit size".into())
        }
    }
}

fn track_body(
    trak: &[u8],
    t: &Mp4Track,
    edit: &TrackEdit,
    offset: u64,
    movie_clock: u64,
) -> R<(Vec<u8>, u64)> {
    let mdia = required(trak, b"mdia")?;
    let minf = required(mdia, b"minf")?;
    let stbl = required(minf, b"stbl")?;
    let stsd = required(stbl, b"stsd")?;
    if stsd.get(4..8) != Some(&1u32.to_be_bytes()) || find_box(stbl, b"senc").is_some() {
        return Err("Sample changes or protected samples cannot be spliced".into());
    }
    validate_source_elst(trak)?;

    let mut durations = Vec::with_capacity(edit.samples.len());
    let mut sizes = Vec::with_capacity(edit.samples.len());
    let mut ticks = 0u64;
    let mut max_cts_end = 0u64;
    let has_ctts = !t.composition_offsets.is_empty();
    if has_ctts && t.composition_offsets.len() != t.sizes.len() {
        return Err("Incomplete composition times".into());
    }
    for entry in &edit.samples {
        let d = entry_duration(t, entry)?;
        let ctts = if has_ctts {
            match *entry {
                SampleEntry::Copy { index, .. } => i128::from(t.composition_offsets[index]),
                SampleEntry::Synthetic { .. } => 0,
            }
        } else {
            0
        };
        let end = i128::from(ticks) + i128::from(d) + ctts;
        if end > 0 {
            let end_u64 = u64::try_from(end).map_err(|_| "Track composition overflow")?;
            max_cts_end = max_cts_end.max(end_u64);
        }
        durations.push(d);
        sizes.push(entry_size(t, entry)?);
        ticks = ticks
            .checked_add(u64::from(d))
            .ok_or("Track tick duration overflow")?;
    }

    let mut tables = box_wrap(b"stsd", stsd);
    tables.extend(timing(b"stts", 0, durations.iter().copied()));
    if has_ctts {
        let ctts_vals: Vec<i32> = edit
            .samples
            .iter()
            .map(|entry| match *entry {
                SampleEntry::Copy { index, .. } => t.composition_offsets[index],
                SampleEntry::Synthetic { .. } => 0,
            })
            .collect();
        tables.extend(timing(
            b"ctts",
            u8::from(ctts_vals.iter().any(|&v| v < 0)),
            ctts_vals.into_iter().map(|v| v as u32),
        ));
    }
    if !t.sync_samples.is_empty() {
        let mut sync = vec![0u8; 4];
        for (pos, entry) in edit.samples.iter().enumerate() {
            if let SampleEntry::Copy { index, .. } = *entry {
                if t.sync_samples.binary_search(&(index as u32 + 1)).is_ok() {
                    sync.extend((pos as u32 + 1).to_be_bytes());
                }
            }
        }
        let count = (sync.len() / 4 - 1) as u32;
        sync[..4].copy_from_slice(&count.to_be_bytes());
        tables.extend(full_box(b"stss", 0, 0, &sync));
    }
    tables.extend(write_stsc_single_chunk(edit.samples.len() as u32));
    tables.extend(write_stsz(&sizes));
    tables.extend(write_stco_or_co64(offset, true));

    let mut info = Vec::new();
    for (id, (a, b)) in boxes(minf) {
        if &id == b"stbl" {
            info.extend(box_wrap(b"stbl", &tables));
        } else {
            info.extend(box_wrap(&id, &minf[a..b]));
        }
    }
    let mut media = Vec::new();
    for (id, (a, b)) in boxes(mdia) {
        if &id == b"mdhd" {
            media.extend(timed_header(b"mdhd", &mdia[a..b], ticks)?);
        } else if &id == b"minf" {
            media.extend(box_wrap(b"minf", &info));
        } else {
            media.extend(box_wrap(&id, &mdia[a..b]));
        }
    }

    let start = edit.media_start;
    let delay = edit.delay_movie;
    if start > i64::MAX as u64 {
        return Err("Edit media start exceeds MP4 range".into());
    }
    let end_ticks = if has_ctts { max_cts_end } else { ticks };
    let play_ticks = end_ticks
        .checked_sub(start)
        .ok_or("Edit removes the entire track")?;
    let scaled = (u128::from(play_ticks) * u128::from(movie_clock) + u128::from(t.timescale) / 2)
        / u128::from(t.timescale);
    let duration = u64::try_from(scaled).map_err(|_| "Track duration overflow")?;
    let duration = if play_ticks > 0 { duration.max(1) } else { 0 };
    let track_duration = duration.checked_add(delay).ok_or("Track delay overflow")?;
    let mut body = timed_header(b"tkhd", required(trak, b"tkhd")?, track_duration)?;
    if delay != 0 || start != 0 {
        let mut edits = (1 + u32::from(delay > 0)).to_be_bytes().to_vec();
        if delay > 0 {
            edits.extend(delay.to_be_bytes());
            edits.extend((-1i64).to_be_bytes());
            edits.extend(65536u32.to_be_bytes());
        }
        edits.extend(duration.to_be_bytes());
        edits.extend(start.to_be_bytes());
        edits.extend(65536u32.to_be_bytes());
        body.extend(box_wrap(b"edts", &full_box(b"elst", 1, 0, &edits)));
    }
    body.extend(box_wrap(b"mdia", &media));
    Ok((box_wrap(b"trak", &body), track_duration))
}

/// Samples are selected independently on each track's original time base, with
/// recomputed `elst` edit lists and optional duration overrides for trimmed
/// subtitle intervals. The caller owns publication and supplies a newly
/// created, empty file.
pub fn copy_selection(
    source: &Path,
    output: File,
    tracks: &[Mp4Track],
    edits: &[TrackEdit],
    chapters: &[Chapter],
) -> R<()> {
    let moov = top_level_box(source, b"moov")?;
    let original: Vec<_> = boxes(&moov)
        .into_iter()
        .filter(|(id, _)| id == b"trak")
        .collect();
    if tracks.len() != original.len()
        || tracks.len() != edits.len()
        || find_box(&moov, b"mvex").is_some()
    {
        return Err("Sample copying needs complete, finalized tracks".into());
    }
    let mvhd = required(&moov, b"mvhd")?;
    let at = if mvhd.first() == Some(&1) { 20 } else { 12 };
    let clock = u32::from_be_bytes(
        mvhd.get(at..at + 4)
            .ok_or("Missing movie timescale")?
            .try_into()
            .unwrap(),
    ) as u64;
    if clock == 0 {
        return Err("Invalid movie timescale".into());
    }
    let mut reader = File::open(source).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::new(output);
    let mut write = |bytes: &[u8]| writer.write_all(bytes).map_err(|e| e.to_string());
    let ftyp = box_wrap(b"ftyp", &top_level_box(source, b"ftyp")?);
    write(&ftyp)?;
    let mut size = 16u64;
    for (t, edit) in tracks.iter().zip(edits) {
        if edit.samples.is_empty() {
            if t.is_subtitle() {
                continue;
            }
            return Err("Missing samples or invalid track clock".into());
        }
        if t.timescale == 0 || t.sizes.len() != t.sample_durations.len() {
            return Err("Missing samples or invalid track clock".into());
        }
        let mut prev_copy: Option<usize> = None;
        for (pos, entry) in edit.samples.iter().enumerate() {
            let bytes = match entry {
                SampleEntry::Copy { index, duration } => {
                    if let Some(prev) = prev_copy {
                        if *index <= prev {
                            return Err("Missing samples or invalid track clock".into());
                        }
                    }
                    let sz = *t.sizes.get(*index).ok_or("Invalid sample index")?;
                    if duration.is_some_and(|d| d == 0) || t.sample_durations[*index] == 0 {
                        return Err("Missing samples or invalid track clock".into());
                    }
                    if t.is_video()
                        && (pos == 0 || prev_copy != Some(index.wrapping_sub(1)))
                        && !t.sync_samples.is_empty()
                        && t.sync_samples.binary_search(&(*index as u32 + 1)).is_err()
                    {
                        return Err("Video must resume on a sync sample".into());
                    }
                    prev_copy = Some(*index);
                    sz
                }
                SampleEntry::Synthetic { data, duration } => {
                    if !t.is_subtitle() || *duration == 0 {
                        return Err("Synthetic samples are only valid for subtitle tracks".into());
                    }
                    u32::try_from(data.len()).map_err(|_| "Movie size overflow")?
                }
            };
            size = size
                .checked_add(u64::from(bytes))
                .ok_or("Movie size overflow")?;
        }
    }
    write(b"\0\0\0\x01mdat")?;
    write(&size.to_be_bytes())?;
    let mut offset = ftyp.len() as u64 + 16;
    let mut bodies = Vec::new();
    let mut max_duration = 0;
    let mut buf = Vec::new();
    for ((t, edit), (_, (a, b))) in tracks.iter().zip(edits).zip(original) {
        if edit.samples.is_empty() && t.is_subtitle() {
            continue;
        }
        let (trak, duration) = track_body(&moov[a..b], t, edit, offset, clock)?;
        max_duration = max_duration.max(duration);
        bodies.extend(trak);
        for entry in &edit.samples {
            match entry {
                SampleEntry::Copy { index, .. } => {
                    read_sample_into(&mut reader, t, *index, &mut buf)?;
                    write(&buf)?;
                    offset += buf.len() as u64;
                }
                SampleEntry::Synthetic { data, .. } => {
                    write(data)?;
                    offset += data.len() as u64;
                }
            }
        }
    }
    let mut header = timed_header(b"mvhd", mvhd, max_duration)?;
    header.extend(bodies);
    if !chapters.is_empty()
        && chapters.len() <= 255
        && chapters.iter().all(|c| c.label.len() <= 255)
    {
        header.extend(box_wrap(b"udta", &write_chpl(chapters)?));
    }
    write(&box_wrap(b"moov", &header))?;
    writer.flush().map_err(|e| e.to_string())
}
