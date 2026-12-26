//! Lossless selection of decode-order samples from a finalized movie.
//! Keep sample descriptions (including codec private data, colour and geometry)
//! verbatim. Rebuild tables, offsets, durations and chapter data on the new clock.
use super::*;
use disc_library::interchange_atoms::{write_chpl, Chapter};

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

fn track_body(
    trak: &[u8],
    t: &Mp4Track,
    kept: &[usize],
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
    let mut tables = box_wrap(b"stsd", stsd);
    tables.extend(timing(
        b"stts",
        0,
        kept.iter().map(|&i| t.sample_durations[i]),
    ));
    if !t.composition_offsets.is_empty() {
        if t.composition_offsets.len() != t.sizes.len() {
            return Err("Incomplete composition times".into());
        }
        tables.extend(timing(
            b"ctts",
            u8::from(t.composition_offsets.iter().any(|&v| v < 0)),
            kept.iter().map(|&i| t.composition_offsets[i] as u32),
        ));
    }
    if !t.sync_samples.is_empty() {
        let mut sync = vec![0u8; 4];
        for (pos, &i) in kept.iter().enumerate() {
            if t.sync_samples.binary_search(&(i as u32 + 1)).is_ok() {
                sync.extend((pos as u32 + 1).to_be_bytes());
            }
        }
        let count = (sync.len() / 4 - 1) as u32;
        sync[..4].copy_from_slice(&count.to_be_bytes());
        tables.extend(full_box(b"stss", 0, 0, &sync));
    }
    tables.extend(write_stsc_single_chunk(kept.len() as u32));
    tables.extend(write_stsz(
        &kept.iter().map(|&i| t.sizes[i]).collect::<Vec<_>>(),
    ));
    tables.extend(write_stco_or_co64(offset, true));
    let mut info = Vec::new();
    for (id, (a, b)) in boxes(minf) {
        if &id == b"stbl" {
            info.extend(box_wrap(b"stbl", &tables));
        } else {
            info.extend(box_wrap(&id, &minf[a..b]));
        }
    }
    let ticks: u64 = kept.iter().map(|&i| u64::from(t.sample_durations[i])).sum();
    let mut media = timed_header(b"mdhd", required(mdia, b"mdhd")?, ticks)?;
    media.extend(box_wrap(b"hdlr", required(mdia, b"hdlr")?));
    media.extend(box_wrap(b"minf", &info));
    let (start, delay) = edit_start(trak).unwrap_or_default();
    if let Some(edts) = find_box(trak, b"edts") {
        let list = required(edts, b"elst")?;
        let count = u32::from_be_bytes(
            list.get(4..8)
                .ok_or("Invalid edit list")?
                .try_into()
                .unwrap(),
        );
        if count != 1 + u32::from(delay > 0) || edit_start(trak).is_none() {
            return Err(
                "Multiple source edits require a flattened movie before sample copying".into(),
            );
        }
    }
    let duration = ticks
        .checked_sub(start)
        .ok_or("Edit removes the entire track")?
        .checked_mul(movie_clock)
        .ok_or("Track duration overflow")?
        .div_ceil(u64::from(t.timescale));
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

/// Samples are selected independently on each track's original time base.
/// The caller owns publication and supplies a newly created, empty file.
pub fn copy_selection(
    source: &Path,
    output: File,
    tracks: &[Mp4Track],
    selection: &[Vec<usize>],
    chapters: &[Chapter],
) -> R<()> {
    let moov = top_level_box(source, b"moov")?;
    let original: Vec<_> = boxes(&moov)
        .into_iter()
        .filter(|(id, _)| id == b"trak")
        .collect();
    if tracks.len() != original.len()
        || tracks.len() != selection.len()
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
    for (t, kept) in tracks.iter().zip(selection) {
        if kept.is_empty()
            || t.timescale == 0
            || t.sizes.len() != t.sample_durations.len()
            || !kept.windows(2).all(|p| p[0] < p[1])
        {
            return Err("Missing samples or invalid track clock".into());
        }
        for (pos, &i) in kept.iter().enumerate() {
            let bytes = *t.sizes.get(i).ok_or("Invalid sample index")?;
            if t.is_video()
                && (pos == 0 || kept[pos - 1] + 1 != i)
                && !t.sync_samples.is_empty()
                && t.sync_samples.binary_search(&(i as u32 + 1)).is_err()
            {
                return Err("Video must resume on a sync sample".into());
            }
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
    for ((t, kept), (_, (a, b))) in tracks.iter().zip(selection).zip(original) {
        let (trak, duration) = track_body(&moov[a..b], t, kept, offset, clock)?;
        max_duration = max_duration.max(duration);
        bodies.extend(trak);
        for &i in kept {
            read_sample_into(&mut reader, t, i, &mut buf)?;
            write(&buf)?;
            offset += buf.len() as u64;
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
