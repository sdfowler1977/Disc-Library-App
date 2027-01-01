//! Add a text track without reconstructing any existing sample table. All
//! original media offsets (including those of unknown tracks) stay valid.
use super::*;
use disc_library::captions_engine::Cue;
use std::collections::BTreeSet;

fn io(error: std::io::Error) -> String {
    format!("Subtitle movie: {error}")
}

fn word(bytes: &[u8], at: usize) -> R<u32> {
    let field = bytes.get(at..at + 4).ok_or("Incomplete movie header")?;
    Ok(u32::from_be_bytes(field.try_into().unwrap()))
}

// Track IDs need not be consecutive. tkhd durations are in movie time
// (ISO/IEC 14496-12:2026 Clauses 8.2.2 mvhd and 8.3.2 tkhd), while the
// new mdhd and stts carry exact millisecond durations.
fn track_header(moov: &mut [u8]) -> R<(u32, u32)> {
    let mut header = None;
    let mut largest = 0;
    let mut consumed = 0;
    for (kind, (start, end)) in iter_boxes(moov) {
        if word(moov, consumed)? == 0 {
            return Err("Open-ended child in movie header".into());
        }
        consumed = end;
        match &kind {
            b"mvhd" if header.is_none() => header = Some(start..end),
            b"mvhd" => return Err("Duplicate movie header".into()),
            b"mvex" => return Err("Fragmented movie: choose a sidecar".into()),
            b"trak" => {
                let tkhd = find_box(&moov[start..end], b"tkhd").ok_or("Missing track ID")?;
                // ISO/IEC 14496-12:2026 Clause 8.3.2: tkhd track_ID starts at
                // byte offset 12 (v0) or 20 (v1).
                let offset = match tkhd.first() {
                    Some(0) => 12,
                    Some(1) => 20,
                    _ => return Err("Unsupported track header".into()),
                };
                largest = largest.max(word(tkhd, offset)?);
            }
            _ => {}
        }
    }
    if consumed != moov.len() {
        return Err("Incomplete movie box".into());
    }
    let mvhd = &mut moov[header.ok_or("Missing movie header")?];
    // ISO/IEC 14496-12:2026 Clause 8.2.2: mvhd v0 duration (offset 16, 32-bit)
    // and next_track_ID (offset 96); v1 64-bit duration (offsets 24..32) must
    // fit in the new tkhd v0 32-bit duration (Clause 8.3.2), next_track_ID at 108.
    let (duration, next) = match mvhd.first() {
        Some(0) => (word(mvhd, 16)?, 96),
        Some(1) if word(mvhd, 24)? == 0 => (word(mvhd, 28)?, 108),
        _ => return Err("Movie duration exceeds the timed text writer's range".into()),
    };
    let id = largest
        .checked_add(1)
        .ok_or("No available track ID")?
        .max(word(mvhd, next)?);
    let following = id.checked_add(1).ok_or("No available track ID")?;
    mvhd[next..next + 4].copy_from_slice(&following.to_be_bytes());
    Ok((id, duration))
}

// Timed text uses a continuous sample clock. Split at every transition so
// gaps clear the screen and overlapping lines retain both end times.
fn samples(
    cues: &[Cue],
    state: &mut SubtitleState,
    output: &mut File,
    check: &dyn Fn() -> R<()>,
) -> R<()> {
    let mut edges = Vec::new();
    edges
        .try_reserve_exact(cues.len().saturating_mul(2))
        .map_err(|e| e.to_string())?;
    for (index, cue) in cues.iter().enumerate() {
        edges.push((cue.start_ms, true, index));
        edges.push((cue.end_ms, false, index));
    }
    edges.sort_unstable();
    let mut active = BTreeSet::<usize>::new();
    for (at, entering, index) in edges {
        check()?;
        // ISO/IEC 14496-12:2026 Clauses 8.4.2 (mdhd v0 duration) and 8.6.1.2
        // (stts sample_delta) are 32-bit unsigned integers at 1000 Hz
        // (0..=4,294,967,295 ms, i.e. u32::MAX).
        if at > u64::from(u32::MAX) {
            return Err("Subtitle exceeds the timed text clock range".into());
        }
        if at > state.cursor_ms {
            let mut text = String::new();
            for &i in &active {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&cues[i].text);
                // RFC 4396 / 3GPP TS 26.245 tx3g sample text length is a 16-bit
                // unsigned big-endian integer (0..=65,535 bytes, i.e. u16::MAX).
                if text.len() > u16::MAX as usize {
                    return Err("Subtitle text exceeds a timed text sample".into());
                }
            }
            output
                .write_all(&(text.len() as u16).to_be_bytes())
                .map_err(io)?;
            output.write_all(text.as_bytes()).map_err(io)?;
            state.sizes.push(2 + text.len() as u32)?;
            state.durations.push((at - state.cursor_ms) as u32)?;
            state.len_rel += 2 + text.len() as u64;
            state.cursor_ms = at;
        }
        if entering {
            active.insert(index);
        } else {
            active.remove(&index);
        }
    }
    Ok(())
}

pub(crate) fn append_timed_text(
    source: &Path,
    output: &mut File,
    cues: &[Cue],
    language: [u8; 3],
    label: &str,
    yolo: bool,
    check: &dyn Fn() -> R<()>,
) -> R<()> {
    let mut input = File::open(source).map_err(io)?;
    let len = input.metadata().map_err(io)?.len();
    let atoms = scan_top_level_atoms(&mut input, len)?;
    let mut movies = atoms.iter().filter(|a| &a.tag == b"moov");
    movies
        .next()
        .ok_or("Embedding requires an MP4 or MOV movie")?;
    if movies.next().is_some()
        || atoms.iter().any(|a| &a.tag == b"moof")
        || !atoms.iter().any(|a| &a.tag == b"mdat")
        || atoms.last().is_none_or(|a| a.pos + a.size != len)
    {
        return Err(
            "Embedding requires a complete, non-fragmented movie. Choose a sidecar.".into(),
        );
    }
    let mut moov = top_level_box_budgeted(source, b"moov", yolo)?;
    let (id, duration) = track_header(&mut moov)?;
    let tracks = tracks_from_header_budgeted(&moov, yolo)?;
    // A readable duration alone does not establish that the referenced
    // samples will survive the copy. In particular a broken chunk offset
    // must never start pointing at newly appended data.
    for track in tracks.tracks() {
        if track.offsets.len() != track.sizes.len() {
            return Err("Incomplete movie sample offsets".into());
        }
        for (&offset, &size) in track.offsets.iter().zip(&track.sizes) {
            check()?;
            if size == 0 {
                continue;
            }
            let next = atoms.partition_point(|atom| atom.pos <= offset);
            let inside = atoms[..next].last().is_some_and(|atom| {
                &atom.tag == b"mdat"
                    && offset >= atom.pos + atom.header_len
                    && offset
                        .checked_add(u64::from(size))
                        .is_some_and(|end| end <= atom.pos + atom.size)
            });
            if !inside {
                return Err("A movie sample is outside its media data".into());
            }
        }
    }
    let video = tracks
        .tracks()
        .iter()
        .find(|t| t.is_video() && !t.sizes.is_empty())
        .ok_or("No video samples in the movie")?;
    let mut state = SubtitleState {
        spec: SubtitleTrackSpec {
            name: format!("Subtitles ({label})"),
            language_iso639_2: language,
            width: video.width,
            height: video.height,
            enabled: false,
            palette_yuv: [0; 64],
        },
        format: SubtitleFormat::Tx3g,
        sizes: AccountedVec::new("subtitle sizes", yolo),
        durations: AccountedVec::new("subtitle timing", yolo),
        cursor_ms: 0,
        len_rel: 0,
    };
    drop(tracks);
    // Leave a same-sized free box for an early moov. A trailing moov
    // needs no padding. Materialize implicit EOF sizes before appending.
    let mut buffer = vec![0u8; 256 * 1024];
    for atom in &atoms {
        check()?;
        if &atom.tag == b"moov" && atom.pos + atom.size == len {
            break;
        }
        if atom.header_len == 16 {
            output.write_all(&1u32.to_be_bytes()).map_err(io)?;
        } else {
            // ISO/IEC 14496-12:2026 Clause 4.2 32-bit standard box size field (0..=u32::MAX).
            let size = u32::try_from(atom.size).map_err(|_| "Open-ended media box is too large")?;
            output.write_all(&size.to_be_bytes()).map_err(io)?;
        }
        if &atom.tag == b"moov" {
            output.write_all(b"free").map_err(io)?;
            if atom.header_len == 16 {
                output.write_all(&atom.size.to_be_bytes()).map_err(io)?;
            }
            output
                .seek(SeekFrom::Start(atom.pos + atom.size))
                .map_err(io)?;
            continue;
        }
        input.seek(SeekFrom::Start(atom.pos + 4)).map_err(io)?;
        let mut left = atom.size - 4;
        while left > 0 {
            check()?;
            let count = left.min(buffer.len() as u64) as usize;
            input.read_exact(&mut buffer[..count]).map_err(io)?;
            output.write_all(&buffer[..count]).map_err(io)?;
            left -= count as u64;
        }
    }
    let start = output.stream_position().map_err(io)?;
    output.write_all(b"\0\0\0\x01mdat").map_err(io)?;
    output.write_all(&0u64.to_be_bytes()).map_err(io)?;
    samples(cues, &mut state, output, check)?;
    let size = state.len_rel + 16;
    output.seek(SeekFrom::Start(start + 8)).map_err(io)?;
    output.write_all(&size.to_be_bytes()).map_err(io)?;
    output.seek(SeekFrom::Start(start + size)).map_err(io)?;
    Mp4Writer::write_subtitle_trak_into(&mut moov, &state, id, duration, start + 16, true)?;
    // ISO/IEC 14496-12:2026 Clause 4.2 32-bit moov box size field (0..=u32::MAX).
    let size = u32::try_from(moov.len() + 8).map_err(|_| "Movie header too large")?;
    output.write_all(&size.to_be_bytes()).map_err(io)?;
    output.write_all(b"moov").map_err(io)?;
    output.write_all(&moov).map_err(io)?;
    check()
}
