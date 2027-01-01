// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Repack a flat movie while changing only selected sound sample tables.
//! In particular, the movie clock, edit lists, track identifiers, language,
//! display matrix, colour, sync samples and composition times stay intact.

use super::*;

pub struct Replacement {
    pub spec: AudioTrackSpec,
    pub packets: Vec<(Vec<u8>, u32)>,
    pub bitrate_bps: u32,
}

fn children(
    body: &[u8],
    mut change: impl FnMut([u8; 4], &[u8]) -> R<Option<Vec<u8>>>,
) -> R<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0;
    for (id, (start, end)) in iter_boxes(body) {
        match change(id, &body[start..end])? {
            Some(replacement) => out.extend(replacement),
            None => out.extend_from_slice(&body[pos..end]),
        }
        pos = end;
    }
    if pos != body.len() {
        return Err("Truncated movie box".into());
    }
    Ok(out)
}

fn changed_table(
    old: &Mp4Track,
    audio: &Replacement,
    file: &mut BufWriter<File>,
    offset: u64,
    cancelled: &impl Fn() -> bool,
) -> R<Vec<u8>> {
    let count = u32::try_from(audio.packets.len()).map_err(|_| "Too many audio packets")?;
    if count == 0 || !old.is_audio() || audio.spec.sample_rate == 0 || old.timescale == 0 {
        return Err("Invalid audio replacement or track clock".into());
    }
    let mut sizes = Vec::new();
    let mut durations = Vec::new();
    let mut frames = 0u128;
    let mut ticks = 0u64;
    let rate = u128::from(audio.spec.sample_rate);
    for (data, samples) in &audio.packets {
        if cancelled() {
            return Err("Audio replacement cancelled".into());
        }
        frames += u128::from(*samples);
        let end = u64::try_from((frames * u128::from(old.timescale) + rate / 2) / rate)
            .map_err(|_| "Soundtrack duration overflow")?;
        if end <= ticks {
            return Err("Movie clock cannot represent this audio packet".into());
        }
        durations.push(u32::try_from(end - ticks).map_err(|_| "Audio packet duration overflow")?);
        ticks = end;
        sizes.push(u32::try_from(data.len()).map_err(|_| "Audio packet size overflow")?);
        file.write_all(data).map_err(|e| e.to_string())?;
    }
    if ticks != old.duration_ticks {
        return Err(format!(
            "Soundtrack duration changed from {} to {ticks} ticks",
            old.duration_ticks
        ));
    }
    let yolo = disc_library::memory_budget::shared_mode().is_yolo();
    let mut table = AccountedVec::new("mp4:audio_table", yolo);
    table.extend_from_slice(&Mp4Writer::audio_sample_description(
        &audio.spec,
        &[],
        audio.bitrate_bps,
        None,
    ))?;
    write_stts_into(&mut table, &durations, count, 1)?;
    table.extend_from_slice(&write_stsc_single_chunk(count))?;
    write_stsz_into(&mut table, &sizes)?;
    table.extend_from_slice(&write_stco_or_co64(offset, false))?;
    Ok(box_wrap(b"stbl", table.as_slice()))
}

// Original sample descriptions and their chunk associations are retained.
// Copy only referenced bytes, so an edited recording never stores a hidden
// copy of the sound that was replaced.
fn copied_table(
    body: &[u8],
    track: &Mp4Track,
    source: &mut File,
    file: &mut BufWriter<File>,
    cancelled: &impl Fn() -> bool,
) -> R<Vec<u8>> {
    if track.sizes.len() != track.offsets.len() {
        return Err("Incomplete movie sample offsets".into());
    }
    let mut offsets = std::collections::BTreeMap::new();
    let mut cursor = file.stream_position().map_err(|e| e.to_string())?;
    let mut range = 0..0;
    let copy = |from: &mut File, to: &mut BufWriter<File>, span: std::ops::Range<u64>| -> R<()> {
        if span.is_empty() {
            return Ok(());
        }
        from.seek(SeekFrom::Start(span.start))
            .map_err(|e| e.to_string())?;
        let mut left = span.end - span.start;
        let block = super::super::compute::ConversionSchedule::current().map_or_else(
            || {
                disc_library::memory_budget::shared_system_policy()
                    .runtime_limits()
                    .io_chunk_bytes
            },
            |s| s.io_bytes,
        ) as u64;
        while left > 0 {
            if cancelled() {
                return Err("Movie copy cancelled".into());
            }
            let n = std::io::copy(&mut (&mut *from).take(left.min(block)), to)
                .map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("Truncated movie sample".into());
            }
            left -= n;
        }
        Ok(())
    };
    for (&start, &size) in track.offsets.iter().zip(&track.sizes) {
        if range.end != start {
            copy(source, file, range)?;
            range = start..start;
        }
        offsets.insert(start, cursor);
        range.end = start
            .checked_add(u64::from(size))
            .ok_or("Movie offset overflow")?;
        cursor = cursor
            .checked_add(u64::from(size))
            .ok_or("Output offset overflow")?;
    }
    copy(source, file, range)?;
    let table = children(body, |id, data| {
        let width = match &id {
            b"stco" => 4,
            b"co64" => 8,
            _ => return Ok(None),
        };
        let header = data.get(..8).ok_or("Truncated movie chunk table")?;
        let count = u32::from_be_bytes(header[4..].try_into().unwrap()) as usize;
        if data[8..].len() != count.checked_mul(width).ok_or("Chunk count overflow")? {
            return Err("Invalid chunk count".into());
        }
        let mut relocated = header.to_vec();
        for old in data[8..].chunks_exact(width) {
            let mut bytes = [0; 8];
            bytes[8 - width..].copy_from_slice(old);
            let new = offsets
                .get(&u64::from_be_bytes(bytes))
                .ok_or("Unknown movie chunk")?;
            relocated.extend(new.to_be_bytes());
        }
        Ok(Some(box_wrap(b"co64", &relocated)))
    })?;
    Ok(box_wrap(b"stbl", &table))
}

/// The replacement list follows physical track order, including pictures and
/// subtitles. An empty slot preserves the track's original elementary stream.
pub fn write(
    source: &Path,
    path: &Path,
    brand: Mp4Brand,
    movie: &[u8],
    tracks: &[Mp4Track],
    replacements: &[Option<Replacement>],
    cancelled: impl Fn() -> bool,
) -> R<()> {
    if tracks.len() != replacements.len() || find_box(movie, b"mvex").is_some() {
        return Err("Soundtrack edit requires a complete, non-fragmented movie".into());
    }
    let mut input = File::open(source).map_err(|e| e.to_string())?;
    let mut output = BufWriter::new(File::create_new(path).map_err(|e| e.to_string())?);
    let video_fourcc = tracks
        .iter()
        .find(|track| track.is_video())
        .and_then(|track| <[u8; 4]>::try_from(track.codec.as_bytes()).ok())
        .unwrap_or(*b"avc1");
    let header = build_ftyp(brand, &video_fourcc);
    output.write_all(&header).map_err(|e| e.to_string())?;
    output
        .write_all(b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0")
        .map_err(|e| e.to_string())?;
    let mut index = 0;
    let moov = children(movie, |code, trak| {
        if &code != b"trak" {
            return Ok(None);
        }
        let track = tracks.get(index).ok_or("Unrecognized movie track")?;
        let audio = &replacements[index];
        index += 1;
        let mut found = false;
        let body = children(trak, |code, mdia| {
            if &code != b"mdia" {
                return Ok(None);
            }
            let media = children(mdia, |code, minf| {
                if &code != b"minf" {
                    return Ok(None);
                }
                let info = children(minf, |code, table| {
                    if &code != b"stbl" {
                        return Ok(None);
                    }
                    if found {
                        return Err("Duplicate movie sample table".into());
                    }
                    found = true;
                    let start = output.stream_position().map_err(|e| e.to_string())?;
                    match audio {
                        Some(new) => changed_table(track, new, &mut output, start, &cancelled),
                        None => copied_table(table, track, &mut input, &mut output, &cancelled),
                    }
                    .map(Some)
                })?;
                Ok(Some(box_wrap(b"minf", &info)))
            })?;
            Ok(Some(box_wrap(b"mdia", &media)))
        })?;
        if !found {
            return Err("Missing movie sample table".into());
        }
        Ok(Some(box_wrap(b"trak", &body)))
    })?;
    if index != tracks.len() {
        return Err("Movie track count changed".into());
    }
    let end = output.stream_position().map_err(|e| e.to_string())?;
    let size = end - header.len() as u64;
    output
        .write_all(&box_wrap(b"moov", &moov))
        .map_err(|e| e.to_string())?;
    output
        .seek(SeekFrom::Start(header.len() as u64 + 8))
        .map_err(|e| e.to_string())?;
    output
        .write_all(&size.to_be_bytes())
        .and_then(|_| output.flush())
        .map_err(|e| e.to_string())
}

use disc_library::audio_codecs::{alac, PcmTrack};

fn io(e: std::io::Error) -> String {
    e.to_string()
}

fn encoded_table(
    out: &mut File,
    pcm: &PcmTrack,
    clock: &Mp4Track,
    check: &impl Fn() -> R<()>,
) -> R<Vec<u8>> {
    let (cookie, packets) = alac::encode_alac_packets(pcm)?;
    let mut entry = vec![0; 28];
    entry[7] = 1;
    entry[16..18].copy_from_slice(&(pcm.channels as u16).to_be_bytes());
    entry[18..20].copy_from_slice(&u16::from(cookie[5]).to_be_bytes());
    // ISO/IEC 14496-12 §12.2.3 AudioSampleEntry samplerate is 16.16 unsigned
    // fixed-point (integer ceiling u16::MAX = 65535); higher sample rates are
    // carried verbatim in the `alac` magic cookie appended below.
    entry[24..28].copy_from_slice(&(pcm.sample_rate.min(u32::from(u16::MAX)) << 16).to_be_bytes());
    entry.extend(full_box(b"alac", 0, 0, &cookie));
    let mut description = 1u32.to_be_bytes().to_vec();
    description.extend(box_wrap(b"alac", &entry));
    let mut table = AccountedVec::new("Soundtrack sample table", false);
    table.extend_from_slice(&full_box(b"stsd", 0, 0, &description))?;
    let offset = out.stream_position().map_err(io)?;
    let mut sizes = Vec::with_capacity(packets.len());
    let mut durations = Vec::with_capacity(packets.len());
    let mut samples = 0u128;
    let mut last = 0;
    for (payload, frames) in packets {
        check()?;
        samples += u128::from(frames);
        let ticks = (samples * u128::from(clock.timescale) + u128::from(pcm.sample_rate / 2))
            / u128::from(pcm.sample_rate);
        let delta = u32::try_from(ticks - last).map_err(|_| "Soundtrack clock overflow")?;
        if delta == 0 {
            return Err("Soundtrack clock cannot represent the audio packets".into());
        }
        last = ticks;
        sizes.push(payload.len() as u32);
        durations.push(delta);
        out.write_all(&payload).map_err(io)?;
    }
    if last != u128::from(clock.duration_ticks) {
        return Err("Decoded audio does not span the source timeline".into());
    }
    let count = u32::try_from(sizes.len()).map_err(|_| "Too many audio packets")?;
    write_stts_into(&mut table, &durations, count, 0)?;
    table.extend_from_slice(&write_stsc_single_chunk(count))?;
    write_stsz_into(&mut table, &sizes)?;
    table.extend_from_slice(&write_stco_or_co64(offset, false))?;
    Ok(table.as_slice().to_vec())
}

fn original_table(
    src: &mut File,
    out: &mut File,
    track: &Mp4Track,
    table: &[u8],
    check: &impl Fn() -> R<()>,
) -> R<Vec<u8>> {
    let offset = out.stream_position().map_err(io)?;
    let mut block = [0; 64 * 1024];
    if track.offsets.len() != track.sizes.len() {
        return Err("Incomplete movie sample table".into());
    }
    let mut position = None;
    for (&start, &size) in track.offsets.iter().zip(&track.sizes) {
        if position != Some(start) {
            src.seek(SeekFrom::Start(start)).map_err(io)?;
        }
        position = start.checked_add(u64::from(size));
        let mut left = size as usize;
        while left > 0 {
            check()?;
            let n = block.len().min(left);
            src.read_exact(&mut block[..n]).map_err(io)?;
            out.write_all(&block[..n]).map_err(io)?;
            left -= n;
        }
    }
    let mut result = Vec::new();
    for (kind, (a, b)) in boxes(table) {
        let body = &table[a..b];
        if &kind == b"stsd" && body.get(4..8) != Some(&1u32.to_be_bytes()) {
            return Err("Cannot flatten multiple movie sample descriptions".into());
        }
        if !matches!(&kind, b"stsc" | b"stco" | b"co64") {
            result.extend(box_wrap(&kind, body));
        }
    }
    result.extend(write_stsc_single_chunk(track.sizes.len() as u32));
    result.extend(write_stco_or_co64(offset, false));
    Ok(result)
}

fn replace_child(parent: &[u8], tag: &[u8; 4], new: &[u8]) -> R<Vec<u8>> {
    let mut result = Vec::new();
    let mut found = false;
    for (kind, (a, b)) in boxes(parent) {
        let body = if &kind == tag {
            if found {
                return Err("Ambiguous movie structure".into());
            }
            found = true;
            new
        } else {
            &parent[a..b]
        };
        result.extend(box_wrap(&kind, body));
    }
    if !found {
        return Err("Incomplete movie structure".into());
    }
    Ok(result)
}

/// Repack a nonfragmented movie with replacement tracks indexed by physical
/// track position. The caller owns the staged file until verification.
pub fn replace(
    source: &Path,
    output: &Path,
    tracks: &[Mp4Track],
    replacements: &[(usize, PcmTrack)],
    check: impl Fn() -> R<()>,
) -> R<()> {
    let mut src = File::open(source).map_err(io)?;
    let file_len = src.metadata().map_err(io)?.len();
    let atoms = scan_top_level_atoms(&mut src, file_len)?;
    if atoms.iter().any(|a| &a.tag == b"moof") {
        return Err("Fragmented movie cannot be rewritten as a sample-table movie".into());
    }
    let moov = top_level_box(source, b"moov")?;
    let mut out = File::create_new(output).map_err(io)?;
    if atoms.iter().any(|a| &a.tag == b"ftyp") {
        out.write_all(&box_wrap(b"ftyp", &top_level_box(source, b"ftyp")?))
            .map_err(io)?;
    }
    let mdat = out.stream_position().map_err(io)?;
    out.write_all(b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0")
        .map_err(io)?;
    let mut index = 0;
    let mut updated = Vec::new();
    for (kind, (a, b)) in boxes(&moov) {
        let body = &moov[a..b];
        if &kind != b"trak" {
            updated.extend(box_wrap(&kind, body));
            continue;
        }
        let track = tracks.get(index).ok_or("Unrecognized movie track")?;
        let media = find_box(body, b"mdia").ok_or("Missing track media")?;
        let info = find_box(media, b"minf").ok_or("Missing media information")?;
        let table = find_box(info, b"stbl").ok_or("Missing sample table")?;
        let new = if let Some((_, pcm)) = replacements.iter().find(|(i, _)| *i == index) {
            encoded_table(&mut out, pcm, track, &check)?
        } else {
            original_table(&mut src, &mut out, track, table, &check)?
        };
        let info = replace_child(info, b"stbl", &new)?;
        let media = replace_child(media, b"minf", &info)?;
        let track = replace_child(body, b"mdia", &media)?;
        updated.extend(box_wrap(b"trak", &track));
        index += 1;
    }
    if index != tracks.len() {
        return Err("Inconsistent movie track count".into());
    }
    let end = out.stream_position().map_err(io)?;
    out.seek(SeekFrom::Start(mdat + 8)).map_err(io)?;
    out.write_all(&(end - mdat).to_be_bytes()).map_err(io)?;
    out.seek(SeekFrom::Start(end)).map_err(io)?;
    out.write_all(&box_wrap(b"moov", &updated)).map_err(io)
}
