//! Lossless soundtrack replacement in a sample-table movie. Preserve original
//! track headers, edits, timing, colour, orientation, language, alternate
//! groups, captions and chapters. Every untouched sample is copied verbatim.

use super::*;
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
