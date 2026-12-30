//! Repack ISO media without rounding presentation times through an FPS clock.
//! Retain the original movie and track clocks, sample descriptions, edit lists,
//! display matrices and text tracks. Only audio media clocks change.

use crate::media_pipeline::{
    h264, mkv,
    mp4::{self, box_wrap, boxes, find_box, full_box, Mp4Brand, Mp4Track},
};
use disc_library::{audio_codecs::alac::AlacStreamEncoder, memory_budget::AccountedVec};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    sync::atomic::AtomicBool,
};

type R<T> = Result<T, String>;

pub struct Soundtrack<'a> {
    pub sample_rate: u32,
    pub channels: usize,
    pub samples: &'a [f32],
}

fn check(stop: &AtomicBool) -> R<()> {
    if stop.load(std::sync::atomic::Ordering::Acquire) {
        return Err("Soundtrack export cancelled".into());
    }
    Ok(())
}

pub fn is_movie(source: &Path) -> R<bool> {
    let mut header = [0; 8];
    File::open(source)
        .and_then(|mut f| f.read_exact(&mut header))
        .map_err(|e| e.to_string())?;
    Ok(matches!(
        &header[4..],
        b"ftyp" | b"moov" | b"mdat" | b"free" | b"wide" | b"skip"
    ))
}

fn store(out: &mut File, data: &[u8]) -> R<()> {
    out.write_all(data).map_err(|e| e.to_string())
}

fn audio_table(out: &mut File, sound: &Soundtrack, stop: &AtomicBool) -> R<Vec<u8>> {
    let mut encoder = AlacStreamEncoder::new(sound.sample_rate, sound.channels)?;
    let offset = out.stream_position().map_err(|e| e.to_string())?;
    let mut durations = Vec::new();
    let mut sizes = Vec::new();
    let mut emit = |(packet, frames): (Vec<u8>, u32)| -> R<()> {
        sizes.push(packet.len() as u32);
        durations.push(frames);
        store(out, &packet)
    };
    let cookie = encoder.magic_cookie();
    let block = u32::from_be_bytes(cookie[..4].try_into().unwrap()) as usize * sound.channels;
    for chunk in sound.samples.chunks(block) {
        check(stop)?;
        for packet in encoder.push_f32(chunk)? {
            emit(packet)?;
        }
    }
    if let Some(packet) = encoder.finish()? {
        emit(packet)?;
    }
    let mut entry = vec![0; 28];
    entry[7] = 1; // self-contained data reference
    entry[16..18].copy_from_slice(&(sound.channels as u16).to_be_bytes());
    entry[18..20].copy_from_slice(&u16::from(cookie[5]).to_be_bytes());
    // The full 32-bit rate is carried in the codec configuration and mdhd.
    entry[24..26].copy_from_slice(&u16::try_from(sound.sample_rate).unwrap_or(0).to_be_bytes());
    entry.extend(full_box(b"alac", 0, 0, &cookie));
    let mut description = 1u32.to_be_bytes().to_vec();
    description.extend(box_wrap(b"alac", &entry));
    let count = u32::try_from(sizes.len()).map_err(|_| "Too many sound packets")?;
    let mut table = AccountedVec::new(
        "audio_bandwidth:sample_table",
        crate::memory_budget::effective_config().mode.is_yolo(),
    );
    table.extend_from_slice(&full_box(b"stsd", 0, 0, &description))?;
    mp4::write_stts_into(&mut table, &durations, count, 1)?;
    table.extend_from_slice(&mp4::write_stsc_single_chunk(count))?;
    mp4::write_stsz_into(&mut table, &sizes)?;
    table.extend_from_slice(&mp4::write_stco_or_co64(offset, false))?;
    Ok(table.into_parts().0)
}

// The destination carries each track as one chunk. Preserve the original
// timing and random access tables, replacing only physical sample layout.
fn copy_table(
    source: &Path,
    out: &mut File,
    track: &Mp4Track,
    table: &[u8],
    stop: &AtomicBool,
) -> R<Vec<u8>> {
    let offset = out.stream_position().map_err(|e| e.to_string())?;
    let mut sizes = Vec::new();
    let mut result = AccountedVec::new(
        "audio_bandwidth:picture_table",
        crate::memory_budget::effective_config().mode.is_yolo(),
    );
    for (id, (start, end)) in boxes(table) {
        let body = &table[start..end];
        match &id {
            b"stsc" => {
                let entries = body.get(8..).ok_or("Invalid chunk table")?;
                if entries
                    .chunks_exact(12)
                    .any(|row| row[8..12] != 1u32.to_be_bytes())
                {
                    return Err("Cannot combine changing sample descriptions into one chunk".into());
                }
            }
            b"stsz" | b"stz2" | b"stco" | b"co64" => (),
            _ => result.extend_from_slice(&box_wrap(&id, body))?,
        }
    }
    mp4::visit_samples(
        source,
        (0..track.sizes.len()).map(|i| (track, i, ())),
        |(), packet| {
            check(stop)?;
            let data = match track.codec.as_str() {
                "avc1" | "avc3" => h264::strip_non_playback_sei(&packet),
                "hvc1" | "hev1" => mkv::strip_hevc_non_playback_sei(&packet),
                _ => packet,
            };
            sizes.push(data.len() as u32);
            store(out, &data)
        },
    )?;
    result.extend_from_slice(&mp4::write_stsc_single_chunk(sizes.len() as u32))?;
    mp4::write_stsz_into(&mut result, &sizes)?;
    result.extend_from_slice(&mp4::write_stco_or_co64(offset, false))?;
    Ok(result.into_parts().0)
}

fn edits(body: &[u8], from: u32, to: u32) -> R<Vec<u8>> {
    let list = find_box(body, b"elst").ok_or("Missing edit list")?;
    let count = list.get(4..8).ok_or("Incomplete edit list")?;
    let wide = list[0] == 1;
    let rows = list[8..].chunks_exact(if wide { 20 } else { 12 });
    if rows.len() != u32::from_be_bytes(count.try_into().unwrap()) as usize || from == 0 {
        return Err("Invalid movie edit list".into());
    }
    let mut output = count.to_vec();
    for row in rows {
        let (duration, start) = if wide {
            (
                u64::from_be_bytes(row[..8].try_into().unwrap()),
                i64::from_be_bytes(row[8..16].try_into().unwrap()),
            )
        } else {
            (
                u32::from_be_bytes(row[..4].try_into().unwrap()) as u64,
                i32::from_be_bytes(row[4..8].try_into().unwrap()) as i64,
            )
        };
        let media = if start < 0 {
            start
        } else {
            i64::try_from((start as u128 * to as u128 + (from / 2) as u128) / from as u128)
                .map_err(|_| "Edit time overflow")?
        };
        output.extend(duration.to_be_bytes());
        output.extend(media.to_be_bytes());
        output.extend(&row[row.len() - 4..]);
    }
    Ok(full_box(b"elst", 1, 0, &output))
}

fn header(data: &[u8], sound: Option<&Soundtrack>) -> R<Vec<u8>> {
    let mut clean = data.to_vec();
    let clock = if data.first() == Some(&1) { 20 } else { 12 };
    clean
        .get_mut(4..clock)
        .ok_or("Incomplete movie header")?
        .fill(0);
    if let Some(track) = sound {
        let language = if clock == 20 { 32 } else { 20 };
        let mut media = vec![0u8; 20];
        media[0] = 1;
        media.extend(track.sample_rate.to_be_bytes());
        media.extend(((track.samples.len() / track.channels) as u64).to_be_bytes());
        media.extend(data.get(language..).ok_or("Truncated sound header")?);
        return Ok(media);
    }
    Ok(clean)
}

fn track_header(
    parent: &[u8; 4],
    data: &[u8],
    table: &[u8],
    sound: Option<&Soundtrack>,
    clock: u32,
) -> R<Vec<u8>> {
    let mut result = Vec::new();
    for (id, (start, end)) in boxes(data) {
        let body = &data[start..end];
        let bytes = match &id {
            b"mdia" if parent == b"trak" => track_header(&id, body, table, sound, clock)?,
            b"minf" if parent == b"mdia" => track_header(&id, body, table, sound, clock)?,
            b"mdia" | b"minf" => return Err("Invalid movie track hierarchy".into()),
            b"tkhd" => header(body, None)?,
            b"mdhd" => header(body, sound)?,
            b"edts" if sound.is_some() => edits(body, clock, sound.unwrap().sample_rate)?,
            b"stbl" => table.to_vec(),
            b"udta" | b"meta" | b"uuid" => continue,
            _ => body.to_vec(),
        };
        result.extend(box_wrap(&id, &bytes));
    }
    Ok(result)
}

pub fn write(
    source: &Path,
    path: &Path,
    brand: Mp4Brand,
    audio: &[Soundtrack],
    stop: &AtomicBool,
) -> R<()> {
    let moov = mp4::top_level_box(source, b"moov")?;
    let tracks = mp4::tracks_from_header(&moov)?;
    let mut tracks = tracks.iter();
    let mut sounds = audio.iter();
    let mut out = File::create_new(path).map_err(|e| e.to_string())?;
    store(&mut out, &mp4::build_ftyp(brand))?;
    let start = out.stream_position().map_err(|e| e.to_string())?;
    store(&mut out, b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0")?;
    let mut movie = Vec::new();
    for (id, (begin, end)) in boxes(&moov) {
        check(stop)?;
        let body = &moov[begin..end];
        let updated = match &id {
            b"mvhd" => header(body, None)?,
            b"trak" => {
                let track = tracks.next().ok_or("Unsupported movie track")?;
                let sound = if &track.handler == b"soun" {
                    Some(sounds.next().ok_or("Missing soundtrack")?)
                } else {
                    None
                };
                let table = if let Some(sound) = sound {
                    audio_table(&mut out, sound, stop)?
                } else {
                    let stbl = find_box(body, b"mdia")
                        .and_then(|m| find_box(m, b"minf"))
                        .and_then(|m| find_box(m, b"stbl"))
                        .ok_or("Missing sample table")?;
                    copy_table(source, &mut out, track, stbl, stop)?
                };
                track_header(&id, body, &table, sound, track.timescale)?
            }
            b"udta" => match find_box(body, b"chpl") {
                Some(chapters) => box_wrap(b"chpl", chapters),
                None => continue,
            },
            b"mvex" => return Err("Fragmented movie requires complete sample tables".into()),
            _ => continue,
        };
        movie.extend(box_wrap(&id, &updated));
    }
    if sounds.next().is_some() || tracks.next().is_some() {
        return Err("Movie track count changed".into());
    }
    let size = out.stream_position().map_err(|e| e.to_string())? - start;
    out.seek(SeekFrom::Start(start + 8))
        .map_err(|e| e.to_string())?;
    store(&mut out, &size.to_be_bytes())?;
    out.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
    store(&mut out, &box_wrap(b"moov", &movie))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_bandwidth_rejects_invalid_nested_track_headers() {
        let nested = box_wrap(b"mdia", &box_wrap(b"mdia", &[]));
        assert!(track_header(b"trak", &nested, &[], None, 1000).is_err());
    }
}
