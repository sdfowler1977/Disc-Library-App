//! Bounded sample indexing for movie fragments.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use super::{be_u32, be_u64, boxes, find_box, Mp4Track};

type R<T> = Result<T, String>;

#[derive(Clone, Copy, Default)]
struct Defaults {
    duration: u32,
    size: u32,
    flags: u32,
}

#[derive(Clone, Copy)]
struct Span {
    start: u64,
    end: u64,
}

fn flags(data: &[u8]) -> R<u32> {
    let bytes = data.get(..4).ok_or("short fragment box")?;
    Ok(u32::from_be_bytes([0, bytes[1], bytes[2], bytes[3]]))
}
fn take_u32(data: &[u8], pos: &mut usize) -> R<u32> {
    let value = be_u32(data, *pos).ok_or("short fragment field")?;
    *pos += 4;
    Ok(value)
}
fn take_u64(data: &[u8], pos: &mut usize) -> R<u64> {
    let value = be_u64(data, *pos).ok_or("short fragment field")?;
    *pos += 8;
    Ok(value)
}
fn add_signed(base: u64, offset: i32) -> R<u64> {
    if offset < 0 {
        base.checked_sub(u64::from(offset.unsigned_abs()))
            .ok_or("negative fragment offset".into())
    } else {
        base.checked_add(offset as u64)
            .ok_or("fragment offset overflow".into())
    }
}

fn trex_defaults(moov: &[u8], track_ids: &[u32]) -> R<Vec<Defaults>> {
    let mut defaults = vec![Defaults::default(); track_ids.len()];
    let Some(mvex) = find_box(moov, b"mvex") else {
        return Ok(defaults);
    };
    for (code, (start, end)) in boxes(mvex) {
        if code != *b"trex" {
            continue;
        }
        let body = &mvex[start..end];
        if body.len() < 24 {
            return Err("short trex box".into());
        }
        let id = be_u32(body, 4).ok_or("trex track id")?;
        if let Some(index) = track_ids.iter().position(|candidate| *candidate == id) {
            defaults[index] = Defaults {
                duration: be_u32(body, 12).ok_or("trex duration")?,
                size: be_u32(body, 16).ok_or("trex size")?,
                flags: be_u32(body, 20).ok_or("trex flags")?,
            };
        }
    }
    Ok(defaults)
}

fn top_header(file: &mut File, at: u64, length: u64) -> R<(u64, u64, [u8; 4])> {
    if length - at < 8 {
        return Err("truncated top-level MP4 box".into());
    }
    file.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
    let mut header = [0u8; 16];
    file.read_exact(&mut header[..8])
        .map_err(|e| e.to_string())?;
    let short = u32::from_be_bytes(header[..4].try_into().map_err(|_| "box size")?);
    let header_len = if short == 1 { 16u64 } else { 8u64 };
    if short == 1 {
        file.read_exact(&mut header[8..])
            .map_err(|e| e.to_string())?;
    }
    let size = if short == 1 {
        u64::from_be_bytes(header[8..].try_into().map_err(|_| "large box size")?)
    } else if short == 0 {
        length - at
    } else {
        u64::from(short)
    };
    if size < header_len || size > length - at {
        return Err("invalid top-level MP4 box size".into());
    }
    Ok((
        size,
        header_len,
        header[4..8].try_into().map_err(|_| "box type")?,
    ))
}

fn append_fragment(
    moof: &[u8],
    moof_at: u64,
    file_len: u64,
    track_ids: &[u32],
    defaults: &[Defaults],
    tracks: &mut [Mp4Track],
) -> R<()> {
    let mut implicit_end = Some(moof_at);
    for (code, (start, end)) in boxes(moof) {
        if code != *b"traf" {
            continue;
        }
        let traf = &moof[start..end];
        let tfhd = find_box(traf, b"tfhd").ok_or("fragment missing tfhd")?;
        let mask = flags(tfhd)?;
        let mut pos = 4usize;
        let id = take_u32(tfhd, &mut pos)?;
        let Some(index) = track_ids.iter().position(|candidate| *candidate == id) else {
            implicit_end = None;
            continue;
        };
        let base = if mask & 0x000001 != 0 {
            take_u64(tfhd, &mut pos)?
        } else if mask & 0x020000 != 0 {
            moof_at
        } else {
            implicit_end.ok_or("implicit fragment base follows an unindexed track")?
        };
        if mask & 0x000002 != 0 {
            let description = take_u32(tfhd, &mut pos)?;
            if description != 1 {
                return Err("unsupported fragment sample description".into());
            }
        }
        let mut default = defaults[index];
        if mask & 0x000008 != 0 {
            default.duration = take_u32(tfhd, &mut pos)?;
        }
        if mask & 0x000010 != 0 {
            default.size = take_u32(tfhd, &mut pos)?;
        }
        if mask & 0x000020 != 0 {
            default.flags = take_u32(tfhd, &mut pos)?;
        }
        let decode_time = if let Some(tfdt) = find_box(traf, b"tfdt") {
            if tfdt.first() == Some(&1) {
                be_u64(tfdt, 4).ok_or("short tfdt")?
            } else {
                u64::from(be_u32(tfdt, 4).ok_or("short tfdt")?)
            }
        } else {
            tracks[index].duration_ticks
        };
        if decode_time != tracks[index].duration_ticks {
            return Err(
                "fragment decode-time gap cannot be represented by sample durations".into(),
            );
        }
        let mut cursor = base;
        for (code, (start, end)) in boxes(traf) {
            if code != *b"trun" {
                continue;
            }
            let trun = &traf[start..end];
            let version = *trun.first().ok_or("short trun")?;
            if version > 1 {
                return Err("unsupported trun version".into());
            }
            let mask = flags(trun)?;
            let mut pos = 4usize;
            let count = take_u32(trun, &mut pos)? as usize;
            // Each non-empty sample consumes at least one byte in the source.
            if count > file_len as usize
                || tracks[index]
                    .sizes
                    .len()
                    .checked_add(count)
                    .is_none_or(|n| n > 16_000_000)
            {
                return Err("fragment sample count exceeds bounded index".into());
            }
            if mask & 1 != 0 {
                cursor = add_signed(base, take_u32(trun, &mut pos)? as i32)?;
            }
            let first_flags = if mask & 4 != 0 {
                Some(take_u32(trun, &mut pos)?)
            } else {
                None
            };
            let fields = ((mask & 0x100 != 0) as usize
                + (mask & 0x200 != 0) as usize
                + (mask & 0x400 != 0) as usize
                + (mask & 0x800 != 0) as usize)
                * 4;
            if count
                .checked_mul(fields)
                .is_none_or(|needed| needed > trun.len().saturating_sub(pos))
            {
                return Err("short trun sample table".into());
            }
            for sample in 0..count {
                let duration = if mask & 0x100 != 0 {
                    take_u32(trun, &mut pos)?
                } else {
                    default.duration
                };
                let size = if mask & 0x200 != 0 {
                    take_u32(trun, &mut pos)?
                } else {
                    default.size
                };
                let sample_flags = if mask & 0x400 != 0 {
                    take_u32(trun, &mut pos)?
                } else if sample == 0 {
                    first_flags.unwrap_or(default.flags)
                } else {
                    default.flags
                };
                let composition = if mask & 0x800 != 0 {
                    let raw = take_u32(trun, &mut pos)?;
                    if version == 1 {
                        raw as i32
                    } else {
                        i32::try_from(raw).map_err(|_| "composition offset exceeds signed range")?
                    }
                } else {
                    0
                };
                if duration == 0 || size == 0 {
                    return Err("fragment sample lacks duration or size".into());
                }
                let end = cursor
                    .checked_add(u64::from(size))
                    .ok_or("fragment sample offset overflow")?;
                if end > file_len {
                    return Err("fragment sample outside file".into());
                }
                let track = &mut tracks[index];
                track.offsets.push(cursor);
                track.sizes.push(size);
                track.sample_durations.push(duration);
                track.composition_offsets.push(composition);
                track.duration_ticks = track
                    .duration_ticks
                    .checked_add(u64::from(duration))
                    .ok_or("fragment duration overflow")?;
                if track.sample_delta == 0 {
                    track.sample_delta = duration;
                }
                if sample_flags & 0x10000 == 0 {
                    track.sync_samples.push(track.sizes.len() as u32);
                }
                cursor = end;
            }
        }
        implicit_end = Some(cursor);
    }
    Ok(())
}

/// Append complete movie-fragment samples to the initialization tracks.
pub(super) fn index_fragments(
    path: &Path,
    moov: &[u8],
    track_ids: &[u32],
    tracks: &mut [Mp4Track],
) -> R<()> {
    if track_ids.len() != tracks.len() {
        return Err("fragment track map mismatch".into());
    }
    let defaults = trex_defaults(moov, track_ids)?;
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let length = file.metadata().map_err(|e| e.to_string())?.len();
    let mut at = 0u64;
    let mut payloads = Vec::new();
    let mut saw_fragment = false;
    while at < length {
        let (size, header, code) = top_header(&mut file, at, length)?;
        if code == *b"mdat" {
            payloads.push(Span {
                start: at + header,
                end: at + size,
            });
        }
        if code == *b"moof" {
            saw_fragment = true;
            let body_len = size - header;
            if body_len > 32 * 1024 * 1024 {
                return Err("fragment metadata exceeds 32 MiB".into());
            }
            let mut body = vec![0u8; body_len as usize];
            file.read_exact(&mut body).map_err(|e| e.to_string())?;
            if !body.is_empty() && boxes(&body).is_empty() {
                return Err("malformed movie fragment".into());
            }
            append_fragment(&body, at, length, track_ids, &defaults, tracks)?;
        }
        at = at.checked_add(size).ok_or("box position overflow")?;
    }
    if saw_fragment {
        for track in tracks {
            for (&start, &size) in track.offsets.iter().zip(&track.sizes) {
                let end = start
                    .checked_add(u64::from(size))
                    .ok_or("sample extent overflow")?;
                if !payloads
                    .iter()
                    .any(|span| start >= span.start && end <= span.end)
                {
                    return Err("fragment sample lies outside mdat".into());
                }
            }
        }
    }
    Ok(())
}
