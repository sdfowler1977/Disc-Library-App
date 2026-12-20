//! Caption sample extraction from ISO base media and QuickTime tracks.

/// The caption representation carried by a track sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackFormat {
    Cea608,
    Cea708,
    Text,
}

/// A decoded caption payload at its media presentation time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrackSample {
    pub format: TrackFormat,
    pub at_ms: u64,
    pub duration_ms: u64,
    /// The digital service carried by this block, when applicable.
    pub service: Option<u8>,
    /// Analog caption field, when applicable (one or two).
    pub field: Option<u8>,
    /// CEA-608 pairs, CEA-708 service blocks, or UTF-8 text.
    pub bytes: Vec<u8>,
}

fn be32(b: &[u8]) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(..4)?.try_into().ok()?))
}
fn be64(b: &[u8]) -> Option<u64> {
    Some(u64::from_be_bytes(b.get(..8)?.try_into().ok()?))
}

#[derive(Clone, Copy)]
struct Atom<'a> {
    name: [u8; 4],
    body: &'a [u8],
}

fn atoms(mut data: &[u8]) -> Result<Vec<Atom<'_>>, String> {
    let mut out = Vec::new();
    while !data.is_empty() {
        if data.len() < 8 {
            return Err("truncated media atom".into());
        }
        let size = be32(data).ok_or("atom size")? as u64;
        let header = if size == 1 { 16usize } else { 8usize };
        if data.len() < header {
            return Err("truncated extended atom".into());
        }
        let size = if size == 1 {
            be64(&data[8..]).ok_or("extended atom size")?
        } else if size == 0 {
            data.len() as u64
        } else {
            size
        };
        let end = usize::try_from(size).map_err(|_| "atom too large")?;
        if end < header || end > data.len() {
            return Err("invalid media atom extent".into());
        }
        out.push(Atom {
            name: data[4..8].try_into().map_err(|_| "atom name")?,
            body: &data[header..end],
        });
        data = &data[end..];
    }
    Ok(out)
}
fn child<'a>(data: &'a [u8], name: &[u8; 4]) -> Result<Option<&'a [u8]>, String> {
    Ok(atoms(data)?
        .into_iter()
        .find(|a| &a.name == name)
        .map(|a| a.body))
}
fn required<'a>(data: &'a [u8], name: &[u8; 4]) -> Result<&'a [u8], String> {
    child(data, name)?.ok_or_else(|| format!("missing {} atom", String::from_utf8_lossy(name)))
}
fn pairs(data: &[u8]) -> Result<Vec<(u32, u32)>, String> {
    let count = be32(data).ok_or("table count")? as usize;
    if count.checked_mul(8).and_then(|n| n.checked_add(4)) != Some(data.len()) {
        return Err("invalid sample table length".into());
    }
    Ok((0..count)
        .map(|i| {
            let p = 4 + i * 8;
            (
                be32(&data[p..]).unwrap_or(0),
                be32(&data[p + 4..]).unwrap_or(0),
            )
        })
        .collect())
}
fn full(body: &[u8]) -> Result<&[u8], String> {
    body.get(4..).ok_or("truncated full atom".into())
}
fn ms(ticks: i128, scale: u32) -> u64 {
    if ticks <= 0 || scale == 0 {
        0
    } else {
        ((ticks as u128).saturating_mul(1000) / u128::from(scale)).min(u128::from(u64::MAX)) as u64
    }
}

#[derive(Clone, Copy)]
struct Edit {
    movie_start: i128,
    movie_duration: i128,
    media_start: i128,
}

fn edit_list(track: &[u8]) -> Result<Vec<Edit>, String> {
    let Some(edts) = child(track, b"edts")? else {
        return Ok(Vec::new());
    };
    let Some(elst) = child(edts, b"elst")? else {
        return Ok(Vec::new());
    };
    let version = *elst.first().ok_or("short edit list")?;
    let body = full(elst)?;
    let count = be32(body).ok_or("edit count")? as usize;
    let width = match version {
        0 => 12usize,
        1 => 20usize,
        _ => return Err("unsupported edit-list version".into()),
    };
    if count.checked_mul(width).and_then(|n| n.checked_add(4)) != Some(body.len()) {
        return Err("invalid edit-list length".into());
    }
    let mut cursor = 0i128;
    let mut edits = Vec::with_capacity(count);
    for i in 0..count {
        let row = &body[4 + i * width..4 + (i + 1) * width];
        let (duration, media_time, rate) = if version == 0 {
            (
                i128::from(be32(row).ok_or("edit duration")?),
                i128::from(i32::from_be_bytes(
                    row[4..8].try_into().map_err(|_| "edit media time")?,
                )),
                &row[8..12],
            )
        } else {
            (
                i128::from(be64(row).ok_or("edit duration")?),
                i128::from(i64::from_be_bytes(
                    row[8..16].try_into().map_err(|_| "edit media time")?,
                )),
                &row[16..20],
            )
        };
        if rate != [0, 1, 0, 0] {
            return Err("non-unit edit rate is unsupported".into());
        }
        if media_time >= 0 {
            edits.push(Edit {
                movie_start: cursor,
                movie_duration: duration,
                media_start: media_time,
            });
        }
        cursor = cursor
            .checked_add(duration)
            .ok_or("edit-list duration overflow")?;
    }
    Ok(edits)
}

fn text_sample(data: &[u8]) -> Result<Vec<u8>, String> {
    let len = data.get(..2).ok_or("short text sample")?;
    let n = u16::from_be_bytes([len[0], len[1]]) as usize;
    let raw = data.get(2..2 + n).ok_or("short text payload")?;
    if raw.starts_with(&[0xfe, 0xff]) {
        if (raw.len() - 2) % 2 != 0 {
            return Err("odd UTF-16 text length".into());
        }
        let units: Vec<u16> = raw[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16(&units)
            .map(String::into_bytes)
            .map_err(|_| "invalid UTF-16 text".into());
    }
    if raw.starts_with(&[0xff, 0xfe]) {
        if (raw.len() - 2) % 2 != 0 {
            return Err("odd UTF-16 text length".into());
        }
        let units: Vec<u16> = raw[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16(&units)
            .map(String::into_bytes)
            .map_err(|_| "invalid UTF-16 text".into());
    }
    std::str::from_utf8(raw).map_err(|_| "invalid UTF-8 text")?;
    Ok(raw.to_vec())
}

#[derive(Default)]
struct CdpState {
    pending: Vec<u8>,
    needed: usize,
}

fn cdp_blocks(data: &[u8], state: &mut CdpState) -> Result<Vec<Vec<u8>>, String> {
    if data.len() < 9
        || data[0..2] != [0x96, 0x69]
        || usize::from(data[2]) > data.len()
        || data[2] < 9
        || data[4] & 0x40 == 0
    {
        return Err("invalid CDP header".into());
    }
    let data = &data[..usize::from(data[2])];
    let mut triplets = Vec::new();
    let mut pos = 7usize;
    while pos < data.len() {
        let tag = data[pos];
        pos += 1;
        if tag == 0x71 {
            if data.len() - pos < 4 {
                return Err("short CDP timecode".into());
            }
            pos += 4;
            continue;
        }
        if tag == 0x72 {
            if pos == data.len() {
                return Err("short CDP cc count".into());
            }
            let count = usize::from(data[pos] & 0x1f);
            pos += 1;
            for _ in 0..count {
                if data.len() - pos < 3 {
                    return Err("short CDP cc data".into());
                }
                triplets.push((data[pos], data[pos + 1], data[pos + 2]));
                pos += 3;
            }
            break;
        }
        if tag == 0x74 || tag == 0x73 {
            break;
        }
        return Err("unknown CDP section".into());
    }
    let mut packets = Vec::new();
    for (header, a, b) in triplets {
        if header & 4 == 0 {
            continue;
        }
        match header & 3 {
            3 => {
                state.pending.clear();
                state.needed = usize::from(a & 0x3f) * 2;
                if state.needed == 0 {
                    state.needed = 128;
                }
                state.pending.push(b);
            }
            2 if state.needed > 0 => {
                state.pending.extend_from_slice(&[a, b]);
            }
            _ => continue,
        }
        if state.needed > 0 && state.pending.len() >= state.needed.saturating_sub(1) {
            state.pending.truncate(state.needed.saturating_sub(1));
            packets.push(std::mem::take(&mut state.pending));
            state.needed = 0;
        }
    }
    let mut blocks = Vec::new();
    for packet in packets {
        let mut i = 0usize;
        while i < packet.len() {
            let start = i;
            let header = packet[i];
            i += 1;
            let len = usize::from(header & 0x1f);
            if header >> 5 == 7 {
                if i >= packet.len() {
                    break;
                }
                i += 1;
            }
            if i + len > packet.len() {
                break;
            }
            i += len;
            if len > 0 {
                blocks.push(packet[start..i].to_vec());
            }
        }
    }
    Ok(blocks)
}

fn sample_payloads(
    format: TrackFormat,
    raw: &[u8],
    cdp: &mut CdpState,
) -> Result<Vec<(Vec<u8>, Option<u8>)>, String> {
    if format == TrackFormat::Text {
        return Ok(vec![(text_sample(raw)?, None)]);
    }
    let mut out = Vec::new();
    for atom in atoms(raw)? {
        if format == TrackFormat::Cea608 && (atom.name == *b"cdat" || atom.name == *b"cdt2") {
            if atom.body.len() % 2 != 0 {
                return Err("odd CEA-608 pair length".into());
            }
            out.push((
                atom.body.to_vec(),
                Some(if atom.name == *b"cdat" { 1 } else { 2 }),
            ));
        } else if format == TrackFormat::Cea708 && (atom.name == *b"ccdp" || atom.name == *b"cdat")
        {
            out.extend(
                cdp_blocks(atom.body, cdp)?
                    .into_iter()
                    .map(|bytes| (bytes, None)),
            );
        }
    }
    Ok(out)
}

/// Read supported caption tracks from a complete MP4 or MOV file.
pub fn extract_caption_tracks(data: &[u8]) -> Result<Vec<TrackSample>, String> {
    let top = atoms(data)?;
    let Some(moov) = top.iter().find(|a| a.name == *b"moov").map(|a| a.body) else {
        return Ok(Vec::new());
    };
    let movie_scale = if let Some(mvhd) = child(moov, b"mvhd")? {
        let pos = if mvhd.first() == Some(&1) { 20 } else { 12 };
        let scale = be32(mvhd.get(pos..).ok_or("short movie header")?).ok_or("movie timescale")?;
        if scale == 0 {
            return Err("zero movie timescale".into());
        }
        Some(scale)
    } else {
        None
    };
    let mut result = Vec::new();
    for track in atoms(moov)?.into_iter().filter(|a| a.name == *b"trak") {
        let edits = edit_list(track.body)?;
        if !edits.is_empty() && movie_scale.is_none() {
            return Err("edit list needs movie timescale".into());
        }
        let mdia = required(track.body, b"mdia")?;
        let mdhd = required(mdia, b"mdhd")?;
        let scale_pos = if mdhd.first() == Some(&1) { 20 } else { 12 };
        let scale =
            be32(mdhd.get(scale_pos..).ok_or("short media header")?).ok_or("media timescale")?;
        if scale == 0 {
            return Err("zero media timescale".into());
        }
        let stbl = required(required(mdia, b"minf")?, b"stbl")?;
        let stsd = full(required(stbl, b"stsd")?)?;
        let entry_count = be32(stsd).ok_or("sample description count")?;
        if entry_count == 0 {
            continue;
        }
        let entry = atoms(stsd.get(4..).ok_or("sample descriptions")?)?
            .into_iter()
            .next()
            .ok_or("missing sample entry")?;
        let format = match &entry.name {
            b"c608" => TrackFormat::Cea608,
            b"c708" => TrackFormat::Cea708,
            b"tx3g" | b"text" => TrackFormat::Text,
            _ => {
                if let Some(handler) = child(mdia, b"hdlr")? {
                    if handler
                        .get(8..12)
                        .is_some_and(|name| matches!(name, b"clcp" | b"text" | b"sbtl" | b"subt"))
                    {
                        return Err(format!(
                            "unsupported caption sample format {}",
                            String::from_utf8_lossy(&entry.name)
                        ));
                    }
                }
                continue;
            }
        };
        let timing = pairs(full(required(stbl, b"stts")?)?)?;
        let sizes = full(required(stbl, b"stsz")?)?;
        let fixed = be32(sizes).ok_or("sample size")?;
        let count = be32(sizes.get(4..).ok_or("sample count")?).ok_or("sample count")? as usize;
        if count > data.len() {
            return Err("implausible sample count".into());
        }
        let mut sample_sizes = Vec::with_capacity(count);
        for i in 0..count {
            sample_sizes.push(if fixed != 0 {
                fixed
            } else {
                be32(sizes.get(8 + i * 4..).ok_or("short sample sizes")?).ok_or("sample size")?
            });
        }
        let stsc = full(required(stbl, b"stsc")?)?;
        let n = be32(stsc).ok_or("chunk map count")? as usize;
        if stsc.len() != 4 + n * 12 {
            return Err("invalid chunk map".into());
        }
        let chunks = if let Some(body) = child(stbl, b"co64")? {
            let body = full(body)?;
            let n = be32(body).ok_or("chunk count")? as usize;
            if body.len() != 4 + n * 8 {
                return Err("invalid chunk offsets".into());
            }
            (0..n)
                .map(|i| be64(&body[4 + i * 8..]).unwrap_or(0))
                .collect::<Vec<_>>()
        } else {
            let body = full(required(stbl, b"stco")?)?;
            let n = be32(body).ok_or("chunk count")? as usize;
            if body.len() != 4 + n * 4 {
                return Err("invalid chunk offsets".into());
            }
            (0..n)
                .map(|i| u64::from(be32(&body[4 + i * 4..]).unwrap_or(0)))
                .collect::<Vec<_>>()
        };
        let mut offsets = Vec::with_capacity(count);
        let mut index = 0usize;
        for (chunk_index, start) in chunks.iter().enumerate() {
            let map = (0..n)
                .filter(|i| be32(&stsc[4 + i * 12..]).unwrap_or(0) as usize <= chunk_index + 1)
                .last()
                .ok_or("unmapped chunk")?;
            let per_chunk = be32(&stsc[8 + map * 12..]).ok_or("chunk sample count")? as usize;
            let description = be32(&stsc[12 + map * 12..]).ok_or("description index")?;
            if description != 1 {
                return Err("multiple sample descriptions are unsupported".into());
            }
            let mut at = *start;
            for _ in 0..per_chunk {
                if index >= count {
                    break;
                }
                offsets.push(at);
                at = at
                    .checked_add(u64::from(sample_sizes[index]))
                    .ok_or("chunk offset overflow")?;
                index += 1;
            }
        }
        if offsets.len() != count {
            return Err("incomplete chunk map".into());
        }
        let mut durations = Vec::with_capacity(count);
        for (run, duration) in timing {
            if run as usize > count - durations.len() {
                return Err("invalid timing run".into());
            }
            durations.extend(std::iter::repeat(duration).take(run as usize));
        }
        if durations.len() != count {
            return Err("incomplete timing table".into());
        }
        let mut composition = vec![0i64; count];
        if let Some(body) = child(stbl, b"ctts")? {
            let version = body.first().copied().ok_or("composition version")?;
            let mut i = 0usize;
            for (run, offset) in pairs(full(body)?)? {
                for _ in 0..run {
                    if i >= count {
                        return Err("invalid composition run".into());
                    }
                    composition[i] = if version == 1 {
                        i64::from(offset as i32)
                    } else {
                        i64::from(offset)
                    };
                    i += 1;
                }
            }
            if i != count {
                return Err("incomplete composition table".into());
            }
        }
        let mut decode_time = 0i128;
        let mut cdp = CdpState::default();
        for i in 0..count {
            let start = usize::try_from(offsets[i]).map_err(|_| "sample offset too large")?;
            let end = start
                .checked_add(sample_sizes[i] as usize)
                .ok_or("sample extent overflow")?;
            let raw = data.get(start..end).ok_or("sample lies outside media")?;
            let presentation = decode_time + i128::from(composition[i]);
            let at_ms = if edits.is_empty() {
                ms(presentation, scale)
            } else {
                let movie_scale = movie_scale.ok_or("movie timescale")?;
                let Some(edit) = edits.iter().find(|edit| {
                    let relative = presentation - edit.media_start;
                    relative >= 0
                        && relative.saturating_mul(i128::from(movie_scale))
                            < edit.movie_duration.saturating_mul(i128::from(scale))
                }) else {
                    decode_time += i128::from(durations[i]);
                    continue;
                };
                let position = edit.movie_start
                    + (presentation - edit.media_start) * i128::from(movie_scale)
                        / i128::from(scale);
                ms(position, movie_scale)
            };
            let duration_ms = ms(i128::from(durations[i]), scale);
            for (bytes, field) in sample_payloads(format, raw, &mut cdp)? {
                if !bytes.is_empty() {
                    if format == TrackFormat::Cea608 {
                        let count = bytes.len() / 2;
                        for (pair_index, pair) in bytes.chunks_exact(2).enumerate() {
                            let offset = (u128::from(duration_ms) * pair_index as u128
                                / count as u128) as u64;
                            result.push(TrackSample {
                                format,
                                at_ms: at_ms.saturating_add(offset),
                                duration_ms,
                                service: None,
                                field,
                                bytes: pair.to_vec(),
                            });
                        }
                        continue;
                    }
                    let service = if format == TrackFormat::Cea708 {
                        let s = bytes[0] >> 5;
                        if s == 7 {
                            bytes.get(1).map(|b| b & 0x3f)
                        } else {
                            Some(s)
                        }
                    } else {
                        None
                    };
                    result.push(TrackSample {
                        format,
                        at_ms,
                        duration_ms,
                        service,
                        field,
                        bytes,
                    });
                }
            }
            decode_time += i128::from(durations[i]);
        }
    }
    result.sort_by_key(|sample| sample.at_ms);
    Ok(result)
}
