// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Replace selected audio blocks in their original clusters. Preserve the
//! segment clock, track identities, chapters, attachments and all other
//! elementary streams. Rebuild the byte offsets used for seeking.
use super::*;
use disc_library::audio_codecs::PcmTrack;

const SEGMENT: u32 = 0x18538067;
const CLUSTER: u32 = 0x1f43b675;
const TRACKS: u32 = 0x1654ae6b;
const INFO: u32 = 0x1549a966;
const CUES: u32 = 0x1c53bb6b;
const SEEK: u32 = 0x114d9b74;

struct Audio {
    pcm: PcmTrack,
    ends: std::vec::IntoIter<usize>,
    offset: usize,
}

// Codec access-unit sample counts from their container/codec specifications:
// ISO/IEC 14496-3 (AAC-LC 1024), ATSC A/52 (AC-3 1536), ISO/IEC 11172-3 / 13818-3
// (MPEG Layer I 384, Layer II 1152, Layer III 1152/576), and RFC 9639 (FLAC block sizes).
fn packet_frames(track: &MkvDemuxTrack, p: &[u8]) -> Option<usize> {
    match track.codec_id.as_str() {
        "A_AAC" | "A_AAC/MPEG4/LC" | "A_AAC/MPEG2/LC" => Some(1024),
        "A_AC3" => Some(1536),
        "A_MPEG/L1" => Some(384),
        "A_MPEG/L2" => Some(1152),
        "A_MPEG/L3" => Some(if p.get(1)? & 0x18 == 0x18 { 1152 } else { 576 }),
        "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_PCM/FLOAT/IEEE" => p
            .len()
            .checked_div(usize::from(track.channels) * usize::from(track.bit_depth.div_ceil(8))),
        "A_ALAC" => {
            let n = if p.get(2)? & 0x10 != 0 {
                (u64::from_be_bytes(p.get(..8)?.try_into().ok()?) >> 9) as u32
            } else {
                u32::from_be_bytes(track.codec_private.get(..4)?.try_into().ok()?)
            };
            Some(n as usize)
        }
        "A_FLAC" => {
            let at = 4 + p.get(4)?.leading_ones().max(1) as usize;
            match p.get(2)? >> 4 {
                1 => Some(192),
                code @ 2..=5 => Some(576 << (code - 2)),
                6 => Some(1 + usize::from(*p.get(at)?)),
                7 => Some(1 + usize::from(u16::from_be_bytes(p.get(at..at + 2)?.try_into().ok()?))),
                code @ 8..=15 => Some(256 << (code - 8)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn layout(
    source: &Path,
    meta: &MkvMetadata,
    planes: BTreeMap<u64, PcmTrack>,
    cancelled: &impl Fn() -> bool,
) -> R<BTreeMap<u64, Audio>> {
    let mut blocks = BTreeMap::<u64, Vec<(u64, Option<usize>)>>::new();
    stream_mkv_blocks(source, |_, b| {
        if cancelled() {
            return Err("Soundtrack edit cancelled".into());
        }
        if planes.contains_key(&b.track_number) {
            let track = meta
                .tracks
                .iter()
                .find(|t| t.track_number == b.track_number && t.track_type == 2)
                .ok_or("Missing Matroska audio track")?;
            let count = b
                .frames
                .iter()
                .try_fold(0usize, |n, p| n.checked_add(packet_frames(track, p)?));
            blocks
                .entry(b.track_number)
                .or_default()
                .push((b.pts_ms, count));
        }
        Ok(true)
    })?;
    let mut audio = BTreeMap::new();
    for (id, pcm) in planes {
        let times = blocks.remove(&id).ok_or("Missing Matroska audio blocks")?;
        let total = pcm.frames();
        if pcm.channels == 0 || total == 0 || total * pcm.channels != pcm.samples.len() {
            return Err("Invalid Matroska PCM".into());
        }
        let mut ends = Vec::with_capacity(times.len());
        let exact = times.iter().try_fold(0usize, |n, t| n.checked_add(t.1?)) == Some(total);
        let mut pos = 0;
        for i in 0..times.len() - 1 {
            // Variable-size codecs with decoder preroll use absolute stream
            // time. Never accumulate an error by rounding packet intervals.
            pos = if exact {
                pos + times[i].1.unwrap()
            } else {
                let elapsed = times[i + 1]
                    .0
                    .checked_sub(times[0].0)
                    .ok_or("Invalid audio timestamp")?;
                usize::try_from((u128::from(elapsed) * u128::from(pcm.sample_rate) + 500) / 1000)
                    .map_err(|_| "Matroska clock overflow")?
            };
            if pos > total || ends.last().is_some_and(|&end| pos < end) {
                return Err("Audio packet times disagree with decoded duration".into());
            }
            ends.push(pos);
        }
        ends.push(total);
        audio.insert(
            id,
            Audio {
                pcm,
                ends: ends.into_iter(),
                offset: 0,
            },
        );
    }
    Ok(audio)
}

fn children<'a>(body: &'a [u8], mut visit: impl FnMut(u32, &'a [u8], &'a [u8]) -> R<()>) -> R<()> {
    let mut pos = 0;
    while pos < body.len() {
        let (id, p) = read_vint_id(body, pos).ok_or("Invalid Matroska element")?;
        let (size, start) = read_vint_size(body, p).ok_or("Invalid Matroska size")?;
        let end = start
            .checked_add(
                usize::try_from(size.ok_or("Unknown nested element size")?)
                    .map_err(|_| "Matroska size overflow")?,
            )
            .filter(|&n| n <= body.len())
            .ok_or("Truncated Matroska element")?;
        visit(id, &body[start..end], &body[pos..end])?;
        pos = end;
    }
    Ok(())
}

fn tracks(data: &[u8], audio: &BTreeMap<u64, Audio>) -> R<Vec<u8>> {
    let mut out = Vec::new();
    children(data, |id, body, raw| {
        if id == 0xbf {
            return Ok(());
        } // CRC covers the old bytes.
        if id == 0xae {
            let mut number = 0;
            children(body, |k, v, _| {
                if k == 0xd7 {
                    number = read_be_uint(v);
                }
                Ok(())
            })?;
            if let Some(sound) = audio.get(&number) {
                let mut entry = Vec::new();
                children(body, |k, _, old| {
                    // Codec, initialization data, delay, preroll, content
                    // encodings and frame-duration hints belong to the old codec.
                    if !matches!(
                        k,
                        0x86 | 0x63a2
                            | 0x56aa
                            | 0x56bb
                            | 0x6d80
                            | 0x23e383
                            | 0xe1
                            | 0xbf
                            | 0x258688
                    ) {
                        entry.extend_from_slice(old);
                    }
                    Ok(())
                })?;
                entry.extend(elem_str(0x86, "A_PCM/FLOAT/IEEE"));
                let mut fmt = elem_f64(0xb5, f64::from(sound.pcm.sample_rate));
                fmt.extend(elem_uint(0x9f, sound.pcm.channels as u64));
                fmt.extend(elem_uint(0x6264, 32));
                entry.extend(elem_bytes(0xe1, &fmt));
                out.extend(elem_bytes(id, &entry));
                return Ok(());
            }
        }
        out.extend_from_slice(raw);
        Ok(())
    })?;
    Ok(elem_bytes(TRACKS, &out))
}

fn seek_head(offsets: [u64; 3]) -> Vec<u8> {
    let mut head = Vec::new();
    for (id, offset) in [INFO, TRACKS, CUES].into_iter().zip(offsets) {
        let mut target = elem_bytes(0x53ab, &id.to_be_bytes());
        target.extend(elem_bytes(0x53ac, &offset.to_be_bytes()));
        head.extend(elem_bytes(0x4dbb, &target));
    }
    elem_bytes(SEEK, &head)
}

fn cluster(
    bytes: &[u8],
    audio: &mut BTreeMap<u64, Audio>,
    cues: &mut Vec<u8>,
    cluster_pos: u64,
    cue_track: u64,
    cancelled: &impl Fn() -> bool,
) -> R<Vec<u8>> {
    let mut base = None;
    let mut indexed = false;
    let mut out = Vec::new();
    children(bytes, |id, data, raw| {
        if cancelled() {
            return Err("Soundtrack edit cancelled".into());
        }
        match id {
            0xe7 => base = Some(read_be_uint(data)),
            0xbf | 0xa7 | 0xab => return Ok(()), // stale CRC, Position and PrevSize
            0xa3 | 0xa0 => {
                let mut block = data;
                let mut dependent = false;
                if id == 0xa0 {
                    let mut payload = None;
                    children(data, |k, v, _| {
                        if k == 0xa1 {
                            payload = Some(v);
                        }
                        if k == 0xfb {
                            dependent = true;
                        }
                        Ok(())
                    })?;
                    block = payload.ok_or("Missing Matroska block")?;
                }
                let (number, rel, flags, _) =
                    parse_block_frames(block).ok_or("Invalid Matroska block")?;
                if number == cue_track
                    && !indexed
                    && (id == 0xa0 && !dependent || id == 0xa3 && flags & 0x80 != 0)
                {
                    let time = base
                        .ok_or("Missing cluster clock")?
                        .saturating_add_signed(i64::from(rel));
                    let mut pos = elem_uint(0xf7, number);
                    pos.extend(elem_uint(0xf1, cluster_pos));
                    pos.extend(elem_uint(0xf0, out.len() as u64));
                    let mut cue = elem_uint(0xb3, time);
                    cue.extend(elem_bytes(0xb7, &pos));
                    cues.extend(elem_bytes(0xbb, &cue));
                    indexed = true;
                }
                if let Some(sound) = audio.get_mut(&number) {
                    let end = sound.ends.next().ok_or("Extra Matroska block")? * sound.pcm.channels;
                    let samples = &sound.pcm.samples[sound.offset..end];
                    if !samples.is_empty() {
                        let pcm: Vec<_> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
                        out.extend(build_simple_block(number, rel, true, &pcm));
                    }
                    sound.offset = end;
                    return Ok(());
                }
            }
            _ => {}
        }
        out.extend_from_slice(raw);
        Ok(())
    })?;
    Ok(out)
}

fn element(file: &mut File, pos: u64, limit: u64) -> R<(u32, u64, u64)> {
    let (id, p) = read_vint_id_file(file, pos, limit)?.ok_or("Missing Matroska element ID")?;
    let (size, start) =
        read_vint_size_file(file, p, limit)?.ok_or("Missing Matroska element size")?;
    let end = match size {
        Some(n) => start
            .checked_add(n)
            .filter(|&v| v <= limit)
            .ok_or("Truncated Matroska payload")?,
        None if id == SEGMENT => limit,
        None if id == CLUSTER => {
            let mut next = start;
            while next < limit {
                let (child, p) =
                    read_vint_id_file(file, next, limit)?.ok_or("Truncated cluster")?;
                if terminates_unknown_cluster(child) {
                    break;
                }
                let (size, from) =
                    read_vint_size_file(file, p, limit)?.ok_or("Missing cluster element size")?;
                next = from
                    .checked_add(size.ok_or("Unknown block size")?)
                    .filter(|&v| v <= limit)
                    .ok_or("Truncated block")?;
            }
            next
        }
        None => return Err("Unknown Matroska element size".into()),
    };
    Ok((id, start, end))
}

/// Replace the given physical track numbers and leave other tracks encoded.
pub fn write(
    source: &Path,
    path: &Path,
    meta: &MkvMetadata,
    planes: BTreeMap<u64, PcmTrack>,
    cancelled: impl Fn() -> bool,
) -> R<()> {
    let mut audio = layout(source, meta, planes, &cancelled)?;
    let cue_track = meta
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .map(|t| t.track_number)
        .or_else(|| audio.keys().next().copied())
        .ok_or("No Matroska playback track")?;
    let io = |e: std::io::Error| e.to_string();
    let mut input = File::open(source).map_err(io)?;
    let mut file = File::create_new(path).map_err(io)?;
    let len = input.metadata().map_err(io)?.len();
    let (header, start, mut pos) = element(&mut input, 0, len)?;
    if header != 0x1a45dfa3 {
        return Err("Missing EBML header".into());
    }
    let mut bytes = Vec::new();
    let mut lease = disc_library::memory_budget::BudgetLease::empty();
    input.seek(SeekFrom::Start(start)).map_err(io)?;
    read_file_exact_into(
        &mut input,
        usize::try_from(pos - start).map_err(|_| "Header overflow")?,
        &mut bytes,
        &mut lease,
    )?;
    let mut ebml = Vec::new();
    children(&bytes, |k, _, raw| {
        match k {
            0x4282 => ebml.extend(elem_str(k, "matroska")),
            0xbf => {}
            _ => ebml.extend_from_slice(raw),
        }
        Ok(())
    })?;
    file.write_all(&elem_bytes(header, &ebml)).map_err(io)?;
    while pos < len {
        let (id, from, end) = element(&mut input, pos, len)?;
        if id == 0xec {
            pos = end;
            continue;
        }
        if id != SEGMENT || end != len {
            return Err("Expected a single Matroska segment".into());
        }
        pos = from;
        break;
    }
    file.write_all(&SEGMENT.to_be_bytes()).map_err(io)?;
    file.write_all(&[1, 255, 255, 255, 255, 255, 255, 255])
        .map_err(io)?;
    let base = file.stream_position().map_err(io)?;
    let mut offsets = [0; 3];
    file.write_all(&seek_head(offsets)).map_err(io)?;
    let mut cues = Vec::new();
    while pos < len {
        if cancelled() {
            return Err("Soundtrack edit cancelled".into());
        }
        let (id, start, end) = element(&mut input, pos, len)?;
        let location = file.stream_position().map_err(io)? - base;
        match id {
            SEEK | CUES | 0xbf => {} // previous index and segment CRC are obsolete
            TRACKS | CLUSTER => {
                input.seek(SeekFrom::Start(start)).map_err(io)?;
                read_file_exact_into(
                    &mut input,
                    usize::try_from(end - start).map_err(|_| "Cluster overflow")?,
                    &mut bytes,
                    &mut lease,
                )?;
                if id == TRACKS {
                    offsets[1] = location;
                    file.write_all(&tracks(&bytes, &audio)?).map_err(io)?;
                } else {
                    let body = cluster(
                        &bytes, &mut audio, &mut cues, location, cue_track, &cancelled,
                    )?;
                    let mut head = Vec::new();
                    write_ebml_id(&mut head, CLUSTER);
                    write_ebml_vint_size(&mut head, body.len() as u64);
                    file.write_all(&head)
                        .and_then(|_| file.write_all(&body))
                        .map_err(io)?;
                }
            }
            _ => {
                if id == INFO {
                    offsets[0] = location;
                }
                input.seek(SeekFrom::Start(pos)).map_err(io)?;
                let n = std::io::copy(&mut (&mut input).take(end - pos), &mut file).map_err(io)?;
                if n != end - pos {
                    return Err("Truncated Matroska metadata".into());
                }
            }
        }
        pos = end;
    }
    if offsets[..2].contains(&0)
        || audio
            .values()
            .any(|s| s.offset != s.pcm.samples.len() || s.ends.len() != 0)
    {
        return Err("Incomplete Matroska soundtrack".into());
    }
    offsets[2] = file.stream_position().map_err(io)? - base;
    file.write_all(&elem_bytes(CUES, &cues)).map_err(io)?;
    let size = file.stream_position().map_err(io)? - base;
    // RFC 8794 (EBML): an 8-octet VINT encodes payload lengths up to 2^56 - 2
    // (0x00ff_ffff_ffff_fffe); 0x00ff_ffff_ffff_ffff is reserved for unknown size.
    if size >= 0x00ff_ffff_ffff_ffff {
        return Err("Matroska segment length overflow".into());
    }
    file.seek(SeekFrom::Start(base - 8)).map_err(io)?;
    file.write_all(&(size | 0x0100_0000_0000_0000).to_be_bytes())
        .map_err(io)?;
    file.write_all(&seek_head(offsets)).map_err(io)
}
