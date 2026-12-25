//! MP4-family audio: reading an MP4 audio track in process, and writing the
//! M4A outputs this operation produces.
//!
//! A reader walks the box tree of one MP4 file, picks the primary sound
//! track - the English main track when the file declares one - and hands
//! back its codec configuration and raw sample bytes; the AAC-LC and Apple
//! lossless decoders in [`super::aac_lc`] and [`super::audio_codecs::alac`]
//! turn those bytes into PCM. A writer builds a complete faststart MP4 -
//! `ftyp`, `moov`, `mdat` - around one encoded track, with the playback tags
//! in the file's own item list. No external program runs at any point.

use super::aac::{AacEncoder, AacPcmStream};
use super::aac_lc;
use super::audio_codecs::{alac, resample_f32, PcmTrack};
use super::stream::R;
use super::tags::TrackTags;

/// The codec an M4A output carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum M4aCodec {
    /// AAC-LC in an `mp4a` sample entry with an `esds` configuration.
    Aac,
    /// Apple lossless in an `alac` sample entry with its magic cookie.
    Alac,
}

/// The audio of one MP4 file: the codec configuration and the raw sample
/// bytes in presentation order.
pub struct Mp4Audio {
    /// The sample entry four character code, as text: `mp4a`, `alac`, ...
    pub codec: String,
    pub channels: usize,
    pub sample_rate: u32,
    /// The bit depth the container declares, when it declares one.
    pub bit_depth: u8,
    /// The raw AudioSpecificConfig of an AAC track, empty otherwise.
    pub audio_specific_config: Vec<u8>,
    /// The 24-byte ALACSpecificConfig of an ALAC track, empty otherwise.
    pub alac_cookie: Vec<u8>,
    /// One entry per sample: the raw codec bytes of that sample.
    pub samples: Vec<Vec<u8>>,
}

/// One encoded track on its way into an M4A file.
struct EncodedTrack {
    /// The completed `stsd` box carrying the sample entry.
    stsd: Vec<u8>,
    /// One `stts` run per sample: the sample count and its duration.
    durations: Vec<(u32, u32)>,
    /// The media timescale the durations are counted in.
    timescale: u32,
    /// The media duration in timescale ticks.
    media_duration: u64,
    /// The byte length of every sample, in presentation order.
    sizes: Vec<u32>,
    /// The raw sample payloads, concatenated in presentation order.
    payload: Vec<u8>,
}

/// The sample rates AAC-LC defines, in frequency-index order.
const AAC_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
    8_000, 7_350,
];

/// The bitrate an M4A output takes when the request names none.
fn default_bitrate_kbps(channels: usize) -> u32 {
    match channels {
        1 => 128,
        6 => 384,
        _ => 192,
    }
}

// ---------------------------------------------------------------------------
// Box walking
// ---------------------------------------------------------------------------

/// The boxes inside one byte range, as a code and the range of each body.
///
/// A body range excludes the eight-byte size-and-code header, matching the
/// way every reader in this module addresses a box.
fn boxes(data: &[u8]) -> Vec<([u8; 4], (usize, usize))> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let mut fourcc = [0u8; 4];
        fourcc.copy_from_slice(&data[pos + 4..pos + 8]);
        let (start, end) = if size == 1 {
            if pos + 16 > data.len() {
                break;
            }
            let large = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]);
            match usize::try_from(large).ok().and_then(|len| pos.checked_add(len)) {
                Some(end) => (pos + 16, end),
                None => break,
            }
        } else if size == 0 {
            (pos + 8, data.len())
        } else {
            match pos.checked_add(size) {
                Some(end) => (pos + 8, end),
                None => break,
            }
        };
        if end < start || end > data.len() {
            break;
        }
        out.push((fourcc, (start, end)));
        if size == 0 {
            break;
        }
        pos = end;
    }
    out
}

/// The first box with one code inside a byte range, as its body.
fn find_box<'a>(data: &'a [u8], fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(data)
        .into_iter()
        .find(|(code, _)| code == fourcc)
        .map(|(_, (start, end))| &data[start..end])
}

/// The first box with one code among the children of a sample entry.
///
/// An audio sample entry carries twenty-eight bytes of its own before its
/// children begin, so the children are read from that point.
fn find_child_box<'a>(body: &'a [u8], offset: usize, fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    let rest = body.get(offset..)?;
    find_box(rest, fourcc)
}

/// Read one descriptor's expandable length within its enclosing descriptor.
fn descriptor(data: &[u8], tag: u8) -> Option<&[u8]> {
    let (&actual, data) = data.split_first()?;
    if actual != tag {
        return None;
    }
    let mut length = 0usize;
    for (i, &byte) in data.iter().take(4).enumerate() {
        length = (length << 7) | usize::from(byte & 0x7f);
        if byte & 0x80 == 0 {
            return data.get(i + 1..i + 1 + length);
        }
    }
    None
}

/// The DecoderConfigDescriptor of one `esds` box, following the optional
/// ES_DescrambleDescriptor wrapper.
fn esds_decoder_config(esds: &[u8]) -> Option<&[u8]> {
    let body = esds.get(4..)?;
    let decoder = if body.first() == Some(&3) {
        let stream = descriptor(body, 3)?;
        let flags = *stream.get(2)?;
        let mut pos = 3;
        if flags & 0x80 != 0 {
            pos += 2;
        }
        if flags & 0x40 != 0 {
            pos += 1 + usize::from(*stream.get(pos)?);
        }
        if flags & 0x20 != 0 {
            pos += 2;
        }
        stream.get(pos..)?
    } else {
        body
    };
    if decoder.first() == Some(&4) {
        descriptor(decoder, 4)
    } else {
        Some(decoder)
    }
}

/// The raw AudioSpecificConfig of one `esds` box: the DecoderSpecificInfo
/// payload of the decoder configuration.
fn esds_audio_specific_config(esds: &[u8]) -> Option<Vec<u8>> {
    let decoder = esds_decoder_config(esds)?;
    let specific = if decoder.len() >= 13 && decoder.get(13) == Some(&5) {
        &decoder[13..]
    } else {
        decoder
    };
    descriptor(specific, 5).map(|dsi| dsi.to_vec())
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

/// One parsed sound track of an MP4 file, before its samples are decoded.
struct ParsedSoundTrack {
    codec: String,
    channels: usize,
    sample_rate: u32,
    bit_depth: u8,
    language: [u8; 3],
    audio_specific_config: Vec<u8>,
    alac_cookie: Vec<u8>,
    samples: Vec<Vec<u8>>,
}

/// Read the audio of one MP4-family file into its codec configuration and
/// raw sample bytes.
///
/// The primary audio track is the one read: the English main track when the
/// file declares one, ahead of commentary and secondary-language tracks
/// whatever order the file lists them in. A file with no sound track, a
/// truncated sample table, or a sample pointing past the end of the file is
/// reported with its reason.
pub fn read_mp4_audio(bytes: &[u8]) -> R<Mp4Audio> {
    let moov = find_box(bytes, b"moov").ok_or("MP4 file carries no moov box")?;
    let mut parsed: Vec<ParsedSoundTrack> = Vec::new();
    for (code, (start, end)) in boxes(moov) {
        if code != *b"trak" {
            continue;
        }
        if let Some(track) = parse_sound_track(&moov[start..end], bytes)? {
            parsed.push(track);
        }
    }
    if parsed.is_empty() {
        return Err("MP4 file carries no sound track".into());
    }
    super::audio_codecs::order_english_first(
        &mut parsed,
        |track| track.language,
        |track| track.channels,
        |_| "",
    );
    let track = parsed.remove(0);
    Ok(Mp4Audio {
        codec: track.codec,
        channels: track.channels,
        sample_rate: track.sample_rate,
        bit_depth: track.bit_depth,
        audio_specific_config: track.audio_specific_config,
        alac_cookie: track.alac_cookie,
        samples: track.samples,
    })
}

/// Parse one `trak` box into a sound track, or `None` when the track is not
/// a sound track.
fn parse_sound_track(trak: &[u8], file: &[u8]) -> R<Option<ParsedSoundTrack>> {
    let mdia = match find_box(trak, b"mdia") {
        Some(mdia) => mdia,
        None => return Ok(None),
    };
    let hdlr = match find_box(mdia, b"hdlr") {
        Some(hdlr) if hdlr.len() >= 12 => hdlr,
        _ => return Ok(None),
    };
    if &hdlr[8..12] != b"soun" {
        return Ok(None);
    }
    let language = match find_box(mdia, b"mdhd") {
        Some(mdhd) => mdhd_language(mdhd),
        None => *b"und",
    };
    let minf = find_box(mdia, b"minf").ok_or("Sound track carries no minf box")?;
    let stbl = find_box(minf, b"stbl").ok_or("Sound track carries no stbl box")?;
    let stsd = find_box(stbl, b"stsd").ok_or("Sound track carries no stsd box")?;
    let stsd_body = stsd.get(8..).ok_or("stsd box is truncated")?;
    let entry = boxes(stsd_body)
        .into_iter()
        .next()
        .ok_or("stsd box declares no sample entry")?;
    let (code, (entry_start, entry_end)) = entry;
    // The entry range is relative to the position after the stsd version,
    // flags and entry count, so the entry body sits eight bytes deeper.
    let entry_body = stsd
        .get(8 + entry_start..8 + entry_end)
        .ok_or("stsd sample entry is truncated")?;
    let codec = String::from_utf8_lossy(&code).into_owned();

    let mut channels = 0usize;
    let mut sample_rate = 0u32;
    let mut bit_depth = 0u8;
    let mut audio_specific_config: Vec<u8> = Vec::new();
    let mut alac_cookie: Vec<u8> = Vec::new();
    match &code {
        b"mp4a" => {
            if entry_body.len() < 36 {
                return Err("mp4a sample entry is truncated".into());
            }
            channels = usize::from(u16::from_be_bytes([entry_body[16], entry_body[17]]));
            sample_rate = u32::from(u16::from_be_bytes([entry_body[24], entry_body[25]]));
            bit_depth = 16;
            if let Some(esds) = find_child_box(entry_body, 28, b"esds") {
                if let Some(asc) = esds_audio_specific_config(esds) {
                    audio_specific_config = asc;
                }
            }
        }
        b"alac" => {
            if entry_body.len() < 28 {
                return Err("alac sample entry is truncated".into());
            }
            let cookie = if let Some(child) = find_child_box(entry_body, 28, b"alac") {
                if child.len() >= 28 {
                    child[child.len() - 24..].to_vec()
                } else if child.len() >= 24 {
                    child[..24].to_vec()
                } else {
                    return Err("alac magic cookie is truncated".into());
                }
            } else if entry_body.len() >= 32 {
                entry_body[8..32].to_vec()
            } else {
                return Err("alac magic cookie is missing".into());
            };
            alac_cookie = cookie;
            channels = usize::from(alac_cookie[9]);
            sample_rate = u32::from_be_bytes([
                alac_cookie[20],
                alac_cookie[21],
                alac_cookie[22],
                alac_cookie[23],
            ]);
            bit_depth = alac_cookie[5];
        }
        _ => {}
    }

    let mut stsc_entries: Vec<(u32, u32)> = Vec::new();
    if let Some(stsc) = find_box(stbl, b"stsc") {
        let count = u32::from_be_bytes([stsc[4], stsc[5], stsc[6], stsc[7]]) as usize;
        for i in 0..count {
            let at = 8 + i * 12;
            if at + 12 > stsc.len() {
                break;
            }
            let first_chunk =
                u32::from_be_bytes([stsc[at], stsc[at + 1], stsc[at + 2], stsc[at + 3]]);
            let samples_per_chunk =
                u32::from_be_bytes([stsc[at + 4], stsc[at + 5], stsc[at + 6], stsc[at + 7]]);
            stsc_entries.push((first_chunk, samples_per_chunk));
        }
    }
    let mut sizes: Vec<u32> = Vec::new();
    if let Some(stsz) = find_box(stbl, b"stsz") {
        if stsz.len() < 12 {
            return Err("stsz box is truncated".into());
        }
        let uniform = u32::from_be_bytes([stsz[4], stsz[5], stsz[6], stsz[7]]);
        let count = u32::from_be_bytes([stsz[8], stsz[9], stsz[10], stsz[11]]) as usize;
        if uniform > 0 {
            sizes = vec![uniform; count];
        } else {
            for i in 0..count {
                let at = 12 + i * 4;
                if at + 4 > stsz.len() {
                    break;
                }
                sizes.push(u32::from_be_bytes([
                    stsz[at],
                    stsz[at + 1],
                    stsz[at + 2],
                    stsz[at + 3],
                ]));
            }
        }
    }
    let mut chunk_offsets: Vec<u64> = Vec::new();
    if let Some(stco) = find_box(stbl, b"stco") {
        let count = u32::from_be_bytes([stco[4], stco[5], stco[6], stco[7]]) as usize;
        for i in 0..count {
            let at = 8 + i * 4;
            if at + 4 > stco.len() {
                break;
            }
            chunk_offsets.push(u64::from(u32::from_be_bytes([
                stco[at],
                stco[at + 1],
                stco[at + 2],
                stco[at + 3],
            ])));
        }
    } else if let Some(co64) = find_box(stbl, b"co64") {
        let count = u32::from_be_bytes([co64[4], co64[5], co64[6], co64[7]]) as usize;
        for i in 0..count {
            let at = 8 + i * 8;
            if at + 8 > co64.len() {
                break;
            }
            chunk_offsets.push(u64::from_be_bytes([
                co64[at],
                co64[at + 1],
                co64[at + 2],
                co64[at + 3],
                co64[at + 4],
                co64[at + 5],
                co64[at + 6],
                co64[at + 7],
            ]));
        }
    }

    let offsets = sample_offsets(&stsc_entries, &chunk_offsets, &sizes);
    if offsets.len() != sizes.len() || offsets.is_empty() {
        return Err("Sound track sample table is inconsistent".into());
    }
    let mut samples = Vec::with_capacity(sizes.len());
    for (index, &offset) in offsets.iter().enumerate() {
        let size = sizes[index] as usize;
        let end = offset
            .checked_add(size as u64)
            .filter(|end| *end <= file.len() as u64)
            .ok_or("Sound track sample points past the end of the file")?;
        samples.push(file[offset as usize..end as usize].to_vec());
    }
    Ok(Some(ParsedSoundTrack {
        codec,
        channels,
        sample_rate,
        bit_depth,
        language,
        audio_specific_config,
        alac_cookie,
        samples,
    }))
}

/// The three-letter language the media header declares, defaulting to
/// undetermined when the track carries no `mdhd` box.
fn mdhd_language(mdhd: &[u8]) -> [u8; 3] {
    let version = *mdhd.first().unwrap_or(&0);
    // The language field sits after the version, flags, creation and
    // modification times, the timescale and the duration; a version 1 media
    // header stores 64-bit times, which moves the field twelve bytes deeper.
    let language_at = if version == 1 { 32 } else { 20 };
    match mdhd.get(language_at..language_at + 2) {
        Some(span) => unpack_language(u16::from_be_bytes([span[0], span[1]])),
        None => *b"und",
    }
}

/// Unpack the fifteen-bit language field back into three letters.
fn unpack_language(value: u16) -> [u8; 3] {
    let letter = |v: u16| -> u8 {
        if (1..=26).contains(&v) {
            b'a' + v as u8 - 1
        } else {
            b'u'
        }
    };
    [
        letter((value >> 10) & 0x1F),
        letter((value >> 5) & 0x1F),
        letter(value & 0x1F),
    ]
}

/// The file offset of every sample, from the chunk mapping tables.
fn sample_offsets(stsc_entries: &[(u32, u32)], chunk_offsets: &[u64], sizes: &[u32]) -> Vec<u64> {
    let mut offsets = Vec::with_capacity(sizes.len());
    if stsc_entries.is_empty() || chunk_offsets.is_empty() {
        return offsets;
    }
    let mut sample_index = 0usize;
    for (entry_index, (first_chunk, samples_per_chunk)) in stsc_entries.iter().enumerate() {
        let last_chunk = stsc_entries
            .get(entry_index + 1)
            .map(|(next, _)| next.saturating_sub(1))
            .unwrap_or(chunk_offsets.len() as u32);
        let mut chunk = (*first_chunk).max(1);
        while chunk <= last_chunk && (chunk as usize) <= chunk_offsets.len() {
            let mut offset = chunk_offsets[chunk as usize - 1];
            for _ in 0..*samples_per_chunk {
                if sample_index >= sizes.len() {
                    break;
                }
                offsets.push(offset);
                offset += u64::from(sizes[sample_index]);
                sample_index += 1;
            }
            chunk += 1;
        }
    }
    offsets
}

/// Decode the audio one MP4 read produced into a PCM track.
///
/// AAC-LC tracks decode through the owned AAC decoder; ALAC tracks through
/// the owned Apple lossless decoder. A codec this operation does not carry
/// is reported by name rather than guessed at.
pub fn decode_mp4_audio(audio: &Mp4Audio) -> R<PcmTrack> {
    if audio.samples.is_empty() {
        return Err("MP4 sound track carries no samples".into());
    }
    match audio.codec.as_str() {
        "mp4a" => {
            let (rate, channels) = if !audio.audio_specific_config.is_empty() {
                aac_lc::validate_aac_lc_config(&audio.audio_specific_config)
                    .map_err(|e| format!("MP4 AAC stream: {e}"))?
            } else {
                (audio.sample_rate.max(1), audio.channels.max(1) as u16)
            };
            // 48 kHz takes the default-rate entry point; every other
            // declared rate goes through the rate-carrying decoder.
            let samples = if rate == 48_000 {
                aac_lc::decode_audio(&audio.samples, usize::from(channels))?
            } else {
                aac_lc::decode_audio_with_rate(&audio.samples, usize::from(channels), rate)?
            };
            let mut track = PcmTrack::new(rate, usize::from(channels), samples);
            // The width the container declares drives the decoded track; an
            // AAC stream declares none of its own, so sixteen is the floor.
            track.bit_depth = audio.bit_depth.max(16);
            track.float = false;
            Ok(track)
        }
        "alac" => {
            let mut track = alac::decode_alac_packets(&audio.alac_cookie, &audio.samples)?;
            // The ALAC magic cookie the container declares is the single
            // source for the decoded width.
            track.bit_depth = audio.bit_depth;
            Ok(track)
        }
        other => Err(format!(
            "MP4 audio codec {other:?} has no in-process decoder in this operation"
        )),
    }
}

/// Read the playback tags one MP4 file carries, from its item list.
pub fn read_mp4_tags(bytes: &[u8]) -> Option<TrackTags> {
    let moov = find_box(bytes, b"moov")?;
    let udta = find_box(moov, b"udta")?;
    let ilst = find_box(udta, b"ilst").or_else(|| {
        let meta = find_box(udta, b"meta")?;
        find_box(meta.get(4..)?, b"ilst")
    })?;
    let mut tags = TrackTags::default();
    read_mp4_items(&mut tags, ilst);
    Some(tags)
}

/// Store the items of one item list into the playback tags.
fn read_mp4_items(tags: &mut TrackTags, ilst: &[u8]) {
    for (fourcc, item_body) in boxes(ilst) {
        let item_slice = &ilst[item_body.0..item_body.1];
        let Some((_, (data_start, data_end))) = boxes(item_slice)
            .into_iter()
            .find(|(child, _)| *child == *b"data")
        else {
            continue;
        };
        let data = &item_slice[data_start..data_end];
        if data.len() < 8 {
            continue;
        }
        let ver_flags = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        let payload = &data[8..];
        if matches!(
            &fourcc,
            b"\xa9nam" | b"\xa9ART" | b"aART" | b"\xa9alb" | b"\xa9day" | b"\xa9gen" | b"\xa9cmt"
        ) {
            if ver_flags != 1 {
                continue;
            }
            let text = String::from_utf8_lossy(payload).trim().to_owned();
            if text.is_empty() {
                continue;
            }
            match &fourcc {
                x if x == b"\xa9nam" => tags.title = Some(text),
                x if x == b"\xa9ART" => tags.artist = Some(text),
                x if x == b"aART" => tags.album_artist = Some(text),
                x if x == b"\xa9alb" => tags.album = Some(text),
                x if x == b"\xa9day" => tags.year = super::tags::extract_year(&text),
                x if x == b"\xa9gen" => tags.genre = Some(text),
                _ => tags.comment = Some(text),
            }
        } else if fourcc == *b"trkn" || fourcc == *b"disk" {
            if payload.len() < 4 {
                continue;
            }
            // The standard item layout prefixes two reserved bytes and the
            // older short layout starts directly with the number.
            let (number, total) = if payload.len() >= 8 {
                (
                    u16::from_be_bytes([payload[2], payload[3]]),
                    u16::from_be_bytes([payload[4], payload[5]]),
                )
            } else {
                (
                    u16::from_be_bytes([payload[0], payload[1]]),
                    u16::from_be_bytes([payload[2], payload[3]]),
                )
            };
            if fourcc == *b"trkn" {
                if number != 0 {
                    tags.track_number = Some(number);
                }
                if total != 0 {
                    tags.track_total = Some(total);
                }
            } else {
                if number != 0 {
                    tags.disc_number = Some(number);
                }
                if total != 0 {
                    tags.disc_total = Some(total);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

/// Wrap one box: its size and its code, then its body.
fn box_wrap(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let total = (8 + body.len()) as u32;
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

/// Wrap one full box: the version and the flags, then the body.
fn full_box(fourcc: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut fb = Vec::with_capacity(4 + body.len());
    fb.push(version);
    fb.push(((flags >> 16) & 0xFF) as u8);
    fb.push(((flags >> 8) & 0xFF) as u8);
    fb.push((flags & 0xFF) as u8);
    fb.extend_from_slice(body);
    box_wrap(fourcc, &fb)
}

/// The identity transform matrix every track header carries.
fn identity_matrix() -> [u8; 36] {
    let mut m = [0u8; 36];
    m[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    m[16..20].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    m[32..36].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    m
}

/// Pack a 3-letter lowercase ASCII language code into the 15-bit MP4 field.
fn pack_language(code: &[u8; 3]) -> u16 {
    let norm = |b: u8| -> u16 {
        let lo = b.to_ascii_lowercase();
        if (b'a'..=b'z').contains(&lo) {
            u16::from(lo - 0x60)
        } else {
            u16::from(b'u' - 0x60)
        }
    };
    ((norm(code[0]) & 0x1F) << 10) | ((norm(code[1]) & 0x1F) << 5) | (norm(code[2]) & 0x1F)
}

/// The `ftyp` box every MP4 file opens with.
fn build_ftyp() -> Vec<u8> {
    let mut body = Vec::with_capacity(20);
    body.extend_from_slice(b"isom");
    body.extend_from_slice(&0x0000_0200u32.to_be_bytes());
    body.extend_from_slice(b"isom");
    body.extend_from_slice(b"mp41");
    box_wrap(b"ftyp", &body)
}

/// The data information box of a sound track.
fn build_dinf() -> Vec<u8> {
    let url = full_box(b"url ", 0, 1, &[]);
    let mut dref_body = Vec::with_capacity(4 + url.len());
    dref_body.extend_from_slice(&1u32.to_be_bytes());
    dref_body.extend_from_slice(&url);
    box_wrap(b"dinf", &full_box(b"dref", 0, 0, &dref_body))
}

/// The handler declaration of a sound track.
fn build_hdlr(name: &str) -> Vec<u8> {
    let mut body = Vec::with_capacity(24 + name.len());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(b"soun");
    body.extend_from_slice(&[0u8; 12]);
    body.extend_from_slice(name.as_bytes());
    body.push(0);
    full_box(b"hdlr", 0, 0, &body)
}

/// The `esds` box of one AAC-LC track.
fn write_esds_aac(asc: &[u8], bitrate_bps: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(40);
    body.push(0x03);
    body.push(25);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.push(0x00);

    body.push(0x04);
    body.push(17);
    body.push(0x40);
    body.push(0x15);
    body.extend_from_slice(&[0x00, 0x06, 0x00]);
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.extend_from_slice(&bitrate_bps.to_be_bytes());

    body.push(0x05);
    body.push(asc.len() as u8);
    body.extend_from_slice(asc);

    body.push(0x06);
    body.push(0x01);
    body.push(0x02);

    full_box(b"esds", 0, 0, &body)
}

/// The 2-byte AudioSpecificConfig of one AAC-LC track at a supported rate.
fn aac_specific_config(sample_rate: u32, channels: usize) -> Option<[u8; 2]> {
    let freq_idx = AAC_RATES.iter().position(|&r| r == sample_rate)? as u16;
    let chan_cfg: u16 = match channels {
        1 => 1,
        2 => 2,
        6 => 6,
        _ => return None,
    };
    let word = (2u16 << 11) | (freq_idx << 7) | (chan_cfg << 3);
    Some(word.to_be_bytes())
}

/// One text item of the item list: the data box carrying the text as UTF-8.
fn ilst_text(fourcc: &[u8; 4], text: &str) -> Vec<u8> {
    let mut data_body = Vec::with_capacity(4 + text.len());
    data_body.extend_from_slice(&0u32.to_be_bytes());
    data_body.extend_from_slice(text.as_bytes());
    box_wrap(fourcc, &full_box(b"data", 0, 1, &data_body))
}

/// One number item: the position and the total a player reads for a track or
/// a disc number.
fn ilst_number(fourcc: &[u8; 4], number: u16, total: u16) -> Vec<u8> {
    let mut data_body = Vec::with_capacity(12);
    data_body.extend_from_slice(&0u32.to_be_bytes());
    data_body.extend_from_slice(&0u16.to_be_bytes());
    data_body.extend_from_slice(&number.to_be_bytes());
    data_body.extend_from_slice(&total.to_be_bytes());
    data_body.extend_from_slice(&0u16.to_be_bytes());
    box_wrap(fourcc, &full_box(b"data", 0, 0, &data_body))
}

/// The playback tags as the MP4 item list, or `None` when no tag is set.
fn build_udta(tags: &TrackTags) -> Option<Vec<u8>> {
    if tags.is_empty() {
        return None;
    }
    let mut items: Vec<Vec<u8>> = Vec::new();
    let push_text = |items: &mut Vec<Vec<u8>>, fourcc: &[u8; 4], value: Option<&str>| {
        if let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) {
            items.push(ilst_text(fourcc, value));
        }
    };
    push_text(&mut items, b"\xa9nam", tags.title.as_deref());
    push_text(&mut items, b"\xa9ART", tags.artist.as_deref());
    push_text(&mut items, b"aART", tags.album_artist.as_deref());
    push_text(&mut items, b"\xa9alb", tags.album.as_deref());
    if let Some(number) = tags.track_number {
        items.push(ilst_number(b"trkn", number, tags.track_total.unwrap_or(0)));
    }
    if let Some(number) = tags.disc_number {
        items.push(ilst_number(b"disk", number, tags.disc_total.unwrap_or(0)));
    }
    if let Some(year) = tags.year {
        items.push(ilst_text(b"\xa9day", &format!("{year:04}")));
    }
    push_text(&mut items, b"\xa9gen", tags.genre.as_deref());
    push_text(&mut items, b"\xa9cmt", tags.comment.as_deref());
    if items.is_empty() {
        return None;
    }
    let mut ilst_body = Vec::new();
    for item in &items {
        ilst_body.extend_from_slice(item);
    }
    let ilst = box_wrap(b"ilst", &ilst_body);
    let mut hdlr_body = Vec::with_capacity(21);
    hdlr_body.extend_from_slice(&0u32.to_be_bytes());
    hdlr_body.extend_from_slice(b"mdir");
    hdlr_body.extend_from_slice(&[0u8; 12]);
    hdlr_body.push(0);
    let hdlr = full_box(b"hdlr", 0, 0, &hdlr_body);
    let mut meta_body = Vec::with_capacity(hdlr.len() + ilst.len());
    meta_body.extend_from_slice(&hdlr);
    meta_body.extend_from_slice(&ilst);
    let meta = full_box(b"meta", 0, 0, &meta_body);
    Some(box_wrap(b"udta", &meta))
}

/// Encode one PCM track into the bytes of one M4A file.
///
/// `M4aCodec::Aac` writes AAC-LC at the requested bitrate, resampling a
/// source whose rate AAC does not define to 48 kHz; `M4aCodec::Alac` writes
/// Apple lossless at the source width. A bitrate of zero asks for the
/// default quality of the channel count. The tags ride in the file's item
/// list when the record carries any.
pub fn write_m4a(
    track: &PcmTrack,
    tags: &TrackTags,
    codec: M4aCodec,
    bitrate_kbps: u32,
) -> R<Vec<u8>> {
    if track.frames() == 0 || track.channels == 0 {
        return Err("M4A track has no audio frames".into());
    }
    let encoded = match codec {
        M4aCodec::Aac => encode_aac(track, bitrate_kbps)?,
        M4aCodec::Alac => encode_alac(track)?,
    };

    let media_timescale = encoded.timescale;
    let movie_dur_ms =
        u32::try_from((encoded.media_duration.saturating_mul(1000)) / u64::from(media_timescale.max(1)))
            .map_err(|_| "M4A duration overflow")?;

    let ftyp = build_ftyp();
    let udta = build_udta(tags);

    let mut mvhd_body = Vec::with_capacity(96);
    mvhd_body.extend_from_slice(&0u32.to_be_bytes());
    mvhd_body.extend_from_slice(&0u32.to_be_bytes());
    mvhd_body.extend_from_slice(&1000u32.to_be_bytes());
    mvhd_body.extend_from_slice(&movie_dur_ms.to_be_bytes());
    mvhd_body.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd_body.extend_from_slice(&0x0100u16.to_be_bytes());
    mvhd_body.extend_from_slice(&[0u8; 10]);
    mvhd_body.extend_from_slice(&identity_matrix());
    mvhd_body.extend_from_slice(&[0u8; 24]);
    mvhd_body.extend_from_slice(&2u32.to_be_bytes());
    let mvhd = full_box(b"mvhd", 0, 0, &mvhd_body);

    let mut tkhd_body = Vec::with_capacity(80);
    tkhd_body.extend_from_slice(&0u32.to_be_bytes());
    tkhd_body.extend_from_slice(&0u32.to_be_bytes());
    tkhd_body.extend_from_slice(&1u32.to_be_bytes());
    tkhd_body.extend_from_slice(&0u32.to_be_bytes());
    tkhd_body.extend_from_slice(&movie_dur_ms.to_be_bytes());
    tkhd_body.extend_from_slice(&[0u8; 8]);
    tkhd_body.extend_from_slice(&0u16.to_be_bytes());
    tkhd_body.extend_from_slice(&0u16.to_be_bytes());
    tkhd_body.extend_from_slice(&0x0100u16.to_be_bytes());
    tkhd_body.extend_from_slice(&0u16.to_be_bytes());
    tkhd_body.extend_from_slice(&identity_matrix());
    tkhd_body.extend_from_slice(&0u32.to_be_bytes());
    tkhd_body.extend_from_slice(&0u32.to_be_bytes());
    let tkhd = full_box(b"tkhd", 0, 0x0000_0003, &tkhd_body);

    let mut mdhd_body = Vec::with_capacity(20);
    mdhd_body.extend_from_slice(&0u32.to_be_bytes());
    mdhd_body.extend_from_slice(&0u32.to_be_bytes());
    mdhd_body.extend_from_slice(&media_timescale.to_be_bytes());
    mdhd_body.extend_from_slice(
        &u32::try_from(encoded.media_duration)
            .map_err(|_| "M4A media duration overflow")?
            .to_be_bytes(),
    );
    mdhd_body.extend_from_slice(&pack_language(&track.language).to_be_bytes());
    mdhd_body.extend_from_slice(&0u16.to_be_bytes());
    let mdhd = full_box(b"mdhd", 0, 0, &mdhd_body);

    let hdlr = build_hdlr(&track.name);
    let smhd = full_box(b"smhd", 0, 0, &[0u8; 4]);
    let dinf = build_dinf();

    let mut stts_body = Vec::with_capacity(8 + encoded.durations.len() * 8);
    stts_body.extend_from_slice(&(encoded.durations.len() as u32).to_be_bytes());
    for (count, delta) in &encoded.durations {
        stts_body.extend_from_slice(&count.to_be_bytes());
        stts_body.extend_from_slice(&delta.to_be_bytes());
    }
    let stts = full_box(b"stts", 0, 0, &stts_body);

    let sample_count = encoded.sizes.len() as u32;
    let mut stsc_body = Vec::with_capacity(16);
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    stsc_body.extend_from_slice(&sample_count.to_be_bytes());
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    let stsc = full_box(b"stsc", 0, 0, &stsc_body);

    let mut stsz_body = Vec::with_capacity(12 + encoded.sizes.len() * 4);
    stsz_body.extend_from_slice(&0u32.to_be_bytes());
    stsz_body.extend_from_slice(&sample_count.to_be_bytes());
    for &sz in &encoded.sizes {
        stsz_body.extend_from_slice(&sz.to_be_bytes());
    }
    let stsz = full_box(b"stsz", 0, 0, &stsz_body);

    // The single chunk starts right after the mdat header, so its offset is
    // the size of everything before it. The chunk-offset box itself changes
    // that size between its 32-bit and 64-bit forms, so both forms are
    // computed and the one that agrees with its own offset is used.
    let mdat_large = encoded.payload.len() as u64 + 8 > u64::from(u32::MAX);
    let mdat_header_len = if mdat_large { 16u64 } else { 8u64 };
    let moov_len_with = |stco_len: usize, udta: &Option<Vec<u8>>| -> usize {
        8 + mvhd.len()
            + 8
            + tkhd.len()
            + 8
            + mdhd.len()
            + hdlr.len()
            + 8
            + smhd.len()
            + dinf.len()
            + 8
            + encoded.stsd.len()
            + stts.len()
            + stsc.len()
            + stsz.len()
            + stco_len
            + udta.as_ref().map_or(0, |u| u.len())
    };
    // stco is 8 header + 4 version/flags + 4 entry count + 4 offset bytes.
    let stco32_len = 20usize;
    let chunk32 = ftyp.len() as u64 + moov_len_with(stco32_len, &udta) as u64 + mdat_header_len;
    let stco = if chunk32 <= u64::from(u32::MAX) {
        let mut body = Vec::with_capacity(8);
        body.extend_from_slice(&1u32.to_be_bytes());
        body.extend_from_slice(&(chunk32 as u32).to_be_bytes());
        full_box(b"stco", 0, 0, &body)
    } else {
        // co64 is 4 bytes longer than stco for the same single entry, so the
        // offset is recomputed against the wider box.
        let co64_len = 24usize;
        let chunk64 =
            ftyp.len() as u64 + moov_len_with(co64_len, &udta) as u64 + mdat_header_len;
        let mut body = Vec::with_capacity(12);
        body.extend_from_slice(&1u32.to_be_bytes());
        body.extend_from_slice(&chunk64.to_be_bytes());
        full_box(b"co64", 0, 0, &body)
    };

    let mut stbl_body = Vec::new();
    stbl_body.extend_from_slice(&encoded.stsd);
    stbl_body.extend_from_slice(&stts);
    stbl_body.extend_from_slice(&stsc);
    stbl_body.extend_from_slice(&stsz);
    stbl_body.extend_from_slice(&stco);
    let stbl = box_wrap(b"stbl", &stbl_body);

    let mut minf_body = Vec::new();
    minf_body.extend_from_slice(&smhd);
    minf_body.extend_from_slice(&dinf);
    minf_body.extend_from_slice(&stbl);
    let minf = box_wrap(b"minf", &minf_body);

    let mut mdia_body = Vec::new();
    mdia_body.extend_from_slice(&mdhd);
    mdia_body.extend_from_slice(&hdlr);
    mdia_body.extend_from_slice(&minf);
    let mdia = box_wrap(b"mdia", &mdia_body);

    let mut trak_body = Vec::new();
    trak_body.extend_from_slice(&tkhd);
    trak_body.extend_from_slice(&mdia);
    let trak = box_wrap(b"trak", &trak_body);

    let mut moov_body = Vec::new();
    moov_body.extend_from_slice(&mvhd);
    moov_body.extend_from_slice(&trak);
    if let Some(udta) = &udta {
        moov_body.extend_from_slice(udta);
    }
    let moov = box_wrap(b"moov", &moov_body);

    let mut out = Vec::with_capacity(
        ftyp.len() + moov.len() + mdat_header_len as usize + encoded.payload.len(),
    );
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&moov);
    if mdat_large {
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(b"mdat");
        out.extend_from_slice(&(encoded.payload.len() as u64 + 16).to_be_bytes());
    } else {
        out.extend_from_slice(&((encoded.payload.len() + 8) as u32).to_be_bytes());
        out.extend_from_slice(b"mdat");
    }
    out.extend_from_slice(&encoded.payload);
    Ok(out)
}

/// The AAC-LC encode of one M4A write.
fn encode_aac(track: &PcmTrack, bitrate_kbps: u32) -> R<EncodedTrack> {
    let channels = track.channels;
    if !matches!(channels, 1 | 2 | 6) {
        return Err(format!(
            "AAC-LC output supports mono, stereo, or 5.1; the source carries {channels} channels"
        ));
    }
    let (samples, sample_rate) = if AAC_RATES.contains(&track.sample_rate) {
        (track.samples.clone(), track.sample_rate)
    } else {
        (
            resample_f32(&track.samples, channels, track.sample_rate, 48_000),
            48_000,
        )
    };
    let asc = aac_specific_config(sample_rate, channels)
        .ok_or("AAC-LC channel configuration is unsupported")?;
    let bitrate_kbps = if bitrate_kbps == 0 {
        default_bitrate_kbps(channels)
    } else {
        bitrate_kbps
    };
    let pcm_i16: Vec<i16> = samples
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round().clamp(-32768.0, 32767.0) as i16)
        .collect();
    let mut stream = AacPcmStream::new(AacEncoder::new(sample_rate, channels as u16, bitrate_kbps));
    let mut frames = stream.push(&pcm_i16);
    frames.extend_from_slice(&stream.finish());
    if frames.is_empty() {
        return Err("AAC encoder produced no frames".into());
    }
    let sizes: Vec<u32> = frames.iter().map(|f| f.data.len() as u32).collect();
    let durations: Vec<(u32, u32)> = frames
        .iter()
        .map(|f| (1, f.samples_per_channel))
        .collect();
    let payload: Vec<u8> = frames.iter().flat_map(|f| f.data.iter().copied()).collect();
    let media_duration: u64 = frames
        .iter()
        .map(|f| u64::from(f.samples_per_channel))
        .sum();

    let total_bytes: u64 = sizes.iter().map(|&s| u64::from(s)).sum();
    let dur_secs = ((media_duration as f64) / f64::from(sample_rate)).max(0.001);
    let avg_bps = ((total_bytes as f64 * 8.0) / dur_secs).clamp(32_000.0, 1_500_000.0) as u32;
    let esds = write_esds_aac(&asc, avg_bps);

    let mut entry_body = Vec::with_capacity(28 + esds.len());
    entry_body.extend_from_slice(&[0u8; 6]);
    entry_body.extend_from_slice(&1u16.to_be_bytes());
    entry_body.extend_from_slice(&[0u8; 8]);
    entry_body.extend_from_slice(&(channels as u16).to_be_bytes());
    entry_body.extend_from_slice(&16u16.to_be_bytes());
    entry_body.extend_from_slice(&0u16.to_be_bytes());
    entry_body.extend_from_slice(&0u16.to_be_bytes());
    entry_body.extend_from_slice(&(sample_rate << 16).to_be_bytes());
    entry_body.extend_from_slice(&esds);
    let sample_entry = box_wrap(b"mp4a", &entry_body);
    let mut stsd_body = Vec::with_capacity(4 + sample_entry.len());
    stsd_body.extend_from_slice(&1u32.to_be_bytes());
    stsd_body.extend_from_slice(&sample_entry);
    let stsd = full_box(b"stsd", 0, 0, &stsd_body);

    Ok(EncodedTrack {
        stsd,
        durations,
        timescale: sample_rate,
        media_duration,
        sizes,
        payload,
    })
}

/// The Apple lossless encode of one M4A write.
fn encode_alac(track: &PcmTrack) -> R<EncodedTrack> {
    let (cookie, packets) = alac::encode_alac_packets(track)?;
    let sizes: Vec<u32> = packets.iter().map(|(bytes, _)| bytes.len() as u32).collect();
    let durations: Vec<(u32, u32)> = packets
        .iter()
        .map(|(_, frames)| (1, *frames))
        .collect();
    let payload: Vec<u8> = packets
        .iter()
        .flat_map(|(bytes, _)| bytes.iter().copied())
        .collect();
    let media_duration = u64::try_from(track.frames()).map_err(|_| "ALAC frame overflow")?;
    let mut entry_body = Vec::with_capacity(64);
    entry_body.extend_from_slice(&[0u8; 6]);
    entry_body.extend_from_slice(&1u16.to_be_bytes());
    entry_body.extend_from_slice(&[0u8; 8]);
    entry_body.extend_from_slice(&(track.channels as u16).to_be_bytes());
    entry_body.extend_from_slice(&24u16.to_be_bytes());
    entry_body.extend_from_slice(&0u16.to_be_bytes());
    entry_body.extend_from_slice(&0u16.to_be_bytes());
    entry_body.extend_from_slice(&(track.sample_rate.min(0xFFFF) << 16).to_be_bytes());
    entry_body.extend_from_slice(&full_box(b"alac", 0, 0, &cookie));
    let sample_entry = box_wrap(b"alac", &entry_body);
    let mut stsd_body = Vec::with_capacity(4 + sample_entry.len());
    stsd_body.extend_from_slice(&1u32.to_be_bytes());
    stsd_body.extend_from_slice(&sample_entry);
    let stsd = full_box(b"stsd", 0, 0, &stsd_body);
    Ok(EncodedTrack {
        stsd,
        durations,
        timescale: track.sample_rate,
        media_duration,
        sizes,
        payload,
    })
}