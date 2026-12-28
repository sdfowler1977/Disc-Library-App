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

use crate::cover_art::CoverArt;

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
        if stsc.len() < 8 {
            return Err("stsc box is truncated".into());
        }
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
        if stco.len() < 8 {
            return Err("stco box is truncated".into());
        }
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
        if co64.len() < 8 {
            return Err("co64 box is truncated".into());
        }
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
///
/// The item list is the part of the metadata of a movie that holds the
/// name, the artist, the words and the picture, so a caller that has read
/// that part on its own can hand it over to be read.
pub fn read_mp4_items(tags: &mut TrackTags, ilst: &[u8]) {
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
                | b"\xa9lyr"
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
                x if x == b"\xa9lyr" => tags.lyrics = Some(text),
                _ => tags.comment = Some(text),
            }
        } else if fourcc == *b"covr" {
            if payload.is_empty() || tags.cover.is_some() {
                continue;
            }
            let mime = if ver_flags == 14 {
                "image/png"
            } else {
                "image/jpeg"
            };
            tags.cover = Some(super::tags::CoverImage {
                mime: mime.to_owned(),
                data: payload.to_vec(),
            });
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

/// The `ftyp` box every M4A / MP4 audio file opens with.
fn build_ftyp() -> Vec<u8> {
    let mut body = Vec::with_capacity(20);
    body.extend_from_slice(b"isom");
    body.extend_from_slice(&0x0000_0200u32.to_be_bytes());
    body.extend_from_slice(b"isom");
    body.extend_from_slice(b"mp41");
    box_wrap(b"ftyp", &body)
}

/// The `ftyp` box an M4B audiobook / chaptered audio container opens with.
fn build_ftyp_m4b() -> Vec<u8> {
    let mut body = Vec::with_capacity(24);
    body.extend_from_slice(b"M4B ");
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(b"M4B ");
    body.extend_from_slice(b"M4A ");
    body.extend_from_slice(b"mp42");
    body.extend_from_slice(b"isom");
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

/// One picture item: the cover art a player shows beside the track.
///
/// The data box names the kind of the picture in its flags, so a player
/// knows whether the bytes are a JPEG or a PNG.
fn ilst_picture(fourcc: &[u8; 4], mime: &str, picture: &[u8]) -> Vec<u8> {
    let mut data_body = Vec::with_capacity(4 + picture.len());
    data_body.extend_from_slice(&0u32.to_be_bytes());
    data_body.extend_from_slice(picture);
    let flags = if mime.eq_ignore_ascii_case("image/png") {
        14
    } else {
        13
    };
    box_wrap(fourcc, &full_box(b"data", 0, flags, &data_body))
}

/// The playback tags and, when one is given, the picture as the MP4 item
/// list, or `None` when neither is set.
fn build_udta(tags: &TrackTags, cover: Option<&CoverArt>) -> Option<Vec<u8>> {
    if tags.is_empty() && cover.is_none() {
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
    push_text(&mut items, b"\xa9lyr", tags.lyrics.as_deref());
    if let Some(art) = cover {
        items.push(crate::cover_art::mp4_covr_item(art));
    } else if let Some(tag_cover) = &tags.cover {
        if !tag_cover.data.is_empty() {
            items.push(ilst_picture(b"covr", &tag_cover.mime, &tag_cover.data));
        }
    }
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

// ---------------------------------------------------------------------------
// Lossless MP4 / MOV / M4A metadata patching
// ---------------------------------------------------------------------------

/// One parsed ISO BMFF box span with exact outer and body offsets.
#[derive(Clone, Copy)]
struct BoxSpan {
    fourcc: [u8; 4],
    start: usize,
    body_start: usize,
    end: usize,
}

/// Strictly walk contiguous ISO BMFF boxes covering `data`.
fn parse_boxes_strict(data: &[u8]) -> R<Vec<BoxSpan>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 8 > data.len() {
            return Err(format!("Truncated ISO BMFF box header at offset {pos}"));
        }
        let size = u32::from_be_bytes([
            data[pos],
            data[pos + 1],
            data[pos + 2],
            data[pos + 3],
        ]) as usize;
        let mut fourcc = [0u8; 4];
        fourcc.copy_from_slice(&data[pos + 4..pos + 8]);
        let (body_start, end) = if size == 1 {
            if pos + 16 > data.len() {
                return Err(format!("Truncated 64-bit ISO BMFF box header at offset {pos}"));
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
            if large < 16 {
                return Err(format!("Invalid 64-bit ISO BMFF box size {large} at offset {pos}"));
            }
            let len = usize::try_from(large)
                .map_err(|_| format!("ISO BMFF box size overflow at offset {pos}"))?;
            let end = pos
                .checked_add(len)
                .ok_or_else(|| format!("ISO BMFF box end overflow at offset {pos}"))?;
            (pos + 16, end)
        } else if size == 0 {
            (pos + 8, data.len())
        } else {
            if size < 8 {
                return Err(format!("Invalid ISO BMFF box size {size} at offset {pos}"));
            }
            let end = pos
                .checked_add(size)
                .ok_or_else(|| format!("ISO BMFF box end overflow at offset {pos}"))?;
            (pos + 8, end)
        };
        if end < body_start || end > data.len() {
            return Err(format!(
                "ISO BMFF box {:?} at offset {pos} extends past end of buffer",
                String::from_utf8_lossy(&fourcc)
            ));
        }
        out.push(BoxSpan {
            fourcc,
            start: pos,
            body_start,
            end,
        });
        pos = end;
        if size == 0 {
            break;
        }
    }
    Ok(out)
}

/// Wrap an ISO BMFF box using 32-bit size when it fits, or 64-bit extended size otherwise.
fn wrap_box_auto(fourcc: &[u8; 4], body: &[u8]) -> R<Vec<u8>> {
    let total32 = body
        .len()
        .checked_add(8)
        .ok_or("ISO BMFF box size overflow")?;
    if let Ok(sz) = u32::try_from(total32) {
        let mut out = Vec::with_capacity(total32);
        out.extend_from_slice(&sz.to_be_bytes());
        out.extend_from_slice(fourcc);
        out.extend_from_slice(body);
        return Ok(out);
    }
    let total64 = (body.len() as u64)
        .checked_add(16)
        .ok_or("ISO BMFF 64-bit box size overflow")?;
    let mut out = Vec::with_capacity(body.len() + 16);
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&total64.to_be_bytes());
    out.extend_from_slice(body);
    Ok(out)
}

/// True when an ISO BMFF file declares at least one video (`vide`) track.
pub fn mp4_has_video_track(bytes: &[u8]) -> bool {
    let Some(moov) = find_box(bytes, b"moov") else {
        return false;
    };
    for (code, (start, end)) in boxes(moov) {
        if code != *b"trak" {
            continue;
        }
        if let Some(mdia) = find_box(&moov[start..end], b"mdia") {
            if let Some(hdlr) = find_box(mdia, b"hdlr") {
                if hdlr.len() >= 12 && &hdlr[8..12] == b"vide" {
                    return true;
                }
            }
        }
    }
    false
}

/// True when the `ftyp` major brand identifies a QuickTime Movie (`.mov`).
pub fn mp4_is_quicktime(bytes: &[u8]) -> bool {
    find_box(bytes, b"ftyp")
        .and_then(|ftyp| ftyp.get(0..4))
        .is_some_and(|brand| brand == b"qt  ")
}

/// True for the playback tag atoms managed by [`TrackTags`].
fn is_managed_ilst_atom(fourcc: &[u8; 4]) -> bool {
    matches!(
        fourcc,
        b"\xa9nam"
            | b"\xa9ART"
            | b"aART"
            | b"\xa9alb"
            | b"trkn"
            | b"disk"
            | b"\xa9day"
            | b"\xa9gen"
            | b"\xa9cmt"
            | b"\xa9lyr"
            | b"covr"
    )
}

/// Build the managed `ilst` atom bytes for `tags`.
fn build_managed_ilst_items(tags: &TrackTags) -> Vec<Vec<u8>> {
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
    push_text(&mut items, b"\xa9lyr", tags.lyrics.as_deref());
    if let Some(cover) = &tags.cover {
        if !cover.data.is_empty() {
            items.push(ilst_picture(b"covr", &cover.mime, &cover.data));
        }
    }
    items
}

/// The namespace every free-form item of the item list is written under.
const FREE_FORM_NAMESPACE: &[u8] = b"com.apple.iTunes";

/// The key one free-form item carries, when the item body is one.
///
/// The body opens with four zero bytes, then the null-terminated namespace and
/// the null-terminated key the value is stored under.
fn free_form_key(body: &[u8]) -> Option<String> {
    if body.len() < 5 {
        return None;
    }
    let mut pos = 4usize;
    while pos < body.len() && body[pos] != 0 {
        pos += 1;
    }
    if pos >= body.len() {
        return None;
    }
    pos += 1;
    let start = pos;
    while pos < body.len() && body[pos] != 0 {
        pos += 1;
    }
    if pos <= start {
        return None;
    }
    String::from_utf8(body[start..pos].to_vec()).ok()
}

/// One free-form item of the item list: a `----` atom holding a namespace, a
/// key and a UTF-8 value.
fn ilst_free_item(key: &str, value: &str) -> R<Vec<u8>> {
    let mut hdlr_body = Vec::with_capacity(21);
    hdlr_body.extend_from_slice(&0u32.to_be_bytes());
    hdlr_body.extend_from_slice(b"mdir");
    hdlr_body.extend_from_slice(&[0u8; 12]);
    hdlr_body.push(0);
    let hdlr = full_box(b"hdlr", 0, 0, &hdlr_body);
    let meta_body = hdlr;
    let meta = full_box(b"meta", 0, 0, &meta_body);

    let mut head = Vec::with_capacity(5 + FREE_FORM_NAMESPACE.len() + key.len());
    head.extend_from_slice(&[0u8; 4]);
    head.extend_from_slice(FREE_FORM_NAMESPACE);
    head.push(0);
    head.extend_from_slice(key.as_bytes());
    head.push(0);

    let mut data_body = Vec::with_capacity(4 + value.len());
    data_body.extend_from_slice(&0u32.to_be_bytes());
    data_body.extend_from_slice(value.as_bytes());

    let mut body = head;
    body.extend_from_slice(&meta);
    body.extend_from_slice(&full_box(b"data", 0, 1, &data_body));
    wrap_box_auto(b"----", &body)
}

/// Whether one existing item-list atom survives a patch.
///
/// A free-form atom survives unless its key is one being replaced. A managed
/// atom survives only when the patch does not rebuild the managed set, so the
/// atoms a caller did not ask about are left byte-for-byte where they are.
fn keep_ilst_item(
    fourcc: &[u8; 4],
    ilst: &[u8],
    span: &BoxSpan,
    managed: bool,
    dropped_keys: &[String],
) -> bool {
    if fourcc == b"----" {
        return match free_form_key(&ilst[span.body_start..span.end]) {
            Some(key) => !dropped_keys.iter().any(|dropped| dropped == &key),
            None => true,
        };
    }
    if managed {
        return !is_managed_ilst_atom(fourcc);
    }
    true
}

/// Build the raw `ilst` body bytes for a [`TrackTags`] record so streaming
/// MP4 writers can embed tags and cover art directly in one pass without
/// re-reading the finished file.
pub fn build_ilst_body(tags: &TrackTags) -> Vec<u8> {
    let mut body = Vec::new();
    for item in build_managed_ilst_items(tags) {
        body.extend_from_slice(&item);
    }
    body
}

/// Patch an existing `udta` body (if present) with updated `tags`, preserving
/// non-managed `ilst` atoms (such as `covr` artwork), extra `meta` children,
/// and non-`meta` `udta` children (such as `chpl` chapters).
///
/// `managed` says whether the managed atoms are rebuilt from `tags`; when it
/// is false every atom the caller did not name in `dropped_keys` is kept and
/// the free-form items of `free_items` are appended.
///
/// A picture replaces the picture the file already carries. A file with no
/// picture keeps the picture it already has.
fn patch_udta_box(
    existing_udta_body: Option<&[u8]>,
    tags: &TrackTags,
    cover: Option<&CoverArt>,
    managed: bool,
    free_items: &[(String, String)],
    dropped_keys: &[String],
) -> R<Option<Vec<u8>>> {
    let mut preserved_udta_children: Vec<u8> = Vec::new();
    let mut preserved_meta_children: Vec<u8> = Vec::new();
    let mut existing_hdlr: Option<Vec<u8>> = None;
    let mut preserved_ilst_items: Vec<u8> = Vec::new();
    let has_new_cover = cover.is_some()
        || (managed && tags.cover.as_ref().is_some_and(|c| !c.data.is_empty()));

    if let Some(udta_body) = existing_udta_body {
        // Legacy QuickTime `.mov` files may terminate `udta` with four trailing
        // zero bytes; strip that optional terminator before strict box parsing.
        let parseable_udta = if udta_body.len() >= 4
            && &udta_body[udta_body.len() - 4..] == &[0, 0, 0, 0]
            && parse_boxes_strict(udta_body).is_err()
        {
            &udta_body[..udta_body.len() - 4]
        } else {
            udta_body
        };
        for span in parse_boxes_strict(parseable_udta)? {
            let raw = &parseable_udta[span.start..span.end];
            let body = &parseable_udta[span.body_start..span.end];
            if span.fourcc == *b"meta" {
                if body.len() < 4 {
                    return Err("MP4 udta/meta box is truncated".into());
                }
                for mspan in parse_boxes_strict(&body[4..])? {
                    let mraw = &body[4 + mspan.start..4 + mspan.end];
                    let mbody = &body[4 + mspan.body_start..4 + mspan.end];
                    if mspan.fourcc == *b"hdlr" {
                        if existing_hdlr.is_none() {
                            existing_hdlr = Some(mraw.to_vec());
                        }
                    } else if mspan.fourcc == *b"ilst" {
                        for ispan in parse_boxes_strict(mbody)? {
                            if has_new_cover && ispan.fourcc == *b"covr" {
                                continue;
                            }
                            if keep_ilst_item(&ispan.fourcc, mbody, &ispan, managed, dropped_keys)
                            {
                                preserved_ilst_items
                                    .extend_from_slice(&mbody[ispan.start..ispan.end]);
                            }
                        }
                    } else {
                        preserved_meta_children.extend_from_slice(mraw);
                    }
                }
            } else if span.fourcc == *b"ilst" {
                for ispan in parse_boxes_strict(body)? {
                    // A new picture replaces the one the file already carries.
                    if has_new_cover && ispan.fourcc == *b"covr" {
                        continue;
                    }
                    if keep_ilst_item(&ispan.fourcc, body, &ispan, managed, dropped_keys) {
                        preserved_ilst_items.extend_from_slice(&body[ispan.start..ispan.end]);
                    }
                }
            } else {
                preserved_udta_children.extend_from_slice(raw);
            }
        }
    }

    let mut ilst_body = preserved_ilst_items;
    if managed {
        for item in build_managed_ilst_items(tags) {
            if cover.is_some() && item.len() >= 8 && &item[4..8] == b"covr" {
                continue;
            }
            ilst_body.extend_from_slice(&item);
        }
    }
    if let Some(art) = cover {
        ilst_body.extend_from_slice(&crate::cover_art::mp4_covr_item(art));
    }
    for (key, value) in free_items {
        ilst_body.extend_from_slice(&ilst_free_item(key, value)?);
    }

    let mut udta_body = preserved_udta_children;
    if !ilst_body.is_empty() || !preserved_meta_children.is_empty() {
        let hdlr = existing_hdlr.unwrap_or_else(|| {
            let mut hdlr_body = Vec::with_capacity(21);
            hdlr_body.extend_from_slice(&0u32.to_be_bytes());
            hdlr_body.extend_from_slice(b"mdir");
            hdlr_body.extend_from_slice(&[0u8; 12]);
            hdlr_body.push(0);
            full_box(b"hdlr", 0, 0, &hdlr_body)
        });
        let mut meta_body = Vec::with_capacity(hdlr.len() + preserved_meta_children.len() + ilst_body.len() + 16);
        meta_body.extend_from_slice(&hdlr);
        meta_body.extend_from_slice(&preserved_meta_children);
        if !ilst_body.is_empty() {
            meta_body.extend_from_slice(&wrap_box_auto(b"ilst", &ilst_body)?);
        }
        let mut meta_full = Vec::with_capacity(4 + meta_body.len());
        meta_full.extend_from_slice(&0u32.to_be_bytes());
        meta_full.extend_from_slice(&meta_body);
        udta_body.extend_from_slice(&wrap_box_auto(b"meta", &meta_full)?);
    }

    if udta_body.is_empty() {
        Ok(None)
    } else {
        Ok(Some(wrap_box_auto(b"udta", &udta_body)?))
    }
}

/// Shift one file offset by `delta` if it lies at or after `moov_end`.
fn shift_offset(
    off: u64,
    input_len: u64,
    moov_start: u64,
    moov_end: u64,
    delta: i64,
) -> R<u64> {
    if off > input_len {
        return Err("MP4 chunk offset points past end of file".into());
    }
    if off < moov_start {
        Ok(off)
    } else if off >= moov_end {
        let shifted = i128::from(off) + i128::from(delta);
        u64::try_from(shifted).map_err(|_| "MP4 chunk offset underflow/overflow during rebase".into())
    } else {
        Err("MP4 chunk offset points inside moov box".into())
    }
}

/// Recursively rewrite `stco` / `co64` boxes inside a container (`trak`,
/// `mdia`, `minf`, `stbl`) while copying every other child box byte-for-byte.
fn rebase_container_box(
    fourcc: &[u8; 4],
    body: &[u8],
    input_len: u64,
    moov_start: u64,
    moov_end: u64,
    delta: i64,
) -> R<Vec<u8>> {
    let mut new_body = Vec::with_capacity(body.len());
    for span in parse_boxes_strict(body)? {
        let raw = &body[span.start..span.end];
        let child_body = &body[span.body_start..span.end];
        match &span.fourcc {
            b"mdia" | b"minf" | b"stbl" => {
                new_body.extend_from_slice(&rebase_container_box(
                    &span.fourcc,
                    child_body,
                    input_len,
                    moov_start,
                    moov_end,
                    delta,
                )?);
            }
            b"stco" => {
                if child_body.len() < 8 {
                    return Err("MP4 stco box is truncated".into());
                }
                let count = u32::from_be_bytes([
                    child_body[4],
                    child_body[5],
                    child_body[6],
                    child_body[7],
                ]) as usize;
                let expected = 8usize
                    .checked_add(count.checked_mul(4).ok_or("MP4 stco count overflow")?)
                    .ok_or("MP4 stco size overflow")?;
                if expected > child_body.len() {
                    return Err("MP4 stco table is truncated".into());
                }
                let mut shifted = Vec::with_capacity(count);
                let mut needs_64 = false;
                for i in 0..count {
                    let at = 8 + i * 4;
                    let off = u64::from(u32::from_be_bytes([
                        child_body[at],
                        child_body[at + 1],
                        child_body[at + 2],
                        child_body[at + 3],
                    ]));
                    let new_off = shift_offset(off, input_len, moov_start, moov_end, delta)?;
                    if new_off > u64::from(u32::MAX) {
                        needs_64 = true;
                    }
                    shifted.push(new_off);
                }
                if needs_64 {
                    let mut out_body = Vec::with_capacity(8 + count * 8);
                    out_body.extend_from_slice(&child_body[0..4]);
                    out_body.extend_from_slice(&(count as u32).to_be_bytes());
                    for off in shifted {
                        out_body.extend_from_slice(&off.to_be_bytes());
                    }
                    new_body.extend_from_slice(&wrap_box_auto(b"co64", &out_body)?);
                } else {
                    let mut out_body = Vec::with_capacity(8 + count * 4);
                    out_body.extend_from_slice(&child_body[0..4]);
                    out_body.extend_from_slice(&(count as u32).to_be_bytes());
                    for off in shifted {
                        out_body.extend_from_slice(&(off as u32).to_be_bytes());
                    }
                    new_body.extend_from_slice(&wrap_box_auto(b"stco", &out_body)?);
                }
            }
            b"co64" => {
                if child_body.len() < 8 {
                    return Err("MP4 co64 box is truncated".into());
                }
                let count = u32::from_be_bytes([
                    child_body[4],
                    child_body[5],
                    child_body[6],
                    child_body[7],
                ]) as usize;
                let expected = 8usize
                    .checked_add(count.checked_mul(8).ok_or("MP4 co64 count overflow")?)
                    .ok_or("MP4 co64 size overflow")?;
                if expected > child_body.len() {
                    return Err("MP4 co64 table is truncated".into());
                }
                let mut out_body = Vec::with_capacity(8 + count * 8);
                out_body.extend_from_slice(&child_body[0..4]);
                out_body.extend_from_slice(&(count as u32).to_be_bytes());
                for i in 0..count {
                    let at = 8 + i * 8;
                    let off = u64::from_be_bytes([
                        child_body[at],
                        child_body[at + 1],
                        child_body[at + 2],
                        child_body[at + 3],
                        child_body[at + 4],
                        child_body[at + 5],
                        child_body[at + 6],
                        child_body[at + 7],
                    ]);
                    let new_off = shift_offset(off, input_len, moov_start, moov_end, delta)?;
                    out_body.extend_from_slice(&new_off.to_be_bytes());
                }
                new_body.extend_from_slice(&wrap_box_auto(b"co64", &out_body)?);
            }
            _ => new_body.extend_from_slice(raw),
        }
    }
    wrap_box_auto(fourcc, &new_body)
}

/// Shift explicit `tfhd` `base_data_offset` entries inside a fragmented MP4
/// `moof` box when `moof` follows `moov`.
pub(crate) fn rebase_moof_box(
    raw_moof: &[u8],
    body: &[u8],
    input_len: u64,
    moov_start: u64,
    moov_end: u64,
    delta: i64,
) -> R<Vec<u8>> {
    if delta == 0 {
        return Ok(raw_moof.to_vec());
    }
    let mut new_moof_body = Vec::with_capacity(body.len());
    for span in parse_boxes_strict(body)? {
        let raw = &body[span.start..span.end];
        let child_body = &body[span.body_start..span.end];
        if span.fourcc == *b"traf" {
            let mut new_traf_body = Vec::with_capacity(child_body.len());
            for tspan in parse_boxes_strict(child_body)? {
                let traw = &child_body[tspan.start..tspan.end];
                let tbody = &child_body[tspan.body_start..tspan.end];
                if tspan.fourcc == *b"tfhd" && tbody.len() >= 16 {
                    let flags = ((tbody[1] as u32) << 16) | ((tbody[2] as u32) << 8) | (tbody[3] as u32);
                    if flags & 0x000001 != 0 {
                        let base_off = u64::from_be_bytes([
                            tbody[8], tbody[9], tbody[10], tbody[11],
                            tbody[12], tbody[13], tbody[14], tbody[15],
                        ]);
                        let shifted =
                            shift_offset(base_off, input_len, moov_start, moov_end, delta)?;
                        let mut patched_tfhd = tbody.to_vec();
                        patched_tfhd[8..16].copy_from_slice(&shifted.to_be_bytes());
                        new_traf_body.extend_from_slice(&wrap_box_auto(b"tfhd", &patched_tfhd)?);
                        continue;
                    }
                }
                new_traf_body.extend_from_slice(traw);
            }
            new_moof_body.extend_from_slice(&wrap_box_auto(b"traf", &new_traf_body)?);
        } else {
            new_moof_body.extend_from_slice(raw);
        }
    }
    wrap_box_auto(b"moof", &new_moof_body)
}

/// Build a patched `moov` box with `udta` replaced and all track chunk offsets
/// rebased by `delta`.
fn build_patched_moov(
    moov_body: &[u8],
    new_udta: &Option<Vec<u8>>,
    input_len: u64,
    moov_start: u64,
    moov_end: u64,
    delta: i64,
) -> R<Vec<u8>> {
    let mut new_body = Vec::with_capacity(moov_body.len() + new_udta.as_ref().map_or(0, Vec::len));
    let mut placed_udta = false;
    for span in parse_boxes_strict(moov_body)? {
        let raw = &moov_body[span.start..span.end];
        let child_body = &moov_body[span.body_start..span.end];
        if span.fourcc == *b"udta" {
            if !placed_udta {
                if let Some(udta) = new_udta {
                    new_body.extend_from_slice(udta);
                }
                placed_udta = true;
            }
        } else if span.fourcc == *b"trak" {
            new_body.extend_from_slice(&rebase_container_box(
                b"trak",
                child_body,
                input_len,
                moov_start,
                moov_end,
                delta,
            )?);
        } else {
            new_body.extend_from_slice(raw);
        }
    }
    if !placed_udta {
        if let Some(udta) = new_udta {
            new_body.extend_from_slice(udta);
        }
    }
    wrap_box_auto(b"moov", &new_body)
}

/// Fold one replacement `udta` into a container and rebase every chunk offset
/// the wider `moov` moves, then verify the result structurally.
///
/// Every `mdat` payload, `ftyp` header, video track, audio track, subtitle
/// track, chapter track, and non-managed `ilst` atom (such as embedded cover
/// artwork) is preserved byte-for-byte. All `stco` and `co64` chunk offsets
/// across every track in `moov` are rebased cleanly, upgrading `stco` to
/// `co64` if shifting crosses the 4 GiB boundary.
pub fn patch_mp4_tags(bytes: &[u8], tags: &TrackTags) -> R<Vec<u8>> {
    patch_mp4_tags_with_cover(bytes, tags, None)
}

/// Losslessly patch playback tags, and optionally a picture, in an MP4, M4A,
/// or MOV container without decoding or re-encoding any media stream.
///
/// A picture replaces the picture the file already carries; a file with no
/// picture keeps the one it already has.
pub fn patch_mp4_tags_with_cover(
    bytes: &[u8],
    tags: &TrackTags,
    cover: Option<&CoverArt>,
) -> R<Vec<u8>> {
    let top = parse_boxes_strict(bytes)?;
    let moov_idx = top
        .iter()
        .position(|b| b.fourcc == *b"moov")
        .ok_or("MP4 file carries no moov box")?;
    let moov_span = top[moov_idx];
    let moov_body = &bytes[moov_span.body_start..moov_span.end];
    let (patched_moov, delta) = patched_movie_header_with_cover(
        moov_body,
        tags,
        cover,
        bytes.len() as u64,
        moov_span.start as u64,
        moov_span.end as u64,
    )?;

    assemble_with_patched_moov(bytes, &top, moov_idx, &moov_span, &patched_moov, delta)
}

fn assemble_with_patched_moov(
    bytes: &[u8],
    top: &[BoxSpan],
    moov_idx: usize,
    moov_span: &BoxSpan,
    patched_moov: &[u8],
    delta: i64,
) -> R<Vec<u8>> {
    let final_len = (bytes.len() as i128 + i128::from(delta))
        .try_into()
        .map_err(|_| "Patched MP4 output size overflow")?;
    let mut out = Vec::with_capacity(final_len);
    for (idx, span) in top.iter().enumerate() {
        if idx == moov_idx {
            out.extend_from_slice(patched_moov);
        } else if span.fourcc == *b"moof" && span.start >= moov_span.end && delta != 0 {
            let rebased = rebase_moof_box(
                &bytes[span.start..span.end],
                &bytes[span.body_start..span.end],
                bytes.len() as u64,
                moov_span.start as u64,
                moov_span.end as u64,
                delta,
            )?;
            out.extend_from_slice(&rebased);
        } else {
            out.extend_from_slice(&bytes[span.start..span.end]);
        }
    }
    parse_boxes_strict(&out)?;
    Ok(out)
}

/// Patch just the movie header so file-backed callers can stream the media data.
pub(crate) fn patched_movie_header(
    moov_body: &[u8],
    tags: &TrackTags,
    input_len: u64,
    start: u64,
    end: u64,
) -> R<(Vec<u8>, i64)> {
    patched_movie_header_with_cover(moov_body, tags, None, input_len, start, end)
}

fn patched_movie_header_with_cover(
    moov_body: &[u8],
    tags: &TrackTags,
    cover: Option<&CoverArt>,
    input_len: u64,
    start: u64,
    end: u64,
) -> R<(Vec<u8>, i64)> {
    let existing_udta_body = udta_body_of(moov_body)?;
    let new_udta = patch_udta_box(existing_udta_body, tags, cover, true, &[], &[])?;
    patched_movie_header_with_udta(moov_body, new_udta, input_len, start, end)
}

fn patched_movie_header_with_udta(
    moov_body: &[u8],
    new_udta: Option<Vec<u8>>,
    input_len: u64,
    start: u64,
    end: u64,
) -> R<(Vec<u8>, i64)> {
    let old_moov_len = i64::try_from(end - start).map_err(|_| "MP4 movie header too large")?;

    // Iterate to a fixed point so any stco -> co64 promotion that widens moov
    // updates all chunk offsets consistently.
    let mut delta: i64 = 0;
    let patched_moov = loop {
        let header = build_patched_moov(moov_body, &new_udta, input_len, start, end, delta)?;
        let next_delta = header.len() as i64 - old_moov_len;
        if next_delta == delta {
            break header;
        }
        // After the initial tag edit the only possible further growth is
        // promotion of a finite number of offset tables to 64-bit offsets.
        if delta != 0 && next_delta < delta {
            return Err("MP4 chunk offset rebase did not converge".into());
        }
        delta = next_delta;
    };

    let verified_top = parse_boxes_strict(&patched_moov)?;
    let verified_moov = verified_top
        .iter()
        .find(|b| b.fourcc == *b"moov")
        .ok_or("Patched MP4 verification failed: missing moov box")?;
    let out_traks = parse_boxes_strict(&patched_moov[verified_moov.body_start..verified_moov.end])?
        .into_iter()
        .filter(|b| b.fourcc == *b"trak")
        .count();
    let in_traks = parse_boxes_strict(moov_body)?
        .into_iter()
        .filter(|b| b.fourcc == *b"trak")
        .count();
    if out_traks != in_traks {
        return Err(format!(
            "Patched MP4 verification failed: expected {in_traks} track(s), found {out_traks}"
        ));
    }
    Ok((patched_moov, delta))
}

/// The `udta` body of one `moov` body, when it carries one.
fn udta_body_of(moov_body: &[u8]) -> R<Option<&[u8]>> {
    Ok(parse_boxes_strict(moov_body)?
        .into_iter()
        .find(|b| b.fourcc == *b"udta")
        .map(|b| &moov_body[b.body_start..b.end]))
}

/// Losslessly patch free-form items in an MP4, M4A, or MOV container without
/// decoding or re-encoding any media stream.
///
/// Every item the caller does not name in `dropped` is kept byte-for-byte, so
/// artwork, chapter markers and the playback tags of a file survive the patch.
/// Each `(key, value)` of `set` is written as a `----` atom under the iTunes
/// namespace. All `stco` and `co64` chunk offsets across every track in `moov`
/// are rebased cleanly, upgrading `stco` to `co64` if shifting crosses the
/// 4 GiB boundary.
pub fn patch_mp4_free_items(
    bytes: &[u8],
    set: &[(String, String)],
    dropped: &[String],
) -> R<Vec<u8>> {
    let top = parse_boxes_strict(bytes)?;
    let moov_idx = top
        .iter()
        .position(|b| b.fourcc == *b"moov")
        .ok_or("MP4 file carries no moov box")?;
    let moov_span = top[moov_idx];
    let moov_body = &bytes[moov_span.body_start..moov_span.end];
    let new_udta = patch_udta_box(
        udta_body_of(moov_body)?,
        &TrackTags::default(),
        None,
        false,
        set,
        dropped,
    )?;
    let (patched_moov, delta) = patched_movie_header_with_udta(
        moov_body,
        new_udta,
        bytes.len() as u64,
        moov_span.start as u64,
        moov_span.end as u64,
    )?;
    assemble_with_patched_moov(bytes, &top, moov_idx, &moov_span, &patched_moov, delta)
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
    write_mp4_audio_with_ftyp(track, tags, codec, bitrate_kbps, build_ftyp(), None)
}

/// Encode one PCM track into the bytes of one M4A file, with the picture the
/// track carries written into the item list.
pub fn write_m4a_with_cover(
    track: &PcmTrack,
    tags: &TrackTags,
    codec: M4aCodec,
    bitrate_kbps: u32,
    cover: Option<&CoverArt>,
) -> R<Vec<u8>> {
    write_mp4_audio_with_ftyp(track, tags, codec, bitrate_kbps, build_ftyp(), cover)
}

/// Encode one PCM track into the bytes of an M4B audiobook / podcast file
/// carrying AAC-LC audio, an `M4B ` `ftyp` major brand, and playback tags.
pub fn write_m4b(track: &PcmTrack, tags: &TrackTags, bitrate_kbps: u32) -> R<Vec<u8>> {
    write_mp4_audio_with_ftyp(track, tags, M4aCodec::Aac, bitrate_kbps, build_ftyp_m4b(), None)
}

fn write_mp4_audio_with_ftyp(
    track: &PcmTrack,
    tags: &TrackTags,
    codec: M4aCodec,
    bitrate_kbps: u32,
    ftyp: Vec<u8>,
    cover: Option<&CoverArt>,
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

    let udta = build_udta(tags, cover);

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
