//! Multi-container linked-media prober for NLE project interchange.
//!
//! Reads real picture geometry, exact rational frame rates, running lengths,
//! audio tracks (channels, sample rates, bit depths), and container type from
//! ISO-BMFF (MP4/MOV/M4V/M4A), Matroska/WebM (MKV/WebM/MKA), RIFF AVI,
//! SMPTE ST 377 MXF (KLV), RIFF WAVE/BWF, AIFF/AIFC, and ASF/WMV files using
//! pure Rust header parsers with bounded reads.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::media_pipeline::mp4::{read_tracks, Mp4Track};
use crate::timeline_edl::{Rational, Timecode};

use super::AudioTrack;

type R<T> = Result<T, String>;

/// Measured container metadata extracted directly from a linked media file.
#[derive(Clone, Debug)]
pub(super) struct ProbedMedia {
    pub container: &'static str,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub frame_rate: Option<Rational>,
    pub duration: Option<Rational>,
    pub audio: Vec<AudioTrack>,
    pub start_timecode: Option<Timecode>,
    pub timecode_drop_frame: Option<bool>,
}

/// Bounded streaming file reader for header probing.
struct HeaderReader {
    file: File,
    length: u64,
}

impl HeaderReader {
    fn open(path: &Path) -> R<Self> {
        let file = File::open(path).map_err(|e| format!("cannot open file: {e}"))?;
        let length = file
            .metadata()
            .map_err(|e| format!("cannot read file metadata: {e}"))?
            .len();
        Ok(Self { file, length })
    }

    fn read_at(&mut self, offset: u64, count: usize) -> R<Vec<u8>> {
        if count == 0 || offset >= self.length {
            return Ok(Vec::new());
        }
        let available = (self.length - offset).min(count as u64) as usize;
        let mut buf = vec![0u8; available];
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("seek failed: {e}"))?;
        self.file
            .read_exact(&mut buf)
            .map_err(|e| format!("read failed: {e}"))?;
        Ok(buf)
    }
}

/// Probe a linked media file by inspecting its container signature (never trusting
/// filename extensions alone).
pub(super) fn probe_media(path: &Path) -> R<ProbedMedia> {
    let mut reader = HeaderReader::open(path)?;
    if reader.length < 12 {
        return Err("file is too small to be a supported media container".to_owned());
    }
    let head = reader.read_at(0, 64)?;

    // 1. Matroska / WebM (EBML magic 0x1A45DFA3)
    if head.len() >= 4 && head[0..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return probe_matroska(&mut reader);
    }

    // 2. RIFF containers: AVI and WAVE/BWF
    if head.len() >= 12 && &head[0..4] == b"RIFF" {
        return match &head[8..12] {
            b"AVI " => probe_avi(&mut reader),
            b"WAVE" => probe_wav(&mut reader),
            other => Err(format!(
                "unsupported RIFF container form {:?}",
                String::from_utf8_lossy(other)
            )),
        };
    }

    // 3. AIFF / AIFC
    if head.len() >= 12 && &head[0..4] == b"FORM" && (&head[8..12] == b"AIFF" || &head[8..12] == b"AIFC")
    {
        return probe_aiff(&mut reader);
    }

    // 4. ASF / WMV
    const ASF_HEADER: [u8; 16] = [
        0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00, 0x62, 0xCE,
        0x6C,
    ];
    if head.len() >= 16 && head[0..16] == ASF_HEADER {
        return probe_asf(&mut reader);
    }

    // 5. SMPTE ST 377 MXF (Header Partition Pack UL, allowing up to 64 KiB run-in)
    if let Some(mxf_offset) = find_mxf_partition(&mut reader)? {
        return probe_mxf(&mut reader, mxf_offset);
    }

    // 6. ISO-BMFF (MP4 / MOV / M4V / M4A)
    if is_isobmff(&head) {
        return probe_isobmff(path, &head);
    }

    Err("unrecognized or unsupported media container".to_owned())
}

fn is_isobmff(head: &[u8]) -> bool {
    if head.len() < 8 {
        return false;
    }
    matches!(
        &head[4..8],
        b"ftyp" | b"moov" | b"wide" | b"free" | b"skip" | b"mdat" | b"pnot"
    )
}

// ---------------------------------------------------------------------------
// ISO-BMFF (MP4 / MOV / M4V / M4A)
// ---------------------------------------------------------------------------

fn probe_isobmff(path: &Path, head: &[u8]) -> R<ProbedMedia> {
    let container = if head.len() >= 12 && &head[4..8] == b"ftyp" && &head[8..12] == b"qt  " {
        "mov"
    } else if head.len() >= 12
        && &head[4..8] == b"ftyp"
        && matches!(&head[8..12], b"M4A " | b"M4B ")
    {
        "m4a"
    } else {
        "mp4"
    };
    let tracks = read_tracks(path)?;
    let enabled: Vec<&Mp4Track> = tracks.iter().filter(|t| t.enabled).collect();
    let picture: Vec<&Mp4Track> = enabled.iter().copied().filter(|t| t.is_video()).collect();
    if picture.len() > 1 {
        return Err("file carries more than one picture track".to_owned());
    }
    let mut width = None;
    let mut height = None;
    let mut frame_rate = None;
    if let Some(track) = picture.first() {
        width = Some(track.width);
        height = Some(track.height);
        frame_rate = Some(
            mp4_picture_rate(track)
                .ok_or_else(|| "the picture track carries no frame rate".to_owned())?,
        );
    }
    let mut longest = Rational::default();
    let mut audio = Vec::new();
    for track in enabled {
        if track.timescale > 0 && track.duration_ticks > 0 {
            if let Some(seconds) =
                Rational::checked_new(track.duration_ticks as i64, track.timescale as i64)
            {
                if seconds > longest {
                    longest = seconds;
                }
            }
        }
        if track.handler == *b"soun" {
            audio.push(AudioTrack {
                channels: u32::from(track.channels),
                sample_rate: track.sample_rate,
                bit_depth: None,
            });
        }
    }
    if picture.is_empty() && audio.is_empty() {
        return Err("file carries neither a picture nor a sound track".to_owned());
    }
    if longest.is_zero() {
        return Err("file carries no running length".to_owned());
    }
    Ok(ProbedMedia {
        container,
        width,
        height,
        frame_rate,
        duration: Some(longest),
        audio,
        start_timecode: None,
        timecode_drop_frame: None,
    })
}

fn mp4_picture_rate(track: &Mp4Track) -> Option<Rational> {
    if track.sample_delta == 0 || track.timescale == 0 {
        return None;
    }
    Rational::checked_new(i64::from(track.timescale), i64::from(track.sample_delta))
}

// ---------------------------------------------------------------------------
// Matroska / WebM (EBML)
// ---------------------------------------------------------------------------

fn read_ebml_id(reader: &mut HeaderReader, position: u64) -> R<Option<(u32, u64)>> {
    let buf = reader.read_at(position, 4)?;
    let Some(&first) = buf.first() else {
        return Ok(None);
    };
    if first == 0 {
        return Ok(None);
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 4 || buf.len() < len {
        return Ok(None);
    }
    let mut id = 0u32;
    for &b in &buf[..len] {
        id = (id << 8) | u32::from(b);
    }
    Ok(Some((id, position + len as u64)))
}

fn read_ebml_size(reader: &mut HeaderReader, position: u64) -> R<Option<(Option<u64>, u64)>> {
    let buf = reader.read_at(position, 8)?;
    let Some(&first) = buf.first() else {
        return Ok(None);
    };
    if first == 0 {
        return Ok(None);
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || buf.len() < len {
        return Ok(None);
    }
    let mask = if len == 8 { 0u8 } else { (1u8 << (8 - len)) - 1 };
    let mut val = u64::from(first & mask);
    let mut all_ones = (first & mask) == mask;
    for &b in &buf[1..len] {
        val = (val << 8) | u64::from(b);
        if b != 0xFF {
            all_ones = false;
        }
    }
    Ok(Some((
        if all_ones { None } else { Some(val) },
        position + len as u64,
    )))
}

fn ebml_id_slice(data: &[u8], pos: usize) -> Option<(u32, usize)> {
    let &first = data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 4 || pos + len > data.len() {
        return None;
    }
    let mut id = 0u32;
    for &b in &data[pos..pos + len] {
        id = (id << 8) | u32::from(b);
    }
    Some((id, pos + len))
}

fn ebml_size_slice(data: &[u8], pos: usize) -> Option<(Option<u64>, usize)> {
    let &first = data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || pos + len > data.len() {
        return None;
    }
    let mask = if len == 8 { 0u8 } else { (1u8 << (8 - len)) - 1 };
    let mut val = u64::from(first & mask);
    let mut all_ones = (first & mask) == mask;
    for &b in &data[pos + 1..pos + len] {
        val = (val << 8) | u64::from(b);
        if b != 0xFF {
            all_ones = false;
        }
    }
    Some((if all_ones { None } else { Some(val) }, pos + len))
}

fn ebml_uint(data: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in data.iter().take(8) {
        v = (v << 8) | u64::from(b);
    }
    v
}

fn ebml_float(data: &[u8]) -> f64 {
    match data.len() {
        8 => f64::from_be_bytes(data.try_into().unwrap_or([0; 8])),
        4 => f64::from(f32::from_be_bytes(data.try_into().unwrap_or([0; 4]))),
        _ => 0.0,
    }
}

/// Convert a Matroska `DefaultDuration` (nanoseconds per frame) into an exact
/// SMPTE rational frame rate when it matches a canonical broadcast/cinema rate,
/// otherwise the exact reduced fraction `1_000_000_000 / ns`.
fn rational_from_frame_nanos(ns: u64) -> Option<Rational> {
    if ns == 0 {
        return None;
    }
    // Check canonical SMPTE rates (nanosecond durations are rounded integers in EBML).
    const STANDARD: [(i64, i64); 10] = [
        (24000, 1001),
        (24, 1),
        (25, 1),
        (30000, 1001),
        (30, 1),
        (48, 1),
        (50, 1),
        (60000, 1001),
        (60, 1),
        (120, 1),
    ];
    for (num, den) in STANDARD {
        let exact_ns = (1_000_000_000_i128 * i128::from(den)) / i128::from(num);
        if (i128::from(ns) - exact_ns).abs() <= 2 {
            return Rational::checked_new(num, den);
        }
    }
    Rational::checked_new(1_000_000_000, i64::try_from(ns).ok()?)
}

fn rational_from_f64_seconds(seconds: f64) -> Option<Rational> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return None;
    }
    // Preserve millisecond / microsecond precision cleanly as an exact fraction.
    let micros = (seconds * 1_000_000.0).round();
    if micros <= 0.0 || micros > i64::MAX as f64 {
        return None;
    }
    Rational::checked_new(micros as i64, 1_000_000)
}

fn probe_matroska(reader: &mut HeaderReader) -> R<ProbedMedia> {
    const MAX_HEADER_ELEMENT: u64 = 16 * 1024 * 1024;
    let mut container = "mkv";
    let mut timestamp_scale = 1_000_000u64;
    let mut raw_duration = 0.0f64;
    let mut video_tracks: Vec<(u32, u32, Option<Rational>)> = Vec::new();
    let mut audio_tracks: Vec<AudioTrack> = Vec::new();
    let mut saw_header = false;
    let mut saw_segment = false;

    let mut pos = 0u64;
    while pos < reader.length {
        let Some((id, after_id)) = read_ebml_id(reader, pos)? else {
            break;
        };
        let Some((size, data_start)) = read_ebml_size(reader, after_id)? else {
            break;
        };
        if id == 0x1A45_DFA3 {
            let Some(sz) = size else {
                return Err("Matroska EBML header has unknown length".to_owned());
            };
            if sz > MAX_HEADER_ELEMENT || data_start.checked_add(sz).is_none_or(|e| e > reader.length)
            {
                return Err("Matroska EBML header extends past end of file".to_owned());
            }
            let payload = reader.read_at(data_start, sz as usize)?;
            let mut ep = 0usize;
            while let Some((eid, a)) = ebml_id_slice(&payload, ep) {
                let Some((esz, d)) = ebml_size_slice(&payload, a) else {
                    break;
                };
                let end = esz
                    .map(|s| d.saturating_add(s as usize).min(payload.len()))
                    .unwrap_or(payload.len());
                if eid == 0x4282 {
                    let doctype = String::from_utf8_lossy(&payload[d..end]);
                    if doctype.trim_end_matches('\0') == "webm" {
                        container = "webm";
                    }
                }
                ep = end;
            }
            saw_header = true;
            pos = data_start + sz;
            continue;
        }
        if id != 0x1853_8067 {
            pos = match size {
                Some(s) => match data_start.checked_add(s) {
                    Some(next) if next <= reader.length => next,
                    _ => break,
                },
                None => break,
            };
            continue;
        }
        saw_segment = true;
        let seg_end = match size {
            Some(s) => data_start.saturating_add(s).min(reader.length),
            None => reader.length,
        };
        let mut child = data_start;
        let mut saw_info = false;
        let mut saw_tracks = false;
        while child < seg_end {
            let Some((cid, after_cid)) = read_ebml_id(reader, child)? else {
                break;
            };
            let Some((csize, cdata)) = read_ebml_size(reader, after_cid)? else {
                break;
            };
            // Stop scanning once Cluster starts if Info and Tracks were already found.
            if cid == 0x1F43_B675 && saw_info && saw_tracks {
                break;
            }
            match cid {
                0x1549_A966 => {
                    let count = csize.unwrap_or(0);
                    if count > MAX_HEADER_ELEMENT
                        || cdata.checked_add(count).is_none_or(|e| e > reader.length)
                    {
                        return Err("Matroska Info element extends past end of file".to_owned());
                    }
                    let payload = reader.read_at(cdata, count as usize)?;
                    let mut p = 0usize;
                    while let Some((iid, a)) = ebml_id_slice(&payload, p) {
                        let Some((isz, d)) = ebml_size_slice(&payload, a) else {
                            break;
                        };
                        let end = isz
                            .map(|s| d.saturating_add(s as usize).min(payload.len()))
                            .unwrap_or(payload.len());
                        match iid {
                            0x2AD7_B1 => timestamp_scale = ebml_uint(&payload[d..end]).max(1),
                            0x4489 => raw_duration = ebml_float(&payload[d..end]),
                            _ => {}
                        }
                        p = end;
                    }
                    saw_info = true;
                }
                0x1654_AE6B => {
                    let count = csize.unwrap_or(0);
                    if count > MAX_HEADER_ELEMENT
                        || cdata.checked_add(count).is_none_or(|e| e > reader.length)
                    {
                        return Err("Matroska Tracks element extends past end of file".to_owned());
                    }
                    let payload = reader.read_at(cdata, count as usize)?;
                    parse_mkv_tracks(&payload, &mut video_tracks, &mut audio_tracks);
                    saw_tracks = true;
                }
                _ => {}
            }
            child = match csize {
                Some(s) => match cdata.checked_add(s) {
                    Some(next) if next > child => next,
                    _ => break,
                },
                None => break,
            };
        }
        break;
    }

    if !saw_header || !saw_segment {
        return Err("file is not a valid Matroska container".to_owned());
    }
    if video_tracks.len() > 1 {
        return Err("Matroska file carries more than one picture track".to_owned());
    }
    if video_tracks.is_empty() && audio_tracks.is_empty() {
        return Err("Matroska file carries neither a picture nor a sound track".to_owned());
    }
    let (width, height, frame_rate) = match video_tracks.first() {
        Some(&(w, h, r)) => (Some(w), Some(h), r),
        None => (None, None, None),
    };
    let duration = if raw_duration > 0.0 {
        let seconds = raw_duration * (timestamp_scale as f64) / 1_000_000_000.0;
        rational_from_f64_seconds(seconds)
    } else {
        None
    };
    Ok(ProbedMedia {
        container,
        width,
        height,
        frame_rate,
        duration,
        audio: audio_tracks,
        start_timecode: None,
        timecode_drop_frame: None,
    })
}

fn parse_mkv_tracks(
    data: &[u8],
    video: &mut Vec<(u32, u32, Option<Rational>)>,
    audio: &mut Vec<AudioTrack>,
) {
    let mut pos = 0usize;
    while let Some((id, after_id)) = ebml_id_slice(data, pos) {
        let Some((size, start)) = ebml_size_slice(data, after_id) else {
            break;
        };
        let end = size
            .map(|s| start.saturating_add(s as usize).min(data.len()))
            .unwrap_or(data.len());
        if id == 0xAE {
            let entry = &data[start..end];
            let mut ep = 0usize;
            let mut track_type = 0u64;
            let mut enabled = true;
            let mut default_dur_ns = 0u64;
            let mut w = 0u32;
            let mut h = 0u32;
            let mut channels = 1u32;
            let mut sample_rate = 8000u32;
            let mut bit_depth = None;
            while let Some((eid, a)) = ebml_id_slice(entry, ep) {
                let Some((esz, d)) = ebml_size_slice(entry, a) else {
                    break;
                };
                let eend = esz
                    .map(|s| d.saturating_add(s as usize).min(entry.len()))
                    .unwrap_or(entry.len());
                let slice = &entry[d..eend];
                match eid {
                    0x83 => track_type = ebml_uint(slice),
                    0xB9 => enabled = ebml_uint(slice) != 0,
                    0x23E3_83 => default_dur_ns = ebml_uint(slice),
                    0xE0 => {
                        let mut vp = 0usize;
                        while let Some((vid, va)) = ebml_id_slice(slice, vp) {
                            let Some((vsz, vd)) = ebml_size_slice(slice, va) else {
                                break;
                            };
                            let vend = vsz
                                .map(|s| vd.saturating_add(s as usize).min(slice.len()))
                                .unwrap_or(slice.len());
                            match vid {
                                0xB0 => w = ebml_uint(&slice[vd..vend]) as u32,
                                0xBA => h = ebml_uint(&slice[vd..vend]) as u32,
                                _ => {}
                            }
                            vp = vend;
                        }
                    }
                    0xE1 => {
                        let mut ap = 0usize;
                        while let Some((aid, aa)) = ebml_id_slice(slice, ap) {
                            let Some((asz, ad)) = ebml_size_slice(slice, aa) else {
                                break;
                            };
                            let aend = asz
                                .map(|s| ad.saturating_add(s as usize).min(slice.len()))
                                .unwrap_or(slice.len());
                            match aid {
                                0xB5 => sample_rate = ebml_float(&slice[ad..aend]).round() as u32,
                                0x9F => channels = ebml_uint(&slice[ad..aend]) as u32,
                                0x6264 => {
                                    let bd = ebml_uint(&slice[ad..aend]) as u32;
                                    if bd > 0 {
                                        bit_depth = Some(bd);
                                    }
                                }
                                _ => {}
                            }
                            ap = aend;
                        }
                    }
                    _ => {}
                }
                ep = eend;
            }
            if enabled {
                match track_type {
                    1 if w > 0 && h > 0 => {
                        video.push((w, h, rational_from_frame_nanos(default_dur_ns)));
                    }
                    2 if channels > 0 && sample_rate > 0 => {
                        audio.push(AudioTrack {
                            channels,
                            sample_rate,
                            bit_depth,
                        });
                    }
                    _ => {}
                }
            }
        }
        pos = end;
    }
}

// ---------------------------------------------------------------------------
// RIFF AVI
// ---------------------------------------------------------------------------

struct RiffChunk {
    fourcc: [u8; 4],
    data: u64,
    size: u64,
}

fn riff_chunks(reader: &mut HeaderReader, start: u64, end: u64) -> R<Vec<RiffChunk>> {
    let mut out = Vec::new();
    let mut pos = start;
    while pos + 8 <= end {
        let hdr = reader.read_at(pos, 8)?;
        if hdr.len() < 8 {
            break;
        }
        let fourcc = [hdr[0], hdr[1], hdr[2], hdr[3]];
        let size = u64::from(u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
        let data = pos + 8;
        let bounded = size.min(end.saturating_sub(data));
        out.push(RiffChunk {
            fourcc,
            data,
            size: bounded,
        });
        let step = 8u64.saturating_add(size).saturating_add(size & 1);
        if step == 0 {
            break;
        }
        pos = pos.saturating_add(step);
    }
    Ok(out)
}

fn probe_avi(reader: &mut HeaderReader) -> R<ProbedMedia> {
    let hdr = reader.read_at(0, 12)?;
    let riff_size = u64::from(u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
    let end = 8u64.saturating_add(riff_size).min(reader.length);

    let mut avih_w = 0u32;
    let mut avih_h = 0u32;
    let mut avih_us_per_frame = 0u32;
    let mut avih_frames = 0u32;

    let mut video_tracks: Vec<(u32, u32, Option<Rational>, Option<Rational>)> = Vec::new();
    let mut audio_tracks: Vec<AudioTrack> = Vec::new();
    let mut longest = Rational::default();

    for chunk in riff_chunks(reader, 12, end)? {
        if &chunk.fourcc != b"LIST" || chunk.size < 4 {
            continue;
        }
        let list_type = reader.read_at(chunk.data, 4)?;
        if list_type.as_slice() != b"hdrl" {
            continue;
        }
        for sub in riff_chunks(reader, chunk.data + 4, chunk.data + chunk.size)? {
            if &sub.fourcc == b"avih" {
                let b = reader.read_at(sub.data, 40)?;
                if b.len() >= 40 {
                    avih_us_per_frame = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    avih_frames = u32::from_le_bytes([b[16], b[17], b[18], b[19]]);
                    avih_w = u32::from_le_bytes([b[32], b[33], b[34], b[35]]);
                    avih_h = u32::from_le_bytes([b[36], b[37], b[38], b[39]]);
                }
            } else if &sub.fourcc == b"LIST" && sub.size >= 4 {
                let kind = reader.read_at(sub.data, 4)?;
                if kind.as_slice() != b"strl" {
                    continue;
                }
                let mut fcc_type = [0u8; 4];
                let mut scale = 0u32;
                let mut rate = 0u32;
                let mut length = 0u32;
                let mut strf_w = 0u32;
                let mut strf_h = 0u32;
                let mut aud_channels = 0u32;
                let mut aud_sr = 0u32;
                let mut aud_bits = None;

                for part in riff_chunks(reader, sub.data + 4, sub.data + sub.size)? {
                    if &part.fourcc == b"strh" {
                        let b = reader.read_at(part.data, 36)?;
                        if b.len() >= 36 {
                            fcc_type = [b[0], b[1], b[2], b[3]];
                            scale = u32::from_le_bytes([b[20], b[21], b[22], b[23]]);
                            rate = u32::from_le_bytes([b[24], b[25], b[26], b[27]]);
                            length = u32::from_le_bytes([b[32], b[33], b[34], b[35]]);
                        }
                    } else if &part.fourcc == b"strf" {
                        if &fcc_type == b"vids" {
                            let b = reader.read_at(part.data, 16)?;
                            if b.len() >= 12 {
                                strf_w = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                                let raw_h = i32::from_le_bytes([b[8], b[9], b[10], b[11]]);
                                strf_h = raw_h.unsigned_abs();
                            }
                        } else if &fcc_type == b"auds" {
                            let b = reader.read_at(part.data, 16)?;
                            if b.len() >= 16 {
                                aud_channels = u32::from(u16::from_le_bytes([b[2], b[3]]));
                                aud_sr = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                                let bits = u32::from(u16::from_le_bytes([b[14], b[15]]));
                                if bits > 0 {
                                    aud_bits = Some(bits);
                                }
                            }
                        }
                    }
                }
                let stream_dur = if scale > 0 && rate > 0 && length > 0 {
                    Rational::checked_new(
                        i64::from(length) * i64::from(scale),
                        i64::from(rate),
                    )
                } else {
                    None
                };
                if let Some(d) = stream_dur {
                    if d > longest {
                        longest = d;
                    }
                }
                if &fcc_type == b"vids" {
                    let w = if strf_w > 0 { strf_w } else { avih_w };
                    let h = if strf_h > 0 { strf_h } else { avih_h };
                    let fps = if scale > 0 && rate > 0 {
                        Rational::checked_new(i64::from(rate), i64::from(scale))
                    } else if avih_us_per_frame > 0 {
                        rational_from_frame_nanos(u64::from(avih_us_per_frame) * 1000)
                    } else {
                        None
                    };
                    video_tracks.push((w, h, fps, stream_dur));
                } else if &fcc_type == b"auds" && aud_channels > 0 && aud_sr > 0 {
                    audio_tracks.push(AudioTrack {
                        channels: aud_channels,
                        sample_rate: aud_sr,
                        bit_depth: aud_bits,
                    });
                }
            }
        }
    }

    if video_tracks.is_empty() && avih_w > 0 && avih_h > 0 {
        let fps = if avih_us_per_frame > 0 {
            rational_from_frame_nanos(u64::from(avih_us_per_frame) * 1000)
        } else {
            None
        };
        let dur = if avih_frames > 0 && avih_us_per_frame > 0 {
            Rational::checked_new(
                i64::from(avih_frames) * i64::from(avih_us_per_frame),
                1_000_000,
            )
        } else {
            None
        };
        video_tracks.push((avih_w, avih_h, fps, dur));
    }

    if video_tracks.len() > 1 {
        return Err("AVI file carries more than one picture track".to_owned());
    }
    if video_tracks.is_empty() && audio_tracks.is_empty() {
        return Err("AVI file carries neither a picture nor a sound track".to_owned());
    }
    if longest.is_zero() && avih_frames > 0 && avih_us_per_frame > 0 {
        if let Some(d) = Rational::checked_new(
            i64::from(avih_frames) * i64::from(avih_us_per_frame),
            1_000_000,
        ) {
            longest = d;
        }
    }
    let (width, height, frame_rate, vdur) = match video_tracks.first() {
        Some(&(w, h, fps, d)) => (Some(w), Some(h), fps, d),
        None => (None, None, None, None),
    };
    let duration = if !longest.is_zero() {
        Some(longest)
    } else {
        vdur
    };
    Ok(ProbedMedia {
        container: "avi",
        width,
        height,
        frame_rate,
        duration,
        audio: audio_tracks,
        start_timecode: None,
        timecode_drop_frame: None,
    })
}

// ---------------------------------------------------------------------------
// SMPTE ST 377 MXF (KLV Header Partition + Primer Pack + Essence Descriptors)
// ---------------------------------------------------------------------------

/// Prefix of every SMPTE ST 377 Partition Pack UL (bytes 0..13).
const MXF_PARTITION_PREFIX: [u8; 13] = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01,
];

/// SMPTE ST 377 Primer Pack UL.
const MXF_PRIMER_PACK_UL: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x05, 0x01, 0x00,
];

/// Prefix of SMPTE ST 377 Header Metadata Local Set keys (2-byte tag, 2-byte len).
const MXF_LOCAL_SET_PREFIX: [u8; 13] = [
    0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0D, 0x01, 0x01, 0x01, 0x01,
];

// Canonical SMPTE Essence Descriptor ULs for primer lookup.
const UL_SAMPLE_RATE: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x06, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
];
const UL_CONTAINER_DURATION: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x06, 0x01, 0x02, 0x00, 0x00, 0x00, 0x00,
];
const UL_DURATION: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x07, 0x02, 0x02, 0x01, 0x01, 0x03, 0x00, 0x00,
];
const UL_STORED_HEIGHT: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x02, 0x01, 0x00, 0x00, 0x00,
];
const UL_STORED_WIDTH: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x02, 0x02, 0x00, 0x00, 0x00,
];
const UL_DISPLAY_HEIGHT: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x01, 0x0B, 0x00, 0x00, 0x00,
];
const UL_DISPLAY_WIDTH: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x05, 0x01, 0x0C, 0x00, 0x00, 0x00,
];
const UL_FRAME_LAYOUT: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x03, 0x01, 0x04, 0x00, 0x00, 0x00,
];
const UL_AUDIO_SAMPLING_RATE: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x02, 0x03, 0x01, 0x01, 0x01, 0x00, 0x00,
];
const UL_AUDIO_SAMPLING_RATE_ALT: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x02, 0x04, 0x02, 0x03, 0x01, 0x02, 0x00, 0x00, 0x00,
];
const UL_CHANNEL_COUNT: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x02, 0x01, 0x01, 0x04, 0x00, 0x00, 0x00,
];
const UL_CHANNEL_COUNT_ALT: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x07, 0x04, 0x02, 0x01, 0x01, 0x05, 0x00, 0x00, 0x00,
];
const UL_QUANTIZATION_BITS: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x04, 0x04, 0x02, 0x03, 0x03, 0x04, 0x00, 0x00, 0x00,
];
const UL_QUANTIZATION_BITS_ALT: [u8; 16] = [
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x04, 0x02, 0x03, 0x03, 0x05, 0x00, 0x00, 0x00,
];

fn find_mxf_partition(reader: &mut HeaderReader) -> R<Option<u64>> {
    let scan_len = reader.length.min(65536) as usize;
    let buf = reader.read_at(0, scan_len)?;
    if buf.len() < 16 {
        return Ok(None);
    }
    for i in 0..=buf.len() - 16 {
        if buf[i..i + 13] == MXF_PARTITION_PREFIX && buf[i + 13] == 0x02 {
            return Ok(Some(i as u64));
        }
    }
    Ok(None)
}

fn read_klv_header(reader: &mut HeaderReader, offset: u64) -> R<Option<([u8; 16], u64, u64)>> {
    if offset + 17 > reader.length {
        return Ok(None);
    }
    let head = reader.read_at(offset, 25)?;
    if head.len() < 17 {
        return Ok(None);
    }
    let mut key = [0u8; 16];
    key.copy_from_slice(&head[0..16]);
    let b0 = head[16];
    if b0 < 0x80 {
        return Ok(Some((key, offset + 17, u64::from(b0))));
    }
    let len_bytes = (b0 & 0x7F) as usize;
    if len_bytes == 0 || len_bytes > 8 || head.len() < 17 + len_bytes {
        return Err("invalid MXF BER length".to_owned());
    }
    let mut val = 0u64;
    for &b in &head[17..17 + len_bytes] {
        val = (val << 8) | u64::from(b);
    }
    Ok(Some((key, offset + 17 + len_bytes as u64, val)))
}

fn read_be_u32(slice: &[u8]) -> Option<u32> {
    Some(u32::from_be_bytes(slice.get(0..4)?.try_into().ok()?))
}

fn read_be_i32(slice: &[u8]) -> Option<i32> {
    Some(i32::from_be_bytes(slice.get(0..4)?.try_into().ok()?))
}

fn read_be_i64(slice: &[u8]) -> Option<i64> {
    Some(i64::from_be_bytes(slice.get(0..8)?.try_into().ok()?))
}

fn read_be_u16(slice: &[u8]) -> Option<u16> {
    Some(u16::from_be_bytes(slice.get(0..2)?.try_into().ok()?))
}

fn read_be_rational(slice: &[u8]) -> Option<Rational> {
    let num = read_be_i32(slice.get(0..4)?)?;
    let den = read_be_i32(slice.get(4..8)?)?;
    if num <= 0 || den <= 0 {
        return None;
    }
    Rational::checked_new(i64::from(num), i64::from(den))
}

fn probe_mxf(reader: &mut HeaderReader, start_offset: u64) -> R<ProbedMedia> {
    const MAX_HEADER_SCAN: u64 = 16 * 1024 * 1024;
    let Some((part_key, part_data, part_len)) = read_klv_header(reader, start_offset)? else {
        return Err("truncated MXF header partition".to_owned());
    };
    if part_key[0..13] != MXF_PARTITION_PREFIX || part_key[13] != 0x02 {
        return Err("file does not begin with an MXF header partition".to_owned());
    }
    let part_payload = reader.read_at(part_data, (part_len as usize).min(128))?;
    let header_byte_count = if part_payload.len() >= 56 {
        u64::from_be_bytes(part_payload[40..48].try_into().unwrap_or([0; 8]))
    } else {
        0
    };
    let mut pos = part_data.saturating_add(part_len);
    let scan_limit = if header_byte_count > 0 {
        pos.saturating_add(header_byte_count.min(MAX_HEADER_SCAN))
            .min(reader.length)
    } else {
        pos.saturating_add(MAX_HEADER_SCAN).min(reader.length)
    };

    let mut primer: BTreeMap<u16, [u8; 16]> = BTreeMap::new();
    let mut video_tracks: Vec<(u32, u32, Option<Rational>, Option<Rational>)> = Vec::new();
    let mut audio_tracks: Vec<(AudioTrack, Option<Rational>)> = Vec::new();
    let mut longest = Rational::default();
    let mut start_tc: Option<Timecode> = None;
    let mut tc_drop: Option<bool> = None;

    while pos + 17 <= scan_limit {
        let Some((key, data_start, len)) = read_klv_header(reader, pos)? else {
            break;
        };
        let Some(next_pos) = data_start.checked_add(len) else {
            break;
        };
        if next_pos > reader.length {
            break;
        }
        // Stop if another partition pack or essence container begins.
        if key[0..13] == MXF_PARTITION_PREFIX && matches!(key[13], 0x03 | 0x04) {
            break;
        }
        if key == MXF_PRIMER_PACK_UL && len <= 1024 * 1024 {
            let payload = reader.read_at(data_start, len as usize)?;
            if payload.len() >= 8 {
                let count = read_be_u32(&payload[0..4]).unwrap_or(0) as usize;
                let item_len = read_be_u32(&payload[4..8]).unwrap_or(18) as usize;
                if item_len == 18 {
                    for i in 0..count {
                        let base = 8 + i * 18;
                        if base + 18 > payload.len() {
                            break;
                        }
                        let tag = u16::from_be_bytes([payload[base], payload[base + 1]]);
                        let mut ul = [0u8; 16];
                        ul.copy_from_slice(&payload[base + 2..base + 18]);
                        primer.insert(tag, ul);
                    }
                }
            }
        } else if key[0..13] == MXF_LOCAL_SET_PREFIX && key[13] == 0x01 && len <= 1024 * 1024 {
            let set_class = key[14];
            let payload = reader.read_at(data_start, len as usize)?;
            let tags = parse_mxf_local_set(&payload);
            let resolve_tag = |tag: u16| -> Option<[u8; 16]> { primer.get(&tag).copied() };

            // Picture Essence Descriptors: GenericPicture (0x27), CDCI (0x28), RGBA (0x29), MPEGVideo (0x51)
            if matches!(set_class, 0x27 | 0x28 | 0x29 | 0x51) {
                let mut stored_w = 0u32;
                let mut stored_h = 0u32;
                let mut display_w = 0u32;
                let mut display_h = 0u32;
                let mut frame_layout = 0u8;
                let mut sample_rate = None;
                let mut container_duration = None;

                for (tag, val) in &tags {
                    let ul = resolve_tag(*tag);
                    if *tag == 0x3203 || ul == Some(UL_STORED_WIDTH) {
                        stored_w = read_be_u32(val).unwrap_or(0);
                    } else if *tag == 0x3202 || ul == Some(UL_STORED_HEIGHT) {
                        stored_h = read_be_u32(val).unwrap_or(0);
                    } else if *tag == 0x3208 || ul == Some(UL_DISPLAY_WIDTH) {
                        display_w = read_be_u32(val).unwrap_or(0);
                    } else if *tag == 0x3209 || ul == Some(UL_DISPLAY_HEIGHT) {
                        display_h = read_be_u32(val).unwrap_or(0);
                    } else if *tag == 0x320C || ul == Some(UL_FRAME_LAYOUT) {
                        frame_layout = val.first().copied().unwrap_or(0);
                    } else if *tag == 0x3001 || ul == Some(UL_SAMPLE_RATE) {
                        sample_rate = read_be_rational(val);
                    } else if *tag == 0x3002
                        || *tag == 0x0202
                        || ul == Some(UL_CONTAINER_DURATION)
                        || ul == Some(UL_DURATION)
                    {
                        container_duration = read_be_i64(val).filter(|&d| d > 0);
                    }
                }
                let mut w = if display_w > 0 { display_w } else { stored_w };
                let mut h = if display_h > 0 { display_h } else { stored_h };
                // Separate fields (frame layout == 1) store field height rather than frame height.
                if frame_layout == 1 && display_h == 0 && stored_h > 0 {
                    h = stored_h.saturating_mul(2);
                }
                if w == 0 {
                    w = stored_w;
                }
                let dur = match (container_duration, sample_rate) {
                    (Some(d), Some(r)) => Rational::from_int(d).checked_div(&r),
                    _ => None,
                };
                if let Some(d) = dur {
                    if d > longest {
                        longest = d;
                    }
                }
                if w > 0 && h > 0 {
                    video_tracks.push((w, h, sample_rate, dur));
                }
            }
            // Sound Essence Descriptors: GenericSound (0x42), AES3 (0x47), WaveAudio/PCM (0x48)
            else if matches!(set_class, 0x42 | 0x47 | 0x48) {
                let mut sample_rate = None;
                let mut edit_rate = None;
                let mut channels = 0u32;
                let mut bit_depth = None;
                let mut container_duration = None;

                for (tag, val) in &tags {
                    let ul = resolve_tag(*tag);
                    if *tag == 0x3D03
                        || ul == Some(UL_AUDIO_SAMPLING_RATE)
                        || ul == Some(UL_AUDIO_SAMPLING_RATE_ALT)
                    {
                        sample_rate = read_be_rational(val);
                    } else if *tag == 0x3001 || ul == Some(UL_SAMPLE_RATE) {
                        edit_rate = read_be_rational(val);
                    } else if *tag == 0x3D07
                        || ul == Some(UL_CHANNEL_COUNT)
                        || ul == Some(UL_CHANNEL_COUNT_ALT)
                    {
                        channels = read_be_u32(val)
                            .or_else(|| read_be_u16(val).map(u32::from))
                            .unwrap_or(0);
                    } else if *tag == 0x3D01
                        || ul == Some(UL_QUANTIZATION_BITS)
                        || ul == Some(UL_QUANTIZATION_BITS_ALT)
                    {
                        let bd = read_be_u32(val)
                            .or_else(|| read_be_u16(val).map(u32::from))
                            .unwrap_or(0);
                        if bd > 0 {
                            bit_depth = Some(bd);
                        }
                    } else if *tag == 0x3002
                        || *tag == 0x0202
                        || ul == Some(UL_CONTAINER_DURATION)
                        || ul == Some(UL_DURATION)
                    {
                        container_duration = read_be_i64(val).filter(|&d| d > 0);
                    }
                }
                let hz = sample_rate
                    .or(edit_rate)
                    .map(|r| r.round().max(0) as u32)
                    .unwrap_or(0);
                let dur = match (container_duration, edit_rate.or(sample_rate)) {
                    (Some(d), Some(r)) => Rational::from_int(d).checked_div(&r),
                    _ => None,
                };
                if let Some(d) = dur {
                    if d > longest {
                        longest = d;
                    }
                }
                if channels > 0 && hz > 0 {
                    audio_tracks.push((
                        AudioTrack {
                            channels,
                            sample_rate: hz,
                            bit_depth,
                        },
                        dur,
                    ));
                }
            }
            // Timecode Component (0x14)
            else if set_class == 0x14 && start_tc.is_none() {
                let mut start_pos: Option<i64> = None;
                let mut rounded_tb: Option<u16> = None;
                let mut drop_flag: Option<bool> = None;
                for (tag, val) in &tags {
                    match *tag {
                        0x1501 => start_pos = read_be_i64(val),
                        0x1502 => rounded_tb = read_be_u16(val),
                        0x1503 => drop_flag = val.first().map(|&b| b != 0),
                        _ => {}
                    }
                }
                if let (Some(pos_frames), Some(tb_fps)) = (start_pos, rounded_tb) {
                    if pos_frames >= 0 && tb_fps > 0 {
                        let df = drop_flag.unwrap_or(false);
                        let tb_rat = if df && matches!(tb_fps, 30 | 60) {
                            Rational::new(i64::from(tb_fps) * 1000, 1001)
                        } else {
                            Rational::from_int(i64::from(tb_fps))
                        };
                        let grid = crate::timeline_edl::Timebase::new(tb_rat);
                        if let Ok(tc) = grid.timecode_with(pos_frames, df && grid.drop_frame()) {
                            start_tc = Some(tc);
                            tc_drop = Some(df && grid.drop_frame());
                        }
                    }
                }
            }
        }
        pos = next_pos;
    }

    if video_tracks.len() > 1 {
        return Err("MXF file carries more than one picture essence descriptor".to_owned());
    }
    if video_tracks.is_empty() && audio_tracks.is_empty() {
        return Err("MXF file carries neither a picture nor a sound essence descriptor".to_owned());
    }
    let (width, height, frame_rate, vdur) = match video_tracks.first() {
        Some(&(w, h, r, d)) => (Some(w), Some(h), r, d),
        None => (None, None, None, None),
    };
    let duration = if !longest.is_zero() {
        Some(longest)
    } else {
        vdur.or_else(|| audio_tracks.iter().find_map(|(_, d)| *d))
    };
    Ok(ProbedMedia {
        container: "mxf",
        width,
        height,
        frame_rate,
        duration,
        audio: audio_tracks.into_iter().map(|(a, _)| a).collect(),
        start_timecode: start_tc,
        timecode_drop_frame: tc_drop,
    })
}

fn parse_mxf_local_set(data: &[u8]) -> Vec<(u16, &[u8])> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= data.len() {
        let tag = u16::from_be_bytes([data[pos], data[pos + 1]]);
        let len = u16::from_be_bytes([data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        if pos + len > data.len() {
            break;
        }
        out.push((tag, &data[pos..pos + len]));
        pos += len;
    }
    out
}

// ---------------------------------------------------------------------------
// RIFF WAVE / Broadcast WAV (BWF)
// ---------------------------------------------------------------------------

fn probe_wav(reader: &mut HeaderReader) -> R<ProbedMedia> {
    let hdr = reader.read_at(0, 12)?;
    let riff_size = u64::from(u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
    let end = 8u64.saturating_add(riff_size).min(reader.length);

    let mut channels = 0u32;
    let mut sample_rate = 0u32;
    let mut block_align = 0u32;
    let mut bit_depth = None;
    let mut data_bytes = 0u64;

    for chunk in riff_chunks(reader, 12, end)? {
        if &chunk.fourcc == b"fmt " {
            let b = reader.read_at(chunk.data, 16)?;
            if b.len() >= 16 {
                channels = u32::from(u16::from_le_bytes([b[2], b[3]]));
                sample_rate = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                block_align = u32::from(u16::from_le_bytes([b[12], b[13]]));
                let bits = u32::from(u16::from_le_bytes([b[14], b[15]]));
                if bits > 0 {
                    bit_depth = Some(bits);
                }
            }
        } else if &chunk.fourcc == b"data" {
            data_bytes = chunk.size;
        }
    }
    if channels == 0 || sample_rate == 0 {
        return Err("WAVE file carries no valid format chunk".to_owned());
    }
    let duration = if block_align > 0 && data_bytes > 0 {
        let frames = data_bytes / u64::from(block_align);
        Rational::checked_new(i64::try_from(frames).unwrap_or(0), i64::from(sample_rate))
    } else {
        None
    };
    Ok(ProbedMedia {
        container: "wav",
        width: None,
        height: None,
        frame_rate: None,
        duration,
        audio: vec![AudioTrack {
            channels,
            sample_rate,
            bit_depth,
        }],
        start_timecode: None,
        timecode_drop_frame: None,
    })
}

// ---------------------------------------------------------------------------
// AIFF / AIFC
// ---------------------------------------------------------------------------

fn decode_ieee754_extended(bytes: &[u8; 10]) -> Option<u32> {
    let exponent = (u16::from_be_bytes([bytes[0], bytes[1]]) & 0x7FFF) as i32;
    let mantissa = u64::from_be_bytes([
        bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9],
    ]);
    if exponent == 0 && mantissa == 0 {
        return None;
    }
    let shift = exponent - 16383 - 63;
    let value = (mantissa as f64) * 2f64.powi(shift);
    if !value.is_finite() || value <= 0.0 || value > u32::MAX as f64 {
        return None;
    }
    Some(value.round() as u32)
}

fn probe_aiff(reader: &mut HeaderReader) -> R<ProbedMedia> {
    let hdr = reader.read_at(0, 12)?;
    let form_size = u64::from(u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
    let end = 8u64.saturating_add(form_size).min(reader.length);

    let mut pos = 12u64;
    let mut channels = 0u32;
    let mut num_frames = 0u32;
    let mut sample_rate = 0u32;
    let mut bit_depth = None;

    while pos + 8 <= end {
        let ch = reader.read_at(pos, 8)?;
        if ch.len() < 8 {
            break;
        }
        let id = [ch[0], ch[1], ch[2], ch[3]];
        let size = u64::from(u32::from_be_bytes([ch[4], ch[5], ch[6], ch[7]]));
        if &id == b"COMM" && size >= 18 {
            let body = reader.read_at(pos + 8, 18)?;
            if body.len() >= 18 {
                channels = u32::from(u16::from_be_bytes([body[0], body[1]]));
                num_frames = u32::from_be_bytes([body[2], body[3], body[4], body[5]]);
                let bits = u32::from(u16::from_be_bytes([body[6], body[7]]));
                if bits > 0 {
                    bit_depth = Some(bits);
                }
                let mut ext = [0u8; 10];
                ext.copy_from_slice(&body[8..18]);
                sample_rate = decode_ieee754_extended(&ext).unwrap_or(0);
            }
            break;
        }
        pos = pos
            .saturating_add(8)
            .saturating_add(size)
            .saturating_add(size & 1);
    }
    if channels == 0 || sample_rate == 0 {
        return Err("AIFF file carries no valid COMM chunk".to_owned());
    }
    let duration = if num_frames > 0 {
        Rational::checked_new(i64::from(num_frames), i64::from(sample_rate))
    } else {
        None
    };
    Ok(ProbedMedia {
        container: "aiff",
        width: None,
        height: None,
        frame_rate: None,
        duration,
        audio: vec![AudioTrack {
            channels,
            sample_rate,
            bit_depth,
        }],
        start_timecode: None,
        timecode_drop_frame: None,
    })
}

// ---------------------------------------------------------------------------
// ASF / WMV
// ---------------------------------------------------------------------------

fn probe_asf(reader: &mut HeaderReader) -> R<ProbedMedia> {
    const ASF_FILE_PROPERTIES: [u8; 16] = [
        0xA1, 0xDC, 0xAB, 0x8C, 0x47, 0xA9, 0xCF, 0x11, 0x8E, 0xE4, 0x00, 0xC0, 0x0C, 0x20, 0x53,
        0x65,
    ];
    const ASF_STREAM_PROPERTIES: [u8; 16] = [
        0x91, 0x07, 0xDC, 0xB7, 0xB7, 0xA9, 0xCF, 0x11, 0x8E, 0xE6, 0x00, 0xC0, 0x0C, 0x20, 0x53,
        0x65,
    ];
    const ASF_VIDEO_MEDIA: [u8; 16] = [
        0xC0, 0xEF, 0x19, 0xBC, 0x4D, 0x5B, 0x11, 0xCF, 0xA8, 0xFD, 0x00, 0x80, 0x5F, 0x5C, 0x44,
        0x2B,
    ];
    const ASF_AUDIO_MEDIA: [u8; 16] = [
        0x40, 0x9E, 0x69, 0xF8, 0x4D, 0x5B, 0x11, 0xCF, 0xA8, 0xFD, 0x00, 0x80, 0x5F, 0x5C, 0x44,
        0x2B,
    ];

    let header = reader.read_at(0, 30)?;
    if header.len() < 30 {
        return Err("ASF header is truncated".to_owned());
    }
    let header_size = u64::from_le_bytes(header[16..24].try_into().unwrap_or([0; 8]));
    if header_size < 30 || header_size > reader.length {
        return Err("ASF header size is invalid".to_owned());
    }

    let mut width = None;
    let mut height = None;
    let mut play_duration_100ns = 0u64;
    let mut preroll_ms = 0u64;
    let mut audio = Vec::new();

    let mut pos = 30u64;
    while pos + 24 <= header_size {
        let obj = reader.read_at(pos, 24)?;
        if obj.len() < 24 {
            break;
        }
        let size = u64::from_le_bytes(obj[16..24].try_into().unwrap_or([0; 8]));
        if size < 24 || pos.checked_add(size).is_none_or(|e| e > header_size) {
            return Err("ASF child object has invalid bounds".to_owned());
        }
        let body = pos + 24;
        if obj[0..16] == ASF_FILE_PROPERTIES {
            let b = reader.read_at(body, 64)?;
            if b.len() >= 64 {
                play_duration_100ns = u64::from_le_bytes(b[40..48].try_into().unwrap_or([0; 8]));
                preroll_ms = u64::from_le_bytes(b[56..64].try_into().unwrap_or([0; 8]));
            }
        } else if obj[0..16] == ASF_STREAM_PROPERTIES {
            let b = reader.read_at(body, 54)?;
            if b.len() >= 54 {
                let type_len = u32::from_le_bytes([b[40], b[41], b[42], b[43]]) as usize;
                let type_data = reader.read_at(body + 54, type_len.min(128))?;
                if b[0..16] == ASF_VIDEO_MEDIA && type_data.len() >= 11 {
                    let w = u32::from_le_bytes([
                        type_data[0],
                        type_data[1],
                        type_data[2],
                        type_data[3],
                    ]);
                    let h = u32::from_le_bytes([
                        type_data[4],
                        type_data[5],
                        type_data[6],
                        type_data[7],
                    ]);
                    if w > 0 && h > 0 {
                        width = Some(w);
                        height = Some(h);
                    }
                } else if b[0..16] == ASF_AUDIO_MEDIA && type_data.len() >= 16 {
                    let channels = u32::from(u16::from_le_bytes([type_data[2], type_data[3]]));
                    let sample_rate = u32::from_le_bytes([
                        type_data[4],
                        type_data[5],
                        type_data[6],
                        type_data[7],
                    ]);
                    let bits = u32::from(u16::from_le_bytes([type_data[14], type_data[15]]));
                    if channels > 0 && sample_rate > 0 {
                        audio.push(AudioTrack {
                            channels,
                            sample_rate,
                            bit_depth: if bits > 0 { Some(bits) } else { None },
                        });
                    }
                }
            }
        }
        pos += size;
    }

    if width.is_none() && audio.is_empty() {
        return Err("ASF file carries neither a picture nor a sound stream".to_owned());
    }
    let effective_100ns = play_duration_100ns.saturating_sub(preroll_ms.saturating_mul(10_000));
    let duration = if effective_100ns > 0 {
        Rational::checked_new(
            i64::try_from(effective_100ns).unwrap_or(0),
            10_000_000,
        )
    } else {
        None
    };
    Ok(ProbedMedia {
        container: "asf",
        width,
        height,
        frame_rate: None,
        duration,
        audio,
        start_timecode: None,
        timecode_drop_frame: None,
    })
}
