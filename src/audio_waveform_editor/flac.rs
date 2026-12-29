//! Pure-Rust RFC 9639 lossless FLAC and RFC 3533 / RFC 9639 Ogg FLAC decoder.
//!
//! Supports:
//! - Standalone FLAC (`fLaC`, with optional leading ID3v2 tag) and all
//!   RFC 9639 metadata blocks (`STREAMINFO`, `PADDING`, `APPLICATION`,
//!   `SEEKTABLE`, `VORBIS_COMMENT`, `CUESHEET`, `PICTURE`).
//! - Ogg-encapsulated FLAC (`OggS` pages with RFC 3533 CRC-32 verification,
//!   multi-segment and cross-page packet reassembly, and RFC 9639 Section 10
//!   identification/metadata headers).
//! - All subframe coding modes: `CONSTANT`, `VERBATIM`, `FIXED` (orders 0..=4),
//!   and `LPC` FIR linear prediction (orders 1..=32), including wasted
//!   bits-per-sample (`k` unary-coded trailing zero bits).
//! - Both `Rice` (4-bit parameter, escape `0b1111`) and `Rice2` (5-bit
//!   parameter, escape `0b11111`) residual partitions, including unencoded
//!   escape partitions.
//! - Independent 1..=8 channel layouts plus stereo decorrelation modes:
//!   Left-Side (`1000`), Side-Right (`1001`), and Mid-Side (`1010`) with full
//!   `bps + 1` side-channel precision.
//! - 4..=32 bits per sample (including 8-bit, 12-bit, 16-bit, 20-bit, 24-bit,
//!   and 32-bit PCM), frame header CRC-8, frame footer CRC-16, `STREAMINFO`
//!   total-sample count, and `STREAMINFO` 16-byte PCM MD5 digest verification.
//! - Bounded deterministic multicore frame decoding across CPU cores when
//!   independent frame packets (Ogg FLAC or valid `SEEKTABLE`-indexed standalone
//!   FLAC) are available.

use std::path::Path;

use super::{AudioBuffer, Md5Hasher, R};

// ---------------------------------------------------------------------------
// Lookup-table CRCs (RFC 9639 CRC-8 0x07, CRC-16 0x8005; RFC 3533 Ogg 0x04C11DB7)
// ---------------------------------------------------------------------------

const CRC8_TABLE: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u8;
        let mut bit = 0;
        while bit < 8 {
            crc = if (crc & 0x80) != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

const CRC16_TABLE: [u16; 256] = {
    let mut table = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            crc = if (crc & 0x8000) != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

const OGG_CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            crc = if (crc & 0x8000_0000) != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

#[inline]
fn crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &b in data {
        crc = CRC8_TABLE[(crc ^ b) as usize];
    }
    crc
}

#[inline]
fn crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &b in data {
        crc = (crc << 8) ^ CRC16_TABLE[((crc >> 8) as u8 ^ b) as usize];
    }
    crc
}

#[inline]
fn ogg_crc32_slices(head: &[u8], tail: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in head {
        crc = (crc << 8) ^ OGG_CRC32_TABLE[((crc >> 24) as u8 ^ b) as usize];
    }
    for _ in 0..4 {
        crc = (crc << 8) ^ OGG_CRC32_TABLE[(crc >> 24) as usize];
    }
    for &b in tail {
        crc = (crc << 8) ^ OGG_CRC32_TABLE[((crc >> 24) as u8 ^ b) as usize];
    }
    crc
}

// ---------------------------------------------------------------------------
// Stream detection and public entry points
// ---------------------------------------------------------------------------

/// Skip one or more leading ID3v2 tags before a standalone `fLaC` stream marker.
fn skip_id3v2_tags(data: &[u8]) -> usize {
    let mut off = 0usize;
    while off + 10 <= data.len()
        && &data[off..off + 3] == b"ID3"
        && data[off + 6] < 0x80
        && data[off + 7] < 0x80
        && data[off + 8] < 0x80
        && data[off + 9] < 0x80
    {
        let body = (usize::from(data[off + 6]) << 21)
            | (usize::from(data[off + 7]) << 14)
            | (usize::from(data[off + 8]) << 7)
            | usize::from(data[off + 9]);
        let footer = if data[off + 5] & 0x10 != 0 { 10 } else { 0 };
        let next = off.saturating_add(10).saturating_add(body).saturating_add(footer);
        if next > data.len() || next == off {
            break;
        }
        off = next;
    }
    off
}

/// Whether `bytes` begins with a standalone FLAC stream (`fLaC`, optionally after ID3v2)
/// or an Ogg container carrying an Ogg FLAC logical bitstream (`OggS` + `\x7FFLAC`).
pub fn looks_like_flac(bytes: &[u8]) -> bool {
    let off = skip_id3v2_tags(bytes);
    if bytes.len() >= off + 4 && &bytes[off..off + 4] == b"fLaC" {
        return true;
    }
    if bytes.len() >= 28 && &bytes[..4] == b"OggS" {
        return ogg_contains_flac_bos(bytes);
    }
    false
}

fn ogg_contains_flac_bos(bytes: &[u8]) -> bool {
    let mut pos = 0usize;
    while pos + 27 <= bytes.len() {
        if &bytes[pos..pos + 4] != b"OggS" || bytes[pos + 4] != 0 {
            return false;
        }
        let header_type = bytes[pos + 5];
        let nsegs = usize::from(bytes[pos + 26]);
        if pos + 27 + nsegs > bytes.len() {
            return false;
        }
        let segs = &bytes[pos + 27..pos + 27 + nsegs];
        let payload_len: usize = segs.iter().map(|&s| usize::from(s)).sum();
        let payload_start = pos + 27 + nsegs;
        if payload_start + payload_len > bytes.len() {
            return false;
        }
        if (header_type & 0x02) != 0 {
            let payload = &bytes[payload_start..payload_start + payload_len];
            if payload.len() >= 13 && &payload[0..5] == b"\x7FFLAC" && &payload[9..13] == b"fLaC" {
                return true;
            }
        } else {
            // Once past all BOS pages at the start of an Ogg stream, stop scanning.
            break;
        }
        pos = payload_start + payload_len;
    }
    false
}

/// Decode a standalone `.flac` or Ogg FLAC (`.ogg`) byte slice into an `AudioBuffer`.
pub fn decode_flac(bytes: &[u8]) -> R<AudioBuffer> {
    let off = skip_id3v2_tags(bytes);
    if bytes.len() >= off + 4 && &bytes[off..off + 4] == b"fLaC" {
        return decode_standalone_flac(&bytes[off..]);
    }
    if bytes.starts_with(b"OggS") {
        return decode_ogg_flac(bytes);
    }
    Err("source is neither a standalone FLAC stream nor an Ogg FLAC container".to_string())
}

/// Header-only summary probed from the start of a standalone FLAC or Ogg FLAC
/// file so R16 budget admission can run before buffering the entire file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlacStreamSummary {
    pub sample_rate: u32,
    pub channels: usize,
    pub bits_per_sample: u32,
    pub total_samples: u64,
}

/// Probe `STREAMINFO` from the leading header bytes of a standalone FLAC or
/// Ogg FLAC stream without decoding audio frames.
pub fn probe_flac_header(bytes: &[u8]) -> R<FlacStreamSummary> {
    let off = skip_id3v2_tags(bytes);
    if bytes.len() >= off + 42 && &bytes[off..off + 4] == b"fLaC" {
        let bh = bytes[off + 4];
        if (bh & 0x7F) != 0 {
            return Err("first FLAC metadata block must be STREAMINFO".to_string());
        }
        let len = (usize::from(bytes[off + 5]) << 16)
            | (usize::from(bytes[off + 6]) << 8)
            | usize::from(bytes[off + 7]);
        if len != 34 || bytes.len() < off + 8 + 34 {
            return Err("truncated FLAC STREAMINFO block".to_string());
        }
        let info = StreamInfo::parse(&bytes[off + 8..off + 42])?;
        return Ok(FlacStreamSummary {
            sample_rate: info.sample_rate,
            channels: info.channels,
            bits_per_sample: info.bits_per_sample,
            total_samples: info.total_samples,
        });
    }
    if bytes.len() >= 28 && &bytes[..4] == b"OggS" {
        let mut pos = 0usize;
        while pos + 27 <= bytes.len() {
            if &bytes[pos..pos + 4] != b"OggS" || bytes[pos + 4] != 0 {
                break;
            }
            let header_type = bytes[pos + 5];
            let nsegs = usize::from(bytes[pos + 26]);
            if pos + 27 + nsegs > bytes.len() {
                break;
            }
            let payload_len: usize = bytes[pos + 27..pos + 27 + nsegs]
                .iter()
                .map(|&s| usize::from(s))
                .sum();
            let payload_start = pos + 27 + nsegs;
            if payload_start + payload_len > bytes.len() {
                break;
            }
            if (header_type & 0x02) != 0 {
                let payload = &bytes[payload_start..payload_start + payload_len];
                if payload.len() >= 51
                    && &payload[0..5] == b"\x7FFLAC"
                    && &payload[9..13] == b"fLaC"
                {
                    let info = StreamInfo::parse(&payload[17..51])?;
                    return Ok(FlacStreamSummary {
                        sample_rate: info.sample_rate,
                        channels: info.channels,
                        bits_per_sample: info.bits_per_sample,
                        total_samples: info.total_samples,
                    });
                }
            } else {
                break;
            }
            pos = payload_start + payload_len;
        }
    }
    Err("header does not carry a complete FLAC STREAMINFO block".to_string())
}

/// Read and decode a standalone `.flac` or Ogg FLAC (`.ogg`) file from disk
/// under the active R16 memory budget.
pub fn read_flac(path: &Path) -> R<AudioBuffer> {
    use std::io::Read;
    let file_len = std::fs::metadata(path)
        .map_err(|error| format!("cannot inspect {}: {error}", path.display()))?
        .len();
    let mut file = std::fs::File::open(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let mut head = [0u8; 4096];
    let n = file
        .read(&mut head)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let decoded_est = probe_flac_header(&head[..n])
        .ok()
        .and_then(|s| super::estimate_decoded_buffer_bytes(s.total_samples, s.channels).ok())
        .unwrap_or_else(|| file_len.saturating_mul(4));
    let _guard = super::WaveformBudgetGuard::admit("flac_read", file_len.saturating_add(decoded_est))?;

    let mut bytes = Vec::new();
    let total_usize = usize::try_from(file_len)
        .map_err(|_| format!("{} exceeds addressable memory", path.display()))?;
    bytes
        .try_reserve_exact(total_usize)
        .map_err(|_| format!("unable to allocate memory to read {}", path.display()))?;
    bytes.extend_from_slice(&head[..n]);
    file.read_to_end(&mut bytes)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    decode_flac(&bytes)
}

// ---------------------------------------------------------------------------
// STREAMINFO and metadata parsing
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct StreamInfo {
    max_block_size: u16,
    sample_rate: u32,
    channels: usize,
    bits_per_sample: u32,
    total_samples: u64,
    md5: [u8; 16],
}

impl StreamInfo {
    fn parse(block: &[u8]) -> R<Self> {
        if block.len() != 34 {
            return Err(format!(
                "FLAC STREAMINFO block must be 34 bytes, got {}",
                block.len()
            ));
        }
        let min_block_size = u16::from_be_bytes([block[0], block[1]]);
        let max_block_size = u16::from_be_bytes([block[2], block[3]]);
        if min_block_size < 16 || max_block_size < min_block_size {
            return Err(format!(
                "invalid FLAC STREAMINFO block size bounds ({min_block_size}..={max_block_size})"
            ));
        }
        let packed = u64::from_be_bytes([
            block[10], block[11], block[12], block[13], block[14], block[15], block[16], block[17],
        ]);
        let sample_rate = ((packed >> 44) & 0xF_FFFF) as u32;
        let channels = (((packed >> 41) & 0x07) as usize) + 1;
        let bits_per_sample = (((packed >> 36) & 0x1F) as u32) + 1;
        let total_samples = packed & 0xF_FFFF_FFFF;
        if sample_rate == 0 || sample_rate > 655_350 {
            return Err(format!(
                "invalid FLAC STREAMINFO sample rate {sample_rate} Hz"
            ));
        }
        if !(4..=32).contains(&bits_per_sample) {
            return Err(format!(
                "unsupported FLAC bits_per_sample {bits_per_sample}"
            ));
        }
        let mut md5 = [0u8; 16];
        md5.copy_from_slice(&block[18..34]);
        Ok(Self {
            max_block_size,
            sample_rate,
            channels,
            bits_per_sample,
            total_samples,
            md5,
        })
    }
}

fn parse_seektable_offsets(payload: &[u8]) -> Vec<usize> {
    if !payload.len().is_multiple_of(18) {
        return Vec::new();
    }
    let mut offsets = Vec::new();
    for entry in payload.chunks_exact(18) {
        let sample_num = u64::from_be_bytes(entry[0..8].try_into().unwrap());
        if sample_num == u64::MAX {
            continue;
        }
        let byte_off = u64::from_be_bytes(entry[8..16].try_into().unwrap());
        if let Ok(off) = usize::try_from(byte_off) {
            offsets.push(off);
        }
    }
    offsets.sort_unstable();
    offsets.dedup();
    offsets
}

// ---------------------------------------------------------------------------
// Standalone FLAC container (`fLaC`)
// ---------------------------------------------------------------------------

fn decode_standalone_flac(data: &[u8]) -> R<AudioBuffer> {
    if data.len() < 42 || &data[0..4] != b"fLaC" {
        return Err("missing standalone fLaC stream marker".to_string());
    }
    let mut pos = 4usize;
    let mut stream_info: Option<StreamInfo> = None;
    let mut seek_offsets: Vec<usize> = Vec::new();
    let mut first_block = true;

    loop {
        if pos + 4 > data.len() {
            return Err("truncated FLAC metadata block header".to_string());
        }
        let header = data[pos];
        let is_last = (header & 0x80) != 0;
        let block_type = header & 0x7F;
        if block_type == 127 {
            return Err("invalid FLAC metadata block type 127".to_string());
        }
        let length = ((usize::from(data[pos + 1]) << 16)
            | (usize::from(data[pos + 2]) << 8)
            | usize::from(data[pos + 3])) as usize;
        pos += 4;
        if pos + length > data.len() {
            return Err("truncated FLAC metadata block payload".to_string());
        }
        let payload = &data[pos..pos + length];
        pos += length;

        if first_block {
            if block_type != 0 {
                return Err("first FLAC metadata block must be STREAMINFO".to_string());
            }
            stream_info = Some(StreamInfo::parse(payload)?);
            first_block = false;
        } else if block_type == 0 {
            return Err("duplicate FLAC STREAMINFO metadata block".to_string());
        } else if block_type == 3 {
            seek_offsets.extend(parse_seektable_offsets(payload));
        }

        if is_last {
            break;
        }
    }

    let info = stream_info.ok_or_else(|| "FLAC stream has no STREAMINFO".to_string())?;
    let audio_slice = &data[pos..];
    if audio_slice.is_empty() {
        return Err("FLAC stream holds no audio frames".to_string());
    }

    seek_offsets.sort_unstable();
    seek_offsets.dedup();
    if let Some(decoded) = try_decode_seektable_parallel(audio_slice, &info, &seek_offsets) {
        return finalize_flac_pcm(&info, decoded);
    }

    let decoded = decode_contiguous_frames(audio_slice, &info, true)?;
    finalize_flac_pcm(&info, decoded)
}

fn try_decode_seektable_parallel(
    audio_slice: &[u8],
    info: &StreamInfo,
    seek_offsets: &[usize],
) -> Option<Vec<i32>> {
    let workers = super::worker_count(seek_offsets.len().max(1));
    if workers <= 1 || seek_offsets.len() < 4 {
        return None;
    }
    let mut bounds = Vec::with_capacity(seek_offsets.len() + 2);
    bounds.push(0usize);
    for &off in seek_offsets {
        if off > 0 && off < audio_slice.len() {
            if parse_frame_header(&audio_slice[off..], info).is_ok() {
                bounds.push(off);
            } else {
                return None;
            }
        }
    }
    bounds.sort_unstable();
    bounds.dedup();
    if bounds.len() < 4 {
        return None;
    }
    bounds.push(audio_slice.len());

    let segments = bounds.len() - 1;
    let worker_count = workers.min(segments);
    let chunk = segments.div_ceil(worker_count);
    let bounds_ref = &bounds;

    let parts = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        let mut start_seg = 0usize;
        while start_seg < segments {
            let end_seg = (start_seg + chunk).min(segments);
            let byte_start = bounds_ref[start_seg];
            let byte_end = bounds_ref[end_seg];
            let is_final = end_seg == segments;
            let slice = &audio_slice[byte_start..byte_end];
            handles.push(scope.spawn(move || decode_contiguous_frames(slice, info, is_final)));
            start_seg = end_seg;
        }
        handles
            .into_iter()
            .map(|h| h.join().ok())
            .collect::<Option<Vec<R<Vec<i32>>>>>()
    })?;

    let mut total_samples = 0usize;
    let mut ok_parts = Vec::with_capacity(parts.len());
    for part in parts {
        let vec = part.ok()?;
        total_samples += vec.len();
        ok_parts.push(vec);
    }
    let mut out = Vec::with_capacity(total_samples);
    for part in ok_parts {
        out.extend_from_slice(&part);
    }
    Some(out)
}

fn decode_contiguous_frames(
    slice: &[u8],
    info: &StreamInfo,
    allow_trailing_id3v1: bool,
) -> R<Vec<i32>> {
    let cap_frames = if info.total_samples > 0 && allow_trailing_id3v1 {
        usize::try_from(info.total_samples).unwrap_or(0)
    } else {
        0
    };
    let mut pcm = Vec::new();
    if let Some(cap) = cap_frames.checked_mul(info.channels) {
        pcm.try_reserve_exact(cap)
            .map_err(|_| "unable to allocate memory for FLAC decoded PCM".to_string())?;
    }
    let mut pos = 0usize;
    while pos < slice.len() {
        if allow_trailing_id3v1
            && slice.len() - pos == 128
            && &slice[pos..pos + 3] == b"TAG"
        {
            break;
        }
        let consumed = decode_one_frame(&slice[pos..], info, &mut pcm)?;
        pos += consumed;
    }
    Ok(pcm)
}

// ---------------------------------------------------------------------------
// Ogg FLAC container (`OggS` + `\x7FFLAC`, RFC 3533 / RFC 9639 Section 10)
// ---------------------------------------------------------------------------

fn decode_ogg_flac(data: &[u8]) -> R<AudioBuffer> {
    let packets = demux_ogg_flac_packets(data)?;
    if packets.is_empty() {
        return Err("Ogg container holds no Ogg FLAC packets".to_string());
    }
    let first = &packets[0];
    if first.len() < 51 || &first[0..5] != b"\x7FFLAC" {
        return Err("Ogg stream missing 0x7F 'FLAC' identification header".to_string());
    }
    let major = first[5];
    if major != 1 {
        return Err(format!("unsupported Ogg FLAC mapping major version {major}"));
    }
    let declared_headers = u16::from_be_bytes([first[7], first[8]]) as usize;
    if &first[9..13] != b"fLaC" {
        return Err("Ogg FLAC identification packet missing embedded fLaC marker".to_string());
    }
    let block_hdr = first[13];
    let mut saw_last_meta = (block_hdr & 0x80) != 0;
    if (block_hdr & 0x7F) != 0 {
        return Err("Ogg FLAC identification packet must start with STREAMINFO".to_string());
    }
    let si_len = ((usize::from(first[14]) << 16)
        | (usize::from(first[15]) << 8)
        | usize::from(first[16])) as usize;
    if si_len != 34 || first.len() < 17 + 34 {
        return Err("invalid Ogg FLAC STREAMINFO length".to_string());
    }
    let info = StreamInfo::parse(&first[17..51])?;

    // Any extra metadata blocks appended inside packet 0 after byte 51.
    let mut extra_pos = 51usize;
    while extra_pos < first.len() {
        if extra_pos + 4 > first.len() {
            return Err("truncated metadata block inside Ogg FLAC identification packet".into());
        }
        let bh = first[extra_pos];
        if (bh & 0x7F) == 127 {
            return Err("invalid FLAC metadata block type 127 in Ogg FLAC".into());
        }
        if (bh & 0x80) != 0 {
            saw_last_meta = true;
        }
        let len = (usize::from(first[extra_pos + 1]) << 16)
            | (usize::from(first[extra_pos + 2]) << 8)
            | usize::from(first[extra_pos + 3]);
        extra_pos += 4;
        if extra_pos + len > first.len() {
            return Err("truncated metadata block payload in Ogg FLAC".into());
        }
        extra_pos += len;
    }

    // Consume metadata packets before audio frame packets.
    let mut pkt_idx = 1usize;
    let mut meta_consumed = 0usize;
    while pkt_idx < packets.len() {
        let pkt = &packets[pkt_idx];
        if pkt.is_empty() {
            pkt_idx += 1;
            continue;
        }
        let is_audio_sync = pkt.len() >= 2 && pkt[0] == 0xFF && (pkt[1] & 0xFE) == 0xF8;
        if is_audio_sync {
            break;
        }
        if declared_headers > 0 && meta_consumed >= declared_headers {
            break;
        }
        if declared_headers == 0 && saw_last_meta {
            break;
        }
        if pkt.len() < 4 {
            return Err("truncated Ogg FLAC metadata packet".to_string());
        }
        let bh = pkt[0];
        if (bh & 0x7F) == 127 {
            return Err("invalid Ogg FLAC metadata block type 127".to_string());
        }
        let len = (usize::from(pkt[1]) << 16) | (usize::from(pkt[2]) << 8) | usize::from(pkt[3]);
        if 4 + len != pkt.len() {
            return Err("Ogg FLAC metadata packet length mismatch".to_string());
        }
        if (bh & 0x80) != 0 {
            saw_last_meta = true;
        }
        meta_consumed += 1;
        pkt_idx += 1;
    }

    let audio_packets = &packets[pkt_idx..];
    if audio_packets.is_empty() {
        return Err("Ogg FLAC stream holds no audio packets".to_string());
    }

    let workers = super::worker_count(audio_packets.len().max(1));

    let pcm = if workers <= 1 || audio_packets.len() < 16 {
        decode_ogg_packet_slice(audio_packets, &info)?
    } else {
        let worker_count = workers.min(audio_packets.len());
        let chunk = audio_packets.len().div_ceil(worker_count);
        let parts = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(worker_count);
            let mut start = 0usize;
            while start < audio_packets.len() {
                let end = (start + chunk).min(audio_packets.len());
                let slice = &audio_packets[start..end];
                let info_ref = &info;
                handles.push(scope.spawn(move || decode_ogg_packet_slice(slice, info_ref)));
                start = end;
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("Ogg FLAC decoder worker finishes cleanly"))
                .collect::<Vec<_>>()
        });
        let mut results = Vec::with_capacity(parts.len());
        let mut total_len = 0usize;
        for part in parts {
            let v = part?;
            total_len += v.len();
            results.push(v);
        }
        let mut merged = Vec::with_capacity(total_len);
        for v in results {
            merged.extend_from_slice(&v);
        }
        merged
    };

    finalize_flac_pcm(&info, pcm)
}

fn decode_ogg_packet_slice(packets: &[Vec<u8>], info: &StreamInfo) -> R<Vec<i32>> {
    let mut pcm = Vec::with_capacity(packets.len() * usize::from(info.max_block_size) * info.channels);
    for pkt in packets {
        if pkt.is_empty() {
            continue;
        }
        let mut pos = 0usize;
        while pos < pkt.len() {
            let used = decode_one_frame(&pkt[pos..], info, &mut pcm)?;
            pos += used;
        }
    }
    Ok(pcm)
}

fn demux_ogg_flac_packets(data: &[u8]) -> R<Vec<Vec<u8>>> {
    let mut pos = 0usize;
    let mut flac_serial: Option<u32> = None;
    let mut expected_seq: Option<u32> = None;
    let mut packets: Vec<Vec<u8>> = Vec::new();
    let mut current_packet: Vec<u8> = Vec::new();
    let mut in_packet = false;
    let mut saw_eos = false;

    while pos < data.len() {
        if pos + 27 > data.len() {
            return Err("truncated Ogg page header".to_string());
        }
        if &data[pos..pos + 4] != b"OggS" {
            return Err("corrupt Ogg capture pattern (expected OggS)".to_string());
        }
        if data[pos + 4] != 0 {
            return Err(format!("unsupported Ogg page version {}", data[pos + 4]));
        }
        let header_type = data[pos + 5];
        let serial = u32::from_le_bytes(data[pos + 14..pos + 18].try_into().unwrap());
        let seq = u32::from_le_bytes(data[pos + 18..pos + 22].try_into().unwrap());
        let stored_crc = u32::from_le_bytes(data[pos + 22..pos + 26].try_into().unwrap());
        let nsegs = usize::from(data[pos + 26]);
        if pos + 27 + nsegs > data.len() {
            return Err("truncated Ogg page segment table".to_string());
        }
        let seg_table = &data[pos + 27..pos + 27 + nsegs];
        let payload_len: usize = seg_table.iter().map(|&s| usize::from(s)).sum();
        let payload_start = pos + 27 + nsegs;
        let page_end = payload_start + payload_len;
        if page_end > data.len() {
            return Err("truncated Ogg page payload".to_string());
        }

        let computed_crc = ogg_crc32_slices(&data[pos..pos + 22], &data[pos + 26..page_end]);
        if computed_crc != stored_crc {
            return Err("Ogg page CRC-32 mismatch".to_string());
        }

        let payload = &data[payload_start..page_end];
        let is_bos = (header_type & 0x02) != 0;
        let is_continued = (header_type & 0x01) != 0;
        let is_eos = (header_type & 0x04) != 0;

        if flac_serial.is_none() && is_bos {
            if payload.len() >= 13 && &payload[0..5] == b"\x7FFLAC" && &payload[9..13] == b"fLaC" {
                flac_serial = Some(serial);
            }
        }

        if Some(serial) == flac_serial && !saw_eos {
            if let Some(exp) = expected_seq {
                if seq != exp {
                    return Err(format!(
                        "discontinuous Ogg page sequence number (expected {exp}, got {seq})"
                    ));
                }
            }
            expected_seq = Some(seq.wrapping_add(1));

            if is_continued != in_packet {
                return Err("inconsistent Ogg packet continuation flag across page boundary".into());
            }

            let mut byte_offset = 0usize;
            for &seg_len in seg_table {
                let len = usize::from(seg_len);
                current_packet.extend_from_slice(&payload[byte_offset..byte_offset + len]);
                byte_offset += len;
                if seg_len < 255 {
                    packets.push(std::mem::take(&mut current_packet));
                    in_packet = false;
                } else {
                    in_packet = true;
                }
            }

            if is_eos {
                if in_packet {
                    return Err("unterminated Ogg FLAC packet at end-of-stream page".into());
                }
                saw_eos = true;
            }
        }

        pos = page_end;
    }

    if flac_serial.is_none() {
        return Err("Unsupported Ogg container; stream carries no Ogg FLAC audio".to_string());
    }
    if in_packet {
        return Err("truncated Ogg FLAC packet at end of file".to_string());
    }

    Ok(packets)
}

// ---------------------------------------------------------------------------
// Integrity verification & AudioBuffer construction
// ---------------------------------------------------------------------------

fn finalize_flac_pcm(info: &StreamInfo, pcm: Vec<i32>) -> R<AudioBuffer> {
    if pcm.is_empty() {
        return Err("FLAC stream decoded zero audio samples".to_string());
    }
    if !pcm.len().is_multiple_of(info.channels) {
        return Err("FLAC decoded sample count is not a multiple of channels".to_string());
    }
    let decoded_frames = (pcm.len() / info.channels) as u64;
    if info.total_samples > 0 && decoded_frames != info.total_samples {
        return Err(format!(
            "FLAC decoded {decoded_frames} frames, but STREAMINFO declared {}",
            info.total_samples
        ));
    }

    if info.md5 != [0u8; 16] {
        let computed = compute_pcm_md5(&pcm, info.bits_per_sample);
        if computed != info.md5 {
            return Err("FLAC decoded PCM MD5 digest mismatch against STREAMINFO".to_string());
        }
    }

    let bps = info.bits_per_sample;
    if bps <= 16 {
        let shift = 16 - bps;
        let samples_i16: Vec<i16> = pcm.into_iter().map(|s| (s << shift) as i16).collect();
        AudioBuffer::from_i16(&samples_i16, info.channels, info.sample_rate)
    } else if bps <= 24 {
        let shift = 24 - bps;
        let samples_i24: Vec<i32> = if shift == 0 {
            pcm
        } else {
            pcm.into_iter().map(|s| s << shift).collect()
        };
        AudioBuffer::from_i24(&samples_i24, info.channels, info.sample_rate)
    } else {
        let shift = 32 - bps;
        let samples_i32: Vec<i32> = if shift == 0 {
            pcm
        } else {
            pcm.into_iter().map(|s| s.wrapping_shl(shift)).collect()
        };
        AudioBuffer::from_i32(&samples_i32, info.channels, info.sample_rate)
    }
}

fn compute_pcm_md5(pcm: &[i32], bits_per_sample: u32) -> [u8; 16] {
    let mut md5 = Md5Hasher::new();
    let bytes_per_sample = bits_per_sample.div_ceil(8);
    let mut scratch = Vec::with_capacity(4096);
    match bytes_per_sample {
        1 => {
            for &s in pcm {
                scratch.push((s as i8) as u8);
                if scratch.len() >= 4096 {
                    md5.update(&scratch);
                    scratch.clear();
                }
            }
        }
        2 => {
            for &s in pcm {
                scratch.extend_from_slice(&(s as i16).to_le_bytes());
                if scratch.len() >= 4096 {
                    md5.update(&scratch);
                    scratch.clear();
                }
            }
        }
        3 => {
            for &s in pcm {
                let le = s.to_le_bytes();
                scratch.extend_from_slice(&le[0..3]);
                if scratch.len() >= 4092 {
                    md5.update(&scratch);
                    scratch.clear();
                }
            }
        }
        _ => {
            for &s in pcm {
                scratch.extend_from_slice(&s.to_le_bytes());
                if scratch.len() >= 4096 {
                    md5.update(&scratch);
                    scratch.clear();
                }
            }
        }
    }
    if !scratch.is_empty() {
        md5.update(&scratch);
    }
    md5.finalize()
}

// ---------------------------------------------------------------------------
// FLAC frame header, subframes, residuals, and CRC-16
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChannelAssignment {
    Independent(usize),
    LeftSide,
    SideRight,
    MidSide,
}

impl ChannelAssignment {
    fn channels(self) -> usize {
        match self {
            Self::Independent(n) => n,
            Self::LeftSide | Self::SideRight | Self::MidSide => 2,
        }
    }

    fn subframe_bps(self, base_bps: u32, ch: usize) -> u32 {
        match (self, ch) {
            (Self::LeftSide, 1) | (Self::SideRight, 0) | (Self::MidSide, 1) => base_bps + 1,
            _ => base_bps,
        }
    }
}

struct FrameHeader {
    header_len: usize,
    block_size: usize,
    assignment: ChannelAssignment,
    bits_per_sample: u32,
}

fn read_flac_utf8_uint(data: &[u8]) -> R<(u64, usize)> {
    if data.is_empty() {
        return Err("truncated FLAC coded frame/sample number".to_string());
    }
    let b0 = data[0];
    let (extra, mut val): (usize, u64) = if (b0 & 0x80) == 0 {
        return Ok((u64::from(b0), 1));
    } else if (b0 & 0xE0) == 0xC0 {
        (1, u64::from(b0 & 0x1F))
    } else if (b0 & 0xF0) == 0xE0 {
        (2, u64::from(b0 & 0x0F))
    } else if (b0 & 0xF8) == 0xF0 {
        (3, u64::from(b0 & 0x07))
    } else if (b0 & 0xFC) == 0xF8 {
        (4, u64::from(b0 & 0x03))
    } else if (b0 & 0xFE) == 0xFC {
        (5, u64::from(b0 & 0x01))
    } else if b0 == 0xFE {
        (6, 0)
    } else {
        return Err("invalid FLAC UTF-8 coded number leading byte".to_string());
    };

    if data.len() < 1 + extra {
        return Err("truncated FLAC UTF-8 coded number continuation".to_string());
    }
    for &c in &data[1..1 + extra] {
        if (c & 0xC0) != 0x80 {
            return Err("invalid FLAC UTF-8 coded number continuation byte".to_string());
        }
        val = (val << 6) | u64::from(c & 0x3F);
    }
    Ok((val, 1 + extra))
}

fn parse_frame_header(data: &[u8], info: &StreamInfo) -> R<FrameHeader> {
    if data.len() < 6 {
        return Err("truncated FLAC frame header".to_string());
    }
    if data[0] != 0xFF || (data[1] & 0xFE) != 0xF8 {
        return Err("invalid FLAC frame sync code".to_string());
    }
    let bs_code = data[2] >> 4;
    let sr_code = data[2] & 0x0F;
    if bs_code == 0 {
        return Err("reserved FLAC block size code 0".to_string());
    }
    if sr_code == 0x0F {
        return Err("invalid FLAC sample rate code 15".to_string());
    }
    let ch_code = data[3] >> 4;
    let bps_code = (data[3] >> 1) & 0x07;
    if (data[3] & 0x01) != 0 {
        return Err("non-zero reserved bit in FLAC frame header".to_string());
    }

    let assignment = match ch_code {
        0..=7 => ChannelAssignment::Independent(usize::from(ch_code) + 1),
        8 => ChannelAssignment::LeftSide,
        9 => ChannelAssignment::SideRight,
        10 => ChannelAssignment::MidSide,
        _ => return Err(format!("reserved FLAC channel assignment {ch_code}")),
    };

    let bits_per_sample = match bps_code {
        0 => info.bits_per_sample,
        1 => 8,
        2 => 12,
        3 => return Err("reserved FLAC sample size code 3".to_string()),
        4 => 16,
        5 => 20,
        6 => 24,
        7 => 32,
        _ => unreachable!(),
    };

    let (_number, num_len) = read_flac_utf8_uint(&data[4..])?;
    let mut pos = 4 + num_len;

    let block_size = match bs_code {
        1 => 192,
        2..=5 => 576usize << (bs_code - 2),
        6 => {
            if pos + 1 > data.len() {
                return Err("truncated FLAC 8-bit block size".to_string());
            }
            let v = usize::from(data[pos]) + 1;
            pos += 1;
            v
        }
        7 => {
            if pos + 2 > data.len() {
                return Err("truncated FLAC 16-bit block size".to_string());
            }
            let v = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]])) + 1;
            pos += 2;
            v
        }
        8..=15 => 256usize << (bs_code - 8),
        _ => unreachable!(),
    };

    let sample_rate = match sr_code {
        0 => info.sample_rate,
        1 => 88_200,
        2 => 176_400,
        3 => 192_000,
        4 => 8_000,
        5 => 16_000,
        6 => 22_050,
        7 => 24_000,
        8 => 32_000,
        9 => 44_100,
        10 => 48_000,
        11 => 96_000,
        12 => {
            if pos + 1 > data.len() {
                return Err("truncated FLAC 8-bit sample rate".to_string());
            }
            let r = u32::from(data[pos]) * 1_000;
            pos += 1;
            r
        }
        13 => {
            if pos + 2 > data.len() {
                return Err("truncated FLAC 16-bit sample rate".to_string());
            }
            let r = u32::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
            pos += 2;
            r
        }
        14 => {
            if pos + 2 > data.len() {
                return Err("truncated FLAC 16-bit tens-of-Hz sample rate".to_string());
            }
            let r = u32::from(u16::from_be_bytes([data[pos], data[pos + 1]])) * 10;
            pos += 2;
            r
        }
        _ => unreachable!(),
    };

    if sample_rate == 0 {
        return Err("FLAC frame resolved zero sample rate".to_string());
    }
    if pos >= data.len() {
        return Err("truncated FLAC frame header CRC-8".to_string());
    }
    let expected_crc8 = data[pos];
    if crc8(&data[..pos]) != expected_crc8 {
        return Err("FLAC frame header CRC-8 mismatch".to_string());
    }
    pos += 1;

    if sample_rate != info.sample_rate
        || assignment.channels() != info.channels
        || bits_per_sample != info.bits_per_sample
    {
        return Err("FLAC frame format parameters differ from STREAMINFO".to_string());
    }

    Ok(FrameHeader {
        header_len: pos,
        block_size,
        assignment,
        bits_per_sample,
    })
}

fn decode_one_frame(data: &[u8], info: &StreamInfo, out_pcm: &mut Vec<i32>) -> R<usize> {
    let hdr = parse_frame_header(data, info)?;
    let channels = hdr.assignment.channels();
    let mut reader = BitReader::new(&data[hdr.header_len..]);

    let mut subframes: Vec<Vec<i64>> = Vec::with_capacity(channels);
    for ch in 0..channels {
        let sub_bps = hdr.assignment.subframe_bps(hdr.bits_per_sample, ch);
        let samples = decode_subframe(&mut reader, hdr.block_size, sub_bps)?;
        subframes.push(samples);
    }

    let aligned_rel = reader.align_to_byte_zero_padded()?;
    let footer_pos = hdr.header_len + aligned_rel;
    if footer_pos + 2 > data.len() {
        return Err("truncated FLAC frame footer CRC-16".to_string());
    }
    let expected_crc16 = u16::from_be_bytes([data[footer_pos], data[footer_pos + 1]]);
    if crc16(&data[..footer_pos]) != expected_crc16 {
        return Err("FLAC frame footer CRC-16 mismatch".to_string());
    }

    let min_val = -(1i64 << (hdr.bits_per_sample - 1));
    let max_val = (1i64 << (hdr.bits_per_sample - 1)) - 1;
    out_pcm.reserve(hdr.block_size * channels);

    match hdr.assignment {
        ChannelAssignment::Independent(_) => {
            for i in 0..hdr.block_size {
                for ch_buf in &subframes {
                    let v = ch_buf[i];
                    if v < min_val || v > max_val {
                        return Err("FLAC sample exceeds declared bit depth".to_string());
                    }
                    out_pcm.push(v as i32);
                }
            }
        }
        ChannelAssignment::LeftSide => {
            let left_buf = &subframes[0];
            let side_buf = &subframes[1];
            for i in 0..hdr.block_size {
                let left = left_buf[i];
                let right = left - side_buf[i];
                if left < min_val || left > max_val || right < min_val || right > max_val {
                    return Err("FLAC Left-Side sample exceeds declared bit depth".to_string());
                }
                out_pcm.push(left as i32);
                out_pcm.push(right as i32);
            }
        }
        ChannelAssignment::SideRight => {
            let side_buf = &subframes[0];
            let right_buf = &subframes[1];
            for i in 0..hdr.block_size {
                let right = right_buf[i];
                let left = side_buf[i] + right;
                if left < min_val || left > max_val || right < min_val || right > max_val {
                    return Err("FLAC Side-Right sample exceeds declared bit depth".to_string());
                }
                out_pcm.push(left as i32);
                out_pcm.push(right as i32);
            }
        }
        ChannelAssignment::MidSide => {
            let mid_buf = &subframes[0];
            let side_buf = &subframes[1];
            for i in 0..hdr.block_size {
                let side = side_buf[i];
                let mid = (mid_buf[i] << 1) | (side & 1);
                let left = (mid + side) >> 1;
                let right = (mid - side) >> 1;
                if left < min_val || left > max_val || right < min_val || right > max_val {
                    return Err("FLAC Mid-Side sample exceeds declared bit depth".to_string());
                }
                out_pcm.push(left as i32);
                out_pcm.push(right as i32);
            }
        }
    }

    Ok(footer_pos + 2)
}

// ---------------------------------------------------------------------------
// Subframe decoders (CONSTANT, VERBATIM, FIXED 0..=4, LPC 1..=32)
// ---------------------------------------------------------------------------

fn decode_subframe(reader: &mut BitReader<'_>, block_size: usize, subframe_bps: u32) -> R<Vec<i64>> {
    let pad = reader.read_bits(1)?;
    if pad != 0 {
        return Err("non-zero FLAC subframe header padding bit".to_string());
    }
    let sub_type = reader.read_bits(6)? as u8;
    let has_wasted = reader.read_bits(1)? != 0;
    let wasted_bits = if has_wasted {
        let zeros = reader.read_unary_zeros()?;
        u32::try_from(zeros + 1).map_err(|_| "excessive FLAC wasted bits".to_string())?
    } else {
        0
    };
    if wasted_bits >= subframe_bps {
        return Err(format!(
            "FLAC subframe wasted_bits ({wasted_bits}) >= subframe_bps ({subframe_bps})"
        ));
    }
    let eff_bps = subframe_bps - wasted_bits;
    if eff_bps == 0 || eff_bps > 33 {
        return Err(format!("invalid FLAC effective subframe bps {eff_bps}"));
    }

    let mut samples = match sub_type {
        0 => {
            // CONSTANT
            let v = reader.read_signed_bits(eff_bps)?;
            vec![v; block_size]
        }
        1 => {
            // VERBATIM
            let mut out = Vec::with_capacity(block_size);
            for _ in 0..block_size {
                out.push(reader.read_signed_bits(eff_bps)?);
            }
            out
        }
        8..=12 => {
            // FIXED predictor, order 0..=4
            let order = usize::from(sub_type & 0x07);
            if order > block_size {
                return Err("FLAC FIXED predictor order exceeds block size".to_string());
            }
            let mut out = Vec::with_capacity(block_size);
            for _ in 0..order {
                out.push(reader.read_signed_bits(eff_bps)?);
            }
            decode_residuals(reader, block_size, order, &mut out)?;
            match order {
                0 => {}
                1 => {
                    for i in 1..block_size {
                        out[i] += out[i - 1];
                    }
                }
                2 => {
                    for i in 2..block_size {
                        let pred = 2 * out[i - 1] - out[i - 2];
                        out[i] += pred;
                    }
                }
                3 => {
                    for i in 3..block_size {
                        let pred = 3 * out[i - 1] - 3 * out[i - 2] + out[i - 3];
                        out[i] += pred;
                    }
                }
                4 => {
                    for i in 4..block_size {
                        let pred = 4 * out[i - 1] - 6 * out[i - 2] + 4 * out[i - 3] - out[i - 4];
                        out[i] += pred;
                    }
                }
                _ => unreachable!(),
            }
            out
        }
        32..=63 => {
            // LPC FIR predictor, order 1..=32
            let order = usize::from(sub_type & 0x1F) + 1;
            if order > block_size {
                return Err("FLAC LPC predictor order exceeds block size".to_string());
            }
            let mut out = Vec::with_capacity(block_size);
            for _ in 0..order {
                out.push(reader.read_signed_bits(eff_bps)?);
            }
            let prec_code = reader.read_bits(4)? as u32;
            if prec_code == 0x0F {
                return Err("invalid FLAC LPC coefficient precision code 15".to_string());
            }
            let coeff_prec = prec_code + 1;
            let qlp_shift = reader.read_signed_bits(5)?;
            if qlp_shift < 0 {
                return Err(format!("invalid negative FLAC LPC shift {qlp_shift}"));
            }
            let shift = qlp_shift as u32;
            let mut coeffs = [0i128; 32];
            for c in coeffs.iter_mut().take(order) {
                *c = i128::from(reader.read_signed_bits(coeff_prec)?);
            }
            decode_residuals(reader, block_size, order, &mut out)?;
            for i in order..block_size {
                let mut sum = 0i128;
                for j in 0..order {
                    sum += coeffs[j] * i128::from(out[i - 1 - j]);
                }
                let pred = (sum >> shift) as i64;
                out[i] = out[i].wrapping_add(pred);
            }
            out
        }
        _ => {
            return Err(format!("reserved FLAC subframe type {sub_type}"));
        }
    };

    if wasted_bits > 0 {
        for s in &mut samples {
            *s <<= wasted_bits;
        }
    }

    let sub_min = -(1i64 << (subframe_bps - 1));
    let sub_max = (1i64 << (subframe_bps - 1)) - 1;
    for &s in &samples {
        if s < sub_min || s > sub_max {
            return Err("FLAC reconstructed subframe sample out of range".to_string());
        }
    }

    Ok(samples)
}

fn decode_residuals(
    reader: &mut BitReader<'_>,
    block_size: usize,
    predictor_order: usize,
    out: &mut Vec<i64>,
) -> R<()> {
    let coding_method = reader.read_bits(2)? as u8;
    let (param_bits, escape_code): (u32, u32) = match coding_method {
        0 => (4, 0x0F),
        1 => (5, 0x1F),
        _ => return Err(format!("reserved FLAC residual coding method {coding_method}")),
    };

    let partition_order = reader.read_bits(4)? as u32;
    let num_partitions = 1usize << partition_order;
    if !block_size.is_multiple_of(num_partitions) {
        return Err("FLAC residual partition count does not divide block size".to_string());
    }
    let part_samples = block_size >> partition_order;
    if part_samples < predictor_order {
        return Err("FLAC residual partition smaller than predictor order".to_string());
    }

    for p in 0..num_partitions {
        let count = if p == 0 {
            part_samples - predictor_order
        } else {
            part_samples
        };
        let rice_param = reader.read_bits(param_bits)? as u32;
        if rice_param < escape_code {
            for _ in 0..count {
                let q = reader.read_unary_zeros()?;
                let r = if rice_param > 0 {
                    reader.read_bits(rice_param)?
                } else {
                    0
                };
                if rice_param > 0 && (q >> (64 - rice_param)) != 0 {
                    return Err("FLAC Rice quotient overflow".to_string());
                }
                let folded = (q << rice_param) | r;
                let residual = ((folded >> 1) as i64) ^ -((folded & 1) as i64);
                out.push(residual);
            }
        } else {
            let esc_bps = reader.read_bits(5)? as u32;
            if esc_bps == 0 {
                out.resize(out.len() + count, 0);
            } else {
                for _ in 0..count {
                    out.push(reader.read_signed_bits(esc_bps)?);
                }
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// MSB-first BitReader
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    #[inline]
    fn read_bits(&mut self, mut n: u32) -> R<u64> {
        if n == 0 {
            return Ok(0);
        }
        let mut acc = 0u64;
        while n > 0 {
            if self.byte_pos >= self.data.len() {
                return Err("truncated FLAC bitstream".to_string());
            }
            let avail = u32::from(8 - self.bit_pos);
            let cur = self.data[self.byte_pos];
            if n >= avail {
                let mask = ((1u32 << avail) - 1) as u8;
                acc = (acc << avail) | u64::from(cur & mask);
                self.byte_pos += 1;
                self.bit_pos = 0;
                n -= avail;
            } else {
                let shift = avail - n;
                let mask = ((1u32 << n) - 1) as u8;
                acc = (acc << n) | u64::from((cur >> shift) & mask);
                self.bit_pos += n as u8;
                n = 0;
            }
        }
        Ok(acc)
    }

    #[inline]
    fn read_signed_bits(&mut self, n: u32) -> R<i64> {
        let raw = self.read_bits(n)?;
        let shift = 64 - n;
        Ok(((raw << shift) as i64) >> shift)
    }

    #[inline]
    fn read_unary_zeros(&mut self) -> R<u64> {
        let mut count = 0u64;
        loop {
            if self.byte_pos >= self.data.len() {
                return Err("truncated FLAC unary code".to_string());
            }
            let cur = self.data[self.byte_pos] << self.bit_pos;
            if cur == 0 {
                count += u64::from(8 - self.bit_pos);
                self.byte_pos += 1;
                self.bit_pos = 0;
            } else {
                let lz = cur.leading_zeros();
                count += u64::from(lz);
                let adv = self.bit_pos + (lz as u8) + 1;
                if adv >= 8 {
                    self.byte_pos += 1;
                    self.bit_pos = 0;
                } else {
                    self.bit_pos = adv;
                }
                return Ok(count);
            }
        }
    }

    fn align_to_byte_zero_padded(&mut self) -> R<usize> {
        if self.bit_pos != 0 {
            let rem = u32::from(8 - self.bit_pos);
            let pad = self.read_bits(rem)?;
            if pad != 0 {
                return Err("non-zero padding bits before FLAC frame footer".to_string());
            }
        }
        Ok(self.byte_pos)
    }
}
