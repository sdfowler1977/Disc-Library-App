//! Pure-Rust AIFF and AIFF-C (IFF FORM) encoder and decoder.
//!
//! Supports big-endian 8/16/24/32-bit PCM (`AIFF` / `AIFC` `NONE`), little-endian
//! PCM (`AIFC` `sowt`), and 32/64-bit IEEE float (`AIFC` `fl32`/`FL32`/`fl64`/`FL64`),
//! with full 80-bit IEEE 754 extended sample-rate encoding and decoding.

use super::{f32_to_i24, i24_to_f32, PcmTrack};

/// Encode a positive finite `f64` as an 80-bit IEEE 754 extended big-endian float.
fn encode_extended_80(value: f64) -> [u8; 10] {
    if value <= 0.0 || !value.is_finite() {
        return [0u8; 10];
    }
    let bits = value.to_bits();
    let exp_f64 = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let frac = bits & ((1u64 << 52) - 1);
    let mantissa = (1u64 << 63) | (frac << 11);
    let exp_ext = (exp_f64 + 16383) as u16;
    let mut out = [0u8; 10];
    out[0..2].copy_from_slice(&exp_ext.to_be_bytes());
    out[2..10].copy_from_slice(&mantissa.to_be_bytes());
    out
}

/// Decode an 80-bit IEEE 754 extended big-endian float into `f64`.
fn decode_extended_80(bytes: &[u8; 10]) -> f64 {
    let sign = (bytes[0] & 0x80) != 0;
    let exp = (u16::from_be_bytes([bytes[0] & 0x7F, bytes[1]])) as i32;
    let mantissa = u64::from_be_bytes([
        bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9],
    ]);
    if exp == 0 && mantissa == 0 {
        return 0.0;
    }
    if exp == 0x7FFF {
        return f64::NAN;
    }
    let value = (mantissa as f64) * 2.0f64.powi(exp - 16383 - 63);
    if sign {
        -value
    } else {
        value
    }
}

/// Encode a `PcmTrack` into genuine AIFF (24-bit BE PCM) or AIFF-C (32-bit BE IEEE float).
pub fn encode_aiff(track: &PcmTrack, aifc_float: bool) -> Result<Vec<u8>, String> {
    if track.frames() == 0 || track.channels == 0 {
        return Err("AIFF track has no audio frames".into());
    }
    let channels = u16::try_from(track.channels).map_err(|_| "AIFF channel count overflow")?;
    let frames = u32::try_from(track.frames()).map_err(|_| "AIFF frame count overflow")?;
    let rate_ext = encode_extended_80(f64::from(track.sample_rate));

    let mut comm = Vec::with_capacity(32);
    comm.extend_from_slice(&channels.to_be_bytes());
    comm.extend_from_slice(&frames.to_be_bytes());
    let sample_bits: u16 = if aifc_float { 32 } else { 24 };
    comm.extend_from_slice(&sample_bits.to_be_bytes());
    comm.extend_from_slice(&rate_ext);
    if aifc_float {
        comm.extend_from_slice(b"fl32");
        comm.push(7);
        comm.extend_from_slice(b"Float32");
    }

    let bytes_per_sample = if aifc_float { 4 } else { 3 };
    let pcm_len = track
        .samples
        .len()
        .checked_mul(bytes_per_sample)
        .ok_or("AIFF sample buffer overflow")?;
    let ssnd_body_len = 8usize
        .checked_add(pcm_len)
        .ok_or("AIFF SSND size overflow")?;
    let ssnd_size = u32::try_from(ssnd_body_len).map_err(|_| "AIFF exceeds 4 GiB IFF limit")?;

    let mut body = Vec::with_capacity(64 + ssnd_body_len);
    body.extend_from_slice(if aifc_float { b"AIFC" } else { b"AIFF" });
    if aifc_float {
        body.extend_from_slice(b"FVER");
        body.extend_from_slice(&4u32.to_be_bytes());
        body.extend_from_slice(&0xA280_5140u32.to_be_bytes());
    }
    body.extend_from_slice(b"COMM");
    body.extend_from_slice(&(comm.len() as u32).to_be_bytes());
    body.extend_from_slice(&comm);
    if comm.len() % 2 == 1 {
        body.push(0);
    }

    body.extend_from_slice(b"SSND");
    body.extend_from_slice(&ssnd_size.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes()); // offset
    body.extend_from_slice(&0u32.to_be_bytes()); // blockSize
    if aifc_float {
        for &s in &track.samples {
            body.extend_from_slice(&s.to_be_bytes());
        }
    } else {
        for &s in &track.samples {
            let v = f32_to_i24(s);
            body.push(((v >> 16) & 0xFF) as u8);
            body.push(((v >> 8) & 0xFF) as u8);
            body.push((v & 0xFF) as u8);
        }
    }
    if ssnd_body_len % 2 == 1 {
        body.push(0);
    }

    let form_size = u32::try_from(body.len()).map_err(|_| "AIFF FORM size overflow")?;
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"FORM");
    out.extend_from_slice(&form_size.to_be_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// Decode an AIFF or AIFF-C file into a `PcmTrack`.
pub fn decode_aiff(bytes: &[u8]) -> Result<PcmTrack, String> {
    if bytes.len() < 12 || &bytes[..4] != b"FORM" {
        return Err("File is not an AIFF/AIFC container".into());
    }
    let form_kind = &bytes[8..12];
    let is_aifc = match form_kind {
        b"AIFF" => false,
        b"AIFC" => true,
        _ => return Err("FORM chunk is neither AIFF nor AIFC".into()),
    };
    let form_size = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let limit = (8usize.saturating_add(form_size)).min(bytes.len());

    let mut channels = 0usize;
    let mut num_frames = 0usize;
    let mut sample_bits = 0u16;
    let mut sample_rate = 0u32;
    let mut compression = *b"NONE";
    let mut ssnd: Option<&[u8]> = None;

    let mut pos = 12usize;
    while pos + 8 <= limit {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_be_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.checked_add(size).ok_or("AIFF chunk size overflow")?;
        if end > bytes.len() {
            return Err("AIFF chunk is truncated".into());
        }
        let chunk = &bytes[pos..end];
        match id {
            b"COMM" => {
                if chunk.len() < 18 {
                    return Err("AIFF COMM chunk is truncated".into());
                }
                channels = usize::from(u16::from_be_bytes([chunk[0], chunk[1]]));
                num_frames = u32::from_be_bytes([chunk[2], chunk[3], chunk[4], chunk[5]]) as usize;
                sample_bits = u16::from_be_bytes([chunk[6], chunk[7]]);
                let rate_f = decode_extended_80(
                    chunk[8..18]
                        .try_into()
                        .map_err(|_| "Invalid AIFF sample rate")?,
                );
                if !rate_f.is_finite() || rate_f <= 0.0 {
                    return Err("Invalid AIFF sample rate".into());
                }
                sample_rate = rate_f.round() as u32;
                if is_aifc && chunk.len() >= 22 {
                    compression.copy_from_slice(&chunk[18..22]);
                }
            }
            b"SSND" => {
                if chunk.len() < 8 {
                    return Err("AIFF SSND chunk is truncated".into());
                }
                let offset = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
                let data_start = 8usize
                    .checked_add(offset)
                    .ok_or("AIFF SSND offset overflow")?;
                if data_start > chunk.len() {
                    return Err("AIFF SSND offset past end of chunk".into());
                }
                ssnd = Some(&chunk[data_start..]);
            }
            _ => {}
        }
        pos = end + (size & 1);
    }

    if channels == 0 || sample_rate == 0 {
        return Err("AIFF file is missing COMM metadata".into());
    }
    let data = ssnd.ok_or("AIFF file is missing SSND audio data")?;
    let stride = match (&compression, sample_bits) {
        (b"NONE" | b"twos" | b"sowt", 8) => 1usize,
        (b"NONE" | b"twos" | b"sowt", 16) => 2,
        (b"NONE" | b"twos" | b"sowt", 24) => 3,
        (b"NONE" | b"twos" | b"sowt", 32) => 4,
        (b"fl32" | b"FL32", 32) => 4,
        (b"fl64" | b"FL64", 64) => 8,
        _ => {
            return Err(format!(
                "Unsupported AIFF compression {:?} with {sample_bits}-bit samples",
                String::from_utf8_lossy(&compression)
            ))
        }
    };
    let available_frames = data.len() / (channels * stride);
    let frames = if num_frames > 0 {
        num_frames.min(available_frames)
    } else {
        available_frames
    };
    if frames == 0 {
        return Err("AIFF file contains no decodable frames".into());
    }
    let total_samples = frames
        .checked_mul(channels)
        .ok_or("AIFF sample count overflow")?;
    let mut samples = Vec::with_capacity(total_samples);
    let little_endian = &compression == b"sowt";
    for idx in 0..total_samples {
        let at = idx * stride;
        let sample = match (&compression, sample_bits) {
            (b"NONE" | b"twos" | b"sowt", 8) => f32::from(data[at] as i8) / 128.0,
            (b"NONE" | b"twos" | b"sowt", 16) => {
                let v = if little_endian {
                    i16::from_le_bytes([data[at], data[at + 1]])
                } else {
                    i16::from_be_bytes([data[at], data[at + 1]])
                };
                f32::from(v) / 32768.0
            }
            (b"NONE" | b"twos" | b"sowt", 24) => {
                let raw = if little_endian {
                    u32::from_le_bytes([data[at], data[at + 1], data[at + 2], 0])
                } else {
                    (u32::from(data[at]) << 16)
                        | (u32::from(data[at + 1]) << 8)
                        | u32::from(data[at + 2])
                };
                let signed = if raw & 0x80_0000 != 0 {
                    (raw | 0xFF00_0000) as i32
                } else {
                    raw as i32
                };
                i24_to_f32(signed)
            }
            (b"NONE" | b"twos" | b"sowt", 32) => {
                let v = if little_endian {
                    i32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
                } else {
                    i32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
                };
                (f64::from(v) / 2_147_483_648.0) as f32
            }
            (b"fl32" | b"FL32", 32) => {
                f32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
            }
            (b"fl64" | b"FL64", 64) => f64::from_be_bytes([
                data[at],
                data[at + 1],
                data[at + 2],
                data[at + 3],
                data[at + 4],
                data[at + 5],
                data[at + 6],
                data[at + 7],
            ]) as f32,
            _ => 0.0,
        };
        if !sample.is_finite() {
            return Err("AIFF contains nonfinite audio sample".into());
        }
        samples.push(sample);
    }
    Ok(PcmTrack::new(sample_rate, channels, samples))
}

/// Stream and decode at most `max_frames` PCM frames from an AIFF or AIFF-C
/// file without reading the entire file or full `SSND` payload into memory.
/// Returns `(track, total_bytes_read_from_disk)`.
pub fn decode_aiff_prefix_from_file(
    path: &std::path::Path,
    max_frames: usize,
) -> Result<(PcmTrack, u64), String> {
    use std::io::{Read, Seek, SeekFrom};

    if max_frames == 0 {
        return Err("Bounded AIFF decode requires max_frames > 0".into());
    }
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut bytes_read = 0u64;
    let mut header = [0u8; 12];
    file.read_exact(&mut header)
        .map_err(|_| "File is not an AIFF/AIFC container".to_owned())?;
    bytes_read += 12;
    if &header[..4] != b"FORM" {
        return Err("File is not an AIFF/AIFC container".into());
    }
    let is_aifc = match &header[8..12] {
        b"AIFF" => false,
        b"AIFC" => true,
        _ => return Err("FORM chunk is neither AIFF nor AIFC".into()),
    };
    let form_size = u64::from(u32::from_be_bytes([
        header[4], header[5], header[6], header[7],
    ]));
    let limit = (8u64.saturating_add(form_size)).min(file_len);

    let mut channels = 0usize;
    let mut num_frames = 0usize;
    let mut sample_bits = 0u16;
    let mut sample_rate = 0u32;
    let mut compression = *b"NONE";
    let mut ssnd_span: Option<(u64, u64)> = None;
    let mut pos = 12u64;

    while pos + 8 <= limit {
        let mut ch_hdr = [0u8; 8];
        file.read_exact(&mut ch_hdr)
            .map_err(|_| "AIFF chunk header is truncated".to_owned())?;
        bytes_read += 8;
        let size = u64::from(u32::from_be_bytes([
            ch_hdr[4], ch_hdr[5], ch_hdr[6], ch_hdr[7],
        ]));
        let pad = size & 1;
        let chunk_start = pos + 8;
        let chunk_end = chunk_start
            .checked_add(size)
            .ok_or("AIFF chunk size overflow")?;
        if chunk_end > file_len {
            return Err("AIFF chunk is truncated".into());
        }
        match &ch_hdr[..4] {
            b"COMM" => {
                if size < 18 || size > 64 * 1024 {
                    return Err("AIFF COMM chunk has invalid size".into());
                }
                let mut chunk = vec![0u8; size as usize];
                file.read_exact(&mut chunk)
                    .map_err(|_| "AIFF COMM chunk is truncated".to_owned())?;
                bytes_read += size;
                channels = usize::from(u16::from_be_bytes([chunk[0], chunk[1]]));
                num_frames = u32::from_be_bytes([chunk[2], chunk[3], chunk[4], chunk[5]]) as usize;
                sample_bits = u16::from_be_bytes([chunk[6], chunk[7]]);
                let rate_f = decode_extended_80(
                    chunk[8..18]
                        .try_into()
                        .map_err(|_| "Invalid AIFF sample rate")?,
                );
                if !rate_f.is_finite() || rate_f <= 0.0 {
                    return Err("Invalid AIFF sample rate".into());
                }
                sample_rate = rate_f.round() as u32;
                if is_aifc && chunk.len() >= 22 {
                    compression.copy_from_slice(&chunk[18..22]);
                }
                if pad == 1 {
                    let _ = file.seek(SeekFrom::Current(1));
                }
            }
            b"SSND" => {
                if size < 8 {
                    return Err("AIFF SSND chunk is truncated".into());
                }
                let mut ssnd_hdr = [0u8; 8];
                file.read_exact(&mut ssnd_hdr)
                    .map_err(|_| "AIFF SSND chunk is truncated".to_owned())?;
                bytes_read += 8;
                let offset = u64::from(u32::from_be_bytes([
                    ssnd_hdr[0],
                    ssnd_hdr[1],
                    ssnd_hdr[2],
                    ssnd_hdr[3],
                ]));
                let data_start = 8u64
                    .checked_add(offset)
                    .ok_or("AIFF SSND offset overflow")?;
                if data_start > size {
                    return Err("AIFF SSND offset past end of chunk".into());
                }
                ssnd_span = Some((chunk_start + data_start, size - data_start));
                if channels > 0 && sample_rate > 0 {
                    break;
                }
                file.seek(SeekFrom::Start(chunk_end + pad))
                    .map_err(|_| "AIFF chunk is truncated".to_owned())?;
            }
            _ => {
                file.seek(SeekFrom::Start(chunk_end + pad))
                    .map_err(|_| "AIFF chunk is truncated".to_owned())?;
            }
        }
        pos = chunk_end + pad;
        if channels > 0 && sample_rate > 0 && ssnd_span.is_some() {
            break;
        }
    }

    if channels == 0 || sample_rate == 0 {
        return Err("AIFF file is missing COMM metadata".into());
    }
    let (data_offset, data_len) = ssnd_span.ok_or("AIFF file is missing SSND audio data")?;
    let stride = match (&compression, sample_bits) {
        (b"NONE" | b"twos" | b"sowt", 8) => 1usize,
        (b"NONE" | b"twos" | b"sowt", 16) => 2,
        (b"NONE" | b"twos" | b"sowt", 24) => 3,
        (b"NONE" | b"twos" | b"sowt", 32) => 4,
        (b"fl32" | b"FL32", 32) => 4,
        (b"fl64" | b"FL64", 64) => 8,
        _ => {
            return Err(format!(
                "Unsupported AIFF compression {:?} with {sample_bits}-bit samples",
                String::from_utf8_lossy(&compression)
            ))
        }
    };
    let frame_bytes = channels
        .checked_mul(stride)
        .ok_or("AIFF frame size overflow")?;
    let available_frames = (data_len / frame_bytes as u64) as usize;
    let total_avail = if num_frames > 0 {
        num_frames.min(available_frames)
    } else {
        available_frames
    };
    let target_frames = total_avail.min(max_frames);
    if target_frames == 0 {
        return Err("AIFF file contains no decodable frames".into());
    }
    file.seek(SeekFrom::Start(data_offset))
        .map_err(|e| e.to_string())?;
    let mut samples = Vec::with_capacity(
        target_frames
            .checked_mul(channels)
            .ok_or("AIFF sample count overflow")?,
    );
    let little_endian = &compression == b"sowt";
    let chunk_frames = (65_536 / frame_bytes).max(1).min(4096);
    let mut buf = vec![0u8; chunk_frames * frame_bytes];
    let mut remaining = target_frames;
    while remaining > 0 {
        let take_frames = remaining.min(chunk_frames);
        let need_bytes = take_frames * frame_bytes;
        file.read_exact(&mut buf[..need_bytes])
            .map_err(|_| "AIFF SSND payload is truncated".to_owned())?;
        bytes_read += need_bytes as u64;
        let sample_count = take_frames * channels;
        for idx in 0..sample_count {
            let at = idx * stride;
            let sample = match (&compression, sample_bits) {
                (b"NONE" | b"twos" | b"sowt", 8) => f32::from(buf[at] as i8) / 128.0,
                (b"NONE" | b"twos" | b"sowt", 16) => {
                    let v = if little_endian {
                        i16::from_le_bytes([buf[at], buf[at + 1]])
                    } else {
                        i16::from_be_bytes([buf[at], buf[at + 1]])
                    };
                    f32::from(v) / 32768.0
                }
                (b"NONE" | b"twos" | b"sowt", 24) => {
                    let raw = if little_endian {
                        u32::from_le_bytes([buf[at], buf[at + 1], buf[at + 2], 0])
                    } else {
                        (u32::from(buf[at]) << 16)
                            | (u32::from(buf[at + 1]) << 8)
                            | u32::from(buf[at + 2])
                    };
                    let signed = if raw & 0x80_0000 != 0 {
                        (raw | 0xFF00_0000) as i32
                    } else {
                        raw as i32
                    };
                    i24_to_f32(signed)
                }
                (b"NONE" | b"twos" | b"sowt", 32) => {
                    let v = if little_endian {
                        i32::from_le_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]])
                    } else {
                        i32::from_be_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]])
                    };
                    (f64::from(v) / 2_147_483_648.0) as f32
                }
                (b"fl32" | b"FL32", 32) => {
                    f32::from_be_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]])
                }
                (b"fl64" | b"FL64", 64) => f64::from_be_bytes([
                    buf[at],
                    buf[at + 1],
                    buf[at + 2],
                    buf[at + 3],
                    buf[at + 4],
                    buf[at + 5],
                    buf[at + 6],
                    buf[at + 7],
                ]) as f32,
                _ => 0.0,
            };
            if !sample.is_finite() {
                return Err("AIFF contains nonfinite audio sample".into());
            }
            samples.push(sample);
        }
        remaining -= take_frames;
    }
    Ok((PcmTrack::new(sample_rate, channels, samples), bytes_read))
}

/// Verify an AIFF/AIFC file signature and decodability.
pub fn verify_aiff(bytes: &[u8], expect_aifc: bool) -> Result<(), String> {
    if bytes.len() < 12 || &bytes[..4] != b"FORM" {
        return Err("AIFF verification failed: missing FORM header".into());
    }
    if expect_aifc && &bytes[8..12] != b"AIFC" {
        return Err("AIFC verification failed: expected AIFC form type".into());
    }
    if !expect_aifc && &bytes[8..12] != b"AIFF" {
        return Err("AIFF verification failed: expected AIFF form type".into());
    }
    let decoded = decode_aiff(bytes)?;
    if decoded.frames() == 0 {
        return Err("AIFF verification failed: zero decoded frames".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aiff_and_aifc_roundtrip_preserve_precision() {
        let rate = 48_000u32;
        let samples: Vec<f32> = (0..2048)
            .flat_map(|i| {
                let t = i as f64 / f64::from(rate);
                [
                    (2.0 * std::f64::consts::PI * 440.0 * t).sin() as f32 * 0.5,
                    (2.0 * std::f64::consts::PI * 880.0 * t).sin() as f32 * 0.35,
                ]
            })
            .collect();
        let src = PcmTrack::new(rate, 2, samples);

        let aiff_bytes = encode_aiff(&src, false).unwrap();
        verify_aiff(&aiff_bytes, false).unwrap();
        let dec_aiff = decode_aiff(&aiff_bytes).unwrap();
        assert_eq!(dec_aiff.sample_rate, rate);
        assert_eq!(dec_aiff.channels, 2);
        assert_eq!(dec_aiff.frames(), src.frames());
        for (a, b) in src.samples.iter().zip(&dec_aiff.samples) {
            assert!((a - b).abs() < 1e-6);
        }

        let aifc_bytes = encode_aiff(&src, true).unwrap();
        verify_aiff(&aifc_bytes, true).unwrap();
        let dec_aifc = decode_aiff(&aifc_bytes).unwrap();
        assert_eq!(dec_aifc.samples, src.samples);
    }
}
