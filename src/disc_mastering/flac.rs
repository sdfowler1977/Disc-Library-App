//! Pure-Rust RFC 9639 FLAC lossless audio decoder.
//!
//! Decodes real FLAC bitstreams (8/12/16/20/24/32-bit PCM, 1..=8 channels,
//! independent and Left-Side / Right-Side / Mid-Side stereo decorrelation,
//! CONSTANT / VERBATIM / FIXED / LPC subframes, 4-bit & 5-bit Rice residual
//! partitions, and per-frame CRC-8 header + CRC-16 frame integrity checks)
//! with zero external crates or subprocesses.

use super::cdda::DecodedPcm;
use std::path::Path;

struct FlacBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> FlacBitReader<'a> {
    fn new(data: &'a [u8], byte_offset: usize) -> Self {
        Self {
            data,
            bit_pos: byte_offset * 8,
        }
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u8, String> {
        let byte_idx = self.bit_pos >> 3;
        if byte_idx >= self.data.len() {
            return Err("Unexpected end of FLAC frame".to_owned());
        }
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok((self.data[byte_idx] >> shift) & 1)
    }

    fn read_bits_u64(&mut self, count: u32) -> Result<u64, String> {
        if count == 0 {
            return Ok(0);
        }
        if count > 64 {
            return Err(format!("FLAC bit read too wide ({count})"));
        }
        let mut val = 0u64;
        for _ in 0..count {
            val = (val << 1) | u64::from(self.read_bit()?);
        }
        Ok(val)
    }

    fn read_bits_i64(&mut self, count: u32) -> Result<i64, String> {
        if count == 0 {
            return Ok(0);
        }
        if count > 63 {
            return Err(format!("FLAC signed bit read too wide ({count})"));
        }
        let raw = self.read_bits_u64(count)?;
        let sign_bit = 1u64 << (count - 1);
        if raw & sign_bit != 0 {
            let mask = !((1u64 << count) - 1);
            Ok((raw | mask) as i64)
        } else {
            Ok(raw as i64)
        }
    }

    /// Read unary quotient: count of `0` bits terminated by a `1` bit.
    fn read_unary_zeros(&mut self) -> Result<u64, String> {
        let mut zeros = 0u64;
        loop {
            if self.read_bit()? == 1 {
                return Ok(zeros);
            }
            zeros += 1;
            if zeros > 1_048_576 {
                return Err("Corrupt FLAC unary residual overflow".to_owned());
            }
        }
    }

    fn align_to_byte_zero_padded(&mut self) -> Result<usize, String> {
        while (self.bit_pos & 7) != 0 {
            if self.read_bit()? != 0 {
                return Err("Non-zero padding bits before FLAC frame footer".to_owned());
            }
        }
        Ok(self.bit_pos >> 3)
    }
}

/// FLAC frame header CRC-8 (polynomial 0x07, init 0x00).
pub fn flac_crc8(bytes: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &b in bytes {
        crc ^= b;
        for _ in 0..8 {
            if crc & 0x80 != 0 {
                crc = (crc << 1) ^ 0x07;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

/// FLAC frame CRC-16 (polynomial 0x8005, init 0x0000).
pub fn flac_crc16(bytes: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &b in bytes {
        crc ^= u16::from(b) << 8;
        for _ in 0..8 {
            if crc & 0x8000 != 0 {
                crc = (crc << 1) ^ 0x8005;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn read_utf8_coded_u64(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    if *pos >= data.len() {
        return Err("Truncated FLAC UTF-8 frame/sample number".to_owned());
    }
    let first = data[*pos];
    *pos += 1;
    if first & 0x80 == 0 {
        return Ok(u64::from(first));
    }
    let ones = first.leading_ones() as usize;
    if !(2..=7).contains(&ones) {
        return Err(format!("Invalid FLAC UTF-8 leading byte 0x{first:02X}"));
    }
    if *pos + (ones - 1) > data.len() {
        return Err("Truncated FLAC multi-byte UTF-8 number".to_owned());
    }
    let mask = if ones == 7 {
        0u8
    } else {
        (1u8 << (7 - ones)) - 1
    };
    let mut val = u64::from(first & mask);
    for _ in 1..ones {
        let b = data[*pos];
        if (b & 0xC0) != 0x80 {
            return Err(format!("Invalid FLAC UTF-8 continuation byte 0x{b:02X}"));
        }
        *pos += 1;
        val = (val << 6) | u64::from(b & 0x3F);
    }
    Ok(val)
}

fn decode_residuals(
    br: &mut FlacBitReader<'_>,
    block_size: usize,
    pred_order: usize,
    out: &mut [i64],
) -> Result<(), String> {
    let method = br.read_bits_u64(2)?;
    let (param_bits, escape_param): (u32, u64) = match method {
        0 => (4, 0x0F),
        1 => (5, 0x1F),
        other => return Err(format!("Unsupported FLAC residual coding method {other}")),
    };
    let part_order = br.read_bits_u64(4)? as u32;
    let num_parts = 1usize << part_order;
    if (block_size >> part_order) < pred_order {
        return Err(format!(
            "Invalid FLAC Rice partition order {part_order} for block_size={block_size}, pred_order={pred_order}"
        ));
    }
    if block_size % num_parts != 0 {
        return Err(format!(
            "FLAC block_size {block_size} is not divisible by {num_parts} Rice partitions"
        ));
    }
    let part_base = block_size / num_parts;
    let mut write_idx = pred_order;

    for p in 0..num_parts {
        let count = if p == 0 {
            part_base - pred_order
        } else {
            part_base
        };
        let rice_param = br.read_bits_u64(param_bits)?;
        if rice_param == escape_param {
            let raw_bits = br.read_bits_u64(5)? as u32;
            if raw_bits == 0 {
                for slot in &mut out[write_idx..write_idx + count] {
                    *slot = 0;
                }
            } else {
                for slot in &mut out[write_idx..write_idx + count] {
                    *slot = br.read_bits_i64(raw_bits)?;
                }
            }
        } else {
            let k = rice_param as u32;
            for slot in &mut out[write_idx..write_idx + count] {
                let q = br.read_unary_zeros()?;
                let r = if k > 0 { br.read_bits_u64(k)? } else { 0 };
                let u = (q << k) | r;
                *slot = ((u >> 1) as i64) ^ -((u & 1) as i64);
            }
        }
        write_idx += count;
    }

    if write_idx != block_size {
        return Err("FLAC residual partition sample count mismatch".to_owned());
    }
    Ok(())
}

fn decode_subframe(
    br: &mut FlacBitReader<'_>,
    block_size: usize,
    sub_bps: u32,
) -> Result<Vec<i64>, String> {
    if br.read_bit()? != 0 {
        return Err("Invalid FLAC subframe header (expected leading zero bit)".to_owned());
    }
    let sub_type = br.read_bits_u64(6)? as u8;
    let wasted_flag = br.read_bit()?;
    let wasted = if wasted_flag != 0 {
        (br.read_unary_zeros()? as u32)
            .checked_add(1)
            .ok_or("FLAC wasted-bits overflow")?
    } else {
        0
    };
    if wasted >= sub_bps {
        return Err(format!(
            "Invalid FLAC wasted bits ({wasted}) >= subframe bit depth ({sub_bps})"
        ));
    }
    let bps = sub_bps - wasted;
    let mut samples = vec![0i64; block_size];

    match sub_type {
        0 => {
            // CONSTANT
            let c = br.read_bits_i64(bps)?;
            samples.fill(c);
        }
        1 => {
            // VERBATIM
            for s in &mut samples {
                *s = br.read_bits_i64(bps)?;
            }
        }
        8..=12 => {
            // FIXED predictor (order 0..=4)
            let order = usize::from(sub_type - 8);
            if order > block_size {
                return Err("FLAC FIXED predictor order exceeds block_size".to_owned());
            }
            for item in samples.iter_mut().take(order) {
                *item = br.read_bits_i64(bps)?;
            }
            decode_residuals(br, block_size, order, &mut samples)?;
            for i in order..block_size {
                let pred = match order {
                    0 => 0,
                    1 => samples[i - 1],
                    2 => 2 * samples[i - 1] - samples[i - 2],
                    3 => 3 * samples[i - 1] - 3 * samples[i - 2] + samples[i - 3],
                    4 => {
                        4 * samples[i - 1] - 6 * samples[i - 2] + 4 * samples[i - 3]
                            - samples[i - 4]
                    }
                    _ => unreachable!(),
                };
                samples[i] = samples[i].wrapping_add(pred);
            }
        }
        32..=63 => {
            // LPC predictor (order 1..=32)
            let order = usize::from(sub_type - 32) + 1;
            if order > block_size {
                return Err("FLAC LPC predictor order exceeds block_size".to_owned());
            }
            for item in samples.iter_mut().take(order) {
                *item = br.read_bits_i64(bps)?;
            }
            let prec_m1 = br.read_bits_u64(4)? as u32;
            if prec_m1 == 0x0F {
                return Err("Invalid FLAC QLP coefficient precision 0b1111".to_owned());
            }
            let qlp_prec = prec_m1 + 1;
            let qlp_shift = br.read_bits_i64(5)?;
            if qlp_shift < 0 {
                return Err(format!("Negative FLAC QLP shift ({qlp_shift}) is invalid"));
            }
            let mut coeffs = [0i64; 32];
            for c in coeffs.iter_mut().take(order) {
                *c = br.read_bits_i64(qlp_prec)?;
            }
            decode_residuals(br, block_size, order, &mut samples)?;
            let shift = qlp_shift as u32;
            for i in order..block_size {
                let mut acc: i128 = 0;
                for j in 0..order {
                    acc += i128::from(coeffs[j]) * i128::from(samples[i - 1 - j]);
                }
                let pred = (acc >> shift) as i64;
                samples[i] = samples[i].wrapping_add(pred);
            }
        }
        other => {
            return Err(format!("Reserved/invalid FLAC subframe type {other}"));
        }
    }

    if wasted > 0 {
        for s in &mut samples {
            *s <<= wasted;
        }
    }
    Ok(samples)
}

/// Skip an optional leading ID3v2 header if present before the `fLaC` stream marker.
pub fn strip_leading_id3v2(bytes: &[u8]) -> &[u8] {
    let mut cur = bytes;
    for _ in 0..4 {
        if cur.len() >= 10 && &cur[0..3] == b"ID3" {
            let flags = cur[5];
            let s0 = usize::from(cur[6] & 0x7F);
            let s1 = usize::from(cur[7] & 0x7F);
            let s2 = usize::from(cur[8] & 0x7F);
            let s3 = usize::from(cur[9] & 0x7F);
            let tag_size = (s0 << 21) | (s1 << 14) | (s2 << 7) | s3;
            let footer = if flags & 0x10 != 0 { 10 } else { 0 };
            let total = 10 + tag_size + footer;
            if total < cur.len() {
                cur = &cur[total..];
                continue;
            }
        }
        break;
    }
    cur
}

/// Decode a complete RFC 9639 FLAC byte slice into normalized floating-point interleaved PCM.
pub fn decode_flac_bytes(raw_bytes: &[u8], path: &Path) -> Result<DecodedPcm, String> {
    let bytes = strip_leading_id3v2(raw_bytes);
    if bytes.len() < 42 || &bytes[0..4] != b"fLaC" {
        return Err(format!(
            "{} is not a valid FLAC file (missing fLaC marker)",
            path.display()
        ));
    }

    let mut pos = 4usize;
    let mut stream_sr = 0u32;
    let mut stream_ch = 0usize;
    let mut stream_bps = 0u32;
    let mut expected_total_samples = 0u64;
    let mut saw_streaminfo = false;

    loop {
        if pos + 4 > bytes.len() {
            return Err(format!(
                "Truncated FLAC metadata header in {}",
                path.display()
            ));
        }
        let hdr = bytes[pos];
        let is_last = (hdr & 0x80) != 0;
        let block_type = hdr & 0x7F;
        if block_type == 127 {
            return Err(format!(
                "Invalid FLAC metadata block type 127 in {}",
                path.display()
            ));
        }
        let len = ((usize::from(bytes[pos + 1]) << 16)
            | (usize::from(bytes[pos + 2]) << 8)
            | usize::from(bytes[pos + 3])) as usize;
        pos += 4;
        if pos + len > bytes.len() {
            return Err(format!(
                "Truncated FLAC metadata block in {}",
                path.display()
            ));
        }
        let body = &bytes[pos..pos + len];
        if block_type == 0 {
            if len != 34 {
                return Err(format!(
                    "Invalid FLAC STREAMINFO length {len} (expected 34) in {}",
                    path.display()
                ));
            }
            stream_sr = (u32::from(body[10]) << 12)
                | (u32::from(body[11]) << 4)
                | (u32::from(body[12]) >> 4);
            stream_ch = usize::from(((body[12] >> 1) & 0x07) + 1);
            stream_bps = u32::from((((body[12] & 0x01) << 4) | (body[13] >> 4)) + 1);
            expected_total_samples = (u64::from(body[13] & 0x0F) << 32)
                | (u64::from(body[14]) << 24)
                | (u64::from(body[15]) << 16)
                | (u64::from(body[16]) << 8)
                | u64::from(body[17]);
            saw_streaminfo = true;
        }
        pos += len;
        if is_last {
            break;
        }
    }

    if !saw_streaminfo
        || stream_sr == 0
        || !(1..=8).contains(&stream_ch)
        || !(4..=32).contains(&stream_bps)
    {
        return Err(format!(
            "Invalid or missing FLAC STREAMINFO in {} (sr={stream_sr}, ch={stream_ch}, bps={stream_bps})",
            path.display()
        ));
    }

    let mut samples = if expected_total_samples > 0 && expected_total_samples <= 64_000_000 {
        Vec::with_capacity((expected_total_samples as usize) * stream_ch)
    } else {
        Vec::new()
    };
    let mut decoded_frames = 0u64;

    while pos < bytes.len() {
        // Ignore trailing zero padding or ID3v1 tag at EOF if all samples were decoded.
        if expected_total_samples > 0 && decoded_frames >= expected_total_samples {
            break;
        }
        if bytes.len() - pos == 128 && &bytes[pos..pos + 3] == b"TAG" {
            break;
        }
        let frame_start = pos;
        if pos + 6 > bytes.len() {
            return Err(format!(
                "Truncated FLAC audio frame header in {}",
                path.display()
            ));
        }
        let b0 = bytes[pos];
        let b1 = bytes[pos + 1];
        if b0 != 0xFF || (b1 & 0xFC) != 0xF8 {
            return Err(format!(
                "Lost FLAC frame sync at byte {pos} in {} (got 0x{b0:02X} 0x{b1:02X})",
                path.display()
            ));
        }
        let b2 = bytes[pos + 2];
        let b3 = bytes[pos + 3];
        if (b3 & 0x01) != 0 {
            return Err(format!(
                "Non-zero reserved bit in FLAC frame header in {}",
                path.display()
            ));
        }
        let bs_code = b2 >> 4;
        let sr_code = b2 & 0x0F;
        let ch_assign = b3 >> 4;
        let bps_code = (b3 >> 1) & 0x07;
        pos += 4;

        let _frame_or_sample_num = read_utf8_coded_u64(bytes, &mut pos)?;

        let block_size: usize = match bs_code {
            0 => return Err("Reserved FLAC block size code 0".to_owned()),
            1 => 192,
            2..=5 => 576 << (bs_code - 2),
            6 => {
                if pos >= bytes.len() {
                    return Err("Truncated FLAC 8-bit block size".to_owned());
                }
                let v = usize::from(bytes[pos]) + 1;
                pos += 1;
                v
            }
            7 => {
                if pos + 2 > bytes.len() {
                    return Err("Truncated FLAC 16-bit block size".to_owned());
                }
                let v = usize::from(u16::from_be_bytes([bytes[pos], bytes[pos + 1]])) + 1;
                pos += 2;
                v
            }
            8..=15 => 256 << (bs_code - 8),
            _ => unreachable!(),
        };

        let frame_sr: u32 = match sr_code {
            0 => stream_sr,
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
                if pos >= bytes.len() {
                    return Err("Truncated FLAC 8-bit sample rate".to_owned());
                }
                let v = u32::from(bytes[pos]) * 1000;
                pos += 1;
                v
            }
            13 => {
                if pos + 2 > bytes.len() {
                    return Err("Truncated FLAC 16-bit sample rate".to_owned());
                }
                let v = u32::from(u16::from_be_bytes([bytes[pos], bytes[pos + 1]]));
                pos += 2;
                v
            }
            14 => {
                if pos + 2 > bytes.len() {
                    return Err("Truncated FLAC 16-bit tens-of-Hz sample rate".to_owned());
                }
                let v = u32::from(u16::from_be_bytes([bytes[pos], bytes[pos + 1]])) * 10;
                pos += 2;
                v
            }
            _ => return Err("Invalid FLAC sample rate code 15".to_owned()),
        };
        if frame_sr != stream_sr {
            return Err(format!(
                "Variable sample rate FLAC frame ({frame_sr} != {stream_sr}) unsupported in {}",
                path.display()
            ));
        }

        let frame_bps: u32 = match bps_code {
            0 => stream_bps,
            1 => 8,
            2 => 12,
            3 => return Err("Reserved FLAC sample size code 3".to_owned()),
            4 => 16,
            5 => 20,
            6 => 24,
            7 => 32,
            _ => unreachable!(),
        };

        if pos >= bytes.len() {
            return Err(format!(
                "Missing FLAC frame header CRC-8 in {}",
                path.display()
            ));
        }
        let expected_crc8 = bytes[pos];
        let actual_crc8 = flac_crc8(&bytes[frame_start..pos]);
        if actual_crc8 != expected_crc8 {
            return Err(format!(
                "FLAC frame header CRC-8 mismatch at byte {frame_start} in {} (expected 0x{expected_crc8:02X}, computed 0x{actual_crc8:02X})",
                path.display()
            ));
        }
        pos += 1;

        let frame_ch: usize = match ch_assign {
            0..=7 => usize::from(ch_assign) + 1,
            8..=10 => 2,
            _ => return Err(format!("Reserved FLAC channel assignment {ch_assign}")),
        };
        if frame_ch != stream_ch {
            return Err(format!(
                "FLAC channel count changed mid-stream ({frame_ch} != {stream_ch}) in {}",
                path.display()
            ));
        }

        let mut br = FlacBitReader::new(bytes, pos);
        let mut subframes: Vec<Vec<i64>> = Vec::with_capacity(frame_ch);
        for ch in 0..frame_ch {
            let is_side = (ch_assign == 8 && ch == 1)
                || (ch_assign == 9 && ch == 0)
                || (ch_assign == 10 && ch == 1);
            let sub_bps = frame_bps + u32::from(is_side);
            subframes.push(decode_subframe(&mut br, block_size, sub_bps)?);
        }

        let footer_pos = br.align_to_byte_zero_padded()?;
        if footer_pos + 2 > bytes.len() {
            return Err(format!(
                "Truncated FLAC frame CRC-16 footer in {}",
                path.display()
            ));
        }
        let expected_crc16 = u16::from_be_bytes([bytes[footer_pos], bytes[footer_pos + 1]]);
        let actual_crc16 = flac_crc16(&bytes[frame_start..footer_pos]);
        if actual_crc16 != expected_crc16 {
            return Err(format!(
                "FLAC frame CRC-16 mismatch at byte {frame_start} in {} (expected 0x{expected_crc16:04X}, computed 0x{actual_crc16:04X})",
                path.display()
            ));
        }
        pos = footer_pos + 2;

        // Stereo decorrelation reconstruction (RFC 9639 §9.1).
        match ch_assign {
            8 => {
                // Left + Side (S = L - R => R = L - S)
                let (left, right) = subframes.split_at_mut(1);
                for i in 0..block_size {
                    right[0][i] = left[0][i] - right[0][i];
                }
            }
            9 => {
                // Side + Right (S = L - R => L = S + R)
                let (left, right) = subframes.split_at_mut(1);
                for i in 0..block_size {
                    left[0][i] += right[0][i];
                }
            }
            10 => {
                // Mid + Side
                let (mid_s, side_s) = subframes.split_at_mut(1);
                for i in 0..block_size {
                    let s = side_s[0][i];
                    let m = (mid_s[0][i] << 1) | (s & 1);
                    mid_s[0][i] = (m + s) >> 1;
                    side_s[0][i] = (m - s) >> 1;
                }
            }
            _ => {}
        }

        let norm = (1u64 << (frame_bps - 1)) as f64;
        for i in 0..block_size {
            for ch in &subframes {
                let s = (ch[i] as f64 / norm).clamp(-1.0, 1.0) as f32;
                samples.push(s);
            }
        }
        decoded_frames += block_size as u64;
    }

    if decoded_frames == 0 || samples.is_empty() {
        return Err(format!(
            "FLAC file {} contains zero audio frames",
            path.display()
        ));
    }
    if expected_total_samples > 0 && decoded_frames != expected_total_samples {
        return Err(format!(
            "Truncated FLAC stream in {}: decoded {decoded_frames} frames, STREAMINFO declared {expected_total_samples}",
            path.display()
        ));
    }

    Ok(DecodedPcm {
        sample_rate: stream_sr,
        channels: stream_ch,
        samples,
    })
}
