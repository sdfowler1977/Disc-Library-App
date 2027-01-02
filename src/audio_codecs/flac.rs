//! Pure-Rust RFC 9639 FLAC encoder and decoder.
//!
//! Encodes 1..8 channel 24-bit lossless FLAC streams with valid `STREAMINFO`
//! (including RFC 1321 MD5 checksum), playback-only `VORBIS_COMMENT` language
//! and title metadata, mid-side stereo decorrelation, CONSTANT/FIXED(0..4)
//! Rice2 entropy coding with VERBATIM fallback, CRC-8 frame headers, and
//! CRC-16 frame footers.
//!
//! Decodes all standard RFC 9639 FLAC streams including CONSTANT, VERBATIM,
//! FIXED (0..4), and LPC (1..32) subframes, Rice and Rice2 partitions, wasted
//! bits, left-side/right-side/mid-side stereo, 8/16/24-bit PCM, and standalone
//! packet mode for Matroska (`A_FLAC`) and Ogg FLAC containers.

use super::{f32_to_i24, i24_to_f32, normalize_language_code, PcmTrack};
use std::io::Read;

const DEFAULT_BLOCK_SIZE: usize = 4096;

/// CRC-8 with polynomial 0x07 (RFC 9639 frame header check).
fn crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &byte in data {
        crc ^= byte;
        for _ in 0..8 {
            crc = if (crc & 0x80) != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// CRC-16 with polynomial 0x8005 (RFC 9639 frame footer check).
fn crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if (crc & 0x8000) != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// Minimal RFC 1321 MD5 for FLAC STREAMINFO PCM checksum.
pub struct Md5 {
    state: [u32; 4],
    count: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Md5 {
    pub fn new() -> Self {
        Self {
            state: [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476],
            count: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.count += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().unwrap();
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 16] {
        let bit_len = self.count.wrapping_mul(8);
        self.update(&[0x80]);
        let pad = if self.buf_len <= 56 {
            56 - self.buf_len
        } else {
            120 - self.buf_len
        };
        let zeros = [0u8; 64];
        let mut rem = pad;
        while rem > 0 {
            let n = rem.min(64);
            self.update(&zeros[..n]);
            rem -= n;
        }
        self.update(&bit_len.to_le_bytes());
        let mut out = [0u8; 16];
        for (i, &w) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        const S: [u32; 64] = [
            7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14,
            20, 5, 9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11,
            16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
        ];
        const K: [u32; 64] = [
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
            0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
            0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
            0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
            0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
            0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
            0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
            0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
            0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
            0xeb86d391,
        ];
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        let [mut a, mut b, mut c, mut d] = self.state;
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            b = b.wrapping_add(
                a.wrapping_add(f)
                    .wrapping_add(K[i])
                    .wrapping_add(m[g])
                    .rotate_left(S[i]),
            );
            a = temp;
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
    }
}

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(4096),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, value: u64, count: u8) {
        for shift in (0..count).rev() {
            let bit = ((value >> shift) & 1) as u8;
            self.cur = (self.cur << 1) | bit;
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn write_signed(&mut self, value: i64, bits: u8) {
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        self.write_bits((value as u64) & mask, bits);
    }

    fn write_unary(&mut self, zeros: u64) {
        let mut rem = zeros;
        while rem >= 32 {
            self.write_bits(0, 32);
            rem -= 32;
        }
        if rem > 0 {
            self.write_bits(0, rem as u8);
        }
        self.write_bits(1, 1);
    }

    fn align_zero(&mut self) {
        if self.bits != 0 {
            self.cur <<= 8 - self.bits;
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn write_byte(&mut self, b: u8) {
        if self.bits == 0 {
            self.bytes.push(b);
        } else {
            self.write_bits(u64::from(b), 8);
        }
    }

    fn write_utf8_number(&mut self, v: u64) {
        if v < 0x80 {
            self.write_byte(v as u8);
        } else if v < 0x800 {
            self.write_byte(0xC0 | ((v >> 6) as u8));
            self.write_byte(0x80 | ((v & 0x3F) as u8));
        } else if v < 0x1_0000 {
            self.write_byte(0xE0 | ((v >> 12) as u8));
            self.write_byte(0x80 | (((v >> 6) & 0x3F) as u8));
            self.write_byte(0x80 | ((v & 0x3F) as u8));
        } else if v < 0x20_0000 {
            self.write_byte(0xF0 | ((v >> 18) as u8));
            self.write_byte(0x80 | (((v >> 12) & 0x3F) as u8));
            self.write_byte(0x80 | (((v >> 6) & 0x3F) as u8));
            self.write_byte(0x80 | ((v & 0x3F) as u8));
        } else if v < 0x400_0000 {
            self.write_byte(0xF8 | ((v >> 24) as u8));
            self.write_byte(0x80 | (((v >> 18) & 0x3F) as u8));
            self.write_byte(0x80 | (((v >> 12) & 0x3F) as u8));
            self.write_byte(0x80 | (((v >> 6) & 0x3F) as u8));
            self.write_byte(0x80 | ((v & 0x3F) as u8));
        } else if v < 0x8000_0000 {
            self.write_byte(0xFC | ((v >> 30) as u8));
            self.write_byte(0x80 | (((v >> 24) & 0x3F) as u8));
            self.write_byte(0x80 | (((v >> 18) & 0x3F) as u8));
            self.write_byte(0x80 | (((v >> 12) & 0x3F) as u8));
            self.write_byte(0x80 | (((v >> 6) & 0x3F) as u8));
            self.write_byte(0x80 | ((v & 0x3F) as u8));
        } else {
            self.write_byte(0xFE);
            for shift in (0..6).rev() {
                self.write_byte(0x80 | (((v >> (shift * 6)) & 0x3F) as u8));
            }
        }
    }

    fn bit_len(&self) -> usize {
        self.bytes.len() * 8 + usize::from(self.bits)
    }
}

enum FrameDecodeError {
    UnexpectedEof,
    Invalid(String),
}

impl FrameDecodeError {
    fn into_string(self) -> String {
        match self {
            Self::UnexpectedEof => "FLAC stream ended unexpectedly".into(),
            Self::Invalid(msg) => msg,
        }
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], byte_offset: usize) -> Self {
        Self {
            data,
            bit_pos: byte_offset * 8,
        }
    }

    fn byte_pos(&self) -> usize {
        self.bit_pos / 8
    }

    fn read_bits(&mut self, count: u8) -> Result<u64, FrameDecodeError> {
        if count == 0 {
            return Ok(0);
        }
        if self.bit_pos + usize::from(count) > self.data.len() * 8 {
            return Err(FrameDecodeError::UnexpectedEof);
        }
        let mut out = 0u64;
        for _ in 0..count {
            let byte = self.data[self.bit_pos / 8];
            let bit = (byte >> (7 - (self.bit_pos % 8))) & 1;
            out = (out << 1) | u64::from(bit);
            self.bit_pos += 1;
        }
        Ok(out)
    }

    fn read_signed(&mut self, bits: u8) -> Result<i64, FrameDecodeError> {
        let raw = self.read_bits(bits)?;
        if bits == 0 {
            return Ok(0);
        }
        let sign_bit = 1u64 << (bits - 1);
        if (raw & sign_bit) != 0 {
            let ext = if bits >= 64 {
                0
            } else {
                !((1u64 << bits) - 1)
            };
            Ok((raw | ext) as i64)
        } else {
            Ok(raw as i64)
        }
    }

    fn read_unary(&mut self) -> Result<u64, FrameDecodeError> {
        let mut zeros = 0u64;
        loop {
            if self.bit_pos >= self.data.len() * 8 {
                return Err(FrameDecodeError::UnexpectedEof);
            }
            let byte = self.data[self.bit_pos / 8];
            let bit = (byte >> (7 - (self.bit_pos % 8))) & 1;
            self.bit_pos += 1;
            if bit == 1 {
                return Ok(zeros);
            }
            zeros += 1;
            if zeros > (1 << 24) {
                return Err(FrameDecodeError::Invalid(
                    "FLAC unary quotient overflow".into(),
                ));
            }
        }
    }

    fn align_byte(&mut self) {
        let rem = self.bit_pos % 8;
        if rem != 0 {
            self.bit_pos += 8 - rem;
        }
    }

    fn read_byte(&mut self) -> Result<u8, FrameDecodeError> {
        Ok(self.read_bits(8)? as u8)
    }

    fn read_utf8_number(&mut self) -> Result<u64, FrameDecodeError> {
        let first = self.read_byte()?;
        if first & 0x80 == 0 {
            return Ok(u64::from(first));
        }
        let (mut val, extra) = if first & 0xE0 == 0xC0 {
            (u64::from(first & 0x1F), 1)
        } else if first & 0xF0 == 0xE0 {
            (u64::from(first & 0x0F), 2)
        } else if first & 0xF8 == 0xF0 {
            (u64::from(first & 0x07), 3)
        } else if first & 0xFC == 0xF8 {
            (u64::from(first & 0x03), 4)
        } else if first & 0xFE == 0xFC {
            (u64::from(first & 0x01), 5)
        } else if first == 0xFE {
            (0u64, 6)
        } else {
            return Err(FrameDecodeError::Invalid(
                "Invalid FLAC UTF-8 coded frame number".into(),
            ));
        };
        for _ in 0..extra {
            let b = self.read_byte()?;
            if b & 0xC0 != 0x80 {
                return Err(FrameDecodeError::Invalid(
                    "Invalid FLAC UTF-8 continuation byte".into(),
                ));
            }
            val = (val << 6) | u64::from(b & 0x3F);
        }
        Ok(val)
    }
}

fn fixed_residuals(samples: &[i64], order: usize) -> Vec<i64> {
    let mut res = Vec::with_capacity(samples.len().saturating_sub(order));
    for i in order..samples.len() {
        let pred = match order {
            0 => 0,
            1 => samples[i - 1],
            2 => 2 * samples[i - 1] - samples[i - 2],
            3 => 3 * samples[i - 1] - 3 * samples[i - 2] + samples[i - 3],
            4 => 4 * samples[i - 1] - 6 * samples[i - 2] + 4 * samples[i - 3] - samples[i - 4],
            _ => 0,
        };
        res.push(samples[i] - pred);
    }
    res
}

fn zigzag_encode(r: i64) -> u64 {
    if r >= 0 {
        (r as u64) << 1
    } else {
        (((-r) as u64) << 1) - 1
    }
}

fn encode_subframe(samples: &[i64], bps: u8) -> Vec<u8> {
    let n = samples.len();
    // 1. Check CONSTANT subframe
    if n > 0 && samples.iter().all(|&s| s == samples[0]) {
        let mut bw = BitWriter::new();
        bw.write_bits(0, 1); // zero pad
        bw.write_bits(0, 6); // SUBFRAME_CONSTANT
        bw.write_bits(0, 1); // no wasted bits
        bw.write_signed(samples[0], bps);
        return pack_subframe_bits(bw);
    }

    // 2. Build VERBATIM baseline
    let mut best = {
        let mut bw = BitWriter::new();
        bw.write_bits(0, 1);
        bw.write_bits(1, 6); // SUBFRAME_VERBATIM
        bw.write_bits(0, 1);
        for &s in samples {
            bw.write_signed(s, bps);
        }
        bw
    };

    // 3. Try FIXED orders 0..=4 with Rice2 partition order 0
    for order in 0..=4usize {
        if n <= order {
            continue;
        }
        let residuals = fixed_residuals(samples, order);
        let max_u = residuals
            .iter()
            .map(|&r| zigzag_encode(r))
            .max()
            .unwrap_or(0);
        // Compute optimal Rice2 parameter (0..=30)
        let mean_u: f64 = residuals
            .iter()
            .map(|&r| zigzag_encode(r) as f64)
            .sum::<f64>()
            / (residuals.len().max(1) as f64);
        let mut k = if mean_u <= 1.0 {
            0u8
        } else {
            (mean_u.log2().floor() as u8).min(30)
        };
        // Avoid pathological unary quotient runs on transient spikes
        while k < 30 && (max_u >> k) > 256 {
            k += 1;
        }
        if (max_u >> k) > 4096 {
            continue;
        }
        let mut est_bits = 8 + order * usize::from(bps) + 2 + 4 + 5;
        let mut exceed = false;
        for &r in &residuals {
            let u = zigzag_encode(r);
            let q = (u >> k) as usize;
            est_bits += q + 1 + usize::from(k);
            if est_bits >= best.bit_len() {
                exceed = true;
                break;
            }
        }
        if exceed {
            continue;
        }
        let mut bw = BitWriter::new();
        bw.write_bits(0, 1);
        bw.write_bits(8 + order as u64, 6); // SUBFRAME_FIXED
        bw.write_bits(0, 1); // no wasted bits
        for &warm in &samples[..order] {
            bw.write_signed(warm, bps);
        }
        bw.write_bits(1, 2); // CODING_METHOD_PARTITIONED_RICE2
        bw.write_bits(0, 4); // partition order 0 (1 partition)
        bw.write_bits(u64::from(k), 5);
        let mask = if k == 0 { 0 } else { (1u64 << k) - 1 };
        for &r in &residuals {
            let u = zigzag_encode(r);
            bw.write_unary(u >> k);
            if k > 0 {
                bw.write_bits(u & mask, k);
            }
        }
        if bw.bit_len() < best.bit_len() {
            best = bw;
        }
    }
    pack_subframe_bits(best)
}

/// Store (bit_len_u32_le, raw_bytes) internally so multiple subframes can be
/// appended bit-accurately into one FLAC frame.
fn pack_subframe_bits(mut bw: BitWriter) -> Vec<u8> {
    let bits = bw.bit_len() as u32;
    bw.align_zero();
    let mut out = Vec::with_capacity(4 + bw.bytes.len());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(&bw.bytes);
    out
}

fn append_packed_bits(dst: &mut BitWriter, packed: &[u8]) {
    let total_bits = u32::from_le_bytes([packed[0], packed[1], packed[2], packed[3]]) as usize;
    let payload = &packed[4..];
    let full_bytes = total_bits / 8;
    let rem_bits = (total_bits % 8) as u8;
    for &b in &payload[..full_bytes] {
        dst.write_byte(b);
    }
    if rem_bits > 0 {
        let last = payload[full_bytes] >> (8 - rem_bits);
        dst.write_bits(u64::from(last), rem_bits);
    }
}

fn sample_rate_code(rate: u32) -> (u8, Option<u16>, u8) {
    match rate {
        88_200 => (0b0001, None, 0),
        176_400 => (0b0010, None, 0),
        192_000 => (0b0011, None, 0),
        8_000 => (0b0100, None, 0),
        16_000 => (0b0101, None, 0),
        22_050 => (0b0110, None, 0),
        24_000 => (0b0111, None, 0),
        32_000 => (0b1000, None, 0),
        44_100 => (0b1001, None, 0),
        48_000 => (0b1010, None, 0),
        96_000 => (0b1011, None, 0),
        r if r <= 65_535 => (0b1101, Some(r as u16), 16),
        r if r % 10 == 0 && (r / 10) <= 65_535 => (0b1110, Some((r / 10) as u16), 16),
        _ => (0b0000, None, 0), // from STREAMINFO
    }
}

fn block_size_code(block_size: usize) -> (u8, Option<u16>, u8) {
    match block_size {
        192 => (0b0001, None, 0),
        576 => (0b0010, None, 0),
        1152 => (0b0011, None, 0),
        2304 => (0b0100, None, 0),
        4608 => (0b0101, None, 0),
        256 => (0b1000, None, 0),
        512 => (0b1001, None, 0),
        1024 => (0b1010, None, 0),
        2048 => (0b1011, None, 0),
        4096 => (0b1100, None, 0),
        8192 => (0b1101, None, 0),
        16384 => (0b1110, None, 0),
        32768 => (0b1111, None, 0),
        n if n <= 256 => (0b0110, Some((n - 1) as u16), 8),
        n => (0b0111, Some((n - 1) as u16), 16),
    }
}

fn encode_frame(
    channel_blocks: &[Vec<i64>],
    sample_rate: u32,
    frame_index: u64,
    bps: u8,
) -> Vec<u8> {
    let channels = channel_blocks.len();
    let block_size = channel_blocks[0].len();

    // For stereo, compare independent vs mid-side and pick smaller
    let (chan_assign, packed_subframes): (u8, Vec<Vec<u8>>) = if channels == 2 {
        let ind = vec![
            encode_subframe(&channel_blocks[0], bps),
            encode_subframe(&channel_blocks[1], bps),
        ];
        let ind_bits: usize = ind
            .iter()
            .map(|p| u32::from_le_bytes([p[0], p[1], p[2], p[3]]) as usize)
            .sum();

        let mut mid = Vec::with_capacity(block_size);
        let mut side = Vec::with_capacity(block_size);
        for i in 0..block_size {
            let l = channel_blocks[0][i];
            let r = channel_blocks[1][i];
            mid.push((l + r) >> 1);
            side.push(l - r);
        }
        let ms = vec![encode_subframe(&mid, bps), encode_subframe(&side, bps + 1)];
        let ms_bits: usize = ms
            .iter()
            .map(|p| u32::from_le_bytes([p[0], p[1], p[2], p[3]]) as usize)
            .sum();
        if ms_bits < ind_bits {
            (0b1010, ms)
        } else {
            (0b0001, ind)
        }
    } else {
        let subs: Vec<Vec<u8>> = channel_blocks
            .iter()
            .map(|ch| encode_subframe(ch, bps))
            .collect();
        ((channels - 1) as u8, subs)
    };

    let (bs_code, bs_ext, bs_ext_bits) = block_size_code(block_size);
    let (sr_code, sr_ext, sr_ext_bits) = sample_rate_code(sample_rate);
    let bps_code: u8 = match bps {
        8 => 0b001,
        12 => 0b010,
        16 => 0b100,
        20 => 0b101,
        24 => 0b110,
        _ => 0b000,
    };

    let mut bw = BitWriter::new();
    bw.write_bits(0x3FFE, 14); // sync
    bw.write_bits(0, 1); // reserved
    bw.write_bits(0, 1); // fixed blocksize strategy
    bw.write_bits(u64::from(bs_code), 4);
    bw.write_bits(u64::from(sr_code), 4);
    bw.write_bits(u64::from(chan_assign), 4);
    bw.write_bits(u64::from(bps_code), 3);
    bw.write_bits(0, 1); // reserved
    bw.write_utf8_number(frame_index);
    if let Some(ext) = bs_ext {
        bw.write_bits(u64::from(ext), bs_ext_bits);
    }
    if let Some(ext) = sr_ext {
        bw.write_bits(u64::from(ext), sr_ext_bits);
    }
    let header_crc = crc8(&bw.bytes);
    bw.write_byte(header_crc);

    for sub in &packed_subframes {
        append_packed_bits(&mut bw, sub);
    }
    bw.align_zero();
    let frame_crc = crc16(&bw.bytes);
    bw.write_byte((frame_crc >> 8) as u8);
    bw.write_byte((frame_crc & 0xFF) as u8);
    bw.bytes
}

fn build_streaminfo(
    sample_rate: u32,
    channels: usize,
    bps: u8,
    total_samples: u64,
    min_block: u16,
    max_block: u16,
    min_frame: u32,
    max_frame: u32,
    md5: [u8; 16],
) -> [u8; 34] {
    let mut info = [0u8; 34];
    info[0..2].copy_from_slice(&min_block.to_be_bytes());
    info[2..4].copy_from_slice(&max_block.to_be_bytes());
    info[4] = ((min_frame >> 16) & 0xFF) as u8;
    info[5] = ((min_frame >> 8) & 0xFF) as u8;
    info[6] = (min_frame & 0xFF) as u8;
    info[7] = ((max_frame >> 16) & 0xFF) as u8;
    info[8] = ((max_frame >> 8) & 0xFF) as u8;
    info[9] = (max_frame & 0xFF) as u8;
    let packed: u64 = ((u64::from(sample_rate) & 0xF_FFFF) << 44)
        | (((channels as u64 - 1) & 0x7) << 41)
        | (((u64::from(bps) - 1) & 0x1F) << 36)
        | (total_samples & 0xF_FFFF_FFFF);
    info[10..18].copy_from_slice(&packed.to_be_bytes());
    info[18..34].copy_from_slice(&md5);
    info
}

fn build_vorbis_comment(language: [u8; 3], name: &str) -> Vec<u8> {
    // Playback-only metadata: empty vendor string (zero provenance).
    let mut comments = Vec::new();
    let lang = std::str::from_utf8(&language).unwrap_or("und");
    if lang != "und" {
        comments.push(format!("LANGUAGE={lang}"));
    }
    if !name.is_empty() && name != "Sound" {
        comments.push(format!("TITLE={name}"));
    }
    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_le_bytes()); // vendor length = 0
    body.extend_from_slice(&(comments.len() as u32).to_le_bytes());
    for entry in comments {
        body.extend_from_slice(&(entry.len() as u32).to_le_bytes());
        body.extend_from_slice(entry.as_bytes());
    }
    body
}

// RFC 9639 Section 8.2 / Section 9: FLAC signed two's-complement N-bit PCM
// sample range [-2^(N-1), 2^(N-1) - 1] for N in {8, 16, 24}.
fn f64_to_flac_i64(sample: f64, bps: u8) -> i64 {
    if !sample.is_finite() {
        return 0;
    }
    let half = (1i64 << (bps - 1)) as f64;
    let min = -(1i64 << (bps - 1));
    let max = (1i64 << (bps - 1)) - 1;
    ((sample * half).round() as i64).clamp(min, max)
}

/// Encode interleaved `f64` samples into `(fLaC + STREAMINFO header, Vec<(raw_flac_frame, frame_samples)>)`
/// at an explicit bit depth (`8`, `16`, or `24`) without downcasting through `f32`.
pub fn encode_flac_packets_f64(
    samples: &[f64],
    sample_rate: u32,
    channels: usize,
    bps: u8,
) -> Result<(Vec<u8>, Vec<(Vec<u8>, u32)>), String> {
    if channels == 0 || samples.is_empty() || samples.len() % channels != 0 {
        return Err("FLAC track has no complete audio frames".into());
    }
    // RFC 9639 Section 8.2 (STREAMINFO): 3-bit channel count encodes 1..=8 channels
    // and 20-bit sample rate encodes 1..=655_350 Hz.
    if channels > 8 {
        return Err(format!("FLAC supports 1 to 8 channels, got {channels}"));
    }
    if sample_rate == 0 || sample_rate > 655_350 {
        return Err(format!("Unsupported FLAC sample rate {sample_rate}"));
    }
    if !matches!(bps, 8 | 16 | 24) {
        return Err(format!(
            "FLAC supports 8, 16, or 24-bit integer samples, got {bps}"
        ));
    }
    let total_frames = samples.len() / channels;
    let bytes_per_sample = usize::from(bps / 8);
    let mut md5 = Md5::new();
    let mut packets = Vec::with_capacity(total_frames.div_ceil(DEFAULT_BLOCK_SIZE));
    let mut min_frame = u32::MAX;
    let mut max_frame = 0u32;
    let mut min_block = u16::MAX;
    let mut max_block = 0u16;
    let schedule = crate::media_pipeline::compute::ConversionSchedule::current();
    let encode = |frame_index: usize| {
        let pos = frame_index * DEFAULT_BLOCK_SIZE;
        let count = (total_frames - pos).min(DEFAULT_BLOCK_SIZE);
        let mut ch_blocks = vec![Vec::with_capacity(count); channels];
        let mut raw = Vec::with_capacity(bytes_per_sample * channels * count);
        for i in 0..count {
            let base = (pos + i) * channels;
            for ch in 0..channels {
                let sample = f64_to_flac_i64(samples[base + ch], bps);
                ch_blocks[ch].push(sample);
                raw.extend_from_slice(&sample.to_le_bytes()[..bytes_per_sample]);
            }
        }
        (
            encode_frame(&ch_blocks, sample_rate, frame_index as u64, bps),
            count,
            raw,
        )
    };
    let width = schedule.as_ref().map_or(1, |s| s.workers);
    let blocks = total_frames.div_ceil(DEFAULT_BLOCK_SIZE);
    for base in (0..blocks).step_by(width) {
        let frames = match &schedule {
            Some(s) => s.ordered(width.min(blocks - base), |i| encode(base + i)),
            None => vec![encode(base)],
        };
        for (frame_bytes, count, raw) in frames {
            md5.update(&raw);
            let len = frame_bytes.len() as u32;
            min_frame = min_frame.min(len);
            max_frame = max_frame.max(len);
            min_block = min_block.min(count as u16);
            max_block = max_block.max(count as u16);
            packets.push((frame_bytes, count as u32));
        }
    }
    let digest = md5.finalize();
    let streaminfo = build_streaminfo(
        sample_rate,
        channels,
        bps,
        total_frames as u64,
        min_block,
        max_block,
        // RFC 9639 Section 8.2 (STREAMINFO): minimum/maximum frame size fields are 24-bit unsigned (max 0xFF_FFFF).
        min_frame.min(0xFF_FFFF),
        max_frame.min(0xFF_FFFF),
        digest,
    );
    let mut header = Vec::with_capacity(42);
    header.extend_from_slice(b"fLaC");
    header.push(0x80);
    header.extend_from_slice(&[0x00, 0x00, 34]);
    header.extend_from_slice(&streaminfo);
    Ok((header, packets))
}

/// Encode a `PcmTrack` into `(fLaC + STREAMINFO header, Vec<(raw_flac_frame, frame_samples)>)`
/// suitable for both native `.flac` files and Matroska `A_FLAC` / Ogg FLAC containers.
pub fn encode_flac_packets(track: &PcmTrack) -> Result<(Vec<u8>, Vec<(Vec<u8>, u32)>), String> {
    if track.frames() == 0 || track.channels == 0 {
        return Err("FLAC track has no audio frames".into());
    }
    if track.channels > 8 {
        return Err(format!(
            "FLAC supports 1 to 8 channels, got {}",
            track.channels
        ));
    }
    if track.sample_rate == 0 || track.sample_rate > 655_350 {
        return Err(format!(
            "Unsupported FLAC sample rate {}",
            track.sample_rate
        ));
    }
    let total_frames = track.frames();
    let channels = track.channels;
    let bps: u8 = 24;

    // Quantize to 24-bit signed PCM and compute exact RFC 1321 MD5
    let mut md5 = Md5::new();
    let mut packets = Vec::with_capacity(total_frames.div_ceil(DEFAULT_BLOCK_SIZE));
    let mut min_frame = u32::MAX;
    let mut max_frame = 0u32;
    let mut min_block = u16::MAX;
    let mut max_block = 0u16;
    let schedule = crate::media_pipeline::compute::ConversionSchedule::current();
    let encode = |frame_index: usize| {
        let pos = frame_index * DEFAULT_BLOCK_SIZE;
        let count = (total_frames - pos).min(DEFAULT_BLOCK_SIZE);
        let mut ch_blocks = vec![Vec::with_capacity(count); channels];
        let mut raw = Vec::with_capacity(3 * channels * count);
        for i in 0..count {
            let base = (pos + i) * channels;
            for ch in 0..channels {
                let sample = f32_to_i24(track.samples[base + ch]);
                ch_blocks[ch].push(i64::from(sample));
                raw.extend_from_slice(&sample.to_le_bytes()[..3]);
            }
        }
        (
            encode_frame(&ch_blocks, track.sample_rate, frame_index as u64, bps),
            count,
            raw,
        )
    };
    let width = schedule.as_ref().map_or(1, |s| s.workers);
    let blocks = total_frames.div_ceil(DEFAULT_BLOCK_SIZE);
    for base in (0..blocks).step_by(width) {
        let frames = match &schedule {
            Some(s) => s.ordered(width.min(blocks - base), |i| encode(base + i)),
            None => vec![encode(base)],
        };
        for (frame_bytes, count, raw) in frames {
            md5.update(&raw);
            let len = frame_bytes.len() as u32;
            min_frame = min_frame.min(len);
            max_frame = max_frame.max(len);
            min_block = min_block.min(count as u16);
            max_block = max_block.max(count as u16);
            packets.push((frame_bytes, count as u32));
        }
    }
    let digest = md5.finalize();

    let streaminfo = build_streaminfo(
        track.sample_rate,
        channels,
        bps,
        total_frames as u64,
        min_block,
        max_block,
        // RFC 9639 Section 8.2 (STREAMINFO): minimum/maximum frame size fields are 24-bit unsigned (max 0xFF_FFFF).
        min_frame.min(0xFF_FFFF),
        max_frame.min(0xFF_FFFF),
        digest,
    );
    let mut header = Vec::with_capacity(42);
    header.extend_from_slice(b"fLaC");
    header.push(0x80); // last metadata block = true, type = 0 (STREAMINFO)
    header.extend_from_slice(&[0x00, 0x00, 34]);
    header.extend_from_slice(&streaminfo);
    Ok((header, packets))
}

/// Encode a `PcmTrack` into a complete native RFC 9639 `.flac` file.
pub fn encode_flac(track: &PcmTrack) -> Result<Vec<u8>, String> {
    let (streaminfo_header, packets) = encode_flac_packets(track)?;
    let comment = build_vorbis_comment(track.language, &track.name);
    let payload_size: usize = packets.iter().map(|(p, _)| p.len()).sum();
    let mut out = Vec::with_capacity(streaminfo_header.len() + 4 + comment.len() + payload_size);
    // fLaC + STREAMINFO (not last because VORBIS_COMMENT follows)
    out.extend_from_slice(b"fLaC");
    out.push(0x00); // last = false, type = 0 (STREAMINFO)
    out.extend_from_slice(&[0x00, 0x00, 34]);
    out.extend_from_slice(&streaminfo_header[8..42]);
    // VORBIS_COMMENT (last = true, type = 4)
    let clen = comment.len() as u32;
    out.push(0x84);
    out.push(((clen >> 16) & 0xFF) as u8);
    out.push(((clen >> 8) & 0xFF) as u8);
    out.push((clen & 0xFF) as u8);
    out.extend_from_slice(&comment);
    for (frame, _) in packets {
        out.extend_from_slice(&frame);
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
pub struct FlacStreamInfo {
    pub min_block_size: u16,
    pub max_block_size: u16,
    pub min_frame_size: u32,
    pub max_frame_size: u32,
    pub sample_rate: u32,
    pub channels: usize,
    pub bps: u8,
    pub total_samples: u64,
}

#[derive(Clone, Debug)]
pub struct FlacStreamHeader {
    pub info: FlacStreamInfo,
    pub language: [u8; 3],
    pub name: String,
}

type StreamInfo = FlacStreamInfo;

fn parse_streaminfo(block: &[u8]) -> Result<StreamInfo, String> {
    if block.len() < 34 {
        return Err("FLAC STREAMINFO block is truncated".into());
    }
    let min_block_size = u16::from_be_bytes([block[0], block[1]]);
    let max_block_size = u16::from_be_bytes([block[2], block[3]]);
    let min_frame_size =
        (u32::from(block[4]) << 16) | (u32::from(block[5]) << 8) | u32::from(block[6]);
    let max_frame_size =
        (u32::from(block[7]) << 16) | (u32::from(block[8]) << 8) | u32::from(block[9]);
    let packed = u64::from_be_bytes(block[10..18].try_into().unwrap());
    let sample_rate = ((packed >> 44) & 0xF_FFFF) as u32;
    let channels = (((packed >> 41) & 0x7) as usize) + 1;
    let bps = (((packed >> 36) & 0x1F) as u8) + 1;
    let total_samples = packed & 0xF_FFFF_FFFF;
    if sample_rate == 0 || channels == 0 || !(4..=32).contains(&bps) {
        return Err("Invalid FLAC STREAMINFO parameters".into());
    }
    Ok(StreamInfo {
        min_block_size,
        max_block_size,
        min_frame_size,
        max_frame_size,
        sample_rate,
        channels,
        bps,
        total_samples,
    })
}

fn decode_residuals(
    br: &mut BitReader<'_>,
    block_size: usize,
    predictor_order: usize,
) -> Result<Vec<i64>, FrameDecodeError> {
    let method = br.read_bits(2)?;
    let (param_bits, escape_param) = match method {
        0 => (4u8, 15u64),
        1 => (5u8, 31u64),
        _ => {
            return Err(FrameDecodeError::Invalid(format!(
                "Unsupported FLAC residual coding method {method}"
            )))
        }
    };
    let partition_order = br.read_bits(4)? as u32;
    let partitions = 1usize << partition_order;
    if block_size % partitions != 0 {
        return Err(FrameDecodeError::Invalid(
            "FLAC block size is not divisible by Rice partition count".into(),
        ));
    }
    let part_size = block_size / partitions;
    if part_size < predictor_order {
        return Err(FrameDecodeError::Invalid(
            "FLAC Rice partition smaller than predictor order".into(),
        ));
    }
    let mut out = Vec::with_capacity(block_size - predictor_order);
    for p in 0..partitions {
        let count = if p == 0 {
            part_size - predictor_order
        } else {
            part_size
        };
        let param = br.read_bits(param_bits)?;
        if param == escape_param {
            let raw_bits = br.read_bits(5)? as u8;
            for _ in 0..count {
                out.push(if raw_bits == 0 {
                    0
                } else {
                    br.read_signed(raw_bits)?
                });
            }
        } else {
            let k = param as u8;
            for _ in 0..count {
                let q = br.read_unary()?;
                let rem = if k == 0 { 0 } else { br.read_bits(k)? };
                let u = (q << k) | rem;
                let signed = if (u & 1) == 0 {
                    (u >> 1) as i64
                } else {
                    -((u >> 1) as i64) - 1
                };
                out.push(signed);
            }
        }
    }
    Ok(out)
}

fn decode_subframe(
    br: &mut BitReader<'_>,
    block_size: usize,
    mut bps: u8,
) -> Result<Vec<i64>, FrameDecodeError> {
    let pad = br.read_bits(1)?;
    if pad != 0 {
        return Err(FrameDecodeError::Invalid(
            "Invalid FLAC subframe padding bit".into(),
        ));
    }
    let kind = br.read_bits(6)? as u8;
    let wasted = if br.read_bits(1)? != 0 {
        (br.read_unary()? + 1) as u8
    } else {
        0
    };
    if wasted >= bps {
        return Err(FrameDecodeError::Invalid(
            "Invalid FLAC wasted-bits count".into(),
        ));
    }
    bps -= wasted;

    let mut samples = match kind {
        0 => {
            let val = br.read_signed(bps)?;
            vec![val; block_size]
        }
        1 => {
            let mut v = Vec::with_capacity(block_size);
            for _ in 0..block_size {
                v.push(br.read_signed(bps)?);
            }
            v
        }
        8..=12 => {
            let order = usize::from(kind & 7);
            if order > block_size {
                return Err(FrameDecodeError::Invalid(
                    "FLAC FIXED order exceeds block size".into(),
                ));
            }
            let mut v = Vec::with_capacity(block_size);
            for _ in 0..order {
                v.push(br.read_signed(bps)?);
            }
            let res = decode_residuals(br, block_size, order)?;
            for (idx, r) in res.into_iter().enumerate() {
                let i = order + idx;
                let pred = match order {
                    0 => 0,
                    1 => v[i - 1],
                    2 => 2 * v[i - 1] - v[i - 2],
                    3 => 3 * v[i - 1] - 3 * v[i - 2] + v[i - 3],
                    4 => 4 * v[i - 1] - 6 * v[i - 2] + 4 * v[i - 3] - v[i - 4],
                    _ => 0,
                };
                v.push(pred + r);
            }
            v
        }
        32..=63 => {
            let order = usize::from(kind & 31) + 1;
            if order > block_size {
                return Err(FrameDecodeError::Invalid(
                    "FLAC LPC order exceeds block size".into(),
                ));
            }
            let mut v = Vec::with_capacity(block_size);
            for _ in 0..order {
                v.push(br.read_signed(bps)?);
            }
            let qlp_precision = (br.read_bits(4)? as u8) + 1;
            if qlp_precision == 16 {
                return Err(FrameDecodeError::Invalid(
                    "Invalid FLAC LPC coefficient precision".into(),
                ));
            }
            let shift = br.read_signed(5)?;
            if shift < 0 {
                return Err(FrameDecodeError::Invalid(
                    "Negative FLAC LPC shift".into(),
                ));
            }
            let shift = shift as u32;
            let mut coefs = Vec::with_capacity(order);
            for _ in 0..order {
                coefs.push(br.read_signed(qlp_precision)?);
            }
            let res = decode_residuals(br, block_size, order)?;
            for (idx, r) in res.into_iter().enumerate() {
                let i = order + idx;
                let mut acc = 0i64;
                for (j, &c) in coefs.iter().enumerate() {
                    acc += c * v[i - 1 - j];
                }
                v.push((acc >> shift) + r);
            }
            v
        }
        _ => {
            return Err(FrameDecodeError::Invalid(format!(
                "Reserved FLAC subframe type {kind}"
            )))
        }
    };

    if wasted > 0 {
        for s in &mut samples {
            *s <<= wasted;
        }
    }
    Ok(samples)
}

fn decode_one_frame_status(
    data: &[u8],
    start: usize,
    info: StreamInfo,
) -> Result<(usize, Vec<Vec<i64>>, u8), FrameDecodeError> {
    if start >= data.len() {
        return Err(FrameDecodeError::UnexpectedEof);
    }
    let mut br = BitReader::new(data, start);
    let sync = br.read_bits(14)?;
    if sync != 0x3FFE {
        return Err(FrameDecodeError::Invalid(
            "Invalid FLAC frame sync code".into(),
        ));
    }
    let reserved0 = br.read_bits(1)?;
    if reserved0 != 0 {
        return Err(FrameDecodeError::Invalid(
            "Invalid FLAC reserved frame header bit".into(),
        ));
    }
    let _blocking_strategy = br.read_bits(1)?;
    let bs_code = br.read_bits(4)? as u8;
    let sr_code = br.read_bits(4)? as u8;
    let chan_assign = br.read_bits(4)? as u8;
    let bps_code = br.read_bits(3)? as u8;
    let reserved1 = br.read_bits(1)?;
    if reserved1 != 0 {
        return Err(FrameDecodeError::Invalid(
            "Invalid FLAC reserved frame header trailer bit".into(),
        ));
    }
    let _number = br.read_utf8_number()?;

    let block_size = match bs_code {
        0 => {
            return Err(FrameDecodeError::Invalid(
                "Reserved FLAC block size 0".into(),
            ))
        }
        1 => 192,
        2..=5 => 576 << (bs_code - 2),
        6 => usize::from(br.read_byte()?) + 1,
        7 => usize::from(br.read_bits(16)? as u16) + 1,
        8..=15 => 256 << (bs_code - 8),
        _ => unreachable!(),
    };
    let _frame_sr = match sr_code {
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
        12 => u32::from(br.read_byte()?) * 1000,
        13 => br.read_bits(16)? as u32,
        14 => (br.read_bits(16)? as u32) * 10,
        _ => {
            return Err(FrameDecodeError::Invalid(
                "Invalid FLAC sample rate code 15".into(),
            ))
        }
    };
    let bps = match bps_code {
        0 => info.bps,
        1 => 8,
        2 => 12,
        4 => 16,
        5 => 20,
        6 => 24,
        _ => {
            return Err(FrameDecodeError::Invalid(
                "Reserved FLAC sample size code".into(),
            ))
        }
    };
    let header_end = br.byte_pos();
    let expected_crc8 = br.read_byte()?;
    if crc8(&data[start..header_end]) != expected_crc8 {
        return Err(FrameDecodeError::Invalid(
            "FLAC frame header CRC-8 mismatch".into(),
        ));
    }

    let channels = if chan_assign < 8 {
        usize::from(chan_assign) + 1
    } else if chan_assign <= 10 {
        2
    } else {
        return Err(FrameDecodeError::Invalid(
            "Reserved FLAC channel assignment".into(),
        ));
    };
    if channels != info.channels {
        return Err(FrameDecodeError::Invalid(
            "FLAC frame channel count disagrees with STREAMINFO".into(),
        ));
    }

    let mut ch_data = Vec::with_capacity(channels);
    for ch in 0..channels {
        let ch_bps = match (chan_assign, ch) {
            (8, 1) | (9, 0) | (10, 1) => bps + 1,
            _ => bps,
        };
        ch_data.push(decode_subframe(&mut br, block_size, ch_bps)?);
    }
    br.align_byte();
    let body_end = br.byte_pos();
    let expected_crc16 = br.read_bits(16)? as u16;
    if crc16(&data[start..body_end]) != expected_crc16 {
        return Err(FrameDecodeError::Invalid(
            "FLAC frame footer CRC-16 mismatch".into(),
        ));
    }

    // Undo stereo decorrelation
    match chan_assign {
        8 => {
            for i in 0..block_size {
                let l = ch_data[0][i];
                let s = ch_data[1][i];
                ch_data[1][i] = l - s;
            }
        }
        9 => {
            for i in 0..block_size {
                let s = ch_data[0][i];
                let r = ch_data[1][i];
                ch_data[0][i] = r + s;
            }
        }
        10 => {
            for i in 0..block_size {
                let s = ch_data[1][i];
                let m = (ch_data[0][i] << 1) | (s & 1);
                ch_data[0][i] = (m + s) >> 1;
                ch_data[1][i] = (m - s) >> 1;
            }
        }
        _ => {}
    }

    Ok((br.byte_pos(), ch_data, bps))
}

fn decode_one_frame(
    data: &[u8],
    start: usize,
    info: StreamInfo,
) -> Result<(usize, Vec<Vec<i64>>, u8), String> {
    decode_one_frame_status(data, start, info).map_err(FrameDecodeError::into_string)
}

fn parse_vorbis_comments(body: &[u8], language: &mut [u8; 3], name: &mut String) {
    if body.len() < 8 {
        return;
    }
    let vendor_len = u32::from_le_bytes([body[0], body[1], body[2], body[3]]) as usize;
    let mut pos = 4usize.saturating_add(vendor_len);
    if pos + 4 > body.len() {
        return;
    }
    let count = u32::from_le_bytes([body[pos], body[pos + 1], body[pos + 2], body[pos + 3]]) as usize;
    pos += 4;
    for _ in 0..count {
        if pos + 4 > body.len() {
            break;
        }
        let len = u32::from_le_bytes([body[pos], body[pos + 1], body[pos + 2], body[pos + 3]]) as usize;
        pos += 4;
        if pos + len > body.len() {
            break;
        }
        if let Ok(text) = std::str::from_utf8(&body[pos..pos + len]) {
            if let Some((k, v)) = text.split_once('=') {
                if k.eq_ignore_ascii_case("language") {
                    *language = normalize_language_code(v);
                } else if k.eq_ignore_ascii_case("title") && !v.trim().is_empty() {
                    *name = v.trim().to_owned();
                }
            }
        }
        pos += len;
    }
}

fn push_decoded_block_limit(out: &mut Vec<f32>, ch_data: &[Vec<i64>], bps: u8, max_frames: usize) {
    let channels = ch_data.len();
    let frames = ch_data[0].len().min(max_frames);
    let scale = (1u64 << (bps - 1)) as f64;
    for i in 0..frames {
        for ch in 0..channels {
            let v = if bps == 24 {
                i24_to_f32(ch_data[ch][i] as i32)
            } else {
                (ch_data[ch][i] as f64 / scale) as f32
            };
            out.push(v);
        }
    }
}

fn push_decoded_block(out: &mut Vec<f32>, ch_data: &[Vec<i64>], bps: u8) {
    push_decoded_block_limit(out, ch_data, bps, ch_data[0].len());
}

fn skip_exact_bytes<R: Read>(reader: &mut R, mut remaining: usize) -> Result<(), String> {
    let mut discard = [0u8; 16 * 1024];
    while remaining > 0 {
        let want = remaining.min(discard.len());
        reader
            .read_exact(&mut discard[..want])
            .map_err(|_| "FLAC metadata block is truncated".to_owned())?;
        remaining -= want;
    }
    Ok(())
}

/// Read the native FLAC header (`fLaC` + metadata blocks) from any streaming
/// reader without buffering audio frames or large non-essential metadata blocks.
pub fn read_flac_header<R: Read>(reader: &mut R) -> Result<FlacStreamHeader, String> {
    let mut magic = [0u8; 4];
    reader
        .read_exact(&mut magic)
        .map_err(|_| "File is not a native FLAC stream".to_owned())?;
    if &magic != b"fLaC" {
        return Err("File is not a native FLAC stream".into());
    }
    let mut info: Option<StreamInfo> = None;
    let mut language = *b"und";
    let mut name = "Sound".to_owned();
    loop {
        let mut hdr = [0u8; 4];
        reader
            .read_exact(&mut hdr)
            .map_err(|_| "FLAC metadata header is truncated".to_owned())?;
        let is_last = (hdr[0] & 0x80) != 0;
        let block_type = hdr[0] & 0x7F;
        let length = (usize::from(hdr[1]) << 16)
            | (usize::from(hdr[2]) << 8)
            | usize::from(hdr[3]);
        match block_type {
            0 => {
                if length < 34 {
                    return Err("FLAC STREAMINFO block is truncated".into());
                }
                let mut block = [0u8; 34];
                reader
                    .read_exact(&mut block)
                    .map_err(|_| "FLAC STREAMINFO block is truncated".to_owned())?;
                info = Some(parse_streaminfo(&block)?);
                if length > 34 {
                    skip_exact_bytes(reader, length - 34)?;
                }
            }
            4 => {
                // Bounded VORBIS_COMMENT read (playback language/title metadata).
                if length <= 1024 * 1024 {
                    let mut body = vec![0u8; length];
                    reader
                        .read_exact(&mut body)
                        .map_err(|_| "FLAC metadata block is truncated".to_owned())?;
                    parse_vorbis_comments(&body, &mut language, &mut name);
                } else {
                    skip_exact_bytes(reader, length)?;
                }
            }
            _ => {
                skip_exact_bytes(reader, length)?;
            }
        }
        if is_last {
            break;
        }
    }
    let info = info.ok_or("FLAC stream has no STREAMINFO block")?;
    Ok(FlacStreamHeader {
        info,
        language,
        name,
    })
}

/// Stream-decode a native `.flac` reader one frame at a time with bounded
/// working memory and explicit working-set accounting.
///
/// `on_working_bytes` is invoked before allocating or growing the bounded
/// frame/input working set so callers can reserve and enforce memory budgets.
/// `on_block` receives each decoded frame as interleaved normalized `f32`
/// samples and returns `Ok(true)` to continue or `Ok(false)` to stop early.
pub fn decode_flac_frames_streaming<R, Reserve, Emit>(
    reader: &mut R,
    header: &FlacStreamHeader,
    mut on_working_bytes: Reserve,
    mut on_block: Emit,
) -> Result<u64, String>
where
    R: Read,
    Reserve: FnMut(u64) -> Result<(), String>,
    Emit: FnMut(&[f32]) -> Result<bool, String>,
{
    const READ_CHUNK: usize = 64 * 1024;
    let info = header.info;
    let block_hint = if info.max_block_size > 0 {
        usize::from(info.max_block_size)
    } else {
        DEFAULT_BLOCK_SIZE
    };
    let per_frame_bytes = |block_frames: usize| -> u64 {
        (block_frames as u64)
            .saturating_mul(info.channels as u64)
            .saturating_mul((std::mem::size_of::<i64>() + std::mem::size_of::<f32>()) as u64)
    };
    let mut max_block_seen = block_hint;
    let initial_buf_cap = READ_CHUNK;
    let mut reserved_bytes = (initial_buf_cap as u64)
        .saturating_add(READ_CHUNK as u64)
        .saturating_add(per_frame_bytes(max_block_seen));
    on_working_bytes(reserved_bytes)?;

    let mut buf: Vec<u8> = Vec::with_capacity(initial_buf_cap);
    let mut read_chunk = vec![0u8; READ_CHUNK];
    let mut pcm_buf: Vec<f32> = Vec::with_capacity(block_hint.saturating_mul(info.channels));
    let mut eof = false;
    let mut total_frames = 0u64;

    loop {
        if buf.is_empty() && !eof {
            let n = reader
                .read(&mut read_chunk)
                .map_err(|e| format!("Read FLAC stream: {e}"))?;
            if n == 0 {
                eof = true;
            } else {
                buf.extend_from_slice(&read_chunk[..n]);
            }
        }
        if buf.is_empty() {
            break;
        }
        match decode_one_frame_status(&buf, 0, info) {
            Ok((consumed, ch_data, bps)) => {
                let block_frames = ch_data[0].len();
                if block_frames > max_block_seen {
                    max_block_seen = block_frames;
                    let needed = (buf.capacity().max(READ_CHUNK) as u64)
                        .saturating_add(READ_CHUNK as u64)
                        .saturating_add(per_frame_bytes(max_block_seen));
                    if needed > reserved_bytes {
                        on_working_bytes(needed)?;
                        reserved_bytes = needed;
                    }
                }
                let emit_frames = if info.total_samples > 0 {
                    let rem = info.total_samples.saturating_sub(total_frames) as usize;
                    block_frames.min(rem)
                } else {
                    block_frames
                };
                if emit_frames > 0 {
                    pcm_buf.clear();
                    push_decoded_block_limit(&mut pcm_buf, &ch_data, bps, emit_frames);
                    total_frames = total_frames.saturating_add(emit_frames as u64);
                    let keep_going = on_block(&pcm_buf)?;
                    if !keep_going {
                        break;
                    }
                }
                buf.drain(..consumed);
                if buf.capacity() > 512 * 1024 && buf.len() <= READ_CHUNK {
                    buf.shrink_to(READ_CHUNK * 2);
                }
                if info.total_samples > 0 && total_frames >= info.total_samples {
                    break;
                }
            }
            Err(FrameDecodeError::UnexpectedEof) => {
                if eof {
                    return Err("FLAC stream ended unexpectedly".into());
                }
                let n = reader
                    .read(&mut read_chunk)
                    .map_err(|e| format!("Read FLAC stream: {e}"))?;
                if n == 0 {
                    return Err("FLAC stream ended unexpectedly".into());
                }
                let next_buf_bytes = buf.len().saturating_add(n);
                let needed = (next_buf_bytes.max(buf.capacity()) as u64)
                    .saturating_add(READ_CHUNK as u64)
                    .saturating_add(per_frame_bytes(max_block_seen));
                if needed > reserved_bytes {
                    on_working_bytes(needed)?;
                    reserved_bytes = needed;
                }
                buf.extend_from_slice(&read_chunk[..n]);
            }
            Err(FrameDecodeError::Invalid(msg)) => return Err(msg),
        }
    }
    if total_frames == 0 {
        return Err("FLAC stream decoded zero frames".into());
    }
    Ok(total_frames)
}

/// Stream-decode a native `.flac` file from a reader, reading the header first
/// and invoking `on_block` once per decoded FLAC frame.
pub fn decode_flac_reader_with_accounting<R, Reserve, Emit>(
    reader: &mut R,
    on_working_bytes: Reserve,
    mut on_block: Emit,
) -> Result<(FlacStreamHeader, u64), String>
where
    R: Read,
    Reserve: FnMut(u64) -> Result<(), String>,
    Emit: FnMut(&[f32]) -> Result<(), String>,
{
    let header = read_flac_header(reader)?;
    let frames = decode_flac_frames_streaming(reader, &header, on_working_bytes, |block| {
        on_block(block)?;
        Ok(true)
    })?;
    Ok((header, frames))
}

/// Decode a complete native `.flac` stream.
pub fn decode_flac(bytes: &[u8]) -> Result<PcmTrack, String> {
    if bytes.len() < 42 || &bytes[..4] != b"fLaC" {
        return Err("File is not a native FLAC stream".into());
    }
    let mut pos = 4usize;
    let mut info: Option<StreamInfo> = None;
    let mut language = *b"und";
    let mut name = "Sound".to_owned();
    loop {
        if pos + 4 > bytes.len() {
            return Err("FLAC metadata header is truncated".into());
        }
        let header = bytes[pos];
        let is_last = (header & 0x80) != 0;
        let block_type = header & 0x7F;
        let length = (usize::from(bytes[pos + 1]) << 16)
            | (usize::from(bytes[pos + 2]) << 8)
            | usize::from(bytes[pos + 3]);
        pos += 4;
        if pos + length > bytes.len() {
            return Err("FLAC metadata block is truncated".into());
        }
        let body = &bytes[pos..pos + length];
        if block_type == 0 {
            info = Some(parse_streaminfo(body)?);
        } else if block_type == 4 {
            parse_vorbis_comments(body, &mut language, &mut name);
        }
        pos += length;
        if is_last {
            break;
        }
    }
    let info = info.ok_or("FLAC stream has no STREAMINFO block")?;
    let mut samples = Vec::with_capacity(
        (info.total_samples as usize)
            .min(16_000_000)
            .saturating_mul(info.channels),
    );
    while pos < bytes.len() {
        let (next, ch_data, bps) = decode_one_frame(bytes, pos, info)?;
        push_decoded_block(&mut samples, &ch_data, bps);
        pos = next;
    }
    if samples.is_empty() {
        return Err("FLAC stream decoded zero frames".into());
    }
    // RFC 9639 Section 8.2: trim final-frame padding to STREAMINFO.total_samples.
    if info.total_samples > 0 {
        let expected = (info.total_samples as usize).saturating_mul(info.channels);
        if samples.len() > expected {
            samples.truncate(expected);
        }
    }
    let mut track = PcmTrack::new(info.sample_rate, info.channels, samples);
    track.language = language;
    track.name = name;
    Ok(track)
}

/// Decode standalone FLAC frames directly into `f64` samples without downcasting
/// through `f32`, returning `(sample_rate, channels, bits_per_sample, samples)`.
pub fn decode_flac_packets_f64(
    header: &[u8],
    packets: &[Vec<u8>],
) -> Result<(u32, usize, u8, Vec<f64>), String> {
    let mut language = *b"und";
    let mut name = "Sound".to_owned();
    let info = if header.len() >= 42 && &header[..4] == b"fLaC" {
        let mut pos = 4usize;
        let mut found = None;
        while pos + 4 <= header.len() {
            let h = header[pos];
            let last = (h & 0x80) != 0;
            let btype = h & 0x7F;
            let len = (usize::from(header[pos + 1]) << 16)
                | (usize::from(header[pos + 2]) << 8)
                | usize::from(header[pos + 3]);
            pos += 4;
            if pos + len > header.len() {
                break;
            }
            if btype == 0 {
                found = Some(parse_streaminfo(&header[pos..pos + len])?);
            } else if btype == 4 {
                parse_vorbis_comments(&header[pos..pos + len], &mut language, &mut name);
            }
            pos += len;
            if last {
                break;
            }
        }
        found.ok_or("FLAC codec header missing STREAMINFO")?
    } else if header.len() >= 34 {
        parse_streaminfo(&header[..34])?
    } else {
        return Err("FLAC codec private data is truncated".into());
    };
    let mut samples = Vec::new();
    for packet in packets {
        if packet.is_empty() {
            continue;
        }
        let (_, ch_data, bps) = decode_one_frame(packet, 0, info)?;
        let channels = ch_data.len();
        let frames = ch_data[0].len();
        let scale = (1u64 << (bps - 1)) as f64;
        samples.reserve(frames * channels);
        for i in 0..frames {
            for ch in 0..channels {
                samples.push(ch_data[ch][i] as f64 / scale);
            }
        }
    }
    if samples.is_empty() {
        return Err("FLAC track decoded zero frames".into());
    }
    // RFC 9639 Section 8.2: trim final-frame padding to STREAMINFO.total_samples.
    if info.total_samples > 0 {
        let expected = (info.total_samples as usize).saturating_mul(info.channels);
        if samples.len() > expected {
            samples.truncate(expected);
        }
    }
    Ok((info.sample_rate, info.channels, info.bps, samples))
}

/// Decode standalone FLAC frames given a `fLaC` + `STREAMINFO` (or raw 34-byte
/// `STREAMINFO`) codec-private block, as stored in Matroska `A_FLAC` or Ogg FLAC.
pub fn decode_flac_packets(header: &[u8], packets: &[Vec<u8>]) -> Result<PcmTrack, String> {
    let mut language = *b"und";
    let mut name = "Sound".to_owned();
    let info = if header.len() >= 42 && &header[..4] == b"fLaC" {
        let mut pos = 4usize;
        let mut found = None;
        while pos + 4 <= header.len() {
            let h = header[pos];
            let last = (h & 0x80) != 0;
            let btype = h & 0x7F;
            let len = (usize::from(header[pos + 1]) << 16)
                | (usize::from(header[pos + 2]) << 8)
                | usize::from(header[pos + 3]);
            pos += 4;
            if pos + len > header.len() {
                break;
            }
            if btype == 0 {
                found = Some(parse_streaminfo(&header[pos..pos + len])?);
            } else if btype == 4 {
                parse_vorbis_comments(&header[pos..pos + len], &mut language, &mut name);
            }
            pos += len;
            if last {
                break;
            }
        }
        found.ok_or("FLAC codec header missing STREAMINFO")?
    } else if header.len() >= 34 {
        parse_streaminfo(&header[..34])?
    } else {
        return Err("FLAC codec private data is truncated".into());
    };
    let mut samples = Vec::new();
    for packet in packets {
        if packet.is_empty() {
            continue;
        }
        let (_, ch_data, bps) = decode_one_frame(packet, 0, info)?;
        push_decoded_block(&mut samples, &ch_data, bps);
    }
    if samples.is_empty() {
        return Err("FLAC track decoded zero frames".into());
    }
    // RFC 9639 Section 8.2: trim final-frame padding to STREAMINFO.total_samples.
    if info.total_samples > 0 {
        let expected = (info.total_samples as usize).saturating_mul(info.channels);
        if samples.len() > expected {
            samples.truncate(expected);
        }
    }
    let mut track = PcmTrack::new(info.sample_rate, info.channels, samples);
    track.language = language;
    track.name = name;
    Ok(track)
}

fn push_decoded_block_bounded(
    out: &mut Vec<f32>,
    ch_data: &[Vec<i64>],
    bps: u8,
    max_frames: usize,
) -> usize {
    let channels = ch_data.len();
    let frames = ch_data[0].len().min(max_frames);
    let scale = (1u64 << (bps - 1)) as f64;
    for i in 0..frames {
        for ch in 0..channels {
            let v = if bps == 24 {
                i24_to_f32(ch_data[ch][i] as i32)
            } else {
                (ch_data[ch][i] as f64 / scale) as f32
            };
            out.push(v);
        }
    }
    frames
}

/// Incremental single-packet FLAC decoder for streaming containers (e.g. Ogg FLAC).
pub struct FlacPacketDecoder {
    info: StreamInfo,
    pub(crate) language: [u8; 3],
    pub(crate) name: String,
}

impl FlacPacketDecoder {
    pub fn from_header(header: &[u8]) -> Result<Self, String> {
        let mut language = *b"und";
        let mut name = "Sound".to_owned();
        let info = if header.len() >= 42 && &header[..4] == b"fLaC" {
            let mut pos = 4usize;
            let mut found = None;
            while pos + 4 <= header.len() {
                let h = header[pos];
                let last = (h & 0x80) != 0;
                let btype = h & 0x7F;
                let len = (usize::from(header[pos + 1]) << 16)
                    | (usize::from(header[pos + 2]) << 8)
                    | usize::from(header[pos + 3]);
                pos += 4;
                if pos + len > header.len() {
                    break;
                }
                if btype == 0 {
                    found = Some(parse_streaminfo(&header[pos..pos + len])?);
                } else if btype == 4 {
                    parse_vorbis_comments(&header[pos..pos + len], &mut language, &mut name);
                }
                pos += len;
                if last {
                    break;
                }
            }
            found.ok_or("FLAC codec header missing STREAMINFO")?
        } else if header.len() >= 34 {
            parse_streaminfo(&header[..34])?
        } else {
            return Err("FLAC codec private data is truncated".into());
        };
        Ok(Self {
            info,
            language,
            name,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.info.sample_rate
    }

    pub fn channels(&self) -> usize {
        self.info.channels
    }

    pub fn total_samples(&self) -> u64 {
        self.info.total_samples
    }

    pub fn decode_packet_bounded(
        &self,
        packet: &[u8],
        out: &mut Vec<f32>,
        max_frames: usize,
    ) -> Result<usize, String> {
        if packet.is_empty() || max_frames == 0 {
            return Ok(0);
        }
        let (_, ch_data, bps) = decode_one_frame(packet, 0, self.info)?;
        Ok(push_decoded_block_bounded(out, &ch_data, bps, max_frames))
    }
}

/// Stream and decode at most `max_frames` PCM frames from a native `.flac` file
/// without reading the entire file or allocating samples for the full stream.
/// Returns `(track, total_bytes_read_from_disk)`.
pub fn decode_flac_prefix_from_file(
    path: &std::path::Path,
    max_frames: usize,
) -> Result<(PcmTrack, u64), String> {
    use std::io::{Read, Seek, SeekFrom};

    if max_frames == 0 {
        return Err("Bounded FLAC decode requires max_frames > 0".into());
    }
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut bytes_read = 0u64;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic)
        .map_err(|_| "File is not a native FLAC stream".to_owned())?;
    bytes_read += 4;
    if &magic != b"fLaC" {
        return Err("File is not a native FLAC stream".into());
    }

    let mut info: Option<StreamInfo> = None;
    let mut language = *b"und";
    let mut name = "Sound".to_owned();
    loop {
        let mut hdr = [0u8; 4];
        file.read_exact(&mut hdr)
            .map_err(|_| "FLAC metadata header is truncated".to_owned())?;
        bytes_read += 4;
        let is_last = (hdr[0] & 0x80) != 0;
        let block_type = hdr[0] & 0x7F;
        let length = (usize::from(hdr[1]) << 16)
            | (usize::from(hdr[2]) << 8)
            | usize::from(hdr[3]);
        if block_type == 0 {
            if length > 64 * 1024 {
                return Err("FLAC STREAMINFO block is unexpectedly large".into());
            }
            let mut body = vec![0u8; length];
            file.read_exact(&mut body)
                .map_err(|_| "FLAC metadata block is truncated".to_owned())?;
            bytes_read += length as u64;
            info = Some(parse_streaminfo(&body)?);
        } else if block_type == 4 && length <= 64 * 1024 {
            let mut body = vec![0u8; length];
            file.read_exact(&mut body)
                .map_err(|_| "FLAC metadata block is truncated".to_owned())?;
            bytes_read += length as u64;
            parse_vorbis_comments(&body, &mut language, &mut name);
        } else {
            file.seek(SeekFrom::Current(length as i64))
                .map_err(|_| "FLAC metadata block is truncated".to_owned())?;
        }
        if is_last {
            break;
        }
    }
    let info = info.ok_or("FLAC stream has no STREAMINFO block")?;
    let target_frames = if info.total_samples > 0 {
        max_frames.min(info.total_samples as usize)
    } else {
        max_frames
    };
    if target_frames == 0 {
        return Err("FLAC stream contains zero frames".into());
    }
    let mut samples = Vec::with_capacity(
        target_frames
            .checked_mul(info.channels)
            .ok_or("FLAC sample buffer overflow")?,
    );
    const READ_CHUNK: usize = 64 * 1024;
    const MAX_FRAME_BUF: usize = 2 * 1024 * 1024;
    let mut buf: Vec<u8> = Vec::with_capacity(READ_CHUNK);
    let mut chunk = [0u8; READ_CHUNK];
    let mut eof = false;
    let mut decoded_frames = 0usize;

    while decoded_frames < target_frames {
        if buf.is_empty() && !eof {
            let n = file.read(&mut chunk).map_err(|e| e.to_string())?;
            if n == 0 {
                eof = true;
            } else {
                bytes_read += n as u64;
                buf.extend_from_slice(&chunk[..n]);
            }
        }
        if buf.is_empty() {
            break;
        }
        match decode_one_frame(&buf, 0, info) {
            Ok((consumed, ch_data, bps)) => {
                buf.drain(..consumed);
                let added = push_decoded_block_bounded(
                    &mut samples,
                    &ch_data,
                    bps,
                    target_frames - decoded_frames,
                );
                decoded_frames += added;
            }
            Err(err) => {
                let maybe_incomplete =
                    err.contains("ended unexpectedly") || err.contains("truncated");
                if maybe_incomplete && !eof && buf.len() < MAX_FRAME_BUF {
                    let n = file.read(&mut chunk).map_err(|e| e.to_string())?;
                    if n == 0 {
                        return Err(err);
                    }
                    bytes_read += n as u64;
                    buf.extend_from_slice(&chunk[..n]);
                } else {
                    return Err(err);
                }
            }
        }
    }
    if samples.is_empty() {
        return Err("FLAC stream decoded zero frames".into());
    }
    let mut track = PcmTrack::new(info.sample_rate, info.channels, samples);
    track.language = language;
    track.name = name;
    Ok((track, bytes_read))
}

/// Verify that a byte buffer is a genuine, CRC-verified RFC 9639 FLAC stream.
pub fn verify_flac(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 42 || &bytes[..4] != b"fLaC" {
        return Err("FLAC verification failed: missing fLaC signature".into());
    }
    let decoded = decode_flac(bytes)?;
    if decoded.frames() == 0 {
        return Err("FLAC verification failed: zero decoded frames".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flac_roundtrip_is_lossless_and_preserves_multichannel_and_metadata() {
        let rate = 48_000u32;
        for channels in [1usize, 2, 6] {
            let frames = 5000usize; // crosses 4096 block boundary + remainder
            let samples: Vec<f32> = (0..frames)
                .flat_map(|i| {
                    let t = i as f64 / f64::from(rate);
                    (0..channels).map(move |c| {
                        let f = 220.0 * (c as f64 + 1.0);
                        (2.0 * std::f64::consts::PI * f * t).sin() as f32 * 0.4
                    })
                })
                .collect();
            let mut src = PcmTrack::new(rate, channels, samples);
            src.language = *b"eng";
            src.name = "English Master".to_owned();

            let encoded = encode_flac(&src).unwrap();
            assert_eq!(&encoded[..4], b"fLaC");
            verify_flac(&encoded).unwrap();
            let decoded = decode_flac(&encoded).unwrap();
            assert_eq!(decoded.sample_rate, rate);
            assert_eq!(decoded.channels, channels);
            assert_eq!(decoded.frames(), frames);
            assert_eq!(decoded.language, *b"eng");
            assert_eq!(decoded.name, "English Master");
            for (a, b) in src.samples.iter().zip(&decoded.samples) {
                assert!((a - b).abs() < 1e-6, "24-bit lossless mismatch {a} vs {b}");
            }
        }
    }

    #[test]
    fn streaming_flac_reader_decodes_multiframe_with_bounded_working_set() {
        let rate = 48_000u32;
        let channels = 2usize;
        let frames = 200_000usize; // ~4.17s -> ~49 FLAC frames, >1.6 MB decoded PCM
        let samples: Vec<f32> = (0..frames)
            .flat_map(|i| {
                let t = i as f64 / f64::from(rate);
                [
                    (2.0 * std::f64::consts::PI * 330.0 * t).sin() as f32 * 0.35,
                    (2.0 * std::f64::consts::PI * 495.0 * t).cos() as f32 * 0.35,
                ]
            })
            .collect();
        let mut src = PcmTrack::new(rate, channels, samples);
        src.language = *b"eng";
        src.name = "Streaming Master".to_owned();
        let mut encoded = encode_flac(&src).unwrap();
        // Inject a 256 KiB PADDING metadata block right after STREAMINFO to verify
        // non-essential metadata is skipped without buffering into RAM.
        let mut with_padding = Vec::with_capacity(encoded.len() + 262_148);
        with_padding.extend_from_slice(&encoded[..42]); // fLaC + STREAMINFO (not last)
        with_padding[4] &= 0x7F; // clear is_last on STREAMINFO
        let pad_len = 256 * 1024usize;
        with_padding.push(0x01); // PADDING (not last)
        with_padding.push(((pad_len >> 16) & 0xFF) as u8);
        with_padding.push(((pad_len >> 8) & 0xFF) as u8);
        with_padding.push((pad_len & 0xFF) as u8);
        with_padding.resize(with_padding.len() + pad_len, 0);
        with_padding.extend_from_slice(&encoded[42..]);
        encoded = with_padding;

        let full_pcm_bytes = (frames * channels * std::mem::size_of::<f32>()) as u64;
        assert!(encoded.len() as u64 > 500_000);
        assert!(full_pcm_bytes > 1_500_000);

        // Stream via tiny 4 KiB chunks to exercise incremental refill across frame boundaries.
        let mut cursor = std::io::Cursor::new(&encoded);
        let mut peak_working = 0u64;
        let mut streamed = Vec::with_capacity(frames * channels);
        let (header, streamed_frames) = decode_flac_reader_with_accounting(
            &mut cursor,
            |bytes| {
                peak_working = peak_working.max(bytes);
                Ok(())
            },
            |block| {
                streamed.extend_from_slice(block);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(header.info.sample_rate, rate);
        assert_eq!(header.info.channels, channels);
        assert_eq!(header.language, *b"eng");
        assert_eq!(header.name, "Streaming Master");
        assert_eq!(streamed_frames, frames as u64);
        assert_eq!(streamed.len(), src.samples.len());
        // Peak working set must stay bounded to a single frame + chunk (~224 KiB),
        // far below the full file + full decoded PCM size.
        assert!(
            peak_working < 512 * 1024,
            "peak working bytes {peak_working} exceeded 512 KiB streaming bound"
        );
        for (a, b) in src.samples.iter().zip(&streamed) {
            assert!((a - b).abs() < 1e-6, "streaming lossless mismatch {a} vs {b}");
        }

        // Verify refusal when the caller's memory budget rejects the working set.
        let mut cursor2 = std::io::Cursor::new(&encoded);
        let err = decode_flac_reader_with_accounting(
            &mut cursor2,
            |_| Err("memory ceiling exceeded".into()),
            |_| Ok(()),
        )
        .unwrap_err();
        assert!(err.contains("memory ceiling exceeded"), "{err}");
    }
}
