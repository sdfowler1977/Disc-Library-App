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
struct Md5 {
    state: [u32; 4],
    count: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Md5 {
    fn new() -> Self {
        Self {
            state: [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476],
            count: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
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

    fn finalize(mut self) -> [u8; 16] {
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

    fn read_bits(&mut self, count: u8) -> Result<u64, String> {
        if count == 0 {
            return Ok(0);
        }
        if self.bit_pos + usize::from(count) > self.data.len() * 8 {
            return Err("FLAC stream ended unexpectedly".into());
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

    fn read_signed(&mut self, bits: u8) -> Result<i64, String> {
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

    fn read_unary(&mut self) -> Result<u64, String> {
        let mut zeros = 0u64;
        loop {
            if self.bit_pos >= self.data.len() * 8 {
                return Err("FLAC unary code truncated".into());
            }
            let byte = self.data[self.bit_pos / 8];
            let bit = (byte >> (7 - (self.bit_pos % 8))) & 1;
            self.bit_pos += 1;
            if bit == 1 {
                return Ok(zeros);
            }
            zeros += 1;
            if zeros > (1 << 24) {
                return Err("FLAC unary quotient overflow".into());
            }
        }
    }

    fn align_byte(&mut self) {
        let rem = self.bit_pos % 8;
        if rem != 0 {
            self.bit_pos += 8 - rem;
        }
    }

    fn read_byte(&mut self) -> Result<u8, String> {
        Ok(self.read_bits(8)? as u8)
    }

    fn read_utf8_number(&mut self) -> Result<u64, String> {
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
            return Err("Invalid FLAC UTF-8 coded frame number".into());
        };
        for _ in 0..extra {
            let b = self.read_byte()?;
            if b & 0xC0 != 0x80 {
                return Err("Invalid FLAC UTF-8 continuation byte".into());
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

fn build_vorbis_comment(language: [u8; 3], name: &str, extra: &[(String, String)]) -> Vec<u8> {
    // Playback-only metadata: empty vendor string (zero provenance).
    let mut comments = Vec::new();
    let lang = std::str::from_utf8(&language).unwrap_or("und");
    if lang != "und" {
        comments.push(format!("LANGUAGE={lang}"));
    }
    if !name.is_empty() && name != "Sound" && !extra.iter().any(|(key, _)| key == "TITLE") {
        comments.push(format!("TITLE={name}"));
    }
    for (key, value) in extra {
        if key.is_empty() || value.is_empty() {
            continue;
        }
        comments.push(format!("{key}={value}"));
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

/// Round a source bit depth up to a width this encoder stores exactly.
///
/// FLAC stores 8-bit audio as unsigned and 12- and 20-bit widths are rare in
/// the sources this product reads, so output widths are 16, 24 and 32 and a
/// narrower source is widened rather than truncated: every source value
/// survives the widening.
fn flac_depth(depth: u8) -> u8 {
    match depth {
        ..=16 => 16,
        ..=24 => 24,
        _ => 32,
    }
}

/// Quantize one normalized sample to the signed integer a FLAC frame stores.
fn flac_quantize(sample: f32, depth: u8) -> i64 {
    let clamped = sample.clamp(-1.0, 1.0);
    match depth {
        16 => (clamped * 32767.0).round() as i64,
        24 => i64::from(f32_to_i24(clamped)),
        _ => (clamped * 2147483647.0).round() as i64,
    }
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
        return Err(format!("Unsupported FLAC sample rate {}", track.sample_rate));
    }
    let total_frames = track.frames();
    let channels = track.channels;
    let bps = flac_depth(track.bit_depth);

    // Quantize to the stored width and compute exact RFC 1321 MD5 over the
    // big-endian PCM bytes of that width.
    let mut md5 = Md5::new();
    let mut pcm = Vec::with_capacity(total_frames * channels);
    let width = usize::from(bps) / 8;
    let mut md5_chunk = Vec::with_capacity(width * channels);
    for frame in 0..total_frames {
        md5_chunk.clear();
        for ch in 0..channels {
            let s = flac_quantize(track.samples[frame * channels + ch], bps);
            pcm.push(s);
            for shift in (0..width).rev() {
                md5_chunk.push(((s >> (shift * 8)) & 0xFF) as u8);
            }
        }
        md5.update(&md5_chunk);
    }
    let digest = md5.finalize();

    let mut packets = Vec::with_capacity(total_frames.div_ceil(DEFAULT_BLOCK_SIZE));
    let mut min_frame = u32::MAX;
    let mut max_frame = 0u32;
    let mut min_block = u16::MAX;
    let mut max_block = 0u16;
    let mut pos = 0usize;
    let mut frame_index = 0u64;
    while pos < total_frames {
        let count = DEFAULT_BLOCK_SIZE.min(total_frames - pos);
        let mut ch_blocks = vec![Vec::with_capacity(count); channels];
        for i in 0..count {
            let base = (pos + i) * channels;
            for ch in 0..channels {
                ch_blocks[ch].push(pcm[base + ch]);
            }
        }
        let frame_bytes = encode_frame(&ch_blocks, track.sample_rate, frame_index, bps);
        let len = frame_bytes.len() as u32;
        min_frame = min_frame.min(len);
        max_frame = max_frame.max(len);
        min_block = min_block.min(count as u16);
        max_block = max_block.max(count as u16);
        packets.push((frame_bytes, count as u32));
        pos += count;
        frame_index += 1;
    }

    let streaminfo = build_streaminfo(
        track.sample_rate,
        channels,
        bps,
        total_frames as u64,
        min_block,
        max_block,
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
    let comments: Vec<(String, String)> = Vec::new();
    encode_flac_with_comments(track, &comments)
}

/// Encode a `PcmTrack` into a complete native RFC 9639 `.flac` file whose
/// VORBIS_COMMENT block carries the given playback tags.
pub fn encode_flac_with_comments(
    track: &PcmTrack,
    comments: &[(String, String)],
) -> Result<Vec<u8>, String> {
    encode_flac_with_comments_and_picture(track, comments, None)
}

/// Encode a `PcmTrack` into a complete native RFC 9639 `.flac` file whose
/// VORBIS_COMMENT block carries the given playback tags and whose PICTURE
/// block carries the given picture.
///
/// The picture is the body of a FLAC `PICTURE` metadata block. A file with
/// no picture carries no PICTURE block at all.
pub fn encode_flac_with_comments_and_picture(
    track: &PcmTrack,
    comments: &[(String, String)],
    picture: Option<&[u8]>,
) -> Result<Vec<u8>, String> {
    let (streaminfo_header, packets) = encode_flac_packets(track)?;
    let comment = build_vorbis_comment(track.language, &track.name, comments);
    if comment.len() > 0xFF_FFFF {
        return Err("FLAC VORBIS_COMMENT block exceeds 24-bit metadata length limit".into());
    }
    if let Some(picture) = picture {
        if picture.len() > 0xFF_FFFF {
            return Err("FLAC PICTURE block exceeds 24-bit metadata length limit".into());
        }
    }
    let payload_size: usize = packets.iter().map(|(p, _)| p.len()).sum();
    let mut out = Vec::with_capacity(streaminfo_header.len() + 4 + comment.len() + payload_size);
    // fLaC + STREAMINFO (not last because VORBIS_COMMENT follows)
    out.extend_from_slice(b"fLaC");
    out.push(0x00); // last = false, type = 0 (STREAMINFO)
    out.extend_from_slice(&[0x00, 0x00, 34]);
    out.extend_from_slice(&streaminfo_header[8..42]);
    // PICTURE (not last because VORBIS_COMMENT follows)
    if let Some(picture) = picture {
        let len = picture.len() as u32;
        out.push(0x06);
        out.push(((len >> 16) & 0xFF) as u8);
        out.push(((len >> 8) & 0xFF) as u8);
        out.push((len & 0xFF) as u8);
        out.extend_from_slice(picture);
    }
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

/// Losslessly replace the `VORBIS_COMMENT` metadata block of a native RFC 9639
/// `.flac` file without decoding or re-encoding audio frames.
///
/// `STREAMINFO`, `SEEKTABLE`, `PICTURE`, `CUESHEET`, `APPLICATION`, `PADDING`,
/// and every raw FLAC audio frame (and its MD5 signature) are preserved
/// byte-for-byte. Writes an empty vendor string (zero provenance).
pub fn patch_flac_comments(
    bytes: &[u8],
    comments: &[(String, String)],
) -> Result<Vec<u8>, String> {
    patch_flac_comments_and_picture(bytes, comments, None)
}

/// Losslessly replace the `VORBIS_COMMENT` metadata block of a native RFC 9639
/// `.flac` file, and set its `PICTURE` block, without decoding or re-encoding
/// audio frames.
///
/// A picture replaces the picture the file already carries. A file with no
/// picture keeps the picture it already has.
pub fn patch_flac_comments_and_picture(
    bytes: &[u8],
    comments: &[(String, String)],
    picture: Option<&[u8]>,
) -> Result<Vec<u8>, String> {
    if bytes.len() < 42 || &bytes[..4] != b"fLaC" {
        return Err("File is not a native FLAC stream".into());
    }
    let mut pos = 4usize;
    let mut streaminfo: Option<&[u8]> = None;
    let mut other_blocks: Vec<(u8, &[u8])> = Vec::new();
    let mut saw_last = false;
    while pos + 4 <= bytes.len() {
        let header = bytes[pos];
        let is_last = (header & 0x80) != 0;
        let block_type = header & 0x7F;
        if block_type == 127 {
            return Err("FLAC metadata block has invalid type 127".into());
        }
        let len = ((bytes[pos + 1] as usize) << 16)
            | ((bytes[pos + 2] as usize) << 8)
            | (bytes[pos + 3] as usize);
        pos += 4;
        let end = pos
            .checked_add(len)
            .ok_or("FLAC metadata block length overflow")?;
        if end > bytes.len() {
            return Err("FLAC metadata block is truncated".into());
        }
        let body = &bytes[pos..end];
        if block_type == 0 {
            if streaminfo.is_none() {
                parse_streaminfo(body)?;
                streaminfo = Some(body);
            }
        } else if block_type != 4 && !(block_type == 6 && picture.is_some()) {
            other_blocks.push((block_type, body));
        }
        pos = end;
        if is_last {
            saw_last = true;
            break;
        }
    }
    let streaminfo = streaminfo.ok_or("FLAC file is missing STREAMINFO block")?;
    if !saw_last {
        return Err("FLAC metadata block list is truncated".into());
    }
    let audio_frames = &bytes[pos..];
    if audio_frames.len() < 2 || audio_frames[0] != 0xFF || (audio_frames[1] & 0xFC) != 0xF8 {
        return Err("FLAC audio frames are missing or have invalid frame sync".into());
    }

    let mut comment_entries: Vec<String> = Vec::with_capacity(comments.len());
    for (key, value) in comments {
        if key.is_empty() || value.is_empty() {
            continue;
        }
        comment_entries.push(format!("{key}={value}"));
    }
    let mut comment_body = Vec::new();
    comment_body.extend_from_slice(&0u32.to_le_bytes()); // empty vendor string (zero provenance)
    comment_body.extend_from_slice(&(comment_entries.len() as u32).to_le_bytes());
    for entry in &comment_entries {
        let len = u32::try_from(entry.len()).map_err(|_| "FLAC comment entry overflow")?;
        comment_body.extend_from_slice(&len.to_le_bytes());
        comment_body.extend_from_slice(entry.as_bytes());
    }
    if comment_body.len() > 0xFF_FFFF {
        return Err("FLAC VORBIS_COMMENT block exceeds 24-bit metadata length limit".into());
    }
    if let Some(picture) = picture {
        if picture.len() > 0xFF_FFFF {
            return Err("FLAC PICTURE block exceeds 24-bit metadata length limit".into());
        }
    }

    let mut blocks: Vec<(u8, &[u8])> = Vec::with_capacity(3 + other_blocks.len());
    blocks.push((0, streaminfo));
    blocks.push((4, &comment_body));
    if let Some(picture) = picture {
        blocks.push((6, picture));
    }
    blocks.extend(other_blocks);

    let meta_bytes: usize = blocks.iter().map(|(_, b)| 4 + b.len()).sum();
    let mut out = Vec::with_capacity(4 + meta_bytes + audio_frames.len());
    out.extend_from_slice(b"fLaC");
    let last_idx = blocks.len() - 1;
    for (idx, (block_type, body)) in blocks.into_iter().enumerate() {
        let header = if idx == last_idx {
            block_type | 0x80
        } else {
            block_type
        };
        let len = body.len() as u32;
        out.push(header);
        out.push(((len >> 16) & 0xFF) as u8);
        out.push(((len >> 8) & 0xFF) as u8);
        out.push((len & 0xFF) as u8);
        out.extend_from_slice(body);
    }
    out.extend_from_slice(audio_frames);
    Ok(out)
}

#[derive(Clone, Copy)]
struct StreamInfo {
    sample_rate: u32,
    channels: usize,
    bps: u8,
    total_samples: u64,
}

fn parse_streaminfo(block: &[u8]) -> Result<StreamInfo, String> {
    if block.len() < 34 {
        return Err("FLAC STREAMINFO block is truncated".into());
    }
    let packed = u64::from_be_bytes(block[10..18].try_into().unwrap());
    let sample_rate = ((packed >> 44) & 0xF_FFFF) as u32;
    let channels = (((packed >> 41) & 0x7) as usize) + 1;
    let bps = (((packed >> 36) & 0x1F) as u8) + 1;
    let total_samples = packed & 0xF_FFFF_FFFF;
    if sample_rate == 0 || channels == 0 || !(4..=32).contains(&bps) {
        return Err("Invalid FLAC STREAMINFO parameters".into());
    }
    Ok(StreamInfo {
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
) -> Result<Vec<i64>, String> {
    let method = br.read_bits(2)?;
    let (param_bits, escape_param) = match method {
        0 => (4u8, 15u64),
        1 => (5u8, 31u64),
        _ => return Err(format!("Unsupported FLAC residual coding method {method}")),
    };
    let partition_order = br.read_bits(4)? as u32;
    let partitions = 1usize << partition_order;
    if block_size % partitions != 0 {
        return Err("FLAC block size is not divisible by Rice partition count".into());
    }
    let part_size = block_size / partitions;
    if part_size < predictor_order {
        return Err("FLAC Rice partition smaller than predictor order".into());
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

fn decode_subframe(br: &mut BitReader<'_>, block_size: usize, mut bps: u8) -> Result<Vec<i64>, String> {
    let pad = br.read_bits(1)?;
    if pad != 0 {
        return Err("Invalid FLAC subframe padding bit".into());
    }
    let kind = br.read_bits(6)? as u8;
    let wasted = if br.read_bits(1)? != 0 {
        (br.read_unary()? + 1) as u8
    } else {
        0
    };
    if wasted >= bps {
        return Err("Invalid FLAC wasted-bits count".into());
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
                return Err("FLAC FIXED order exceeds block size".into());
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
                return Err("FLAC LPC order exceeds block size".into());
            }
            let mut v = Vec::with_capacity(block_size);
            for _ in 0..order {
                v.push(br.read_signed(bps)?);
            }
            let qlp_precision = (br.read_bits(4)? as u8) + 1;
            if qlp_precision == 16 {
                return Err("Invalid FLAC LPC coefficient precision".into());
            }
            let shift = br.read_signed(5)?;
            if shift < 0 {
                return Err("Negative FLAC LPC shift".into());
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
        _ => return Err(format!("Reserved FLAC subframe type {kind}")),
    };

    if wasted > 0 {
        for s in &mut samples {
            *s <<= wasted;
        }
    }
    Ok(samples)
}

fn decode_one_frame(
    data: &[u8],
    start: usize,
    info: StreamInfo,
) -> Result<(usize, Vec<Vec<i64>>, u8), String> {
    let mut br = BitReader::new(data, start);
    let sync = br.read_bits(14)?;
    if sync != 0x3FFE {
        return Err("Invalid FLAC frame sync code".into());
    }
    let reserved0 = br.read_bits(1)?;
    if reserved0 != 0 {
        return Err("Invalid FLAC reserved frame header bit".into());
    }
    let _blocking_strategy = br.read_bits(1)?;
    let bs_code = br.read_bits(4)? as u8;
    let sr_code = br.read_bits(4)? as u8;
    let chan_assign = br.read_bits(4)? as u8;
    let bps_code = br.read_bits(3)? as u8;
    let reserved1 = br.read_bits(1)?;
    if reserved1 != 0 {
        return Err("Invalid FLAC reserved frame header trailer bit".into());
    }
    let _number = br.read_utf8_number()?;

    let block_size = match bs_code {
        0 => return Err("Reserved FLAC block size 0".into()),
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
        _ => return Err("Invalid FLAC sample rate code 15".into()),
    };
    let bps = match bps_code {
        0 => info.bps,
        1 => 8,
        2 => 12,
        4 => 16,
        5 => 20,
        6 => 24,
        _ => return Err("Reserved FLAC sample size code".into()),
    };
    let header_end = br.byte_pos();
    let expected_crc8 = br.read_byte()?;
    if crc8(&data[start..header_end]) != expected_crc8 {
        return Err("FLAC frame header CRC-8 mismatch".into());
    }

    let channels = if chan_assign < 8 {
        usize::from(chan_assign) + 1
    } else if chan_assign <= 10 {
        2
    } else {
        return Err("Reserved FLAC channel assignment".into());
    };
    if channels != info.channels {
        return Err("FLAC frame channel count disagrees with STREAMINFO".into());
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
        return Err("FLAC frame footer CRC-16 mismatch".into());
    }

    // Undo stereo decorrelation
    match chan_assign {
        8 => {
            // left / side
            for i in 0..block_size {
                let l = ch_data[0][i];
                let s = ch_data[1][i];
                ch_data[1][i] = l - s;
            }
        }
        9 => {
            // side / right
            for i in 0..block_size {
                let s = ch_data[0][i];
                let r = ch_data[1][i];
                ch_data[0][i] = r + s;
            }
        }
        10 => {
            // mid / side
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

fn push_decoded_block(out: &mut Vec<f32>, ch_data: &[Vec<i64>], bps: u8) {
    let channels = ch_data.len();
    let frames = ch_data[0].len();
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
    if info.total_samples > 0 {
        let expected = (info.total_samples as usize).saturating_mul(info.channels);
        if samples.len() > expected {
            samples.truncate(expected);
        }
    }
    let mut track = PcmTrack::new(info.sample_rate, info.channels, samples);
    track.language = language;
    track.name = name;
    track.bit_depth = info.bps;
    Ok(track)
}

/// Stateful per-packet FLAC decoder that validates and decodes one Matroska
/// `A_FLAC` frame at a time under the R16 memory budget without retaining PCM.
pub struct FlacStreamDecoder {
    info: StreamInfo,
    max_block_size: u16,
}

impl FlacStreamDecoder {
    pub fn from_header(header: &[u8]) -> Result<Self, String> {
        Self::from_codec_private(header)
    }

    pub fn from_codec_private(header: &[u8]) -> Result<Self, String> {
        let (info, max_block_size) = if header.len() >= 42 && &header[..4] == b"fLaC" {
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
                    let si = &header[pos..pos + len];
                    let parsed = parse_streaminfo(si)?;
                    let max_bs = u16::from_be_bytes([si[2], si[3]]);
                    found = Some((parsed, max_bs));
                }
                pos += len;
                if last {
                    break;
                }
            }
            found.ok_or("FLAC codec header missing STREAMINFO")?
        } else if header.len() >= 34 {
            let parsed = parse_streaminfo(&header[..34])?;
            let max_bs = u16::from_be_bytes([header[2], header[3]]);
            (parsed, max_bs)
        } else {
            return Err("FLAC codec private data is truncated".into());
        };
        Ok(Self {
            info,
            max_block_size,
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

    /// Decode and verify one FLAC packet under the active R16 memory budget,
    /// returning the number of decoded PCM sample frames and releasing the
    /// decoded channel buffers immediately.
    pub fn decode_packet_frame_count(&self, packet: &[u8]) -> Result<u64, String> {
        self.decode_frame(packet, None)
    }

    pub fn decode_packet(&self, packet: &[u8], out: &mut Vec<f32>) -> Result<(), String> {
        self.decode_frame(packet, Some(out)).map(|_| ())
    }

    fn decode_frame(&self, packet: &[u8], out: Option<&mut Vec<f32>>) -> Result<u64, String> {
        if packet.is_empty() {
            return Ok(0);
        }
        let block_est = u64::from(self.max_block_size.max(4096));
        let scratch_bytes = block_est
            .checked_mul(self.info.channels as u64)
            .and_then(|v| v.checked_mul(std::mem::size_of::<i64>() as u64))
            .ok_or("FLAC frame buffer byte count overflow")?;
        let _lease = crate::memory_budget::BudgetLease::reserve(
            "mkv-audio-flac-frame",
            scratch_bytes,
            false,
        )?;
        let (_, ch_data, bps) = decode_one_frame(packet, 0, self.info)?;
        if let Some(out) = out {
            push_decoded_block(out, &ch_data, bps);
        }
        let frames = ch_data.first().map_or(0, Vec::len);
        Ok(frames as u64)
    }
}

pub type FlacPacketDecoder = FlacStreamDecoder;

/// Stream a native `.flac` file frame-by-frame in bounded buffer reads without
/// materializing the full file or full PCM track in memory.
pub fn stream_flac_file(
    path: &std::path::Path,
    mut on_pcm: impl FnMut(u32, usize, &[f32]) -> Result<(), String>,
) -> Result<(), String> {
    use std::io::{Read, Seek, SeekFrom};

    let mut file =
        std::fs::File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic)
        .map_err(|e| format!("Read FLAC magic: {e}"))?;
    if &magic != b"fLaC" {
        return Err("File is not a native FLAC stream".into());
    }
    let mut info: Option<StreamInfo> = None;
    loop {
        let mut hdr = [0u8; 4];
        file.read_exact(&mut hdr)
            .map_err(|e| format!("Read FLAC metadata header: {e}"))?;
        let is_last = (hdr[0] & 0x80) != 0;
        let block_type = hdr[0] & 0x7F;
        let length =
            (usize::from(hdr[1]) << 16) | (usize::from(hdr[2]) << 8) | usize::from(hdr[3]);
        if block_type == 0 {
            let mut body = vec![0u8; length];
            file.read_exact(&mut body)
                .map_err(|e| format!("Read FLAC STREAMINFO: {e}"))?;
            info = Some(parse_streaminfo(&body)?);
        } else {
            file.seek(SeekFrom::Current(length as i64))
                .map_err(|e| format!("Seek FLAC metadata block: {e}"))?;
        }
        if is_last {
            break;
        }
    }
    let info = info.ok_or("FLAC stream has no STREAMINFO block")?;
    let max_frame = 65_536usize;
    let read_chunk = 128 * 1024usize;
    let mut buf = Vec::with_capacity(read_chunk * 2);
    let mut tmp = vec![0u8; read_chunk];
    let mut pcm = Vec::new();
    let mut eof = false;
    let mut emitted_frames = 0u64;

    loop {
        if !eof && buf.len() < max_frame {
            let n = file
                .read(&mut tmp)
                .map_err(|e| format!("Read FLAC stream: {e}"))?;
            if n == 0 {
                eof = true;
            } else {
                buf.extend_from_slice(&tmp[..n]);
            }
        }
        if buf.is_empty() {
            break;
        }
        match decode_one_frame(&buf, 0, info) {
            Ok((next, ch_data, bps)) => {
                pcm.clear();
                push_decoded_block(&mut pcm, &ch_data, bps);
                let frame_count = (pcm.len() / info.channels.max(1)) as u64;
                if info.total_samples > 0 && emitted_frames < info.total_samples {
                    let allowed = (info.total_samples - emitted_frames).min(frame_count) as usize;
                    pcm.truncate(allowed * info.channels);
                } else if info.total_samples > 0 && emitted_frames >= info.total_samples {
                    pcm.clear();
                }
                emitted_frames = emitted_frames.saturating_add(frame_count);
                if !pcm.is_empty() {
                    on_pcm(info.sample_rate, info.channels, &pcm)?;
                }
                buf.drain(..next);
            }
            Err(_) if !eof => {
                let n = file
                    .read(&mut tmp)
                    .map_err(|e| format!("Read FLAC stream: {e}"))?;
                if n == 0 {
                    eof = true;
                } else {
                    buf.extend_from_slice(&tmp[..n]);
                }
            }
            Err(e) => {
                if emitted_frames > 0 {
                    break;
                }
                return Err(e);
            }
        }
    }
    Ok(())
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
    if info.total_samples > 0 {
        let expected = (info.total_samples as usize).saturating_mul(info.channels);
        if samples.len() > expected {
            samples.truncate(expected);
        }
    }
    let mut track = PcmTrack::new(info.sample_rate, info.channels, samples);
    track.language = language;
    track.name = name;
    track.bit_depth = info.bps;
    Ok(track)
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
}
