//! Owned lossless, lossy and uncompressed audio codecs.
//!
//! WAV, FLAC and ALAC encoding and decoding, ADTS AAC framing over the
//! pipeline encoder and decoder, and the MPEG-1 Layer III encoder. Every
//! routine is built into the library and starts no external program.


// ---------------------------------------------------------------------------
// Capture format and PCM packing
// ---------------------------------------------------------------------------

/// Default capture sample rate in hertz.
pub const DEFAULT_SAMPLE_RATE: u32 = 96_000;
/// Default capture bit depth in bits.
pub const DEFAULT_BIT_DEPTH: u8 = 24;
/// Default capture channel count.
pub const DEFAULT_CHANNELS: u16 = 2;

/// Describes the PCM shape of one captured stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamFormat {
    pub sample_rate: u32,
    pub channels: u16,
    pub bit_depth: u8,
}

impl StreamFormat {
    pub const fn new(sample_rate: u32, channels: u16, bit_depth: u8) -> Self {
        Self {
            sample_rate,
            channels,
            bit_depth,
        }
    }

    pub fn bytes_per_sample(&self) -> usize {
        (usize::from(self.bit_depth) + 7) / 8
    }

    pub fn frame_bytes(&self) -> usize {
        usize::from(self.channels) * self.bytes_per_sample()
    }

    /// The value a sample of this depth reaches at full scale, which is one
    /// more bit than the samples carry.
    pub fn full_scale(&self) -> i64 {
        1i64 << (i32::from(self.bit_depth).clamp(1, 32) - 1)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.sample_rate == 0 {
            return Err("sample rate must be non-zero".to_string());
        }
        if self.channels == 0 || self.channels > 8 {
            return Err("channel count must be between one and eight".to_string());
        }
        if self.bit_depth < 8 || self.bit_depth > 32 {
            return Err("bit depth must be between eight and thirty-two".to_string());
        }
        Ok(())
    }
}

impl Default for StreamFormat {
    fn default() -> Self {
        Self {
            sample_rate: DEFAULT_SAMPLE_RATE,
            channels: DEFAULT_CHANNELS,
            bit_depth: DEFAULT_BIT_DEPTH,
        }
    }
}

/// Clamps a sample into the signed range of the given bit depth.
fn clamp_sample(sample: i32, bit_depth: u8) -> i32 {
    // The bounds are computed in sixty-four bits: at thirty-two bits the
    // negative bound of the signed range overflows a thirty-two-bit integer.
    let half = 1i64 << (i64::from(bit_depth) - 1);
    (sample as i64).clamp(-half, half - 1) as i32
}

/// Packs interleaved samples as little-endian integers of the given depth.
/// Eight-bit samples are stored unsigned (one hundred twenty-eight offset).
pub fn pack_samples(bit_depth: u8, samples: &[i32]) -> Vec<u8> {
    match bit_depth {
        8 => samples
            .iter()
            .map(|&s| (clamp_sample(s, 8) + 128) as u8)
            .collect(),
        16 => {
            let mut out = Vec::with_capacity(samples.len() * 2);
            for &s in samples {
                out.extend_from_slice(&(clamp_sample(s, 16) as i16).to_le_bytes());
            }
            out
        }
        24 => {
            let mut out = Vec::with_capacity(samples.len() * 3);
            for &s in samples {
                let c = clamp_sample(s, 24);
                out.push((c & 0xFF) as u8);
                out.push(((c >> 8) & 0xFF) as u8);
                out.push(((c >> 16) & 0xFF) as u8);
            }
            out
        }
        32 => {
            let mut out = Vec::with_capacity(samples.len() * 4);
            for &s in samples {
                out.extend_from_slice(&clamp_sample(s, 32).to_le_bytes());
            }
            out
        }
        other => panic!("unsupported bit depth {other}"),
    }
}

/// Unpacks little-endian integers of the given depth into signed samples.
pub fn unpack_samples(bit_depth: u8, data: &[u8]) -> Vec<i32> {
    match bit_depth {
        8 => data.iter().map(|&b| i32::from(b) - 128).collect(),
        16 => data
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]) as i32)
            .collect(),
        24 => data
            .chunks_exact(3)
            .map(|b| {
                let v = i32::from(b[0]) | (i32::from(b[1]) << 8) | (i32::from(b[2]) << 16);
                if v & 0x0080_0000 != 0 {
                    v - (1 << 24)
                } else {
                    v
                }
            })
            .collect(),
        32 => data
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        other => panic!("unsupported bit depth {other}"),
    }
}

// ---------------------------------------------------------------------------
// MD5 (used for the FLAC stream checksum)
// ---------------------------------------------------------------------------

/// The MD5 digest of `data`, the checksum algorithm the FLAC stream info
/// carries.
pub fn md5_digest(data: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6,
        10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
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

    let mut message = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_len.to_le_bytes());

    let mut a0: u32 = 0x67452301;
    let mut b0: u32 = 0xefcdab89;
    let mut c0: u32 = 0x98badcfe;
    let mut d0: u32 = 0x10325476;

    for chunk in message.chunks(64) {
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | (!b & d), i),
                16..=31 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let tmp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(S[i]));
            a = tmp;
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }

    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&b0.to_le_bytes());
    out[8..12].copy_from_slice(&c0.to_le_bytes());
    out[12..16].copy_from_slice(&d0.to_le_bytes());
    out
}

// ---------------------------------------------------------------------------
// Bit-level reader and writer (most-significant-bit first)
// ---------------------------------------------------------------------------

struct BitWriter {
    bytes: Vec<u8>,
    acc: u64,
    acc_bits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            acc: 0,
            acc_bits: 0,
        }
    }

    fn write_bits(&mut self, value: u64, n: u32) {
        if n == 0 {
            return;
        }
        let mask = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
        self.acc = (self.acc << n) | (value & mask);
        self.acc_bits += n;
        while self.acc_bits >= 8 {
            self.acc_bits -= 8;
            self.bytes.push(((self.acc >> self.acc_bits) & 0xFF) as u8);
        }
    }

    /// Writes the low `n` bits of a signed value, two's complement.
    fn write_signed(&mut self, value: i64, n: u32) {
        let mask = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
        self.write_bits((value as u64) & mask, n);
    }

    fn align(&mut self) {
        if self.acc_bits > 0 {
            self.bytes.push(((self.acc << (8 - self.acc_bits)) & 0xFF) as u8);
            self.acc = 0;
            self.acc_bits = 0;
        }
    }

    fn bit_len(&self) -> usize {
        self.bytes.len() * 8 + self.acc_bits as usize
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.bytes
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit_pos: 0 }
    }

    fn read_bits(&mut self, n: u32) -> Result<u64, String> {
        let mut out: u64 = 0;
        for _ in 0..n {
            let byte_idx = self.bit_pos / 8;
            if byte_idx >= self.bytes.len() {
                return Err("truncated bit stream".to_string());
            }
            let bit = (self.bytes[byte_idx] >> (7 - (self.bit_pos % 8))) & 1;
            out = (out << 1) | u64::from(bit);
            self.bit_pos += 1;
        }
        Ok(out)
    }

    /// Peeks the next `n` bits without consuming them.
    fn peek_bits(&self, n: u32) -> Result<u64, String> {
        let mut out: u64 = 0;
        for k in 0..n {
            let byte_idx = (self.bit_pos + k as usize) / 8;
            if byte_idx >= self.bytes.len() {
                return Err("truncated bit stream".to_string());
            }
            let bit = (self.bytes[byte_idx] >> (7 - ((self.bit_pos + k as usize) % 8))) & 1;
            out = (out << 1) | u64::from(bit);
        }
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bits(8)? as u8)
    }

    fn read_signed(&mut self, n: u32) -> Result<i64, String> {
        let v = self.read_bits(n)?;
        if n > 0 && n < 64 && (v >> (n - 1)) & 1 == 1 {
            Ok((v | !0u64 << n) as i64)
        } else {
            Ok(v as i64)
        }
    }

    fn skip_bits(&mut self, n: u32) {
        self.bit_pos += n as usize;
    }

    fn align(&mut self) {
        self.bit_pos = (self.bit_pos + 7) / 8 * 8;
    }

    fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    fn bits_left(&self) -> usize {
        self.bytes.len().saturating_mul(8).saturating_sub(self.bit_pos)
    }
}

/// CRC-8 with polynomial 0x07, used for FLAC frame headers.
fn crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &b in data {
        crc ^= b;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// CRC-16 with polynomial 0x8005, most-significant-bit first. The FLAC frame
/// footer uses an initial value of zero; the optional ADTS and MP3 check
/// fields use an initial value of 0xFFFF.
fn crc16(data: &[u8], init: u16) -> u16 {
    let mut crc = init;
    for &b in data {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// floor(log2(v)) with the same zero input behaviour as the reference
/// implementation used by ALAC (`(v | 1)` guard), i.e. zero maps to zero.
fn ff_log2(v: u32) -> u32 {
    31 - (v | 1).leading_zeros()
}

/// Two's-complement sign extension to `bits` significant bits.
fn sign_extend(value: i32, bits: u32) -> i32 {
    if bits >= 32 || bits == 0 {
        return value;
    }
    let shift = 32 - bits;
    (value << shift) >> shift
}

/// Zigzag fold of a signed residual: non-negative maps to an even value,
/// negative maps to the odd value two below its magnitude doubled, matching
/// the reference scheme `x = -2v - 1; x ^= x >> 31`.
fn fold_residual(value: i64) -> u64 {
    let mask = if value < 0 { u64::MAX } else { 0 };
    ((value as u64) << 1) ^ mask
}

/// Zigzag unfold of a folded residual.
fn unfold_residual(folded: u64) -> i64 {
    if folded & 1 == 0 {
        (folded >> 1) as i64
    } else {
        !((folded >> 1) as i64)
    }
}

/// Sign of a value: one, minus one or zero.
fn sign_only(value: i32) -> i32 {
    if value > 0 {
        1
    } else if value < 0 {
        -1
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// WAV container
// ---------------------------------------------------------------------------

/// A decoded WAV file.
pub struct ParsedWav {
    pub format: StreamFormat,
    pub samples: Vec<i32>,
}

/// Renders interleaved PCM bytes as a RIFF WAVE file with an extensible
/// format chunk.
pub fn render_wav(format: &StreamFormat, pcm: &[u8]) -> Vec<u8> {
    let block_align = format.frame_bytes() as u16;
    let byte_rate = format.sample_rate * u32::from(format.channels) * u32::from(format.bit_depth) / 8;
    let channel_mask: u32 = match format.channels {
        1 => 0x4,
        2 => 0x3,
        _ => 0x7,
    };

    let mut out = Vec::with_capacity(60 + pcm.len());
    out.extend_from_slice(b"RIFF");
    // The riff size covers the wave identifier, the forty-byte format chunk
    // and the data chunk header together with the payload.
    out.extend_from_slice(&(60 + pcm.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");

    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&0xfffeu16.to_le_bytes());
    out.extend_from_slice(&format.channels.to_le_bytes());
    out.extend_from_slice(&format.sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&(format.bit_depth as u16).to_le_bytes());
    out.extend_from_slice(&22u16.to_le_bytes());
    out.extend_from_slice(&(format.bit_depth as u16).to_le_bytes());
    out.extend_from_slice(&channel_mask.to_le_bytes());
    out.extend_from_slice(&[
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b,
        0x71,
    ]);

    out.extend_from_slice(b"data");
    out.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

/// Parses a RIFF WAVE file, returning the format and interleaved samples.
pub fn parse_wav(bytes: &[u8]) -> Result<ParsedWav, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF WAVE file".to_string());
    }
    let mut pos = 12usize;
    let mut format: Option<StreamFormat> = None;
    let mut pcm: Vec<u8> = Vec::new();
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size =
            u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]])
                as usize;
        let start = pos + 8;
        let end = start + size;
        if end > bytes.len() {
            return Err("chunk extends past end of file".to_string());
        }
        if id == b"fmt " && size >= 16 {
            let tag = u16::from_le_bytes([bytes[start], bytes[start + 1]]);
            if tag != 1 && tag != 0xfffe {
                return Err(format!("unsupported wave format tag {tag}"));
            }
            let channels = u16::from_le_bytes([bytes[start + 2], bytes[start + 3]]);
            let rate =
                u32::from_le_bytes([bytes[start + 4], bytes[start + 5], bytes[start + 6], bytes[start + 7]]);
            let bits = u16::from_le_bytes([bytes[start + 14], bytes[start + 15]]);
            format = Some(StreamFormat::new(rate, channels, bits as u8));
        } else if id == b"data" {
            pcm = bytes[start..end].to_vec();
        }
        pos = end + (size & 1);
    }
    let format = format.ok_or_else(|| "missing format chunk".to_string())?;
    format.validate()?;
    let samples = unpack_samples(format.bit_depth, &pcm);
    Ok(ParsedWav { format, samples })
}

// ---------------------------------------------------------------------------
// FLAC container
// ---------------------------------------------------------------------------

const FLAC_BLOCK_SIZE: usize = 4096;

fn flac_rate_indicator(rate: u32) -> Option<u8> {
    match rate {
        88_200 => Some(0b0001),
        176_400 => Some(0b0010),
        192_000 => Some(0b0011),
        8_000 => Some(0b0100),
        16_000 => Some(0b0101),
        22_050 => Some(0b0110),
        24_000 => Some(0b0111),
        32_000 => Some(0b1000),
        44_100 => Some(0b1001),
        48_000 => Some(0b1010),
        96_000 => Some(0b1011),
        _ => None,
    }
}

fn flac_rate_from_indicator(indicator: u8, extra: Option<u64>) -> Result<u32, String> {
    Ok(match indicator {
        0b0001 => 88_200,
        0b0010 => 176_400,
        0b0011 => 192_000,
        0b0100 => 8_000,
        0b0101 => 16_000,
        0b0110 => 22_050,
        0b0111 => 24_000,
        0b1000 => 32_000,
        0b1001 => 44_100,
        0b1010 => 48_000,
        0b1011 => 96_000,
        0b1100 => {
            let khz = extra.ok_or_else(|| "missing uncommon rate".to_string())?;
            (khz as u32).saturating_mul(1000)
        }
        0b1101 => extra.ok_or_else(|| "missing uncommon rate".to_string())? as u32,
        0b1110 => extra.ok_or_else(|| "missing uncommon rate".to_string())? as u32 * 10,
        other => return Err(format!("invalid sample rate indicator {other:#06b}")),
    })
}

fn flac_block_size_indicator(block_size: usize) -> Option<u8> {
    match block_size {
        192 => Some(0b0001),
        576 => Some(0b0010),
        1152 => Some(0b0011),
        2304 => Some(0b0100),
        4608 => Some(0b0101),
        256 => Some(0b1000),
        512 => Some(0b1001),
        1024 => Some(0b1010),
        2048 => Some(0b1011),
        4096 => Some(0b1100),
        8192 => Some(0b1101),
        16384 => Some(0b1110),
        32768 => Some(0b1111),
        _ => None,
    }
}

fn flac_block_size_from_indicator(indicator: u8, extra: Option<u64>) -> Result<usize, String> {
    Ok(match indicator {
        0b0001 => 192,
        0b0010 => 576,
        0b0011 => 1152,
        0b0100 => 2304,
        0b0101 => 4608,
        // The uncommon codes carry the block size less one.
        0b0110 => {
            extra.ok_or_else(|| "missing uncommon block size".to_string())? as usize + 1
        }
        0b0111 => {
            extra.ok_or_else(|| "missing uncommon block size".to_string())? as usize + 1
        }
        v @ 0b1000..=0b1111 => 1usize << v,
        other => return Err(format!("invalid block size indicator {other:#06b}")),
    })
}

fn flac_bit_depth_indicator(bit_depth: u8) -> Result<u8, String> {
    match bit_depth {
        8 => Ok(0b001),
        12 => Ok(0b010),
        16 => Ok(0b100),
        20 => Ok(0b101),
        24 => Ok(0b110),
        32 => Ok(0b111),
        other => Err(format!("FLAC does not support {other}-bit depth directly")),
    }
}

fn flac_bit_depth_from_indicator(indicator: u8) -> Result<u8, String> {
    Ok(match indicator {
        0b001 => 8,
        0b010 => 12,
        0b100 => 16,
        0b101 => 20,
        0b110 => 24,
        0b111 => 32,
        other => return Err(format!("invalid bit depth indicator {other:#06b}")),
    })
}

fn write_coded_number(w: &mut BitWriter, mut value: u64) {
    let mut groups = vec![value & 0x7F];
    value >>= 7;
    while value > 0 {
        groups.push(value & 0x7F);
        value >>= 7;
    }
    for (i, g) in groups.iter().enumerate().rev() {
        let cont = if i > 0 { 0x80 } else { 0x00 };
        w.write_bits((u64::from(*g) | cont) as u64, 8);
    }
}

fn read_coded_number(r: &mut BitReader) -> Result<u64, String> {
    let first = r.read_bits(8)?;
    if first & 0x80 == 0 {
        return Ok(first);
    }
    let mut value = first & 0x7F;
    loop {
        let b = r.read_bits(8)?;
        value = (value << 7) | (b & 0x7F);
        if b & 0x80 == 0 {
            break;
        }
    }
    Ok(value)
}

/// Writes one Rice-coded partition: for every folded value, `q` zero bits,
/// a one terminator bit and `k` remainder bits. The partition selector
/// carries the rice parameter in its low four bits. Returns false when a
/// quotient does not fit the escape width, signalling a verbatim fallback.
fn write_rice_partition(w: &mut BitWriter, folded: &[u64], escape_width: u32) -> bool {
    let mut best_k = 0u32;
    let mut best_cost = u64::MAX;
    for k in 0..=14u32 {
        let cost: u64 = folded.iter().map(|&f| (f >> k) + 1 + u64::from(k)).sum();
        if cost < best_cost {
            best_cost = cost;
            best_k = k;
        }
    }
    w.write_bits(u64::from(best_k), 4);
    for &f in folded {
        let q = f >> best_k;
        if q >= (1u64 << escape_width) {
            return false;
        }
        for _ in 0..q {
            w.write_bits(0, 1);
        }
        w.write_bits(1, 1);
        if best_k > 0 {
            w.write_bits(f & ((1u64 << best_k) - 1), best_k);
        }
    }
    true
}

fn read_rice_partition(r: &mut BitReader, count: usize, max_q: u64) -> Result<Vec<i64>, String> {
    let param = r.read_bits(4)?;
    if param == 0b1111 {
        let width = r.read_bits(5)? as u32;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            if width == 0 {
                out.push(0);
            } else {
                out.push(r.read_signed(width)?);
            }
        }
        return Ok(out);
    }
    let k = param as u32;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut q = 0u64;
        loop {
            let bit = r.read_bits(1)?;
            if bit == 1 {
                break;
            }
            q += 1;
            if q >= max_q {
                return Err("runaway rice unary code".to_string());
            }
        }
        let rem = if k > 0 { r.read_bits(k)? } else { 0 };
        let folded = (q << k) | rem;
        out.push(unfold_residual(folded));
    }
    Ok(out)
}

/// Encodes one channel subframe (fixed block size, fixed predictor order two)
/// and appends it to the writer.
fn write_flac_subframe(w: &mut BitWriter, samples: &[i32], bit_depth: u8, block_size: usize) {
    let bps = u32::from(bit_depth);
    let constant = samples.windows(2).all(|pair| pair[0] == pair[1]);
    if constant {
        // Subframe header: zero bit, six kind bits, one waste flag bit.
        w.write_bits(0, 1);
        w.write_bits(0b000000, 6);
        w.write_bits(0, 1);
        w.write_signed(i64::from(samples[0]), bps);
        return;
    }

    // Residuals for the fixed order-two predictor: 2*a(n-1) - a(n-2).
    let mut residuals: Vec<i64> = Vec::with_capacity(block_size - 2);
    for i in 2..block_size {
        let pred = i64::from(samples[i - 1]) * 2 - i64::from(samples[i - 2]);
        residuals.push(i64::from(samples[i]) - pred);
    }
    let max_abs = residuals.iter().map(|&r| r.unsigned_abs()).max().unwrap_or(0);
    if max_abs >= (1i64 << (bps - 1)) as u64 {
        // Residual out of range: verbatim subframe.
        w.write_bits(0, 1);
        w.write_bits(0b000001, 6);
        w.write_bits(0, 1);
        for &s in samples.iter().take(block_size) {
            w.write_signed(i64::from(s), bps);
        }
        return;
    }

    w.write_bits(0, 1);
    w.write_bits(0b001010, 6);
    w.write_bits(0, 1);
    // Warm-up samples.
    for &s in samples.iter().take(2) {
        w.write_signed(i64::from(s), bps);
    }
    // Coded residuals: rice coding method, partition order, partitions.
    w.write_bits(0b00, 2);
    let mut partition_order = 0u32;
    while (block_size >> (partition_order + 1)) >= 256 {
        partition_order += 1;
    }
    w.write_bits(u64::from(partition_order), 4);

    let partitions = 1usize << partition_order;
    let partition_size = block_size >> partition_order;
    let mut offset = 0usize;
    for p in 0..partitions {
        let count = if p == 0 { partition_size - 2 } else { partition_size };
        let folded: Vec<u64> = residuals[offset..offset + count]
            .iter()
            .map(|&r| fold_residual(r))
            .collect();
        offset += count;
        write_rice_partition(w, &folded, bps);
    }
}

/// Renders interleaved PCM samples as a FLAC stream. Metadata blocks are
/// emitted only when both the policy is enabled and metadata is supplied.
pub fn render_flac(
    format: &StreamFormat,
    samples: &[i32],
    policy: &MetadataPolicy,
    song: Option<&SongMetadata>,
) -> Vec<u8> {
    format.validate().expect("invalid stream format");
    let channels = usize::from(format.channels);
    let block_size = FLAC_BLOCK_SIZE;

    let pcm_bytes = pack_samples(format.bit_depth, samples);
    let digest = md5_digest(&pcm_bytes);

    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"fLaC");

    // Streaminfo block.
    let mut info = BitWriter::new();
    let total_frames = samples.len() / channels.max(1);
    let smallest = if total_frames == 0 || total_frames % block_size == 0 {
        block_size
    } else {
        total_frames % block_size
    };
    info.write_bits(smallest as u64, 16);
    info.write_bits(FLAC_BLOCK_SIZE as u64, 16);
    info.write_bits(0, 24);
    info.write_bits(0, 24);
    info.write_bits(format.sample_rate as u64, 20);
    info.write_bits((format.channels as u64) - 1, 3);
    info.write_bits((format.bit_depth as u64) - 1, 5);
    let total_samples = (samples.len() / channels.max(1)) as u64;
    info.write_bits(total_samples, 36);
    for &b in &digest {
        info.write_bits(u64::from(b), 8);
    }
    let info_payload = info.finish();

    // Optional metadata blocks, gated behind the policy.
    let wanted = policy.selected(song);
    let mut blocks: Vec<(u8, Vec<u8>)> = Vec::new();
    if let Some(song) = wanted {
        blocks.push((4, vorbis_comment_payload(song)));
        if let Some(art) = &song.artwork {
            blocks.push((6, picture_payload(art)));
        }
    }
    out.push(if blocks.is_empty() { 0x80 } else { 0x00 });
    out.extend_from_slice(&(info_payload.len() as u32).to_be_bytes()[1..]);
    out.extend_from_slice(&info_payload);
    let block_count = blocks.len();
    for (i, (kind, payload)) in blocks.iter().enumerate() {
        let last = if i + 1 == block_count { 0x80 } else { 0x00 };
        out.push(last | kind);
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes()[1..]);
        out.extend_from_slice(payload);
    }

    // Audio frames.
    let rate_indicator = flac_rate_indicator(format.sample_rate);
    let block_indicator = flac_block_size_indicator(block_size).expect("standard block size");
    let depth_indicator = flac_bit_depth_indicator(format.bit_depth).expect("supported depth");
    let channel_bits: u8 = (format.channels as u8).saturating_sub(1).min(7);

    let mut frame_index = 0u64;
    let mut frame_no = 0usize;
    while frame_no * block_size * channels < samples.len() {
        let base = frame_no * block_size * channels;
        // The last frame holds what is left of the sound, and states its own
        // block size so no silence is added to the file.
        let written = frame_no * block_size;
        let remaining = (samples.len() / channels).saturating_sub(written);
        let this_block = remaining.min(block_size);
        let (frame_indicator, extra_block) = if this_block == block_size {
            (block_indicator, None)
        } else if this_block <= 256 {
            (0b0110, Some(this_block as u64 - 1))
        } else {
            (0b0111, Some(this_block as u64 - 1))
        };
        let mut frame = BitWriter::new();
        frame.write_bits(0b111111111111100, 15);
        frame.write_bits(0, 1);
        frame.write_bits(u64::from(frame_indicator), 4);
        match rate_indicator {
            Some(r) => frame.write_bits(u64::from(r), 4),
            None => frame.write_bits(0b1101, 4),
        }
        frame.write_bits(u64::from(channel_bits), 4);
        frame.write_bits(u64::from(depth_indicator), 3);
        frame.write_bits(0, 1);
        write_coded_number(&mut frame, frame_index);
        match (frame_indicator, extra_block) {
            (0b0110, Some(extra)) => frame.write_bits(extra, 8),
            (0b0111, Some(extra)) => frame.write_bits(extra, 16),
            _ => {}
        }
        if rate_indicator.is_none() {
            frame.write_bits(format.sample_rate as u64, 16);
        }
        frame.align();
        let header = frame.finish();
        let header_crc = crc8(&header);

        let mut body = BitWriter::new();
        for ch in 0..channels {
            let sub: Vec<i32> = samples[base + ch..]
                .iter()
                .step_by(channels)
                .take(this_block)
                .copied()
                .collect();
            write_flac_subframe(&mut body, &sub, format.bit_depth, this_block);
        }
        body.align();
        let body_bytes = body.finish();

        let mut full = header.clone();
        full.push(header_crc);
        full.extend_from_slice(&body_bytes);
        let footer = crc16(&full, 0);
        full.extend_from_slice(&footer.to_be_bytes());
        out.extend_from_slice(&full);

        frame_index += 1;
        frame_no += 1;
    }
    out
}

/// A decoded FLAC stream.
pub struct FlacAudio {
    pub format: StreamFormat,
    pub samples: Vec<i32>,
    pub md5_matches: bool,
    pub comments: Vec<(String, String)>,
    pub picture: Option<Artwork>,
}

/// Parses a FLAC stream, decoding all frames and verifying the checksum.
pub fn parse_flac(bytes: &[u8]) -> Result<FlacAudio, String> {
    if bytes.len() < 8 || &bytes[0..4] != b"fLaC" {
        return Err("not a FLAC stream".to_string());
    }
    let mut pos = 4usize;
    let mut streaminfo: Option<(u32, u16, u8, u64, [u8; 16])> = None;
    let mut comments: Vec<(String, String)> = Vec::new();
    let mut picture: Option<Artwork> = None;

    // Metadata blocks until the last-flagged block or the first audio frame.
    while pos + 4 <= bytes.len() {
        if bytes[pos] == 0xFF && (bytes[pos + 1] & 0xFC) == 0xF8 {
            break;
        }
        let head = bytes[pos];
        let last = head & 0x80 != 0;
        let kind = head & 0x7F;
        let size =
            ((bytes[pos + 1] as usize) << 16) | ((bytes[pos + 2] as usize) << 8) | bytes[pos + 3] as usize;
        pos += 4;
        if pos + size > bytes.len() {
            return Err("metadata block extends past end".to_string());
        }
        let payload = &bytes[pos..pos + size];
        match kind {
            0 => {
                let mut r = BitReader::new(payload);
                let _min_block = r.read_bits(16)?;
                let _max_block = r.read_bits(16)?;
                let _min_frame = r.read_bits(24)?;
                let _max_frame = r.read_bits(24)?;
                let rate = r.read_bits(20)? as u32;
                let channels = r.read_bits(3)? as u16 + 1;
                let bit_depth = r.read_bits(5)? as u8 + 1;
                let total = r.read_bits(36)?;
                let mut digest = [0u8; 16];
                for b in digest.iter_mut() {
                    *b = r.read_bits(8)? as u8;
                }
                streaminfo = Some((rate, channels, bit_depth, total, digest));
            }
            4 => {
                comments = parse_vorbis_comment_payload(payload)?;
            }
            6 => {
                picture = Some(parse_picture_payload(payload)?);
            }
            _ => {}
        }
        pos += size;
        if last {
            break;
        }
    }

    let (rate, channels, bit_depth, total_samples, digest) =
        streaminfo.ok_or_else(|| "missing streaminfo block".to_string())?;
    let format = StreamFormat::new(rate, channels, bit_depth);
    format.validate()?;

    let mut samples: Vec<i32> = Vec::new();
    while pos + 2 <= bytes.len() {
        if bytes[pos] != 0xFF || (bytes[pos + 1] & 0xFC) != 0xF8 {
            return Err(format!("missing frame sync at byte {pos}"));
        }
        let mut r = BitReader::new(&bytes[pos..]);
        let sync = r.read_bits(15)?;
        if sync != 0b111111111111100 {
            return Err("bad frame sync code".to_string());
        }
        let _blocking = r.read_bits(1)?;
        let block_indicator = r.read_bits(4)? as u8;
        let rate_indicator = r.read_bits(4)? as u8;
        let channel_bits = r.read_bits(4)? as u8;
        let depth_indicator = r.read_bits(3)? as u8;
        let reserved = r.read_bits(1)?;
        if reserved != 0 {
            return Err("non-zero reserved bit".to_string());
        }
        let _frame_number = read_coded_number(&mut r)?;

        let mut extra_block: Option<u64> = None;
        let mut extra_rate: Option<u64> = None;
        if block_indicator == 0b0110 {
            extra_block = Some(r.read_bits(8)?);
        } else if block_indicator == 0b0111 {
            extra_block = Some(r.read_bits(16)?);
        }
        if rate_indicator == 0b1100 {
            extra_rate = Some(r.read_bits(8)?);
        } else if rate_indicator == 0b1101 || rate_indicator == 0b1110 {
            extra_rate = Some(r.read_bits(16)?);
        }

        let block_size = flac_block_size_from_indicator(block_indicator, extra_block)?;
        let frame_depth = flac_bit_depth_from_indicator(depth_indicator)?;
        let frame_channels = if channel_bits <= 7 {
            channel_bits as usize + 1
        } else if channel_bits <= 10 {
            2
        } else {
            return Err("reserved channel configuration".to_string());
        };
        let _frame_rate = flac_rate_from_indicator(rate_indicator, extra_rate)?;

        // Header checksum covers everything up to (not including) the
        // checksum byte itself.
        r.align();
        let header_bytes = &bytes[pos..pos + r.bit_pos() / 8];
        let stored_crc = r.read_u8()?;
        if crc8(header_bytes) != stored_crc {
            return Err("frame header checksum mismatch".to_string());
        }

        // Decode subframes.
        let mut frame_samples: Vec<Vec<i32>> = Vec::new();
        for _ in 0..frame_channels {
            let sub = decode_flac_subframe(&mut r, block_size, frame_depth)?;
            frame_samples.push(sub);
        }
        for i in 0..block_size {
            for ch in 0..frame_channels {
                if let Some(&s) = frame_samples.get(ch).and_then(|v| v.get(i)) {
                    samples.push(s);
                }
            }
        }

        // Verify and skip the frame footer (a 16-bit cyclic redundancy
        // check over the whole frame).
        r.align();
        let footer_at = pos + r.bit_pos() / 8;
        if footer_at + 2 > bytes.len() {
            return Err("frame footer extends past end".to_string());
        }
        let stored_footer = u16::from_be_bytes([bytes[footer_at], bytes[footer_at + 1]]);
        if crc16(&bytes[pos..footer_at], 0) != stored_footer {
            return Err("frame footer checksum mismatch".to_string());
        }
        pos = footer_at + 2;
    }

    let keep = (total_samples as usize)
        .saturating_mul(usize::from(channels))
        .min(samples.len());
    samples.truncate(keep);

    let pcm = pack_samples(bit_depth, &samples);
    let md5_matches = md5_digest(&pcm) == digest;
    Ok(FlacAudio {
        format,
        samples,
        md5_matches,
        comments,
        picture,
    })
}

fn decode_flac_subframe(r: &mut BitReader, block_size: usize, bit_depth: u8) -> Result<Vec<i32>, String> {
    let first = r.read_bits(1)?;
    if first != 0 {
        return Err("subframe does not start with zero bit".to_string());
    }
    let kind = r.read_bits(6)? as u8;
    let wasted_flag = r.read_bits(1)?;
    let mut wasted = 0u32;
    if wasted_flag == 1 {
        let mut zeros = 0u32;
        loop {
            let bit = r.read_bits(1)?;
            if bit == 1 {
                break;
            }
            zeros += 1;
            if zeros > 64 {
                return Err("runaway wasted bits unary code".to_string());
            }
        }
        wasted = zeros + 1;
    }
    let bps = u32::from(bit_depth).saturating_sub(wasted);

    // The writer zigzag-folds residuals whose magnitude stays below
    // two-to-the-power-minus-one, so a folded value and therefore a quotient
    // never reach two-to-the-bit-depth; that bound is the runaway guard.
    let max_q = 1u64 << u32::from(bit_depth);

    // Coded (unshifted) values drive the predictor history; the output is
    // shifted left by the wasted-bit count.
    let mut coded: Vec<i32> = Vec::with_capacity(block_size);
    let mut out: Vec<i32> = Vec::with_capacity(block_size);
    match kind {
        0b000000 => {
            let value = r.read_signed(bps)? as i32;
            coded.push(value);
            for _ in 0..block_size {
                out.push(value << wasted);
            }
            for _ in 1..block_size {
                coded.push(value);
            }
        }
        0b000001 => {
            for _ in 0..block_size {
                let v = r.read_signed(bps)? as i32;
                coded.push(v);
                out.push(v << wasted);
            }
        }
        0b001000..=0b001100 => {
            let order = (kind - 0b001000) as usize;
            for _ in 0..order {
                let v = r.read_signed(bps)? as i32;
                coded.push(v);
                out.push(v << wasted);
            }
            let residuals = decode_flac_residuals(r, block_size, order as u32, max_q)?;
            for &res in &residuals {
                let n = coded.len();
                let pred = match order {
                    0 => 0,
                    1 => coded[n - 1],
                    2 => coded[n - 1] * 2 - coded[n - 2],
                    3 => coded[n - 1] * 3 - coded[n - 2] * 3 + coded[n - 3],
                    _ => coded[n - 1] * 4 - coded[n - 2] * 6 + coded[n - 3] * 4 - coded[n - 4],
                };
                let value = pred.wrapping_add(res);
                coded.push(value);
                out.push(value << wasted);
            }
        }
        0b100000..=0b111111 => {
            let order = (kind - 0b100000) as usize + 1;
            for _ in 0..order {
                let v = r.read_signed(bps)? as i32;
                coded.push(v);
                out.push(v << wasted);
            }
            let precision = r.read_bits(4)? as u32 + 1;
            let shift = r.read_signed(5)? as u32;
            let mut coefs: Vec<i64> = Vec::with_capacity(order);
            for _ in 0..order {
                coefs.push(r.read_signed(precision)?);
            }
            let residuals = decode_flac_residuals(r, block_size, order as u32, max_q)?;
            for &res in &residuals {
                let n = coded.len();
                let mut pred: i64 = 0;
                for j in 0..order {
                    if j < n {
                        pred += coefs[j] * i64::from(coded[n - 1 - j]);
                    }
                }
                let pred = (pred >> shift) as i32;
                let value = pred.wrapping_add(res);
                coded.push(value);
                out.push(value << wasted);
            }
        }
        other => return Err(format!("reserved subframe type {other:#08b}")),
    }
    Ok(out)
}

fn decode_flac_residuals(
    r: &mut BitReader,
    block_size: usize,
    order: u32,
    max_q: u64,
) -> Result<Vec<i32>, String> {
    let coding = r.read_bits(2)?;
    if coding != 0b00 && coding != 0b01 {
        return Err("reserved residual coding method".to_string());
    }
    let partition_order = r.read_bits(4)? as usize;
    let partitions = 1usize << partition_order;
    let partition_size = block_size >> partition_order;
    let residual_count = block_size - order as usize;
    let mut out: Vec<i32> = Vec::with_capacity(residual_count);
    for p in 0..partitions {
        let count = if p == 0 {
            partition_size.saturating_sub(order as usize)
        } else {
            partition_size
        };
        let part = read_rice_partition(r, count, max_q)?;
        for v in part {
            out.push(v as i32);
        }
        if out.len() >= residual_count {
            break;
        }
    }
    Ok(out)
}

fn vorbis_comment_payload(song: &SongMetadata) -> Vec<u8> {
    let vendor = b"disc-library";
    let mut fields: Vec<String> = Vec::new();
    if !song.title.is_empty() {
        fields.push(format!("TITLE={}", song.title));
    }
    if !song.artist.is_empty() {
        fields.push(format!("ARTIST={}", song.artist));
    }
    if !song.album.is_empty() {
        fields.push(format!("ALBUM={}", song.album));
    }
    if let Some(lyrics) = &song.lyrics {
        if !lyrics.is_empty() {
            fields.push(format!("LYRICS={lyrics}"));
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    out.extend_from_slice(vendor);
    out.extend_from_slice(&(fields.len() as u32).to_le_bytes());
    for field in &fields {
        out.extend_from_slice(&(field.len() as u32).to_le_bytes());
        out.extend_from_slice(field.as_bytes());
    }
    out
}

fn parse_vorbis_comment_payload(payload: &[u8]) -> Result<Vec<(String, String)>, String> {
    if payload.len() < 4 {
        return Err("vorbis comment block too small".to_string());
    }
    let vendor_len = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    if 4 + vendor_len + 4 > payload.len() {
        return Err("vorbis comment vendor string overruns block".to_string());
    }
    let mut pos = 4 + vendor_len;
    let count =
        u32::from_le_bytes([payload[pos], payload[pos + 1], payload[pos + 2], payload[pos + 3]])
            as usize;
    pos += 4;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if pos + 4 > payload.len() {
            return Err("vorbis comment field length overruns block".to_string());
        }
        let len = u32::from_le_bytes([payload[pos], payload[pos + 1], payload[pos + 2], payload[pos + 3]])
            as usize;
        pos += 4;
        if pos + len > payload.len() {
            return Err("vorbis comment field overruns block".to_string());
        }
        let field = String::from_utf8_lossy(&payload[pos..pos + len]).to_string();
        pos += len;
        if let Some((k, v)) = field.split_once('=') {
            out.push((k.to_uppercase(), v.to_string()));
        }
    }
    Ok(out)
}

fn picture_payload(art: &Artwork) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&3u32.to_be_bytes());
    let mime = art.mime.as_bytes();
    out.extend_from_slice(&(mime.len() as u32).to_be_bytes());
    out.extend_from_slice(mime);
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&art.width.to_be_bytes());
    out.extend_from_slice(&art.height.to_be_bytes());
    out.extend_from_slice(&24u32.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&(art.bytes.len() as u32).to_be_bytes());
    out.extend_from_slice(&art.bytes);
    out
}

fn parse_picture_payload(payload: &[u8]) -> Result<Artwork, String> {
    let mut r = BitReader::new(payload);
    let _kind = r.read_bits(32)?;
    let mime_len = r.read_bits(32)? as usize;
    let mut mime = Vec::with_capacity(mime_len);
    for _ in 0..mime_len {
        mime.push(r.read_bits(8)? as u8);
    }
    let desc_len = r.read_bits(32)? as usize;
    for _ in 0..desc_len {
        r.read_bits(8)?;
    }
    let width = r.read_bits(32)? as u32;
    let height = r.read_bits(32)? as u32;
    let _depth = r.read_bits(32)?;
    let _colors = r.read_bits(32)?;
    let data_len = r.read_bits(32)? as usize;
    let mut bytes = Vec::with_capacity(data_len);
    for _ in 0..data_len {
        bytes.push(r.read_bits(8)? as u8);
    }
    Ok(Artwork {
        mime: String::from_utf8_lossy(&mime).to_string(),
        width,
        height,
        bytes,
    })
}

// ---------------------------------------------------------------------------
// ALAC codec
// ---------------------------------------------------------------------------

const ALAC_FRAME_LENGTH: usize = 4096;
const ALAC_HISTORY_MULT: u32 = 40;
const ALAC_INITIAL_HISTORY: u32 = 10;
const ALAC_RICE_LIMIT: u32 = 14;
const ALAC_RICE_MODIFIER: u8 = 4;
const ALAC_LPC_QUANT: i32 = 6;
const ALAC_ESCAPE_CODE: u64 = 0x1FF;
const ALAC_COOKIES: [i16; 6] = [160, -190, 170, -130, 80, -25];

/// The ALAC specific configuration cookie carried inside the stsd entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlacCookie {
    pub samples_per_frame: u32,
    pub sample_size: u8,
    pub history_mult: u8,
    pub initial_history: u8,
    pub rice_limit: u8,
    pub channels: u8,
    pub sample_rate: u32,
}

fn alac_cookie_bytes(cookie: &AlacCookie, max_frame_bytes: u32, avg_bitrate: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(36);
    out.extend_from_slice(&36u32.to_be_bytes());
    out.extend_from_slice(b"alac");
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&cookie.samples_per_frame.to_be_bytes());
    out.push(0);
    out.push(cookie.sample_size);
    out.push(cookie.history_mult);
    out.push(cookie.initial_history);
    out.push(cookie.rice_limit);
    out.push(cookie.channels);
    out.extend_from_slice(&255u16.to_be_bytes());
    out.extend_from_slice(&max_frame_bytes.to_be_bytes());
    out.extend_from_slice(&avg_bitrate.to_be_bytes());
    out.extend_from_slice(&cookie.sample_rate.to_be_bytes());
    out
}

fn parse_alac_cookie(payload: &[u8]) -> Result<AlacCookie, String> {
    if payload.len() < 36 {
        return Err("ALAC cookie too small".to_string());
    }
    let size = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
    if size != 36 || &payload[4..8] != b"alac" {
        return Err("malformed ALAC cookie".to_string());
    }
    let samples_per_frame =
        u32::from_be_bytes([payload[12], payload[13], payload[14], payload[15]]);
    let sample_size = payload[17];
    let history_mult = payload[18];
    let initial_history = payload[19];
    let rice_limit = payload[20];
    let channels = payload[21];
    let sample_rate =
        u32::from_be_bytes([payload[32], payload[33], payload[34], payload[35]]);
    Ok(AlacCookie {
        samples_per_frame,
        sample_size,
        history_mult,
        initial_history,
        rice_limit,
        channels,
        sample_rate,
    })
}

/// The maximum coded frame size for the given shape, mirroring the reference
/// sizing rule: a small header allowance, the verbatim worst case, and a
/// three-bit slack, aligned up to whole bytes.
fn alac_max_frame_bytes(frame_size: usize, channels: usize, bits: u32) -> u32 {
    let header_bits = 23 + 32 * usize::from(frame_size < ALAC_FRAME_LENGTH) as u32;
    let total = header_bits + bits * channels as u32 * frame_size as u32 + 3;
    ((total + 7) / 8) as u32
}

/// Rice scalar coder mirroring the reference ALAC scheme: a unary quotient of
/// one bits terminated by a zero bit, a remainder of r+1 in k bits (or r = 0
/// in k-1 bits), and a nine-bit escape code followed by the raw value. The
/// quotient and remainder use truncating division. Returns false when an
/// escaped value overflows the escape width.
fn alac_encode_scalar(
    w: &mut BitWriter,
    value: i64,
    k: u32,
    escape_width: u32,
    rice_limit: u32,
) -> bool {
    let k = k.min(rice_limit);
    let divisor = (1i64 << k) - 1;
    let q = value / divisor;
    let r = value % divisor;

    if q > 8 {
        w.write_bits(ALAC_ESCAPE_CODE, 9);
        if value.unsigned_abs() >= (1i64 << escape_width) as u64 {
            return false;
        }
        w.write_signed(value, escape_width);
        return true;
    }

    if q > 0 {
        w.write_bits(((1i64 << q) - 1) as u64, q as u32);
    }
    w.write_bits(0, 1);
    if k != 1 {
        if r > 0 {
            w.write_bits((r as u64) + 1, k);
        } else {
            w.write_bits(0, k - 1);
        }
    }
    true
}

/// Rice-decodes one scalar. The unary quotient is capped at nine; the escape
/// branch reads the raw value. The remainder branch peeks the next k bits and
/// consumes either k or k-1 of them, mirroring the reference decoder.
fn alac_decode_scalar(r: &mut BitReader, k: u32, escape_width: u32) -> Result<u64, String> {
    let mut q = 0u32;
    while q < 9 {
        let bit = r.read_bits(1)?;
        if bit == 0 {
            break;
        }
        q += 1;
    }
    if q > 8 {
        return Ok(r.read_bits(escape_width)?);
    }
    let mut value = u64::from(q);
    if k != 1 {
        let extra = r.peek_bits(k)?;
        value = (value << k) - value;
        if extra > 1 {
            value += extra - 1;
            r.skip_bits(k);
        } else {
            r.skip_bits(k - 1);
        }
    }
    Ok(value)
}

/// Rice-entropy-codes precomputed residuals for one channel, mirroring the
/// reference scheme with adaptive history, zero-run blocks and the sign
/// modifier. The history update uses the pre-update history in both terms.
/// Returns false when a value overflows the escape width.
fn alac_entropy_coder(
    w: &mut BitWriter,
    residuals: &[i32],
    escape_width: u32,
    history_mult: u32,
    initial_history: u32,
    rice_limit: u32,
) -> bool {
    let mut history = initial_history;
    let mut sign_modifier: i64 = 0;
    let mut i = 0usize;
    while i < residuals.len() {
        let k = ff_log2((history >> 9) + 3);
        let folded = fold_residual(i64::from(residuals[i]));
        i += 1;
        if !alac_encode_scalar(w, folded as i64 - sign_modifier, k, escape_width, rice_limit) {
            return false;
        }

        let old = history;
        if folded > 0xFFFF {
            history = 0xFFFF;
        } else {
            let folded32 = folded as u32;
            history = old
                .wrapping_add(folded32.wrapping_mul(history_mult))
                .wrapping_sub(old.wrapping_mul(history_mult) >> 9);
        }
        sign_modifier = 0;

        if history < 128 && i < residuals.len() {
            let k = 7u32
                .wrapping_sub(ff_log2(history))
                .wrapping_add((history + 16) >> 6);
            let mut block_size = 0u32;
            while i < residuals.len() && residuals[i] == 0 {
                i += 1;
                block_size += 1;
            }
            if !alac_encode_scalar(w, i64::from(block_size), k, 16, rice_limit) {
                return false;
            }
            sign_modifier = i64::from(block_size <= 0xFFFF);
            history = 0;
        }
    }
    true
}

/// Rice-decodes one channel of residuals, mirroring the reference scheme.
fn alac_rice_decode(
    r: &mut BitReader,
    count: usize,
    escape_width: u32,
    history_mult: u32,
    initial_history: u32,
    rice_limit: u32,
) -> Result<Vec<i32>, String> {
    let mut history = initial_history;
    let mut sign_modifier: i64 = 0;
    let mut out: Vec<i32> = Vec::with_capacity(count);
    let mut i = 0usize;
    while i < count {
        let k = ff_log2((history >> 9) + 3).min(rice_limit);
        let mut x = alac_decode_scalar(r, k, escape_width)?;
        x = x.wrapping_add(sign_modifier as u64);
        sign_modifier = 0;
        out.push(((x >> 1) ^ (0u64.wrapping_sub(x & 1))) as i32);
        i += 1;

        let old = history;
        if x > 0xFFFF {
            history = 0xFFFF;
        } else {
            history = old
                .wrapping_add((x as u32).wrapping_mul(history_mult))
                .wrapping_sub(old.wrapping_mul(history_mult) >> 9);
        }

        if history < 128 && i < count {
            let k = 7u32
                .wrapping_sub(ff_log2(history))
                .wrapping_add((history + 16) >> 6)
                .min(rice_limit);
            let block_size = alac_decode_scalar(r, k, 16)?;
            let mut bs = block_size;
            if bs > 0 {
                // The reference decoder clamps an over-long zero block.
                if bs >= (count as u64).wrapping_sub((i as u64).wrapping_sub(1)) {
                    bs = (count as u64).wrapping_sub(i as u64);
                }
                for _ in 0..bs {
                    out.push(0);
                    i += 1;
                }
            }
            if block_size <= 0xFFFF {
                sign_modifier = 1;
            }
            history = 0;
        }
    }
    Ok(out)
}

/// Linear prediction of one channel. Produces the residual buffer and adapts
/// the predictor coefficients in place, mirroring the reference encoder: the
/// prediction is relative to the base sample `d`, and the coefficient
/// adaptation walks the coefficient table from the newest to the oldest.
fn alac_linear_predictor(
    channel: &[i32],
    frame_size: usize,
    order: usize,
    quant: i32,
    write_sample_size: u32,
    coefs: &mut [i32],
) -> Vec<i32> {
    let mut residuals = vec![0i32; frame_size];
    if order == 0 || frame_size == 0 {
        for i in 0..frame_size {
            residuals[i] = channel[i];
        }
        return residuals;
    }
    if order == 31 {
        residuals[0] = channel[0];
        for i in 1..frame_size {
            residuals[i] = channel[i].wrapping_sub(channel[i - 1]);
        }
        return residuals;
    }

    // Warm-up samples.
    residuals[0] = channel[0];
    let warm = order.min(frame_size.saturating_sub(1));
    for i in 1..=warm {
        residuals[i] = sign_extend(channel[i].wrapping_sub(channel[i - 1]), write_sample_size);
    }

    // Adaptive linear prediction over the remaining samples.
    let mut i = order + 1;
    while i < frame_size {
        let d = channel[i - order - 1];
        let mut sum: i32 = 1i32 << (quant - 1);
        for j in 0..order {
            sum = sum.wrapping_add(channel[i - 1 - j].wrapping_sub(d).wrapping_mul(coefs[j]));
        }
        sum >>= quant;
        let pred = sum.wrapping_add(d);
        residuals[i] = sign_extend(channel[i].wrapping_sub(pred), write_sample_size);

        let mut res_val = residuals[i];
        if res_val != 0 {
            let neg = res_val < 0;
            for index in (0..order).rev() {
                let keep = if neg { res_val < 0 } else { res_val > 0 };
                if !keep {
                    break;
                }
                let val = d.wrapping_sub(channel[i - 1 - index]);
                let mut sign = sign_only(val);
                if neg {
                    sign = -sign;
                }
                coefs[index] = coefs[index].wrapping_sub(sign);
                let val = val.wrapping_mul(sign);
                res_val = res_val.wrapping_sub((val >> quant).wrapping_mul((order - index) as i32));
            }
        }
        i += 1;
    }
    residuals
}

/// Inverse linear prediction: rebuilds the audio channel from residuals. The
/// coefficient table arrives oldest-first and adapts in ascending order, the
/// mirror of the encoder's descending adaptation.
fn alac_lpc_prediction(
    errors: &[i32],
    frame_size: usize,
    order: usize,
    quant: i32,
    bps: u32,
    coefs: &mut [i32],
) -> Vec<i32> {
    let mut out = vec![0i32; frame_size];
    if frame_size == 0 {
        return out;
    }
    out[0] = errors[0];
    if frame_size <= 1 {
        return out;
    }
    if order == 0 {
        for i in 1..frame_size {
            out[i] = errors[i];
        }
        return out;
    }
    if order == 31 {
        for i in 1..frame_size {
            out[i] = sign_extend(out[i - 1].wrapping_add(errors[i]), bps);
        }
        return out;
    }

    // Warm-up samples.
    let warm = order.min(frame_size - 1);
    for i in 1..=warm {
        out[i] = sign_extend(out[i - 1].wrapping_add(errors[i]), bps);
    }

    let mut i = order + 1;
    while i < frame_size {
        let d = out[i - order - 1];
        let mut val: i32 = 0;
        for j in 0..order {
            val = val.wrapping_add(out[i - order + j].wrapping_sub(d).wrapping_mul(coefs[j]));
        }
        let mut error_val = errors[i] as u32;
        let mut acc = (val as i64 + (1i64 << (quant - 1))) >> quant;
        acc = acc.wrapping_add(d as i64).wrapping_add(error_val as i64);
        out[i] = sign_extend(acc as i32, bps);

        // Adaptive coefficient update against the running residual.
        let error_sign = sign_only(errors[i]);
        if error_sign != 0 {
            for j in 0..order {
                let prod = error_val.wrapping_mul(error_sign as u32) as i32;
                if prod <= 0 {
                    break;
                }
                let val = d.wrapping_sub(out[i - order + j]);
                let sign = sign_only(val).wrapping_mul(error_sign);
                coefs[j] = coefs[j].wrapping_sub(sign);
                let val = val.wrapping_mul(sign);
                error_val = error_val.wrapping_sub(((val >> quant) as u32).wrapping_mul(j as u32 + 1));
            }
        }
        i += 1;
    }
    out
}

/// Picks the stereo decorrelation mode by second-order residual energy.
fn alac_estimate_stereo_mode(left: &[i32], right: &[i32], n: usize) -> usize {
    let mut sum = [0u64; 4];
    for i in 2..n {
        let lt = left[i] - 2 * left[i - 1] + left[i - 2];
        let rt = right[i] - 2 * right[i - 1] + right[i - 2];
        sum[2] += ((lt + rt) >> 1).unsigned_abs() as u64;
        sum[3] += (lt - rt).unsigned_abs() as u64;
        sum[0] += lt.unsigned_abs() as u64;
        sum[1] += rt.unsigned_abs() as u64;
    }
    let score = [
        sum[0] + sum[1],
        sum[0] + sum[3],
        sum[1] + sum[3],
        sum[2] + sum[3],
    ];
    let mut best = 0usize;
    for i in 1..4 {
        if score[i] < score[best] {
            best = i;
        }
    }
    best
}

/// Encodes one ALAC frame for interleaved samples. Returns false when the
/// coded frame would not fit the maximum frame size, in which case the caller
/// re-encodes the frame verbatim with a fresh writer.
fn alac_encode_frame(
    w: &mut BitWriter,
    channels: usize,
    samples: &[i32],
    cookie: &AlacCookie,
    max_frame_bytes: usize,
    force_verbatim: bool,
) -> bool {
    let frame_size = samples.len() / channels;
    if frame_size == 0 {
        return false;
    }
    let extra_bits = (i32::from(cookie.sample_size) - 16).max(0);
    let write_sample_size = cookie.sample_size as i32 - extra_bits + channels as i32 - 1;
    let encode_fs = frame_size < ALAC_FRAME_LENGTH;

    // Element header shared by both coding modes. Verbatim frames carry a
    // zero extra-bits field, mirroring the reference fallback.
    let element = if channels == 2 { 1u8 } else { 0u8 };
    w.write_bits(u64::from(element), 3);
    w.write_bits(0, 4);
    w.write_bits(0, 12);
    w.write_bits(u64::from(encode_fs as u8), 1);
    let header_extra = if force_verbatim { 0u32 } else { (extra_bits as u32) >> 3 };
    w.write_bits(u64::from(header_extra & 3), 2);
    w.write_bits(u64::from(force_verbatim as u8), 1);
    if encode_fs {
        w.write_bits(frame_size as u64, 32);
    }

    if force_verbatim {
        for i in 0..frame_size {
            for ch in 0..channels {
                w.write_signed(
                    i64::from(samples[i * channels + ch]),
                    u32::from(cookie.sample_size),
                );
            }
        }
        w.write_bits(7, 3);
        return true;
    }

    // Split the samples into predictor cores and extra bits.
    let mut cores: Vec<Vec<i32>> = vec![Vec::with_capacity(frame_size); channels];
    let mut extras: Vec<Vec<i32>> = vec![Vec::with_capacity(frame_size); channels];
    if extra_bits > 0 {
        let mask = (1i32 << extra_bits) - 1;
        for i in 0..frame_size {
            for ch in 0..channels {
                let s = samples[i * channels + ch];
                extras[ch].push(s & mask);
                cores[ch].push(s >> extra_bits);
            }
        }
    } else {
        for i in 0..frame_size {
            for ch in 0..channels {
                cores[ch].push(samples[i * channels + ch]);
            }
        }
    }

    // Stereo decorrelation on the cores, picking the mode with the lowest
    // second-order residual energy.
    let mut decorr_shift = 0u8;
    let mut decorr_weight = 0u8;
    if channels == 2 {
        let mode = alac_estimate_stereo_mode(&cores[0], &cores[1], frame_size);
        match mode {
            0 => {}
            1 => {
                for i in 0..frame_size {
                    cores[1][i] = cores[0][i].wrapping_sub(cores[1][i]);
                }
                decorr_weight = 1;
            }
            2 => {
                for i in 0..frame_size {
                    let tmp = cores[1][i];
                    cores[1][i] = cores[0][i].wrapping_sub(cores[1][i]);
                    cores[0][i] = tmp.wrapping_add(cores[1][i] >> 31);
                }
                decorr_weight = 1;
                decorr_shift = 31;
            }
            _ => {
                for i in 0..frame_size {
                    let tmp = cores[0][i];
                    cores[0][i] = (tmp.wrapping_add(cores[1][i])) >> 1;
                    cores[1][i] = tmp.wrapping_sub(cores[1][i]);
                }
                decorr_weight = 1;
                decorr_shift = 1;
            }
        }
    }

    // Decorrelation parameters.
    w.write_bits(u64::from(decorr_shift), 8);
    w.write_bits(u64::from(decorr_weight), 8);

    // Predict every channel first; the frame layout writes the predictor
    // parameters, then the extra bits, then the coded residuals.
    let mut residuals: Vec<Vec<i32>> = Vec::with_capacity(channels);
    for ch in 0..channels {
        let mut coefs: Vec<i32> = ALAC_COOKIES.iter().map(|&c| i32::from(c)).collect();
        residuals.push(alac_linear_predictor(
            &cores[ch],
            frame_size,
            coefs.len(),
            ALAC_LPC_QUANT,
            write_sample_size as u32,
            &mut coefs,
        ));
    }

    for _ in 0..channels {
        w.write_bits(0, 4); // prediction type
        w.write_bits(u64::from(ALAC_LPC_QUANT as u8), 4);
        w.write_bits(u64::from(ALAC_RICE_MODIFIER), 3);
        w.write_bits(u64::from(ALAC_COOKIES.len() as u8), 5);
        for &c in &ALAC_COOKIES {
            w.write_signed(i64::from(c), 16);
        }
    }

    // Extra bits, frame-major across channels.
    if extra_bits > 0 {
        for i in 0..frame_size {
            for ch in 0..channels {
                w.write_bits(extras[ch][i] as u64, extra_bits as u32);
            }
        }
    }

    // Coded residuals.
    for ch in 0..channels {
        if !alac_entropy_coder(
            w,
            &residuals[ch],
            write_sample_size as u32,
            ALAC_HISTORY_MULT,
            ALAC_INITIAL_HISTORY,
            ALAC_RICE_LIMIT,
        ) {
            return false;
        }
    }

    // A frame that no longer fits falls back to verbatim.
    if w.bit_len() > max_frame_bytes * 8 {
        return false;
    }
    w.write_bits(7, 3);
    true
}

/// Encodes interleaved samples as a sequence of ALAC frames. Short trailing
/// frames are zero-padded to a full frame; the container truncates the decode
/// back to the declared sample count.
fn alac_encode_all(samples: &[i32], channels: usize, cookie: &AlacCookie) -> Vec<Vec<u8>> {
    let frame_size = cookie.samples_per_frame as usize;
    let max_frame_bytes = alac_max_frame_bytes(
        frame_size,
        channels,
        u32::from(cookie.sample_size),
    ) as usize;
    let mut frames: Vec<Vec<u8>> = Vec::new();
    let mut offset = 0usize;
    while offset < samples.len() {
        let end = (offset + frame_size * channels).min(samples.len());
        let mut padded = samples[offset..end].to_vec();
        padded.resize(frame_size * channels, 0);
        let mut w = BitWriter::new();
        if !alac_encode_frame(&mut w, channels, &padded, cookie, max_frame_bytes, false) {
            w = BitWriter::new();
            alac_encode_frame(&mut w, channels, &padded, cookie, max_frame_bytes, true);
        }
        frames.push(w.finish());
        offset = end;
    }
    frames
}

/// Decodes one ALAC frame packet into interleaved samples.
fn alac_decode_frame(bytes: &[u8], cookie: &AlacCookie) -> Result<Vec<i32>, String> {
    let mut r = BitReader::new(bytes);
    let sample_size = u32::from(cookie.sample_size);
    let mut out: Vec<i32> = Vec::new();
    let mut ended = false;
    while r.bits_left() >= 3 {
        let element = r.read_bits(3)? as u8;
        if element == 7 {
            ended = true;
            break;
        }
        if element > 1 {
            return Err("unsupported ALAC element type".to_string());
        }
        let channels = if element == 1 { 2 } else { 1 };
        r.skip_bits(4); // element instance
        r.skip_bits(12); // unused header bits
        let has_size = r.read_bits(1)? == 1;
        let mut extra_bits = (r.read_bits(2)? as u32) << 3;
        let bps = sample_size as i32 - extra_bits as i32 + channels as i32 - 1;
        if bps > 32 || bps < 1 {
            return Err("unsupported ALAC bits per sample".to_string());
        }
        let compressed = r.read_bits(1)? == 0;
        let frame_size = if has_size {
            r.read_bits(32)? as usize
        } else {
            cookie.samples_per_frame as usize
        };
        if frame_size == 0 || frame_size > cookie.samples_per_frame as usize {
            return Err("invalid ALAC frame size".to_string());
        }

        let mut channel_samples: Vec<Vec<i32>> = vec![Vec::with_capacity(frame_size); channels];
        let mut extra_buf: Vec<Vec<u32>> = vec![Vec::new(); channels];
        let mut decorr_shift = 0i32;
        let mut decorr_weight = 0i32;

        if compressed {
            decorr_shift = r.read_bits(8)? as i32;
            decorr_weight = r.read_bits(8)? as i32;
            if channels == 2 && decorr_weight != 0 && decorr_shift > 31 {
                return Err("invalid ALAC decorrelation parameters".to_string());
            }

            let mut coefs: Vec<Vec<i32>> = Vec::with_capacity(channels);
            let mut orders: Vec<usize> = Vec::with_capacity(channels);
            let mut quants: Vec<i32> = Vec::with_capacity(channels);
            let mut rice_mults: Vec<u32> = Vec::with_capacity(channels);
            let mut pred_types: Vec<u8> = Vec::with_capacity(channels);
            for _ in 0..channels {
                let prediction_type = r.read_bits(4)? as u8;
                let quant = r.read_bits(4)? as i32;
                let rice_modifier = r.read_bits(3)? as u32;
                let order = r.read_bits(5)? as usize;
                if order >= cookie.samples_per_frame as usize || quant == 0 {
                    return Err("invalid ALAC predictor parameters".to_string());
                }
                let mut read_row: Vec<i32> = Vec::with_capacity(order);
                for _ in 0..order {
                    read_row.push(r.read_signed(16)? as i32);
                }
                // The table arrives newest-first; reverse it so the decoder's
                // oldest-first adaptation matches the encoder.
                let mut coef_row = vec![0i32; order];
                for j in 0..order {
                    coef_row[j] = read_row[order - 1 - j];
                }
                coefs.push(coef_row);
                orders.push(order);
                quants.push(quant);
                rice_mults.push(rice_modifier * u32::from(cookie.history_mult) / 4);
                pred_types.push(prediction_type);
            }

            if extra_bits > 0 {
                for _ in 0..frame_size {
                    for ch in 0..channels {
                        extra_buf[ch].push(r.read_bits(extra_bits)? as u32);
                    }
                }
            }

            for ch in 0..channels {
                let errors = alac_rice_decode(
                    &mut r,
                    frame_size,
                    bps as u32,
                    rice_mults[ch],
                    u32::from(cookie.initial_history),
                    u32::from(cookie.rice_limit),
                )?;
                if pred_types[ch] == 15 {
                    // First pass runs a first-order filter, then the normal pass.
                    let mut first = errors.clone();
                    for i in 1..frame_size {
                        first[i] = sign_extend(first[i - 1].wrapping_add(errors[i]), bps as u32);
                    }
                    channel_samples[ch] = alac_lpc_prediction(
                        &first,
                        frame_size,
                        orders[ch],
                        quants[ch],
                        bps as u32,
                        &mut coefs[ch],
                    );
                } else {
                    channel_samples[ch] = alac_lpc_prediction(
                        &errors,
                        frame_size,
                        orders[ch],
                        quants[ch],
                        bps as u32,
                        &mut coefs[ch],
                    );
                }
            }
        } else {
            // Verbatim frames carry full samples and no split extra bits.
            extra_bits = 0;
            for _ in 0..frame_size {
                for ch in 0..channels {
                    channel_samples[ch].push(r.read_signed(sample_size)? as i32);
                }
            }
        }

        // Inverse decorrelation, then re-attach the extra bits.
        if channels == 2 && decorr_weight != 0 {
            for i in 0..frame_size {
                let left = channel_samples[0][i];
                let right = channel_samples[1][i];
                let a = left.wrapping_sub((right.wrapping_mul(decorr_weight)) >> decorr_shift);
                let b = right.wrapping_add(a);
                channel_samples[0][i] = b;
                channel_samples[1][i] = a;
            }
        }
        if extra_bits > 0 {
            for ch in 0..channels {
                for i in 0..frame_size {
                    let core = channel_samples[ch][i];
                    channel_samples[ch][i] = (core << extra_bits) | extra_buf[ch][i] as i32;
                }
            }
        }

        for i in 0..frame_size {
            for ch in 0..channels {
                out.push(channel_samples[ch][i]);
            }
        }
    }
    if !ended {
        return Err("ALAC frame without an end element".to_string());
    }
    Ok(out)
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// ADTS framing for AAC streams
// ---------------------------------------------------------------------------

/// The ADTS frequency index table, from index zero: sample rates in hertz.
const ADTS_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
    8_000, 7_350,
];

/// The AAC object type the suite frames, carried in the profile field minus
/// one. Low-complexity AAC is object type two.
const ADTS_OBJECT_TYPE: u8 = 2;

/// Maps a sample rate to its ADTS frequency index.
fn adts_rate_index(rate: u32) -> Result<u8, String> {
    ADTS_RATES
        .iter()
        .position(|&r| r == rate)
        .map(|index| index as u8)
        .ok_or_else(|| format!("sample rate {} has no ADTS index", rate))
}

/// Renders opaque AAC frame payloads as an ADTS stream, one seven-byte
/// header per frame followed by the frame payload.
pub fn render_adts(frames: &[&[u8]], rate: u32, channels: u16) -> Result<Vec<u8>, String> {
    let index = adts_rate_index(rate)?;
    let mut out = Vec::new();
    for payload in frames {
        let frame_len = 7 + payload.len();
        if frame_len > 0x1FFF {
            return Err("ADTS frame exceeds the thirteen-bit length field".to_string());
        }
        let mut w = BitWriter::new();
        w.write_bits(0xFFF, 12);
        w.write_bits(0, 1); // MPEG-4
        w.write_bits(0, 2); // layer
        w.write_bits(1, 1); // protection absent
        w.write_bits(u64::from(ADTS_OBJECT_TYPE - 1), 2);
        w.write_bits(u64::from(index), 4);
        w.write_bits(0, 1); // private
        w.write_bits(u64::from(channels.min(7)), 3);
        w.write_bits(0, 1); // original copy
        w.write_bits(0, 1); // home
        w.write_bits(0, 1); // copyright identification bit
        w.write_bits(0, 1); // copyright identification start
        w.write_bits(frame_len as u64, 13);
        w.write_bits(0x7FF, 11);
        w.write_bits(0, 2); // raw data blocks
        out.extend_from_slice(&w.finish());
        out.extend_from_slice(payload);
    }
    Ok(out)
}

/// One parsed ADTS frame.
pub struct AdtsFrame {
    pub object_type: u8,
    pub rate: u32,
    pub channels: u16,
    pub payload: Vec<u8>,
}

/// Splits an ADTS stream into frames, validating every header.
pub fn parse_adts(bytes: &[u8]) -> Result<Vec<AdtsFrame>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        if pos + 7 > bytes.len() {
            return Err("truncated ADTS header".to_string());
        }
        let mut r = BitReader::new(&bytes[pos..]);
        if r.read_bits(12)? != 0xFFF {
            return Err("missing ADTS syncword".to_string());
        }
        let _mpeg_id = r.read_bits(1)?;
        let _layer = r.read_bits(2)?;
        let protection_absent = r.read_bits(1)? == 1;
        let profile = r.read_bits(2)? as u8;
        let rate_index = r.read_bits(4)? as usize;
        if rate_index > 12 {
            return Err("reserved ADTS frequency index".to_string());
        }
        let _private = r.read_bits(1)?;
        let channels = r.read_bits(3)? as u16;
        let _original = r.read_bits(1)?;
        let _home = r.read_bits(1)?;
        let _copyright_bit = r.read_bits(1)?;
        let _copyright_start = r.read_bits(1)?;
        let frame_len = r.read_bits(13)? as usize;
        let _fullness = r.read_bits(11)?;
        let _blocks = r.read_bits(2)?;
        let header_len = if protection_absent { 7 } else { 9 };
        if frame_len < header_len || frame_len > bytes.len() - pos {
            return Err("ADTS frame length out of range".to_string());
        }
        out.push(AdtsFrame {
            object_type: profile + 1,
            rate: ADTS_RATES[rate_index],
            channels,
            payload: bytes[pos + header_len..pos + frame_len].to_vec(),
        });
        pos += frame_len;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// MP3 frame headers
// ---------------------------------------------------------------------------

/// Bitrate tables in bits per second, indexed by the four-bit field. Index
/// zero is free-form and index fifteen is reserved.
const MP3_BITRATES_MPEG1: [u32; 16] = [
    0, 32_000, 40_000, 48_000, 56_000, 64_000, 80_000, 96_000, 112_000, 128_000, 160_000,
    192_000, 224_000, 256_000, 320_000, 0,
];
const MP3_BITRATES_MPEG2: [u32; 16] = [
    0, 8_000, 16_000, 24_000, 32_000, 40_000, 48_000, 56_000, 64_000, 80_000, 96_000, 112_000,
    128_000, 144_000, 160_000, 0,
];

/// One parsed MPEG audio frame header.
pub struct Mp3FrameHeader {
    /// One, two or twenty-five, matching the MPEG audio versions.
    pub mpeg_version: u8,
    /// The audio layer, one through three.
    pub layer: u8,
    /// True when the frame carries a two-byte checksum.
    pub protected: bool,
    pub bitrate: u32,
    pub sample_rate: u32,
    pub padded: bool,
    pub channels: u16,
}

/// Parses one MPEG audio frame header from its first four bytes.
pub fn parse_mp3_frame_header(bytes: &[u8]) -> Result<Mp3FrameHeader, String> {
    if bytes.len() < 4 {
        return Err("MP3 frame header too short".to_string());
    }
    let mut r = BitReader::new(bytes);
    if r.read_bits(11)? != 0x7FF {
        return Err("missing MP3 frame sync".to_string());
    }
    let version_bits = r.read_bits(2)? as u8;
    let layer_bits = r.read_bits(2)? as u8;
    let protected = r.read_bits(1)? == 0;
    let bitrate_index = r.read_bits(4)? as usize;
    let rate_index = r.read_bits(2)? as usize;
    let padded = r.read_bits(1)? == 1;
    let _private = r.read_bits(1)?;
    let channel_mode = r.read_bits(2)? as u8;
    let _mode_extension = r.read_bits(2)?;
    let _copyright = r.read_bits(1)?;
    let _original = r.read_bits(1)?;
    let _emphasis = r.read_bits(2)?;

    let mpeg_version = match version_bits {
        0b11 => 1,
        0b10 => 2,
        0b00 => 25,
        _ => return Err("reserved MPEG audio version".to_string()),
    };
    let layer = match layer_bits {
        0b11 => 1,
        0b10 => 2,
        0b01 => 3,
        _ => return Err("reserved MPEG audio layer".to_string()),
    };
    let bitrate = if mpeg_version == 1 {
        MP3_BITRATES_MPEG1[bitrate_index]
    } else {
        MP3_BITRATES_MPEG2[bitrate_index]
    };
    let sample_rate = match (mpeg_version, rate_index) {
        (1, 0) => 44_100,
        (1, 1) => 48_000,
        (1, 2) => 32_000,
        (2, 0) => 22_050,
        (2, 1) => 24_000,
        (2, 2) => 16_000,
        (25, 0) => 11_025,
        (25, 1) => 12_000,
        (25, 2) => 8_000,
        _ => return Err("reserved MP3 sample rate index".to_string()),
    };
    let channels = if channel_mode == 3 { 1 } else { 2 };
    Ok(Mp3FrameHeader {
        mpeg_version,
        layer,
        protected,
        bitrate,
        sample_rate,
        padded,
        channels,
    })
}

/// Computes the byte length of one MP3 frame, including any padding byte.
pub fn mp3_frame_length(header: &Mp3FrameHeader) -> Result<usize, String> {
    if header.bitrate == 0 || header.sample_rate == 0 {
        return Err("free-form or invalid MP3 frame".to_string());
    }
    let bitrate = u64::from(header.bitrate);
    let rate = u64::from(header.sample_rate);
    let padding = usize::from(header.padded);
    let length = match header.layer {
        1 => ((12 * bitrate / rate) as usize) * 4 + padding,
        2 => (144 * bitrate / rate) as usize + padding,
        3 if header.mpeg_version == 1 => (144 * bitrate / rate) as usize + padding,
        3 => (72 * bitrate / rate) as usize + padding,
        _ => return Err("unsupported MP3 layer".to_string()),
    };
    Ok(length)
}


// ---------------------------------------------------------------------------
// Playback metadata
// ---------------------------------------------------------------------------

/// Controls whether captured playback metadata is written into containers.
/// The default is off: a clean capture carries no metadata at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetadataPolicy {
    /// True when containers should carry playback metadata.
    pub enabled: bool,
}

impl MetadataPolicy {
    /// A policy that writes no metadata.
    pub const fn disabled() -> Self {
        Self { enabled: false }
    }

    /// A policy that writes metadata when any is supplied.
    pub const fn enabled() -> Self {
        Self { enabled: true }
    }

    /// Returns the song to write, or none when the policy is off or no song
    /// is supplied.
    pub fn selected<'a>(&self, song: Option<&'a SongMetadata>) -> Option<&'a SongMetadata> {
        if self.enabled {
            song
        } else {
            None
        }
    }
}

impl Default for MetadataPolicy {
    fn default() -> Self {
        Self { enabled: false }
    }
}

/// Playback metadata for one captured recording.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SongMetadata {
    pub title: String,
    pub artist: String,
    pub album: String,
    pub lyrics: Option<String>,
    pub artwork: Option<Artwork>,
}

/// Embedded cover artwork.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Artwork {
    pub mime: String,
    pub width: u32,
    pub height: u32,
    pub bytes: Vec<u8>,
}




// ---------------------------------------------------------------------------
// Public codec entry points used by the batch converter
// ---------------------------------------------------------------------------

/// Encodes interleaved PCM samples as a WAV file.
pub fn encode_wav(format: &StreamFormat, samples: &[i32]) -> Result<Vec<u8>, String> {
    format.validate()?;
    let pcm = pack_samples(format.bit_depth, samples);
    Ok(render_wav(format, &pcm))
}

/// Decodes a WAV file into its stream format and interleaved samples.
pub fn decode_wav(bytes: &[u8]) -> Result<(StreamFormat, Vec<i32>), String> {
    let wav = parse_wav(bytes)?;
    Ok((wav.format, wav.samples))
}

/// Encodes interleaved PCM samples as a FLAC stream.
pub fn encode_flac(format: &StreamFormat, samples: &[i32]) -> Result<Vec<u8>, String> {
    let (streaminfo, frames) = encode_flac_frames(format, samples)?;
    Ok(assemble_flac(&streaminfo, &frames))
}

/// Encodes samples into a FLAC stream that carries the given metadata.
pub fn encode_flac_with_metadata(
    format: &StreamFormat,
    samples: &[i32],
    song: &SongMetadata,
) -> Result<Vec<u8>, String> {
    format.validate()?;
    let carries_metadata = !song.title.is_empty()
        || !song.artist.is_empty()
        || !song.album.is_empty()
        || song.lyrics.is_some()
        || song.artwork.is_some();
    let policy = if carries_metadata {
        MetadataPolicy::enabled()
    } else {
        MetadataPolicy::disabled()
    };
    Ok(render_flac(format, samples, &policy, Some(song)))
}

/// Decodes a FLAC stream into its stream format and interleaved samples.
pub fn decode_flac(bytes: &[u8]) -> Result<(StreamFormat, Vec<i32>), String> {
    let audio = parse_flac(bytes)?;
    if !audio.md5_matches {
        return Err("the FLAC stream does not match the checksum it records".into());
    }
    Ok((audio.format, audio.samples))
}

/// Builds the ALAC configuration cookie for a stream format.
pub fn alac_cookie_for(format: &StreamFormat) -> AlacCookie {
    AlacCookie {
        samples_per_frame: ALAC_FRAME_LENGTH as u32,
        sample_size: format.bit_depth,
        history_mult: ALAC_HISTORY_MULT as u8,
        initial_history: ALAC_INITIAL_HISTORY as u8,
        rice_limit: ALAC_RICE_LIMIT as u8,
        channels: format.channels as u8,
        sample_rate: format.sample_rate,
    }
}

/// Encodes interleaved PCM samples as ALAC packets and the 36-byte magic
/// cookie that describes them.
pub fn encode_alac(
    format: &StreamFormat,
    samples: &[i32],
) -> Result<(Vec<u8>, Vec<Vec<u8>>, usize), String> {
    format.validate()?;
    let channels = usize::from(format.channels);
    if channels == 0 {
        return Err("channel count must be non-zero".into());
    }
    let total_samples = (samples.len() + channels - 1) / channels;
    let cookie = alac_cookie_for(format);
    let max_frame_bytes = alac_max_frame_bytes(
        ALAC_FRAME_LENGTH,
        channels,
        u32::from(format.bit_depth),
    );
    let frames = alac_encode_all(samples, channels, &cookie);
    let avg_bitrate = format
        .sample_rate
        .saturating_mul(u32::from(format.channels))
        .saturating_mul(u32::from(format.bit_depth));
    let cookie_bytes = alac_cookie_bytes(&cookie, max_frame_bytes, avg_bitrate);
    Ok((cookie_bytes, frames, total_samples))
}

/// Parses and validates a 36-byte ALAC configuration cookie.
pub fn parse_alac_cookie_bytes(bytes: &[u8]) -> Result<AlacCookie, String> {
    parse_alac_cookie(bytes)
}

/// Decodes ALAC packets back into interleaved PCM samples, truncating the
/// padded final packet to the declared sample count.
pub fn decode_alac(
    cookie_bytes: &[u8],
    packets: &[Vec<u8>],
    total_samples: usize,
) -> Result<(StreamFormat, Vec<i32>), String> {
    let cookie = parse_alac_cookie_bytes(cookie_bytes)?;
    let format = StreamFormat::new(
        cookie.sample_rate,
        u16::from(cookie.channels),
        cookie.sample_size,
    );
    let mut samples: Vec<i32> = Vec::new();
    for packet in packets {
        let decoded = alac_decode_frame(packet, &cookie)?;
        samples.extend_from_slice(&decoded);
    }
    let keep = total_samples.saturating_mul(usize::from(format.channels));
    samples.truncate(keep);
    Ok((format, samples))
}

/// Wraps raw AAC-LC frames as an ADTS stream.
pub fn encode_aac_adts(
    format: &StreamFormat,
    samples: &[i32],
    bitrate_kbps: u32,
) -> Result<Vec<u8>, String> {
    format.validate()?;
    if !matches!(format.bit_depth, 8 | 12 | 16 | 20 | 24 | 32) {
        return Err(format!("unsupported AAC bit depth {}", format.bit_depth));
    }
    let channels = usize::from(format.channels);
    if samples.len() % channels != 0 {
        return Err("PCM sample count is not a whole number of frames".into());
    }
    let shift = i32::from(format.bit_depth) - 1;
    let pcm16: Vec<i16> = samples
        .iter()
        .map(|&s| {
            let scaled = if shift == 15 {
                s
            } else if shift <= 15 {
                s << (15 - shift)
            } else {
                s >> (shift - 15)
            };
            scaled.clamp(i16::MIN as i32, i16::MAX as i32) as i16
        })
        .collect();
    let encoder = crate::media_pipeline::aac::AacEncoder::new(
        format.sample_rate,
        format.channels,
        bitrate_kbps,
    );
    let mut stream = crate::media_pipeline::aac::AacPcmStream::new(encoder);
    let mut frames = stream.push(&pcm16);
    frames.extend(stream.finish());
    let raw: Vec<Vec<u8>> = frames.into_iter().map(|frame| frame.data).collect();
    let slices: Vec<&[u8]> = raw.iter().map(Vec::as_slice).collect();
    render_adts(&slices, format.sample_rate, format.channels)
}

/// Decodes an ADTS AAC stream into interleaved 16-bit PCM samples.
pub fn decode_aac_adts(bytes: &[u8]) -> Result<(StreamFormat, Vec<i32>), String> {
    let frames = parse_adts(bytes)?;
    if frames.is_empty() {
        return Err("ADTS stream carries no frames".into());
    }
    if frames[0].object_type != ADTS_OBJECT_TYPE {
        return Err(format!(
            "only AAC-LC audio is decodable, not object type {}",
            frames[0].object_type
        ));
    }
    let rate = frames[0].rate;
    let channels = frames[0].channels;
    let payloads: Vec<Vec<u8>> = frames.into_iter().map(|frame| frame.payload).collect();
    let decoded = crate::media_pipeline::aac_lc::decode_audio(&payloads, usize::from(channels))?;
    let samples: Vec<i32> = decoded
        .into_iter()
        .map(|value| (f64::clamp(value as f64, -1.0, 1.0) * 32767.0).round() as i32)
        .collect();
    Ok((StreamFormat::new(rate, channels, 16), samples))
}

/// Encodes interleaved PCM samples as an MPEG-1 Layer III elementary stream.
pub fn encode_mp3(format: &StreamFormat, samples: &[i32]) -> Result<Vec<u8>, String> {
    format.validate()?;
    let channels = usize::from(format.channels);
    if channels == 0 || samples.len() % channels != 0 {
        return Err("PCM sample count is not a whole number of frames".into());
    }
    let scale = 1.0f32 / (i64::from(1) << (i32::from(format.bit_depth) - 1)) as f32;
    let input: Vec<f32> = samples
        .iter()
        .map(|&sample| (sample as f32 * scale).clamp(-1.0, 1.0))
        .collect();
    mp3_encode::encode(&input, format.sample_rate, format.channels)
}

/// Resamples interleaved PCM to a new sample rate with linear interpolation,
/// preserving every channel.
pub fn resample(format: &StreamFormat, samples: &[i32], target_rate: u32) -> Vec<i32> {
    let channels = usize::from(format.channels).max(1);
    if target_rate == format.sample_rate || samples.is_empty() || format.sample_rate == 0 {
        return samples.to_vec();
    }
    let src_frames = samples.len() / channels;
    let dst_frames = (((src_frames as u64) * u64::from(target_rate))
        + u64::from(format.sample_rate) / 2)
        / u64::from(format.sample_rate);
    let dst_frames = dst_frames as usize;
    let mut out = vec![0i32; dst_frames * channels];
    let scale = u64::from(format.sample_rate);
    for i in 0..dst_frames {
        let pos16 = (i as u64).wrapping_mul(scale).wrapping_mul(16) / u64::from(target_rate);
        let src = (pos16 / 16) as usize;
        let frac = (pos16 % 16) as i32;
        let src_next = (src + 1).min(src_frames - 1);
        for ch in 0..channels {
            let a = samples[src * channels + ch];
            let b = samples[src_next * channels + ch];
            out[i * channels + ch] = a + ((b - a) * frac >> 4);
        }
    }
    out
}


/// Encodes interleaved PCM samples as FLAC frames plus the 34-byte STREAMINFO
/// payload that describes them.
pub fn encode_flac_frames(
    format: &StreamFormat,
    samples: &[i32],
) -> Result<(Vec<u8>, Vec<Vec<u8>>), String> {
    format.validate()?;
    let channels = usize::from(format.channels);
    if channels == 0 {
        return Err("channel count must be non-zero".into());
    }
    let block_size = FLAC_BLOCK_SIZE;
    let pcm_bytes = pack_samples(format.bit_depth, samples);
    let digest = md5_digest(&pcm_bytes);
    let mut info = BitWriter::new();
    let total_frames = samples.len() / channels.max(1);
    let smallest = if total_frames == 0 || total_frames % block_size == 0 {
        block_size
    } else {
        total_frames % block_size
    };
    info.write_bits(smallest as u64, 16);
    info.write_bits(FLAC_BLOCK_SIZE as u64, 16);
    info.write_bits(0, 24);
    info.write_bits(0, 24);
    info.write_bits(format.sample_rate as u64, 20);
    info.write_bits((format.channels as u64) - 1, 3);
    info.write_bits((format.bit_depth as u64) - 1, 5);
    let total_samples = (samples.len() / channels.max(1)) as u64;
    info.write_bits(total_samples, 36);
    for &b in &digest {
        info.write_bits(u64::from(b), 8);
    }
    let streaminfo = info.finish();
    let rate_indicator = flac_rate_indicator(format.sample_rate);
    let block_indicator = flac_block_size_indicator(block_size).ok_or("standard FLAC block size")?;
    let depth_indicator = flac_bit_depth_indicator(format.bit_depth)?;
    let channel_bits: u8 = (format.channels as u8).saturating_sub(1).min(7);
    let mut frames: Vec<Vec<u8>> = Vec::new();
    let mut frame_index = 0u64;
    let mut frame_no = 0usize;
    while frame_no * block_size * channels < samples.len() {
        let base = frame_no * block_size * channels;
        // The last frame holds what is left of the sound, and states its own
        // block size so no silence is added to the file.
        let written = frame_no * block_size;
        let remaining = (samples.len() / channels).saturating_sub(written);
        let this_block = remaining.min(block_size);
        let (frame_indicator, extra_block) = if this_block == block_size {
            (block_indicator, None)
        } else if this_block <= 256 {
            (0b0110, Some(this_block as u64 - 1))
        } else {
            (0b0111, Some(this_block as u64 - 1))
        };
        let mut frame = BitWriter::new();
        frame.write_bits(0b111111111111100, 15);
        frame.write_bits(0, 1);
        frame.write_bits(u64::from(frame_indicator), 4);
        match rate_indicator {
            Some(r) => frame.write_bits(u64::from(r), 4),
            None => frame.write_bits(0b1101, 4),
        }
        frame.write_bits(u64::from(channel_bits), 4);
        frame.write_bits(u64::from(depth_indicator), 3);
        frame.write_bits(0, 1);
        write_coded_number(&mut frame, frame_index);
        match (frame_indicator, extra_block) {
            (0b0110, Some(extra)) => frame.write_bits(extra, 8),
            (0b0111, Some(extra)) => frame.write_bits(extra, 16),
            _ => {}
        }
        if rate_indicator.is_none() {
            frame.write_bits(format.sample_rate as u64, 16);
        }
        frame.align();
        let header = frame.finish();
        let header_crc = crc8(&header);
        let mut body = BitWriter::new();
        for ch in 0..channels {
            let sub: Vec<i32> = samples[base + ch..]
                .iter()
                .step_by(channels)
                .take(this_block)
                .copied()
                .collect();
            write_flac_subframe(&mut body, &sub, format.bit_depth, this_block);
        }
        body.align();
        let body_bytes = body.finish();
        let mut full = header;
        full.push(header_crc);
        full.extend_from_slice(&body_bytes);
        let footer = crc16(&full, 0);
        full.extend_from_slice(&footer.to_be_bytes());
        frames.push(full);
        frame_index += 1;
        frame_no += 1;
    }
    Ok((streaminfo, frames))
}

/// Reassembles a FLAC stream from its STREAMINFO payload and frame packets.
pub fn assemble_flac(streaminfo: &[u8], frames: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"fLaC");
    out.push(0x80);
    out.extend_from_slice(&[0, 0, streaminfo.len() as u8]);
    out.extend_from_slice(streaminfo);
    for frame in frames {
        out.extend_from_slice(frame);
    }
    out
}

/// Encodes interleaved PCM samples as raw AAC-LC packets and the 2-byte
/// AudioSpecificConfig.
pub fn encode_aac_packets(
    format: &StreamFormat,
    samples: &[i32],
    bitrate_kbps: u32,
) -> Result<(Vec<Vec<u8>>, [u8; 2], u32), String> {
    format.validate()?;
    let channels = usize::from(format.channels);
    if channels == 0 || samples.len() % channels != 0 {
        return Err("PCM sample count is not a whole number of frames".into());
    }
    let shift = i32::from(format.bit_depth) - 1;
    let pcm16: Vec<i16> = samples
        .iter()
        .map(|&s| {
            let scaled = if shift == 15 {
                s
            } else if shift <= 15 {
                s << (15 - shift)
            } else {
                s >> (shift - 15)
            };
            scaled.clamp(i16::MIN as i32, i16::MAX as i32) as i16
        })
        .collect();
    let rate = if format.sample_rate == 0 { 48_000 } else { format.sample_rate };
    let encoder = crate::media_pipeline::aac::AacEncoder::new(
        rate,
        format.channels,
        if bitrate_kbps == 0 { 128 } else { bitrate_kbps },
    );
    let asc = encoder.audio_specific_config();
    let mut stream = crate::media_pipeline::aac::AacPcmStream::new(encoder);
    let mut frames = stream.push(&pcm16);
    frames.extend(stream.finish());
    let packets = frames.into_iter().map(|frame| frame.data).collect();
    Ok((packets, asc, 1024))
}

/// Decodes raw AAC-LC packets (as carried in MP4) to interleaved 16-bit PCM.
pub fn decode_aac_packets(
    packets: &[Vec<u8>],
    channels: u16,
    sample_rate: u32,
) -> Result<(StreamFormat, Vec<i32>), String> {
    let decoded = crate::media_pipeline::decode_audio(packets, usize::from(channels.max(1)))?;
    let samples: Vec<i32> = decoded
        .into_iter()
        .map(|value| (f64::clamp(value as f64, -1.0, 1.0) * 32767.0).round() as i32)
        .collect();
    Ok((
        StreamFormat::new(sample_rate.max(1), channels.max(1), 16),
        samples,
    ))
}

/// Splits an MP3 byte stream into complete frames, skipping any ID3v2 tag.
pub fn split_mp3_frames(bytes: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    let mut pos = 0usize;
    if bytes.len() >= 10 && &bytes[..3] == b"ID3" {
        let size = (u32::from(bytes[6] & 0x7F) << 21)
            | (u32::from(bytes[7] & 0x7F) << 14)
            | (u32::from(bytes[8] & 0x7F) << 7)
            | u32::from(bytes[9] & 0x7F);
        pos = 10usize.saturating_add(size as usize);
    }
    let mut frames = Vec::new();
    while pos + 4 <= bytes.len() {
        if bytes[pos] != 0xFF || (bytes[pos + 1] & 0xE0) != 0xE0 {
            pos += 1;
            continue;
        }
        let header = parse_mp3_frame_header(&bytes[pos..])?;
        let length = mp3_frame_length(&header)?;
        if pos + length > bytes.len() {
            break;
        }
        frames.push(bytes[pos..pos + length].to_vec());
        pos += length;
    }
    if frames.is_empty() {
        return Err("the MP3 stream carries no complete frames".into());
    }
    Ok(frames)
}

struct Mp3Bits<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> Mp3Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit: 0 }
    }
    fn read(&mut self, count: usize) -> Result<u32, String> {
        if self.bit + count > self.data.len().saturating_mul(8) {
            return Err("MP3 side information ends early".into());
        }
        let mut value = 0u32;
        for _ in 0..count {
            let byte = self.data[self.bit / 8];
            value = (value << 1) | u32::from((byte >> (7 - self.bit % 8)) & 1);
            self.bit += 1;
        }
        Ok(value)
    }
}

#[derive(Clone, Copy)]
struct Mp3Granule {
    length: u32,
    big_values: u32,
    gain: u32,
}

fn mp3_huffman() -> &'static std::collections::HashMap<(u8, u32), (i8, i8)> {
    static TABLE: std::sync::OnceLock<std::collections::HashMap<(u8, u32), (i8, i8)>> =
        std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut map = std::collections::HashMap::with_capacity(256);
        for index in 0..256 {
            map.insert(
                (
                    mp3_encode::HUFFMAN_LENGTHS[index],
                    u32::from(mp3_encode::HUFFMAN_CODES[index]),
                ),
                ((index / 16) as i8, (index % 16) as i8),
            );
        }
        map
    })
}

fn decode_mp3_pair(bits: &mut Mp3Bits) -> Result<(i8, i8), String> {
    let table = mp3_huffman();
    let mut code = 0u32;
    for length in 1..=19u8 {
        code = (code << 1) | bits.read(1)?;
        if let Some(&(x, y)) = table.get(&(length, code)) {
            return Ok((x, y));
        }
    }
    Err("invalid MP3 Huffman codeword".into())
}

struct Mp3Synthesis {
    ring: Vec<f64>,
    offset: usize,
}

fn mp3_synth_window() -> &'static [f64; 512] {
    static WINDOW: std::sync::OnceLock<[f64; 512]> = std::sync::OnceLock::new();
    WINDOW.get_or_init(|| {
        const SCALE: f64 = 1.0 / 2_097_152.0;
        let mut window = [0.0f64; 512];
        for i in 0..=256usize {
            let half = (mp3_encode::ANALYSIS_WINDOW[i] / SCALE).round() * SCALE;
            window[i] = half;
            let mirrored = if i & 63 != 0 { -half } else { half };
            if i != 0 {
                window[512 - i] = mirrored;
            }
        }
        window
    })
}

fn mp3_dct32_matrix() -> &'static [[f64; 32]; 32] {
    static MATRIX: std::sync::OnceLock<[[f64; 32]; 32]> = std::sync::OnceLock::new();
    MATRIX.get_or_init(|| {
        let mut matrix = [[0.0f64; 32]; 32];
        for (i, row) in matrix.iter_mut().enumerate() {
            for (k, value) in row.iter_mut().enumerate() {
                *value = (std::f64::consts::PI * i as f64 * (2 * k + 1) as f64 / 64.0).cos();
            }
        }
        matrix
    })
}

impl Mp3Synthesis {
    fn new() -> Self {
        Self {
            ring: vec![0.0f64; 1024],
            offset: 0,
        }
    }

    fn process(&mut self, subband: &[f64; 32], out: &mut [f64; 32]) {
        let matrix = mp3_dct32_matrix();
        let window = mp3_synth_window();
        let base = self.offset;
        let mut v = [0.0f64; 32];
        for (row, value) in v.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (k, &s) in subband.iter().enumerate() {
                sum += matrix[row][k] * s;
            }
            *value = sum;
        }
        self.ring[base..base + 32].copy_from_slice(&v);
        self.ring[base + 512..base + 544].copy_from_slice(&v);
        let sample = |index: usize| self.ring[base + index];
        let mut sum = 0.0;
        for k in 0..8 {
            sum += window[64 * k] * sample(16 + 64 * k);
            sum -= window[32 + 64 * k] * sample(48 + 64 * k);
        }
        out[0] = sum * 32.0;
        for j in 1..16usize {
            let mut sum1 = 0.0;
            let mut sum2 = 0.0;
            for k in 0..8 {
                let tmp = sample(16 + j + 64 * k);
                sum1 += window[j + 64 * k] * tmp;
                sum2 -= window[32 - j + 64 * k] * tmp;
                let tmp = sample(48 - j + 64 * k);
                sum1 -= window[32 + j + 64 * k] * tmp;
                sum2 -= window[64 - j + 64 * k] * tmp;
            }
            out[j] = sum1 * 32.0;
            out[32 - j] = sum2 * 32.0;
        }
        let mut center = 0.0;
        for k in 0..8 {
            center -= window[48 + 64 * k] * sample(32 + 64 * k);
        }
        out[16] = center * 32.0;
        self.offset = (self.offset.wrapping_sub(32)) & 511;
    }
}

fn mp3_imdct_kernel() -> &'static [[f64; 36]; 18] {
    static KERNEL: std::sync::OnceLock<[[f64; 36]; 18]> = std::sync::OnceLock::new();
    KERNEL.get_or_init(|| {
        let mut kernel = [[0.0f64; 36]; 18];
        for line in 0..18 {
            for slot in 0..36 {
                kernel[line][slot] = (std::f64::consts::PI / 18.0
                    * (slot as f64 + 9.5)
                    * (line as f64 + 0.5))
                    .cos()
                    * (2.0 / 18.0)
                    * (std::f64::consts::PI / 36.0 * (slot as f64 + 0.5)).sin();
            }
        }
        kernel
    })
}

/// Decodes an MPEG-1 Layer III stream of long blocks into interleaved PCM.
pub fn decode_mp3(bytes: &[u8]) -> Result<(StreamFormat, Vec<i32>), String> {
    let frames = split_mp3_frames(bytes)?;
    let first = parse_mp3_frame_header(&frames[0])?;
    if first.mpeg_version != 1 || first.layer != 3 {
        return Err("MP3 decoding requires MPEG-1 Layer III".into());
    }
    let channels = usize::from(first.channels);
    let rate = first.sample_rate;
    let kernel = mp3_imdct_kernel();
    let mut overlap = vec![[[0.0f64; 18]; 32]; channels];
    let mut synthesis: Vec<Mp3Synthesis> = (0..channels).map(|_| Mp3Synthesis::new()).collect();
    let mut decoded: Vec<Vec<f64>> = vec![Vec::new(); channels];
    const ALIAS: [f64; 8] = [-0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037];
    for frame in &frames {
        let header = parse_mp3_frame_header(frame)?;
        if header.sample_rate != rate || usize::from(header.channels) != channels {
            return Err("MP3 stream changes format between frames".into());
        }
        let protected = usize::from(header.protected) * 2;
        let side_size = if channels == 1 { 17 } else { 32 };
        let side = &frame[4 + protected..4 + protected + side_size];
        let mut bits = Mp3Bits::new(side);
        let main_begin = bits.read(9)?;
        if main_begin != 0 {
            return Err("MP3 bit reservoir is not supported".into());
        }
        let _private = bits.read(if channels == 1 { 5 } else { 3 })?;
        for _ in 0..channels {
            bits.read(4)?;
        }
        let mut granules = vec![Mp3Granule {
            length: 0,
            big_values: 0,
            gain: 0,
        }; 2 * channels];
        for granule in granules.iter_mut() {
            let length = bits.read(12)?;
            let big_values = bits.read(9)?;
            let gain = bits.read(8)?;
            let scalefac_compress = bits.read(4)?;
            let window_switching = bits.read(1)?;
            if window_switching != 0 {
                return Err("MP3 short or switched blocks are not supported".into());
            }
            let mut tables = [0u32; 3];
            for table in tables.iter_mut() {
                *table = bits.read(5)?;
            }
            let _region0 = bits.read(4)?;
            let _region1 = bits.read(3)?;
            let preflag = bits.read(1)?;
            let scalefac_scale = bits.read(1)?;
            let count1 = bits.read(1)?;
            if scalefac_compress != 0 || preflag != 0 || scalefac_scale != 0 || count1 != 0 {
                return Err("MP3 scalefactors and count1 tables are not supported".into());
            }
            if tables.iter().any(|&table| table != 15) {
                return Err("MP3 Huffman table is not supported".into());
            }
            *granule = Mp3Granule {
                length,
                big_values,
                gain,
            };
        }
        let mut main = Mp3Bits::new(&frame[4 + protected + side_size..]);
        for granule_index in 0..2 {
            let mut slots = vec![[0.0f64; 32]; 18];
            for ch in 0..channels {
                let info = granules[granule_index * channels + ch];
                let start = main.bit;
                let end = start + info.length as usize;
                let unit = 2.0f64.powf((info.gain as f64 - 210.0) / 4.0);
                let mut spectral = [0.0f64; 576];
                for pair in 0..info.big_values as usize {
                    if 2 * pair + 1 >= 576 {
                        return Err("MP3 big_values exceeds coefficient table".into());
                    }
                    let (x, y) = decode_mp3_pair(&mut main)?;
                    let x = if x != 0 && main.read(1)? != 0 {
                        -i32::from(x)
                    } else {
                        i32::from(x)
                    };
                    let y = if y != 0 && main.read(1)? != 0 {
                        -i32::from(y)
                    } else {
                        i32::from(y)
                    };
                    spectral[2 * pair] = if x == 0 {
                        0.0
                    } else {
                        (x.abs() as f64).powf(4.0 / 3.0).copysign(x as f64) * unit
                    };
                    spectral[2 * pair + 1] = if y == 0 {
                        0.0
                    } else {
                        (y.abs() as f64).powf(4.0 / 3.0).copysign(y as f64) * unit
                    };
                }
                if main.bit != end {
                    return Err("MP3 count1 region is not supported".into());
                }
                for band in 1..32 {
                    for (i, &coefficient) in ALIAS.iter().enumerate() {
                        let cs = 1.0 / (1.0 + coefficient * coefficient).sqrt();
                        let ca = coefficient * cs;
                        let upper = band * 18 - i - 1;
                        let lower = band * 18 + i;
                        let a = spectral[upper];
                        let b = spectral[lower];
                        spectral[upper] = cs * a - ca * b;
                        spectral[lower] = ca * a + cs * b;
                    }
                }
                for band in 0..32 {
                    let mut block = [0.0f64; 36];
                    for slot in 0..36 {
                        let mut sum = 0.0;
                        for (line, &value) in spectral[band * 18..band * 18 + 18]
                            .iter()
                            .enumerate()
                        {
                            sum += value * kernel[line][slot];
                        }
                        block[slot] = sum;
                    }
                    for slot in 0..18 {
                        slots[slot][band] = block[slot] + overlap[ch][band][slot];
                        overlap[ch][band][slot] = block[18 + slot];
                    }
                }
            }
            for slot in &slots {
                for ch in 0..channels {
                    let mut pcm = [0.0f64; 32];
                    synthesis[ch].process(slot, &mut pcm);
                    decoded[ch].extend_from_slice(&pcm);
                }
            }
        }
    }
    let frames_out = decoded.first().map_or(0, Vec::len);
    let mut samples = Vec::with_capacity(frames_out * channels);
    for frame in 0..frames_out {
        for ch in 0..channels {
            samples.push((decoded[ch][frame].clamp(-1.0, 1.0) * 32767.0).round() as i32);
        }
    }
    Ok((StreamFormat::new(rate, first.channels, 16), samples))
}

/// Encodes interleaved PCM samples as MP3 packets and their samples-per-packet.
pub fn encode_mp3_frames(
    format: &StreamFormat,
    samples: &[i32],
) -> Result<(Vec<Vec<u8>>, usize), String> {
    let bytes = encode_mp3(format, samples)?;
    let frames = split_mp3_frames(&bytes)?;
    Ok((frames, 1152))
}

mod mp3_encode {

use std::f64::consts::PI;

struct Bits {
    bytes: Vec<u8>,
    used: usize,
}

impl Bits {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            used: 0,
        }
    }
    fn put(&mut self, value: u32, count: usize) {
        for bit in (0..count).rev() {
            if self.used % 8 == 0 {
                self.bytes.push(0);
            }
            if (value >> bit) & 1 != 0 {
                let last = self.bytes.len() - 1;
                self.bytes[last] |= 1 << (7 - self.used % 8);
            }
            self.used += 1;
        }
    }
    fn len(&self) -> usize {
        self.used
    }
}

const RATES: [u32; 3] = [44_100, 48_000, 32_000];

fn nearest_rate(rate: u32) -> Result<(u32, u32), String> {
    if rate == 0 {
        return Err("audio sample rate must be positive".into());
    }
    let (index, &target) = RATES
        .iter()
        .enumerate()
        .min_by_key(|(_, candidate)| rate.abs_diff(**candidate))
        .unwrap();
    Ok((target, index as u32))
}

fn pcm_at(
    input: &[f32],
    rate: u32,
    channels: usize,
    out_rate: u32,
    index: usize,
    channel: usize,
) -> f64 {
    let position = index as f64 * rate as f64 / out_rate as f64;
    let base = position.floor() as usize;
    let frac = position - base as f64;
    let sample = |n: usize| -> f64 {
        input
            .get(n.saturating_mul(channels).saturating_add(channel))
            .copied()
            .unwrap_or(0.0)
            .clamp(-1.0, 1.0) as f64
    };
    sample(base) * (1.0 - frac) + sample(base.saturating_add(1)) * frac
}

fn spectrum(
    input: &[f32],
    rate: u32,
    channels: usize,
    out_rate: u32,
    granule: usize,
    ch: usize,
) -> [f64; 576] {
    let mut sub = [[0.0f64; 32]; 36];
    for slot in 0..36 {
        let latest = granule as isize * 576 + (slot as isize - 18) * 32 + 31;
        let mut folded = [0.0; 64];
        for (n, &coefficient) in ANALYSIS_WINDOW.iter().enumerate() {
            let pos = latest - n as isize;
            if pos >= 0 {
                folded[n % 64] +=
                    coefficient * pcm_at(input, rate, channels, out_rate, pos as usize, ch);
            }
        }
        for band in 0..32 {
            let mut sum = 0.0;
            for (k, &value) in folded.iter().enumerate() {
                sum += value * ((2 * band + 1) as f64 * (k as f64 - 16.0) * PI / 64.0).cos();
            }
            sub[slot][band] = sum;
        }
    }
    let mut result = [0.0; 576];
    for band in 0..32 {
        for line in 0..18 {
            let mut sum = 0.0;
            for slot in 0..36 {
                let window = (PI / 36.0 * (slot as f64 + 0.5)).sin();
                sum += sub[slot][band]
                    * window
                    * (PI / 18.0 * (slot as f64 + 9.5) * (line as f64 + 0.5)).cos();
            }
            result[band * 18 + line] = sum;
        }
    }
    // Undo the decoder's adjacent-band alias butterflies before quantization.
    const ALIAS: [f64; 8] = [
        -0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037,
    ];
    for band in 1..32 {
        for (i, &c) in ALIAS.iter().enumerate() {
            let cs = 1.0 / (1.0 + c * c).sqrt();
            let ca = c * cs;
            let upper = band * 18 - i - 1;
            let lower = band * 18 + i;
            let a = result[upper];
            let b = result[lower];
            result[upper] = cs * a + ca * b;
            result[lower] = -ca * a + cs * b;
        }
    }
    result
}

fn granule_bits(spectral: &[f64; 576], budget: usize) -> Result<(Bits, u32), String> {
    let peak = spectral.iter().fold(0.0f64, |p, &v| p.max(v.abs()));
    let initial_gain = if peak > 0.0 {
        (210.0 + 4.0 * (peak / 15.0f64.powf(4.0 / 3.0)).log2())
            .ceil()
            .clamp(0.0, 255.0) as u32
    } else {
        210
    };
    for gain in initial_gain..=255 {
        let unit = 2.0f64.powf((gain as f64 - 210.0) / 4.0);
        let mut q = [0i8; 576];
        for (i, &v) in spectral.iter().enumerate() {
            let estimate = (v.abs() / unit).powf(0.75);
            let magnitude = if estimate < 0.8 {
                0.0
            } else {
                estimate.round()
            };
            q[i] = if v < 0.0 {
                -(magnitude.min(15.0) as i8)
            } else {
                magnitude.min(15.0) as i8
            };
        }
        let last = q.iter().rposition(|&x| x != 0).map_or(0, |i| (i + 2) / 2);
        let mut bits = Bits::new();
        for pair in 0..last {
            let x = q[2 * pair];
            let y = q[2 * pair + 1];
            let index = x.unsigned_abs() as usize * 16 + y.unsigned_abs() as usize;
            bits.put(HUFFMAN_CODES[index] as u32, HUFFMAN_LENGTHS[index] as usize);
            if x != 0 {
                bits.put(u32::from(x < 0), 1);
            }
            if y != 0 {
                bits.put(u32::from(y < 0), 1);
            }
        }
        if bits.len() <= budget.min(4095) {
            return Ok((bits, (last as u32) | (gain << 16)));
        }
    }
    Err("MP3 granule exceeds bit budget".into())
}

pub(super) fn encode(samples: &[f32], rate: u32, channels: u16) -> Result<Vec<u8>, String> {
    if channels != 1 && channels != 2 {
        return Err("MP3 supports mono or stereo input".into());
    }
    if samples.is_empty() {
        return Err("cannot encode empty audio".into());
    }
    if !samples.len().is_multiple_of(channels as usize) {
        return Err("incomplete audio frame".into());
    }
    if samples.iter().any(|x| !x.is_finite()) {
        return Err("non-finite audio sample".into());
    }
    let (out_rate, rate_index) = nearest_rate(rate)?;
    let channel_count = channels as usize;
    let input_frames = samples.len() / channel_count;
    let output_frames_u128 = (input_frames as u128)
        .checked_mul(out_rate as u128)
        .and_then(|n| n.checked_add(rate as u128 - 1))
        .ok_or("audio sample count overflow")?
        / rate as u128;
    let output_frames = usize::try_from(output_frames_u128)
        .map_err(|_| "audio sample count exceeds platform limit")?;
    let frames = output_frames.div_ceil(1152);
    let largest_frame = (144_000u32 * 320).div_ceil(out_rate) as usize;
    frames
        .checked_mul(largest_frame)
        .ok_or("MP3 output size exceeds platform limit")?;
    let mut output = Vec::new();
    let mut padding_acc = 0u32;
    for frame in 0..frames {
        padding_acc += 144_000 * 320 % out_rate;
        let pad = u32::from(padding_acc >= out_rate);
        if pad != 0 {
            padding_acc -= out_rate;
        }
        let frame_size = (144_000 * 320 / out_rate + pad) as usize;
        let next_len = output
            .len()
            .checked_add(frame_size)
            .ok_or("MP3 output size overflow")?;
        output
            .try_reserve(frame_size)
            .map_err(|_| "insufficient memory for MP3 output")?;
        let side_size = if channel_count == 1 { 17 } else { 32 };
        let capacity = frame_size - 4 - side_size;
        let mut data = Bits::new();
        let mut info = [(0u32, 0u32); 4];
        for gr in 0..2 {
            for ch in 0..channel_count {
                let spec = spectrum(samples, rate, channel_count, out_rate, frame * 2 + gr, ch);
                let (bits, fields) = granule_bits(
                    &spec,
                    (capacity * 8 / (2 * channel_count)).saturating_sub(8),
                )?;
                if bits.len() > 4095 {
                    return Err("MP3 granule exceeds bit limit".into());
                }
                info[gr * channel_count + ch] = (bits.len() as u32, fields);
                for i in 0..bits.len() {
                    data.put(u32::from(bits.bytes[i / 8] & (1 << (7 - i % 8)) != 0), 1);
                }
            }
        }
        if data.bytes.len() > capacity {
            return Err("MP3 frame exceeds bitrate capacity".into());
        }
        let mut side = Bits::new();
        side.put(0, 9); // No bit reservoir: each frame stands alone.
        side.put(0, if channel_count == 1 { 5 } else { 3 });
        for _ in 0..channel_count {
            side.put(0, 4);
        } // scfsi
        for gr in 0..2 {
            for ch in 0..channel_count {
                let (length, fields) = info[gr * channel_count + ch];
                side.put(length, 12);
                side.put(fields & 0xffff, 9); // big_values
                side.put(fields >> 16, 8); // global_gain
                side.put(0, 4); // scalefac_compress
                side.put(0, 1); // long window
                for _ in 0..3 {
                    side.put(15, 5);
                } // Huffman table 15
                side.put(7, 4); // region0_count
                side.put(5, 3); // region1_count
                side.put(0, 1); // preflag
                side.put(0, 1); // scalefac_scale
                side.put(0, 1); // count1table_select
            }
        }
        debug_assert_eq!(side.bytes.len(), side_size);
        let mut header = Bits::new();
        header.put(0x7ff, 11);
        header.put(3, 2); // MPEG-1
        header.put(1, 2); // Layer III
        header.put(1, 1); // no CRC
        header.put(14, 4); // 320 kbit/s
        header.put(rate_index, 2);
        header.put(pad, 1);
        header.put(0, 1);
        header.put(if channel_count == 1 { 3 } else { 0 }, 2);
        header.put(0, 6);
        output.extend_from_slice(&header.bytes);
        output.extend_from_slice(&side.bytes);
        output.extend_from_slice(&data.bytes);
        output.resize(next_len, 0);
    }
    Ok(output)
}

// Standard MPEG analysis prototype window (ISO/IEC 11172-3, Annex C).
pub(super) const ANALYSIS_WINDOW: [f64; 512] = [
    0.000000000,
    -0.000000477,
    -0.000000477,
    -0.000000477,
    -0.000000477,
    -0.000000477,
    -0.000000477,
    -0.000000954,
    -0.000000954,
    -0.000000954,
    -0.000000954,
    -0.000001431,
    -0.000001431,
    -0.000001907,
    -0.000001907,
    -0.000002384,
    -0.000002384,
    -0.000002861,
    -0.000003338,
    -0.000003338,
    -0.000003815,
    -0.000004292,
    -0.000004768,
    -0.000005245,
    -0.000006199,
    -0.000006676,
    -0.000007629,
    -0.000008106,
    -0.000009060,
    -0.000010014,
    -0.000011444,
    -0.000012398,
    -0.000013828,
    -0.000014782,
    -0.000016689,
    -0.000018120,
    -0.000019550,
    -0.000021458,
    -0.000023365,
    -0.000025272,
    -0.000027657,
    -0.000030041,
    -0.000032425,
    -0.000034809,
    -0.000037670,
    -0.000040531,
    -0.000043392,
    -0.000046253,
    -0.000049591,
    -0.000052929,
    -0.000055790,
    -0.000059605,
    -0.000062943,
    -0.000066280,
    -0.000070095,
    -0.000073433,
    -0.000076771,
    -0.000080585,
    -0.000083923,
    -0.000087261,
    -0.000090599,
    -0.000093460,
    -0.000096321,
    -0.000099182,
    0.000101566,
    0.000103951,
    0.000105858,
    0.000107288,
    0.000108242,
    0.000108719,
    0.000108719,
    0.000108242,
    0.000106812,
    0.000105381,
    0.000102520,
    0.000099182,
    0.000095367,
    0.000090122,
    0.000084400,
    0.000077724,
    0.000069618,
    0.000060558,
    0.000050545,
    0.000039577,
    0.000027180,
    0.000013828,
    -0.000000954,
    -0.000017166,
    -0.000034332,
    -0.000052929,
    -0.000072956,
    -0.000093937,
    -0.000116348,
    -0.000140190,
    -0.000165462,
    -0.000191212,
    -0.000218868,
    -0.000247478,
    -0.000277042,
    -0.000307560,
    -0.000339031,
    -0.000371456,
    -0.000404358,
    -0.000438213,
    -0.000472546,
    -0.000507355,
    -0.000542164,
    -0.000576973,
    -0.000611782,
    -0.000646591,
    -0.000680923,
    -0.000714302,
    -0.000747204,
    -0.000779152,
    -0.000809669,
    -0.000838757,
    -0.000866413,
    -0.000891685,
    -0.000915051,
    -0.000935555,
    -0.000954151,
    -0.000968933,
    -0.000980854,
    -0.000989437,
    -0.000994205,
    -0.000995159,
    -0.000991821,
    -0.000983715,
    0.000971317,
    0.000953674,
    0.000930786,
    0.000902653,
    0.000868797,
    0.000829220,
    0.000783920,
    0.000731945,
    0.000674248,
    0.000610352,
    0.000539303,
    0.000462532,
    0.000378609,
    0.000288486,
    0.000191689,
    0.000088215,
    -0.000021458,
    -0.000137329,
    -0.000259876,
    -0.000388145,
    -0.000522137,
    -0.000661850,
    -0.000806808,
    -0.000956535,
    -0.001111031,
    -0.001269817,
    -0.001432419,
    -0.001597881,
    -0.001766682,
    -0.001937389,
    -0.002110004,
    -0.002283096,
    -0.002457142,
    -0.002630711,
    -0.002803326,
    -0.002974033,
    -0.003141880,
    -0.003306866,
    -0.003467083,
    -0.003622532,
    -0.003771782,
    -0.003914356,
    -0.004048824,
    -0.004174709,
    -0.004290581,
    -0.004395962,
    -0.004489899,
    -0.004570484,
    -0.004638195,
    -0.004691124,
    -0.004728317,
    -0.004748821,
    -0.004752159,
    -0.004737377,
    -0.004703045,
    -0.004649162,
    -0.004573822,
    -0.004477024,
    -0.004357815,
    -0.004215240,
    -0.004049301,
    -0.003858566,
    -0.003643036,
    -0.003401756,
    0.003134727,
    0.002841473,
    0.002521515,
    0.002174854,
    0.001800537,
    0.001399517,
    0.000971317,
    0.000515938,
    0.000033379,
    -0.000475883,
    -0.001011848,
    -0.001573563,
    -0.002161503,
    -0.002774239,
    -0.003411293,
    -0.004072189,
    -0.004756451,
    -0.005462170,
    -0.006189346,
    -0.006937027,
    -0.007703304,
    -0.008487225,
    -0.009287834,
    -0.010103703,
    -0.010933399,
    -0.011775017,
    -0.012627602,
    -0.013489246,
    -0.014358521,
    -0.015233517,
    -0.016112804,
    -0.016994476,
    -0.017876148,
    -0.018756866,
    -0.019634247,
    -0.020506859,
    -0.021372318,
    -0.022228718,
    -0.023074150,
    -0.023907185,
    -0.024725437,
    -0.025527000,
    -0.026310921,
    -0.027073860,
    -0.027815342,
    -0.028532982,
    -0.029224873,
    -0.029890060,
    -0.030526638,
    -0.031132698,
    -0.031706810,
    -0.032248020,
    -0.032754898,
    -0.033225536,
    -0.033659935,
    -0.034055710,
    -0.034412861,
    -0.034730434,
    -0.035007000,
    -0.035242081,
    -0.035435200,
    -0.035586357,
    -0.035694122,
    -0.035758972,
    0.035780907,
    0.035758972,
    0.035694122,
    0.035586357,
    0.035435200,
    0.035242081,
    0.035007000,
    0.034730434,
    0.034412861,
    0.034055710,
    0.033659935,
    0.033225536,
    0.032754898,
    0.032248020,
    0.031706810,
    0.031132698,
    0.030526638,
    0.029890060,
    0.029224873,
    0.028532982,
    0.027815342,
    0.027073860,
    0.026310921,
    0.025527000,
    0.024725437,
    0.023907185,
    0.023074150,
    0.022228718,
    0.021372318,
    0.020506859,
    0.019634247,
    0.018756866,
    0.017876148,
    0.016994476,
    0.016112804,
    0.015233517,
    0.014358521,
    0.013489246,
    0.012627602,
    0.011775017,
    0.010933399,
    0.010103703,
    0.009287834,
    0.008487225,
    0.007703304,
    0.006937027,
    0.006189346,
    0.005462170,
    0.004756451,
    0.004072189,
    0.003411293,
    0.002774239,
    0.002161503,
    0.001573563,
    0.001011848,
    0.000475883,
    -0.000033379,
    -0.000515938,
    -0.000971317,
    -0.001399517,
    -0.001800537,
    -0.002174854,
    -0.002521515,
    -0.002841473,
    0.003134727,
    0.003401756,
    0.003643036,
    0.003858566,
    0.004049301,
    0.004215240,
    0.004357815,
    0.004477024,
    0.004573822,
    0.004649162,
    0.004703045,
    0.004737377,
    0.004752159,
    0.004748821,
    0.004728317,
    0.004691124,
    0.004638195,
    0.004570484,
    0.004489899,
    0.004395962,
    0.004290581,
    0.004174709,
    0.004048824,
    0.003914356,
    0.003771782,
    0.003622532,
    0.003467083,
    0.003306866,
    0.003141880,
    0.002974033,
    0.002803326,
    0.002630711,
    0.002457142,
    0.002283096,
    0.002110004,
    0.001937389,
    0.001766682,
    0.001597881,
    0.001432419,
    0.001269817,
    0.001111031,
    0.000956535,
    0.000806808,
    0.000661850,
    0.000522137,
    0.000388145,
    0.000259876,
    0.000137329,
    0.000021458,
    -0.000088215,
    -0.000191689,
    -0.000288486,
    -0.000378609,
    -0.000462532,
    -0.000539303,
    -0.000610352,
    -0.000674248,
    -0.000731945,
    -0.000783920,
    -0.000829220,
    -0.000868797,
    -0.000902653,
    -0.000930786,
    -0.000953674,
    0.000971317,
    0.000983715,
    0.000991821,
    0.000995159,
    0.000994205,
    0.000989437,
    0.000980854,
    0.000968933,
    0.000954151,
    0.000935555,
    0.000915051,
    0.000891685,
    0.000866413,
    0.000838757,
    0.000809669,
    0.000779152,
    0.000747204,
    0.000714302,
    0.000680923,
    0.000646591,
    0.000611782,
    0.000576973,
    0.000542164,
    0.000507355,
    0.000472546,
    0.000438213,
    0.000404358,
    0.000371456,
    0.000339031,
    0.000307560,
    0.000277042,
    0.000247478,
    0.000218868,
    0.000191212,
    0.000165462,
    0.000140190,
    0.000116348,
    0.000093937,
    0.000072956,
    0.000052929,
    0.000034332,
    0.000017166,
    0.000000954,
    -0.000013828,
    -0.000027180,
    -0.000039577,
    -0.000050545,
    -0.000060558,
    -0.000069618,
    -0.000077724,
    -0.000084400,
    -0.000090122,
    -0.000095367,
    -0.000099182,
    -0.000102520,
    -0.000105381,
    -0.000106812,
    -0.000108242,
    -0.000108719,
    -0.000108719,
    -0.000108242,
    -0.000107288,
    -0.000105858,
    -0.000103951,
    0.000101566,
    0.000099182,
    0.000096321,
    0.000093460,
    0.000090599,
    0.000087261,
    0.000083923,
    0.000080585,
    0.000076771,
    0.000073433,
    0.000070095,
    0.000066280,
    0.000062943,
    0.000059605,
    0.000055790,
    0.000052929,
    0.000049591,
    0.000046253,
    0.000043392,
    0.000040531,
    0.000037670,
    0.000034809,
    0.000032425,
    0.000030041,
    0.000027657,
    0.000025272,
    0.000023365,
    0.000021458,
    0.000019550,
    0.000018120,
    0.000016689,
    0.000014782,
    0.000013828,
    0.000012398,
    0.000011444,
    0.000010014,
    0.000009060,
    0.000008106,
    0.000007629,
    0.000006676,
    0.000006199,
    0.000005245,
    0.000004768,
    0.000004292,
    0.000003815,
    0.000003338,
    0.000003338,
    0.000002861,
    0.000002384,
    0.000002384,
    0.000001907,
    0.000001907,
    0.000001431,
    0.000001431,
    0.000000954,
    0.000000954,
    0.000000954,
    0.000000954,
    0.000000477,
    0.000000477,
    0.000000477,
    0.000000477,
    0.000000477,
    0.000000477,
];

// MPEG Layer III Huffman codebook 15 from the standard table.
pub(super) const HUFFMAN_CODES: [u16; 256] = [
    7, 12, 18, 53, 47, 76, 124, 108, 89, 123, 108, 119, 107, 81, 122, 63, 13, 5, 16, 27, 46, 36,
    61, 51, 42, 70, 52, 83, 65, 41, 59, 36, 19, 17, 15, 24, 41, 34, 59, 48, 40, 64, 50, 78, 62, 80,
    56, 33, 29, 28, 25, 43, 39, 63, 55, 93, 76, 59, 93, 72, 54, 75, 50, 29, 52, 22, 42, 40, 67, 57,
    95, 79, 72, 57, 89, 69, 49, 66, 46, 27, 77, 37, 35, 66, 58, 52, 91, 74, 62, 48, 79, 63, 90, 62,
    40, 38, 125, 32, 60, 56, 50, 92, 78, 65, 55, 87, 71, 51, 73, 51, 70, 30, 109, 53, 49, 94, 88,
    75, 66, 122, 91, 73, 56, 42, 64, 44, 21, 25, 90, 43, 41, 77, 73, 63, 56, 92, 77, 66, 47, 67,
    48, 53, 36, 20, 71, 34, 67, 60, 58, 49, 88, 76, 67, 106, 71, 54, 38, 39, 23, 15, 109, 53, 51,
    47, 90, 82, 58, 57, 48, 72, 57, 41, 23, 27, 62, 9, 86, 42, 40, 37, 70, 64, 52, 43, 70, 55, 42,
    25, 29, 18, 11, 11, 118, 68, 30, 55, 50, 46, 74, 65, 49, 39, 24, 16, 22, 13, 14, 7, 91, 44, 39,
    38, 34, 63, 52, 45, 31, 52, 28, 19, 14, 8, 9, 3, 123, 60, 58, 53, 47, 43, 32, 22, 37, 24, 17,
    12, 15, 10, 2, 1, 71, 37, 34, 30, 28, 20, 17, 26, 21, 16, 10, 6, 8, 6, 2, 0,
];
pub(super) const HUFFMAN_LENGTHS: [u8; 256] = [
    3, 4, 5, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11, 12, 13, 4, 3, 5, 6, 7, 7, 8, 8, 8, 9, 9, 10, 10,
    10, 11, 11, 5, 5, 5, 6, 7, 7, 8, 8, 8, 9, 9, 10, 10, 11, 11, 11, 6, 6, 6, 7, 7, 8, 8, 9, 9, 9,
    10, 10, 10, 11, 11, 11, 7, 6, 7, 7, 8, 8, 9, 9, 9, 9, 10, 10, 10, 11, 11, 11, 8, 7, 7, 8, 8, 8,
    9, 9, 9, 9, 10, 10, 11, 11, 11, 12, 9, 7, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 11, 11, 12, 12, 9,
    8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 10, 11, 11, 11, 12, 9, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11,
    11, 12, 12, 12, 9, 8, 9, 9, 9, 9, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 10, 9, 9, 9, 10, 10,
    10, 10, 10, 11, 11, 11, 11, 12, 13, 12, 10, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12,
    12, 13, 11, 10, 9, 10, 10, 10, 11, 11, 11, 11, 11, 11, 12, 12, 13, 13, 11, 10, 10, 10, 10, 11,
    11, 11, 11, 12, 12, 12, 12, 12, 13, 13, 12, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13,
    12, 13, 12, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 13, 13, 13, 13,
];

}
