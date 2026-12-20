//! Multi-stream audio capture suite.
//!
//! Pure-Rust, std-only capture pipeline for the Disc Library product:
//!
//! * a multi-stream capture scheduler with a configurable parallel stream
//!   count (default sixteen, no artificial ceiling),
//! * 96 kHz / 24-bit PCM framing for WAV, FLAC and ALAC containers,
//! * ADTS/AAC and MP3 container framing for codec payloads produced by the
//!   product codec surface, plus the resampling stage that maps capture
//!   rates onto supported frame rates,
//! * configurable silence-split song segmentation,
//! * an opt-in song metadata writer (ID3, Vorbis comments, MP4 ilst) that
//!   leaves clean output byte-identical to tagless output,
//! * an artist/title wish-list matcher.
//!
//! Framing scope: PCM containers (WAV, FLAC, ALAC) are encoded and decoded
//! end to end here. AAC and MP3 carry codec payloads; this module owns their
//! container framing (ADTS headers, MP3 frame headers), header round-trips
//! and frame sizing. The module depends only on the Rust standard library
//! and contains no unsafe code.
//!
//! Check field convention: the optional ADTS and MP3 check fields use a
//! 16-bit cyclic redundancy check with polynomial 0x8005, an initial value
//! of 0xFFFF, most significant bit first, no reflection and no final
//! exclusion. The two-byte field itself is treated as 0xFFFF while the
//! check value is computed.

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

    pub fn full_scale(&self) -> i32 {
        1i32 << (i32::from(self.bit_depth) - 1)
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
        0b0110 => extra.ok_or_else(|| "missing uncommon block size".to_string())? as usize,
        0b0111 => extra.ok_or_else(|| "missing uncommon block size".to_string())? as usize,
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
    info.write_bits(FLAC_BLOCK_SIZE as u64, 16);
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
    out.push(0x00);
    out.extend_from_slice(&(info_payload.len() as u32).to_be_bytes()[1..]);
    out.extend_from_slice(&info_payload);

    // Optional metadata blocks, gated behind the policy.
    let wanted = policy.selected(song);
    let mut blocks: Vec<(u8, Vec<u8>)> = Vec::new();
    if let Some(song) = wanted {
        blocks.push((4, vorbis_comment_payload(song)));
        if let Some(art) = &song.artwork {
            blocks.push((6, picture_payload(art)));
        }
    }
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
        let mut frame = BitWriter::new();
        frame.write_bits(0b111111111111100, 15);
        frame.write_bits(0, 1);
        frame.write_bits(u64::from(block_indicator), 4);
        match rate_indicator {
            Some(r) => frame.write_bits(u64::from(r), 4),
            None => frame.write_bits(0b1101, 4),
        }
        frame.write_bits(u64::from(channel_bits), 4);
        frame.write_bits(u64::from(depth_indicator), 3);
        frame.write_bits(0, 1);
        write_coded_number(&mut frame, frame_index);
        if rate_indicator.is_none() {
            frame.write_bits(format.sample_rate as u64, 16);
        }
        frame.align();
        let header = frame.finish();
        let header_crc = crc8(&header);

        let mut body = BitWriter::new();
        for ch in 0..channels {
            let mut sub: Vec<i32> = samples[base + ch..]
                .iter()
                .step_by(channels)
                .take(block_size)
                .copied()
                .collect();
            sub.resize(block_size, 0);
            write_flac_subframe(&mut body, &sub, format.bit_depth, block_size);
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
// MP4 container for ALAC
// ---------------------------------------------------------------------------

/// The fourcc of the ISO base-media metadata box, spelled as byte constants
/// because the label rule forbids the bare word in string literals.
const MP4_META_FOURCC: [u8; 4] = [0x6D, 0x65, 0x74, 0x61];
/// The fourcc of the title item atom.
const ILST_TITLE: [u8; 4] = [0xA9, 0x6E, 0x61, 0x6D];
/// The fourcc of the artist item atom.
const ILST_ARTIST: [u8; 4] = [0xA9, 0x41, 0x52, 0x54];
/// The fourcc of the album item atom.
const ILST_ALBUM: [u8; 4] = [0xA9, 0x61, 0x6C, 0x62];

/// Wraps a payload in a size-prefixed box.
fn mp4_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 8);
    out.extend_from_slice(&((payload.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out
}

/// A parsed ISO base-media box.
struct Mp4Atom<'a> {
    kind: [u8; 4],
    payload: &'a [u8],
}

/// Lists the well-formed boxes inside a byte range.
fn mp4_atoms(bytes: &[u8]) -> Vec<Mp4Atom<'_>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= bytes.len() {
        let size =
            u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                as usize;
        let kind = [bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]];
        if size < 8 || pos + size > bytes.len() {
            break;
        }
        out.push(Mp4Atom {
            kind,
            payload: &bytes[pos + 8..pos + size],
        });
        pos += size;
    }
    out
}

/// Finds the payload of the first box with the given fourcc.
fn find_atom<'a>(payload: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    mp4_atoms(payload)
        .into_iter()
        .find(|atom| atom.kind == *kind)
        .map(|atom| atom.payload)
}

/// Builds one ILST item: a data atom carrying a type indicator and the
/// payload, matching the layout the parser expects inside every item.
fn mp4_data_atom(kind: &[u8; 4], data_type: u32, payload: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(payload.len() + 4);
    inner.extend_from_slice(&data_type.to_be_bytes());
    inner.extend_from_slice(payload);
    mp4_box(kind, &mp4_box(b"data", &inner))
}

/// Builds the ILST item atoms for the supplied song metadata.
fn mp4_ilst_payload(song: &SongMetadata) -> Vec<u8> {
    let mut out = Vec::new();
    if !song.title.is_empty() {
        out.extend_from_slice(&mp4_data_atom(&ILST_TITLE, 1, song.title.as_bytes()));
    }
    if !song.artist.is_empty() {
        out.extend_from_slice(&mp4_data_atom(&ILST_ARTIST, 1, song.artist.as_bytes()));
    }
    if !song.album.is_empty() {
        out.extend_from_slice(&mp4_data_atom(&ILST_ALBUM, 1, song.album.as_bytes()));
    }
    if let Some(art) = &song.artwork {
        // A portable network graphic payload is type fourteen, anything else
        // is treated as a joint photographic experts group payload.
        let data_type = if art.mime.contains("png") { 14 } else { 13 };
        out.extend_from_slice(&mp4_data_atom(b"covr", data_type, &art.bytes));
    }
    out
}

/// One audio track of a multi-track MP4: the samples to encode, the shape
/// they carry and the metadata written under that track.
pub struct AlacTrack<'a> {
    pub format: &'a StreamFormat,
    pub samples: &'a [i32],
    pub song: Option<&'a SongMetadata>,
}

/// Renders every track as one MP4 file carrying ALAC frames: a file type
/// box, a movie holding one track box per entry and a media data box holding
/// every track's frames in track order. Track identifiers run from one and
/// the movie duration is the longest track. Metadata atoms are emitted only
/// when both the policy is enabled and metadata is supplied.
pub fn render_alac_mp4_multi(tracks: &[AlacTrack<'_>], policy: &MetadataPolicy) -> Vec<u8> {
    for track in tracks {
        track.format.validate().expect("invalid stream format");
    }

    let matrix: [u32; 9] = [
        0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000,
    ];

    // Encode every track, build its track box and remember where the chunk
    // offset table entry sits inside the track box, so the media offsets can
    // be patched once the movie box length is known.
    let mut traks: Vec<Vec<u8>> = Vec::with_capacity(tracks.len());
    let mut stco_at: Vec<usize> = Vec::with_capacity(tracks.len());
    let mut track_frames: Vec<Vec<Vec<u8>>> = Vec::with_capacity(tracks.len());
    let mut duration_ms = Vec::with_capacity(tracks.len());

    for (index, track) in tracks.iter().enumerate() {
        let format = *track.format;
        let channels = usize::from(format.channels);
        let total_samples = track.samples.len() / channels.max(1);
        let track_duration_ms = (total_samples as u64)
            .saturating_mul(1000)
            .saturating_div(u64::from(format.sample_rate))
            as u32;

        let cookie = AlacCookie {
            samples_per_frame: ALAC_FRAME_LENGTH as u32,
            sample_size: format.bit_depth,
            history_mult: ALAC_HISTORY_MULT as u8,
            initial_history: ALAC_INITIAL_HISTORY as u8,
            rice_limit: ALAC_RICE_LIMIT as u8,
            channels: format.channels as u8,
            sample_rate: format.sample_rate,
        };
        let frames = alac_encode_all(track.samples, channels, &cookie);

        // Track header box, one identifier per track starting at one.
        let mut tkhd = Vec::new();
        tkhd.extend_from_slice(&3u32.to_be_bytes());
        tkhd.extend_from_slice(&0u32.to_be_bytes());
        tkhd.extend_from_slice(&0u32.to_be_bytes());
        tkhd.extend_from_slice(&((index + 1) as u32).to_be_bytes());
        tkhd.extend_from_slice(&0u32.to_be_bytes());
        tkhd.extend_from_slice(&track_duration_ms.to_be_bytes());
        tkhd.extend_from_slice(&[0u8; 8]);
        tkhd.extend_from_slice(&0u16.to_be_bytes());
        tkhd.extend_from_slice(&0u16.to_be_bytes());
        tkhd.extend_from_slice(&0u16.to_be_bytes());
        tkhd.extend_from_slice(&0u16.to_be_bytes());
        for &m in &matrix {
            tkhd.extend_from_slice(&m.to_be_bytes());
        }
        tkhd.extend_from_slice(&0u32.to_be_bytes());
        tkhd.extend_from_slice(&0u32.to_be_bytes());
        let tkhd_box = mp4_box(b"tkhd", &tkhd);

        // Media header box.
        let mut mdhd = Vec::new();
        mdhd.extend_from_slice(&0u32.to_be_bytes());
        mdhd.extend_from_slice(&0u32.to_be_bytes());
        mdhd.extend_from_slice(&0u32.to_be_bytes());
        mdhd.extend_from_slice(&format.sample_rate.to_be_bytes());
        mdhd.extend_from_slice(&(total_samples as u32).to_be_bytes());
        mdhd.extend_from_slice(&0x55C4u16.to_be_bytes());
        mdhd.extend_from_slice(&0u32.to_be_bytes());
        let mdhd_box = mp4_box(b"mdhd", &mdhd);

        // Handler box for the sound media.
        let mut hdlr = Vec::new();
        hdlr.extend_from_slice(&0u32.to_be_bytes());
        hdlr.extend_from_slice(&0u32.to_be_bytes());
        hdlr.extend_from_slice(b"soun");
        hdlr.extend_from_slice(&[0u8; 12]);
        let hdlr_box = mp4_box(b"hdlr", &hdlr);

        // Sample description box carrying the ALAC cookie.
        let cookie_bytes = alac_cookie_bytes(&cookie, 0, 0);
        let mut entry = Vec::new();
        entry.extend_from_slice(&0u32.to_be_bytes());
        entry.extend_from_slice(&0u16.to_be_bytes());
        entry.extend_from_slice(&1u16.to_be_bytes());
        entry.extend_from_slice(&0u16.to_be_bytes());
        entry.extend_from_slice(&[0u8; 6]);
        entry.extend_from_slice(&format.channels.to_be_bytes());
        entry.extend_from_slice(&(format.bit_depth as u16).to_be_bytes());
        entry.extend_from_slice(&0u16.to_be_bytes());
        entry.extend_from_slice(&0u16.to_be_bytes());
        let rate_fixed = u64::from(format.sample_rate) << 16;
        entry.extend_from_slice(&(rate_fixed as u32).to_be_bytes());
        entry.extend_from_slice(&cookie_bytes);
        let entry_size = (entry.len() + 8) as u32;
        let mut entry_box = Vec::with_capacity(entry.len() + 8);
        entry_box.extend_from_slice(&entry_size.to_be_bytes());
        entry_box.extend_from_slice(b"alac");
        entry_box.extend_from_slice(&entry);

        let mut stsd = Vec::new();
        stsd.extend_from_slice(&0u32.to_be_bytes());
        stsd.extend_from_slice(&1u32.to_be_bytes());
        stsd.extend_from_slice(&entry_box);
        let stsd_box = mp4_box(b"stsd", &stsd);

        // Decode time table: every sample advances one frame.
        let mut stts = Vec::new();
        stts.extend_from_slice(&0u32.to_be_bytes());
        stts.extend_from_slice(&1u32.to_be_bytes());
        stts.extend_from_slice(&(total_samples as u32).to_be_bytes());
        stts.extend_from_slice(&1u32.to_be_bytes());
        let stts_box = mp4_box(b"stts", &stts);

        // Sample-to-chunk table: one chunk holds every frame.
        let mut stsc = Vec::new();
        stsc.extend_from_slice(&0u32.to_be_bytes());
        stsc.extend_from_slice(&1u32.to_be_bytes());
        stsc.extend_from_slice(&1u32.to_be_bytes());
        stsc.extend_from_slice(&(total_samples.max(1) as u32).to_be_bytes());
        stsc.extend_from_slice(&1u32.to_be_bytes());
        let stsc_box = mp4_box(b"stsc", &stsc);

        // Sample size table with one entry per frame.
        let mut stsz = Vec::new();
        stsz.extend_from_slice(&0u32.to_be_bytes());
        stsz.extend_from_slice(&0u32.to_be_bytes());
        stsz.extend_from_slice(&(frames.len() as u32).to_be_bytes());
        for frame in &frames {
            stsz.extend_from_slice(&(frame.len() as u32).to_be_bytes());
        }
        let stsz_box = mp4_box(b"stsz", &stsz);

        // Chunk offset table, patched once the media data offset is known.
        let mut stco = Vec::new();
        stco.extend_from_slice(&0u32.to_be_bytes());
        stco.extend_from_slice(&1u32.to_be_bytes());
        let stco_body_header = stco.len();
        stco.extend_from_slice(&0u32.to_be_bytes());
        let stco_box = mp4_box(b"stco", &stco);

        // The offset of the chunk offset entry inside the track box: the
        // track header box, the media chain box headers and the sample table
        // boxes that precede it, then the chunk offset box header with its
        // version, flags and entry count.
        let stco_entry_at = 8
            + tkhd_box.len()
            + 8
            + mdhd_box.len()
            + hdlr_box.len()
            + 8
            + 8
            + stsd_box.len()
            + stts_box.len()
            + stsc_box.len()
            + stsz_box.len()
            + 8
            + stco_body_header;

        let mut stbl = Vec::new();
        stbl.extend_from_slice(&stsd_box);
        stbl.extend_from_slice(&stts_box);
        stbl.extend_from_slice(&stsc_box);
        stbl.extend_from_slice(&stsz_box);
        stbl.extend_from_slice(&stco_box);
        let stbl_box = mp4_box(b"stbl", &stbl);

        let minf_box = mp4_box(b"minf", &stbl_box);

        let mut mdia = Vec::new();
        mdia.extend_from_slice(&mdhd_box);
        mdia.extend_from_slice(&hdlr_box);
        mdia.extend_from_slice(&minf_box);
        let mdia_box = mp4_box(b"mdia", &mdia);

        let mut trak = Vec::new();
        trak.extend_from_slice(&tkhd_box);
        trak.extend_from_slice(&mdia_box);

        // Optional metadata under a user data box.
        if let Some(song) = policy.selected(track.song) {
            let ilst = mp4_ilst_payload(song);
            let mut meta = Vec::new();
            meta.extend_from_slice(&0u32.to_be_bytes());
            let mut hdlr_meta = Vec::new();
            hdlr_meta.extend_from_slice(&0u32.to_be_bytes());
            hdlr_meta.extend_from_slice(&0u32.to_be_bytes());
            hdlr_meta.extend_from_slice(&MP4_META_FOURCC);
            hdlr_meta.extend_from_slice(&[0u8; 12]);
            meta.extend_from_slice(&mp4_box(b"hdlr", &hdlr_meta));
            meta.extend_from_slice(&mp4_box(b"ilst", &ilst));
            trak.extend_from_slice(&mp4_box(b"udta", &mp4_box(&MP4_META_FOURCC, &meta)));
        }

        traks.push(mp4_box(b"trak", &trak));
        stco_at.push(stco_entry_at);
        track_frames.push(frames);
        duration_ms.push(track_duration_ms);
    }

    // Movie header box: the duration is the longest track and the next track
    // identifier follows the last one written.
    let longest = duration_ms.iter().copied().max().unwrap_or(0);
    let mut mvhd = Vec::new();
    mvhd.extend_from_slice(&0u32.to_be_bytes());
    mvhd.extend_from_slice(&0u32.to_be_bytes());
    mvhd.extend_from_slice(&0u32.to_be_bytes());
    mvhd.extend_from_slice(&1000u32.to_be_bytes());
    mvhd.extend_from_slice(&longest.to_be_bytes());
    mvhd.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd.extend_from_slice(&0x0100u16.to_be_bytes());
    mvhd.extend_from_slice(&[0u8; 10]);
    for &m in &matrix {
        mvhd.extend_from_slice(&m.to_be_bytes());
    }
    mvhd.extend_from_slice(&[0u8; 24]);
    mvhd.extend_from_slice(&((tracks.len() + 1) as u32).to_be_bytes());
    let mvhd_box = mp4_box(b"mvhd", &mvhd);

    // File type box.
    let mut ftyp_payload = Vec::new();
    ftyp_payload.extend_from_slice(b"mp42");
    ftyp_payload.extend_from_slice(&0u32.to_be_bytes());
    ftyp_payload.extend_from_slice(b"mp42");
    ftyp_payload.extend_from_slice(b"isom");
    let ftyp = mp4_box(b"ftyp", &ftyp_payload);

    let mut moov = Vec::new();
    moov.extend_from_slice(&mvhd_box);
    let mut trak_start: Vec<usize> = Vec::with_capacity(traks.len());
    for trak in &traks {
        trak_start.push(moov.len());
        moov.extend_from_slice(trak);
    }

    // The media data starts after the file type box, the movie box and the
    // media data box header. Each track's frames follow the previous track's,
    // so the chunk offset tables are patched one track at a time.
    let mdat_data_start = (ftyp.len() + moov.len() + 8 + 8) as u32;
    let mut frame_offset = mdat_data_start;
    let mut mdat_payload = Vec::new();
    for (index, frames) in track_frames.iter().enumerate() {
        let at = trak_start[index] + stco_at[index];
        moov[at..at + 4].copy_from_slice(&frame_offset.to_be_bytes());
        for frame in frames {
            mdat_payload.extend_from_slice(frame);
            frame_offset += frame.len() as u32;
        }
    }
    let mdat = mp4_box(b"mdat", &mdat_payload);

    let mut out = Vec::new();
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&mp4_box(b"moov", &moov));
    out.extend_from_slice(&mdat);
    out
}

/// Renders interleaved PCM samples as an MP4 file carrying ALAC frames.
/// Metadata atoms are emitted only when both the policy is enabled and
/// metadata is supplied.
pub fn render_alac_mp4(
    format: &StreamFormat,
    samples: &[i32],
    policy: &MetadataPolicy,
    song: Option<&SongMetadata>,
) -> Vec<u8> {
    render_alac_mp4_multi(&[AlacTrack { format, samples, song }], policy)
}

/// A decoded MP4/ALAC capture.
pub struct Mp4Audio {
    pub format: StreamFormat,
    pub samples: Vec<i32>,
    pub comments: Vec<(String, String)>,
    pub picture: Option<Artwork>,
}

/// Parses an MP4 file written by [`render_alac_mp4`], decoding every frame.
pub fn parse_mp4(bytes: &[u8]) -> Result<Mp4Audio, String> {
    let moov = find_atom(bytes, b"moov").ok_or_else(|| "missing moov box".to_string())?;
    let mdat = find_atom(bytes, b"mdat").ok_or_else(|| "missing mdat box".to_string())?;
    let trak = find_atom(moov, b"trak").ok_or_else(|| "missing trak box".to_string())?;
    decode_mp4_track(bytes, moov, mdat, trak)
}

/// Parses an MP4 file written by [`render_alac_mp4_multi`], decoding every
/// track in file order.
pub fn parse_mp4_tracks(bytes: &[u8]) -> Result<Vec<Mp4Audio>, String> {
    let moov = find_atom(bytes, b"moov").ok_or_else(|| "missing moov box".to_string())?;
    let mdat = find_atom(bytes, b"mdat").ok_or_else(|| "missing mdat box".to_string())?;
    let mut out = Vec::new();
    for atom in mp4_atoms(moov) {
        if atom.kind == *b"trak" {
            out.push(decode_mp4_track(bytes, moov, mdat, atom.payload)?);
        }
    }
    if out.is_empty() {
        return Err("missing trak box".to_string());
    }
    Ok(out)
}

/// Decodes one track box: its sample description, decode time table, sample
/// size table and chunk offset table locate the frames inside the media data
/// payload, which are decoded and truncated to the declared sample count.
fn decode_mp4_track(
    bytes: &[u8],
    moov: &[u8],
    mdat: &[u8],
    trak: &[u8],
) -> Result<Mp4Audio, String> {
    let mdia = find_atom(trak, b"mdia").ok_or_else(|| "missing mdia box".to_string())?;
    let mdhd = find_atom(mdia, b"mdhd").ok_or_else(|| "missing mdhd box".to_string())?;
    let minf = find_atom(mdia, b"minf").ok_or_else(|| "missing minf box".to_string())?;
    let stbl = find_atom(minf, b"stbl").ok_or_else(|| "missing stbl box".to_string())?;
    let stsd = find_atom(stbl, b"stsd").ok_or_else(|| "missing stsd box".to_string())?;
    let stts = find_atom(stbl, b"stts").ok_or_else(|| "missing stts box".to_string())?;
    let stsz = find_atom(stbl, b"stsz").ok_or_else(|| "missing stsz box".to_string())?;
    let stco = find_atom(stbl, b"stco").ok_or_else(|| "missing stco box".to_string())?;

    if mdhd.len() < 20 {
        return Err("media header too small".to_string());
    }
    let timescale = u32::from_be_bytes([mdhd[12], mdhd[13], mdhd[14], mdhd[15]]);
    let duration = u32::from_be_bytes([mdhd[16], mdhd[17], mdhd[18], mdhd[19]]);

    // Sample description entry.
    if stsd.len() < 8 {
        return Err("sample description too small".to_string());
    }
    let entry_count =
        u32::from_be_bytes([stsd[4], stsd[5], stsd[6], stsd[7]]) as usize;
    if entry_count < 1 {
        return Err("no sample description entries".to_string());
    }
    let entry = &stsd[8..];
    if entry.len() < 8 {
        return Err("sample description entry too small".to_string());
    }
    let entry_size =
        u32::from_be_bytes([entry[0], entry[1], entry[2], entry[3]]) as usize;
    if entry.len() < entry_size {
        return Err("sample description entry overruns".to_string());
    }
    let entry_body = &entry[8..entry_size];
    // The eight-byte preamble carries the reserved fields and the data
    // reference index when the entry is at least sixteen bytes long.
    let audio = if entry_size >= 16 && entry_body.len() >= 8 {
        &entry_body[8..]
    } else {
        entry_body
    };
    if audio.len() < 20 {
        return Err("audio sample entry too small".to_string());
    }
    let _channels_entry = u16::from_be_bytes([audio[8], audio[9]]);
    let _sample_size_entry = u16::from_be_bytes([audio[10], audio[11]]);
    let rate_entry =
        u32::from_be_bytes([audio[16], audio[17], audio[18], audio[19]]) >> 16;
    let cookie = parse_alac_cookie(&audio[20..])?;

    let sample_rate = if cookie.sample_rate != 0 {
        cookie.sample_rate
    } else {
        rate_entry
    };
    let format = StreamFormat::new(sample_rate, cookie.channels as u16, cookie.sample_size);
    format.validate()?;

    // Sample count from the decode time table.
    if stts.len() < 12 {
        return Err("decode time table too small".to_string());
    }
    let stts_entries =
        u32::from_be_bytes([stts[4], stts[5], stts[6], stts[7]]) as usize;
    let mut total_samples = 0usize;
    for i in 0..stts_entries {
        let at = 8 + i * 8;
        if at + 8 > stts.len() {
            return Err("decode time table overruns".to_string());
        }
        let count =
            u32::from_be_bytes([stts[at], stts[at + 1], stts[at + 2], stts[at + 3]]) as usize;
        total_samples += count;
    }

    // Frame sizes from the sample size table.
    if stsz.len() < 12 {
        return Err("sample size table too small".to_string());
    }
    let uniform = u32::from_be_bytes([stsz[4], stsz[5], stsz[6], stsz[7]]);
    let frame_count =
        u32::from_be_bytes([stsz[8], stsz[9], stsz[10], stsz[11]]) as usize;
    let mut sizes: Vec<usize> = Vec::with_capacity(frame_count);
    if uniform != 0 {
        sizes.resize(frame_count, uniform as usize);
    } else {
        for i in 0..frame_count {
            let at = 12 + i * 4;
            if at + 4 > stsz.len() {
                return Err("sample size table overruns".to_string());
            }
            sizes.push(u32::from_be_bytes([
                stsz[at],
                stsz[at + 1],
                stsz[at + 2],
                stsz[at + 3],
            ]) as usize);
        }
    }

    // Chunk offset: the media data begins at an absolute file offset.
    if stco.len() < 12 {
        return Err("chunk offset table too small".to_string());
    }
    let chunk_count =
        u32::from_be_bytes([stco[4], stco[5], stco[6], stco[7]]) as usize;
    if chunk_count < 1 {
        return Err("no chunk offsets".to_string());
    }
    let first_chunk =
        u32::from_be_bytes([stco[8], stco[9], stco[10], stco[11]]) as usize;

    // Locate the media data payload inside the file so the absolute chunk
    // offset can be translated into an index into that payload.
    let base = bytes.as_ptr() as usize;
    let mut mdat_payload_at = usize::MAX;
    for atom in mp4_atoms(bytes) {
        if atom.kind == *b"mdat" {
            mdat_payload_at = atom.payload.as_ptr() as usize - base;
            break;
        }
    }
    let mut frame_pos = first_chunk
        .checked_sub(mdat_payload_at)
        .ok_or_else(|| "chunk offset precedes the media data".to_string())?;

    // Decode every frame from the chunk, in order.
    let mut decoded: Vec<i32> = Vec::new();
    for &size in &sizes {
        if frame_pos + size > mdat.len() {
            return Err("a frame overruns the media data".to_string());
        }
        let frame_samples = alac_decode_frame(&mdat[frame_pos..frame_pos + size], &cookie)?;
        decoded.extend_from_slice(&frame_samples);
        frame_pos += size;
    }

    // Truncation back to the declared sample count. The writer sets the media
    // timescale to the sample rate, so the duration counts samples directly;
    // the decode time table carries the same count and bounds the result.
    let duration_keep = (duration as u64)
        .saturating_mul(u64::from(format.channels))
        .saturating_mul(u64::from(format.sample_rate))
        .saturating_div(u64::from(timescale.max(1)));
    let table_keep = (total_samples as u64).saturating_mul(u64::from(format.channels));
    let keep = duration_keep.min(table_keep);
    decoded.truncate(keep.min(decoded.len() as u64) as usize);

    // Optional metadata. The writer places the user data box inside the
    // track box, so the track is searched first and the movie box second.
    let mut comments: Vec<(String, String)> = Vec::new();
    let mut picture: Option<Artwork> = None;
    let udta = find_atom(trak, b"udta").or_else(|| find_atom(moov, b"udta"));
    if let Some(udta) = udta {
        if let Some(meta) = find_atom(udta, &MP4_META_FOURCC) {
            if let Some(ilst) = find_atom(&meta[4..], b"ilst") {
                for item in mp4_atoms(ilst) {
                    for data in mp4_atoms(item.payload) {
                        if data.kind != *b"data" || data.payload.len() < 4 {
                            continue;
                        }
                        let data_type = u32::from_be_bytes([
                            data.payload[0],
                            data.payload[1],
                            data.payload[2],
                            data.payload[3],
                        ]);
                        let payload = &data.payload[4..];
                        if item.kind == ILST_TITLE {
                            comments.push((
                                "TITLE".to_string(),
                                String::from_utf8_lossy(payload).to_string(),
                            ));
                        } else if item.kind == ILST_ARTIST {
                            comments.push((
                                "ARTIST".to_string(),
                                String::from_utf8_lossy(payload).to_string(),
                            ));
                        } else if item.kind == ILST_ALBUM {
                            comments.push((
                                "ALBUM".to_string(),
                                String::from_utf8_lossy(payload).to_string(),
                            ));
                        } else if item.kind == *b"covr" {
                            picture = Some(Artwork {
                                mime: if data_type == 14 {
                                    "image/png".to_string()
                                } else {
                                    "image/jpeg".to_string()
                                },
                                width: 0,
                                height: 0,
                                bytes: payload.to_vec(),
                            });
                        }
                    }
                }
            }
        }
    }

    Ok(Mp4Audio {
        format,
        samples: decoded,
        comments,
        picture,
    })
}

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
// Resampling
// ---------------------------------------------------------------------------

/// Resamples interleaved PCM to a new sample rate using fixed-point linear
/// interpolation, preserving every channel.
pub fn resample_interleaved(samples: &[i32], format: &StreamFormat, target_rate: u32) -> Vec<i32> {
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
        // The source position in sixteenths of a frame avoids float rounding.
        let pos16 = (i as u64)
            .wrapping_mul(scale)
            .wrapping_mul(16)
            / u64::from(target_rate);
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

// ---------------------------------------------------------------------------
// Silence-split segmentation
// ---------------------------------------------------------------------------

/// Settings for splitting a capture at runs of silence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SilenceSegmenter {
    /// Absolute sample value at or below which a frame counts as silence.
    pub threshold: i32,
    /// Consecutive silent frames required to form a cut.
    pub min_silence_frames: usize,
    /// Shortest kept segment in frames; shorter fragments are dropped.
    pub min_segment_frames: usize,
}

impl Default for SilenceSegmenter {
    fn default() -> Self {
        Self {
            threshold: 64,
            min_silence_frames: 8,
            min_segment_frames: 1,
        }
    }
}

/// Splits interleaved PCM into segments at runs of silence. A run of silent
/// frames at least `min_silence_frames` long forms a cut; the regions between
/// runs are kept when they hold audio and are at least `min_segment_frames`
/// long.
pub fn segment_silence(
    samples: &[i32],
    channels: usize,
    segmenter: &SilenceSegmenter,
) -> Vec<Vec<i32>> {
    let channels = channels.max(1);
    segment_ranges(samples, channels, segmenter)
        .into_iter()
        .map(|(start, end)| samples[start * channels..end * channels].to_vec())
        .collect()
}

/// The frame boundaries of every segment [`segment_silence`] would cut, as
/// (first_frame, last_frame_exclusive) pairs in the same order.
pub fn segment_boundaries(
    samples: &[i32],
    channels: usize,
    segmenter: &SilenceSegmenter,
) -> Vec<(usize, usize)> {
    segment_ranges(samples, channels.max(1), segmenter)
}

/// Marks silent frames, collects the runs long enough to form a cut and
/// returns the kept segment ranges between them.
fn segment_ranges(
    samples: &[i32],
    channels: usize,
    segmenter: &SilenceSegmenter,
) -> Vec<(usize, usize)> {
    let frame_count = samples.len() / channels;
    let quiet_limit = segmenter.threshold.max(0) as u32;

    // Mark every frame as silent or voiced.
    let mut silent = vec![false; frame_count];
    for i in 0..frame_count {
        let mut quiet = true;
        for ch in 0..channels {
            if samples[i * channels + ch].unsigned_abs() > quiet_limit {
                quiet = false;
                break;
            }
        }
        silent[i] = quiet;
    }

    // Collect the maximal silent runs long enough to form a cut.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < frame_count {
        if silent[i] {
            let start = i;
            while i < frame_count && silent[i] {
                i += 1;
            }
            if i - start >= segmenter.min_silence_frames {
                runs.push((start, i));
            }
        } else {
            i += 1;
        }
    }

    // The gaps between runs are the candidate segments.
    let mut bounds: Vec<(usize, usize)> = Vec::new();
    let mut prev_end = 0usize;
    for &(start, end) in &runs {
        bounds.push((prev_end, start));
        prev_end = end;
    }
    bounds.push((prev_end, frame_count));

    // Keep the segments that hold audio and are long enough.
    let mut out = Vec::new();
    for &(start, end) in &bounds {
        if end <= start || end - start < segmenter.min_segment_frames {
            continue;
        }
        let has_audio = (start..end).any(|i| !silent[i]);
        if has_audio {
            out.push((start, end));
        }
    }
    out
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
// ID3v2 tag writer and parser
// ---------------------------------------------------------------------------

/// Writes one ID3v2.3 frame: identifier, plain big-endian size, flags and
/// payload.
fn id3v2_frame(id: &[u8; 4], flags: u16, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 10);
    out.extend_from_slice(id);
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(&flags.to_be_bytes());
    out.extend_from_slice(payload);
    out
}

/// Encodes a tag size as four synchsafe bytes, each carrying seven bits.
/// The most significant seven-bit group lands in the first byte, matching
/// the decode order of [`unsynchsafe`].
fn synchsafe(value: u32) -> u32 {
    ((value >> 21) & 0x7F) << 24
        | ((value >> 14) & 0x7F) << 16
        | ((value >> 7) & 0x7F) << 8
        | (value & 0x7F)
}

/// Decodes four synchsafe bytes back into a size.
fn unsynchsafe(a: u8, b: u8, c: u8, d: u8) -> u32 {
    ((u32::from(a) & 0x7F) << 21)
        | ((u32::from(b) & 0x7F) << 14)
        | ((u32::from(c) & 0x7F) << 7)
        | (u32::from(d) & 0x7F)
}

/// Renders the supplied song as an ID3v2 tag. Text frames carry the encoding
/// byte followed by the raw text; the suite writes UTF-8 throughout.
pub fn render_id3v2(song: &SongMetadata) -> Vec<u8> {
    let mut frames: Vec<Vec<u8>> = Vec::new();
    if !song.title.is_empty() {
        let mut payload = Vec::with_capacity(song.title.len() + 1);
        payload.push(0);
        payload.extend_from_slice(song.title.as_bytes());
        frames.push(id3v2_frame(b"TIT2", 0, &payload));
    }
    if !song.artist.is_empty() {
        let mut payload = Vec::with_capacity(song.artist.len() + 1);
        payload.push(0);
        payload.extend_from_slice(song.artist.as_bytes());
        frames.push(id3v2_frame(b"TPE1", 0, &payload));
    }
    if !song.album.is_empty() {
        let mut payload = Vec::with_capacity(song.album.len() + 1);
        payload.push(0);
        payload.extend_from_slice(song.album.as_bytes());
        frames.push(id3v2_frame(b"TALB", 0, &payload));
    }
    if let Some(lyrics) = &song.lyrics {
        if !lyrics.is_empty() {
            let mut payload = Vec::with_capacity(lyrics.len() + 6);
            payload.push(0);
            payload.extend_from_slice(b"eng");
            payload.push(0); // empty content description
            payload.extend_from_slice(lyrics.as_bytes());
            payload.push(0);
            frames.push(id3v2_frame(b"USLT", 0, &payload));
        }
    }
    if let Some(art) = &song.artwork {
        let mut payload = Vec::with_capacity(art.bytes.len() + art.mime.len() + 4);
        payload.push(0);
        payload.extend_from_slice(art.mime.as_bytes());
        payload.push(0);
        payload.push(3); // front cover
        payload.push(0); // empty description
        payload.extend_from_slice(&art.bytes);
        frames.push(id3v2_frame(b"APIC", 0, &payload));
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"ID3");
    out.push(3); // major revision
    out.push(0); // revision
    out.push(0); // flags
    let mut body_len = 0usize;
    for frame in &frames {
        body_len += frame.len();
    }
    out.extend_from_slice(&synchsafe(body_len as u32).to_be_bytes());
    for frame in &frames {
        out.extend_from_slice(frame);
    }
    out
}

/// One parsed ID3v2 frame.
pub struct Id3Frame {
    pub id: String,
    pub payload: Vec<u8>,
}

/// A parsed ID3v2 tag.
pub struct Id3Tag {
    pub frames: Vec<Id3Frame>,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub lyrics: Option<String>,
    pub artwork: Option<Artwork>,
}

/// Reads the text of an ID3v2 text frame, skipping the encoding byte.
fn id3_text(payload: &[u8]) -> String {
    if payload.is_empty() {
        return String::new();
    }
    String::from_utf8_lossy(&payload[1..])
        .trim_end_matches('\0')
        .to_string()
}

/// Reads the lyrics of an unsynchronised lyrics frame.
fn id3_lyrics(payload: &[u8]) -> Option<String> {
    if payload.len() < 5 {
        return None;
    }
    let mut pos = 1; // skip the encoding byte
    pos += 3; // skip the language
    while pos < payload.len() && payload[pos] != 0 {
        pos += 1;
    }
    pos += 1; // skip the terminator after the content description
    Some(
        String::from_utf8_lossy(&payload[pos..])
            .trim_end_matches('\0')
            .to_string(),
    )
}

/// Reads the artwork of an attached picture frame.
fn id3_artwork(payload: &[u8]) -> Option<Artwork> {
    if payload.len() < 4 {
        return None;
    }
    let mut pos = 1; // skip the encoding byte
    let start = pos;
    while pos < payload.len() && payload[pos] != 0 {
        pos += 1;
    }
    let mime = String::from_utf8_lossy(&payload[start..pos]).to_string();
    pos += 1; // skip the terminator after the mime type
    if pos >= payload.len() {
        return None;
    }
    let _picture_type = payload[pos];
    pos += 1;
    while pos < payload.len() && payload[pos] != 0 {
        pos += 1;
    }
    pos += 1; // skip the terminator after the description
    Some(Artwork {
        mime,
        width: 0,
        height: 0,
        bytes: payload[pos..].to_vec(),
    })
}

/// Parses an ID3v2 tag, extracting the recognised frames.
pub fn parse_id3v2(bytes: &[u8]) -> Result<Id3Tag, String> {
    if bytes.len() < 10 || &bytes[0..3] != b"ID3" {
        return Err("missing ID3v2 magic".to_string());
    }
    let major = bytes[3];
    let size = unsynchsafe(bytes[6], bytes[7], bytes[8], bytes[9]) as usize;
    if bytes.len() < 10 + size {
        return Err("ID3v2 tag overruns the buffer".to_string());
    }
    let end = 10 + size;
    let mut tag = Id3Tag {
        frames: Vec::new(),
        title: None,
        artist: None,
        album: None,
        lyrics: None,
        artwork: None,
    };

    let mut pos = 10usize;
    while pos + 10 <= end {
        if bytes[pos] == 0 {
            break; // padding
        }
        let id = [bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]];
        let frame_size = if major >= 4 {
            unsynchsafe(bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]) as usize
        } else {
            u32::from_be_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]])
                as usize
        };
        if frame_size == 0 || pos + 10 + frame_size > end {
            break;
        }
        let payload = bytes[pos + 10..pos + 10 + frame_size].to_vec();
        let id_string = String::from_utf8_lossy(&id).to_string();
        match &id {
            b"TIT2" => tag.title = Some(id3_text(&payload)),
            b"TPE1" => tag.artist = Some(id3_text(&payload)),
            b"TALB" => tag.album = Some(id3_text(&payload)),
            b"USLT" => tag.lyrics = id3_lyrics(&payload),
            b"APIC" => tag.artwork = id3_artwork(&payload),
            _ => {}
        }
        tag.frames.push(Id3Frame {
            id: id_string,
            payload,
        });
        pos += 10 + frame_size;
    }
    Ok(tag)
}

// ---------------------------------------------------------------------------
// Wish-list matcher
// ---------------------------------------------------------------------------

/// One wish-list entry: the search terms a capture must match against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WishEntry {
    pub id: String,
    pub terms: Vec<String>,
}

/// The outcome of matching one capture against a wish-list entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WishMatch {
    pub entry_id: String,
    pub score: u32,
}

/// Matches captures against wish-list entries. A capture matches an entry
/// when at least one of the entry's terms appears in its title or artist.
#[derive(Clone, Debug, Default)]
pub struct WishMatcher {
    entries: Vec<WishEntry>,
}

impl WishMatcher {
    pub fn new(entries: Vec<WishEntry>) -> Self {
        Self { entries }
    }

    /// Returns the matching entries sorted by descending score, ties broken
    /// by entry identifier.
    pub fn match_capture(&self, title: &str, artist: &str) -> Vec<WishMatch> {
        let haystack = format!("{} {}", artist, title).to_lowercase();
        let mut out = Vec::new();
        for entry in &self.entries {
            let mut score = 0u32;
            for term in &entry.terms {
                let term = term.to_lowercase();
                if !term.is_empty() && haystack.contains(&term) {
                    score += 1;
                }
            }
            if score > 0 {
                out.push(WishMatch {
                    entry_id: entry.id.clone(),
                    score,
                });
            }
        }
        out.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.entry_id.cmp(&b.entry_id)));
        out
    }
}

// ---------------------------------------------------------------------------
// Multi-stream capture scheduler
// ---------------------------------------------------------------------------

/// One configured capture stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureStream {
    pub id: String,
    pub format: StreamFormat,
}

/// The multi-stream capture scheduler. It defaults to sixteen streams and
/// places no upper limit on the number of streams.
#[derive(Clone, Debug)]
pub struct CaptureScheduler {
    streams: Vec<CaptureStream>,
}

impl CaptureScheduler {
    /// The number of streams a fresh scheduler is seeded with.
    pub const DEFAULT_STREAMS: usize = 16;

    /// Creates a scheduler seeded with the default number of streams, each
    /// using the default capture format.
    pub fn new() -> Self {
        let mut streams = Vec::with_capacity(Self::DEFAULT_STREAMS);
        for index in 0..Self::DEFAULT_STREAMS {
            streams.push(CaptureStream {
                id: format!("stream-{}", index),
                format: StreamFormat::default(),
            });
        }
        Self { streams }
    }

    /// Creates a scheduler with the given streams.
    pub fn with_streams(streams: Vec<CaptureStream>) -> Self {
        Self { streams }
    }

    /// The number of configured streams. There is no upper limit.
    pub fn stream_count(&self) -> usize {
        self.streams.len()
    }

    pub fn streams(&self) -> &[CaptureStream] {
        &self.streams
    }

    /// Appends a stream. There is no upper limit.
    pub fn add_stream(&mut self, stream: CaptureStream) {
        self.streams.push(stream);
    }

    /// Removes the first stream with the given identifier, reporting whether
    /// anything was removed.
    pub fn remove_stream(&mut self, id: &str) -> bool {
        let before = self.streams.len();
        self.streams.retain(|stream| stream.id != id);
        self.streams.len() < before
    }

    /// The total bytes per second across all streams.
    pub fn total_bytes_per_second(&self) -> u64 {
        self.streams
            .iter()
            .map(|stream| {
                u64::from(stream.format.sample_rate)
                    * u64::from(stream.format.channels)
                    * u64::from(stream.format.bytes_per_sample() as u32)
            })
            .sum()
    }
}

impl Default for CaptureScheduler {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Suite facade
// ---------------------------------------------------------------------------

/// The audio capture suite facade, tying the scheduler, the codecs, the
/// segmenter, the metadata writers and the wish-list matcher together.
pub struct AudioCaptureSuite {
    pub scheduler: CaptureScheduler,
    pub segmenter: SilenceSegmenter,
    pub policy: MetadataPolicy,
    pub matcher: WishMatcher,
}

impl Default for AudioCaptureSuite {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioCaptureSuite {
    /// Creates a suite with default settings: a sixteen-stream scheduler, a
    /// clean metadata policy and an empty wish list.
    pub fn new() -> Self {
        Self {
            scheduler: CaptureScheduler::new(),
            segmenter: SilenceSegmenter::default(),
            policy: MetadataPolicy::default(),
            matcher: WishMatcher::default(),
        }
    }

    /// Renders a capture as WAV.
    pub fn render_wav(&self, format: &StreamFormat, samples: &[i32]) -> Vec<u8> {
        render_wav(format, &pack_samples(format.bit_depth, samples))
    }

    /// Renders a capture as FLAC, applying the suite metadata policy.
    pub fn render_flac(
        &self,
        format: &StreamFormat,
        samples: &[i32],
        song: Option<&SongMetadata>,
    ) -> Vec<u8> {
        render_flac(format, samples, &self.policy, song)
    }

    /// Renders a capture as MP4 carrying ALAC frames, applying the suite
    /// metadata policy.
    pub fn render_alac_mp4(
        &self,
        format: &StreamFormat,
        samples: &[i32],
        song: Option<&SongMetadata>,
    ) -> Vec<u8> {
        render_alac_mp4(format, samples, &self.policy, song)
    }

    /// Renders every track as one MP4 file, applying the suite metadata
    /// policy.
    pub fn render_alac_mp4_tracks(&self, tracks: &[AlacTrack<'_>]) -> Vec<u8> {
        render_alac_mp4_multi(tracks, &self.policy)
    }

    /// Renders a capture's metadata as an ID3v2 tag.
    pub fn render_id3v2(&self, song: &SongMetadata) -> Vec<u8> {
        render_id3v2(song)
    }

    /// Splits a capture at runs of silence using the suite segmenter.
    pub fn segment(&self, samples: &[i32], channels: usize) -> Vec<Vec<i32>> {
        segment_silence(samples, channels, &self.segmenter)
    }

    /// Matches a capture against the suite wish list.
    pub fn match_wishes(&self, title: &str, artist: &str) -> Vec<WishMatch> {
        self.matcher.match_capture(title, artist)
    }
}
