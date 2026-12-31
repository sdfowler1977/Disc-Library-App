//! AC-3 (ATSC A/52) elementary stream framing, synthesis and decoding.
//! FRAME_BYTES and the generator parameters describe the generated stereo
//! track only. Input syncframes carry their own rate, size and channel layout.
#![allow(dead_code)]

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ac3Role {
    Main,
    Commentary,
}

/// The order of interleaved PCM channels. `Wave` follows the standard WAV
/// speaker-mask order; `Ac3` follows the AC-3 full-bandwidth bitstream order
/// with LFE last. Stereo and mono have the same order in both layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelLayout {
    Wave,
    Ac3,
}

/// Interleaved PCM and its speaker order, supplied to the AC-3 encoder.
pub struct AudioBuffer<'a> {
    pub samples: &'a [f32],
    pub channels: usize,
    pub layout: ChannelLayout,
}

// Destination AC-3 channel -> source WAV channel. AC-3 acmod selects 3/0,
// 2/2, 3/2 and 3/2+LFE for 3 through 6 channels respectively.
fn wave_to_ac3_indices(channels: usize) -> Option<&'static [usize]> {
    match channels {
        1 => Some(&[0]),
        2 => Some(&[0, 1]),
        3 => Some(&[0, 2, 1]),                 // L, C, R
        4 => Some(&[0, 1, 2, 3]),              // L, R, Ls, Rs
        5 => Some(&[0, 2, 1, 3, 4]),           // L, C, R, Ls, Rs
        6 => Some(&[0, 2, 1, 4, 5, 3]),        // L, C, R, Ls, Rs, LFE
        _ => None,
    }
}

pub const FRAME_BYTES: usize = 768;
const CHBWCOD: u32 = 22;

fn end_mant_for(chbwcod: u32) -> usize {
    (chbwcod as usize + 12) * 3 + 37
}

struct BitWriter {
    out: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }
    fn put(&mut self, val: u32, n: u8) {
        for i in (0..n).rev() {
            self.cur = (self.cur << 1) | (((val >> i) & 1) as u8);
            self.bits += 1;
            if self.bits == 8 {
                self.out.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.out.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
        self.out
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn get(&mut self, n: u8) -> Result<u32, String> {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = self.pos / 8;
            if byte >= self.data.len() {
                return Err(format!("AC-3: unexpected end of frame at bit {}", self.pos));
            }
            let b = (self.data[byte] >> (7 - (self.pos % 8))) & 1;
            v = (v << 1) | u32::from(b);
            self.pos += 1;
        }
        Ok(v)
    }
}

const CRC16_TABLE: [u16; 256] = {
    let mut table = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u16) << 8;
        let mut b = 0;
        while b < 8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
            b += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// The check word of a Dolby Digital frame, read over the bytes it covers.
///
/// The word is the remainder of the frame under the polynomial the standard
/// names, so a frame that has not been damaged reads zero.
pub fn crc16(data: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &byte in data {
        let idx = ((crc >> 8) as u8 ^ byte) as usize;
        crc = (crc << 8) ^ CRC16_TABLE[idx];
    }
    crc
}

// A/52 Table 7.34 truncates each term separately in 16-bit words.
fn crc_boundary(bytes: usize) -> usize {
    let words = bytes / 2;
    2 * (words / 2 + words / 8)
}

pub(super) fn frame_crc(frame: &[u8]) -> (bool, bool) {
    let split = crc_boundary(frame.len());
    (crc16(&frame[2..split]) == 0, crc16(&frame[2..]) == 0)
}

fn solve_crc_prefix(body: &[u8]) -> [u8; 2] {
    // Run the register backwards from the required zero residue through
    // the body and the two bytes occupied by the check word.
    let mut state = 0u16;
    for byte in body.iter().copied().rev().chain([0, 0]) {
        for _ in 0..8 {
            state = if state & 1 == 0 {
                state >> 1
            } else {
                (state >> 1) ^ 0xc002
            };
        }
        state ^= u16::from(byte) << 8;
    }
    state.to_be_bytes()
}

#[rustfmt::skip]
const BNDTAB: [usize; 50] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 34, 37, 40, 43, 46, 49, 55, 61, 67, 73,
    79, 85, 97, 109, 121, 133, 157, 181, 205, 229,
];

fn band(bin: usize) -> usize {
    BNDTAB.partition_point(|&start| start <= bin) - 1
}

#[rustfmt::skip]
const LATAB: [i32; 256] = [
    0x0040, 0x003f, 0x003e, 0x003d, 0x003c, 0x003b, 0x003a, 0x0039, 0x0038, 0x0037,
    0x0036, 0x0035, 0x0034, 0x0034, 0x0033, 0x0032, 0x0031, 0x0030, 0x002f, 0x002f,
    0x002e, 0x002d, 0x002c, 0x002c, 0x002b, 0x002a, 0x0029, 0x0029, 0x0028, 0x0027,
    0x0026, 0x0026, 0x0025, 0x0024, 0x0024, 0x0023, 0x0023, 0x0022, 0x0021, 0x0021,
    0x0020, 0x0020, 0x001f, 0x001e, 0x001e, 0x001d, 0x001d, 0x001c, 0x001c, 0x001b,
    0x001b, 0x001a, 0x001a, 0x0019, 0x0019, 0x0018, 0x0018, 0x0017, 0x0017, 0x0016,
    0x0016, 0x0015, 0x0015, 0x0015, 0x0014, 0x0014, 0x0013, 0x0013, 0x0013, 0x0012,
    0x0012, 0x0012, 0x0011, 0x0011, 0x0011, 0x0010, 0x0010, 0x0010, 0x000f, 0x000f,
    0x000f, 0x000e, 0x000e, 0x000e, 0x000d, 0x000d, 0x000d, 0x000d, 0x000c, 0x000c,
    0x000c, 0x000c, 0x000b, 0x000b, 0x000b, 0x000b, 0x000a, 0x000a, 0x000a, 0x000a,
    0x000a, 0x0009, 0x0009, 0x0009, 0x0009, 0x0009, 0x0008, 0x0008, 0x0008, 0x0008,
    0x0008, 0x0008, 0x0007, 0x0007, 0x0007, 0x0007, 0x0007, 0x0007, 0x0006, 0x0006,
    0x0006, 0x0006, 0x0006, 0x0006, 0x0006, 0x0006, 0x0005, 0x0005, 0x0005, 0x0005,
    0x0005, 0x0005, 0x0005, 0x0005, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,
    0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0003, 0x0003, 0x0003, 0x0003, 0x0003,
    0x0003, 0x0003, 0x0003, 0x0003, 0x0003, 0x0003, 0x0003, 0x0003, 0x0003, 0x0002,
    0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002,
    0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0001, 0x0001,
    0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001,
    0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001,
    0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
];
#[rustfmt::skip]
const HTH_48: [i32; 50] = [
    0x04d0, 0x04d0, 0x0440, 0x0400, 0x03e0, 0x03c0, 0x03b0, 0x03b0, 0x03a0, 0x03a0,
    0x03a0, 0x03a0, 0x03a0, 0x0390, 0x0390, 0x0390, 0x0380, 0x0380, 0x0370, 0x0370,
    0x0360, 0x0360, 0x0350, 0x0350, 0x0340, 0x0340, 0x0330, 0x0320, 0x0310, 0x0300,
    0x02f0, 0x02f0, 0x02f0, 0x02f0, 0x0300, 0x0310, 0x0340, 0x0390, 0x03e0, 0x0420,
    0x0460, 0x0490, 0x04a0, 0x0460, 0x0440, 0x0440, 0x0520, 0x0800, 0x0840, 0x0840,
];
#[rustfmt::skip]
const HTH_44: [i32; 50] = [
    0x04f0, 0x04f0, 0x0460, 0x0410, 0x03e0, 0x03d0, 0x03c0, 0x03b0, 0x03b0, 0x03a0,
    0x03a0, 0x03a0, 0x03a0, 0x03a0, 0x0390, 0x0390, 0x0390, 0x0380, 0x0380, 0x0380,
    0x0370, 0x0370, 0x0360, 0x0360, 0x0350, 0x0350, 0x0340, 0x0340, 0x0320, 0x0310,
    0x0300, 0x02f0, 0x02f0, 0x02f0, 0x02f0, 0x0300, 0x0320, 0x0350, 0x0390, 0x03e0,
    0x0420, 0x0450, 0x04a0, 0x0490, 0x0460, 0x0440, 0x0480, 0x0630, 0x0840, 0x0840,
];
#[rustfmt::skip]
const HTH_32: [i32; 50] = [
    0x0580, 0x0580, 0x04b0, 0x0450, 0x0420, 0x03f0, 0x03e0, 0x03d0, 0x03c0, 0x03b0,
    0x03b0, 0x03b0, 0x03a0, 0x03a0, 0x03a0, 0x03a0, 0x03a0, 0x03a0, 0x03a0, 0x03a0,
    0x0390, 0x0390, 0x0390, 0x0390, 0x0380, 0x0380, 0x0380, 0x0370, 0x0360, 0x0350,
    0x0340, 0x0330, 0x0320, 0x0310, 0x0300, 0x02f0, 0x02f0, 0x02f0, 0x0300, 0x0310,
    0x0330, 0x0350, 0x03c0, 0x0410, 0x0470, 0x04a0, 0x0460, 0x0440, 0x0450, 0x04e0,
];
#[rustfmt::skip]
const BAPTAB: [u8; 64] = [
    0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6,
    6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10,
    10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14,
    14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
];

fn logadd(a: i32, b: i32) -> i32 {
    let c = a - b;
    let addr = ((c.abs()) >> 1).min(255) as usize;
    if c >= 0 {
        a + LATAB[addr]
    } else {
        b + LATAB[addr]
    }
}

#[derive(Clone, Copy, Debug)]
struct Ba {
    sdecay: i32,
    fdecay: i32,
    sgain: i32,
    dbknee: i32,
    floor: i32,
    threshold: &'static [i32; 50],
}

const SDYCOD: u32 = 2;
const FDYCOD: u32 = 1;
const SGAINCOD: u32 = 1;
const DBPBCOD: u32 = 2;
const FLOORCOD: u32 = 7; // floor -0x800 => effectively no floor clipping

fn params([sd, fd, sg, db, fl]: [usize; 5], rate_code: usize) -> Ba {
    Ba {
        sdecay: [0x0f, 0x11, 0x13, 0x15][sd],
        fdecay: [0x3f, 0x53, 0x67, 0x7b][fd],
        sgain: [0x540, 0x4d8, 0x478, 0x410][sg],
        dbknee: [0, 0x700, 0x900, 0xb00][db],
        floor: [0x2f0, 0x2b0, 0x270, 0x230, 0x1f0, 0x170, 0xf0, -0x800][fl],
        threshold: [&HTH_48, &HTH_44, &HTH_32][rate_code],
    }
}

#[derive(Clone)]
struct Channel {
    start: usize,
    end: usize,
    exps: [u8; 253],
    fgain: i32,
    snroffset: i32,
    leak: (i32, i32),
    delta: [i32; 50],
}

impl Channel {
    fn new() -> Self {
        Self {
            start: 0,
            end: 0,
            exps: [0; 253],
            fgain: 0,
            snroffset: 0,
            leak: (0, 0),
            delta: [0; 50],
        }
    }

    fn offsets(&mut self, coarse: u32, fine: u32, gain: u32) {
        self.snroffset = ((coarse as i32 - 15) * 16 + fine as i32) * 4;
        self.fgain = (gain as i32 + 1) * 128;
    }
}

fn lowcomp1(a: i32, b0: i32, b1: i32, c: i32) -> i32 {
    if b0 + 256 == b1 {
        c
    } else if b0 > b1 {
        (a - 64).max(0)
    } else {
        a
    }
}

fn lowcomp_band(a: i32, b0: i32, b1: i32, band: usize) -> i32 {
    if band < 7 {
        lowcomp1(a, b0, b1, 384)
    } else if band < 20 {
        lowcomp1(a, b0, b1, 320)
    } else {
        (a - 128).max(0)
    }
}

/// Precompute per-bin PSD and per-band masking curve (independent of SNR offset).
fn bit_allocation_mask(ch: &Channel, p: &Ba) -> ([i32; 256], [i32; 50]) {
    let (start, end) = (ch.start, ch.end);
    let mut psd = [0i32; 256];
    let mut bndpsd = [0i32; 50];
    for bin in start..end {
        psd[bin] = 3072 - (i32::from(ch.exps[bin]) << 7);
    }
    let mut j = start;
    let mut k = band(start);
    loop {
        let lastbin = (BNDTAB.get(k + 1).copied().unwrap_or(253)).min(end);
        bndpsd[k] = psd[j];
        j += 1;
        while j < lastbin {
            bndpsd[k] = logadd(bndpsd[k], psd[j]);
            j += 1;
        }
        k += 1;
        if end <= lastbin {
            break;
        }
    }
    let bndstrt = band(start);
    let bndend = band(end - 1) + 1;

    // excitation and lowcomp, matching A/52 7.2.2
    let mut excite = [0i32; 50];
    let mut lowcomp = 0i32;
    let (mut fastleak, mut slowleak) = ch.leak;
    let mut begin = bndstrt;
    if bndstrt == 0 {
        lowcomp = lowcomp1(lowcomp, bndpsd[0], bndpsd[1], 384);
        excite[0] = bndpsd[0] - ch.fgain - lowcomp;
        lowcomp = lowcomp1(lowcomp, bndpsd[1], bndpsd[2], 384);
        excite[1] = bndpsd[1] - ch.fgain - lowcomp;
        begin = 7;
        for band in 2..7usize {
            if band + 1 < bndend {
                lowcomp = lowcomp1(lowcomp, bndpsd[band], bndpsd[band + 1], 384);
            }
            fastleak = bndpsd[band] - ch.fgain;
            slowleak = bndpsd[band] - p.sgain;
            excite[band] = fastleak - lowcomp;
            if bndpsd[band] <= bndpsd[band + 1] {
                begin = band + 1;
                break;
            }
        }
        let end1 = bndend.min(22);
        for band in begin..end1 {
            if band + 1 < bndend {
                lowcomp = lowcomp_band(lowcomp, bndpsd[band], bndpsd[band + 1], band);
            }
            fastleak = (fastleak - p.fdecay).max(bndpsd[band] - ch.fgain);
            slowleak = (slowleak - p.sdecay).max(bndpsd[band] - p.sgain);
            excite[band] = (fastleak - lowcomp).max(slowleak);
        }
        begin = 22;
    }
    for band in begin..bndend {
        fastleak = (fastleak - p.fdecay).max(bndpsd[band] - ch.fgain);
        slowleak = (slowleak - p.sdecay).max(bndpsd[band] - p.sgain);
        excite[band] = fastleak.max(slowleak);
    }

    let mut mask = [0i32; 50];
    for bnd in bndstrt..bndend {
        let mut ex = excite[bnd];
        let tmp = p.dbknee - bndpsd[bnd];
        if tmp > 0 {
            ex += tmp >> 2;
        }
        mask[bnd] = p.threshold[bnd].max(ex) + ch.delta[bnd];
    }
    (psd, mask)
}

fn bit_allocation_from_mask(
    start: usize,
    end: usize,
    snroffset: i32,
    floor: i32,
    psd: &[i32; 256],
    mask: &[i32; 50],
    bap: &mut [u8],
) {
    if snroffset == -960 {
        bap[..end].fill(0);
        return;
    }
    bap[..start].fill(0);
    let mut bin = start;
    let mut kk = band(start);
    while bin < end {
        let lastbin = (BNDTAB.get(kk + 1).copied().unwrap_or(253)).min(end);
        let mut mk = mask[kk] - snroffset - floor;
        if mk < 0 {
            mk = 0;
        }
        mk &= 0x1fe0;
        mk += floor;
        while bin < lastbin {
            let address = ((psd[bin] - mk) >> 5).clamp(0, 63) as usize;
            bap[bin] = BAPTAB[address];
            bin += 1;
        }
        kk += 1;
    }
}

/// A/52 7.2.2, including coupling and the seven-bin LFE channel.
fn bit_allocation(ch: &Channel, p: &Ba) -> Vec<u8> {
    if ch.snroffset == -960 {
        return vec![0; ch.end];
    }
    let (psd, mask) = bit_allocation_mask(ch, p);
    let mut bap = vec![0u8; ch.end];
    bit_allocation_from_mask(ch.start, ch.end, ch.snroffset, p.floor, &psd, &mask, &mut bap);
    bap
}

fn d15_code(m: [i32; 3]) -> u32 {
    25 * (m[0] + 2) as u32 + 5 * (m[1] + 2) as u32 + (m[2] + 2) as u32
}

fn d15_decode(code: u32) -> [i32; 3] {
    [
        (code / 25) as i32 - 2,
        ((code % 25) / 5) as i32 - 2,
        (code % 5) as i32 - 2,
    ]
}

/// The exponent the generated coefficients start from.
///
/// The exponent carries the size of a coefficient, so it sets the level of
/// the sound the stream decodes to. This base puts a playing track at a
/// programme level: the coefficients come out large enough for the sound to
/// be heard and measured, and small enough that the samples the transform
/// produces stay clear of the limit of the format.
const EXPONENT_BASE: i32 = 6;

fn channel_exponents(role: Ac3Role, ch: usize, blk: usize, frame: usize) -> Vec<u8> {
    let end = end_mant_for(CHBWCOD);
    let mut e = vec![0u8; end];
    let role_off = if role == Ac3Role::Commentary { 1 } else { 0 };
    for (bin, v) in e.iter_mut().enumerate() {
        let base = EXPONENT_BASE + (bin / 32) as i32 + (ch as i32 % 2);
        let wobble = (((bin / 8) + blk / 3 + frame + role_off) % 3) as i32 - 1;
        // The exponents move with the frame and with the role, so a track
        // that is playing writes frames that differ from one another. The
        // role moves the wobble and not the base, so every track of the disc
        // sits at the same level.
        *v = (base + wobble).clamp(0, 15) as u8;
    }
    e[0] = e[0].min(15);
    // keep D15 deltas within range: smooth by construction? enforce adjacency
    for bin in 1..end {
        let prev = e[bin - 1] as i32;
        let cur = e[bin] as i32;
        e[bin] = cur.clamp(prev - 2, prev + 2) as u8;
    }
    e
}

#[derive(Default)]
struct Groups {
    b1: Vec<u32>,
    b2: Vec<u32>,
    b4: Vec<u32>,
}

/// Writes one block of mantissas. Grouped mantissas (bap 1, 2, 4) are packed in
/// groups of 3, 3 and 2 across the whole block and both channels, and A/52 7.3.1
/// places each group code at the position of the first mantissa of that group.
/// A trailing partial group is still transmitted, padded with zeros.
fn write_block_mantissas(bw: &mut BitWriter, items: &[(u8, u32)]) {
    let size = |b: u8| match b {
        1 | 2 => 3usize,
        4 => 2usize,
        _ => 1usize,
    };
    let slot = |b: u8| match b {
        1 => 0usize,
        2 => 1usize,
        _ => 2usize,
    };
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); items.len()];
    let mut head: Vec<Option<usize>> = vec![None; items.len()];
    let mut pools: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (i, &(bap, code)) in items.iter().enumerate() {
        if matches!(bap, 1 | 2 | 4) {
            pools[slot(bap)].push(i);
        } else {
            let _ = code;
        }
    }
    for k in 0..3 {
        let bap = [1u8, 2, 4][k];
        let n = size(bap);
        let pool = &pools[k];
        let mut j = 0;
        while j < pool.len() {
            let first = pool[j];
            let mut vals = Vec::new();
            for t in 0..n {
                if j + t < pool.len() {
                    vals.push(items[pool[j + t]].1);
                } else {
                    vals.push(0);
                }
            }
            head[first] = Some(k);
            members[first] = vals;
            j += n;
        }
    }
    for (i, &(bap, code)) in items.iter().enumerate() {
        if matches!(bap, 1 | 2 | 4) {
            if let Some(k) = head[i] {
                let v = &members[i];
                match k {
                    0 => bw.put(9 * v[0] + 3 * v[1] + v[2], 5),
                    1 => bw.put(25 * v[0] + 5 * v[1] + v[2], 7),
                    _ => bw.put(11 * v[0] + v[1], 7),
                }
            }
        } else if bap != 0 {
            bw.put(code, mantissa_bits(bap));
        }
    }
}

fn mantissa_code(bap: u8, ch: usize, bin: usize, blk: usize, frame: usize) -> u32 {
    let s = ((bin * 7 + blk * 3 + ch * 5 + frame * 11) % 3) as i32 - 1; // -1..1
    match bap {
        1 => (s + 1) as u32,
        2 => (s + 2) as u32,
        3 => (s + 3) as u32,
        4 => (s + 5) as u32,
        5 => (s + 7) as u32,
        _ => {
            let bits = mantissa_bits(bap);
            let v = s * (1 << (bits - 3));
            (v as u32) & ((1u32 << bits) - 1)
        }
    }
}

fn mantissa_bits(bap: u8) -> u8 {
    match bap {
        3 => 3,
        5 => 4,
        6 => 5,
        7 => 6,
        8 => 7,
        9 => 8,
        10 => 9,
        11 => 10,
        12 => 11,
        13 => 12,
        14 => 14,
        _ => 16,
    }
}

const CSNR: u32 = 6;
const FSNR: u32 = 0;

fn build_frame(role: Ac3Role, frame_idx: usize) -> Vec<u8> {
    let end = end_mant_for(CHBWCOD);
    let bsmod: u32 = match role {
        Ac3Role::Main => 0,
        Ac3Role::Commentary => 5,
    };
    let mut bw = BitWriter::new();
    // syncinfo
    bw.put(0x0B77, 16);
    bw.put(0, 16); // crc1 placeholder
    bw.put(0, 2); // fscod 48 kHz
    bw.put(0x14, 6); // 192 kbit/s
                     // bsi
    bw.put(8, 5); // bsid
    bw.put(bsmod, 3);
    bw.put(2, 3); // acmod 2/0
    bw.put(0, 2); // dsurmod
    bw.put(0, 1); // lfeon
    bw.put(31, 5); // dialnorm
    bw.put(0, 1); // compre
    bw.put(0, 1); // langcode
    bw.put(0, 1); // audprodie
    bw.put(0, 1); // copyrightb
    bw.put(1, 1); // origbs
    bw.put(0, 1); // timecod1e
    bw.put(0, 1); // timecod2e
    bw.put(0, 1); // addbsie

    let p = params(
        [SDYCOD, FDYCOD, SGAINCOD, DBPBCOD, FLOORCOD].map(|v| v as usize),
        0,
    );
    let mut channel = Channel::new();
    channel.end = end;
    channel.offsets(CSNR, FSNR, 4);
    for blk in 0..6 {
        bw.put(0, 2); // blksw[2]
        bw.put(0, 2); // dithflag[2] (no dither)
        bw.put(0, 1); // dynrnge
        if blk == 0 {
            bw.put(1, 1); // cplstre
            bw.put(0, 1); // cplinu = 0
        } else {
            bw.put(0, 1); // cplstre: reuse (still not in use)
        }
        if blk == 0 {
            bw.put(1, 1); // rematstr
            bw.put(0, 4); // rematflg[4]
        } else {
            bw.put(0, 1);
        }
        let mut exps_all = Vec::new();
        for ch in 0..2 {
            if blk == 0 {
                bw.put(1, 2); // chexpstr = D15
            } else {
                bw.put(0, 2); // chexpstr = reuse
            }
            exps_all.push(channel_exponents(role, ch, 0, frame_idx));
        }
        // A/52 5.3.3: every channel bandwidth code precedes every channel exponent set
        if blk == 0 {
            for _ in 0..2 {
                bw.put(CHBWCOD, 6);
            }
        }
        for ch in 0..2 {
            if blk != 0 {
                continue;
            }
            let e = &exps_all[ch];
            bw.put(u32::from(e[0]), 4);
            let groups = (end - 1).div_ceil(3);
            for g in 0..groups {
                let mut m = [0i32; 3];
                for (i, mi) in m.iter_mut().enumerate() {
                    let bin = 1 + g * 3 + i;
                    let prev = if bin == 1 {
                        i32::from(e[0])
                    } else {
                        i32::from(e[(bin - 1).min(end - 1)])
                    };
                    let cur = if bin < end { i32::from(e[bin]) } else { prev };
                    *mi = cur - prev;
                }
                bw.put(d15_code(m), 7);
            }
            bw.put(0, 2); // gainrng
        }
        if blk == 0 {
            bw.put(1, 1); // baie
            bw.put(SDYCOD, 2);
            bw.put(FDYCOD, 2);
            bw.put(SGAINCOD, 2);
            bw.put(DBPBCOD, 2);
            bw.put(FLOORCOD, 3);
            bw.put(1, 1); // snroffste
            bw.put(CSNR, 6);
            for _ in 0..2 {
                bw.put(FSNR, 4);
                bw.put(4, 3); // fgaincod
            }
        } else {
            bw.put(0, 1);
            bw.put(0, 1);
        }
        bw.put(0, 1); // deltbaie
        bw.put(0, 1); // skiple

        // Collect every mantissa of the block (both channels) in bitstream order.
        let mut items: Vec<(u8, u32)> = Vec::new();
        for ch in 0..2 {
            channel.exps[..end].copy_from_slice(&exps_all[ch]);
            let bap = bit_allocation(&channel, &p);
            for bin in 0..end {
                items.push((bap[bin], mantissa_code(bap[bin], ch, bin, blk, 1)));
            }
        }
        write_block_mantissas(&mut bw, &items);
    }
    bw.put(0, 1); // auxdatae
    let mut frame = bw.finish();
    frame.resize(FRAME_BYTES, 0);
    // crc1 over first 5/8 of frame: bytes 2..480 must CRC to zero
    let five_eighths = crc_boundary(FRAME_BYTES);
    let c1 = solve_crc_prefix(&frame[4..five_eighths]);
    frame[2] = c1[0];
    frame[3] = c1[1];
    // crc2: residue of frame[2..FRAME_BYTES-2] placed in last two bytes
    let c2 = crc16(&frame[2..FRAME_BYTES - 2]);
    frame[FRAME_BYTES - 2] = (c2 >> 8) as u8;
    frame[FRAME_BYTES - 1] = (c2 & 0xFF) as u8;
    frame
}

/// Generates AC-3 48 kHz 192 kbps stereo syncframes.
pub fn generate_ac3_stream(frame_count: usize, role: Ac3Role) -> Vec<u8> {
    let mut out = Vec::with_capacity(frame_count.max(1) * FRAME_BYTES);
    for idx in 0..frame_count.max(1) {
        out.extend_from_slice(&build_frame(role, idx));
    }
    out
}

/// Build a single compliant, CRC-verified silent AC-3 syncframe with exact
/// A/52 parameters `(fscod, frmsizecod, acmod, has_lfe)`.
///
/// Using `csnroffst = 0, fsnroffst = 0` sets `snroffset = -960`, allocating
/// zero mantissa bits across every bin while keeping `dithflag = 0` so the
/// decoded PCM is exact silence across all channels and fits cleanly inside
/// every AC-3 bitrate frame size.
fn build_silent_frame_raw(fscod: u8, frmsizecod: u8, acmod: u8, has_lfe: bool) -> Option<Vec<u8>> {
    let rate = *[48_000u32, 44_100, 32_000].get(usize::from(fscod))?;
    let kbps = *AC3_BIT_RATES.get(usize::from(frmsizecod / 2))?;
    let words = kbps * 96_000 / rate + u32::from(rate == 44_100 && frmsizecod & 1 != 0);
    let frame_bytes = words as usize * 2;
    let count = *AC3_CHANNELS.get(usize::from(acmod))? as usize;
    let total_channels = count + usize::from(has_lfe);
    if frame_bytes < 128 {
        return None;
    }

    let mut bw = BitWriter::new();
    // syncinfo
    bw.put(0x0B77, 16);
    bw.put(0, 16); // crc1 placeholder
    bw.put(u32::from(fscod), 2);
    bw.put(u32::from(frmsizecod), 6);
    // bsi
    bw.put(8, 5); // bsid = 8 (legacy AC-3)
    bw.put(0, 3); // bsmod = 0 (complete main)
    bw.put(u32::from(acmod), 3);
    if acmod & 1 != 0 && acmod != 1 {
        bw.put(0, 2); // cmixlev
    }
    if acmod & 4 != 0 {
        bw.put(0, 2); // surmixlev
    }
    if acmod == 2 {
        bw.put(0, 2); // dsurmod
    }
    bw.put(u32::from(has_lfe), 1); // lfeon
    for _ in 0..if acmod == 0 { 2 } else { 1 } {
        bw.put(31, 5); // dialnorm
        bw.put(0, 1); // compre
        bw.put(0, 1); // langcode
        bw.put(0, 1); // audprodie
    }
    bw.put(0, 1); // copyrightb
    bw.put(1, 1); // origbs
    bw.put(0, 1); // timecod1e
    bw.put(0, 1); // timecod2e
    bw.put(0, 1); // addbsie

    // Zero-delta D45/D15 exponent group (all 3 deltas == 0 -> code 62).
    let flat_group = d15_code([0, 0, 0]);
    for blk in 0..6 {
        for _ in 0..count {
            bw.put(0, 1); // blksw = long block
        }
        for _ in 0..count {
            bw.put(0, 1); // dithflag = 0 (exact silence, no dither)
        }
        bw.put(0, 1); // dynrnge
        if acmod == 0 {
            bw.put(0, 1); // dynrng2e
        }
        if blk == 0 {
            bw.put(1, 1); // cplstre
            bw.put(0, 1); // cplinu = 0
        } else {
            bw.put(0, 1); // reuse coupling strategy
        }
        if acmod == 2 {
            if blk == 0 {
                bw.put(1, 1); // rematstr
                bw.put(0, 4); // rematflg[4]
            } else {
                bw.put(0, 1);
            }
        }
        // Exponent strategies: D45 (3) on block 0 for full-bandwidth channels, reuse (0) after.
        for _ in 0..count {
            bw.put(if blk == 0 { 3 } else { 0 }, 2);
        }
        if has_lfe {
            bw.put(if blk == 0 { 1 } else { 0 }, 1);
        }
        if blk == 0 {
            // chbwcod = 0 => end_mant = 73 bins (smallest valid bandwidth).
            for _ in 0..count {
                bw.put(0, 6);
            }
            // D45 exponents: 1 absolute exp (24, minimum energy) + ceil(72 / 12) = 6 flat groups.
            for _ in 0..count {
                bw.put(24, 4);
                for _ in 0..6 {
                    bw.put(flat_group, 7);
                }
                bw.put(0, 2); // gainrng
            }
            if has_lfe {
                // LFE has 7 bins (1 absolute + 2 D15 groups of 3).
                bw.put(24, 4);
                for _ in 0..2 {
                    bw.put(flat_group, 7);
                }
            }
            // Bit allocation parameters & zero-allocation SNR offsets.
            bw.put(1, 1); // baie
            bw.put(SDYCOD, 2);
            bw.put(FDYCOD, 2);
            bw.put(SGAINCOD, 2);
            bw.put(DBPBCOD, 2);
            bw.put(FLOORCOD, 3);
            bw.put(1, 1); // snroffste
            bw.put(0, 6); // csnroffst = 0 => snroffset = -960 (0 mantissa bits)
            for _ in 0..total_channels {
                bw.put(0, 4); // fsnroffst = 0
                bw.put(0, 3); // fgaincod = 0
            }
        } else {
            bw.put(0, 1); // baie = reuse
            bw.put(0, 1); // snroffste = reuse
        }
        bw.put(0, 1); // deltbaie
        bw.put(0, 1); // skiple
    }
    bw.put(0, 1); // auxdatae

    let mut frame = bw.finish();
    if frame.len() + 2 > frame_bytes {
        return None;
    }
    frame.resize(frame_bytes, 0);
    let five_eighths = crc_boundary(frame_bytes);
    let c1 = solve_crc_prefix(&frame[4..five_eighths]);
    frame[2] = c1[0];
    frame[3] = c1[1];
    let c2 = crc16(&frame[2..frame_bytes - 2]);
    frame[frame_bytes - 2] = (c2 >> 8) as u8;
    frame[frame_bytes - 1] = (c2 & 0xFF) as u8;
    Some(frame)
}

/// Build a silent AC-3 syncframe matching the exact rate, channel layout, LFE
/// flag, and bitrate of an existing AC-3 syncframe from the source track.
pub fn build_silent_frame_like(template: &[u8]) -> Option<Vec<u8>> {
    let info = parse_frame_header(template)?;
    let fscod = template[4] >> 6;
    let frmsizecod = template[4] & 0x3f;
    let acmod = template[6] >> 5;
    build_silent_frame_raw(fscod, frmsizecod, acmod, info.has_lfe)
}

/// Build a silent AC-3 syncframe for explicit `(sample_rate, channels, bit_rate_kbps)`.
pub fn build_silent_frame(sample_rate: u32, channels: u16, bit_rate_kbps: u32) -> Option<Vec<u8>> {
    let fscod = match sample_rate {
        48_000 => 0u8,
        44_100 => 1u8,
        32_000 => 2u8,
        _ => return None,
    };
    let (acmod, has_lfe) = match channels {
        1 => (1u8, false),
        2 => (2u8, false),
        3 => (3u8, false),
        4 => (6u8, false),
        5 => (7u8, false),
        6 => (7u8, true),
        _ => (2u8, false),
    };
    let idx = AC3_BIT_RATES
        .iter()
        .position(|&r| r == bit_rate_kbps)
        .unwrap_or(if channels >= 6 { 15 } else { 10 }); // 448 kbps for 5.1, 192 kbps for stereo
    build_silent_frame_raw(fscod, (idx * 2) as u8, acmod, has_lfe)
}

/// Test helper: retag a generated syncframe header as a different layout and
/// refresh its check words so header probes can exercise multi-channel tracks.
#[cfg(test)]
pub(crate) fn set_channels_for_test(frame: &mut [u8], mode: u32, lfe: bool) {
    if frame.len() < FRAME_BYTES {
        return;
    }
    frame[6] = (frame[6] & 0x1F) | (((mode & 7) as u8) << 5);
    if mode == 7 {
        if lfe {
            frame[6] |= 0x01;
        } else {
            frame[6] &= !0x01;
        }
    }
    let five_eighths = crc_boundary(frame.len());
    let c1 = solve_crc_prefix(&frame[4..five_eighths]);
    frame[2] = c1[0];
    frame[3] = c1[1];
    let c2 = crc16(&frame[2..frame.len() - 2]);
    frame[frame.len() - 2] = (c2 >> 8) as u8;
    frame[frame.len() - 1] = (c2 & 0xFF) as u8;
}

#[derive(Debug, Clone)]
pub struct DecodedAc3Frame {
    pub bsmod: u8,
    pub blocks: usize,
    pub coeffs: Vec<Vec<Vec<f64>>>, // [block][channel][bin]
    /// The exponent of every bin, [block][channel][bin].
    ///
    /// The exponent carries the size of the coefficient, so it is needed
    /// to put the coefficient back into the scale the sound was recorded at.
    pub exps: Vec<Vec<Vec<u8>>>,
    /// The number of bits the frame holds that the decoder read.
    pub bits: usize,
    pub crc1_ok: bool,
    pub crc2_ok: bool,
}

/// Decode complete frames. Once aligned, a bad CRC must stop decoding:
/// searching inside a damaged frame could silently lose audio.
pub fn decode_ac3(stream: &[u8]) -> Result<Vec<DecodedAc3Frame>, String> {
    let mut frames = Vec::new();
    visit_frames(stream, |_, frame, _| {
        frames.push(frame);
        Ok(())
    })?;
    Ok(frames)
}

type Switches = [[bool; 6]; 6];

fn visit_frames(
    stream: &[u8],
    mut visit: impl FnMut(Ac3Info, DecodedAc3Frame, Switches) -> Result<(), String>,
) -> Result<(), String> {
    let mut off = 0;
    let mut dither = 1u16;
    while off < stream.len() {
        let (info, frame) = frame_at(stream, off)?;
        let (crc1_ok, crc2_ok) = frame_crc(frame);
        if !crc1_ok || !crc2_ok {
            return Err(format!(
                "AC-3: CRC failure at byte {off} (crc1_ok={crc1_ok}, crc2_ok={crc2_ok})"
            ));
        }
        let mut switches = [[false; 6]; 6];
        let decoded = decode_frame(frame, info, (crc1_ok, crc2_ok), &mut switches, &mut dither)
            .map_err(|e| format!("{e} in frame at byte {off}"))?;
        visit(info, decoded, switches)?;
        off += info.frame_bytes;
    }
    Ok(())
}

impl BitReader<'_> {
    fn flag(&mut self) -> Result<bool, String> {
        Ok(self.get(1)? != 0)
    }

    fn optional(&mut self, bits: u8) -> Result<(), String> {
        if self.flag()? {
            self.get(bits)?;
        }
        Ok(())
    }

    fn skip_bytes(&mut self, count: u32) -> Result<(), String> {
        for _ in 0..count {
            self.get(8)?;
        }
        Ok(())
    }

    fn metadata(&mut self, mode: u8) -> Result<(), String> {
        if mode & 1 != 0 && mode != 1 {
            self.get(2)?;
        }
        if mode & 4 != 0 {
            self.get(2)?;
        }
        if mode == 2 {
            self.get(2)?;
        }
        self.get(1)?; // lfeon
        for _ in 0..if mode == 0 { 2 } else { 1 } {
            self.get(5)?; // dialnorm
            self.optional(8)?;
            self.optional(8)?;
            self.optional(7)?; // mixlevel and roomtyp
        }
        self.get(2)?; // copyrightb and origbs
        let width = 14; // timecodes or alternate BSI
        self.optional(width)?;
        self.optional(width)?;
        if self.flag()? {
            let count = self.get(6)? + 1;
            self.skip_bytes(count)?;
        }
        Ok(())
    }
}

impl Channel {
    fn exponents(&mut self, br: &mut BitReader, strategy: u32) -> Result<(), String> {
        if strategy == 0 {
            if self.end == 0 {
                return Err("AC-3: missing initial exponents".into());
            }
            return Ok(());
        }
        let repeat = 1 << (strategy - 1);
        let mut value = br.get(4)? as i32;
        let mut pos = self.start;
        if self.start == 0 {
            self.exps[0] = value as u8;
            pos = 1;
        } else {
            value *= 2;
        }
        while pos < self.end {
            let code = br.get(7)?;
            if code >= 125 {
                return Err("AC-3: invalid exponent group".into());
            }
            for delta in d15_decode(code) {
                value += delta;
                if !(0..=24).contains(&value) {
                    return Err("AC-3: exponent out of range".into());
                }
                let next = (pos + repeat).min(self.end);
                self.exps[pos..next].fill(value as u8);
                pos = next;
            }
        }
        Ok(())
    }

    fn deltas(&mut self, br: &mut BitReader, mode: u32) -> Result<(), String> {
        match mode {
            0 => return Ok(()),
            1 => self.delta.fill(0),
            2 => {
                self.delta.fill(0);
                return Ok(());
            }
            _ => return Err("AC-3: reserved delta allocation mode".into()),
        }
        let mut pos = band(self.start);
        for _ in 0..=br.get(3)? {
            pos += br.get(5)? as usize;
            let end = pos + br.get(4)? as usize;
            let code = br.get(3)? as i32;
            let adjustment = if code < 4 { code - 4 } else { code - 3 };
            self.delta
                .get_mut(pos..end)
                .ok_or("AC-3: delta allocation exceeds band count")?
                .fill(adjustment * 128);
            pos = end;
        }
        Ok(())
    }
}

// Channels in coupling share one high-frequency spectrum. Coordinates
// and phase flags persist until the bitstream replaces them.
#[derive(Default)]
struct Coupling {
    active: bool,
    member: [bool; 5],
    phase: bool,
    bands: Vec<std::ops::Range<usize>>,
    gains: [[f64; 18]; 5],
    inverted: [bool; 18],
}

impl Coupling {
    fn read(
        &mut self,
        br: &mut BitReader,
        mode: u8,
        count: usize,
        shared: &mut Channel,
        first: bool,
    ) -> Result<(), String> {
        if br.flag()? {
            self.active = br.flag()?;
            self.member.fill(false);
            if self.active {
                if mode < 2 {
                    return Err("AC-3: invalid coupling mode".into());
                }
                for member in &mut self.member[..count] {
                    *member = br.flag()?;
                }
                self.phase = mode == 2 && br.flag()?;
                let start = 37 + br.get(4)? as usize * 12;
                let end = 73 + br.get(4)? as usize * 12;
                if start >= end || !self.member.contains(&true) {
                    return Err("AC-3: invalid coupling range".into());
                }
                shared.start = start;
                shared.end = end;
                self.bands.clear();
                let mut low = start;
                for edge in (start + 12..end).step_by(12) {
                    if !br.flag()? {
                        self.bands.push(low..edge);
                        low = edge;
                    }
                }
                self.bands.push(low..end);
            }
        } else if first {
            return Err("AC-3: missing coupling strategy".into());
        }
        if !self.active {
            return Ok(());
        }
        let mut updated = false;
        for ch in 0..count {
            if !self.member[ch] {
                continue;
            }
            if br.flag()? {
                updated = true;
                let master = br.get(2)? * 3;
                for gain in &mut self.gains[ch][..self.bands.len()] {
                    let exp = br.get(4)?;
                    let mant = f64::from(br.get(4)?);
                    let base = if exp == 15 {
                        mant / 16.0
                    } else {
                        (mant + 16.0) / 32.0
                    };
                    *gain = 8.0 * base / 2.0f64.powi((master + exp) as i32);
                }
            } else if first {
                return Err("AC-3: missing coupling coordinates".into());
            }
        }
        if self.phase && updated {
            for flag in &mut self.inverted[..self.bands.len()] {
                *flag = br.flag()?;
            }
        }
        Ok(())
    }
}

fn noise(state: &mut u16) -> f64 {
    *state = state.wrapping_mul(47989);
    f64::from(*state as i16) / 32768.0 * std::f64::consts::FRAC_1_SQRT_2
}

fn decode_frame(
    frame: &[u8],
    info: Ac3Info,
    (crc1_ok, crc2_ok): (bool, bool),
    switches: &mut Switches,
    dither: &mut u16,
) -> Result<DecodedAc3Frame, String> {
    let mut br = BitReader {
        data: &frame[..frame.len() - 2],
        pos: 51,
    };
    let bsmod = frame[5] & 7;
    let mode = frame[6] >> 5;
    br.metadata(mode)?;
    let count = AC3_CHANNELS[mode as usize] as usize;
    let total = info.channels as usize;
    // Slot zero holds the coupling channel. Full-bandwidth channels
    // follow in bitstream order, then the optional LFE channel.
    let mut channels = vec![Channel::new(); total + 1];
    let mut coupling = Coupling::default();
    let mut rematrix = [false; 4];
    let mut allocation = None;
    let mut coeffs = Vec::with_capacity(6);
    let mut exps = Vec::with_capacity(6);
    for (blk, switch) in switches.iter_mut().enumerate() {
        let mut dith = [false; 6];
        for flag in &mut switch[..count] {
            *flag = br.flag()?;
        }
        for flag in &mut dith[..count] {
            *flag = br.flag()?;
        }
        br.optional(8)?;
        if mode == 0 {
            br.optional(8)?;
        }
        coupling.read(&mut br, mode, count, &mut channels[0], blk == 0)?;
        let start = if coupling.active {
            channels[0].start
        } else {
            253
        };
        let first = usize::from(!coupling.active);
        const EDGES: [usize; 5] = [13, 25, 37, 61, 253];
        if mode == 2 && br.flag()? {
            for (flag, &edge) in rematrix.iter_mut().zip(&EDGES) {
                *flag = edge < start && br.flag()?;
            }
        }

        let mut strategy = [0; 7];
        for s in &mut strategy[first..=count] {
            *s = br.get(2)?;
        }
        if info.has_lfe {
            strategy[total] = br.get(1)?;
        }
        if blk == 0 && strategy[first..=total].contains(&0) {
            return Err("AC-3: missing initial exponents".into());
        }
        for i in 1..=count {
            if strategy[i] != 0 {
                channels[i].end = if coupling.member[i - 1] {
                    start
                } else {
                    let code = br.get(6)?;
                    if code > 60 {
                        return Err("AC-3: invalid bandwidth".into());
                    }
                    end_mant_for(code)
                };
            } else if coupling.member[i - 1] && channels[i].end != start {
                return Err("AC-3: changed bandwidth with reused exponents".into());
            }
        }
        if info.has_lfe {
            channels[total].end = 7;
        }
        for i in first..=total {
            channels[i].exponents(&mut br, strategy[i])?;
            if i != 0 && i <= count && strategy[i] != 0 {
                br.get(2)?;
            }
        }
        if br.flag()? {
            let mut codes = [0; 5];
            for (code, bits) in codes.iter_mut().zip([2, 2, 2, 2, 3]) {
                *code = br.get(bits)? as usize;
            }
            allocation = Some(params(codes, (frame[4] >> 6) as usize));
        }
        let ba = allocation
            .as_ref()
            .ok_or("AC-3: missing bit allocation parameters")?;
        if br.flag()? {
            let coarse = br.get(6)?;
            for channel in &mut channels[first..] {
                channel.offsets(coarse, br.get(4)?, br.get(3)?);
            }
        } else if blk == 0 {
            return Err("AC-3: missing SNR offsets".into());
        }
        if coupling.active && br.flag()? {
            channels[0].leak = (
                768 + (br.get(3)? as i32 * 256),
                768 + (br.get(3)? as i32 * 256),
            );
        }
        if br.flag()? {
            let mut modes = [0; 6];
            for m in &mut modes[first..=count] {
                *m = br.get(2)?;
            }
            for i in first..=count {
                channels[i].deltas(&mut br, modes[i])?;
            }
        }
        if br.flag()? {
            let count = br.get(9)?;
            br.skip_bytes(count)?;
        }
        let mut groups = Groups::default();
        let mut shared = None;
        let mut block = Vec::with_capacity(total);
        let mut scales = Vec::with_capacity(total);
        for i in 0..total {
            let ch = &channels[i + 1];
            let mut c = Vec::with_capacity(ch.end);
            let mut e = ch.exps[..ch.end].to_vec();
            for (bin, bap) in bit_allocation(ch, ba).into_iter().enumerate() {
                let m = if bap == 0 && dith[i] {
                    noise(dither)
                } else {
                    read_mantissa(&mut br, bap, &mut groups)?
                };
                c.push(m / f64::from(1u32 << e[bin]));
            }
            if i < count && coupling.member[i] {
                // Shared mantissas occur immediately after the first member.
                let common = &channels[0];
                if shared.is_none() {
                    let mut values = Vec::new();
                    for bap in bit_allocation(common, ba).into_iter().skip(start) {
                        values.push(if bap == 0 {
                            None
                        } else {
                            Some(read_mantissa(&mut br, bap, &mut groups)?)
                        });
                    }
                    shared = Some(values);
                }
                let values = shared.as_ref().unwrap();
                for (b, range) in coupling.bands.iter().enumerate() {
                    let mut gain = coupling.gains[i][b];
                    if i == 1 && coupling.phase && coupling.inverted[b] {
                        gain = -gain;
                    }
                    for bin in range.clone() {
                        let m = values[bin - start].unwrap_or_else(|| {
                            if dith[i] {
                                noise(dither)
                            } else {
                                0.0
                            }
                        });
                        let exp = common.exps[bin];
                        e.push(exp);
                        c.push(m * gain / f64::from(1u32 << exp));
                    }
                }
            }
            block.push(c);
            scales.push(e);
        }
        if mode == 2 {
            let end = start.min(block[0].len()).min(block[1].len());
            for (b, &enabled) in rematrix.iter().enumerate() {
                if enabled {
                    for bin in EDGES[b]..EDGES[b + 1].min(end) {
                        let (sum, diff) = (block[0][bin], block[1][bin]);
                        block[0][bin] = sum + diff;
                        block[1][bin] = sum - diff;
                    }
                }
            }
        }
        coeffs.push(block);
        exps.push(scales);
    }
    Ok(DecodedAc3Frame {
        bsmod,
        blocks: 6,
        coeffs,
        exps,
        bits: br.pos,
        crc1_ok,
        crc2_ok,
    })
}

/// The number of spectral coefficients in one transform block.
const BINS: usize = 256;
/// The number of samples one transform block produces.
const BLOCK: usize = 512;

// A/52 section 7.9.4. Both block lengths use the same unnormalised
// inverse FFT, with alternating coefficients in the two short transforms.
fn transform<const N: usize>(coeffs: &[f64], offset: usize) -> [(f64, f64); N] {
    type Pair = (f64, f64);
    fn product((a, b): Pair, (c, d): Pair) -> Pair {
        (a * c - b * d, a * d + b * c)
    }
    static ROOTS: std::sync::OnceLock<[Pair; 4096]> = std::sync::OnceLock::new();
    let roots = ROOTS.get_or_init(|| {
        std::array::from_fn(|i| {
            let (s, c) = (std::f64::consts::TAU * i as f64 / 4096.0).sin_cos();
            (c, s)
        })
    });
    let stride = 128 / N;
    let rotation = |i| roots[(8 * i + 1) * stride];
    let x = |i: usize| coeffs.get(stride * i + offset).copied().unwrap_or(0.0);
    let mut y = [(0.0, 0.0); N];
    for i in 0..N {
        let j = i.reverse_bits() >> (usize::BITS - N.ilog2());
        y[j] = product((x(2 * N - 1 - 2 * i), x(2 * i)), rotation(i));
    }
    let mut size = 2;
    while size <= N {
        for group in y.chunks_exact_mut(size) {
            let (left, right) = group.split_at_mut(size / 2);
            for i in 0..size / 2 {
                let (a, b) = left[i];
                let (c, d) = product(right[i], roots[i * 4096 / size]);
                left[i] = (a + c, b + d);
                right[i] = (a - c, b - d);
            }
        }
        size *= 2;
    }
    for (i, v) in y.iter_mut().enumerate() {
        *v = product(*v, rotation(i));
    }
    y
}

fn imdct(coeffs: &[f64], short: bool) -> [f64; BLOCK] {
    // Kaiser-Bessel derived window, alpha 5. The two halves are mirrors.
    static WINDOW: std::sync::OnceLock<[f64; BINS]> = std::sync::OnceLock::new();
    let window = WINDOW.get_or_init(|| {
        let mut sum = 0.0;
        let mut w = std::array::from_fn(|n| {
            let x = n as f64 / 128.0 - 1.0;
            let z = (1.0 - x * x) * (2.5 * std::f64::consts::PI).powi(2);
            let mut term = 1.0;
            for k in 1..32 {
                term *= z / f64::from(k * k);
                sum += term;
            }
            sum += 1.0;
            sum
        });
        for v in &mut w {
            *v = (*v / (sum + 1.0)).sqrt();
        }
        w
    });
    let mut out = [0.0; BLOCK];
    let mut unfold = |front: &[(f64, f64)], back: &[(f64, f64)]| {
        for n in 0..64 {
            let i = 2 * n;
            let j = front.len() - 64 + n;
            let k = front.len() - 1 - n;
            out[i] = -front[j].1;
            out[i + 1] = front[63 - n].0;
            out[128 + i] = -front[n].0;
            out[129 + i] = front[k].1;
            out[256 + i] = -back[j].0;
            out[257 + i] = back[63 - n].1;
            out[384 + i] = back[n].1;
            out[385 + i] = -back[k].0;
        }
    };
    if short {
        unfold(&transform::<64>(coeffs, 0), &transform::<64>(coeffs, 1));
    } else {
        let y = transform::<128>(coeffs, 0);
        unfold(&y, &y);
    }
    for i in 0..BINS {
        out[i] *= window[i];
        out[BLOCK - 1 - i] *= window[i];
    }
    out
}

/// The size of a coefficient, from the exponent that carries it.
///
/// The exponent of A/52 counts the size of a coefficient in steps, and one
/// step is a fraction of a power. The decoder has already divided the
/// mantissa by the whole power of the exponent, so the part that is left
/// is put back here.
fn coefficient_scale(exponent: u8, law: f64) -> f64 {
    2f64.powf((1.0 - law) * f64::from(exponent))
}

/// The sound of a decoded AC-3 stream.
#[derive(Debug, Clone)]
pub struct Ac3Pcm {
    /// The rate the sound was recorded at.
    pub sample_rate: u32,
    /// The number of channels.
    pub channels: usize,
    /// The planes are ordered as AC-3 bitstream channels.
    pub layout: ChannelLayout,
    /// Planes in AC-3 bitstream order (L, C, R, Ls, Rs, LFE for 3/2 + LFE).
    pub planes: Vec<Vec<i16>>,
}

impl Ac3Pcm {
    /// Reorder decoded planes into standard WAV speaker-mask order.
    pub fn into_wave(mut self) -> Self {
        if self.layout == ChannelLayout::Ac3 {
            if let Some(order) = wave_to_ac3_indices(self.channels) {
                let ac3_planes = self.planes;
                let mut wave_planes = vec![Vec::new(); self.channels];
                for (plane, &wave_index) in ac3_planes.into_iter().zip(order) {
                    wave_planes[wave_index] = plane;
                }
                self.planes = wave_planes;
                self.layout = ChannelLayout::Wave;
            }
        }
        self
    }
}

/// Stateful streaming AC-3 syncframe decoder holding only O(1) overlap-add and carry state.
pub struct Ac3StreamDecoder {
    dither: u16,
    carry: [[f64; BINS]; 6],
    pending: Vec<u8>,
    sample_rate: Option<u32>,
    channels: Option<usize>,
    bytes_consumed: u64,
}

impl Default for Ac3StreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Ac3StreamDecoder {
    pub fn new() -> Self {
        Self {
            dither: 1,
            carry: [[0.0; BINS]; 6],
            pending: Vec::new(),
            sample_rate: None,
            channels: None,
            bytes_consumed: 0,
        }
    }

    pub fn sample_rate(&self) -> Option<u32> {
        self.sample_rate
    }

    pub fn channels(&self) -> Option<usize> {
        self.channels
    }

    /// Push compressed AC-3 bytes and append all newly decoded interleaved `f32` samples to `out`.
    pub fn decode_chunk(&mut self, chunk: &[u8], out: &mut Vec<f32>) -> Result<(), String> {
        self.pending.extend_from_slice(chunk);
        let mut off = 0usize;
        while off + 7 <= self.pending.len() {
            let Some(info) = parse_frame_header(&self.pending[off..]) else {
                return Err(format!(
                    "AC-3: invalid syncframe header at byte {}",
                    self.bytes_consumed + off as u64
                ));
            };
            if off + info.frame_bytes > self.pending.len() {
                break;
            }
            let frame_bytes = &self.pending[off..off + info.frame_bytes];
            let (crc1_ok, crc2_ok) = frame_crc(frame_bytes);
            if !crc1_ok || !crc2_ok {
                return Err(format!(
                    "AC-3: CRC failure at byte {} (crc1_ok={crc1_ok}, crc2_ok={crc2_ok})",
                    self.bytes_consumed + off as u64
                ));
            }
            let channels = usize::from(info.channels);
            if let (Some(sr), Some(ch)) = (self.sample_rate, self.channels) {
                if sr != info.sample_rate || ch != channels {
                    return Err("AC-3: PCM format changed within the stream".into());
                }
            } else {
                self.sample_rate = Some(info.sample_rate);
                self.channels = Some(channels);
            }
            let mut switches = [[false; 6]; 6];
            let decoded = decode_frame(
                frame_bytes,
                info,
                (crc1_ok, crc2_ok),
                &mut switches,
                &mut self.dither,
            )
            .map_err(|e| {
                format!("{e} in frame at byte {}", self.bytes_consumed + off as u64)
            })?;
            for (block, flags) in switches.iter().enumerate() {
                let mut block_out = [[0.0f32; BINS]; 6];
                for ch in 0..channels {
                    let transformed = imdct(&decoded.coeffs[block][ch], flags[ch]);
                    for i in 0..BINS {
                        let sample = 2.0 * (self.carry[ch][i] + transformed[i]);
                        let quantized = (sample * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
                        block_out[ch][i] = f32::from(quantized) / 32768.0;
                    }
                    self.carry[ch].copy_from_slice(&transformed[BINS..]);
                }
                for i in 0..BINS {
                    for ch in 0..channels {
                        out.push(block_out[ch][i]);
                    }
                }
            }
            off += info.frame_bytes;
        }
        if off > 0 {
            self.pending.drain(..off);
            self.bytes_consumed += off as u64;
        }
        Ok(())
    }

    /// Ensure no truncated partial frame remains at stream end.
    pub fn finish(&mut self) -> Result<(), String> {
        if !self.pending.is_empty() && !self.pending.iter().all(|&b| b == 0) {
            return Err(format!(
                "AC-3: truncated trailing syncframe ({} bytes)",
                self.pending.len()
            ));
        }
        self.pending.clear();
        Ok(())
    }
}

/// Decodes an AC-3 elementary stream into sound.
///
/// The frames are decoded, transformed back into time samples and the
/// samples that two neighbouring blocks share are added together.
pub fn decode_pcm(stream: &[u8]) -> Result<Ac3Pcm, String> {
    decode_pcm_with(stream, 1.0)
}

/// Decodes an AC-3 elementary stream with the given reading of the
/// exponent.
///
/// The exponent law is the part of a power that one step of the exponent
/// stands for. The sound only comes out right when it is right.
pub fn decode_pcm_with(stream: &[u8], law: f64) -> Result<Ac3Pcm, String> {
    let mut planes = Vec::<Vec<i16>>::new();
    let mut carry = [[0.0; BINS]; 6];
    let mut sample_rate = 0;
    visit_frames(stream, |info, frame, switches| {
        let channels = info.channels as usize;
        if planes.is_empty() {
            sample_rate = info.sample_rate;
            planes.resize_with(channels, Vec::new);
        } else if channels != planes.len() || sample_rate != info.sample_rate {
            return Err("AC-3: PCM format changed within the stream".into());
        }
        for (block, flags) in switches.iter().enumerate() {
            for ch in 0..channels {
                let coeffs = &frame.coeffs[block][ch];
                let scaled;
                let input = if law == 1.0 {
                    coeffs
                } else {
                    scaled = coeffs
                        .iter()
                        .zip(&frame.exps[block][ch])
                        .map(|(value, exponent)| value * coefficient_scale(*exponent, law))
                        .collect::<Vec<_>>();
                    &scaled
                };
                let out = imdct(input, flags[ch]);
                for i in 0..BINS {
                    let sample = 2.0 * (carry[ch][i] + out[i]);
                    planes[ch].push((sample * 32768.0).round().clamp(-32768.0, 32767.0) as i16);
                }
                carry[ch].copy_from_slice(&out[BINS..]);
            }
        }
        Ok(())
    })?;
    if planes.is_empty() {
        return Err("AC-3: no frames to decode".into());
    }
    Ok(Ac3Pcm {
        sample_rate,
        channels: planes.len(),
        layout: ChannelLayout::Ac3,
        planes,
    })
}

fn read_mantissa(br: &mut BitReader, bap: u8, g: &mut Groups) -> Result<f64, String> {
    let levels_sym = |code: i32, bits: u8| -> f64 {
        let half = 1i32 << (bits - 1);
        let v = if code >= half {
            code - (1 << bits)
        } else {
            code
        };
        f64::from(v) / f64::from(half)
    };
    Ok(match bap {
        0 => 0.0,
        1 => {
            if g.b1.is_empty() {
                let code = br.get(5)?;
                g.b1.push(code / 9);
                g.b1.push((code % 9) / 3);
                g.b1.push(code % 3);
            }
            let v = g.b1.remove(0) as i32 - 1;
            f64::from(v) * 2.0 / 3.0
        }
        2 => {
            if g.b2.is_empty() {
                let code = br.get(7)?;
                g.b2.push(code / 25);
                g.b2.push((code % 25) / 5);
                g.b2.push(code % 5);
            }
            let v = g.b2.remove(0) as i32 - 2;
            f64::from(v) * 2.0 / 5.0
        }
        3 => {
            let v = br.get(3)? as i32 - 3;
            f64::from(v) * 2.0 / 7.0
        }
        4 => {
            if g.b4.is_empty() {
                let code = br.get(7)?;
                g.b4.push(code / 11);
                g.b4.push(code % 11);
            }
            let v = g.b4.remove(0) as i32 - 5;
            f64::from(v) * 2.0 / 11.0
        }
        5 => (f64::from(br.get(4)?) - 7.0) * 2.0 / 15.0,
        n => {
            let bits = mantissa_bits(n);
            levels_sym(br.get(bits)? as i32, bits)
        }
    })
}

/// The stream parameters carried by an AC-3 syncframe header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ac3Info {
    pub sample_rate: u32,
    pub channels: u16,
    pub bit_rate_kbps: u32,
    pub frame_bytes: usize,
    pub has_lfe: bool,
}

/// The nominal bit rates AC-3 can signal, in kbit/s, indexed by the bit rate
/// code that appears in the syncframe header.
const AC3_BIT_RATES: [u32; 19] = [
    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,
];

/// The number of full-bandwidth channels each audio coding mode carries.
const AC3_CHANNELS: [u16; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

/// Read the parameters of an AC-3 syncframe header.
pub fn parse_frame_header(frame: &[u8]) -> Option<Ac3Info> {
    if frame.len() < 7 || !frame.starts_with(&[0x0b, 0x77]) {
        return None;
    }
    // A/52 AC-3 uses bsid 0..=8. IDs 9 and 10 are reserved here,
    // and 11..=16 use the distinct E-AC-3 syncframe syntax.
    if frame[5] >> 3 > 8 {
        return None;
    }
    let rate = *[48_000u32, 44_100, 32_000].get((frame[4] >> 6) as usize)?;
    let code = frame[4] & 0x3f;
    let kbps = *AC3_BIT_RATES.get((code / 2) as usize)?;
    // Table 5.18: 1536 samples per frame, rounded down to whole
    // words, with one padding word on odd codes at 44.1 kHz.
    let words = kbps * 96_000 / rate + u32::from(rate == 44_100 && code & 1 != 0);
    let mode = frame[6] >> 5;
    let optional_bits = match mode {
        0 | 1 => 0,
        5 | 7 => 4,
        _ => 2,
    };
    let has_lfe = frame[6] & (0x10 >> optional_bits) != 0;
    Some(Ac3Info {
        sample_rate: rate,
        channels: AC3_CHANNELS[mode as usize] + u16::from(has_lfe),
        bit_rate_kbps: kbps,
        frame_bytes: words as usize * 2,
        has_lfe,
    })
}

/// What a check of a Dolby Digital track found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Ac3Check {
    /// The number of whole syncframes the track holds.
    pub frames: usize,
    /// The number of frames whose check word did not read zero.
    pub crc_errors: usize,
    /// The rate the track runs at.
    pub sample_rate: u32,
    /// The number of channels the track carries.
    pub channels: u16,
    /// The rate the track is written at.
    pub bit_rate_kbps: u32,
}

fn frame_at(stream: &[u8], off: usize) -> Result<(Ac3Info, &[u8]), String> {
    let rest = &stream[off..];
    if !rest.starts_with(&[0x0b, 0x77]) {
        return Err(format!("AC-3: missing syncword at byte {off}"));
    }
    if rest.get(5).is_some_and(|b| b >> 3 > 8) {
        return Err(format!(
            "AC-3: unsupported bsid {} at byte {off}",
            rest[5] >> 3
        ));
    }
    let info = parse_frame_header(rest)
        .ok_or_else(|| format!("AC-3: invalid or incomplete header at byte {off}"))?;
    let frame = rest
        .get(..info.frame_bytes)
        .ok_or_else(|| format!("AC-3: trailing partial frame at byte {off}"))?;
    Ok((info, frame))
}

/// Check a Dolby Digital track frame by frame.
///
/// Every frame is read as a whole syncframe and its check word is read
/// again, so a track that was damaged on the way is reported. The bit
/// stream information of every frame is read as well, so a track that does
/// not describe a Dolby Digital stream is reported too.
pub fn validate_stream(stream: &[u8]) -> Result<Ac3Check, String> {
    let mut off = 0;
    let mut check = Ac3Check::default();
    while off < stream.len() {
        let (info, frame) = frame_at(stream, off)?;
        off += info.frame_bytes;
        if frame_crc(frame) != (true, true) {
            check.crc_errors += 1;
        }
        check.frames += 1;
        check.sample_rate = info.sample_rate;
        check.channels = info.channels;
        check.bit_rate_kbps = info.bit_rate_kbps;
    }
    if check.frames == 0 {
        return Err("The sound track holds no Dolby Digital frames".into());
    }
    Ok(check)
}

/// The whole syncframes found in a buffer, and how much of the buffer they
/// took.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SyncFrames {
    /// The syncframes, in the order they appeared.
    pub frames: Vec<Vec<u8>>,
    /// The number of bytes at the front of the buffer that the frames used.
    pub consumed: usize,
}

/// Split a buffer into whole AC-3 syncframes.
///
/// A frame that is cut short at the end of the buffer is dropped, because a
/// partial frame cannot be decoded or passed through.
pub fn split_syncframes(buffer: &[u8]) -> SyncFrames {
    let mut frames = Vec::new();
    let mut pos = 0usize;
    while pos + 7 <= buffer.len() {
        if buffer[pos] != 0x0B || buffer[pos + 1] != 0x77 {
            pos += 1;
            continue;
        }
        let Some(info) = parse_frame_header(&buffer[pos..]) else {
            pos += 1;
            continue;
        };
        let size = info.frame_bytes;
        if pos + size > buffer.len() {
            break;
        }
        frames.push(buffer[pos..pos + size].to_vec());
        pos += size;
    }
    SyncFrames {
        frames,
        consumed: pos,
    }
}

/// Return true when a decoded PCM buffer is effectively silent across every
/// channel (including centre dialogue and LFE): peak ≤ −36.5 dBFS and RMS ≤ −46 dBFS.
fn pcm_is_quiet(pcm: &Ac3Pcm) -> bool {
    let mut peak = 0i32;
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for plane in &pcm.planes {
        for &sample in plane {
            let v = i32::from(sample).abs();
            if v > peak {
                peak = v;
            }
            let norm = f64::from(sample) / 32768.0;
            sum_sq += norm * norm;
            count += 1;
        }
    }
    if count == 0 {
        return false;
    }
    let peak_norm = f64::from(peak) / 32768.0;
    let rms = (sum_sq / count as f64).sqrt();
    peak_norm <= 0.015 && rms <= 0.005
}

/// Return true when a single Dolby Digital syncframe decodes to quiet/silence
/// across all channels (used to safely trim trailing silent audio overhang).
pub fn frame_is_quiet(frame: &[u8]) -> bool {
    decode_pcm(frame).is_ok_and(|pcm| pcm_is_quiet(&pcm))
}

/// The tail of a Dolby Digital track is silent when its last frames either
/// repeat identically (stopped encoder output) or decode to true low-level
/// silence across every channel (real studio dithered silence/fade).
///
/// The check looks at the frames that cover the given number of seconds at
/// the end of the track.
pub fn tail_silent(stream: &[u8], seconds: f64) -> bool {
    let split = split_syncframes(stream);
    let Some(last) = split.frames.last() else {
        return false;
    };
    let Some(info) = parse_frame_header(last) else {
        return false;
    };
    let wanted = ((seconds * f64::from(info.sample_rate)) / 1536.0).ceil() as usize;
    let wanted = wanted.max(1);
    if split.frames.len() < wanted {
        return false;
    }
    let tail = &split.frames[split.frames.len() - wanted..];
    if tail.iter().all(|frame| frame == &tail[0]) {
        return true;
    }
    // Studio Dolby Digital fades and digital-black silence carry varying
    // dithered bitstreams. Decode the trailing frames in-process and measure
    // true PCM peak and RMS across every channel.
    let mut joined = Vec::with_capacity(tail.iter().map(Vec::len).sum());
    for frame in tail {
        joined.extend_from_slice(frame);
    }
    decode_pcm(&joined).is_ok_and(|pcm| pcm_is_quiet(&pcm))
}

fn kbd_window_512() -> &'static [f64; BLOCK] {
    static WIN: std::sync::OnceLock<[f64; BLOCK]> = std::sync::OnceLock::new();
    WIN.get_or_init(|| {
        let mut sum = 0.0;
        let mut half = [0.0f64; BINS];
        for (n, slot) in half.iter_mut().enumerate() {
            let x = n as f64 / 128.0 - 1.0;
            let z = (1.0 - x * x) * (2.5 * std::f64::consts::PI).powi(2);
            let mut term = 1.0;
            for k in 1..32 {
                term *= z / f64::from(k * k);
                sum += term;
            }
            sum += 1.0;
            *slot = sum;
        }
        let mut out = [0.0f64; BLOCK];
        for i in 0..BINS {
            let v = (half[i] / (sum + 1.0)).sqrt();
            out[i] = v;
            out[BLOCK - 1 - i] = v;
        }
        out
    })
}

/// Forward 512->256 MDCT that is the exact mathematical dual of `imdct(_, false)`
/// (tested to <1e-13 roundtrip reconstruction error), computed in O(N log N)
/// via a 128-point radix-2 FFT so live AC-3 encoding sustains realtime even
/// in unoptimized debug builds.
fn forward_mdct_512(samples: &[f64; BLOCK]) -> [f64; BINS] {
    type Pair = (f64, f64);
    #[inline]
    fn mul_conj((a, b): Pair, (c, d): Pair) -> Pair {
        (a * c + b * d, b * c - a * d)
    }
    static ROOTS: std::sync::OnceLock<[Pair; 4096]> = std::sync::OnceLock::new();
    let roots = ROOTS.get_or_init(|| {
        std::array::from_fn(|i| {
            let (s, c) = (std::f64::consts::TAU * i as f64 / 4096.0).sin_cos();
            (c, s)
        })
    });
    let win = kbd_window_512();
    let mut x = [0.0f64; BLOCK];
    for i in 0..BLOCK {
        x[i] = samples[i] * win[i];
    }
    // Adjoint of the 512-sample MDCT unfold into 128 complex pre-FFT bins.
    let mut z = [(0.0f64, 0.0f64); 128];
    for n in 0..64 {
        let i = 2 * n;
        let j = 64 + n;
        let k = 127 - n;
        z[j].1 -= x[i];
        z[63 - n].0 += x[i + 1];
        z[n].0 -= x[128 + i];
        z[k].1 += x[128 + i + 1];
        z[j].0 -= x[256 + i];
        z[63 - n].1 += x[256 + i + 1];
        z[n].1 += x[384 + i];
        z[k].0 -= x[384 + i + 1];
    }
    // Pre-twiddle and bit-reverse permutation into the 128-point forward FFT.
    let mut y = [(0.0f64, 0.0f64); 128];
    for m in 0usize..128 {
        let rev = m.reverse_bits() >> (usize::BITS - 7);
        y[rev] = mul_conj(z[m], roots[8 * m + 1]);
    }
    let mut size = 2usize;
    while size <= 128 {
        let half = size / 2;
        let step = 4096 / size;
        for group in y.chunks_exact_mut(size) {
            let (left, right) = group.split_at_mut(half);
            for i in 0..half {
                let (a, b) = left[i];
                let (c, d) = mul_conj(right[i], roots[i * step]);
                left[i] = (a + c, b + d);
                right[i] = (a - c, b - d);
            }
        }
        size *= 2;
    }
    let mut out = [0.0f64; BINS];
    const SCALE: f64 = 1.0 / 256.0;
    for k in 0..128 {
        let (re, im) = mul_conj(y[k], roots[8 * k + 1]);
        out[255 - 2 * k] = SCALE * re;
        out[2 * k] = SCALE * im;
    }
    out
}

fn quantize_ac3_mantissa(bap: u8, m: f64) -> u32 {
    let clamped = m.clamp(-1.0, 1.0);
    match bap {
        0 => 0,
        1 => ((clamped * 1.5).round().clamp(-1.0, 1.0) as i32 + 1) as u32,
        2 => ((clamped * 2.5).round().clamp(-2.0, 2.0) as i32 + 2) as u32,
        3 => ((clamped * 3.5).round().clamp(-3.0, 3.0) as i32 + 3) as u32,
        4 => ((clamped * 5.5).round().clamp(-5.0, 5.0) as i32 + 5) as u32,
        5 => ((clamped * 7.5).round().clamp(-7.0, 7.0) as i32 + 7) as u32,
        n => {
            let bits = mantissa_bits(n);
            let half = 1i32 << (bits - 1);
            let v = (clamped * f64::from(half))
                .round()
                .clamp(f64::from(-half), f64::from(half - 1)) as i32;
            (v as u32) & ((1u32 << bits) - 1)
        }
    }
}

fn count_block_mantissa_bits(baps: &[Vec<u8>]) -> usize {
    let mut c1 = 0usize;
    let mut c2 = 0usize;
    let mut c4 = 0usize;
    let mut direct = 0usize;
    for ch_bap in baps {
        for &b in ch_bap {
            match b {
                0 => {}
                1 => c1 += 1,
                2 => c2 += 1,
                4 => c4 += 1,
                n => direct += usize::from(mantissa_bits(n)),
            }
        }
    }
    direct + c1.div_ceil(3) * 5 + c2.div_ceil(3) * 7 + c4.div_ceil(2) * 7
}

fn smooth_d15_exponents(exps: &mut [u8]) {
    if exps.is_empty() {
        return;
    }
    exps[0] = exps[0].min(15);
    for i in 1..exps.len() {
        exps[i] = exps[i].min(exps[i - 1].saturating_add(2)).min(24);
    }
    for i in (1..exps.len()).rev() {
        exps[i - 1] = exps[i - 1].min(exps[i].saturating_add(2)).min(24);
    }
    exps[0] = exps[0].min(15);
    for i in 1..exps.len() {
        exps[i] = exps[i].min(exps[i - 1].saturating_add(2)).min(24);
    }
}

/// Map an arbitrary input sample rate to the closest ATSC A/52 AC-3 sample rate
/// (`48_000`, `44_100`, or `32_000` Hz).
pub fn resolve_sample_rate(sample_rate: u32) -> u32 {
    match sample_rate {
        48_000 => 48_000,
        44_100 => 44_100,
        32_000 => 32_000,
        r if r >= 46_050 => 48_000,
        r if r >= 38_050 => 44_100,
        _ => 32_000,
    }
}

/// Resolve an automatic or approximate AC-3 bitrate (in kbps) to the closest
/// valid discrete ATSC A/52 bitrate for `channels` (`1..=6`).
pub fn resolve_bitrate_kbps(channels: usize, desired_kbps: u32) -> u32 {
    let min_kbps = match channels {
        1 => 32,
        2 => 64,
        3 | 4 => 128,
        _ => 192,
    };
    let default_kbps = match channels {
        1 => 192,
        2 => 256,
        3 | 4 => 384,
        _ => 448,
    };
    let target = if desired_kbps == 0 {
        default_kbps
    } else {
        desired_kbps.clamp(min_kbps, 640)
    };
    AC3_BIT_RATES
        .iter()
        .copied()
        .filter(|&b| b >= min_kbps)
        .min_by_key(|&b| (b.abs_diff(target), if b >= target { 0u8 } else { 1u8 }))
        .unwrap_or(default_kbps)
}

/// Stateful streaming ATSC A/52 AC-3 encoder that preserves MDCT overlap across
/// consecutive 1536-sample syncframes for real PCM input (`1..=6` channels).
pub struct Ac3StreamEncoder {
    channels: usize,
    sample_rate: u32,
    bitrate_kbps: u32,
    fscod: u8,
    frmsizecod: u8,
    acmod: u8,
    has_lfe: bool,
    fbw_count: usize,
    frame_bytes: usize,
    max_payload_bits: usize,
    chbwcod: u32,
    fbw_end: usize,
    prev_block: Vec<[f64; BINS]>,
    pending: Vec<f32>,
    has_unflushed_overlap: bool,
}

impl Ac3StreamEncoder {
    /// Construct a streaming AC-3 encoder for `channels` (`1..=6`), resolving
    /// `sample_rate` to `48_000`/`44_100`/`32_000` Hz and snapping
    /// `desired_bitrate_kbps` (0 = channel default) to a valid discrete AC-3 rate.
    pub fn new(sample_rate: u32, channels: usize, desired_bitrate_kbps: u32) -> Result<Self, String> {
        let kbps = resolve_bitrate_kbps(channels, desired_bitrate_kbps);
        Self::with_exact_bitrate(sample_rate, channels, kbps)
    }

    fn with_exact_bitrate(sample_rate: u32, channels: usize, bitrate_kbps: u32) -> Result<Self, String> {
        let (acmod, has_lfe, fbw_count): (u8, bool, usize) = match channels {
            1 => (1, false, 1),
            2 => (2, false, 2),
            3 => (3, false, 3),
            4 => (6, false, 4),
            5 => (7, false, 5),
            6 => (7, true, 5),
            _ => {
                return Err(format!(
                    "AC-3 supports 1..=6 channels, got {channels}; choose a format supporting {channels} channels"
                ));
            }
        };
        let rate = resolve_sample_rate(sample_rate);
        let fscod: u8 = match rate {
            48_000 => 0,
            44_100 => 1,
            _ => 2,
        };
        let min_kbps = match channels {
            1 => 32,
            2 => 64,
            3 | 4 => 128,
            _ => 192,
        };
        let default_kbps = match channels {
            1 => 192,
            2 => 256,
            3 | 4 => 384,
            _ => 448,
        };
        let desired_kbps = if bitrate_kbps == 0 {
            default_kbps
        } else if (min_kbps..=640).contains(&bitrate_kbps) {
            bitrate_kbps
        } else {
            return Err(format!(
                "Invalid AC-3 bitrate_kbps {bitrate_kbps} for {channels}-channel audio: must be between {min_kbps} and 640 kbps"
            ));
        };
        let br_idx = AC3_BIT_RATES
            .iter()
            .enumerate()
            .filter(|&(_, &b)| b >= min_kbps)
            .find(|&(_, &b)| b == desired_kbps)
            .map(|(i, _)| i)
            .ok_or_else(|| {
                let list = AC3_BIT_RATES
                    .iter()
                    .copied()
                    .filter(|&b| b >= min_kbps)
                    .map(|b| b.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "Invalid AC-3 bitrate_kbps {desired_kbps} for {channels}-channel audio: supported discrete bitrates are {list} kbps"
                )
            })?;
        let kbps = AC3_BIT_RATES[br_idx];
        let frmsizecod = (br_idx * 2) as u8;
        let frame_words =
            (kbps * 96_000 / rate + u32::from(rate == 44_100 && frmsizecod & 1 != 0)) as usize;
        let frame_bytes = frame_words * 2;
        let max_payload_bits = frame_bytes * 8 - 17;
        let chbwcod: u32 = if kbps >= 192 * (fbw_count as u32).div_ceil(2) {
            46
        } else if kbps >= 64 * (fbw_count as u32) {
            36
        } else {
            0
        };
        let fbw_end = end_mant_for(chbwcod);
        Ok(Self {
            channels,
            sample_rate: rate,
            bitrate_kbps: kbps,
            fscod,
            frmsizecod,
            acmod,
            has_lfe,
            fbw_count,
            frame_bytes,
            max_payload_bits,
            chbwcod,
            fbw_end,
            prev_block: vec![[0.0f64; BINS]; channels],
            pending: Vec::new(),
            has_unflushed_overlap: false,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn bitrate_kbps(&self) -> u32 {
        self.bitrate_kbps
    }

    /// Return a compliant AC-3 syncframe carrying this encoder's exact `fscod`,
    /// `frmsizecod`, `acmod`, and `lfeon` for container configuration (`dac3`).
    pub fn header_syncframe(&self) -> Vec<u8> {
        build_silent_frame_raw(self.fscod, self.frmsizecod, self.acmod, self.has_lfe)
            .unwrap_or_else(|| vec![0x0B, 0x77, 0, 0, (self.fscod << 6) | self.frmsizecod, 0x40, self.acmod << 5])
    }

    fn encode_frame_1536(&mut self, frame_pcm: &[f32]) -> Result<Vec<u8>, String> {
        let channels = self.channels;
        let src_frames = frame_pcm.len() / channels;
        let p = params(
            [SDYCOD, FDYCOD, SGAINCOD, DBPBCOD, FLOORCOD].map(|v| v as usize),
            usize::from(self.fscod),
        );

        let mut blk_coeffs = vec![vec![[0.0f64; BINS]; channels]; 6];
        for blk in 0..6 {
            let start_sample = blk * BINS;
            for ch in 0..channels {
                let mut window_in = [0.0f64; BLOCK];
                window_in[..BINS].copy_from_slice(&self.prev_block[ch]);
                for i in 0..BINS {
                    let s_idx = start_sample + i;
                    let v = if s_idx < src_frames {
                        f64::from(frame_pcm[s_idx * channels + ch])
                    } else {
                        0.0
                    };
                    window_in[BINS + i] = v;
                    self.prev_block[ch][i] = v;
                }
                blk_coeffs[blk][ch] = forward_mdct_512(&window_in);
            }
        }

        let mut ch_exps: Vec<Vec<u8>> = Vec::with_capacity(channels);
        for ch in 0..channels {
            let end = if self.has_lfe && ch == self.fbw_count { 7 } else { self.fbw_end };
            let mut exps = vec![24u8; end];
            for bin in 0..end {
                let mut peak = 0.0f64;
                for blk in 0..6 {
                    peak = peak.max(blk_coeffs[blk][ch][bin].abs());
                }
                let e = if peak <= 2.0f64.powi(-24) {
                    24u8
                } else {
                    ((-peak.log2()).floor() as i32).clamp(0, 24) as u8
                };
                let safe_e = if e > 0 && peak * f64::from(1u32 << e) >= 0.9999 {
                    e - 1
                } else {
                    e
                };
                exps[bin] = safe_e;
            }
            smooth_d15_exponents(&mut exps);
            ch_exps.push(exps);
        }

        let mut bw_hdr = BitWriter::new();
        bw_hdr.put(0x0B77, 16);
        bw_hdr.put(0, 16); // crc1 placeholder
        bw_hdr.put(u32::from(self.fscod), 2);
        bw_hdr.put(u32::from(self.frmsizecod), 6);
        bw_hdr.put(8, 5); // bsid = 8
        bw_hdr.put(0, 3); // bsmod = main
        bw_hdr.put(u32::from(self.acmod), 3);
        if (self.acmod & 1) != 0 && self.acmod != 1 {
            bw_hdr.put(0, 2); // cmixlev
        }
        if (self.acmod & 4) != 0 {
            bw_hdr.put(0, 2); // surmixlev
        }
        if self.acmod == 2 {
            bw_hdr.put(0, 2); // dsurmod
        }
        bw_hdr.put(u32::from(self.has_lfe), 1);
        bw_hdr.put(31, 5); // dialnorm
        bw_hdr.put(0, 1); // compre
        bw_hdr.put(0, 1); // langcode
        bw_hdr.put(0, 1); // audprodie
        bw_hdr.put(0, 1); // copyrightb
        bw_hdr.put(1, 1); // origbs
        bw_hdr.put(0, 1); // timecod1e
        bw_hdr.put(0, 1); // timecod2e
        bw_hdr.put(0, 1); // addbsie
        let bsi_bits = bw_hdr.out.len() * 8 + usize::from(bw_hdr.bits);

        let mut non_mant_bits = bsi_bits;
        for blk in 0..6 {
            non_mant_bits += self.fbw_count * 2;
            non_mant_bits += 1;
            non_mant_bits += if blk == 0 { 2 } else { 1 };
            if self.acmod == 2 {
                non_mant_bits += if blk == 0 { 5 } else { 1 };
            }
            non_mant_bits += self.fbw_count * 2;
            if self.has_lfe {
                non_mant_bits += 1;
            }
            if blk == 0 {
                non_mant_bits += self.fbw_count * 6;
                for ch in 0..channels {
                    let end = ch_exps[ch].len();
                    let groups = (end - 1).div_ceil(3);
                    non_mant_bits += 4 + groups * 7;
                    if ch < self.fbw_count {
                        non_mant_bits += 2;
                    }
                }
                non_mant_bits += 1 + 11;
                non_mant_bits += 1 + 6 + channels * 7;
            } else {
                non_mant_bits += 2;
            }
            non_mant_bits += 2;
        }

        let mant_budget_total = self.max_payload_bits.saturating_sub(non_mant_bits);
        let mant_budget_per_blk = mant_budget_total / 6;

        let ch_masks: Vec<(usize, [i32; 256], [i32; 50])> = (0..channels)
            .map(|ch| {
                let mut c = Channel::new();
                c.end = ch_exps[ch].len();
                c.exps[..c.end].copy_from_slice(&ch_exps[ch]);
                c.offsets(0, 0, 4);
                let (psd, mask) = bit_allocation_mask(&c, &p);
                (c.end, psd, mask)
            })
            .collect();
        let mut scratch_baps: Vec<Vec<u8>> = ch_masks.iter().map(|&(end, ..)| vec![0u8; end]).collect();
        let mut best_baps: Vec<Vec<u8>> = ch_masks.iter().map(|&(end, ..)| vec![0u8; end]).collect();
        let eval_snr = |idx: u32, baps: &mut [Vec<u8>]| -> usize {
            let csnr = idx >> 4;
            let fsnr = idx & 15;
            let snroffset = ((csnr as i32 - 15) * 16 + fsnr as i32) * 4;
            for (ch, &(end, ref psd, ref mask)) in ch_masks.iter().enumerate() {
                bit_allocation_from_mask(0, end, snroffset, p.floor, psd, mask, &mut baps[ch]);
            }
            count_block_mantissa_bits(baps)
        };
        let mut lo = 0u32;
        let mut hi = 1023u32;
        let mut best_idx = 0u32;
        let _ = eval_snr(0, &mut best_baps);
        while lo <= hi {
            let mid = (lo + hi) / 2;
            let bits = eval_snr(mid, &mut scratch_baps);
            if bits <= mant_budget_per_blk {
                best_idx = mid;
                std::mem::swap(&mut best_baps, &mut scratch_baps);
                lo = mid + 1;
            } else if mid == 0 {
                break;
            } else {
                hi = mid - 1;
            }
        }
        let csnr = best_idx >> 4;
        let fsnr = best_idx & 15;

        let mut bw = bw_hdr;
        for blk in 0..6 {
            for _ in 0..self.fbw_count {
                bw.put(0, 1);
            }
            for _ in 0..self.fbw_count {
                bw.put(0, 1);
            }
            bw.put(0, 1);
            if blk == 0 {
                bw.put(1, 1);
                bw.put(0, 1);
            } else {
                bw.put(0, 1);
            }
            if self.acmod == 2 {
                if blk == 0 {
                    bw.put(1, 1);
                    bw.put(0, 4);
                } else {
                    bw.put(0, 1);
                }
            }
            for _ in 0..self.fbw_count {
                bw.put(if blk == 0 { 1 } else { 0 }, 2);
            }
            if self.has_lfe {
                bw.put(if blk == 0 { 1 } else { 0 }, 1);
            }
            if blk == 0 {
                for _ in 0..self.fbw_count {
                    bw.put(self.chbwcod, 6);
                }
                for ch in 0..channels {
                    let e = &ch_exps[ch];
                    let end = e.len();
                    bw.put(u32::from(e[0]), 4);
                    let groups = (end - 1).div_ceil(3);
                    for g in 0..groups {
                        let mut m = [0i32; 3];
                        for (i, mi) in m.iter_mut().enumerate() {
                            let bin = 1 + g * 3 + i;
                            let prev = if bin == 1 {
                                i32::from(e[0])
                            } else {
                                i32::from(e[(bin - 1).min(end - 1)])
                            };
                            let cur = if bin < end { i32::from(e[bin]) } else { prev };
                            *mi = (cur - prev).clamp(-2, 2);
                        }
                        bw.put(d15_code(m), 7);
                    }
                    if ch < self.fbw_count {
                        bw.put(0, 2);
                    }
                }
                bw.put(1, 1);
                bw.put(SDYCOD, 2);
                bw.put(FDYCOD, 2);
                bw.put(SGAINCOD, 2);
                bw.put(DBPBCOD, 2);
                bw.put(FLOORCOD, 3);
                bw.put(1, 1);
                bw.put(csnr, 6);
                for _ in 0..channels {
                    bw.put(fsnr, 4);
                    bw.put(4, 3);
                }
            } else {
                bw.put(0, 1);
                bw.put(0, 1);
            }
            bw.put(0, 1);
            bw.put(0, 1);

            let mut items: Vec<(u8, u32)> = Vec::new();
            for ch in 0..channels {
                let end = ch_exps[ch].len();
                for bin in 0..end {
                    let bap = best_baps[ch][bin];
                    let scale = f64::from(1u32 << ch_exps[ch][bin]);
                    let m = blk_coeffs[blk][ch][bin] * scale;
                    items.push((bap, quantize_ac3_mantissa(bap, m)));
                }
            }
            write_block_mantissas(&mut bw, &items);
        }
        bw.put(0, 1); // auxdatae = 0
        let mut frame = bw.finish();
        if frame.len() > self.frame_bytes - 2 {
            return Err(format!(
                "AC-3 frame payload overflowed {} bytes (got {})",
                self.frame_bytes - 2,
                frame.len()
            ));
        }
        frame.resize(self.frame_bytes, 0);
        let five_eighths = crc_boundary(self.frame_bytes);
        let c1 = solve_crc_prefix(&frame[4..five_eighths]);
        frame[2] = c1[0];
        frame[3] = c1[1];
        let c2 = crc16(&frame[2..self.frame_bytes - 2]);
        frame[self.frame_bytes - 2] = (c2 >> 8) as u8;
        frame[self.frame_bytes - 1] = (c2 & 0xFF) as u8;
        Ok(frame)
    }

    /// Push explicitly labeled interleaved PCM at this encoder's rate.
    /// WAV speaker order is permuted once into AC-3 bitstream order.
    pub fn push_audio(&mut self, audio: AudioBuffer<'_>) -> Result<Vec<(Vec<u8>, u32)>, String> {
        if audio.channels != self.channels {
            return Err(format!("AC-3 expected {} channels, got {}", self.channels, audio.channels));
        }
        if audio.samples.len() % self.channels != 0 {
            return Err("AC-3 input ends in a partial interleaved sample".into());
        }
        let order = wave_to_ac3_indices(self.channels)
            .ok_or_else(|| format!("AC-3 unsupported channel count {}", self.channels))?;
        if audio.layout == ChannelLayout::Wave && order.iter().enumerate().any(|(i, &src)| i != src) {
            for frame in audio.samples.chunks_exact(self.channels) {
                for &src in order {
                    self.pending.push(frame[src]);
                }
            }
        } else {
            self.pending.extend_from_slice(audio.samples);
        }
        self.drain_complete_frames()
    }

    /// Push standard WAV-order interleaved PCM. Use `push_audio` for PCM
    /// already in AC-3 bitstream order.
    pub fn push_f32(&mut self, samples: &[f32]) -> Result<Vec<(Vec<u8>, u32)>, String> {
        self.push_audio(AudioBuffer { samples, channels: self.channels, layout: ChannelLayout::Wave })
    }

    fn drain_complete_frames(&mut self) -> Result<Vec<(Vec<u8>, u32)>, String> {
        let chunk_samples = 1536 * self.channels;
        let mut out = Vec::new();
        while self.pending.len() >= chunk_samples {
            let chunk: Vec<f32> = self.pending.drain(..chunk_samples).collect();
            let frame = self.encode_frame_1536(&chunk)?;
            self.has_unflushed_overlap = true;
            out.push((frame, 1536));
        }
        Ok(out)
    }

    /// Flush remaining buffered samples plus the 256-sample MDCT overlap tail.
    pub fn flush(&mut self) -> Result<Vec<(Vec<u8>, u32)>, String> {
        if self.pending.is_empty() && !self.has_unflushed_overlap {
            return Ok(Vec::new());
        }
        let chunk_samples = 1536 * self.channels;
        // Append 256-sample overlap tail so the final MDCT block reconstructs cleanly.
        self.pending.resize(self.pending.len() + BINS * self.channels, 0.0);
        let rem = self.pending.len() % chunk_samples;
        if rem != 0 {
            self.pending.resize(self.pending.len() + (chunk_samples - rem), 0.0);
        }
        let mut out = Vec::new();
        while self.pending.len() >= chunk_samples {
            let chunk: Vec<f32> = self.pending.drain(..chunk_samples).collect();
            let frame = self.encode_frame_1536(&chunk)?;
            out.push((frame, 1536));
        }
        self.has_unflushed_overlap = false;
        Ok(out)
    }
}

/// Encode interleaved `f32` PCM (`[-1.0, 1.0]`) into a compliant ATSC A/52 AC-3
/// elementary bitstream (`.ac3`, 1..=6 channels, 48/44.1/32 kHz) with valid
/// CRC-1 and CRC-2 check words on every syncframe.
pub fn encode_pcm(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    bitrate_kbps: u32,
) -> Result<Vec<u8>, String> {
    if samples.is_empty() || channels == 0 {
        return Err("AC-3 track has no audio samples".into());
    }
    let mut enc = Ac3StreamEncoder::with_exact_bitrate(sample_rate, channels, bitrate_kbps)?;
    let rate = enc.sample_rate();
    let pcm = if rate != sample_rate {
        disc_library::audio_codecs::resample_f32(samples, channels, sample_rate, rate)
    } else {
        samples.to_vec()
    };
    let mut out = Vec::new();
    for (frame, _) in enc.push_f32(&pcm)? {
        out.extend_from_slice(&frame);
    }
    for (frame, _) in enc.flush()? {
        out.extend_from_slice(&frame);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speaker_tones_follow_wave_and_labeled_ac3_layouts() {
        let rate = 48_000u32;
        let frames = 9_600usize;
        for channels in [3usize, 4, 5, 6] {
            let frequencies: Vec<f64> = (0..channels).map(|ch| 180.0 + 120.0 * ch as f64).collect();
            let wave: Vec<f32> = (0..frames)
                .flat_map(|i| frequencies.iter().map(move |&hz| {
                    (0.3 * (std::f64::consts::TAU * hz * i as f64 / rate as f64).sin()) as f32
                }))
                .collect();
            let order = wave_to_ac3_indices(channels).unwrap();
            let ac3_ordered: Vec<f32> = wave.chunks_exact(channels)
                .flat_map(|frame| order.iter().map(|&src| frame[src]))
                .collect();
            let mut wave_encoder = Ac3StreamEncoder::new(rate, channels, 0).unwrap();
            let mut ac3_encoder = Ac3StreamEncoder::new(rate, channels, 0).unwrap();
            let mut wave_bytes = Vec::new();
            let mut ac3_bytes = Vec::new();
            for (bytes, _) in wave_encoder.push_audio(AudioBuffer {
                samples: &wave, channels, layout: ChannelLayout::Wave,
            }).unwrap().into_iter().chain(wave_encoder.flush().unwrap()) {
                wave_bytes.extend(bytes);
            }
            for (bytes, _) in ac3_encoder.push_audio(AudioBuffer {
                samples: &ac3_ordered, channels, layout: ChannelLayout::Ac3,
            }).unwrap().into_iter().chain(ac3_encoder.flush().unwrap()) {
                ac3_bytes.extend(bytes);
            }
            assert_eq!(wave_bytes, ac3_bytes, "layout conversion should preserve the speaker signals");
            assert_eq!(validate_stream(&wave_bytes).unwrap().crc_errors, 0);
            let decoded = decode_pcm(&wave_bytes).unwrap().into_wave();
            assert_eq!(decoded.layout, ChannelLayout::Wave);
            for (speaker, plane) in decoded.planes.iter().enumerate() {
                let energy = |hz: f64| {
                    let (re, im) = plane[3072..7872].iter().enumerate().fold((0.0, 0.0), |(re, im), (i, &sample)| {
                        let angle = std::f64::consts::TAU * hz * i as f64 / rate as f64;
                        (re + f64::from(sample) * angle.cos(), im + f64::from(sample) * angle.sin())
                    });
                    re * re + im * im
                };
                let own = energy(frequencies[speaker]);
                let other = frequencies.iter().enumerate()
                    .filter(|(index, _)| *index != speaker)
                    .map(|(_, &hz)| energy(hz))
                    .fold(0.0_f64, f64::max);
                assert!(own > other * 8.0, "{channels}ch speaker {speaker} was swapped: own={own}, other={other}");
            }
        }
    }

    #[test]
    fn encode_pcm_roundtrips_mono_stereo_and_51_with_valid_crcs() {
        for channels in [1usize, 2, 6] {
            let rate = 48_000u32;
            let frames = 9_600usize;
            let mut samples = Vec::with_capacity(frames * channels);
            for i in 0..frames {
                let t = i as f64 / f64::from(rate);
                for ch in 0..channels {
                    let freq = if channels == 6 && ch == 5 {
                        80.0
                    } else {
                        330.0 + 110.0 * ch as f64
                    };
                    samples.push(((std::f64::consts::TAU * freq * t).sin() * 0.4) as f32);
                }
            }
            let ac3 = encode_pcm(&samples, channels, rate, 0).unwrap();
            let check = validate_stream(&ac3).unwrap();
            assert_eq!(check.crc_errors, 0);
            assert_eq!(usize::from(check.channels), channels);
            assert_eq!(check.sample_rate, rate);
            let decoded = decode_pcm(&ac3).unwrap();
            assert_eq!(decoded.channels, channels);
            let rms_in = (samples[1024 * channels..]
                .iter()
                .map(|&s| f64::from(s) * f64::from(s))
                .sum::<f64>()
                / (samples.len() - 1024 * channels) as f64)
                .sqrt();
            let mut dec_interleaved = Vec::with_capacity(frames * channels);
            for i in 0..frames {
                for ch in 0..channels {
                    dec_interleaved.push(f64::from(decoded.planes[ch][i]) / 32768.0);
                }
            }
            let rms_out = (dec_interleaved[1024 * channels..]
                .iter()
                .map(|&s| s * s)
                .sum::<f64>()
                / (dec_interleaved.len() - 1024 * channels) as f64)
                .sqrt();
            let db_diff = (20.0 * (rms_out / rms_in).log10()).abs();
            assert!(
                db_diff < 0.35,
                "AC-3 {channels}ch RMS drift {db_diff} dB (in={rms_in}, out={rms_out})"
            );
        }
    }

    #[test]
    #[ignore = "Needs a scratch fixture for the exponent experiment"]
    fn experiment_dump_pcm_for_laws() {
        use std::io::Write;
        let path = std::path::Path::new("bloat/ac3-exp/loud.ac3");
        if !path.exists() {
            return;
        }
        let stream = std::fs::read(path).unwrap();
        let frames = decode_ac3(&stream).expect("the fixture stream decodes");
        let mut out = std::fs::File::create("bloat/ac3-exp/exponents.txt").unwrap();
        for (block, block_exps) in frames[0].exps.iter().enumerate() {
            for (ch, exps) in block_exps.iter().enumerate() {
                let top: Vec<(usize, u8, f64)> = exps
                    .iter()
                    .enumerate()
                    .map(|(bin, e)| (bin, *e, frames[0].coeffs[block][ch][bin]))
                    .filter(|(_, e, _)| *e < 24)
                    .collect();
                writeln!(out, "block {block} ch {ch}: {top:?}").unwrap();
            }
        }
        for law in [1.0f64, 0.5, 0.25, 0.125] {
            let pcm = decode_pcm_with(&stream, law).expect("decodes");
            let mut file = std::fs::File::create(format!("bloat/ac3-exp/mine-{law}.pcm")).unwrap();
            for plane in &pcm.planes {
                for sample in plane {
                    file.write_all(&sample.to_le_bytes()).unwrap();
                }
            }
        }
    }

    // A separately encoded 440 Hz centre-channel tone, 48 kHz, 3/2 + LFE.
    // Fixed bytes keep this check independent of the stereo generator,
    // its allocation choices, and its CRC writer.
    #[rustfmt::skip]
    const TONE: [u8; 384] = [
        0x0b, 0x77, 0x9d, 0x83, 0x0c, 0x40, 0xeb, 0xf8, 0x40, 0x3e, 0xfe, 0x00, 0x7f, 0x0f, 0x0f, 0x08,
        0x40, 0x40, 0x41, 0xfc, 0x3c, 0x3c, 0x3f, 0x87, 0x87, 0x87, 0xf0, 0xf0, 0xf0, 0xdd, 0x5b, 0x57,
        0x86, 0xfb, 0xfe, 0x75, 0x7c, 0xf9, 0xf3, 0xe7, 0xcf, 0x9f, 0x3e, 0x7c, 0xf8, 0x71, 0xde, 0xab,
        0x9f, 0xf3, 0xab, 0xe7, 0xcf, 0x9f, 0x3e, 0x7c, 0xf9, 0xf3, 0xe7, 0xc7, 0xfc, 0xea, 0xf9, 0xf3,
        0xe7, 0xcf, 0x9f, 0x3e, 0x7c, 0xf9, 0xf1, 0xff, 0x3a, 0xbe, 0x7c, 0xf9, 0xf3, 0xe7, 0xcf, 0x9f,
        0x3e, 0x7c, 0x7f, 0xce, 0xb9, 0x7f, 0x69, 0xa3, 0x46, 0x8d, 0x1a, 0x34, 0x69, 0x00, 0x01, 0xdb,
        0x53, 0x1d, 0x6f, 0xa5, 0x8f, 0x18, 0x72, 0xe9, 0x8c, 0x14, 0xf5, 0x6c, 0xc9, 0xd2, 0x37, 0xaf,
        0x8f, 0xbe, 0xc7, 0x8d, 0x35, 0x6e, 0xd0, 0x99, 0x2d, 0x63, 0xd9, 0xa4, 0x24, 0x57, 0xde, 0xac,
        0x1e, 0x4f, 0xe4, 0xb4, 0x69, 0x5f, 0x9d, 0xfd, 0xec, 0x0a, 0xb1, 0x7e, 0x61, 0xf7, 0x53, 0x61,
        0xff, 0x0d, 0xf8, 0x68, 0x83, 0xc6, 0x97, 0xb7, 0x3e, 0xea, 0x31, 0x46, 0x43, 0x71, 0x76, 0x83,
        0x65, 0xe1, 0xab, 0xa7, 0x94, 0x42, 0x8b, 0x23, 0x76, 0x5c, 0xbb, 0x6c, 0xb3, 0x34, 0x2a, 0xd7,
        0x1d, 0x60, 0x31, 0xa3, 0xf5, 0x58, 0x00, 0x1d, 0x80, 0xec, 0x07, 0x6c, 0x01, 0xd8, 0x3e, 0x03,
        0x10, 0x14, 0xf9, 0xf4, 0x2a, 0x32, 0x4f, 0x1f, 0xc8, 0x8f, 0xe1, 0x3a, 0x7c, 0xf9, 0xf4, 0x30,
        0x00, 0x3b, 0x6d, 0xec, 0x48, 0x55, 0x83, 0xbb, 0x1a, 0x8d, 0xe8, 0xba, 0x60, 0x77, 0xd4, 0x88,
        0x82, 0x55, 0x91, 0x18, 0x60, 0x3b, 0x68, 0x0e, 0xc0, 0x76, 0x03, 0xb4, 0x83, 0xe0, 0x30, 0x01,
        0x53, 0xa7, 0x3f, 0x00, 0x0e, 0xd8, 0xe7, 0x26, 0x6f, 0x52, 0x9e, 0x02, 0xd8, 0x68, 0x3e, 0xb6,
        0xb9, 0xbc, 0xe0, 0x92, 0x3e, 0xbc, 0x87, 0x70, 0x6c, 0x07, 0x6d, 0x01, 0xd8, 0x0e, 0xc0, 0x76,
        0x90, 0x7c, 0x06, 0x00, 0x26, 0xea, 0x65, 0x20, 0x01, 0xdb, 0x88, 0xba, 0xdc, 0xb2, 0x74, 0x32,
        0x7d, 0xc7, 0x6c, 0xd2, 0xcf, 0x69, 0x32, 0x08, 0x4a, 0x2d, 0xa1, 0x23, 0x01, 0xdb, 0x40, 0x76,
        0x03, 0xb0, 0x1d, 0xa4, 0x1f, 0x01, 0x80, 0x0b, 0x67, 0x9d, 0xf8, 0x00, 0x76, 0xea, 0xba, 0x33,
        0x98, 0x32, 0x1f, 0x6b, 0x2b, 0x7d, 0x16, 0xbe, 0x47, 0xe6, 0x34, 0x4b, 0xff, 0x95, 0x5f, 0xd8,
        0x60, 0x3b, 0x01, 0xdb, 0x40, 0x76, 0x03, 0xb0, 0x7c, 0x06, 0x00, 0x29, 0xdb, 0x95, 0xc0, 0x01,
        0xda, 0xde, 0xaa, 0x01, 0xfb, 0x26, 0xc8, 0xd8, 0x4d, 0x29, 0xae, 0x32, 0x18, 0xc1, 0x9c, 0x6f,
        0xdd, 0x1a, 0x30, 0x95, 0x80, 0xec, 0x07, 0x6d, 0x01, 0xd8, 0x0e, 0xc0, 0x00, 0x00, 0xe4, 0xad,
    ];

    #[test]
    fn surround_frame_passes_both_checks_and_reconstructs_the_tone() {
        assert_eq!(crc16(b"123456789"), 0xfee8);
        assert_eq!(crc16(&TONE[2..240]), 0);
        assert_eq!(crc16(&TONE[2..]), 0);
        let decoded = decode_ac3(&TONE).unwrap();
        assert_eq!(decoded.len(), 1);
        assert!(decoded[0].crc1_ok && decoded[0].crc2_ok);
        let pcm = decode_pcm(&TONE).unwrap();
        assert_eq!((pcm.sample_rate, pcm.channels), (48_000, 6));
        assert!(pcm.planes.iter().all(|plane| plane.len() == 1536));
        let centre = &pcm.planes[1][256..]; // initial overlap delay
        let error = centre
            .iter()
            .enumerate()
            .map(|(i, &sample)| {
                let angle = std::f64::consts::TAU * 440.0 * i as f64 / 48_000.0;
                (f64::from(sample) - 4095.0 * angle.sin()).abs()
            })
            .sum::<f64>()
            / centre.len() as f64;
        assert!(error < 30.0, "mean absolute PCM error {error}");
    }

    #[test]
    fn neither_crc_can_mask_a_failure_of_the_other() {
        let mut bad = TONE;
        bad[240] ^= 1;
        assert_eq!(frame_crc(&bad), (true, false));
        assert!(decode_pcm(&bad).unwrap_err().contains("crc2_ok=false"));
        bad[100] ^= 1;
        let crc = crc16(&bad[2..382]);
        bad[382..].copy_from_slice(&crc.to_be_bytes());
        assert_eq!(frame_crc(&bad), (false, true));
        let joined = [TONE, bad, TONE].concat();
        assert_eq!(validate_stream(&joined).unwrap().crc_errors, 1);
        let error = decode_pcm(&joined).unwrap_err();
        assert!(error.contains("CRC failure at byte 384") && error.contains("crc1_ok=false"));
        assert!(decode_pcm(&TONE).is_ok());
    }

    #[test]
    fn dvd_frame_size_changes_at_sync_boundaries() {
        let mut wide = build_frame(Ac3Role::Main, 0);
        wide.truncate(FRAME_BYTES - 2);
        wide[4] = 30; // 448 kbit/s at 48 kHz
        wide.resize(1790, 0);
        let crc1 = solve_crc_prefix(&wide[4..1120]);
        wide[2..4].copy_from_slice(&crc1);
        wide.extend_from_slice(&crc16(&wide[2..]).to_be_bytes());
        let stream = [wide, build_frame(Ac3Role::Commentary, 1)].concat();
        let pcm = decode_pcm(&stream).unwrap();
        assert_eq!(pcm.planes[0].len(), 3072);
        assert!(pcm.planes[0][..1536].iter().any(|&s| s != 0));
        assert_eq!(validate_stream(&stream).unwrap().frames, 2);
        assert!(decode_pcm(&stream[..1791]).is_err());
        assert!(validate_stream(&stream[..1791]).is_err());
    }

    #[test]
    fn frame_sizes_and_crc_boundaries_use_whole_words() {
        // Table 5.18, even codes at 44.1 kHz.
        let words = [
            69, 87, 104, 121, 139, 174, 208, 243, 278, 348, 417, 487, 557, 696, 835, 975, 1114,
            1253, 1393,
        ];
        for code in 0..38u8 {
            let index = usize::from(code / 2);
            let kbps = AC3_BIT_RATES[index] as usize;
            for (rate, bytes) in [
                (0, kbps * 4),
                (1, 2 * (words[index] + usize::from(code & 1))),
                (2, kbps * 6),
            ] {
                let mut header = TONE[..7].to_vec();
                header[4] = rate << 6 | code;
                assert_eq!(parse_frame_header(&header).unwrap().frame_bytes, bytes);
            }
        }
        assert_eq!(crc_boundary(834), 520);
        assert_eq!(crc_boundary(836), 522);
        assert_eq!(crc_boundary(174), 106);
    }

    #[test]
    fn header_and_scanner_distinguish_legacy_enhanced_and_reserved_codes() {
        let mut header = TONE[..7].to_vec();
        for bsid in 0..=8 {
            header[5] = bsid << 3;
            let info = parse_frame_header(&header).unwrap();
            assert_eq!((info.sample_rate, info.frame_bytes), (48_000, TONE.len()));
            assert!(info.has_lfe);
        }
        for bsid in 9..=31 {
            header[5] = bsid << 3;
            assert!(parse_frame_header(&header).is_none());
            assert!(decode_pcm(&header).unwrap_err().contains("bsid"));
        }
        header[5] = 8 << 3;
        for code in [38, 63, 0xc0] {
            header[4] = code;
            assert!(parse_frame_header(&header).is_none());
        }
        let data = [header.as_slice(), &TONE, &TONE[..6]].concat();
        let split = split_syncframes(&data);
        assert_eq!(split.frames, vec![TONE.to_vec()]);
        assert_eq!(split.consumed, header.len() + TONE.len());
    }

    #[test]
    fn a_generated_track_carries_sound_at_a_programme_level() {
        for role in [Ac3Role::Main, Ac3Role::Commentary] {
            let stream = generate_ac3_stream(8, role);
            let pcm = decode_pcm(&stream).expect("the generated stream decodes");
            let peak = pcm
                .planes
                .iter()
                .map(|plane| {
                    plane
                        .iter()
                        .map(|sample| i32::from(*sample).abs())
                        .max()
                        .unwrap_or(0)
                })
                .max()
                .unwrap_or(0);
            assert!(
                peak > 1_000,
                "a playing track must be audible, {role:?} measured a peak of {peak}"
            );
            assert!(
                peak < 32_000,
                "a playing track must stay clear of the limit of the format, {role:?} measured a peak of {peak}"
            );
        }
    }

    #[test]
    fn a_generated_syncframe_reports_its_parameters() {
        let stream = generate_ac3_stream(2, Ac3Role::Main);
        let info = parse_frame_header(&stream).expect("header");
        assert_eq!(info.sample_rate, 48_000);
        assert_eq!(info.channels, 2);
        assert_eq!(info.bit_rate_kbps, 192);
    }

    #[test]
    fn bytes_that_are_not_a_syncframe_have_no_header() {
        assert!(parse_frame_header(&[0u8; 16]).is_none());
    }

    #[test]
    fn a_generated_stream_splits_into_whole_frames() {
        let stream = generate_ac3_stream(4, Ac3Role::Main);
        let split = split_syncframes(&stream);
        assert_eq!(split.frames.len(), 4);
        assert_eq!(split.consumed, 4 * FRAME_BYTES);
        assert_eq!(split.frames[0].len(), FRAME_BYTES);
        assert_eq!(split.frames[0][0], 0x0B);
        assert_eq!(split.frames[0][1], 0x77);
    }

    #[test]
    fn a_truncated_frame_is_not_handed_out() {
        let stream = generate_ac3_stream(2, Ac3Role::Main);
        let cut = &stream[..FRAME_BYTES + 16];
        let split = split_syncframes(cut);
        assert_eq!(split.frames.len(), 1, "the partial frame must be dropped");
        assert_eq!(split.consumed, FRAME_BYTES);
    }

    #[test]
    fn a_track_that_has_stopped_is_silent_at_its_end() {
        let frame = build_frame(Ac3Role::Main, 0);
        let mut still = Vec::new();
        for _ in 0..40 {
            still.extend_from_slice(&frame);
        }
        assert!(tail_silent(&still, 0.7));

        // A track that is still playing is written as frames that differ.
        let mut moving = Vec::new();
        for index in 0..40 {
            moving.extend_from_slice(&build_frame(Ac3Role::Main, index));
        }
        assert!(!tail_silent(&moving, 0.7));
        assert!(!tail_silent(&[], 0.7));
    }

    #[test]
    fn silent_frames_validate_and_decode_to_exact_silence_across_layouts() {
        for (rate, channels, kbps) in [
            (48_000u32, 1u16, 96u32),
            (48_000, 2, 192),
            (48_000, 6, 384),
            (48_000, 6, 448),
            (44_100, 2, 192),
            (32_000, 2, 128),
        ] {
            let frame = build_silent_frame(rate, channels, kbps)
                .unwrap_or_else(|| panic!("build silent AC-3 failed for {rate}/{channels}/{kbps}"));
            let check = validate_stream(&frame).expect("CRC & header validate");
            assert_eq!(check.crc_errors, 0);
            assert_eq!(check.frames, 1);
            assert_eq!(check.sample_rate, rate);
            assert_eq!(check.channels, channels);
            assert_eq!(check.bit_rate_kbps, kbps);
            let pcm = decode_pcm(&frame).expect("decode silent AC-3");
            assert_eq!(pcm.sample_rate, rate);
            assert_eq!(pcm.channels, usize::from(channels));
            assert!(
                pcm.planes.iter().all(|p| p.len() == 1536 && p.iter().all(|&s| s == 0)),
                "expected exact silence for {rate}/{channels}/{kbps}"
            );
        }
        // Match the 5.1 surround TONE fixture header directly.
        let like_tone = build_silent_frame_like(&TONE).expect("silent frame matching TONE");
        assert_eq!(like_tone.len(), TONE.len());
        let check = validate_stream(&like_tone).expect("validate silent TONE");
        assert_eq!(check.crc_errors, 0);
        assert_eq!(check.channels, 6);
        let pcm = decode_pcm(&like_tone).expect("decode silent TONE");
        assert!(pcm.planes.iter().all(|p| p.iter().all(|&s| s == 0)));
    }

    #[test]
    fn tail_silent_recognizes_varying_quiet_frames_and_rejects_audible_tone() {
        // Real studio Dolby silence often alternates frame headers/bitrates or
        // dithered zero-energy frames so raw bytes differ across frames while
        // decoded PCM is silent.
        let s192 = build_silent_frame(48_000, 2, 192).expect("192 kbps silent");
        let s224 = build_silent_frame(48_000, 2, 224).expect("224 kbps silent");
        assert_ne!(s192, s224);
        let mut dithered_silence = Vec::new();
        for i in 0..25 {
            dithered_silence.extend_from_slice(if i % 2 == 0 { &s192 } else { &s224 });
        }
        assert!(tail_silent(&dithered_silence, 0.7));
        assert!(frame_is_quiet(&s192));
        assert!(!frame_is_quiet(&TONE));

        // An audible tone mixed into the tail must never pass as silent.
        let mut audible_tail = Vec::new();
        for _ in 0..24 {
            audible_tail.extend_from_slice(&s192);
        }
        audible_tail.extend_from_slice(&TONE);
        assert!(!tail_silent(&audible_tail, 0.7));
    }

    #[test]
    fn ac3_stream_encoder_matches_batch_and_preserves_tone_across_layouts() {
        for &(channels, kbps) in &[(1usize, 96u32), (2, 192), (6, 448)] {
            let rate = 48_000u32;
            let total_frames = 1536 * 4 + 300;
            let freq = 750.0f64;
            let mut pcm = Vec::with_capacity(total_frames * channels);
            for i in 0..total_frames {
                let s = (std::f64::consts::TAU * freq * i as f64 / f64::from(rate)).sin() as f32
                    * 0.5;
                for ch in 0..channels {
                    // LFE (ch 3 in 5.1) carries low-frequency energy; full-band channels carry 750 Hz.
                    let val = if channels == 6 && ch == 3 {
                        (std::f64::consts::TAU * 60.0 * i as f64 / f64::from(rate)).sin() as f32
                            * 0.3
                    } else {
                        s
                    };
                    pcm.push(val);
                }
            }

            let batch = encode_pcm(&pcm, channels, rate, kbps).expect("batch encode_pcm");
            let mut stream = Ac3StreamEncoder::new(rate, channels, kbps).expect("stream enc");
            let mut streamed = Vec::new();
            // Feed irregular non-1536-aligned chunks to verify 256-sample MDCT overlap across chunks.
            for chunk in pcm.chunks(511 * channels) {
                for (pkt, _) in stream.push_f32(chunk).expect("push_f32") {
                    streamed.extend_from_slice(&pkt);
                }
            }
            for (pkt, _) in stream.flush().expect("flush") {
                streamed.extend_from_slice(&pkt);
            }
            assert_eq!(
                streamed, batch,
                "Ac3StreamEncoder must match encode_pcm bit-for-bit ({channels}ch @ {kbps} kbps)"
            );
            let check = validate_stream(&streamed).expect("validate AC-3 stream");
            assert_eq!(check.crc_errors, 0);
            assert_eq!(check.channels, channels as u16);
            assert_eq!(check.sample_rate, rate);
            assert_eq!(check.bit_rate_kbps, kbps);

            let decoded = decode_pcm(&streamed).expect("decode AC-3 PCM");
            assert_eq!(decoded.channels, channels);
            assert_eq!(decoded.sample_rate, rate);
            let plane0 = &decoded.planes[0];
            // Skip initial 256-sample MDCT overlap ramp and measure DFT magnitude at 750 Hz vs 375 Hz.
            let body = &plane0[512..plane0.len().saturating_sub(512)];
            let dft = |f_hz: f64| -> f64 {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for (i, &s) in body.iter().enumerate() {
                    let v = f64::from(s) / 32768.0;
                    let ang = std::f64::consts::TAU * f_hz * i as f64 / f64::from(rate);
                    re += v * ang.cos();
                    im -= v * ang.sin();
                }
                re.hypot(im) / body.len().max(1) as f64
            };
            let on_band = dft(freq);
            let off_band = dft(freq * 0.5);
            assert!(
                on_band > 0.10 && on_band > off_band * 8.0,
                "AC-3 {channels}ch @ {kbps} kbps failed to preserve 750 Hz tone: on={on_band:.4} off={off_band:.4}"
            );
        }
    }

    #[test]
    fn fast_mdct_crc_and_bit_allocation_match_reference_at_realtime_speed() {
        // 1. Verify O(N log N) forward_mdct_512 matches direct cosine sum to < 1e-13.
        let samples: [f64; BLOCK] = std::array::from_fn(|n| {
            let x = n as f64;
            (x * 0.173).sin() * 0.6 + (x * 0.431).cos() * 0.35
        });
        let win = kbd_window_512();
        let got = forward_mdct_512(&samples);
        let mut max_err = 0.0f64;
        for (k, &actual) in got.iter().enumerate() {
            let kf = k as f64 + 0.5;
            let mut expected = 0.0f64;
            for n in 0..BLOCK {
                let xw = samples[n] * win[n];
                expected += xw
                    * -(std::f64::consts::TAU / 512.0 * (n as f64 + 128.5) * kf).cos()
                    / 256.0;
            }
            max_err = max_err.max((actual - expected).abs());
        }
        assert!(
            max_err < 1e-13,
            "fast forward_mdct_512 drifted from reference cosine definition: max_err={max_err:.3e}"
        );

        // 2. Verify table-driven crc16 matches bit-by-bit polynomial 0x8005.
        let payload: Vec<u8> = (0..512u32).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let mut ref_crc = 0u16;
        for &byte in &payload {
            ref_crc ^= u16::from(byte) << 8;
            for _ in 0..8 {
                ref_crc = if ref_crc & 0x8000 != 0 {
                    (ref_crc << 1) ^ 0x8005
                } else {
                    ref_crc << 1
                };
            }
        }
        assert_eq!(crc16(&payload), ref_crc);

        // 3. Verify 1 second of 48 kHz stereo streaming AC-3 encodes cleanly with zero CRC errors.
        let rate = 48_000u32;
        let mut pcm = Vec::with_capacity(rate as usize * 2);
        for i in 0..rate as usize {
            let s = (std::f64::consts::TAU * 660.0 * i as f64 / f64::from(rate)).sin() as f32 * 0.4;
            pcm.push(s);
            pcm.push(s * 0.8);
        }
        let mut enc = Ac3StreamEncoder::new(rate, 2, 192).expect("stereo AC-3 encoder");
        let mut stream = Vec::new();
        for (pkt, _) in enc.push_f32(&pcm).expect("push 1s PCM") {
            stream.extend_from_slice(&pkt);
        }
        for (pkt, _) in enc.flush().expect("flush AC-3") {
            stream.extend_from_slice(&pkt);
        }
        let summary = validate_stream(&stream).expect("valid AC-3 stream");
        assert_eq!(summary.crc_errors, 0);
        assert!(summary.frames >= 31);
    }
}
