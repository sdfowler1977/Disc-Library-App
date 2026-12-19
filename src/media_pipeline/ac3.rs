//! Owned AC-3 (ATSC A/52) syncframe generator and decoder for the mock disc fixture.
//!
//! The generator writes 48 kHz, 192 kbit/s, stereo (acmod 2/0) syncframes of 768 bytes.
//! Every field a decoder reads is written explicitly: coupling strategy (not in use),
//! rematrixing, D15 exponents, bit allocation parameters and mantissas, plus crc1 and
//! crc2 solved so both CRC checks read zero. The decoder parses the same syntax, checks
//! both CRCs, runs the standard bit allocation and reconstructs transform coefficients.

// Parts of this module are building blocks of the engine. The paths that
// do not reach them yet are still being moved over, so the unused parts
// stay quiet rather than hiding the ones that matter.
#![allow(dead_code)]

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ac3Role {
    Main,
    Commentary,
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
        Self { out: Vec::new(), cur: 0, bits: 0 }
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

/// The check word of a Dolby Digital frame, read over the bytes it covers.
///
/// The word is the remainder of the frame under the polynomial the standard
/// names, so a frame that has not been damaged reads zero.
pub fn crc16(data: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 { (crc << 1) ^ 0x8005 } else { crc << 1 };
        }
    }
    crc
}

fn solve_crc_prefix(body: &[u8]) -> [u8; 2] {
    for cand in 0..=u16::MAX {
        let mut buf = Vec::with_capacity(body.len() + 2);
        buf.push((cand >> 8) as u8);
        buf.push((cand & 0xFF) as u8);
        buf.extend_from_slice(body);
        if crc16(&buf) == 0 {
            return [(cand >> 8) as u8, (cand & 0xFF) as u8];
        }
    }
    [0, 0]
}

#[rustfmt::skip]
const BNDTAB: [usize; 50] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 34, 37, 40, 43, 46, 49, 55, 61, 67, 73,
    79, 85, 91, 97, 103, 109, 115, 121, 127, 133,
];
#[rustfmt::skip]
const BNDSZ: [usize; 50] = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
];
#[rustfmt::skip]
const MASKTAB: [usize; 253] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 28, 28, 29, 29, 29, 30, 30, 30, 31, 31, 31,
    32, 32, 32, 33, 33, 33, 34, 34, 34, 35, 35, 35, 35, 35, 35, 36, 36, 36, 36, 36,
    36, 37, 37, 37, 37, 37, 37, 38, 38, 38, 38, 38, 38, 39, 39, 39, 39, 39, 39, 40,
    40, 40, 40, 40, 40, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 42, 42, 42,
    42, 42, 42, 42, 42, 42, 42, 42, 42, 43, 43, 43, 43, 43, 43, 43, 43, 43, 43, 43,
    43, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 45, 45, 45, 45, 45, 45, 45,
    45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 46, 46, 46,
    46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46,
    46, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47,
    47, 47, 47, 47, 47, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48,
    48, 48, 48, 48, 48, 48, 48, 48, 48, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49,
    49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49,
];
#[rustfmt::skip]
const LATAB: [i32; 256] = [
    0x0040, 0x003f, 0x003e, 0x003d, 0x003c, 0x003b, 0x003a, 0x0039, 0x0038, 0x0037,
    0x0036, 0x0035, 0x0034, 0x0034, 0x0033, 0x0032, 0x0031, 0x0030, 0x002f, 0x002f,
    0x002e, 0x002d, 0x002c, 0x002c, 0x002b, 0x002a, 0x0029, 0x0029, 0x0028, 0x0027,
    0x0026, 0x0026, 0x0025, 0x0024, 0x0024, 0x0023, 0x0023, 0x0022, 0x0021, 0x0021,
    0x0020, 0x0020, 0x001f, 0x001e, 0x001e, 0x001d, 0x001d, 0x001c, 0x001c, 0x001b,
    0x001b, 0x001a, 0x001a, 0x0019, 0x0019, 0x0018, 0x0018, 0x0017, 0x0017, 0x0016,
    0x0016, 0x0015, 0x0015, 0x0015, 0x0014, 0x0014, 0x0013, 0x0013, 0x0013, 0x0012,
    0x0012, 0x0011, 0x0011, 0x0011, 0x0010, 0x0010, 0x0010, 0x000f, 0x000f, 0x000f,
    0x000e, 0x000e, 0x000e, 0x000d, 0x000d, 0x000d, 0x000d, 0x000c, 0x000c, 0x000c,
    0x000b, 0x000b, 0x000b, 0x000b, 0x000a, 0x000a, 0x000a, 0x000a, 0x0009, 0x0009,
    0x0009, 0x0009, 0x0008, 0x0008, 0x0008, 0x0008, 0x0008, 0x0007, 0x0007, 0x0007,
    0x0007, 0x0007, 0x0006, 0x0006, 0x0006, 0x0006, 0x0006, 0x0006, 0x0005, 0x0005,
    0x0005, 0x0005, 0x0005, 0x0005, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,
    0x0004, 0x0003, 0x0003, 0x0003, 0x0003, 0x0003, 0x0003, 0x0003, 0x0003, 0x0002,
    0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0001,
    0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001,
    0x0001, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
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
const BAPTAB: [u8; 64] = [
    0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6,
    6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10,
    10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14,
    14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 16, 17, 17, 17, 17, 17,
];

fn logadd(a: i32, b: i32) -> i32 {
    let c = a - b;
    let addr = ((c.abs()) >> 1).min(255) as usize;
    if c >= 0 { a + LATAB[addr] } else { b + LATAB[addr] }
}

#[derive(Clone, Copy, Debug)]
struct Ba {
    sdecay: i32,
    fdecay: i32,
    sgain: i32,
    dbknee: i32,
    floor: i32,
    fgain: i32,
    snroffset: i32,
}

const SDYCOD: u32 = 2;
const FDYCOD: u32 = 1;
const SGAINCOD: u32 = 1;
const DBPBCOD: u32 = 2;
const FLOORCOD: u32 = 7; // floor -0x800 => effectively no floor clipping

fn params(csnroffst: u32, fsnroffst: u32) -> Ba {
    Ba {
        sdecay: [0x0f, 0x11, 0x13, 0x15][SDYCOD as usize],
        fdecay: [0x3f, 0x53, 0x67, 0x7b][FDYCOD as usize],
        sgain: [0x540, 0x4d8, 0x478, 0x410][SGAINCOD as usize],
        dbknee: [0x0000, 0x0700, 0x0900, 0x0b00][DBPBCOD as usize],
        floor: [0x02f0, 0x02b0, 0x0270, 0x0230, 0x01f0, 0x0170, 0x00f0, -0x0800][FLOORCOD as usize],
        fgain: [0x080, 0x100, 0x180, 0x200, 0x280, 0x300, 0x380, 0x400][4],
        snroffset: ((((csnroffst as i32) - 15) << 4) + fsnroffst as i32) << 2,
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

/// Bit allocation for a full-bandwidth channel, bins 0..end (A/52 7.2).
fn bit_allocation(exps: &[u8], end: usize, p: &Ba) -> Vec<u8> {
    let start = 0usize;
    let mut psd = vec![0i32; 256];
    let mut bndpsd = [0i32; 50];
    for bin in start..end {
        psd[bin] = 3072 - (i32::from(exps[bin]) << 7);
    }
    let mut j = start;
    let mut k = MASKTAB[start];
    loop {
        let lastbin = (BNDTAB[k] + BNDSZ[k]).min(end);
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
    let bndstrt = MASKTAB[start];
    let bndend = MASKTAB[end - 1] + 1;

    // excitation and lowcomp, matching A/52 7.2.2
    let mut excite = [0i32; 50];
    let mut lowcomp = 0i32;
    let mut fastleak = 0i32;
    let mut slowleak = 0i32;
    let mut begin = bndstrt;
    if bndstrt == 0 {
        lowcomp = lowcomp1(lowcomp, bndpsd[0], bndpsd[1], 384);
        excite[0] = bndpsd[0] - p.fgain - lowcomp;
        lowcomp = lowcomp1(lowcomp, bndpsd[1], bndpsd[2], 384);
        excite[1] = bndpsd[1] - p.fgain - lowcomp;
        begin = 7;
        for band in 2..7usize {
            lowcomp = lowcomp1(lowcomp, bndpsd[band], bndpsd[band + 1], 384);
            fastleak = bndpsd[band] - p.fgain;
            slowleak = bndpsd[band] - p.sgain;
            excite[band] = fastleak - lowcomp;
            if bndpsd[band] <= bndpsd[band + 1] {
                begin = band + 1;
                break;
            }
        }
        let end1 = bndend.min(22);
        for band in begin..end1 {
            lowcomp = lowcomp_band(lowcomp, bndpsd[band], bndpsd[band + 1], band);
            fastleak = (fastleak - p.fdecay).max(bndpsd[band] - p.fgain);
            slowleak = (slowleak - p.sdecay).max(bndpsd[band] - p.sgain);
            excite[band] = (fastleak - lowcomp).max(slowleak);
        }
        begin = 22;
    }
    for band in begin..bndend {
        fastleak = (fastleak - p.fdecay).max(bndpsd[band] - p.fgain);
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
        mask[bnd] = HTH_48[bnd].max(ex);
    }

    let mut bap = vec![0u8; end];
    let mut bin = start;
    let mut kk = bndstrt;
    while bin < end {
        let lastbin = (BNDTAB[kk] + BNDSZ[kk]).min(end);
        let mut mk = mask[kk] - p.snroffset - p.floor;
        if mk < 0 {
            mk = 0;
        }
        mk &= 0x1fe0;
        mk += p.floor;
        while bin < lastbin {
            let address = ((psd[bin] - mk) >> 5).clamp(0, 63) as usize;
            bap[bin] = BAPTAB[address];
            bin += 1;
        }
        kk += 1;
    }
    bap
}

fn d15_code(m: [i32; 3]) -> u32 {
    25 * (m[0] + 2) as u32 + 5 * (m[1] + 2) as u32 + (m[2] + 2) as u32
}

fn d15_decode(code: u32) -> [i32; 3] {
    [(code / 25) as i32 - 2, ((code % 25) / 5) as i32 - 2, (code % 5) as i32 - 2]
}

/// The exponent the generated coefficients start from.
///
/// The exponent carries the size of a coefficient, so it sets the level of
/// the sound the stream decodes to. This base puts a playing track at a
/// programme level: the coefficients come out large enough for the sound to
/// be heard and measured, and small enough that the samples the transform
/// produces stay clear of the limit of the format.
const EXPONENT_BASE: i32 = 3;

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



const CSNR: u32 = 4;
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

    let p = params(CSNR, FSNR);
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
                    let prev = if bin == 1 { i32::from(e[0]) } else { i32::from(e[(bin - 1).min(end - 1)]) };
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
            let bap = bit_allocation(&exps_all[ch], end, &p);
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
    let five_eighths = (FRAME_BYTES >> 1) + (FRAME_BYTES >> 3);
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

/// Fully decodes every syncframe of an AC-3 elementary stream.
pub fn decode_ac3(stream: &[u8]) -> Result<Vec<DecodedAc3Frame>, String> {
    let mut frames = Vec::new();
    let mut off = 0usize;
    while off + FRAME_BYTES <= stream.len() {
        let frame = &stream[off..off + FRAME_BYTES];
        if frame[0] != 0x0B || frame[1] != 0x77 {
            return Err(format!("AC-3: missing syncword at byte {off}"));
        }
        let five_eighths = (FRAME_BYTES >> 1) + (FRAME_BYTES >> 3);
        let crc1_ok = crc16(&frame[2..five_eighths]) == 0;
        let crc2_ok = crc16(&frame[2..FRAME_BYTES]) == 0;
        if !crc1_ok || !crc2_ok {
            return Err(format!("AC-3: CRC failure at byte {off} (crc1_ok={crc1_ok}, crc2_ok={crc2_ok})"));
        }
        frames.push(decode_frame(frame, crc1_ok, crc2_ok)?);
        off += FRAME_BYTES;
    }
    if off != stream.len() {
        return Err("AC-3: trailing partial frame".into());
    }
    Ok(frames)
}

fn decode_frame(frame: &[u8], crc1_ok: bool, crc2_ok: bool) -> Result<DecodedAc3Frame, String> {
    let mut br = BitReader { data: frame, pos: 0 };
    br.get(16)?;
    br.get(16)?;
    let fscod = br.get(2)?;
    let frmsizecod = br.get(6)?;
    if fscod != 0 || frmsizecod != 0x14 {
        return Err("AC-3: unexpected sample rate or frame size".into());
    }
    let bsid = br.get(5)?;
    let bsmod = br.get(3)? as u8;
    if bsid != 8 {
        return Err("AC-3: unexpected bsid".into());
    }
    let acmod = br.get(3)?;
    if acmod != 2 {
        return Err("AC-3: expected stereo".into());
    }
    br.get(2)?; // dsurmod
    let lfeon = br.get(1)?;
    if lfeon != 0 {
        return Err("AC-3: unexpected LFE".into());
    }
    br.get(5)?; // dialnorm
    if br.get(1)? == 1 { br.get(8)?; } // compre
    if br.get(1)? == 1 { br.get(8)?; } // langcode
    if br.get(1)? == 1 { br.get(8)?; } // audprodie
    if br.get(1)? == 1 { br.get(8)?; } // copyrightb
    br.get(1)?; // origbs
    if br.get(1)? == 1 { br.get(14)?; } // timecod1e
    if br.get(1)? == 1 { br.get(14)?; } // timecod2e
    if br.get(1)? == 1 {
        let n = br.get(6)?;
        br.get(((n + 1) * 8) as u8)?;
    }

    let end = end_mant_for(CHBWCOD);
    let bits = br.pos;
    let mut _cplinu = false;
    let mut exps = [vec![0u8; end], vec![0u8; end]];
    let mut ba = params(0, 0);
    let mut coeffs = Vec::new();
    let mut all_exps: Vec<Vec<Vec<u8>>> = Vec::new();
    for blk in 0..6 {
        let mut g = Groups::default();
        br.get(2)?;
        br.get(2)?;
        if br.get(1)? == 1 { br.get(8)?; }
        let cplstre = br.get(1)?;
        if blk == 0 && br_peek_note() {}
        if cplstre == 1 {
            let cpl_in_use = br.get(1)? == 1;
            if cpl_in_use {
                return Err("AC-3: coupling not used by fixture".into());
            }
        } else if blk == 0 {
            return Err("AC-3: new coupling strategy must be present in block 0".into());
        }
        let rematstr = br.get(1)?;
        if rematstr == 1 {
            br.get(4)?;
        }
        let mut new_exp = [false; 2];
        for ch in 0..2 {
            let s = br.get(2)?;
            new_exp[ch] = s != 0;
            if s != 0 && s != 1 {
                return Err("AC-3: fixture uses D15 exponents only".into());
            }
        }
        for ch in 0..2 {
            if new_exp[ch] {
                let bw_code = br.get(6)?;
                if end_mant_for(bw_code) != end {
                    return Err(format!("AC-3: unexpected channel bandwidth {bw_code} blk {blk} at bit {}", br.pos));
                }
            }
        }
        for ch in 0..2 {
            if new_exp[ch] {
                let mut prev = br.get(4)? as i32;
                exps[ch][0] = prev as u8;
                let groups = (end - 1).div_ceil(3);
                for gi in 0..groups {
                    let d = d15_decode(br.get(7)?);
                    for (i, delta) in d.iter().enumerate() {
                        prev += delta;
                        let bin = 1 + gi * 3 + i;
                        if bin < end {
                            if !(0..=24).contains(&prev) {
                                return Err("AC-3: exponent out of range".into());
                            }
                            exps[ch][bin] = prev as u8;
                        }
                    }
                }
                br.get(2)?;
            }
        }
        if br.get(1)? == 1 {
            let sd = br.get(2)?;
            let fd = br.get(2)?;
            let sg = br.get(2)?;
            let db = br.get(2)?;
            let fl = br.get(3)?;
            if (sd, fd, sg, db, fl) != (SDYCOD, FDYCOD, SGAINCOD, DBPBCOD, FLOORCOD) {
                return Err("AC-3: unexpected bit allocation parameters".into());
            }
        }
        if br.get(1)? == 1 {
            let cs = br.get(6)?;
            let mut fs = [0u32; 2];
            for f in fs.iter_mut() {
                *f = br.get(4)?;
                br.get(3)?;
            }
            ba = params(cs, fs[0]);
        } else if blk == 0 {
            return Err("AC-3: snr offset must be present in block 0".into());
        }
        if br.get(1)? == 1 {
            return Err("AC-3: delta bit allocation not used by fixture".into());
        }
        if br.get(1)? == 1 {
            let skip = br.get(9)?;
            for _ in 0..skip {
                br.get(8)?;
            }
        }
        let mut block = Vec::new();
        for ch in 0..2 {
            let bap = bit_allocation(&exps[ch], end, &ba);
            let mut c = Vec::with_capacity(end);
            for bin in 0..end {
                let m = read_mantissa(&mut br, bap[bin], &mut g)?;
                let value = m / f64::from(1u32 << exps[ch][bin]);
                c.push(value);
            }
            block.push(c);
        }
        all_exps.push(exps.iter().map(|e| e.clone()).collect());
        coeffs.push(block);
    }
    Ok(DecodedAc3Frame {
        bsmod,
        blocks: 6,
        coeffs,
        exps: all_exps,
        bits,
        crc1_ok,
        crc2_ok,
    })
}

fn br_peek_note() -> bool { false }

/// The number of spectral coefficients in one transform block.
const BINS: usize = 256;
/// The number of samples one transform block produces.
const BLOCK: usize = 512;

/// The cosine table of the inverse transform.
///
/// The transform is built from the angles of the 1024th roots of unity, so
/// the table holds the cosine of every one of them.
fn imdct_table() -> &'static [f64; 1024] {
    static TABLE: std::sync::OnceLock<[f64; 1024]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0.0; 1024];
        for (index, value) in table.iter_mut().enumerate() {
            *value = (std::f64::consts::PI * index as f64 / 512.0).cos();
        }
        table
    })
}

/// The window of the inverse transform.
///
/// The window rises over the first half of a block and falls over the
/// second half, so the falling half of one block and the rising half of
/// the next add up to the samples the two of them share.
fn imdct_window(n: usize) -> f64 {
    (std::f64::consts::PI * (n as f64 + 0.5) / (2.0 * BINS as f64)).sin()
}

/// The inverse modified discrete cosine transform of one block.
///
/// The transform turns the spectral coefficients of a block into the 512
/// time samples of that block (A/52 5.3.2).
fn imdct(coeffs: &[f64], out: &mut [f64; BLOCK]) {
    let table = imdct_table();
    for (n, slot) in out.iter_mut().enumerate() {
        let factor = 2 * n + 1 + BINS / 2;
        let mut sum = 0.0;
        for (k, value) in coeffs.iter().enumerate() {
            if *value == 0.0 {
                continue;
            }
            sum += value * table[(factor * (2 * k + 1)) % 1024];
        }
        *slot = sum * imdct_window(n);
    }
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
    /// The samples of every channel, each channel holding its own run.
    pub planes: Vec<Vec<i16>>,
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
    let frames = decode_ac3(stream)?;
    let Some(first) = frames.first() else {
        return Err("AC-3: no frames to decode".into());
    };
    let channels = first.coeffs[0].len();
    let mut planes = vec![Vec::<f64>::new(); channels];
    let mut carry = vec![[0.0f64; BINS]; channels];
    for frame in &frames {
        for block in 0..frame.blocks {
            for ch in 0..channels {
                let scaled: Vec<f64> = frame.coeffs[block][ch]
                    .iter()
                    .zip(frame.exps[block][ch].iter())
                    .map(|(value, exponent)| value * coefficient_scale(*exponent, law))
                    .collect();
                let mut out = [0.0f64; BLOCK];
                imdct(&scaled, &mut out);
                for index in 0..BINS {
                    planes[ch].push(carry[ch][index] + out[index]);
                }
                carry[ch].copy_from_slice(&out[BINS..]);
            }
        }
    }
    let gain = 32768.0;
    Ok(Ac3Pcm {
        sample_rate: 48_000,
        channels,
        planes: planes
            .into_iter()
            .map(|plane| {
                plane
                    .into_iter()
                    .map(|value| (value * gain).round().clamp(-32768.0, 32767.0) as i16)
                    .collect()
            })
            .collect(),
    })
}

fn read_mantissa(br: &mut BitReader, bap: u8, g: &mut Groups) -> Result<f64, String> {
    let levels_sym = |code: i32, bits: u8| -> f64 {
        let half = 1i32 << (bits - 1);
        let v = if code >= half { code - (1 << bits) } else { code };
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

/// The frame size of each bit rate, in 16-bit words. An even frame size code
/// states the size in words and an odd one states it in bytes; both describe
/// the same frame, so the word count is the same either way.
const AC3_FRAME_WORDS: [usize; 19] = [
    64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1152, 1280,
];

/// The number of full-bandwidth channels each audio coding mode carries.
const AC3_CHANNELS: [u16; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

/// Read the parameters of an AC-3 syncframe header.
pub fn parse_frame_header(frame: &[u8]) -> Option<Ac3Info> {
    if frame.len() < 8 || frame[0] != 0x0B || frame[1] != 0x77 {
        return None;
    }
    let fscod = (frame[4] >> 6) & 0x03;
    let frmsizecod = frame[4] & 0x3F;
    let acmod = (frame[6] >> 5) & 0x07;
    let lfeon = (frame[6] >> 4) & 0x01;
    let sample_rate = match fscod {
        0 => 48_000,
        1 => 44_100,
        2 => 32_000,
        _ => return None,
    };
    let bit_rate_code = (frmsizecod >> 1) as usize;
    let bit_rate_kbps = *AC3_BIT_RATES.get(bit_rate_code)?;
    let frame_words = *AC3_FRAME_WORDS.get(bit_rate_code)?;
    // The frame is a whole number of 16-bit words at 48 kHz and at 32 kHz,
    // and carries one more word at 44.1 kHz for the odd frame size codes.
    let frame_bytes = match fscod {
        0 => frame_words * 2,
        1 => ((bit_rate_kbps as usize * 144000 / 44100) + usize::from(frmsizecod & 1)) * 2,
        _ => (bit_rate_kbps as usize * 96 / 32) * 2,
    };
    let channels = AC3_CHANNELS.get(acmod as usize).copied().unwrap_or(2) + u16::from(lfeon);
    Some(Ac3Info {
        sample_rate,
        channels,
        bit_rate_kbps,
        frame_bytes,
        has_lfe: lfeon != 0,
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

/// Check a Dolby Digital track frame by frame.
///
/// Every frame is read as a whole syncframe and its check word is read
/// again, so a track that was damaged on the way is reported. The bit
/// stream information of every frame is read as well, so a track that does
/// not describe a Dolby Digital stream is reported too.
pub fn validate_stream(stream: &[u8]) -> Result<Ac3Check, String> {
    let split = split_syncframes(stream);
    let mut check = Ac3Check::default();
    for frame in &split.frames {
        let Some(info) = parse_frame_header(frame) else {
            continue;
        };
        // The check word covers the frame after the sync word.
        if crc16(&frame[2..]) != 0 {
            check.crc_errors += 1;
        }
        // The bit stream information names the kind of stream, and only
        // Dolby Digital carries the identifier eight.
        if (frame[5] >> 3) & 0x1F != 8 {
            return Err("The sound track is not a Dolby Digital stream".into());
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
    while pos + 8 <= buffer.len() {
        if buffer[pos] != 0x0B || buffer[pos + 1] != 0x77 {
            pos += 1;
            continue;
        }
        let Some(info) = parse_frame_header(&buffer[pos..]) else {
            pos += 1;
            continue;
        };
        let size = info.frame_bytes.max(8);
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

/// The tail of a Dolby Digital track is silent when its last frames are
/// the same frame.
///
/// A Dolby Digital frame carries no clock of its own, so a track that has
/// gone quiet is written as the same frame over and over. A track that is
/// still playing is written as frames that differ from one another, so the
/// frames that end the track tell whether the sound has stopped there.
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
    tail.iter().all(|frame| frame == &tail[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "Needs a scratch fixture, and the reader does not take a track that uses coupling yet"]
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
}
