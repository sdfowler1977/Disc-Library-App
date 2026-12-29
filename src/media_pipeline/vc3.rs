//! SMPTE ST 2019-1 resolution-independent 8-bit 4:2:2 HQ, CID 1272.
//! Each independently predicted scan line is coded to a whole-word budget.
//! More workers change neither the budget nor the order of the indices.
use super::{
    compute::ComputeTopology,
    prores::{dct_cos_table, fdct8x8, idct8x8},
};
use std::sync::OnceLock;

// Tables D.3, E.7–E.9. The amplitude alphabet has four canonical VLC
// sub-tables, selected by the presence of preceding zeros and high bits.
const WEIGHT: [[u32; 64]; 2] = [
    [
        0, 32, 33, 33, 37, 37, 41, 42, 32, 34, 33, 35, 36, 38, 41, 43, 33, 33, 33, 36, 37, 39, 41,
        44, 33, 33, 35, 36, 38, 40, 44, 50, 33, 36, 35, 38, 39, 44, 49, 51, 38, 36, 38, 39, 44, 47,
        51, 58, 38, 39, 41, 44, 47, 51, 57, 59, 41, 42, 45, 47, 53, 55, 57, 57,
    ],
    [
        0, 32, 34, 34, 40, 41, 55, 61, 35, 35, 35, 39, 42, 52, 62, 75, 35, 39, 41, 44, 52, 58, 68,
        77, 43, 45, 48, 53, 58, 65, 74, 80, 45, 55, 59, 63, 66, 74, 76, 89, 59, 65, 66, 70, 77, 73,
        90, 84, 63, 66, 74, 76, 73, 82, 86, 82, 65, 70, 73, 73, 77, 80, 82, 82,
    ],
];
const SCAN: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];
const DC: [(u32, u32); 12] = [
    (0, 3),
    (12, 4),
    (13, 4),
    (1, 3),
    (2, 3),
    (3, 3),
    (4, 3),
    (5, 3),
    (14, 4),
    (30, 5),
    (62, 6),
    (63, 6),
];

fn amplitude(n: u32, run: bool, extended: bool) -> (u32, u32) {
    let (start, code, len) = match (extended, run, n) {
        (true, true, _) => (1, 65472, 16),
        (true, false, 1..=16) => (1, 16317, 14),
        (true, false, 17..=37) => (17, 32678, 15),
        (true, false, 40) => (40, 32699, 15),
        (true, false, 38..=39) => (38, 65412, 16),
        (true, false, _) => (41, 65414, 16),
        (false, true, 1) => (1, 1, 2),
        (false, true, 2) => (2, 26, 5),
        (false, true, 3) => (3, 57, 6),
        (false, true, 4) => (4, 119, 7),
        (false, true, 5) => (5, 245, 8),
        (false, true, 6..=7) => (6, 498, 9),
        (false, true, 8..=9) => (8, 1007, 10),
        (false, true, 10..=11) => (10, 2026, 11),
        (false, true, 12..=14) => (12, 4067, 12),
        (false, true, 15..=18) => (15, 8153, 13),
        (false, true, 19..=24) => (19, 16333, 14),
        (false, true, 25..=30) => (25, 32700, 15),
        (false, true, _) => (31, 65438, 16),
        (false, false, 1) => (1, 0, 2),
        (false, false, 2) => (2, 4, 3),
        (false, false, 3) => (3, 10, 4),
        (false, false, 4..=5) => (4, 24, 5),
        (false, false, 6..=8) => (6, 54, 6),
        (false, false, 9..=11) => (9, 116, 7),
        (false, false, 12..=16) => (12, 240, 8),
        (false, false, 17..=22) => (17, 492, 9),
        (false, false, 23..=29) => (23, 1000, 10),
        (false, false, 30..=37) => (30, 2018, 11),
        (false, false, 38..=48) => (38, 4056, 12),
        (false, false, 49..=61) => (49, 8140, 13),
        _ => (62, 16314, 14),
    };
    (code + n - start, len)
}

fn zeros(n: u32) -> (u32, u32) {
    match n {
        1 => (0, 1),
        2 => (4, 3),
        3..=4 => (n + 7, 4),
        5..=8 => (n + 19, 5),
        9..=12 => (n + 47, 6),
        13 => (120, 7),
        14 => (242, 8),
        15..=16 => (n + 471, 9),
        20..=21 => (n + 468, 9),
        17..=19 => (n + 963, 10),
        _ => (n + 961, 10),
    }
}

#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    buf: u64,
    used: u32,
}
impl Bits {
    fn put(&mut self, (v, n): (u32, u32)) {
        self.buf = (self.buf << n) | u64::from(v);
        self.used += n;
        if self.used >= 32 {
            self.used -= 32;
            self.bytes
                .extend_from_slice(&((self.buf >> self.used) as u32).to_be_bytes());
        }
    }
    fn block(&mut self, block: &[i32; 64], predictor: &mut i32, q: u32, chroma: bool) {
        let dc = block[0];
        let d = dc - *predictor;
        *predictor = dc;
        let n = d.unsigned_abs().checked_ilog2().map_or(0, |n| n + 1);
        self.put(DC[n as usize]);
        if n != 0 {
            self.put(((if d < 0 { d - 1 } else { d }) as u32 & ((1 << n) - 1), n));
        }
        let mut run = 0;
        for &pos in &SCAN[1..] {
            let a = block[pos].unsigned_abs() * 32 / (q * WEIGHT[chroma as usize][pos]);
            if a == 0 {
                run += 1;
                continue;
            }
            let index = (a - 1) >> 6;
            self.put(amplitude((a - 1) % 64 + 1, run != 0, index != 0));
            self.put(((block[pos] < 0) as u32, 1));
            if index != 0 {
                self.put((index, 4));
            }
            if run != 0 {
                self.put(zeros(run));
                run = 0;
            }
        }
        self.put((0b1011, 4));
    }
}

pub struct Encoder {
    width: usize,
    height: usize,
    cos: [[f64; 8]; 8],
    last: Option<Vec<u8>>,
}
impl Encoder {
    pub fn new(width: usize, height: usize) -> Result<Self, String> {
        if width < 16
            || height < 16
            || width > usize::from(u16::MAX)
            || height > usize::from(u16::MAX)
            || (width | height) & 1 != 0
        {
            return Err("DNxHR requires even dimensions from 16 through 65534".into());
        }
        Ok(Self {
            width,
            height,
            cos: dct_cos_table(),
            last: None,
        })
    }
    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last.as_deref()
    }

    fn row(&self, planes: [&[u8]; 3], row: usize, limit: usize) -> Vec<u8> {
        let mut blocks = Vec::with_capacity(self.width.div_ceil(16) * 8);
        for x in (0..self.width).step_by(16) {
            for dy in [0, 8] {
                for (p, dx) in [(0, 0), (0, 8), (1, 0), (2, 0)] {
                    let shift = usize::from(p != 0);
                    let stride = self.width >> shift;
                    let mut pixels = [0i16; 64];
                    for j in 0..8 {
                        let line = (row * 16 + dy + j).min(self.height - 1);
                        for i in 0..8 {
                            let col = ((x >> shift) + dx + i).min(stride - 1);
                            let sample = |r: usize| i16::from(planes[p][r * stride + col]);
                            // Centre-sited 4:2:0 to 4:2:2, clamping both edges.
                            let v = if p == 0 {
                                sample(line)
                            } else {
                                let other = if line % 2 == 0 {
                                    line.saturating_sub(2)
                                } else {
                                    (line + 2).min(self.height - 1)
                                };
                                (3 * sample(line / 2) + sample(other / 2) + 2) / 4
                            };
                            pixels[j * 8 + i] = v - 128;
                        }
                    }
                    let coeff = fdct8x8(&pixels, &self.cos).map(|v| (v + 4).div_euclid(8));
                    blocks.push((p, coeff));
                }
            }
        }
        let encode = |q: u32| {
            let mut bits = Bits::default();
            let mut pred = [0; 3];
            for mb in blocks.chunks_exact(8) {
                bits.put((q << 1, 12));
                for (p, block) in mb {
                    bits.block(block, &mut pred[*p], q, *p != 0);
                }
                if bits.bytes.len() > limit {
                    return None;
                }
            }
            if bits.used != 0 {
                bits.put((0, 32 - bits.used));
            }
            (bits.bytes.len() <= limit).then_some(bits.bytes)
        };
        // Bracket the first fitting scale, then refine within the bracket.
        let (mut lo, mut hi) = (0, 1);
        let mut best = loop {
            if let Some(bytes) = encode(hi) {
                break bytes;
            }
            lo = hi;
            hi *= 2;
        };
        while hi - lo > 1 {
            let mid = (hi + lo) / 2;
            if let Some(bytes) = encode(mid) {
                best = bytes;
                hi = mid;
            } else {
                lo = mid;
            }
        }
        best
    }

    pub fn encode(
        &mut self,
        topology: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
    ) -> Result<Vec<u8>, String> {
        let pixels = self.width * self.height;
        if y.len() < pixels || u.len() < pixels / 4 || v.len() < pixels / 4 {
            return Err("Short DNxHR picture".into());
        }
        let rows = self.height.div_ceil(16);
        let header = 0x170 + 4 * rows.max(68);
        let count = rows * self.width.div_ceil(16);
        let size = (((917504u64 * count as u64 / 8160 + 2048) / 4096) * 4096).max(8192) as usize;
        let budget = (size - header - 4) / rows & !3;
        let mut data = vec![0; header];
        data[..4].copy_from_slice(&(header as u32).to_be_bytes());
        data[4..8].copy_from_slice(&[3, 1, 0x80, 0xa0]);
        data[24..26].copy_from_slice(&(self.height as u16).to_be_bytes());
        data[26..28].copy_from_slice(&(self.width as u16).to_be_bytes());
        data.copy_within(24..26, 29);
        data[33..35].copy_from_slice(&[0x38, 0x88]);
        data[40..44].copy_from_slice(&1272u32.to_be_bytes());
        data[44] = 0x80;
        data[95] = 1;
        data[0x167] = 2;
        data[0x16a..0x16c].copy_from_slice(&((header - 0x170 + 4) as u16).to_be_bytes());
        data[0x16c..0x16e].copy_from_slice(&(rows as u16).to_be_bytes());
        data[0x16f] = 16;
        let workers = topology.active_workers(rows);
        let mut lines = vec![Vec::new(); rows];
        let encoder = &*self;
        std::thread::scope(|s| {
            let group = rows.div_ceil(workers);
            for (i, chunk) in lines.chunks_mut(group).enumerate() {
                s.spawn(move || {
                    for (j, bytes) in chunk.iter_mut().enumerate() {
                        *bytes = encoder.row([y, u, v], i * group + j, budget);
                    }
                });
            }
        });
        for (i, row) in lines.into_iter().enumerate() {
            let start = 0x170 + i * 4;
            let offset = (data.len() - header) as u32;
            data[start..start + 4].copy_from_slice(&offset.to_be_bytes());
            data.extend(row);
        }
        data.resize(size - 4, 0);
        data.extend_from_slice(&0x600dc0deu32.to_be_bytes());
        self.last = Some(data.clone());
        Ok(data)
    }
}

/// Decoded 8-bit 4:2:2 picture from a SMPTE ST 2019-1 VC-3 / DNxHR HQ (`AVdh`) frame.
#[derive(Clone, Debug)]
pub struct DecodedVc3Frame {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub cb: Vec<u8>,
    pub cr: Vec<u8>,
}

impl DecodedVc3Frame {
    /// Downsample decoded 8-bit 4:2:2 planes to 8-bit planar YUV420p.
    pub fn to_yuv420p_8bit(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let cw = self.width / 2;
        let ch = self.height / 2;
        let mut u = Vec::with_capacity(cw * ch);
        let mut v = Vec::with_capacity(cw * ch);
        for row in 0..ch {
            let r0 = (row * 2).min(self.height.saturating_sub(1));
            let r1 = (row * 2 + 1).min(self.height.saturating_sub(1));
            for col in 0..cw {
                let c0 = u16::from(self.cb[r0 * cw + col]);
                let c1 = u16::from(self.cb[r1 * cw + col]);
                u.push(((c0 + c1 + 1) >> 1) as u8);
                let d0 = u16::from(self.cr[r0 * cw + col]);
                let d1 = u16::from(self.cr[r1 * cw + col]);
                v.push(((d0 + d1 + 1) >> 1) as u8);
            }
        }
        (self.y.clone(), u, v)
    }
}

#[derive(Clone, Copy, Default)]
struct DcEntry {
    n: u8,
    len: u8,
}

#[derive(Clone, Copy, Default)]
struct RunEntry {
    run: u8,
    len: u8,
}

#[derive(Clone, Copy, Default)]
struct AcEntry {
    /// `0` = EOB; `1..=64` = amplitude base level.
    level: u8,
    /// Bit 0 = run follows, Bit 1 = extended 4-bit index follows.
    flags: u8,
    len: u8,
}

struct Vc3DecodeTables {
    dc: [DcEntry; 64],
    zeros: [RunEntry; 1024],
    ac: Box<[AcEntry]>,
    cos: [[f64; 8]; 8],
}

fn decode_tables() -> &'static Vc3DecodeTables {
    static TABLES: OnceLock<Vc3DecodeTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut dc = [DcEntry::default(); 64];
        for (n, &(code, len)) in DC.iter().enumerate() {
            let shift = 6 - len;
            let start = (code as usize) << shift;
            let span = 1usize << shift;
            for slot in &mut dc[start..start + span] {
                *slot = DcEntry {
                    n: n as u8,
                    len: len as u8,
                };
            }
        }
        let mut zeros_tbl = [RunEntry::default(); 1024];
        for run in 1..=62u32 {
            let (code, len) = zeros(run);
            let shift = 10 - len;
            let start = (code as usize) << shift;
            let span = 1usize << shift;
            for slot in &mut zeros_tbl[start..start + span] {
                *slot = RunEntry {
                    run: run as u8,
                    len: len as u8,
                };
            }
        }
        let mut ac = vec![AcEntry::default(); 65536].into_boxed_slice();
        {
            let ac_slice: &mut [AcEntry] = &mut ac;
            // EOB = (0b1011, 4)
            let eob_start = (0b1011usize) << 12;
            for slot in &mut ac_slice[eob_start..eob_start + (1 << 12)] {
                *slot = AcEntry {
                    level: 0,
                    flags: 0,
                    len: 4,
                };
            }
            for extended in [false, true] {
                for run in [false, true] {
                    let flags = u8::from(run) | (u8::from(extended) << 1);
                    for level in 1..=64u32 {
                        let (code, len) = amplitude(level, run, extended);
                        let shift = 16 - len;
                        let start = (code as usize) << shift;
                        let span = 1usize << shift;
                        for slot in &mut ac_slice[start..start + span] {
                            *slot = AcEntry {
                                level: level as u8,
                                flags,
                                len: len as u8,
                            };
                        }
                    }
                }
            }
        }
        Vc3DecodeTables {
            dc,
            zeros: zeros_tbl,
            ac,
            cos: dct_cos_table(),
        }
    })
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_pos: 0,
            total_bits: data.len().saturating_mul(8),
        }
    }

    fn peek(&self, count: u32) -> u32 {
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        let mut word = 0u32;
        for i in 0..4 {
            word <<= 8;
            if let Some(&b) = self.data.get(byte_idx + i) {
                word |= u32::from(b);
            }
        }
        let aligned = word << bit_off;
        aligned >> (32 - count)
    }

    fn skip(&mut self, count: u32) -> Result<(), String> {
        let next = self
            .bit_pos
            .checked_add(count as usize)
            .ok_or("DNxHR bitstream offset overflow")?;
        if next > self.total_bits {
            return Err("Truncated DNxHR scan line".into());
        }
        self.bit_pos = next;
        Ok(())
    }

    fn get(&mut self, count: u32) -> Result<u32, String> {
        if count == 0 {
            return Ok(0);
        }
        let val = self.peek(count);
        self.skip(count)?;
        Ok(val)
    }
}

fn decode_block(
    br: &mut BitReader<'_>,
    tbl: &Vc3DecodeTables,
    predictor: &mut i32,
    q: u32,
    chroma: bool,
) -> Result<[i32; 64], String> {
    let mut coeffs = [0i32; 64];
    let dc_entry = tbl.dc[br.peek(6) as usize];
    if dc_entry.len == 0 {
        return Err("Invalid DNxHR DC VLC codeword".into());
    }
    br.skip(u32::from(dc_entry.len))?;
    let n = u32::from(dc_entry.n);
    let d = if n == 0 {
        0
    } else {
        let raw = br.get(n)?;
        if (raw >> (n - 1)) != 0 {
            raw as i32
        } else {
            (raw as i32) - ((1i32 << n) - 1)
        }
    };
    let dc = predictor
        .checked_add(d)
        .ok_or("DNxHR DC predictor overflow")?;
    *predictor = dc;
    coeffs[0] = dc.saturating_mul(8);

    let weights = &WEIGHT[usize::from(chroma)];
    let mut idx = 1usize;
    loop {
        let entry = tbl.ac[br.peek(16) as usize];
        if entry.len == 0 {
            return Err("Invalid DNxHR AC VLC codeword".into());
        }
        br.skip(u32::from(entry.len))?;
        if entry.level == 0 {
            break;
        }
        let neg = br.get(1)? != 0;
        let extended = (entry.flags & 2) != 0;
        let run_follows = (entry.flags & 1) != 0;
        let index = if extended { br.get(4)? } else { 0 };
        let a = (index << 6) + u32::from(entry.level);
        if run_follows {
            let run_entry = tbl.zeros[br.peek(10) as usize];
            if run_entry.len == 0 {
                return Err("Invalid DNxHR zero-run VLC codeword".into());
            }
            br.skip(u32::from(run_entry.len))?;
            idx += usize::from(run_entry.run);
        }
        if idx >= 64 {
            return Err("DNxHR AC coefficient index out of bounds".into());
        }
        let pos = SCAN[idx];
        let mag = ((2 * u64::from(a) + 1) * u64::from(q) * u64::from(weights[pos]) / 8) as i32;
        coeffs[pos] = if neg { -mag } else { mag };
        idx += 1;
    }
    Ok(coeffs)
}

fn decode_row(
    slice: &[u8],
    width: usize,
    row_height: usize,
    tbl: &Vc3DecodeTables,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), String> {
    let cw = width / 2;
    let mut y_row = vec![0u8; width * row_height];
    let mut cb_row = vec![128u8; cw * row_height];
    let mut cr_row = vec![128u8; cw * row_height];
    let mut br = BitReader::new(slice);
    let mut pred = [0i32; 3];
    for x in (0..width).step_by(16) {
        let q_field = br.get(12)?;
        let q = q_field >> 1;
        if q == 0 {
            return Err("Invalid DNxHR macroblock quantizer scale 0".into());
        }
        for dy in [0usize, 8usize] {
            for (p, dx) in [(0usize, 0usize), (0, 8), (1, 0), (2, 0)] {
                let coeffs = decode_block(&mut br, tbl, &mut pred[p], q, p != 0)?;
                let pixels = idct8x8(&coeffs, &tbl.cos);
                let shift = usize::from(p != 0);
                let stride = width >> shift;
                let dst = match p {
                    0 => &mut y_row,
                    1 => &mut cb_row,
                    _ => &mut cr_row,
                };
                for j in 0..8 {
                    let ly = dy + j;
                    if ly >= row_height {
                        break;
                    }
                    let base_x = (x >> shift) + dx;
                    for i in 0..8 {
                        let col = base_x + i;
                        if col >= stride {
                            break;
                        }
                        dst[ly * stride + col] = (pixels[j * 8 + i] + 128).clamp(0, 255) as u8;
                    }
                }
            }
        }
    }
    Ok((y_row, cb_row, cr_row))
}

/// Decode one SMPTE ST 2019-1 VC-3 / DNxHR HQ (CID 1272, `AVdh`) frame into
/// 8-bit 4:2:2 planar buffers using the multicore CPU baseline.
pub fn decode_frame(data: &[u8]) -> Result<DecodedVc3Frame, String> {
    if data.len() < 0x174 {
        return Err("Truncated DNxHR frame header".into());
    }
    if &data[data.len() - 4..] != &0x600dc0deu32.to_be_bytes() {
        return Err("Missing DNxHR end-of-frame marker".into());
    }
    let header = u32::from_be_bytes(data[..4].try_into().unwrap()) as usize;
    let height = usize::from(u16::from_be_bytes(data[24..26].try_into().unwrap()));
    let width = usize::from(u16::from_be_bytes(data[26..28].try_into().unwrap()));
    let cid = u32::from_be_bytes(data[40..44].try_into().unwrap());
    if cid != 1272 {
        return Err(format!(
            "Unsupported DNxHR compression ID {cid} (expected 1272 HQ)"
        ));
    }
    if width < 16 || height < 16 || (width | height) & 1 != 0 {
        return Err(format!("Invalid DNxHR picture dimensions {width}x{height}"));
    }
    let rows = usize::from(u16::from_be_bytes(data[0x16c..0x16e].try_into().unwrap()));
    let expected_rows = height.div_ceil(16);
    if rows != expected_rows {
        return Err(format!(
            "DNxHR scan-line count {rows} does not match height {height}"
        ));
    }
    let table_end = 0x170usize
        .checked_add(rows.checked_mul(4).ok_or("DNxHR row table overflow")?)
        .ok_or("DNxHR row table overflow")?;
    if header < table_end || header > data.len() - 4 {
        return Err("Invalid DNxHR header size".into());
    }
    let payload = &data[header..data.len() - 4];
    let mut offsets = Vec::with_capacity(rows);
    for i in 0..rows {
        let start = 0x170 + i * 4;
        let off = u32::from_be_bytes(data[start..start + 4].try_into().unwrap()) as usize;
        if off > payload.len() {
            return Err("DNxHR row offset exceeds frame payload".into());
        }
        if let Some(&prev) = offsets.last() {
            if off < prev {
                return Err("DNxHR row offsets are not monotonic".into());
            }
        }
        offsets.push(off);
    }

    let tbl = decode_tables();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let workers = cores.min(rows.max(1));
    let mut decoded_rows: Vec<Result<(Vec<u8>, Vec<u8>, Vec<u8>), String>> = (0..rows)
        .map(|_| Ok((Vec::new(), Vec::new(), Vec::new())))
        .collect();

    if workers <= 1 || rows < 2 {
        for r in 0..rows {
            let start = offsets[r];
            let end = if r + 1 < rows {
                offsets[r + 1]
            } else {
                payload.len()
            };
            let row_h = (height - r * 16).min(16);
            decoded_rows[r] = decode_row(&payload[start..end], width, row_h, tbl);
        }
    } else {
        let group = rows.div_ceil(workers);
        std::thread::scope(|s| {
            for (chunk_idx, chunk) in decoded_rows.chunks_mut(group).enumerate() {
                let offsets_ref = &offsets;
                s.spawn(move || {
                    for (j, slot) in chunk.iter_mut().enumerate() {
                        let r = chunk_idx * group + j;
                        let start = offsets_ref[r];
                        let end = if r + 1 < rows {
                            offsets_ref[r + 1]
                        } else {
                            payload.len()
                        };
                        let row_h = (height - r * 16).min(16);
                        *slot = decode_row(&payload[start..end], width, row_h, tbl);
                    }
                });
            }
        });
    }

    let cw = width / 2;
    let mut y = Vec::with_capacity(width * height);
    let mut cb = Vec::with_capacity(cw * height);
    let mut cr = Vec::with_capacity(cw * height);
    for row_res in decoded_rows {
        let (ry, rcb, rcr) = row_res?;
        y.extend_from_slice(&ry);
        cb.extend_from_slice(&rcb);
        cr.extend_from_slice(&rcr);
    }
    Ok(DecodedVc3Frame {
        width,
        height,
        y,
        cb,
        cr,
    })
}

#[cfg(test)]
mod tests {
    use super::super::types::MemoryPolicy;
    use super::*;

    #[test]
    fn conversion_profiles_vc3_prefix_codes_and_padded_scan_lines() {
        let prefix_free = |words: &[(u32, u32)]| {
            for (i, &(a, m)) in words.iter().enumerate() {
                assert!(a < 1 << m);
                for (j, &(b, n)) in words.iter().enumerate() {
                    if i != j && n >= m {
                        assert_ne!(a, b >> (n - m));
                    }
                }
            }
        };
        let mut words = vec![(0b1011, 4)];
        for run in [false, true] {
            for ext in [false, true] {
                words.extend((1..=64).map(|n| amplitude(n, run, ext)));
            }
        }
        prefix_free(&words);
        prefix_free(&DC);
        prefix_free(&(1..=62).map(zeros).collect::<Vec<_>>());

        let (w, h) = (320, 182);
        let y: Vec<u8> = (0..w * h).map(|i| ((i * 31) ^ (i >> 3)) as u8).collect();
        let c = vec![128; w * h / 4];
        let mut encoder = Encoder::new(w, h).unwrap();
        let encode = |encoder: &mut Encoder, mode| {
            encoder
                .encode(&ComputeTopology::discover(mode, false), &y, &c, &c)
                .unwrap()
        };
        let frame = encode(&mut encoder, MemoryPolicy::Standard);
        assert!(frame == encode(&mut encoder, MemoryPolicy::Yolo));
        assert_eq!(frame.len(), 28672);
        assert_eq!(frame[frame.len() - 4..], 0x600dc0deu32.to_be_bytes());
        let offsets: Vec<_> = frame[0x170..0x170 + 12 * 4]
            .chunks_exact(4)
            .map(|b| u32::from_be_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(offsets[0], 0);
        assert!(offsets.windows(2).all(|a| a[0] < a[1] && a[1] % 4 == 0));
        assert!(encoder
            .encode(
                &ComputeTopology::discover(MemoryPolicy::Standard, false),
                &[],
                &c,
                &c
            )
            .is_err());

        // Verify decode_frame round-trip fidelity on padded non-multiple-of-16 dimensions.
        let decoded = decode_frame(&frame).expect("decode DNxHR HQ frame");
        assert_eq!((decoded.width, decoded.height), (w, h));
        let (dy, du, dv) = decoded.to_yuv420p_8bit();
        assert_eq!(dy.len(), w * h);
        assert_eq!(du.len(), (w / 2) * (h / 2));
        assert_eq!(dv.len(), (w / 2) * (h / 2));
        let mse: f64 = y
            .iter()
            .zip(&dy)
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            / (y.len() as f64);
        assert!(
            mse < 150.0,
            "DNxHR round-trip textured luma MSE too high: {mse:.2}"
        );
        assert!(du.iter().all(|&v| v.abs_diff(128) <= 4));
        assert!(dv.iter().all(|&v| v.abs_diff(128) <= 4));

        // Verify near-exact fidelity on natural smooth/gradient content (q = 1).
        let smooth_y: Vec<u8> = (0..h)
            .flat_map(|row| (0..w).map(move |col| (24 + (row * 180 / h) + (col * 40 / w)) as u8))
            .collect();
        let smooth_u: Vec<u8> = vec![96; w * h / 4];
        let smooth_v: Vec<u8> = vec![164; w * h / 4];
        let smooth_frame = encoder
            .encode(
                &ComputeTopology::discover(MemoryPolicy::Standard, false),
                &smooth_y,
                &smooth_u,
                &smooth_v,
            )
            .unwrap();
        let smooth_dec = decode_frame(&smooth_frame).unwrap();
        let (sy, su, sv) = smooth_dec.to_yuv420p_8bit();
        let smooth_mse: f64 = smooth_y
            .iter()
            .zip(&sy)
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            / (smooth_y.len() as f64);
        assert!(
            smooth_mse < 2.0,
            "DNxHR round-trip smooth luma MSE too high: {smooth_mse:.2}"
        );
        assert!(su.iter().all(|&v| v.abs_diff(96) <= 2));
        assert!(sv.iter().all(|&v| v.abs_diff(164) <= 2));

        // Corrupt EOF marker and truncated payload are cleanly rejected.
        let mut corrupt = frame.clone();
        *corrupt.last_mut().unwrap() ^= 0xff;
        assert!(decode_frame(&corrupt).is_err());
        assert!(decode_frame(&frame[..64]).is_err());
    }
}
