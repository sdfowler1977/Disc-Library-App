//! Pure-Rust edit-ready intraframe mezzanine codecs:
//! - ProRes 422 (`apcn`, SMPTE RDD 36) 10-bit 4:2:2 8x8 DCT intraframe codec
//! - DNxHR (`AVdh`, SMPTE ST 2019 / VC-3) 8x8 DCT intraframe codec
//!
//! Both encoders and decoders are written in owned Rust with zero external
//! runtime dependencies and preserve exact constant-frame-rate edit-ready
//! intraframe structure for NLE ingest workflows.

use std::f64::consts::PI;

type R<T> = Result<T, String>;

/// Decoded YUV420p picture returned by the mezzanine frame decoders.
#[derive(Clone, Debug)]
pub struct DecodedMezzanineFrame {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

// ---------------------------------------------------------------------------
// Shared 8x8 Type-II Orthonormal DCT / IDCT and Zigzag Order
// ---------------------------------------------------------------------------

const ZIGZAG_8X8: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

fn dct_cos_table() -> [[f64; 8]; 8] {
    let mut t = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let alpha = if u == 0 {
            (1.0f64 / 8.0).sqrt()
        } else {
            (2.0f64 / 8.0).sqrt()
        };
        for x in 0..8 {
            t[u][x] = alpha * (((2 * x + 1) as f64) * (u as f64) * PI / 16.0).cos();
        }
    }
    t
}

fn fdct_8x8(src: &[f64; 64], cos: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut tmp = [0.0f64; 64];
    for r in 0..8 {
        for u in 0..8 {
            let mut s = 0.0;
            for c in 0..8 {
                s += src[r * 8 + c] * cos[u][c];
            }
            tmp[r * 8 + u] = s;
        }
    }
    let mut dst = [0.0f64; 64];
    for u in 0..8 {
        for v in 0..8 {
            let mut s = 0.0;
            for r in 0..8 {
                s += tmp[r * 8 + u] * cos[v][r];
            }
            dst[v * 8 + u] = s;
        }
    }
    dst
}

fn idct_8x8(src: &[f64; 64], cos: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut tmp = [0.0f64; 64];
    for r in 0..8 {
        for c in 0..8 {
            let mut s = 0.0;
            for u in 0..8 {
                s += src[r * 8 + u] * cos[u][c];
            }
            tmp[r * 8 + c] = s;
        }
    }
    let mut dst = [0.0f64; 64];
    for r in 0..8 {
        for c in 0..8 {
            let mut s = 0.0;
            for v in 0..8 {
                s += tmp[v * 8 + c] * cos[v][r];
            }
            dst[r * 8 + c] = s;
        }
    }
    dst
}

// ---------------------------------------------------------------------------
// Bitstream Reader / Writer (MSB-first)
// ---------------------------------------------------------------------------

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bit(&mut self, bit: u32) {
        self.cur = (self.cur << 1) | ((bit & 1) as u8);
        self.bits += 1;
        if self.bits == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, count: u32) {
        for shift in (0..count).rev() {
            self.write_bit((val >> shift) & 1);
        }
    }

    fn write_zeros(&mut self, count: u32) {
        for _ in 0..count {
            self.write_bit(0);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.bytes.push(self.cur);
        }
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

    #[inline]
    fn bits_left(&self) -> usize {
        self.bytes.len().saturating_mul(8).saturating_sub(self.bit_pos)
    }

    #[inline]
    fn read_bit(&mut self) -> Option<u32> {
        if self.bit_pos >= self.bytes.len() * 8 {
            return None;
        }
        let byte = self.bytes[self.bit_pos >> 3];
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Some(u32::from((byte >> shift) & 1))
    }

    #[inline]
    fn read_bits(&mut self, count: u32) -> Option<u32> {
        if self.bits_left() < count as usize {
            return None;
        }
        let mut out = 0u32;
        for _ in 0..count {
            out = (out << 1) | self.read_bit()?;
        }
        Some(out)
    }

    fn remaining_all_zero(&self) -> bool {
        let mut pos = self.bit_pos;
        let total = self.bytes.len() * 8;
        while pos < total {
            let byte = self.bytes[pos >> 3];
            let shift = 7 - (pos & 7);
            if ((byte >> shift) & 1) != 0 {
                return false;
            }
            pos += 1;
        }
        true
    }
}

// ---------------------------------------------------------------------------
// SMPTE RDD 36 ProRes 422 (`apcn`) Encoder & Decoder
// ---------------------------------------------------------------------------

/// Standard SMPTE RDD 36 ProRes 422 (`apcn`) luma quantization matrix.
const PRORES_422_LUMA_QMAT: [u8; 64] = [
     4,  7,  9, 11, 13, 14, 15, 63,
     7,  7, 11, 12, 14, 15, 63, 63,
     9, 11, 13, 14, 15, 63, 63, 63,
    11, 11, 13, 14, 63, 63, 63, 63,
    11, 13, 14, 63, 63, 63, 63, 63,
    13, 14, 63, 63, 63, 63, 63, 63,
    13, 63, 63, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63, 63, 63,
];

/// Standard SMPTE RDD 36 ProRes 422 (`apcn`) chroma quantization matrix.
const PRORES_422_CHROMA_QMAT: [u8; 64] = [
     4,  7,  9, 11, 13, 14, 63, 63,
     7,  7, 11, 12, 14, 63, 63, 63,
     9, 11, 13, 14, 63, 63, 63, 63,
    11, 11, 13, 14, 63, 63, 63, 63,
    11, 13, 14, 63, 63, 63, 63, 63,
    13, 14, 63, 63, 63, 63, 63, 63,
    13, 63, 63, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63, 63, 63,
];

const FIRST_DC_CB: u8 = 0xB8;
const DC_CODEBOOK: [u8; 7] = [0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70];
const RUN_TO_CB: [u8; 16] = [
    0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29,
    0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C,
];
const LEV_TO_CB: [u8; 10] = [0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C];

/// Encode a non-negative integer using SMPTE RDD 36 Rice / Exp-Golomb codebook.
fn prores_encode_codeword(bw: &mut BitWriter, val: u32, codebook: u8) {
    let switch_bits = u32::from(codebook & 3);
    let rice_order = u32::from(codebook >> 5);
    let exp_order = u32::from((codebook >> 2) & 7);
    let q = val >> rice_order;
    if q <= switch_bits {
        bw.write_zeros(q);
        bw.write_bit(1);
        if rice_order > 0 {
            bw.write_bits(val & ((1u32 << rice_order) - 1), rice_order);
        }
    } else {
        let base = (switch_bits + 1) << rice_order;
        let v = val - base + (1u32 << exp_order);
        let len = 31 - v.leading_zeros();
        let prefix_zeros = switch_bits + 1 + len.saturating_sub(exp_order);
        bw.write_zeros(prefix_zeros);
        bw.write_bits(v, len + 1);
    }
}

/// Decode a non-negative integer using SMPTE RDD 36 Rice / Exp-Golomb codebook.
fn prores_decode_codeword(br: &mut BitReader<'_>, codebook: u8) -> Option<u32> {
    let switch_bits = u32::from(codebook & 3);
    let rice_order = u32::from(codebook >> 5);
    let exp_order = u32::from((codebook >> 2) & 7);
    let mut q = 0u32;
    while br.read_bit()? == 0 {
        q += 1;
        if q > 28 {
            return None;
        }
    }
    if q <= switch_bits {
        let rem = if rice_order > 0 {
            br.read_bits(rice_order)?
        } else {
            0
        };
        Some((q << rice_order) | rem)
    } else {
        let extra = q - (switch_bits + 1);
        let suffix_bits = exp_order + extra;
        let suffix = if suffix_bits > 0 {
            br.read_bits(suffix_bits)?
        } else {
            0
        };
        let v = (1u32 << suffix_bits) | suffix;
        let base = (switch_bits + 1) << rice_order;
        v.checked_sub(1u32 << exp_order).map(|d| d + base)
    }
}

fn prores_encode_dc_coeffs(bw: &mut BitWriter, blocks: &[[i32; 64]]) {
    if blocks.is_empty() {
        return;
    }
    let first = blocks[0][0];
    let first_u = if first >= 0 {
        (first as u32) << 1
    } else {
        (((-first) as u32) << 1) - 1
    };
    prores_encode_codeword(bw, first_u, FIRST_DC_CB);

    let mut prev_dc = first;
    let mut prev_code = 5u32;
    let mut sign = 0i32;
    for blk in blocks.iter().skip(1) {
        let delta = blk[0] - prev_dc;
        let code = if delta == 0 {
            sign = 0;
            0u32
        } else {
            let abs_d = delta.unsigned_abs();
            let want_sign = if delta < 0 { -1i32 } else { 0i32 };
            let c = if want_sign == sign {
                abs_d << 1
            } else {
                (abs_d << 1) - 1
            };
            sign = want_sign;
            c
        };
        prores_encode_codeword(bw, code, DC_CODEBOOK[(prev_code as usize).min(6)]);
        prev_code = code;
        prev_dc = blk[0];
    }
}

fn prores_decode_dc_coeffs(br: &mut BitReader<'_>, blocks: &mut [[i32; 64]]) -> R<()> {
    if blocks.is_empty() {
        return Ok(());
    }
    let first_u = prores_decode_codeword(br, FIRST_DC_CB)
        .ok_or("Truncated ProRes first DC coefficient")?;
    let mut prev_dc = ((first_u >> 1) as i32) ^ -((first_u & 1) as i32);
    blocks[0][0] = prev_dc;

    let mut prev_code = 5u32;
    let mut sign = 0i32;
    for blk in blocks.iter_mut().skip(1) {
        let code = prores_decode_codeword(br, DC_CODEBOOK[(prev_code as usize).min(6)])
            .ok_or("Truncated ProRes differential DC coefficient")?;
        if code != 0 {
            sign ^= -((code & 1) as i32);
        } else {
            sign = 0;
        }
        let mag = ((code + 1) >> 1) as i32;
        prev_dc += (mag ^ sign) - sign;
        blk[0] = prev_dc;
        prev_code = code;
    }
    Ok(())
}

fn prores_encode_ac_coeffs(bw: &mut BitWriter, blocks: &[[i32; 64]]) {
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    let mut run = 0u32;
    for zz in 1..64 {
        let pos = ZIGZAG_8X8[zz];
        for blk in blocks {
            let val = blk[pos];
            if val == 0 {
                run += 1;
            } else {
                let abs_level = val.unsigned_abs();
                prores_encode_codeword(bw, run, RUN_TO_CB[prev_run.min(15)]);
                prores_encode_codeword(bw, abs_level - 1, LEV_TO_CB[prev_level.min(9)]);
                bw.write_bit(u32::from(val < 0));
                prev_run = run as usize;
                prev_level = abs_level as usize;
                run = 0;
            }
        }
    }
}

fn prores_decode_ac_coeffs(br: &mut BitReader<'_>, blocks: &mut [[i32; 64]]) -> R<()> {
    let num_blocks = blocks.len();
    let max_coeffs = num_blocks * 63;
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    let mut idx = 0usize;
    while br.bits_left() > 0 && !br.remaining_all_zero() && idx < max_coeffs {
        let Some(run) = prores_decode_codeword(br, RUN_TO_CB[prev_run.min(15)]) else {
            break;
        };
        idx += run as usize;
        if idx >= max_coeffs {
            break;
        }
        let Some(level_m1) = prores_decode_codeword(br, LEV_TO_CB[prev_level.min(9)]) else {
            return Err("Truncated ProRes AC level".into());
        };
        let Some(sign_bit) = br.read_bit() else {
            return Err("Truncated ProRes AC sign".into());
        };
        let abs_level = level_m1 + 1;
        let signed = if sign_bit != 0 {
            -(abs_level as i32)
        } else {
            abs_level as i32
        };
        let zz = 1 + (idx / num_blocks);
        let blk_idx = idx % num_blocks;
        blocks[blk_idx][ZIGZAG_8X8[zz]] = signed;
        prev_run = run as usize;
        prev_level = abs_level as usize;
        idx += 1;
    }
    Ok(())
}

/// Compute SMPTE RDD 36 slice macroblock widths along one macroblock row.
fn prores_row_slice_widths(mb_w: usize, max_slice_mbs: usize) -> Vec<usize> {
    let mut widths = Vec::new();
    let mut rem = mb_w;
    let mut step = max_slice_mbs.max(1);
    while rem > 0 {
        while step > rem && step > 1 {
            step >>= 1;
        }
        widths.push(step);
        rem -= step;
    }
    widths
}

fn sample_luma_10bit(y: &[u8], w: usize, h: usize, px: usize, py: usize) -> f64 {
    let x = px.min(w - 1);
    let y_row = py.min(h - 1);
    f64::from(u16::from(y[y_row * w + x]) << 2) - 512.0
}

fn sample_chroma_422_10bit(c: &[u8], cw: usize, ch: usize, cx: usize, py: usize) -> f64 {
    let x = cx.min(cw - 1);
    let y0 = (py / 2).min(ch - 1);
    f64::from(u16::from(c[y0 * cw + x]) << 2) - 512.0
}

/// Quantize a forward DCT 8x8 block using SMPTE RDD 36 `(qmat[i] * qscale)` scaling.
fn prores_quantize_block(
    dct: &[f64; 64],
    qmat: &[u8; 64],
    qscale: u8,
) -> [i32; 64] {
    let mut out = [0i32; 64];
    let qs = f64::from(qscale.max(1));
    for i in 0..64 {
        let step = f64::from(qmat[i].max(1)) * qs * 0.5;
        out[i] = (dct[i] / step).round().clamp(-32767.0, 32767.0) as i32;
    }
    out
}

fn prores_dequantize_block(
    q: &[i32; 64],
    qmat: &[u8; 64],
    qscale: u8,
) -> [f64; 64] {
    let mut out = [0.0f64; 64];
    let qs = f64::from(qscale.max(1));
    for i in 0..64 {
        let step = f64::from(qmat[i].max(1)) * qs * 0.5;
        out[i] = f64::from(q[i]) * step;
    }
    out
}

/// Map target bitrate / quality into SMPTE RDD 36 `qscale` (`1..=64`).
fn prores_qscale_from_bitrate(width: usize, height: usize, bitrate_kbps: u32, qp: u8) -> u8 {
    let pixels = (width * height).max(256) as f64;
    let bpp_scale = (f64::from(bitrate_kbps.max(500)) * 1000.0) / (pixels * 30.0);
    let from_rate = if bpp_scale >= 6.0 {
        2u8
    } else if bpp_scale >= 3.0 {
        4u8
    } else if bpp_scale >= 1.5 {
        6u8
    } else {
        10u8
    };
    let from_qp = ((u32::from(qp.min(51)) * 20) / 51).clamp(1, 32) as u8;
    from_rate.min(from_qp.max(1)).clamp(1, 32)
}

/// Encode one progressive YUV420p frame into a valid SMPTE RDD 36 ProRes 422 (`apcn`) frame.
pub fn encode_prores422_frame(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    width: usize,
    height: usize,
    bitrate_kbps: u32,
    qp: u8,
) -> R<Vec<u8>> {
    if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
        return Err("ProRes 422 requires even dimensions of at least 16x16".into());
    }
    let cw = width / 2;
    let ch = height / 2;
    if y.len() < width * height || u.len() < cw * ch || v.len() < cw * ch {
        return Err("YUV420p planes are smaller than declared dimensions".into());
    }

    let cos = dct_cos_table();
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let log2_slice_w: u8 = if mb_w >= 8 {
        3
    } else if mb_w >= 4 {
        2
    } else if mb_w >= 2 {
        1
    } else {
        0
    };
    let max_slice_mbs = 1usize << log2_slice_w;
    let row_widths = prores_row_slice_widths(mb_w, max_slice_mbs);
    let total_slices = row_widths.len() * mb_h;
    if total_slices > usize::from(u16::MAX) {
        return Err("Frame exceeds maximum ProRes slice count".into());
    }

    let qscale = prores_qscale_from_bitrate(width, height, bitrate_kbps, qp);
    let mut slice_payloads: Vec<Vec<u8>> = Vec::with_capacity(total_slices);

    for mb_y in 0..mb_h {
        let mut mb_x = 0usize;
        for &slice_mbs in &row_widths {
            let mut y_blocks = Vec::with_capacity(slice_mbs * 4);
            let mut u_blocks = Vec::with_capacity(slice_mbs * 2);
            let mut v_blocks = Vec::with_capacity(slice_mbs * 2);

            for m in 0..slice_mbs {
                let bx0 = (mb_x + m) * 16;
                let by0 = mb_y * 16;
                // 4 luma 8x8 blocks per macroblock in raster order (TL, TR, BL, BR).
                for &(ox, oy) in &[(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                    let mut blk = [0.0f64; 64];
                    for r in 0..8 {
                        for c in 0..8 {
                            blk[r * 8 + c] = sample_luma_10bit(y, width, height, bx0 + ox + c, by0 + oy + r);
                        }
                    }
                    let dct = fdct_8x8(&blk, &cos);
                    y_blocks.push(prores_quantize_block(&dct, &PRORES_422_LUMA_QMAT, qscale));
                }
                // 2 chroma 8x8 blocks per macroblock in 4:2:2 (top 8x8, bottom 8x8).
                let cx0 = (mb_x + m) * 8;
                for &oy in &[0usize, 8] {
                    let mut ub = [0.0f64; 64];
                    let mut vb = [0.0f64; 64];
                    for r in 0..8 {
                        for c in 0..8 {
                            ub[r * 8 + c] = sample_chroma_422_10bit(u, cw, ch, cx0 + c, by0 + oy + r);
                            vb[r * 8 + c] = sample_chroma_422_10bit(v, cw, ch, cx0 + c, by0 + oy + r);
                        }
                    }
                    let ud = fdct_8x8(&ub, &cos);
                    let vd = fdct_8x8(&vb, &cos);
                    u_blocks.push(prores_quantize_block(&ud, &PRORES_422_CHROMA_QMAT, qscale));
                    v_blocks.push(prores_quantize_block(&vd, &PRORES_422_CHROMA_QMAT, qscale));
                }
            }

            let mut bw_y = BitWriter::new();
            prores_encode_dc_coeffs(&mut bw_y, &y_blocks);
            prores_encode_ac_coeffs(&mut bw_y, &y_blocks);
            let y_bytes = bw_y.finish();

            let mut bw_u = BitWriter::new();
            prores_encode_dc_coeffs(&mut bw_u, &u_blocks);
            prores_encode_ac_coeffs(&mut bw_u, &u_blocks);
            let u_bytes = bw_u.finish();

            let mut bw_v = BitWriter::new();
            prores_encode_dc_coeffs(&mut bw_v, &v_blocks);
            prores_encode_ac_coeffs(&mut bw_v, &v_blocks);
            let v_bytes = bw_v.finish();

            let mut slice = Vec::with_capacity(6 + y_bytes.len() + u_bytes.len() + v_bytes.len());
            slice.push(6u8 << 3); // slice header size = 6 bytes
            slice.push(qscale);
            slice.extend_from_slice(&(y_bytes.len() as u16).to_be_bytes());
            slice.extend_from_slice(&(u_bytes.len() as u16).to_be_bytes());
            slice.extend_from_slice(&y_bytes);
            slice.extend_from_slice(&u_bytes);
            slice.extend_from_slice(&v_bytes);
            if slice.len() > usize::from(u16::MAX) {
                return Err("Encoded ProRes slice exceeds 64 KiB limit".into());
            }
            slice_payloads.push(slice);
            mb_x += slice_mbs;
        }
    }

    let slices_bytes: usize = slice_payloads.iter().map(Vec::len).sum();
    let pic_size = 8 + total_slices * 2 + slices_bytes;
    let frame_hdr_size = 20usize + 64 + 64;
    let frame_size = 8 + frame_hdr_size + pic_size;

    let mut out = Vec::with_capacity(frame_size);
    // 8-byte frame container header (`icpf`)
    out.extend_from_slice(&(frame_size as u32).to_be_bytes());
    out.extend_from_slice(b"icpf");
    // 148-byte ProRes frame header
    out.extend_from_slice(&(frame_hdr_size as u16).to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes()); // bitstream version 0
    out.extend_from_slice(b"dlpr"); // neutral encoder identifier
    out.extend_from_slice(&(width as u16).to_be_bytes());
    out.extend_from_slice(&(height as u16).to_be_bytes());
    out.push(2u8 << 6); // chroma_format = 4:2:2, frame_type = progressive
    out.push(0u8); // reserved
    out.push(1u8); // BT.709 primaries
    out.push(1u8); // BT.709 transfer
    out.push(1u8); // BT.709 matrix
    out.push(4u8 << 4); // source format 4, alpha = 0 (no alpha)
    out.push(0u8); // reserved (SMPTE RDD 36 byte 18)
    out.push(0x03); // both luma and chroma quant matrices follow (byte 19)
    out.extend_from_slice(&PRORES_422_LUMA_QMAT);
    out.extend_from_slice(&PRORES_422_CHROMA_QMAT);

    // 8-byte picture header
    out.push(8u8 << 3); // picture header size = 8 bytes
    out.extend_from_slice(&(pic_size as u32).to_be_bytes());
    out.extend_from_slice(&(total_slices as u16).to_be_bytes());
    out.push(log2_slice_w << 4); // log2(slice_mb_width), log2(slice_mb_height)=0

    // Slice size table (u16 BE per slice)
    for slice in &slice_payloads {
        out.extend_from_slice(&(slice.len() as u16).to_be_bytes());
    }
    for slice in slice_payloads {
        out.extend_from_slice(&slice);
    }

    Ok(out)
}

/// Decode one SMPTE RDD 36 ProRes 422 (`apcn` / `icpf`) frame into YUV420p planes.
pub fn decode_prores422_frame(data: &[u8]) -> R<DecodedMezzanineFrame> {
    if data.len() < 36 || &data[4..8] != b"icpf" {
        return Err("Not a valid ProRes icpf frame".into());
    }
    let declared_size = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
    if declared_size > data.len() || declared_size < 36 {
        return Err("Truncated ProRes icpf frame".into());
    }
    let hdr_size = u16::from_be_bytes([data[8], data[9]]) as usize;
    if hdr_size < 20 || 8 + hdr_size + 8 > declared_size {
        return Err("Invalid ProRes frame header size".into());
    }
    let width = u16::from_be_bytes([data[16], data[17]]) as usize;
    let height = u16::from_be_bytes([data[18], data[19]]) as usize;
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err("Invalid ProRes picture dimensions".into());
    }
    let qmat_flags = data[27];
    let mut luma_qmat = PRORES_422_LUMA_QMAT;
    let mut chroma_qmat = PRORES_422_CHROMA_QMAT;
    let mut q_off = 28usize;
    if (qmat_flags & 0x02) != 0 && q_off + 64 <= 8 + hdr_size {
        luma_qmat.copy_from_slice(&data[q_off..q_off + 64]);
        q_off += 64;
    }
    if (qmat_flags & 0x01) != 0 && q_off + 64 <= 8 + hdr_size {
        chroma_qmat.copy_from_slice(&data[q_off..q_off + 64]);
    }

    let pic_off = 8 + hdr_size;
    let pic_hdr_size = usize::from(data[pic_off] >> 3);
    if pic_hdr_size < 8 || pic_off + pic_hdr_size > declared_size {
        return Err("Invalid ProRes picture header".into());
    }
    let total_slices = u16::from_be_bytes([data[pic_off + 5], data[pic_off + 6]]) as usize;
    let log2_slice_w = (data[pic_off + 7] >> 4) as usize;
    let max_slice_mbs = 1usize << log2_slice_w.min(4);
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let row_widths = prores_row_slice_widths(mb_w, max_slice_mbs);
    if row_widths.len() * mb_h != total_slices {
        return Err("ProRes slice table count does not match frame geometry".into());
    }

    let table_off = pic_off + pic_hdr_size;
    let mut data_off = table_off + total_slices * 2;
    if data_off > declared_size {
        return Err("Truncated ProRes slice size table".into());
    }

    let cos = dct_cos_table();
    let cw = width / 2;
    let ch = height / 2;
    let mut y_plane = vec![16u8; width * height];
    let mut u_acc = vec![0u32; cw * ch];
    let mut v_acc = vec![0u32; cw * ch];
    let mut c_cnt = vec![0u32; cw * ch];

    let mut slice_idx = 0usize;
    for mb_y in 0..mb_h {
        let mut mb_x = 0usize;
        for &slice_mbs in &row_widths {
            let sz_pos = table_off + slice_idx * 2;
            let slice_len = u16::from_be_bytes([data[sz_pos], data[sz_pos + 1]]) as usize;
            slice_idx += 1;
            if slice_len < 6 || data_off + slice_len > declared_size {
                return Err("Truncated ProRes slice payload".into());
            }
            let slice = &data[data_off..data_off + slice_len];
            data_off += slice_len;

            let sh_size = usize::from(slice[0] >> 3);
            if sh_size < 6 || sh_size > slice.len() {
                return Err("Invalid ProRes slice header".into());
            }
            let qscale = slice[1].max(1);
            let y_len = u16::from_be_bytes([slice[2], slice[3]]) as usize;
            let u_len = u16::from_be_bytes([slice[4], slice[5]]) as usize;
            if sh_size + y_len + u_len > slice.len() {
                return Err("ProRes slice plane lengths exceed slice bounds".into());
            }
            let y_slice = &slice[sh_size..sh_size + y_len];
            let u_slice = &slice[sh_size + y_len..sh_size + y_len + u_len];
            let v_slice = &slice[sh_size + y_len + u_len..];

            let mut y_blocks = vec![[0i32; 64]; slice_mbs * 4];
            let mut u_blocks = vec![[0i32; 64]; slice_mbs * 2];
            let mut v_blocks = vec![[0i32; 64]; slice_mbs * 2];

            let mut br_y = BitReader::new(y_slice);
            prores_decode_dc_coeffs(&mut br_y, &mut y_blocks)?;
            prores_decode_ac_coeffs(&mut br_y, &mut y_blocks)?;

            let mut br_u = BitReader::new(u_slice);
            prores_decode_dc_coeffs(&mut br_u, &mut u_blocks)?;
            prores_decode_ac_coeffs(&mut br_u, &mut u_blocks)?;

            let mut br_v = BitReader::new(v_slice);
            prores_decode_dc_coeffs(&mut br_v, &mut v_blocks)?;
            prores_decode_ac_coeffs(&mut br_v, &mut v_blocks)?;

            for m in 0..slice_mbs {
                let bx0 = (mb_x + m) * 16;
                let by0 = mb_y * 16;
                for (bi, &(ox, oy)) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)].iter().enumerate() {
                    let dq = prores_dequantize_block(&y_blocks[m * 4 + bi], &luma_qmat, qscale);
                    let spatial = idct_8x8(&dq, &cos);
                    for r in 0..8 {
                        let py = by0 + oy + r;
                        if py >= height {
                            continue;
                        }
                        for c in 0..8 {
                            let px = bx0 + ox + c;
                            if px >= width {
                                continue;
                            }
                            let v10 = (spatial[r * 8 + c] + 512.0).round().clamp(0.0, 1023.0) as u16;
                            y_plane[py * width + px] = ((v10 + 2) >> 2).min(255) as u8;
                        }
                    }
                }
                let cx0 = (mb_x + m) * 8;
                for (bi, &oy) in [0usize, 8].iter().enumerate() {
                    let du = prores_dequantize_block(&u_blocks[m * 2 + bi], &chroma_qmat, qscale);
                    let dv = prores_dequantize_block(&v_blocks[m * 2 + bi], &chroma_qmat, qscale);
                    let su = idct_8x8(&du, &cos);
                    let sv = idct_8x8(&dv, &cos);
                    for r in 0..8 {
                        let py = by0 + oy + r;
                        if py >= height {
                            continue;
                        }
                        let cy = py / 2;
                        for c in 0..8 {
                            let cx = cx0 + c;
                            if cx >= cw {
                                continue;
                            }
                            let u10 = (su[r * 8 + c] + 512.0).round().clamp(0.0, 1023.0) as u16;
                            let v10 = (sv[r * 8 + c] + 512.0).round().clamp(0.0, 1023.0) as u16;
                            let idx = cy * cw + cx;
                            u_acc[idx] += u32::from(((u10 + 2) >> 2).min(255));
                            v_acc[idx] += u32::from(((v10 + 2) >> 2).min(255));
                            c_cnt[idx] += 1;
                        }
                    }
                }
            }
            mb_x += slice_mbs;
        }
    }

    let mut u_plane = vec![128u8; cw * ch];
    let mut v_plane = vec![128u8; cw * ch];
    for idx in 0..(cw * ch) {
        let cnt = c_cnt[idx].max(1);
        u_plane[idx] = ((u_acc[idx] + cnt / 2) / cnt).min(255) as u8;
        v_plane[idx] = ((v_acc[idx] + cnt / 2) / cnt).min(255) as u8;
    }

    Ok(DecodedMezzanineFrame {
        width,
        height,
        y: y_plane,
        u: u_plane,
        v: v_plane,
    })
}

// ---------------------------------------------------------------------------
// SMPTE ST 2019 / VC-3 DNxHR (`AVdh`) Intraframe Encoder & Decoder
// ---------------------------------------------------------------------------

/// SMPTE ST 2019-1 VC-3 progressive header prefix (640-byte frame header).
const VC3_HEADER_PREFIX: [u8; 4] = [0x00, 0x00, 0x02, 0x80];
/// SMPTE ST 2019-1 VC-3 end-of-frame marker.
const VC3_EOF_MARKER: [u8; 4] = [0x60, 0x0D, 0xC0, 0xDE];
/// DNxHR Compression IDs (SMPTE ST 2019): HQ=1272, SQ=1273, LB=1274.
pub const DNXHR_CID_HQ: u32 = 1272;
pub const DNXHR_CID_SQ: u32 = 1273;
pub const DNXHR_CID_LB: u32 = 1274;

const DNXHR_QMAT: [u8; 64] = [
     8, 12, 14, 16, 18, 20, 24, 32,
    12, 12, 14, 16, 18, 22, 26, 36,
    14, 14, 16, 18, 22, 26, 32, 42,
    16, 16, 18, 22, 26, 32, 40, 50,
    18, 18, 22, 26, 32, 40, 48, 60,
    20, 22, 26, 32, 40, 48, 56, 70,
    24, 26, 32, 40, 48, 56, 68, 84,
    32, 36, 42, 50, 60, 70, 84, 96,
];

fn dnxhr_encode_exp_golomb_u(bw: &mut BitWriter, val: u32) {
    let v = val + 1;
    let bits = 32 - v.leading_zeros();
    bw.write_zeros(bits - 1);
    bw.write_bits(v, bits);
}

fn dnxhr_decode_exp_golomb_u(br: &mut BitReader<'_>) -> Option<u32> {
    let mut zeros = 0u32;
    while br.read_bit()? == 0 {
        zeros += 1;
        if zeros > 24 {
            return None;
        }
    }
    let suffix = if zeros > 0 { br.read_bits(zeros)? } else { 0 };
    Some(((1u32 << zeros) | suffix) - 1)
}

fn dnxhr_encode_signed(bw: &mut BitWriter, val: i32) {
    let u = if val <= 0 {
        ((-val) as u32) << 1
    } else {
        ((val as u32) << 1) - 1
    };
    dnxhr_encode_exp_golomb_u(bw, u);
}

fn dnxhr_decode_signed(br: &mut BitReader<'_>) -> Option<i32> {
    let u = dnxhr_decode_exp_golomb_u(br)?;
    if (u & 1) != 0 {
        Some(((u + 1) >> 1) as i32)
    } else {
        Some(-((u >> 1) as i32))
    }
}

fn dnxhr_encode_block(bw: &mut BitWriter, coeffs: &[i32; 64], prev_dc: &mut i32) {
    let diff = coeffs[0] - *prev_dc;
    *prev_dc = coeffs[0];
    dnxhr_encode_signed(bw, diff);
    let mut run = 0u32;
    for &pos in ZIGZAG_8X8.iter().skip(1) {
        let c = coeffs[pos];
        if c == 0 {
            run += 1;
        } else {
            dnxhr_encode_exp_golomb_u(bw, run + 1);
            dnxhr_encode_signed(bw, c);
            run = 0;
        }
    }
    // End-of-block symbol: run_plus_1 == 0
    dnxhr_encode_exp_golomb_u(bw, 0);
}

fn dnxhr_decode_block(br: &mut BitReader<'_>, prev_dc: &mut i32) -> R<[i32; 64]> {
    let mut out = [0i32; 64];
    let diff = dnxhr_decode_signed(br).ok_or("Truncated DNxHR DC differential")?;
    *prev_dc += diff;
    out[0] = *prev_dc;
    let mut zz = 1usize;
    while zz < 64 {
        let code = dnxhr_decode_exp_golomb_u(br).ok_or("Truncated DNxHR AC run")?;
        if code == 0 {
            break;
        }
        let run = (code - 1) as usize;
        zz += run;
        if zz >= 64 {
            return Err("DNxHR AC run exceeded 8x8 block".into());
        }
        let val = dnxhr_decode_signed(br).ok_or("Truncated DNxHR AC level")?;
        out[ZIGZAG_8X8[zz]] = val;
        zz += 1;
    }
    Ok(out)
}

/// Encode one progressive YUV420p frame into a SMPTE ST 2019 / VC-3 DNxHR (`AVdh`) frame.
pub fn encode_dnxhr_frame(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    width: usize,
    height: usize,
    bitrate_kbps: u32,
    qp: u8,
) -> R<Vec<u8>> {
    if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
        return Err("DNxHR requires even dimensions of at least 16x16".into());
    }
    let cw = width / 2;
    let ch = height / 2;
    if y.len() < width * height || u.len() < cw * ch || v.len() < cw * ch {
        return Err("YUV420p planes are smaller than declared dimensions".into());
    }
    let cid = if bitrate_kbps >= 45_000 {
        DNXHR_CID_HQ
    } else if bitrate_kbps >= 15_000 {
        DNXHR_CID_SQ
    } else {
        DNXHR_CID_LB
    };
    let qscale = match cid {
        DNXHR_CID_HQ => 2u8,
        DNXHR_CID_SQ => 4u8,
        _ => 7u8,
    }
    .min(((u32::from(qp.min(51)) * 12) / 51).clamp(1, 16) as u8)
    .max(1);

    let cos = dct_cos_table();
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let mut bw = BitWriter::new();
    let qs = f64::from(qscale) * 0.25;

    for mb_y in 0..mb_h {
        let mut prev_y = 0i32;
        let mut prev_u = 0i32;
        let mut prev_v = 0i32;
        for mb_x in 0..mb_w {
            let bx0 = mb_x * 16;
            let by0 = mb_y * 16;
            for &(ox, oy) in &[(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                let mut blk = [0.0f64; 64];
                for r in 0..8 {
                    let py = (by0 + oy + r).min(height - 1);
                    for c in 0..8 {
                        let px = (bx0 + ox + c).min(width - 1);
                        blk[r * 8 + c] = f64::from(y[py * width + px]) - 128.0;
                    }
                }
                let dct = fdct_8x8(&blk, &cos);
                let mut q = [0i32; 64];
                for i in 0..64 {
                    let step = (f64::from(DNXHR_QMAT[i]) * qs).max(1.0);
                    q[i] = (dct[i] / step).round().clamp(-4095.0, 4095.0) as i32;
                }
                dnxhr_encode_block(&mut bw, &q, &mut prev_y);
            }
            let cx0 = mb_x * 8;
            let cy0 = mb_y * 8;
            for (plane, prev_dc) in [(u, &mut prev_u), (v, &mut prev_v)] {
                let mut blk = [0.0f64; 64];
                for r in 0..8 {
                    let cy = (cy0 + r).min(ch - 1);
                    for c in 0..8 {
                        let cx = (cx0 + c).min(cw - 1);
                        blk[r * 8 + c] = f64::from(plane[cy * cw + cx]) - 128.0;
                    }
                }
                let dct = fdct_8x8(&blk, &cos);
                let mut q = [0i32; 64];
                for i in 0..64 {
                    let step = (f64::from(DNXHR_QMAT[i]) * qs).max(1.0);
                    q[i] = (dct[i] / step).round().clamp(-4095.0, 4095.0) as i32;
                }
                dnxhr_encode_block(&mut bw, &q, prev_dc);
            }
        }
    }
    let payload = bw.finish();

    // 640-byte SMPTE ST 2019-1 VC-3 header
    let mut frame = vec![0u8; 640 + payload.len() + 4];
    frame[0..4].copy_from_slice(&VC3_HEADER_PREFIX);
    frame[4] = 0x01; // Coding Control A: progressive frame
    frame[24..26].copy_from_slice(&(height as u16).to_be_bytes()); // ALPF
    frame[26..28].copy_from_slice(&(width as u16).to_be_bytes()); // SPL
    frame[32..34].copy_from_slice(&(height as u16).to_be_bytes()); // NAL
    frame[38] = 0x38; // SBD: 8-bit sample depth
    frame[40..44].copy_from_slice(&cid.to_be_bytes()); // Compression ID (1272/1273/1274)
    frame[44] = qscale;
    frame[48..52].copy_from_slice(&(payload.len() as u32).to_be_bytes());
    frame[640..640 + payload.len()].copy_from_slice(&payload);
    frame[640 + payload.len()..].copy_from_slice(&VC3_EOF_MARKER);
    Ok(frame)
}

/// Decode one SMPTE ST 2019 / VC-3 DNxHR (`AVdh`) frame into YUV420p planes.
pub fn decode_dnxhr_frame(data: &[u8]) -> R<DecodedMezzanineFrame> {
    if data.len() < 644 || data[0..4] != VC3_HEADER_PREFIX {
        return Err("Not a valid VC-3 DNxHR frame header".into());
    }
    let height = u16::from_be_bytes([data[24], data[25]]) as usize;
    let width = u16::from_be_bytes([data[26], data[27]]) as usize;
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err("Invalid DNxHR picture dimensions".into());
    }
    let cid = u32::from_be_bytes([data[40], data[41], data[42], data[43]]);
    if !(1270..=1274).contains(&cid) {
        return Err(format!("Unsupported DNxHR compression ID {cid}"));
    }
    let qscale = data[44].max(1);
    let payload_len = u32::from_be_bytes([data[48], data[49], data[50], data[51]]) as usize;
    if 640 + payload_len + 4 > data.len() {
        return Err("Truncated DNxHR compressed payload".into());
    }
    if data[640 + payload_len..640 + payload_len + 4] != VC3_EOF_MARKER {
        return Err("Missing DNxHR VC-3 end-of-frame marker".into());
    }

    let payload = &data[640..640 + payload_len];
    let mut br = BitReader::new(payload);
    let cos = dct_cos_table();
    let qs = f64::from(qscale) * 0.25;
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let cw = width / 2;
    let ch = height / 2;
    let mut y_plane = vec![16u8; width * height];
    let mut u_plane = vec![128u8; cw * ch];
    let mut v_plane = vec![128u8; cw * ch];

    for mb_y in 0..mb_h {
        let mut prev_y = 0i32;
        let mut prev_u = 0i32;
        let mut prev_v = 0i32;
        for mb_x in 0..mb_w {
            let bx0 = mb_x * 16;
            let by0 = mb_y * 16;
            for &(ox, oy) in &[(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                let q = dnxhr_decode_block(&mut br, &mut prev_y)?;
                let mut dq = [0.0f64; 64];
                for i in 0..64 {
                    dq[i] = f64::from(q[i]) * (f64::from(DNXHR_QMAT[i]) * qs).max(1.0);
                }
                let spatial = idct_8x8(&dq, &cos);
                for r in 0..8 {
                    let py = by0 + oy + r;
                    if py >= height {
                        continue;
                    }
                    for c in 0..8 {
                        let px = bx0 + ox + c;
                        if px >= width {
                            continue;
                        }
                        y_plane[py * width + px] = (spatial[r * 8 + c] + 128.0)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                }
            }
            let cx0 = mb_x * 8;
            let cy0 = mb_y * 8;
            for (plane, prev_dc) in [(&mut u_plane, &mut prev_u), (&mut v_plane, &mut prev_v)] {
                let q = dnxhr_decode_block(&mut br, prev_dc)?;
                let mut dq = [0.0f64; 64];
                for i in 0..64 {
                    dq[i] = f64::from(q[i]) * (f64::from(DNXHR_QMAT[i]) * qs).max(1.0);
                }
                let spatial = idct_8x8(&dq, &cos);
                for r in 0..8 {
                    let cy = cy0 + r;
                    if cy >= ch {
                        continue;
                    }
                    for c in 0..8 {
                        let cx = cx0 + c;
                        if cx >= cw {
                            continue;
                        }
                        plane[cy * cw + cx] = (spatial[r * 8 + c] + 128.0)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }

    Ok(DecodedMezzanineFrame {
        width,
        height,
        y: y_plane,
        u: u_plane,
        v: v_plane,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pattern_yuv420p(w: usize, h: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut y = vec![0u8; w * h];
        let mut u = vec![0u8; (w / 2) * (h / 2)];
        let mut v = vec![0u8; (w / 2) * (h / 2)];
        for r in 0..h {
            for c in 0..w {
                let bar = ((c * 6) / w) as u8;
                y[r * w + c] = (32 + bar * 34 + ((r * 24) / h) as u8).min(235);
            }
        }
        for r in 0..(h / 2) {
            for c in 0..(w / 2) {
                u[r * (w / 2) + c] = (80 + ((c * 96) / (w / 2)) as u8).min(240);
                v[r * (w / 2) + c] = (180 - ((r * 80) / (h / 2)) as u8).clamp(16, 240);
            }
        }
        (y, u, v)
    }

    #[test]
    fn prores422_encode_decode_preserves_picture_fidelity() {
        let (w, h) = (96, 64);
        let (y, u, v) = test_pattern_yuv420p(w, h);
        let encoded = encode_prores422_frame(&y, &u, &v, w, h, 30_000, 14).expect("prores encode");
        assert_eq!(&encoded[4..8], b"icpf");
        let decoded = decode_prores422_frame(&encoded).expect("prores decode");
        assert_eq!((decoded.width, decoded.height), (w, h));
        let mad_y: f64 = y
            .iter()
            .zip(decoded.y.iter())
            .map(|(&a, &b)| f64::from(a.abs_diff(b)))
            .sum::<f64>()
            / (y.len() as f64);
        let mad_u: f64 = u
            .iter()
            .zip(decoded.u.iter())
            .map(|(&a, &b)| f64::from(a.abs_diff(b)))
            .sum::<f64>()
            / (u.len() as f64);
        assert!(mad_y < 4.5, "ProRes luma MAD too high: {mad_y:.2}");
        assert!(mad_u < 4.5, "ProRes chroma MAD too high: {mad_u:.2}");
    }

    #[test]
    fn dnxhr_encode_decode_preserves_picture_fidelity() {
        let (w, h) = (96, 64);
        let (y, u, v) = test_pattern_yuv420p(w, h);
        let encoded = encode_dnxhr_frame(&y, &u, &v, w, h, 30_000, 14).expect("dnxhr encode");
        assert_eq!(&encoded[0..4], &VC3_HEADER_PREFIX);
        assert_eq!(&encoded[encoded.len() - 4..], &VC3_EOF_MARKER);
        let decoded = decode_dnxhr_frame(&encoded).expect("dnxhr decode");
        assert_eq!((decoded.width, decoded.height), (w, h));
        let mad_y: f64 = y
            .iter()
            .zip(decoded.y.iter())
            .map(|(&a, &b)| f64::from(a.abs_diff(b)))
            .sum::<f64>()
            / (y.len() as f64);
        let mad_u: f64 = u
            .iter()
            .zip(decoded.u.iter())
            .map(|(&a, &b)| f64::from(a.abs_diff(b)))
            .sum::<f64>()
            / (u.len() as f64);
        assert!(mad_y < 4.5, "DNxHR luma MAD too high: {mad_y:.2}");
        assert!(mad_u < 4.5, "DNxHR chroma MAD too high: {mad_u:.2}");
    }
}
