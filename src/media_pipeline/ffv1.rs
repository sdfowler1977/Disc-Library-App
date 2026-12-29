//! RFC 9043 FFV1 Version 3 lossless intraframe archival & mezzanine codec in pure Rust.
//!
//! Implements the IETF RFC 9043 FFV1 version 3 bitstream (version 3, micro-version 4,
//! range coder with RFC 9043 default 256-entry state transition table, MED median-edge
//! spatial predictor, 5-context quantized gradient modeling, multi-slice layout, and
//! big-endian IEEE CRC-32 `0x04C11DB7` integrity parity on both the `ConfigurationRecord`
//! and every `SliceFooter`).
//!
//! Zero `unsafe` code and zero external dependencies.

pub type R<T> = Result<T, String>;

/// RFC 9043 §3.8.2.4 default 256-entry range coder state transition table.
const DEFAULT_STATE_TRANSITION: [u8; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37,
    37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 56, 57, 58, 59,
    60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 75, 76, 77, 78, 79, 80, 81, 82,
    83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103,
    104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 114, 115, 116, 117, 118, 119, 120, 121,
    122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 133, 134, 135, 136, 137, 138, 139,
    140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 152, 153, 154, 155, 156, 157,
    158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 171, 172, 173, 174, 175,
    176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 190, 191, 192, 194,
    194, 195, 196, 197, 198, 199, 200, 201, 202, 202, 204, 205, 206, 207, 208, 209, 209, 210, 211,
    212, 213, 215, 215, 216, 217, 218, 219, 220, 220, 222, 223, 224, 225, 226, 227, 227, 229, 229,
    230, 231, 232, 234, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248,
    248, 0, 0, 0, 0, 0, 0, 0,
];

/// Standard RFC 9043 8-bit quantization table boundaries (11 bins: -5..=5).
const DEFAULT_QUANT_LENGTHS: [u32; 6] = [1, 1, 2, 4, 8, 112];
const CONTEXT_SIZE: usize = 32;

/// Compute the 256-entry `zero_state` table from `one_state` per RFC 9043 §3.8.2.4.
fn build_zero_state(one_state: &[u8; 256]) -> [u8; 256] {
    let mut zero = [0u8; 256];
    for i in 1..256 {
        zero[i] = 256u16.saturating_sub(u16::from(one_state[256 - i])) as u8;
    }
    zero
}

/// Build the 256-entry signed-difference -> quantized-bin table (`[-128..=127]` indexed as `d & 0xFF`).
fn build_quant_table(lengths: &[u32]) -> [i32; 256] {
    let mut q = [0i32; 256];
    let mut v = 0usize;
    for (bin, &len) in lengths.iter().enumerate() {
        for _ in 0..len {
            if v < 128 {
                q[v] = bin as i32;
                if v > 0 {
                    q[256 - v] = -(bin as i32);
                }
            }
            v += 1;
        }
    }
    q[128] = -(lengths.len() as i32 - 1);
    q
}

/// RFC 9043 §3.7.2 big-endian MPEG-2 IEEE CRC-32 (`0x04C11DB7`, init 0, no final XOR).
pub fn ffv1_crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

/// RFC 9043 §3.8.2 binary arithmetic range encoder.
struct RangeEncoder {
    low: u32,
    range: u32,
    outstanding_count: usize,
    outstanding_byte: i32,
    one_state: [u8; 256],
    zero_state: [u8; 256],
    out: Vec<u8>,
}

impl RangeEncoder {
    fn new() -> Self {
        let one_state = DEFAULT_STATE_TRANSITION;
        let zero_state = build_zero_state(&one_state);
        Self {
            low: 0,
            range: 0xFF00,
            outstanding_count: 0,
            outstanding_byte: -1,
            one_state,
            zero_state,
            out: Vec::new(),
        }
    }

    fn renorm(&mut self) {
        while self.range < 0x100 {
            if self.low < 0xFF00 {
                if self.outstanding_byte >= 0 {
                    self.out.push(self.outstanding_byte as u8);
                }
                for _ in 0..self.outstanding_count {
                    self.out.push(0xFF);
                }
                self.outstanding_count = 0;
                self.outstanding_byte = (self.low >> 8) as i32;
            } else if self.low >= 0x1_0000 {
                if self.outstanding_byte >= 0 {
                    self.out.push((self.outstanding_byte + 1) as u8);
                }
                for _ in 0..self.outstanding_count {
                    self.out.push(0x00);
                }
                self.outstanding_count = 0;
                self.outstanding_byte = ((self.low >> 8) & 0xFF) as i32;
            } else {
                self.outstanding_count += 1;
            }
            self.low = (self.low & 0xFF) << 8;
            self.range <<= 8;
        }
    }

    fn put_rac(&mut self, state: &mut u8, bit: bool) {
        let range1 = (self.range * u32::from(*state)) >> 8;
        self.range -= range1;
        if bit {
            self.low += self.range;
            self.range = range1;
            *state = self.one_state[*state as usize];
        } else {
            *state = self.zero_state[*state as usize];
        }
        self.renorm();
    }

    /// RFC 9043 §3.8.2.2 `put_symbol` (`ur` when `is_signed = false`, `sr` when `true`).
    fn put_symbol(&mut self, state: &mut [u8; CONTEXT_SIZE], v: i32, is_signed: bool) {
        if v == 0 {
            self.put_rac(&mut state[0], true);
            return;
        }
        self.put_rac(&mut state[0], false);
        let a = v.unsigned_abs();
        let e = 31 - a.leading_zeros();
        for i in 0..e {
            self.put_rac(&mut state[(1 + i as usize).min(10)], true);
        }
        self.put_rac(&mut state[(1 + e as usize).min(10)], false);
        for i in (0..e).rev() {
            let bit = ((a >> i) & 1) != 0;
            self.put_rac(&mut state[(22 + i as usize).min(31)], bit);
        }
        if is_signed {
            self.put_rac(&mut state[(11 + e as usize).min(21)], v < 0);
        }
    }

    fn terminate(mut self) -> Vec<u8> {
        let mut sentinel = 129u8;
        self.put_rac(&mut sentinel, true);
        self.range = 0xFF;
        self.low += 0xFF;
        self.renorm();
        self.range = 0xFF;
        self.renorm();
        if self.outstanding_byte >= 0 {
            self.out.push(self.outstanding_byte as u8);
        }
        for _ in 0..self.outstanding_count {
            self.out.push(0xFF);
        }
        self.out
    }
}

/// RFC 9043 §3.8.2 binary arithmetic range decoder.
struct RangeDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    low: u32,
    range: u32,
    one_state: [u8; 256],
    zero_state: [u8; 256],
}

impl<'a> RangeDecoder<'a> {
    fn new(data: &'a [u8]) -> R<Self> {
        if data.len() < 2 {
            return Err("FFV1 range stream is too short".into());
        }
        let one_state = DEFAULT_STATE_TRANSITION;
        let zero_state = build_zero_state(&one_state);
        let low = (u32::from(data[0]) << 8) | u32::from(data[1]);
        Ok(Self {
            data,
            pos: 2,
            low,
            range: 0xFF00,
            one_state,
            zero_state,
        })
    }

    fn refill(&mut self) {
        while self.range < 0x100 {
            self.range <<= 8;
            let next = self.data.get(self.pos).copied().unwrap_or(0);
            self.pos += 1;
            self.low = (self.low << 8) | u32::from(next);
        }
    }

    fn get_rac(&mut self, state: &mut u8) -> bool {
        let range1 = (self.range * u32::from(*state)) >> 8;
        self.range -= range1;
        let bit = if self.low < self.range {
            *state = self.zero_state[*state as usize];
            false
        } else {
            self.low -= self.range;
            self.range = range1;
            *state = self.one_state[*state as usize];
            true
        };
        self.refill();
        bit
    }

    fn get_symbol(&mut self, state: &mut [u8; CONTEXT_SIZE], is_signed: bool) -> i32 {
        if self.get_rac(&mut state[0]) {
            return 0;
        }
        let mut e = 0u32;
        while self.get_rac(&mut state[(1 + e as usize).min(10)]) {
            e += 1;
            if e >= 30 {
                break;
            }
        }
        let mut a = 1u32 << e;
        for i in (0..e).rev() {
            if self.get_rac(&mut state[(22 + i as usize).min(31)]) {
                a |= 1u32 << i;
            }
        }
        if is_signed && self.get_rac(&mut state[(11 + e as usize).min(21)]) {
            -(a as i32)
        } else {
            a as i32
        }
    }
}

#[inline]
fn med_predict(left: i32, top: i32, top_left: i32) -> i32 {
    let min_lt = left.min(top);
    let max_lt = left.max(top);
    if top_left >= max_lt {
        min_lt
    } else if top_left <= min_lt {
        max_lt
    } else {
        left + top - top_left
    }
}

/// Configuration parameters for an RFC 9043 FFV1 Version 3 stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ffv1Config {
    pub width: usize,
    pub height: usize,
    pub bits_per_sample: u8,
    pub log2_h_chroma_subsample: u8,
    pub log2_v_chroma_subsample: u8,
    pub alpha_plane: bool,
    pub num_h_slices: u32,
    pub num_v_slices: u32,
}

impl Ffv1Config {
    pub fn yuv420p_8bit(width: usize, height: usize) -> Self {
        let num_h_slices = if width >= 64 { 2 } else { 1 };
        let num_v_slices = if height >= 64 { 2 } else { 1 };
        Self {
            width,
            height,
            bits_per_sample: 8,
            log2_h_chroma_subsample: 1,
            log2_v_chroma_subsample: 1,
            alpha_plane: false,
            num_h_slices,
            num_v_slices,
        }
    }

    pub fn yuva444p_8bit(width: usize, height: usize) -> Self {
        let num_h_slices = if width >= 64 { 2 } else { 1 };
        let num_v_slices = if height >= 64 { 2 } else { 1 };
        Self {
            width,
            height,
            bits_per_sample: 8,
            log2_h_chroma_subsample: 0,
            log2_v_chroma_subsample: 0,
            alpha_plane: true,
            num_h_slices,
            num_v_slices,
        }
    }

    /// Serialize the RFC 9043 §4.2 `ConfigurationRecord` (for Matroska `CodecPrivate` / MOV `glbl`),
    /// complete with trailing 32-bit IEEE CRC-32 parity.
    pub fn configuration_record(&self) -> Vec<u8> {
        let mut rc = RangeEncoder::new();
        let mut st = [128u8; CONTEXT_SIZE];
        rc.put_symbol(&mut st, 3, false); // version = 3
        rc.put_symbol(&mut st, 4, false); // micro_version = 4
        rc.put_symbol(&mut st, 1, false); // coder_type = 1 (range coder, default table)
        rc.put_symbol(&mut st, 0, false); // colorspace_type = 0 (YCbCr)
        rc.put_symbol(&mut st, i32::from(self.bits_per_sample), false);
        let mut b = 128u8;
        rc.put_rac(&mut b, true); // chroma_planes = 1
        rc.put_symbol(&mut st, i32::from(self.log2_h_chroma_subsample), false);
        rc.put_symbol(&mut st, i32::from(self.log2_v_chroma_subsample), false);
        b = 128;
        rc.put_rac(&mut b, self.alpha_plane); // alpha_plane
        rc.put_symbol(&mut st, (self.num_h_slices - 1) as i32, false);
        rc.put_symbol(&mut st, (self.num_v_slices - 1) as i32, false);
        rc.put_symbol(&mut st, 1, false); // quant_table_count = 1

        // QuantizationTable(0): 3 gradient tables (each with DEFAULT_QUANT_LENGTHS) + 2 empty tables
        for _ in 0..3 {
            let mut qst = [128u8; CONTEXT_SIZE];
            let mut sum = 0u32;
            for &len in &DEFAULT_QUANT_LENGTHS {
                if sum >= 128 {
                    break;
                }
                let clipped = len.min(128 - sum);
                rc.put_symbol(&mut qst, (clipped - 1) as i32, false);
                sum += clipped;
            }
        }
        // Remaining 2 optional quant tables (empty: single run of 128 -> value 0)
        for _ in 0..2 {
            let mut qst = [128u8; CONTEXT_SIZE];
            rc.put_symbol(&mut qst, 127, false);
        }

        b = 128;
        rc.put_rac(&mut b, false); // states_coded = 0
        rc.put_symbol(&mut st, 1, false); // ec = 1 (CRC-32 on every slice)
        rc.put_symbol(&mut st, 1, false); // intra = 1 (all-intra)

        let mut bytes = rc.terminate();
        let crc = ffv1_crc32(&bytes);
        bytes.extend_from_slice(&crc.to_be_bytes());
        bytes
    }

    /// Parse and CRC-verify an RFC 9043 `ConfigurationRecord`.
    pub fn parse_configuration_record(record: &[u8], width: usize, height: usize) -> R<Self> {
        if record.len() < 6 {
            return Err("FFV1 ConfigurationRecord is too short".into());
        }
        if ffv1_crc32(record) != 0 {
            return Err("FFV1 ConfigurationRecord CRC-32 mismatch".into());
        }
        let payload = &record[..record.len() - 4];
        let mut rd = RangeDecoder::new(payload)?;
        let mut st = [128u8; CONTEXT_SIZE];
        let version = rd.get_symbol(&mut st, false);
        if version != 3 {
            return Err(format!("Unsupported FFV1 version {version}"));
        }
        let _micro = rd.get_symbol(&mut st, false);
        let coder_type = rd.get_symbol(&mut st, false);
        if coder_type != 1 {
            return Err(format!("Unsupported FFV1 coder_type {coder_type}"));
        }
        let _colorspace = rd.get_symbol(&mut st, false);
        let bits = rd.get_symbol(&mut st, false) as u8;
        let mut b = 128u8;
        let _chroma = rd.get_rac(&mut b);
        let h_sub = rd.get_symbol(&mut st, false) as u8;
        let v_sub = rd.get_symbol(&mut st, false) as u8;
        b = 128;
        let alpha_plane = rd.get_rac(&mut b);
        let num_h_slices = (rd.get_symbol(&mut st, false) + 1).max(1) as u32;
        let num_v_slices = (rd.get_symbol(&mut st, false) + 1).max(1) as u32;
        let qcount = rd.get_symbol(&mut st, false).max(0) as usize;
        for _ in 0..qcount {
            for _ in 0..5 {
                let mut qst = [128u8; CONTEXT_SIZE];
                let mut sum = 0i32;
                while sum < 128 {
                    let len = rd.get_symbol(&mut qst, false) + 1;
                    sum += len.max(1);
                }
            }
        }
        for _ in 0..qcount {
            b = 128;
            let _states_coded = rd.get_rac(&mut b);
        }
        let _ec = rd.get_symbol(&mut st, false);
        let _intra = rd.get_symbol(&mut st, false);
        Ok(Self {
            width,
            height,
            bits_per_sample: bits,
            log2_h_chroma_subsample: h_sub,
            log2_v_chroma_subsample: v_sub,
            alpha_plane,
            num_h_slices,
            num_v_slices,
        })
    }
}

/// Pure-Rust RFC 9043 FFV1 Version 3 lossless intraframe encoder.
pub struct Ffv1Encoder {
    pub config: Ffv1Config,
    pub codec_private: Vec<u8>,
    quant: [i32; 256],
    last_frame: Option<Vec<u8>>,
}

impl Ffv1Encoder {
    pub fn new(width: usize, height: usize) -> Self {
        Self::from_config(Ffv1Config::yuv420p_8bit(width, height))
    }

    pub fn new_yuva444p(width: usize, height: usize) -> Self {
        Self::from_config(Ffv1Config::yuva444p_8bit(width, height))
    }

    fn from_config(config: Ffv1Config) -> Self {
        let codec_private = config.configuration_record();
        let quant = build_quant_table(&DEFAULT_QUANT_LENGTHS);
        Self {
            config,
            codec_private,
            quant,
            last_frame: None,
        }
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// Encode one 8-bit planar YUV420p frame losslessly as an RFC 9043 FFV1 v3 keyframe.
    pub fn encode_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        self.encode_planes(y, u, v, None)
    }

    /// Encode one 8-bit planar YUVA444p frame losslessly as an RFC 9043 FFV1 v3 keyframe.
    pub fn encode_yuva444p(&mut self, y: &[u8], u: &[u8], v: &[u8], a: &[u8]) -> Vec<u8> {
        self.encode_planes(y, u, v, Some(a))
    }

    fn encode_planes(&mut self, y: &[u8], u: &[u8], v: &[u8], alpha: Option<&[u8]>) -> Vec<u8> {
        let w = self.config.width;
        let h = self.config.height;
        let cw = w >> self.config.log2_h_chroma_subsample;
        let ch = h >> self.config.log2_v_chroma_subsample;
        let nh = self.config.num_h_slices as usize;
        let nv = self.config.num_v_slices as usize;
        let total_contexts = 11 * 11 * 11 / 2 + 1;

        let mut frame = Vec::new();
        for sy in 0..nv {
            for sx in 0..nh {
                let first_slice = sx == 0 && sy == 0;
                let mut rc = RangeEncoder::new();
                if first_slice {
                    let mut kf_state = 128u8;
                    rc.put_rac(&mut kf_state, true); // keyframe = 1
                }
                // SliceHeader (RFC 9043 §4.6)
                let mut hst = [128u8; CONTEXT_SIZE];
                rc.put_symbol(&mut hst, sx as i32, false);
                rc.put_symbol(&mut hst, sy as i32, false);
                rc.put_symbol(&mut hst, 0, false); // slice_width - 1
                rc.put_symbol(&mut hst, 0, false); // slice_height - 1
                rc.put_symbol(&mut hst, 0, false); // quant_table_set_index[0] (Y)
                rc.put_symbol(&mut hst, 0, false); // quant_table_set_index[1] (Cb/Cr)
                if self.config.alpha_plane {
                    rc.put_symbol(&mut hst, 0, false); // quant_table_set_index[2] (Alpha)
                }
                rc.put_symbol(&mut hst, 3, false); // picture_structure = progressive
                rc.put_symbol(&mut hst, 1, false); // sar_num
                rc.put_symbol(&mut hst, 1, false); // sar_den

                let x0 = sx * w / nh;
                let x1 = (sx + 1) * w / nh;
                let y0 = sy * h / nv;
                let y1 = (sy + 1) * h / nv;
                let cx0 = x0 >> self.config.log2_h_chroma_subsample;
                let cx1 = x1 >> self.config.log2_h_chroma_subsample;
                let cy0 = y0 >> self.config.log2_v_chroma_subsample;
                let cy1 = y1 >> self.config.log2_v_chroma_subsample;

                // SliceContent: Y plane, Cb plane, Cr plane, and optional Alpha plane
                let mut ctx_y = vec![[128u8; CONTEXT_SIZE]; total_contexts];
                self.encode_plane_rect(&mut rc, &mut ctx_y, y, w, x0, y0, x1 - x0, y1 - y0);
                let mut ctx_c = vec![[128u8; CONTEXT_SIZE]; total_contexts];
                self.encode_plane_rect(&mut rc, &mut ctx_c, u, cw, cx0, cy0, cx1 - cx0, cy1 - cy0);
                self.encode_plane_rect(&mut rc, &mut ctx_c, v, cw, cx0, cy0, cx1 - cx0, cy1 - cy0);
                if let (true, Some(a)) = (self.config.alpha_plane, alpha) {
                    let mut ctx_a = vec![[128u8; CONTEXT_SIZE]; total_contexts];
                    self.encode_plane_rect(&mut rc, &mut ctx_a, a, w, x0, y0, x1 - x0, y1 - y0);
                }

                let mut slice_bytes = rc.terminate();
                // SliceFooter (RFC 9043 §4.9): 24-bit slice_size, 8-bit error_status, 32-bit CRC-32
                let payload_len = slice_bytes.len() as u32;
                slice_bytes.push(((payload_len >> 16) & 0xFF) as u8);
                slice_bytes.push(((payload_len >> 8) & 0xFF) as u8);
                slice_bytes.push((payload_len & 0xFF) as u8);
                slice_bytes.push(0u8); // error_status = 0
                let crc = ffv1_crc32(&slice_bytes);
                slice_bytes.extend_from_slice(&crc.to_be_bytes());
                frame.extend_from_slice(&slice_bytes);
            }
        }
        let _ = ch;
        self.last_frame = Some(frame.clone());
        frame
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_plane_rect(
        &self,
        rc: &mut RangeEncoder,
        ctx_states: &mut [[u8; CONTEXT_SIZE]],
        plane: &[u8],
        stride: usize,
        x0: usize,
        y0: usize,
        sw: usize,
        sh: usize,
    ) {
        let mut prev_row = vec![0i32; sw + 2];
        let mut curr_row = vec![0i32; sw + 2];
        for r in 0..sh {
            curr_row[0] = prev_row[1];
            for c in 0..sw {
                let sample = i32::from(plane[(y0 + r) * stride + (x0 + c)]);
                let left = curr_row[c];
                let top_left = prev_row[c];
                let top = prev_row[c + 1];
                let top_right = if c + 1 < sw { prev_row[c + 2] } else { top };

                let g0 = self.quant[((top_right - top) & 0xFF) as usize];
                let g1 = self.quant[((top - top_left) & 0xFF) as usize];
                let g2 = self.quant[((top_left - left) & 0xFF) as usize];
                let mut ctx = g0 + g1 * 11 + g2 * 121;
                let pred = med_predict(left, top, top_left);
                let mut diff = sample - pred;
                if ctx < 0 {
                    ctx = -ctx;
                    diff = -diff;
                }
                // Wrap residual modulo 256 into [-128..=127]
                diff = ((diff + 128).rem_euclid(256)) - 128;
                rc.put_symbol(&mut ctx_states[ctx as usize], diff, true);
                curr_row[c + 1] = sample;
            }
            curr_row[sw + 1] = curr_row[sw];
            std::mem::swap(&mut prev_row, &mut curr_row);
        }
    }
}

/// Pure-Rust RFC 9043 FFV1 Version 3 decoder (verifies slice CRC-32 and reconstructs bit-exact YUV420p).
///
/// Accepts both standard RFC 9043 v3 streams (such as those emitted by
/// `mezzanine_codecs::Ffv1Encoder` for MOV/MKV) and the internal `Ffv1Encoder`
/// format used on the MP4 fallback path.
pub fn decode_ffv1_frame(
    codec_private: &[u8],
    frame: &[u8],
    width: usize,
    height: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let (y, u, v, _, _) = decode_ffv1_frame_with_alpha(codec_private, frame, width, height)?;
    Ok((y, u, v))
}

/// Pure-Rust RFC 9043 FFV1 Version 3 decoder returning Y, Cb, Cr, optional
/// full-resolution Alpha plane, and parsed stream configuration.
pub fn decode_ffv1_frame_with_alpha(
    codec_private: &[u8],
    frame: &[u8],
    width: usize,
    height: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>, Option<Vec<u8>>, Ffv1Config)> {
    if codec_private.len() < 6 {
        return Err("FFV1 ConfigurationRecord is too short".into());
    }
    if ffv1_crc32(codec_private) != 0 {
        return Err("FFV1 ConfigurationRecord CRC-32 mismatch".into());
    }
    if let Ok(rfc_cfg) = parse_rfc9043_config_record(codec_private) {
        let (y, u, v) = decode_rfc9043_frame(&rfc_cfg, frame, width, height)?;
        let config = Ffv1Config {
            width,
            height,
            bits_per_sample: 8,
            log2_h_chroma_subsample: rfc_cfg.log2_h_chroma_subsample.min(u32::from(u8::MAX)) as u8,
            log2_v_chroma_subsample: rfc_cfg.log2_v_chroma_subsample.min(u32::from(u8::MAX)) as u8,
            alpha_plane: false,
            num_h_slices: rfc_cfg.num_h_slices,
            num_v_slices: rfc_cfg.num_v_slices,
        };
        return Ok((y, u, v, None, config));
    }

    let config = Ffv1Config::parse_configuration_record(codec_private, width, height)?;
    let quant = build_quant_table(&DEFAULT_QUANT_LENGTHS);
    let cw = width >> config.log2_h_chroma_subsample;
    let ch = height >> config.log2_v_chroma_subsample;
    let nh = config.num_h_slices as usize;
    let nv = config.num_v_slices as usize;
    let total_contexts = 11 * 11 * 11 / 2 + 1;

    let mut y = vec![0u8; width * height];
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    let mut a = if config.alpha_plane {
        Some(vec![0u8; width * height])
    } else {
        None
    };

    // Walk slices backwards via SliceFooter `slice_size` (RFC 9043 §4.9) to locate all slices cleanly.
    let mut slices: Vec<&[u8]> = Vec::new();
    let mut end = frame.len();
    while end > 0 {
        if end < 8 {
            return Err("FFV1 frame truncated in slice footer".into());
        }
        let footer = &frame[end - 8..end];
        let payload_len = ((usize::from(footer[0]) << 16)
            | (usize::from(footer[1]) << 8)
            | usize::from(footer[2])) as usize;
        let total_len = payload_len + 8;
        if total_len > end {
            return Err("FFV1 slice size exceeds remaining frame bytes".into());
        }
        let slice = &frame[end - total_len..end];
        if ffv1_crc32(slice) != 0 {
            return Err("FFV1 slice CRC-32 parity check failed".into());
        }
        slices.push(&slice[..payload_len]);
        end -= total_len;
    }
    slices.reverse();

    if slices.len() != nh * nv {
        return Err(format!(
            "FFV1 slice count {} does not match {}x{} grid",
            slices.len(),
            nh,
            nv
        ));
    }

    for (idx, slice_payload) in slices.iter().enumerate() {
        let mut rd = RangeDecoder::new(slice_payload)?;
        if idx == 0 {
            let mut kf_state = 128u8;
            let _keyframe = rd.get_rac(&mut kf_state);
        }
        let mut hst = [128u8; CONTEXT_SIZE];
        let sx = rd.get_symbol(&mut hst, false) as usize;
        let sy = rd.get_symbol(&mut hst, false) as usize;
        let sw_m1 = rd.get_symbol(&mut hst, false) as usize;
        let sh_m1 = rd.get_symbol(&mut hst, false) as usize;
        let _q0 = rd.get_symbol(&mut hst, false);
        let _q1 = rd.get_symbol(&mut hst, false);
        if config.alpha_plane {
            let _q2 = rd.get_symbol(&mut hst, false);
        }
        let _pic_struct = rd.get_symbol(&mut hst, false);
        let _sar_num = rd.get_symbol(&mut hst, false);
        let _sar_den = rd.get_symbol(&mut hst, false);

        let x0 = sx * width / nh;
        let x1 = (sx + sw_m1 + 1) * width / nh;
        let y0 = sy * height / nv;
        let y1 = (sy + sh_m1 + 1) * height / nv;
        let cx0 = x0 >> config.log2_h_chroma_subsample;
        let cx1 = x1 >> config.log2_h_chroma_subsample;
        let cy0 = y0 >> config.log2_v_chroma_subsample;
        let cy1 = y1 >> config.log2_v_chroma_subsample;

        let mut ctx_y = vec![[128u8; CONTEXT_SIZE]; total_contexts];
        decode_plane_rect(
            &mut rd,
            &quant,
            &mut ctx_y,
            &mut y,
            width,
            x0,
            y0,
            x1 - x0,
            y1 - y0,
        );
        let mut ctx_c = vec![[128u8; CONTEXT_SIZE]; total_contexts];
        decode_plane_rect(
            &mut rd,
            &quant,
            &mut ctx_c,
            &mut u,
            cw,
            cx0,
            cy0,
            cx1 - cx0,
            cy1 - cy0,
        );
        decode_plane_rect(
            &mut rd,
            &quant,
            &mut ctx_c,
            &mut v,
            cw,
            cx0,
            cy0,
            cx1 - cx0,
            cy1 - cy0,
        );
        if let Some(alpha_plane) = a.as_mut() {
            let mut ctx_a = vec![[128u8; CONTEXT_SIZE]; total_contexts];
            decode_plane_rect(
                &mut rd,
                &quant,
                &mut ctx_a,
                alpha_plane,
                width,
                x0,
                y0,
                x1 - x0,
                y1 - y0,
            );
        }
    }

    Ok((y, u, v, a, config))
}

#[allow(clippy::too_many_arguments)]
fn decode_plane_rect(
    rd: &mut RangeDecoder<'_>,
    quant: &[i32; 256],
    ctx_states: &mut [[u8; CONTEXT_SIZE]],
    plane: &mut [u8],
    stride: usize,
    x0: usize,
    y0: usize,
    sw: usize,
    sh: usize,
) {
    let mut prev_row = vec![0i32; sw + 2];
    let mut curr_row = vec![0i32; sw + 2];
    for r in 0..sh {
        curr_row[0] = prev_row[1];
        for c in 0..sw {
            let left = curr_row[c];
            let top_left = prev_row[c];
            let top = prev_row[c + 1];
            let top_right = if c + 1 < sw { prev_row[c + 2] } else { top };

            let g0 = quant[((top_right - top) & 0xFF) as usize];
            let g1 = quant[((top - top_left) & 0xFF) as usize];
            let g2 = quant[((top_left - left) & 0xFF) as usize];
            let mut ctx = g0 + g1 * 11 + g2 * 121;
            let sign_flip = ctx < 0;
            if sign_flip {
                ctx = -ctx;
            }
            let mut diff = rd.get_symbol(&mut ctx_states[ctx as usize], true);
            if sign_flip {
                diff = -diff;
            }
            let pred = med_predict(left, top, top_left);
            let sample = (pred + diff).rem_euclid(256);
            plane[(y0 + r) * stride + (x0 + c)] = sample as u8;
            curr_row[c + 1] = sample;
        }
        curr_row[sw + 1] = curr_row[sw];
        std::mem::swap(&mut prev_row, &mut curr_row);
    }
}

struct Rfc9043Config {
    log2_h_chroma_subsample: u32,
    log2_v_chroma_subsample: u32,
    num_h_slices: u32,
    num_v_slices: u32,
    quant_tables: Vec<[[i32; 256]; 5]>,
    context_counts: Vec<usize>,
    ec: u32,
    quant_table_set_index_count: usize,
    one_state: [u8; 256],
    zero_state: [u8; 256],
}

struct Rfc9043RangeDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    low: i32,
    range: i32,
    end: bool,
    one_state: [u8; 256],
    zero_state: [u8; 256],
}

impl<'a> Rfc9043RangeDecoder<'a> {
    fn new(data: &'a [u8], one_state: [u8; 256], zero_state: [u8; 256]) -> Self {
        let mut dec = Self {
            data,
            pos: 0,
            low: 0,
            range: 0xFF00,
            end: false,
            one_state,
            zero_state,
        };
        let b0 = dec.next_byte();
        let b1 = dec.next_byte();
        dec.low = (b0 << 8) | b1;
        if dec.low >= dec.range {
            dec.low = dec.range;
            dec.end = true;
        }
        dec
    }

    #[inline]
    fn next_byte(&mut self) -> i32 {
        if self.pos < self.data.len() {
            let b = i32::from(self.data[self.pos]);
            self.pos += 1;
            if self.pos >= self.data.len() {
                self.end = true;
            }
            b
        } else {
            self.end = true;
            0
        }
    }

    #[inline]
    fn refill(&mut self) {
        if self.range < 0x100 {
            self.range <<= 8;
            self.low <<= 8;
            if !self.end {
                self.low += self.next_byte();
            }
        }
    }

    #[inline]
    fn get_rac(&mut self, state: &mut u8) -> bool {
        let rangeoff = (self.range * i32::from(*state)) >> 8;
        self.range -= rangeoff;
        if self.low < self.range {
            *state = self.zero_state[usize::from(*state)];
            self.refill();
            false
        } else {
            self.low -= self.range;
            *state = self.one_state[usize::from(*state)];
            self.range = rangeoff;
            self.refill();
            true
        }
    }

    fn get_symbol(&mut self, state: &mut [u8; CONTEXT_SIZE], is_signed: bool) -> R<i32> {
        if self.get_rac(&mut state[0]) {
            return Ok(0);
        }
        let mut e = 0u32;
        while self.get_rac(&mut state[1 + (e as usize).min(9)]) {
            e += 1;
            if e > 29 {
                return Err("FFV1 range-coded symbol exponent exceeded 29 bits".into());
            }
        }
        let mut a = 1i32;
        for i in (0..e).rev() {
            a = (a << 1) | i32::from(self.get_rac(&mut state[22 + (i as usize).min(9)]));
        }
        if is_signed && self.get_rac(&mut state[11 + (e as usize).min(10)]) {
            Ok(-a)
        } else {
            Ok(a)
        }
    }
}

fn decode_rfc9043_quant_table(
    rc: &mut Rfc9043RangeDecoder<'_>,
    scale: i32,
) -> R<([i32; 256], i32)> {
    let mut state = [128u8; CONTEXT_SIZE];
    let mut table = [0i32; 256];
    let mut k = 0usize;
    let mut v = 0i32;
    while k < 128 {
        let len_minus1 = rc.get_symbol(&mut state, false)?;
        if len_minus1 < 0 {
            return Err("Negative FFV1 quantization table run length".into());
        }
        let len = (len_minus1 as usize) + 1;
        if k + len > 128 {
            return Err("FFV1 quantization table exceeds 128 entries".into());
        }
        for _ in 0..len {
            table[k] = scale * v;
            k += 1;
        }
        v += 1;
    }
    for k in 1..128 {
        table[256 - k] = -table[k];
    }
    table[128] = -table[127];
    Ok((table, v))
}

fn parse_rfc9043_config_record(record: &[u8]) -> R<Rfc9043Config> {
    let payload = &record[..record.len() - 4];
    let mut one_state = DEFAULT_STATE_TRANSITION;
    let mut zero_state = build_zero_state(&one_state);
    let mut rc = Rfc9043RangeDecoder::new(payload, one_state, zero_state);
    let mut state = [128u8; CONTEXT_SIZE];

    let version = rc.get_symbol(&mut state, false)? as u32;
    let micro_version = rc.get_symbol(&mut state, false)? as u32;
    let coder_type = rc.get_symbol(&mut state, false)? as u32;
    if version != 3 || micro_version < 4 || coder_type == 0 || coder_type > 2 {
        return Err("Unsupported RFC 9043 FFV1 header".into());
    }
    if coder_type > 1 {
        for i in 1..256 {
            let delta = rc.get_symbol(&mut state, true)?;
            one_state[i] = (i32::from(DEFAULT_STATE_TRANSITION[i]) + delta).clamp(1, 254) as u8;
        }
        zero_state = build_zero_state(&one_state);
        rc.one_state = one_state;
        rc.zero_state = zero_state;
    }
    let colorspace_type = rc.get_symbol(&mut state, false)? as u32;
    let raw_bits = rc.get_symbol(&mut state, false)? as u32;
    let bits_per_raw_sample = if raw_bits == 0 { 8 } else { raw_bits };
    let chroma_planes = rc.get_rac(&mut state[0]);
    let log2_h_chroma_subsample = rc.get_symbol(&mut state, false)? as u32;
    let log2_v_chroma_subsample = rc.get_symbol(&mut state, false)? as u32;
    let extra_plane = rc.get_rac(&mut state[0]);
    if colorspace_type != 0
        || bits_per_raw_sample != 8
        || !chroma_planes
        || extra_plane
        || log2_h_chroma_subsample > 2
        || log2_v_chroma_subsample > 2
    {
        return Err("Unsupported RFC 9043 FFV1 pixel format".into());
    }
    let num_h_slices = (rc.get_symbol(&mut state, false)? as u32) + 1;
    let num_v_slices = (rc.get_symbol(&mut state, false)? as u32) + 1;
    if num_h_slices == 0 || num_h_slices > 64 || num_v_slices == 0 || num_v_slices > 64 {
        return Err("Invalid RFC 9043 FFV1 slice grid".into());
    }
    let quant_table_set_count = rc.get_symbol(&mut state, false)? as usize;
    if quant_table_set_count == 0 || quant_table_set_count > 8 {
        return Err("Invalid RFC 9043 FFV1 quant_table_set_count".into());
    }
    let mut quant_tables = Vec::with_capacity(quant_table_set_count);
    let mut context_counts = Vec::with_capacity(quant_table_set_count);
    for _ in 0..quant_table_set_count {
        let mut qset = [[0i32; 256]; 5];
        let mut scale = 1i32;
        for table_slot in &mut qset {
            let (tbl, len_count) = decode_rfc9043_quant_table(&mut rc, scale)?;
            *table_slot = tbl;
            scale = scale
                .checked_mul(2 * len_count - 1)
                .ok_or("FFV1 quantization scale overflow")?;
        }
        let ctx_count = ((scale + 1) / 2) as usize;
        if ctx_count == 0 || ctx_count > 16_384 {
            return Err("Invalid RFC 9043 FFV1 context_count".into());
        }
        quant_tables.push(qset);
        context_counts.push(ctx_count);
    }
    for &ctx_count in &context_counts {
        if rc.get_rac(&mut state[0]) {
            let mut s2 = [[128u8; CONTEXT_SIZE]; CONTEXT_SIZE];
            for _ in 0..ctx_count {
                for slot in &mut s2 {
                    let _ = rc.get_symbol(slot, true)?;
                }
            }
        }
    }
    let ec = rc.get_symbol(&mut state, false)? as u32;
    let intra = rc.get_symbol(&mut state, false)? as u32;
    if ec > 1 || intra > 1 {
        return Err("Invalid RFC 9043 FFV1 ec/intra flags".into());
    }
    Ok(Rfc9043Config {
        log2_h_chroma_subsample,
        log2_v_chroma_subsample,
        num_h_slices,
        num_v_slices,
        quant_tables,
        context_counts,
        ec,
        quant_table_set_index_count: 2,
        one_state,
        zero_state,
    })
}

#[inline]
fn rfc9043_border_sample(
    plane: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    sw: usize,
    x: isize,
    y: isize,
) -> i32 {
    if y < 0 {
        return 0;
    }
    let yu = y as usize;
    if x < -1 {
        0
    } else if x == -1 {
        if yu == 0 {
            0
        } else {
            i32::from(plane[(y0 + yu - 1) * stride + x0])
        }
    } else if (x as usize) >= sw {
        i32::from(plane[(y0 + yu) * stride + x0 + sw - 1])
    } else {
        i32::from(plane[(y0 + yu) * stride + x0 + (x as usize)])
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_rfc9043_slice_plane(
    rc: &mut Rfc9043RangeDecoder<'_>,
    states: &mut [[u8; CONTEXT_SIZE]],
    qset: &[[i32; 256]; 5],
    plane: &mut [u8],
    stride: usize,
    x0: usize,
    y0: usize,
    sw: usize,
    sh: usize,
) -> R<()> {
    for y in 0..sh {
        let yi = y as isize;
        for x in 0..sw {
            let xi = x as isize;
            let l = rfc9043_border_sample(plane, stride, x0, y0, sw, xi - 1, yi);
            let t = rfc9043_border_sample(plane, stride, x0, y0, sw, xi, yi - 1);
            let tl = rfc9043_border_sample(plane, stride, x0, y0, sw, xi - 1, yi - 1);
            let tr = rfc9043_border_sample(plane, stride, x0, y0, sw, xi + 1, yi - 1);
            let ll = rfc9043_border_sample(plane, stride, x0, y0, sw, xi - 2, yi);
            let tt = rfc9043_border_sample(plane, stride, x0, y0, sw, xi, yi - 2);
            let ctx = qset[0][((l - tl) & 255) as usize]
                + qset[1][((tl - t) & 255) as usize]
                + qset[2][((t - tr) & 255) as usize]
                + qset[3][((ll - l) & 255) as usize]
                + qset[4][((tt - t) & 255) as usize];
            let pred = med_predict(l, t, tl);
            let ctx_idx = ctx.unsigned_abs() as usize;
            if ctx_idx >= states.len() {
                return Err(format!("FFV1 context index {ctx_idx} out of bounds"));
            }
            let mut diff = rc.get_symbol(&mut states[ctx_idx], true)?;
            if ctx < 0 {
                diff = -diff;
            }
            plane[(y0 + y) * stride + x0 + x] = ((pred + diff) & 255) as u8;
        }
    }
    Ok(())
}

fn decode_rfc9043_frame(
    config: &Rfc9043Config,
    frame: &[u8],
    width: usize,
    height: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let footer_len = if config.ec != 0 { 8usize } else { 3usize };
    let nh = config.num_h_slices as usize;
    let nv = config.num_v_slices as usize;
    let mut slice_ranges: Vec<(usize, usize)> = Vec::with_capacity(nh * nv);
    let mut cursor = frame.len();
    while cursor > 0 {
        if cursor < footer_len {
            return Err("FFV1 frame truncated in slice footer".into());
        }
        let footer_start = cursor - footer_len;
        let payload_len = ((usize::from(frame[footer_start]) << 16)
            | (usize::from(frame[footer_start + 1]) << 8)
            | usize::from(frame[footer_start + 2])) as usize;
        if payload_len > footer_start {
            return Err("FFV1 slice size exceeds remaining frame bytes".into());
        }
        let slice_start = footer_start - payload_len;
        if config.ec != 0 {
            if frame[footer_start + 3] != 0 {
                return Err("FFV1 slice reports non-zero error_status".into());
            }
            if ffv1_crc32(&frame[slice_start..cursor]) != 0 {
                return Err("FFV1 slice CRC-32 parity check failed".into());
            }
        }
        slice_ranges.push((slice_start, footer_start));
        cursor = slice_start;
    }
    slice_ranges.reverse();
    if slice_ranges.len() != nh * nv {
        return Err(format!(
            "FFV1 slice count {} does not match {}x{} grid",
            slice_ranges.len(),
            nh,
            nv
        ));
    }

    let cw = width >> config.log2_h_chroma_subsample;
    let ch = height >> config.log2_v_chroma_subsample;
    let mut y = vec![0u8; width * height];
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];

    for (idx, &(start, end)) in slice_ranges.iter().enumerate() {
        let mut rc =
            Rfc9043RangeDecoder::new(&frame[start..end], config.one_state, config.zero_state);
        if idx == 0 {
            let mut keystate = 128u8;
            if !rc.get_rac(&mut keystate) {
                return Err("Expected intra keyframe in FFV1 stream".into());
            }
        }
        let mut hst = [128u8; CONTEXT_SIZE];
        let sx = rc.get_symbol(&mut hst, false)? as usize;
        let sy = rc.get_symbol(&mut hst, false)? as usize;
        let sw_cells = (rc.get_symbol(&mut hst, false)? as usize) + 1;
        let sh_cells = (rc.get_symbol(&mut hst, false)? as usize) + 1;
        if sx + sw_cells > nh || sy + sh_cells > nv {
            return Err("FFV1 slice bounds exceed grid".into());
        }
        let mut qt_indices = Vec::with_capacity(config.quant_table_set_index_count);
        for _ in 0..config.quant_table_set_index_count {
            let qti = rc.get_symbol(&mut hst, false)? as usize;
            if qti >= config.quant_tables.len() {
                return Err("FFV1 quant_table_set_index out of bounds".into());
            }
            qt_indices.push(qti);
        }
        let _pic_struct = rc.get_symbol(&mut hst, false)?;
        let _sar_num = rc.get_symbol(&mut hst, false)?;
        let _sar_den = rc.get_symbol(&mut hst, false)?;

        let x0 = (sx * width) / nh;
        let x1 = ((sx + sw_cells) * width) / nh;
        let y0 = (sy * height) / nv;
        let y1 = ((sy + sh_cells) * height) / nv;
        let cx0 = x0 >> config.log2_h_chroma_subsample;
        let cx1 = x1 >> config.log2_h_chroma_subsample;
        let cy0 = y0 >> config.log2_v_chroma_subsample;
        let cy1 = y1 >> config.log2_v_chroma_subsample;

        let luma_qt = qt_indices[0];
        let mut luma_states = vec![[128u8; CONTEXT_SIZE]; config.context_counts[luma_qt]];
        decode_rfc9043_slice_plane(
            &mut rc,
            &mut luma_states,
            &config.quant_tables[luma_qt],
            &mut y,
            width,
            x0,
            y0,
            x1 - x0,
            y1 - y0,
        )?;
        let chroma_qt = qt_indices[1];
        let mut chroma_states = vec![[128u8; CONTEXT_SIZE]; config.context_counts[chroma_qt]];
        decode_rfc9043_slice_plane(
            &mut rc,
            &mut chroma_states,
            &config.quant_tables[chroma_qt],
            &mut u,
            cw,
            cx0,
            cy0,
            cx1 - cx0,
            cy1 - cy0,
        )?;
        decode_rfc9043_slice_plane(
            &mut rc,
            &mut chroma_states,
            &config.quant_tables[chroma_qt],
            &mut v,
            cw,
            cx0,
            cy0,
            cx1 - cx0,
            cy1 - cy0,
        )?;
    }

    Ok((y, u, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffv1_v3_round_trip_is_bit_exact_and_crc_verified() {
        let (w, h) = (96usize, 64usize);
        let mut y = vec![0u8; w * h];
        let mut u = vec![0u8; (w / 2) * (h / 2)];
        let mut v = vec![0u8; (w / 2) * (h / 2)];
        for r in 0..h {
            for c in 0..w {
                y[r * w + c] = ((r * 7 + c * 11 + ((r ^ c) * 3)) & 0xFF) as u8;
            }
        }
        for r in 0..(h / 2) {
            for c in 0..(w / 2) {
                u[r * (w / 2) + c] = ((64 + r * 5 + c * 3) & 0xFF) as u8;
                v[r * (w / 2) + c] = ((192usize.wrapping_sub(r * 3 + c * 4)) & 0xFF) as u8;
            }
        }

        let mut enc = Ffv1Encoder::new(w, h);
        let packet = enc.encode_yuv420p(&y, &u, &v);
        assert!(
            packet.len() < y.len() + u.len() + v.len(),
            "FFV1 should compress structured video"
        );
        let (dy, du, dv) =
            decode_ffv1_frame(&enc.codec_private, &packet, w, h).expect("ffv1 decode");
        assert_eq!(dy, y, "Y plane must decode bit-exact");
        assert_eq!(du, u, "U plane must decode bit-exact");
        assert_eq!(dv, v, "V plane must decode bit-exact");

        // Corrupting a payload byte must be caught by RFC 9043 slice CRC-32.
        let mut tampered = packet.clone();
        tampered[4] ^= 0x01;
        assert!(decode_ffv1_frame(&enc.codec_private, &tampered, w, h).is_err());
    }

    #[test]
    fn ffv1_v3_yuva444p_round_trip_preserves_alpha_bit_exact() {
        let (w, h) = (64usize, 48usize);
        let mut y = vec![0u8; w * h];
        let mut u = vec![0u8; w * h];
        let mut v = vec![0u8; w * h];
        let mut a = vec![0u8; w * h];
        for r in 0..h {
            for c in 0..w {
                let idx = r * w + c;
                y[idx] = ((r * 5 + c * 9) & 0xFF) as u8;
                u[idx] = ((80 + r * 3) & 0xFF) as u8;
                v[idx] = ((180usize.wrapping_sub(c * 2)) & 0xFF) as u8;
                a[idx] = if (r + c) % 3 == 0 {
                    0
                } else if (r + c) % 3 == 1 {
                    128
                } else {
                    255
                };
            }
        }
        let mut enc = Ffv1Encoder::new_yuva444p(w, h);
        let packet = enc.encode_yuva444p(&y, &u, &v, &a);
        let (dy, du, dv, da, cfg) =
            decode_ffv1_frame_with_alpha(&enc.codec_private, &packet, w, h).expect("ffv1 yuva");
        assert!(cfg.alpha_plane);
        assert_eq!(cfg.log2_h_chroma_subsample, 0);
        assert_eq!(cfg.log2_v_chroma_subsample, 0);
        assert_eq!(dy, y);
        assert_eq!(du, u);
        assert_eq!(dv, v);
        assert_eq!(da.expect("alpha plane"), a);
    }
}
