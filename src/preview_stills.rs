//! Pure-Rust high-precision still image decoders for the preview viewport:
//! - JPEG (ISO/IEC 10918-1 Baseline `SOF0`, Extended `SOF1`, Progressive `SOF2`,
//!   standard MJPEG default Huffman tables, Grayscale / YCbCr / RGB / CMYK / YCCK)
//! - TIFF (Little/Big-Endian, 8/16-bit Gray/GrayA/Palette/RGB/RGBA, Uncompressed,
//!   PackBits, Deflate/ZIP, LZW, Horizontal Differencing Predictor, Strips & Tiles)
//! - TGA (Truevision Targa, uncompressed & RLE, 8/15/16/24/32-bit with alpha)
//! - QOI (Quite OK Image, lossless RGB/RGBA, sRGB & linear metadata)
//! - GIF (GIF87a/GIF89a LZW, transparency, disposal, multi-frame animation)
//! - DPX (SMPTE 268M 8/10/12/16-bit film/mezzanine stills, big & little endian)
//! - PNM/PFM (`P1`/`P2`/`P3`/`P4`/`P5` 8/16-bit and `PF`/`Pf` 32-bit float HDR)
//! - WebP (`RIFF`/`WEBP` with lossless `VP8L` and lossy `VP8` keyframe decode)
//! - PCX (8-bit paletted, 24-bit RGB and 32-bit RGBA, run-length encoded or plain)
//!
//! 100% pure Rust, zero `unsafe`, zero external crates or binaries (R1).

use crate::preview_media_io::{
    format_smpte_timecode, inflate_zlib_into_public, reserve_byte_buffer, reserve_preview_memory,
    reserve_u16_buffer, reserve_u32_buffer, ColorMetadata, FrameData, FrameSelector, LeasedU32,
    MediaMetadata,
};
use std::f64::consts::PI;

// ===========================================================================
// JPEG / Motion-JPEG Decoder (ISO/IEC 10918-1 Baseline, Extended & Progressive)
// ===========================================================================

// The tables of the format itself live with the codec, so that the reader
// and the writer of a JPEG share one copy of them.
use crate::jpeg::tables::{
    AC_CHROMA_BITS as STD_AC_CHROMA_BITS, AC_CHROMA_VALUES as STD_AC_CHROMA_VALS,
    AC_LUMA_BITS as STD_AC_LUMA_BITS, AC_LUMA_VALUES as STD_AC_LUMA_VALS,
    DC_CHROMA_BITS as STD_DC_CHROMA_BITS, DC_CHROMA_VALUES as STD_DC_CHROMA_VALS,
    DC_LUMA_BITS as STD_DC_LUMA_BITS, DC_LUMA_VALUES as STD_DC_LUMA_VALS,
    ZIGZAG as JPEG_ZIGZAG,
};

#[derive(Clone)]
struct JpegHuff {
    counts: [u16; 17],
    symbols: Vec<u8>,
}

impl JpegHuff {
    fn from_counts(bits: &[u8; 16], vals: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 17];
        let mut total = 0usize;
        for i in 0..16 {
            counts[i + 1] = u16::from(bits[i]);
            total += usize::from(bits[i]);
        }
        if vals.len() < total {
            return Err("Truncated JPEG Huffman symbol table".into());
        }
        Ok(Self {
            counts,
            symbols: vals[..total].to_vec(),
        })
    }

    fn decode(&self, br: &mut JpegBitReader<'_>) -> Result<u8, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut idx = 0i32;
        for len in 1..=16 {
            code = (code << 1) | br.read_bit()? as i32;
            let cnt = i32::from(self.counts[len]);
            if code - cnt < first {
                let pos = (idx + (code - first)) as usize;
                return self
                    .symbols
                    .get(pos)
                    .copied()
                    .ok_or_else(|| "JPEG Huffman symbol index out of range".into());
            }
            idx += cnt;
            first = (first + cnt) << 1;
        }
        Err("Invalid JPEG Huffman code".into())
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    bits: u8,
    marker: Option<u8>,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], start: usize) -> Self {
        Self {
            data,
            pos: start,
            buf: 0,
            bits: 0,
            marker: None,
        }
    }

    fn next_byte(&mut self) -> Result<u8, String> {
        if self.marker.is_some() {
            return Ok(0);
        }
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let b = self.data[self.pos];
        self.pos += 1;
        if b == 0xFF {
            while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
                self.pos += 1;
            }
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let next = self.data[self.pos];
            self.pos += 1;
            if next == 0x00 {
                return Ok(0xFF);
            }
            self.marker = Some(next);
            return Ok(0);
        }
        Ok(b)
    }

    fn read_bit(&mut self) -> Result<u32, String> {
        if self.bits == 0 {
            let b = self.next_byte()?;
            self.buf = u32::from(b);
            self.bits = 8;
        }
        self.bits -= 1;
        Ok((self.buf >> self.bits) & 1)
    }

    fn read_bits(&mut self, count: u8) -> Result<u32, String> {
        let mut out = 0u32;
        for _ in 0..count {
            out = (out << 1) | self.read_bit()?;
        }
        Ok(out)
    }

    fn read_signed(&mut self, count: u8) -> Result<i32, String> {
        if count == 0 {
            return Ok(0);
        }
        let v = self.read_bits(count)? as i32;
        let threshold = 1i32 << (count - 1);
        if v < threshold {
            Ok(v - ((1i32 << count) - 1))
        } else {
            Ok(v)
        }
    }

    /// Consume the restart marker that opens the next interval.
    ///
    /// The encoder pads the coded data to a byte boundary and writes the
    /// marker there, so the reader throws away the rest of its byte and steps
    /// over the marker itself. A marker the reader already stepped over while
    /// it filled its byte only needs its name cleared.
    fn reset_restart(&mut self) -> Result<(), String> {
        self.buf = 0;
        self.bits = 0;
        if let Some(marker) = self.marker.take() {
            if !(0xD0..=0xD7).contains(&marker) {
                return Err("JPEG restart marker expected".into());
            }
            return Ok(());
        }
        // The marker still stands in the stream. The coded data may hold a
        // 0xFF byte that the encoder stuffed with a zero, so step over those
        // pairs as well.
        loop {
            while self.pos < self.data.len() && self.data[self.pos] != 0xFF {
                self.pos += 1;
            }
            if self.pos >= self.data.len() {
                return Err("JPEG restart marker is missing".into());
            }
            let mut probe = self.pos + 1;
            while probe < self.data.len() && self.data[probe] == 0xFF {
                probe += 1;
            }
            if probe < self.data.len() && self.data[probe] == 0x00 {
                self.pos = probe + 1;
                continue;
            }
            self.pos = probe;
            break;
        }
        if self.pos >= self.data.len() {
            return Err("JPEG restart marker is missing".into());
        }
        let marker = self.data[self.pos];
        self.pos += 1;
        if !(0xD0..=0xD7).contains(&marker) {
            return Err("JPEG restart marker expected".into());
        }
        Ok(())
    }

    fn finish_position(&self) -> usize {
        self.pos
    }
}

#[derive(Clone)]
struct JpegComp {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    qt_id: usize,
    dc_pred: i32,
    blocks: Vec<[i32; 64]>,
    blocks_w: usize,
    blocks_h: usize,
}

fn jpeg_idct_8x8(block: &[i32; 64], qt: &[u16; 64]) -> [u8; 64] {
    let mut c = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let cu = if u == 0 { (0.5f64).sqrt() } else { 1.0 };
        for x in 0..8 {
            c[u][x] = 0.5 * cu * (((2 * x + 1) as f64) * (u as f64) * PI / 16.0).cos();
        }
    }
    let mut deq = [0.0f64; 64];
    for i in 0..64 {
        deq[i] = f64::from(block[i]) * f64::from(qt[i]);
    }
    let mut tmp = [0.0f64; 64];
    for v in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                sum += deq[v * 8 + u] * c[u][x];
            }
            tmp[v * 8 + x] = sum;
        }
    }
    let mut out = [0u8; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += tmp[v * 8 + x] * c[v][y];
            }
            out[y * 8 + x] = (sum + 128.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Decode a JPEG (Baseline/Extended/Progressive) or MJPEG frame into 16-bit RGBA [`FrameData`].
pub fn decode_jpeg_bytes(data: &[u8], resident: usize) -> Result<FrameData, String> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err("Invalid JPEG header (missing SOI marker)".into());
    }
    let mut qtables: [Option<[u16; 64]>; 4] = [None; 4];
    let mut dc_huff: [Option<JpegHuff>; 4] = [None, None, None, None];
    let mut ac_huff: [Option<JpegHuff>; 4] = [None, None, None, None];
    let mut width = 0usize;
    let mut height = 0usize;
    let mut progressive = false;
    let mut restart_interval = 0usize;
    let mut adobe_transform: Option<u8> = None;
    let mut comps: Vec<JpegComp> = Vec::new();
    let mut comp_block_leases: Vec<crate::memory_budget::HostMemoryLease> = Vec::new();
    let mut max_h = 1usize;
    let mut max_v = 1usize;
    let mut mcu_w = 0usize;
    let mut mcu_h = 0usize;

    let mut pos = 2usize;
    while pos + 2 <= data.len() {
        while pos < data.len() && data[pos] != 0xFF {
            pos += 1;
        }
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= data.len() {
            break;
        }
        let marker = data[pos];
        pos += 1;
        if marker == 0xD9 {
            break; // EOI
        }
        if marker == 0x00 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        if pos + 2 > data.len() {
            return Err("Truncated JPEG marker segment".into());
        }
        let seg_len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > data.len() {
            return Err("Invalid JPEG marker segment length".into());
        }
        let seg = &data[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xDB => {
                // DQT
                let mut p = 0usize;
                while p < seg.len() {
                    let pq_tq = seg[p];
                    p += 1;
                    let prec16 = (pq_tq >> 4) != 0;
                    let tq = usize::from(pq_tq & 0x0F);
                    if tq >= 4 {
                        return Err("Invalid JPEG DQT table index".into());
                    }
                    let mut qt = [0u16; 64];
                    if prec16 {
                        if p + 128 > seg.len() {
                            return Err("Truncated 16-bit JPEG DQT".into());
                        }
                        for i in 0..64 {
                            qt[JPEG_ZIGZAG[i]] = u16::from_be_bytes([seg[p + i * 2], seg[p + i * 2 + 1]]);
                        }
                        p += 128;
                    } else {
                        if p + 64 > seg.len() {
                            return Err("Truncated 8-bit JPEG DQT".into());
                        }
                        for i in 0..64 {
                            qt[JPEG_ZIGZAG[i]] = u16::from(seg[p + i]);
                        }
                        p += 64;
                    }
                    qtables[tq] = Some(qt);
                }
            }
            0xC4 => {
                // DHT
                let mut p = 0usize;
                while p < seg.len() {
                    if p + 17 > seg.len() {
                        return Err("Truncated JPEG DHT".into());
                    }
                    let tc_th = seg[p];
                    let tc = tc_th >> 4;
                    let th = usize::from(tc_th & 0x0F);
                    if th >= 4 {
                        return Err("Invalid JPEG DHT table index".into());
                    }
                    let mut bits = [0u8; 16];
                    bits.copy_from_slice(&seg[p + 1..p + 17]);
                    let count: usize = bits.iter().map(|&b| usize::from(b)).sum();
                    p += 17;
                    if p + count > seg.len() {
                        return Err("Truncated JPEG DHT symbols".into());
                    }
                    let tbl = JpegHuff::from_counts(&bits, &seg[p..p + count])?;
                    p += count;
                    if tc == 0 {
                        dc_huff[th] = Some(tbl);
                    } else {
                        ac_huff[th] = Some(tbl);
                    }
                }
            }
            0xDD => {
                if seg.len() >= 2 {
                    restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                }
            }
            0xEE => {
                if seg.len() >= 12 && &seg[0..5] == b"Adobe" {
                    adobe_transform = Some(seg[11]);
                }
            }
            0xC0 | 0xC1 | 0xC2 => {
                // SOF0 / SOF1 / SOF2
                progressive = marker == 0xC2;
                if seg.len() < 6 {
                    return Err("Truncated JPEG SOF header".into());
                }
                let precision = seg[0];
                if precision != 8 {
                    return Err(format!("Unsupported JPEG precision {precision}"));
                }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                let nf = usize::from(seg[5]);
                if width == 0 || height == 0 || !matches!(nf, 1 | 3 | 4) || seg.len() < 6 + nf * 3 {
                    return Err("Invalid JPEG SOF geometry or component count".into());
                }
                comps.clear();
                max_h = 1;
                max_v = 1;
                for i in 0..nf {
                    let id = seg[6 + i * 3];
                    let hv = seg[7 + i * 3];
                    let h = usize::from((hv >> 4).max(1));
                    let v = usize::from((hv & 0x0F).max(1));
                    let qt_id = usize::from(seg[8 + i * 3]);
                    if qt_id >= 4 {
                        return Err("Invalid JPEG component quantization table".into());
                    }
                    max_h = max_h.max(h);
                    max_v = max_v.max(v);
                    comps.push(JpegComp {
                        id,
                        h_samp: h,
                        v_samp: v,
                        qt_id,
                        dc_pred: 0,
                        blocks: Vec::new(),
                        blocks_w: 0,
                        blocks_h: 0,
                    });
                }
                mcu_w = width.div_ceil(max_h * 8);
                mcu_h = height.div_ceil(max_v * 8);
                comp_block_leases.clear();
                for c in &mut comps {
                    c.blocks_w = mcu_w * c.h_samp;
                    c.blocks_h = mcu_h * c.v_samp;
                    let nblocks = c
                        .blocks_w
                        .checked_mul(c.blocks_h)
                        .ok_or("JPEG block grid overflow")?;
                    let block_bytes = nblocks
                        .checked_mul(std::mem::size_of::<[i32; 64]>())
                        .ok_or("JPEG block buffer overflow")?;
                    let lease = reserve_preview_memory(block_bytes, resident)?;
                    let mut blocks = Vec::new();
                    blocks
                        .try_reserve_exact(nblocks)
                        .map_err(|e| format!("Cannot allocate preview: {e}"))?;
                    blocks.resize(nblocks, [0i32; 64]);
                    c.blocks = blocks;
                    comp_block_leases.push(lease);
                }
            }
            0xDA => {
                // SOS — ensure default MJPEG Huffman tables exist if omitted.
                if dc_huff[0].is_none() {
                    dc_huff[0] = Some(JpegHuff::from_counts(&STD_DC_LUMA_BITS, &STD_DC_LUMA_VALS)?);
                }
                if dc_huff[1].is_none() {
                    dc_huff[1] = Some(JpegHuff::from_counts(&STD_DC_CHROMA_BITS, &STD_DC_CHROMA_VALS)?);
                }
                if ac_huff[0].is_none() {
                    ac_huff[0] = Some(JpegHuff::from_counts(&STD_AC_LUMA_BITS, &STD_AC_LUMA_VALS)?);
                }
                if ac_huff[1].is_none() {
                    ac_huff[1] = Some(JpegHuff::from_counts(&STD_AC_CHROMA_BITS, &STD_AC_CHROMA_VALS)?);
                }

                if comps.is_empty() || seg.is_empty() {
                    return Err("JPEG SOS appeared before SOF".into());
                }
                let ns = usize::from(seg[0]);
                if seg.len() < 1 + ns * 2 + 3 {
                    return Err("Truncated JPEG SOS header".into());
                }
                let mut scan_comps = Vec::with_capacity(ns);
                for i in 0..ns {
                    let cs = seg[1 + i * 2];
                    let td_ta = seg[2 + i * 2];
                    let ci = comps
                        .iter()
                        .position(|c| c.id == cs)
                        .ok_or("JPEG SOS references unknown component")?;
                    scan_comps.push((ci, usize::from(td_ta >> 4), usize::from(td_ta & 0x0F)));
                }
                let ss = usize::from(seg[1 + ns * 2]);
                let se = usize::from(seg[2 + ns * 2]);
                let ah_al = seg[3 + ns * 2];
                let ah = ah_al >> 4;
                let al = ah_al & 0x0F;

                let mut br = JpegBitReader::new(data, pos);
                for c in &mut comps {
                    c.dc_pred = 0;
                }
                let mut eob_run = 0usize;
                let mut mcu_done = 0usize;

                if !progressive {
                    for my in 0..mcu_h {
                        for mx in 0..mcu_w {
                            if restart_interval > 0 && mcu_done > 0 && mcu_done % restart_interval == 0
                            {
                                br.reset_restart()?;
                                for c in &mut comps {
                                    c.dc_pred = 0;
                                }
                            }
                            for &(ci, td, ta) in &scan_comps {
                                let dc_t = dc_huff
                                    .get(td)
                                    .and_then(|t| t.as_ref())
                                    .ok_or("Missing JPEG DC Huffman table")?;
                                let ac_t = ac_huff
                                    .get(ta)
                                    .and_then(|t| t.as_ref())
                                    .ok_or("Missing JPEG AC Huffman table")?;
                                let (hs, vs, bw) =
                                    (comps[ci].h_samp, comps[ci].v_samp, comps[ci].blocks_w);
                                for dv in 0..vs {
                                    for dh in 0..hs {
                                        let bi = (my * vs + dv) * bw + (mx * hs + dh);
                                        let s = dc_t.decode(&mut br)?;
                                        let diff = br.read_signed(s)?;
                                        comps[ci].dc_pred += diff;
                                        let dc_val = comps[ci].dc_pred;
                                        let blk = &mut comps[ci].blocks[bi];
                                        blk[0] = dc_val;
                                        let mut k = 1usize;
                                        while k < 64 {
                                            let rs = ac_t.decode(&mut br)?;
                                            if rs == 0x00 {
                                                break;
                                            }
                                            let run = usize::from(rs >> 4);
                                            let size = rs & 0x0F;
                                            if rs == 0xF0 {
                                                k += 16;
                                                continue;
                                            }
                                            k += run;
                                            if k >= 64 {
                                                break;
                                            }
                                            blk[JPEG_ZIGZAG[k]] = br.read_signed(size)?;
                                            k += 1;
                                        }
                                    }
                                }
                            }
                            mcu_done += 1;
                        }
                    }
                } else if ss == 0 && se == 0 {
                    // Progressive DC scan (first or refinement)
                    for my in 0..mcu_h {
                        for mx in 0..mcu_w {
                            if restart_interval > 0 && mcu_done > 0 && mcu_done % restart_interval == 0
                            {
                                br.reset_restart()?;
                                for c in &mut comps {
                                    c.dc_pred = 0;
                                }
                            }
                            for &(ci, td, _) in &scan_comps {
                                let (hs, vs, bw) =
                                    (comps[ci].h_samp, comps[ci].v_samp, comps[ci].blocks_w);
                                for dv in 0..vs {
                                    for dh in 0..hs {
                                        let bi = (my * vs + dv) * bw + (mx * hs + dh);
                                        if ah == 0 {
                                            let dc_t = dc_huff
                                                .get(td)
                                                .and_then(|t| t.as_ref())
                                                .ok_or("Missing JPEG DC Huffman table")?;
                                            let s = dc_t.decode(&mut br)?;
                                            let diff = br.read_signed(s)?;
                                            comps[ci].dc_pred += diff;
                                            comps[ci].blocks[bi][0] = comps[ci].dc_pred << al;
                                        } else {
                                            let bit = br.read_bit()? as i32;
                                            comps[ci].blocks[bi][0] |= bit << al;
                                        }
                                    }
                                }
                            }
                            mcu_done += 1;
                        }
                    }
                } else if ns == 1 {
                    // Progressive AC scan (non-interleaved single component)
                    let (ci, _, ta) = scan_comps[0];
                    let ac_t = ac_huff
                        .get(ta)
                        .and_then(|t| t.as_ref())
                        .ok_or("Missing JPEG AC Huffman table")?;
                    let comp_w = width.div_ceil((max_h * 8) / comps[ci].h_samp).min(comps[ci].blocks_w);
                    let comp_h = height.div_ceil((max_v * 8) / comps[ci].v_samp).min(comps[ci].blocks_h);
                    let bw = comps[ci].blocks_w;
                    for by in 0..comp_h {
                        for bx in 0..comp_w {
                            if restart_interval > 0 && mcu_done > 0 && mcu_done % restart_interval == 0
                            {
                                br.reset_restart()?;
                                eob_run = 0;
                            }
                            let bi = by * bw + bx;
                            let blk = &mut comps[ci].blocks[bi];
                            if ah == 0 {
                                if eob_run > 0 {
                                    eob_run -= 1;
                                } else {
                                    let mut k = ss;
                                    while k <= se && k < 64 {
                                        let rs = ac_t.decode(&mut br)?;
                                        let r = usize::from(rs >> 4);
                                        let s = rs & 0x0F;
                                        if s == 0 {
                                            if r == 15 {
                                                k += 16;
                                            } else {
                                                eob_run = (1usize << r)
                                                    + br.read_bits(r as u8)? as usize
                                                    - 1;
                                                break;
                                            }
                                        } else {
                                            k += r;
                                            if k > se || k >= 64 {
                                                break;
                                            }
                                            blk[JPEG_ZIGZAG[k]] = br.read_signed(s)? << al;
                                            k += 1;
                                        }
                                    }
                                }
                            } else {
                                let p1 = 1i32 << al;
                                let m1 = (-1i32) << al;
                                let mut k = ss;
                                if eob_run > 0 {
                                    while k <= se && k < 64 {
                                        let idx = JPEG_ZIGZAG[k];
                                        if blk[idx] != 0 && br.read_bit()? != 0 {
                                            blk[idx] += if blk[idx] > 0 { p1 } else { m1 };
                                        }
                                        k += 1;
                                    }
                                    eob_run -= 1;
                                } else {
                                    while k <= se && k < 64 {
                                        let rs = ac_t.decode(&mut br)?;
                                        let mut r = usize::from(rs >> 4);
                                        let s = rs & 0x0F;
                                        let mut new_val = 0i32;
                                        if s != 0 {
                                            new_val = if br.read_bit()? != 0 { p1 } else { m1 };
                                        } else if r != 15 {
                                            eob_run = (1usize << r) + br.read_bits(r as u8)? as usize;
                                            while k <= se && k < 64 {
                                                let idx = JPEG_ZIGZAG[k];
                                                if blk[idx] != 0 && br.read_bit()? != 0 {
                                                    blk[idx] += if blk[idx] > 0 { p1 } else { m1 };
                                                }
                                                k += 1;
                                            }
                                            eob_run = eob_run.saturating_sub(1);
                                            break;
                                        }
                                        while k <= se && k < 64 {
                                            let idx = JPEG_ZIGZAG[k];
                                            if blk[idx] != 0 {
                                                if br.read_bit()? != 0 {
                                                    blk[idx] += if blk[idx] > 0 { p1 } else { m1 };
                                                }
                                            } else if r == 0 {
                                                blk[idx] = new_val;
                                                k += 1;
                                                break;
                                            } else {
                                                r -= 1;
                                            }
                                            k += 1;
                                        }
                                    }
                                }
                            }
                            mcu_done += 1;
                        }
                    }
                }
                pos = br.finish_position();
            }
            _ => {}
        }
    }

    if width == 0 || height == 0 || comps.is_empty() {
        return Err("JPEG contains no decodable image frame".into());
    }

    // Reconstruct spatial component planes via 8x8 IDCT.
    let mut planes: Vec<(usize, usize, crate::preview_media_io::LeasedBytes)> =
        Vec::with_capacity(comps.len());
    for c in &comps {
        let qt = qtables[c.qt_id].ok_or("JPEG component references missing quantization table")?;
        let pw = c.blocks_w * 8;
        let ph = c.blocks_h * 8;
        let plane_bytes = pw.checked_mul(ph).ok_or("JPEG plane overflow")?;
        let mut plane = reserve_byte_buffer(plane_bytes, resident)?;
        for by in 0..c.blocks_h {
            for bx in 0..c.blocks_w {
                let sp = jpeg_idct_8x8(&c.blocks[by * c.blocks_w + bx], &qt);
                for r in 0..8 {
                    let row_off = (by * 8 + r) * pw + bx * 8;
                    plane[row_off..row_off + 8].copy_from_slice(&sp[r * 8..r * 8 + 8]);
                }
            }
        }
        planes.push((pw, ph, plane));
    }
    // Release DCT coefficient blocks before reserving final RGBA16 output.
    let comp_meta: Vec<(u8, usize, usize)> = comps.iter().map(|c| (c.id, c.h_samp, c.v_samp)).collect();
    drop(comps);
    drop(comp_block_leases);

    let pixels = width
        .checked_mul(height)
        .ok_or("JPEG dimensions overflow")?;
    let mut rgba16 = reserve_u16_buffer(pixels * 4, resident)?;
    let is_rgb_3 = comp_meta.len() == 3
        && (adobe_transform == Some(0)
            || (comp_meta[0].0 == b'R' && comp_meta[1].0 == b'G' && comp_meta[2].0 == b'B'));

    let sample_comp = |ci: usize, x: usize, y: usize| -> f64 {
        let (_, h_samp, v_samp) = comp_meta[ci];
        let (pw, ph, ref pl) = planes[ci];
        let sx = (x * h_samp / max_h).min(pw - 1);
        let sy = (y * v_samp / max_v).min(ph - 1);
        f64::from(pl[sy * pw + sx])
    };

    for y in 0..height {
        for x in 0..width {
            let (r, g, b) = match comp_meta.len() {
                1 => {
                    let l = sample_comp(0, x, y);
                    (l, l, l)
                }
                3 if is_rgb_3 => (
                    sample_comp(0, x, y),
                    sample_comp(1, x, y),
                    sample_comp(2, x, y),
                ),
                3 => {
                    let yv = sample_comp(0, x, y);
                    let cb = sample_comp(1, x, y) - 128.0;
                    let cr = sample_comp(2, x, y) - 128.0;
                    (
                        (yv + 1.402 * cr).clamp(0.0, 255.0),
                        (yv - 0.344136 * cb - 0.714136 * cr).clamp(0.0, 255.0),
                        (yv + 1.772 * cb).clamp(0.0, 255.0),
                    )
                }
                4 => {
                    let (c0, c1, c2, k) = (
                        sample_comp(0, x, y),
                        sample_comp(1, x, y),
                        sample_comp(2, x, y),
                        sample_comp(3, x, y),
                    );
                    if adobe_transform == Some(2) {
                        // YCCK -> CMYK -> RGB
                        let yv = c0;
                        let cb = c1 - 128.0;
                        let cr = c2 - 128.0;
                        let rr = (yv + 1.402 * cr).clamp(0.0, 255.0);
                        let gg = (yv - 0.344136 * cb - 0.714136 * cr).clamp(0.0, 255.0);
                        let bb = (yv + 1.772 * cb).clamp(0.0, 255.0);
                        (rr * k / 255.0, gg * k / 255.0, bb * k / 255.0)
                    } else {
                        (c0 * k / 255.0, c1 * k / 255.0, c2 * k / 255.0)
                    }
                }
                _ => (0.0, 0.0, 0.0),
            };
            let d = (y * width + x) * 4;
            rgba16[d] = (r * 257.0).round().clamp(0.0, 65_535.0) as u16;
            rgba16[d + 1] = (g * 257.0).round().clamp(0.0, 65_535.0) as u16;
            rgba16[d + 2] = (b * 257.0).round().clamp(0.0, 65_535.0) as u16;
            rgba16[d + 3] = 65_535;
        }
    }

    drop(planes);
    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: "jpeg".to_owned(),
        codec: if progressive { "jpeg_progressive" } else { "jpeg" }.to_owned(),
        bit_depth: 8,
        channels: 3,
        has_alpha: false,
        ..Default::default()
    };
    FrameData::from_leased_rgba16(
        width as u32,
        height as u32,
        rgba16,
        8,
        false,
        ColorMetadata::default(),
        media,
        resident,
    )
}

// ===========================================================================
// TIFF Decoder (8/16-bit, LE/BE, Uncompressed / PackBits / Deflate / LZW)
// ===========================================================================

pub(crate) fn tiff_lzw_decode(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut bit_pos = 0usize;
    let read_code = |bit_pos: &mut usize, width: usize| -> Option<u16> {
        if *bit_pos + width > data.len() * 8 {
            return None;
        }
        let mut val = 0u32;
        for _ in 0..width {
            let b = data[*bit_pos >> 3];
            let bit = (b >> (7 - (*bit_pos & 7))) & 1;
            val = (val << 1) | u32::from(bit);
            *bit_pos += 1;
        }
        Some(val as u16)
    };

    let mut table: Vec<Vec<u8>> = Vec::with_capacity(4096);
    let reset = |table: &mut Vec<Vec<u8>>| {
        table.clear();
        for b in 0u16..256 {
            table.push(vec![b as u8]);
        }
        table.push(Vec::new()); // 256 = Clear
        table.push(Vec::new()); // 257 = EOI
    };
    reset(&mut table);
    let mut code_width = 9usize;
    let mut old_code: Option<u16> = None;

    while let Some(code) = read_code(&mut bit_pos, code_width) {
        if code == 257 {
            break;
        }
        if code == 256 {
            reset(&mut table);
            code_width = 9;
            old_code = None;
            continue;
        }
        let entry = if usize::from(code) < table.len() {
            table[usize::from(code)].clone()
        } else if usize::from(code) == table.len() {
            let prev = old_code.ok_or("Invalid TIFF LZW stream")?;
            let mut e = table[usize::from(prev)].clone();
            e.push(e[0]);
            e
        } else {
            return Err("Invalid TIFF LZW code".into());
        };
        if out.len().saturating_add(entry.len()) > max_out {
            out.extend_from_slice(&entry[..max_out.saturating_sub(out.len())]);
            break;
        }
        out.extend_from_slice(&entry);
        if let Some(prev) = old_code {
            if table.len() < 4096 {
                let mut next = table[usize::from(prev)].clone();
                next.push(entry[0]);
                table.push(next);
                // TIFF LZW early-change code width thresholds
                match table.len() {
                    511 => code_width = 10,
                    1023 => code_width = 11,
                    2047 => code_width = 12,
                    _ => {}
                }
            }
        }
        old_code = Some(code);
    }
    Ok(out)
}

pub(crate) fn packbits_decode(data: &[u8], expected: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(expected);
    let mut i = 0usize;
    while i < data.len() && out.len() < expected {
        let n = data[i] as i8;
        i += 1;
        if n >= 0 {
            let count = (n as usize) + 1;
            let end = (i + count).min(data.len());
            out.extend_from_slice(&data[i..end]);
            i = end;
        } else if n != -128 {
            let count = (-(n as i32) + 1) as usize;
            if i < data.len() {
                let val = data[i];
                i += 1;
                let take = count.min(expected - out.len());
                out.resize(out.len() + take, val);
            }
        }
    }
    out
}

/// Decode a Little-Endian (`II`) or Big-Endian (`MM`) 8/16-bit TIFF image into 16-bit RGBA.
pub fn decode_tiff_bytes(data: &[u8], resident: usize) -> Result<FrameData, String> {
    if data.len() < 8 {
        return Err("Truncated TIFF header".into());
    }
    let le = match &data[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Err("Invalid TIFF byte-order signature".into()),
    };
    let r16 = |off: usize| -> Result<u16, String> {
        let b = data.get(off..off + 2).ok_or("Truncated TIFF u16")?;
        Ok(if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    };
    let r32 = |off: usize| -> Result<u32, String> {
        let b = data.get(off..off + 4).ok_or("Truncated TIFF u32")?;
        Ok(if le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    let magic = r16(2)?;
    if magic == 43 {
        return decode_extended_tiff_bytes(data, resident);
    }
    if magic != 42 {
        return Err("Unsupported TIFF magic version".into());
    }
    let ifd_off = r32(4)? as usize;
    let count = r16(ifd_off)? as usize;

    let mut width = 0usize;
    let mut height = 0usize;
    let mut bits_per_sample: Vec<u16> = Vec::new();
    let mut compression = 1u16;
    let mut photometric = 2u16;
    let mut samples_per_pixel = 1usize;
    let mut rows_per_strip = usize::MAX;
    let mut strip_offsets: Vec<usize> = Vec::new();
    let mut strip_counts: Vec<usize> = Vec::new();
    let mut planar_config = 1u16;
    let mut predictor = 1u16;
    let mut fill_order = 1u16;
    let mut has_tiles = false;
    let mut sample_formats: Vec<u16> = Vec::new();
    let mut color_map: Vec<u16> = Vec::new();

    let read_nums = |ty: u16, cnt: usize, val_off: usize| -> Result<Vec<u32>, String> {
        let elem_sz = match ty {
            1 | 2 | 6 | 7 => 1usize,
            3 | 8 => 2,
            4 | 9 => 4,
            _ => return Ok(Vec::new()),
        };
        let total = cnt * elem_sz;
        let base = if total <= 4 { val_off } else { r32(val_off)? as usize };
        let mut vals = Vec::with_capacity(cnt);
        for i in 0..cnt {
            let p = base + i * elem_sz;
            let v = match elem_sz {
                1 => u32::from(*data.get(p).ok_or("Truncated TIFF IFD value")?),
                2 => u32::from(r16(p)?),
                4 => r32(p)?,
                _ => 0,
            };
            vals.push(v);
        }
        Ok(vals)
    };

    for i in 0..count {
        let e = ifd_off + 2 + i * 12;
        if e + 12 > data.len() {
            break;
        }
        let tag = r16(e)?;
        let ty = r16(e + 2)?;
        let cnt = r32(e + 4)? as usize;
        let vals = read_nums(ty, cnt, e + 8)?;
        let first = vals.first().copied().unwrap_or(0);
        match tag {
            256 => width = first as usize,
            257 => height = first as usize,
            258 => bits_per_sample = vals.iter().map(|&v| v as u16).collect(),
            259 => compression = first as u16,
            262 => photometric = first as u16,
            266 => fill_order = first as u16,
            273 => strip_offsets = vals.iter().map(|&v| v as usize).collect(),
            277 => samples_per_pixel = (first as usize).max(1),
            278 => rows_per_strip = (first as usize).max(1),
            279 => strip_counts = vals.iter().map(|&v| v as usize).collect(),
            284 => planar_config = first as u16,
            317 => predictor = first as u16,
            320 => color_map = vals.iter().map(|&v| v as u16).collect(),
            324 => has_tiles = !vals.is_empty(),
            339 => sample_formats = vals.iter().map(|&v| v as u16).collect(),
            _ => {}
        }
    }
    if has_tiles {
        return decode_extended_tiff_bytes(data, resident);
    }
    if width == 0 || height == 0 || strip_offsets.is_empty() {
        return Err("Invalid TIFF image geometry or strip table".into());
    }
    let bps = bits_per_sample.first().copied().unwrap_or(8);
    let mixed_bps = bits_per_sample.iter().any(|&b| b != bps);
    let non_unsigned_sf = sample_formats.iter().any(|&sf| sf != 1);
    if planar_config != 1
        || non_unsigned_sf
        || mixed_bps
        || !matches!(bps, 8 | 16)
        || photometric == 5
        || predictor == 3
        || fill_order != 1
        || compression == 32_946
    {
        return decode_extended_tiff_bytes(data, resident);
    }
    let bytes_per_sample = usize::from(bps / 8);
    let row_bytes = width * samples_per_pixel * bytes_per_sample;
    if rows_per_strip > height {
        rows_per_strip = height;
    }

    let total_raw_bytes = row_bytes
        .checked_mul(height)
        .ok_or("TIFF raster size overflow")?;
    let raw_lease = reserve_preview_memory(total_raw_bytes, resident)?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(total_raw_bytes)
        .map_err(|e| format!("Cannot allocate preview: {e}"))?;
    for (si, &off) in strip_offsets.iter().enumerate() {
        let rows_in_strip = rows_per_strip.min(height.saturating_sub(si * rows_per_strip));
        if rows_in_strip == 0 {
            break;
        }
        let expected = rows_in_strip
            .checked_mul(row_bytes)
            .ok_or("TIFF strip size overflow")?;
        let slen = strip_counts
            .get(si)
            .copied()
            .unwrap_or_else(|| data.len().saturating_sub(off));
        let slice = data
            .get(off..off.saturating_add(slen).min(data.len()))
            .ok_or("Truncated TIFF strip")?;
        let strip_cap = expected.max(4096);
        let _strip_lease = reserve_preview_memory(strip_cap, resident)?;
        let mut strip = match compression {
            1 => {
                let mut s = Vec::new();
                s.try_reserve_exact(slice.len().max(expected))
                    .map_err(|e| format!("Cannot allocate preview: {e}"))?;
                s.extend_from_slice(slice);
                s
            }
            5 => tiff_lzw_decode(slice, expected)?,
            8 | 32946 => {
                let mut out = Vec::new();
                out.try_reserve_exact(strip_cap)
                    .map_err(|e| format!("Cannot allocate preview: {e}"))?;
                inflate_zlib_into_public(slice, &mut out, strip_cap)?;
                out
            }
            32773 => packbits_decode(slice, expected),
            other => return Err(format!("Unsupported TIFF compression {other}")),
        };
        strip.resize(expected, 0);
        if predictor == 2 {
            // Horizontal differencing predictor
            for r in 0..rows_in_strip {
                let row = &mut strip[r * row_bytes..(r + 1) * row_bytes];
                if bps == 8 {
                    for i in samples_per_pixel..row_bytes {
                        row[i] = row[i].wrapping_add(row[i - samples_per_pixel]);
                    }
                } else {
                    for x in 1..width {
                        for s in 0..samples_per_pixel {
                            let cur_i = (x * samples_per_pixel + s) * 2;
                            let prv_i = ((x - 1) * samples_per_pixel + s) * 2;
                            let cur = if le {
                                u16::from_le_bytes([row[cur_i], row[cur_i + 1]])
                            } else {
                                u16::from_be_bytes([row[cur_i], row[cur_i + 1]])
                            };
                            let prv = if le {
                                u16::from_le_bytes([row[prv_i], row[prv_i + 1]])
                            } else {
                                u16::from_be_bytes([row[prv_i], row[prv_i + 1]])
                            };
                            let sum = cur.wrapping_add(prv);
                            let sb = if le { sum.to_le_bytes() } else { sum.to_be_bytes() };
                            row[cur_i] = sb[0];
                            row[cur_i + 1] = sb[1];
                        }
                    }
                }
            }
        }
        raw.extend_from_slice(&strip);
    }

    let pixels = width
        .checked_mul(height)
        .ok_or("TIFF dimensions overflow")?;
    let mut rgba16 = reserve_u16_buffer(pixels * 4, resident)?;
    let has_alpha = matches!(samples_per_pixel, 2 | 4);

    let read_s16 = |idx: usize| -> u16 {
        if bps == 8 {
            u16::from(raw.get(idx).copied().unwrap_or(0)) * 257
        } else {
            let p = idx * 2;
            let b0 = raw.get(p).copied().unwrap_or(0);
            let b1 = raw.get(p + 1).copied().unwrap_or(0);
            if le {
                u16::from_le_bytes([b0, b1])
            } else {
                u16::from_be_bytes([b0, b1])
            }
        }
    };

    for p in 0..pixels {
        let base = p * samples_per_pixel;
        let d = p * 4;
        if photometric == 3 && !color_map.is_empty() {
            let idx = (if bps == 8 {
                usize::from(raw.get(base).copied().unwrap_or(0))
            } else {
                usize::from(read_s16(base))
            })
            .min(color_map.len() / 3 - 1);
            let n = color_map.len() / 3;
            rgba16[d] = color_map[idx];
            rgba16[d + 1] = color_map[n + idx];
            rgba16[d + 2] = color_map[2 * n + idx];
            rgba16[d + 3] = 65_535;
        } else {
            match samples_per_pixel {
                1 => {
                    let mut g = read_s16(base);
                    if photometric == 0 {
                        g = 65_535 - g;
                    }
                    rgba16[d] = g;
                    rgba16[d + 1] = g;
                    rgba16[d + 2] = g;
                    rgba16[d + 3] = 65_535;
                }
                2 => {
                    let mut g = read_s16(base);
                    if photometric == 0 {
                        g = 65_535 - g;
                    }
                    rgba16[d] = g;
                    rgba16[d + 1] = g;
                    rgba16[d + 2] = g;
                    rgba16[d + 3] = read_s16(base + 1);
                }
                3 => {
                    rgba16[d] = read_s16(base);
                    rgba16[d + 1] = read_s16(base + 1);
                    rgba16[d + 2] = read_s16(base + 2);
                    rgba16[d + 3] = 65_535;
                }
                _ => {
                    rgba16[d] = read_s16(base);
                    rgba16[d + 1] = read_s16(base + 1);
                    rgba16[d + 2] = read_s16(base + 2);
                    rgba16[d + 3] = read_s16(base + 3);
                }
            }
        }
    }

    let bit_depth = bps as u8;
    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: "tiff".to_owned(),
        codec: match (bit_depth, has_alpha) {
            (16, true) => "tiff_rgba16",
            (16, false) => "tiff_rgb16",
            (_, true) => "tiff_rgba8",
            (_, false) => "tiff_rgb8",
        }
        .to_owned(),
        bit_depth,
        channels: if has_alpha { 4 } else { 3 },
        has_alpha,
        ..Default::default()
    };
    drop(raw);
    drop(raw_lease);
    FrameData::from_leased_rgba16(
        width as u32,
        height as u32,
        rgba16,
        bit_depth,
        has_alpha,
        ColorMetadata::default(),
        media,
        resident,
    )
}

/// Decode extended TIFF features (BigTIFF, signed/floating-point SampleFormat
/// tag 339, 1/32/64-bit depths, planar layout, Predictor = 3, CMYK) into
/// budgeted 16-bit RGBA [`FrameData`].
fn decode_extended_tiff_bytes(data: &[u8], resident: usize) -> Result<FrameData, String> {
    let picture = crate::tiff::decode(data)?;
    let pixels = (picture.width as usize)
        .checked_mul(picture.height as usize)
        .ok_or("TIFF dimensions overflow")?;
    let samples_len = pixels
        .checked_mul(4)
        .ok_or("TIFF RGBA16 buffer size overflow")?;
    let mut rgba16 = reserve_u16_buffer(samples_len, resident)?;
    let converted = picture.to_rgba16()?;
    if converted.len() != samples_len {
        return Err("TIFF decoded RGBA16 size mismatch".into());
    }
    rgba16.copy_from_slice(&converted);
    let has_alpha = picture.extra_samples_alpha
        || (picture.photometric != 5 && matches!(picture.samples_per_pixel, 2 | 4));
    let bit_depth = picture.bits_per_sample.min(16).max(8) as u8;
    let codec = match (picture.sample_format, picture.bits_per_sample, has_alpha) {
        (crate::tiff::SampleFormat::Float, _, true) => "tiff_float_rgba",
        (crate::tiff::SampleFormat::Float, _, false) => "tiff_float_rgb",
        (crate::tiff::SampleFormat::Signed, _, true) => "tiff_signed_rgba",
        (crate::tiff::SampleFormat::Signed, _, false) => "tiff_signed_rgb",
        (_, 1, _) => "tiff_1bit",
        (_, 16 | 32 | 64, true) => "tiff_rgba16",
        (_, 16 | 32 | 64, false) => "tiff_rgb16",
        (_, _, true) => "tiff_rgba8",
        (_, _, false) => "tiff_rgb8",
    };
    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: "tiff".to_owned(),
        codec: codec.to_owned(),
        bit_depth,
        channels: if has_alpha { 4 } else { 3 },
        has_alpha,
        ..Default::default()
    };
    FrameData::from_leased_rgba16(
        picture.width,
        picture.height,
        rgba16,
        bit_depth,
        has_alpha,
        ColorMetadata::default(),
        media,
        resident,
    )
}

// ===========================================================================
// QOI Decoder (Quite OK Image format, lossless RGB/RGBA)
// ===========================================================================

pub fn decode_qoi_bytes(data: &[u8], resident: usize) -> Result<FrameData, String> {
    if data.len() < 22 || &data[0..4] != b"qoif" {
        return Err("Invalid QOI signature".into());
    }
    let width = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let height = u32::from_be_bytes([data[8], data[9], data[10], data[11]]) as usize;
    let channels = data[12];
    let colorspace = data[13];
    if width == 0 || height == 0 || !matches!(channels, 3 | 4) {
        return Err("Invalid QOI header dimensions or channel count".into());
    }
    let pixels = width
        .checked_mul(height)
        .ok_or("QOI dimensions overflow")?;
    let mut rgba16 = reserve_u16_buffer(pixels * 4, resident)?;
    let mut index = [[0u8; 4]; 64];
    let mut px = [0u8, 0u8, 0u8, 255u8];
    let mut p = 14usize;
    let end = data.len().saturating_sub(8);
    let mut out_idx = 0usize;
    let mut run = 0usize;

    while out_idx < pixels {
        if run > 0 {
            run -= 1;
        } else if p < end {
            let b1 = data[p];
            p += 1;
            if b1 == 0xFE {
                if p + 3 > data.len() {
                    return Err("Truncated QOI RGB chunk".into());
                }
                px[0] = data[p];
                px[1] = data[p + 1];
                px[2] = data[p + 2];
                p += 3;
            } else if b1 == 0xFF {
                if p + 4 > data.len() {
                    return Err("Truncated QOI RGBA chunk".into());
                }
                px = [data[p], data[p + 1], data[p + 2], data[p + 3]];
                p += 4;
            } else if (b1 & 0xC0) == 0x00 {
                px = index[usize::from(b1 & 0x3F)];
            } else if (b1 & 0xC0) == 0x40 {
                px[0] = px[0].wrapping_add(((b1 >> 4) & 3).wrapping_sub(2));
                px[1] = px[1].wrapping_add(((b1 >> 2) & 3).wrapping_sub(2));
                px[2] = px[2].wrapping_add((b1 & 3).wrapping_sub(2));
            } else if (b1 & 0xC0) == 0x80 {
                if p >= data.len() {
                    return Err("Truncated QOI LUMA chunk".into());
                }
                let b2 = data[p];
                p += 1;
                let dg = (b1 & 0x3F).wrapping_sub(32);
                let dr = dg.wrapping_add(((b2 >> 4) & 0x0F).wrapping_sub(8));
                let db = dg.wrapping_add((b2 & 0x0F).wrapping_sub(8));
                px[0] = px[0].wrapping_add(dr);
                px[1] = px[1].wrapping_add(dg);
                px[2] = px[2].wrapping_add(db);
            } else {
                run = usize::from(b1 & 0x3F);
            }
            let hash = (usize::from(px[0]) * 3
                + usize::from(px[1]) * 5
                + usize::from(px[2]) * 7
                + usize::from(px[3]) * 11)
                & 63;
            index[hash] = px;
        }
        let d = out_idx * 4;
        rgba16[d] = u16::from(px[0]) * 257;
        rgba16[d + 1] = u16::from(px[1]) * 257;
        rgba16[d + 2] = u16::from(px[2]) * 257;
        rgba16[d + 3] = if channels == 4 { u16::from(px[3]) * 257 } else { 65_535 };
        out_idx += 1;
    }

    let mut color = ColorMetadata::default();
    if colorspace == 1 {
        color.transfer = "linear".to_owned();
        color.target_transfer = "linear".to_owned();
    }
    let has_alpha = channels == 4;
    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: "qoi".to_owned(),
        codec: if has_alpha { "qoi_rgba8" } else { "qoi_rgb8" }.to_owned(),
        bit_depth: 8,
        channels,
        has_alpha,
        ..Default::default()
    };
    FrameData::from_leased_rgba16(
        width as u32,
        height as u32,
        rgba16,
        8,
        has_alpha,
        color,
        media,
        resident,
    )
}

// ===========================================================================
// PCX Decoder (1/2/4/8-bit paletted, 24-bit RGB, 32-bit RGBA; RLE or plain)
// ===========================================================================

pub fn decode_pcx_bytes(data: &[u8], resident: usize) -> Result<FrameData, String> {
    let info = crate::pcx::probe_header(data)?;
    let pixels = (info.width as usize)
        .checked_mul(info.height as usize)
        .ok_or("PCX dimensions overflow")?;
    let samples = pixels.checked_mul(4).ok_or("PCX dimensions overflow")?;
    let mut rgba16 = reserve_u16_buffer(samples, resident)?;
    let decoded = crate::pcx::decode_with_resident(data, resident)?;
    let image = decoded.image;
    for pixel in 0..pixels {
        let colour = image.colour(pixel);
        let alpha = image.alpha.as_ref().map_or(255, |plane| plane[pixel]);
        let at = pixel * 4;
        rgba16[at] = u16::from(colour[0]) * 257;
        rgba16[at + 1] = u16::from(colour[1]) * 257;
        rgba16[at + 2] = u16::from(colour[2]) * 257;
        rgba16[at + 3] = u16::from(alpha) * 257;
    }
    let has_alpha = image.alpha.is_some();
    let channels = if has_alpha { 4 } else { 3 };
    let color = ColorMetadata::default();
    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: "pcx".to_owned(),
        codec: match (decoded.format, has_alpha) {
            (crate::pcx::PixelFormat::Palette8, _) => "pcx_pal8".to_owned(),
            (crate::pcx::PixelFormat::Rgb24, _) => "pcx_rgb8".to_owned(),
            (crate::pcx::PixelFormat::Rgba32, true) => "pcx_rgb8a".to_owned(),
            (crate::pcx::PixelFormat::Rgba32, false) => "pcx_rgb8".to_owned(),
        },
        bit_depth: 8,
        channels,
        has_alpha,
        ..Default::default()
    };
    FrameData::from_leased_rgba16(
        image.width,
        image.height,
        rgba16,
        8,
        has_alpha,
        color,
        media,
        resident,
    )
}

// ===========================================================================
// TGA Decoder (Truevision Targa, Uncompressed & RLE, 8/15/16/24/32-bit)
// ===========================================================================

pub fn decode_tga_bytes(data: &[u8], resident: usize) -> Result<FrameData, String> {
    if data.len() < 18 {
        return Err("Truncated TGA header".into());
    }
    let id_len = usize::from(data[0]);
    let cmap_type = data[1];
    let img_type = data[2];
    let cmap_first = u16::from_le_bytes([data[3], data[4]]) as usize;
    let cmap_len = u16::from_le_bytes([data[5], data[6]]) as usize;
    let cmap_depth = usize::from(data[7]);
    let width = u16::from_le_bytes([data[12], data[13]]) as usize;
    let height = u16::from_le_bytes([data[14], data[15]]) as usize;
    let depth = usize::from(data[16]);
    let desc = data[17];
    if width == 0 || height == 0 || !matches!(img_type, 1 | 2 | 3 | 9 | 10 | 11) {
        return Err("Unsupported or invalid TGA image type/dimensions".into());
    }
    let bpp = depth.div_ceil(8);
    if !matches!(bpp, 1..=4) {
        return Err(format!("Unsupported TGA bit depth {depth}"));
    }
    let top_origin = (desc & 0x20) != 0;
    let right_to_left = (desc & 0x10) != 0;
    let cmap_bytes = if cmap_type != 0 {
        cmap_len * cmap_depth.div_ceil(8)
    } else {
        0
    };
    let cmap_start = 18 + id_len;
    let mut pos = cmap_start + cmap_bytes;
    if pos > data.len() {
        return Err("Truncated TGA header/palette".into());
    }
    let cmap = &data[cmap_start..pos];

    let pixels = width
        .checked_mul(height)
        .ok_or("TGA dimensions overflow")?;
    let raw_bytes = pixels.checked_mul(bpp).ok_or("TGA raster size overflow")?;
    let mut raw = reserve_byte_buffer(raw_bytes, resident)?;
    let rle = img_type >= 9;
    if !rle {
        let need = pixels * bpp;
        if pos + need > data.len() {
            return Err("Truncated uncompressed TGA raster".into());
        }
        raw.copy_from_slice(&data[pos..pos + need]);
    } else {
        let mut out_px = 0usize;
        while out_px < pixels && pos < data.len() {
            let pkt = data[pos];
            pos += 1;
            let cnt = usize::from(pkt & 0x7F) + 1;
            if (pkt & 0x80) != 0 {
                if pos + bpp > data.len() {
                    return Err("Truncated TGA RLE packet".into());
                }
                let sample = &data[pos..pos + bpp];
                pos += bpp;
                for _ in 0..cnt {
                    if out_px >= pixels {
                        break;
                    }
                    raw[out_px * bpp..(out_px + 1) * bpp].copy_from_slice(sample);
                    out_px += 1;
                }
            } else {
                let bytes_cnt = cnt * bpp;
                if pos + bytes_cnt > data.len() {
                    return Err("Truncated TGA raw RLE packet".into());
                }
                for _ in 0..cnt {
                    if out_px >= pixels {
                        break;
                    }
                    raw[out_px * bpp..(out_px + 1) * bpp].copy_from_slice(&data[pos..pos + bpp]);
                    pos += bpp;
                    out_px += 1;
                }
            }
        }
    }

    let mut rgba16 = reserve_u16_buffer(pixels * 4, resident)?;
    let has_alpha = depth == 32 || (depth == 16 && (desc & 0x0F) > 0);
    let base_type = if rle { img_type - 8 } else { img_type };

    let decode_px = |s: &[u8]| -> [u8; 4] {
        match base_type {
            3 => [s[0], s[0], s[0], if bpp >= 2 { s[1] } else { 255 }],
            1 => {
                let idx = usize::from(s[0]).saturating_sub(cmap_first);
                let cb = cmap_depth.div_ceil(8);
                let off = idx * cb;
                if off + cb <= cmap.len() {
                    match cb {
                        4 => [cmap[off + 2], cmap[off + 1], cmap[off], cmap[off + 3]],
                        3 => [cmap[off + 2], cmap[off + 1], cmap[off], 255],
                        _ => [cmap[off], cmap[off], cmap[off], 255],
                    }
                } else {
                    [0, 0, 0, 255]
                }
            }
            _ => match bpp {
                4 => [s[2], s[1], s[0], s[3]],
                3 => [s[2], s[1], s[0], 255],
                2 => {
                    let v = u16::from_le_bytes([s[0], s[1]]);
                    let r = (((v >> 10) & 31) * 255 / 31) as u8;
                    let g = (((v >> 5) & 31) * 255 / 31) as u8;
                    let b = ((v & 31) * 255 / 31) as u8;
                    let a = if has_alpha {
                        if (v & 0x8000) != 0 { 255 } else { 0 }
                    } else {
                        255
                    };
                    [r, g, b, a]
                }
                _ => [s[0], s[0], s[0], 255],
            },
        }
    };

    for y in 0..height {
        let src_y = if top_origin { y } else { (height - 1) - y };
        for x in 0..width {
            // A right-to-left picture stores each row from its far edge, so the
            // stored column counts back from the last one.
            let src_x = if right_to_left { (width - 1) - x } else { x };
            let s = (src_y * width + src_x) * bpp;
            let px = decode_px(&raw[s..s + bpp]);
            let d = (y * width + x) * 4;
            rgba16[d] = u16::from(px[0]) * 257;
            rgba16[d + 1] = u16::from(px[1]) * 257;
            rgba16[d + 2] = u16::from(px[2]) * 257;
            rgba16[d + 3] = u16::from(px[3]) * 257;
        }
    }

    drop(raw);
    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: "tga".to_owned(),
        codec: if has_alpha { "tga_bgra8" } else { "tga_bgr8" }.to_owned(),
        bit_depth: 8,
        channels: if has_alpha { 4 } else { 3 },
        has_alpha,
        ..Default::default()
    };
    FrameData::from_leased_rgba16(
        width as u32,
        height as u32,
        rgba16,
        8,
        has_alpha,
        ColorMetadata::default(),
        media,
        resident,
    )
}

// ===========================================================================
// DPX Decoder (SMPTE 268M 1/8/10/12/16-bit, Half, Single & Double Stills)
// ===========================================================================

/// Whether a DPX file uses one of the sample layouts the in-house codec owns.
///
/// The one-bit layout and the IEEE 754 floating-point layouts have no legacy
/// decoder here; everything else keeps the long-standing integer path below.
fn uses_codec_dpx_layout(data: &[u8]) -> bool {
    if data.len() < 1664 {
        return false;
    }
    let big = match &data[0..4] {
        b"SDPX" => true,
        b"XPDS" => false,
        _ => return false,
    };
    let data_sign = if big {
        u32::from_be_bytes([data[780], data[781], data[782], data[783]])
    } else {
        u32::from_le_bytes([data[780], data[781], data[782], data[783]])
    };
    data_sign == 2 || data[803] == 1
}

/// Decode a DPX file that carries one-bit or floating-point samples.
fn decode_dpx_codec_bytes(data: &[u8], resident: usize) -> Result<FrameData, String> {
    let image = crate::dpx_codec::read(data)?;
    let header = &image.header;
    let channels = header.descriptor.channels();
    let pixels = (header.width as usize)
        .checked_mul(header.height as usize)
        .ok_or("the DPX dimensions overflow")?;
    let mut rgba16 = reserve_u16_buffer(pixels * 4, resident)?;
    for pixel in 0..pixels {
        let base = pixel * channels;
        let mut datums = [0.0f64; 4];
        for channel in 0..channels {
            datums[channel] = image
                .raster
                .normalised(base + channel, header.format)
                .unwrap_or(0.0);
        }
        let (red, green, blue, alpha) = match header.descriptor {
            crate::dpx_codec::Descriptor::Luma => (datums[0], datums[0], datums[0], 1.0),
            crate::dpx_codec::Descriptor::Rgb => (datums[0], datums[1], datums[2], 1.0),
            crate::dpx_codec::Descriptor::Rgba => (datums[0], datums[1], datums[2], datums[3]),
            crate::dpx_codec::Descriptor::Abgr => (datums[3], datums[2], datums[1], datums[0]),
        };
        rgba16[pixel * 4] = crate::dpx_codec::quantise(red);
        rgba16[pixel * 4 + 1] = crate::dpx_codec::quantise(green);
        rgba16[pixel * 4 + 2] = crate::dpx_codec::quantise(blue);
        rgba16[pixel * 4 + 3] = crate::dpx_codec::quantise(alpha);
    }
    let mut color = ColorMetadata::default();
    match header.hdr.transfer {
        crate::dpx_codec::Transfer::Linear => color.transfer = "linear".to_owned(),
        crate::dpx_codec::Transfer::Bt709 => color.transfer = "bt709".to_owned(),
        crate::dpx_codec::Transfer::St2084 => color.transfer = "pq".to_owned(),
        crate::dpx_codec::Transfer::Bt2100 => color.transfer = "hlg".to_owned(),
    }
    match header.hdr.colorimetric {
        crate::dpx_codec::Colorimetric::Bt709 => {
            color.space = "bt709".to_owned();
            color.primaries = "bt709".to_owned();
        }
        crate::dpx_codec::Colorimetric::Bt2020 => {
            color.space = "bt2020".to_owned();
            color.primaries = "bt2020".to_owned();
        }
    }
    let has_alpha = header.descriptor.has_alpha();
    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: "dpx".to_owned(),
        codec: format!("dpx_{}bit", header.format.bit_size()),
        bit_depth: header.format.bit_size(),
        channels: if has_alpha { 4 } else { 3 },
        has_alpha,
        ..Default::default()
    };
    FrameData::from_leased_rgba16(
        header.width,
        header.height,
        rgba16,
        header.format.bit_size(),
        has_alpha,
        color,
        media,
        resident,
    )
}

pub fn decode_dpx_bytes(data: &[u8], resident: usize) -> Result<FrameData, String> {
    if uses_codec_dpx_layout(data) {
        return decode_dpx_codec_bytes(data, resident);
    }
    if data.len() < 1664 {
        return Err("Truncated DPX header".into());
    }
    let be = match &data[0..4] {
        b"SDPX" => true,
        b"XPDS" => false,
        _ => return Err("Invalid DPX magic".into()),
    };
    let r16 = |o: usize| -> u16 {
        if be {
            u16::from_be_bytes([data[o], data[o + 1]])
        } else {
            u16::from_le_bytes([data[o], data[o + 1]])
        }
    };
    let r32 = |o: usize| -> u32 {
        if be {
            u32::from_be_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]])
        } else {
            u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]])
        }
    };
    let data_offset = r32(4) as usize;
    let width = r32(772) as usize;
    let height = r32(776) as usize;
    let descriptor = data[800]; // 6=Luma, 50=RGB, 51=RGBA, 52=ABGR
    let transfer_code = data[801];
    let colorimetric = data[802];
    let bit_size = data[803];
    let packing = r16(804); // 0=packed, 1=filled Method A, 2=filled Method B
    let elem_offset = r32(808) as usize;
    let raw_eol_padding = r32(812);
    let eol_padding = if raw_eol_padding == 0xFFFF_FFFF {
        0usize
    } else {
        raw_eol_padding as usize
    };
    let start = if elem_offset != 0 && elem_offset != 0xFFFF_FFFF {
        elem_offset
    } else {
        data_offset
    };
    if width == 0 || height == 0 || start < 1664 || start >= data.len() {
        return Err("Invalid DPX dimensions or pixel data offset".into());
    }
    let pixels = width
        .checked_mul(height)
        .ok_or("DPX dimensions overflow")?;
    let mut rgba16 = reserve_u16_buffer(pixels * 4, resident)?;
    let has_alpha = matches!(descriptor, 51 | 52);
    let channels: usize = match descriptor {
        6 => 1,
        50 => 3,
        51 | 52 => 4,
        _ => 3,
    };
    let payload = &data[start..];

    // Map on-disk component datums to RGBA16 per interoperable SMPTE 268M-2003
    // interchange: 6 = Luma [Y], 50 = RGB [R, G, B], 51 = RGBA [R, G, B, A],
    // 52 = ABGR [A, B, G, R].
    let store_pixel = |rgba16: &mut [u16], pixel_idx: usize, d: [u16; 4]| {
        let dst = &mut rgba16[pixel_idx * 4..pixel_idx * 4 + 4];
        match descriptor {
            6 => dst.copy_from_slice(&[d[0], d[0], d[0], 65_535]),
            51 => dst.copy_from_slice(&[d[0], d[1], d[2], d[3]]),
            52 => dst.copy_from_slice(&[d[3], d[2], d[1], d[0]]),
            _ => dst.copy_from_slice(&[d[0], d[1], d[2], 65_535]),
        }
    };

    if bit_size == 10 && matches!(packing, 0 | 1 | 2) {
        let datums_per_line = width
            .checked_mul(channels)
            .ok_or("DPX dimensions overflow")?;
        if packing == 0 {
            let words_per_line = (datums_per_line * 10).div_ceil(32);
            let line_stride = words_per_line
                .checked_mul(4)
                .and_then(|v| v.checked_add(eol_padding))
                .ok_or("DPX dimensions overflow")?;
            if payload.len() < height.saturating_mul(line_stride) {
                return Err("Truncated 10-bit DPX raster".into());
            }
            for row in 0..height {
                let line = &payload[row * line_stride..row * line_stride + words_per_line * 4];
                let mut bit_cursor = 0usize;
                let mut read_10 = || -> u16 {
                    let mut raw = 0u32;
                    for _ in 0..10 {
                        let word_idx = bit_cursor / 32;
                        let bit_in_word = 31 - (bit_cursor % 32);
                        let w = if be {
                            u32::from_be_bytes([
                                line[word_idx * 4],
                                line[word_idx * 4 + 1],
                                line[word_idx * 4 + 2],
                                line[word_idx * 4 + 3],
                            ])
                        } else {
                            u32::from_le_bytes([
                                line[word_idx * 4],
                                line[word_idx * 4 + 1],
                                line[word_idx * 4 + 2],
                                line[word_idx * 4 + 3],
                            ])
                        };
                        raw = (raw << 1) | ((w >> bit_in_word) & 1);
                        bit_cursor += 1;
                    }
                    ((raw * 65_535 + 511) / 1_023) as u16
                };
                for col in 0..width {
                    let mut d = [0u16; 4];
                    for c in 0..channels {
                        d[c] = read_10();
                    }
                    store_pixel(&mut rgba16, row * width + col, d);
                }
            }
        } else {
            let words_per_line = datums_per_line.div_ceil(3);
            let line_stride = words_per_line
                .checked_mul(4)
                .and_then(|v| v.checked_add(eol_padding))
                .ok_or("DPX dimensions overflow")?;
            if payload.len() < height.saturating_mul(line_stride) {
                return Err("Truncated 10-bit DPX raster".into());
            }
            for row in 0..height {
                let line = &payload[row * line_stride..row * line_stride + words_per_line * 4];
                let mut datum_idx = 0usize;
                let mut next_datum = || -> u16 {
                    let word_idx = datum_idx / 3;
                    let slot = datum_idx % 3;
                    datum_idx += 1;
                    let p = word_idx * 4;
                    let w = if be {
                        u32::from_be_bytes([line[p], line[p + 1], line[p + 2], line[p + 3]])
                    } else {
                        u32::from_le_bytes([line[p], line[p + 1], line[p + 2], line[p + 3]])
                    };
                    let raw = if packing == 1 {
                        // Method A: 2 trailing padding bits in bits 1..0.
                        // Single-component Luma (descriptor 6) packs datum 0..2 from LSB to MSB;
                        // multi-component RGB/RGBA/ABGR pack datum 0..2 from MSB to LSB.
                        if descriptor == 6 {
                            (w >> (2 + slot * 10)) & 0x3FF
                        } else {
                            (w >> (22 - slot * 10)) & 0x3FF
                        }
                    } else {
                        // Method B: 2 leading padding bits in bits 31..30.
                        if descriptor == 6 {
                            (w >> (slot * 10)) & 0x3FF
                        } else {
                            (w >> (20 - slot * 10)) & 0x3FF
                        }
                    };
                    ((raw * 65_535 + 511) / 1_023) as u16
                };
                for col in 0..width {
                    let mut d = [0u16; 4];
                    for c in 0..channels {
                        d[c] = next_datum();
                    }
                    store_pixel(&mut rgba16, row * width + col, d);
                }
            }
        }
    } else if bit_size == 16 {
        let raw_line = width
            .checked_mul(channels)
            .and_then(|v| v.checked_mul(2))
            .ok_or("DPX dimensions overflow")?;
        let line_stride = raw_line
            .checked_add(eol_padding)
            .ok_or("DPX dimensions overflow")?;
        if payload.len() < height.saturating_mul(line_stride) {
            return Err("Truncated 16-bit DPX raster".into());
        }
        for row in 0..height {
            let line = &payload[row * line_stride..row * line_stride + raw_line];
            for col in 0..width {
                let s = col * channels * 2;
                let mut d = [0u16; 4];
                for c in 0..channels {
                    d[c] = if be {
                        u16::from_be_bytes([line[s + c * 2], line[s + c * 2 + 1]])
                    } else {
                        u16::from_le_bytes([line[s + c * 2], line[s + c * 2 + 1]])
                    };
                }
                store_pixel(&mut rgba16, row * width + col, d);
            }
        }
    } else if bit_size == 12 && matches!(packing, 1 | 2) {
        let raw_line = width
            .checked_mul(channels)
            .and_then(|v| v.checked_mul(2))
            .ok_or("DPX dimensions overflow")?;
        let line_stride = raw_line
            .checked_add(eol_padding)
            .ok_or("DPX dimensions overflow")?;
        if payload.len() < height.saturating_mul(line_stride) {
            return Err("Truncated 12-bit DPX raster".into());
        }
        for row in 0..height {
            let line = &payload[row * line_stride..row * line_stride + raw_line];
            for col in 0..width {
                let s = col * channels * 2;
                let mut d = [0u16; 4];
                for c in 0..channels {
                    let container = if be {
                        u16::from_be_bytes([line[s + c * 2], line[s + c * 2 + 1]])
                    } else {
                        u16::from_le_bytes([line[s + c * 2], line[s + c * 2 + 1]])
                    };
                    let raw = if packing == 1 {
                        // Method A: 12-bit value in bits 15..4, 4 trailing padding bits (bits 3..0).
                        container >> 4
                    } else {
                        // Method B: 4 leading padding bits (bits 15..12), 12-bit value in bits 11..0.
                        container & 0x0FFF
                    };
                    d[c] = ((u32::from(raw) * 65_535 + 2_047) / 4_095) as u16;
                }
                store_pixel(&mut rgba16, row * width + col, d);
            }
        }
    } else if bit_size == 8 {
        let raw_line = width
            .checked_mul(channels)
            .ok_or("DPX dimensions overflow")?;
        let aligned_line = raw_line.div_ceil(4) * 4;
        let line_stride = if eol_padding > 0 {
            raw_line
                .checked_add(eol_padding)
                .ok_or("DPX dimensions overflow")?
        } else if payload.len() >= height.saturating_mul(aligned_line) {
            aligned_line
        } else {
            raw_line
        };
        if payload.len() < height.saturating_mul(line_stride) {
            return Err("Truncated 8-bit DPX raster".into());
        }
        for row in 0..height {
            let line = &payload[row * line_stride..row * line_stride + raw_line];
            for col in 0..width {
                let s = col * channels;
                let mut d = [0u16; 4];
                for c in 0..channels {
                    d[c] = u16::from(line[s + c]) * 257;
                }
                store_pixel(&mut rgba16, row * width + col, d);
            }
        }
    } else {
        return Err(format!("Unsupported DPX bit depth {bit_size} / packing {packing}"));
    }

    let mut color = ColorMetadata::default();
    if transfer_code == 2 {
        color.transfer = "linear".to_owned();
    } else if transfer_code == 6 {
        color.transfer = "bt709".to_owned();
    }
    if colorimetric == 6 {
        color.space = "bt709".to_owned();
        color.primaries = "bt709".to_owned();
    }
    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: "dpx".to_owned(),
        codec: format!("dpx_{bit_size}bit"),
        bit_depth: bit_size,
        channels: if has_alpha { 4 } else { 3 },
        has_alpha,
        ..Default::default()
    };
    FrameData::from_leased_rgba16(
        width as u32,
        height as u32,
        rgba16,
        bit_size,
        has_alpha,
        color,
        media,
        resident,
    )
}

// ===========================================================================
// GIF Decoder (GIF87a / GIF89a LZW + Multi-Frame Animation + Transparency)
// ===========================================================================

fn gif_lzw_decode(min_code_size: u8, sub_blocks: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    if min_code_size < 2 || min_code_size > 8 {
        return Err(format!("Invalid GIF LZW minimum code size {min_code_size}"));
    }
    let clear_code = 1u16 << min_code_size;
    let eoi_code = clear_code + 1;
    let mut table: Vec<Vec<u8>> = Vec::with_capacity(4096);
    let reset = |table: &mut Vec<Vec<u8>>| {
        table.clear();
        for i in 0..clear_code {
            table.push(vec![i as u8]);
        }
        table.push(Vec::new()); // clear
        table.push(Vec::new()); // eoi
    };
    reset(&mut table);
    let mut code_size = usize::from(min_code_size) + 1;
    let mut bit_pos = 0usize;
    let read_code = |bit_pos: &mut usize, width: usize| -> Option<u16> {
        if *bit_pos + width > sub_blocks.len() * 8 {
            return None;
        }
        let mut val = 0u32;
        for i in 0..width {
            let b = sub_blocks[(*bit_pos + i) >> 3];
            let bit = (b >> ((*bit_pos + i) & 7)) & 1;
            val |= u32::from(bit) << i;
        }
        *bit_pos += width;
        Some(val as u16)
    };

    let mut out = Vec::with_capacity(expected);
    let mut prev: Option<u16> = None;
    while let Some(code) = read_code(&mut bit_pos, code_size) {
        if code == eoi_code {
            break;
        }
        if code == clear_code {
            reset(&mut table);
            code_size = usize::from(min_code_size) + 1;
            prev = None;
            continue;
        }
        let entry = if usize::from(code) < table.len() {
            table[usize::from(code)].clone()
        } else if usize::from(code) == table.len() {
            let p = prev.ok_or("Invalid GIF LZW stream")?;
            let mut e = table[usize::from(p)].clone();
            e.push(e[0]);
            e
        } else {
            return Err("Invalid GIF LZW code".into());
        };
        out.extend_from_slice(&entry);
        if let Some(p) = prev {
            if table.len() < 4096 {
                let mut next = table[usize::from(p)].clone();
                next.push(entry[0]);
                table.push(next);
                if table.len() == (1usize << code_size) && code_size < 12 {
                    code_size += 1;
                }
            }
        }
        prev = Some(code);
        if out.len() >= expected {
            break;
        }
    }
    out.resize(expected, 0);
    Ok(out)
}

pub fn decode_gif_bytes(
    data: &[u8],
    selector: &FrameSelector,
    resident: usize,
) -> Result<FrameData, String> {
    if data.len() < 13 || (&data[0..6] != b"GIF87a" && &data[0..6] != b"GIF89a") {
        return Err("Invalid GIF signature".into());
    }
    let width = u16::from_le_bytes([data[6], data[7]]) as usize;
    let height = u16::from_le_bytes([data[8], data[9]]) as usize;
    if width == 0 || height == 0 {
        return Err("Invalid GIF dimensions".into());
    }
    let packed = data[10];
    let mut pos = 13usize;
    let gct = if (packed & 0x80) != 0 {
        let sz = 3 * (1usize << ((packed & 0x07) + 1));
        if pos + sz > data.len() {
            return Err("Truncated GIF global color table".into());
        }
        let slice = &data[pos..pos + sz];
        pos += sz;
        Some(slice)
    } else {
        None
    };

    let canvas_bytes = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .ok_or("GIF dimensions overflow")?;
    let mut canvas = reserve_byte_buffer(canvas_bytes, resident)?;
    let mut frames: Vec<(u64, crate::preview_media_io::LeasedBytes)> = Vec::new();
    let mut total_ms = 0u64;
    let mut trans_idx: Option<u8> = None;
    let mut delay_ms = 100u64;
    let mut disposal = 0u8;
    let mut any_alpha = false;

    while pos < data.len() {
        let intro = data[pos];
        pos += 1;
        match intro {
            0x3B => break, // Trailer
            0x21 => {
                if pos >= data.len() {
                    break;
                }
                let label = data[pos];
                pos += 1;
                if label == 0xF9 && pos + 6 <= data.len() && data[pos] == 4 {
                    let gce_flags = data[pos + 1];
                    disposal = (gce_flags >> 2) & 0x07;
                    let d = u16::from_le_bytes([data[pos + 2], data[pos + 3]]);
                    delay_ms = if d == 0 { 100 } else { u64::from(d) * 10 };
                    trans_idx = if (gce_flags & 1) != 0 {
                        any_alpha = true;
                        Some(data[pos + 4])
                    } else {
                        None
                    };
                }
                while pos < data.len() {
                    let blen = usize::from(data[pos]);
                    pos += 1;
                    if blen == 0 {
                        break;
                    }
                    pos = (pos + blen).min(data.len());
                }
            }
            0x2C => {
                if pos + 9 > data.len() {
                    break;
                }
                let fx = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
                let fy = u16::from_le_bytes([data[pos + 2], data[pos + 3]]) as usize;
                let fw = u16::from_le_bytes([data[pos + 4], data[pos + 5]]) as usize;
                let fh = u16::from_le_bytes([data[pos + 6], data[pos + 7]]) as usize;
                let fpacked = data[pos + 8];
                pos += 9;
                let lct = if (fpacked & 0x80) != 0 {
                    let sz = 3 * (1usize << ((fpacked & 0x07) + 1));
                    if pos + sz > data.len() {
                        return Err("Truncated GIF local color table".into());
                    }
                    let s = &data[pos..pos + sz];
                    pos += sz;
                    Some(s)
                } else {
                    None
                };
                let pal = lct.or(gct).ok_or("GIF frame missing color table")?;
                if pos >= data.len() {
                    break;
                }
                let min_code = data[pos];
                pos += 1;
                let mut lzw_data = Vec::new();
                while pos < data.len() {
                    let blen = usize::from(data[pos]);
                    pos += 1;
                    if blen == 0 {
                        break;
                    }
                    let end = (pos + blen).min(data.len());
                    lzw_data.extend_from_slice(&data[pos..end]);
                    pos = end;
                }
                let indices_bytes = fw.checked_mul(fh).ok_or("GIF frame dimensions overflow")?;
                let _idx_lease = reserve_preview_memory(indices_bytes, resident)?;
                let indices = gif_lzw_decode(min_code, &lzw_data, indices_bytes)?;
                let prev_canvas = if disposal == 3 {
                    let mut snap = reserve_byte_buffer(canvas_bytes, resident)?;
                    snap.copy_from_slice(&canvas);
                    Some(snap)
                } else {
                    None
                };
                let interlaced = (fpacked & 0x40) != 0;
                let row_order: Vec<usize> = if !interlaced {
                    (0..fh).collect()
                } else {
                    let mut o = Vec::with_capacity(fh);
                    for &(start, step) in &[(0, 8), (4, 8), (2, 4), (1, 2)] {
                        let mut y = start;
                        while y < fh {
                            o.push(y);
                            y += step;
                        }
                    }
                    o
                };
                for (src_r, &dst_r) in row_order.iter().enumerate() {
                    let cy = fy + dst_r;
                    if cy >= height {
                        continue;
                    }
                    for c in 0..fw {
                        let cx = fx + c;
                        if cx >= width {
                            continue;
                        }
                        let idx = indices[src_r * fw + c];
                        if trans_idx == Some(idx) {
                            continue;
                        }
                        let po = usize::from(idx) * 3;
                        if po + 2 < pal.len() {
                            let d = (cy * width + cx) * 4;
                            canvas[d] = pal[po];
                            canvas[d + 1] = pal[po + 1];
                            canvas[d + 2] = pal[po + 2];
                            canvas[d + 3] = 255;
                        }
                    }
                }
                let mut frame_copy = reserve_byte_buffer(canvas_bytes, resident)?;
                frame_copy.copy_from_slice(&canvas);
                frames.push((total_ms, frame_copy));
                total_ms = total_ms.saturating_add(delay_ms);
                if disposal == 2 {
                    for r in 0..fh {
                        let cy = fy + r;
                        if cy >= height {
                            continue;
                        }
                        for c in 0..fw {
                            let cx = fx + c;
                            if cx < width {
                                let d = (cy * width + cx) * 4;
                                canvas[d..d + 4].copy_from_slice(&[0, 0, 0, 0]);
                            }
                        }
                    }
                } else if let Some(prev) = prev_canvas {
                    canvas = prev;
                }
                trans_idx = None;
                disposal = 0;
            }
            _ => break,
        }
    }
    if frames.is_empty() {
        return Err("GIF contains no image frames".into());
    }
    let fps = if frames.len() > 1 && total_ms > 0 {
        let hz = ((frames.len() as f64) * 1000.0 / (total_ms as f64)).round().clamp(1.0, 60.0) as u32;
        (hz, 1)
    } else {
        (10, 1)
    };
    let target = if let Some(idx) = selector.frame {
        idx as usize
    } else if let Some(ref tc) = selector.timecode {
        crate::preview_media_io::parse_smpte_timecode(tc, fps)? as usize
    } else if let Some(ms) = selector.time_ms {
        frames
            .iter()
            .rposition(|(t, _)| *t <= ms)
            .unwrap_or(0)
    } else {
        0
    };
    if target >= frames.len() {
        return Err(format!(
            "Requested GIF frame {target} is outside range (0..{})",
            frames.len() - 1
        ));
    }
    drop(canvas);
    let (time_ms, ref rgba8) = frames[target];
    let mut rgba16 = reserve_u16_buffer(width * height * 4, resident)?;
    for (dst, &src) in rgba16.iter_mut().zip(rgba8.iter()) {
        *dst = u16::from(src) * 257;
    }
    let is_anim = frames.len() > 1;
    let media = MediaMetadata {
        kind: if is_anim { "video" } else { "image" }.to_owned(),
        container: "gif".to_owned(),
        codec: "gif_lzw".to_owned(),
        bit_depth: 8,
        channels: if any_alpha { 4 } else { 3 },
        has_alpha: any_alpha,
        frame_index: target as u64,
        frame_count: frames.len() as u64,
        duration_ms: if is_anim { total_ms } else { 0 },
        fps,
        pixel_aspect: (1, 1),
        time_ms,
        timecode: format_smpte_timecode(target as u64, fps),
        interlaced: false,
    };
    drop(frames);
    FrameData::from_leased_rgba16(
        width as u32,
        height as u32,
        rgba16,
        8,
        any_alpha,
        ColorMetadata::default(),
        media,
        resident,
    )
}

// ===========================================================================
// Extended PNM (`P1`/`P2`/`P3`/`P4`/`P5`) and HDR PFM (`PF`/`Pf`) Decoder
// ===========================================================================

fn next_pnm_tok<'a>(bytes: &'a [u8], at: &mut usize) -> Result<&'a str, String> {
    while *at < bytes.len() {
        if bytes[*at] == b'#' {
            while *at < bytes.len() && bytes[*at] != b'\n' {
                *at += 1;
            }
        } else if bytes[*at].is_ascii_whitespace() {
            *at += 1;
        } else {
            break;
        }
    }
    let s = *at;
    while *at < bytes.len() && !bytes[*at].is_ascii_whitespace() {
        *at += 1;
    }
    if s == *at {
        return Err("Truncated PNM/PFM header".into());
    }
    std::str::from_utf8(&bytes[s..*at]).map_err(|e| e.to_string())
}

pub fn decode_pnm_or_pfm_bytes(data: &[u8], resident: usize) -> Result<FrameData, String> {
    let mut at = 0usize;
    let magic = next_pnm_tok(data, &mut at)?;
    let width: usize = next_pnm_tok(data, &mut at)?
        .parse()
        .map_err(|_| "Invalid PNM/PFM width")?;
    let height: usize = next_pnm_tok(data, &mut at)?
        .parse()
        .map_err(|_| "Invalid PNM/PFM height")?;
    if width == 0 || height == 0 {
        return Err("Invalid PNM/PFM dimensions".into());
    }
    let pixels = width
        .checked_mul(height)
        .ok_or("PNM/PFM dimensions overflow")?;

    if magic == "PF" || magic == "Pf" {
        let scale: f32 = next_pnm_tok(data, &mut at)?
            .parse()
            .map_err(|_| "Invalid PFM scale")?;
        if data.get(at).is_none_or(|b| !b.is_ascii_whitespace()) {
            return Err("Invalid PFM separator".into());
        }
        at += 1;
        let le = scale < 0.0;
        let comps = if magic == "PF" { 3usize } else { 1usize };
        let need = pixels * comps * 4;
        if data.len().saturating_sub(at) < need {
            return Err("Truncated PFM float raster".into());
        }
        let mut rgba16 = reserve_u16_buffer(pixels * 4, resident)?;
        let payload = &data[at..];
        let rf = |idx: usize| -> f32 {
            let p = idx * 4;
            if le {
                f32::from_le_bytes([payload[p], payload[p + 1], payload[p + 2], payload[p + 3]])
            } else {
                f32::from_be_bytes([payload[p], payload[p + 1], payload[p + 2], payload[p + 3]])
            }
        };
        for y in 0..height {
            // PFM rows are stored bottom-to-top.
            let src_y = (height - 1) - y;
            for x in 0..width {
                let d = (y * width + x) * 4;
                if comps == 3 {
                    let s = (src_y * width + x) * 3;
                    rgba16[d] = (rf(s).clamp(0.0, 1.0) * 65_535.0).round() as u16;
                    rgba16[d + 1] = (rf(s + 1).clamp(0.0, 1.0) * 65_535.0).round() as u16;
                    rgba16[d + 2] = (rf(s + 2).clamp(0.0, 1.0) * 65_535.0).round() as u16;
                } else {
                    let v = (rf(src_y * width + x).clamp(0.0, 1.0) * 65_535.0).round() as u16;
                    rgba16[d] = v;
                    rgba16[d + 1] = v;
                    rgba16[d + 2] = v;
                }
                rgba16[d + 3] = 65_535;
            }
        }
        let color = ColorMetadata {
            space: "bt709".to_owned(),
            transfer: "linear".to_owned(),
            primaries: "bt709".to_owned(),
            matrix: "rgb".to_owned(),
            range: "full".to_owned(),
            hdr: true,
            content_peak_nits: 1000.0,
            display_peak_nits: 1000.0,
            target_space: "bt709".to_owned(),
            target_transfer: "linear".to_owned(),
            ..Default::default()
        };
        let media = MediaMetadata {
            kind: "image".to_owned(),
            container: "pfm".to_owned(),
            codec: "pfm_f32".to_owned(),
            bit_depth: 16,
            channels: 3,
            has_alpha: false,
            ..Default::default()
        };
        return FrameData::from_leased_rgba16(
            width as u32,
            height as u32,
            rgba16,
            16,
            false,
            color,
            media,
            resident,
        );
    }

    let mut rgba16 = reserve_u16_buffer(pixels * 4, resident)?;
    let mut bit_depth = 8u8;
    let container = match magic {
        "P1" | "P4" => "pbm",
        "P2" | "P5" => "pgm",
        "P3" => "ppm",
        _ => return Err(format!("Unsupported PNM magic {magic:?}")),
    };
    match magic {
        "P1" => {
            for i in 0..pixels {
                let bit = next_pnm_tok(data, &mut at)?;
                let v = if bit == "1" { 0u16 } else { 65_535u16 };
                rgba16[i * 4..i * 4 + 4].copy_from_slice(&[v, v, v, 65_535]);
            }
        }
        "P4" => {
            at += 1;
            let row_bytes = width.div_ceil(8);
            if data.len().saturating_sub(at) < row_bytes * height {
                return Err("Truncated P4 PBM raster".into());
            }
            for y in 0..height {
                let row = &data[at + y * row_bytes..at + (y + 1) * row_bytes];
                for x in 0..width {
                    let b = (row[x / 8] >> (7 - (x & 7))) & 1;
                    let v = if b != 0 { 0u16 } else { 65_535u16 };
                    let d = (y * width + x) * 4;
                    rgba16[d..d + 4].copy_from_slice(&[v, v, v, 65_535]);
                }
            }
        }
        "P2" | "P3" => {
            let maxval: u32 = next_pnm_tok(data, &mut at)?
                .parse()
                .map_err(|_| "Invalid PNM maxval")?;
            if maxval == 0 || maxval > 65_535 {
                return Err("Invalid PNM maxval".into());
            }
            if maxval > 255 {
                bit_depth = 16;
            }
            let scale = |v: u32| ((u64::from(v) * 65_535 + u64::from(maxval) / 2) / u64::from(maxval)) as u16;
            if magic == "P2" {
                for i in 0..pixels {
                    let v: u32 = next_pnm_tok(data, &mut at)?.parse().map_err(|_| "Invalid P2 sample")?;
                    let g = scale(v);
                    rgba16[i * 4..i * 4 + 4].copy_from_slice(&[g, g, g, 65_535]);
                }
            } else {
                for i in 0..pixels {
                    let r: u32 = next_pnm_tok(data, &mut at)?.parse().map_err(|_| "Invalid P3 R")?;
                    let g: u32 = next_pnm_tok(data, &mut at)?.parse().map_err(|_| "Invalid P3 G")?;
                    let b: u32 = next_pnm_tok(data, &mut at)?.parse().map_err(|_| "Invalid P3 B")?;
                    rgba16[i * 4..i * 4 + 4].copy_from_slice(&[scale(r), scale(g), scale(b), 65_535]);
                }
            }
        }
        "P5" => {
            let maxval: u32 = next_pnm_tok(data, &mut at)?
                .parse()
                .map_err(|_| "Invalid P5 maxval")?;
            if maxval == 0 || maxval > 65_535 {
                return Err("Invalid P5 maxval".into());
            }
            at += 1;
            let bps = if maxval > 255 {
                bit_depth = 16;
                2usize
            } else {
                1usize
            };
            if data.len().saturating_sub(at) < pixels * bps {
                return Err("Truncated P5 PGM raster".into());
            }
            let payload = &data[at..];
            for i in 0..pixels {
                let raw_v = if bps == 1 {
                    u32::from(payload[i])
                } else {
                    u32::from(u16::from_be_bytes([payload[i * 2], payload[i * 2 + 1]]))
                };
                let g = ((u64::from(raw_v) * 65_535 + u64::from(maxval) / 2) / u64::from(maxval)) as u16;
                rgba16[i * 4..i * 4 + 4].copy_from_slice(&[g, g, g, 65_535]);
            }
        }
        _ => unreachable!(),
    }
    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: container.to_owned(),
        codec: format!("raw_{container}_{bit_depth}"),
        bit_depth,
        channels: 3,
        has_alpha: false,
        ..Default::default()
    };
    FrameData::from_leased_rgba16(
        width as u32,
        height as u32,
        rgba16,
        bit_depth,
        false,
        ColorMetadata::default(),
        media,
        resident,
    )
}

// ===========================================================================
// WebP Lossless (`VP8L`) + RIFF Container Decoder
// ===========================================================================

struct Vp8lBits<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> Vp8lBits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bits(&mut self, count: usize) -> Result<u32, String> {
        if count == 0 {
            return Ok(0);
        }
        if self.bit_pos + count > self.data.len() * 8 {
            return Err("Truncated VP8L bitstream".into());
        }
        let mut out = 0u32;
        for i in 0..count {
            let b = self.data[(self.bit_pos + i) >> 3];
            let bit = (b >> ((self.bit_pos + i) & 7)) & 1;
            out |= u32::from(bit) << i;
        }
        self.bit_pos += count;
        Ok(out)
    }
}

#[derive(Clone)]
struct Vp8lHuff {
    single: Option<u16>,
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Vp8lHuff {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut non_zero = 0usize;
        let mut only_sym = 0u16;
        let mut counts = [0u16; 16];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                if usize::from(l) >= counts.len() {
                    return Err("Invalid VP8L prefix code length".into());
                }
                counts[usize::from(l)] += 1;
                non_zero += 1;
                only_sym = sym as u16;
            }
        }
        if non_zero == 0 {
            return Ok(Self {
                single: Some(0),
                counts,
                symbols: Vec::new(),
            });
        }
        if non_zero == 1 {
            return Ok(Self {
                single: Some(only_sym),
                counts,
                symbols: Vec::new(),
            });
        }
        let mut offsets = [0u16; 16];
        let mut sum = 0u16;
        for b in 1..16 {
            offsets[b] = sum;
            sum += counts[b];
        }
        let mut symbols = vec![0u16; sum as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[usize::from(l)] as usize;
                symbols[idx] = sym as u16;
                offsets[usize::from(l)] += 1;
            }
        }
        Ok(Self {
            single: None,
            counts,
            symbols,
        })
    }

    fn decode(&self, br: &mut Vp8lBits<'_>) -> Result<u16, String> {
        if let Some(sym) = self.single {
            return Ok(sym);
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut idx = 0i32;
        for len in 1..16 {
            code = (code << 1) | br.read_bits(1)? as i32;
            let cnt = i32::from(self.counts[len]);
            if code - cnt < first {
                return Ok(self.symbols[(idx + (code - first)) as usize]);
            }
            idx += cnt;
            first = (first + cnt) << 1;
        }
        Err("Invalid VP8L Huffman code".into())
    }
}

fn read_vp8l_huff(br: &mut Vp8lBits<'_>, alphabet_size: usize) -> Result<Vp8lHuff, String> {
    let simple = br.read_bits(1)?;
    if simple == 1 {
        let num_symbols = br.read_bits(1)? + 1;
        let first_is_8 = br.read_bits(1)?;
        let sym0 = br.read_bits(if first_is_8 == 1 { 8 } else { 1 })? as u16;
        if num_symbols == 1 {
            return Ok(Vp8lHuff {
                single: Some(sym0),
                counts: [0; 16],
                symbols: Vec::new(),
            });
        }
        let sym1 = br.read_bits(8)? as u16;
        let mut counts = [0u16; 16];
        counts[1] = 2;
        return Ok(Vp8lHuff {
            single: None,
            counts,
            symbols: vec![sym0, sym1],
        });
    }
    const CL_ORDER: [usize; 19] = [
        17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ];
    let num_code_lengths = br.read_bits(4)? as usize + 4;
    let mut cl = [0u8; 19];
    for i in 0..num_code_lengths.min(19) {
        cl[CL_ORDER[i]] = br.read_bits(3)? as u8;
    }
    let cl_huff = Vp8lHuff::from_lengths(&cl)?;
    let max_symbol = if br.read_bits(1)? == 1 {
        let len_nbits = 2 + 2 * br.read_bits(3)? as usize;
        (2 + br.read_bits(len_nbits)? as usize).min(alphabet_size)
    } else {
        alphabet_size
    };
    let mut lens = vec![0u8; alphabet_size];
    let mut sym = 0usize;
    let mut prev_len = 8u8;
    let mut remaining = max_symbol;
    while sym < alphabet_size && remaining > 0 {
        remaining -= 1;
        let code = cl_huff.decode(br)?;
        match code {
            0..=15 => {
                lens[sym] = code as u8;
                sym += 1;
                if code != 0 {
                    prev_len = code as u8;
                }
            }
            16 => {
                let rep = br.read_bits(2)? as usize + 3;
                for _ in 0..rep {
                    if sym < alphabet_size {
                        lens[sym] = prev_len;
                        sym += 1;
                    }
                }
            }
            17 => {
                let rep = br.read_bits(3)? as usize + 3;
                sym = (sym + rep).min(alphabet_size);
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                sym = (sym + rep).min(alphabet_size);
            }
            _ => return Err("Invalid VP8L code-length symbol".into()),
        }
    }
    Vp8lHuff::from_lengths(&lens)
}

fn vp8l_lz77_prefix(code: u16, br: &mut Vp8lBits<'_>) -> Result<usize, String> {
    if code < 4 {
        return Ok(usize::from(code) + 1);
    }
    let extra_bits = usize::from((code - 2) >> 1);
    let offset = (2 + usize::from(code & 1)) << extra_bits;
    Ok(offset + br.read_bits(extra_bits)? as usize + 1)
}

fn vp8l_decode_image_stream(
    br: &mut Vp8lBits<'_>,
    width: usize,
    height: usize,
    top_level: bool,
    resident: usize,
) -> Result<LeasedU32, String> {
    let mut color_cache_bits = 0u32;
    if br.read_bits(1)? == 1 {
        color_cache_bits = br.read_bits(4)?;
        if !(1..=11).contains(&color_cache_bits) {
            return Err("Invalid VP8L color cache bits".into());
        }
    }
    let mut meta_bits = 0usize;
    let mut meta_w = 1usize;
    let mut meta_img: Option<LeasedU32> = None;
    let mut num_groups = 1usize;
    if top_level && br.read_bits(1)? == 1 {
        meta_bits = br.read_bits(3)? as usize + 2;
        meta_w = width.div_ceil(1 << meta_bits);
        let meta_h = height.div_ceil(1 << meta_bits);
        let m = vp8l_decode_image_stream(br, meta_w, meta_h, false, resident)?;
        let mut max_id = 0usize;
        for &px in m.iter() {
            let gid = ((px >> 8) & 0xFFFF) as usize;
            max_id = max_id.max(gid);
        }
        num_groups = max_id + 1;
        meta_img = Some(m);
    }

    let green_size = 256 + 24 + if color_cache_bits > 0 { 1usize << color_cache_bits } else { 0 };
    let mut groups: Vec<[Vp8lHuff; 5]> = Vec::with_capacity(num_groups);
    for _ in 0..num_groups {
        let g = read_vp8l_huff(br, green_size)?;
        let r = read_vp8l_huff(br, 256)?;
        let b = read_vp8l_huff(br, 256)?;
        let a = read_vp8l_huff(br, 256)?;
        let d = read_vp8l_huff(br, 40)?;
        groups.push([g, r, b, a, d]);
    }

    const DIST_MAP: [(i32, i32); 120] = [
        (0,1),(1,0),(1,1),(-1,1),(0,2),(2,0),(1,2),(-1,2),(2,1),(-2,1),(2,2),(-2,2),
        (0,3),(3,0),(1,3),(-1,3),(3,1),(-3,1),(2,3),(-2,3),(3,2),(-3,2),(0,4),(4,0),
        (1,4),(-1,4),(4,1),(-4,1),(3,3),(-3,3),(2,4),(-2,4),(4,2),(-4,2),(0,5),(3,4),
        (-3,4),(4,3),(-4,3),(5,0),(1,5),(-1,5),(5,1),(-5,1),(2,5),(-2,5),(5,2),(-5,2),
        (4,4),(-4,4),(3,5),(-3,5),(5,3),(-5,3),(0,6),(6,0),(1,6),(-1,6),(6,1),(-6,1),
        (2,6),(-2,6),(6,2),(-6,2),(4,5),(-4,5),(5,4),(-5,4),(3,6),(-3,6),(6,3),(-6,3),
        (0,7),(7,0),(1,7),(-1,7),(5,5),(-5,5),(7,1),(-7,1),(4,6),(-4,6),(6,4),(-6,4),
        (2,7),(-2,7),(7,2),(-7,2),(3,7),(-3,7),(7,3),(-7,3),(5,6),(-5,6),(6,5),(-6,5),
        (8,0),(4,7),(-4,7),(7,4),(-7,4),(8,1),(8,2),(6,6),(-6,6),(8,3),(5,7),(-5,7),
        (7,5),(-7,5),(8,4),(6,7),(-6,7),(7,6),(-7,6),(8,5),(7,7),(-7,7),(8,6),(8,7),
    ];

    let mut cache = if color_cache_bits > 0 {
        vec![0u32; 1usize << color_cache_bits]
    } else {
        Vec::new()
    };
    let total = width.checked_mul(height).ok_or("VP8L dimensions overflow")?;
    let mut out = reserve_u32_buffer(total, resident)?;
    let mut idx = 0usize;
    while idx < total {
        let gid = if meta_bits > 0 {
            let x = idx % width;
            let y = idx / width;
            let m = meta_img.as_deref().unwrap()[(y >> meta_bits) * meta_w + (x >> meta_bits)];
            (((m >> 8) & 0xFFFF) as usize).min(groups.len() - 1)
        } else {
            0
        };
        let sym = groups[gid][0].decode(br)?;
        if sym < 256 {
            let g = u32::from(sym);
            let r = u32::from(groups[gid][1].decode(br)?);
            let b = u32::from(groups[gid][2].decode(br)?);
            let a = u32::from(groups[gid][3].decode(br)?);
            let argb = (a << 24) | (r << 16) | (g << 8) | b;
            out[idx] = argb;
            if color_cache_bits > 0 {
                let h = (argb.wrapping_mul(0x1e35a7bd)) >> (32 - color_cache_bits);
                cache[h as usize] = argb;
            }
            idx += 1;
        } else if sym < 280 {
            let len = vp8l_lz77_prefix(sym - 256, br)?;
            let dsym = groups[gid][4].decode(br)?;
            let dcode = vp8l_lz77_prefix(dsym, br)?;
            let dist = if dcode <= 120 {
                let (xi, yi) = DIST_MAP[dcode - 1];
                let d = yi * (width as i32) + xi;
                d.max(1) as usize
            } else {
                dcode - 120
            };
            if dist == 0 || dist > idx {
                return Err("Invalid VP8L LZ77 back-reference distance".into());
            }
            for _ in 0..len {
                if idx >= total {
                    break;
                }
                let argb = out[idx - dist];
                out[idx] = argb;
                if color_cache_bits > 0 {
                    let h = (argb.wrapping_mul(0x1e35a7bd)) >> (32 - color_cache_bits);
                    cache[h as usize] = argb;
                }
                idx += 1;
            }
        } else {
            let cidx = usize::from(sym - 280);
            if cidx >= cache.len() {
                return Err("Invalid VP8L color cache index".into());
            }
            let argb = cache[cidx];
            out[idx] = argb;
            idx += 1;
        }
    }
    Ok(out)
}

enum Vp8lTransform {
    Predictor { bits: usize, data: LeasedU32, tw: usize },
    Color { bits: usize, data: LeasedU32, tw: usize },
    SubtractGreen,
    ColorIndexing { palette: LeasedU32, width_bits: usize, orig_w: usize },
}

fn add_argb(a: u32, b: u32) -> u32 {
    let aa = ((a >> 24) + (b >> 24)) & 0xFF;
    let rr = (((a >> 16) & 0xFF) + ((b >> 16) & 0xFF)) & 0xFF;
    let gg = (((a >> 8) & 0xFF) + ((b >> 8) & 0xFF)) & 0xFF;
    let bb = ((a & 0xFF) + (b & 0xFF)) & 0xFF;
    (aa << 24) | (rr << 16) | (gg << 8) | bb
}

fn avg2_argb(a: u32, b: u32) -> u32 {
    let mut out = 0u32;
    for sh in [0u32, 8, 16, 24] {
        let va = (a >> sh) & 0xFF;
        let vb = (b >> sh) & 0xFF;
        out |= ((va + vb) >> 1) << sh;
    }
    out
}

fn clamp_add_sub_full(a: u32, b: u32, c: u32) -> u32 {
    let mut out = 0u32;
    for sh in [0u32, 8, 16, 24] {
        let va = ((a >> sh) & 0xFF) as i32;
        let vb = ((b >> sh) & 0xFF) as i32;
        let vc = ((c >> sh) & 0xFF) as i32;
        out |= ((va + vb - vc).clamp(0, 255) as u32) << sh;
    }
    out
}

fn clamp_add_sub_half(a: u32, b: u32) -> u32 {
    let mut out = 0u32;
    for sh in [0u32, 8, 16, 24] {
        let va = ((a >> sh) & 0xFF) as i32;
        let vb = ((b >> sh) & 0xFF) as i32;
        out |= ((va + (va - vb) / 2).clamp(0, 255) as u32) << sh;
    }
    out
}

fn select_pred(l: u32, t: u32, tl: u32) -> u32 {
    let mut pl = 0i32;
    let mut pt = 0i32;
    for sh in [0u32, 8, 16, 24] {
        let vl = ((l >> sh) & 0xFF) as i32;
        let vt = ((t >> sh) & 0xFF) as i32;
        let vtl = ((tl >> sh) & 0xFF) as i32;
        let p = vl + vt - vtl;
        pl += (p - vl).abs();
        pt += (p - vt).abs();
    }
    if pl < pt { l } else { t }
}

pub fn decode_vp8l_chunk(chunk: &[u8], resident: usize) -> Result<FrameData, String> {
    if chunk.len() < 5 || chunk[0] != 0x2F {
        return Err("Invalid VP8L signature".into());
    }
    let mut br = Vp8lBits::new(&chunk[1..]);
    let orig_w = br.read_bits(14)? as usize + 1;
    let orig_h = br.read_bits(14)? as usize + 1;
    let has_alpha = br.read_bits(1)? != 0;
    let version = br.read_bits(3)?;
    if version != 0 {
        return Err(format!("Unsupported VP8L version {version}"));
    }

    let pixels = decode_vp8l_pixels(br, orig_w, orig_h, resident)?;
    vp8l_frame(pixels, orig_w, orig_h, has_alpha, resident)
}

// Compressed ALPH uses the same image stream, with dimensions supplied by VP8.
fn decode_vp8l_pixels(
    mut br: Vp8lBits<'_>,
    orig_w: usize,
    orig_h: usize,
    resident: usize,
) -> Result<LeasedU32, String> {
    let mut cur_w = orig_w;
    let mut transforms = Vec::new();
    while br.read_bits(1)? == 1 {
        let kind = br.read_bits(2)?;
        match kind {
            0 => {
                let bits = br.read_bits(3)? as usize + 2;
                let tw = cur_w.div_ceil(1 << bits);
                let th = orig_h.div_ceil(1 << bits);
                let tdata = vp8l_decode_image_stream(&mut br, tw, th, false, resident)?;
                transforms.push(Vp8lTransform::Predictor { bits, data: tdata, tw });
            }
            1 => {
                let bits = br.read_bits(3)? as usize + 2;
                let tw = cur_w.div_ceil(1 << bits);
                let th = orig_h.div_ceil(1 << bits);
                let tdata = vp8l_decode_image_stream(&mut br, tw, th, false, resident)?;
                transforms.push(Vp8lTransform::Color { bits, data: tdata, tw });
            }
            2 => transforms.push(Vp8lTransform::SubtractGreen),
            3 => {
                let pal_size = br.read_bits(8)? as usize + 1;
                let mut pal = vp8l_decode_image_stream(&mut br, pal_size, 1, false, resident)?;
                for i in 1..pal.len() {
                    pal[i] = add_argb(pal[i], pal[i - 1]);
                }
                let width_bits = if pal_size <= 2 {
                    3
                } else if pal_size <= 4 {
                    2
                } else if pal_size <= 16 {
                    1
                } else {
                    0
                };
                let saved_w = cur_w;
                cur_w = cur_w.div_ceil(1 << width_bits);
                transforms.push(Vp8lTransform::ColorIndexing {
                    palette: pal,
                    width_bits,
                    orig_w: saved_w,
                });
            }
            _ => unreachable!(),
        }
    }

    let mut pixels = vp8l_decode_image_stream(&mut br, cur_w, orig_h, true, resident)?;
    let mut w = cur_w;
    for tr in transforms.into_iter().rev() {
        match tr {
            Vp8lTransform::SubtractGreen => {
                for px in pixels.iter_mut() {
                    let g = (*px >> 8) & 0xFF;
                    let r = (((*px >> 16) & 0xFF) + g) & 0xFF;
                    let b = ((*px & 0xFF) + g) & 0xFF;
                    *px = (*px & 0xFF00_FF00) | (r << 16) | b;
                }
            }
            Vp8lTransform::Color { bits, data: td, tw } => {
                for y in 0..orig_h {
                    for x in 0..w {
                        let cte = td[(y >> bits) * tw + (x >> bits)];
                        let g_to_r = (cte & 0xFF) as i8 as i32;
                        let g_to_b = ((cte >> 8) & 0xFF) as i8 as i32;
                        let r_to_b = ((cte >> 16) & 0xFF) as i8 as i32;
                        let px = pixels[y * w + x];
                        let g = ((px >> 8) & 0xFF) as i8 as i32;
                        let mut r = ((px >> 16) & 0xFF) as i32;
                        let mut b = (px & 0xFF) as i32;
                        r = (r + ((g_to_r * g) >> 5)) & 0xFF;
                        b = (b + ((g_to_b * g) >> 5) + ((r_to_b * (r as i8 as i32)) >> 5)) & 0xFF;
                        pixels[y * w + x] = (px & 0xFF00_FF00) | ((r as u32) << 16) | (b as u32);
                    }
                }
            }
            Vp8lTransform::Predictor { bits, data: td, tw } => {
                if !pixels.is_empty() {
                    pixels[0] = add_argb(pixels[0], 0xFF00_0000);
                }
                for x in 1..w {
                    pixels[x] = add_argb(pixels[x], pixels[x - 1]);
                }
                for y in 1..orig_h {
                    pixels[y * w] = add_argb(pixels[y * w], pixels[(y - 1) * w]);
                    for x in 1..w {
                        let mode = ((td[(y >> bits) * tw + (x >> bits)] >> 8) & 0xFF) as u8;
                        let l = pixels[y * w + x - 1];
                        let t = pixels[(y - 1) * w + x];
                        let tl = pixels[(y - 1) * w + x - 1];
                        let tr = if x + 1 < w {
                            pixels[(y - 1) * w + x + 1]
                        } else {
                            pixels[y * w]
                        };
                        let pred = match mode {
                            0 => 0xFF00_0000,
                            1 => l,
                            2 => t,
                            3 => tr,
                            4 => tl,
                            5 => avg2_argb(avg2_argb(l, tr), t),
                            6 => avg2_argb(l, tl),
                            7 => avg2_argb(l, t),
                            8 => avg2_argb(tl, t),
                            9 => avg2_argb(t, tr),
                            10 => avg2_argb(avg2_argb(l, tl), avg2_argb(t, tr)),
                            11 => select_pred(l, t, tl),
                            12 => clamp_add_sub_full(l, t, tl),
                            13 => clamp_add_sub_half(avg2_argb(l, t), tl),
                            _ => 0xFF00_0000,
                        };
                        pixels[y * w + x] = add_argb(pixels[y * w + x], pred);
                    }
                }
            }
            Vp8lTransform::ColorIndexing { palette, width_bits, orig_w: next_w } => {
                let unpack_len = next_w
                    .checked_mul(orig_h)
                    .ok_or("VP8L color-indexing dimensions overflow")?;
                let mut unpacked = reserve_u32_buffer(unpack_len, resident)?;
                let step = 1usize << width_bits;
                let bits_per_idx = 8 >> width_bits;
                let mask = (1u32 << bits_per_idx) - 1;
                for y in 0..orig_h {
                    for x in 0..next_w {
                        let packed = pixels[y * w + (x >> width_bits)];
                        let g = (packed >> 8) & 0xFF;
                        let shift = (x & (step - 1)) * bits_per_idx;
                        let pidx = ((g >> shift) & mask) as usize;
                        unpacked[y * next_w + x] = palette.get(pidx).copied().unwrap_or(0);
                    }
                }
                pixels = unpacked;
                w = next_w;
            }
        }
    }

    Ok(pixels)
}

fn vp8l_frame(
    pixels: LeasedU32,
    orig_w: usize,
    orig_h: usize,
    has_alpha: bool,
    resident: usize,
) -> Result<FrameData, String> {
    let mut rgba16 = reserve_u16_buffer(orig_w * orig_h * 4, resident)?;
    for (i, &argb) in pixels.iter().take(orig_w * orig_h).enumerate() {
        let a = ((argb >> 24) & 0xFF) as u16;
        let r = ((argb >> 16) & 0xFF) as u16;
        let g = ((argb >> 8) & 0xFF) as u16;
        let b = (argb & 0xFF) as u16;
        rgba16[i * 4] = r * 257;
        rgba16[i * 4 + 1] = g * 257;
        rgba16[i * 4 + 2] = b * 257;
        rgba16[i * 4 + 3] = if has_alpha { a * 257 } else { 65_535 };
    }
    drop(pixels);
    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: "webp".to_owned(),
        codec: "vp8l".to_owned(),
        bit_depth: 8,
        channels: if has_alpha { 4 } else { 3 },
        has_alpha,
        ..Default::default()
    };
    FrameData::from_leased_rgba16(
        orig_w as u32,
        orig_h as u32,
        rgba16,
        8,
        has_alpha,
        ColorMetadata::default(),
        media,
        resident,
    )
}

fn apply_webp_alpha(
    chunk: &[u8],
    rgba: &mut [u16],
    width: usize,
    height: usize,
    resident: usize,
) -> Result<(), String> {
    let (&flags, payload) = chunk.split_first().ok_or("Empty WebP alpha chunk")?;
    if flags & 0xc0 != 0 || (flags >> 4) & 3 > 1 {
        return Err("Invalid WebP alpha flags".into());
    }
    let pixels = match flags & 3 {
        0 if payload.len() == width * height => None,
        0 => return Err("WebP alpha plane size mismatch".into()),
        1 => Some(decode_vp8l_pixels(Vp8lBits::new(payload), width, height, resident)?),
        _ => return Err("Unknown WebP alpha compression".into()),
    };
    let filter = (flags >> 2) & 3;
    for i in 0..width * height {
        let residual = match &pixels {
            Some(argb) => (argb[i] >> 8) as u8,
            None => payload[i],
        };
        let alpha = |j: usize| (rgba[j * 4 + 3] >> 8) as u8;
        let prediction = match filter {
            _ if i == 0 => 0,
            0 => 0,
            _ if i < width => alpha(i - 1),
            _ if i % width == 0 => alpha(i - width),
            1 => alpha(i - 1),
            2 => alpha(i - width),
            _ => (i16::from(alpha(i - 1)) + i16::from(alpha(i - width))
                - i16::from(alpha(i - width - 1))).clamp(0, 255) as u8,
        };
        rgba[i * 4 + 3] = u16::from(residual.wrapping_add(prediction)) * 257;
    }
    Ok(())
}

/// Decode a RIFF WebP still (`VP8L` lossless or `VP8 ` lossy keyframe).
pub fn decode_webp_bytes(data: &[u8], resident: usize) -> Result<FrameData, String> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        return Err("Invalid WebP RIFF header".into());
    }
    let mut alpha = None;
    let mut pos = 12usize;
    while pos + 8 <= data.len() {
        let fourcc = &data[pos..pos + 4];
        let clen = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]) as usize;
        pos += 8;
        if pos + clen > data.len() {
            return Err("Truncated WebP chunk".into());
        }
        let payload = &data[pos..pos + clen];
        pos += clen + (clen & 1);
        if fourcc == b"ALPH" && alpha.replace(payload).is_some() {
            return Err("Duplicate WebP alpha chunk".into());
        }
        if fourcc == b"VP8L" {
            return decode_vp8l_chunk(payload, resident);
        }
        if fourcc == b"VP8 " {
            let (w, h, y, u, v) = crate::preview_av_codecs::decode_vp8_keyframe(payload)?;
            let color = ColorMetadata {
                space: "bt601".to_owned(),
                transfer: "srgb".to_owned(),
                primaries: "bt709".to_owned(),
                matrix: "bt601".to_owned(),
                range: "limited".to_owned(),
                ..Default::default()
            };
            let mut rgba16 = crate::preview_media_io::yuv420p_to_rgba16_leased(
                &y, &u, &v, w, h, &color, resident,
            )?;
            drop((y, u, v));
            if let Some(chunk) = alpha {
                apply_webp_alpha(chunk, &mut rgba16, w, h, resident)?;
            }
            let media = MediaMetadata {
                kind: "image".to_owned(),
                container: "webp".to_owned(),
                codec: "vp8".to_owned(),
                bit_depth: 8,
                channels: if alpha.is_some() { 4 } else { 3 },
                has_alpha: alpha.is_some(),
                ..Default::default()
            };
            return FrameData::from_leased_rgba16(
                w as u32,
                h as u32,
                rgba16,
                8,
                alpha.is_some(),
                color,
                media,
                resident,
            );
        }
    }
    Err("WebP file contains no decodable VP8 or VP8L image chunk".into())
}
