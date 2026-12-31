//! Pure-Rust Apple Lossless (ALAC) encoder and decoder.
//!
//! Produces and decodes standard 24-byte `ALACSpecificConfig` magic cookies
//! and ISO BMFF `alac` access units (SCE, CPE, LFE, END elements) for 1..8
//! channels at 16-bit and 24-bit precision, supporting both compressed
//! adaptive Golomb-Rice/LPC frames and uncompressed lossless frames.

use super::{f32_to_i24, i24_to_f32, PcmTrack};
use crate::parse_budget::ParseBudget;

const ALAC_FRAME_LENGTH: u32 = 4096;
const ALAC_PB: u8 = 40;
const ALAC_MB: u8 = 10;
const ALAC_KB: u8 = 14;
const ALAC_MAX_RUN: u16 = 255;

const ID_SCE: u8 = 0;
const ID_CPE: u8 = 1;
const ID_LFE: u8 = 3;
const ID_END: u8 = 7;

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

    fn write(&mut self, value: u32, count: u8) {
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

    fn finish(mut self) -> Vec<u8> {
        if self.bits != 0 {
            self.cur <<= 8 - self.bits;
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
        self.bytes
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read(&mut self, count: u8) -> Result<u32, String> {
        if count == 0 {
            return Ok(0);
        }
        if self
            .bit_pos
            .checked_add(usize::from(count))
            .is_none_or(|end| end > self.data.len().saturating_mul(8))
        {
            return Err("ALAC bitstream truncated".into());
        }
        let mut out = 0u32;
        for _ in 0..count {
            let byte = self.data[self.bit_pos / 8];
            let bit = (byte >> (7 - (self.bit_pos % 8))) & 1;
            out = (out << 1) | u32::from(bit);
            self.bit_pos += 1;
        }
        Ok(out)
    }

    fn read_signed(&mut self, count: u8) -> Result<i32, String> {
        let v = self.read(count)?;
        if count == 0 || count >= 32 {
            return Ok(v as i32);
        }
        let sign = 1u32 << (count - 1);
        if (v & sign) != 0 {
            Ok((v | !((1u32 << count) - 1)) as i32)
        } else {
            Ok(v as i32)
        }
    }
}

#[inline]
fn sign_extend(val: i32, bits: u8) -> i32 {
    if bits >= 32 {
        return val;
    }
    let shift = 32 - u32::from(bits);
    (val << shift) >> shift
}

fn zero_run_k(history: u32, kb: u8) -> u8 {
    let log2_h = if history == 0 {
        0u32
    } else {
        31 - history.leading_zeros()
    };
    let k = (7u32 + ((history + 16) >> 6)).saturating_sub(log2_h);
    (k as u8).min(kb)
}

fn dyn_comp(residuals: &[i32], bw: &mut BitWriter, pb: u32, mb0: u32, kb: u8, sample_bits: u8) {
    let mut history = mb0;
    let mut sign_modifier: u32 = 0;
    let mut i = 0usize;
    let n = residuals.len();
    while i < n {
        let s = residuals[i];
        let u_full = if s >= 0 {
            (s as u32) << 1
        } else {
            (((-s) as u32) << 1) - 1
        };
        let u_code = u_full.saturating_sub(sign_modifier);
        sign_modifier = 0;

        let k = ((31u32.saturating_sub(((history >> 9) + 3).leading_zeros())) as u8).min(kb);
        let m = (1u32 << k) - 1;
        let q = if m == 0 { u_code } else { u_code / m };
        if q >= 9 {
            bw.write(0x1FF, 9);
            bw.write(u_code, sample_bits);
        } else {
            for _ in 0..q {
                bw.write(1, 1);
            }
            bw.write(0, 1);
            if k > 1 {
                let r = u_code - q * m;
                let extra = (1u32 << k) - m;
                if r < extra {
                    bw.write(r, k - 1);
                } else {
                    bw.write(r + extra, k);
                }
            }
        }

        if u_code > 0xFFFF {
            history = 0xFFFF;
        } else {
            history = history + pb * u_full - ((pb * history) >> 9);
        }
        i += 1;

        if history < 128 && i < n {
            let mut run = 0u32;
            while i < n && residuals[i] == 0 && run < 0xFFFF {
                run += 1;
                i += 1;
            }
            let zk = zero_run_k(history, kb);
            let zm = (1u32 << zk) - 1;
            let zq = if zm == 0 { run } else { run / zm };
            if zq >= 9 {
                bw.write(0x1FF, 9);
                bw.write(run, 16);
            } else {
                for _ in 0..zq {
                    bw.write(1, 1);
                }
                bw.write(0, 1);
                if zk > 1 {
                    let zr = run - zq * zm;
                    let extra = (1u32 << zk) - zm;
                    if zr < extra {
                        bw.write(zr, zk - 1);
                    } else {
                        bw.write(zr + extra, zk);
                    }
                }
            }
            if run < 0xFFFF {
                sign_modifier = 1;
            }
            history = 0;
        }
    }
}

fn dyn_decomp(
    br: &mut BitReader<'_>,
    count: usize,
    pb: u32,
    mb0: u32,
    kb: u8,
    sample_bits: u8,
) -> Result<Vec<i32>, String> {
    let mut out = Vec::new();
    let mut storage = ParseBudget::new(
        count
            .checked_mul(size_of::<i32>())
            .ok_or("ALAC residual size overflow")?,
    );
    let mut history = mb0;
    let mut sign_modifier: u32 = 0;
    let mut i = 0usize;
    while i < count {
        let k = ((31u32.saturating_sub(((history >> 9) + 3).leading_zeros())) as u8).min(kb);
        let coded = read_ag_value(br, k, sample_bits)?;
        let x = coded.wrapping_add(sign_modifier);
        sign_modifier = 0;
        let s = if (x & 1) == 0 {
            (x >> 1) as i32
        } else {
            -((x >> 1) as i32) - 1
        };
        storage.push(&mut out, sign_extend(s, sample_bits))?;

        if coded > 0xFFFF {
            history = 0xFFFF;
        } else {
            let next = u64::from(history) + u64::from(pb) * u64::from(x)
                - ((u64::from(pb) * u64::from(history)) >> 9);
            history = u32::try_from(next).map_err(|_| "ALAC prediction history overflow")?;
        }
        i += 1;

        if history < 128 && i < count {
            let zk = zero_run_k(history, kb);
            let run = read_ag_value(br, zk, 16)? as usize;
            if run > count - i {
                return Err("ALAC zero run exceeds channel length".into());
            }
            storage.reserve(&mut out, run)?;
            i += run;
            out.resize(i, 0);
            if run < 0xFFFF {
                sign_modifier = 1;
            }
            history = 0;
        }
    }
    Ok(out)
}

fn read_ag_value(br: &mut BitReader<'_>, k: u8, escape_bits: u8) -> Result<u32, String> {
    let mut q = 0u32;
    while q < 9 {
        if br.read(1)? == 0 {
            break;
        }
        q += 1;
    }
    if q >= 9 {
        return br.read(escape_bits);
    }
    if k <= 1 {
        return Ok(q);
    }
    let m = (1u32 << k) - 1;
    let extra = (1u32 << k) - m;
    let r = br.read(k - 1)?;
    let rem = if r < extra {
        r
    } else {
        ((r << 1) | br.read(1)?) - extra
    };
    Ok(q * m + rem)
}

/// Standard ALAC channel ordering elements for 1..=8 channels.
fn alac_elements(channels: usize) -> Result<Vec<(u8, Vec<usize>)>, String> {
    Ok(match channels {
        1 => vec![(ID_SCE, vec![0])],
        2 => vec![(ID_CPE, vec![0, 1])],
        3 => vec![(ID_SCE, vec![2]), (ID_CPE, vec![0, 1])],
        4 => vec![(ID_SCE, vec![2]), (ID_CPE, vec![0, 1]), (ID_SCE, vec![3])],
        5 => vec![
            (ID_SCE, vec![2]),
            (ID_CPE, vec![0, 1]),
            (ID_CPE, vec![3, 4]),
        ],
        6 => vec![
            (ID_SCE, vec![2]),
            (ID_CPE, vec![0, 1]),
            (ID_CPE, vec![4, 5]),
            (ID_LFE, vec![3]),
        ],
        7 => vec![
            (ID_SCE, vec![2]),
            (ID_CPE, vec![0, 1]),
            (ID_CPE, vec![4, 5]),
            (ID_SCE, vec![6]),
            (ID_LFE, vec![3]),
        ],
        8 => vec![
            (ID_SCE, vec![2]),
            (ID_CPE, vec![6, 7]),
            (ID_CPE, vec![0, 1]),
            (ID_CPE, vec![4, 5]),
            (ID_LFE, vec![3]),
        ],
        _ => return Err(format!("ALAC supports 1..=8 channels, got {channels}")),
    })
}

// Apple ALAC specification: signed two's-complement N-bit PCM sample range
// [-2^(N-1), 2^(N-1) - 1] for N in {16, 24, 32}.
fn f64_to_alac_i32(sample: f64, bit_depth: u8) -> i32 {
    if !sample.is_finite() {
        return 0;
    }
    let half = (1i64 << (bit_depth - 1)) as f64;
    let min = -(1i64 << (bit_depth - 1));
    let max = (1i64 << (bit_depth - 1)) - 1;
    ((sample * half).round() as i64).clamp(min, max) as i32
}

fn encode_element_compressed(
    tag: u8,
    instance: u8,
    ch_samples: &[&[i32]],
    frame_samples: u32,
    is_partial: bool,
    bit_depth: u8,
) -> Vec<u8> {
    // 16-bit uses bytes_shifted=0; 24-bit splits into top 16 + bottom 8
    // (bytes_shifted=1); 32-bit splits into top 16 + bottom 16 (bytes_shifted=2).
    let bytes_shifted: u8 = (bit_depth / 8).saturating_sub(2);
    let extra_bits: u8 = bytes_shifted * 8;
    let extra_mask: u32 = if extra_bits == 0 {
        0
    } else {
        (1u32 << extra_bits) - 1
    };
    let mut bw = BitWriter::new();
    bw.write(u32::from(tag), 3);
    bw.write(u32::from(instance), 4);
    bw.write(0, 12); // unused
    bw.write(u32::from(is_partial), 1);
    bw.write(u32::from(bytes_shifted), 2);
    bw.write(0, 1); // escapeFlag = 0 (compressed)
    if is_partial {
        bw.write(frame_samples, 32);
    }
    let ch_count = ch_samples.len();
    let n = frame_samples as usize;
    bw.write(0, 8); // mixBits = 0 (always present in compressed ALAC frames)
    bw.write(0, 8); // mixRes = 0
    let sample_bits: u8 = if ch_count == 2 { 17 } else { 16 };
    // Predictor headers: numActive = 31 (first-order delta predictor)
    // ALAC bitstreams always serialize `numActive` 16-bit coefficient slots.
    for _ in 0..ch_count {
        bw.write(0, 4); // mode = 0
        bw.write(4, 4); // denShift = 4
        bw.write(4, 3); // pbFactor = 4
        bw.write(31, 5); // numActive = 31 (first-order delta)
        for _ in 0..31 {
            bw.write(0, 16);
        }
    }
    if extra_bits > 0 {
        for i in 0..n {
            for ch in ch_samples {
                bw.write((ch[i] as u32) & extra_mask, extra_bits);
            }
        }
    }
    // Write top 16-bit delta residuals per channel with adaptive Golomb-Rice
    let pb = (u32::from(ALAC_PB) * 4) / 4;
    let mb0 = u32::from(ALAC_MB);
    for ch in ch_samples {
        let mut residuals = Vec::with_capacity(n);
        let mut prev = 0i32;
        for (idx, &s) in ch.iter().enumerate() {
            let hi = s >> extra_bits;
            let delta = if idx == 0 {
                hi
            } else {
                sign_extend(hi.wrapping_sub(prev), sample_bits)
            };
            residuals.push(delta);
            prev = hi;
        }
        dyn_comp(&residuals, &mut bw, pb, mb0, ALAC_KB, sample_bits);
    }
    bw.finish()
}

fn encode_element_uncompressed(
    tag: u8,
    instance: u8,
    ch_samples: &[&[i32]],
    frame_samples: u32,
    is_partial: bool,
    bit_depth: u8,
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write(u32::from(tag), 3);
    bw.write(u32::from(instance), 4);
    bw.write(0, 12); // unused
    bw.write(u32::from(is_partial), 1);
    bw.write(0, 2); // bytes_shifted = 0
    bw.write(1, 1); // escapeFlag = 1 (uncompressed)
    if is_partial {
        bw.write(frame_samples, 32);
    }
    let mask = if bit_depth >= 32 {
        u32::MAX
    } else {
        (1u32 << bit_depth) - 1
    };
    let n = frame_samples as usize;
    for i in 0..n {
        for ch in ch_samples {
            bw.write((ch[i] as u32) & mask, bit_depth);
        }
    }
    bw.finish()
}

fn encode_alac_frame_interleaved_i32(
    elements: &[(u8, Vec<usize>)],
    channels: usize,
    samples: &[i32],
    count: usize,
    bit_depth: u8,
) -> Vec<u8> {
    let is_partial = count != ALAC_FRAME_LENGTH as usize;
    let mut ch_bufs = vec![Vec::with_capacity(count); channels];
    for i in 0..count {
        let base = i * channels;
        for c in 0..channels {
            ch_bufs[c].push(samples[base + c]);
        }
    }
    let mut pkt = BitWriter::new();
    let mut sce_idx = 0u8;
    let mut cpe_idx = 0u8;
    let mut lfe_idx = 0u8;
    for (tag, ch_indices) in elements {
        let instance = match *tag {
            ID_SCE => {
                let v = sce_idx;
                sce_idx += 1;
                v
            }
            ID_CPE => {
                let v = cpe_idx;
                cpe_idx += 1;
                v
            }
            ID_LFE => {
                let v = lfe_idx;
                lfe_idx += 1;
                v
            }
            _ => 0,
        };
        let refs: Vec<&[i32]> = ch_indices
            .iter()
            .map(|&idx| ch_bufs[idx].as_slice())
            .collect();
        let comp = encode_element_compressed(
            *tag,
            instance,
            &refs,
            count as u32,
            is_partial,
            bit_depth,
        );
        let raw = encode_element_uncompressed(
            *tag,
            instance,
            &refs,
            count as u32,
            is_partial,
            bit_depth,
        );
        let use_comp = comp.len() < raw.len();
        write_element_into(
            &mut pkt,
            *tag,
            instance,
            &refs,
            count as u32,
            is_partial,
            use_comp,
            bit_depth,
        );
    }
    pkt.write(u32::from(ID_END), 3);
    pkt.finish()
}

fn encode_alac_frame_interleaved(
    elements: &[(u8, Vec<usize>)],
    channels: usize,
    samples: &[f32],
    count: usize,
) -> Vec<u8> {
    let mut quantized = Vec::with_capacity(count * channels);
    for &s in &samples[..count * channels] {
        quantized.push(f32_to_i24(s));
    }
    encode_alac_frame_interleaved_i32(elements, channels, &quantized, count, 24)
}

/// Build a 24-byte `ALACSpecificConfig` magic cookie with an explicit bit depth (16, 24, or 32).
pub fn build_alac_magic_cookie_with_depth(
    sample_rate: u32,
    channels: usize,
    bit_depth: u8,
    max_frame_bytes: u32,
    avg_bitrate: u32,
) -> Vec<u8> {
    let mut cookie = Vec::with_capacity(24);
    cookie.extend_from_slice(&ALAC_FRAME_LENGTH.to_be_bytes());
    cookie.push(0); // compatibleVersion
    cookie.push(bit_depth);
    cookie.push(ALAC_PB);
    cookie.push(ALAC_MB);
    cookie.push(ALAC_KB);
    cookie.push(channels as u8);
    cookie.extend_from_slice(&ALAC_MAX_RUN.to_be_bytes());
    cookie.extend_from_slice(&max_frame_bytes.to_be_bytes());
    cookie.extend_from_slice(&avg_bitrate.to_be_bytes());
    cookie.extend_from_slice(&sample_rate.to_be_bytes());
    cookie
}

/// Build a 24-byte `ALACSpecificConfig` magic cookie (24-bit).
pub fn build_alac_magic_cookie(
    sample_rate: u32,
    channels: usize,
    max_frame_bytes: u32,
    avg_bitrate: u32,
) -> Vec<u8> {
    build_alac_magic_cookie_with_depth(sample_rate, channels, 24, max_frame_bytes, avg_bitrate)
}

/// Streaming ALAC encoder that encodes bounded 4096-frame chunks directly into
/// packets without retaining full-track PCM or full packet arrays in memory.
/// Supports 16-, 24-, and 32-bit lossless encoding directly from `f64` or `f32`.
pub struct AlacStreamEncoder {
    sample_rate: u32,
    channels: usize,
    bit_depth: u8,
    elements: Vec<(u8, Vec<usize>)>,
    pending: Vec<i32>,
}

impl AlacStreamEncoder {
    pub fn new(sample_rate: u32, channels: usize) -> Result<Self, String> {
        Self::new_with_bit_depth(sample_rate, channels, 24)
    }

    pub fn new_with_bit_depth(
        sample_rate: u32,
        channels: usize,
        bit_depth: u8,
    ) -> Result<Self, String> {
        if sample_rate == 0 {
            return Err("ALAC sample rate must be positive".into());
        }
        if !matches!(bit_depth, 16 | 24 | 32) {
            return Err(format!("ALAC supports 16, 24, or 32-bit samples, got {bit_depth}"));
        }
        let elements = alac_elements(channels)?;
        Ok(Self {
            sample_rate,
            channels,
            bit_depth,
            elements,
            pending: Vec::with_capacity(ALAC_FRAME_LENGTH as usize * channels),
        })
    }

    pub fn bit_depth(&self) -> u8 {
        self.bit_depth
    }

    /// Conservative streaming `ALACSpecificConfig` magic cookie valid for any
    /// 4096-sample ALAC stream with this bit depth, channel count, and sample rate.
    pub fn magic_cookie(&self) -> Vec<u8> {
        let bytes_per_sample = u32::from(self.bit_depth / 8);
        let worst_case_bytes = ALAC_FRAME_LENGTH
            .saturating_mul(self.channels as u32)
            .saturating_mul(bytes_per_sample)
            .saturating_add(64);
        build_alac_magic_cookie_with_depth(
            self.sample_rate,
            self.channels,
            self.bit_depth,
            worst_case_bytes,
            0,
        )
    }

    fn drain_complete_frames(&mut self) -> Vec<(Vec<u8>, u32)> {
        let frame_samples = ALAC_FRAME_LENGTH as usize * self.channels;
        let mut out = Vec::new();
        let mut consumed = 0usize;
        while self.pending.len().saturating_sub(consumed) >= frame_samples {
            let pkt = encode_alac_frame_interleaved_i32(
                &self.elements,
                self.channels,
                &self.pending[consumed..consumed + frame_samples],
                ALAC_FRAME_LENGTH as usize,
                self.bit_depth,
            );
            out.push((pkt, ALAC_FRAME_LENGTH));
            consumed += frame_samples;
        }
        if consumed > 0 {
            self.pending.drain(..consumed);
        }
        out
    }

    /// Push interleaved f64 samples at full precision and emit every completed 4096-frame packet.
    pub fn push_f64(&mut self, interleaved: &[f64]) -> Result<Vec<(Vec<u8>, u32)>, String> {
        if interleaved.len() % self.channels != 0 {
            return Err("ALAC interleaved chunk is not aligned to channel count".into());
        }
        self.pending.reserve(interleaved.len());
        for &s in interleaved {
            self.pending.push(f64_to_alac_i32(s, self.bit_depth));
        }
        Ok(self.drain_complete_frames())
    }

    /// Push interleaved f32 samples and emit every completed 4096-frame packet.
    pub fn push_f32(&mut self, interleaved: &[f32]) -> Result<Vec<(Vec<u8>, u32)>, String> {
        if interleaved.len() % self.channels != 0 {
            return Err("ALAC interleaved chunk is not aligned to channel count".into());
        }
        self.pending.reserve(interleaved.len());
        if self.bit_depth == 24 {
            for &s in interleaved {
                self.pending.push(f32_to_i24(s));
            }
        } else {
            for &s in interleaved {
                self.pending.push(f64_to_alac_i32(f64::from(s), self.bit_depth));
            }
        }
        Ok(self.drain_complete_frames())
    }

    /// Flush any final partial frame (< 4096 samples) as an ALAC packet.
    pub fn finish(&mut self) -> Result<Option<(Vec<u8>, u32)>, String> {
        let rem_frames = self.pending.len() / self.channels;
        if rem_frames == 0 {
            self.pending.clear();
            return Ok(None);
        }
        let pkt = encode_alac_frame_interleaved_i32(
            &self.elements,
            self.channels,
            &self.pending[..rem_frames * self.channels],
            rem_frames,
            self.bit_depth,
        );
        self.pending.clear();
        Ok(Some((pkt, rem_frames as u32)))
    }
}

/// Encode a `PcmTrack` into `(24-byte ALACSpecificConfig, Vec<(alac_packet, frame_samples)>)`.
pub fn encode_alac_packets(track: &PcmTrack) -> Result<(Vec<u8>, Vec<(Vec<u8>, u32)>), String> {
    if track.frames() == 0 || track.channels == 0 {
        return Err("ALAC track has no audio frames".into());
    }
    let elements = alac_elements(track.channels)?;
    let total_frames = track.frames();
    let channels = track.channels;

    let mut packets = Vec::with_capacity(total_frames.div_ceil(ALAC_FRAME_LENGTH as usize));
    let mut max_frame_bytes = 0u32;
    let mut total_bytes = 0u64;
    let mut pos = 0usize;

    while pos < total_frames {
        let count = (ALAC_FRAME_LENGTH as usize).min(total_frames - pos);
        let bytes = encode_alac_frame_interleaved(
            &elements,
            channels,
            &track.samples[pos * channels..(pos + count) * channels],
            count,
        );
        max_frame_bytes = max_frame_bytes.max(bytes.len() as u32);
        total_bytes += bytes.len() as u64;
        packets.push((bytes, count as u32));
        pos += count;
    }

    let dur_secs = (total_frames as f64 / f64::from(track.sample_rate)).max(1e-6);
    let avg_bitrate = ((total_bytes as f64 * 8.0) / dur_secs).min(f64::from(u32::MAX)) as u32;
    let cookie = build_alac_magic_cookie(track.sample_rate, channels, max_frame_bytes, avg_bitrate);

    Ok((cookie, packets))
}

fn write_element_into(
    bw: &mut BitWriter,
    tag: u8,
    instance: u8,
    ch_samples: &[&[i32]],
    frame_samples: u32,
    is_partial: bool,
    compressed: bool,
    bit_depth: u8,
) {
    bw.write(u32::from(tag), 3);
    bw.write(u32::from(instance), 4);
    bw.write(0, 12);
    bw.write(u32::from(is_partial), 1);
    if !compressed {
        bw.write(0, 2); // bytes_shifted = 0
        bw.write(1, 1); // escapeFlag = 1
        if is_partial {
            bw.write(frame_samples, 32);
        }
        let mask = if bit_depth >= 32 {
            u32::MAX
        } else {
            (1u32 << bit_depth) - 1
        };
        let n = frame_samples as usize;
        for i in 0..n {
            for ch in ch_samples {
                bw.write((ch[i] as u32) & mask, bit_depth);
            }
        }
        return;
    }
    let bytes_shifted: u8 = (bit_depth / 8).saturating_sub(2);
    let extra_bits: u8 = bytes_shifted * 8;
    let extra_mask: u32 = if extra_bits == 0 {
        0
    } else {
        (1u32 << extra_bits) - 1
    };
    bw.write(u32::from(bytes_shifted), 2);
    bw.write(0, 1); // escapeFlag = 0
    if is_partial {
        bw.write(frame_samples, 32);
    }
    let ch_count = ch_samples.len();
    let n = frame_samples as usize;
    bw.write(0, 8);
    bw.write(0, 8);
    let sample_bits: u8 = if ch_count == 2 { 17 } else { 16 };
    for _ in 0..ch_count {
        bw.write(0, 4); // mode = 0
        bw.write(4, 4); // denShift = 4
        bw.write(4, 3); // pbFactor = 4
        bw.write(31, 5); // numActive = 31 (delta predictor)
        for _ in 0..31 {
            bw.write(0, 16);
        }
    }
    if extra_bits > 0 {
        for i in 0..n {
            for ch in ch_samples {
                bw.write((ch[i] as u32) & extra_mask, extra_bits);
            }
        }
    }
    let pb = u32::from(ALAC_PB);
    let mb0 = u32::from(ALAC_MB);
    for ch in ch_samples {
        let mut residuals = Vec::with_capacity(n);
        let mut prev = 0i32;
        for (idx, &s) in ch.iter().enumerate() {
            let hi = s >> extra_bits;
            let delta = if idx == 0 {
                hi
            } else {
                sign_extend(hi.wrapping_sub(prev), sample_bits)
            };
            residuals.push(delta);
            prev = hi;
        }
        dyn_comp(&residuals, bw, pb, mb0, ALAC_KB, sample_bits);
    }
}

/// First-order cumulative pass shared by the order-31 special case and the
/// first pass of prediction type 15.
fn first_order_pass(samples: &mut [i32], sample_bits: u8) {
    for i in 1..samples.len() {
        samples[i] = sign_extend(samples[i - 1].wrapping_add(samples[i]), sample_bits);
    }
}

/// Reconstruct predicted channel samples from ALAC residuals (`unpc_block`).
fn unpc_block(out: &mut [i32], coefs: &[i16], num_active: usize, den_shift: u8, sample_bits: u8) {
    let n = out.len();
    if n == 0 || num_active == 0 {
        return;
    }
    if num_active == 31 {
        first_order_pass(out, sample_bits);
        return;
    }
    let active = num_active.min(coefs.len());
    let warm = active.min(n - 1);
    first_order_pass(&mut out[..=warm], sample_bits);
    let mut c = coefs[..active].to_vec();
    let den_half = if den_shift > 0 {
        1i64 << (den_shift - 1)
    } else {
        0
    };
    for i in (warm + 1)..n {
        let base = out[i - active - 1];
        let mut sum = den_half;
        for j in 0..active {
            sum += (i64::from(out[i - 1 - j]) - i64::from(base)) * i64::from(c[j]);
        }
        let pred = (sum >> den_shift) as i32;
        let mut err = i64::from(out[i]);
        out[i] = sign_extend(pred.wrapping_add(base).wrapping_add(out[i]), sample_bits);
        if err > 0 {
            for j in (0..active).rev() {
                let d = i64::from(base) - i64::from(out[i - 1 - j]);
                let sgn = d.signum();
                c[j] = c[j].wrapping_sub(sgn as i16);
                err -= ((d * sgn) >> den_shift) * (active - j) as i64;
                if err <= 0 {
                    break;
                }
            }
        } else if err < 0 {
            for j in (0..active).rev() {
                let d = i64::from(base) - i64::from(out[i - 1 - j]);
                let sgn = d.signum();
                c[j] = c[j].wrapping_add(sgn as i16);
                err -= ((d * -sgn) >> den_shift) * (active - j) as i64;
                if err >= 0 {
                    break;
                }
            }
        }
    }
}

/// Streaming ALAC packet decoder that decodes one compressed packet at a time
/// directly into a caller-supplied PCM buffer without retaining the full
/// compressed packet list in RAM.
pub struct AlacStreamDecoder {
    frame_length: usize,
    max_frame_bytes: usize,
    bit_depth: u8,
    pb_cfg: u32,
    mb_cfg: u32,
    kb_cfg: u8,
    channels: usize,
    sample_rate: u32,
    layout: Vec<(u8, Vec<usize>)>,
    scale: f64,
}

impl AlacStreamDecoder {
    pub fn new(magic_cookie: &[u8]) -> Result<Self, String> {
        let cfg = if magic_cookie.len() >= 28 && magic_cookie[0..4] == [0, 0, 0, 0] {
            &magic_cookie[4..28]
        } else if magic_cookie.len() >= 24 {
            &magic_cookie[..24]
        } else {
            return Err("ALAC magic cookie is truncated".into());
        };
        let frame_length = u32::from_be_bytes([cfg[0], cfg[1], cfg[2], cfg[3]]) as usize;
        let bit_depth = cfg[5];
        let pb_cfg = u32::from(cfg[6]);
        let mb_cfg = u32::from(cfg[7]);
        let kb_cfg = cfg[8];
        let channels = usize::from(cfg[9]);
        let max_frame_bytes = u32::from_be_bytes([cfg[12], cfg[13], cfg[14], cfg[15]]) as usize;
        let sample_rate = u32::from_be_bytes([cfg[20], cfg[21], cfg[22], cfg[23]]);

        if frame_length == 0 || channels == 0 || channels > 8 || sample_rate == 0 {
            return Err("Invalid ALACSpecificConfig parameters".into());
        }
        if !matches!(bit_depth, 16 | 24 | 32) {
            return Err(format!("Unsupported ALAC bit depth {bit_depth}"));
        }
        let layout = alac_elements(channels)?;
        let scale = (1u64 << (bit_depth - 1)) as f64;
        Ok(Self {
            frame_length,
            max_frame_bytes,
            bit_depth,
            pb_cfg,
            mb_cfg,
            kb_cfg,
            channels,
            sample_rate,
            layout,
            scale,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn bit_depth(&self) -> u8 {
        self.bit_depth
    }

    pub fn decode_packet(&self, pkt: &[u8], samples: &mut Vec<f32>) -> Result<(), String> {
        self.decode_packet_with_limit(pkt, samples, None)
            .map(|_| ())
    }

    /// Decode one ALAC packet directly into `f64` samples without downcasting
    /// through `f32`, preserving full 16-, 24-, and 32-bit integer precision.
    pub fn decode_packet_f64(&self, pkt: &[u8], samples: &mut Vec<f64>) -> Result<(), String> {
        self.decode_packet_f64_with_limit(pkt, samples, None)
            .map(|_| ())
    }

    /// A nonzero cookie maximum applies to each compressed access unit.
    /// Container readers can check it before fetching the payload.
    pub fn check_packet_length(&self, len: usize) -> Result<(), String> {
        if len == 0 {
            return Err("Empty ALAC packet".into());
        }
        if self.max_frame_bytes != 0 && len > self.max_frame_bytes {
            return Err("ALAC packet exceeds the configuration's maximum frame size".into());
        }
        Ok(())
    }

    fn decode_packet_channels(
        &self,
        pkt: &[u8],
        existing_len: usize,
        existing_cap: usize,
        sample_size: usize,
        limit: Option<u64>,
    ) -> Result<(Vec<Vec<i32>>, usize, usize), String> {
        self.check_packet_length(pkt.len())?;
        let mut br = BitReader::new(pkt);
        let mut budget = ParseBudget::system().limited_to(limit);
        let initial = budget.remaining();
        budget.claim(pkt.len())?;
        budget.claim(
            existing_cap
                .checked_mul(sample_size)
                .ok_or("ALAC sample buffer size overflow")?,
        )?;
        let mut elem_outputs: Vec<Vec<Vec<i32>>> = Vec::new();
        let mut pkt_frames = 0usize;

        loop {
            let tag = br.read(3)? as u8;
            if tag == ID_END {
                break;
            }
            if tag == 6 {
                let mut count = br.read(4)? as usize;
                if count == 15 {
                    count = 14 + br.read(8)? as usize;
                }
                for _ in 0..count {
                    br.read(8)?;
                }
                continue;
            }
            let ch_count = match tag {
                ID_SCE | ID_LFE => 1usize,
                ID_CPE => 2usize,
                _ => return Err(format!("Unsupported ALAC element tag {tag}")),
            };
            let element_index = elem_outputs.len();
            if self.layout.get(element_index).map(|entry| entry.0) != Some(tag) {
                return Err("ALAC packet element does not match channel layout".into());
            }
            let _instance = br.read(4)?;
            let _unused = br.read(12)?;
            let has_size = br.read(1)? != 0;
            let bytes_shifted = br.read(2)? as u8;
            let escape_flag = br.read(1)? != 0;
            let n = if has_size {
                br.read(32)? as usize
            } else {
                self.frame_length
            };
            if n == 0 || n > self.frame_length {
                return Err("Invalid ALAC frame sample count".into());
            }
            if pkt_frames != 0 && pkt_frames != n {
                return Err("ALAC packet elements have inconsistent frame lengths".into());
            }
            if pkt_frames == 0 {
                let count = n
                    .checked_mul(self.channels)
                    .ok_or("ALAC decoded frame size overflow")?;
                let end = existing_len
                    .checked_add(count)
                    .ok_or("ALAC sample count overflow")?;
                // The same channel buffers hold residuals and reconstructed
                // samples. Shifted low bits are read directly from the packet.
                budget.claim_items::<i32>(count)?;
                budget.claim(
                    end.saturating_sub(existing_cap)
                        .checked_mul(sample_size)
                        .ok_or("ALAC sample growth overflow")?,
                )?;
                pkt_frames = n;
            }
            let extra_bits = bytes_shifted * 8;
            let chan_bits = i32::from(self.bit_depth) - i32::from(extra_bits)
                + if escape_flag { 0 } else { ch_count as i32 - 1 };
            if !(1..=32).contains(&chan_bits)
                || bytes_shifted == 3
                || (escape_flag && bytes_shifted != 0)
            {
                return Err(format!(
                    "Unsupported ALAC per-channel width {chan_bits} bits"
                ));
            }
            let chan_bits = chan_bits as u8;
            let decoded_ch: Vec<Vec<i32>> = if escape_flag {
                let bits = n
                    .checked_mul(ch_count)
                    .and_then(|v| v.checked_mul(self.bit_depth as usize))
                    .ok_or("ALAC raw packet size overflow")?;
                if bits > pkt.len().saturating_mul(8).saturating_sub(br.bit_pos) {
                    return Err("Truncated ALAC raw samples".into());
                }
                let mut chs = vec![Vec::new(); ch_count];
                for ch in &mut chs {
                    ch.try_reserve_exact(n)
                        .map_err(|_| "ALAC channel allocation failed")?;
                }
                for _ in 0..n {
                    for ch in &mut chs {
                        ch.push(br.read_signed(self.bit_depth)?);
                    }
                }
                chs
            } else {
                let mix_bits = br.read(8)? as u8;
                let mix_res = br.read(8)?;
                if ch_count == 2 && mix_res != 0 && mix_bits > 31 {
                    return Err("ALAC stereo decorr shift exceeds the sample width".into());
                }
                let mut pred_cfg = Vec::with_capacity(ch_count);
                for _ in 0..ch_count {
                    let mode = br.read(4)?;
                    let den_shift = br.read(4)? as u8;
                    let pb_factor = br.read(3)? as u32;
                    let num_active = br.read(5)? as usize;
                    if num_active >= self.frame_length || den_shift == 0 {
                        return Err("Invalid ALAC predictor configuration".into());
                    }
                    let mut coefs = vec![0i16; num_active];
                    for idx in 0..num_active {
                        coefs[idx] = br.read_signed(16)? as i16;
                    }
                    pred_cfg.push((mode, den_shift, pb_factor, num_active, coefs));
                }
                let mut extras = BitReader {
                    data: pkt,
                    bit_pos: br.bit_pos,
                };
                let shifted_bits = n
                    .checked_mul(ch_count)
                    .and_then(|v| v.checked_mul(extra_bits as usize))
                    .ok_or("ALAC low-bit count overflow")?;
                br.bit_pos = br
                    .bit_pos
                    .checked_add(shifted_bits)
                    .ok_or("ALAC packet bit overflow")?;
                // One coded residual can be followed by at most a 16-bit
                // run of zeros. Do not trust a cookie to prove samples exist.
                let minimum_bits = n.div_ceil(1 + u16::MAX as usize) * ch_count;
                if minimum_bits > pkt.len().saturating_mul(8).saturating_sub(br.bit_pos) {
                    return Err("Truncated ALAC residual data".into());
                }
                let mut chs = Vec::with_capacity(ch_count);
                for c in 0..ch_count {
                    let (mode, den_shift, pb_factor, num_active, ref coefs) = pred_cfg[c];
                    let pb = (self.pb_cfg * pb_factor) / 4;
                    let mut residuals =
                        dyn_decomp(&mut br, n, pb, self.mb_cfg, self.kb_cfg, chan_bits)?;
                    if mode == 15 {
                        first_order_pass(&mut residuals, chan_bits);
                    }
                    unpc_block(&mut residuals, coefs, num_active, den_shift, chan_bits);
                    chs.push(residuals);
                }
                if ch_count == 2 && mix_res != 0 {
                    let weight = mix_res as i32;
                    for i in 0..n {
                        let u = chs[0][i];
                        let v = chs[1][i];
                        let r = u.wrapping_sub(v.wrapping_mul(weight) >> mix_bits);
                        let l = r.wrapping_add(v);
                        chs[0][i] = l;
                        chs[1][i] = r;
                    }
                }
                if extra_bits > 0 {
                    for i in 0..n {
                        for ch in &mut chs {
                            ch[i] = (ch[i] << extra_bits) | extras.read(extra_bits)? as i32;
                        }
                    }
                }
                chs
            };
            elem_outputs.push(decoded_ch);
        }

        if elem_outputs.len() != self.layout.len() {
            return Err("ALAC packet element count does not match channel layout".into());
        }
        let mut frame_chs = vec![Vec::new(); self.channels];
        for ((_, indices), decoded) in self.layout.iter().zip(elem_outputs.into_iter()) {
            for (&dst_ch, data) in indices.iter().zip(decoded.into_iter()) {
                frame_chs[dst_ch] = data;
            }
        }
        Ok((frame_chs, pkt_frames, initial - budget.remaining()))
    }

    /// Return the working bytes for the packet, retained PCM and channel data.
    /// The caller's operation ceiling can only tighten the system allowance.
    pub fn decode_packet_with_limit(
        &self,
        pkt: &[u8],
        samples: &mut Vec<f32>,
        limit: Option<u64>,
    ) -> Result<usize, String> {
        let (frame_chs, pkt_frames, used) = self.decode_packet_channels(
            pkt,
            samples.len(),
            samples.capacity(),
            size_of::<f32>(),
            limit,
        )?;
        samples
            .try_reserve_exact(pkt_frames * self.channels)
            .map_err(|_| "ALAC output allocation failed".to_string())?;
        for i in 0..pkt_frames {
            for c in 0..self.channels {
                let s = if self.bit_depth == 24 {
                    i24_to_f32(frame_chs[c][i])
                } else {
                    (f64::from(frame_chs[c][i]) / self.scale) as f32
                };
                samples.push(s);
            }
        }
        Ok(used)
    }

    /// Decode directly into `f64` with bounded memory accounting.
    pub fn decode_packet_f64_with_limit(
        &self,
        pkt: &[u8],
        samples: &mut Vec<f64>,
        limit: Option<u64>,
    ) -> Result<usize, String> {
        let (frame_chs, pkt_frames, used) = self.decode_packet_channels(
            pkt,
            samples.len(),
            samples.capacity(),
            size_of::<f64>(),
            limit,
        )?;
        samples
            .try_reserve_exact(pkt_frames * self.channels)
            .map_err(|_| "ALAC output allocation failed".to_string())?;
        for i in 0..pkt_frames {
            for c in 0..self.channels {
                samples.push(f64::from(frame_chs[c][i]) / self.scale);
            }
        }
        Ok(used)
    }
}

/// Decode Apple Lossless packets given the 24-byte `ALACSpecificConfig` (or
/// 28-byte version/flags-prefixed `alac` atom payload).
pub fn decode_alac_packets(magic_cookie: &[u8], packets: &[Vec<u8>]) -> Result<PcmTrack, String> {
    let decoder = AlacStreamDecoder::new(magic_cookie)?;
    let mut samples = Vec::new();
    for pkt in packets {
        decoder.decode_packet(pkt, &mut samples)?;
    }

    if samples.is_empty() {
        return Err("ALAC track decoded zero frames".into());
    }
    Ok(PcmTrack::new(
        decoder.sample_rate(),
        decoder.channels(),
        samples,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alac_roundtrip_is_lossless_across_mono_stereo_and_surround() {
        let rate = 48_000u32;
        for channels in [1usize, 2, 6] {
            let frames = 4500usize;
            let samples: Vec<f32> = (0..frames)
                .flat_map(|i| {
                    let t = i as f64 / f64::from(rate);
                    (0..channels).map(move |c| {
                        let f = 300.0 * (c as f64 + 1.0);
                        (2.0 * std::f64::consts::PI * f * t).sin() as f32 * 0.45
                    })
                })
                .collect();
            let src = PcmTrack::new(rate, channels, samples);
            let (cookie, packets) = encode_alac_packets(&src).unwrap();
            assert_eq!(cookie.len(), 24);
            let raw_packets: Vec<Vec<u8>> = packets.into_iter().map(|(p, _)| p).collect();
            let decoded = decode_alac_packets(&cookie, &raw_packets).unwrap();
            assert_eq!(decoded.sample_rate, rate);
            assert_eq!(decoded.channels, channels);
            assert_eq!(decoded.frames(), frames);
            for (a, b) in src.samples.iter().zip(&decoded.samples) {
                assert!((a - b).abs() < 1e-6, "ALAC 24-bit mismatch {a} vs {b}");
            }
        }
    }

    #[test]
    fn alac_stream_encoder_and_decoder_roundtrip_across_chunk_boundaries() {
        let rate = 48_000u32;
        let channels = 2usize;
        let frames = 9000usize;
        let samples: Vec<f32> = (0..frames)
            .flat_map(|i| {
                let t = i as f64 / f64::from(rate);
                [
                    (2.0 * std::f64::consts::PI * 440.0 * t).sin() as f32 * 0.4,
                    (2.0 * std::f64::consts::PI * 880.0 * t).sin() as f32 * 0.3,
                ]
            })
            .collect();
        let mut enc = AlacStreamEncoder::new(rate, channels).unwrap();
        let cookie = enc.magic_cookie();
        assert_eq!(cookie.len(), 24);
        let dec = AlacStreamDecoder::new(&cookie).unwrap();
        let mut decoded = Vec::new();
        // Push uneven 1300-frame chunks to exercise cross-frame buffering.
        for chunk in samples.chunks(1300 * channels) {
            for (pkt, _dur) in enc.push_f32(chunk).unwrap() {
                dec.decode_packet(&pkt, &mut decoded).unwrap();
            }
        }
        if let Some((pkt, _dur)) = enc.finish().unwrap() {
            dec.decode_packet(&pkt, &mut decoded).unwrap();
        }
        assert_eq!(decoded.len(), samples.len());
        for (a, b) in samples.iter().zip(&decoded) {
            assert!((a - b).abs() < 1e-6, "streaming ALAC mismatch {a} vs {b}");
        }
    }

    #[test]
    fn alac_cookie_does_not_drive_allocation_or_limit_a_valid_partial_packet() {
        let mut enc = AlacStreamEncoder::new(48_000, 1).unwrap();
        let mut cookie = enc.magic_cookie();
        cookie[..4].copy_from_slice(&0u32.to_be_bytes());
        assert!(AlacStreamDecoder::new(&cookie).is_err());
        cookie[..4].copy_from_slice(&u32::MAX.to_be_bytes());
        let dec = AlacStreamDecoder::new(&cookie).unwrap();
        let mut samples = Vec::new();
        // A full-size uncompressed element claiming 2^32 - 1 frames, with no PCM.
        assert!(dec.decode_packet(&[0, 0, 2], &mut samples).is_err());
        assert_eq!(samples.capacity(), 0);
        let source = [-1.0, -0.75, 0.75, 8_388_607.0 / 8_388_608.0];
        enc.push_f32(&source).unwrap();
        let (pkt, _) = enc.finish().unwrap().unwrap();
        assert!(dec
            .decode_packet_with_limit(&pkt, &mut samples, Some(pkt.len() as u64))
            .is_err());
        assert_eq!(samples.capacity(), 0);
        dec.decode_packet(&pkt, &mut samples).unwrap();
        assert_eq!(samples, source);
    }

    #[test]
    fn alac_truncated_fill_and_overlong_zero_run_are_local_errors() {
        let dec = AlacStreamDecoder::new(&build_alac_magic_cookie(48_000, 1, 0, 0)).unwrap();
        let mut samples = vec![0.25];
        assert!(dec.decode_packet(&[0xde, 0], &mut samples).is_err());
        let mut bits = BitWriter::new();
        bits.write(0, 19); // mono header
        bits.write(1, 1);
        bits.write(0, 3);
        bits.write(2, 32);
        bits.write(0, 16); // no mixing
        bits.write(0x0400, 16); // predictor order zero
        bits.write(0, 1); // zero residual
        bits.write(0x1ff, 9);
        bits.write(u16::MAX.into(), 16);
        bits.write(ID_END.into(), 3);
        assert!(dec
            .decode_packet(&bits.finish(), &mut samples)
            .unwrap_err()
            .contains("zero run"));
        assert_eq!(samples, [0.25]);
    }

    #[test]
    fn alac_rejects_packet_frame_above_cookie_without_allocating() {
        let cookie = AlacStreamEncoder::new(48_000, 1).unwrap().magic_cookie();
        let decoder = AlacStreamDecoder::new(&cookie).unwrap();
        let mut bits = BitWriter::new();
        bits.write(u32::from(ID_SCE), 3);
        bits.write(0, 4);
        bits.write(0, 12);
        bits.write(1, 1);
        bits.write(0, 2);
        bits.write(1, 1);
        bits.write(u32::MAX, 32);
        let mut samples = vec![0.25];
        assert!(decoder.decode_packet(&bits.finish(), &mut samples).is_err());
        assert_eq!(samples, [0.25]);
    }

    #[test]
    fn alac_rejects_extra_elements_before_decoding_samples() {
        let cookie = AlacStreamEncoder::new(48_000, 1).unwrap().magic_cookie();
        let decoder = AlacStreamDecoder::new(&cookie).unwrap();
        let mut bits = BitWriter::new();
        for _ in 0..2 {
            bits.write(u32::from(ID_SCE), 3);
            bits.write(0, 4);
            bits.write(0, 12);
            bits.write(1, 1);
            bits.write(0, 2);
            bits.write(1, 1);
            bits.write(1, 32);
            bits.write(0, 24);
        }
        bits.write(u32::from(ID_END), 3);
        assert!(decoder
            .decode_packet(&bits.finish(), &mut Vec::new())
            .is_err());
    }

    #[test]
    fn alac_f64_roundtrip_preserves_16_24_and_32_bit_precision() {
        for bit_depth in [16u8, 24, 32] {
            let scale = (1u64 << (bit_depth - 1)) as f64;
            for channels in [1usize, 2] {
                let mut encoder =
                    AlacStreamEncoder::new_with_bit_depth(48_000, channels, bit_depth).unwrap();
                let cookie = encoder.magic_cookie();
                assert_eq!(cookie[5], bit_depth);
                let decoder = AlacStreamDecoder::new(&cookie).unwrap();
                assert_eq!(decoder.bit_depth(), bit_depth);
                let frames = 4200usize;
                let mut input = Vec::with_capacity(frames * channels);
                for i in 0..frames {
                    for c in 0..channels {
                        let raw: i32 = match bit_depth {
                            16 => ((i as i32 * 257 + c as i32 * 911) % 60_000) - 30_000,
                            24 => ((i as i32 * 65_537 + c as i32 * 13_331) % 16_000_000) - 8_000_000,
                            // Include low 8-bit values that f32 cannot represent alongside high bits.
                            32 => {
                                let base = ((i as i32).wrapping_mul(1_048_573)
                                    ^ (c as i32).wrapping_mul(0x1357_9BDF))
                                    & !0xFF;
                                base | ((i as i32 * 7 + c as i32 * 3 + 1) & 0xFF)
                            }
                            _ => unreachable!(),
                        };
                        input.push(f64::from(raw) / scale);
                    }
                }
                let mut packets = encoder.push_f64(&input).unwrap();
                if let Some(last) = encoder.finish().unwrap() {
                    packets.push(last);
                }
                let mut decoded = Vec::new();
                for (pkt, _) in &packets {
                    decoder.decode_packet_f64(pkt, &mut decoded).unwrap();
                }
                assert_eq!(decoded.len(), input.len());
                for (idx, (&a, &b)) in input.iter().zip(&decoded).enumerate() {
                    assert_eq!(
                        (a * scale).round() as i64,
                        (b * scale).round() as i64,
                        "bit_depth={bit_depth} channels={channels} sample={idx}"
                    );
                }
            }
        }
    }
}
