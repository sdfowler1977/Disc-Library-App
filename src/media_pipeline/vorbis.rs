//! Pure-Rust Vorbis audio encoder for WebM audio streams.
//!
//! Encodes multi-channel floating-point PCM audio at arbitrary sample rates
//! into conforming Vorbis packets with empty provenance-free comment metadata,
//! Princen-Bradley MDCT windowing, Floor 1 dynamic gain curves, and multi-pass
//! lattice VQ Residue 0 coding.

use std::f64::consts::PI;

const BLOCK_EXP_0: u8 = 9; // 512-sample short/active window
const BLOCK_EXP_1: u8 = 10; // 1024-sample long window (strictly >= blocksize_0)
const BLOCK_SIZE: usize = 1 << BLOCK_EXP_0; // 512
const HALF_BLOCK: usize = BLOCK_SIZE / 2; // 256 MDCT bins and hop size
const PARTITION_SIZE: usize = 16;
const PARTITIONS: usize = HALF_BLOCK / PARTITION_SIZE; // 16 partitions
const NUM_CLASSES: usize = 4; // 0=silent, 1=fine, 2=medium+fine, 3=coarse+medium+fine
const VQ_ENTRIES: usize = 64;
const VQ_BITS: usize = 6;
const FLOOR1_DB_STEP: f64 = 0.062_961_308_689_135_05;

/// LSB-first bitstream writer matching the Vorbis packet framing rules.
struct VorbisBitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl VorbisBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(256),
            bit_pos: 0,
        }
    }

    fn write_bits(&mut self, value: u32, count: usize) {
        for i in 0..count {
            let byte_idx = self.bit_pos / 8;
            if byte_idx == self.bytes.len() {
                self.bytes.push(0);
            }
            if ((value >> i) & 1) != 0 {
                self.bytes[byte_idx] |= 1u8 << (self.bit_pos % 8);
            }
            self.bit_pos += 1;
        }
    }

    fn write_bytes(&mut self, data: &[u8]) {
        for &b in data {
            self.write_bits(u32::from(b), 8);
        }
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

fn reverse_bits(value: u32, bits: usize) -> u32 {
    let mut rev = 0u32;
    for i in 0..bits {
        if ((value >> i) & 1) != 0 {
            rev |= 1u32 << (bits - 1 - i);
        }
    }
    rev
}

/// Pack an exact dyadic float `(-1)^neg * mantissa * 2^exp` into Vorbis float32.
fn pack_vorbis_float32(neg: bool, mantissa: u32, exp: i32) -> u32 {
    let sign_bit = if neg { 1u32 << 31 } else { 0 };
    let biased_exp = ((exp + 788) as u32) & 0x3FF;
    sign_bit | (biased_exp << 21) | (mantissa & 0x001F_FFFF)
}

/// Write a flat uniform-length Vorbis codebook (`entries = 2^code_bits`).
fn write_uniform_codebook(
    w: &mut VorbisBitWriter,
    dimensions: u16,
    entries: usize,
    code_bits: u32,
    vq: Option<(u32, u32)>,
) {
    // 24-bit sync pattern 0x564342 ("BCV" in LE byte order).
    w.write_bits(0x564342, 24);
    w.write_bits(u32::from(dimensions), 16);
    w.write_bits(entries as u32, 24);
    // Unordered, non-sparse uniform codeword lengths.
    w.write_bits(0, 1); // ordered = 0
    w.write_bits(0, 1); // sparse = 0
    let len_minus1 = code_bits.saturating_sub(1);
    for _ in 0..entries {
        w.write_bits(len_minus1, 5);
    }
    if let Some((min_packed, delta_packed)) = vq {
        w.write_bits(1, 4); // lookup_type = 1 (lattice VQ)
        w.write_bits(min_packed, 32);
        w.write_bits(delta_packed, 32);
        w.write_bits(code_bits - 1, 4); // value_bits - 1 (6 bits -> 5)
        w.write_bits(0, 1); // sequence_p = 0
        for m in 0..entries {
            w.write_bits(m as u32, code_bits as usize);
        }
    } else {
        w.write_bits(0, 4); // lookup_type = 0 (scalar only)
    }
}

/// Xiph-laced concatenation of three Vorbis header packets for WebM `CodecPrivate`.
fn xiph_lace_headers(id: &[u8], comment: &[u8], setup: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + id.len() + comment.len() + setup.len());
    out.push(2); // packet count minus one (3 headers -> 2)
    for pkt in [id, comment] {
        let mut rem = pkt.len();
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    out.extend_from_slice(id);
    out.extend_from_slice(comment);
    out.extend_from_slice(setup);
    out
}

/// In-place radix-2 Cooley-Tukey complex FFT (`len` must be a power of two).
fn fft_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let angle = -2.0 * PI / (len as f64);
        let w_re_step = angle.cos();
        let w_im_step = angle.sin();
        for start in (0..n).step_by(len) {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let t_re = re[start + k + half] * w_re - im[start + k + half] * w_im;
                let t_im = re[start + k + half] * w_im + im[start + k + half] * w_re;
                re[start + k] = u_re + t_re;
                im[start + k] = u_im + t_im;
                re[start + k + half] = u_re - t_re;
                im[start + k + half] = u_im - t_im;
                let next_re = w_re * w_re_step - w_im * w_im_step;
                let next_im = w_re * w_im_step + w_im * w_re_step;
                w_re = next_re;
                w_im = next_im;
            }
        }
        len <<= 1;
    }
}

/// Precomputed Vorbis window and twiddle tables for fast forward MDCT.
struct Mdct512 {
    window: [f64; BLOCK_SIZE],
    twiddle_cos: [f64; HALF_BLOCK / 2],
    twiddle_sin: [f64; HALF_BLOCK / 2],
    post_cos: [f64; HALF_BLOCK / 2],
    post_sin: [f64; HALF_BLOCK / 2],
}

impl Mdct512 {
    fn new() -> Self {
        let mut window = [0.0f64; BLOCK_SIZE];
        for (i, slot) in window.iter_mut().enumerate() {
            let s = (PI * (i as f64 + 0.5) / BLOCK_SIZE as f64).sin();
            *slot = (0.5 * PI * s * s).sin();
        }
        let n4 = BLOCK_SIZE / 4; // 128
        let mut twiddle_cos = [0.0f64; HALF_BLOCK / 2];
        let mut twiddle_sin = [0.0f64; HALF_BLOCK / 2];
        let mut post_cos = [0.0f64; HALF_BLOCK / 2];
        let mut post_sin = [0.0f64; HALF_BLOCK / 2];
        for k in 0..n4 {
            let ang = PI * (k as f64 + 0.125) / HALF_BLOCK as f64;
            twiddle_cos[k] = ang.cos();
            twiddle_sin[k] = ang.sin();
            post_cos[k] = ang.cos();
            post_sin[k] = ang.sin();
        }
        Self {
            window,
            twiddle_cos,
            twiddle_sin,
            post_cos,
            post_sin,
        }
    }

    /// Compute the forward MDCT `X[k] = (4/N) * sum_{n=0}^{N-1} (x[n]*w[n]) * cos(pi/N * (n + 0.5 + N/4) * (2k + 1))`.
    fn forward(&self, pcm: &[f64; BLOCK_SIZE]) -> [f64; HALF_BLOCK] {
        let mut w = [0.0f64; BLOCK_SIZE];
        for i in 0..BLOCK_SIZE {
            w[i] = pcm[i] * self.window[i];
        }
        let n = BLOCK_SIZE;
        let m = HALF_BLOCK; // 256
        let l = BLOCK_SIZE / 4; // 128
        let n34 = 3 * l; // 384

        // Shift by N/4 with anti-periodic wrap and fold into a length-N/2 DCT-IV vector.
        let mut u = [0.0f64; BLOCK_SIZE];
        for r in 0..l {
            u[r] = -w[r + n34];
        }
        for p in l..n {
            u[p] = w[p - l];
        }
        let mut z = [0.0f64; HALF_BLOCK];
        for idx in 0..m {
            z[idx] = u[idx] - u[n - 1 - idx];
        }

        // Map length-256 DCT-IV to a 128-point complex FFT.
        let mut re = [0.0f64; HALF_BLOCK / 2];
        let mut im = [0.0f64; HALF_BLOCK / 2];
        for r in 0..l {
            let a = z[2 * r];
            let b = z[m - 1 - 2 * r];
            re[r] = a * self.twiddle_cos[r] + b * self.twiddle_sin[r];
            im[r] = b * self.twiddle_cos[r] - a * self.twiddle_sin[r];
        }

        fft_radix2(&mut re, &mut im);

        let scale = 4.0 / (BLOCK_SIZE as f64);
        let mut out = [0.0f64; HALF_BLOCK];
        for s in 0..l {
            let yr = re[s] * self.post_cos[s] + im[s] * self.post_sin[s];
            let yi = im[s] * self.post_cos[s] - re[s] * self.post_sin[s];
            out[2 * s] = yr * scale;
            out[m - 1 - 2 * s] = -yi * scale;
        }
        out
    }
}

fn floor1_inverse_db(idx: u8) -> f64 {
    if idx == 255 {
        1.0
    } else {
        ((f64::from(idx) - 255.0) * FLOOR1_DB_STEP).exp()
    }
}

/// Exact Vorbis I Floor 1 integer line interpolation between `(0, y0)` and `(256, y1)`.
fn floor1_line_y(y0: u8, y1: u8, x: usize) -> u8 {
    let dy = i32::from(y1) - i32::from(y0);
    let ady = dy.abs();
    let step = (x as i32 * ady) / (HALF_BLOCK as i32);
    let y = if dy < 0 {
        i32::from(y0) - step
    } else {
        i32::from(y0) + step
    };
    y.clamp(0, 255) as u8
}

/// Choose the Floor 1 index `0..=255` so `max_abs / floor_gain <= 30.0`,
/// keeping every bin inside the coarse VQ range `[-32, +31]` with headroom.
fn pick_floor_index(max_abs: f64) -> u8 {
    let target_gain = (max_abs / 30.0).max(1.064_986_3e-7);
    if target_gain >= 1.0 {
        return 255;
    }
    let idx = (255.0 + target_gain.ln() / FLOOR1_DB_STEP).ceil();
    idx.clamp(0.0, 255.0) as u8
}

/// Pure-Rust Vorbis audio stream encoder.
pub struct VorbisStreamEncoder {
    sample_rate: u32,
    channels: usize,
    bitrate_bps: u32,
    codec_private: Vec<u8>,
    mdct: Mdct512,
    prev_half: Vec<Vec<f64>>,
    pending: Vec<f32>,
    primed: bool,
}

impl VorbisStreamEncoder {
    pub fn new(sample_rate: u32, channels: usize, bitrate_kbps: u32) -> Self {
        let channels = channels.clamp(1, 8);
        let sample_rate = sample_rate.clamp(8_000, 192_000);
        let bitrate_bps = bitrate_kbps.clamp(32, 512) * 1_000;
        let id_hdr = Self::build_id_header(sample_rate, channels as u8, bitrate_bps);
        let comment_hdr = Self::build_comment_header();
        let setup_hdr = Self::build_setup_header();
        let codec_private = xiph_lace_headers(&id_hdr, &comment_hdr, &setup_hdr);
        Self {
            sample_rate,
            channels,
            bitrate_bps,
            codec_private,
            mdct: Mdct512::new(),
            prev_half: vec![vec![0.0; HALF_BLOCK]; channels],
            pending: Vec::new(),
            primed: false,
        }
    }

    pub fn codec_private(&self) -> &[u8] {
        &self.codec_private
    }

    fn build_id_header(sample_rate: u32, channels: u8, bitrate_bps: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(30);
        out.push(0x01);
        out.extend_from_slice(b"vorbis");
        out.extend_from_slice(&0u32.to_le_bytes()); // version = 0
        out.push(channels);
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes()); // bitrate_maximum
        out.extend_from_slice(&(bitrate_bps as i32).to_le_bytes()); // bitrate_nominal
        out.extend_from_slice(&0i32.to_le_bytes()); // bitrate_minimum
        out.push((BLOCK_EXP_1 << 4) | BLOCK_EXP_0); // blocksize_0=512, blocksize_1=1024
        out.push(0x01); // framing flag
        out
    }

    /// Provenance-free Vorbis comment header (zero-length vendor string, zero comments).
    fn build_comment_header() -> Vec<u8> {
        let mut out = Vec::with_capacity(16);
        out.push(0x03);
        out.extend_from_slice(b"vorbis");
        out.extend_from_slice(&0u32.to_le_bytes()); // empty vendor string
        out.extend_from_slice(&0u32.to_le_bytes()); // zero user comments
        out.push(0x01); // framing bit
        out
    }

    fn build_setup_header() -> Vec<u8> {
        let mut w = VorbisBitWriter::new();
        w.write_bytes(&[0x05, b'v', b'o', b'r', b'b', b'i', b's']);

        // 1. Codebooks (4 books: 0 = residue classbook, 1..=3 = coarse/medium/fine scalar VQ).
        w.write_bits(3, 8); // vorbis_codebook_count - 1 = 3 (4 codebooks)
                            // Book 0: residue classbook (4 classes, 1 dimension, uniform 2-bit codes, no VQ).
        write_uniform_codebook(&mut w, 1, NUM_CLASSES, 2, None);
        // Book 1: coarse VQ [-32.0 .. +31.0], step 1.0.
        write_uniform_codebook(
            &mut w,
            1,
            VQ_ENTRIES,
            VQ_BITS as u32,
            Some((
                pack_vorbis_float32(true, 32, 0),
                pack_vorbis_float32(false, 1, 0),
            )),
        );
        // Book 2: medium VQ [-0.5 .. +31/64], step 1/64.
        write_uniform_codebook(
            &mut w,
            1,
            VQ_ENTRIES,
            VQ_BITS as u32,
            Some((
                pack_vorbis_float32(true, 1, -1),
                pack_vorbis_float32(false, 1, -6),
            )),
        );
        // Book 3: fine VQ [-1/128 .. +31/4096], step 1/4096.
        write_uniform_codebook(
            &mut w,
            1,
            VQ_ENTRIES,
            VQ_BITS as u32,
            Some((
                pack_vorbis_float32(true, 1, -7),
                pack_vorbis_float32(false, 1, -12),
            )),
        );

        // 2. Time domain transforms (1 mandatory zero placeholder).
        w.write_bits(0, 6); // count - 1 = 0
        w.write_bits(0, 16);

        // 3. Floors (1 Floor 1 with 0 explicit partitions -> 2 implicit endpoints X=[0, 256]).
        w.write_bits(0, 6); // floor_count - 1 = 0
        w.write_bits(1, 16); // floor_type = 1
        w.write_bits(0, 5); // floor1_partitions = 0
        w.write_bits(0, 2); // floor1_multiplier - 1 = 0 (multiplier = 1 -> 8-bit Y range 0..255)
        w.write_bits(8, 4); // rangebits = 8 -> X[1] = 2^8 = 256

        // 4. Residues (1 Residue 0 spanning bins 0..256 in 16-bin partitions).
        w.write_bits(0, 6); // residue_count - 1 = 0
        w.write_bits(0, 16); // residue_type = 0
        w.write_bits(0, 24); // residue_begin = 0
        w.write_bits(HALF_BLOCK as u32, 24); // residue_end = 256
        w.write_bits((PARTITION_SIZE - 1) as u32, 24); // residue_partition_size - 1 = 15
        w.write_bits((NUM_CLASSES - 1) as u32, 6); // residue_classifications - 1 = 3
        w.write_bits(0, 8); // residue_classbook = 0
                            // Cascades: class 0 = 0b000 (silent), class 1 = 0b100 (pass 2), class 2 = 0b110 (passes 1,2), class 3 = 0b111 (passes 0,1,2).
        let cascades: [u8; NUM_CLASSES] = [0b000, 0b100, 0b110, 0b111];
        for &c in &cascades {
            w.write_bits(u32::from(c & 0x07), 3);
            w.write_bits(0, 1); // high_bits absent
        }
        // Codebook indices for each set bit in cascade (pass 0 -> book 1, pass 1 -> book 2, pass 2 -> book 3).
        for &c in &cascades {
            for pass in 0..8u8 {
                if (c & (1 << pass)) != 0 {
                    w.write_bits(u32::from(pass + 1), 8);
                }
            }
        }

        // 5. Mappings (1 type-0 mapping, 1 submap, no polar coupling).
        w.write_bits(0, 6); // mapping_count - 1 = 0
        w.write_bits(0, 16); // mapping_type = 0
        w.write_bits(0, 1); // submaps flag = 0 -> submaps = 1
        w.write_bits(0, 1); // polar coupling flag = 0 -> 0 steps
        w.write_bits(0, 2); // reserved = 0
        w.write_bits(0, 8); // submap 0 time placeholder
        w.write_bits(0, 8); // submap 0 floor = 0
        w.write_bits(0, 8); // submap 0 residue = 0

        // 6. Modes (1 short-block mode using blocksize_0 = 512, mapping = 0).
        w.write_bits(0, 6); // mode_count - 1 = 0
        w.write_bits(0, 1); // blockflag = 0 (blocksize_0)
        w.write_bits(0, 16); // windowtype = 0
        w.write_bits(0, 16); // transformtype = 0
        w.write_bits(0, 8); // mapping = 0
        w.write_bits(1, 1); // framing flag = 1

        w.finish()
    }

    /// Push interleaved `f32` samples and return encoded `(packet_bytes, emitted_sample_frames)`.
    pub fn push_f32(&mut self, interleaved: &[f32]) -> Vec<(Vec<u8>, u32)> {
        self.pending.extend_from_slice(interleaved);
        let mut packets = Vec::new();
        let hop_samples = HALF_BLOCK * self.channels;
        while self.pending.len() >= hop_samples {
            let chunk: Vec<f32> = self.pending.drain(..hop_samples).collect();
            let pkt = self.encode_hop(&chunk);
            let emitted = if self.primed {
                HALF_BLOCK as u32
            } else {
                self.primed = true;
                0
            };
            packets.push((pkt, emitted));
        }
        packets
    }

    /// Flush remaining buffered samples plus trailing overlap window.
    pub fn flush(&mut self) -> Vec<(Vec<u8>, u32)> {
        let mut packets = Vec::new();
        let hop_samples = HALF_BLOCK * self.channels;
        if !self.pending.is_empty() {
            let remaining_frames = (self.pending.len() / self.channels) as u32;
            self.pending.resize(hop_samples, 0.0);
            let chunk: Vec<f32> = self.pending.drain(..).collect();
            let pkt = self.encode_hop(&chunk);
            let emitted = if self.primed {
                HALF_BLOCK as u32
            } else {
                self.primed = true;
                0
            };
            packets.push((pkt, emitted));
            if remaining_frames > 0 {
                let tail = vec![0.0f32; hop_samples];
                packets.push((self.encode_hop(&tail), remaining_frames));
            }
        } else if self.primed {
            // Emit one trailing zero-padded hop so the second half of the final active frame is reconstructed.
            let tail = vec![0.0f32; hop_samples];
            packets.push((self.encode_hop(&tail), HALF_BLOCK as u32));
        }
        let _ = (self.sample_rate, self.bitrate_bps);
        packets
    }

    fn encode_hop(&mut self, interleaved_half: &[f32]) -> Vec<u8> {
        let mut w = VorbisBitWriter::new();
        // packet_type = 0 (audio packet). mode_count = 1 -> 0 mode bits.
        w.write_bits(0, 1);

        let mut spectra = Vec::with_capacity(self.channels);
        let mut floor_endpoints = Vec::with_capacity(self.channels);
        let mut active = Vec::with_capacity(self.channels);

        for ch in 0..self.channels {
            let mut block = [0.0f64; BLOCK_SIZE];
            block[..HALF_BLOCK].copy_from_slice(&self.prev_half[ch]);
            for i in 0..HALF_BLOCK {
                let s = f64::from(interleaved_half[i * self.channels + ch]).clamp(-1.0, 1.0);
                block[HALF_BLOCK + i] = s;
                self.prev_half[ch][i] = s;
            }
            let spec = self.mdct.forward(&block);
            let max_abs = spec.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            if max_abs < 1.0e-7 {
                w.write_bits(0, 1); // floor1 nonzero = 0 (silent channel)
                floor_endpoints.push((0u8, 0u8));
                active.push(false);
                spectra.push([0.0f64; HALF_BLOCK]);
            } else {
                // Fit a 2-endpoint Floor 1 spectral-tilt envelope (Y[0] at DC, Y[1] at Nyquist)
                // whose integer-interpolated dB curve strictly bounds every bin within the
                // residue dynamic range, improving high-frequency coding precision on tonal audio.
                let low_max = spec[..HALF_BLOCK / 2]
                    .iter()
                    .fold(0.0f64, |acc, &v| acc.max(v.abs()));
                let high_max = spec[HALF_BLOCK / 2..]
                    .iter()
                    .fold(0.0f64, |acc, &v| acc.max(v.abs()));
                let mut y0 = pick_floor_index(low_max.max(max_abs * 0.05));
                let mut y1 = pick_floor_index(high_max.max(max_abs * 0.05));
                // Ensure the Vorbis I integer-interpolated Floor 1 line covers every bin cleanly.
                let mut lift = 0u8;
                for (bin, &val) in spec.iter().enumerate() {
                    let abs = val.abs();
                    if abs < 1.0e-7 {
                        continue;
                    }
                    let req = pick_floor_index(abs);
                    let interp = floor1_line_y(y0, y1, bin);
                    if req > interp {
                        lift = lift.max(req - interp);
                    }
                }
                y0 = y0.saturating_add(lift).min(255);
                y1 = y1.saturating_add(lift).min(255);
                w.write_bits(1, 1); // floor1 nonzero = 1
                w.write_bits(u32::from(y0), 8); // Y[0]
                w.write_bits(u32::from(y1), 8); // Y[1] (spectral-tilt floor)
                floor_endpoints.push((y0, y1));
                active.push(true);
                spectra.push(spec);
            }
        }

        if !active.iter().any(|&a| a) {
            return w.finish();
        }

        // Normalize spectra by each active channel's rendered Floor 1 gain curve and quantize into 3 additive VQ passes.
        let mut classes = vec![[0u8; PARTITIONS]; self.channels];
        let mut q0 = vec![[0u8; HALF_BLOCK]; self.channels];
        let mut q1 = vec![[0u8; HALF_BLOCK]; self.channels];
        let mut q2 = vec![[0u8; HALF_BLOCK]; self.channels];

        for ch in 0..self.channels {
            if !active[ch] {
                continue;
            }
            let (y0, y1) = floor_endpoints[ch];
            for p in 0..PARTITIONS {
                let start = p * PARTITION_SIZE;
                let mut part_max = 0.0f64;
                let mut norm = [0.0f64; PARTITION_SIZE];
                for i in 0..PARTITION_SIZE {
                    let gain = floor1_inverse_db(floor1_line_y(y0, y1, start + i));
                    let val = (spectra[ch][start + i] / gain).clamp(-32.0, 31.499);
                    norm[i] = val;
                    part_max = part_max.max(val.abs());
                }
                let class = if part_max < (0.5 / 4096.0) {
                    0u8
                } else if part_max < (31.0 / 4096.0) {
                    1u8
                } else if part_max < (31.5 / 64.0) {
                    2u8
                } else {
                    3u8
                };
                classes[ch][p] = class;
                for i in 0..PARTITION_SIZE {
                    let mut rem = norm[i];
                    if class == 3 {
                        let idx0 = (rem + 32.0).round().clamp(0.0, 63.0) as u8;
                        q0[ch][start + i] = idx0;
                        rem -= f64::from(idx0) - 32.0;
                    }
                    if class >= 2 {
                        let idx1 = ((rem + 0.5) * 64.0).round().clamp(0.0, 63.0) as u8;
                        q1[ch][start + i] = idx1;
                        rem -= -0.5 + f64::from(idx1) / 64.0;
                    }
                    if class >= 1 {
                        let idx2 = ((rem + 1.0 / 128.0) * 4096.0).round().clamp(0.0, 63.0) as u8;
                        q2[ch][start + i] = idx2;
                    }
                }
            }
        }

        // Write Residue 0 passes (pass 0..3; passes 3..8 have no assigned books).
        let cascades: [u8; NUM_CLASSES] = [0b000, 0b100, 0b110, 0b111];
        for pass in 0..3u8 {
            for p in 0..PARTITIONS {
                if pass == 0 {
                    for ch in 0..self.channels {
                        if active[ch] {
                            let code = reverse_bits(u32::from(classes[ch][p]), 2);
                            w.write_bits(code, 2);
                        }
                    }
                }
                let start = p * PARTITION_SIZE;
                for ch in 0..self.channels {
                    if !active[ch] {
                        continue;
                    }
                    let cls = usize::from(classes[ch][p]);
                    if (cascades[cls] & (1 << pass)) == 0 {
                        continue;
                    }
                    let q_arr = match pass {
                        0 => &q0[ch],
                        1 => &q1[ch],
                        _ => &q2[ch],
                    };
                    for &sym in &q_arr[start..start + PARTITION_SIZE] {
                        w.write_bits(reverse_bits(u32::from(sym), VQ_BITS), VQ_BITS);
                    }
                }
            }
        }

        w.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_mdct512_matches_direct_cosine_definition() {
        let mdct = Mdct512::new();
        let mut pcm = [0.0f64; BLOCK_SIZE];
        for (i, slot) in pcm.iter_mut().enumerate() {
            *slot = ((i as f64) * 0.13).sin() * 0.7 + ((i as f64) * 0.41).cos() * 0.25;
        }
        let fast = mdct.forward(&pcm);
        let scale = 4.0 / (BLOCK_SIZE as f64);
        for k in 0..HALF_BLOCK {
            let mut sum = 0.0f64;
            for n in 0..BLOCK_SIZE {
                let ang = PI / (BLOCK_SIZE as f64)
                    * (n as f64 + 0.5 + (BLOCK_SIZE as f64) * 0.25)
                    * (2.0 * k as f64 + 1.0);
                sum += pcm[n] * mdct.window[n] * ang.cos();
            }
            let direct = sum * scale;
            assert!(
                (fast[k] - direct).abs() < 1.0e-10,
                "MDCT mismatch at bin {k}: fast={} direct={}",
                fast[k],
                direct
            );
        }
    }

    #[test]
    fn vorbis_headers_are_xiph_laced_and_provenance_free() {
        let mut enc = VorbisStreamEncoder::new(44_100, 1, 128);
        let priv_bytes = enc.codec_private();
        assert_eq!(priv_bytes[0], 2);
        assert_eq!(priv_bytes[1], 30);
        assert_eq!(priv_bytes[2], 16);
        assert_eq!(&priv_bytes[3..10], b"\x01vorbis");
        assert_eq!(&priv_bytes[33..40], b"\x03vorbis");
        // Empty vendor string and zero user comments.
        assert_eq!(&priv_bytes[40..48], &[0u8; 8]);
        assert_eq!(&priv_bytes[49..56], b"\x05vorbis");

        let sine: Vec<f32> = (0..1024)
            .map(|n| (2.0 * std::f32::consts::PI * 440.0 * n as f32 / 44_100.0).sin() * 0.5)
            .collect();
        let pkts = enc.push_f32(&sine);
        assert_eq!(pkts.len(), 4);
        assert_eq!(pkts[0].1, 0);
        assert_eq!(pkts[1].1, 256);
        assert!(!enc.flush().is_empty());
    }
}
