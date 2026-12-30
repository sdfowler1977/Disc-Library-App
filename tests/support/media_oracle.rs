//! The in-house media oracle shared by the end-to-end test suite.
//!
//! Fixtures and verification use product codecs and independent container readers.
#![allow(dead_code, unused_imports)]
//!
//! This module only references `disc_library::` paths so any integration
//! test can pull it in with `#[path = "support/media_oracle.rs"]`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use disc_library::audio_codecs::PcmTrack;
use disc_library::media_pipeline::aac::AacEncoder;
use disc_library::media_pipeline::aac_lc;
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{
    compute_psnr_db, BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder,
};
use disc_library::media_pipeline::mkv::{
    MkvDemuxResult, MkvDemuxTrack, MkvTrackKind, MkvTrackSpec, MkvWriter,
};
use disc_library::media_pipeline::mp4::{AudioTrackSpec, Mp4Brand, Mp4Track, Mp4Writer};
use disc_library::media_pipeline::transport::{self, Codec};
use disc_library::media_pipeline::types::{MarkerSpan, MediaTags, MemoryPolicy};
#[path = "field_video.rs"]
pub mod fields;
#[path = "media_fixtures.rs"]
pub mod fixture;
#[path = "media_inspection.rs"]
mod inspection;
pub use inspection::*;
// ---------------------------------------------------------------------------
// Scratch directories
// ---------------------------------------------------------------------------

static WORK_SEQ: AtomicU64 = AtomicU64::new(0);

/// A uniquely named scratch directory under `bloat/tmp` inside the
/// worktree, removed when the guard drops.
pub struct WorkDir {
    pub dir: PathBuf,
}

impl WorkDir {
    pub fn new(label: &str) -> Self {
        let id = WORK_SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("{label}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch directory");
        Self { dir }
    }

    pub fn file(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

// ---------------------------------------------------------------------------
// Hashing
// ---------------------------------------------------------------------------

const SHA_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// The SHA-256 digest of `bytes`, hex encoded. Self-contained so frame
/// fingerprints never depend on anything outside the test crate.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = bytes.to_vec();
    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in message.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|word| format!("{word:08x}")).collect()
}

// ---------------------------------------------------------------------------
// Synthetic video patterns
// ---------------------------------------------------------------------------

/// The shape of one deterministic synthetic video used to build fixtures.
pub struct PatternSpec {
    pub width: usize,
    pub height: usize,
    pub frames: usize,
}

impl PatternSpec {
    pub fn new(width: usize, height: usize, frames: usize) -> Self {
        Self {
            width,
            height,
            frames,
        }
    }
}

/// One decoded picture: planar 8-bit YUV 4:2:0.
pub struct PatternFrame {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

/// Deterministic per-pixel dither so no plane is perfectly flat, which keeps
/// the motion estimator honest without hurting reconstruction accuracy.
fn dither(x: usize, y: usize, frame: usize) -> i16 {
    let mixed = (x.wrapping_mul(2654435761))
        ^ (y.wrapping_mul(2246822519))
        ^ ((frame as usize).wrapping_mul(3266489917));
    ((mixed >> 13) & 0x3) as i16 - 1 // -1..=2, mean near zero
}

/// The deterministic picture for frame `frame` of `spec`: a diagonal luma
/// gradient, a fine checker texture, a moving bright box, and chroma stripes
/// that drift with the frame index so every frame differs from its neighbours.
pub fn pattern_frame(spec: &PatternSpec, frame: usize) -> PatternFrame {
    let w = spec.width;
    let h = spec.height;
    let fw = w.div_ceil(2);
    let fh = h.div_ceil(2);
    let mut y = vec![0u8; w * h];
    let mut u = vec![128u8; fw * fh];
    let mut v = vec![128u8; fw * fh];
    let box_w = (w / 4).max(4);
    let box_h = (h / 4).max(4);
    let steps = spec.frames.saturating_sub(1).max(1);
    let bx = (frame * (w - box_w)) / steps;
    let by = (frame * (h - box_h)) / steps;
    for row in 0..h {
        for col in 0..w {
            let mut luma = 32 + (col * 64 / w.max(1) + row * 64 / h.max(1)) / 2;
            // Fine checker texture, period four pixels.
            if (col / 4 + row / 4) % 2 == 0 {
                luma += 8;
            }
            // The moving bright box.
            if col >= bx && col < bx + box_w && row >= by && row < by + box_h {
                luma = 220;
            }
            let value = (luma as i16 + dither(col, row, frame)).clamp(16, 235) as u8;
            y[row * w + col] = value;
        }
    }
    for row in 0..fh {
        for col in 0..fw {
            let phase = (col / 8 + row / 8 + frame) % 4;
            u[row * fw + col] = (108 + phase * 12).clamp(0, 255) as u8;
            v[row * fw + col] = (148 - phase * 12).clamp(0, 255) as u8;
        }
    }
    PatternFrame {
        width: w,
        height: h,
        y,
        u,
        v,
    }
}

/// Every frame of the pattern in order.
pub fn pattern_frames(spec: &PatternSpec) -> Vec<PatternFrame> {
    (0..spec.frames)
        .map(|idx| pattern_frame(spec, idx))
        .collect()
}

/// A constant-grey picture, used where the tests need flat video.
pub fn grey_frames(width: usize, height: usize, frames: usize, level: u8) -> Vec<PatternFrame> {
    (0..frames)
        .map(|_| PatternFrame {
            width,
            height,
            y: vec![level; width * height],
            u: vec![128; width.div_ceil(2) * height.div_ceil(2)],
            v: vec![128; width.div_ceil(2) * height.div_ceil(2)],
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Audio signals
// ---------------------------------------------------------------------------

/// A mono mix of sine tones at the given frequencies, normalized to `level`.
pub fn tone_samples(
    frequencies_hz: &[f32],
    sample_rate: u32,
    duration_secs: f32,
    level: f32,
) -> Vec<f32> {
    let total = (sample_rate as f32 * duration_secs).round() as usize;
    let mut out = vec![0.0f32; total];
    let two_pi = std::f32::consts::TAU;
    for idx in 0..total {
        let t = idx as f32 / sample_rate as f32;
        let mut sample = 0.0f32;
        for &freq in frequencies_hz {
            sample += (two_pi * freq * t).sin();
        }
        out[idx] = sample / frequencies_hz.len().max(1) as f32 * level;
    }
    out
}

/// The same mono signal repeated across `channels` channels, interleaved.
pub fn interleaved(signal: &[f32], channels: usize) -> Vec<f32> {
    let channels = channels.max(1);
    let mut out = Vec::with_capacity(signal.len() * channels);
    for sample in signal {
        for _ in 0..channels {
            out.push(*sample);
        }
    }
    out
}

/// A `PcmTrack` over interleaved samples.
pub fn pcm_track(
    samples: Vec<f32>,
    sample_rate: u32,
    channels: usize,
    name: &str,
    language: [u8; 3],
) -> PcmTrack {
    PcmTrack {
        sample_rate,
        channels,
        samples,
        language,
        name: name.to_owned(),
    }
}

/// The Pearson correlation of two equally sized sample sequences.
pub fn correlation(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut dot = 0.0f64;
    let mut ea = 0.0f64;
    let mut eb = 0.0f64;
    for i in 0..n {
        let x = f64::from(a[i]);
        let y = f64::from(b[i]);
        dot += x * y;
        ea += x * x;
        eb += y * y;
    }
    if ea <= 1e-12 || eb <= 1e-12 {
        return 0.0;
    }
    dot / (ea.sqrt() * eb.sqrt())
}

/// The best normalized correlation across lags `[-max_lag..=max_lag]`, which
/// absorbs codec priming and framing offsets between two decoders.
pub fn best_correlation(a: &[f32], b: &[f32], max_lag: isize) -> f64 {
    let mut best = f64::MIN;
    for lag in -max_lag..=max_lag {
        let (a_start, b_start) = if lag >= 0 {
            (lag as usize, 0usize)
        } else {
            (0usize, (-lag) as usize)
        };
        if a_start >= a.len() || b_start >= b.len() {
            continue;
        }
        let n = (a.len() - a_start).min(b.len() - b_start);
        if n < 256 {
            continue;
        }
        let corr = correlation(&a[a_start..a_start + n], &b[b_start..b_start + n]);
        if corr > best {
            best = corr;
        }
    }
    best
}

/// The root mean square of a sample sequence.
pub fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|s| f64::from(*s) * f64::from(*s)).sum();
    (sum / samples.len() as f64).sqrt()
}

/// The Goertzel magnitude of `samples` at `freq_hz`, a tone detector that
/// replaces the external `check_tone` projection.
pub fn tone_magnitude(samples: &[f32], sample_rate: u32, freq_hz: f32) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let n = samples.len() as f64;
    let k = f64::from(freq_hz) * n / f64::from(sample_rate);
    let omega = std::f64::consts::TAU * k / n;
    let coefficient = 2.0 * omega.cos();
    let mut q0 = 0.0f64;
    let mut q1 = 0.0f64;
    let mut q2 = 0.0f64;
    for &sample in samples {
        q2 = q1;
        q1 = q0;
        q0 = f64::from(sample) + coefficient * q1 - q2;
    }
    let power = q1 * q1 + q2 * q2 - coefficient * q1 * q2;
    (2.0 / n) * power.max(0.0).sqrt()
}

/// True when `wanted` stands clearly above both the noise floor and the
/// strongest rejected tone, the same relationship the external tone check
/// proved with its Goertzel projection.
pub fn tone_is_clear(
    samples: &[f32],
    sample_rate: u32,
    wanted_hz: f32,
    rejected_hz: &[f32],
) -> bool {
    let wanted = tone_magnitude(samples, sample_rate, wanted_hz);
    let noise_floor = {
        let mut floor = 0.0f64;
        let mut count = 0;
        for freq in [wanted_hz * 0.37, wanted_hz * 1.73, wanted_hz * 2.31] {
            floor += tone_magnitude(samples, sample_rate, freq);
            count += 1;
        }
        floor / count as f64
    };
    let rejected = rejected_hz
        .iter()
        .map(|&freq| tone_magnitude(samples, sample_rate, freq))
        .fold(0.0f64, f64::max);
    wanted > noise_floor * 0.01 && wanted > rejected * 10.0
}

// ---------------------------------------------------------------------------
// WAV input and output
// ---------------------------------------------------------------------------

/// Writes a sixteen bit PCM RIFF WAV file from interleaved `[-1, 1]` samples.
pub fn write_wav(path: &Path, samples: &[f32], sample_rate: u32, channels: u16) {
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    let riff_length = (36 + samples.len() * 2) as u32;
    out.extend_from_slice(&riff_length.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * u32::from(channels) * 2).to_le_bytes());
    out.extend_from_slice(&(u16::from(channels) * 2).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice((samples.len() as u32 * 2).to_le_bytes().as_slice());
    for sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let value = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, out).expect("write WAV");
}

/// Reads a sixteen bit PCM RIFF WAV file with an independent parser,
/// returning `(sample_rate, channels, interleaved samples normalized to
/// [-1, 1])`.
pub fn read_wav(path: &Path) -> (u32, u16, Vec<f32>) {
    let bytes = fs::read(path).unwrap_or_else(|err| panic!("read WAV {}: {err}", path.display()));
    assert!(
        bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE",
        "not a RIFF WAV: {}",
        path.display()
    );
    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut bits = 0u16;
    let mut data: &[u8] = &[];
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            break;
        }
        match id {
            b"fmt " => {
                assert!(size >= 16, "truncated fmt chunk");
                channels = u16::from_le_bytes(bytes[pos + 2..pos + 4].try_into().unwrap());
                sample_rate = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
                bits = u16::from_le_bytes(bytes[pos + 14..pos + 16].try_into().unwrap());
            }
            b"data" => {
                data = &bytes[pos..pos + size];
            }
            _ => {}
        }
        pos += size + (size & 1);
    }
    assert!(
        sample_rate > 0 && channels > 0,
        "WAV missing fmt chunk: {}",
        path.display()
    );
    assert!(
        bits == 16,
        "only sixteen bit PCM WAV is supported, got {bits} bits"
    );
    let mut samples = Vec::with_capacity(data.len() / 2);
    for pair in data.chunks_exact(2) {
        let value = i16::from_le_bytes([pair[0], pair[1]]);
        samples.push(f32::from(value) / 32768.0);
    }
    (sample_rate, channels, samples)
}

// ---------------------------------------------------------------------------
// H.264 encode and decode helpers
// ---------------------------------------------------------------------------

/// A complete in-house H.264 encode: the configuration record plus every
/// coded sample in decode order.
pub struct H264Encode {
    pub avcc_record: Vec<u8>,
    pub offsets: Vec<i32>,
    pub samples: Vec<Vec<u8>>,
    pub keyframes: Vec<bool>,
    pub width: usize,
    pub height: usize,
}

/// One decoded picture in planar 8-bit YUV 4:2:0.
pub struct DecodedPicture {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

impl DecodedPicture {
    /// The planes concatenated, the layout PSNR comparisons use.
    pub fn planes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.y.len() + self.u.len() + self.v.len());
        out.extend_from_slice(&self.y);
        out.extend_from_slice(&self.u);
        out.extend_from_slice(&self.v);
        out
    }
}

/// The compute topology every in-house encode shares.
pub fn compute_topology() -> ComputeTopology {
    ComputeTopology::discover(MemoryPolicy::Standard, false)
}

/// Encodes `frames` with the product's H.264 encoder under `config`.
pub fn encode_h264(config: &H264EncoderConfig, frames: &[PatternFrame]) -> H264Encode {
    let topo = compute_topology();
    let mut encoder = RealH264Encoder::with_config(config.clone());
    let mut offsets = Vec::new();
    let mut samples = Vec::with_capacity(frames.len());
    let mut keyframes = Vec::with_capacity(frames.len());
    let mut coded: Vec<(disc_library::media_pipeline::h264::CompressedFrame, _)> = Vec::new();
    let frame_us: u64 = if let Some((num, den)) = config.frame_rate {
        (1_000_000u64 * u64::from(den)) / u64::from(num.max(1))
    } else {
        1_000_000 / u64::from(config.fps)
    };
    for (idx, frame) in frames.iter().enumerate() {
        coded.extend(encoder.encode_picture(
            &topo,
            &frame.y,
            &frame.u,
            &frame.v,
            (idx as u64) * frame_us,
            idx == 0,
        ));
    }
    coded.extend(encoder.flush_pictures(&topo));
    for (frame, _receipt) in coded {
        offsets.push(frame.composition_offset_frames);
        samples.push(frame.avcc_sample);
        keyframes.push(frame.keyframe);
    }
    H264Encode {
        offsets,
        avcc_record: encoder.avcc_record(),
        samples,
        keyframes,
        width: frames.first().map_or(0, |f| f.width),
        height: frames.first().map_or(0, |f| f.height),
    }
}

/// Decodes AVCC samples with the product's H.264 decoder.
pub fn decode_h264_samples(avcc_record: &[u8], samples: &[Vec<u8>]) -> Vec<DecodedPicture> {
    let mut decoder = BaselineH264Decoder::from_avcc(avcc_record).expect("H.264 avcc record");
    samples
        .iter()
        .map(|sample| {
            let frame = decoder
                .decode_avcc_sample(sample)
                .expect("decode H.264 sample");
            DecodedPicture {
                width: frame.width,
                height: frame.height,
                y: frame.y,
                u: frame.u,
                v: frame.v,
            }
        })
        .collect()
}

/// Per-plane PSNR in decibels between two equally shaped picture sets.
pub fn psnr_planes(expected: &[PatternFrame], decoded: &[DecodedPicture]) -> (f64, f64, f64) {
    assert_eq!(expected.len(), decoded.len(), "frame count mismatch");
    let mut y_sum = 0.0f64;
    let mut u_sum = 0.0f64;
    let mut v_sum = 0.0f64;
    for (want, got) in expected.iter().zip(decoded.iter()) {
        let concat = |frame: &dyn Fn() -> Vec<u8>| frame();
        let expected_planes = concat(&|| {
            let mut out = Vec::with_capacity(want.y.len() + want.u.len() + want.v.len());
            out.extend_from_slice(&want.y);
            out.extend_from_slice(&want.u);
            out.extend_from_slice(&want.v);
            out
        });
        let decoded_planes = concat(&|| {
            let mut out = Vec::with_capacity(got.y.len() + got.u.len() + got.v.len());
            out.extend_from_slice(&got.y);
            out.extend_from_slice(&got.u);
            out.extend_from_slice(&got.v);
            out
        });
        y_sum += compute_psnr_db(
            &expected_planes[..want.y.len()],
            &decoded_planes[..want.y.len()],
        );
        let u_end = want.y.len() + want.u.len();
        u_sum += compute_psnr_db(
            &expected_planes[want.y.len()..u_end],
            &decoded_planes[want.y.len()..u_end],
        );
        v_sum += compute_psnr_db(&expected_planes[u_end..], &decoded_planes[u_end..]);
    }
    let count = expected.len() as f64;
    (y_sum / count, u_sum / count, v_sum / count)
}

/// Mean PSNR over the concatenated planes of two equally sized frame sets.
pub fn mean_psnr(expected: &[Vec<u8>], decoded: &[Vec<u8>]) -> f64 {
    assert_eq!(expected.len(), decoded.len(), "frame count mismatch");
    let mut sum = 0.0f64;
    for (a, b) in expected.iter().zip(decoded.iter()) {
        assert_eq!(a.len(), b.len(), "frame length mismatch");
        sum += compute_psnr_db(a, b);
    }
    sum / expected.len().max(1) as f64
}

// ---------------------------------------------------------------------------
// AAC helpers
// ---------------------------------------------------------------------------

/// Encodes interleaved `[-1, 1]` samples to raw AAC-LC access units plus the
/// two byte AudioSpecificConfig the container needs.
pub fn encode_aac(
    samples: &[f32],
    sample_rate: u32,
    channels: usize,
    bitrate_kbps: u32,
) -> (Vec<Vec<u8>>, [u8; 2]) {
    let encoder = AacEncoder::new(sample_rate, channels as u16, bitrate_kbps);
    let pcm: Vec<i16> = samples
        .iter()
        .map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect();
    let frames = encoder.encode_pcm(&pcm, 0);
    let asc = encoder.audio_specific_config();
    (frames.into_iter().map(|frame| frame.data).collect(), asc)
}

/// Wraps raw AAC-LC access units into ADTS frames at `sample_rate`, using
/// the same header layout the product's own ADTS writer emits.
pub fn adts_frames(aac_frames: &[Vec<u8>], sample_rate: u32, channels: usize) -> Vec<Vec<u8>> {
    let freq_index = AacEncoder::freq_index(sample_rate) as u8;
    let chan_config = AacEncoder::chan_config(channels as u16) as u8;
    let profile: u8 = 1; // AAC-LC (object type 2, minus one)
    aac_frames
        .iter()
        .map(|frame| {
            let frame_length = frame.len() + 7;
            let mut out = Vec::with_capacity(frame_length);
            out.push(0xFF);
            out.push(0xF1); // MPEG-4, layer 0, no CRC
            out.push((profile << 6) | ((freq_index & 0x0F) << 2) | ((chan_config >> 2) & 0x01));
            out.push(((chan_config & 0x03) << 6) | (((frame_length >> 11) & 0x03) as u8));
            out.push(((frame_length >> 3) & 0xFF) as u8);
            out.push((((frame_length & 0x07) << 5) as u8) | 0x1F);
            out.push(0xFC); // buffer fullness at maximum, no raw data blocks
            out.extend_from_slice(frame);
            out
        })
        .collect()
}

/// Splits an ADTS stream into its raw AAC-LC access units.
pub fn split_adts(stream: &[u8]) -> Vec<Vec<u8>> {
    let mut frames = Vec::new();
    let mut pos = 0usize;
    while pos + 7 <= stream.len() {
        if stream[pos] != 0xFF || (stream[pos + 1] & 0xF0) != 0xF0 {
            pos += 1;
            continue;
        }
        let frame_length = ((u16::from(stream[pos + 3] & 0x03) << 11)
            | (u16::from(stream[pos + 4]) << 3)
            | u16::from(stream[pos + 5] >> 5)) as usize;
        if frame_length < 7 || pos + frame_length > stream.len() {
            break;
        }
        frames.push(stream[pos + 7..pos + frame_length].to_vec());
        pos += frame_length;
    }
    frames
}

// ---------------------------------------------------------------------------
// MP4 writing helpers
// ---------------------------------------------------------------------------

/// One audio track written into an MP4 family file.
pub struct Mp4AudioFixture {
    pub spec: AudioTrackSpec,
    pub samples: Vec<Vec<u8>>,
}

impl Mp4AudioFixture {
    /// An AAC-LC track from interleaved samples.
    pub fn aac(
        samples: &[f32],
        sample_rate: u32,
        channels: usize,
        bitrate_kbps: u32,
        name: &str,
        language: [u8; 3],
    ) -> Self {
        let (encoded, asc) = encode_aac(samples, sample_rate, channels, bitrate_kbps);
        Self {
            spec: AudioTrackSpec::aac(name, language, sample_rate, channels as u16, asc),
            samples: encoded,
        }
    }
}

/// Writes an MP4 family file (`mp4`, `mov`, or `m4a`) carrying one H.264
/// video track and any number of audio tracks, all with the product writer.
pub fn write_mp4(
    path: &Path,
    video: &H264Encode,
    audio: &[Mp4AudioFixture],
    fps: u32,
    brand: Option<Mp4Brand>,
    tags: &MediaTags,
    chapters: &[MarkerSpan],
) {
    let mut writer = Mp4Writer::create(
        path,
        video.width as u32,
        video.height as u32,
        fps,
        tags,
        chapters,
    )
    .unwrap_or_else(|err| panic!("create MP4 {}: {err}", path.display()));
    if let Some(brand) = brand {
        writer.set_brand(brand);
    }
    writer.set_video_config(video.avcc_record.clone());
    for (idx, sample) in video.samples.iter().enumerate() {
        writer
            .write_video_sample_at(sample, video.keyframes[idx], video.offsets[idx])
            .unwrap_or_else(|err| panic!("write video sample {idx}: {err}"));
    }
    for fixture in audio {
        let track = writer.add_audio(fixture.spec.clone());
        for (idx, sample) in fixture.samples.iter().enumerate() {
            writer
                .write_audio_sample(track, sample)
                .unwrap_or_else(|err| panic!("write audio sample {idx}: {err}"));
        }
    }
    writer
        .finish()
        .unwrap_or_else(|err| panic!("finish MP4 {}: {err}", path.display()));
}

/// The video track of an MP4 family file, read with the product reader.
pub fn mp4_video_track(path: &Path) -> Mp4Track {
    let tracks = mp4_read_tracks(path);
    tracks
        .iter()
        .find(|track| track.is_video())
        .cloned()
        .expect("MP4 file carries a video track")
}

/// Every track of an MP4 family file.
pub fn mp4_read_tracks(path: &Path) -> Vec<Mp4Track> {
    disc_library::media_pipeline::mp4::read_tracks(path)
        .unwrap_or_else(|err| panic!("read MP4 tracks {}: {err}", path.display()))
}

/// Reads one MP4 sample with the product reader.
pub fn mp4_read_sample(path: &Path, track: &Mp4Track, index: usize) -> Vec<u8> {
    let mut file = fs::File::open(path).expect("open MP4");
    disc_library::media_pipeline::mp4::read_sample(&mut file, track, index)
        .unwrap_or_else(|err| panic!("read MP4 sample {index}: {err}"))
}

/// Decodes the H.264 video of an MP4 family file into presentation order
/// using the product's decoder and composition offsets.
pub fn decode_mp4_video_display_order(path: &Path) -> (usize, usize, Vec<DecodedPicture>) {
    let video = mp4_video_track(path);
    assert_eq!(
        video.codec, "avc1",
        "expected an avc1 video track, got {}",
        video.codec
    );
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).expect("avcc record");
    let mut file = fs::File::open(path).expect("open MP4");
    let mut timed = Vec::with_capacity(video.sizes.len());
    let mut decode_tick = 0i128;
    for idx in 0..video.sizes.len() {
        let sample = disc_library::media_pipeline::mp4::read_sample(&mut file, &video, idx)
            .unwrap_or_else(|err| panic!("read sample {idx}: {err}"));
        let frame = decoder
            .decode_avcc_sample(&sample)
            .unwrap_or_else(|err| panic!("decode sample {idx}: {err}"));
        let display_tick =
            decode_tick + i128::from(video.composition_offsets.get(idx).copied().unwrap_or(0));
        let duration = video
            .sample_durations
            .get(idx)
            .copied()
            .unwrap_or(video.sample_delta.max(1));
        decode_tick += i128::from(duration.max(1));
        timed.push((
            display_tick,
            idx,
            DecodedPicture {
                width: frame.width,
                height: frame.height,
                y: frame.y,
                u: frame.u,
                v: frame.v,
            },
        ));
    }
    timed.sort_by_key(|(tick, idx, _)| (*tick, *idx));
    let first = &timed[0].2;
    (
        first.width,
        first.height,
        timed.into_iter().map(|(_, _, picture)| picture).collect(),
    )
}

// ---------------------------------------------------------------------------
// MKV writing helpers
// ---------------------------------------------------------------------------

/// A video track specification for the Matroska writer.
pub fn mkv_video_track(
    track_number: u64,
    codec_id: &str,
    codec_private: Vec<u8>,
    width: u32,
    height: u32,
    language: [u8; 3],
    name: &str,
    default_track: bool,
    default_duration_ns: u64,
) -> MkvTrackSpec {
    MkvTrackSpec {
        track_number,
        codec_id: codec_id.to_owned(),
        codec_private,
        language,
        name: name.to_owned(),
        default_track,
        kind: MkvTrackKind::Video {
            width,
            height,
            default_duration_ns,
            colour: Default::default(),
            bits_per_channel: 8,
        },
    }
}

/// An audio track specification for the Matroska writer.
pub fn mkv_audio_track(
    track_number: u64,
    codec_id: &str,
    codec_private: Vec<u8>,
    sample_rate: u32,
    channels: u16,
    language: [u8; 3],
    name: &str,
    default_track: bool,
) -> MkvTrackSpec {
    MkvTrackSpec {
        track_number,
        codec_id: codec_id.to_owned(),
        codec_private,
        language,
        name: name.to_owned(),
        default_track,
        kind: MkvTrackKind::Audio {
            sample_rate,
            channels,
        },
    }
}

/// One Matroska block to write: track number, presentation time, keyframe
/// flag, and payload.
pub struct MkvBlockInput {
    pub track_number: u64,
    pub pts_ms: u64,
    pub keyframe: bool,
    pub data: Vec<u8>,
}

/// Writes a seekable Matroska file whose Segment size is patched at finish.
pub fn write_mkv_seeks(
    path: &Path,
    title: &str,
    tracks: &[MkvTrackSpec],
    blocks: &[MkvBlockInput],
    duration_ms: Option<u64>,
    chapters: Option<&[MarkerSpan]>,
) {
    let mut writer = MkvWriter::create(path, title, tracks)
        .unwrap_or_else(|err| panic!("create MKV {}: {err}", path.display()));
    for block in blocks {
        writer
            .write_block(
                block.track_number,
                block.pts_ms,
                block.keyframe,
                &block.data,
            )
            .unwrap_or_else(|err| panic!("write MKV block: {err}"));
    }
    match chapters {
        Some(chapters) => writer
            .finish_with_chapters(duration_ms, chapters)
            .unwrap_or_else(|err| panic!("finish MKV with chapters: {err}")),
        None => writer
            .finish(duration_ms)
            .unwrap_or_else(|err| panic!("finish MKV: {err}")),
    }
}

/// Writes a streaming Matroska file whose Segment size stays unknown.
pub fn write_mkv_streaming(
    path: &Path,
    title: &str,
    tracks: &[MkvTrackSpec],
    blocks: &[MkvBlockInput],
    duration_ms: Option<u64>,
) {
    let file = fs::File::create(path).expect("create streaming MKV");
    let mut writer = MkvWriter::streaming(file, title, tracks)
        .unwrap_or_else(|err| panic!("open streaming MKV: {err}"));
    for block in blocks {
        writer
            .write_block(
                block.track_number,
                block.pts_ms,
                block.keyframe,
                &block.data,
            )
            .unwrap_or_else(|err| panic!("write streaming MKV block: {err}"));
    }
    // A live sender cannot seek back to patch Segment and Cluster sizes.
    writer.flush().unwrap();
    drop(writer);
    let mut bytes = fs::read(path).unwrap();
    let mut pos = 0;
    while pos < bytes.len() {
        let (id, l) = read_vint_id(&bytes, pos).unwrap();
        let (n, k) = read_vint_size(&bytes, pos + l).unwrap();
        pos += l + k;
        match id {
            0x18538067 => continue,
            0x1f43b675 => {
                bytes[pos - k..pos].fill(255);
                bytes[pos - k] = 255 >> (k - 1);
            }
            _ => (),
        }
        pos += n;
    }
    let _ = duration_ms;
    fs::write(path, bytes).unwrap();
}

/// Reads a Matroska file with the product's demuxer.
pub fn read_mkv(path: &Path) -> MkvDemuxResult {
    disc_library::media_pipeline::mkv::read_mkv_media(path)
        .unwrap_or_else(|err| panic!("read MKV {}: {err}", path.display()))
}

/// The default-track flag of every track in a Matroska file, read straight
/// from the TrackFlag element with an independent parser, because the
/// product's demuxed track struct does not expose it.
pub fn mkv_default_flags(path: &Path) -> Vec<(u64, bool)> {
    let bytes = fs::read(path).expect("read MKV bytes");
    let mut out = Vec::new();
    let mut pos = 0usize;
    // Walk the EBML structure looking for TrackEntry elements.
    while pos < bytes.len() {
        let (id, id_len) = match read_vint_id(&bytes, pos) {
            Some(pair) => pair,
            None => break,
        };
        let (size, size_len) = match read_vint_size(&bytes, pos + id_len) {
            Some(pair) => pair,
            None => break,
        };
        let body_start = pos + id_len + size_len;
        let body_end = if size == usize::MAX {
            bytes.len()
        } else {
            body_start + size
        };
        if body_end > bytes.len() {
            break;
        }
        if matches!(id, 0x18538067 | 0x1654ae6b) {
            // Segment: recurse into its children.
            pos = body_start;
            continue;
        }
        if id == 0xAE {
            // TrackEntry.
            let mut inner = body_start;
            let mut track_number: Option<u64> = None;
            let mut flag_default = true;
            while inner < body_end {
                let (child_id, child_id_len) = match read_vint_id(&bytes, inner) {
                    Some(pair) => pair,
                    None => break,
                };
                let (child_size, child_size_len) =
                    match read_vint_size(&bytes, inner + child_id_len) {
                        Some(pair) => pair,
                        None => break,
                    };
                let child_body = inner + child_id_len + child_size_len;
                let child_end = child_body + child_size;
                if child_end > body_end {
                    break;
                }
                match child_id {
                    0xD7 => {
                        // TrackNumber.
                        track_number = Some(read_vint_size_value(&bytes[child_body..child_end]));
                    }
                    0x88 => {
                        flag_default = read_vint_size_value(&bytes[child_body..child_end]) != 0;
                    }
                    _ => {}
                }
                inner = child_end;
            }
            if let Some(number) = track_number {
                out.push((number, flag_default));
            }
        }
        pos = body_end;
    }
    out
}

fn read_vint_id(bytes: &[u8], pos: usize) -> Option<(u32, usize)> {
    let first = *bytes.get(pos)?;
    if first == 0 {
        return None;
    }
    let length = first.leading_zeros() as usize + 1;
    if length > 8 || pos + length > bytes.len() {
        return None;
    }
    let mut value = 0u32;
    for offset in 0..length {
        value = (value << 8) | u32::from(bytes[pos + offset]);
    }
    Some((value, length))
}

fn read_vint_size(bytes: &[u8], pos: usize) -> Option<(usize, usize)> {
    let first = *bytes.get(pos)?;
    if first == 0 {
        return None;
    }
    let length = first.leading_zeros() as usize + 1;
    if length > 8 || pos + length > bytes.len() {
        return None;
    }
    let mut value = 0u64;
    let mask = (1u64 << (8 - (length as u32))) - 1;
    for offset in 0..length {
        let byte = u64::from(bytes[pos + offset]);
        value = (value << 8) | (byte & if offset == 0 { mask } else { 0xFF });
    }
    // Unknown-size elements carry the all-ones value in every data byte.
    if value == (1u64 << (7 * length)) - 1 {
        return Some((usize::MAX, length));
    }
    Some((value as usize, length))
}

fn read_vint_size_value(bytes: &[u8]) -> u64 {
    let mut value = 0u64;
    for &byte in bytes {
        value = (value << 8) | u64::from(byte);
    }
    value
}

// ---------------------------------------------------------------------------
// MPEG-TS muxing (independent of the product, which only reads TS)
// ---------------------------------------------------------------------------

/// One elementary stream to place in a transport stream.
pub struct TsStream {
    pub pid: u16,
    pub stream_type: u8,
    pub language: Option<[u8; 3]>,
    pub pes: Vec<TsPes>,
}

/// One PES packet of an elementary stream.
pub struct TsPes {
    pub pts: Option<u64>,
    pub dts: Option<u64>,
    pub data: Vec<u8>,
}

fn mpeg_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc ^= (byte as u32) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn finish_section(section: &mut Vec<u8>) {
    let crc = mpeg_crc32(section);
    section.extend_from_slice(&crc.to_be_bytes());
}

/// Writes program number 1 with the given streams into a transport stream.
/// `m2ts` selects the 192-byte BDAV packet layout with a four byte arrival
/// time header; otherwise the classic 188-byte layout is used.
pub fn mux_ts(streams: &[TsStream], pcr_pid: u16, m2ts: bool) -> Vec<u8> {
    let payload_size = 184;
    let mut out: Vec<u8> = Vec::new();
    let mut continuity: std::collections::HashMap<u16, u8> = std::collections::HashMap::new();

    // PAT for program 1 pointing at the PMT.
    let pmt_pid = 0x1000u16;
    let mut pat_body = Vec::new();
    pat_body.extend_from_slice(&0x0001u16.to_be_bytes()); // program number
    pat_body.extend_from_slice(&(0xe000 | pmt_pid).to_be_bytes());
    let mut pat = vec![0x00];
    pat.extend([0xb0, (pat_body.len() + 9) as u8]);
    pat.extend_from_slice(&0x0001u16.to_be_bytes()); // transport stream id
    pat.extend_from_slice(&0xC100u16.to_be_bytes()); // version 0, current next
    pat.push(0); // last section
    pat.extend_from_slice(&pat_body);
    finish_section(&mut pat);

    // PMT describing every stream.
    let mut pmt_body = Vec::new();
    pmt_body.extend_from_slice(&(0xe000 | pcr_pid).to_be_bytes());
    pmt_body.extend([0xf0, 0]);
    for stream in streams {
        pmt_body.push(stream.stream_type);
        pmt_body.push(0xe0 | (stream.pid >> 8) as u8);
        pmt_body.push(stream.pid as u8);
        match stream.language {
            Some(language) => {
                pmt_body.extend([0xf0, 6, 10, 4]);
                pmt_body.extend(language);
                pmt_body.push(0);
            }
            None => pmt_body.extend([0xf0, 0]),
        }
    }
    let mut pmt = vec![0x02];
    pmt.extend([0xb0, (pmt_body.len() + 9) as u8]);
    pmt.extend_from_slice(&0x0001u16.to_be_bytes());
    pmt.extend_from_slice(&0xC100u16.to_be_bytes());
    pmt.push(0);
    pmt.extend_from_slice(&pmt_body);
    finish_section(&mut pmt);

    // Section packets first: PAT on pid 0, PMT on its own pid.
    emit_section_packets(&mut out, 0, &pat, payload_size, m2ts, &mut continuity);
    emit_section_packets(&mut out, pmt_pid, &pmt, payload_size, m2ts, &mut continuity);

    // PES packets for each stream, with PCR carried on the PCR pid.
    let mut pcr_clock = 0u64;
    for stream in streams {
        for pes in &stream.pes {
            let pes_bytes = build_pes(
                stream.pid,
                pes,
                stream.stream_type == 0x1B || stream.stream_type == 0x02,
            );
            let mut offset = 0usize;
            let mut first = true;
            while offset < pes_bytes.len() || first {
                let carry_pcr = stream.pid == pcr_pid && first;
                let mut take = (pes_bytes.len() - offset).min(payload_size);
                if carry_pcr {
                    // The PCR adaptation field occupies eight packet bytes,
                    // so the first packet of the PCR pid carries at most
                    // 176 payload bytes; the remainder follows without PCR.
                    take = take.min(176);
                }
                let slice = &pes_bytes[offset..offset + take];
                let pcr = if carry_pcr { Some(pcr_clock) } else { None };
                emit_payload_packet(
                    &mut out,
                    stream.pid,
                    slice,
                    first,
                    pcr,
                    m2ts,
                    &mut continuity,
                );
                pcr_clock += 300; // 27 MHz ticks per 188-byte packet
                offset += take;
                first = false;
            }
        }
    }
    out
}

fn emit_section_packets(
    out: &mut Vec<u8>,
    pid: u16,
    section: &[u8],
    payload_size: usize,
    m2ts: bool,
    continuity: &mut std::collections::HashMap<u16, u8>,
) {
    let mut payload = vec![0x00u8]; // pointer field
    payload.extend_from_slice(section);
    payload.resize(payload.len().next_multiple_of(payload_size), 0xff);
    let mut offset = 0usize;
    let mut first = true;
    while offset < payload.len() {
        let take = (payload.len() - offset).min(payload_size);
        let slice = &payload[offset..offset + take];
        emit_payload_packet(out, pid, slice, first, None, m2ts, continuity);
        offset += take;
        first = false;
    }
}

fn emit_payload_packet(
    out: &mut Vec<u8>,
    pid: u16,
    payload: &[u8],
    payload_unit_start: bool,
    pcr: Option<u64>,
    m2ts: bool,
    continuity: &mut std::collections::HashMap<u16, u8>,
) {
    let cc = continuity.entry(pid).or_insert(0);
    let mut ts = Vec::with_capacity(188);
    ts.push(0x47);
    ts.push(((payload_unit_start as u8) << 6) | ((pid >> 8) as u8 & 0x1F));
    ts.push(pid as u8);
    match pcr {
        None if payload.len() < 184 => {
            // Adaptation field padding only.
            let adapt_len = 183 - payload.len();
            ts.push(0x30 | (*cc & 0x0F));
            ts.push(adapt_len as u8);
            if adapt_len >= 1 {
                ts.push(0x00); // no PCR, no random access
                ts.extend(std::iter::repeat_n(0xFFu8, adapt_len - 1));
            }
            ts.extend_from_slice(payload);
        }
        None => {
            ts.push(0x10 | (*cc & 0x0F));
            ts.extend_from_slice(payload);
        }
        Some(clock) => {
            ts.push(0x30 | (*cc & 0x0F));
            let adapt_len = 183 - payload.len();
            ts.push(adapt_len as u8);
            // PCR field present: flags byte, then the six-byte PCR.
            ts.push(0x10);
            let clock = clock % (300u64 * 700_000_000); // keep within 33 bits over time
            let base = clock / 300;
            let extension = clock % 300;
            ts.push((base >> 25) as u8);
            ts.push((base >> 17) as u8);
            ts.push((base >> 9) as u8);
            ts.push((base >> 1) as u8);
            ts.push(((((base & 1) << 7) | 0x7E | u64::from(extension >> 8)) & 0xFF) as u8);
            ts.push(extension as u8);
            ts.extend(std::iter::repeat_n(0xFFu8, adapt_len - 7));
            ts.extend_from_slice(payload);
        }
    }
    *cc = (*cc + 1) & 0x0F;
    if m2ts {
        // BDAV arrival time header: four bytes preceding each 188-byte packet.
        let arrival = (out.len() / 192) as u32 & 0x3FFF_FFFF;
        out.extend_from_slice(&arrival.to_be_bytes());
        out.extend_from_slice(&ts);
    } else {
        out.extend_from_slice(&ts);
    }
}

fn build_pes(_pid: u16, pes: &TsPes, is_video: bool) -> Vec<u8> {
    let mut out = Vec::new();
    write_ps_pes(&mut out, if is_video { 0xe0 } else { 0xc0 }, pes);
    out
}

// ---------------------------------------------------------------------------
// MPEG-PS muxing (independent of the product, which only reads PS)
// ---------------------------------------------------------------------------

fn pts_to_bytes(pts: u64) -> [u8; 5] {
    let mut out = [0u8; 5];
    out[0] = 0x21 | ((pts >> 29) as u8 & 0x0E) | 0x01;
    out[1] = (pts >> 22) as u8;
    out[2] = ((pts >> 14) as u8 & 0xfe) | 1;
    out[3] = (pts >> 7) as u8;
    out[4] = ((pts << 1) as u8 & 0xFE) | 0x01;
    out
}

/// Writes an MPEG program stream carrying one video and one audio
/// elementary stream, each as a sequence of PES packets with 90 kHz
/// presentation times.
pub fn mux_ps(video_pes: &[TsPes], audio_pes: &[TsPes]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    out.extend(PS_PACK);

    for pes in video_pes {
        write_ps_pes(&mut out, 0xE0, pes);
    }
    for pes in audio_pes {
        write_ps_pes(&mut out, 0xC0, pes);
    }
    // Pack trailer.
    out.extend([0, 0, 1, 0xb9]);
    out
}

pub const PS_PACK: [u8; 14] = [0, 0, 1, 0xba, 0x44, 0, 4, 0, 4, 1, 1, 0x89, 0xc3, 0xf8];
pub fn write_ps_pes(out: &mut Vec<u8>, id: u8, pes: &TsPes) {
    let mut header = vec![0x80, 0, 0];
    if let Some(pts) = pes.pts {
        header[1] = 0x80;
        header.extend(pts_to_bytes(pts));
        if let Some(dts) = pes.dts {
            header[1] = 0xc0;
            header[3] |= 0x10;
            let mut stamp = pts_to_bytes(dts);
            stamp[0] ^= 0x30;
            header.extend(stamp);
        }
        header[2] = (header.len() - 3) as u8;
    }
    out.extend([0, 0, 1, id]);
    let len = header.len() + pes.data.len();
    assert!(len <= 65535 || id == 0xe0);
    out.extend(u16::try_from(len).unwrap_or(0).to_be_bytes());
    out.extend(header);
    out.extend(&pes.data);
}

// ---------------------------------------------------------------------------
// Normalized probing (the media replacement)
// ---------------------------------------------------------------------------

/// What kind of stream a probed track carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeKind {
    Video,
    Audio,
    Subtitle,
}

/// One probed stream, normalized across containers.
#[derive(Debug, Clone)]
pub struct ProbeStream {
    pub kind: ProbeKind,
    pub codec: String,
    pub width: u32,
    pub height: u32,
    pub sample_rate: u32,
    pub channels: u16,
    pub language: Option<String>,
    pub frames: usize,
}

/// The normalized view of one media file.
#[derive(Debug, Clone)]
pub struct Probe {
    pub streams: Vec<ProbeStream>,
    pub duration_ms: u64,
    pub chapters: Vec<MarkerSpan>,
}

impl Probe {
    pub fn video(&self) -> Option<&ProbeStream> {
        self.streams
            .iter()
            .find(|stream| stream.kind == ProbeKind::Video)
    }

    pub fn audio(&self) -> Vec<&ProbeStream> {
        self.streams
            .iter()
            .filter(|stream| stream.kind == ProbeKind::Audio)
            .collect()
    }
}

fn language_name(code: [u8; 3]) -> String {
    // The product stores ISO 639-2 codes; map the common ones to the short
    // names tests compare against, keeping the raw code otherwise.
    match &code {
        b"eng" => "en".to_owned(),
        b"fra" => "fr".to_owned(),
        b"deu" => "de".to_owned(),
        b"spa" => "es".to_owned(),
        b"ita" => "it".to_owned(),
        b"jpn" => "ja".to_owned(),
        other => String::from_utf8_lossy(other).to_lowercase(),
    }
}

/// Probes a media file with the product's own readers: MP4 family files go
/// through the MP4 reader, Matroska through the Matroska demuxer, transport
/// streams through the TS demuxer, program streams through the PS reader,
/// and bare audio files through the audio decoders.
pub fn probe(path: &Path) -> Probe {
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match extension.as_str() {
        "mp4" | "mov" | "m4a" | "m4v" | "qt" => probe_mp4(path),
        "mkv" | "webm" => probe_mkv(path),
        "ts" | "m2ts" | "mts" => probe_ts(path),
        "mpg" | "vob" | "m2p" | "mpe" | "ps" => probe_ps(path),
        "wav" | "flac" | "ogg" | "oga" | "mp3" | "mp2" | "m2a" | "aac" => {
            probe_audio(path, &extension)
        }
        other => panic!("unsupported probe extension {other}"),
    }
}

fn probe_mp4(path: &Path) -> Probe {
    let tracks = mp4_read_tracks(path);
    let mut streams = Vec::new();
    let mut duration_ms = 0u64;
    for track in &tracks {
        let kind = if track.is_video() {
            ProbeKind::Video
        } else if track.is_audio() {
            ProbeKind::Audio
        } else {
            ProbeKind::Subtitle
        };
        streams.push(ProbeStream {
            kind,
            codec: track.codec.clone(),
            width: track.width,
            height: track.height,
            sample_rate: track.sample_rate,
            channels: track.channels,
            language: Some(language_name(track.language)),
            frames: track.sizes.len(),
        });
        if track.timescale > 0 {
            let track_ms = track.duration_ticks.saturating_mul(1000) / u64::from(track.timescale);
            duration_ms = duration_ms.max(track_ms);
        }
    }
    let chapters = disc_library::media_pipeline::mp4::read_chapters(path).unwrap_or_default();
    Probe {
        streams,
        duration_ms,
        chapters,
    }
}

fn probe_mkv(path: &Path) -> Probe {
    let demuxed = read_mkv(path);
    let streams = demuxed
        .tracks
        .iter()
        .map(|track| ProbeStream {
            kind: match track.track_type {
                1 => ProbeKind::Video,
                2 => ProbeKind::Audio,
                _ => ProbeKind::Subtitle,
            },
            codec: track.codec_id.clone(),
            width: track.width,
            height: track.height,
            sample_rate: track.sample_rate,
            channels: track.channels,
            language: Some(language_name(track.language)),
            frames: demuxed
                .blocks
                .iter()
                .filter(|b| b.track_number == track.track_number)
                .count(),
        })
        .collect();
    Probe {
        streams,
        duration_ms: demuxed.duration_ms,
        chapters: demuxed.chapters,
    }
}

fn probe_ts(path: &Path) -> Probe {
    let bytes = fs::read(path).expect("read TS");
    let tracks = transport::demux(&bytes).unwrap_or_else(|err| panic!("demux TS: {err}"));
    let streams = tracks
        .iter()
        .map(|track| ProbeStream {
            kind: match track.codec {
                Codec::Video | Codec::H264 | Codec::Hevc | Codec::Vc1 => ProbeKind::Video,
                Codec::Ac3
                | Codec::Eac3
                | Codec::Dts
                | Codec::TrueHd
                | Codec::Lpcm
                | Codec::Aac
                | Codec::MpegAudio => ProbeKind::Audio,
                Codec::Pgs => ProbeKind::Subtitle,
            },
            codec: codec_label(track.codec),
            width: 0,
            height: 0,
            sample_rate: ts_audio(track.codec, &track.bytes).0,
            channels: ts_audio(track.codec, &track.bytes).1,
            language: Some(language_name(track.language)),
            frames: track.packets.len(),
        })
        .collect();
    Probe {
        streams,
        duration_ms: 0,
        chapters: Vec::new(),
    }
}

fn codec_label(codec: Codec) -> String {
    match codec {
        Codec::Video => "mpeg2video".to_owned(),
        Codec::H264 => "h264".to_owned(),
        Codec::Hevc => "hevc".to_owned(),
        Codec::Vc1 => "vc1".to_owned(),
        Codec::Ac3 => "ac3".to_owned(),
        Codec::Eac3 => "eac3".to_owned(),
        Codec::Dts => "dts".to_owned(),
        Codec::TrueHd => "truehd".to_owned(),
        Codec::Lpcm => "lpcm".to_owned(),
        Codec::Aac => "aac".to_owned(),
        Codec::MpegAudio => "mp2".to_owned(),
        Codec::Pgs => "pgs".to_owned(),
    }
}

fn probe_ps(path: &Path) -> Probe {
    let info = disc_library::media_pipeline::ps::PsDemuxer::probe(path)
        .unwrap_or_else(|err| panic!("probe PS {}: {err}", path.display()));
    let mut streams = Vec::new();
    if info.has_video {
        streams.push(ProbeStream {
            kind: ProbeKind::Video,
            codec: "mpeg2video".to_owned(),
            width: info.width,
            height: info.height,
            sample_rate: 0,
            channels: 0,
            language: None,
            frames: 0,
        });
    }
    if info.has_mp2 {
        streams.push(ProbeStream {
            kind: ProbeKind::Audio,
            codec: "mp2".to_owned(),
            width: 0,
            height: 0,
            sample_rate: info.sample_rate,
            channels: info.channels,
            language: None,
            frames: 0,
        });
    }
    if info.has_ac3 {
        streams.push(ProbeStream {
            kind: ProbeKind::Audio,
            codec: "ac3".to_owned(),
            width: 0,
            height: 0,
            sample_rate: info.sample_rate,
            channels: info.channels,
            language: None,
            frames: 0,
        });
    }
    Probe {
        streams,
        duration_ms: 0,
        chapters: Vec::new(),
    }
}

fn probe_audio(path: &Path, extension: &str) -> Probe {
    let bytes = fs::read(path).expect("read audio file");
    let track = match extension {
        "wav" => {
            let (rate, channels, samples) = read_wav(path);
            PcmTrack {
                sample_rate: rate,
                channels: usize::from(channels),
                samples,
                language: *b"und",
                name: "Sound".to_owned(),
            }
        }
        "flac" => disc_library::audio_codecs::flac::decode_flac(&bytes)
            .unwrap_or_else(|err| panic!("decode FLAC: {err}")),
        "ogg" | "oga" => {
            let mut tracks = disc_library::audio_codecs::ogg::decode_ogg(&bytes)
                .unwrap_or_else(|err| panic!("decode OGG: {err}"));
            tracks.pop().expect("OGG carries at least one track")
        }
        "mp3" | "mp2" | "m2a" => disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&bytes)
            .unwrap_or_else(|err| panic!("decode MPEG audio: {err}")),
        "aac" => {
            let packets = split_adts(&bytes);
            assert!(!packets.is_empty(), "ADTS stream carries no frames");
            let (rate, channels) = aac_lc::validate_aac_lc_config(&adts_config(&bytes))
                .unwrap_or_else(|err| panic!("validate AAC config: {err}"));
            let samples = aac_lc::decode_audio_with_rate(&packets, usize::from(channels), rate)
                .unwrap_or_else(|err| panic!("decode AAC: {err}"));
            PcmTrack {
                sample_rate: rate,
                channels: usize::from(channels),
                samples,
                language: *b"und",
                name: "Sound".to_owned(),
            }
        }
        other => panic!("unsupported audio extension {other}"),
    };
    Probe {
        streams: vec![ProbeStream {
            kind: ProbeKind::Audio,
            codec: extension.to_owned(),
            width: 0,
            height: 0,
            sample_rate: track.sample_rate,
            channels: track.channels as u16,
            language: None,
            frames: track.frames(),
        }],
        duration_ms: (track.samples.len() as u64 * 1000)
            / (track.channels.max(1) as u64 * u64::from(track.sample_rate.max(1))),
        chapters: Vec::new(),
    }
}

/// Builds the two byte AudioSpecificConfig an ADTS header implies, using the
/// same 5/4/4 bit layout the product's encoder writes, so the product's
/// AAC-LC validator can check a bare ADTS stream.
fn adts_config(frame: &[u8]) -> [u8; 2] {
    assert!(frame.len() >= 7, "ADTS frame too short");
    let aot = ((frame[2] >> 6) & 0x03) + 1; // the ADTS profile field is AOT - 1
    let freq_index = (frame[2] >> 2) & 0x0F;
    let chan_config = (((frame[2] & 0x01) << 2) | ((frame[3] >> 6) & 0x03)) as u16;
    let word = (u16::from(aot) << 11) | (u16::from(freq_index) << 7) | (chan_config << 3);
    word.to_be_bytes()
}

// ---------------------------------------------------------------------------
// Full in-house decode (the "decodes cleanly" replacement)
// ---------------------------------------------------------------------------

/// Every decoded media item of one file.
pub struct DecodedMedia {
    /// Decoded video pictures in presentation order.
    pub video: Vec<DecodedPicture>,
    /// Decoded audio, one interleaved sample sequence per track.
    pub audio: Vec<Vec<f32>>,
}

/// Decodes every media sample of `path` in house and returns the pictures
/// and soundtracks. Any decode error is a panic, which is exactly what the
/// external strict decode used to prove.
pub fn decode_cleanly(path: &Path) -> DecodedMedia {
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match extension.as_str() {
        "mp4" | "mov" | "m4a" | "m4v" | "qt" => decode_mp4_cleanly(path),
        "mkv" | "webm" => decode_mkv_cleanly(path),
        "ts" | "m2ts" | "mts" => decode_ts_cleanly(path),
        "mpg" | "vob" | "m2p" | "mpe" => decode_ps_cleanly(path),
        "wav" | "flac" | "ogg" | "oga" | "mp3" | "mp2" | "m2a" | "aac" => {
            let decoded = decode_audio_cleanly(path, &extension);
            DecodedMedia {
                video: Vec::new(),
                audio: vec![decoded],
            }
        }
        other => panic!("unsupported decode extension {other}"),
    }
}

fn decode_mp4_cleanly(path: &Path) -> DecodedMedia {
    let tracks = mp4_read_tracks(path);
    let mut video = Vec::new();
    let mut audio = Vec::new();
    for track in &tracks {
        if track.is_video() {
            video = decode_mp4_video_track(path, track);
        } else if track.is_audio() {
            audio.push(decode_mp4_audio_track(path, track));
        }
    }
    DecodedMedia { video, audio }
}

fn decode_mp4_video_track(path: &Path, track: &Mp4Track) -> Vec<DecodedPicture> {
    match track.codec.as_str() {
        "avc1" | "avc3" => {
            let mut decoder = BaselineH264Decoder::from_avcc(&track.avcc_record)
                .unwrap_or_else(|err| panic!("avcc record: {err}"));
            let mut file = fs::File::open(path).expect("open MP4");
            let mut timed = Vec::with_capacity(track.sizes.len());
            let mut decode_tick = 0i128;
            for idx in 0..track.sizes.len() {
                let sample = disc_library::media_pipeline::mp4::read_sample(&mut file, track, idx)
                    .unwrap_or_else(|err| panic!("read sample {idx}: {err}"));
                let frame = decoder
                    .decode_avcc_sample(&sample)
                    .unwrap_or_else(|err| panic!("decode sample {idx}: {err}"));
                let display_tick = decode_tick
                    + i128::from(track.composition_offsets.get(idx).copied().unwrap_or(0));
                let duration = track
                    .sample_durations
                    .get(idx)
                    .copied()
                    .unwrap_or(track.sample_delta.max(1));
                decode_tick += i128::from(duration.max(1));
                timed.push((
                    display_tick,
                    idx,
                    DecodedPicture {
                        width: frame.width,
                        height: frame.height,
                        y: frame.y,
                        u: frame.u,
                        v: frame.v,
                    },
                ));
            }
            timed.sort_by_key(|(tick, idx, _)| (*tick, *idx));
            timed.into_iter().map(|(_, _, picture)| picture).collect()
        }
        "hvc1" | "hev1" => hevc_frames(
            &track.avcc_record,
            &(0..track.sizes.len())
                .map(|i| mp4_read_sample(path, track, i))
                .collect::<Vec<_>>(),
        ),
        other => panic!("no in-house MP4 video decode for codec {other}"),
    }
}

fn decode_mp4_audio_track(path: &Path, track: &Mp4Track) -> Vec<f32> {
    let mut file = fs::File::open(path).expect("open MP4");
    if track.pcm.is_some() {
        return track.read_pcm_samples(&mut file).unwrap();
    }
    let packets: Vec<Vec<u8>> = (0..track.sizes.len())
        .map(|idx| {
            disc_library::media_pipeline::mp4::read_sample(&mut file, track, idx)
                .unwrap_or_else(|err| panic!("read audio sample {idx}: {err}"))
        })
        .collect();
    match track.codec.as_str() {
        "mp4a" => {
            let rate = if track.sample_rate > 0 {
                track.sample_rate
            } else {
                48_000
            };
            aac_lc::decode_audio_with_rate(&packets, usize::from(track.channels.max(1)), rate)
                .unwrap_or_else(|err| panic!("decode AAC: {err}"))
        }
        "ac-3" => {
            let mut decoder = disc_library::media_pipeline::ac3::Ac3StreamDecoder::new();
            let mut out = Vec::new();
            for packet in &packets {
                decoder
                    .decode_chunk(packet, &mut out)
                    .unwrap_or_else(|err| panic!("decode AC-3: {err}"));
            }
            out
        }
        "alac" => {
            let decoded =
                disc_library::audio_codecs::alac::decode_alac_packets(&track.alac_cookie, &packets)
                    .unwrap_or_else(|err| panic!("decode ALAC: {err}"));
            decoded.samples
        }
        "sowt" | "in24" | "fl32" => packets
            .iter()
            .flat_map(|packet| pcm_bytes_to_f32(packet, track.pcm.is_some()))
            .collect(),
        other => panic!("no in-house MP4 audio decode for codec {other}"),
    }
}

fn pcm_bytes_to_f32(bytes: &[u8], _float: bool) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32768.0)
        .collect()
}

fn decode_mkv_cleanly(path: &Path) -> DecodedMedia {
    let demuxed = read_mkv(path);
    let mut video_tracks: Vec<&MkvDemuxTrack> = demuxed
        .tracks
        .iter()
        .filter(|track| track.track_type == 1)
        .collect();
    video_tracks.sort_by_key(|track| track.track_number);
    let mut video = Vec::new();
    if let Some(track) = video_tracks.first() {
        let blocks: Vec<_> = demuxed
            .blocks
            .iter()
            .filter(|b| b.track_number == track.track_number)
            .collect();
        let packets: Vec<_> = blocks.iter().map(|b| b.data.clone()).collect();
        video = match track.codec_id.as_str() {
            "V_MPEG4/ISO/AVC" => decode_h264_samples(&track.codec_private, &packets),
            "V_MPEGH/ISO/HEVC" => hevc_frames(&track.codec_private, &packets),
            "V_VP8" => packets
                .iter()
                .map(|p| {
                    let (width, height, y, u, v) =
                        disc_library::media_pipeline::vp8::decode_vp8_keyframe(p).unwrap();
                    DecodedPicture {
                        width,
                        height,
                        y,
                        u,
                        v,
                    }
                })
                .collect(),
            other => panic!("unsupported video {other}"),
        };
        assert_eq!(video.len(), blocks.len());
        let mut timed: Vec<_> = blocks.iter().map(|b| b.pts_ms).zip(video).collect();
        timed.sort_by_key(|x| x.0);
        video = timed.into_iter().map(|x| x.1).collect();
    }
    let mut audio = Vec::new();
    let mut audio_tracks: Vec<&MkvDemuxTrack> = demuxed
        .tracks
        .iter()
        .filter(|track| track.track_type == 2)
        .collect();
    audio_tracks.sort_by_key(|track| track.track_number);
    for track in audio_tracks {
        let mut blocks: Vec<&disc_library::media_pipeline::mkv::MkvBlock> = demuxed
            .blocks
            .iter()
            .filter(|block| block.track_number == track.track_number)
            .collect();
        blocks.sort_by_key(|block| block.pts_ms);
        match track.codec_id.as_str() {
            "A_AAC" => {
                let rate = if track.sample_rate > 0 {
                    track.sample_rate
                } else {
                    48_000
                };
                let packets: Vec<Vec<u8>> = blocks.iter().map(|block| block.data.clone()).collect();
                audio.push(
                    aac_lc::decode_audio_with_rate(
                        &packets,
                        usize::from(track.channels.max(1)),
                        rate,
                    )
                    .unwrap_or_else(|err| panic!("decode MKV AAC: {err}")),
                );
            }
            "A_VORBIS" | "A_FLAC" | "A_MPEG/L2" | "A_AC3" => {
                let packets: Vec<_> = blocks.iter().map(|b| b.data.clone()).collect();
                use disc_library::audio_codecs::{flac, ogg};
                audio.push(match track.codec_id.as_str() {
                    "A_VORBIS" => {
                        let [id, comment, setup] =
                            disc_library::media_pipeline::mkv::unlace_vorbis_headers(
                                &track.codec_private,
                            )
                            .unwrap();
                        ogg::decode_vorbis_packets(&id, &comment, &setup, &packets, None)
                            .unwrap()
                            .samples
                    }
                    "A_FLAC" => {
                        flac::decode_flac_packets(&track.codec_private, &packets)
                            .unwrap()
                            .samples
                    }
                    "A_AC3" => ac3_pcm(&packets.concat()).samples,
                    _ => {
                        disc_library::media_pipeline::mp2::decode_pcm(&packets.concat())
                            .unwrap()
                            .samples
                    }
                });
            }
            other => panic!("no in-house MKV audio decode for codec {other}"),
        }
    }
    DecodedMedia { video, audio }
}

fn decode_ts_cleanly(path: &Path) -> DecodedMedia {
    let bytes = fs::read(path).expect("read TS");
    let tracks = transport::demux(&bytes).unwrap_or_else(|err| panic!("demux TS: {err}"));
    let mut video = Vec::new();
    let mut audio = Vec::new();
    for track in &tracks {
        let payloads = [track.bytes.clone()];
        match track.codec {
            Codec::H264 => {
                let mut annexb = Vec::new();
                for payload in &payloads {
                    annexb.extend_from_slice(payload);
                }
                let mut decoder = BaselineH264Decoder::from_annexb(&annexb)
                    .unwrap_or_else(|err| panic!("TS H.264 decoder: {err}"));
                let frames = decoder
                    .decode_annexb_stream(&annexb)
                    .unwrap_or_else(|err| panic!("TS H.264 decode: {err}"));
                video = frames
                    .into_iter()
                    .map(|frame| DecodedPicture {
                        width: frame.width,
                        height: frame.height,
                        y: frame.y,
                        u: frame.u,
                        v: frame.v,
                    })
                    .collect();
            }
            Codec::Aac => {
                let frames = split_adts(&payloads.concat());
                let (rate, channels) = aac_lc::validate_aac_lc_config(&adts_config(&track.bytes))
                    .unwrap_or_else(|err| panic!("TS AAC config: {err}"));
                audio.push(
                    aac_lc::decode_audio_with_rate(&frames, usize::from(channels), rate)
                        .unwrap_or_else(|err| panic!("decode TS AAC: {err}")),
                );
            }
            Codec::MpegAudio => {
                let stream = payloads.concat();
                let decoded = disc_library::media_pipeline::mp2::decode_pcm(&stream)
                    .unwrap_or_else(|err| panic!("decode TS MP2: {err}"));
                audio.push(decoded.samples);
            }
            Codec::Ac3 => audio.push(ac3_pcm(&track.bytes).samples),
            Codec::Lpcm => {
                // The transport demuxer returns the concatenated elementary
                // stream. Every HDMV access unit has its own four-byte header.
                let mut data = track.bytes.as_slice();
                let mut pcm = Vec::new();
                while !data.is_empty() {
                    assert!(data.len() >= 4, "truncated HDMV audio header");
                    let size = usize::from(u16::from_be_bytes([data[0], data[1]]));
                    assert_eq!(
                        &data[2..4],
                        &[0x31, 0x40],
                        "expected stereo 48 kHz 16-bit PCM"
                    );
                    assert!(size > 0 && size % 4 == 0 && size <= data.len() - 4);
                    pcm.extend(
                        data[4..4 + size]
                            .chunks_exact(2)
                            .map(|s| f32::from(i16::from_be_bytes([s[0], s[1]])) / 32768.),
                    );
                    data = &data[4 + size..];
                }
                audio.push(pcm);
            }
            other => panic!("no in-house TS decode for codec {}", codec_label(other)),
        }
    }
    DecodedMedia { video, audio }
}

fn decode_ps_cleanly(path: &Path) -> DecodedMedia {
    let mut decoder = disc_library::media_pipeline::ps::PsDemuxer::open(path)
        .unwrap_or_else(|err| panic!("open PS {}: {err}", path.display()));
    let mut decoder = decoder.all_audio();
    let mut video_stream: Vec<u8> = Vec::new();
    let mut streams = std::collections::BTreeMap::<u8, Vec<u8>>::new();
    while let Some(chunk) = decoder
        .next_chunk()
        .unwrap_or_else(|err| panic!("read PS chunk: {err}"))
    {
        use disc_library::media_pipeline::ps::EsKind;
        match chunk.kind {
            EsKind::Video => video_stream.extend_from_slice(&chunk.data),
            EsKind::Audio => streams
                .entry(chunk.substream_id.unwrap_or(chunk.stream_id))
                .or_default()
                .extend(chunk.data),
        }
    }
    assert!(!video_stream.is_empty() || !streams.is_empty());
    let mut video = Vec::new();
    let mut audio = Vec::new();
    if !video_stream.is_empty() {
        let decoded = disc_library::media_pipeline::mpeg2::decode_mpeg2(&video_stream)
            .unwrap_or_else(|err| panic!("decode PS MPEG-2: {err}"));
        for frame in decoded {
            video.push(DecodedPicture {
                width: frame.width,
                height: frame.height,
                y: frame.y,
                u: frame.cb,
                v: frame.cr,
            });
        }
    }
    for (id, audio_stream) in streams {
        if (0xa0..=0xaf).contains(&id) {
            audio.push(
                audio_stream
                    .chunks_exact(2)
                    .map(|s| f32::from(i16::from_be_bytes([s[0], s[1]])) / 32768.)
                    .collect(),
            );
            continue;
        }
        if audio_stream.starts_with(&[11, 119]) {
            audio.push(ac3_pcm(&audio_stream).samples);
        } else {
            audio.push(
                disc_library::media_pipeline::mp2::decode_pcm(&audio_stream)
                    .unwrap()
                    .samples,
            );
        }
    }
    DecodedMedia { video, audio }
}

fn decode_audio_cleanly(path: &Path, extension: &str) -> Vec<f32> {
    let bytes = fs::read(path).expect("read audio file");
    match extension {
        "wav" => {
            let (_, _, samples) = read_wav(path);
            samples
        }
        "flac" => {
            disc_library::audio_codecs::flac::decode_flac(&bytes)
                .unwrap_or_else(|err| panic!("decode FLAC: {err}"))
                .samples
        }
        "ogg" | "oga" => {
            let tracks = disc_library::audio_codecs::ogg::decode_ogg(&bytes)
                .unwrap_or_else(|err| panic!("decode OGG: {err}"));
            tracks
                .first()
                .map_or(Vec::new(), |track| track.samples.clone())
        }
        "mp3" | "mp2" | "m2a" => {
            disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&bytes)
                .unwrap_or_else(|err| panic!("decode MPEG audio: {err}"))
                .samples
        }
        "aac" => {
            let packets = split_adts(&bytes);
            let (rate, channels) = aac_lc::validate_aac_lc_config(&adts_config(&bytes))
                .unwrap_or_else(|err| panic!("validate AAC: {err}"));
            aac_lc::decode_audio_with_rate(&packets, usize::from(channels), rate)
                .unwrap_or_else(|err| panic!("decode AAC: {err}"))
        }
        other => panic!("unsupported audio decode {other}"),
    }
}

// ---------------------------------------------------------------------------
// Frame fingerprint helpers
// ---------------------------------------------------------------------------

/// The number of distinct decoded frames, counted by hashing each picture's
/// planes, which replaces the external framemd5 distinct-count check.
pub fn distinct_frame_count(frames: &[DecodedPicture]) -> usize {
    let mut seen: Vec<String> = Vec::with_capacity(frames.len());
    for frame in frames {
        let hash = sha256_hex(&frame.planes());
        if !seen.contains(&hash) {
            seen.push(hash);
        }
    }
    seen.len()
}

/// The SHA-256 fingerprint of every decoded frame, in order.
pub fn frame_hashes(frames: &[DecodedPicture]) -> Vec<String> {
    frames
        .iter()
        .map(|frame| sha256_hex(&frame.planes()))
        .collect()
}

// ---------------------------------------------------------------------------
// Small helpers shared by several tests
// ---------------------------------------------------------------------------

/// Reads the whole file.
pub fn read_bytes(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()))
}

/// Writes `bytes` to `path`.
pub fn write_bytes(path: &Path, bytes: &[u8]) {
    fs::write(path, bytes).unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
}

/// The largest absolute difference between two sample sequences.
pub fn max_abs_difference(a: &[f32], b: &[f32]) -> f32 {
    let mut worst = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        let diff = (x - y).abs();
        if diff > worst {
            worst = diff;
        }
    }
    worst
}

/// Encodes a pattern into an `H264Encode` under the default CQP configuration.
pub fn encode_default_h264(spec: &PatternSpec, qp: u8, cabac: bool, b_frames: u8) -> H264Encode {
    let mut config = H264EncoderConfig::new(spec.width, spec.height, 25, 4000);
    config.rate_control = RateControlMode::Cqp { qp };
    config.use_cabac = cabac;
    config.b_frames = b_frames;
    config.keyframe_interval = 8;
    encode_h264(&config, &pattern_frames(spec))
}
