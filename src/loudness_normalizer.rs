//! Broadcast loudness and true-peak normalization in two passes.
//!
//! Everything here is plain safe Rust over the soundtrack types the product
//! already carries: there is no external program, no unsafe code, and the same
//! programme always produces the same output on every core count.
//!
//! The module holds four things.
//!
//! - the ITU-R BS.1770-4 K-weighting filter, a high shelf followed by a
//!   high-pass removal, held at the published coefficients for forty-eight
//!   kilohertz and derived from the published analog constants at every other
//!   rate;
//! - the measurement: momentary, short-term and integrated loudness under the
//!   BS.1770-4 two-stage absolute and relative gate over overlapping gating
//!   blocks, the loudness range of EBU Tech 3342 with both absolute and
//!   relative LRA gates, and an oversampled true-peak reading whose
//!   oversampling factor, kernel length and window are all request fields;
//! - the look-ahead brickwall true-peak limiter and the chronological
//!   downward dynamics stage that narrows a loudness range toward a requested
//!   range using the configured dynamics ratio;
//! - the two-pass normalizer that measures, applies gain, shapes range,
//!   limits, writes the delivery, measures the encoded delivered file for the
//!   final audit metrics, plus the multicore batch driver and the audit report
//!   it writes.
//!
//! The operation at the foot of the module carries its requests and its
//! reports as JSON, so the command line, the RPC surface and the settings
//! panel all speak the same document.

use disc_library::audio_codecs::AudioFormat;
use serde_json::{json, Map, Value};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

pub type R<T> = Result<T, String>;

const PI: f64 = std::f64::consts::PI;

// ---------------------------------------------------------------------------
// The published constants of the measurements
// ---------------------------------------------------------------------------

/// The high shelf of the weighting: the published corner, resonance and gain.
const SHELF_CUTOFF: f64 = 1681.9744509555319;
const SHELF_RESONANCE: f64 = 0.7071752369554193;
const SHELF_GAIN: f64 = 3.999843853973364;

/// The high-pass removal of the weighting: the published corner and resonance.
const RUMBLE_CUTOFF: f64 = 38.13547087613982;
const RUMBLE_RESONANCE: f64 = 0.5003270373253953;

/// The offset every loudness reading carries, in loudness units.
const LOUDNESS_OFFSET: f64 = -0.691;

/// The weight a surround channel carries in a measurement.
const SURROUND_WEIGHT: f64 = 1.41;

/// The published coefficients of the shelf at forty-eight kilohertz.
const PUBLISHED_SHELF: [f64; 5] = [
    1.53512485958697,
    -2.69169618940638,
    1.19839281085285,
    -1.69065929318241,
    0.73248077421585,
];

/// The published coefficients of the high-pass removal at forty-eight kilohertz.
const PUBLISHED_RUMBLE: [f64; 5] = [1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621];

/// The sample rate at which the published coefficient pair is exact.
const PUBLISHED_RATE: u32 = 48000;

// ---------------------------------------------------------------------------
// The delivery profiles
// ---------------------------------------------------------------------------

/// The EBU R128 delivery profile: twenty-three loudness units, one decibel
/// below full scale on the true-peak scale.
pub const PROFILE_EBU_R128: &str = "ebu_r128";

/// The ATSC A/85 delivery profile: twenty-four loudness units referenced to
/// absolute zero, two decibels below full scale on the true-peak scale.
pub const PROFILE_ATSC_A85: &str = "atsc_a85";

/// A request that names its own targets instead of taking them from a profile.
pub const PROFILE_CUSTOM: &str = "custom";

/// Every profile the operation accepts, in the order the panel lists them.
pub const PROFILES: &[&str] = &[PROFILE_EBU_R128, PROFILE_ATSC_A85, PROFILE_CUSTOM];

/// The target loudness of a profile, in loudness units.
fn profile_loudness(profile: &str) -> Option<f64> {
    match profile {
        PROFILE_EBU_R128 => Some(-23.0),
        PROFILE_ATSC_A85 => Some(-24.0),
        _ => None,
    }
}

/// The true-peak ceiling of a profile, in decibels relative to true peak.
fn profile_ceiling(profile: &str) -> Option<f64> {
    match profile {
        PROFILE_EBU_R128 => Some(-1.0),
        PROFILE_ATSC_A85 => Some(-2.0),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// One two-pole section
// ---------------------------------------------------------------------------

/// One two-pole section of a biquad, in direct form one.
#[derive(Clone)]
struct TwoPole {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl TwoPole {
    fn new(coefficients: [f64; 5]) -> Self {
        Self {
            b0: coefficients[0],
            b1: coefficients[1],
            b2: coefficients[2],
            a1: coefficients[3],
            a2: coefficients[4],
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// The K-weighting filter: the high shelf followed by the high-pass removal.
#[derive(Clone)]
pub(crate) struct KWeighting {
    shelf: TwoPole,
    rumble: TwoPole,
}

impl KWeighting {
    pub(crate) fn new(sample_rate: u32) -> Self {
        let (shelf, rumble) = k_weighting_coefficients(sample_rate);
        Self {
            shelf: TwoPole::new(shelf),
            rumble: TwoPole::new(rumble),
        }
    }

    pub(crate) fn process(&mut self, x: f64) -> f64 {
        self.rumble.process(self.shelf.process(x))
    }
}

/// The coefficients of the high shelf at one rate: the published analog shelf,
/// bilinear transformed with the corner prewarped onto the digital frequency.
fn shelf_coefficients(sample_rate: f64) -> [f64; 5] {
    let tangent = (PI * SHELF_CUTOFF / sample_rate).tan();
    let level = 10f64.powf(SHELF_GAIN / 20.0);
    let root = level.sqrt();
    let share = tangent / SHELF_RESONANCE;
    let scale = 1.0 + share + tangent * tangent;
    [
        (level + root * share + tangent * tangent) / scale,
        2.0 * (tangent * tangent - level) / scale,
        (level - root * share + tangent * tangent) / scale,
        2.0 * (tangent * tangent - 1.0) / scale,
        (1.0 - share + tangent * tangent) / scale,
    ]
}

/// The coefficients of the high-pass removal at one rate. The published filter
/// holds a double zero at zero frequency, so the numerator is held and only the
/// poles come from the bilinear transform.
fn rumble_coefficients(sample_rate: f64) -> [f64; 5] {
    let tangent = (PI * RUMBLE_CUTOFF / sample_rate).tan();
    let share = tangent / RUMBLE_RESONANCE;
    let scale = 1.0 + share + tangent * tangent;
    [
        1.0,
        -2.0,
        1.0,
        2.0 * (tangent * tangent - 1.0) / scale,
        (1.0 - share + tangent * tangent) / scale,
    ]
}

/// The shelf corner must lie below the signal's Nyquist frequency.
pub(crate) fn supports_weighting(sample_rate: u32) -> bool {
    f64::from(sample_rate) > 2.0 * SHELF_CUTOFF
}

/// The weighting coefficients at one rate. The published pair is held at
/// forty-eight kilohertz; every other rate is derived from the published
/// constants.
fn k_weighting_coefficients(sample_rate: u32) -> ([f64; 5], [f64; 5]) {
    if sample_rate == PUBLISHED_RATE {
        (PUBLISHED_SHELF, PUBLISHED_RUMBLE)
    } else {
        let rate = f64::from(sample_rate);
        (shelf_coefficients(rate), rumble_coefficients(rate))
    }
}

/// The part one channel plays in a measurement, by the channel count, in the
/// order the recommendation and the wave format extension both use: fronts and
/// centre carry one, surrounds carry the surround weight, and the low frequency
/// effects channel carries nothing.
fn measurement_weights(channels: usize) -> R<Vec<f64>> {
    let weights = match channels {
        1 => vec![1.0],
        2 => vec![1.0, 1.0],
        3 => vec![1.0, 1.0, 1.0],
        4 => vec![1.0, 1.0, SURROUND_WEIGHT, SURROUND_WEIGHT],
        5 => vec![1.0, 1.0, 1.0, SURROUND_WEIGHT, SURROUND_WEIGHT],
        6 => vec![1.0, 1.0, 1.0, 0.0, SURROUND_WEIGHT, SURROUND_WEIGHT],
        7 => vec![
            1.0, 1.0, 1.0, 0.0, SURROUND_WEIGHT, SURROUND_WEIGHT, SURROUND_WEIGHT,
        ],
        8 => vec![
            1.0,
            1.0,
            1.0,
            0.0,
            SURROUND_WEIGHT,
            SURROUND_WEIGHT,
            SURROUND_WEIGHT,
            SURROUND_WEIGHT,
        ],
        other => crate::audio_restoration::measurement_weights(other),
    };
    if weights.len() == channels {
        Ok(weights)
    } else {
        Err(format!(
            "ITU-R BS.1770-6 Annex 3 needs speaker positions for a {channels}-channel programme"
        ))
    }
}

/// The part one channel plays in a measurement of the requested layout. A
/// programme whose channels were given explicit positions is measured on those
/// positions, which is the only way a layout past the standard channel counts
/// can be measured at all.
fn measurement_weights_for(
    channels: usize,
    positions: &[crate::audio_restoration::LoudnessChannelPosition],
) -> R<Vec<f64>> {
    if positions.is_empty() {
        return measurement_weights(channels);
    }
    crate::audio_restoration::measurement_weights_for(channels, Some(positions))
}

/// The loudness a mean square reads, in loudness units.
fn loudness_of(mean_square: f64) -> Option<f64> {
    if mean_square <= 0.0 || !mean_square.is_finite() {
        None
    } else {
        Some(LOUDNESS_OFFSET + 10.0 * mean_square.log10())
    }
}

/// The amplitude one decibel reading on the peak scale represents.
fn amplitude_of(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// The decibel reading one amplitude represents on the peak scale.
fn decibels_of(amplitude: f64) -> f64 {
    if amplitude <= 0.0 {
        f64::NEG_INFINITY
    } else {
        20.0 * amplitude.log10()
    }
}

// ---------------------------------------------------------------------------
// The true-peak interpolation kernel
// ---------------------------------------------------------------------------

/// Natural log of the modified Bessel function of the first kind at zero
/// order, avoiding floating-point overflow for arbitrarily large Kaiser beta.
fn ln_bessel_zero(x: f64) -> f64 {
    let x = x.abs();
    if x <= 50.0 {
        let mut sum = 1.0;
        let mut term = 1.0;
        for step in 1..120 {
            term *= x * x / (4.0 * (step * step) as f64);
            sum += term;
            if term <= sum * 1e-16 {
                break;
            }
        }
        sum.ln()
    } else {
        let inv = 1.0 / x;
        let poly = 1.0 + inv * (0.125 + inv * (9.0 / 128.0 + inv * (75.0 / 1024.0)));
        x - 0.5 * (2.0 * PI * x).ln() + poly.ln()
    }
}

/// The polyphase interpolation kernel of the true-peak reader.
///
/// Each row holds one fractional position between two samples, so the rows
/// together evaluate the continuous signal between the samples the file
/// carries. The kernel is a Kaiser-windowed sinc, and each row is renormalised
/// to sum to one so an exact direct current reconstructs exactly.
fn interpolation_kernel(phases: usize, half: usize, window: f64) -> R<Vec<Vec<f64>>> {
    let taps = half
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| "the true-peak kernel length overflows address space".to_string())?;
    let ln_scale = ln_bessel_zero(window);
    let radius = (half + 1) as f64;
    let mut rows = Vec::new();
    rows.try_reserve_exact(phases)
        .map_err(|e| format!("cannot allocate {phases} oversampling phases: {e}"))?;
    for phase in 0..phases {
        let offset = phase as f64 / phases as f64;
        let mut row = Vec::new();
        row.try_reserve_exact(taps)
            .map_err(|e| format!("cannot allocate {taps}-tap interpolation row: {e}"))?;
        row.resize(taps, 0.0f64);
        let mut sum = 0.0;
        for (index, tap) in row.iter_mut().enumerate() {
            let distance = index as f64 - half as f64;
            let argument = offset - distance;
            let sinc = if argument == 0.0 {
                1.0
            } else {
                (PI * argument).sin() / (PI * argument)
            };
            let edge = (distance / radius).abs().min(1.0);
            let shaped = if window == 0.0 {
                1.0
            } else {
                (ln_bessel_zero(window * (1.0 - edge * edge).max(0.0).sqrt()) - ln_scale).exp()
            };
            *tap = sinc * shaped;
            sum += *tap;
        }
        if sum != 0.0 {
            for tap in row.iter_mut() {
                *tap /= sum;
            }
        }
        rows.push(row);
    }
    Ok(rows)
}

/// The greatest amplitude the continuous signal reaches at each frame, read
/// through the oversampling kernel across the active compute topology.
fn true_peak_envelope(
    planes: &[Vec<f64>],
    channels: usize,
    kernel: &[Vec<f64>],
    topology: &crate::media_pipeline::compute::ComputeTopology,
) -> Vec<f64> {
    if planes.is_empty() || channels == 0 || kernel.is_empty() {
        return Vec::new();
    }
    let active_channels = channels.min(planes.len());
    let half = kernel[0].len() / 2;
    let length = planes[0].len();
    if length == 0 {
        return Vec::new();
    }
    let channel_indices: Vec<usize> = (0..active_channels).collect();
    let per_channel = crate::media_pipeline::compute::parallel_map(
        topology,
        "loudness-normalizer-true-peak",
        &channel_indices,
        |&ch| {
            let plane = &planes[ch];
            let mut env = vec![0.0f64; length];
            for (frame, slot) in env.iter_mut().enumerate() {
                let mut peak = plane[frame].abs();
                for row in kernel {
                    let mut contribution = 0.0;
                    for (tap, weight) in row.iter().enumerate() {
                        let source = frame as isize + tap as isize - half as isize;
                        if source >= 0 && (source as usize) < plane.len() {
                            contribution += plane[source as usize] * *weight;
                        }
                    }
                    peak = peak.max(contribution.abs());
                }
                *slot = peak;
            }
            env
        },
    )
    .0;
    let mut envelope = vec![0.0f64; length];
    for ch_env in per_channel {
        for (slot, value) in envelope.iter_mut().zip(ch_env.into_iter()) {
            if value > *slot {
                *slot = value;
            }
        }
    }
    envelope
}

/// The greatest amplitude the continuous signal reaches over one programme.
fn true_peak_amplitude(
    planes: &[Vec<f64>],
    channels: usize,
    kernel: &[Vec<f64>],
    topology: &crate::media_pipeline::compute::ComputeTopology,
) -> f64 {
    true_peak_envelope(planes, channels, kernel, topology)
        .into_iter()
        .fold(0.0f64, f64::max)
}

// ---------------------------------------------------------------------------
// Resource mode and compute topology
// ---------------------------------------------------------------------------

/// The active R16 resource plan for one loudness normalization run.
#[derive(Debug, Clone)]
struct ResourcePlan {
    mode: crate::memory_budget::ResourceMode,
    effective_yolo: bool,
    cpu_cores: usize,
    effective_workers: usize,
    memory_ceiling_bytes: Option<u64>,
    system_total_bytes: u64,
    unified_memory: bool,
}

impl ResourcePlan {
    fn resolve(requested_workers: usize, request_yolo: bool) -> Self {
        let capacity = crate::memory_budget::measure_cached();
        let shared = crate::memory_budget::shared_config();
        let mode = if request_yolo {
            crate::memory_budget::ResourceMode::Yolo
        } else {
            shared.mode
        };
        let effective_yolo = mode.is_yolo();
        let mut config = shared;
        config.mode = mode;
        let policy = config.to_policy(capacity);
        let limits = policy.runtime_limits();
        let cpu_cores = limits.cpu_cores.max(1);
        let effective_workers = if requested_workers > 0 {
            requested_workers
        } else {
            match mode {
                crate::memory_budget::ResourceMode::Standard => {
                    limits.parallel_encodes.min(cpu_cores).max(1)
                }
                crate::memory_budget::ResourceMode::Performance => {
                    (cpu_cores.saturating_mul(3) / 4)
                        .max(limits.parallel_encodes)
                        .min(cpu_cores)
                        .max(1)
                }
                crate::memory_budget::ResourceMode::Yolo => cpu_cores,
            }
        };
        let ceiling = policy.system_ceiling();
        let memory_ceiling_bytes =
            if effective_yolo || ceiling == crate::memory_budget::UNBOUNDED_CEILING {
                None
            } else {
                Some(ceiling)
            };
        Self {
            mode,
            effective_yolo,
            cpu_cores,
            effective_workers,
            memory_ceiling_bytes,
            system_total_bytes: capacity.system_total,
            unified_memory: capacity.unified,
        }
    }

    fn topology(&self, workers_override: Option<usize>) -> crate::media_pipeline::compute::ComputeTopology {
        let policy = match self.mode {
            crate::memory_budget::ResourceMode::Standard => {
                crate::media_pipeline::types::MemoryPolicy::Standard
            }
            crate::memory_budget::ResourceMode::Performance => {
                crate::media_pipeline::types::MemoryPolicy::Performance
            }
            crate::memory_budget::ResourceMode::Yolo => {
                crate::media_pipeline::types::MemoryPolicy::Yolo
            }
        };
        let mut topology = crate::media_pipeline::compute::ComputeTopology::discover_with_memory(
            self.system_total_bytes,
            self.memory_ceiling_bytes,
            policy,
            false,
        );
        topology.memory.unified_memory = self.unified_memory;
        topology.default_workers = workers_override.unwrap_or(self.effective_workers).max(1);
        topology
    }

    fn check_working_memory(&self, bytes: u64, scope: &str) -> R<()> {
        let Some(ceiling) = self.memory_ceiling_bytes else {
            return Ok(());
        };
        if bytes > ceiling {
            return Err(format!(
                "{scope} needs ~{bytes} bytes, exceeding the {} memory budget of {ceiling} bytes (select Performance or YOLO mode to lift software budget caps)",
                self.mode.label()
            ));
        }
        Ok(())
    }
}

/// Estimated peak transient working-set bytes for normalizing a single
/// soundtrack of `sample_count` samples across `channels`, plus carried video
/// buffers (`video_bytes`).
fn working_memory_bytes(sample_count: u64, channels: usize, video_bytes: u64) -> u64 {
    let frames = sample_count / (channels.max(1) as u64);
    // Transient buffers live at peak inside `normalize_programme` /
    // `normalize_once` / `limit_to_ceiling`: input `f32` (4B) + active pass
    // `working` `f32` (4B) + `boosted`/`pre_limit` `f32` (4B) + channel `f64`
    // planes (8B) + limited `f32` (4B) = 24 bytes/sample, plus per-frame
    // power/envelope/gain arrays (32 bytes/frame) and any carried video payload.
    sample_count
        .saturating_mul(24)
        .saturating_add(frames.saturating_mul(32))
        .saturating_add(video_bytes)
}

/// Estimated peak transient bytes to read and measure a delivered file on disk
/// (without running the multi-pass normalizer).
fn delivered_measure_memory_bytes(path: &Path) -> R<u64> {
    let probe = probe_source_memory(path, false)?;
    let measure_peak = probe
        .sample_count
        .saturating_mul(16)
        .saturating_add(probe.frames.saturating_mul(24));
    Ok(probe.read_peak_bytes.max(measure_peak))
}

/// Exact resident byte footprint of carried video payloads.
fn video_streams_bytes(
    video_compressed: Option<&crate::audio_io::CompressedVideo>,
    video_decoded: Option<&crate::audio_io::DecodedVideo>,
) -> u64 {
    let compressed = video_compressed.map_or(0u64, |v| {
        let samples: u64 = v
            .samples
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.len() as u64));
        samples
            .saturating_add(v.config_record.len() as u64)
            .saturating_add((v.durations.len() as u64).saturating_mul(4))
            .saturating_add((v.composition_offsets.len() as u64).saturating_mul(4))
            .saturating_add(v.keyframes.len() as u64)
            .saturating_add(
                v.pts_ms
                    .as_ref()
                    .map_or(0u64, |pts| (pts.len() as u64).saturating_mul(8)),
            )
    });
    let decoded = video_decoded.map_or(0u64, |v| {
        v.frames
            .iter()
            .fold(0u64, |acc, f| acc.saturating_add(f.len() as u64))
    });
    compressed.saturating_add(decoded)
}

/// Exact resident byte footprint of video payloads carried on a `MediaProgram`.
fn video_program_bytes(program: &crate::audio_io::MediaProgram) -> u64 {
    video_streams_bytes(
        program.video_compressed.as_ref(),
        program.video_decoded.as_ref(),
    )
}

/// Lightweight header-only memory estimate computed before reading any audio
/// payload into RAM.
#[derive(Debug, Clone, Copy)]
struct SourceMemoryProbe {
    read_peak_bytes: u64,
    work_peak_bytes: u64,
    sample_count: u64,
    frames: u64,
}

impl SourceMemoryProbe {
    fn peak_bytes(self) -> u64 {
        self.read_peak_bytes.max(self.work_peak_bytes)
    }
}

fn read_prefix(file: &mut std::fs::File, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut read = 0usize;
    while read < buf.len() {
        let n = file.read(&mut buf[read..])?;
        if n == 0 {
            break;
        }
        read += n;
    }
    Ok(read)
}

fn probe_wav_header(
    file: &mut std::fs::File,
    file_bytes: u64,
    source: &Path,
) -> R<Option<(u64, usize)>> {
    file.seek(SeekFrom::Start(12))
        .map_err(|e| format!("{}: {e}", source.display()))?;
    let mut channels: Option<usize> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut data_bytes: Option<u64> = None;
    let mut pos = 12u64;
    let mut chunks_scanned = 0usize;
    while pos + 8 <= file_bytes && chunks_scanned < 256 {
        chunks_scanned += 1;
        let mut hdr = [0u8; 8];
        if file.read_exact(&mut hdr).is_err() {
            break;
        }
        pos += 8;
        let size = u64::from(u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
        if size > file_bytes.saturating_sub(pos) {
            return Err(format!(
                "{}: WAV chunk size ({size} bytes) exceeds file size ({file_bytes} bytes)",
                source.display()
            ));
        }
        match &hdr[0..4] {
            b"fmt " if size >= 16 => {
                let mut fmt = [0u8; 16];
                file.read_exact(&mut fmt)
                    .map_err(|e| format!("{}: {e}", source.display()))?;
                channels = Some(usize::from(u16::from_le_bytes([fmt[2], fmt[3]])));
                bits_per_sample = Some(u16::from_le_bytes([fmt[14], fmt[15]]));
                let rem = size - 16 + (size & 1);
                if rem > 0 {
                    file.seek(SeekFrom::Current(rem as i64))
                        .map_err(|e| format!("{}: {e}", source.display()))?;
                }
            }
            b"data" => {
                data_bytes = Some(size);
                let skip = size + (size & 1);
                if skip > 0 {
                    file.seek(SeekFrom::Current(skip as i64))
                        .map_err(|e| format!("{}: {e}", source.display()))?;
                }
            }
            _ => {
                let skip = size + (size & 1);
                if skip > 0 {
                    file.seek(SeekFrom::Current(skip as i64))
                        .map_err(|e| format!("{}: {e}", source.display()))?;
                }
            }
        }
        pos = pos.saturating_add(size).saturating_add(size & 1);
        if channels.is_some() && bits_per_sample.is_some() && data_bytes.is_some() {
            break;
        }
    }
    if let (Some(ch), Some(bits), Some(data_len)) = (channels, bits_per_sample, data_bytes) {
        if ch > 0 && bits >= 8 {
            let bytes_per_sample = u64::from(bits / 8).max(1);
            return Ok(Some((data_len / bytes_per_sample, ch)));
        }
    }
    Ok(None)
}

fn probe_aiff_header(
    file: &mut std::fs::File,
    file_bytes: u64,
    source: &Path,
) -> R<Option<(u64, usize)>> {
    file.seek(SeekFrom::Start(12))
        .map_err(|e| format!("{}: {e}", source.display()))?;
    let mut pos = 12u64;
    let mut chunks_scanned = 0usize;
    while pos + 8 <= file_bytes && chunks_scanned < 256 {
        chunks_scanned += 1;
        let mut hdr = [0u8; 8];
        if file.read_exact(&mut hdr).is_err() {
            break;
        }
        pos += 8;
        let size = u64::from(u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
        if size > file_bytes.saturating_sub(pos) {
            break;
        }
        if &hdr[0..4] == b"COMM" && size >= 6 {
            let mut comm = [0u8; 6];
            file.read_exact(&mut comm)
                .map_err(|e| format!("{}: {e}", source.display()))?;
            let ch = usize::from(u16::from_be_bytes([comm[0], comm[1]]));
            let frames = u64::from(u32::from_be_bytes([comm[2], comm[3], comm[4], comm[5]]));
            if ch > 0 {
                return Ok(Some((frames.saturating_mul(ch as u64), ch)));
            }
            break;
        }
        let skip = size + (size & 1);
        if skip > 0 {
            file.seek(SeekFrom::Current(skip as i64))
                .map_err(|e| format!("{}: {e}", source.display()))?;
        }
        pos = pos.saturating_add(skip);
    }
    Ok(None)
}

fn probe_flac_header(file: &mut std::fs::File) -> Option<(u64, usize)> {
    file.seek(SeekFrom::Start(4)).ok()?;
    let mut block = [0u8; 38];
    file.read_exact(&mut block).ok()?;
    let block_type = block[0] & 0x7F;
    let len = ((block[1] as usize) << 16) | ((block[2] as usize) << 8) | (block[3] as usize);
    if block_type != 0 || len < 34 {
        return None;
    }
    let info = &block[4..38];
    let channels = usize::from(((info[12] >> 1) & 0x07) + 1);
    let total_samples = ((u64::from(info[13] & 0x0F)) << 32)
        | (u64::from(info[14]) << 24)
        | (u64::from(info[15]) << 16)
        | (u64::from(info[16]) << 8)
        | u64::from(info[17]);
    if total_samples > 0 {
        Some((total_samples.saturating_mul(channels as u64), channels))
    } else {
        None
    }
}

/// Probe `source` using only file metadata and small container/stream headers
/// so oversized inputs are refused before reading full payloads into RAM.
fn probe_source_memory(source: &Path, downmix_requested: bool) -> R<SourceMemoryProbe> {
    let meta = std::fs::metadata(source).map_err(|e| format!("{}: {e}", source.display()))?;
    if !meta.is_file() {
        return Err(format!("{}: source is not a regular file", source.display()));
    }
    let file_bytes = meta.len();
    let mut file = std::fs::File::open(source).map_err(|e| format!("{}: {e}", source.display()))?;
    let mut head = [0u8; 16];
    let head_len = read_prefix(&mut file, &mut head)
        .map_err(|e| format!("{}: {e}", source.display()))?;
    let prefix = &head[..head_len];

    let apply_dims = |sample_count: u64, channels: usize, read_multiplier: u64| -> SourceMemoryProbe {
        let frames = sample_count / (channels.max(1) as u64);
        let decoded_pcm_bytes = sample_count.saturating_mul(4);
        let read_peak_bytes = file_bytes
            .saturating_mul(read_multiplier)
            .saturating_add(decoded_pcm_bytes);
        let (eff_samples, eff_channels) = if downmix_requested && channels > 2 {
            (frames.saturating_mul(2), 2)
        } else {
            (sample_count, channels)
        };
        let work_peak_bytes = working_memory_bytes(eff_samples, eff_channels, 0)
            .max(decoded_pcm_bytes.saturating_add(eff_samples.saturating_mul(4)));
        SourceMemoryProbe {
            read_peak_bytes,
            work_peak_bytes,
            sample_count: eff_samples,
            frames,
        }
    };

    if prefix.len() >= 12 && &prefix[..4] == b"RIFF" && &prefix[8..12] == b"WAVE" {
        if let Some((samples, ch)) = probe_wav_header(&mut file, file_bytes, source)? {
            // `audio_mastering::read_wave` reads file bytes and extracts the
            // data chunk before decoding to f32 samples.
            return Ok(apply_dims(samples, ch, 2));
        }
    } else if prefix.len() >= 12
        && &prefix[..4] == b"FORM"
        && (&prefix[8..12] == b"AIFF" || &prefix[8..12] == b"AIFC")
    {
        if let Some((samples, ch)) = probe_aiff_header(&mut file, file_bytes, source)? {
            return Ok(apply_dims(samples, ch, 1));
        }
    } else if prefix.len() >= 4 && &prefix[..4] == b"fLaC" {
        if let Some((samples, ch)) = probe_flac_header(&mut file) {
            return Ok(apply_dims(samples, ch, 1));
        }
    }

    // Compressed elementary streams and video containers whose full decoded PCM
    // length is discovered on decode: reserve a conservative pre-read footprint
    // upfront (so oversized files never start reading), then sync to the exact
    // decoded footprint immediately after `read_media`.
    let compressed_audio = (prefix.len() >= 4 && &prefix[..4] == b"OggS")
        || prefix.starts_with(b"ID3")
        || (prefix.len() >= 7 && prefix[0] == 0x0B && prefix[1] == 0x77)
        || (prefix.len() >= 2 && prefix[0] == 0xFF && (prefix[1] & 0xE0) == 0xE0);
    let read_peak_bytes = if compressed_audio {
        file_bytes.saturating_mul(4)
    } else {
        file_bytes.saturating_mul(2)
    };
    Ok(SourceMemoryProbe {
        read_peak_bytes,
        work_peak_bytes: read_peak_bytes,
        sample_count: 0,
        frames: 0,
    })
}

/// Outcome of growing an active reservation after decoding a compressed file.
enum ResizeFailure {
    /// The file alone cannot fit under the active ceiling (fail immediately).
    OverCeiling(String),
    /// Another concurrent worker in this batch currently holds the needed
    /// headroom; caller should drop decoded buffers, release, and re-acquire.
    Contention,
}

#[derive(Debug, Default)]
struct BatchMemoryState {
    reserved_bytes: u64,
    active_leases: usize,
    peak_reserved_bytes: u64,
}

/// Aggregate R16 memory coordinator shared across all concurrent workers of one
/// normalization run, backed by the process-wide `memory_budget::BudgetLease`
/// residency ledger.
///
/// In Standard and Performance modes:
/// - Any single file whose required memory exceeds the ceiling (or available
///   process headroom when no other batch worker is active) is refused before
///   reading or allocating.
/// - Concurrent batch workers wait on a condition variable when aggregate
///   in-flight reservations would exceed the ceiling, so combined transient
///   memory never crosses the active policy bound.
///
/// In YOLO mode, software budget caps are lifted per R16.
struct BatchMemoryCoordinator {
    mode_label: &'static str,
    ceiling_bytes: Option<u64>,
    yolo: bool,
    state: Mutex<BatchMemoryState>,
    released: Condvar,
}

impl BatchMemoryCoordinator {
    fn new(plan: &ResourcePlan) -> Self {
        Self {
            mode_label: plan.mode.label(),
            ceiling_bytes: plan.memory_ceiling_bytes,
            yolo: plan.effective_yolo,
            state: Mutex::new(BatchMemoryState::default()),
            released: Condvar::new(),
        }
    }

    fn acquire<'a>(&'a self, scope: &str, bytes: u64) -> R<BatchMemoryReservation<'a>> {
        if self.yolo || bytes == 0 {
            return Ok(BatchMemoryReservation::uncapped(self));
        }
        let Some(ceiling) = self.ceiling_bytes else {
            return Ok(BatchMemoryReservation::uncapped(self));
        };
        if bytes > ceiling {
            return Err(format!(
                "{scope} needs ~{bytes} bytes, exceeding the {} memory budget of {ceiling} bytes (select Performance or YOLO mode to lift software budget caps)",
                self.mode_label
            ));
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let next_total = state.reserved_bytes.saturating_add(bytes);
            if next_total > ceiling {
                if state.active_leases > 0 {
                    state = self.released.wait(state).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                return Err(format!(
                    "{scope} needs ~{bytes} bytes, exceeding the {} memory budget of {ceiling} bytes (select Performance or YOLO mode to lift software budget caps)",
                    self.mode_label
                ));
            }
            match crate::memory_budget::BudgetLease::reserve(scope, bytes, false) {
                Ok(lease) => {
                    state.reserved_bytes = next_total;
                    state.active_leases += 1;
                    if state.reserved_bytes > state.peak_reserved_bytes {
                        state.peak_reserved_bytes = state.reserved_bytes;
                    }
                    return Ok(BatchMemoryReservation {
                        coordinator: self,
                        lease,
                        reserved_bytes: bytes,
                        active: true,
                    });
                }
                Err(err) => {
                    if state.active_leases > 0 {
                        state = self.released.wait(state).unwrap_or_else(|e| e.into_inner());
                        continue;
                    }
                    return Err(format!(
                        "{err} (select Performance or YOLO mode to lift software budget caps)"
                    ));
                }
            }
        }
    }

    #[cfg(test)]
    fn peak_reserved_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .peak_reserved_bytes
    }

    #[cfg(test)]
    fn current_reserved_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reserved_bytes
    }
}

/// RAII reservation held by one in-flight file inside a [`BatchMemoryCoordinator`].
struct BatchMemoryReservation<'a> {
    coordinator: &'a BatchMemoryCoordinator,
    lease: crate::memory_budget::BudgetLease,
    reserved_bytes: u64,
    active: bool,
}

impl<'a> BatchMemoryReservation<'a> {
    fn uncapped(coordinator: &'a BatchMemoryCoordinator) -> Self {
        Self {
            coordinator,
            lease: crate::memory_budget::BudgetLease::empty(),
            reserved_bytes: 0,
            active: false,
        }
    }

    fn resize(&mut self, scope: &str, new_bytes: u64) -> Result<(), ResizeFailure> {
        if self.coordinator.yolo {
            return Ok(());
        }
        let Some(ceiling) = self.coordinator.ceiling_bytes else {
            return Ok(());
        };
        if new_bytes == self.reserved_bytes {
            return Ok(());
        }
        if new_bytes > ceiling {
            return Err(ResizeFailure::OverCeiling(format!(
                "{scope} needs ~{new_bytes} bytes, exceeding the {} memory budget of {ceiling} bytes (select Performance or YOLO mode to lift software budget caps)",
                self.coordinator.mode_label
            )));
        }
        let mut state = self
            .coordinator
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if new_bytes < self.reserved_bytes {
            let freed = self.reserved_bytes - new_bytes;
            let _ = self.lease.resize(scope, new_bytes, false);
            state.reserved_bytes = state.reserved_bytes.saturating_sub(freed);
            self.reserved_bytes = new_bytes;
            self.coordinator.released.notify_all();
            return Ok(());
        }
        let delta = new_bytes - self.reserved_bytes;
        let next_total = state.reserved_bytes.saturating_add(delta);
        if next_total > ceiling {
            if state.active_leases > 1 {
                return Err(ResizeFailure::Contention);
            }
            return Err(ResizeFailure::OverCeiling(format!(
                "{scope} needs ~{new_bytes} bytes, exceeding the {} memory budget of {ceiling} bytes (select Performance or YOLO mode to lift software budget caps)",
                self.coordinator.mode_label
            )));
        }
        match self.lease.resize(scope, new_bytes, false) {
            Ok(()) => {
                state.reserved_bytes = next_total;
                if state.reserved_bytes > state.peak_reserved_bytes {
                    state.peak_reserved_bytes = state.reserved_bytes;
                }
                self.reserved_bytes = new_bytes;
                Ok(())
            }
            Err(err) => {
                if state.active_leases > 1 {
                    Err(ResizeFailure::Contention)
                } else {
                    Err(ResizeFailure::OverCeiling(format!(
                        "{err} (select Performance or YOLO mode to lift software budget caps)"
                    )))
                }
            }
        }
    }
}

impl Drop for BatchMemoryReservation<'_> {
    fn drop(&mut self) {
        self.lease.release();
        if self.active {
            let mut state = self
                .coordinator
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            state.reserved_bytes = state.reserved_bytes.saturating_sub(self.reserved_bytes);
            state.active_leases = state.active_leases.saturating_sub(1);
            self.active = false;
            self.reserved_bytes = 0;
            self.coordinator.released.notify_all();
        }
    }
}

// ---------------------------------------------------------------------------
// The measurement
// ---------------------------------------------------------------------------

/// What one programme measures to, before or after normalization.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Measurement {
    /// The gated average loudness over the whole programme.
    pub integrated_lufs: Option<f64>,
    /// The loudness range of the short-term distribution (EBU Tech 3342).
    pub range_lu: Option<f64>,
    /// The greatest momentary loudness.
    pub max_momentary_lufs: Option<f64>,
    /// The greatest short-term loudness.
    pub max_short_term_lufs: Option<f64>,
    /// The greatest oversampled peak, on the true-peak scale.
    pub true_peak_dbtp: f64,
    /// The greatest sample peak, on the decibel full-scale scale.
    pub sample_peak_dbfs: f64,
    /// The length of the programme, in seconds.
    pub seconds: f64,
    /// The number of gating blocks the programme carries.
    pub blocks: usize,
    /// The number of gating blocks the gate kept.
    pub gated_blocks: usize,
}

/// How one measurement is taken. Every field is a request field.
#[derive(Debug, Clone)]
pub struct MeasureSettings {
    pub momentary_ms: u64,
    pub short_term_ms: u64,
    pub hop_ms: u64,
    pub absolute_gate_lu: f64,
    pub relative_gate_lu: f64,
    pub range_relative_gate_lu: f64,
    pub range_low_percentile: f64,
    pub range_high_percentile: f64,
    pub oversample: usize,
    pub peak_kernel_half: usize,
    pub peak_kernel_window: f64,
    /// The rendered position of every channel of the programme, for a layout
    /// no standard channel order covers. Left empty, the published weights of
    /// the channel count are used.
    pub channel_positions: Vec<crate::audio_restoration::LoudnessChannelPosition>,
}

impl Default for MeasureSettings {
    fn default() -> Self {
        Self {
            momentary_ms: 400,
            short_term_ms: 3000,
            hop_ms: 100,
            absolute_gate_lu: -70.0,
            relative_gate_lu: 10.0,
            range_relative_gate_lu: 20.0,
            range_low_percentile: 10.0,
            range_high_percentile: 95.0,
            oversample: 4,
            peak_kernel_half: 8,
            peak_kernel_window: 8.5,
            channel_positions: Vec::new(),
        }
    }
}

/// Split an interleaved soundtrack into one weighted plane per channel.
fn weighted_planes(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    topology: &crate::media_pipeline::compute::ComputeTopology,
) -> R<Vec<Vec<f64>>> {
    if channels == 0 {
        return Err("the soundtrack carries no channels".to_string());
    }
    if samples.is_empty() {
        return Err("the soundtrack carries no samples".to_string());
    }
    if samples.len() % channels != 0 {
        return Err(format!(
            "{} samples do not form whole frames of {channels} channels",
            samples.len()
        ));
    }
    if sample_rate == 0 {
        return Err("the soundtrack carries no sample rate".to_string());
    }
    let frames = samples.len() / channels;
    let indices: Vec<usize> = (0..channels).collect();
    let planes = crate::media_pipeline::compute::parallel_map(
        topology,
        "loudness-normalizer-weight",
        &indices,
        |&index| {
            let mut filter = KWeighting::new(sample_rate);
            let mut plane = Vec::with_capacity(frames);
            for frame in 0..frames {
                plane.push(filter.process(f64::from(samples[frame * channels + index])));
            }
            plane
        },
    )
    .0;
    Ok(planes)
}

/// The weighted power of each frame: the sum over channels of the channel
/// weight times the square of the weighted sample.
fn frame_power(planes: &[Vec<f64>], weights: &[f64]) -> Vec<f64> {
    let length = planes.iter().map(|plane| plane.len()).min().unwrap_or(0);
    let mut power = vec![0.0f64; length];
    for (channel, plane) in planes.iter().enumerate() {
        let weight = weights.get(channel).copied().unwrap_or(1.0);
        if weight == 0.0 {
            continue;
        }
        for (frame, slot) in power.iter_mut().enumerate().take(length) {
            *slot += weight * plane[frame] * plane[frame];
        }
    }
    power
}

/// The mean weighted power over every window of `window` frames strided by
/// `hop` frames, in chronological order.
///
/// When `hop < window` (such as 400 ms gating blocks at a 100 ms hop, i.e.,
/// 75% overlap), the sliding sum updates incrementally by removing the
/// outgoing `[start - hop..start]` slice and adding the incoming
/// `[start + window - hop..start + window]` slice, periodically resumming from
/// scratch so floating-point drift cannot accumulate.
fn window_mean_powers(power: &[f64], window: usize, hop: usize) -> Vec<f64> {
    if window == 0 || power.len() < window {
        return Vec::new();
    }
    let hop = hop.max(1);
    let count = (power.len() - window) / hop + 1;
    let mut means = Vec::with_capacity(count);
    let mut sum: f64 = power[..window].iter().sum();
    let mut start = 0usize;
    let mut since_reset = 0usize;
    loop {
        means.push((sum / window as f64).max(0.0));
        start += hop;
        if start + window > power.len() {
            break;
        }
        if hop < window {
            sum -= power[start - hop..start].iter().sum::<f64>();
            sum += power[start + window - hop..start + window]
                .iter()
                .sum::<f64>();
            since_reset += 1;
            if since_reset >= 4096 {
                sum = power[start..start + window].iter().sum();
                since_reset = 0;
            }
        } else {
            sum = power[start..start + window].iter().sum();
        }
    }
    means
}

/// The percentile of a sorted slice, by linear interpolation between the two
/// neighbouring order statistics.
fn percentile(sorted: &[f64], fraction: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let position = (fraction.clamp(0.0, 100.0) / 100.0) * (sorted.len() - 1) as f64;
    let low = position.floor() as usize;
    let high = position.ceil() as usize;
    if low == high {
        return sorted.get(low).copied();
    }
    let share = position - low as f64;
    Some(sorted[low] + (sorted[high] - sorted[low]) * share)
}

/// ITU-R BS.1770-4 two-stage gating over overlapping block mean-square powers.
///
/// Stage 1 drops every block at or below the absolute gate (-70 LUFS).
/// The relative threshold is computed from the arithmetic mean of the linear
/// mean-square power of the Stage 1 survivors, minus `relative_gate_lu` (10 LU).
/// Stage 2 drops every block below the relative threshold, and integrated
/// loudness is computed from the linear mean power of the Stage 2 survivors.
pub(crate) fn gate_integrated_powers(block_powers: &[f64], settings: &MeasureSettings) -> (Option<f64>, usize) {
    let abs_passing: Vec<f64> = block_powers
        .iter()
        .copied()
        .filter(|&z| loudness_of(z).is_some_and(|lufs| lufs > settings.absolute_gate_lu))
        .collect();
    if abs_passing.is_empty() {
        return (None, 0);
    }
    let abs_mean_power = abs_passing.iter().sum::<f64>() / abs_passing.len() as f64;
    let Some(abs_mean_lufs) = loudness_of(abs_mean_power) else {
        return (None, 0);
    };
    let rel_threshold = abs_mean_lufs - settings.relative_gate_lu;
    let rel_passing: Vec<f64> = abs_passing
        .into_iter()
        .filter(|&z| loudness_of(z).is_some_and(|lufs| lufs >= rel_threshold))
        .collect();
    if rel_passing.is_empty() {
        return (None, 0);
    }
    let gated_mean_power = rel_passing.iter().sum::<f64>() / rel_passing.len() as f64;
    (loudness_of(gated_mean_power), rel_passing.len())
}

/// Apply EBU Tech 3342 two-stage LRA gating (absolute gate followed by the
/// relative LRA gate, -20 LU by default, computed in the linear power domain)
/// and return the surviving block loudness values sorted ascending for
/// percentile extraction.
fn gated_lra_sorted_lufs(block_powers: &[f64], settings: &MeasureSettings) -> Vec<f64> {
    let abs_passing: Vec<f64> = block_powers
        .iter()
        .copied()
        .filter(|&z| loudness_of(z).is_some_and(|lufs| lufs > settings.absolute_gate_lu))
        .collect();
    if abs_passing.is_empty() {
        return Vec::new();
    }
    let abs_mean_power = abs_passing.iter().sum::<f64>() / abs_passing.len() as f64;
    let Some(abs_mean_lufs) = loudness_of(abs_mean_power) else {
        return Vec::new();
    };
    let rel_threshold = abs_mean_lufs - settings.range_relative_gate_lu;
    let mut distribution: Vec<f64> = abs_passing
        .into_iter()
        .filter_map(|z| loudness_of(z).filter(|&lufs| lufs >= rel_threshold))
        .collect();
    distribution.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    distribution
}

/// The two peak readings a delivery carries: the oversampled true peak on the
/// true-peak scale and the greatest sample peak on the decibel full-scale
/// scale. Both are read on the programme as it stands, before the weighting,
/// because a delivery ceiling is stated against the signal the listener hears
/// and not against the filter that measures its loudness.
#[derive(Debug, Clone, Copy)]
struct Peaks {
    true_peak_dbtp: f64,
    sample_peak_dbfs: f64,
}

/// Read both peak readings of one interleaved programme.
fn peaks_of(
    samples: &[f32],
    channels: usize,
    settings: &MeasureSettings,
    topology: &crate::media_pipeline::compute::ComputeTopology,
) -> R<Peaks> {
    let planes = split_planes(samples, channels);
    let kernel = interpolation_kernel(
        settings.oversample,
        settings.peak_kernel_half,
        settings.peak_kernel_window,
    )?;
    let true_peak = true_peak_amplitude(&planes, channels, &kernel, topology);
    let sample_peak = planes
        .iter()
        .flat_map(|plane| plane.iter())
        .fold(0.0f64, |best, value| best.max(value.abs()));
    Ok(Peaks {
        true_peak_dbtp: decibels_of(true_peak),
        sample_peak_dbfs: decibels_of(sample_peak),
    })
}

/// Measure a programme whose channels are already weighted. The peak readings
/// are read separately, on the programme as it stands.
fn measure_planes(
    planes: &[Vec<f64>],
    channels: usize,
    sample_rate: u32,
    settings: &MeasureSettings,
    peaks: Peaks,
) -> R<Measurement> {
    let weights = measurement_weights_for(channels, &settings.channel_positions)?;
    let power = frame_power(planes, &weights);
    let frames = power.len();
    let momentary = ((sample_rate as u64 * settings.momentary_ms) / 1000).max(1) as usize;
    let short_term = ((sample_rate as u64 * settings.short_term_ms) / 1000).max(1) as usize;
    let hop = ((sample_rate as u64 * settings.hop_ms) / 1000).max(1) as usize;

    let momentary_powers = window_mean_powers(&power, momentary, hop);
    let (integrated_lufs, gated_blocks) = gate_integrated_powers(&momentary_powers, settings);
    let max_momentary = momentary_powers
        .iter()
        .copied()
        .fold(0.0f64, f64::max);
    let max_momentary_lufs = if momentary_powers.is_empty() {
        None
    } else {
        loudness_of(max_momentary)
    };

    let short_term_powers = window_mean_powers(&power, short_term, hop);
    let max_short_term = short_term_powers
        .iter()
        .copied()
        .fold(0.0f64, f64::max);
    let max_short_term_lufs = if short_term_powers.is_empty() {
        None
    } else {
        loudness_of(max_short_term)
    };

    let distribution = gated_lra_sorted_lufs(&short_term_powers, settings);
    let range = match (
        percentile(&distribution, settings.range_low_percentile),
        percentile(&distribution, settings.range_high_percentile),
    ) {
        (Some(low), Some(high)) if high >= low => Some(high - low),
        _ => None,
    };

    Ok(Measurement {
        integrated_lufs,
        range_lu: range,
        max_momentary_lufs,
        max_short_term_lufs,
        true_peak_dbtp: peaks.true_peak_dbtp,
        sample_peak_dbfs: peaks.sample_peak_dbfs,
        seconds: frames as f64 / sample_rate as f64,
        blocks: momentary_powers.len(),
        gated_blocks,
    })
}

/// Check the measurement settings a request carries for mathematical domain
/// validity, without imposing artificial operational upper caps.
pub fn check_measure_settings(settings: &MeasureSettings) -> R<()> {
    if settings.momentary_ms == 0 {
        return Err("the momentary window must be at least 1 millisecond".to_string());
    }
    if settings.short_term_ms == 0 {
        return Err("the short-term window must be at least 1 millisecond".to_string());
    }
    if settings.hop_ms == 0 {
        return Err("the analysis stride must be at least 1 millisecond".to_string());
    }
    if settings.oversample == 0 {
        return Err("the oversampling factor must be at least 1".to_string());
    }
    if settings.peak_kernel_half == 0 {
        return Err("the true-peak kernel half length must be at least 1".to_string());
    }
    if !settings.peak_kernel_window.is_finite() || settings.peak_kernel_window < 0.0 {
        return Err("the true-peak kernel window must be a finite number at least 0".to_string());
    }
    if !settings.absolute_gate_lu.is_finite() {
        return Err("the absolute gate must be a finite number".to_string());
    }
    if !settings.relative_gate_lu.is_finite() || settings.relative_gate_lu < 0.0 {
        return Err("the relative gate step must be a finite number at least 0".to_string());
    }
    if !settings.range_relative_gate_lu.is_finite() || settings.range_relative_gate_lu < 0.0 {
        return Err("the loudness-range relative gate step must be a finite number at least 0".to_string());
    }
    if !settings.range_low_percentile.is_finite()
        || !settings.range_high_percentile.is_finite()
        || !(0.0..=100.0).contains(&settings.range_low_percentile)
        || !(0.0..=100.0).contains(&settings.range_high_percentile)
    {
        return Err("the loudness-range percentiles must sit between 0 and 100".to_string());
    }
    if settings.range_low_percentile >= settings.range_high_percentile {
        return Err(
            "the loudness-range low percentile must sit below the high percentile".to_string(),
        );
    }
    if !settings.channel_positions.is_empty() {
        crate::audio_restoration::speaker_measurement_weights(&settings.channel_positions)
            .map_err(|e| format!("the rendered speaker positions are invalid: {e}"))?;
    }
    Ok(())
}

/// Measure one programme from its interleaved samples under a given topology.
fn measure_with_topology(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    settings: &MeasureSettings,
    topology: &crate::media_pipeline::compute::ComputeTopology,
) -> R<Measurement> {
    if sample_rate < 8000 {
        return Err(format!(
            "a sample rate of {sample_rate} hertz is too low to measure"
        ));
    }
    check_measure_settings(settings)?;
    let planes = weighted_planes(samples, channels, sample_rate, topology)?;
    let peaks = peaks_of(samples, channels, settings, topology)?;
    measure_planes(&planes, channels, sample_rate, settings, peaks)
}

// ---------------------------------------------------------------------------
// The limiter and the range shaping
// ---------------------------------------------------------------------------

/// How the limiter and the range shaping run. Every field is a request field.
#[derive(Debug, Clone)]
pub struct ProcessSettings {
    pub limit: bool,
    pub ceiling_db: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub lookahead_ms: f64,
    pub shape_range: bool,
    pub target_range_lu: f64,
    pub dynamics_ratio: f64,
    pub oversample: usize,
    pub peak_kernel_half: usize,
    pub peak_kernel_window: f64,
}

impl Default for ProcessSettings {
    fn default() -> Self {
        Self {
            limit: true,
            ceiling_db: -1.0,
            attack_ms: 5.0,
            release_ms: 50.0,
            lookahead_ms: 10.0,
            shape_range: false,
            target_range_lu: 0.0,
            dynamics_ratio: 2.0,
            oversample: 4,
            peak_kernel_half: 8,
            peak_kernel_window: 8.5,
        }
    }
}

/// What the ceiling stage did to one programme.
#[derive(Debug, Clone, Copy)]
struct CeilingReceipt {
    /// The greatest attenuation the envelope follower applied, as a decibel reading.
    reduction_db: f64,
    /// The static correction the follower could not make, as a decibel reading.
    trim_db: f64,
}

/// The one-pole coefficient of an envelope follower at one time constant.
fn follower_coefficient(sample_rate: u32, milliseconds: f64) -> f64 {
    if milliseconds <= 0.0 {
        return 0.0;
    }
    let frames = (sample_rate as f64 * milliseconds) / 1000.0;
    (-1.0 / frames).exp()
}

/// Split one interleaved programme into its channel planes.
fn split_planes(samples: &[f32], channels: usize) -> Vec<Vec<f64>> {
    (0..channels)
        .map(|channel| {
            samples
                .iter()
                .skip(channel)
                .step_by(channels)
                .map(|value| f64::from(*value))
                .collect()
        })
        .collect()
}

/// Narrow a loudness range toward a requested range with a chronological
/// downward-only dynamics stage governed by `settings.dynamics_ratio`.
///
/// The stage measures chronological momentary loudness blocks along the
/// timeline, derives the compression threshold from the active gated loudness
/// distribution and `target_range_lu`, and applies downward attenuation in dB
/// proportional to `(1 - 1 / dynamics_ratio)` wherever the chronological
/// programme loudness exceeds the threshold. Quiet passages below threshold
/// stay at unity gain so silence is never amplified, and `dynamics_ratio == 1`
/// applies zero attenuation.
fn shape_range(
    power: &[f64],
    sample_rate: u32,
    settings: &ProcessSettings,
    measurement: &MeasureSettings,
    current_range: Option<f64>,
) -> R<(Vec<f64>, Option<f64>)> {
    if !settings.shape_range {
        return Ok((Vec::new(), None));
    }
    let Some(current) = current_range else {
        return Ok((Vec::new(), None));
    };
    if settings.target_range_lu > 0.0 && current <= settings.target_range_lu {
        return Ok((Vec::new(), None));
    }
    let ratio = settings.dynamics_ratio;
    if !ratio.is_finite() || ratio < 1.0 {
        return Err("the dynamics ratio must be a finite number at least 1".to_string());
    }
    if (ratio - 1.0).abs() <= 1e-12 {
        return Ok((Vec::new(), Some(ratio)));
    }

    let momentary = ((sample_rate as u64 * measurement.momentary_ms) / 1000).max(1) as usize;
    let hop = ((sample_rate as u64 * measurement.hop_ms) / 1000).max(1) as usize;
    let chronological_powers = window_mean_powers(power, momentary, hop);
    if chronological_powers.is_empty() {
        return Ok((Vec::new(), None));
    }

    // Use EBU Tech 3342 gated percentiles of the momentary loudness series so
    // the threshold tracks active programme levels without being pulled down
    // by silence.
    let gated_sorted = gated_lra_sorted_lufs(&chronological_powers, measurement);
    let (Some(low), Some(high)) = (
        percentile(&gated_sorted, measurement.range_low_percentile),
        percentile(&gated_sorted, measurement.range_high_percentile),
    ) else {
        return Ok((Vec::new(), None));
    };
    let spread = (high - low).max(0.0);
    if spread <= 1e-6 {
        return Ok((Vec::new(), Some(ratio)));
    }

    let depth = 1.0 - 1.0 / ratio;
    let threshold = if settings.target_range_lu > 0.0 && ratio * settings.target_range_lu >= spread {
        low + (ratio * settings.target_range_lu - spread) / (ratio - 1.0)
    } else {
        low
    };

    // Map each chronological momentary block to its timeline centre frame and
    // linearly interpolate between adjacent block centres so attenuation acts
    // strictly in chronological order at the loud passages.
    let chronological_lufs: Vec<f64> = chronological_powers
        .iter()
        .map(|&z| loudness_of(z).unwrap_or(f64::NEG_INFINITY))
        .collect();
    let half_window = momentary / 2;
    let block_count = chronological_lufs.len();
    let mut gains = vec![1.0f64; power.len()];
    for (frame, slot) in gains.iter_mut().enumerate() {
        let loudness = if block_count == 1 || frame <= half_window {
            chronological_lufs[0]
        } else {
            let shifted = frame - half_window;
            let idx = shifted / hop;
            if idx + 1 >= block_count {
                chronological_lufs[block_count - 1]
            } else {
                let frac = (shifted % hop) as f64 / hop as f64;
                let a = chronological_lufs[idx];
                let b = chronological_lufs[idx + 1];
                if a.is_finite() && b.is_finite() {
                    a + (b - a) * frac
                } else if a.is_finite() {
                    a
                } else {
                    b
                }
            }
        };
        if loudness.is_finite() && loudness > threshold {
            let excess_lu = loudness - threshold;
            let atten_db = excess_lu * depth;
            *slot = amplitude_of(-atten_db);
        }
    }

    // Smooth the gain trajectory with the configured attack and release time
    // constants so transitions stay free of clicks and zipper noise.
    let attack = follower_coefficient(sample_rate, settings.attack_ms);
    let release = follower_coefficient(sample_rate, settings.release_ms);
    let mut smoothed = gains[0];
    let mut carried = Vec::with_capacity(gains.len());
    for gain in gains {
        let coefficient = if gain < smoothed { attack } else { release };
        smoothed = coefficient * smoothed + (1.0 - coefficient) * gain;
        carried.push(smoothed);
    }
    Ok((carried, Some(ratio)))
}

/// Hold one programme under a true-peak ceiling with a look-ahead limiter.
///
/// The envelope of the continuous signal is read ahead by the look-ahead time,
/// so the attenuation is already in place when the peak arrives. The envelope
/// follower decides how fast the attenuation falls and recovers, and a final
/// static correction guarantees the ceiling even when the follower cannot fall
/// fast enough for one peak.
fn limit_to_ceiling(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    settings: &ProcessSettings,
    measurement: &MeasureSettings,
    topology: &crate::media_pipeline::compute::ComputeTopology,
) -> R<(Vec<f32>, CeilingReceipt)> {
    let ceiling = amplitude_of(settings.ceiling_db);
    let planes = split_planes(samples, channels);
    let kernel = interpolation_kernel(
        measurement.oversample,
        measurement.peak_kernel_half,
        measurement.peak_kernel_window,
    )?;
    let envelope = true_peak_envelope(&planes, channels, &kernel, topology);
    drop(planes);
    let lookahead = ((sample_rate as f64 * settings.lookahead_ms) / 1000.0).round() as usize;
    let attack = follower_coefficient(sample_rate, settings.attack_ms.max(0.01));
    let release = follower_coefficient(sample_rate, settings.release_ms.max(0.01));

    let frames = samples.len() / channels;
    let greatest = envelope.iter().copied().fold(0.0f64, f64::max);
    let mut gain = if greatest > ceiling && greatest > 0.0 {
        ceiling / greatest
    } else {
        1.0
    };
    let mut min_gain = gain;
    let mut limited = Vec::with_capacity(samples.len());
    for frame in 0..frames {
        let end = (frame + lookahead + 1).min(envelope.len());
        let mut demand = envelope[frame];
        for slot in envelope[frame..end].iter() {
            if *slot > demand {
                demand = *slot;
            }
        }
        let required = if demand > ceiling && demand > 0.0 {
            ceiling / demand
        } else {
            1.0
        };
        let coefficient = if required < gain { attack } else { release };
        gain = coefficient * gain + (1.0 - coefficient) * required;
        if gain < min_gain {
            min_gain = gain;
        }
        for channel in 0..channels {
            limited.push(samples[frame * channels + channel] * gain as f32);
        }
    }

    // Re-check oversampled true peak of the limited waveform so inter-sample
    // peaks cannot slip past the ceiling, applying a static trim backstop if
    // needed.
    drop(envelope);
    let limited_planes = split_planes(&limited, channels);
    let post_true_peak = true_peak_amplitude(&limited_planes, channels, &kernel, topology);
    let trim = if post_true_peak > ceiling && post_true_peak > 0.0 {
        // Apply a tiny f32-rounding guard (~8.7e-6 dB) so casting `trim` to f32
        // cannot nudge the post-trim true peak back slightly above `ceiling`.
        (ceiling / post_true_peak) * (1.0 - 1e-6)
    } else {
        1.0
    };
    if trim < 1.0 {
        for value in limited.iter_mut() {
            *value *= trim as f32;
        }
    }
    let receipt = CeilingReceipt {
        reduction_db: if min_gain.is_finite() && min_gain > 0.0 && min_gain < 1.0 {
            -20.0 * min_gain.log10()
        } else {
            0.0
        },
        trim_db: if trim < 1.0 { -20.0 * trim.log10() } else { 0.0 },
    };
    Ok((limited, receipt))
}

// ---------------------------------------------------------------------------
// The two-pass normalizer
// ---------------------------------------------------------------------------

/// What one pass of the normalizer did.
#[derive(Debug, Clone)]
pub struct PassRecord {
    pub pass: usize,
    pub gain_db: f64,
    pub integrated_lufs: Option<f64>,
    pub true_peak_dbtp: f64,
    pub range_lu: Option<f64>,
}

/// What one file became.
#[derive(Debug, Clone)]
pub struct FileResult {
    pub source: PathBuf,
    pub output: Option<PathBuf>,
    pub track: usize,
    pub channels: usize,
    pub sample_rate: u32,
    pub before: Measurement,
    pub after: Measurement,
    pub gain_db: f64,
    pub passes: Vec<PassRecord>,
    pub limited: bool,
    pub limiter_reduction_db: f64,
    pub ceiling_trim_db: f64,
    pub range_ratio: Option<f64>,
    pub warnings: Vec<String>,
}

impl Measurement {
    fn to_json(&self) -> Value {
        json!({
            "integrated_lufs": self.integrated_lufs,
            "range_lu": self.range_lu,
            "max_momentary_lufs": self.max_momentary_lufs,
            "max_short_term_lufs": self.max_short_term_lufs,
            "true_peak_dbtp": self.true_peak_dbtp,
            "sample_peak_dbfs": self.sample_peak_dbfs,
            "seconds": self.seconds,
            "blocks": self.blocks,
            "gated_blocks": self.gated_blocks,
        })
    }
}

impl FileResult {
    fn to_json(&self) -> Value {
        json!({
            "source": self.source.display().to_string(),
            "output": self.output.as_ref().map(|path| path.display().to_string()),
            "track": self.track,
            "channels": self.channels,
            "sample_rate": self.sample_rate,
            "seconds": self.before.seconds,
            "measured_lufs": self.before.integrated_lufs,
            "output_lufs": self.after.integrated_lufs,
            "applied_gain_db": self.gain_db,
            "true_peak_before_dbtp": self.before.true_peak_dbtp,
            "true_peak_after_dbtp": self.after.true_peak_dbtp,
            "range_before_lu": self.before.range_lu,
            "range_after_lu": self.after.range_lu,
            "max_momentary_lufs": self.after.max_momentary_lufs,
            "max_short_term_lufs": self.after.max_short_term_lufs,
            "passes": self.passes.len(),
            "pass_log": self.passes.iter().map(|pass| json!({
                "pass": pass.pass,
                "gain_db": pass.gain_db,
                "integrated_lufs": pass.integrated_lufs,
                "true_peak_dbtp": pass.true_peak_dbtp,
                "range_lu": pass.range_lu,
            })).collect::<Vec<_>>(),
            "limited": self.limited,
            "limiter_reduction_db": self.limiter_reduction_db,
            "ceiling_trim_db": self.ceiling_trim_db,
            "range_ratio": self.range_ratio,
            "before": self.before.to_json(),
            "after": self.after.to_json(),
            "warnings": self.warnings,
        })
    }
}

/// Everything one request asked for.
#[derive(Debug, Clone)]
pub struct Request {
    pub sources: Vec<PathBuf>,
    pub output: Option<PathBuf>,
    pub output_directory: Option<PathBuf>,
    pub report: Option<PathBuf>,
    pub name_template: String,
    pub profile: String,
    pub track: Option<usize>,
    pub downmix: bool,
    pub format: Option<String>,
    pub resolved_format: Option<AudioFormat>,
    pub bitrate_kbps: u32,
    pub overwrite: bool,
    pub strip_metadata: bool,
    pub workers: usize,
    pub yolo: bool,
    pub measure: MeasureSettings,
    pub process: ProcessSettings,
    pub target_lufs: f64,
    pub tolerance_lu: f64,
    pub max_passes: usize,
}

/// The loudness a profile asks for, or the one the request names.
fn resolve_loudness(profile: &str, named: Option<f64>) -> R<f64> {
    if let Some(value) = named {
        if !value.is_finite() {
            return Err("the target loudness must be a finite number".to_string());
        }
        return Ok(value);
    }
    profile_loudness(profile).ok_or_else(|| {
        format!(
            "the {profile} profile carries no target loudness, so the request must name target_lufs"
        )
    })
}

/// The true-peak ceiling a profile asks for, or the one the request names.
fn resolve_ceiling(profile: &str, named: Option<f64>) -> R<f64> {
    if let Some(value) = named {
        if !value.is_finite() {
            return Err("the true-peak ceiling must be a finite number".to_string());
        }
        return Ok(value);
    }
    profile_ceiling(profile).ok_or_else(|| {
        format!(
            "the {profile} profile carries no true-peak ceiling, so the request must name ceiling_db"
        )
    })
}

/// Collapse a multichannel soundtrack to two channels with the standard
/// centre-attenuated fold-down.
fn downmix(samples: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 2 {
        return samples.to_vec();
    }
    let frames = samples.len() / channels;
    let share = 1.0 / 2.0f64.sqrt();
    let mut out = Vec::with_capacity(frames * 2);
    for frame in 0..frames {
        let left = f64::from(samples[frame * channels]);
        let right = f64::from(samples[frame * channels + 1]);
        let centre = if channels >= 3 {
            f64::from(samples[frame * channels + 2])
        } else {
            0.0
        };
        let mut surround = 0.0;
        let mut count = 0usize;
        for channel in 3..channels {
            surround += f64::from(samples[frame * channels + channel]);
            count += 1;
        }
        let surround = if count == 0 { 0.0 } else { surround / count as f64 };
        out.push((left + share * centre + share * surround) as f32);
        out.push((right + share * centre + share * surround) as f32);
    }
    out
}

/// One normalizing pass over one programme: apply the gain, narrow the range
/// when the request asks, hold the ceiling when requested, and measure the
/// pass working output.
fn normalize_once(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    gain_db: f64,
    request: &Request,
    topology: &crate::media_pipeline::compute::ComputeTopology,
) -> R<(Vec<f32>, Measurement, CeilingReceipt, Option<f64>)> {
    let gain = amplitude_of(gain_db) as f32;
    let boosted: Vec<f32> = if (f64::from(gain) - 1.0).abs() < f64::EPSILON {
        samples.to_vec()
    } else {
        samples.iter().map(|value| *value * gain).collect()
    };
    let planes = weighted_planes(&boosted, channels, sample_rate, topology)?;
    let weights = measurement_weights_for(channels, &request.measure.channel_positions)?;
    let power = frame_power(&planes, &weights);
    let peaks = peaks_of(&boosted, channels, &request.measure, topology)?;
    let boosted_reading =
        measure_planes(&planes, channels, sample_rate, &request.measure, peaks)?;
    drop(planes);

    let (shaped, ratio) = shape_range(
        &power,
        sample_rate,
        &request.process,
        &request.measure,
        boosted_reading.range_lu,
    )?;
    drop(power);
    let pre_limit = if !shaped.is_empty() {
        let mut mixed = boosted;
        for (frame, frame_gain) in shaped.iter().enumerate() {
            let g = *frame_gain as f32;
            for channel in 0..channels {
                let index = frame * channels + channel;
                if index < mixed.len() {
                    mixed[index] *= g;
                }
            }
        }
        mixed
    } else {
        boosted
    };
    let (working, receipt) = if request.process.limit {
        limit_to_ceiling(
            &pre_limit,
            channels,
            sample_rate,
            &request.process,
            &request.measure,
            topology,
        )?
    } else {
        (
            pre_limit,
            CeilingReceipt {
                reduction_db: 0.0,
                trim_db: 0.0,
            },
        )
    };

    let delivered_planes = weighted_planes(&working, channels, sample_rate, topology)?;
    let delivered_peaks = peaks_of(&working, channels, &request.measure, topology)?;
    let delivered = measure_planes(
        &delivered_planes,
        channels,
        sample_rate,
        &request.measure,
        delivered_peaks,
    )?;
    Ok((working, delivered, receipt, ratio))
}

/// Run the two-pass loop over one programme until it sits inside the requested
/// tolerance or the pass budget runs out.
fn normalize_programme(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    request: &Request,
    topology: &crate::media_pipeline::compute::ComputeTopology,
) -> R<(FileResult, Vec<f32>)> {
    let before = measure_with_topology(samples, channels, sample_rate, &request.measure, topology)?;
    let integrated = before.integrated_lufs.ok_or_else(|| {
        "the programme is silent, so no loudness target can be reached".to_string()
    })?;
    let mut gain_db = request.target_lufs - integrated;
    let mut passes: Vec<PassRecord> = Vec::new();
    let mut working = Vec::new();
    let mut measured = before.clone();
    let mut receipt = CeilingReceipt {
        reduction_db: 0.0,
        trim_db: 0.0,
    };
    let mut ratio = None;
    let mut warnings: Vec<String> = Vec::new();
    let mut previous_error = f64::INFINITY;
    let mut ceiling_bound = false;

    for pass in 1..=request.max_passes {
        let (next, pass_measured, pass_receipt, pass_ratio) =
            normalize_once(samples, channels, sample_rate, gain_db, request, topology)?;
        working = next;
        measured = pass_measured.clone();
        receipt = pass_receipt;
        if pass_ratio.is_some() {
            ratio = pass_ratio;
        }
        passes.push(PassRecord {
            pass,
            gain_db,
            integrated_lufs: pass_measured.integrated_lufs,
            true_peak_dbtp: pass_measured.true_peak_dbtp,
            range_lu: pass_measured.range_lu,
        });
        let Some(current) = pass_measured.integrated_lufs else {
            break;
        };
        let error = request.target_lufs - current;
        if error.abs() <= request.tolerance_lu {
            break;
        }
        let next_gain = gain_db + error;
        if (next_gain - gain_db).abs() < 1e-6 {
            break;
        }
        // A programme whose true peak already sits on the ceiling cannot be
        // made louder by asking for more gain: the limiter takes the whole
        // request back. Detect that instead of spending the pass budget on it.
        if pass > 1 && error.abs() >= previous_error - 1e-6 {
            ceiling_bound = true;
            break;
        }
        previous_error = error.abs();
        gain_db = next_gain;
    }

    if ceiling_bound {
        warnings.push(format!(
            "the programme is peak limited at the {:.2} dBTP ceiling, so the {:.2} LUFS \
             target is out of reach and the delivered loudness is {:.2} LUFS",
            request.process.ceiling_db,
            request.target_lufs,
            measured.integrated_lufs.unwrap_or(f64::NAN)
        ));
    }

    let result = FileResult {
        source: PathBuf::new(),
        output: None,
        track: 0,
        channels,
        sample_rate,
        before,
        after: measured,
        gain_db,
        passes,
        limited: request.process.limit,
        limiter_reduction_db: receipt.reduction_db,
        ceiling_trim_db: receipt.trim_db,
        range_ratio: ratio,
        warnings,
    };
    Ok((result, working))
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Every field the operation reads, in the order the panel lists them.
pub const FIELDS: &[&str] = &[
    "source",
    "sources",
    "output",
    "output_directory",
    "report",
    "name_template",
    "profile",
    "track",
    "downmix",
    "channel_positions",
    "format",
    "bitrate_kbps",
    "overwrite",
    "strip_metadata",
    "workers",
    "yolo",
    "target_lufs",
    "target_range_lu",
    "ceiling_db",
    "tolerance_lu",
    "max_passes",
    "oversample",
    "peak_kernel_half",
    "peak_kernel_window",
    "momentary_ms",
    "short_term_ms",
    "hop_ms",
    "absolute_gate_lu",
    "relative_gate_lu",
    "range_relative_gate_lu",
    "range_low_percentile",
    "range_high_percentile",
    "limit",
    "attack_ms",
    "release_ms",
    "lookahead_ms",
    "shape_range",
    "dynamics_ratio",
];

/// The fields a saved settings document may carry.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "profile",
    "target_lufs",
    "target_range_lu",
    "ceiling_db",
    "tolerance_lu",
    "max_passes",
    "oversample",
    "peak_kernel_half",
    "peak_kernel_window",
    "momentary_ms",
    "short_term_ms",
    "hop_ms",
    "absolute_gate_lu",
    "relative_gate_lu",
    "range_relative_gate_lu",
    "range_low_percentile",
    "range_high_percentile",
    "limit",
    "attack_ms",
    "release_ms",
    "lookahead_ms",
    "shape_range",
    "dynamics_ratio",
    "format",
    "bitrate_kbps",
    "downmix",
    "channel_positions",
    "overwrite",
    "strip_metadata",
    "workers",
    "yolo",
    "name_template",
];

/// The field a request carries as text, when it carries one.
fn text_of(input: &Value, key: &str) -> R<Option<String>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => {
            if text.trim().is_empty() {
                Err(format!("{key} carries empty text"))
            } else if text.chars().any(char::is_control) {
                Err(format!("{key} carries a control character"))
            } else {
                Ok(Some(text.clone()))
            }
        }
        Some(value) => Err(format!("{key} carries {value}, which is not text")),
    }
}

/// The field a request carries as a path, when it carries one.
fn path_of(input: &Value, key: &str) -> R<Option<PathBuf>> {
    Ok(text_of(input, key)?.map(PathBuf::from))
}

/// The field a request carries as a number, when it carries one.
fn number_of(input: &Value, key: &str) -> R<Option<f64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_f64()
            .filter(|value| value.is_finite())
            .map(Some)
            .ok_or_else(|| format!("{key} carries a number that is not finite")),
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
}

/// The field a request carries as a whole number, when it carries one.
fn count_of(input: &Value, key: &str) -> R<Option<u64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            if let Some(u) = number.as_u64() {
                Ok(Some(u))
            } else if let Some(i) = number.as_i64() {
                if i < 0 {
                    Err(format!("{key} carries {i}, which is negative"))
                } else {
                    Ok(Some(i as u64))
                }
            } else if let Some(f) = number.as_f64() {
                if !f.is_finite() {
                    Err(format!("{key} carries a number that is not finite"))
                } else if f < 0.0 {
                    Err(format!("{key} carries {f}, which is negative"))
                } else if f.fract() != 0.0 {
                    Err(format!("{key} carries {f}, which is not a whole number"))
                } else if f >= 18_446_744_073_709_551_616.0 {
                    Err(format!("{key} carries {f}, which exceeds whole-number range"))
                } else {
                    Ok(Some(f as u64))
                }
            } else {
                Err(format!("{key} carries a number that is not finite"))
            }
        }
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
}

/// The field a request carries as a flag, when it carries one.
fn flag_of(input: &Value, key: &str, fallback: bool) -> R<bool> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(value) => Err(format!("{key} carries {value}, which is not a flag")),
    }
}

/// Refuse any key the operation does not read, naming every offending key.
fn refuse_unknown_keys(input: &Value) -> R<()> {
    let Some(map) = input.as_object() else {
        return Err("the request is not a JSON object".to_string());
    };
    let mut unknown = map
        .keys()
        .map(String::as_str)
        .filter(|key| !FIELDS.contains(key))
        .collect::<Vec<_>>();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    Err(format!(
        "Unknown loudness_normalizer field {}. It reads {}.",
        unknown.join(", "),
        FIELDS.join(", ")
    ))
}

/// Refuse a path that climbs out of its own directory, so a request cannot
/// reach outside the tree it names.
fn refuse_traversal(path: &Path, subject: &str) -> R<()> {
    crate::audio_io::refuse_parent_dir_segments(path, subject)
}

/// Read the request into a complete configuration.
fn request_of(input: &Value) -> R<Request> {
    refuse_unknown_keys(input)?;
    let profile = text_of(input, "profile")?.unwrap_or_else(|| PROFILE_EBU_R128.to_owned());
    if !PROFILES.contains(&profile.as_str()) {
        return Err(format!(
            "Unknown profile {profile:?}. It reads {}.",
            PROFILES.join(", ")
        ));
    }
    let mut sources = Vec::new();
    if let Some(text) = text_of(input, "source")? {
        sources.push(PathBuf::from(text));
    }
    if let Some(Value::Array(entries)) = input.get("sources") {
        for entry in entries {
            let text = entry.as_str().ok_or_else(|| {
                "the sources list carries an entry that is not a path".to_string()
            })?;
            sources.push(PathBuf::from(text));
        }
    }
    if sources.is_empty() {
        return Err("the request carries no source".to_string());
    }
    let output = path_of(input, "output")?;
    let output_directory = path_of(input, "output_directory")?;
    if output.is_some() && output_directory.is_some() {
        return Err("the request carries both output and output_directory".to_string());
    }
    if output.is_none() && output_directory.is_none() && sources.len() > 1 {
        return Err(
            "a batch of several sources needs output_directory, or one output for one source"
                .to_string(),
        );
    }
    let format = text_of(input, "format")?;
    let resolved_format = match format.as_deref() {
        Some(raw) => AudioFormat::parse_option(raw)?,
        None => None,
    };
    let name_template = text_of(input, "name_template")?.unwrap_or_else(|| "{name}".to_owned());
    let target_lufs = resolve_loudness(&profile, number_of(input, "target_lufs")?)?;
    let ceiling_db = resolve_ceiling(&profile, number_of(input, "ceiling_db")?)?;
    let tolerance_lu = number_of(input, "tolerance_lu")?.unwrap_or(0.5);
    if !tolerance_lu.is_finite() || tolerance_lu < 0.0 {
        return Err("the tolerance must be a finite number at least 0 loudness units".to_string());
    }
    let max_passes_u64 = count_of(input, "max_passes")?.unwrap_or(8);
    if max_passes_u64 == 0 {
        return Err("the pass budget must be at least 1".to_string());
    }
    let max_passes = usize::try_from(max_passes_u64)
        .map_err(|_| "the pass budget exceeds host address range".to_string())?;
    let mut measure = MeasureSettings::default();
    if let Some(value) = count_of(input, "momentary_ms")? {
        measure.momentary_ms = value;
    }
    if let Some(value) = count_of(input, "short_term_ms")? {
        measure.short_term_ms = value;
    }
    if let Some(value) = count_of(input, "hop_ms")? {
        measure.hop_ms = value;
    }
    if let Some(value) = number_of(input, "absolute_gate_lu")? {
        measure.absolute_gate_lu = value;
    }
    if let Some(value) = number_of(input, "relative_gate_lu")? {
        measure.relative_gate_lu = value;
    }
    if let Some(value) = number_of(input, "range_relative_gate_lu")? {
        measure.range_relative_gate_lu = value;
    }
    if let Some(value) = number_of(input, "range_low_percentile")? {
        measure.range_low_percentile = value;
    }
    if let Some(value) = number_of(input, "range_high_percentile")? {
        measure.range_high_percentile = value;
    }
    let mut process = ProcessSettings::default();
    process.ceiling_db = ceiling_db;
    process.limit = flag_of(input, "limit", true)?;
    if let Some(value) = number_of(input, "attack_ms")? {
        if !value.is_finite() || value < 0.0 {
            return Err("the limiter attack must be a finite number at least 0 milliseconds".to_string());
        }
        process.attack_ms = value;
    }
    if let Some(value) = number_of(input, "release_ms")? {
        if !value.is_finite() || value < 0.0 {
            return Err("the limiter release must be a finite number at least 0 milliseconds".to_string());
        }
        process.release_ms = value;
    }
    if let Some(value) = number_of(input, "lookahead_ms")? {
        if !value.is_finite() || value < 0.0 {
            return Err("the limiter look-ahead must be a finite number at least 0 milliseconds".to_string());
        }
        process.lookahead_ms = value;
    }
    let explicit_shape_range = input.get("shape_range").is_some_and(|v| !v.is_null());
    process.shape_range = flag_of(input, "shape_range", false)?;
    if let Some(value) = number_of(input, "target_range_lu")? {
        if !value.is_finite() || value < 0.0 {
            return Err("the loudness-range target must be a finite number at least 0 loudness units".to_string());
        }
        process.target_range_lu = value;
        if process.target_range_lu > 0.0 && !explicit_shape_range {
            process.shape_range = true;
        }
    }
    if let Some(value) = number_of(input, "dynamics_ratio")? {
        if !value.is_finite() || value < 1.0 {
            return Err("the dynamics ratio must be a finite number at least 1".to_string());
        }
        process.dynamics_ratio = value;
    }
    if let Some(value) = count_of(input, "oversample")? {
        if value == 0 {
            return Err("the oversampling factor must be at least 1".to_string());
        }
        let oversample = usize::try_from(value)
            .map_err(|_| "the oversampling factor exceeds host address range".to_string())?;
        process.oversample = oversample;
        measure.oversample = oversample;
    }
    if let Some(value) = count_of(input, "peak_kernel_half")? {
        if value == 0 {
            return Err("the true-peak kernel half length must be at least 1".to_string());
        }
        let half = usize::try_from(value)
            .map_err(|_| "the true-peak kernel half length exceeds host address range".to_string())?;
        process.peak_kernel_half = half;
        measure.peak_kernel_half = half;
    }
    if let Some(value) = number_of(input, "peak_kernel_window")? {
        if !value.is_finite() || value < 0.0 {
            return Err("the true-peak kernel window must be a finite number at least 0".to_string());
        }
        process.peak_kernel_window = value;
        measure.peak_kernel_window = value;
    }
    if let Some(value) = input.get("channel_positions").filter(|value| !value.is_null()) {
        let Value::Array(entries) = value else {
            return Err(
                "channel_positions must be a JSON array of rendered speaker positions".to_string()
            );
        };
        measure.channel_positions = entries
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                let object = entry.as_object().ok_or_else(|| {
                    format!("channel_positions entry {index} must be a JSON object")
                })?;
                let angle = |name: &str| -> R<f64> {
                    object.get(name).and_then(Value::as_f64).ok_or_else(|| {
                        format!("channel_positions entry {index} needs a {name}")
                    })
                };
                let low_frequency_effect = match object.get("low_frequency_effect") {
                    None => false,
                    Some(Value::Bool(flag)) => *flag,
                    Some(other) => {
                        return Err(format!(
                            "channel_positions entry {index} low_frequency_effect must be true or false, it is {other}"
                        ));
                    }
                };
                Ok(crate::audio_restoration::LoudnessChannelPosition {
                    azimuth_degrees: angle("azimuth_degrees")?,
                    elevation_degrees: angle("elevation_degrees")?,
                    low_frequency_effect,
                })
            })
            .collect::<R<Vec<_>>>()?;
    }
    check_measure_settings(&measure)?;
    let workers_u64 = count_of(input, "workers")?.unwrap_or(0);
    let workers = usize::try_from(workers_u64)
        .map_err(|_| "the worker count exceeds host address range".to_string())?;
    let yolo = flag_of(input, "yolo", false)?;
    let track = count_of(input, "track")?
        .map(|value| {
            usize::try_from(value)
                .map_err(|_| "the track index exceeds host address range".to_string())
        })
        .transpose()?;
    let bitrate_kbps = match count_of(input, "bitrate_kbps")? {
        Some(value) => u32::try_from(value).map_err(|_| {
            format!(
                "bitrate_kbps {value} exceeds the maximum supported value ({})",
                u32::MAX
            )
        })?,
        None => 0,
    };
    Ok(Request {
        sources,
        output,
        output_directory,
        report: path_of(input, "report")?,
        name_template,
        profile,
        track,
        downmix: flag_of(input, "downmix", false)?,
        format,
        resolved_format,
        bitrate_kbps,
        overwrite: flag_of(input, "overwrite", false)?,
        strip_metadata: flag_of(input, "strip_metadata", true)?,
        workers,
        yolo,
        measure,
        process,
        target_lufs,
        tolerance_lu,
        max_passes,
    })
}

/// The output path one source becomes.
///
/// For batch or directory outputs, uses the requested format's canonical
/// extension when an explicit `format` (other than `"auto"`) is selected, and
/// falls back to the source extension otherwise.
fn output_for(source: &Path, request: &Request) -> R<PathBuf> {
    if request.sources.len() == 1 {
        if let Some(output) = &request.output {
            return Ok(output.clone());
        }
    }
    let directory = request
        .output_directory
        .as_ref()
        .ok_or_else(|| "the batch carries no output directory".to_string())?;
    let stem = source
        .file_stem()
        .and_then(|value| value.to_str())
        .ok_or_else(|| format!("{} carries no file name", source.display()))?;
    let extension = request
        .resolved_format
        .map(|fmt| fmt.extension())
        .unwrap_or_else(|| {
            source
                .extension()
                .and_then(|value| value.to_str())
                .unwrap_or("wav")
        });
    let name = request.name_template.replace("{name}", stem);
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains("..") {
        return Err(format!(
            "the name template renders {name:?} for {}, which is not one file name",
            source.display()
        ));
    }
    Ok(directory.join(format!("{name}.{extension}")))
}

/// Write the audit report as one JSON document.
fn write_report(path: &Path, document: &Value) -> R<()> {
    refuse_traversal(path, "report")?;
    if path.exists() || path.symlink_metadata().is_ok() {
        return Err(format!(
            "the report must be a new path: {} already exists or is a dangling symlink",
            path.display()
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create the report directory: {e}"))?;
        }
    }
    let bytes = serde_json::to_vec_pretty(document).map_err(|e| e.to_string())?;
    std::fs::write(path, bytes).map_err(|e| format!("Cannot write the report: {e}"))?;
    Ok(())
}

/// Normalize a path key for collision comparison (stripping Windows verbatim
/// prefixes and case-folding on Windows).
fn normalize_key_for_platform(path: PathBuf) -> String {
    let text = path.to_string_lossy().into_owned();
    #[cfg(windows)]
    {
        let stripped = text.strip_prefix(r"\\?\").unwrap_or(&text);
        stripped.replace('/', "\\").to_lowercase()
    }
    #[cfg(not(windows))]
    {
        text
    }
}

/// Resolve a path anchored at its deepest existing canonical ancestor while
/// eliminating `.` segments and relative path drift.
fn lexical_canonical_path(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    let mut normalized = PathBuf::new();
    for component in abs.components() {
        if component != std::path::Component::CurDir {
            normalized.push(component.as_os_str());
        }
    }
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cursor: &Path = normalized.as_path();
    loop {
        if let Ok(canon) = std::fs::canonicalize(cursor) {
            let mut full = canon;
            for part in tail.into_iter().rev() {
                full.push(part);
            }
            return full;
        }
        match (cursor.parent(), cursor.file_name()) {
            (Some(parent), Some(name)) if parent != cursor => {
                tail.push(name.to_os_string());
                cursor = parent;
            }
            _ => return normalized,
        }
    }
}

/// Return every alias key identifying `path` on disk: its canonical-parent
/// directory entry path (covering non-existent outputs and symlink entries)
/// plus its symlink-resolved target path when it exists.
fn path_alias_keys(path: &Path) -> Vec<String> {
    let mut keys = Vec::with_capacity(2);
    let entry_path = if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        let base = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        lexical_canonical_path(base).join(name)
    } else {
        lexical_canonical_path(path)
    };
    let entry_key = normalize_key_for_platform(entry_path);
    keys.push(entry_key.clone());

    if let Ok(resolved) = std::fs::canonicalize(path) {
        let resolved_key = normalize_key_for_platform(resolved);
        if resolved_key != entry_key {
            keys.push(resolved_key);
        }
    }
    keys
}

/// Verify before writing anything that no two sources land on the same output
/// path and that no planned output aliases ANY source path in the batch
/// (including cross-index collisions, relative/canonical aliases, and symlinks).
fn validate_batch_paths(sources: &[PathBuf], outputs: &[PathBuf]) -> R<()> {
    let mut source_keys: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    for (src_index, source) in sources.iter().enumerate() {
        for key in path_alias_keys(source) {
            source_keys.entry(key).or_insert(src_index);
        }
    }
    let mut seen_outputs: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for (index, output) in outputs.iter().enumerate() {
        let output_keys = path_alias_keys(output);
        for key in &output_keys {
            if let Some(&src_index) = source_keys.get(key) {
                if src_index == index {
                    return Err(format!(
                        "the output of {} is the source itself",
                        sources[index].display()
                    ));
                }
                return Err(format!(
                    "the output {} of {} collides with batch source {}",
                    output.display(),
                    sources[index].display(),
                    sources[src_index].display()
                ));
            }
        }
        if output_keys.iter().any(|key| seen_outputs.contains(key)) {
            return Err(format!(
                "two sources land on the same output: {}",
                output.display()
            ));
        }
        seen_outputs.extend(output_keys);
    }
    Ok(())
}

/// Normalize every source one request names and assemble the audit report.
pub fn operation(input: &Value) -> R<Value> {
    let request = request_of(input)?;
    let plan = ResourcePlan::resolve(request.workers, request.yolo);
    let mut outputs = Vec::with_capacity(request.sources.len());
    for source in &request.sources {
        refuse_traversal(source, "source")?;
        let output = output_for(source, &request)?;
        refuse_traversal(&output, "output")?;
        outputs.push(output);
    }
    // Two sources must never land on one path, and no output may alias any
    // source anywhere in the batch.
    validate_batch_paths(&request.sources, &outputs)?;

    let source_count = request.sources.len();
    let batch_workers = plan.effective_workers.min(source_count).max(1);
    let per_file_workers = if batch_workers > 1 {
        (plan.effective_workers / batch_workers).max(1)
    } else {
        plan.effective_workers
    };
    let memory = BatchMemoryCoordinator::new(&plan);

    let outcomes: Vec<R<Value>> = if batch_workers <= 1 || source_count <= 1 {
        let topology = plan.topology(Some(per_file_workers));
        request
            .sources
            .iter()
            .zip(outputs.iter())
            .map(|(source, output)| {
                normalize_source(source, output, &request, &plan, &memory, &topology)
            })
            .collect()
    } else {
        let slots: Vec<std::sync::Mutex<Option<R<Value>>>> = (0..source_count)
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..batch_workers {
                let next = &next;
                let slots = &slots;
                let request = &request;
                let plan = &plan;
                let memory = &memory;
                let outputs = &outputs;
                scope.spawn(move || {
                    let topology = plan.topology(Some(per_file_workers));
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        if index >= source_count {
                            break;
                        }
                        let outcome = normalize_source(
                            &request.sources[index],
                            &outputs[index],
                            request,
                            plan,
                            memory,
                            &topology,
                        );
                        *slots[index].lock().unwrap_or_else(|e| e.into_inner()) = Some(outcome);
                    }
                });
            }
        });
        slots
            .into_iter()
            .map(|slot| {
                slot.into_inner()
                    .unwrap_or_else(|e| e.into_inner())
                    .unwrap_or_else(|| Err("batch worker exited without recording a result".into()))
            })
            .collect()
    };

    let mut results: Vec<Value> = Vec::with_capacity(source_count);
    let mut written = 0usize;
    let mut failed = 0usize;
    for (index, outcome) in outcomes.into_iter().enumerate() {
        let source = &request.sources[index];
        let output = &outputs[index];
        let entry = match outcome {
            Ok(result) => {
                written += 1;
                result
            }
            Err(error) => {
                failed += 1;
                json!({
                    "source": source.display().to_string(),
                    "output": output.display().to_string(),
                    "error": error,
                })
            }
        };
        results.push(entry);
    }

    let document = json!({
        "operation": "loudness_normalizer",
        "profile": request.profile,
        "target_lufs": request.target_lufs,
        "target_range_lu": request.process.target_range_lu,
        "ceiling_db": request.process.ceiling_db,
        "tolerance_lu": request.tolerance_lu,
        "oversample": request.measure.oversample,
        "resource_mode": plan.mode.key(),
        "workers": plan.effective_workers,
        "requested_workers": request.workers,
        "cpu_cores": plan.cpu_cores,
        "batch_workers": batch_workers,
        "software_caps_lifted": plan.effective_yolo,
        "memory_ceiling_bytes": plan.memory_ceiling_bytes,
        "yolo": plan.effective_yolo,
        "files": results,
        "summary": {
            "sources": source_count,
            "written": written,
            "failed": failed,
        },
    });
    if let Some(path) = &request.report {
        write_report(path, &document)?;
    }
    Ok(document)
}

static STAGE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Build a unique sibling staging path in `output`'s parent directory carrying
/// the exact same file extension so `audio_io::write_media` validates, encodes,
/// and verifies the staged delivery before any existing destination is replaced.
fn stage_output_path(output: &Path) -> PathBuf {
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let parent = output.parent().unwrap_or_else(|| Path::new(""));
    let name = match output.extension().and_then(|ext| ext.to_str()) {
        Some(ext) if !ext.is_empty() => format!(".loudness-stage-{pid}-{seq}.{ext}"),
        _ => format!(".loudness-stage-{pid}-{seq}"),
    };
    parent.join(name)
}

/// RAII cleanup guard removing a temporary staging file unless explicitly disarmed.
struct StagedFileGuard(Option<PathBuf>);

impl StagedFileGuard {
    fn new(path: PathBuf) -> Self {
        Self(Some(path))
    }

    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for StagedFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Publish `staged` to a brand-new `destination` without ever overwriting an
/// existing file or dangling symlink.
fn publish_new_file(staged: &Path, destination: &Path) -> R<()> {
    if destination.exists() || std::fs::symlink_metadata(destination).is_ok() {
        return Err(format!(
            "Output must be a new path: {} already exists or is a dangling symlink",
            destination.display()
        ));
    }
    #[cfg(unix)]
    {
        match std::fs::hard_link(staged, destination) {
            Ok(()) => {
                let _ = std::fs::remove_file(staged);
                Ok(())
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Err(format!(
                "Output must be a new path: {} already exists or is a dangling symlink",
                destination.display()
            )),
            Err(_) => {
                if destination.exists() || std::fs::symlink_metadata(destination).is_ok() {
                    return Err(format!(
                        "Output must be a new path: {} already exists or is a dangling symlink",
                        destination.display()
                    ));
                }
                std::fs::rename(staged, destination)
                    .map_err(|e| format!("Cannot write {}: {e}", destination.display()))
            }
        }
    }
    #[cfg(not(unix))]
    {
        std::fs::rename(staged, destination)
            .map_err(|e| format!("Cannot write {}: {e}", destination.display()))
    }
}

/// Atomically replace `destination` with `staged`, preserving any existing
/// destination intact if replacement fails.
fn replace_file_atomically(staged: &Path, destination: &Path) -> R<()> {
    #[cfg(unix)]
    {
        std::fs::rename(staged, destination)
            .map_err(|e| format!("Cannot replace {}: {e}", destination.display()))
    }
    #[cfg(not(unix))]
    {
        if destination.exists() || std::fs::symlink_metadata(destination).is_ok() {
            let backup = stage_output_path(destination);
            std::fs::rename(destination, &backup)
                .map_err(|e| format!("Cannot stage existing {}: {e}", destination.display()))?;
            if let Err(err) = std::fs::rename(staged, destination) {
                let _ = std::fs::rename(&backup, destination);
                return Err(format!("Cannot replace {}: {err}", destination.display()));
            }
            let _ = std::fs::remove_file(&backup);
            Ok(())
        } else {
            std::fs::rename(staged, destination)
                .map_err(|e| format!("Cannot write {}: {e}", destination.display()))
        }
    }
}

/// Decode `source`, select and extract the requested track without extra clones,
/// and sync the active [`BatchMemoryReservation`] to the exact decoded working
/// footprint. If a compressed file expands past the pre-read estimate while
/// another concurrent batch worker holds headroom, drops buffers, releases the
/// reservation, acquires the exact footprint cleanly, and retries once.
fn decode_and_reserve_source<'a>(
    source: &Path,
    request: &Request,
    plan: &ResourcePlan,
    memory: &'a BatchMemoryCoordinator,
) -> R<(
    crate::audio_mastering::Soundtrack,
    usize,
    Option<crate::audio_io::CompressedVideo>,
    Option<crate::audio_io::DecodedVideo>,
    BatchMemoryReservation<'a>,
)> {
    let initial_bytes = probe_source_memory(source, request.downmix)?.peak_bytes();
    plan.check_working_memory(initial_bytes, "loudness_normalizer:source")?;
    let mut required_bytes = initial_bytes;
    let mut attempt = 0u8;

    loop {
        let mut reservation = memory.acquire("loudness_normalizer:source", required_bytes)?;
        let program = crate::audio_io::read_media(source)?;
        let video_bytes = video_program_bytes(&program);
        let crate::audio_io::MediaProgram {
            video_compressed,
            video_decoded,
            mut audio,
        } = program;
        if audio.is_empty() {
            return Err(format!("{} carries no audio track", source.display()));
        }
        let index = request.track.unwrap_or(0);
        if index >= audio.len() {
            return Err(format!(
                "{} carries {} audio tracks, so track {index} does not exist",
                source.display(),
                audio.len()
            ));
        }
        let track = audio.remove(index);
        // Drop unselected tracks immediately so they do not stay resident.
        drop(audio);

        let frames = (track.samples.len() / track.channels.max(1)) as u64;
        let (eff_samples, eff_channels) = if request.downmix && track.channels > 2 {
            (frames.saturating_mul(2), 2)
        } else {
            (track.samples.len() as u64, track.channels)
        };
        let exact_working_bytes = working_memory_bytes(eff_samples, eff_channels, video_bytes)
            .max(
                ((track.samples.len() as u64).saturating_mul(4))
                    .saturating_add(eff_samples.saturating_mul(4))
                    .saturating_add(video_bytes),
            );
        plan.check_working_memory(exact_working_bytes, "loudness_normalizer:working")?;

        match reservation.resize("loudness_normalizer:working", exact_working_bytes) {
            Ok(()) => {
                return Ok((track, index, video_compressed, video_decoded, reservation));
            }
            Err(ResizeFailure::OverCeiling(err)) => return Err(err),
            Err(ResizeFailure::Contention) if attempt == 0 => {
                // Free decoded buffers and current lease before waiting for
                // the full exact working budget, preventing deadlocks across
                // concurrent workers decoding compressed streams.
                drop(track);
                drop(video_compressed);
                drop(video_decoded);
                drop(reservation);
                required_bytes = exact_working_bytes;
                attempt += 1;
            }
            Err(ResizeFailure::Contention) => {
                return Err(format!(
                    "loudness_normalizer:working needs ~{exact_working_bytes} bytes, exceeding available {} memory headroom",
                    plan.mode.label()
                ));
            }
        }
    }
}

/// Read, normalize, write, verify encoded true peak before publishing, and
/// return the measured delivery report for one source.
fn normalize_source(
    source: &Path,
    output: &Path,
    request: &Request,
    plan: &ResourcePlan,
    memory: &BatchMemoryCoordinator,
    topology: &crate::media_pipeline::compute::ComputeTopology,
) -> R<Value> {
    // Validate destination format/extension and destination path safety before
    // reading media or touching any existing file on disk.
    let output_format = AudioFormat::resolve_output(output, request.format.as_deref())?;
    if output.is_dir() || std::fs::symlink_metadata(output).is_ok_and(|m| m.is_dir()) {
        return Err(format!(
            "Output path {} is a directory and cannot be overwritten",
            output.display()
        ));
    }
    if !request.overwrite && (output.exists() || std::fs::symlink_metadata(output).is_ok()) {
        return Err(format!(
            "Output must be a new path: {} already exists or is a dangling symlink",
            output.display()
        ));
    }

    let (track, index, mut video_compressed, mut video_decoded, mut reservation) =
        decode_and_reserve_source(source, request, plan, memory)?;
    let working_peak_bytes = reservation.reserved_bytes;
    let video_bytes = video_streams_bytes(video_compressed.as_ref(), video_decoded.as_ref());
    let sample_rate = track.sample_rate;
    let language = track.language;
    // A request that strips metadata leaves the track with no descriptive text
    // at all, so an encoder string cannot travel into the delivery.
    let track_name = if request.strip_metadata {
        String::new()
    } else {
        track.name
    };
    let (samples, channels) = if request.downmix && track.channels > 2 {
        let mixed = downmix(&track.samples, track.channels);
        drop(track.samples);
        (mixed, 2)
    } else {
        (track.samples, track.channels)
    };
    let (mut result, mut working) =
        normalize_programme(&samples, channels, sample_rate, request, topology)?;
    drop(samples);
    result.source = source.to_path_buf();
    result.output = Some(output.to_path_buf());
    result.track = index;

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create output directory: {e}"))?;
        }
    }

    let ceiling_db = request.process.ceiling_db;
    let base_ceiling_db = if result.after.true_peak_dbtp.is_finite() {
        ceiling_db.min(result.after.true_peak_dbtp)
    } else {
        ceiling_db
    };
    let enforce_ceiling = request.process.limit;
    let is_lossy = output_format.uses_lossy_bitrate();
    // Tie the encoded ceiling-correction pass budget to the request's pass
    // budget (with at least 8 attempts so low-bitrate codecs converge even when
    // `max_passes` is 1).
    let max_ceiling_attempts = if enforce_ceiling {
        request.max_passes.max(8)
    } else {
        1
    };

    let mut headroom_db = 0.0f64;
    let mut previous_overshoot_db = f64::INFINITY;
    let mut stall_count = 0u32;
    let mut applied_limiter_reduction_db = 0.0f64;
    let mut applied_trim_db = 0.0f64;
    let mut used_correction_passes = 0usize;
    let mut attempts_run = 0usize;
    let mut last_overshoot_reading: Option<f64> = None;
    let mut final_delivery: Option<(
        PathBuf,
        StagedFileGuard,
        crate::audio_io::WriteReceipt,
        Measurement,
        usize,
        u32,
    )> = None;

    for attempt in 0..max_ceiling_attempts {
        attempts_run = attempt + 1;
        let (candidate, step_limiter_db, step_trim_db) = if attempt == 0 {
            if enforce_ceiling {
                (working.clone(), 0.0, 0.0)
            } else {
                (std::mem::take(&mut working), 0.0, 0.0)
            }
        } else {
            if working_peak_bytes > 0 {
                plan.check_working_memory(
                    working_peak_bytes,
                    "loudness_normalizer:ceiling_retry",
                )?;
                match reservation
                    .resize("loudness_normalizer:ceiling_retry", working_peak_bytes)
                {
                    Ok(()) => {}
                    Err(ResizeFailure::OverCeiling(err)) => return Err(err),
                    Err(ResizeFailure::Contention) => {
                        drop(reservation);
                        reservation = memory
                            .acquire("loudness_normalizer:ceiling_retry", working_peak_bytes)?;
                    }
                }
            }
            // First try re-limiting `working` to a deeper ceiling so dynamic
            // programmes with sparse peaks preserve integrated loudness; if
            // codec ringing stalls or persists past 2 retries, fall back to
            // pure linear attenuation so decoded peak falls monotonically.
            let use_relimit = attempt <= 2 && stall_count == 0;
            if use_relimit {
                let mut retry_process = request.process.clone();
                retry_process.ceiling_db = base_ceiling_db - headroom_db;
                let (relimited, retry_receipt) = limit_to_ceiling(
                    &working,
                    channels,
                    sample_rate,
                    &retry_process,
                    &request.measure,
                    topology,
                )?;
                (relimited, retry_receipt.reduction_db, retry_receipt.trim_db)
            } else {
                let scale = amplitude_of(-headroom_db) as f32;
                let attenuated: Vec<f32> = working.iter().map(|v| *v * scale).collect();
                (attenuated, 0.0, headroom_db)
            }
        };

        let mut normalized =
            crate::audio_mastering::Soundtrack::new(sample_rate, channels, candidate);
        normalized.language = language;
        normalized.name = track_name.clone();
        let mut replacement = crate::audio_io::MediaProgram::audio_only(vec![normalized]);
        // Carry the picture through unchanged so a video source stays a video
        // source and only its sound is normalized.
        replacement.video_compressed = video_compressed.take();
        replacement.video_decoded = video_decoded.take();

        // Always stage into a sibling file with the exact target extension so
        // no destination is created or overwritten until format verification
        // and post-encode true-peak verification both pass.
        let staged = stage_output_path(output);
        let staged_guard = StagedFileGuard::new(staged.clone());
        let write_result = crate::audio_io::write_media(
            &staged,
            &replacement,
            request.format.as_deref(),
            request.bitrate_kbps,
        );
        // Reclaim carried video without cloning and release the temporary audio
        // buffer before decoding the staged file for post-encode verification.
        video_compressed = replacement.video_compressed.take();
        video_decoded = replacement.video_decoded.take();
        drop(replacement);
        let receipt = write_result?;

        let retained_bytes = (working.len() as u64)
            .saturating_mul(4)
            .saturating_add(video_bytes);
        let post_bytes = delivered_measure_memory_bytes(&staged)?.saturating_add(retained_bytes);
        plan.check_working_memory(post_bytes, "loudness_normalizer:verify")?;
        match reservation.resize("loudness_normalizer:verify", post_bytes) {
            Ok(()) => {}
            Err(ResizeFailure::OverCeiling(err)) => return Err(err),
            Err(ResizeFailure::Contention) => {
                drop(reservation);
                reservation = memory.acquire("loudness_normalizer:verify", post_bytes)?;
            }
        }

        // Decode the encoded staged file and measure its actual loudness,
        // range, and true peak before publishing.
        let delivered_program = crate::audio_io::read_media(&staged)?;
        let delivered_track = delivered_program.audio.first().ok_or_else(|| {
            format!(
                "{} carries no decodable audio track after writing",
                output.display()
            )
        })?;
        let delivered_after = measure_with_topology(
            &delivered_track.samples,
            delivered_track.channels,
            delivered_track.sample_rate,
            &request.measure,
            topology,
        )?;
        let delivered_channels = delivered_track.channels;
        let delivered_sample_rate = delivered_track.sample_rate;
        // When the requested oversampled true peak sits close to the ceiling,
        // also check the 8x mastering true-peak meter so finer inter-sample
        // peaks (as reported by `--audio-master-check`) cannot breach the
        // requested ceiling either.
        let effective_true_peak_dbtp = if enforce_ceiling
            && delivered_after.true_peak_dbtp.is_finite()
            && delivered_after.true_peak_dbtp <= ceiling_db
            && delivered_after.true_peak_dbtp > ceiling_db - 0.5
        {
            let master_tp = crate::audio_mastering::measure(delivered_track).max_true_peak;
            if master_tp.is_finite() {
                delivered_after.true_peak_dbtp.max(master_tp)
            } else {
                delivered_after.true_peak_dbtp
            }
        } else {
            delivered_after.true_peak_dbtp
        };
        drop(delivered_program);

        let within_ceiling = !enforce_ceiling
            || effective_true_peak_dbtp == f64::NEG_INFINITY
            || (effective_true_peak_dbtp.is_finite() && effective_true_peak_dbtp <= ceiling_db);

        if within_ceiling {
            applied_limiter_reduction_db = step_limiter_db;
            applied_trim_db = step_trim_db;
            used_correction_passes = attempt;
            final_delivery = Some((
                staged,
                staged_guard,
                receipt,
                delivered_after,
                delivered_channels,
                delivered_sample_rate,
            ));
            break;
        }

        // The encoded delivery breached the requested true-peak ceiling:
        // discard the staged file immediately and never publish it.
        drop(staged_guard);
        last_overshoot_reading = Some(effective_true_peak_dbtp);
        if !effective_true_peak_dbtp.is_finite() {
            return Err(format!(
                "encoded {} delivery produced non-finite true peak ({}) and was not published",
                receipt.format.extension(),
                effective_true_peak_dbtp
            ));
        }

        let overshoot_db = effective_true_peak_dbtp - ceiling_db;
        if overshoot_db >= previous_overshoot_db - 1e-3 {
            stall_count = stall_count.saturating_add(1);
        }
        previous_overshoot_db = overshoot_db;

        let base_margin = if is_lossy { 0.05 } else { 0.002 };
        let margin_db = base_margin * f64::from(1u32 << stall_count.min(6));
        headroom_db += overshoot_db + margin_db;
        if headroom_db > 120.0 {
            break;
        }
    }

    drop(working);
    drop(video_compressed);
    drop(video_decoded);
    drop(reservation);

    let Some((
        staged,
        mut guard,
        receipt,
        delivered_after,
        delivered_channels,
        delivered_sample_rate,
    )) = final_delivery
    else {
        let reading = last_overshoot_reading
            .map(|value| format!("{value:.3} dBTP"))
            .unwrap_or_else(|| "above ceiling".to_owned());
        return Err(format!(
            "encoded {} delivery measured {reading} after {attempts_run} ceiling-correction pass(es), exceeding requested {ceiling_db:.2} dBTP ceiling; output was not published",
            output_format.extension()
        ));
    };

    if request.overwrite {
        replace_file_atomically(&staged, output)?;
    } else {
        publish_new_file(&staged, output)?;
    }
    guard.disarm();

    result.limiter_reduction_db += applied_limiter_reduction_db;
    result.ceiling_trim_db += applied_trim_db;
    if used_correction_passes > 0 {
        result.warnings.push(format!(
            "applied {:.2} dB post-encode ceiling headroom over {} pass(es) so encoded {} delivery measured {:.2} dBTP (ceiling {:.2} dBTP)",
            headroom_db,
            used_correction_passes,
            receipt.format.extension(),
            delivered_after.true_peak_dbtp,
            ceiling_db
        ));
    }
    result.channels = delivered_channels;
    result.sample_rate = delivered_sample_rate;
    result.after = delivered_after;

    result.warnings.push(format!(
        "wrote {} audio track(s) as {}",
        receipt.audio_tracks,
        receipt.format.extension()
    ));
    Ok(result.to_json())
}

/// Refuse a saved settings document that names a field the operation does not
/// read, or a value the operation would refuse at run time.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown loudness_normalizer field {key:?}"));
        }
        if value.is_null() {
            return Err(format!("The loudness_normalizer field {key:?} carries null"));
        }
    }
    // A saved document carries no source of its own: every request supplies
    // one. Probe the document with a placeholder source so each saved value
    // still passes the very rules the engine applies at run time.
    let mut probe = serde_json::Map::new();
    probe.insert("source".into(), json!("saved-default-probe"));
    for (key, value) in values {
        probe.insert(key.clone(), value.clone());
    }
    let probe = Value::Object(probe);
    request_of(&probe).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test-only helper building a measurement topology without shipping dead
    /// wrapper code in the production binary.
    fn measurement_topology(
        workers: usize,
        yolo: bool,
    ) -> crate::media_pipeline::compute::ComputeTopology {
        ResourcePlan::resolve(workers, yolo).topology(None)
    }

    /// Test-only convenience wrapper around `measure_with_topology`.
    fn measure(
        samples: &[f32],
        channels: usize,
        sample_rate: u32,
        settings: &MeasureSettings,
        workers: usize,
    ) -> R<Measurement> {
        let topology = measurement_topology(workers, false);
        measure_with_topology(samples, channels, sample_rate, settings, &topology)
    }

    /// A tone long enough for the filter and the gate to settle and for the
    /// measurement to be meaningful.
    fn tone(
        seconds: f64,
        sample_rate: u32,
        channels: usize,
        frequency: f64,
        amplitude: f64,
    ) -> Vec<f32> {
        let frames = (seconds * sample_rate as f64) as usize;
        let mut out = Vec::with_capacity(frames * channels);
        for frame in 0..frames {
            let value = amplitude * (2.0 * PI * frequency * frame as f64 / sample_rate as f64).sin();
            for _ in 0..channels {
                out.push(value as f32);
            }
        }
        out
    }

    #[test]
    fn the_published_coefficients_reproduce_the_forty_eight_kilohertz_pair() {
        let shelf = shelf_coefficients(48000.0);
        for (derived, published) in shelf.iter().zip(PUBLISHED_SHELF.iter()) {
            assert!(
                (derived - published).abs() < 0.02,
                "{derived} against {published}"
            );
        }
        let rumble = rumble_coefficients(48000.0);
        for (derived, published) in rumble.iter().zip(PUBLISHED_RUMBLE.iter()) {
            assert!(
                (derived - published).abs() < 0.02,
                "{derived} against {published}"
            );
        }
    }

    #[test]
    fn a_unit_sine_measures_close_to_the_loudness_the_filter_predicts() {
        let samples = tone(4.0, 48000, 2, 997.0, 1.0);
        let measurement = measure(&samples, 2, 48000, &MeasureSettings::default(), 0).unwrap();
        let integrated = measurement.integrated_lufs.expect("a tone measures");
        // By ITU-R BS.1770-4 calibration, a 0 dBFS peak 997 Hz sine on two
        // front channels has ~+0.691 dB K-weighting shelf gain at 997 Hz, which
        // cancels the -0.691 LU offset to read ~0.000 LUFS.
        assert!(
            (-0.1..0.1).contains(&integrated),
            "the tone reads {integrated} loudness units"
        );
        assert!(measurement.true_peak_dbtp > -0.5);
        assert!(measurement.true_peak_dbtp < 0.5);
        // 4 seconds at 400 ms window and 100 ms hop = 37 overlapping blocks.
        assert_eq!(measurement.blocks, 37);
    }

    #[test]
    fn variable_level_programme_uses_bs1770_overlapping_linear_power_gating() {
        // 3s at amp 0.4 followed by 3s 15 dB lower: quiet half falls below the
        // -10 LU relative gate and must not pull down integrated loudness.
        let mut samples = tone(3.0, 48000, 2, 1000.0, 0.4);
        samples.extend(tone(3.0, 48000, 2, 1000.0, 0.4 * amplitude_of(-15.0)));
        let loud_only = tone(3.0, 48000, 2, 1000.0, 0.4);

        let loud_ref = measure(&loud_only, 2, 48000, &MeasureSettings::default(), 0).unwrap();
        let var = measure(&samples, 2, 48000, &MeasureSettings::default(), 0).unwrap();
        let loud_lufs = loud_ref.integrated_lufs.unwrap();
        let var_lufs = var.integrated_lufs.unwrap();
        // With 400 ms / 100 ms overlapping blocks, 6s produces 57 blocks; the
        // quiet half is gated out by the -10 LU relative gate, leaving
        // integrated loudness close to the loud half (within ~0.6 LU due to
        // transition blocks across the 3s boundary).
        assert_eq!(var.blocks, 57);
        assert!(var.gated_blocks < var.blocks);
        assert!(
            (var_lufs - loud_lufs).abs() < 0.8,
            "variable integrated {var_lufs} should stay close to loud half {loud_lufs}"
        );
        // Compare directly against crate::planner::measure_soundtrack.
        let f64_samples: Vec<f64> = samples.iter().map(|&v| f64::from(v)).collect();
        let master_ref =
            crate::planner::measure_soundtrack(&f64_samples, 2, 48000).unwrap();
        let master_lufs = master_ref.integrated.unwrap();
        assert!(
            (var_lufs - master_lufs).abs() < 0.05,
            "loudness_normalizer {var_lufs} must agree with audio_loudness {master_lufs}"
        );
    }

    #[test]
    fn ebu_tech_3342_lra_applies_relative_gate_before_percentiles() {
        // 3s loud at 0.4 followed by 3s very quiet at -35 dB below loud (above
        // -70 LUFS absolute gate, but well below the -20 LU LRA relative gate).
        let mut samples = tone(3.0, 48000, 2, 1000.0, 0.4);
        samples.extend(tone(3.0, 48000, 2, 1000.0, 0.4 * amplitude_of(-35.0)));
        let m = measure(&samples, 2, 48000, &MeasureSettings::default(), 0).unwrap();
        let lra = m.range_lu.expect("LRA is measured");
        // Without the -20 LU relative gate, the -35 dB tail would inflate LRA
        // past 15-30 LU; with EBU Tech 3342 gating, the -35 dB blocks are gated
        // out.
        assert!(
            lra < 12.0,
            "EBU Tech 3342 relative gate must exclude blocks > 20 LU below mean: got {lra} LU"
        );
    }

    #[test]
    fn range_shaping_is_chronological_and_obeys_dynamics_ratio() {
        let mut samples = tone(3.0, 48000, 2, 1000.0, 0.4);
        samples.extend(tone(3.0, 48000, 2, 1000.0, 0.4 * amplitude_of(-15.0)));
        let m_settings = MeasureSettings::default();
        let before = measure(&samples, 2, 48000, &m_settings, 0).unwrap();
        let before_lra = before.range_lu.unwrap();

        let make_req = |ratio: f64| -> Request {
            request_of(&json!({
                "source": "mem.wav",
                "output": "out.wav",
                "target_lufs": -23.0,
                "target_range_lu": 2.0,
                "shape_range": true,
                "dynamics_ratio": ratio,
            }))
            .unwrap()
        };

        let topo = measurement_topology(0, false);
        let (res_r1, pcm_r1) =
            normalize_programme(&samples, 2, 48000, &make_req(1.0), &topo).unwrap();
        let (res_r2, pcm_r2) =
            normalize_programme(&samples, 2, 48000, &make_req(2.0), &topo).unwrap();
        let (res_r100, pcm_r100) =
            normalize_programme(&samples, 2, 48000, &make_req(100.0), &topo).unwrap();

        let lra_r1 = res_r1.after.range_lu.unwrap();
        let lra_r2 = res_r2.after.range_lu.unwrap();
        let lra_r100 = res_r100.after.range_lu.unwrap();

        assert!(
            (lra_r1 - before_lra).abs() < 0.2,
            "ratio=1 should preserve range: before={before_lra}, after={lra_r1}"
        );
        assert!(
            lra_r2 < before_lra - 1.5,
            "ratio=2 must reduce range: before={before_lra}, after={lra_r2}"
        );
        assert!(
            lra_r100 < lra_r2 - 1.0 && lra_r100 <= 2.5,
            "ratio=100 must reduce range further toward 2 LU: r2={lra_r2}, r100={lra_r100}"
        );
        assert_ne!(pcm_r1, pcm_r100, "dynamics_ratio=1 and 100 must differ");
        assert_ne!(pcm_r2, pcm_r100, "dynamics_ratio=2 and 100 must differ");
    }

    #[test]
    fn the_gate_drops_silence_and_keeps_the_programme() {
        let mut samples = tone(1.0, 48000, 2, 997.0, 1.0);
        samples.extend(std::iter::repeat_n(0.0f32, 48000 * 2));
        let measurement = measure(&samples, 2, 48000, &MeasureSettings::default(), 0).unwrap();
        assert!(measurement.gated_blocks < measurement.blocks);
        assert!(measurement.gated_blocks > 0);
    }

    /// Ten speakers spread round the listener, a layout no published channel
    /// order covers.
    fn ten_speaker_positions() -> Vec<crate::audio_restoration::LoudnessChannelPosition> {
        (0..10)
            .map(|index| crate::audio_restoration::LoudnessChannelPosition {
                azimuth_degrees: -180.0 + 36.0 * index as f64,
                elevation_degrees: 0.0,
                low_frequency_effect: false,
            })
            .collect()
    }

    #[test]
    fn a_request_can_declare_the_positions_of_a_layout_past_eight_channels() {
        let positions = ten_speaker_positions();
        let declared: Vec<Value> = positions
            .iter()
            .map(|position| {
                json!({
                    "azimuth_degrees": position.azimuth_degrees,
                    "elevation_degrees": position.elevation_degrees,
                })
            })
            .collect();
        let request = request_of(&json!({
            "source": "mem.wav",
            "output": "out.wav",
            "target_lufs": -23.0,
            "channel_positions": declared,
        }))
        .expect("the request carries a declared layout");
        assert_eq!(request.measure.channel_positions, positions);

        // A ten-channel programme has no published channel order, so the
        // request has to be the thing that says how it is measured.
        let samples = tone(2.0, 48000, 10, 997.0, 0.4);
        let topology = measurement_topology(0, false);
        let (result, delivered) =
            normalize_programme(&samples, 10, 48000, &request, &topology).unwrap();
        assert_eq!(delivered.len(), samples.len());
        let after = result.after.integrated_lufs.expect("the normalised programme measures");
        assert!(
            (after - (-23.0)).abs() < 0.6,
            "the normalised loudness reads {after}, target -23"
        );

        // The same request without the declared layout is refused rather than
        // measured on weights nobody chose.
        let bare = request_of(&json!({
            "source": "mem.wav",
            "output": "out.wav",
            "target_lufs": -23.0,
        }))
        .expect("the request itself is valid");
        assert!(bare.measure.channel_positions.is_empty());
        assert!(
            measure(&samples, 10, 48000, &bare.measure, 0).is_err(),
            "ten channels without positions have no published weights"
        );

        // A position outside the legal sphere is refused when the request is
        // read, not when the measurement runs.
        let bad = request_of(&json!({
            "source": "mem.wav",
            "output": "out.wav",
            "target_lufs": -23.0,
            "channel_positions": [
                {"azimuth_degrees": 181.0, "elevation_degrees": 0.0}
            ],
        }));
        assert!(bad.is_err(), "an azimuth outside the sphere must be refused");
    }

    #[test]
    fn the_limiter_holds_the_ceiling() {
        let samples = tone(2.0, 48000, 2, 997.0, 0.9);
        let mut process = ProcessSettings::default();
        process.ceiling_db = -6.0;
        let settings = MeasureSettings::default();
        let topology = measurement_topology(0, false);
        let (limited, receipt) =
            limit_to_ceiling(&samples, 2, 48000, &process, &settings, &topology).unwrap();
        let delivered = peaks_of(&limited, 2, &settings, &topology).unwrap();
        assert!(
            delivered.true_peak_dbtp <= -6.0 + 1e-4,
            "the delivered peak reads {}",
            delivered.true_peak_dbtp
        );
        assert_eq!(limited.len(), samples.len());
        assert!(receipt.reduction_db > 0.0);
    }

    #[test]
    fn the_oversampling_reader_sees_a_peak_between_samples() {
        // A signal whose samples all sit below the ceiling but whose continuous
        // form crosses it between two samples.
        let sample_rate = 48000u32;
        let frequency = sample_rate as f64 / 4.0;
        let frames = 4800;
        let mut samples = Vec::with_capacity(frames * 2);
        for frame in 0..frames {
            let value = 0.7f64
                * (2.0 * PI * frequency * frame as f64 / sample_rate as f64).sin()
                + 0.7 * (2.0 * PI * frequency * 2.0 * frame as f64 / sample_rate as f64).sin();
            samples.push(value as f32);
            samples.push(value as f32);
        }
        let planes = split_planes(&samples, 2);
        let sample_peak = planes
            .iter()
            .flat_map(|plane| plane.iter())
            .fold(0.0f64, |best, value| best.max(value.abs()));
        let kernel = interpolation_kernel(4, 8, 8.5).unwrap();
        let topology = measurement_topology(0, false);
        let true_peak = true_peak_amplitude(&planes, 2, &kernel, &topology);
        assert!(true_peak >= sample_peak);
    }

    #[test]
    fn yolo_and_uncapped_operational_parameters_are_accepted() {
        let req = request_of(&json!({
            "source": "/tmp/x.wav",
            "output": "/tmp/y.wav",
            "yolo": true,
            "workers": 1025,
            "max_passes": 128,
            "oversample": 64,
            "peak_kernel_half": 128,
            "peak_kernel_window": 40.0,
            "dynamics_ratio": 250.0,
        }))
        .unwrap();
        assert!(req.yolo);
        assert_eq!(req.workers, 1025);
        assert_eq!(req.max_passes, 128);
        assert_eq!(req.measure.oversample, 64);
        let plan = ResourcePlan::resolve(req.workers, req.yolo);
        assert!(plan.effective_yolo);
        assert_eq!(plan.memory_ceiling_bytes, None);
        assert_eq!(plan.effective_workers, 1025);
    }

    #[test]
    fn batch_output_uses_requested_format_extension() {
        let req = request_of(&json!({
            "sources": ["/tmp/a.wav", "/tmp/b.wav"],
            "output_directory": "/tmp/out",
            "format": "flac",
        }))
        .unwrap();
        assert_eq!(
            output_for(Path::new("/tmp/a.wav"), &req).unwrap(),
            PathBuf::from("/tmp/out/a.flac")
        );
        let auto_req = request_of(&json!({
            "sources": ["/tmp/a.wav", "/tmp/b.wav"],
            "output_directory": "/tmp/out",
            "format": "auto",
        }))
        .unwrap();
        assert_eq!(
            output_for(Path::new("/tmp/a.wav"), &auto_req).unwrap(),
            PathBuf::from("/tmp/out/a.wav")
        );
    }

    #[test]
    fn a_request_with_an_unknown_field_is_refused_by_name() {
        let input = json!({"source": "/tmp/x.wav", "nonsense": 1});
        let error = request_of(&input).unwrap_err();
        assert!(error.contains("nonsense"), "{error}");
    }

    #[test]
    fn a_profile_supplies_the_targets_it_owns() {
        let input = json!({"source": "/tmp/x.wav", "profile": "atsc_a85"});
        let request = request_of(&input).unwrap();
        assert_eq!(request.target_lufs, -24.0);
        assert_eq!(request.process.ceiling_db, -2.0);
    }

    #[test]
    fn a_custom_profile_must_name_both_targets() {
        let input = json!({"source": "/tmp/x.wav", "profile": "custom"});
        let error = request_of(&input).unwrap_err();
        assert!(error.contains("target_lufs"), "{error}");
    }

    #[test]
    fn bitrate_kbps_rejects_u32_overflow_instead_of_wrapping() {
        // 2^32 + 128 previously wrapped silently to 128 via `as u32`.
        let wrapped = json!({
            "source": "in.wav",
            "output": "out.mp3",
            "format": "mp3",
            "bitrate_kbps": 4_294_967_424u64,
        });
        let err = request_of(&wrapped).expect_err("2^32 + 128 must be rejected");
        assert!(err.contains("bitrate_kbps"), "{err}");

        let max_u64 = json!({
            "source": "in.wav",
            "output": "out.mp3",
            "bitrate_kbps": u64::MAX,
        });
        assert!(request_of(&max_u64).is_err());

        let fractional = json!({
            "source": "in.wav",
            "output": "out.mp3",
            "bitrate_kbps": 128.5,
        });
        assert!(request_of(&fractional).is_err());

        let mut saved = Map::new();
        saved.insert("bitrate_kbps".into(), json!(4_294_967_424u64));
        let saved_err = validate_defaults(&saved).expect_err("saved overflow must be rejected");
        assert!(saved_err.contains("bitrate_kbps"), "{saved_err}");

        let valid = request_of(&json!({
            "source": "in.wav",
            "output": "out.mp3",
            "format": "mp3",
            "bitrate_kbps": 128,
        }))
        .unwrap();
        assert_eq!(valid.bitrate_kbps, 128);
    }

    #[test]
    fn batch_memory_coordinator_enforces_aggregate_ceiling_and_refuses_oversized_before_read() {
        let _env_lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("loudness-normalizer-batch-memory");
        let samples = tone(2.0, 48_000, 2, 1000.0, 0.1);
        let mut sources = Vec::new();
        for idx in 0..4 {
            let path = dir.path.join(format!("src_{idx}.wav"));
            let track = crate::audio_mastering::Soundtrack::new(48_000, 2, samples.clone());
            let prog = crate::audio_io::MediaProgram::audio_only(vec![track]);
            crate::audio_io::write_media(&path, &prog, Some("wav"), 0).unwrap();
            sources.push(path);
        }

        let probe = probe_source_memory(&sources[0], false).unwrap();
        let per_file = probe.peak_bytes();
        assert!(per_file > 0);

        // Tight ceiling below one file: refused upfront before reading payload.
        let mut tight_plan = ResourcePlan::resolve(2, false);
        tight_plan.mode = crate::memory_budget::ResourceMode::Standard;
        tight_plan.effective_yolo = false;
        tight_plan.memory_ceiling_bytes = Some(per_file / 2);
        let tight_coord = BatchMemoryCoordinator::new(&tight_plan);
        let req_single = request_of(&json!({
            "source": sources[0].display().to_string(),
            "output": dir.path.join("refused.wav").display().to_string(),
        }))
        .unwrap();
        let topo = tight_plan.topology(Some(1));
        let err = normalize_source(
            &sources[0],
            &dir.path.join("refused.wav"),
            &req_single,
            &tight_plan,
            &tight_coord,
            &topo,
        )
        .expect_err("oversized source must be refused under tight Standard ceiling");
        assert!(err.contains("memory budget"), "{err}");
        assert!(!dir.path.join("refused.wav").exists());
        assert_eq!(tight_coord.current_reserved_bytes(), 0);

        // Aggregate batch ceiling allowing 1 file at a time (1.5x one file)
        // across 4 concurrent threads: all 4 succeed and aggregate peak
        // reservation never exceeds the ceiling.
        let batch_ceiling = per_file + per_file / 2;
        let mut batch_plan = ResourcePlan::resolve(4, false);
        batch_plan.mode = crate::memory_budget::ResourceMode::Standard;
        batch_plan.effective_yolo = false;
        batch_plan.memory_ceiling_bytes = Some(batch_ceiling);
        let batch_coord = BatchMemoryCoordinator::new(&batch_plan);
        let out_dir = dir.path.join("batch-out");
        std::fs::create_dir_all(&out_dir).unwrap();
        let req_batch = request_of(&json!({
            "sources": sources.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "output_directory": out_dir.display().to_string(),
        }))
        .unwrap();
        std::thread::scope(|scope| {
            for (idx, src) in sources.iter().enumerate() {
                let out = out_dir.join(format!("out_{idx}.wav"));
                let req = &req_batch;
                let plan = &batch_plan;
                let coord = &batch_coord;
                scope.spawn(move || {
                    let topo = plan.topology(Some(1));
                    let res = normalize_source(src, &out, req, plan, coord, &topo)
                        .expect("batch file must succeed under aggregate budget");
                    assert!(out.is_file());
                    let lufs = res["output_lufs"].as_f64().unwrap();
                    assert!((lufs - -23.0).abs() <= 0.6, "lufs={lufs}");
                });
            }
        });
        assert!(
            batch_coord.peak_reserved_bytes() <= batch_ceiling,
            "aggregate peak {} exceeded ceiling {}",
            batch_coord.peak_reserved_bytes(),
            batch_ceiling
        );
        assert!(batch_coord.peak_reserved_bytes() >= per_file);
        assert_eq!(batch_coord.current_reserved_bytes(), 0);
    }

    #[test]
    fn overwrite_failure_preserves_existing_destination_intact() {
        let _env_lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("loudness-normalizer-overwrite-preserve");
        let src = dir.path.join("src.wav");
        let preserve_wav = dir.path.join("preserve.wav");
        let preserve_mp3 = dir.path.join("preserve.mp3");
        let samples = tone(2.0, 48_000, 2, 1000.0, 0.08);
        let prog = crate::audio_io::MediaProgram::audio_only(vec![
            crate::audio_mastering::Soundtrack::new(48_000, 2, samples),
        ]);
        crate::audio_io::write_media(&src, &prog, Some("wav"), 0).unwrap();
        std::fs::write(&preserve_wav, b"EXISTING-WAV-SENTINEL").unwrap();
        std::fs::write(&preserve_mp3, b"EXISTING-MP3-SENTINEL").unwrap();

        let plan = ResourcePlan::resolve(1, false);
        let coord = BatchMemoryCoordinator::new(&plan);
        let topo = plan.topology(Some(1));

        // 1. Format/extension mismatch with overwrite=true must keep preserve.wav intact.
        let mismatch_req = request_of(&json!({
            "source": src.display().to_string(),
            "output": preserve_wav.display().to_string(),
            "format": "mp3",
            "overwrite": true,
        }))
        .unwrap();
        let err = normalize_source(&src, &preserve_wav, &mismatch_req, &plan, &coord, &topo)
            .expect_err("format mismatch must fail");
        assert!(err.contains("does not match output extension"), "{err}");
        assert_eq!(
            std::fs::read(&preserve_wav).unwrap(),
            b"EXISTING-WAV-SENTINEL"
        );

        // 2. Codec bitrate rejection inside write_media with overwrite=true must keep preserve.mp3 intact.
        let bad_br_req = request_of(&json!({
            "source": src.display().to_string(),
            "output": preserve_mp3.display().to_string(),
            "format": "mp3",
            "bitrate_kbps": 5,
            "overwrite": true,
        }))
        .unwrap();
        let err = normalize_source(&src, &preserve_mp3, &bad_br_req, &plan, &coord, &topo)
            .expect_err("invalid mp3 bitrate must fail");
        assert!(err.contains("bitrate_kbps"), "{err}");
        assert_eq!(
            std::fs::read(&preserve_mp3).unwrap(),
            b"EXISTING-MP3-SENTINEL"
        );

        // No stray staging files remain in the directory.
        let stray: Vec<_> = std::fs::read_dir(&dir.path)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".loudness-stage-"))
            .collect();
        assert!(stray.is_empty(), "stray staging files left behind: {stray:?}");
    }

    #[test]
    fn batch_cross_index_collision_is_refused_before_writing_anything() {
        let _env_lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("loudness-normalizer-batch-collision");
        let a_wav = dir.path.join("a.wav");
        let a_norm_wav = dir.path.join("a_norm.wav");
        let a_samples = tone(2.0, 48_000, 2, 440.0, 0.035);
        let a_norm_samples = tone(2.0, 48_000, 2, 1500.0, 0.22);
        crate::audio_io::write_media(
            &a_wav,
            &crate::audio_io::MediaProgram::audio_only(vec![
                crate::audio_mastering::Soundtrack::new(48_000, 2, a_samples),
            ]),
            Some("wav"),
            0,
        )
        .unwrap();
        crate::audio_io::write_media(
            &a_norm_wav,
            &crate::audio_io::MediaProgram::audio_only(vec![
                crate::audio_mastering::Soundtrack::new(48_000, 2, a_norm_samples),
            ]),
            Some("wav"),
            0,
        )
        .unwrap();
        let original_a = std::fs::read(&a_wav).unwrap();
        let original_a_norm = std::fs::read(&a_norm_wav).unwrap();

        // Forward order: output of index 0 (`a_norm.wav`) aliases source at index 1.
        let forward_err = operation(&json!({
            "sources": [a_wav.display().to_string(), a_norm_wav.display().to_string()],
            "output_directory": dir.path.display().to_string(),
            "name_template": "{name}_norm",
            "format": "wav",
            "overwrite": true,
            "workers": 1,
        }))
        .expect_err("cross-index batch collision must be refused before writing");
        assert!(
            forward_err.contains("collides with batch source"),
            "unexpected forward collision error: {forward_err}"
        );
        assert_eq!(std::fs::read(&a_wav).unwrap(), original_a);
        assert_eq!(std::fs::read(&a_norm_wav).unwrap(), original_a_norm);
        assert!(!dir.path.join("a_norm_norm.wav").exists());

        // Reversed order: output of index 1 (`a_norm.wav`) aliases source at index 0.
        let reverse_err = operation(&json!({
            "sources": [a_norm_wav.display().to_string(), a_wav.display().to_string()],
            "output_directory": dir.path.display().to_string(),
            "name_template": "{name}_norm",
            "format": "wav",
            "overwrite": true,
            "workers": 1,
        }))
        .expect_err("reversed cross-index batch collision must be refused before writing");
        assert!(
            reverse_err.contains("collides with batch source"),
            "unexpected reverse collision error: {reverse_err}"
        );
        assert_eq!(std::fs::read(&a_wav).unwrap(), original_a);
        assert_eq!(std::fs::read(&a_norm_wav).unwrap(), original_a_norm);
        assert!(!dir.path.join("a_norm_norm.wav").exists());

        // Path spelling alias (`./` segment in output_directory) is caught too.
        let alias_dir = dir.path.join(".");
        let alias_err = operation(&json!({
            "sources": [a_wav.display().to_string(), a_norm_wav.display().to_string()],
            "output_directory": alias_dir.display().to_string(),
            "name_template": "{name}_norm",
            "format": "wav",
            "overwrite": true,
        }))
        .expect_err("aliased cross-index batch collision must be refused");
        assert!(alias_err.contains("collides with batch source"), "{alias_err}");
        assert_eq!(std::fs::read(&a_norm_wav).unwrap(), original_a_norm);
    }

    #[test]
    fn lossy_true_peak_ceiling_is_enforced_before_publishing() {
        let _env_lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("loudness-normalizer-lossy-ceiling");
        let src = dir.path.join("hot.wav");
        // Two-tone hot fixture (1000 Hz @ 0.52 + 250 Hz @ 0.47) at 48 kHz stereo.
        let frames = 48_000 * 3;
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f64 / 48_000.0;
            let v = (0.52 * (2.0 * PI * 1000.0 * t).sin() + 0.47 * (2.0 * PI * 250.0 * t).sin())
                .clamp(-1.0, 1.0) as f32;
            samples.push(v);
            samples.push(v);
        }
        crate::audio_io::write_media(
            &src,
            &crate::audio_io::MediaProgram::audio_only(vec![
                crate::audio_mastering::Soundtrack::new(48_000, 2, samples),
            ]),
            Some("wav"),
            0,
        )
        .unwrap();

        let ceiling = -0.5;
        let topo = measurement_topology(1, false);
        for (ext, bitrate) in [
            ("mp3", 32u32),
            ("mp3", 128),
            ("aac", 96),
            ("ogg", 96),
            ("opus", 64),
        ] {
            let out = dir.path.join(format!("hot-{bitrate}.{ext}"));
            let doc = operation(&json!({
                "source": src.display().to_string(),
                "output": out.display().to_string(),
                "profile": "custom",
                "target_lufs": -1.0,
                "ceiling_db": ceiling,
                "format": ext,
                "bitrate_kbps": bitrate,
            }))
            .unwrap_or_else(|e| panic!("{ext}@{bitrate} failed: {e}"));
            assert_eq!(doc["summary"]["written"], json!(1), "{ext}@{bitrate}: {doc}");
            assert!(out.is_file(), "{ext}@{bitrate} output must exist");
            let reported_tp = doc["files"][0]["true_peak_after_dbtp"].as_f64().unwrap();
            assert!(
                reported_tp <= ceiling,
                "{ext}@{bitrate} reported true_peak_after_dbtp {reported_tp} exceeded ceiling {ceiling}"
            );
            // Independently decode and re-measure the published file on disk.
            let decoded = crate::audio_io::read_media(&out).unwrap();
            let tr = &decoded.audio[0];
            let measured = measure_with_topology(
                &tr.samples,
                tr.channels,
                tr.sample_rate,
                &MeasureSettings::default(),
                &topo,
            )
            .unwrap();
            assert!(
                measured.true_peak_dbtp <= ceiling,
                "{ext}@{bitrate} published decoded true peak {} exceeded ceiling {ceiling}",
                measured.true_peak_dbtp
            );
        }

        // No stray staging files remain in the directory.
        let stray: Vec<_> = std::fs::read_dir(&dir.path)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".loudness-stage-"))
            .collect();
        assert!(stray.is_empty(), "stray staging files left behind: {stray:?}");
    }
}
