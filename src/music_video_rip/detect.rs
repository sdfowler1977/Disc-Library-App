//! Where one music video ends and the next begins inside a continuous
//! capture.
//!
//! A capture of a music-video channel holds several videos back to back, and
//! nothing in the file says where one ends and the next begins. This module
//! measures it from the recording itself, in two ways at once.
//!
//! The audio says where a song changes: a silence run, a sudden change in
//! the spectrum, the start of a beat, and the way one video's opening
//! repeats the last one's. The pictures say where the video changes: a cut
//! between shots, a title card, a change in the letterbox, a change in the
//! corner where a logo sits.
//!
//! The two are read independently and then joined. A boundary the audio and
//! the pictures both agree on is certain; a boundary only one of them sees
//! is weaker, and it is kept only when it is strong enough. Every boundary
//! carries a confidence between nothing and everything, and the same
//! recording always measures the same way.
//!
//! Every bound the measurement runs on lives in [`DetectSettings`], so the
//! caller decides how eager the detection is and how finely it looks.

use std::cmp::Ordering;
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use super::R;
use crate::audio_track_splitter::audio_codecs::{aiff, flac, mpeg_audio, ogg, opus};
use crate::audio_track_splitter::mkv_audio;
use crate::audio_track_splitter::stream::InputFormat;
use crate::media_pipeline::aac_lc::{self, AacLcStreamDecoder};
use crate::media_pipeline::analysis;
use crate::media_pipeline::h264::BaselineH264Decoder;
use crate::media_pipeline::mkv::{self, MkvDemuxTrack};
use crate::media_pipeline::mp4::{self, Mp4Track};
use crate::memory_budget::BudgetPolicy;

/// Every bound the detection runs on.
///
/// Nothing here is fixed by the product: the caller chooses how eager the
/// detection is, how finely the sound and the pictures are measured, how
/// strong a signal has to be to count, and how much each kind of evidence
/// weighs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DetectSettings {
    /// How eagerly a boundary is kept, between nothing and everything.
    pub sensitivity: f64,
    /// The shortest clip the detection will keep.
    pub min_clip_ms: u64,
    /// The longest clip the detection will keep. Zero keeps every length,
    /// so nothing is capped.
    pub max_clip_ms: u64,
    /// The level at or below which a window counts as silent, in decibels
    /// relative to full scale.
    pub silence_db: f64,
    /// The shortest silence that separates two clips.
    pub min_silence_ms: u64,
    /// The span around a boundary in which two measures count as one.
    pub boundary_window_ms: u64,
    /// The confidence a boundary must reach when nothing is known of it.
    pub confidence_floor: f64,
    /// How much the sensitivity moves the confidence a boundary needs.
    pub confidence_span: f64,
    /// The span of one window of sound level.
    pub level_window_ms: u64,
    /// The distance between one window of sound level and the next.
    pub level_hop_ms: u64,
    /// The size of the transform the spectrum is measured with.
    pub fft_size: u32,
    /// The distance between one spectral frame and the next.
    pub frame_hop_ms: u64,
    /// The spectral peak floor as a share of the frame's loudest peak, in
    /// percent.
    pub peak_floor_percent: u32,
    /// The spectral peaks one frame contributes.
    pub peaks_per_frame: u32,
    /// The quantized-bin slack two peaks may carry and still count as one
    /// peak.
    pub peak_tolerance: u32,
    /// The share of peaks that must change for a spectrum to count as
    /// changed, in percent.
    pub spectral_change_percent: u32,
    /// The span around a beat in which a boundary may sit.
    pub onset_match_ms: u64,
    /// The slowest tempo the detection will believe, in beats a minute.
    pub tempo_min_bpm: f64,
    /// The fastest tempo the detection will believe, in beats a minute.
    pub tempo_max_bpm: f64,
    /// The width and height of the grid a picture is reduced to.
    pub grid_size: u32,
    /// The luma at or below which a pixel counts as dark.
    pub black_luma: u32,
    /// The mean luma movement at or above which one picture is a shot
    /// change against the next.
    pub shot_change_level: u32,
    /// The mean luma movement at or below which a picture counts as still.
    pub still_level: u32,
    /// The still pictures in a row that make a title card.
    pub title_card_frames: u32,
    /// The share of extreme pixels at or above which a still picture is a
    /// title card, in percent.
    pub title_card_extreme_percent: u32,
    /// The corner movement at or above which an overlay is said to have
    /// changed.
    pub overlay_change_level: u32,
    /// How much a silence at a boundary weighs.
    pub silence_weight: f64,
    /// How much a change of spectrum at a boundary weighs.
    pub spectral_weight: f64,
    /// How much a beat at a boundary weighs.
    pub onset_weight: f64,
    /// How much a shot change at a boundary weighs.
    pub shot_weight: f64,
    /// How much a title card at a boundary weighs.
    pub title_card_weight: f64,
    /// How much a change of letterbox at a boundary weighs.
    pub letterbox_weight: f64,
    /// How much a change of overlay at a boundary weighs.
    pub overlay_weight: f64,
}

impl Default for DetectSettings {
    fn default() -> Self {
        Self {
            sensitivity: 0.5,
            min_clip_ms: 10_000,
            max_clip_ms: 0,
            silence_db: -45.0,
            min_silence_ms: 400,
            boundary_window_ms: 1_500,
            confidence_floor: 0.55,
            confidence_span: 0.25,
            level_window_ms: 20,
            level_hop_ms: 10,
            fft_size: 1024,
            frame_hop_ms: 512,
            peak_floor_percent: 40,
            peaks_per_frame: 12,
            peak_tolerance: 3,
            spectral_change_percent: 12,
            onset_match_ms: 120,
            tempo_min_bpm: 60.0,
            tempo_max_bpm: 180.0,
            grid_size: 32,
            black_luma: 24,
            shot_change_level: 10,
            still_level: 2,
            title_card_frames: 6,
            title_card_extreme_percent: 35,
            overlay_change_level: 5,
            silence_weight: 0.45,
            spectral_weight: 0.35,
            onset_weight: 0.20,
            shot_weight: 0.40,
            title_card_weight: 0.25,
            letterbox_weight: 0.20,
            overlay_weight: 0.15,
        }
    }
}

/// What the audio says about one boundary.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudioEvidence {
    /// Whether the recording carries audio at all.
    pub available: bool,
    /// Whether a silence run sits at the boundary.
    pub silence: bool,
    /// How much the spectrum changes at the boundary, between nothing and
    /// everything.
    pub spectral_change: f64,
    /// Whether a beat starts at the boundary.
    pub onset_aligned: bool,
    /// The tempo of the recording, in beats a minute.
    pub tempo_bpm: Option<f64>,
    /// How much the opening after this boundary matches the opening after
    /// the last one, between nothing and everything.
    pub repeat_match: Option<f64>,
}

/// What the pictures say about one boundary.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VideoEvidence {
    /// Whether the recording carries pictures that could be read.
    pub available: bool,
    /// Whether the shot changes at the boundary.
    pub shot_change: bool,
    /// Whether a title card sits at the boundary.
    pub title_card: bool,
    /// Whether the letterbox changes at the boundary.
    pub letterbox_change: bool,
    /// Whether the corner of the picture changes at the boundary.
    pub overlay_change: bool,
}

/// One music video inside the recording.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    /// The place of this video in the recording, counting from one.
    pub index: usize,
    /// Where the video starts, in milliseconds from the start of the
    /// recording.
    pub start_ms: u64,
    /// Where the video ends, in milliseconds from the start of the recording.
    pub end_ms: u64,
    /// How certain the boundary is, between nothing and everything.
    pub confidence: f64,
    /// What the audio says about the boundary.
    pub audio: AudioEvidence,
    /// What the pictures say about the boundary.
    pub video: VideoEvidence,
}

impl Segment {
    /// The length of the video in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        self.end_ms.saturating_sub(self.start_ms)
    }
}

/// The whole measurement of a recording.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Detection {
    /// The length of the recording in milliseconds.
    pub duration_ms: u64,
    /// The music videos the recording holds.
    pub segments: Vec<Segment>,
    /// The places the detection considered a boundary and refused.
    pub rejected: Vec<Rejected>,
    /// Detected silence runs `(start_ms, duration_ms)` across the recording.
    pub silence_runs: Vec<(u64, u64)>,
    /// Actual concurrent worker count used by this detection run.
    pub workers_used: usize,
}

/// A place the detection saw a boundary and would not keep.
#[derive(Clone, Debug, PartialEq)]
pub struct Rejected {
    /// Where the boundary was, in milliseconds from the start of the
    /// recording.
    pub time_ms: u64,
    /// How certain the boundary was, between nothing and everything.
    pub confidence: f64,
    /// Why the boundary was refused.
    pub reason: &'static str,
}

/// Measure a recording and report the music videos inside it.
///
/// The sound and picture tracks are streamed independently without loading
/// the full media file or decoded PCM track into memory, accounted under the
/// active R16 resource policy, and analyzed concurrently across cores when
/// the policy permits. The same recording measured with the same settings
/// always measures the same way.
pub fn detect(path: &Path, settings: &DetectSettings) -> R<Detection> {
    let policy = crate::memory_budget::shared_system_policy();
    detect_with_policy(path, settings, &policy)
}

/// Measure a recording under an explicit R16 [`BudgetPolicy`].
pub(crate) fn detect_with_policy(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
) -> R<Detection> {
    detect_with_policy_and_workers(path, settings, policy, None)
}

/// Measure a recording under an explicit R16 [`BudgetPolicy`] and optional
/// per-request worker count.
pub(crate) fn detect_with_policy_and_workers(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
    requested_workers: Option<u32>,
) -> R<Detection> {
    super::check_detect_settings(settings)?;
    let (configured_workers, _) = super::resolve_configured_workers(policy, requested_workers);
    let configured_workers = configured_workers.max(1);
    let is_sol_audio = matches!(super::detect_file_format(path), Some(InputFormat::Sol));
    let (sound, pictures, workers_used) = if is_sol_audio {
        // SOL files are audio-only, so all configured workers are available
        // for parallel PCM decoding (DPCM remains sequential).
        let sound = analyse_sound_with_workers(path, settings, policy, configured_workers)?;
        let pictures = PictureAnalysis {
            workers_used: 1,
            ..PictureAnalysis::default()
        };
        let used = sound.workers_used.max(1).min(configured_workers);
        (sound, pictures, used)
    } else if configured_workers >= 2 {
        let video_worker_cap = configured_workers.saturating_sub(1).max(1);
        std::thread::scope(|scope| {
            let sound_handle = scope.spawn(|| analyse_sound_with_workers(path, settings, policy, 1));
            let picture_result = analyse_pictures(path, settings, policy, video_worker_cap);
            let sound_result = sound_handle
                .join()
                .unwrap_or_else(|_| Err("music_video_rip: audio analysis worker panicked".into()));
            let sound = sound_result?;
            let pictures = picture_result?;
            let used = 1usize
                .saturating_add(pictures.workers_used.max(1))
                .min(configured_workers);
            Ok::<_, String>((sound, pictures, used))
        })?
    } else {
        let sound = analyse_sound_with_workers(path, settings, policy, 1)?;
        let pictures = analyse_pictures(path, settings, policy, 1)?;
        (sound, pictures, 1)
    };
    if !sound.available && !pictures.available {
        return Err("music_video_rip: no decodable audio or video in the recording".into());
    }
    let mut detection = join(&sound, &pictures, settings);
    detection.workers_used = workers_used;
    Ok(detection)
}

// ---------------------------------------------------------------------------
// The sound (streaming)
// ---------------------------------------------------------------------------

/// The number of quantized frequency bins a spectral frame is drawn from
/// (matching `content_match::PEAK_ALPHABET`).
const PEAK_ALPHABET: usize = 64;

/// Incremental memory-budget reservation granularity for sparse audio event
/// lists emitted during streaming analysis.
const EVENT_BUDGET_CHUNK_BYTES: u64 = 64 * 1024;

/// What the recording sounds like, summarized into sparse events without
/// retaining per-window dense level or spectral vectors.
#[derive(Clone, Debug, Default)]
struct SoundAnalysis {
    available: bool,
    duration_ms: u64,
    level_hop_ms: u64,
    silence_runs: Vec<(u64, u64)>,
    spectral_events: Vec<(u64, f32)>,
    spectral_hop_ms: u64,
    onsets: Vec<u64>,
    repeat_events: Vec<(u64, f32)>,
    tempo_bpm: Option<f64>,
    workers_used: usize,
}

/// One bin in the sparse log-period tempo histogram.
#[derive(Clone, Copy, Debug, Default)]
struct TempoBin {
    /// Distinct change timestamps that matched this candidate period.
    hits: u32,
    /// Closeness-weighted support accumulated over those hits.
    weighted_support: f64,
    /// Sum of `weight * delta_ms` used to recover the exact weighted mean period.
    weighted_period_ms: f64,
}

/// Online tempo estimator that tracks inter-change intervals in a small
/// sliding timestamp ring and accumulates closeness-weighted support in a
/// sparse log-period histogram covering the full caller-configured BPM range
/// without an artificial bucket cap.
struct TempoTracker {
    hop_ms: u64,
    min_bpm: f64,
    max_bpm: f64,
    min_period_ms: f64,
    max_period_ms: f64,
    min_bin: i64,
    max_bin: i64,
    bins: BTreeMap<i64, TempoBin>,
    step_best: BTreeMap<i64, (f64, u64)>,
    step_best_reserved: usize,
    recent: VecDeque<u64>,
    total_changes: usize,
}

impl TempoTracker {
    const INITIAL_RECENT_RESERVE: usize = 64;
    const INITIAL_BIN_RESERVE: usize = 64;
    const INITIAL_STEP_RESERVE: usize = 64;
    /// Log-period bin width (~0.5% per bin; exact period is recovered from the
    /// closeness-weighted mean of observed intervals inside the winning bin).
    const LOG_STEP: f64 = 0.005;
    /// Estimated heap bytes per sparse histogram entry (key + value + BTree node overhead).
    const BIN_ENTRY_BYTES: u64 =
        (std::mem::size_of::<i64>() + std::mem::size_of::<TempoBin>() + 32) as u64;
    /// Estimated heap bytes per per-step scratch map entry (key + value + BTree node overhead).
    const STEP_ENTRY_BYTES: u64 =
        (std::mem::size_of::<i64>() + std::mem::size_of::<(f64, u64)>() + 32) as u64;

    fn estimate_bytes() -> u64 {
        (Self::INITIAL_RECENT_RESERVE as u64)
            .saturating_mul(std::mem::size_of::<u64>() as u64)
            .saturating_add(Self::BIN_ENTRY_BYTES.saturating_mul(Self::INITIAL_BIN_RESERVE as u64))
            .saturating_add(
                Self::STEP_ENTRY_BYTES.saturating_mul(Self::INITIAL_STEP_RESERVE as u64),
            )
    }

    fn period_to_bin_floor(period_ms: f64) -> i64 {
        (period_ms.ln() / Self::LOG_STEP).floor() as i64
    }

    fn period_to_bin_ceil(period_ms: f64) -> i64 {
        (period_ms.ln() / Self::LOG_STEP).ceil() as i64
    }

    fn bin_center_period(bin: i64) -> f64 {
        (bin as f64 * Self::LOG_STEP).exp()
    }

    fn new(hop_ms: u64, min_bpm: f64, max_bpm: f64) -> Self {
        let min_bpm = if min_bpm.is_finite() && min_bpm > 0.0 {
            min_bpm
        } else {
            1.0
        };
        let max_bpm = if max_bpm.is_finite() && max_bpm >= min_bpm {
            max_bpm
        } else {
            min_bpm
        };
        let min_period_ms = (60_000.0 / max_bpm).max(1e-12);
        let max_period_ms = (60_000.0 / min_bpm).min(u64::MAX as f64).max(min_period_ms);
        let min_bin = Self::period_to_bin_floor(min_period_ms);
        let max_bin = Self::period_to_bin_ceil(max_period_ms);
        Self {
            hop_ms: hop_ms.max(1),
            min_bpm,
            max_bpm,
            min_period_ms,
            max_period_ms,
            min_bin,
            max_bin,
            bins: BTreeMap::new(),
            step_best: BTreeMap::new(),
            step_best_reserved: 0,
            recent: VecDeque::with_capacity(Self::INITIAL_RECENT_RESERVE),
            total_changes: 0,
        }
    }

    fn try_push<F>(&mut self, time_ms: u64, mut reserve: F) -> R<()>
    where
        F: FnMut(u64) -> R<()>,
    {
        self.step_best.clear();
        let hop = self.hop_ms as f64;
        let step_mult = Self::LOG_STEP.exp();
        let half_bin_ratio = (0.5 * Self::LOG_STEP).exp() - 1.0;
        let max_useful_delta = self.max_period_ms * 1.51;
        let min_useful_delta = self.min_period_ms / 2.01;

        // Retain every observation that can still support a configured tempo.
        while self.recent.front().is_some_and(|&t| time_ms.saturating_sub(t) as f64 > max_useful_delta) {
            self.recent.pop_front();
        }
        if self.recent.len() == self.recent.capacity() {
            let additional = self.recent.capacity().max(1);
            reserve((additional as u64).saturating_mul(std::mem::size_of::<u64>() as u64))?;
            self.recent.try_reserve_exact(additional).map_err(|e| format!("Tempo history: {e}"))?;
        }
        for &prev in &self.recent {
            let delta = time_ms.saturating_sub(prev);
            if delta == 0 {
                continue;
            }
            let d = delta as f64;
            if d > max_useful_delta {
                continue;
            }
            if d < min_useful_delta {
                break;
            }
            let p_min = (d / 1.50).max((d / 1.10).min((d - hop).max(0.0))).max(1e-12);
            let p_max = (2.0 * d).min((d / 0.90).max(d + hop));
            let lo = Self::period_to_bin_floor(p_min).max(self.min_bin);
            let hi = Self::period_to_bin_ceil(p_max).min(self.max_bin);
            if lo > hi {
                continue;
            }
            let mut p = Self::bin_center_period(lo);
            for bin in lo..=hi {
                let tol = (p * 0.10).max(hop.min(p * 0.50));
                let err = (d - p).abs();
                if err <= tol {
                    let half_bin = p * half_bin_ratio;
                    let eff_err = (err - half_bin).max(0.0);
                    let weight = if tol > 0.0 {
                        let norm = (eff_err / tol).min(1.0);
                        1.0 - 0.9 * norm * norm
                    } else {
                        1.0
                    };
                    if let Some(best) = self.step_best.get_mut(&bin) {
                        if weight > best.0 {
                            *best = (weight, delta);
                        }
                    } else {
                        let next_len = self.step_best.len() + 1;
                        if next_len > self.step_best_reserved {
                            let add = (next_len - self.step_best_reserved) as u64;
                            if let Err(err) =
                                reserve(add.saturating_mul(Self::STEP_ENTRY_BYTES))
                            {
                                self.step_best.clear();
                                return Err(err);
                            }
                            self.step_best_reserved = next_len;
                        }
                        self.step_best.insert(bin, (weight, delta));
                    }
                }
                p *= step_mult;
            }
        }

        let new_bins = self
            .step_best
            .keys()
            .filter(|k| !self.bins.contains_key(k))
            .count() as u64;
        if new_bins > 0 {
            if let Err(err) = reserve(new_bins.saturating_mul(Self::BIN_ENTRY_BYTES)) {
                self.step_best.clear();
                return Err(err);
            }
        }
        for (&bin, &(weight, delta)) in &self.step_best {
            let entry = self.bins.entry(bin).or_default();
            entry.hits = entry.hits.saturating_add(1);
            entry.weighted_support += weight;
            entry.weighted_period_ms += weight * (delta as f64);
        }
        self.step_best.clear();
        self.total_changes += 1;

        self.recent.push_back(time_ms);
        Ok(())
    }

    #[cfg(test)]
    fn push(&mut self, time_ms: u64) {
        let _ = self.try_push(time_ms, |_| Ok(()));
    }

    fn finish(&self) -> Option<f64> {
        if self.total_changes < 4 || self.bins.is_empty() {
            return None;
        }
        let mut best: Option<(f64, u32, f64)> = None;
        for bin in self.bins.values() {
            if (bin.hits as usize) * 2 < self.total_changes || bin.weighted_support <= 0.0 {
                continue;
            }
            let mean_period_ms = bin.weighted_period_ms / bin.weighted_support;
            if !mean_period_ms.is_finite() || mean_period_ms <= 0.0 {
                continue;
            }
            let raw_bpm = 60_000.0 / mean_period_ms;
            if raw_bpm < self.min_bpm * (1.0 - 1e-9) || raw_bpm > self.max_bpm * (1.0 + 1e-9) {
                continue;
            }
            let bpm = raw_bpm.clamp(self.min_bpm, self.max_bpm);
            let better = match best {
                None => true,
                Some((best_support, best_hits, best_bpm)) => {
                    if (bin.weighted_support - best_support).abs() > 1e-9 {
                        bin.weighted_support > best_support
                    } else if bin.hits != best_hits {
                        bin.hits > best_hits
                    } else {
                        bpm > best_bpm
                    }
                }
            };
            if better {
                best = Some((bin.weighted_support, bin.hits, bpm));
            }
        }
        best.map(|(_, _, bpm)| bpm)
    }
}

/// Streaming sound analyzer that computes silence runs, sparse spectral change
/// events, onsets, local repeat-match peaks, and tempo in O(window + FFT)
/// working memory without retaining per-window dense level or spectrum vectors.
/// Every working buffer and any sparse event list growth is accounted against
/// the active R16 [`BudgetPolicy`] before allocation.
struct SoundStreamAnalyzer<'a> {
    policy: &'a BudgetPolicy,
    lease: super::BudgetLease,
    base_bytes: u64,
    output_used_bytes: u64,
    sample_rate: u32,
    channels: usize,
    total_frames: u64,
    level_hop_ms: u64,
    spectral_hop_ms: u64,
    silence_db: f64,
    spectral_change_percent: u32,
    // RMS rolling window & online silence detector
    rms_window_samples: usize,
    rms_step_samples: usize,
    rms_buf: Vec<f32>,
    rms_skip: usize,
    level_idx: u64,
    silence_run_start: Option<u64>,
    silence_runs: Vec<(u64, u64)>,
    // Bounded ring buffer for online opening-repeat measurement
    repeat_window: usize,
    repeat_step: usize,
    repeat_eval_stride: u64,
    repeat_ring: VecDeque<f32>,
    repeat_ring_start: u64,
    repeat_events: Vec<(u64, f32)>,
    // Spectral rolling window & reusable FFT scratch buffers
    fft_size: usize,
    fft_hop_samples: usize,
    peak_floor_percent: u32,
    peaks_per_frame: usize,
    peak_tolerance: u8,
    hann: Vec<f64>,
    twiddles: Vec<Vec<(f64, f64)>>,
    fft_re: Vec<f64>,
    fft_im: Vec<f64>,
    fft_mag: Vec<f64>,
    mono_buf: Vec<f32>,
    mono_skip: usize,
    prev_peaks: Option<Vec<u8>>,
    spectral_frame_idx: u64,
    spectral_events: Vec<(u64, f32)>,
    onsets: Vec<u64>,
    tempo: TempoTracker,
}

impl<'a> SoundStreamAnalyzer<'a> {
    fn try_new(
        sample_rate: u32,
        channels: usize,
        settings: &DetectSettings,
        policy: &'a BudgetPolicy,
    ) -> R<Self> {
        let rate = u64::from(sample_rate.max(1));
        let channels = channels.max(1);
        let level_hop_ms = settings.level_hop_ms.max(1);
        let spectral_hop_ms = settings.frame_hop_ms.max(1);
        let frames_for = |ms: u64| -> R<usize> {
            let frames = (u128::from(ms) * u128::from(rate) / 1000).max(1);
            usize::try_from(frames).map_err(|_| "Audio window exceeds addressable storage".into())
        };
        let window_frames = frames_for(settings.level_window_ms)?;
        let hop_frames = frames_for(level_hop_ms)?;
        let rms_window_samples = window_frames.saturating_mul(channels);
        let rms_step_samples = hop_frames.saturating_mul(channels);

        let fft_size = settings.fft_size as usize;
        let fft_enabled = fft_size >= 16 && (fft_size & (fft_size - 1)) == 0;
        let active_fft = if fft_enabled { fft_size } else { 0 };
        let fft_hop_samples = frames_for(spectral_hop_ms)?;

        let repeat_window = usize::try_from(settings.level_window_ms.max(1))
            .ok().and_then(|v| v.checked_mul(10))
            .ok_or("Audio window exceeds addressable storage")?;
        let repeat_step = (level_hop_ms as usize).max(1);
        let repeat_eval_stride = ((settings.boundary_window_ms / 4) / level_hop_ms).max(1);

        // Account for all fixed working buffers and initial sparse-event budget
        // BEFORE allocating them.
        let rms_bytes = (rms_window_samples as u64)
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f32>() as u64);
        let mono_bytes = (active_fft as u64)
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f32>() as u64);
        let fft_stages = if active_fft > 0 {
            u64::from(usize::BITS - active_fft.leading_zeros() - 1)
        } else {
            0
        };
        let fft_bytes = (active_fft as u64)
            .saturating_mul(std::mem::size_of::<f64>() as u64)
            .saturating_mul(4)
            .saturating_add(
                (active_fft as u64 / 2 + 1)
                    .saturating_mul(std::mem::size_of::<f64>() as u64),
            )
            .saturating_add(
                (active_fft as u64 / 2)
                    .saturating_mul(fft_stages)
                    .saturating_mul(16),
            );
        let repeat_bytes = (repeat_window as u64)
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f32>() as u64);
        let tempo_bytes = TempoTracker::estimate_bytes();
        let base_bytes = rms_bytes
            .saturating_add(mono_bytes)
            .saturating_add(fft_bytes)
            .saturating_add(repeat_bytes)
            .saturating_add(tempo_bytes);
        let working_bytes = base_bytes.saturating_add(EVENT_BUDGET_CHUNK_BYTES);

        let initial_lease = super::acquire_budget(policy, "detect_audio_analyzer", working_bytes)?;

        let (hann, twiddles, fft_re, fft_im, fft_mag) = if fft_enabled {
            let hann: Vec<f64> = (0..fft_size)
                .map(|i| {
                    0.5 - 0.5
                        * (2.0 * std::f64::consts::PI * i as f64 / (fft_size - 1) as f64).cos()
                })
                .collect();
            let stages = usize::BITS - fft_size.leading_zeros() - 1;
            let twiddles: Vec<Vec<(f64, f64)>> = (1..=stages)
                .map(|stage| {
                    let len = 1usize << stage;
                    let angle = -2.0 * std::f64::consts::PI / len as f64;
                    (0..len / 2)
                        .map(|k| ((k as f64 * angle).cos(), (k as f64 * angle).sin()))
                        .collect()
                })
                .collect();
            (
                hann,
                twiddles,
                vec![0.0f64; fft_size],
                vec![0.0f64; fft_size],
                vec![0.0f64; fft_size / 2 + 1],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        Ok(Self {
            policy,
            lease: initial_lease,
            base_bytes,
            output_used_bytes: 0,
            sample_rate: sample_rate.max(1),
            channels,
            total_frames: 0,
            level_hop_ms,
            spectral_hop_ms,
            silence_db: settings.silence_db,
            spectral_change_percent: settings.spectral_change_percent,
            rms_window_samples,
            rms_step_samples,
            rms_buf: Vec::with_capacity(rms_window_samples.saturating_mul(2)),
            rms_skip: 0,
            level_idx: 0,
            silence_run_start: None,
            silence_runs: Vec::new(),
            repeat_window,
            repeat_step,
            repeat_eval_stride,
            repeat_ring: VecDeque::with_capacity(repeat_window.saturating_mul(2) + 1),
            repeat_ring_start: 0,
            repeat_events: Vec::new(),
            fft_size: active_fft,
            fft_hop_samples,
            peak_floor_percent: settings.peak_floor_percent,
            peaks_per_frame: settings.peaks_per_frame.max(1) as usize,
            peak_tolerance: settings.peak_tolerance as u8,
            hann,
            twiddles,
            fft_re,
            fft_im,
            fft_mag,
            mono_buf: Vec::with_capacity(active_fft.saturating_mul(2)),
            mono_skip: 0,
            prev_peaks: None,
            spectral_frame_idx: 0,
            spectral_events: Vec::new(),
            onsets: Vec::new(),
            tempo: TempoTracker::new(
                spectral_hop_ms,
                settings.tempo_min_bpm,
                settings.tempo_max_bpm,
            ),
        })
    }

    /// Account for sparse event output bytes against the active R16 memory
    /// budget BEFORE growing any event vector past the reserved block.
    fn reserve_event_bytes(&mut self, bytes: u64) -> R<()> {
        let next = self.output_used_bytes.saturating_add(bytes);
        let needed_total = self.base_bytes.saturating_add(next);
        self.lease.ensure(
            self.policy,
            "detect_audio_events",
            needed_total,
            EVENT_BUDGET_CHUNK_BYTES,
        )?;
        self.output_used_bytes = next;
        Ok(())
    }

    fn push_silence_run(&mut self, start_ms: u64, duration_ms: u64) -> R<()> {
        self.reserve_event_bytes(std::mem::size_of::<(u64, u64)>() as u64)?;
        self.silence_runs.push((start_ms, duration_ms));
        Ok(())
    }

    fn push_repeat_event(&mut self, time_ms: u64, score: f32) -> R<()> {
        self.reserve_event_bytes(std::mem::size_of::<(u64, f32)>() as u64)?;
        self.repeat_events.push((time_ms, score));
        Ok(())
    }

    fn push_spectral_event(&mut self, time_ms: u64, change_pct: f32) -> R<()> {
        self.reserve_event_bytes(std::mem::size_of::<(u64, f32)>() as u64)?;
        self.spectral_events.push((time_ms, change_pct));
        Ok(())
    }

    fn push_onset(&mut self, time_ms: u64) -> R<()> {
        self.reserve_event_bytes(std::mem::size_of::<u64>() as u64)?;
        self.onsets.push(time_ms);
        Ok(())
    }

    fn push_tempo(&mut self, time_ms: u64) -> R<()> {
        let policy = self.policy;
        let lease = &mut self.lease;
        let base_bytes = self.base_bytes;
        let used = &mut self.output_used_bytes;
        self.tempo.try_push(time_ms, |bytes| {
            let next = used.saturating_add(bytes);
            let needed_total = base_bytes.saturating_add(next);
            lease.ensure(
                policy,
                "detect_audio_events",
                needed_total,
                EVENT_BUDGET_CHUNK_BYTES,
            )?;
            *used = next;
            Ok(())
        })
    }

    /// Process one streaming RMS level window online without retaining dense
    /// per-window level history.
    fn push_level(&mut self, db: f64) -> R<()> {
        let idx = self.level_idx;
        self.level_idx = self.level_idx.saturating_add(1);

        // Online silence run tracking.
        let mut silence_ended = false;
        if db <= self.silence_db {
            if self.silence_run_start.is_none() {
                self.silence_run_start = Some(idx);
            }
        } else if let Some(start) = self.silence_run_start.take() {
            let start_ms = start * self.level_hop_ms;
            let end_ms = idx * self.level_hop_ms;
            self.push_silence_run(start_ms, end_ms.saturating_sub(start_ms))?;
            silence_ended = true;
        }

        // Bounded ring buffer for online repeat matching.
        self.repeat_ring.push_back(db as f32);
        let max_ring = self.repeat_window.saturating_mul(2);
        if self.repeat_ring.len() > max_ring {
            self.repeat_ring.pop_front();
            self.repeat_ring_start = self.repeat_ring_start.saturating_add(1);
        }
        if self.repeat_window > 0 && self.repeat_ring.len() >= max_ring {
            let center_idx = self.repeat_ring_start + self.repeat_window as u64;
            if center_idx % self.repeat_eval_stride == 0 || silence_ended {
                if let Some(score) = eval_ring_repeat(
                    &self.repeat_ring,
                    self.repeat_window,
                    self.repeat_window,
                    self.repeat_step,
                ) {
                    self.push_repeat_event(center_idx * self.level_hop_ms, score)?;
                }
            }
        }
        Ok(())
    }

    /// Feed one chunk of interleaved `f32` PCM samples into the streaming
    /// analyzers.
    fn push_interleaved(&mut self, samples: &[f32]) -> R<()> {
        if samples.is_empty() {
            return Ok(());
        }
        let usable = (samples.len() / self.channels) * self.channels;
        if usable == 0 {
            return Ok(());
        }
        let samples = &samples[..usable];
        self.total_frames += (usable / self.channels) as u64;

        // 1. RMS rolling level windows (online silence & bounded ring repeat).
        let rms_input = if self.rms_skip > 0 {
            if self.rms_skip >= samples.len() {
                self.rms_skip -= samples.len();
                &samples[0..0]
            } else {
                let slice = &samples[self.rms_skip..];
                self.rms_skip = 0;
                slice
            }
        } else {
            samples
        };
        if !rms_input.is_empty() {
            self.rms_buf.extend_from_slice(rms_input);
            let mut offset = 0usize;
            while offset + self.rms_window_samples <= self.rms_buf.len() {
                let slice = &self.rms_buf[offset..offset + self.rms_window_samples];
                let mut sum = 0.0f64;
                for &sample in slice {
                    sum += f64::from(sample) * f64::from(sample);
                }
                let rms = (sum / slice.len().max(1) as f64).sqrt();
                let db = if rms > 0.0 {
                    (20.0 * rms.log10()).max(-120.0)
                } else {
                    -120.0
                };
                self.push_level(db)?;
                offset += self.rms_step_samples;
            }
            if offset > 0 {
                if offset >= self.rms_buf.len() {
                    self.rms_skip = offset - self.rms_buf.len();
                    self.rms_buf.clear();
                } else {
                    self.rms_buf.drain(..offset);
                }
            }
        }

        // 2. Spectral peak rolling FFT windows on mono downmix (reusable buffers).
        if self.fft_size == 0 {
            return Ok(());
        }
        let frames = usable / self.channels;
        let mono_start = if self.mono_skip > 0 {
            if self.mono_skip >= frames {
                self.mono_skip -= frames;
                return Ok(());
            }
            let skip = self.mono_skip;
            self.mono_skip = 0;
            skip
        } else {
            0
        };
        if self.channels == 1 {
            self.mono_buf.extend_from_slice(&samples[mono_start..]);
        } else {
            let inv = 1.0 / self.channels as f32;
            for frame in samples[mono_start * self.channels..].chunks_exact(self.channels) {
                let sum: f32 = frame.iter().copied().sum();
                self.mono_buf.push(sum * inv);
            }
        }

        let n = self.fft_size;
        let mut offset = 0usize;
        while offset + n <= self.mono_buf.len() {
            for i in 0..n {
                self.fft_re[i] = f64::from(self.mono_buf[offset + i]) * self.hann[i];
                self.fft_im[i] = 0.0;
            }
            fft_inplace(&mut self.fft_re, &mut self.fft_im, &self.twiddles);
            for i in 0..=n / 2 {
                self.fft_mag[i] =
                    (self.fft_re[i] * self.fft_re[i] + self.fft_im[i] * self.fft_im[i]).sqrt();
            }
            let current = extract_peaks(
                &self.fft_mag,
                self.peak_floor_percent,
                self.peaks_per_frame,
            );
            if let Some(previous) = self.prev_peaks.as_ref() {
                let change = peak_change_percent(previous, &current, self.peak_tolerance);
                let time_ms = self.spectral_frame_idx * self.spectral_hop_ms;
                self.spectral_frame_idx = self.spectral_frame_idx.saturating_add(1);
                if change > 0.0 {
                    self.push_tempo(time_ms)?;
                    self.push_spectral_event(time_ms, change as f32)?;
                    if change >= f64::from(self.spectral_change_percent) {
                        self.push_onset(time_ms)?;
                    }
                }
            }
            self.prev_peaks = Some(current);
            offset += self.fft_hop_samples;
        }
        if offset > 0 {
            if offset >= self.mono_buf.len() {
                self.mono_skip = offset - self.mono_buf.len();
                self.mono_buf.clear();
            } else {
                self.mono_buf.drain(..offset);
            }
        }
        Ok(())
    }

    /// Flush any remaining partial RMS windows, close any open silence run,
    /// drain trailing repeat-ring positions, and build the finished
    /// [`SoundAnalysis`].
    fn finish(mut self) -> R<SoundAnalysis> {
        let mut offset = 0usize;
        while offset < self.rms_buf.len() {
            let end = (offset + self.rms_window_samples).min(self.rms_buf.len());
            let mut sum = 0.0f64;
            for &sample in &self.rms_buf[offset..end] {
                sum += f64::from(sample) * f64::from(sample);
            }
            let rms = (sum / (end - offset).max(1) as f64).sqrt();
            let db = if rms > 0.0 {
                (20.0 * rms.log10()).max(-120.0)
            } else {
                -120.0
            };
            self.push_level(db)?;
            offset += self.rms_step_samples;
        }

        if let Some(start) = self.silence_run_start.take() {
            let start_ms = start * self.level_hop_ms;
            let end_ms = self.level_idx * self.level_hop_ms;
            self.push_silence_run(start_ms, end_ms.saturating_sub(start_ms))?;
        }

        // Evaluate tail positions still inside the bounded repeat ring.
        if self.repeat_window > 0 && self.repeat_ring.len() >= self.repeat_window / 2 {
            let start_mid = if self.repeat_ring.len() >= self.repeat_window.saturating_mul(2) {
                self.repeat_window + 1
            } else {
                self.repeat_window / 2
            };
            let stride = (self.repeat_eval_stride as usize).max(1);
            let mut mid = start_mid;
            while mid + self.repeat_window / 2 <= self.repeat_ring.len() {
                if let Some(score) = eval_ring_repeat(
                    &self.repeat_ring,
                    mid,
                    self.repeat_window,
                    self.repeat_step,
                ) {
                    let center_ms = (self.repeat_ring_start + mid as u64) * self.level_hop_ms;
                    self.push_repeat_event(center_ms, score)?;
                }
                mid += stride;
            }
        }

        let tempo_bpm = self.tempo.finish();
        let duration_ms = self.total_frames * 1000 / u64::from(self.sample_rate.max(1));
        Ok(SoundAnalysis {
            available: self.total_frames > 0,
            duration_ms,
            level_hop_ms: self.level_hop_ms,
            silence_runs: self.silence_runs,
            spectral_events: self.spectral_events,
            spectral_hop_ms: self.spectral_hop_ms,
            onsets: self.onsets,
            repeat_events: self.repeat_events,
            tempo_bpm,
            workers_used: 1,
        })
    }
}

/// Evaluate local opening-repeat similarity at `mid` inside a bounded sliding
/// level ring buffer without retaining the full recording's level history.
fn eval_ring_repeat(
    ring: &VecDeque<f32>,
    mid: usize,
    window: usize,
    step: usize,
) -> Option<f32> {
    if window == 0 || mid >= ring.len() {
        return None;
    }
    let first_end = (mid + window).min(ring.len());
    let first_len = first_end - mid;
    if first_len < window / 2 {
        return None;
    }
    let step = step.max(1);
    let mut best = 0.0f64;
    let mut offset = mid.saturating_sub(window);
    while offset < mid {
        let other_end = (offset + window).min(ring.len());
        let other_len = other_end - offset;
        if other_len < window / 2 {
            offset += step;
            continue;
        }
        let count = first_len.min(other_len);
        let mut sum = 0.0f64;
        for i in 0..count {
            sum += f64::from((ring[mid + i] - ring[offset + i]).abs());
        }
        let difference = sum / count as f64;
        let match_score = (1.0 - difference / 60.0).clamp(0.0, 1.0);
        if match_score > best {
            best = match_score;
        }
        offset += step;
    }
    if best > 0.0 {
        Some(best as f32)
    } else {
        None
    }
}

fn fft_inplace(re: &mut [f64], im: &mut [f64], twiddles: &[Vec<(f64, f64)>]) {
    let n = re.len();
    if n < 2 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    let mut stage = 0usize;
    while len <= n {
        let tw = &twiddles[stage];
        let half = len / 2;
        let mut start = 0usize;
        while start < n {
            for k in 0..half {
                let (wr, wi) = tw[k];
                let a = start + k;
                let b = a + half;
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
            start += len;
        }
        len <<= 1;
        stage += 1;
    }
}

fn extract_peaks(mag: &[f64], peak_floor_percent: u32, peaks_per_frame: usize) -> Vec<u8> {
    let max = mag.iter().copied().fold(0.0f64, f64::max);
    if max <= 0.0 {
        return Vec::new();
    }
    let floor = max * f64::from(peak_floor_percent) / 100.0;
    let mut peaks: Vec<(f64, usize)> = Vec::new();
    if mag.len() >= 3 {
        for i in 1..mag.len() - 1 {
            if mag[i] > mag[i - 1] && mag[i] >= mag[i + 1] && mag[i] >= floor {
                peaks.push((mag[i], i));
            }
        }
    }
    peaks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
    peaks.truncate(peaks_per_frame);
    let mut bins: Vec<u8> = peaks
        .iter()
        .map(|(_, bin)| ((*bin as u64 * PEAK_ALPHABET as u64) / mag.len() as u64) as u8)
        .collect();
    bins.sort_unstable();
    bins.dedup();
    bins
}

fn peak_change_percent(previous: &[u8], current: &[u8], tolerance: u8) -> f64 {
    let mut matched = 0usize;
    let mut left = previous.iter().peekable();
    for peak in current {
        while let Some(candidate) = left.peek() {
            if **candidate < peak.saturating_sub(tolerance) {
                left.next();
            } else {
                break;
            }
        }
        if let Some(candidate) = left.peek() {
            if (**candidate).abs_diff(*peak) <= tolerance {
                matched += 1;
                left.next();
            }
        }
    }
    let union = previous.len() + current.len() - matched;
    if union == 0 {
        0.0
    } else {
        (1.0 - matched as f64 / union as f64) * 100.0
    }
}

/// Stream and analyze the sound track of a recording without loading the full
/// media file or full decoded PCM buffer into memory.
#[cfg(test)]
fn analyse_sound(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
) -> R<SoundAnalysis> {
    let (workers, _) = super::resolve_configured_workers(policy, None);
    analyse_sound_with_workers(path, settings, policy, workers.max(1))
}

fn analyse_sound_with_workers(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
    workers: usize,
) -> R<SoundAnalysis> {
    let empty = || SoundAnalysis {
        level_hop_ms: settings.level_hop_ms.max(1),
        spectral_hop_ms: settings.frame_hop_ms.max(1),
        ..SoundAnalysis::default()
    };
    let Some(format) = super::detect_file_format(path) else {
        return Ok(empty());
    };
    match format {
        InputFormat::Mp4 => analyse_sound_mp4(path, settings, policy),
        InputFormat::Mkv => analyse_sound_mkv(path, settings, policy),
        InputFormat::Wav => analyse_sound_wav_stream(path, settings, policy),
        InputFormat::Aiff => analyse_sound_aiff_stream(path, settings, policy),
        InputFormat::Flac => analyse_sound_flac_stream(path, settings, policy),
        InputFormat::Mp3 => analyse_sound_mp3_stream(path, settings, policy),
        InputFormat::Ogg => analyse_sound_ogg_stream(path, settings, policy),
        InputFormat::Sol => analyse_sound_sol(path, settings, policy, workers),
    }
}

/// Analyze the sound track of a SOL file with the in-house decoder.
///
/// PCM payloads decode in parallel across `workers` threads (honoring explicit
/// user worker counts and the multicore policy baseline); DPCM payloads decode
/// sequentially. The decoded samples stream into the analyzer in chunks sized
/// from the active policy's I/O chunk budget.
fn analyse_sound_sol(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
    workers: usize,
) -> R<SoundAnalysis> {
    let empty = || SoundAnalysis {
        level_hop_ms: settings.level_hop_ms.max(1),
        spectral_hop_ms: settings.frame_hop_ms.max(1),
        ..SoundAnalysis::default()
    };
    let endianness = crate::sol_audio::PcmEndianness::LittleEndian;
    let file_len = std::fs::metadata(path)
        .map_err(|e| format!("Cannot read {}: {e}", path.display()))?
        .len();
    let header = crate::sol_audio::probe_file(path, endianness)?;
    let limits = policy.runtime_limits();
    let workers = workers.max(1);
    let ch = usize::from(header.channels).max(1);
    let chunk_samples = (limits.io_chunk_bytes / std::mem::size_of::<f32>() / ch).max(1) * ch;
    let decode_peak = crate::sol_audio::decode_peak_bytes(&header, file_len, workers);
    let analyze_peak = header.decoded_i16_bytes().saturating_add(
        (chunk_samples as u64).saturating_mul(std::mem::size_of::<f32>() as u64),
    );
    let work_bytes = decode_peak.max(analyze_peak);
    let _lease = super::acquire_budget(policy, "detect_audio_sol", work_bytes)?;
    let track = crate::sol_audio::decode_file(
        path,
        endianness,
        workers,
        limits.io_chunk_bytes,
        &AtomicBool::new(false),
    )?;
    if track.samples.is_empty() {
        return Ok(empty());
    }
    let mut analyzer = SoundStreamAnalyzer::try_new(
        track.sample_rate(),
        usize::from(track.channels()),
        settings,
        policy,
    )?;
    let mut pcm = Vec::with_capacity(chunk_samples);
    for sample in &track.samples {
        pcm.push(f32::from(*sample) / 32768.0);
        if pcm.len() == pcm.capacity() {
            analyzer.push_interleaved(&pcm)?;
            pcm.clear();
        }
    }
    if !pcm.is_empty() {
        analyzer.push_interleaved(&pcm)?;
    }
    let mut analysis = analyzer.finish()?;
    analysis.workers_used = track.workers_used;
    Ok(analysis)
}

/// Stream audio from an MP4 container sample by sample.
fn analyse_sound_mp4(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
) -> R<SoundAnalysis> {
    let empty = || SoundAnalysis {
        level_hop_ms: settings.level_hop_ms.max(1),
        spectral_hop_ms: settings.frame_hop_ms.max(1),
        ..SoundAnalysis::default()
    };
    let tracks = super::mp4_tracks(path)?;
    let mut audio_tracks: Vec<&Mp4Track> = tracks.iter().filter(|t| t.is_audio()).collect();
    if audio_tracks.is_empty() {
        return Ok(empty());
    }
    crate::audio_track_splitter::audio_codecs::order_english_first(
        &mut audio_tracks,
        |track| track.language,
        |track| usize::from(track.channels.max(1)),
        |track| track.name.as_str(),
    );
    let track = audio_tracks[0];
    let max_sample = track.sizes.iter().copied().max().unwrap_or(0) as u64;
    let stream_work_bytes = max_sample.saturating_add(128 * 1024);
    let _lease = super::acquire_budget(policy, "detect_audio_mp4", stream_work_bytes)?;

    if track.codec == "mp4a" {
        let (rate, channels) = aac_lc::validate_aac_lc_config(&track.aac_config())
            .unwrap_or((track.sample_rate.max(1), track.channels.max(1)));
        let channels = usize::from(channels.max(1));
        let Ok(mut decoder) = AacLcStreamDecoder::new(channels, rate) else {
            return Ok(empty());
        };
        let mut analyzer = SoundStreamAnalyzer::try_new(rate, channels, settings, policy)?;
        let mut file =
            File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
        let mut sample_buf = Vec::new();
        let mut pcm_chunk = Vec::with_capacity(1024 * channels);
        for index in 0..track.sizes.len() {
            mp4::read_sample_into(&mut file, track, index, &mut sample_buf)?;
            pcm_chunk.clear();
            decoder.decode_frame(&sample_buf, &mut pcm_chunk)
                .map_err(|e| format!("Cannot decode MP4 AAC sample {index}: {e}"))?;
            analyzer.push_interleaved(&pcm_chunk)?;
        }
        return analyzer.finish();
    }

    if track.codec == "alac" && !track.alac_cookie.is_empty() {
        let channels = usize::from(track.channels.max(1));
        let rate = track.sample_rate.max(1);
        let batch_budget = max_sample
            .saturating_mul(32)
            .saturating_add(32 * 4096 * channels as u64 * 4);
        let _batch_lease = super::acquire_budget(policy, "detect_audio_alac_batch", batch_budget)?;
        let mut analyzer = SoundStreamAnalyzer::try_new(rate, channels, settings, policy)?;
        let mut file =
            File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
        let mut sample_buf = Vec::new();
        let mut batch: Vec<Vec<u8>> = Vec::with_capacity(32);
        for index in 0..track.sizes.len() {
            mp4::read_sample_into(&mut file, track, index, &mut sample_buf)?;
            batch.push(sample_buf.clone());
            if batch.len() >= 32 || index + 1 == track.sizes.len() {
                let decoded =
                    crate::audio_track_splitter::audio_codecs::alac::decode_alac_packets(
                        &track.alac_cookie,
                        &batch,
                    ).map_err(|e| format!("Cannot decode ALAC up to sample {index}: {e}"))?;
                analyzer.push_interleaved(&decoded.samples)?;
                batch.clear();
            }
        }
        return analyzer.finish();
    }

    // Other MP4 audio codecs have no in-process PCM decoder; report audio as
    // unavailable without reading the entire media payload into memory.
    Ok(empty())
}

/// Stream audio from a Matroska container block by block without loading the
/// file or decoded PCM track into memory.
fn analyse_sound_mkv(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
) -> R<SoundAnalysis> {
    let empty = || SoundAnalysis {
        level_hop_ms: settings.level_hop_ms.max(1),
        spectral_hop_ms: settings.frame_hop_ms.max(1),
        ..SoundAnalysis::default()
    };
    let meta = mkv::read_mkv_metadata(path)?;
    let mut audio_tracks: Vec<&MkvDemuxTrack> =
        meta.tracks.iter().filter(|t| t.track_type == 2).collect();
    if audio_tracks.is_empty() {
        return Ok(empty());
    }
    crate::audio_track_splitter::audio_codecs::order_english_first(
        &mut audio_tracks,
        |track| track.language,
        |track| usize::from(track.channels.max(1)),
        |track| track.name.as_str(),
    );
    let audio = audio_tracks[0].clone();
    let _lease = super::acquire_budget(policy, "detect_audio_mkv", 128 * 1024)?;

    match audio.codec_id.as_str() {
        "A_AAC" => {
            let (rate, channels) = if !audio.codec_private.is_empty() {
                aac_lc::validate_aac_lc_config(&audio.codec_private)
                    .unwrap_or((audio.sample_rate.max(1), audio.channels.max(1)))
            } else {
                (audio.sample_rate.max(1), audio.channels.max(1))
            };
            let channels = usize::from(channels.max(1));
            let Ok(mut decoder) = AacLcStreamDecoder::new(channels, rate) else {
                return Ok(empty());
            };
            let mut analyzer = SoundStreamAnalyzer::try_new(rate, channels, settings, policy)?;
            let mut pcm_chunk = Vec::with_capacity(1024 * channels);
            mkv::stream_mkv_blocks(path, |_meta, blk| {
                if blk.track_number != audio.track_number {
                    return Ok(true);
                }
                for frame in &blk.frames {
                    pcm_chunk.clear();
                    decoder.decode_frame(frame, &mut pcm_chunk)
                        .map_err(|e| format!("Cannot decode AAC at {} ms: {e}", blk.pts_ms))?;
                    analyzer.push_interleaved(&pcm_chunk)?;
                }
                Ok(true)
            })?;
            analyzer.finish()
        }
        "A_OPUS" => {
            let mut decoder = if audio.codec_private.starts_with(b"OpusHead") {
                opus::OpusStreamDecoder::new(&audio.codec_private).ok()
            } else {
                None
            };
            let mut analyzer = match decoder.as_ref() {
                Some(dec) => Some(SoundStreamAnalyzer::try_new(
                    dec.sample_rate(),
                    dec.channels(),
                    settings,
                    policy,
                )?),
                None => None,
            };
            let mut pcm_chunk = Vec::new();
            mkv::stream_mkv_blocks(path, |_meta, blk| {
                if blk.track_number != audio.track_number {
                    return Ok(true);
                }
                for frame in &blk.frames {
                    if decoder.is_none() {
                        if let Ok(dec) = opus::OpusStreamDecoder::new(frame) {
                            analyzer = Some(SoundStreamAnalyzer::try_new(
                                dec.sample_rate(),
                                dec.channels(),
                                settings,
                                policy,
                            )?);
                            decoder = Some(dec);
                        }
                        continue;
                    }
                    if let (Some(dec), Some(an)) = (decoder.as_mut(), analyzer.as_mut()) {
                        pcm_chunk.clear();
                        dec.decode_packet(frame, &mut pcm_chunk)
                            .map_err(|e| format!("Cannot decode Opus at {} ms: {e}", blk.pts_ms))?;
                        an.push_interleaved(&pcm_chunk)?;
                    }
                }
                Ok(true)
            })?;
            match analyzer {
                Some(an) => an.finish(),
                None => Ok(empty()),
            }
        }
        "A_VORBIS" => {
            let mut decoder = mkv_audio::xiph_lace_packets(&audio.codec_private)
                .filter(|h| h.len() >= 3)
                .and_then(|h| ogg::VorbisStreamDecoder::from_headers(h[0], h[1], h[2]).ok());
            let mut analyzer = match decoder.as_ref() {
                Some(dec) => Some(SoundStreamAnalyzer::try_new(
                    dec.sample_rate(),
                    dec.channels(),
                    settings,
                    policy,
                )?),
                None => None,
            };
            let mut header_pkts: Vec<Vec<u8>> = Vec::with_capacity(3);
            let mut pcm_chunk = Vec::new();
            mkv::stream_mkv_blocks(path, |_meta, blk| {
                if blk.track_number != audio.track_number {
                    return Ok(true);
                }
                for frame in &blk.frames {
                    if decoder.is_none() {
                        header_pkts.push(frame.to_vec());
                        if header_pkts.len() == 3 {
                            if let Ok(dec) = ogg::VorbisStreamDecoder::from_headers(
                                &header_pkts[0],
                                &header_pkts[1],
                                &header_pkts[2],
                            ) {
                                analyzer = Some(SoundStreamAnalyzer::try_new(
                                    dec.sample_rate(),
                                    dec.channels(),
                                    settings,
                                    policy,
                                )?);
                                decoder = Some(dec);
                            }
                            header_pkts.clear();
                        }
                        continue;
                    }
                    if let (Some(dec), Some(an)) = (decoder.as_mut(), analyzer.as_mut()) {
                        pcm_chunk.clear();
                        dec.decode_packet(frame, &mut pcm_chunk)
                            .map_err(|e| format!("Cannot decode Vorbis at {} ms: {e}", blk.pts_ms))?;
                        an.push_interleaved(&pcm_chunk)?;
                    }
                }
                Ok(true)
            })?;
            match analyzer {
                Some(an) => an.finish(),
                None => Ok(empty()),
            }
        }
        "A_FLAC" => {
            let Ok(decoder) = flac::FlacPacketDecoder::from_header(&audio.codec_private) else {
                return Ok(empty());
            };
            let mut analyzer = SoundStreamAnalyzer::try_new(
                decoder.sample_rate(),
                decoder.channels(),
                settings,
                policy,
            )?;
            let mut pcm_chunk = Vec::new();
            mkv::stream_mkv_blocks(path, |_meta, blk| {
                if blk.track_number != audio.track_number {
                    return Ok(true);
                }
                for frame in &blk.frames {
                    pcm_chunk.clear();
                    decoder.decode_packet(frame, &mut pcm_chunk)
                        .map_err(|e| format!("Cannot decode FLAC at {} ms: {e}", blk.pts_ms))?;
                    analyzer.push_interleaved(&pcm_chunk)?;
                }
                Ok(true)
            })?;
            analyzer.finish()
        }
        "A_MPEG/L3" | "A_MPEG/L2" => {
            let mut decoder = mpeg_audio::MpegAudioStreamDecoder::new();
            let mut analyzer: Option<SoundStreamAnalyzer<'_>> = None;
            let mut pcm_chunk = Vec::new();
            mkv::stream_mkv_blocks(path, |_meta, blk| {
                if blk.track_number != audio.track_number {
                    return Ok(true);
                }
                for frame in &blk.frames {
                    pcm_chunk.clear();
                    decoder.push_bytes(frame, &mut pcm_chunk)?;
                    if !pcm_chunk.is_empty() {
                        if analyzer.is_none() {
                            let rate = decoder.sample_rate();
                            let ch = decoder.channels();
                            analyzer = Some(SoundStreamAnalyzer::try_new(
                                rate, ch, settings, policy,
                            )?);
                        }
                        if let Some(an) = analyzer.as_mut() {
                            an.push_interleaved(&pcm_chunk)?;
                        }
                    }
                }
                Ok(true)
            })?;
            match analyzer {
                Some(an) => an.finish(),
                None => Ok(empty()),
            }
        }
        "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_PCM/FLOAT/IEEE" => {
            let rate = audio.sample_rate.max(1);
            let channels = usize::from(audio.channels.max(1));
            let is_float = audio.codec_id == "A_PCM/FLOAT/IEEE";
            let big_endian = audio.codec_id == "A_PCM/INT/BIG";
            let mut analyzer = SoundStreamAnalyzer::try_new(rate, channels, settings, policy)?;
            let mut pcm_chunk = Vec::new();
            mkv::stream_mkv_blocks(path, |_meta, blk| {
                if blk.track_number != audio.track_number {
                    return Ok(true);
                }
                for frame in &blk.frames {
                    pcm_chunk.clear();
                    if is_float {
                        for raw in frame.chunks_exact(4) {
                            pcm_chunk.push(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]));
                        }
                    } else {
                        for raw in frame.chunks_exact(2) {
                            let v = if big_endian {
                                i16::from_be_bytes([raw[0], raw[1]])
                            } else {
                                i16::from_le_bytes([raw[0], raw[1]])
                            };
                            pcm_chunk.push(f32::from(v) / 32768.0);
                        }
                    }
                    analyzer.push_interleaved(&pcm_chunk)?;
                }
                Ok(true)
            })?;
            analyzer.finish()
        }
        _ => Ok(empty()),
    }
}

/// Stream a RIFF WAVE audio file (8/16/24/32-bit PCM, 32/64-bit IEEE float,
/// including `WAVE_FORMAT_EXTENSIBLE`) in bounded 64 KiB chunks.
fn analyse_sound_wav_stream(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
) -> R<SoundAnalysis> {
    let empty = || SoundAnalysis {
        level_hop_ms: settings.level_hop_ms.max(1),
        spectral_hop_ms: settings.frame_hop_ms.max(1),
        ..SoundAnalysis::default()
    };
    let mut file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut hdr = [0u8; 12];
    if file.read_exact(&mut hdr).is_err() || &hdr[0..4] != b"RIFF" || &hdr[8..12] != b"WAVE" {
        return Ok(empty());
    }
    let mut fmt_code = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits = 0u16;
    let mut data_offset = None;
    let mut data_len = 0u64;
    let mut chunk_hdr = [0u8; 8];
    while file.read_exact(&mut chunk_hdr).is_ok() {
        let size =
            u32::from_le_bytes([chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]]) as u64;
        let pos = file.stream_position().unwrap_or(0);
        if &chunk_hdr[0..4] == b"fmt " && size >= 16 {
            let mut body = vec![0u8; (size as usize).min(64)];
            if file.read_exact(&mut body).is_ok() {
                fmt_code = u16::from_le_bytes([body[0], body[1]]);
                channels = u16::from_le_bytes([body[2], body[3]]);
                sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                bits = u16::from_le_bytes([body[14], body[15]]);
                if fmt_code == 0xFFFE && body.len() >= 26 {
                    fmt_code = u16::from_le_bytes([body[24], body[25]]);
                }
            }
        } else if &chunk_hdr[0..4] == b"data" {
            data_offset = Some(pos);
            data_len = size;
            break;
        }
        let next = pos.saturating_add(size).saturating_add(size & 1);
        if file.seek(SeekFrom::Start(next)).is_err() {
            break;
        }
    }
    let supported = matches!((fmt_code, bits), (1, 8 | 16 | 24 | 32) | (3, 32 | 64));
    let (Some(offset), true) = (data_offset, supported) else {
        return Ok(empty());
    };
    if channels == 0 || sample_rate == 0 {
        return Ok(empty());
    }
    let _lease = super::acquire_budget(policy, "detect_audio_wav", 128 * 1024)?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("Seek WAVE data: {e}"))?;
    let bytes_per_sample = usize::from(bits) / 8;
    let frame_bytes = usize::from(channels) * bytes_per_sample;
    let buf_size = (65_536 / frame_bytes).max(1) * frame_bytes;
    let mut raw = vec![0u8; buf_size];
    let mut pcm = Vec::with_capacity(buf_size / bytes_per_sample);
    let mut analyzer =
        SoundStreamAnalyzer::try_new(sample_rate, usize::from(channels), settings, policy)?;
    let mut remaining = data_len;
    while remaining > 0 {
        let want = (remaining as usize).min(raw.len());
        let n = file
            .read(&mut raw[..want])
            .map_err(|e| format!("Read WAVE data: {e}"))?;
        if n == 0 {
            break;
        }
        remaining = remaining.saturating_sub(n as u64);
        let usable = (n / frame_bytes) * frame_bytes;
        pcm.clear();
        for sample in raw[..usable].chunks_exact(bytes_per_sample) {
            let v = match (fmt_code, bits) {
                (1, 8) => (f32::from(sample[0]) - 128.0) / 128.0,
                (1, 16) => f32::from(i16::from_le_bytes([sample[0], sample[1]])) / 32768.0,
                (1, 24) => {
                    let mut buf = [0u8; 4];
                    buf[..3].copy_from_slice(sample);
                    let x = i32::from_le_bytes(buf);
                    let signed = if x & 0x0080_0000 != 0 {
                        x | !0x00FF_FFFF
                    } else {
                        x
                    };
                    signed as f32 / 8_388_608.0
                }
                (1, 32) => {
                    let x = i32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]);
                    x as f32 / 2_147_483_648.0
                }
                (3, 32) => f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]),
                (3, 64) => f64::from_le_bytes([
                    sample[0], sample[1], sample[2], sample[3], sample[4], sample[5], sample[6],
                    sample[7],
                ]) as f32,
                _ => 0.0,
            };
            pcm.push(v);
        }
        analyzer.push_interleaved(&pcm)?;
    }
    analyzer.finish()
}

/// Stream an AIFF / AIFF-C audio file in bounded 64 KiB chunks.
fn analyse_sound_aiff_stream(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
) -> R<SoundAnalysis> {
    let empty = || SoundAnalysis {
        level_hop_ms: settings.level_hop_ms.max(1),
        spectral_hop_ms: settings.frame_hop_ms.max(1),
        ..SoundAnalysis::default()
    };
    let _lease = super::acquire_budget(policy, "detect_audio_aiff", 128 * 1024)?;
    let mut analyzer: Option<SoundStreamAnalyzer<'_>> = None;
    let mut budget_err: Option<String> = None;
    let res = aiff::stream_aiff_file(path, |rate, channels, pcm| {
        if analyzer.is_none() {
            match SoundStreamAnalyzer::try_new(rate, channels, settings, policy) {
                Ok(an) => analyzer = Some(an),
                Err(e) => {
                    budget_err = Some(e.clone());
                    return Err(e);
                }
            }
        }
        if let Some(an) = analyzer.as_mut() {
            if let Err(e) = an.push_interleaved(pcm) {
                budget_err = Some(e.clone());
                return Err(e);
            }
        }
        Ok(())
    });
    if let Some(e) = budget_err {
        return Err(e);
    }
    if res.is_err() && analyzer.is_none() {
        return Ok(empty());
    }
    match analyzer {
        Some(an) => an.finish(),
        None => Ok(empty()),
    }
}

/// Stream a native FLAC file frame-by-frame in bounded buffer reads.
fn analyse_sound_flac_stream(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
) -> R<SoundAnalysis> {
    let empty = || SoundAnalysis {
        level_hop_ms: settings.level_hop_ms.max(1),
        spectral_hop_ms: settings.frame_hop_ms.max(1),
        ..SoundAnalysis::default()
    };
    let _lease = super::acquire_budget(policy, "detect_audio_flac", 512 * 1024)?;
    let mut analyzer: Option<SoundStreamAnalyzer<'_>> = None;
    let mut budget_err: Option<String> = None;
    let res = flac::stream_flac_file(path, |rate, channels, pcm| {
        if analyzer.is_none() {
            match SoundStreamAnalyzer::try_new(rate, channels, settings, policy) {
                Ok(an) => analyzer = Some(an),
                Err(e) => {
                    budget_err = Some(e.clone());
                    return Err(e);
                }
            }
        }
        if let Some(an) = analyzer.as_mut() {
            if let Err(e) = an.push_interleaved(pcm) {
                budget_err = Some(e.clone());
                return Err(e);
            }
        }
        Ok(())
    });
    if let Some(e) = budget_err {
        return Err(e);
    }
    if res.is_err() && analyzer.is_none() {
        return Ok(empty());
    }
    match analyzer {
        Some(an) => an.finish(),
        None => Ok(empty()),
    }
}

/// Stream an MPEG Layer II / Layer III file in bounded 32 KiB chunks.
fn analyse_sound_mp3_stream(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
) -> R<SoundAnalysis> {
    let empty = || SoundAnalysis {
        level_hop_ms: settings.level_hop_ms.max(1),
        spectral_hop_ms: settings.frame_hop_ms.max(1),
        ..SoundAnalysis::default()
    };
    let _lease = super::acquire_budget(policy, "detect_audio_mpeg", 128 * 1024)?;
    let mut file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut raw = vec![0u8; 32 * 1024];
    let mut pcm = Vec::new();
    let mut decoder = mpeg_audio::MpegAudioStreamDecoder::new();
    let mut analyzer: Option<SoundStreamAnalyzer<'_>> = None;
    loop {
        let n = file
            .read(&mut raw)
            .map_err(|e| format!("Read MPEG audio: {e}"))?;
        if n == 0 {
            break;
        }
        pcm.clear();
        decoder.push_bytes(&raw[..n], &mut pcm)?;
        if !pcm.is_empty() {
            if analyzer.is_none() {
                analyzer = Some(SoundStreamAnalyzer::try_new(decoder.sample_rate(), decoder.channels(), settings, policy)?);
            }
            if let Some(an) = analyzer.as_mut() {
                an.push_interleaved(&pcm)?;
            }
        }
    }
    match analyzer {
        Some(an) => an.finish(),
        None => Ok(empty()),
    }
}

/// Stream an Ogg Vorbis / Ogg Opus / Ogg FLAC file page-by-page without
/// loading the entire file or decoded PCM track into memory.
fn analyse_sound_ogg_stream(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
) -> R<SoundAnalysis> {
    enum OggDecoder {
        Detecting,
        VorbisHeaders(Vec<Vec<u8>>),
        Vorbis(ogg::VorbisStreamDecoder),
        OpusHeader(opus::OpusStreamDecoder, bool),
        Flac(flac::FlacPacketDecoder),
        Unsupported,
    }
    let empty = || SoundAnalysis {
        level_hop_ms: settings.level_hop_ms.max(1),
        spectral_hop_ms: settings.frame_hop_ms.max(1),
        ..SoundAnalysis::default()
    };
    let _lease = super::acquire_budget(policy, "detect_audio_ogg", 192 * 1024)?;
    let mut state = OggDecoder::Detecting;
    let mut analyzer: Option<SoundStreamAnalyzer<'_>> = None;
    let mut pcm = Vec::new();
    let mut budget_err: Option<String> = None;

    let res = ogg::stream_ogg_first_audio_packets(path, |pkt| {
        pcm.clear();
        match &mut state {
            OggDecoder::Detecting => {
                if pkt.len() >= 7 && pkt[0] == 1 && &pkt[1..7] == b"vorbis" {
                    state = OggDecoder::VorbisHeaders(vec![pkt.to_vec()]);
                } else if pkt.len() >= 8 && &pkt[..8] == b"OpusHead" {
                    match opus::OpusStreamDecoder::new(pkt) {
                        Ok(dec) => {
                            match SoundStreamAnalyzer::try_new(
                                dec.sample_rate(),
                                dec.channels(),
                                settings,
                                policy,
                            ) {
                                Ok(an) => {
                                    analyzer = Some(an);
                                    state = OggDecoder::OpusHeader(dec, false);
                                }
                                Err(e) => {
                                    budget_err = Some(e.clone());
                                    return Err(e);
                                }
                            }
                        }
                        Err(_) => state = OggDecoder::Unsupported,
                    }
                } else if pkt.len() >= 9 && &pkt[..5] == b"\x7fFLAC" {
                    match flac::FlacPacketDecoder::from_header(&pkt[9..]) {
                        Ok(dec) => {
                            match SoundStreamAnalyzer::try_new(
                                dec.sample_rate(),
                                dec.channels(),
                                settings,
                                policy,
                            ) {
                                Ok(an) => {
                                    analyzer = Some(an);
                                    state = OggDecoder::Flac(dec);
                                }
                                Err(e) => {
                                    budget_err = Some(e.clone());
                                    return Err(e);
                                }
                            }
                        }
                        Err(_) => state = OggDecoder::Unsupported,
                    }
                } else {
                    state = OggDecoder::Unsupported;
                }
            }
            OggDecoder::VorbisHeaders(hdrs) => {
                hdrs.push(pkt.to_vec());
                if hdrs.len() == 3 {
                    match ogg::VorbisStreamDecoder::from_headers(&hdrs[0], &hdrs[1], &hdrs[2]) {
                        Ok(dec) => {
                            match SoundStreamAnalyzer::try_new(
                                dec.sample_rate(),
                                dec.channels(),
                                settings,
                                policy,
                            ) {
                                Ok(an) => {
                                    analyzer = Some(an);
                                    state = OggDecoder::Vorbis(dec);
                                }
                                Err(e) => {
                                    budget_err = Some(e.clone());
                                    return Err(e);
                                }
                            }
                        }
                        Err(_) => state = OggDecoder::Unsupported,
                    }
                }
            }
            OggDecoder::Vorbis(dec) => {
                if dec.decode_packet(pkt, &mut pcm).is_ok() {
                    if let Some(an) = analyzer.as_mut() {
                        if let Err(e) = an.push_interleaved(&pcm) {
                            budget_err = Some(e.clone());
                            return Err(e);
                        }
                    }
                }
            }
            OggDecoder::OpusHeader(dec, seen_tags) => {
                if !*seen_tags {
                    *seen_tags = true;
                    return Ok(());
                }
                if dec.decode_packet(pkt, &mut pcm).is_ok() {
                    if let Some(an) = analyzer.as_mut() {
                        if let Err(e) = an.push_interleaved(&pcm) {
                            budget_err = Some(e.clone());
                            return Err(e);
                        }
                    }
                }
            }
            OggDecoder::Flac(dec) => {
                if pkt.len() >= 2
                    && pkt[0] == 0xFF
                    && (pkt[1] & 0xFC) == 0xF8
                    && dec.decode_packet(pkt, &mut pcm).is_ok()
                {
                    if let Some(an) = analyzer.as_mut() {
                        if let Err(e) = an.push_interleaved(&pcm) {
                            budget_err = Some(e.clone());
                            return Err(e);
                        }
                    }
                }
            }
            OggDecoder::Unsupported => {}
        }
        Ok(())
    });
    if let Some(e) = budget_err {
        return Err(e);
    }
    if res.is_err() && analyzer.is_none() {
        return Ok(empty());
    }
    match analyzer {
        Some(an) => an.finish(),
        None => Ok(empty()),
    }
}

/// The tempo of a recording, from the spacing of its changes.
#[cfg(test)]
fn estimate_tempo(changes: &[f64], hop_ms: u64, min_bpm: f64, max_bpm: f64) -> Option<f64> {
    let hop_ms = hop_ms.max(1);
    let mut tracker = TempoTracker::new(hop_ms, min_bpm, max_bpm);
    for (index, &change) in changes.iter().enumerate() {
        if change > 0.0 {
            tracker.push(index as u64 * hop_ms);
        }
    }
    tracker.finish()
}

// ---------------------------------------------------------------------------
// The pictures
// ---------------------------------------------------------------------------

/// What the recording looks like.
#[derive(Clone, Debug, Default)]
struct PictureAnalysis {
    available: bool,
    frame_count: u64,
    duration_ms: u64,
    workers_used: usize,
    shot_changes: Vec<u64>,
    title_cards: Vec<u64>,
    letterbox_changes: Vec<u64>,
    overlay_changes: Vec<u64>,
}

/// Read the pictures of a recording (MP4 or Matroska) in streaming fashion.
///
/// Every picture is reduced to a grid of luma, and the grid is compared with
/// the one before it. A big change is a shot change, a long run of still
/// pictures is a title card, a change in the dark rows at the top or the
/// bottom is a change of letterbox, and a change in the corners is a change
/// of overlay.
fn analyse_pictures(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
    max_workers: usize,
) -> R<PictureAnalysis> {
    match super::detect_file_format(path) {
        Some(InputFormat::Mkv) => analyse_pictures_mkv(path, settings, policy),
        Some(InputFormat::Mp4) => analyse_pictures_mp4(path, settings, policy, max_workers),
        _ => Ok(PictureAnalysis::default()),
    }
}

/// Check whether an AVCC (or Annex-B fallback) H.264 sample contains an IDR
/// picture slice (NAL unit type 5), which clears the decoded picture buffer.
fn avc_sample_has_idr(sample: &[u8], nal_len_size: usize) -> bool {
    if sample.is_empty() {
        return false;
    }
    let mut pos = 0usize;
    let mut valid_len = (1..=4).contains(&nal_len_size);
    let mut found_nal = false;
    while valid_len && pos < sample.len() {
        if pos + nal_len_size > sample.len() {
            valid_len = false;
            break;
        }
        let mut nlen = 0usize;
        for k in 0..nal_len_size {
            nlen = (nlen << 8) | usize::from(sample[pos + k]);
        }
        if nlen == 0 || pos + nal_len_size + nlen > sample.len() {
            valid_len = false;
            break;
        }
        found_nal = true;
        if (sample[pos + nal_len_size] & 0x1F) == 5 {
            return true;
        }
        pos += nal_len_size + nlen;
    }
    if valid_len && found_nal {
        return false;
    }
    // Annex-B fallback
    let mut i = 0usize;
    while i + 3 < sample.len() {
        if sample[i] == 0 && sample[i + 1] == 0 {
            if sample[i + 2] == 1 && i + 3 < sample.len() {
                if (sample[i + 3] & 0x1F) == 5 {
                    return true;
                }
                i += 3;
                continue;
            }
            if i + 4 < sample.len() && sample[i + 2] == 0 && sample[i + 3] == 1 {
                if (sample[i + 4] & 0x1F) == 5 {
                    return true;
                }
                i += 4;
                continue;
            }
        }
        i += 1;
    }
    false
}

/// Partition an MP4 H.264 track into verified closed GOP sample ranges
/// `(start, end)` whose display timestamps do not overlap across boundaries
/// and whose starting sample contains an IDR slice. Decoding each GOP with a
/// fresh luma-only decoder produces bit-exact identical frames in display order.
fn closed_avc_gops(
    file: &mut File,
    video: &Mp4Track,
    display_ticks: &[i128],
) -> Vec<(usize, usize)> {
    let total = video.sizes.len();
    if total == 0 {
        return Vec::new();
    }
    if video.sync_samples.len() < 2 || display_ticks.len() != total {
        return vec![(0, total)];
    }
    let mut prefix_max = vec![i128::MIN; total];
    let mut cur_max = i128::MIN;
    for (i, &tick) in display_ticks.iter().enumerate() {
        cur_max = cur_max.max(tick);
        prefix_max[i] = cur_max;
    }
    let mut suffix_min = vec![i128::MAX; total];
    let mut cur_min = i128::MAX;
    for (i, &tick) in display_ticks.iter().enumerate().rev() {
        cur_min = cur_min.min(tick);
        suffix_min[i] = cur_min;
    }
    let nal_len_size = if video.avcc_record.len() >= 5 && video.avcc_record[0] == 1 {
        usize::from((video.avcc_record[4] & 0x03) + 1)
    } else {
        4
    };
    let mut starts: Vec<usize> = Vec::with_capacity(video.sync_samples.len() + 1);
    starts.push(0);
    let mut sample_buf = Vec::new();
    for &sync_1based in &video.sync_samples {
        let s = sync_1based.saturating_sub(1) as usize;
        if s == 0 || s >= total {
            continue;
        }
        if prefix_max[s - 1] > suffix_min[s] {
            continue;
        }
        if mp4::read_sample_into(file, video, s, &mut sample_buf).is_ok()
            && avc_sample_has_idr(&sample_buf, nal_len_size)
        {
            starts.push(s);
        }
    }
    starts.sort_unstable();
    starts.dedup();
    let mut ranges = Vec::with_capacity(starts.len());
    for (idx, &start) in starts.iter().enumerate() {
        let end = starts.get(idx + 1).copied().unwrap_or(total);
        if start < end {
            ranges.push((start, end));
        }
    }
    ranges
}

fn analyse_pictures_mp4(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
    max_workers: usize,
) -> R<PictureAnalysis> {
    let tracks = super::mp4_tracks(path)?;
    let Some(video) = tracks.iter().find(|track| track.is_video()) else {
        return Ok(PictureAnalysis::default());
    };
    let total = video.sizes.len();
    let luma_frame_bytes = u64::from(video.width.max(16))
        .saturating_mul(u64::from(video.height.max(16)));
    let grid = picture_grid(settings, video.width, video.height);
    let max_sample_bytes = video.sizes.iter().copied().max().unwrap_or(0) as u64;
    let base_work_bytes = luma_frame_bytes
        .saturating_mul(4)
        .saturating_add((grid as u64).saturating_pow(2).saturating_mul(3))
        .saturating_add(max_sample_bytes)
        .saturating_add((total as u64).saturating_mul(96))
        .saturating_add(128 * 1024);
    let mut lease = super::acquire_budget(policy, "detect_video_mp4", base_work_bytes)?;

    let timescale = u64::from(video.timescale.max(1));
    let mut display_ticks: Vec<i128> = Vec::with_capacity(total);
    let mut decode_tick = 0i128;
    for index in 0..total {
        let offset = i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
        display_ticks.push(decode_tick + offset);
        let duration = video
            .sample_durations
            .get(index)
            .copied()
            .unwrap_or(video.sample_delta.max(1))
            .max(1);
        decode_tick += i128::from(duration);
    }

    let mut analysis = PictureAnalysis {
        available: true,
        duration_ms: video
            .sample_durations
            .iter()
            .map(|&d| u64::from(d))
            .sum::<u64>()
            .saturating_mul(1000)
            / timescale,
        workers_used: 1,
        ..PictureAnalysis::default()
    };

    let mut file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut measure = PictureMeasure::new(settings);

    // Parallelize across verified closed GOPs when multiple CPU workers are
    // configured and the track contains independent IDR GOPs.
    let gops = if max_workers >= 2 && matches!(video.codec.as_str(), "avc1" | "avc3") {
        closed_avc_gops(&mut file, video, &display_ticks)
    } else {
        Vec::new()
    };
    let parallel_workers = if gops.len() >= 2 && max_workers >= 2 {
        let desired = max_workers.min(gops.len());
        let per_worker_bytes = luma_frame_bytes
            .saturating_mul(6)
            .saturating_add(max_sample_bytes)
            .saturating_add(128 * 1024);
        if policy.mode.is_yolo() {
            desired
        } else {
            let ceiling = policy.system_ceiling();
            let extra_cap = ceiling
                .saturating_sub(base_work_bytes)
                / per_worker_bytes.max(1);
            desired.min((extra_cap as usize).saturating_add(1)).max(1)
        }
    } else {
        1
    };

    let mut parallel_ok = false;
    if parallel_workers >= 2 {
        let per_worker_bytes = luma_frame_bytes
            .saturating_mul(6)
            .saturating_add(max_sample_bytes)
            .saturating_add(128 * 1024);
        let batch_gops = (parallel_workers * 4).clamp(parallel_workers, 64);
        let max_gop_frames = gops
            .iter()
            .map(|&(s, e)| e.saturating_sub(s))
            .max()
            .unwrap_or(1) as u64;
        let batch_grid_bytes = (batch_gops as u64)
            .saturating_mul(max_gop_frames.min(300))
            .saturating_mul((grid as u64).saturating_pow(2));
        let pool_bytes = base_work_bytes
            .saturating_add(per_worker_bytes.saturating_mul((parallel_workers - 1) as u64))
            .saturating_add(batch_grid_bytes);
        if lease
            .ensure(policy, "detect_video_mp4_workers", pool_bytes, EVENT_BUDGET_CHUNK_BYTES)
            .is_ok()
        {
            analysis.workers_used = parallel_workers;
            let mut all_ok = true;
            for batch in gops.chunks(batch_gops) {
                let next_idx = std::sync::atomic::AtomicUsize::new(0);
                let batch_len = batch.len();
                let worker_count = parallel_workers.min(batch_len);
                let mut slots: Vec<std::sync::Mutex<Option<R<Vec<(u64, Vec<u8>)>>>>> =
                    (0..batch_len).map(|_| std::sync::Mutex::new(None)).collect();

                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(worker_count);
                    for _ in 0..worker_count {
                        let next_idx = &next_idx;
                        let slots = &slots;
                        let display_ticks = &display_ticks;
                        handles.push(scope.spawn(move || {
                            let mut worker_file = match File::open(path) {
                                Ok(f) => f,
                                Err(e) => {
                                    // Record failure on remaining unclaimed slot if any
                                    let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if idx < batch_len {
                                        if let Ok(mut slot) = slots[idx].lock() {
                                            *slot = Some(Err(format!("Cannot open {}: {e}", path.display())));
                                        }
                                    }
                                    return;
                                }
                            };
                            let mut sample_buf = Vec::new();
                            loop {
                                let local = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if local >= batch_len {
                                    break;
                                }
                                let (g_start, g_end) = batch[local];
                                let res = (|| -> R<Vec<(u64, Vec<u8>)>> {
                                    let mut decoder =
                                        BaselineH264Decoder::from_avcc(&video.avcc_record)?;
                                    let mut ordered: Vec<(i128, usize, Vec<u8>)> =
                                        Vec::with_capacity(g_end.saturating_sub(g_start));
                                    for sample_idx in g_start..g_end {
                                        mp4::read_sample_into(
                                            &mut worker_file,
                                            video,
                                            sample_idx,
                                            &mut sample_buf,
                                        )?;
                                        let (y, w, h) =
                                            decoder.decode_avcc_sample_luma(&sample_buf)?;
                                        let picture = analysis::gray_plane(&y, w, h, grid, grid);
                                        ordered.push((
                                            display_ticks[sample_idx],
                                            sample_idx,
                                            picture,
                                        ));
                                    }
                                    ordered.sort_by_key(|(tick, idx, _)| (*tick, *idx));
                                    Ok(ordered
                                        .into_iter()
                                        .map(|(tick, _, pic)| {
                                            ((tick.max(0) as u64 * 1000) / timescale, pic)
                                        })
                                        .collect())
                                })();
                                if let Ok(mut slot) = slots[local].lock() {
                                    *slot = Some(res);
                                }
                            }
                        }));
                    }
                    for handle in handles {
                        let _ = handle.join();
                    }
                });

                for slot in &mut slots {
                    match slot.get_mut().ok().and_then(Option::take) {
                        Some(Ok(frames)) => {
                            for (time_ms, picture) in frames {
                                measure.push(&picture, time_ms);
                            }
                        }
                        _ => {
                            all_ok = false;
                            break;
                        }
                    }
                }
                if !all_ok {
                    break;
                }
            }
            if all_ok {
                parallel_ok = true;
            } else {
                // Fall back cleanly to single-stream decode on any non-closed-GOP edge case.
                measure = PictureMeasure::new(settings);
                analysis.workers_used = 1;
            }
        }
    }

    if !parallel_ok {
        let times = display_times_ms(video);
        analysis::stream_ordered_avc_luma(&mut file, video, |index, y, width, height| {
            let picture = analysis::gray_plane(y, width, height, grid, grid);
            let time_ms = times.get(index).copied().unwrap_or(0);
            measure.push(&picture, time_ms);
            Ok(true)
        })?;
    }

    analysis.frame_count = measure.frames;
    analysis.available = measure.frames > 0;
    let measure = measure.finish();
    analysis.shot_changes = measure.shot_changes;
    analysis.title_cards = measure.title_cards;
    analysis.letterbox_changes = measure.letterbox_changes;
    analysis.overlay_changes = measure.overlay_changes;
    Ok(analysis)
}

// Sampling above the source dimensions would only duplicate pixels.
fn picture_grid(settings: &DetectSettings, width: u32, height: u32) -> usize {
    settings.grid_size.min(width.max(height)).max(2) as usize
}

fn analyse_pictures_mkv(
    path: &Path,
    settings: &DetectSettings,
    policy: &BudgetPolicy,
) -> R<PictureAnalysis> {
    let meta = mkv::read_mkv_metadata(path)?;
    let Some(video) = meta.tracks.iter().find(|track| track.track_type == 1).cloned() else {
        return Ok(PictureAnalysis {
            duration_ms: meta.duration_ms,
            ..PictureAnalysis::default()
        });
    };
    if video.codec_id != "V_MPEG4/ISO/AVC" || video.codec_private.is_empty() {
        return Ok(PictureAnalysis {
            duration_ms: meta.duration_ms,
            ..PictureAnalysis::default()
        });
    }
    let frame_bytes = u64::from(video.width.max(16))
        .saturating_mul(u64::from(video.height.max(16)))
        .saturating_mul(3)
        / 2;
    // AVC permits up to 16 reference frames in the decoded picture buffer.
    const REORDER_WINDOW: usize = 16;
    let grid = picture_grid(settings, video.width, video.height);
    let work_bytes = frame_bytes.saturating_mul(4)
        .saturating_add((grid as u64).saturating_pow(2).saturating_mul(REORDER_WINDOW as u64 + 4))
        .saturating_add(128 * 1024);
    let mut lease = super::acquire_budget(policy, "detect_video_mkv", work_bytes)?;

    let mut avcc = video.codec_private.clone();
    let nal_len_size = if avcc.len() >= 5 && avcc[0] == 1 {
        let nls = usize::from((avcc[4] & 0x03) + 1);
        avcc[4] |= 0x03;
        nls
    } else {
        4
    };
    let mut decoder = BaselineH264Decoder::from_avcc(&avcc)
        .map_err(|e| format!("Cannot decode Matroska H.264 header: {e}"))?;
    let mut measure = PictureMeasure::new(settings);
    let mut max_pts_ms = meta.duration_ms;

    // Small bounded reorder window restores display order for B-frames while
    // keeping video analysis memory strictly bounded.
    let mut reorder: VecDeque<(u64, u64, Vec<u8>)> = VecDeque::with_capacity(REORDER_WINDOW + 1);
    let mut seq = 0u64;
    let default_frame_ms = if video.default_duration_ns > 0 {
        ((video.default_duration_ns + 500_000) / 1_000_000).max(1)
    } else {
        40
    };

    mkv::stream_mkv_blocks(path, |_meta, blk| {
        if blk.track_number != video.track_number {
            return Ok(true);
        }
        let per_frame_ms = match blk.duration_ms {
            Some(d) if d > 0 && !blk.frames.is_empty() => (d / blk.frames.len() as u64).max(1),
            _ => default_frame_ms,
        };
        for (idx, raw) in blk.frames.iter().enumerate() {
            lease.ensure(policy, "detect_video_mkv",
                work_bytes.saturating_add((raw.len() as u64).saturating_mul(3))
                    .saturating_add(seq.saturating_mul(64)), EVENT_BUDGET_CHUNK_BYTES)?;
            let norm = mkv::normalize_video_nal_lengths(raw, nal_len_size);
            let cleaned = crate::media_pipeline::h264::strip_non_playback_sei(&norm);
            let (y, width, height) = decoder.decode_avcc_sample_luma(&cleaned)?;
            let picture = analysis::gray_plane(&y, width, height, grid, grid);
            let pts_ms = blk.pts_ms.saturating_add(per_frame_ms * idx as u64);
            max_pts_ms = max_pts_ms.max(pts_ms.saturating_add(per_frame_ms));
            reorder.push_back((pts_ms, seq, picture));
            seq += 1;
            if reorder.len() > REORDER_WINDOW {
                if let Some((pos, _)) = reorder
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, (t, s, _))| (*t, *s))
                {
                    if let Some((emit_pts, _, emit_pic)) = reorder.remove(pos) {
                        measure.push(&emit_pic, emit_pts);
                    }
                }
            }
        }
        Ok(true)
    })?;

    let mut tail: Vec<(u64, u64, Vec<u8>)> = reorder.into_iter().collect();
    tail.sort_by_key(|(t, s, _)| (*t, *s));
    for (emit_pts, _, emit_pic) in tail {
        measure.push(&emit_pic, emit_pts);
    }

    let frame_count = measure.frames;
    let measure = measure.finish();
    Ok(PictureAnalysis {
        available: frame_count > 0,
        frame_count,
        duration_ms: max_pts_ms,
        workers_used: 1,
        shot_changes: measure.shot_changes,
        title_cards: measure.title_cards,
        letterbox_changes: measure.letterbox_changes,
        overlay_changes: measure.overlay_changes,
    })
}

/// The time each picture of a track is shown, in display order.
///
/// A track that reorders its pictures shows them in an order the sample
/// numbers do not follow, so the times are read from the presentation times
/// the track carries and the pictures are put in the order they are shown.
fn display_times_ms(video: &Mp4Track) -> Vec<u64> {
    let timescale = u64::from(video.timescale.max(1));
    let mut ticks: Vec<(i128, usize)> = Vec::with_capacity(video.sample_durations.len());
    let mut decode_tick = 0i128;
    for index in 0..video.sample_durations.len() {
        let offset = i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
        ticks.push((decode_tick + offset, index));
        let duration = video.sample_durations[index].max(1);
        decode_tick += i128::from(duration);
    }
    ticks.sort_by_key(|(tick, index)| (*tick, *index));
    ticks
        .into_iter()
        .map(|(tick, _)| (tick.max(0) as u64 * 1000) / timescale)
        .collect()
}

/// The picture grid of one moment, and the measures taken from it.
#[derive(Clone, Debug)]
struct PictureMeasure {
    previous: Option<Vec<u8>>,
    before_cut: Option<(u64, Vec<u8>)>,
    motion: f64,
    still_run: u64,
    frames: u64,
    seen_bright: bool,
    in_dark_fade: bool,
    title_card_frames: u64,
    title_card_extreme_percent: u32,
    black_luma: u32,
    shot_change_level: u32,
    still_level: u32,
    overlay_change_level: u32,
    shot_changes: Vec<u64>,
    title_cards: Vec<u64>,
    letterbox_changes: Vec<u64>,
    overlay_changes: Vec<u64>,
}

impl PictureMeasure {
    fn new(settings: &DetectSettings) -> Self {
        Self {
            previous: None,
            before_cut: None,
            motion: 0.0,
            still_run: 0,
            frames: 0,
            seen_bright: false,
            in_dark_fade: false,
            title_card_frames: u64::from(settings.title_card_frames.max(1)),
            title_card_extreme_percent: settings.title_card_extreme_percent,
            black_luma: settings.black_luma,
            shot_change_level: settings.shot_change_level,
            still_level: settings.still_level,
            overlay_change_level: settings.overlay_change_level,
            shot_changes: Vec::new(),
            title_cards: Vec::new(),
            letterbox_changes: Vec::new(),
            overlay_changes: Vec::new(),
        }
    }

    /// Take one picture into the measure.
    fn push(&mut self, picture: &[u8], pts_ms: u64) {
        self.frames += 1;
        let mean_luma = if picture.is_empty() {
            0u32
        } else {
            let sum: u64 = picture.iter().map(|&v| u64::from(v)).sum();
            (sum / picture.len() as u64) as u32
        };
        if mean_luma > self.black_luma.saturating_add(self.shot_change_level) {
            if self.in_dark_fade {
                self.in_dark_fade = false;
                if self.shot_changes.last().copied() != Some(pts_ms) {
                    self.shot_changes.push(pts_ms);
                }
            }
            self.seen_bright = true;
        } else if self.seen_bright && mean_luma <= self.black_luma {
            self.in_dark_fade = true;
        }
        let Some(previous) = self.previous.as_ref() else {
            self.previous = Some(picture.to_vec());
            return;
        };
        let difference = grid_difference(previous, picture);
        // A one-frame flash produces two large differences but returns to
        // the same scene. Retract the evidence from both edges together.
        if let Some((edge, original)) = self.before_cut.take() {
            let residual = grid_difference(&original, picture);
            let weaker_edge = difference.min(grid_difference(&original, previous));
            // In moving footage the positions of edges can change across
            // two frames even when exposure returns to its original level.
            let returned = residual <= self.still_level
                || (2 * residual < weaker_edge
                    && luma_distance(&original, picture)
                        <= f64::from(self.still_level).max(self.motion));
            if difference >= self.shot_change_level && returned {
                for events in [&mut self.shot_changes, &mut self.letterbox_changes, &mut self.overlay_changes] {
                    while events.last().is_some_and(|&t| t >= edge) {
                        events.pop();
                    }
                }
                self.previous = Some(picture.to_vec());
                return;
            }
        }
        let corner = corner_difference(previous, picture);
        let (top_black, bottom_black) = black_rows(picture, self.black_luma);
        let (prev_top, prev_bottom) = black_rows(previous, self.black_luma);
        if top_black != prev_top || bottom_black != prev_bottom {
            self.letterbox_changes.push(pts_ms);
        }
        if corner >= self.overlay_change_level {
            self.overlay_changes.push(pts_ms);
        }
        // Continuous movement raises the local noise floor. A cut must
        // stand out from that movement as well as pass the user's floor.
        let level = f64::from(self.shot_change_level).max(self.motion * 2.0);
        // A pan raises the spatial noise floor without a comparable change
        // in the distribution of luma. Don't apply that same penalty twice
        // when testing for cuts between similarly exposed scenes.
        if f64::from(difference) >= level
            && (f64::from(difference) >= 3.0 * level
                || luma_distance(previous, picture) * 2.0 >= f64::from(self.shot_change_level))
        {
            self.before_cut = Some((pts_ms, previous.clone()));
            if self.shot_changes.last().copied() != Some(pts_ms) {
                self.shot_changes.push(pts_ms);
            }
            self.still_run = 0;
        } else if difference <= self.still_level {
            self.still_run += 1;
            if self.still_run == self.title_card_frames
                && extreme_share(picture, self.black_luma, self.title_card_extreme_percent)
            {
                self.title_cards.push(pts_ms);
            }
        } else {
            self.still_run = 0;
        }
        self.motion += (f64::from(difference).min(level) - self.motion)
            / self.title_card_frames.max(1) as f64;
        self.previous = Some(picture.to_vec());
    }

    /// The measures the pictures gave.
    fn finish(self) -> PictureMeasure {
        self
    }
}

/// Mean displacement in luma units between the two histograms (the area
/// between their cumulative distributions). Pixel positions do not matter.
fn luma_distance(first: &[u8], second: &[u8]) -> f64 {
    let mut counts = [0_i64; 256];
    for (&a, &b) in first.iter().zip(second) {
        counts[a as usize] += 1;
        counts[b as usize] -= 1;
    }
    let mut cumulative = 0_i64;
    let mut distance = 0_u64;
    for count in counts {
        cumulative += count;
        distance += cumulative.unsigned_abs();
    }
    distance as f64 / first.len().max(1) as f64
}

/// The mean luma movement between two pictures.
fn grid_difference(first: &[u8], second: &[u8]) -> u32 {
    if first.len() != second.len() || first.is_empty() {
        return 0;
    }
    let mut sum = 0u64;
    for (a, b) in first.iter().zip(second.iter()) {
        sum += u64::from(a.abs_diff(*b));
    }
    (sum / first.len() as u64) as u32
}

/// The movement in the corners of two pictures.
///
/// The corners are where a channel logo and a watermark sit, so a change
/// there is a change of overlay rather than a change of scene.
fn corner_difference(first: &[u8], second: &[u8]) -> u32 {
    if first.len() != second.len() || first.is_empty() {
        return 0;
    }
    let grid = (first.len() as f64).sqrt().round() as usize;
    if grid < 4 {
        return 0;
    }
    let band = (grid / 8).max(1);
    let mut sum = 0u64;
    for top in [0, grid - band] {
        for left in [0, grid - band] {
            for row in top..top + band {
                for col in left..left + band {
                    let index = row * grid + col;
                    sum += u64::from(first[index].abs_diff(second[index]));
                }
            }
        }
    }
    (sum / (4 * band * band) as u64) as u32
}

/// The dark rows at the top and the bottom of a picture.
///
/// The rows are the letterbox, and their number says how the picture is
/// letterboxed.
fn black_rows(grid: &[u8], black_luma: u32) -> (u32, u32) {
    let size = (grid.len() as f64).sqrt().round() as usize;
    if size == 0 {
        return (0, 0);
    }
    let dark = |row: &&[u8]| {
        row.iter().map(|&y| u64::from(y)).sum::<u64>() <= u64::from(black_luma) * size as u64
    };
    let top = grid.chunks_exact(size).take_while(dark).count() as u32;
    let bottom = grid.rchunks_exact(size).take_while(dark).count() as u32;
    (top, bottom)
}

/// The share of the cells of a picture that are dark or bright.
///
/// A title card is a picture that is mostly one or the other, so the share
/// of its extreme cells is what says whether it is one.
fn extreme_share(grid: &[u8], black_luma: u32, title_card_extreme_percent: u32) -> bool {
    if grid.is_empty() {
        return false;
    }
    let extreme = grid
        .iter()
        .filter(|&&value| {
            u32::from(value) <= black_luma || u32::from(value) >= 255 - black_luma
        })
        .count();
    extreme * 100 / grid.len() >= title_card_extreme_percent as usize
}

// ---------------------------------------------------------------------------
// The join
// ---------------------------------------------------------------------------

/// Join what the sound and the pictures say into the music videos.
///
/// Every place the two disagree about becomes a candidate. A candidate
/// carries the confidence the evidence gives it, and one that is not strong
/// enough is refused with the reason it was refused.
fn join(sound: &SoundAnalysis, pictures: &PictureAnalysis, settings: &DetectSettings) -> Detection {
    let mut candidates = std::collections::BTreeSet::new();
    let push = |time: u64, candidates: &mut std::collections::BTreeSet<u64>| {
        let lo = time.saturating_sub(settings.boundary_window_ms);
        let hi = time.saturating_add(settings.boundary_window_ms);
        if candidates.range(lo..=hi).next().is_none() {
            candidates.insert(time);
        }
    };
    for (start, duration) in &sound.silence_runs {
        if *duration >= settings.min_silence_ms {
            let sil_end = start.saturating_add(*duration);
            let midpoint = start + duration / 2;
            // When a picture shot change lands inside or right at the end of a
            // silence run, anchor the boundary on the shot change so the cut
            // starts cleanly on the new video's opening key frame rather than
            // snapping back into the previous clip.
            let first = pictures.shot_changes.partition_point(|&shot| shot < *start);
            let anchored = pictures.shot_changes[first..]
                .iter()
                .take_while(|&&shot| shot <= sil_end.saturating_add(settings.boundary_window_ms))
                .copied()
                .filter(|&shot| {
                    shot >= *start
                        && shot <= sil_end.saturating_add(settings.boundary_window_ms)
                        && shot.abs_diff(midpoint) <= settings.boundary_window_ms
                })
                .min_by_key(|&shot| shot.abs_diff(sil_end))
                .unwrap_or(midpoint);
            push(anchored, &mut candidates);
        }
    }
    // A fade often has a strong visual edge on both sides of a silence.
    // Keep the actual silence anchors separate from edges that merely
    // borrow their audio score from a nearby gap.
    let anchors = candidates.clone();
    for time in &pictures.shot_changes {
        push(*time, &mut candidates);
    }
    for time in &pictures.title_cards {
        push(*time, &mut candidates);
    }
    for time in &pictures.letterbox_changes {
        push(*time, &mut candidates);
    }
    for time in &pictures.overlay_changes {
        push(*time, &mut candidates);
    }

    let duration_ms = sound.duration_ms.max(pictures.duration_ms);
    let mut segments: Vec<Segment> = Vec::new();
    let mut rejected: Vec<Rejected> = Vec::new();
    let threshold = confidence_threshold(settings);

    let mut previous_end = 0u64;
    for (index, &time) in candidates.iter().enumerate() {
        let audio = audio_evidence(sound, time, settings);
        let video = video_evidence(pictures, time, settings.boundary_window_ms);
        let score = confidence(&audio, &video, settings);
        let start = previous_end;
        let end = time;
        if end <= start {
            rejected.push(Rejected {
                time_ms: time,
                confidence: score,
                reason: "the boundary falls before the last clip ends",
            });
            continue;
        }
        if score < threshold {
            rejected.push(Rejected {
                time_ms: time,
                confidence: score,
                reason: "the evidence is not strong enough to call this a boundary",
            });
            continue;
        }
        // A rejected candidate must not move the next clip's start. In
        // particular, rapid cuts inside a song must not punch gaps in it.
        if end - start < settings.min_clip_ms || duration_ms.saturating_sub(end) < settings.min_clip_ms {
            rejected.push(Rejected {
                time_ms: time,
                confidence: score,
                reason: "the boundary would leave a clip shorter than the minimum",
            });
            continue;
        }
        if !anchors.contains(&time) && anchors
            .range(time..time.saturating_add(settings.min_clip_ms))
            .any(|&next| {
                duration_ms.saturating_sub(next) >= settings.min_clip_ms
                    && confidence(
                        &audio_evidence(sound, next, settings),
                        &video_evidence(pictures, next, settings.boundary_window_ms),
                        settings,
                    ) >= score
            })
        {
            rejected.push(Rejected {
                time_ms: time,
                confidence: score,
                reason: "a competing boundary is aligned with the silence between clips",
            });
            continue;
        }
        segments.push(Segment {
            index: index + 1,
            start_ms: start,
            end_ms: end,
            confidence: score,
            audio,
            video,
        });
        previous_end = end;
    }
    if previous_end < duration_ms {
        let tail = duration_ms - previous_end;
        if tail >= settings.min_clip_ms {
            segments.push(Segment {
                index: segments.len() + 1,
                start_ms: previous_end,
                end_ms: duration_ms,
                confidence: 1.0,
                audio: AudioEvidence {
                    available: sound.available,
                    tempo_bpm: sound.tempo_bpm,
                    ..AudioEvidence::default()
                },
                video: VideoEvidence {
                    available: pictures.available,
                    ..VideoEvidence::default()
                },
            });
        }
    }

    let mut kept: Vec<Segment> = Vec::new();
    for segment in segments {
        let length = segment.duration_ms();
        if length < settings.min_clip_ms {
            rejected.push(Rejected {
                time_ms: segment.end_ms,
                confidence: segment.confidence,
                reason: "the clip is shorter than the shortest clip",
            });
            continue;
        }
        if settings.max_clip_ms > 0 && length > settings.max_clip_ms {
            rejected.push(Rejected {
                time_ms: segment.end_ms,
                confidence: segment.confidence,
                reason: "the clip is longer than the longest clip",
            });
            continue;
        }
        kept.push(segment);
    }
    for (index, segment) in kept.iter_mut().enumerate() {
        segment.index = index + 1;
    }

    Detection {
        duration_ms,
        segments: kept,
        rejected,
        silence_runs: sound.silence_runs.clone(),
        workers_used: 1,
    }
}

/// The confidence a boundary must reach to be kept.
///
/// The floor is what a boundary must reach when nothing is known of it, and
/// the sensitivity moves the floor: a more eager detection keeps more
/// boundaries, a more careful one keeps fewer.
fn confidence_threshold(settings: &DetectSettings) -> f64 {
    (settings.confidence_floor - settings.sensitivity * settings.confidence_span).clamp(0.0, 1.0)
}

/// What the sound says about a boundary.
fn audio_evidence(sound: &SoundAnalysis, time_ms: u64, settings: &DetectSettings) -> AudioEvidence {
    let mut evidence = AudioEvidence {
        available: sound.available,
        tempo_bpm: sound.tempo_bpm,
        ..AudioEvidence::default()
    };
    evidence.silence = silence_at(sound, time_ms).is_some()
        || sound.silence_runs.iter().any(|&(start, duration)| {
            duration >= settings.min_silence_ms
                && time_ms.saturating_add(settings.boundary_window_ms) >= start
                && time_ms
                    <= start
                        .saturating_add(duration)
                        .saturating_add(settings.boundary_window_ms)
        });
    let hop = sound.spectral_hop_ms.max(1);
    if !sound.spectral_events.is_empty() {
        let lo = time_ms.saturating_sub(settings.boundary_window_ms.saturating_add(hop));
        let hi = time_ms.saturating_add(settings.boundary_window_ms.saturating_add(hop));
        let start_idx = sound.spectral_events.partition_point(|&(t, _)| t < lo);
        let mut peak = 0.0f64;
        for &(t, change) in &sound.spectral_events[start_idx..] {
            if t > hi {
                break;
            }
            peak = peak.max(f64::from(change));
        }
        evidence.spectral_change = (peak / 100.0).clamp(0.0, 1.0);
    }
    let onset_window = settings.onset_match_ms.max(hop);
    let first = sound.onsets.partition_point(|&t| t < time_ms.saturating_sub(onset_window));
    evidence.onset_aligned = sound.onsets.get(first).is_some_and(|t| t.abs_diff(time_ms) <= onset_window);
    evidence.repeat_match = repeat_match(sound, time_ms, settings);
    evidence
}

/// How much the opening after a boundary matches the opening after the last
/// one, looked up from the bounded-memory online repeat events.
fn repeat_match(sound: &SoundAnalysis, time_ms: u64, settings: &DetectSettings) -> Option<f64> {
    if sound.repeat_events.is_empty() {
        return None;
    }
    let window = settings.boundary_window_ms.max(sound.level_hop_ms.max(1));
    let lo = time_ms.saturating_sub(window);
    let hi = time_ms.saturating_add(window);
    let start_idx = sound.repeat_events.partition_point(|&(t, _)| t < lo);
    let mut best = 0.0f64;
    for &(t, score) in &sound.repeat_events[start_idx..] {
        if t > hi {
            break;
        }
        best = best.max(f64::from(score));
    }
    if best > 0.0 {
        Some(best.clamp(0.0, 1.0))
    } else {
        None
    }
}

/// What the pictures say about a boundary.
///
/// The change of shot and the silence that ends a music video seldom fall
/// on the very same millisecond, so the pictures are looked for within the
/// window in which two measures count as one. A change that is seen a
/// little away from the boundary is the same change.
fn video_evidence(pictures: &PictureAnalysis, time_ms: u64, window_ms: u64) -> VideoEvidence {
    let near = |times: &[u64]| {
        let start = times.partition_point(|&t| t < time_ms.saturating_sub(window_ms));
        times.get(start).is_some_and(|t| t.abs_diff(time_ms) <= window_ms)
    };
    VideoEvidence {
        available: pictures.available,
        shot_change: near(&pictures.shot_changes),
        title_card: near(&pictures.title_cards),
        letterbox_change: near(&pictures.letterbox_changes),
        overlay_change: near(&pictures.overlay_changes),
    }
}

/// How certain a boundary is, between nothing and everything.
///
/// The sound and the pictures are weighed separately and then added, and a
/// boundary only one of them sees never reaches the whole.
fn confidence(audio: &AudioEvidence, video: &VideoEvidence, settings: &DetectSettings) -> f64 {
    let audio_score = audio_score(audio, settings);
    let video_score = video_score(video, settings);
    let mut total = 0.0;
    let mut weight = 0.0;
    if audio.available {
        total += audio_score;
        weight += 1.0;
    }
    if video.available {
        total += video_score;
        weight += 1.0;
    }
    if weight == 0.0 {
        return 0.0;
    }
    (total / weight).clamp(0.0, 1.0)
}

/// How much the sound supports a boundary.
fn audio_score(audio: &AudioEvidence, settings: &DetectSettings) -> f64 {
    if !audio.available {
        return 0.0;
    }
    let mut score = 0.0;
    if audio.silence {
        score += settings.silence_weight;
    }
    score += settings.spectral_weight * audio.spectral_change.clamp(0.0, 1.0);
    if audio.onset_aligned {
        score += settings.onset_weight;
    }
    if let Some(repeat) = audio.repeat_match {
        score += settings.onset_weight * repeat.clamp(0.0, 1.0);
    }
    score.clamp(0.0, 1.0)
}

/// How much the pictures support a boundary.
fn video_score(video: &VideoEvidence, settings: &DetectSettings) -> f64 {
    if !video.available {
        return 0.0;
    }
    let mut score = 0.0;
    if video.shot_change {
        score += settings.shot_weight;
    }
    if video.title_card {
        score += settings.title_card_weight;
    }
    if video.letterbox_change {
        score += settings.letterbox_weight;
    }
    if video.overlay_change {
        score += settings.overlay_weight;
    }
    score.clamp(0.0, 1.0)
}

/// The silence that covers a moment, if one does.
fn silence_at(sound: &SoundAnalysis, time_ms: u64) -> Option<(u64, u64)> {
    sound
        .silence_runs
        .iter()
        .find(|(start, duration)| {
            time_ms >= *start && time_ms < start.saturating_add((*duration).max(1))
        })
        .copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> DetectSettings {
        DetectSettings::default()
    }

    #[test]
    fn the_defaults_are_the_ones_the_product_ships() {
        let defaults = DetectSettings::default();
        assert_eq!(defaults.sensitivity, 0.5);
        assert_eq!(defaults.min_clip_ms, 10_000);
        assert_eq!(defaults.max_clip_ms, 0);
        assert_eq!(defaults.silence_db, -45.0);
        assert_eq!(defaults.min_silence_ms, 400);
        assert_eq!(defaults.boundary_window_ms, 1_500);
    }

    #[test]
    fn closely_spaced_cuts_and_short_tails_do_not_discard_media() {
        let pictures = PictureAnalysis {
            available: true,
            duration_ms: 720_000,
            shot_changes: vec![20_000, 23_000, 718_000],
            overlay_changes: vec![20_000, 23_000, 718_000],
            ..PictureAnalysis::default()
        };
        let result = join(&SoundAnalysis::default(), &pictures, &settings());
        assert_eq!(result.segments.iter().map(|s| (s.start_ms, s.end_ms)).collect::<Vec<_>>(),
            [(0, 20_000), (20_000, 720_000)]);
        assert_eq!(result.rejected.len(), 2);
        let limited = DetectSettings { max_clip_ms: 600_000, ..settings() };
        assert_eq!(join(&SoundAnalysis::default(), &pictures, &limited).segments.len(), 1);
    }

    #[test]
    fn a_picture_is_reduced_to_a_grid() {
        let luma = vec![100u8; 64 * 64];
        let grid = crate::media_pipeline::analysis::gray_plane(&luma, 64, 64, 8, 8);
        assert_eq!(grid.len(), 64);
        assert!(grid.iter().all(|&value| value == 100));
    }

    #[test]
    fn a_change_of_shot_is_seen_in_the_measure() {
        let settings = settings();
        let mut measure = PictureMeasure::new(&settings);
        let first = vec![100u8; 32 * 32];
        let mut second = first.clone();
        for cell in second.iter_mut() {
            *cell = 220;
        }
        measure.push(&first, 0);
        measure.push(&first, 40);
        measure.push(&second, 80);
        let measure = measure.finish();
        assert_eq!(measure.shot_changes, vec![80]);
        assert_eq!(measure.frames, 3);
    }

    #[test]
    fn two_pictures_are_compared_by_their_mean_movement() {
        let first = vec![100u8; 32 * 32];
        let mut second = first.clone();
        for cell in second.iter_mut() {
            *cell = 200;
        }
        assert!(grid_difference(&first, &second) > 0);
        assert_eq!(grid_difference(&first, &first), 0);
    }

    #[test]
    fn a_corner_change_is_told_apart_from_a_change_in_the_middle() {
        let first = vec![10u8; 32 * 32];
        let mut corner = first.clone();
        corner[0] = 200;
        corner[31] = 200;
        corner[31 * 32] = 200;
        corner[31 * 32 + 31] = 200;
        let mut middle = first.clone();
        middle[16 * 32 + 16] = 200;
        assert!(corner_difference(&first, &corner) > corner_difference(&first, &middle));
    }

    #[test]
    fn black_rows_are_counted_at_the_ends_of_a_grid() {
        let mut grid = vec![200u8; 32 * 32];
        for row in 0..4 {
            for column in 0..32 {
                grid[row * 32 + column] = 0;
            }
        }
        assert_eq!(black_rows(&grid, 24).0, 4);
        assert_eq!(black_rows(&grid, 24).1, 0);
    }

    #[test]
    fn a_tempo_is_read_from_the_spacing_of_the_changes() {
        let hop = 10u64;
        let mut change = vec![0.0f64; 600];
        let mut index = 0usize;
        while index < change.len() {
            change[index] = 1.0;
            index += 50;
        }
        let bpm = estimate_tempo(&change, hop, 60.0, 180.0).expect("a tempo is measured");
        assert!((bpm - 120.0).abs() < 2.0, "tempo {bpm} near 120");
    }

    #[test]
    fn tempo_estimator_accurately_tracks_multiple_tempos_and_jitter() {
        // Exact pulses across the default range must not bias toward lower bins.
        for &(spacing_hops, expected_bpm) in &[(40usize, 150.0f64), (50, 120.0), (60, 100.0), (75, 80.0)] {
            let mut change = vec![0.0f64; spacing_hops * 12];
            let mut idx = 0usize;
            while idx < change.len() {
                change[idx] = 1.0;
                idx += spacing_hops;
            }
            let bpm = estimate_tempo(&change, 10, 60.0, 180.0)
                .expect("regular pulse tempo is measured");
            assert!(
                (bpm - expected_bpm).abs() < 0.5,
                "expected {expected_bpm} BPM, got {bpm}"
            );
        }

        // Jittered 120 BPM pulse (+/- 10 ms around 500 ms).
        let mut jittered = TempoTracker::new(10, 60.0, 180.0);
        let mut t = 0u64;
        for step in 0..16 {
            jittered.push(t);
            t += if step % 2 == 0 { 490 } else { 510 };
        }
        let bpm = jittered.finish().expect("jittered 120 BPM is measured");
        assert!((bpm - 120.0).abs() < 1.0, "jittered tempo {bpm} near 120");

        // Non-periodic dense burst followed by irregular timestamps must not
        // falsely pass the 50% support threshold via double-counting.
        let mut burst = TempoTracker::new(10, 60.0, 180.0);
        for ts in [0u64, 10, 20, 30, 40, 500, 2_000, 3_700, 5_300, 7_100] {
            burst.push(ts);
        }
        assert_eq!(burst.finish(), None, "irregular burst must not fabricate tempo");

        // Pulse strictly outside the configured [min_bpm, max_bpm] range.
        let mut out_of_range = TempoTracker::new(10, 120.0, 180.0);
        for i in 0..12u64 {
            out_of_range.push(i * 300); // 200 BPM
        }
        assert_eq!(
            out_of_range.finish(),
            None,
            "200 BPM pulse must not match [120, 180]"
        );
    }

    #[test]
    fn tempo_estimator_honors_full_configured_range_beyond_4096_buckets() {
        // Range span > 4096 BPM with a pulse at 5000 BPM (12 ms period).
        let mut fast = TempoTracker::new(1, 1.0, 6_000.0);
        for i in 0..20u64 {
            fast.push(i * 12);
        }
        let bpm = fast.finish().expect("5000 BPM inside [1, 6000] is measured");
        assert!((bpm - 5_000.0).abs() < 5.0, "expected ~5000 BPM, got {bpm}");

        // Range span > 10,000 BPM with a pulse at 6000 BPM (10 ms period).
        let mut faster = TempoTracker::new(1, 1.0, 10_000.0);
        for i in 0..20u64 {
            faster.push(i * 10);
        }
        let bpm = faster.finish().expect("6000 BPM inside [1, 10000] is measured");
        assert!((bpm - 6_000.0).abs() < 5.0, "expected ~6000 BPM, got {bpm}");

        // Sub-1-BPM configured range (0.5 BPM = 120,000 ms period).
        let mut slow = TempoTracker::new(1_000, 0.25, 10.0);
        for i in 0..10u64 {
            slow.push(i * 120_000);
        }
        let bpm = slow.finish().expect("0.5 BPM inside [0.25, 10] is measured");
        assert!((bpm - 0.5).abs() < 0.01, "expected ~0.5 BPM, got {bpm}");

        // Very wide range [0.1, 100_000.0] still accurately resolves 120 BPM.
        let mut wide = TempoTracker::new(10, 0.1, 100_000.0);
        for i in 0..16u64 {
            wide.push(i * 500);
        }
        let bpm = wide.finish().expect("120 BPM inside [0.1, 100000] is measured");
        assert!((bpm - 120.0).abs() < 0.5, "expected ~120 BPM, got {bpm}");
    }

    #[test]
    fn streaming_sound_analyzer_measures_real_pcm_tempo_across_wide_range() {
        let mut cfg = settings();
        cfg.frame_hop_ms = 25;
        cfg.fft_size = 256;
        cfg.tempo_min_bpm = 1.0;
        cfg.tempo_max_bpm = 10_000.0;
        let policy = crate::memory_budget::shared_system_policy();
        let rate = 8_000u32;
        let mut analyzer = SoundStreamAnalyzer::try_new(rate, 1, &cfg, &policy)
            .expect("streaming analyzer allocates for wide tempo range");
        // 8 seconds of real PCM alternating 440 Hz and 1760 Hz every 500 ms (120 BPM).
        let total_samples = (rate as usize) * 8;
        let half_beat = (rate as usize) / 2;
        let pcm: Vec<f32> = (0..total_samples)
            .map(|i| {
                let freq = if (i / half_beat) % 2 == 0 {
                    440.0f32
                } else {
                    1_760.0f32
                };
                (2.0 * std::f32::consts::PI * freq * i as f32 / rate as f32).sin() * 0.6
            })
            .collect();
        analyzer.push_interleaved(&pcm).unwrap();
        let result = analyzer.finish().unwrap();
        let bpm = result.tempo_bpm.expect("real PCM 120 BPM tempo is measured");
        assert!(
            (bpm - 120.0).abs() < 3.0,
            "streaming analyzer measured {bpm} BPM on real 120 BPM PCM"
        );
    }

    #[test]
    fn a_sound_with_no_changes_has_no_tempo() {
        assert_eq!(estimate_tempo(&[0.0; 10], 10, 60.0, 180.0), None);
    }

    #[test]
    fn the_silence_of_a_recording_is_found() {
        let sound = SoundAnalysis {
            available: true,
            duration_ms: 10_000,
            level_hop_ms: 10,
            silence_runs: vec![(500, 300)],
            spectral_events: Vec::new(),
            spectral_hop_ms: 10,
            onsets: Vec::new(),
            repeat_events: Vec::new(),
            tempo_bpm: None,
            workers_used: 1,
        };
        assert_eq!(silence_at(&sound, 600), Some((500, 300)));
        assert_eq!(silence_at(&sound, 5_000), None);
    }

    #[test]
    fn streaming_sound_analyzer_detects_silence_and_enforces_pre_allocation_budget() {
        let settings = settings();
        let policy = crate::memory_budget::shared_system_policy();
        let mut analyzer = SoundStreamAnalyzer::try_new(8_000, 1, &settings, &policy)
            .expect("streaming analyzer allocates under normal budget");
        let tone: Vec<f32> = (0..8_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 8_000.0).sin() * 0.5)
            .collect();
        let silence = vec![0.0f32; 8_000];
        analyzer.push_interleaved(&tone).unwrap();
        analyzer.push_interleaved(&silence).unwrap();
        analyzer.push_interleaved(&tone).unwrap();
        let result = analyzer.finish().unwrap();
        assert!(result.available);
        assert_eq!(result.duration_ms, 3_000);
        assert!(
            result.silence_runs.iter().any(|&(_, dur)| dur >= 400),
            "online silence detection finds the 1s gap: {:?}",
            result.silence_runs
        );
    }

    #[test]
    fn the_confidence_of_a_boundary_is_between_nothing_and_everything() {
        let audio = AudioEvidence {
            available: true,
            silence: true,
            spectral_change: 0.5,
            onset_aligned: true,
            ..AudioEvidence::default()
        };
        let video = VideoEvidence {
            available: true,
            shot_change: true,
            ..VideoEvidence::default()
        };
        let score = confidence(&audio, &video, &settings());
        assert!(score > 0.5 && score <= 1.0, "confidence {score}");
        let empty = confidence(
            &AudioEvidence::default(),
            &VideoEvidence::default(),
            &settings(),
        );
        assert_eq!(empty, 0.0);
    }

    #[test]
    fn a_more_eager_detection_keeps_more_boundaries() {
        let mut eager = settings();
        eager.sensitivity = 1.0;
        let mut careful = settings();
        careful.sensitivity = 0.0;
        assert!(confidence_threshold(&eager) < confidence_threshold(&careful));
    }

    #[test]
    fn a_recording_with_no_sound_and_no_pictures_holds_no_clips() {
        let sound = SoundAnalysis {
            available: false,
            duration_ms: 0,
            level_hop_ms: 10,
            silence_runs: Vec::new(),
            spectral_events: Vec::new(),
            spectral_hop_ms: 10,
            onsets: Vec::new(),
            repeat_events: Vec::new(),
            tempo_bpm: None,
            workers_used: 1,
        };
        let pictures = PictureAnalysis {
            available: false,
            frame_count: 0,
            duration_ms: 0,
            workers_used: 1,
            shot_changes: Vec::new(),
            title_cards: Vec::new(),
            letterbox_changes: Vec::new(),
            overlay_changes: Vec::new(),
        };
        let detection = join(&sound, &pictures, &settings());
        assert!(detection.segments.is_empty());
    }

    #[test]
    fn a_recording_that_carries_one_whole_clip_holds_one_clip() {
        let sound = SoundAnalysis {
            available: true,
            duration_ms: 30_000,
            level_hop_ms: 10,
            silence_runs: Vec::new(),
            spectral_events: Vec::new(),
            spectral_hop_ms: 10,
            onsets: Vec::new(),
            repeat_events: Vec::new(),
            tempo_bpm: Some(120.0),
            workers_used: 1,
        };
        let pictures = PictureAnalysis {
            available: false,
            frame_count: 0,
            duration_ms: 30_000,
            workers_used: 1,
            shot_changes: Vec::new(),
            title_cards: Vec::new(),
            letterbox_changes: Vec::new(),
            overlay_changes: Vec::new(),
        };
        let detection = join(&sound, &pictures, &settings());
        assert_eq!(detection.segments.len(), 1);
        assert_eq!(detection.segments[0].start_ms, 0);
        assert_eq!(detection.segments[0].end_ms, 30_000);
    }

    #[test]
    fn the_settings_travel_as_json_without_a_field_left_out() {
        let json = serde_json::to_string(&DetectSettings::default()).expect("settings as json");
        let read: DetectSettings = serde_json::from_str(&json).expect("settings from json");
        assert_eq!(read, DetectSettings::default());
    }

    #[test]
    fn tempo_tracker_accounts_for_scratch_map_before_allocating() {
        let recent_and_bins_only = (TempoTracker::INITIAL_RECENT_RESERVE as u64)
            .saturating_mul(std::mem::size_of::<u64>() as u64)
            .saturating_add(TempoTracker::BIN_ENTRY_BYTES.saturating_mul(64));
        assert!(
            TempoTracker::estimate_bytes() > recent_and_bins_only,
            "TempoTracker::estimate_bytes ({}) must account for step_best scratch map beyond recent+bins ({})",
            TempoTracker::estimate_bytes(),
            recent_and_bins_only
        );

        let mut tracker = TempoTracker::new(10, 60.0, 180.0);
        tracker
            .try_push(0, |_| Ok(()))
            .expect("first timestamp has no delta");
        let mut reserve_calls = 0usize;
        let err = tracker
            .try_push(500, |_| {
                reserve_calls += 1;
                Err("budget exhausted".to_owned())
            })
            .expect_err("zero-budget reserve must reject before populating scratch map");
        assert!(err.contains("budget exhausted"), "{err}");
        assert!(reserve_calls >= 1, "reserve callback must be invoked");
        assert!(
            tracker.step_best.is_empty(),
            "step_best must not retain or allocate unreserved entries on refusal, len={}",
            tracker.step_best.len()
        );
        assert!(
            tracker.bins.is_empty(),
            "bins must remain empty when reservation fails"
        );

        // Partial budget: allow only 3 step_best entries, then refuse BEFORE the 4th.
        let mut partial = TempoTracker::new(10, 60.0, 180.0);
        partial.try_push(0, |_| Ok(())).unwrap();
        let mut reserved_bytes = 0u64;
        let limit_bytes = TempoTracker::STEP_ENTRY_BYTES * 3;
        let err_partial = partial
            .try_push(500, |bytes| {
                if reserved_bytes + bytes > limit_bytes {
                    Err("partial budget exhausted".to_owned())
                } else {
                    reserved_bytes += bytes;
                    Ok(())
                }
            })
            .expect_err("partial budget must reject before inserting 4th scratch entry");
        assert!(err_partial.contains("partial budget exhausted"), "{err_partial}");
        assert_eq!(reserved_bytes, limit_bytes);
        assert_eq!(partial.step_best_reserved, 3);
        assert!(partial.step_best.is_empty());
        assert!(partial.bins.is_empty());
        assert_eq!(partial.total_changes, 1);
    }

    #[test]
    fn a_sol_recording_is_analyzed_with_the_in_house_decoder() {
        let policy = crate::memory_budget::shared_system_policy();
        let dir = std::env::temp_dir().join(format!("dl_mvr_sol_sound_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("track.sol");

        // One second of a 440 Hz tone, one second of silence and one more
        // second of tone, as unsigned 8-bit PCM under the modern header.
        let rate = 8_000u32;
        let tone: Vec<u8> = (0..rate as usize)
            .map(|i| {
                let value = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / rate as f32).sin();
                (value * 100.0 + 128.0).round().clamp(0.0, 255.0) as u8
            })
            .collect();
        let mut payload = tone.clone();
        payload.extend(std::iter::repeat_n(128u8, rate as usize));
        payload.extend(tone);
        let mut bytes = vec![0x8Du8, 11u8];
        bytes.extend_from_slice(b"SOL\0");
        bytes.extend_from_slice(&(rate as u16).to_le_bytes());
        bytes.push(0x00);
        bytes.extend_from_slice(&(payload.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&payload);
        std::fs::write(&path, &bytes).unwrap();

        let sound = analyse_sound(&path, &settings(), &policy)
            .expect("a SOL recording is analyzed with the in-house decoder");
        assert!(sound.available, "the decoded SOL track is analyzed");
        assert_eq!(sound.duration_ms, 3_000);
        assert!(
            sound.silence_runs.iter().any(|&(_, duration)| duration >= 400),
            "the silent second of the SOL track is found: {:?}",
            sound.silence_runs
        );

        // Verify explicit worker count is honored and parallel PCM decode runs
        // across multiple workers when requested.
        let single = detect_with_policy_and_workers(&path, &settings(), &policy, Some(1))
            .expect("single-worker SOL detection");
        assert_eq!(single.workers_used, 1);
        let parallel = detect_with_policy_and_workers(&path, &settings(), &policy, Some(2))
            .expect("two-worker SOL detection");
        assert_eq!(parallel.workers_used, 2);
        assert_eq!(single.duration_ms, parallel.duration_ms);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
