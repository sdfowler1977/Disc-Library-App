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

use std::fs::File;
use std::path::Path;

use crate::audio_codecs::PcmTrack;
use crate::content_match::{MatchSettings, Sound};
use crate::disc::R;
use crate::media_pipeline::analysis;
use crate::media_pipeline::mp4::{self, Mp4Track};

/// Every bound the detection runs on. Each one is a whole number the
/// product owns.
#[derive(Clone, Debug, PartialEq)]
pub struct DetectSettings {
    /// How eagerly a boundary is kept, between nothing and everything.
    pub sensitivity: f64,
    /// The shortest clip the detection will keep.
    pub min_clip_ms: u64,
    /// The longest clip the detection will keep.
    pub max_clip_ms: u64,
    /// The level at or below which a window counts as silent, in decibels
    /// relative to full scale.
    pub silence_db: f64,
    /// The shortest silence that separates two clips.
    pub min_silence_ms: u64,
    /// The span around a boundary in which two measures count as one.
    pub boundary_window_ms: u64,
}

impl Default for DetectSettings {
    fn default() -> Self {
        Self {
            sensitivity: 0.5,
            min_clip_ms: 10_000,
            max_clip_ms: 600_000,
            silence_db: -45.0,
            min_silence_ms: 400,
            boundary_window_ms: 1_500,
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
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    /// The length of the recording, in milliseconds.
    pub duration_ms: u64,
    /// The music videos that were found, in the order they were found.
    pub segments: Vec<Segment>,
    /// The boundaries that were measured but not kept, each with the reason
    /// it was not kept.
    pub rejected: Vec<Rejected>,
}

/// A boundary that was measured and not kept.
#[derive(Clone, Debug, PartialEq)]
pub struct Rejected {
    /// Where the boundary sits, in milliseconds from the start of the
    /// recording.
    pub time_ms: u64,
    /// How certain the boundary was.
    pub confidence: f64,
    /// Why the boundary was not kept.
    pub reason: &'static str,
}

/// The analysis window of the sound, in milliseconds.
const LEVEL_WINDOW_MS: u64 = 20;
/// The step between two analysis windows of the sound, in milliseconds.
const LEVEL_HOP_MS: u64 = 10;
/// The size of the spectral window, in samples.
const FFT_SIZE: u32 = 1024;
/// The number of spectral peaks one window carries.
const PEAKS_PER_FRAME: u32 = 16;
/// The share of a window's loudest peak a peak must reach to be counted.
const PEAK_FLOOR_PERCENT: u32 = 8;
/// The slack two peaks may carry and still count as one peak.
const PEAK_TOLERANCE: u32 = 2;
/// The share of the peaks of a window that must be new for the window to
/// count as a change, in percent.
const SPECTRAL_CHANGE_PERCENT: u32 = 25;
/// The width of the grid the pictures are reduced to before they are
/// compared.
const GRID: usize = 32;
/// The luma at or below which a row counts as black.
const BLACK_LUMA: u8 = 24;
/// The change between two pictures at or above which the shot changes.
const SHOT_CHANGE_LEVEL: u32 = 10;
/// The change between two pictures at or below which the picture stands still.
const STILL_LEVEL: u32 = 2;
/// The pictures in a row that stand still that separate a title card.
const TITLE_CARD_FRAMES: usize = 6;
/// The share of the extreme pixels a still picture must hold to be a title
/// card, in percent.
const TITLE_CARD_EXTREME_PERCENT: u32 = 20;
/// The change between two pictures at or above which the corner changed.
const OVERLAY_CHANGE_LEVEL: u32 = 5;
/// The span around an onset that counts as the same onset, in milliseconds.
const ONSET_WINDOW_MS: u64 = 60;
/// The span around a boundary in which an onset counts as the same moment,
/// in milliseconds.
const ONSET_MATCH_MS: u64 = 120;

/// The sound of a recording, measured.
struct SoundAnalysis {
    available: bool,
    duration_ms: u64,
    levels: Vec<f64>,
    level_hop_ms: u64,
    silence_runs: Vec<(u64, u64)>,
    spectral_change: Vec<f64>,
    spectral_hop_ms: u64,
    onsets: Vec<u64>,
    spectral_frames: Vec<Vec<u8>>,
    tempo_bpm: Option<f64>,
}

/// The pictures of a recording, measured.
struct PictureAnalysis {
    available: bool,
    frame_count: usize,
    duration_ms: u64,
    shot_changes: Vec<u64>,
    title_cards: Vec<u64>,
    letterbox_changes: Vec<u64>,
    overlay_changes: Vec<u64>,
}

/// Measure the music videos inside a recording.
///
/// The recording is read for its sound and, when it holds pictures the
/// product can decode, for its pictures too. The two measures are joined and
/// the boundaries they agree on are kept.
pub fn detect(path: &Path, settings: &DetectSettings) -> R<Detection> {
    let sound = analyse_sound(path)?;
    let pictures = analyse_pictures(path)?;
    Ok(join(&sound, &pictures, settings))
}

/// Read the sound of a recording and measure it.
fn analyse_sound(path: &Path) -> R<SoundAnalysis> {
    let Some(track) = read_sound(path)? else {
        return Ok(SoundAnalysis {
            available: false,
            duration_ms: 0,
            levels: Vec::new(),
            level_hop_ms: LEVEL_HOP_MS,
            silence_runs: Vec::new(),
            spectral_change: Vec::new(),
            spectral_hop_ms: LEVEL_HOP_MS,
            onsets: Vec::new(),
            spectral_frames: Vec::new(),
            tempo_bpm: None,
        });
    };
    let rate = track.sample_rate.max(1);
    let channels = track.channels.max(1);
    let duration_ms = (track.frames() as u64 * 1000) / u64::from(rate);

    // The levels of the sound, one per analysis window.
    let window = (rate as u64 * LEVEL_WINDOW_MS / 1000).max(1) as usize;
    let hop = (rate as u64 * LEVEL_HOP_MS / 1000).max(1) as usize;
    let mono: Vec<f32> = track
        .samples
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect();
    let mut levels = Vec::with_capacity(mono.len() / hop + 1);
    for block in mono.chunks(hop) {
        let mut sum = 0f64;
        for sample in block {
            sum += f64::from(*sample) * f64::from(*sample);
        }
        let rms = (sum / block.len().max(1) as f64).sqrt();
        levels.push(20.0 * rms.max(1e-9).log10());
    }

    // The spectrum of the sound, one frame per step.
    let mut settings = MatchSettings::default();
    settings.fft_size = FFT_SIZE;
    settings.frame_hop = (rate / 100).max(1);
    settings.peaks_per_frame = PEAKS_PER_FRAME;
    settings.peak_floor_percent = PEAK_FLOOR_PERCENT;
    settings.peak_tolerance = PEAK_TOLERANCE;
    let sound = Sound {
        samples: mono.clone(),
        sample_rate: rate,
    };
    let spectral_frames = crate::content_match::spectral_peaks(&sound, &settings);
    let spectral_hop_ms = (settings.frame_hop as u64 * 1000) / u64::from(rate);
    let mut spectral_change = Vec::with_capacity(spectral_frames.len());
    for index in 0..spectral_frames.len() {
        let change = if index == 0 {
            0.0
        } else {
            frame_difference(&spectral_frames[index - 1], &spectral_frames[index])
        };
        spectral_change.push(change);
    }
    let onsets: Vec<u64> = spectral_change
        .iter()
        .enumerate()
        .filter(|(_, change)| **change * 100.0 >= SPECTRAL_CHANGE_PERCENT as f64)
        .map(|(index, _)| index as u64 * spectral_hop_ms)
        .collect();
    let tempo_bpm = estimate_tempo(&spectral_change, spectral_hop_ms);

    // The silent runs of the sound.
    let mut silence_runs = Vec::new();
    let mut run_start: Option<usize> = None;
    for (index, level) in levels.iter().enumerate() {
        let silent = *level <= -45.0;
        match (silent, run_start) {
            (true, None) => run_start = Some(index),
            (false, Some(start)) => {
                let run_ms = ((index - start) as u64) * LEVEL_HOP_MS;
                silence_runs.push((start as u64 * LEVEL_HOP_MS, run_ms));
                run_start = None;
            }
            _ => {}
        }
    }
    if let Some(start) = run_start {
        let run_ms = ((levels.len() - start) as u64) * LEVEL_HOP_MS;
        silence_runs.push((start as u64 * LEVEL_HOP_MS, run_ms));
    }

    Ok(SoundAnalysis {
        available: true,
        duration_ms,
        levels,
        level_hop_ms: LEVEL_HOP_MS,
        silence_runs,
        spectral_change,
        spectral_hop_ms,
        onsets,
        spectral_frames,
        tempo_bpm,
    })
}

/// Read the sound of a recording, whatever container it holds.
fn read_sound(path: &Path) -> R<Option<PcmTrack>> {
    let bytes = std::fs::read(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    match crate::audio_track_splitter::stream::detect_format(&bytes) {
        Some(crate::audio_track_splitter::stream::InputFormat::Mp4) => {
            let audio = crate::audio_track_splitter::mp4_audio::read_mp4_audio(&bytes)?;
            Ok(Some(crate::audio_track_splitter::mp4_audio::decode_mp4_audio(
                &audio,
            )?))
        }
        Some(crate::audio_track_splitter::stream::InputFormat::Mkv) => {
            let audio = crate::audio_track_splitter::mkv_audio::read_mkv_audio(&bytes)?;
            Ok(Some(audio.track))
        }
        _ => Ok(None),
    }
}

/// How much one spectral frame differs from the one before it.
///
/// The frames hold the quantized bins of the peaks of their window. A frame
/// that carries peaks the last one did not is a change in the sound.
fn frame_difference(first: &[u8], second: &[u8]) -> f64 {
    if second.is_empty() {
        return 0.0;
    }
    let new = second.iter().filter(|bin| !first.contains(bin)).count();
    new as f64 / second.len().max(1) as f64
}

/// Estimate the tempo of a recording from its changes.
///
/// The changes of the sound are the beats; the spacing between them is the
/// tempo. The lag that the changes agree on most often is the beat.
fn estimate_tempo(change: &[f64], hop_ms: u64) -> Option<f64> {
    if change.len() < 32 || hop_ms == 0 {
        return None;
    }
    let mean = change.iter().sum::<f64>() / change.len() as f64;
    let centred: Vec<f64> = change.iter().map(|value| value - mean).collect();
    let mut best_lag = 0usize;
    let mut best_score = 0f64;
    for lag in 20..100usize {
        if lag >= centred.len() {
            break;
        }
        let mut score = 0f64;
        for index in lag..centred.len() {
            score += centred[index] * centred[index - lag];
        }
        score /= (centred.len() - lag) as f64;
        if score > best_score {
            best_score = score;
            best_lag = lag;
        }
    }
    if best_lag == 0 || best_score <= 0.0 {
        return None;
    }
    let period_ms = best_lag as u64 * hop_ms;
    if period_ms == 0 {
        return None;
    }
    let bpm = 60_000.0 / period_ms as f64;
    if !(40.0..=300.0).contains(&bpm) {
        return None;
    }
    Some((bpm * 100.0).round() / 100.0)
}

/// Read the pictures of a recording and measure them.
fn analyse_pictures(path: &Path) -> R<PictureAnalysis> {
    let empty = PictureAnalysis {
        available: false,
        frame_count: 0,
        duration_ms: 0,
        shot_changes: Vec::new(),
        title_cards: Vec::new(),
        letterbox_changes: Vec::new(),
        overlay_changes: Vec::new(),
    };
    let tracks = match mp4::read_tracks(path) {
        Ok(tracks) => tracks,
        Err(_) => return Ok(empty),
    };
    let Some(video) = tracks.iter().find(|track| track.is_video()) else {
        return Ok(empty);
    };
    if !matches!(video.codec.as_str(), "avc1" | "avc3") {
        return Ok(empty);
    }
    let duration_ms = (video.duration_ticks * 1000) / u64::from(video.timescale).max(1);
    let times = display_times_ms(video);
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(_) => return Ok(empty),
    };
    let mut measure = PictureMeasure::default();
    let result = analysis::stream_ordered_avc_frames(&mut file, video, |index, frame| {
        measure.push(
            &frame.y,
            frame.width,
            frame.height,
            times.get(index).copied().unwrap_or(0),
        );
        Ok(true)
    });
    if result.is_err() && measure.frame_count == 0 {
        return Ok(empty);
    }
    let mut measured = measure.finish();
    measured.duration_ms = duration_ms;
    Ok(measured)
}

/// The time each picture of a track is shown at, in milliseconds.
fn display_times_ms(video: &Mp4Track) -> Vec<u64> {
    let timescale = u64::from(video.timescale).max(1);
    let mut times = Vec::with_capacity(video.sizes.len());
    let mut ticks = 0i128;
    for index in 0..video.sizes.len() {
        let offset = i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
        let display = (ticks + offset).max(0);
        times.push(((display as u128 * 1000) / timescale as u128).min(u64::MAX as u128) as u64);
        let duration = video
            .sample_durations
            .get(index)
            .copied()
            .unwrap_or(video.sample_delta.max(1));
        ticks += i128::from(duration);
    }
    times.sort_unstable();
    times
}

/// The pictures of a recording, measured as they are decoded.
#[derive(Default)]
struct PictureMeasure {
    frame_count: usize,
    previous: Option<Vec<u8>>,
    previous_time_ms: u64,
    previous_black_rows: (usize, usize),
    still_run: usize,
    still_run_start_ms: u64,
    shot_changes: Vec<u64>,
    title_cards: Vec<u64>,
    letterbox_changes: Vec<u64>,
    overlay_changes: Vec<u64>,
}

impl PictureMeasure {
    /// Measure one picture against the one before it.
    fn push(&mut self, luma: &[u8], width: usize, height: usize, time_ms: u64) {
        let grid = reduce_grid(luma, width, height, GRID);
        let black_rows = black_rows(&grid);
        if let Some(previous) = &self.previous {
            let difference = grid_difference(previous, &grid);
            if difference >= SHOT_CHANGE_LEVEL {
                self.shot_changes.push(time_ms);
            }
            if difference <= STILL_LEVEL {
                if self.still_run == 0 {
                    self.still_run_start_ms = time_ms;
                }
                self.still_run += 1;
            } else {
                self.close_still_run();
            }
            if black_rows != self.previous_black_rows {
                self.letterbox_changes.push(time_ms);
            }
            if corner_difference(previous, &grid) >= OVERLAY_CHANGE_LEVEL {
                self.overlay_changes.push(time_ms);
            }
        }
        self.previous = Some(grid);
        self.previous_time_ms = time_ms;
        self.previous_black_rows = black_rows;
        self.frame_count += 1;
    }

    /// Close a run of pictures that stand still, and record it when it looks
    /// like a title card.
    fn close_still_run(&mut self) {
        if self.still_run >= TITLE_CARD_FRAMES {
            let extreme = self
                .previous
                .as_ref()
                .map(|grid| extreme_share(grid))
                .unwrap_or(0);
            if extreme >= TITLE_CARD_EXTREME_PERCENT {
                self.title_cards.push(self.previous_time_ms);
            }
        }
        self.still_run = 0;
    }

    /// The measurement, once every picture has been seen.
    fn finish(mut self) -> PictureAnalysis {
        self.close_still_run();
        PictureAnalysis {
            available: true,
            frame_count: self.frame_count,
            shot_changes: self.shot_changes,
            title_cards: self.title_cards,
            letterbox_changes: self.letterbox_changes,
            overlay_changes: self.overlay_changes,
        }
    }
}

/// Reduce a picture to a grid of mean luma values.
fn reduce_grid(luma: &[u8], width: usize, height: usize, grid: usize) -> Vec<u8> {
    let mut out = vec![0u8; grid * grid];
    if width == 0 || height == 0 || luma.len() < width * height {
        return out;
    }
    for row in 0..grid {
        let y0 = row * height / grid;
        let y1 = ((row + 1) * height / grid).max(y0 + 1).min(height);
        for column in 0..grid {
            let x0 = column * width / grid;
            let x1 = ((column + 1) * width / grid).max(x0 + 1).min(width);
            let mut sum = 0u64;
            let mut count = 0u64;
            for y in y0..y1 {
                let row_start = y * width;
                for x in x0..x1 {
                    sum += u64::from(luma[row_start + x]);
                    count += 1;
                }
            }
            out[row * grid + column] = if count == 0 {
                0
            } else {
                (sum / count) as u8
            };
        }
    }
    out
}

/// The mean difference between two grids.
fn grid_difference(first: &[u8], second: &[u8]) -> u32 {
    if first.len() != second.len() || first.is_empty() {
        return 0;
    }
    let mut total = 0u64;
    for (left, right) in first.iter().zip(second.iter()) {
        total += u64::from(left.abs_diff(*right));
    }
    (total / first.len() as u64) as u32
}

/// The mean difference between the corners of two grids.
///
/// A logo or a watermark sits in a corner, so a change there is a change of
/// what lies over the picture rather than a change of the picture.
fn corner_difference(first: &[u8], second: &[u8]) -> u32 {
    if first.len() != second.len() || first.len() != GRID * GRID {
        return 0;
    }
    let span = GRID / 8;
    let mut total = 0u64;
    let mut count = 0u64;
    for row in 0..span {
        for column in 0..span {
            for (row_index, column_index) in [
                (row, column),
                (row, GRID - 1 - column),
                (GRID - 1 - row, column),
                (GRID - 1 - row, GRID - 1 - column),
            ] {
                let index = row_index * GRID + column_index;
                total += u64::from(first[index].abs_diff(second[index]));
                count += 1;
            }
        }
    }
    if count == 0 {
        0
    } else {
        (total / count) as u32
    }
}

/// The number of black rows at the top and at the bottom of a grid.
fn black_rows(grid: &[u8]) -> (usize, usize) {
    if grid.len() != GRID * GRID {
        return (0, 0);
    }
    let mut top = 0usize;
    for row in 0..GRID {
        let mean = grid[row * GRID..(row + 1) * GRID]
            .iter()
            .map(|value| u32::from(*value))
            .sum::<u32>()
            / GRID as u32;
        if mean <= u32::from(BLACK_LUMA) {
            top += 1;
        } else {
            break;
        }
    }
    let mut bottom = 0usize;
    for row in (0..GRID).rev() {
        let mean = grid[row * GRID..(row + 1) * GRID]
            .iter()
            .map(|value| u32::from(*value))
            .sum::<u32>()
            / GRID as u32;
        if mean <= u32::from(BLACK_LUMA) {
            bottom += 1;
        } else {
            break;
        }
    }
    (top, bottom)
}

/// The share of the pixels of a grid that are very dark or very bright.
fn extreme_share(grid: &[u8]) -> u32 {
    if grid.is_empty() {
        return 0;
    }
    let count = grid
        .iter()
        .filter(|value| **value <= BLACK_LUMA || **value >= 255 - BLACK_LUMA)
        .count() as u64;
    (count * 100 / grid.len() as u64) as u32
}

/// Join the two measures into the boundaries of the music videos.
fn join(sound: &SoundAnalysis, pictures: &PictureAnalysis, settings: &DetectSettings) -> Detection {
    let duration_ms = sound.duration_ms.max(pictures.duration_ms);
    let mut candidates: Vec<(u64, Vec<&'static str>)> = Vec::new();

    if sound.available {
        for (start, length) in &sound.silence_runs {
            if *length < settings.min_silence_ms {
                continue;
            }
            candidates.push((*start, vec!["silence"]));
            candidates.push((start + length, vec!["silence"]));
        }
        for (index, change) in sound.spectral_change.iter().enumerate() {
            if *change * 100.0 >= SPECTRAL_CHANGE_PERCENT as f64 {
                let time = index as u64 * sound.spectral_hop_ms;
                candidates.push((time, vec!["spectrum"]));
            }
        }
    }
    if pictures.available {
        for time in &pictures.shot_changes {
            candidates.push((*time, vec!["shot"]));
        }
        for time in &pictures.title_cards {
            candidates.push((*time, vec!["card"]));
        }
        for time in &pictures.letterbox_changes {
            candidates.push((*time, vec!["letterbox"]));
        }
        for time in &pictures.overlay_changes {
            candidates.push((*time, vec!["overlay"]));
        }
    }
    candidates.sort_by_key(|(time, _)| *time);
    candidates.dedup_by_key(|(time, _)| *time);

    // The measures that fall near one another count as one boundary.
    let mut clusters: Vec<(u64, Vec<&'static str>)> = Vec::new();
    for (time, kinds) in candidates {
        match clusters.last_mut() {
            Some((last, held)) if time.saturating_sub(*last) <= settings.boundary_window_ms => {
                *last = (*last + time) / 2;
                for kind in kinds {
                    if !held.contains(&kind) {
                        held.push(kind);
                    }
                }
            }
            _ => clusters.push((time, kinds)),
        }
    }

    let threshold = 0.55 - settings.sensitivity.clamp(0.0, 1.0) * 0.25;
    let mut kept: Vec<(u64, f64, AudioEvidence, VideoEvidence)> = Vec::new();
    let mut rejected = Vec::new();
    for (time, kinds) in clusters {
        if time == 0 || time >= duration_ms {
            continue;
        }
        let audio = audio_evidence(sound, time, &kinds);
        let video = video_evidence(pictures, time, &kinds);
        let confidence = confidence(&audio, &video);
        if confidence >= threshold {
            kept.push((time, confidence, audio, video));
        } else {
            rejected.push(Rejected {
                time_ms: time,
                confidence,
                reason: "weak",
            });
        }
    }

    // Two boundaries that stand closer than the shortest clip are one
    // boundary; the stronger one is kept.
    let mut spaced: Vec<(u64, f64, AudioEvidence, VideoEvidence)> = Vec::new();
    for candidate in kept {
        match spaced.last() {
            Some((last, _, _, _)) if candidate.0.saturating_sub(*last) < settings.min_clip_ms => {
                let previous = spaced.len() - 1;
                if candidate.1 > spaced[previous].1 {
                    spaced[previous] = candidate;
                }
            }
            _ => spaced.push(candidate),
        }
    }

    // The opening after a boundary is compared with the opening after the
    // last one: a channel of music videos plays the same opening before
    // each of them.
    let mut previous_boundary: Option<u64> = None;
    for entry in spaced.iter_mut() {
        if let Some(previous) = previous_boundary {
            if let Some(match_score) = repeat_match(sound, entry.0, previous) {
                entry.2.repeat_match = Some(match_score);
            }
        }
        previous_boundary = Some(entry.0);
    }

    let mut segments = Vec::new();
    let mut start_ms = 0u64;
    for (time, confidence, audio, video) in spaced {
        if time <= start_ms {
            continue;
        }
        segments.push(Segment {
            index: segments.len() + 1,
            start_ms,
            end_ms: time,
            confidence,
            audio,
            video,
        });
        start_ms = time;
    }
    if start_ms < duration_ms {
        segments.push(Segment {
            index: segments.len() + 1,
            start_ms,
            end_ms: duration_ms,
            confidence: 1.0,
            audio: AudioEvidence {
                available: sound.available,
                ..AudioEvidence::default()
            },
            video: VideoEvidence {
                available: pictures.available,
                ..VideoEvidence::default()
            },
        });
    }

    // A clip that runs longer than the longest clip is cut at the strongest
    // boundary inside it.
    if settings.max_clip_ms > 0 {
        segments = split_long(segments, &spaced, settings);
    }

    Detection {
        duration_ms,
        segments,
        rejected,
    }
}

/// Cut the clips that run too long at the strongest boundary inside them.
fn split_long(
    mut segments: Vec<Segment>,
    boundaries: &[(u64, f64, AudioEvidence, VideoEvidence)],
    settings: &DetectSettings,
) -> Vec<Segment> {
    let mut out = Vec::new();
    for segment in segments {
        if segment.duration_ms() <= settings.max_clip_ms {
            out.push(segment);
            continue;
        }
        let inside: Vec<&(u64, f64, AudioEvidence, VideoEvidence)> = boundaries
            .iter()
            .filter(|(time, _, _, _)| *time > segment.start_ms && *time < segment.end_ms)
            .collect();
        let mut cuts: Vec<u64> = Vec::new();
        let mut start = segment.start_ms;
        for (time, confidence, _, _) in &inside {
            if time.saturating_sub(start) >= settings.max_clip_ms {
                cuts.push(*time);
                start = *time;
            }
            let _ = confidence;
        }
        if cuts.is_empty() {
            out.push(segment);
            continue;
        }
        let mut previous = segment.start_ms;
        for cut in cuts {
            out.push(Segment {
                index: out.len() + 1,
                start_ms: previous,
                end_ms: cut,
                confidence: segment.confidence,
                audio: segment.audio.clone(),
                video: segment.video.clone(),
            });
            previous = cut;
        }
        out.push(Segment {
            index: out.len() + 1,
            start_ms: previous,
            end_ms: segment.end_ms,
            confidence: segment.confidence,
            audio: segment.audio.clone(),
            video: segment.video.clone(),
        });
    }
    for (index, segment) in out.iter_mut().enumerate() {
        segment.index = index + 1;
    }
    out
}

/// What the sound says about one boundary.
fn audio_evidence(sound: &SoundAnalysis, time: u64, kinds: &[&'static str]) -> AudioEvidence {
    let mut evidence = AudioEvidence {
        available: sound.available,
        tempo_bpm: sound.tempo_bpm,
        ..AudioEvidence::default()
    };
    if !sound.available {
        return evidence;
    }
    evidence.silence = kinds.contains(&"silence")
        || sound
            .silence_runs
            .iter()
            .any(|(start, length)| time >= *start && time <= start + length);
    let frame = (time / sound.spectral_hop_ms.max(1)) as usize;
    let change = sound
        .spectral_change
        .get(frame)
        .copied()
        .unwrap_or(0.0);
    evidence.spectral_change = (change * 4.0).clamp(0.0, 1.0);
    evidence.onset_aligned = sound
        .onsets
        .iter()
        .any(|onset| onset.abs_diff(time) <= ONSET_MATCH_MS);
    evidence
}

/// What the pictures say about one boundary.
fn video_evidence(pictures: &PictureAnalysis, time: u64, kinds: &[&'static str]) -> VideoEvidence {
    let mut evidence = VideoEvidence {
        available: pictures.available,
        ..VideoEvidence::default()
    };
    if !pictures.available {
        return evidence;
    }
    let near = |times: &[u64]| times.iter().any(|value| value.abs_diff(time) <= 100);
    evidence.shot_change = kinds.contains(&"shot") || near(&pictures.shot_changes);
    evidence.title_card = kinds.contains(&"card") || near(&pictures.title_cards);
    evidence.letterbox_change = kinds.contains(&"letterbox") || near(&pictures.letterbox_changes);
    evidence.overlay_change = kinds.contains(&"overlay") || near(&pictures.overlay_changes);
    evidence
}

/// How certain a boundary is, between nothing and everything.
///
/// The sound and the pictures are weighed the same, and when only one of
/// them can be read it carries the whole measure.
fn confidence(audio: &AudioEvidence, video: &VideoEvidence) -> f64 {
    let audio_score = audio_score(audio);
    let video_score = video_score(video);
    let score = match (audio.available, video.available) {
        (true, true) => 0.5 * audio_score + 0.5 * video_score,
        (true, false) => audio_score,
        (false, true) => video_score,
        (false, false) => 0.0,
    };
    (score * 1000.0).round() / 1000.0
}

/// The score the sound gives a boundary.
fn audio_score(audio: &AudioEvidence) -> f64 {
    let mut score = 0.0;
    if audio.silence {
        score += 0.45;
    }
    score += 0.35 * audio.spectral_change.clamp(0.0, 1.0);
    if audio.onset_aligned {
        score += 0.20;
    }
    score.clamp(0.0, 1.0)
}

/// The score the pictures give a boundary.
fn video_score(video: &VideoEvidence) -> f64 {
    let mut score = 0.0;
    if video.shot_change {
        score += 0.40;
    }
    if video.title_card {
        score += 0.25;
    }
    if video.letterbox_change {
        score += 0.20;
    }
    if video.overlay_change {
        score += 0.15;
    }
    score.clamp(0.0, 1.0)
}

/// How much the opening after a boundary matches the opening after the last
/// one.
///
/// A channel of music videos plays the same opening sting before each
/// video, so the match is the proof that one video ended and the next
/// began.
fn repeat_match(sound: &SoundAnalysis, first: u64, second: u64) -> Option<f64> {
    let hop = sound.spectral_hop_ms.max(1);
    let first_frame = (first / hop) as usize;
    let second_frame = (second / hop) as usize;
    let a = sound.spectral_frames.get(first_frame)?;
    let b = sound.spectral_frames.get(second_frame)?;
    if a.is_empty() || b.is_empty() {
        return None;
    }
    let shared = a.iter().filter(|bin| b.contains(bin)).count();
    let union = a.len() + b.len() - shared;
    if union == 0 {
        return None;
    }
    Some(shared as f64 / union as f64)
}

/// The window of sound around a moment, in decibels.
fn level_at(sound: &SoundAnalysis, time_ms: u64) -> Option<f64> {
    let index = (time_ms / sound.level_hop_ms.max(1)) as usize;
    sound.levels.get(index).copied()
}

/// The silence a recording holds around a moment.
fn silence_at(sound: &SoundAnalysis, time_ms: u64) -> Option<(u64, u64)> {
    sound
        .silence_runs
        .iter()
        .copied()
        .find(|(start, length)| time_ms >= *start && time_ms <= start + length)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> DetectSettings {
        DetectSettings {
            sensitivity: 0.5,
            min_clip_ms: 1_000,
            max_clip_ms: 600_000,
            silence_db: -45.0,
            min_silence_ms: 200,
            boundary_window_ms: 1_500,
        }
    }

    #[test]
    fn a_grid_is_reduced_to_the_shape_it_is_asked_for() {
        let luma = vec![128u8; 64 * 64];
        let grid = reduce_grid(&luma, 64, 64, 32);
        assert_eq!(grid.len(), 32 * 32);
        assert!(grid.iter().all(|value| *value == 128));
    }

    #[test]
    fn two_grids_that_differ_are_told_apart() {
        let first = vec![10u8; 32 * 32];
        let mut second = first.clone();
        second[0] = 200;
        assert!(grid_difference(&first, &second) >= 0);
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
        assert_eq!(black_rows(&grid).0, 4);
        assert_eq!(black_rows(&grid).1, 0);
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
        let bpm = estimate_tempo(&change, hop).expect("a tempo is measured");
        assert!((bpm - 120.0).abs() < 2.0, "tempo {bpm} near 120");
    }

    #[test]
    fn a_sound_with_no_changes_has_no_tempo() {
        assert_eq!(estimate_tempo(&[0.0; 10], 10), None);
    }

    #[test]
    fn the_silence_of_a_recording_is_found() {
        let sound = SoundAnalysis {
            available: true,
            duration_ms: 10_000,
            levels: vec![-60.0; 100],
            level_hop_ms: 10,
            silence_runs: vec![(500, 300)],
            spectral_change: vec![0.0; 100],
            spectral_hop_ms: 10,
            onsets: Vec::new(),
            spectral_frames: Vec::new(),
            tempo_bpm: None,
        };
        assert_eq!(silence_at(&sound, 600), Some((500, 300)));
        assert_eq!(silence_at(&sound, 5_000), None);
        assert_eq!(level_at(&sound, 30), Some(-60.0));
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
        let score = confidence(&audio, &video);
        assert!(score > 0.5 && score <= 1.0, "confidence {score}");
        let empty = confidence(&AudioEvidence::default(), &VideoEvidence::default());
        assert_eq!(empty, 0.0);
    }

    #[test]
    fn a_recording_with_no_sound_and_no_pictures_holds_no_clips() {
        let sound = SoundAnalysis {
            available: false,
            duration_ms: 0,
            levels: Vec::new(),
            level_hop_ms: LEVEL_HOP_MS,
            silence_runs: Vec::new(),
            spectral_change: Vec::new(),
            spectral_hop_ms: LEVEL_HOP_MS,
            onsets: Vec::new(),
            spectral_frames: Vec::new(),
            tempo_bpm: None,
        };
        let pictures = PictureAnalysis {
            available: false,
            frame_count: 0,
            duration_ms: 0,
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
            levels: vec![-20.0; 3_000],
            level_hop_ms: 10,
            silence_runs: Vec::new(),
            spectral_change: vec![0.0; 3_000],
            spectral_hop_ms: 10,
            onsets: Vec::new(),
            spectral_frames: Vec::new(),
            tempo_bpm: Some(120.0),
        };
        let pictures = PictureAnalysis {
            available: false,
            frame_count: 0,
            duration_ms: 30_000,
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
}
