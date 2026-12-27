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

use std::fs::File;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::audio_track_splitter::audio_codecs::PcmTrack;
use crate::content_match::{MatchSettings, Sound};
use super::R;
use crate::media_pipeline::analysis;
use crate::media_pipeline::mp4::{self, Mp4Track};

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
            max_clip_ms: 600_000,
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
/// The same recording measured with the same settings always measures the
/// same way.
pub fn detect(path: &Path, settings: &DetectSettings) -> R<Detection> {
    let bytes = std::fs::read(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    let sound = analyse_sound(&bytes, path, settings);
    let pictures = analyse_pictures(path, settings)?;
    Ok(join(&sound, &pictures, settings))
}

// ---------------------------------------------------------------------------
// The sound
// ---------------------------------------------------------------------------

/// What the recording sounds like.
#[derive(Clone, Debug, Default)]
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

/// Read the sound of a recording.
///
/// The sound is read as PCM: the recording's own audio track is decoded, or
/// the whole file is read as one block of samples when the container does
/// not say what it holds.
fn analyse_sound(bytes: &[u8], path: &Path, settings: &DetectSettings) -> SoundAnalysis {
    let mut analysis = SoundAnalysis {
        level_hop_ms: settings.level_hop_ms.max(1),
        // The spectrum is measured once every `frame_hop_ms`, so the times
        // of the changes are counted in that same span.
        spectral_hop_ms: settings.frame_hop_ms.max(1),
        ..SoundAnalysis::default()
    };
    let Some(track) = read_sound(bytes, path) else {
        return analysis;
    };
    if track.samples.is_empty() {
        return analysis;
    }
    analysis.available = true;
    let rate = u64::from(track.sample_rate.max(1));
    let channels = track.channels.max(1);
    analysis.duration_ms = track.frames() as u64 * 1000 / rate;

    // The window and the hop are measured in milliseconds, so they are
    // turned into the number of frames they cover before the sound is
    // walked. The samples of a track are interleaved, so a frame of the
    // track is as many samples as it has channels.
    let window_frames = ((settings.level_window_ms.max(1) as u64 * rate) / 1000).max(1) as usize;
    let hop_frames = ((settings.level_hop_ms.max(1) as u64 * rate) / 1000).max(1) as usize;
    let window = window_frames * channels;
    let step = hop_frames * channels;
    let mut levels = Vec::new();
    let mut index = 0usize;
    while index < track.samples.len() {
        let end = (index + window).min(track.samples.len());
        let mut sum = 0.0f64;
        for sample in &track.samples[index..end] {
            sum += f64::from(*sample) * f64::from(*sample);
        }
        let rms = (sum / (end - index).max(1) as f64).sqrt();
        let db = if rms > 0.0 { 20.0 * rms.log10() } else { -120.0 };
        levels.push(db.max(-120.0));
        index += step;
    }
    analysis.levels = levels;

    let mut runs: Vec<(u64, u64)> = Vec::new();
    let mut run_start: Option<usize> = None;
    for (index, &level) in analysis.levels.iter().enumerate() {
        if level <= settings.silence_db {
            if run_start.is_none() {
                run_start = Some(index);
            }
        } else if let Some(start) = run_start.take() {
            let start_ms = start as u64 * analysis.level_hop_ms;
            let end_ms = index as u64 * analysis.level_hop_ms;
            runs.push((start_ms, end_ms.saturating_sub(start_ms)));
        }
    }
    if let Some(start) = run_start {
        let start_ms = start as u64 * analysis.level_hop_ms;
        let end_ms = analysis.levels.len() as u64 * analysis.level_hop_ms;
        runs.push((start_ms, end_ms.saturating_sub(start_ms)));
    }
    analysis.silence_runs = runs;

    // The spectrum is measured on one channel: the samples of a track are
    // interleaved, and a spectrum taken over interleaved samples reads
    // every pitch an octave too low.
    let mono = if channels <= 1 {
        track.samples.clone()
    } else {
        track
            .samples
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    };
    let sound = Sound {
        samples: mono,
        sample_rate: track.sample_rate,
    };
    let match_settings = MatchSettings {
        fft_size: settings.fft_size.max(16),
        // The matcher steps its spectral frames by samples, so the span of
        // a frame in milliseconds is turned into the samples it covers.
        frame_hop: ((settings.frame_hop_ms.max(1) as u64 * rate) / 1000).max(1) as u32,
        peak_floor_percent: settings.peak_floor_percent,
        peaks_per_frame: settings.peaks_per_frame.max(1),
        peak_tolerance: settings.peak_tolerance,
        ..MatchSettings::default()
    };
    let frames = crate::content_match::spectral_peaks(&sound, &match_settings);
    analysis.spectral_frames = frames.clone();
    let tolerance = settings.peak_tolerance.min(u32::from(u8::MAX)) as u8;
    let mut changes = Vec::new();
    for index in 1..frames.len() {
        let previous = &frames[index - 1];
        let current = &frames[index];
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
        let change = if union == 0 {
            0.0
        } else {
            1.0 - matched as f64 / union as f64
        };
        changes.push(change * 100.0);
    }
    analysis.spectral_change = changes;

    let mut onsets = Vec::new();
    for (index, &change) in analysis.spectral_change.iter().enumerate() {
        if change >= settings.spectral_change_percent as f64 {
            onsets.push(index as u64 * analysis.spectral_hop_ms);
        }
    }
    analysis.onsets = onsets;

    analysis.tempo_bpm = estimate_tempo(
        &analysis.spectral_change,
        analysis.spectral_hop_ms,
        settings.tempo_min_bpm,
        settings.tempo_max_bpm,
    );
    analysis
}

/// Read the sound of a recording as PCM.
///
/// The recording's own audio track is decoded when the container names one.
/// A recording that carries no sound, or a sound this product cannot read,
/// is reported as carrying none rather than as an error.
fn read_sound(bytes: &[u8], path: &Path) -> Option<PcmTrack> {
    let format = crate::audio_track_splitter::stream::detect_format(bytes)?;
    crate::audio_track_splitter::stream::decode_input(format, bytes, path).ok()
}

/// The tempo of a recording, from the spacing of its changes.
///
/// The changes are the places where the spectrum moves. Every spacing
/// between two of them is a candidate for the beat, and the candidate that
/// the most changes agree on is the tempo.
fn estimate_tempo(
    changes: &[f64],
    hop_ms: u64,
    min_bpm: f64,
    max_bpm: f64,
) -> Option<f64> {
    let hop_ms = hop_ms.max(1);
    let mut positions: Vec<u64> = Vec::new();
    for (index, &change) in changes.iter().enumerate() {
        if change > 0.0 {
            positions.push(index as u64 * hop_ms);
        }
    }
    if positions.len() < 4 {
        return None;
    }
    let mut best: Option<(usize, f64)> = None;
    for first in 0..positions.len() {
        for second in first + 1..positions.len() {
            let period = positions[second] - positions[first];
            if period == 0 {
                continue;
            }
            let bpm = 60_000.0 / period as f64;
            if bpm < min_bpm || bpm > max_bpm {
                continue;
            }
            let tolerance = (period / 10).max(hop_ms);
            let count = positions
                .iter()
                .filter(|position| {
                    let target = **position + period;
                    positions
                        .iter()
                        .any(|other| other.abs_diff(target) <= tolerance)
                })
                .count();
            if best.map(|(best_count, _)| count > best_count).unwrap_or(true) {
                best = Some((count, bpm));
            }
        }
    }
    let (count, bpm) = best?;
    if count * 2 < positions.len() {
        return None;
    }
    Some(bpm)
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
    shot_changes: Vec<u64>,
    title_cards: Vec<u64>,
    letterbox_changes: Vec<u64>,
    overlay_changes: Vec<u64>,
}

/// Read the pictures of a recording.
///
/// Every picture is reduced to a grid of luma, and the grid is compared with
/// the one before it. A big change is a shot change, a long run of still
/// pictures is a title card, a change in the dark rows at the top or the
/// bottom is a change of letterbox, and a change in the corners is a change
/// of overlay.
fn analyse_pictures(path: &Path, settings: &DetectSettings) -> R<PictureAnalysis> {
    let tracks = mp4::read_tracks(path)?;
    let Some(video) = tracks.iter().find(|track| track.is_video()) else {
        return Ok(PictureAnalysis::default());
    };
    let times = display_times_ms(video);
    let mut analysis = PictureAnalysis {
        available: true,
        duration_ms: times.last().copied().unwrap_or(0),
        ..PictureAnalysis::default()
    };
    let grid = settings.grid_size.max(2) as usize;
    let mut measure = PictureMeasure::new(settings);
    let mut file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    analysis::stream_ordered_avc_frames(&mut file, video, |index, frame| {
        let picture = analysis::gray_plane(&frame.y, frame.width, frame.height, grid, grid);
        let time_ms = times.get(index).copied().unwrap_or(0);
        measure.push(&picture, time_ms);
        Ok(true)
    })?;
    analysis.frame_count = measure.frames;
    let measure = measure.finish();
    analysis.shot_changes = measure.shot_changes;
    analysis.title_cards = measure.title_cards;
    analysis.letterbox_changes = measure.letterbox_changes;
    analysis.overlay_changes = measure.overlay_changes;
    Ok(analysis)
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
    still_run: u64,
    frames: u64,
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
            still_run: 0,
            frames: 0,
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
        let Some(previous) = self.previous.as_ref() else {
            self.previous = Some(picture.to_vec());
            return;
        };
        let difference = grid_difference(previous, picture);
        let corner = corner_difference(previous, picture);
        let (top_black, bottom_black) = black_rows(picture, self.black_luma);
        let (prev_top, prev_bottom) = black_rows(previous, self.black_luma);
        if top_black != prev_top || bottom_black != prev_bottom {
            self.letterbox_changes.push(pts_ms);
        }
        if corner >= self.overlay_change_level {
            self.overlay_changes.push(pts_ms);
        }
        if difference >= self.shot_change_level {
            self.shot_changes.push(pts_ms);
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
        self.previous = Some(picture.to_vec());
    }

    /// The measures the pictures gave.
    fn finish(self) -> PictureMeasure {
        self
    }
}

/// The mean luma movement between two pictures.
fn grid_difference(first: &[u8], second: &[u8]) -> u32 {
    if first.len() != second.len() || first.is_empty() {
        return 0;
    }
    let mut sum = 0u32;
    for (a, b) in first.iter().zip(second.iter()) {
        sum += u32::from(a.abs_diff(*b));
    }
    sum / first.len() as u32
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
    let band = grid / 8;
    let mut sum = 0u32;
    let mut count = 0u32;
    for row in 0..band {
        for column in 0..grid {
            for index in [row * grid + column, row * grid + (grid - 1 - column)] {
                sum += u32::from(first[index].abs_diff(second[index]));
                count += 1;
            }
        }
    }
    for row in (grid - band)..grid {
        for column in 0..grid {
            for index in [row * grid + column, row * grid + (grid - 1 - column)] {
                sum += u32::from(first[index].abs_diff(second[index]));
                count += 1;
            }
        }
    }
    if count == 0 {
        0
    } else {
        sum / count
    }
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
    let mut top = 0u32;
    while top < size as u32 && u32::from(grid[top as usize * size]) <= black_luma {
        top += 1;
    }
    let mut bottom = 0u32;
    while bottom < size as u32 && u32::from(grid[(size - 1 - bottom as usize) * size]) <= black_luma {
        bottom += 1;
    }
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
    let mut candidates: Vec<u64> = Vec::new();
    let push = |time: u64, candidates: &mut Vec<u64>| {
        if !candidates.iter().any(|other| time.abs_diff(*other) <= settings.boundary_window_ms) {
            candidates.push(time);
        }
    };
    for (start, duration) in &sound.silence_runs {
        if *duration >= settings.min_silence_ms {
            push(start + duration / 2, &mut candidates);
        }
    }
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
    candidates.sort_unstable();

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
    evidence.silence = silence_at(sound, time_ms, settings.silence_db).is_some();
    let index = (time_ms / sound.spectral_hop_ms.max(1)) as usize;
    if index > 0 && index <= sound.spectral_change.len() {
        evidence.spectral_change = (sound.spectral_change[index - 1] / 100.0).clamp(0.0, 1.0);
    }
    evidence.onset_aligned = sound
        .onsets
        .iter()
        .any(|onset| onset.abs_diff(time_ms) <= settings.onset_match_ms);
    evidence.repeat_match = repeat_match(sound, time_ms, settings);
    evidence
}

/// How much the opening after a boundary matches the opening after the last
/// one.
///
/// One music video's opening is often the last one's ending repeated, so a
/// match here is a strong sign that a new video has started.
fn repeat_match(sound: &SoundAnalysis, time_ms: u64, settings: &DetectSettings) -> Option<f64> {
    let hop = sound.level_hop_ms.max(1);
    let window = (settings.level_window_ms.max(1) * 10) as usize;
    let start = (time_ms / hop) as usize;
    if start >= sound.levels.len() {
        return None;
    }
    let end = (start + window).min(sound.levels.len());
    let first = &sound.levels[start..end];
    if first.len() < window / 2 {
        return None;
    }
    let mut best = 0.0f64;
    let mut offset = start.saturating_sub(window);
    while offset < start {
        let other_end = (offset + window).min(sound.levels.len());
        let other = &sound.levels[offset..other_end];
        if other.len() < window / 2 {
            offset += hop as usize;
            continue;
        }
        let mut sum = 0.0f64;
        let count = first.len().min(other.len());
        for index in 0..count {
            sum += (first[index] - other[index]).abs();
        }
        let difference = sum / count as f64;
        let match_score = (1.0 - difference / 60.0).clamp(0.0, 1.0);
        if match_score > best {
            best = match_score;
        }
        offset += hop as usize;
    }
    if best > 0.0 {
        Some(best)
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
        times
            .iter()
            .any(|time| time.abs_diff(time_ms) <= window_ms)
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

/// The level of the sound at a moment.
fn level_at(sound: &SoundAnalysis, time_ms: u64) -> Option<f64> {
    let hop = sound.level_hop_ms.max(1);
    let index = (time_ms / hop) as usize;
    sound.levels.get(index).copied()
}

/// The silence that covers a moment, if one does.
fn silence_at(sound: &SoundAnalysis, time_ms: u64, silence_db: f64) -> Option<(u64, u64)> {
    sound
        .silence_runs
        .iter()
        .find(|(start, duration)| {
            time_ms >= *start && time_ms < start.saturating_add(*duration)
        })
        .copied()
        .or_else(|| {
            let level = level_at(sound, time_ms)?;
            if level <= silence_db {
                Some((time_ms, 0))
            } else {
                None
            }
        })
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
        assert_eq!(defaults.max_clip_ms, 600_000);
        assert_eq!(defaults.silence_db, -45.0);
        assert_eq!(defaults.min_silence_ms, 400);
        assert_eq!(defaults.boundary_window_ms, 1_500);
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
    fn a_sound_with_no_changes_has_no_tempo() {
        assert_eq!(estimate_tempo(&[0.0; 10], 10, 60.0, 180.0), None);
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
        assert_eq!(silence_at(&sound, 600, -45.0), Some((500, 300)));
        assert_eq!(silence_at(&sound, 5_000, -45.0), None);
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
            levels: Vec::new(),
            level_hop_ms: 10,
            silence_runs: Vec::new(),
            spectral_change: Vec::new(),
            spectral_hop_ms: 10,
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

    #[test]
    fn the_settings_travel_as_json_without_a_field_left_out() {
        let json = serde_json::to_string(&DetectSettings::default()).expect("settings as json");
        let read: DetectSettings = serde_json::from_str(&json).expect("settings from json");
        assert_eq!(read, DetectSettings::default());
    }
}
