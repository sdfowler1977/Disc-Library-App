//! Pure Rust automatic scene-change detection, chapter marker generation and
//! black-frame & silence-gap trimming for legacy captures.
//!
//! The deterministic pass runs in full with AI switched off. Shot boundaries
//! are measured from the pictures themselves: a luma histogram distance and a
//! changed-block share are computed for every picture pair, runs of elevated
//! pairs are confirmed against the pictures on both sides of them, and every
//! bound is a whole number the product owns. Black runs and silent audio runs
//! split chapters the way legacy tape and disc captures separate their
//! programmes: a black gap long enough to be a separator opens the chapter
//! that follows it, and a silence gap does the same through the audio track.
//! The head and the tail of a recording that sit in black are trimmed, and so
//! is a silent head.
//!
//! A peer may name the chapters. The peer never gates the chapter list and
//! never issues a command: it only adds names to the starts the measurement
//! put in force, and when no peer can answer the measurement stands and says
//! so. The peer layer is provider-agnostic: the chaptering asks the configured
//! peers for the capabilities it needs and never names a peer, a model or a
//! company.
//!
//! The command line entry is `--scene-chapters <source>`; it decodes the
//! pictures and the audio of a source with the in-process pipeline, builds the
//! chapter list and exports it as one JSON object that also carries the plain
//! chapter list.

use crate::ai_providers;
use crate::autopilot::{Advisor, AiRouter, DecisionSource, Receipt, VerifiedProposal};
use crate::disc::R;
use crate::media_pipeline::ac3::{decode_ac3, DecodedAc3Frame};
use crate::media_pipeline::mpeg2::Mpeg2Reader;
use crate::media_pipeline::ps::{EsKind, PsDemuxer};
use crate::media_pipeline::source::{self, SourceKind};
use crate::scene_qc::{Picture, Run};
use serde_json::{json, Value};
use std::io::Read;
use std::path::{Path, PathBuf};

/// Every bound the chaptering runs on. Each one is a whole number the product
/// owns; none of them names a peer, a model or a company.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChapterSettings {
    /// The luma bands the shot metric counts over.
    pub histogram_bins: u32,
    /// The pixel block the change metric counts over.
    pub block_step: u32,
    /// The block-mean luma shift at which one block counts as changed.
    pub block_change_level: u8,
    /// The luma histogram distance at which a picture pair is a tonal change.
    pub cut_distance_percent: u32,
    /// The share of changed blocks at which a picture pair counts as a change.
    pub cut_change_percent: u32,
    /// The share of changed blocks at which a picture pair dominates its run.
    pub cut_dominant_percent: u32,
    /// The luma histogram distance at which a slow pair still counts as a
    /// gradual change.
    pub fade_distance_percent: u32,
    /// The picture pairs in a row that make a gradual transition.
    pub fade_min_frames: u32,
    /// The total luma shift a gradual transition must carry to be one.
    pub fade_total_level: u8,
    /// The pictures on each side of a candidate boundary that confirm it.
    pub window: u32,
    /// The pictures two kept boundaries must stand apart.
    pub cut_gap_frames: u32,
    /// The luma mean at or below which a picture counts as black.
    pub black_luma: u8,
    /// The luma spread a black picture is allowed to keep.
    pub black_spread: u8,
    /// The colour deviation a black picture is allowed to keep.
    pub black_chroma: u8,
    /// The black pictures in a row that separate two chapters.
    pub black_min_frames: u32,
    /// The audio energy at or below which one frame counts as silent.
    pub silence_level: u32,
    /// The silent audio frames in a row that separate two chapters. One
    /// decoded frame holds 256 samples at 48 kHz, so 188 frames are a second.
    pub silence_min_frames: u32,
    /// The pictures two chapters must stand apart.
    pub min_chapter_frames: u32,
    /// Whether black gaps inside the recording are trimmed as well as splitting
    /// chapters. The head and the tail are trimmed either way.
    pub trim_interior_black: bool,
}

impl Default for ChapterSettings {
    fn default() -> Self {
        Self {
            histogram_bins: 32,
            block_step: 8,
            block_change_level: 12,
            cut_distance_percent: 55,
            cut_change_percent: 30,
            cut_dominant_percent: 70,
            fade_distance_percent: 12,
            fade_min_frames: 3,
            fade_total_level: 24,
            window: 4,
            cut_gap_frames: 4,
            black_luma: 24,
            black_spread: 12,
            black_chroma: 12,
            black_min_frames: 12,
            silence_level: 1_000,
            silence_min_frames: 188,
            min_chapter_frames: 60,
            trim_interior_black: false,
        }
    }
}

/// The picture rate of a recording, as a whole-number ratio. The chapter list
/// counts pictures; the rate turns those counts into milliseconds and ties
/// audio gaps to picture positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timing {
    /// Frames in a second, numerator of the rate.
    pub frame_rate_num: u32,
    /// Seconds per frame, denominator of the rate.
    pub frame_rate_den: u32,
}

impl Default for Timing {
    fn default() -> Self {
        Self {
            frame_rate_num: 25,
            frame_rate_den: 1,
        }
    }
}

/// The moment a measured boundary was taken at, and how it was measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Boundary {
    /// The first picture of the chapter that follows the boundary.
    pub frame: u32,
    /// How the boundary was measured.
    pub kind: BoundaryKind,
}

/// Why a chapter starts where it does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryKind {
    /// The first chapter of the recording.
    Start,
    /// A picture pair whose tonal distribution or block content jumps.
    Cut,
    /// A run of picture pairs whose luma drifts gradually from one scene to
    /// the next.
    Fade,
    /// The first picture after a black gap long enough to separate chapters.
    Black,
    /// The first picture after a silent audio gap long enough to separate
    /// chapters.
    Silence,
}

impl BoundaryKind {
    /// The plain name of the kind.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Cut => "cut",
            Self::Fade => "fade",
            Self::Black => "black",
            Self::Silence => "silence",
        }
    }
}

/// One chapter of the recording.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chapter {
    /// The first picture of the chapter.
    pub start: u32,
    /// The first picture after the chapter, or the end of the recording.
    pub end: u32,
    /// Why the chapter starts where it does.
    pub kind: BoundaryKind,
    /// The name a peer gave the chapter, when one did.
    pub title: Option<String>,
}

/// A range of the recording the product marks for trimming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrimMark {
    /// The first picture or audio frame of the range.
    pub first: u32,
    /// How many pictures or audio frames the range holds.
    pub frames: u32,
    /// What the range sits in.
    pub reason: TrimReason,
}

/// What a trim range sits in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrimReason {
    /// A black run at the head or the tail of the recording.
    Black,
    /// A silent run at the head or the tail of the recording.
    Silence,
}

impl TrimReason {
    /// The plain name of the reason.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Black => "black",
            Self::Silence => "silence",
        }
    }
}

/// What the audio track of a source measured, before the chapter list is
/// built. An empty `levels` with a note means no audio was decoded; the
/// chapter list then stands on the pictures alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioReading {
    /// The energy of every decoded audio frame, in pico-energy units. Silence
    /// is exactly zero; a frame that carries sound measures far above it.
    pub levels: Vec<u32>,
    /// Why no audio was decoded, when there is none.
    pub note: Option<String>,
}

/// The audio part of a built chapter list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioSummary {
    /// Whether an audio track was decoded.
    pub available: bool,
    /// How many audio frames were decoded.
    pub frames: u32,
    /// The silent runs that separate chapters, counted in audio frames.
    pub gaps: Vec<Run>,
    /// Why no audio was decoded, when there is none.
    pub note: Option<String>,
}

/// The complete chapter list of one recording.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chapters {
    /// How many pictures the recording holds.
    pub frames: u32,
    /// The picture rate the times are computed at.
    pub timing: Timing,
    /// The chapters, in order, covering the recording after the trims.
    pub chapters: Vec<Chapter>,
    /// The ranges marked for trimming.
    pub trims: Vec<TrimMark>,
    /// The measured boundaries that survived the gaps, the trims and the
    /// duplicates. The chapters may merge two of them into one chapter.
    pub boundaries: Vec<Boundary>,
    /// What the audio track measured.
    pub audio: AudioSummary,
}

impl Chapters {
    /// The chapter list as one typed document.
    pub fn to_value(&self) -> Value {
        json!({
            "frames": self.frames,
            "frame_rate": [self.timing.frame_rate_num, self.timing.frame_rate_den],
            "chapters": self.chapters.iter().map(|c| json!({
                "start": c.start,
                "end": c.end,
                "start_ms": self.milliseconds(c.start),
                "end_ms": self.milliseconds(c.end),
                "kind": c.kind.name(),
                "title": c.title,
            })).collect::<Vec<_>>(),
            "trims": self.trims.iter().map(|t| json!({
                "first": t.first,
                "frames": t.frames,
                "reason": t.reason.name(),
            })).collect::<Vec<_>>(),
            "boundaries": self.boundaries.iter().map(|b| json!({
                "frame": b.frame,
                "kind": b.kind.name(),
            })).collect::<Vec<_>>(),
            "audio": json!({
                "available": self.audio.available,
                "frames": self.audio.frames,
                "gaps": self.audio.gaps.iter().map(|g| json!({"first": g.first, "frames": g.frames})).collect::<Vec<_>>(),
                "note": self.audio.note,
            }),
        })
    }

    /// The clean chapter list, one line per chapter.
    pub fn text_lines(&self) -> Vec<String> {
        self.chapters
            .iter()
            .enumerate()
            .map(|(index, chapter)| {
                format!(
                    "{:2}. {} - {}  {}",
                    index + 1,
                    self.stamp(chapter.start),
                    self.stamp(chapter.end),
                    chapter.title.as_deref().unwrap_or("Untitled"),
                )
            })
            .collect()
    }

    /// One picture position in milliseconds.
    fn milliseconds(&self, frame: u32) -> u64 {
        let num = u64::from(self.timing.frame_rate_num.max(1));
        let den = u64::from(self.timing.frame_rate_den.max(1));
        u64::from(frame) * 1000 * den / num
    }

    /// One picture position as a clock reading.
    fn stamp(&self, frame: u32) -> String {
        let milliseconds = self.milliseconds(frame);
        format!(
            "{:02}:{:02}:{:02}.{:03}",
            milliseconds / 3_600_000,
            (milliseconds / 60_000) % 60,
            (milliseconds / 1000) % 60,
            milliseconds % 1000,
        )
    }
}

/// A rounded integer division.
fn round_div(value: u64, count: u64) -> u32 {
    if count == 0 {
        return 0;
    }
    ((value * 2 + count) / (count * 2)) as u32
}

/// The luma histogram of a picture over `bins` equal bands.
pub fn histogram(picture: &Picture, bins: u32) -> Vec<u32> {
    let bins = bins.clamp(2, 256) as usize;
    let mut counts = vec![0u32; bins];
    for &value in &picture.luma {
        let band = (value as usize) * bins / 256;
        counts[band.min(bins - 1)] += 1;
    }
    counts
}

/// The distance between two luma histograms, as a whole percent. Two
/// identical histograms sit at zero; two that share no band sit at one
/// hundred. An empty histogram carries no evidence and measures zero.
pub fn histogram_distance(first: &[u32], second: &[u32]) -> u32 {
    let total_first: u64 = first.iter().map(|&v| u64::from(v)).sum();
    let total_second: u64 = second.iter().map(|&v| u64::from(v)).sum();
    if total_first == 0 || total_second == 0 {
        return 0;
    }
    let shared: u64 = first
        .iter()
        .zip(second)
        .map(|(&a, &b)| u64::from(a.min(b)))
        .sum();
    let ceiling = total_first.max(total_second);
    round_div((ceiling - shared.min(ceiling)) * 100, ceiling)
}

/// The mean luma of a picture, rounded.
pub fn mean_luma(picture: &Picture) -> u32 {
    let sum: u64 = picture.luma.iter().map(|&v| u64::from(v)).sum();
    round_div(sum, picture.luma.len() as u64)
}

/// The mean luma of every block on a fixed grid.
pub fn block_means(picture: &Picture, step: u32) -> Vec<u32> {
    let step = step.clamp(2, 64) as usize;
    let width = picture.width as usize;
    let height = picture.height as usize;
    let mut means = Vec::new();
    let mut row = 0usize;
    while row < height {
        let mut column = 0usize;
        while column < width {
            let mut sum = 0u64;
            let mut count = 0u64;
            for y in row..(row + step).min(height) {
                for x in column..(column + step).min(width) {
                    sum += u64::from(picture.luma[y * width + x]);
                    count += 1;
                }
            }
            means.push(round_div(sum, count));
            column += step;
        }
        row += step;
    }
    means
}

/// The share of blocks whose mean luma moved by at least `level`, as a whole
/// percent.
pub fn changed_block_percent(first: &[u32], second: &[u32], level: u32) -> u32 {
    let mut changed = 0u32;
    let mut total = 0u32;
    for pair in first.iter().zip(second) {
        total += 1;
        if pair.0.abs_diff(*pair.1) >= level {
            changed += 1;
        }
    }
    if total == 0 {
        0
    } else {
        round_div(u64::from(changed) * 100, u64::from(total))
    }
}

/// Whether a picture is black: low mean, little spread, neutral colour.
pub fn is_black_picture(picture: &Picture, settings: &ChapterSettings) -> bool {
    let mut floor = u8::MAX;
    let mut ceiling = 0u8;
    for &value in &picture.luma {
        floor = floor.min(value);
        ceiling = ceiling.max(value);
    }
    if mean_luma(picture) > u32::from(settings.black_luma)
        || u32::from(ceiling) - u32::from(floor) > u32::from(settings.black_spread)
    {
        return false;
    }
    let du: u64 = picture
        .cb
        .iter()
        .map(|&v| u64::from(v).abs_diff(128))
        .sum();
    let dv: u64 = picture
        .cr
        .iter()
        .map(|&v| u64::from(v).abs_diff(128))
        .sum();
    let deviation = round_div(du + dv, (picture.cb.len() + picture.cr.len()) as u64);
    deviation <= u32::from(settings.black_chroma)
}

/// The maximal runs of black pictures, as index ranges.
pub fn black_runs_of(pictures: &[Picture], settings: &ChapterSettings) -> Vec<Run> {
    runs_of(pictures.iter().map(|picture| is_black_picture(picture, settings)))
}

/// Group consecutive observations on the caller's clock (picture, audio or time bin).
pub(crate) fn runs_of(flags: impl Iterator<Item = bool>) -> Vec<Run> {
    let mut runs = Vec::new();
    let mut start: Option<u32> = None;
    let mut len = 0;
    for (index, flag) in flags.enumerate() {
        len = index as u32 + 1;
        if flag {
            if start.is_none() {
                start = Some(index as u32);
            }
        } else if let Some(first) = start.take() {
            runs.push(Run {
                first,
                frames: index as u32 - first,
            });
        }
    }
    if let Some(first) = start {
        runs.push(Run {
            first,
            frames: len - first,
        });
    }
    runs
}

/// The mean of the per-pair changed-block shares over a range of pair
/// indices, as a whole percent.
fn mean_change_percent(changes: &[u32], first: usize, last: usize) -> u32 {
    if first >= last {
        return 0;
    }
    let sum: u64 = changes[first..last].iter().map(|&v| u64::from(v)).sum();
    round_div(sum, (last - first) as u64)
}

/// One run of picture pairs that each look like a scene change.
struct ElevatedRun {
    /// The first pair index of the run.
    first: usize,
    /// The last pair index of the run.
    last: usize,
}

impl ElevatedRun {
    /// The first picture after the run.
    fn boundary_frame(&self) -> u32 {
        (self.last + 1) as u32
    }

    /// Whether the run drifts gradually: at least `fade_min_frames` pairs, a
    /// total luma shift of at least `fade_total_level`, and no single pair
    /// carrying more than half of that shift.
    fn gradual(&self, means: &[u32], settings: &ChapterSettings) -> bool {
        let pairs = self.last - self.first + 1;
        if (pairs as u32) < settings.fade_min_frames {
            return false;
        }
        let start = self.first as usize;
        let end = (self.last + 1) as usize;
        let total = i64::from(means[end]).saturating_sub(i64::from(means[start])).abs();
        if total.unsigned_abs() < u64::from(settings.fade_total_level) {
            return false;
        }
        let mut sharpest = 0i64;
        for index in start..end {
            let step =
                i64::from(means[index + 1]).saturating_sub(i64::from(means[index])).abs();
            sharpest = sharpest.max(step);
        }
        2 * sharpest <= total
    }

    /// The kind the boundary takes.
    fn kind(&self, means: &[u32], settings: &ChapterSettings) -> BoundaryKind {
        if self.gradual(means, settings) {
            BoundaryKind::Fade
        } else {
            BoundaryKind::Cut
        }
    }
}

/// The shot boundaries of a sequence of pictures.
///
/// Every picture pair is measured twice: the luma histogram distance and the
/// share of blocks whose mean luma moved. A pair that jumps tonally, or that
/// changes most of its blocks, or that drifts gradually, joins a run. Each run
/// is confirmed against the pictures on both sides of it: the window before
/// the run and the window after it must differ, and after a boundary that
/// stands on block change alone the recording must settle. The confirmation
/// rejects single-frame flashes, noise bursts and sustained camera motion,
/// which all jump pair to pair without changing what the recording holds.
pub fn shot_boundaries(pictures: &[Picture], settings: &ChapterSettings) -> Vec<Boundary> {
    let frames = pictures.len();
    if frames < 2 {
        return Vec::new();
    }
    let bins = settings.histogram_bins;
    let window = (settings.window as usize).clamp(1, 16);
    let gap = settings.cut_gap_frames;

    let histograms: Vec<Vec<u32>> = pictures
        .iter()
        .map(|picture| histogram(picture, bins))
        .collect();
    let blocks: Vec<Vec<u32>> = pictures
        .iter()
        .map(|picture| block_means(picture, settings.block_step))
        .collect();
    let means: Vec<u32> = pictures.iter().map(mean_luma).collect();

    let mut distances = Vec::with_capacity(frames - 1);
    let mut changes = Vec::with_capacity(frames - 1);
    for index in 0..frames - 1 {
        distances.push(histogram_distance(&histograms[index], &histograms[index + 1]));
        changes.push(changed_block_percent(
            &blocks[index],
            &blocks[index + 1],
            u32::from(settings.block_change_level),
        ));
    }

    let elevated = |index: usize| -> bool {
        let distance = distances[index];
        let change = changes[index];
        (distance >= settings.cut_distance_percent && change >= settings.cut_change_percent)
            || change >= settings.cut_dominant_percent
            || (distance >= settings.fade_distance_percent && change >= settings.cut_change_percent)
    };

    let mut runs: Vec<ElevatedRun> = Vec::new();
    let mut start: Option<usize> = None;
    for index in 0..frames - 1 {
        if elevated(index) {
            if start.is_none() {
                start = Some(index);
            }
        } else if let Some(first) = start.take() {
            runs.push(ElevatedRun {
                first,
                last: index - 1,
            });
        }
    }
    if let Some(first) = start {
        runs.push(ElevatedRun {
            first,
            last: frames - 2,
        });
    }

    let mut boundaries = Vec::new();
    let mut last_kept: Option<u32> = None;
    for run in runs {
        let boundary = run.boundary_frame();
        if let Some(previous) = last_kept {
            if boundary.saturating_sub(previous) < gap {
                continue;
            }
        }
        if !confirms(&run, pictures, &histograms, &blocks, &changes, window, settings) {
            continue;
        }
        boundaries.push(Boundary {
            frame: boundary,
            kind: run.kind(&means, settings),
        });
        last_kept = Some(boundary);
    }
    boundaries
}

/// Whether the pictures on both sides of one run confirm a boundary.
fn confirms(
    run: &ElevatedRun,
    pictures: &[Picture],
    histograms: &[Vec<u32>],
    blocks: &[Vec<u32>],
    changes: &[u32],
    window: usize,
    settings: &ChapterSettings,
) -> bool {
    let frames = pictures.len();
    let boundary = run.boundary_frame() as usize;
    let before_first = run.first.saturating_sub(window);
    let before_last = run.first;
    let after_first = boundary;
    let after_last = (boundary + window).min(frames);

    let before_histogram = aggregate(histograms, before_first, before_last);
    let after_histogram = aggregate(histograms, after_first, after_last);
    let across_distance = histogram_distance(&before_histogram, &after_histogram);
    if across_distance >= settings.cut_distance_percent {
        return true;
    }

    let before_blocks = average_blocks(blocks, before_first, before_last);
    let after_blocks = average_blocks(blocks, after_first, after_last);
    let across_change = changed_block_percent(&before_blocks, &after_blocks, u32::from(settings.block_change_level));
    if across_change < settings.cut_change_percent {
        return false;
    }

    // A boundary that stands on block change alone needs the recording to
    // settle after it: a sustained camera motion keeps every pair after the
    // boundary jumping, and is not a change of what the recording holds.
    let settle_last = (boundary + window).min(frames.saturating_sub(1));
    if settle_last <= boundary {
        return true;
    }
    mean_change_percent(changes, boundary, settle_last)
        < round_div(u64::from(settings.cut_change_percent), 2)
}

/// The summed histogram of a range of pictures.
fn aggregate(histograms: &[Vec<u32>], first: usize, last: usize) -> Vec<u32> {
    let mut total: Option<Vec<u32>> = None;
    for index in first..last {
        let local = &histograms[index];
        if let Some(sum) = total.as_mut() {
            for slot in sum.iter_mut().zip(local) {
                *slot.0 = slot.0.saturating_add(*slot.1);
            }
        } else {
            total = Some(local.clone());
        }
    }
    total.unwrap_or_default()
}

/// The mean block means of a range of pictures.
fn average_blocks(blocks: &[Vec<u32>], first: usize, last: usize) -> Vec<u32> {
    if first >= last {
        return Vec::new();
    }
    let mut total: Vec<u64> = vec![0; blocks[first].len()];
    for index in first..last {
        for slot in total.iter_mut().zip(&blocks[index]) {
            *slot.0 += u64::from(*slot.1);
        }
    }
    let count = (last - first) as u64;
    total
        .iter()
        .map(|&sum| round_div(sum, count))
        .collect()
}

/// The energy of every decoded audio frame, in pico-energy units. A silent
/// frame measures exactly zero; a frame that carries sound measures far above
/// it.
///
/// The decoded coefficients carry the recording scale the exponent stream
/// restores them to, so a frame of real sound holds energies far below one.
/// The scale factor lifts that energy above the silence threshold the chapter
/// detector reads; a frame that carries sound measures far above the zero a
/// silent frame measures.
pub fn audio_levels(frames: &[DecodedAc3Frame]) -> Vec<u32> {
    frames
        .iter()
        .map(|frame| {
            let mut energy = 0f64;
            for block in &frame.coeffs {
                for channel in block {
                    for &coefficient in channel {
                        energy += coefficient * coefficient;
                    }
                }
            }
            (energy * 1_000_000_000_000.0).min(u64::from(u32::MAX) as f64) as u32
        })
        .collect()
}

/// The video frame that carries a moment counted in 48 kHz audio samples.
pub fn frame_at_sample(sample: u64, timing: &Timing) -> u64 {
    let denominator = 48_000u64.saturating_mul(u64::from(timing.frame_rate_den.max(1)));
    sample.saturating_mul(u64::from(timing.frame_rate_num.max(1))) / denominator.max(1)
}

/// One silent audio run and the picture range it covers.
struct SilenceGap {
    /// The run of silent audio frames.
    run: Run,
    /// The first picture at or after the gap.
    picture: u32,
}

/// Builds the chapter list of one recording.
///
/// Shot boundaries, black runs and silent audio runs are measured, the
/// boundaries that fall inside a qualifying gap are absorbed by it, and the
/// rest are merged to the minimum chapter length. The head and the tail that
/// sit in black are trimmed, and so is a silent head. With no audio the list
/// stands on the pictures alone and says so.
pub fn build(
    pictures: &[Picture],
    audio: Option<&AudioReading>,
    settings: &ChapterSettings,
    timing: &Timing,
) -> Chapters {
    let frames = pictures.len() as u32;
    let shots = shot_boundaries(pictures, settings);
    let blacks = black_runs_of(pictures, settings);

    let mut trims = Vec::new();
    let mut boundaries: Vec<Boundary> = Vec::new();
    let mut first_start = 0u32;
    let mut last_end = frames;

    // Black runs: the head and the tail are trimmed, the gaps inside split
    // chapters. A run that is shorter than the bound is a dip, not a
    // separator.
    for (index, run) in blacks.iter().enumerate() {
        let qualifying = run.frames >= settings.black_min_frames;
        if !qualifying {
            continue;
        }
        let leading = index == 0 && run.first == 0 && frames > 0;
        let trailing = index + 1 == blacks.len() && run.first + run.frames >= frames;
        if leading {
            trims.push(TrimMark {
                first: 0,
                frames: run.frames,
                reason: TrimReason::Black,
            });
            first_start = run.first + run.frames;
            continue;
        }
        if trailing && run.first >= first_start {
            trims.push(TrimMark {
                first: run.first,
                frames: run.frames,
                reason: TrimReason::Black,
            });
            last_end = run.first;
            continue;
        }
        if settings.trim_interior_black {
            trims.push(TrimMark {
                first: run.first,
                frames: run.frames,
                reason: TrimReason::Black,
            });
        }
        boundaries.push(Boundary {
            frame: run.first + run.frames,
            kind: BoundaryKind::Black,
        });
    }

    // Silent audio runs: a gap at the head trims and moves the first chapter,
    // a gap inside splits the chapter that follows it.
    let mut audio_summary = AudioSummary {
        available: false,
        frames: 0,
        gaps: Vec::new(),
        note: None,
    };
    let mut gaps: Vec<SilenceGap> = Vec::new();
    if let Some(reading) = audio {
        audio_summary.available = !reading.levels.is_empty();
        audio_summary.frames = reading.levels.len() as u32;
        audio_summary.note = reading.note.clone();
        if audio_summary.available {
            let runs = runs_of(reading.levels.iter().map(|&v| v <= settings.silence_level));
            for run in runs {
                if run.frames < settings.silence_min_frames {
                    continue;
                }
                let end_sample = u64::from(run.first + run.frames) * 256;
                let picture = frame_at_sample(end_sample, timing);
                gaps.push(SilenceGap {
                    run,
                    picture: picture.min(u64::from(u32::MAX)) as u32,
                });
                audio_summary.gaps.push(run);
            }
        }
    }
    for (index, gap) in gaps.iter().enumerate() {
        let leading = index == 0 && gap.run.first == 0;
        let trailing = index + 1 == gaps.len()
            && u64::from(gap.run.first + gap.run.frames) >= u64::from(audio_summary.frames);
        if leading {
            trims.push(TrimMark {
                first: 0,
                frames: gap.run.frames,
                reason: TrimReason::Silence,
            });
            first_start = first_start.max(gap.picture);
            continue;
        }
        if trailing {
            trims.push(TrimMark {
                first: gap.run.first,
                frames: gap.run.frames,
                reason: TrimReason::Silence,
            });
            continue;
        }
        if gap.picture < frames {
            boundaries.push(Boundary {
                frame: gap.picture,
                kind: BoundaryKind::Silence,
            });
        }
    }

    // A gap absorbs the shot boundaries that fall inside it: one gap opens one
    // chapter, not every jump the gap carries.
    let absorbed = |frame: u32| -> bool {
        for run in blacks.iter().filter(|run| run.frames >= settings.black_min_frames) {
            if frame >= run.first && frame <= run.first + run.frames {
                return true;
            }
        }
        for gap in gaps.iter() {
            let start = frame_at_sample(u64::from(gap.run.first) * 256, timing)
                .min(u64::from(u32::MAX)) as u32;
            if frame >= start && frame <= gap.picture {
                return true;
            }
        }
        false
    };
    for shot in shots {
        if absorbed(shot.frame) {
            continue;
        }
        boundaries.push(shot);
    }

    // One boundary per picture, the strongest kind first.
    boundaries.sort_by_key(|boundary| boundary.frame);
    let rank = |kind: BoundaryKind| -> u8 {
        match kind {
            BoundaryKind::Black => 0,
            BoundaryKind::Silence => 1,
            BoundaryKind::Cut => 2,
            BoundaryKind::Fade => 3,
            BoundaryKind::Start => 4,
        }
    };
    let mut kept: Vec<Boundary> = Vec::new();
    for boundary in boundaries {
        if boundary.frame <= first_start || boundary.frame >= last_end {
            continue;
        }
        match kept.last_mut() {
            Some(previous) if previous.frame == boundary.frame => {
                if rank(boundary.kind) < rank(previous.kind) {
                    *previous = boundary;
                }
            }
            _ => kept.push(boundary),
        }
    }

    // Chapters stand at least the minimum length apart.
    let mut starts: Vec<(u32, BoundaryKind)> = Vec::new();
    for boundary in kept.iter() {
        match starts.last() {
            Some((previous, _)) if boundary.frame.saturating_sub(*previous) < settings.min_chapter_frames => {}
            _ => starts.push((boundary.frame, boundary.kind)),
        }
    }

    let mut chapters = Vec::new();
    if first_start < last_end {
        let mut open = (first_start, BoundaryKind::Start);
        for &(frame, kind) in starts.iter() {
            chapters.push(Chapter {
                start: open.0,
                end: frame,
                kind: open.1,
                title: None,
            });
            open = (frame, kind);
        }
        chapters.push(Chapter {
            start: open.0,
            end: last_end,
            kind: open.1,
            title: None,
        });
    }

    Chapters {
        frames,
        timing: *timing,
        chapters,
        trims,
        boundaries: kept,
        audio: audio_summary,
    }
}

/// The measured facts the chapter naming runs on.
#[derive(Clone, Debug)]
pub struct ChapterFacts {
    /// The name the dropped file gives the recording.
    pub label: String,
    /// The chapter list the measurement put in force.
    pub baseline: Chapters,
}

impl ChapterFacts {
    /// Collects the facts of one built chapter list.
    pub fn collect(label: String, baseline: Chapters) -> Self {
        Self { label, baseline }
    }
}

/// The capabilities the naming asks a peer for, in order of preference. A
/// chapter name is a text answer; a peer that offers vision or planning can
/// answer it too.
const NEEDS: [ai_providers::Capability; 3] = [
    ai_providers::Capability::Text,
    ai_providers::Capability::Plan,
    ai_providers::Capability::Vision,
];

/// What the naming asks a peer for.
const CHAPTER_GOAL: &str = "Name the chapters of this recording: for every measured chapter start, give a short title.";

/// The longest title a peer may name a chapter with.
const TITLE_MAX: usize = 80;

/// The peers that can answer, the chosen one first.
fn choose(
    registry: &ai_providers::Registry,
) -> Result<ai_providers::Plan, (ai_providers::Reason, String)> {
    let mut last = (
        ai_providers::Reason::NoCapability,
        "No provider offers the request".to_owned(),
    );
    for need in NEEDS {
        match registry.select(need) {
            ai_providers::Selection::Ready(plan) => return Ok(plan),
            ai_providers::Selection::Unavailable { reason, note } => last = (reason, note),
        }
    }
    Err(last)
}

/// The advisor the chapter naming runs on.
pub struct ChapterAdvisor;

impl Advisor<ChapterFacts, Chapters> for ChapterAdvisor {
    /// The chapter list the measurement puts in force with no peer: every
    /// measured chapter, unnamed. Nothing is missing; a peer can only add
    /// names.
    fn propose_deterministic(facts: &ChapterFacts) -> Chapters {
        facts.baseline.clone()
    }

    /// The refinement through the user's configured peers. A peer may name the
    /// chapters; a peer that cannot answer leaves the measurement in force.
    fn refine_with_ai(
        facts: &ChapterFacts,
        baseline: Chapters,
        ai: &AiRouter<'_>,
    ) -> VerifiedProposal<Chapters> {
        let peers = match choose(ai.registry()) {
            Ok(peers) => peers,
            Err((_, note)) => return keep(baseline, note),
        };
        let task = ai_providers::Task::new(CHAPTER_GOAL).with_context(&context(facts, &baseline));
        let mut reason = "The peer gave no answer".to_owned();
        let mut candidates = vec![peers.primary];
        candidates.extend(peers.fallback);
        for peer in candidates {
            match peer.call(&task, ai.transport()) {
                Ok(reply) => match refine(&baseline, &reply.text) {
                    Ok(chapters) => {
                        return VerifiedProposal {
                            proposal: chapters,
                            source: DecisionSource::Refined,
                            fallback: None,
                        }
                    }
                    Err(fault) => reason = fault,
                },
                Err(fault) => reason = fault,
            }
        }
        keep(baseline, reason)
    }
}

/// The chapter list in force when a peer could not improve it.
fn keep(baseline: Chapters, reason: String) -> VerifiedProposal<Chapters> {
    VerifiedProposal {
        proposal: baseline,
        source: DecisionSource::Deterministic,
        fallback: Some(reason),
    }
}

impl VerifiedProposal<Chapters> {
    /// The one line that says what the chapter list put in force.
    pub fn receipt(&self) -> Receipt {
        let mut line = format!(
            "{} chapters over {} frames",
            self.proposal.chapters.len(),
            self.proposal.frames
        );
        if !self.proposal.trims.is_empty() {
            line.push_str(&format!(", {} trim marks", self.proposal.trims.len()));
        }
        match self.source {
            DecisionSource::Deterministic => {
                line.push_str(", as measured, without a peer");
                if let Some(fallback) = &self.fallback {
                    line.push_str(": ");
                    line.push_str(fallback);
                }
            }
            DecisionSource::Refined => line.push_str(", with the names the peer gave"),
        }
        Receipt::new(&line)
    }
}

/// Names the chapters of one recording, with or without the user's peer.
///
/// With no peer the list stands as measured and says so. With a peer the peer
/// may name the chapters; a peer that cannot answer leaves the measurement in
/// force.
pub fn name_chapters(
    facts: &ChapterFacts,
    ai: Option<&AiRouter<'_>>,
) -> VerifiedProposal<Chapters> {
    let baseline = ChapterAdvisor::propose_deterministic(facts);
    match ai {
        Some(ai) => ChapterAdvisor::refine_with_ai(facts, baseline, ai),
        None => VerifiedProposal {
            proposal: baseline,
            source: DecisionSource::Deterministic,
            fallback: Some("AI was not asked".to_owned()),
        },
    }
}

/// The request the naming sends a peer.
fn context(facts: &ChapterFacts, chapters: &Chapters) -> String {
    format!(
        "Answer with one JSON object and nothing else. \
         The key is chapters: a list of objects with a start and a title. \
         The start is one of the measured chapter starts and the title is a short name of at most {TITLE_MAX} characters. \
         Leave out any chapter you have no name for. \
         The recording measures as {}.",
        telemetry(facts, chapters)
    )
}

/// The compact typed summary of a recording. It carries no local path.
fn telemetry(facts: &ChapterFacts, chapters: &Chapters) -> Value {
    json!({
        "label": facts.label,
        "frames": chapters.frames,
        "chapter_starts": chapters.chapters.iter().map(|c| json!({"start": c.start, "kind": c.kind.name()})).collect::<Vec<_>>(),
        "trims": chapters.trims.iter().map(|t| json!({"first": t.first, "frames": t.frames, "reason": t.reason.name()})).collect::<Vec<_>>(),
        "audio": {
            "available": chapters.audio.available,
            "frames": chapters.audio.frames,
            "gaps": chapters.audio.gaps.iter().map(|g| json!({"first": g.first, "frames": g.frames})).collect::<Vec<_>>(),
        },
    })
}

/// Keep only the names that pass the schema bounds. A peer cannot invent a
/// chapter: it can only name a start the measurement found.
fn refine(baseline: &Chapters, answer: &str) -> Result<Chapters, String> {
    let body = object(answer).ok_or("The answer carried no JSON object")?;
    let value: Value =
        serde_json::from_str(body).map_err(|e| format!("The answer is not JSON: {e}"))?;
    let fields = value
        .as_object()
        .ok_or("The answer is not a JSON object")?;
    let mut chapters = baseline.clone();
    let mut applied = false;
    for (key, item) in fields {
        if key != "chapters" {
            continue;
        }
        for entry in item.as_array().ok_or("The answer put a non-list in chapters")? {
            let start = entry["start"]
                .as_u64()
                .ok_or("The answer put a non-number in a chapter start")?
                as u32;
            let Some(title) = entry["title"].as_str().map(clean_title) else {
                continue;
            };
            if title.is_empty() {
                continue;
            }
            if let Some(chapter) = chapters.chapters.iter_mut().find(|c| c.start == start) {
                chapter.title = Some(title);
                applied = true;
            }
        }
    }
    if !applied {
        return Err("The answer named nothing usable".to_owned());
    }
    Ok(chapters)
}

/// A title a peer gave, folded to one line and bounded.
fn clean_title(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_control() {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    let folded = out.split_whitespace().collect::<Vec<_>>().join(" ");
    folded.chars().take(TITLE_MAX).collect()
}

/// The first JSON object in a piece of text.
fn object(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let mut depth = 0usize;
    let mut quoted = false;
    let mut escaped = false;
    for (index, ch) in text[start..].char_indices() {
        if quoted {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
            continue;
        }
        match ch {
            '"' => quoted = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[start..start + index + 1]);
                }
            }
            _ => {}
        }
    }
    None
}

/// A name the product can file work under and show on one line. A name that
/// could climb out of its folder is not a name.
fn clean_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_control() || ch == '/' || ch == '\\' {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    let mut folded = String::with_capacity(out.len());
    let mut dots = 0usize;
    for ch in out.chars() {
        if ch == '.' {
            dots += 1;
            if dots > 1 {
                continue;
            }
        } else {
            dots = 0;
        }
        folded.push(ch);
    }
    let joined = folded
        .split_whitespace()
        .filter(|token| *token != ".")
        .collect::<Vec<_>>()
        .join(" ");
    let trimmed: String = joined.chars().take(64).collect();
    if trimmed.is_empty() {
        "Untitled".to_owned()
    } else {
        trimmed
    }
}

/// The name a dropped file gives the recording.
fn label_of(path: &Path) -> String {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    clean_label(&stem)
}

/// The pictures of a source, up to a bound. The pictures are decoded with the
/// in-process pipeline; no external program is started.
fn pictures_of(path: &Path, limit: usize) -> R<Vec<Picture>> {
    let stream = read_video_stream(path)?;
    let mut reader = Mpeg2Reader::new();
    reader.push(&stream);
    reader.finish();
    let mut pictures = Vec::new();
    loop {
        let frames = reader.next_pictures()?;
        if frames.is_empty() {
            break;
        }
        for frame in frames {
            pictures.push(Picture::from_frame(&frame)?);
            if pictures.len() >= limit {
                return Ok(pictures);
            }
        }
    }
    Ok(pictures)
}

/// The video elementary stream of a source, up to eight megabytes.
fn read_video_stream(path: &Path) -> R<Vec<u8>> {
    match source::detect(path)? {
        SourceKind::ProgramStream => {
            let mut demuxer = PsDemuxer::open(path)?;
            let mut video = Vec::new();
            while let Some(chunk) = demuxer.next_chunk()? {
                if chunk.kind == EsKind::Video {
                    video.extend_from_slice(&chunk.data);
                    if video.len() > 8 << 20 {
                        break;
                    }
                }
            }
            Ok(video)
        }
        SourceKind::Mpeg2Elementary => {
            let mut file =
                std::fs::File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
            let mut buffer = Vec::new();
            let mut block = vec![0u8; 4 << 20];
            loop {
                let read = file
                    .read(&mut block)
                    .map_err(|e| format!("Cannot read the source: {e}"))?;
                if read == 0 {
                    break;
                }
                buffer.extend_from_slice(&block[..read]);
                if buffer.len() > 8 << 20 {
                    break;
                }
            }
            Ok(buffer)
        }
        _ => Err("The source cannot be scanned".into()),
    }
}

/// The audio of a source, measured frame by frame. A source without a decoded
/// audio track yields empty levels and a note that says why; the chapter list
/// then stands on the pictures alone.
fn audio_of(path: &Path) -> R<AudioReading> {
    let levels = match source::detect(path)? {
        SourceKind::ProgramStream => {
            let mut demuxer = PsDemuxer::open(path)?;
            let mut audio = Vec::new();
            while let Some(chunk) = demuxer.next_chunk()? {
                if chunk.kind == EsKind::Audio {
                    audio.extend_from_slice(&chunk.data);
                    if audio.len() > 8 << 20 {
                        break;
                    }
                }
            }
            if audio.is_empty() {
                return Ok(AudioReading {
                    levels: Vec::new(),
                    note: Some("The source carries no audio".to_owned()),
                });
            }
            decode_reading(&audio)?
        }
        SourceKind::Ac3Elementary => {
            let mut file =
                std::fs::File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
            let mut buffer = Vec::new();
            let mut block = vec![0u8; 4 << 20];
            loop {
                let read = file
                    .read(&mut block)
                    .map_err(|e| format!("Cannot read the source: {e}"))?;
                if read == 0 {
                    break;
                }
                buffer.extend_from_slice(&block[..read]);
                if buffer.len() > 8 << 20 {
                    break;
                }
            }
            if buffer.is_empty() {
                return Ok(AudioReading {
                    levels: Vec::new(),
                    note: Some("The audio track is empty".to_owned()),
                });
            }
            decode_reading(&buffer)?
        }
        SourceKind::Mpeg2Elementary => AudioReading {
            levels: Vec::new(),
            note: Some("The bare video stream carries no audio".to_owned()),
        },
        _ => AudioReading {
            levels: Vec::new(),
            note: Some("The audio of this source is not decoded by the pipeline".to_owned()),
        },
    };
    Ok(levels)
}

/// Decodes one audio elementary stream into per-frame energy.
fn decode_reading(stream: &[u8]) -> R<AudioReading> {
    match decode_ac3(stream) {
        Ok(frames) => Ok(AudioReading {
            levels: audio_levels(&frames),
            note: None,
        }),
        Err(fault) => Ok(AudioReading {
            levels: Vec::new(),
            note: Some(format!("The audio could not be decoded: {fault}")),
        }),
    }
}

/// The command line entry for the chapter list.
///
/// `--scene-chapters <source>` builds the chapter list of a source;
/// `--frames <count>` bounds how many pictures are scanned, up to the
/// product's own limit of 600. The answer is one JSON object that carries the
/// chapter list, the plain chapter list and the receipt of both.
pub fn cli(a: &[String]) -> Option<String> {
    if a.get(1).map(|s| s.as_str()) != Some("--scene-chapters") {
        return None;
    }
    let path = match a.get(2) {
        Some(path) => PathBuf::from(path),
        None => return Some(json!({"error": "Name a source"}).to_string()),
    };
    let limit = match a.get(3) {
        Some(flag) if flag == "--frames" => match a.get(4).and_then(|v| v.parse::<usize>().ok()) {
            Some(count) if count > 0 => count,
            _ => return Some(json!({"error": "--frames needs a count"}).to_string()),
        },
        _ => 600,
    };
    let pictures = match pictures_of(&path, limit) {
        Ok(pictures) => pictures,
        Err(fault) => return Some(json!({"error": fault}).to_string()),
    };
    let audio = match audio_of(&path) {
        Ok(reading) => reading,
        Err(fault) => AudioReading {
            levels: Vec::new(),
            note: Some(fault),
        },
    };
    let timing = source::probe(&path)
        .map(|info| Timing {
            frame_rate_num: info.fps.0,
            frame_rate_den: info.fps.1,
        })
        .unwrap_or_default();
    let settings = ChapterSettings::default();
    let chapters = build(&pictures, Some(&audio), &settings, &timing);
    let facts = ChapterFacts::collect(label_of(&path), chapters);
    let home = crate::queue::home();
    let verified = match ai_providers::Registry::read(&ai_providers::config_path(&home)) {
        Ok(registry) => {
            let transport = ai_providers::HttpTransport;
            let ai = AiRouter::new(&registry, &transport);
            name_chapters(&facts, Some(&ai))
        }
        Err(fault) => {
            let baseline = ChapterAdvisor::propose_deterministic(&facts);
            VerifiedProposal {
                proposal: baseline,
                source: DecisionSource::Deterministic,
                fallback: Some(fault),
            }
        }
    };
    let widget = crate::audio_sub_widgets::subtitles_chapters_widget_view(
        &facts.label,
        &pictures,
        Some(&audio),
        &timing,
        Vec::new(),
    )
    .ok();
    Some(
        json!({
            "label": facts.label,
            "frames": facts.baseline.frames,
            "receipt": verified.receipt().line(),
            "chapters": verified.proposal.to_value(),
            "list": verified.proposal.text_lines(),
            "widget": widget,
            "source": match verified.source {
                DecisionSource::Refined => "refined",
                DecisionSource::Deterministic => "deterministic",
            },
            "fallback": verified.fallback,
        })
        .to_string(),
    )
}

