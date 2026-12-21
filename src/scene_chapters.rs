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
use crate::media_pipeline::mp4;
use crate::media_pipeline::ps::{EsKind, PsDemuxer};
use crate::media_pipeline::source::{self, SourceKind};
use crate::media_pipeline::transport;
use crate::scene_qc::{Picture, Run};
use crate::subtitles_chapters::{srt_render, vtt_render, Cue};
use serde_json::{json, Value};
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

/// Write the chapter list of a recording as a timing document.
///
/// The document carries one chapter per line: the start and the end of the
/// chapter as clock readings, then the chapter title. That is the line form
/// the boundary timing verifier reads back, so an exported list can be
/// checked against a recording's own duration, and a list a reader wrote can
/// be read back and re-exported unchanged.
pub fn write_timing(chapters: &Chapters, path: &Path) -> R<u32> {
    let mut text = String::new();
    for chapter in &chapters.chapters {
        text.push_str(&format!(
            "{} {} {}\n",
            chapters.stamp(chapter.start),
            chapters.stamp(chapter.end),
            chapter.title.as_deref().unwrap_or("Untitled"),
        ));
    }
    std::fs::write(path, text).map_err(|e| format!("Cannot write {}: {e}", path.display()))?;
    Ok(chapters.chapters.len() as u32)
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
    let flags: Vec<bool> = pictures
        .iter()
        .map(|picture| is_black_picture(picture, settings))
        .collect();
    let mut runs = Vec::new();
    let mut start: Option<u32> = None;
    for (index, &flag) in flags.iter().enumerate() {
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
            frames: flags.len() as u32 - first,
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
            let mut start: Option<u32> = None;
            let mut runs: Vec<Run> = Vec::new();
            for (index, &level) in reading.levels.iter().enumerate() {
                if level <= settings.silence_level {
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
                    frames: reading.levels.len() as u32 - first,
                });
            }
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

/// The audio of a source, measured frame by frame. A source without a decoded
/// audio track yields empty levels and a note that says why; the chapter list
/// then stands on the pictures alone. No artificial byte cap truncates long
/// recordings.
fn audio_of(path: &Path) -> R<AudioReading> {
    let levels = match source::detect(path)? {
        SourceKind::ProgramStream => {
            let mut demuxer = PsDemuxer::open(path)?;
            let mut audio = Vec::new();
            while let Some(chunk) = demuxer.next_chunk()? {
                if chunk.kind == EsKind::Audio {
                    audio.extend_from_slice(&chunk.data);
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
        SourceKind::TransportStream => {
            let bytes =
                std::fs::read(path).map_err(|e| format!("Cannot read the source: {e}"))?;
            let tracks = transport::demux(&bytes)?;
            let Some(track) = tracks
                .into_iter()
                .find(|t| t.codec == transport::Codec::Ac3 && !t.bytes.is_empty())
            else {
                return Ok(AudioReading {
                    levels: Vec::new(),
                    note: Some("The source carries no decoded audio".to_owned()),
                });
            };
            decode_reading(&track.bytes)?
        }
        SourceKind::Mp4 => audio_of_mp4(path)?,
        SourceKind::Ac3Elementary => {
            let buffer =
                std::fs::read(path).map_err(|e| format!("Cannot read the source: {e}"))?;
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

/// Read and measure per-block energy from an MP4 file's AC-3 or AAC audio track.
fn audio_of_mp4(path: &Path) -> R<AudioReading> {
    let tracks = mp4::read_tracks(path)?;
    let Some(audio) = tracks.iter().find(|t| !t.is_video() && !t.sizes.is_empty()) else {
        return Ok(AudioReading {
            levels: Vec::new(),
            note: Some("The source carries no audio".to_owned()),
        });
    };
    let mut file =
        std::fs::File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
    if audio.is_ac3 {
        let mut stream = Vec::new();
        for index in 0..audio.sizes.len() {
            stream.extend_from_slice(&mp4::read_sample(&mut file, audio, index)?);
        }
        return decode_reading(&stream);
    }
    let channels = usize::from(audio.channels);
    if channels == 0 {
        return Ok(AudioReading {
            levels: Vec::new(),
            note: Some("The source carries no audio".to_owned()),
        });
    }
    let mut samples = Vec::with_capacity(audio.sizes.len());
    for index in 0..audio.sizes.len() {
        samples.push(mp4::read_sample(&mut file, audio, index)?);
    }
    match crate::media_pipeline::decode_audio(&samples, channels) {
        Ok(interleaved) => {
            let block_samples = 256 * channels;
            let mut levels = Vec::with_capacity(interleaved.len().div_ceil(block_samples));
            for chunk in interleaved.chunks(block_samples) {
                let mut energy = 0f64;
                for &sample in chunk {
                    let s = f64::from(sample);
                    energy += s * s;
                }
                levels.push((energy * 1_000_000_000_000.0).min(u64::from(u32::MAX) as f64) as u32);
            }
            Ok(AudioReading { levels, note: None })
        }
        Err(fault) => Ok(AudioReading {
            levels: Vec::new(),
            note: Some(format!("The audio could not be decoded: {fault}")),
        }),
    }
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

const SCENE_CHAPTERS_FIELDS: &[&str] = &[
    "source",
    "output",
    "frames",
    "histogram_bins",
    "block_step",
    "block_change_level",
    "cut_distance_percent",
    "cut_change_percent",
    "cut_dominant_percent",
    "fade_distance_percent",
    "fade_min_frames",
    "fade_total_level",
    "window",
    "cut_gap_frames",
    "black_luma",
    "black_spread",
    "black_chroma",
    "black_min_frames",
    "silence_level",
    "silence_min_frames",
    "min_chapter_frames",
    "trim_interior_black",
];

fn opt_u8(map: &serde_json::Map<String, Value>, key: &str) -> R<Option<u8>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| u8::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| format!("{key} must be an integer between 0 and 255")),
    }
}

fn opt_u32(map: &serde_json::Map<String, Value>, key: &str, min: u32) -> R<Option<u32>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n >= min)
            .map(Some)
            .ok_or_else(|| {
                if min > 0 {
                    format!("{key} must be a positive integer")
                } else {
                    format!("{key} must be a non-negative integer")
                }
            }),
    }
}

fn opt_bool(map: &serde_json::Map<String, Value>, key: &str) -> R<Option<bool>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| format!("{key} must be true or false")),
    }
}

fn parse_config(map: &serde_json::Map<String, Value>) -> R<(usize, ChapterSettings)> {
    for key in map.keys() {
        if !SCENE_CHAPTERS_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown scene_chapters field {key:?}"));
        }
    }
    let limit = match map.get("frames") {
        None | Some(Value::Null) => 600,
        Some(count) => count
            .as_u64()
            .filter(|count| *count > 0)
            .ok_or("frames needs a count")?,
    } as usize;
    let mut settings = ChapterSettings::default();
    if let Some(v) = opt_u32(map, "histogram_bins", 2)? { settings.histogram_bins = v; }
    if let Some(v) = opt_u32(map, "block_step", 2)? { settings.block_step = v; }
    if let Some(v) = opt_u8(map, "block_change_level")? { settings.block_change_level = v; }
    if let Some(v) = opt_u32(map, "cut_distance_percent", 1)? { settings.cut_distance_percent = v; }
    if let Some(v) = opt_u32(map, "cut_change_percent", 1)? { settings.cut_change_percent = v; }
    if let Some(v) = opt_u32(map, "cut_dominant_percent", 1)? { settings.cut_dominant_percent = v; }
    if let Some(v) = opt_u32(map, "fade_distance_percent", 1)? { settings.fade_distance_percent = v; }
    if let Some(v) = opt_u32(map, "fade_min_frames", 1)? { settings.fade_min_frames = v; }
    if let Some(v) = opt_u8(map, "fade_total_level")? { settings.fade_total_level = v; }
    if let Some(v) = opt_u32(map, "window", 1)? { settings.window = v; }
    if let Some(v) = opt_u32(map, "cut_gap_frames", 1)? { settings.cut_gap_frames = v; }
    if let Some(v) = opt_u8(map, "black_luma")? { settings.black_luma = v; }
    if let Some(v) = opt_u8(map, "black_spread")? { settings.black_spread = v; }
    if let Some(v) = opt_u8(map, "black_chroma")? { settings.black_chroma = v; }
    if let Some(v) = opt_u32(map, "black_min_frames", 1)? { settings.black_min_frames = v; }
    if let Some(v) = opt_u32(map, "silence_level", 0)? { settings.silence_level = v; }
    if let Some(v) = opt_u32(map, "silence_min_frames", 1)? { settings.silence_min_frames = v; }
    if let Some(v) = opt_u32(map, "min_chapter_frames", 1)? { settings.min_chapter_frames = v; }
    if let Some(v) = opt_bool(map, "trim_interior_black")? { settings.trim_interior_black = v; }
    Ok((limit, settings))
}

/// Validate saved default settings for `scene_chapters` in `SettingsRegistry`.
pub fn validate_defaults(values: &serde_json::Map<String, Value>) -> R<()> {
    parse_config(values).map(|_| ())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExportKind {
    Txt,
    Json,
    Srt,
    Vtt,
}

impl ExportKind {
    fn name(self) -> &'static str {
        match self {
            Self::Txt => "txt",
            Self::Json => "json",
            Self::Srt => "srt",
            Self::Vtt => "vtt",
        }
    }
}

fn validate_output_path(raw: &str) -> R<(PathBuf, ExportKind)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("output path cannot be empty".into());
    }
    let path = PathBuf::from(trimmed);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let kind = match ext.as_str() {
        "txt" => ExportKind::Txt,
        "json" => ExportKind::Json,
        "srt" => ExportKind::Srt,
        "vtt" => ExportKind::Vtt,
        _ => {
            return Err(format!(
                "Unsupported scene_chapters output extension {ext:?}: expected .txt, .json, .srt or .vtt"
            ))
        }
    };
    Ok((path, kind))
}

fn export_chapters(chapters: &Chapters, path: &Path, kind: ExportKind) -> R<(u32, usize)> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {e}", parent.display()))?;
    }
    match kind {
        ExportKind::Txt => {
            let count = write_timing(chapters, path)?;
            let bytes = std::fs::metadata(path).map(|m| m.len() as usize).unwrap_or(0);
            Ok((count, bytes))
        }
        ExportKind::Json => {
            let rendered = serde_json::to_string_pretty(&chapters.to_value())
                .map_err(|e| format!("Cannot serialize chapters: {e}"))?;
            std::fs::write(path, rendered.as_bytes())
                .map_err(|e| format!("Cannot write {}: {e}", path.display()))?;
            Ok((chapters.chapters.len() as u32, rendered.len()))
        }
        ExportKind::Srt | ExportKind::Vtt => {
            let cues: Vec<Cue> = chapters
                .chapters
                .iter()
                .enumerate()
                .map(|(index, chapter)| Cue {
                    start_ms: chapters.milliseconds(chapter.start),
                    end_ms: chapters.milliseconds(chapter.end),
                    text: chapter
                        .title
                        .clone()
                        .unwrap_or_else(|| format!("Chapter {}", index + 1)),
                })
                .collect();
            let rendered = if kind == ExportKind::Vtt {
                vtt_render(&cues)
            } else {
                srt_render(&cues)
            };
            std::fs::write(path, rendered.as_bytes())
                .map_err(|e| format!("Cannot write {}: {e}", path.display()))?;
            Ok((chapters.chapters.len() as u32, rendered.len()))
        }
    }
}

/// Parse positional CLI arguments `--scene-chapters <source> [--frames N] [--output PATH]`
/// into an operation JSON request.
pub fn cli_args_to_request(a: &[String]) -> R<Value> {
    let path = a
        .get(2)
        .filter(|s| !s.is_empty() && !s.starts_with("--"))
        .ok_or("Name a source")?;
    let mut request = json!({ "source": path });
    let mut index = 3;
    while index < a.len() {
        match a[index].as_str() {
            "--frames" => {
                let count = a
                    .get(index + 1)
                    .and_then(|v| v.parse::<u64>().ok())
                    .filter(|&count| count > 0)
                    .ok_or("--frames needs a count")?;
                request["frames"] = json!(count);
                index += 2;
            }
            "--output" => {
                let output = a
                    .get(index + 1)
                    .filter(|s| !s.is_empty())
                    .ok_or("--output needs a file path")?;
                request["output"] = json!(output);
                index += 2;
            }
            other => return Err(format!("Unknown --scene-chapters argument {other:?}")),
        }
    }
    Ok(request)
}

/// The command line entry for the chapter list (tested directly by unit tests).
#[cfg(test)]
pub fn cli(a: &[String]) -> Option<String> {
    if a.get(1).map(|s| s.as_str()) != Some("--scene-chapters") {
        return None;
    }
    let request = match cli_args_to_request(a) {
        Ok(req) => req,
        Err(fault) => return Some(json!({"error": fault}).to_string()),
    };
    Some(match operation(&request) {
        Ok(value) => value.to_string(),
        Err(fault) => json!({"error": fault}).to_string(),
    })
}

/// The operation the settings, the bridge and the operations panel speak.
///
/// The request names the `source`, may bound the pictures it scans with
/// `frames`, may configure any [`ChapterSettings`] field at runtime, and may
/// name an `output` (`.txt`, `.json`, `.srt` or `.vtt`) to write the chapters
/// to in genuine native format.
pub fn operation(request: &Value) -> R<Value> {
    let map = request
        .as_object()
        .ok_or("scene_chapters input must be a JSON object")?;
    let (limit, settings) = parse_config(map)?;
    let source = match map.get("source") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.as_str(),
        _ => return Err("Name a source".into()),
    };
    let output_spec = match map.get("output") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) => Some(validate_output_path(raw)?),
        Some(_) => return Err("output must be a file path".into()),
    };
    let path = PathBuf::from(source);
    let pictures = crate::scene_qc::pictures_of(&path, limit)?;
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
    let mut value = json!({
        "label": facts.label,
        "frames": facts.baseline.frames,
        "receipt": verified.receipt().line(),
        "chapters": verified.proposal.to_value(),
        "list": verified.proposal.text_lines(),
        "source": match verified.source {
            DecisionSource::Refined => "refined",
            DecisionSource::Deterministic => "deterministic",
        },
        "fallback": verified.fallback,
    });
    if let Some((output, kind)) = output_spec {
        let (written, bytes) = export_chapters(&verified.proposal, &output, kind)?;
        value["exported"] = json!({
            "path": output.display().to_string(),
            "chapters": written,
            "bytes": bytes,
            "format": kind.name(),
        });
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai_providers::{
        Auth, Capability, Endpoint, Provider, ProviderKind, Registry, Request, Transport,
    };
    use crate::media_pipeline::ac3::{crc16, generate_ac3_stream, FRAME_BYTES};
    use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
    use crate::overrides::TestDataDir;
    use std::sync::{Arc, Mutex};

    const WIDTH: u32 = 720;
    const HEIGHT: u32 = 480;
    const AREA: usize = WIDTH as usize * HEIGHT as usize;

    fn solid(luma: u8) -> Picture {
        Picture::solid(WIDTH, HEIGHT, luma)
    }

    fn sequence(luma: u8, frames: usize) -> Vec<Picture> {
        vec![solid(luma); frames]
    }

    /// A deterministic textured picture: every pixel a different value drawn
    /// from a narrow band around `luma`, so the scene carries content without
    /// carrying a tonal mean of its own.
    fn textured(luma: u8, seed: u32) -> Picture {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1_234_567);
        let mut luma_plane = vec![0u8; AREA];
        let center = i32::from(luma);
        for value in luma_plane.iter_mut() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let shift = ((state >> 24) % 49) as i32 - 24;
            *value = (center + shift).clamp(0, 255) as u8;
        }
        Picture::new(
            WIDTH,
            HEIGHT,
            luma_plane,
            vec![128; AREA / 4],
            vec![128; AREA / 4],
        )
        .unwrap()
    }

    /// A static scene: the same textured picture every frame.
    fn scene(luma: u8, seed: u32, frames: usize) -> Vec<Picture> {
        let picture = textured(luma, seed);
        vec![picture; frames]
    }

    /// A linear luma ramp from `from` toward `to` over `frames` pictures.
    /// The last value stops one step short of `to`, so a caller that follows
    /// the ramp with a scene at `to` keeps every step inside the picture
    /// range.
    fn ramp(from: u8, to: u8, frames: usize) -> Vec<Picture> {
        let from = i64::from(from);
        let to = i64::from(to);
        let frames = (frames as i64).max(1);
        (0..frames)
            .map(|index| solid((from + (to - from) * index / frames) as u8))
            .collect()
    }

    /// A combed-free moving sequence: a bar shifted ten lines per picture.
    fn moving_sequence(frames: usize) -> Vec<Picture> {
        let mut pictures = Vec::new();
        for frame in 0..frames {
            let mut picture = solid(16);
            let top = 100 + 10 * frame as u32;
            for y in top..top + 40 {
                if y < HEIGHT {
                    for x in 0..WIDTH {
                        picture.luma[y as usize * WIDTH as usize + x as usize] = 235;
                    }
                }
            }
            pictures.push(picture);
        }
        pictures
    }

    // The measurement primitives.

    #[test]
    fn identical_histograms_measure_zero_and_disjoint_ones_measure_one_hundred() {
        let first = vec![10u32, 0, 20];
        assert_eq!(histogram_distance(&first, &first), 0);
        let second = vec![0u32, 30, 0];
        assert_eq!(histogram_distance(&first, &second), 100);
        assert_eq!(histogram_distance(&[], &second), 0);
        assert_eq!(histogram_distance(&second, &[]), 0);
    }

    #[test]
    fn the_histogram_counts_every_pixel_once() {
        let picture = textured(120, 7);
        let counts = histogram(&picture, 32);
        assert_eq!(counts.iter().sum::<u32>(), AREA as u32);
    }

    #[test]
    fn a_changed_block_is_counted_at_the_level_it_moves() {
        let first = vec![100u32, 100, 100];
        let second = vec![112u32, 99, 200];
        // A block that moved exactly by the level is counted: two of three.
        assert_eq!(changed_block_percent(&first, &second, 12), 67);
        // A block that moved less than the level is not: one of three.
        assert_eq!(changed_block_percent(&first, &second, 100), 33);
        assert_eq!(changed_block_percent(&[], &second, 12), 0);
    }

    #[test]
    fn a_dark_textured_scene_is_not_black() {
        let picture = textured(20, 11);
        assert!(!is_black_picture(&picture, &ChapterSettings::default()));
        assert!(is_black_picture(&solid(8), &ChapterSettings::default()));
        assert!(!is_black_picture(&solid(40), &ChapterSettings::default()));
    }

    #[test]
    fn black_runs_are_found_and_grouped() {
        let mut pictures = scene(120, 3, 8);
        pictures.extend(sequence(4, 14));
        pictures.extend(scene(90, 5, 8));
        pictures.extend(sequence(4, 14));
        let runs = black_runs_of(&pictures, &ChapterSettings::default());
        assert_eq!(
            runs,
            vec![
                Run { first: 8, frames: 14 },
                Run { first: 30, frames: 14 },
            ]
        );
    }

    #[test]
    fn silence_is_zero_and_sound_is_above_it() {
        let silent = DecodedAc3Frame {
            bsmod: 0,
            blocks: 6,
            coeffs: vec![vec![vec![0f64; 139]; 2]; 6],
            exps: vec![vec![vec![0u8; 139]; 2]; 6],
            bits: 0,
            crc1_ok: true,
            crc2_ok: true,
        };
        let mut sounding = silent.clone();
        for block in sounding.coeffs.iter_mut() {
            for channel in block.iter_mut() {
                for coefficient in channel.iter_mut() {
                    *coefficient = 0.05;
                }
            }
        }
        let levels = audio_levels(&[silent, sounding]);
        assert_eq!(levels[0], 0);
        assert!(levels[1] > 1_000, "{}", levels[1]);
    }

    #[test]
    fn a_generated_audio_frame_carries_sound() {
        let frames = decode_ac3(&generate_ac3_stream(4, crate::media_pipeline::ac3::Ac3Role::Main))
            .expect("decode");
        let levels = audio_levels(&frames);
        assert_eq!(levels.len(), 4);
        for level in levels {
            assert!(level > 1_000, "a generated frame must carry sound, measured {level}");
        }
    }

    /// A minimal bit writer matching the pipeline's own AC-3 syntax.
    struct Bits {
        out: Vec<u8>,
        cur: u8,
        bits: u8,
    }

    impl Bits {
        fn new() -> Self {
            Self {
                out: Vec::new(),
                cur: 0,
                bits: 0,
            }
        }
        fn put(&mut self, val: u32, n: u8) {
            for i in (0..n).rev() {
                self.cur = (self.cur << 1) | (((val >> i) & 1) as u8);
                self.bits += 1;
                if self.bits == 8 {
                    self.out.push(self.cur);
                    self.cur = 0;
                    self.bits = 0;
                }
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.cur <<= 8 - self.bits;
                self.out.push(self.cur);
            }
            self.out
        }
    }

    /// One silent AC-3 syncframe: every exponent at its quietest, so the bit
    /// allocation gives every bin no mantissa at all and the frame decodes to
    /// zero coefficients.
    fn silent_ac3_frame() -> Vec<u8> {
        let end: usize = 139; // end_mant_for(22), the fixture's own bandwidth
        let groups = (end - 1).div_ceil(3);
        let mut bw = Bits::new();
        bw.put(0x0B77, 16);
        bw.put(0, 16); // crc1 placeholder
        bw.put(0, 2); // fscod 48 kHz
        bw.put(0x14, 6); // 192 kbit/s
        bw.put(8, 5); // bsid
        bw.put(0, 3); // bsmod
        bw.put(2, 3); // acmod 2/0
        bw.put(0, 2); // dsurmod
        bw.put(0, 1); // lfeon
        bw.put(31, 5); // dialnorm
        bw.put(0, 1); // compre
        bw.put(0, 1); // langcode
        bw.put(0, 1); // audprodie
        bw.put(0, 1); // copyrightb
        bw.put(1, 1); // origbs
        bw.put(0, 1); // timecod1e
        bw.put(0, 1); // timecod2e
        bw.put(0, 1); // addbsie
        for blk in 0..6 {
            bw.put(0, 2); // blksw
            bw.put(0, 2); // dithflag
            bw.put(0, 1); // dynrnge
            if blk == 0 {
                bw.put(1, 1); // cplstre
                bw.put(0, 1); // cplinu
            } else {
                bw.put(0, 1); // cplstre
            }
            if blk == 0 {
                bw.put(1, 1); // rematstr
                bw.put(0, 4); // rematflg
            } else {
                bw.put(0, 1); // rematstr
            }
            for _ch in 0..2 {
                if blk == 0 {
                    bw.put(1, 2); // chexpstr D15
                } else {
                    bw.put(0, 2); // chexpstr reuse
                }
            }
            if blk == 0 {
                for _ch in 0..2 {
                    bw.put(22, 6); // chbwcod
                }
                for _ch in 0..2 {
                    bw.put(15, 4); // every exponent starts at 15
                    for _ in 0..groups {
                        bw.put(62, 7); // d15 deltas of zero
                    }
                    bw.put(0, 2); // gainrng
                }
                bw.put(1, 1); // baie
                bw.put(2, 2); // sdyxcd
                bw.put(1, 2); // fdycod
                bw.put(1, 2); // sgaincod
                bw.put(2, 2); // dbpbcod
                bw.put(7, 3); // floorcod
                bw.put(1, 1); // snroffste
                bw.put(4, 6); // csnroffst
                for _ in 0..2 {
                    bw.put(0, 4); // fsnr
                    bw.put(4, 3); // fgaincod
                }
            } else {
                bw.put(0, 1); // baie
                bw.put(0, 1); // snroffste
            }
            bw.put(0, 1); // deltbaie
            bw.put(0, 1); // skiple
        }
        bw.put(0, 1); // auxdatae
        let mut frame = bw.finish();
        frame.resize(FRAME_BYTES, 0);
        let five_eighths = (FRAME_BYTES >> 1) + (FRAME_BYTES >> 3);
        let c1 = solve_crc(&frame[4..five_eighths]);
        frame[2] = c1[0];
        frame[3] = c1[1];
        let c2 = crc16(&frame[2..FRAME_BYTES - 2]);
        frame[FRAME_BYTES - 2] = (c2 >> 8) as u8;
        frame[FRAME_BYTES - 1] = (c2 & 0xFF) as u8;
        frame
    }

    /// The two crc1 bytes that make the whole prefix hash to zero.
    fn solve_crc(body: &[u8]) -> [u8; 2] {
        for cand in 0..=u16::MAX {
            let mut buf = vec![(cand >> 8) as u8, (cand & 0xFF) as u8];
            buf.extend_from_slice(body);
            if crc16(&buf) == 0 {
                return [(cand >> 8) as u8, (cand & 0xFF) as u8];
            }
        }
        [0, 0]
    }

    #[test]
    fn a_silent_audio_stream_decodes_to_zero_levels() {
        let frame = silent_ac3_frame();
        let stream = [frame.clone(), frame.clone(), frame.clone()].concat();
        let frames = decode_ac3(&stream).expect("decode");
        assert_eq!(frames.len(), 3);
        let levels = audio_levels(&frames);
        assert_eq!(levels, vec![0, 0, 0]);
    }

    #[test]
    fn the_sample_to_frame_tie_follows_the_picture_rate() {
        let timing = Timing::default();
        // One second of audio at 48 kHz is 25 pictures at 25 pictures a second.
        assert_eq!(frame_at_sample(48_000, &timing), 25);
        assert_eq!(frame_at_sample(0, &timing), 0);
        let ntsc = Timing {
            frame_rate_num: 30_000,
            frame_rate_den: 1_001,
        };
        assert_eq!(frame_at_sample(48_000, &ntsc), 30_000 / 1_001);
    }

    // The shot boundary detection.

    #[test]
    fn a_steady_sequence_has_no_boundaries() {
        assert!(shot_boundaries(&scene(120, 3, 16), &ChapterSettings::default()).is_empty());
        assert!(shot_boundaries(&moving_sequence(12), &ChapterSettings::default()).is_empty());
        assert!(shot_boundaries(&[], &ChapterSettings::default()).is_empty());
        assert!(shot_boundaries(&sequence(120, 1), &ChapterSettings::default()).is_empty());
    }

    #[test]
    fn a_hard_cut_is_found_at_the_exact_frame() {
        let mut pictures = scene(150, 3, 8);
        pictures.extend(scene(60, 9, 8));
        let boundaries = shot_boundaries(&pictures, &ChapterSettings::default());
        assert_eq!(
            boundaries,
            vec![Boundary {
                frame: 8,
                kind: BoundaryKind::Cut,
            }]
        );
    }

    #[test]
    fn a_tonal_cut_is_found() {
        let mut pictures = sequence(220, 8);
        pictures.extend(sequence(30, 8));
        let boundaries = shot_boundaries(&pictures, &ChapterSettings::default());
        assert_eq!(boundaries.len(), 1);
        assert_eq!(boundaries[0].frame, 8);
    }

    #[test]
    fn a_single_frame_flash_is_not_a_boundary() {
        let mut pictures = scene(120, 3, 12);
        pictures[6] = solid(250);
        let boundaries = shot_boundaries(&pictures, &ChapterSettings::default());
        assert!(boundaries.is_empty(), "{:?}", boundaries);
    }

    #[test]
    fn a_noise_burst_is_not_a_boundary() {
        let mut pictures = scene(120, 3, 12);
        pictures[6] = textured(240, 21);
        pictures[7] = textured(10, 22);
        let boundaries = shot_boundaries(&pictures, &ChapterSettings::default());
        assert!(boundaries.is_empty(), "{:?}", boundaries);
    }

    #[test]
    fn a_gradual_transition_is_one_fade() {
        // A ramp whose every step is one block change: the run is one fade,
        // not a cut and not a burst of pairs.
        let mut pictures = scene(60, 3, 6);
        pictures.extend(ramp(60, 204, 12));
        pictures.extend(scene(204, 5, 6));
        let boundaries = shot_boundaries(&pictures, &ChapterSettings::default());
        assert_eq!(
            boundaries,
            vec![Boundary {
                frame: 18,
                kind: BoundaryKind::Fade,
            }]
        );
    }

    // The chapter assembly.

    #[test]
    fn chapters_split_at_cuts_and_gaps() {
        let mut pictures = scene(150, 3, 8);
        pictures.extend(sequence(4, 14));
        pictures.extend(scene(60, 9, 8));
        pictures.extend(sequence(100, 200));
        let mut levels = vec![500_000u32; 400];
        levels.extend(vec![0u32; 400]);
        levels.extend(vec![500_000u32; 200]);
        let audio = AudioReading {
            levels,
            note: None,
        };
        let settings = ChapterSettings::default();
        let timing = Timing::default();
        let chapters = build(&pictures, Some(&audio), &settings, &timing);
        // The black gap at pictures 8..22 absorbs the cuts into and out of it
        // and opens the chapter at picture 22. The silence gap that follows
        // the second scene opens the chapter at picture 106. The cut at
        // picture 30 falls too close to the black boundary and merges into
        // the chapter that boundary opened.
        let starts: Vec<u32> = chapters.chapters.iter().map(|c| c.start).collect();
        assert_eq!(starts, vec![0, 22, 106]);
        assert_eq!(
            chapters.chapters[1].kind,
            BoundaryKind::Black
        );
        assert_eq!(
            chapters.chapters[2].kind,
            BoundaryKind::Silence
        );
        assert!(chapters.audio.available);
        assert_eq!(chapters.audio.gaps.len(), 1);
    }

    #[test]
    fn leading_and_trailing_black_are_trimmed() {
        let mut pictures = sequence(4, 14);
        pictures.extend(scene(120, 3, 20));
        pictures.extend(sequence(4, 14));
        let chapters = build(&pictures, None, &ChapterSettings::default(), &Timing::default());
        assert_eq!(
            chapters.trims,
            vec![
                TrimMark {
                    first: 0,
                    frames: 14,
                    reason: TrimReason::Black,
                },
                TrimMark {
                    first: 34,
                    frames: 14,
                    reason: TrimReason::Black,
                },
            ]
        );
        assert_eq!(chapters.chapters.len(), 1);
        assert_eq!(chapters.chapters[0].start, 14);
        assert_eq!(chapters.chapters[0].end, 34);
    }

    #[test]
    fn interior_black_separates_chapters_and_is_not_trimmed() {
        let mut pictures = scene(120, 3, 10);
        pictures.extend(sequence(4, 14));
        pictures.extend(scene(90, 5, 10));
        let chapters = build(&pictures, None, &ChapterSettings::default(), &Timing::default());
        assert!(chapters.trims.is_empty());
        let starts: Vec<u32> = chapters.chapters.iter().map(|c| c.start).collect();
        assert_eq!(starts, vec![0, 24]);
        assert_eq!(chapters.chapters[1].kind, BoundaryKind::Black);
    }

    #[test]
    fn interior_black_is_trimmed_when_asked() {
        let mut pictures = scene(120, 3, 10);
        pictures.extend(sequence(4, 14));
        pictures.extend(scene(90, 5, 10));
        let settings = ChapterSettings {
            trim_interior_black: true,
            ..ChapterSettings::default()
        };
        let chapters = build(&pictures, None, &settings, &Timing::default());
        assert_eq!(
            chapters.trims,
            vec![TrimMark {
                first: 10,
                frames: 14,
                reason: TrimReason::Black,
            }]
        );
    }

    #[test]
    fn a_short_black_dip_is_not_a_separator() {
        let mut pictures = scene(120, 3, 10);
        pictures.extend(sequence(4, 6));
        pictures.extend(scene(90, 5, 10));
        let chapters = build(&pictures, None, &ChapterSettings::default(), &Timing::default());
        // The dip is too short to be a separator: nothing is trimmed and no
        // black boundary is measured. The cuts into and out of the dip are
        // real scene changes and stand on their own.
        assert!(chapters.trims.is_empty());
        assert!(chapters
            .boundaries
            .iter()
            .all(|boundary| boundary.kind != BoundaryKind::Black));
        assert!(chapters.audio.gaps.is_empty());
    }

    #[test]
    fn a_silent_head_is_trimmed_and_moves_the_first_chapter() {
        let pictures = scene(120, 3, 120);
        let mut levels = vec![0u32; 400];
        levels.extend(vec![500_000u32; 400]);
        let audio = AudioReading {
            levels,
            note: None,
        };
        let chapters = build(
            &pictures,
            Some(&audio),
            &ChapterSettings::default(),
            &Timing::default(),
        );
        assert_eq!(
            chapters.trims,
            vec![TrimMark {
                first: 0,
                frames: 400,
                reason: TrimReason::Silence,
            }]
        );
        // 400 silent frames are 400 * 256 samples, which at 25 pictures a
        // second is picture 53.
        assert_eq!(chapters.chapters.len(), 1);
        assert_eq!(chapters.chapters[0].start, 53);
    }

    #[test]
    fn a_short_silence_is_not_a_gap() {
        let pictures = scene(120, 3, 120);
        let mut levels = vec![500_000u32; 200];
        levels.extend(vec![0u32; 100]);
        levels.extend(vec![500_000u32; 200]);
        let audio = AudioReading {
            levels,
            note: None,
        };
        let chapters = build(
            &pictures,
            Some(&audio),
            &ChapterSettings::default(),
            &Timing::default(),
        );
        assert!(chapters.audio.gaps.is_empty());
        assert_eq!(chapters.chapters.len(), 1);
    }

    #[test]
    fn chapters_close_together_are_merged() {
        let mut pictures = scene(150, 3, 10);
        pictures.extend(scene(60, 9, 10));
        pictures.extend(scene(200, 13, 20));
        let chapters = build(&pictures, None, &ChapterSettings::default(), &Timing::default());
        let starts: Vec<u32> = chapters.chapters.iter().map(|c| c.start).collect();
        // The second cut stands ten pictures after the first, inside the
        // minimum chapter length, so the chapters merge.
        assert_eq!(starts, vec![0, 10]);
        assert_eq!(chapters.chapters.len(), 2);
    }

    #[test]
    fn an_empty_sequence_builds_no_chapters() {
        let chapters = build(&[], None, &ChapterSettings::default(), &Timing::default());
        assert_eq!(chapters.frames, 0);
        assert!(chapters.chapters.is_empty());
        assert!(chapters.trims.is_empty());
        assert!(!chapters.audio.available);
    }

    #[test]
    fn a_single_picture_builds_one_chapter() {
        let chapters = build(
            &sequence(120, 1),
            None,
            &ChapterSettings::default(),
            &Timing::default(),
        );
        assert_eq!(chapters.chapters.len(), 1);
        assert_eq!(chapters.chapters[0].start, 0);
        assert_eq!(chapters.chapters[0].end, 1);
        assert_eq!(chapters.chapters[0].kind, BoundaryKind::Start);
    }

    #[test]
    fn audio_absent_leaves_video_only_chaptering() {
        let mut pictures = scene(150, 3, 8);
        pictures.extend(scene(60, 9, 8));
        let audio = AudioReading {
            levels: Vec::new(),
            note: Some("The source carries no audio".to_owned()),
        };
        let chapters = build(
            &pictures,
            Some(&audio),
            &ChapterSettings::default(),
            &Timing::default(),
        );
        assert!(!chapters.audio.available);
        assert_eq!(
            chapters.audio.note.as_deref(),
            Some("The source carries no audio")
        );
        assert_eq!(chapters.chapters.len(), 2);
        assert_eq!(chapters.chapters[1].kind, BoundaryKind::Cut);
    }

    #[test]
    fn an_all_black_recording_trims_to_nothing() {
        let chapters = build(
            &sequence(4, 40),
            None,
            &ChapterSettings::default(),
            &Timing::default(),
        );
        assert!(chapters.chapters.is_empty());
        assert_eq!(
            chapters.trims,
            vec![TrimMark {
                first: 0,
                frames: 40,
                reason: TrimReason::Black,
            }]
        );
    }

    // The export.

    #[test]
    fn the_chapter_list_carries_times_kinds_and_a_clean_text_list() {
        let mut pictures = scene(150, 3, 8);
        pictures.extend(scene(60, 9, 8));
        let chapters = build(&pictures, None, &ChapterSettings::default(), &Timing::default());
        let value = chapters.to_value();
        assert_eq!(value["frames"], 16);
        assert_eq!(value["frame_rate"], json!([25, 1]));
        assert_eq!(value["chapters"][0]["start_ms"], 0);
        assert_eq!(value["chapters"][0]["end_ms"], 320);
        assert_eq!(value["chapters"][1]["start_ms"], 320);
        assert_eq!(value["chapters"][1]["kind"], "cut");
        assert_eq!(value["chapters"][1]["title"], Value::Null);
        let lines = chapters.text_lines();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with(" 1. 00:00:00.000 - 00:00:00.320"));
        assert!(lines[1].contains("Untitled"));
    }

    // The peer layer.

    struct Peer {
        body: String,
        seen: Arc<Mutex<Vec<String>>>,
    }

    impl Peer {
        fn new(body: &str) -> (Self, Arc<Mutex<Vec<String>>>) {
            let seen = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    body: body.to_owned(),
                    seen: seen.clone(),
                },
                seen,
            )
        }
    }

    impl Transport for Peer {
        fn send(&self, _provider: &Provider, request: &Request) -> R<Vec<u8>> {
            self.seen
                .lock()
                .unwrap()
                .push(String::from_utf8_lossy(&request.body).into_owned());
            Ok(self.body.clone().into_bytes())
        }
    }

    fn chat(text: &str) -> String {
        json!({"choices": [{"message": {"content": text}}]}).to_string()
    }

    fn peer_provider(capabilities: &[Capability]) -> Provider {
        Provider {
            id: "peer".to_owned(),
            kind: ProviderKind::Chat,
            endpoint: Endpoint::Http {
                url: "http://127.0.0.1:9/peer".to_owned(),
                path: "/v1/chat/completions".to_owned(),
            },
            auth: Auth::None,
            model: None,
            capabilities: capabilities.to_vec(),
            priority: 0,
            enabled: true,
            protocols: Vec::new(),
            oauth: Default::default(),
        }
    }

    fn registry_with(capabilities: &[Capability]) -> Registry {
        Registry {
            enabled: true,
            providers: vec![peer_provider(capabilities)],
        }
    }

    fn measured_facts() -> ChapterFacts {
        let mut pictures = scene(150, 3, 10);
        pictures.extend(sequence(4, 14));
        pictures.extend(scene(90, 5, 10));
        let chapters = build(
            &pictures,
            None,
            &ChapterSettings::default(),
            &Timing::default(),
        );
        ChapterFacts::collect("Home movie".to_owned(), chapters)
    }

    #[test]
    fn the_baseline_needs_no_peer() {
        let facts = measured_facts();
        let verified = name_chapters(&facts, None);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert_eq!(verified.fallback.as_deref(), Some("AI was not asked"));
        assert_eq!(verified.proposal.chapters.len(), 2);
        assert!(verified.proposal.chapters.iter().all(|c| c.title.is_none()));
    }

    #[test]
    fn a_peer_names_every_measured_chapter() {
        let facts = measured_facts();
        let answer = json!({"chapters": [
            {"start": 0, "title": "Opening"},
            {"start": 24, "title": "Main program"},
        ]})
        .to_string();
        let (peer, seen) = Peer::new(&chat(&answer));
        let registry = registry_with(&[Capability::Text]);
        let ai = AiRouter::new(&registry, &peer);
        let verified = name_chapters(&facts, Some(&ai));
        assert_eq!(verified.source, DecisionSource::Refined);
        assert_eq!(verified.proposal.chapters[0].title.as_deref(), Some("Opening"));
        assert_eq!(verified.proposal.chapters[1].title.as_deref(), Some("Main program"));
        assert!(!seen.lock().unwrap().is_empty());
    }

    #[test]
    fn a_peer_cannot_invent_a_chapter() {
        let facts = measured_facts();
        let answer = json!({"chapters": [{"start": 999, "title": "Nowhere"}]}).to_string();
        let (peer, _seen) = Peer::new(&chat(&answer));
        let registry = registry_with(&[Capability::Text]);
        let ai = AiRouter::new(&registry, &peer);
        let verified = name_chapters(&facts, Some(&ai));
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert_eq!(
            verified.fallback.as_deref(),
            Some("The answer named nothing usable")
        );
        assert!(verified.proposal.chapters.iter().all(|c| c.title.is_none()));
    }

    #[test]
    fn a_long_peer_title_is_bounded() {
        let facts = measured_facts();
        let long = "x".repeat(200);
        let answer = json!({"chapters": [{"start": 0, "title": long}]}).to_string();
        let (peer, _seen) = Peer::new(&chat(&answer));
        let registry = registry_with(&[Capability::Text]);
        let ai = AiRouter::new(&registry, &peer);
        let verified = name_chapters(&facts, Some(&ai));
        assert_eq!(verified.source, DecisionSource::Refined);
        assert_eq!(
            verified.proposal.chapters[0].title.as_deref().map(str::len),
            Some(TITLE_MAX)
        );
    }

    #[test]
    fn a_peer_fault_keeps_the_measurement() {
        let facts = measured_facts();
        let (peer, _seen) = Peer::new("not json at all");
        let registry = registry_with(&[Capability::Text]);
        let ai = AiRouter::new(&registry, &peer);
        let verified = name_chapters(&facts, Some(&ai));
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert!(verified.proposal.chapters.iter().all(|c| c.title.is_none()));
    }

    #[test]
    fn the_receipt_names_what_it_put_in_force() {
        let facts = measured_facts();
        let verified = name_chapters(&facts, None);
        let receipt = verified.receipt();
        let line = receipt.line();
        assert!(line.contains("2 chapters"));
        assert!(line.contains("34 frames"));
        assert!(line.contains("without a peer"));
        assert!(!line.contains('\n'));
    }

    // The command line entry.

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "disc-scene-chapters-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    /// A program stream that carries one MPEG-2 video stream and one AC-3
    /// audio stream, the way the pipeline's own fixtures do.
    fn program_stream(frames: usize) -> Vec<u8> {
        let video = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            frame_count: frames as u32,
            aspect: VideoAspect::Ratio4x3,
            telecined: false,
            letterboxed: false,
            luma_level: 16,
        });
        let audio = generate_ac3_stream(frames, crate::media_pipeline::ac3::Ac3Role::Main);
        let mut out = pack_header();
        out.extend_from_slice(&packet(0xE0, &video));
        out.extend_from_slice(&pack_header());
        out.extend_from_slice(&packet(0xC0, &audio));
        out
    }

    /// One MPEG-2 program stream pack header, the fixture's own.
    fn pack_header() -> Vec<u8> {
        let mut out = vec![0x00, 0x00, 0x01, 0xBA];
        out.extend_from_slice(&[0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x00, 0x00, 0x03]);
        out.extend_from_slice(&[0xF8, 0x00, 0x00]);
        out.push(0xF8);
        out
    }

    /// One elementary stream packet with a PES header, the fixture's own.
    fn packet(stream: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0, 0, 1, stream];
        out.extend_from_slice(&((payload.len() + 3) as u16).to_be_bytes());
        out.extend_from_slice(&[0x80, 0x80, 0x00]);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn the_command_names_a_source() {
        let answer = cli(&["disc".to_owned(), "--scene-chapters".to_owned()]).expect("answer");
        assert_eq!(
            serde_json::from_str::<Value>(&answer).expect("json")["error"],
            "Name a source"
        );
        let answer = cli(&[
            "disc".to_owned(),
            "--scene-chapters".to_owned(),
            "/tmp/x.mpg".to_owned(),
            "--frames".to_owned(),
            "0".to_owned(),
        ])
        .expect("answer");
        assert_eq!(
            serde_json::from_str::<Value>(&answer).expect("json")["error"],
            "--frames needs a count"
        );
    }

    #[test]
    fn the_command_builds_a_chapter_list_from_a_source() {
        let _dir = TestDataDir::new("scene-chapters-cli");
        let dir = scratch("cli");
        let path = dir.join("capture.mpg");
        std::fs::write(&path, program_stream(12)).expect("write");
        let args = vec![
            "disc".to_owned(),
            "--scene-chapters".to_owned(),
            path.to_string_lossy().into_owned(),
        ];
        let answer = cli(&args).expect("answer");
        let value: Value = serde_json::from_str(&answer).expect("json");
        assert_eq!(value["label"], "capture");
        assert_eq!(value["source"], "deterministic");
        assert!(value["receipt"].as_str().expect("receipt").contains("chapters"));
        let count = value["chapters"]["chapters"]
            .as_array()
            .expect("chapters")
            .len();
        assert!(count >= 1, "the source must yield at least one chapter");
        assert_eq!(
            value["list"].as_array().expect("list").len(),
            count,
            "the plain list must carry one line per chapter"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}