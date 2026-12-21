//! Pure Rust visual quality control and scene review.
//!
//! The product reviews its own pictures with two properties. First, the
//! deterministic pass runs in full with AI switched off: black frames,
//! frozen frames, combing, block edges, colour bands and crop bounds are
//! all measured from the pictures themselves, every bound is a whole number
//! the product owns, and every finding carries a plain-English receipt.
//! Second, a peer may name the scenes, the title cards and the chapters and
//! confirm the crop. The peer never gates the review and never issues a
//! command: it only refines what the measurement put in force, and when no
//! peer can answer the measurement stands and says so. The peer layer is
//! provider-agnostic: the review asks the configured peers for the
//! capabilities it needs and never names a peer, a model or a company.
//!
//! The command line entry is `--scene-qc <source>`; it decodes the pictures
//! of a source with the in-process pipeline, scans them and reviews them.
//! `--re-encode-plan <reference>` adds the targeted re-encode plan: the
//! pictures of the source are measured against the reference they came from
//! and the micro-GOP stretches that sit below the quality floor are named.

use crate::ai_providers;
use crate::autopilot::{Advisor, AiRouter, DecisionSource, Receipt, VerifiedProposal};
use crate::disc::R;
use crate::media_pipeline::ac3::FRAME_SAMPLES;
use crate::media_pipeline::h264::BaselineH264Decoder;
use crate::media_pipeline::mp4;
use crate::media_pipeline::mpeg2::{DecodedFrame, Mpeg2Reader};
use crate::media_pipeline::ps::{EsKind, PsDemuxer};
use crate::media_pipeline::quality::{measure_sequence, SceneFrame};
use crate::media_pipeline::source::{self, SourceKind};
use crate::media_pipeline::transport;
use serde_json::{json, Value};
use std::cmp::{max, min};
use std::io::Read;
use std::path::{Path, PathBuf};

/// One owned picture the detectors run on. The luma plane is packed at full
/// resolution and the two colour planes at half resolution, exactly as a
/// decoder delivers them. Nothing in the module borrows a picture; a
/// detector never mutates what it measures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    /// Picture width in pixels.
    pub width: u32,
    /// Picture height in lines.
    pub height: u32,
    /// Packed luma plane, one byte per pixel.
    pub luma: Vec<u8>,
    /// Half-resolution colour plane, one byte per two by two block.
    pub cb: Vec<u8>,
    /// The second half-resolution colour plane.
    pub cr: Vec<u8>,
}

impl Picture {
    /// Own a picture from its three planes. The plane sizes are checked so a
    /// malformed picture is refused before a detector ever reads it.
    pub fn new(width: u32, height: u32, luma: Vec<u8>, cb: Vec<u8>, cr: Vec<u8>) -> R<Self> {
        if width == 0 || height == 0 {
            return Err("A picture needs a width and a height".into());
        }
        let area = width as usize * height as usize;
        if luma.len() != area {
            return Err(format!(
                "The luma plane carries {} bytes, the picture needs {area}",
                luma.len()
            ));
        }
        let picture = Self {
            width,
            height,
            luma,
            cb,
            cr,
        };
        let chroma = picture.chroma_width() * ((height + 1) as usize / 2);
        if picture.cb.len() != chroma || picture.cr.len() != chroma {
            return Err(format!(
                "A colour plane carries {} bytes, the picture needs {chroma}",
                picture.cb.len().min(picture.cr.len())
            ));
        }
        Ok(picture)
    }

    /// Own a picture from a decoded frame of the pipeline.
    pub fn from_frame(frame: &DecodedFrame) -> R<Self> {
        let width = u32::try_from(frame.width)
            .map_err(|_| "The picture is wider than the product can measure".to_owned())?;
        let height = u32::try_from(frame.height)
            .map_err(|_| "The picture is taller than the product can measure".to_owned())?;
        let area = width as usize * height as usize;
        let chroma = chroma_area(width, height);
        if frame.y.len() < area || frame.cb.len() < chroma || frame.cr.len() < chroma {
            return Err("The decoded frame is smaller than its header claims".into());
        }
        Self::new(
            width,
            height,
            frame.y[..area].to_vec(),
            frame.cb[..chroma].to_vec(),
            frame.cr[..chroma].to_vec(),
        )
    }

    /// A flat picture at one luma level. A fixture the product uses to prove
    /// a detector stays quiet on a picture with no structure.
    #[cfg(test)]
    pub fn solid(width: u32, height: u32, luma: u8) -> Self {
        Self {
            width,
            height,
            luma: vec![luma; width as usize * height as usize],
            cb: vec![128; chroma_area(width, height)],
            cr: vec![128; chroma_area(width, height)],
        }
    }

    /// A horizontal gradient quantised into a fixed number of bands. With
    /// few bands the picture shows colour banding; with many it is smooth.
    #[cfg(test)]
    pub fn gradient(width: u32, height: u32, bands: usize) -> Self {
        let bands = bands.max(2);
        let mut luma = Vec::with_capacity(width as usize * height as usize);
        for _ in 0..height {
            for x in 0..width {
                let band = x as usize * bands / width as usize;
                let level = 16 + (band * 223) / (bands - 1);
                luma.push(level as u8);
            }
        }
        Self {
            width,
            height,
            luma,
            cb: vec![128; chroma_area(width, height)],
            cr: vec![128; chroma_area(width, height)],
        }
    }

    /// The width of a half-resolution colour plane.
    fn chroma_width(&self) -> usize {
        (self.width + 1) as usize / 2
    }
}

/// The bounds every detector runs inside. Every bound is a whole number so
/// the measurement is deterministic, and none of them needs a peer.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The luma mean at or below which a picture counts as black.
    pub black_luma: u8,
    /// The luma spread a black picture is allowed to keep.
    pub black_spread: u8,
    /// The colour deviation a black picture is allowed to keep.
    pub black_chroma: u8,
    /// The mean picture difference at or below which two pictures count as still.
    pub still_difference: u8,
    /// The still pictures in a row that make a frozen run worth reporting.
    pub frozen_frames: u32,
    /// The same-field to adjacent-row difference ratio at or below which a
    /// picture shows combing.
    pub comb_ratio_percent: u32,
    /// The row difference a combed picture must carry for the ratio to count.
    pub comb_motion: u32,
    /// The coherent strong edges a picture must carry for the ratio to count.
    pub comb_edges: u32,
    /// The pixel difference at which a pixel counts as jumping.
    pub comb_jump_level: u8,
    /// The share of a row that must jump for the boundary to count as a strong edge.
    pub comb_jump_percent: u32,
    /// The ratio at which block edges stand out above interior detail.
    pub block_ratio_percent: u32,
    /// The edge energy a blocked picture must carry for the ratio to count.
    pub block_edge_floor: u32,
    /// The share of a picture that sits in flat runs before banding is considered.
    pub band_plateau_percent: u32,
    /// The band steps per thousand pixels that make a banded picture.
    pub band_steps: u32,
    /// The length of a run of equal pixels that counts as a band.
    pub band_run_min: u32,
    /// The luma mean at or below which a border row counts as black.
    pub border_luma: u8,
    /// The luma spread a border row is allowed to keep.
    pub border_spread: u8,
    /// The picture difference at which a scene change is reported, relative
    /// to the mean change.
    pub scene_change_percent: u32,
    /// The pictures a scene change must stand apart from the last one.
    pub scene_gap: u32,
    /// The still pictures in a row that can carry a title card.
    pub title_frames: u32,
    /// The strong-edge pixels a title card must carry.
    pub title_edge_pixels: u32,
    /// The frames a micro-GOP holds: the unit the re-encode plan names. The
    /// unit is smaller than the product's own group of pictures so that a
    /// re-encode stays targeted at the frames that sit below the floor.
    pub micro_gop_frames: u32,
    /// The sample magnitude at or above which a decoded sample counts as
    /// driven to the ceiling. Full scale of a signed sixteen bit sample is
    /// 32767, so a sample at that magnitude has no headroom left.
    pub clip_ceiling: i32,
    /// The share of a decoded frame's samples that must sit at the ceiling
    /// before the frame counts as clipped.
    pub clip_percent: u32,
    /// The decoded frames in a row that must clip before the clipping is
    /// reported rather than counted as a single over.
    pub clip_frames: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            black_luma: 24,
            black_spread: 12,
            black_chroma: 12,
            still_difference: 2,
            frozen_frames: 5,
            comb_ratio_percent: 130,
            comb_motion: 2,
            comb_edges: 4,
            comb_jump_level: 48,
            comb_jump_percent: 70,
            block_ratio_percent: 150,
            block_edge_floor: 3,
            band_plateau_percent: 40,
            band_steps: 4,
            band_run_min: 4,
            border_luma: 24,
            border_spread: 12,
            scene_change_percent: 250,
            scene_gap: 4,
            title_frames: 3,
            title_edge_pixels: 64,
            micro_gop_frames: 8,
            clip_ceiling: CLIP_CEILING,
            clip_percent: 1,
            clip_frames: 2,
        }
    }
}

/// The size of a half-resolution colour plane.
fn chroma_area(width: u32, height: u32) -> usize {
    ((width + 1) / 2) as usize * ((height + 1) / 2) as usize
}

/// A rounded integer division.
fn round_div(value: u64, count: u64) -> u32 {
    if count == 0 {
        return 0;
    }
    ((value * 2 + count) / (count * 2)) as u32
}

/// The mean luma of a picture, rounded.
fn mean_luma(picture: &Picture) -> u32 {
    let sum: u64 = picture.luma.iter().map(|&v| u64::from(v)).sum();
    round_div(sum, picture.luma.len() as u64)
}

/// The floor and ceiling luma of a picture.
fn luma_spread(picture: &Picture) -> (u8, u8) {
    let mut floor = u8::MAX;
    let mut ceiling = 0u8;
    for &value in &picture.luma {
        floor = floor.min(value);
        ceiling = ceiling.max(value);
    }
    (floor, ceiling)
}

/// The mean colour deviation of a picture from neutral.
fn chroma_deviation(picture: &Picture) -> u32 {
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
    round_div(du + dv, (picture.cb.len() + picture.cr.len()) as u64)
}

/// The sum of the absolute differences of two equal-length planes.
fn sum_abs_diff(left: &[u8], right: &[u8]) -> u64 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| u64::from(a.abs_diff(b)))
        .sum()
}

/// The mean absolute difference between two pictures, over all three planes.
/// Pictures of different sizes differ as much as pictures can.
fn picture_difference(left: &Picture, right: &Picture) -> u32 {
    if left.width != right.width || left.height != right.height {
        return u32::MAX;
    }
    let dy = round_div(sum_abs_diff(&left.luma, &right.luma), left.luma.len() as u64);
    let du = round_div(sum_abs_diff(&left.cb, &right.cb), left.cb.len() as u64);
    let dv = round_div(sum_abs_diff(&left.cr, &right.cr), left.cr.len() as u64);
    (dy + du + dv) / 3
}

/// The count of horizontal pixel adjacencies that jump by at least one level:
/// how much detail the picture carries.
fn edge_pixels(picture: &Picture, level: u8) -> u32 {
    let mut count = 0u32;
    for row in picture.luma.chunks(picture.width as usize) {
        for pair in row.windows(2) {
            if pair[0].abs_diff(pair[1]) >= level {
                count += 1;
            }
        }
    }
    count
}

/// Whether a picture is black: low mean, little spread, neutral colour.
fn is_black(picture: &Picture, settings: &Settings) -> bool {
    let (floor, ceiling) = luma_spread(picture);
    mean_luma(picture) <= u32::from(settings.black_luma)
        && u32::from(ceiling) - u32::from(floor) <= u32::from(settings.black_spread)
        && chroma_deviation(picture) <= u32::from(settings.black_chroma)
}

/// Group the pictures that cross one bound into runs of consecutive ones.
fn group_runs(flags: &[bool]) -> Vec<(u32, u32)> {
    let mut runs = Vec::new();
    let mut start: Option<u32> = None;
    for (index, &flag) in flags.iter().enumerate() {
        if flag {
            if start.is_none() {
                start = Some(index as u32);
            }
        } else if let Some(first) = start.take() {
            runs.push((first, index as u32 - first));
        }
    }
    if let Some(first) = start {
        runs.push((first, flags.len() as u32 - first));
    }
    runs
}

/// A run of pictures, counted from the first one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    /// The first picture of the run.
    pub first: u32,
    /// How many pictures the run holds.
    pub frames: u32,
}

impl Run {
    /// The last picture of the run.
    pub fn last(&self) -> u32 {
        self.first + self.frames - 1
    }
}

/// A run of black pictures and the luma mean it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlackRun {
    /// The run of black pictures.
    pub run: Run,
    /// The highest luma mean any picture of the run carries.
    pub mean_luma: u16,
}

/// A run of pictures that hold still and the difference they keep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrozenRun {
    /// The run of still pictures.
    pub run: Run,
    /// The largest difference between two pictures of the run.
    pub difference: u16,
}

/// A run of pictures that comb and the ratio they keep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CombiningRun {
    /// The run of combed pictures.
    pub run: Run,
    /// The mean same-field to adjacent-row ratio of the run.
    pub ratio_percent: u32,
    /// The mean row difference the run carries.
    pub motion: u32,
}

/// A run of pictures with block edges standing out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockingRun {
    /// The run of blocked pictures.
    pub run: Run,
    /// The grid the block edges stand on.
    pub grid: u16,
    /// The mean ratio of block edges to interior detail.
    pub ratio_percent: u32,
}

/// A run of pictures that break into bands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BandingRun {
    /// The run of banded pictures.
    pub run: Run,
    /// The mean share of the picture that sits in flat bands.
    pub plateau_percent: u32,
    /// The mean band steps per thousand pixels.
    pub steps_per_kpixel: u32,
}

/// The maximal runs of still pictures, as index ranges.
fn still_runs(pictures: &[Picture], settings: &Settings) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    if pictures.len() < 2 {
        return runs;
    }
    let mut start = 0usize;
    let mut end = 1usize;
    while end < pictures.len() {
        if picture_difference(&pictures[end - 1], &pictures[end])
            <= u32::from(settings.still_difference)
        {
            end += 1;
        } else {
            runs.push((start, end));
            start = end;
            end += 1;
        }
    }
    runs.push((start, end));
    runs
}

/// The runs of black pictures.
pub fn black_runs(pictures: &[Picture], settings: &Settings) -> Vec<BlackRun> {
    let flags: Vec<bool> = pictures.iter().map(|p| is_black(p, settings)).collect();
    group_runs(&flags)
        .into_iter()
        .map(|(first, frames)| {
            let slice = &pictures[first as usize..(first + frames) as usize];
            let mean = slice
                .iter()
                .map(|p| mean_luma(p).min(u32::from(u16::MAX)) as u16)
                .max()
                .unwrap_or(0);
            BlackRun {
                run: Run { first, frames },
                mean_luma: mean,
            }
        })
        .collect()
}

/// The runs of pictures that hold still. A run that is entirely black is
/// left to the black detector; a run shorter than the bound is not a freeze.
pub fn frozen_runs(pictures: &[Picture], settings: &Settings) -> Vec<FrozenRun> {
    still_runs(pictures, settings)
        .into_iter()
        .filter(|(first, end)| *end - *first >= settings.frozen_frames as usize)
        .filter(|(first, end)| !pictures[*first..*end].iter().all(|p| is_black(p, settings)))
        .map(|(first, end)| {
            let slice = &pictures[first..end];
            let mut difference = 0u16;
            for pair in slice.windows(2) {
                let value = picture_difference(&pair[0], &pair[1]).min(u32::from(u16::MAX));
                difference = difference.max(value as u16);
            }
            FrozenRun {
                run: Run {
                    first: first as u32,
                    frames: (end - first) as u32,
                },
                difference,
            }
        })
        .collect()
}

/// What one picture measures of combing.
struct CombMeasurement {
    /// The mean adjacent-row difference the picture carries.
    motion: u32,
    /// The same-field difference as a share of the adjacent-row difference.
    ratio_percent: u32,
    /// The boundaries where at least the configured share of the row jumps.
    edges: u32,
}

/// Measure combing on one picture. Rows of the same field stand one frame
/// period apart in time and carry no motion; adjacent rows straddle the two
/// fields and carry the motion. On a progressive picture the same-field
/// difference is about twice the adjacent-row difference; on a combed one
/// the motion pulls the ratio down. A picture of pure noise has no coherent
/// edge for the ratio to read, so the edge floor keeps it honest.
fn comb_measurement(picture: &Picture, settings: &Settings) -> CombMeasurement {
    let width = picture.width as usize;
    let height = picture.height as usize;
    if width < 2 || height < 3 {
        return CombMeasurement {
            motion: 0,
            ratio_percent: 0,
            edges: 0,
        };
    }
    let jump_level = u64::from(settings.comb_jump_level);
    let mut cross_sum = 0u64;
    let mut same_sum = 0u64;
    let mut edges = 0u32;
    let boundaries = height - 2;
    for y in 0..boundaries {
        let row0 = &picture.luma[y * width..(y + 1) * width];
        let row1 = &picture.luma[(y + 1) * width..(y + 2) * width];
        let row2 = &picture.luma[(y + 2) * width..(y + 3) * width];
        let mut cross = 0u64;
        let mut same = 0u64;
        let mut jump = 0u32;
        for x in 0..width {
            let d1 = u64::from(row0[x].abs_diff(row1[x]));
            let d2 = u64::from(row0[x].abs_diff(row2[x]));
            cross += d1;
            same += d2;
            if d1 >= jump_level {
                jump += 1;
            }
        }
        cross_sum += cross;
        same_sum += same;
        if u64::from(jump) * 100 >= u64::from(settings.comb_jump_percent) * width as u64 {
            edges += 1;
        }
    }
    let area = (boundaries * width) as u64;
    let motion = round_div(cross_sum, area);
    let same = round_div(same_sum, area);
    let ratio_percent = if motion == 0 { 0 } else { (same * 100) / motion };
    CombMeasurement {
        motion,
        ratio_percent,
        edges,
    }
}

/// The runs of pictures that comb.
pub fn combing_runs(pictures: &[Picture], settings: &Settings) -> Vec<CombiningRun> {
    let flags: Vec<bool> = pictures
        .iter()
        .map(|p| {
            let measurement = comb_measurement(p, settings);
            measurement.motion >= settings.comb_motion
                && measurement.edges >= settings.comb_edges
                && measurement.ratio_percent <= settings.comb_ratio_percent
        })
        .collect();
    group_runs(&flags)
        .into_iter()
        .map(|(first, frames)| {
            let slice = &pictures[first as usize..(first + frames) as usize];
            let measurements: Vec<CombMeasurement> =
                slice.iter().map(|p| comb_measurement(p, settings)).collect();
            let ratio = round_div(
                measurements.iter().map(|m| u64::from(m.ratio_percent)).sum(),
                measurements.len() as u64,
            );
            let motion = round_div(
                measurements.iter().map(|m| u64::from(m.motion)).sum(),
                measurements.len() as u64,
            );
            CombiningRun {
                run: Run { first, frames },
                ratio_percent: ratio,
                motion,
            }
        })
        .collect()
}

/// What one picture measures of blocking at one grid size.
struct BlockMeasurement {
    /// The grid the measurement ran on.
    grid: u16,
    /// The block edges as a share of the interior detail.
    ratio_percent: u32,
    /// The mean edge energy the picture carries.
    edge_mean: u32,
}

/// Measure blocking at one grid size. Block edges are the pixel
/// adjacencies that fall on the grid; interior detail is everything else.
fn block_measurement(picture: &Picture, grid: u32) -> BlockMeasurement {
    let width = picture.width as usize;
    let height = picture.height as usize;
    if width < 2 || height < 2 {
        return BlockMeasurement {
            grid: grid as u16,
            ratio_percent: 0,
            edge_mean: 0,
        };
    }
    let mut edge_sum = 0u64;
    let mut edge_count = 0u64;
    let mut inner_sum = 0u64;
    let mut inner_count = 0u64;
    for y in 0..height {
        let row = &picture.luma[y * width..(y + 1) * width];
        for x in 1..width {
            let difference = u64::from(row[x].abs_diff(row[x - 1]));
            if x as u32 % grid == 0 {
                edge_sum += difference;
                edge_count += 1;
            } else {
                inner_sum += difference;
                inner_count += 1;
            }
        }
    }
    for y in 1..height {
        for x in 0..width {
            let difference =
                u64::from(picture.luma[y * width + x].abs_diff(picture.luma[(y - 1) * width + x]));
            if y as u32 % grid == 0 {
                edge_sum += difference;
                edge_count += 1;
            } else {
                inner_sum += difference;
                inner_count += 1;
            }
        }
    }
    let edge_mean = round_div(edge_sum, edge_count);
    let inner_mean = round_div(inner_sum, inner_count);
    let ratio_percent = if inner_mean == 0 {
        if edge_mean == 0 {
            0
        } else {
            1000
        }
    } else {
        min(1000, (edge_mean * 100) / inner_mean)
    };
    BlockMeasurement {
        grid: grid as u16,
        ratio_percent,
        edge_mean,
    }
}

/// Measure blocking on one picture at the two grids the product knows: the
/// 16-pixel grid of MPEG-2 and the 8-pixel grid of newer codecs. The grid
/// whose edges stand out the most is the one reported.
fn blocking(picture: &Picture) -> BlockMeasurement {
    let eight = block_measurement(picture, 8);
    let sixteen = block_measurement(picture, 16);
    if eight.ratio_percent >= sixteen.ratio_percent {
        eight
    } else {
        sixteen
    }
}

/// The runs of pictures with block edges standing out.
pub fn blocking_runs(pictures: &[Picture], settings: &Settings) -> Vec<BlockingRun> {
    let flags: Vec<bool> = pictures.iter().map(|p| {
        let measurement = blocking(p);
        measurement.ratio_percent >= settings.block_ratio_percent
            && measurement.edge_mean >= settings.block_edge_floor
    }).collect();
    group_runs(&flags)
        .into_iter()
        .map(|(first, frames)| {
            let slice = &pictures[first as usize..(first + frames) as usize];
            let measurements: Vec<BlockMeasurement> = slice.iter().map(blocking).collect();
            let ratio = round_div(
                measurements.iter().map(|m| u64::from(m.ratio_percent)).sum(),
                measurements.len() as u64,
            );
            let strongest = measurements
                .iter()
                .max_by_key(|m| m.ratio_percent)
                .map(|m| m.grid)
                .unwrap_or(16);
            BlockingRun {
                run: Run { first, frames },
                grid: strongest,
                ratio_percent: ratio,
            }
        })
        .collect()
}

/// The pixels that sit in flat runs and the band steps along one line.
fn band_line(line: &[u8], run_min: usize, plateau: &mut u64, steps: &mut u64) {
    if line.is_empty() {
        return;
    }
    let mut run = 1usize;
    let mut previous = line[0];
    for &value in &line[1..] {
        if value == previous {
            run += 1;
        } else {
            if run >= run_min {
                *plateau += run as u64;
            }
            if previous.abs_diff(value) >= 2 {
                *steps += 1;
            }
            run = 1;
            previous = value;
        }
    }
    if run >= run_min {
        *plateau += run as u64;
    }
}

/// The pixels that sit in flat runs and the band steps along one axis. The
/// row axis reads horizontal bands; the column axis reads vertical ones.
fn axis_bands(picture: &Picture, settings: &Settings, along_rows: bool) -> (u64, u64) {
    let width = picture.width as usize;
    let run_min = (settings.band_run_min as usize).max(2);
    let mut plateau = 0u64;
    let mut steps = 0u64;
    if along_rows {
        for row in picture.luma.chunks(width) {
            band_line(row, run_min, &mut plateau, &mut steps);
        }
    } else {
        for x in 0..width {
            let column: Vec<u8> = picture
                .luma
                .iter()
                .step_by(width)
                .skip(x)
                .take(picture.height as usize)
                .copied()
                .collect();
            band_line(&column, run_min, &mut plateau, &mut steps);
        }
    }
    (plateau, steps)
}

/// Measure banding on one picture. A quantised gradient leaves long runs of
/// equal pixels separated by real steps; a flat picture leaves runs but no
/// steps; a smooth gradient leaves neither. The axis with the stronger band
/// structure is the one reported.
fn band_measurement(picture: &Picture, settings: &Settings) -> (u32, u32) {
    let (row_plateau, row_steps) = axis_bands(picture, settings, true);
    let (col_plateau, col_steps) = axis_bands(picture, settings, false);
    let area = (picture.width * picture.height) as u64;
    let (plateau, steps) = if row_plateau > col_plateau
        || (row_plateau == col_plateau && row_steps >= col_steps)
    {
        (row_plateau, row_steps)
    } else {
        (col_plateau, col_steps)
    };
    (
        round_div(plateau * 100, area),
        round_div(steps * 1000, area),
    )
}

/// The runs of pictures that break into bands.
pub fn banding_runs(pictures: &[Picture], settings: &Settings) -> Vec<BandingRun> {
    let flags: Vec<bool> = pictures
        .iter()
        .map(|p| {
            let (plateau, steps) = band_measurement(p, settings);
            plateau >= settings.band_plateau_percent && steps >= settings.band_steps
        })
        .collect();
    group_runs(&flags)
        .into_iter()
        .map(|(first, frames)| {
            let slice = &pictures[first as usize..(first + frames) as usize];
            let measurements: Vec<(u32, u32)> =
                slice.iter().map(|p| band_measurement(p, settings)).collect();
            let plateau = round_div(
                measurements.iter().map(|m| u64::from(m.0)).sum(),
                measurements.len() as u64,
            );
            let steps = round_div(
                measurements.iter().map(|m| u64::from(m.1)).sum(),
                measurements.len() as u64,
            );
            BandingRun {
                run: Run { first, frames },
                plateau_percent: plateau,
                steps_per_kpixel: steps,
            }
        })
        .collect()
}

/// The black borders around the picture content of one frame.
fn frame_borders(picture: &Picture, settings: &Settings) -> Borders {
    let width = picture.width as usize;
    let height = picture.height as usize;
    let row_is_border = |y: usize| -> bool {
        let row = &picture.luma[y * width..(y + 1) * width];
        let mean = round_div(row.iter().map(|&v| u64::from(v)).sum::<u64>(), width as u64);
        let floor = row.iter().min().copied().unwrap_or(0);
        let ceiling = row.iter().max().copied().unwrap_or(0);
        mean <= u32::from(settings.border_luma)
            && u32::from(ceiling) - u32::from(floor) <= u32::from(settings.border_spread)
    };
    let column_is_border = |x: usize| -> bool {
        let mut sum = 0u64;
        let mut floor = u8::MAX;
        let mut ceiling = 0u8;
        for y in 0..height {
            let value = picture.luma[y * width + x];
            sum += u64::from(value);
            floor = floor.min(value);
            ceiling = ceiling.max(value);
        }
        let mean = round_div(sum, height as u64);
        mean <= u32::from(settings.border_luma)
            && u32::from(ceiling) - u32::from(floor) <= u32::from(settings.border_spread)
    };
    let mut top = 0usize;
    while top < height && row_is_border(top) {
        top += 1;
    }
    let mut bottom = 0usize;
    while bottom < height && row_is_border(height - 1 - bottom) {
        bottom += 1;
    }
    let mut left = 0usize;
    while left < width && column_is_border(left) {
        left += 1;
    }
    let mut right = 0usize;
    while right < width && column_is_border(width - 1 - right) {
        right += 1;
    }
    Borders {
        top: top as u32,
        bottom: bottom as u32,
        left: left as u32,
        right: right as u32,
    }
}

/// The borders most content frames carry. Black frames carry no border
/// information, so they are left out, and a border that most frames do not
/// carry is not a crop. A border past 45 percent of the picture is not a
/// border either; it is a picture that is mostly black.
pub fn crop_bounds(pictures: &[Picture], settings: &Settings) -> Option<Borders> {
    let content: Vec<Borders> = pictures
        .iter()
        .filter(|p| !is_black(p, settings))
        .map(|p| frame_borders(p, settings))
        .collect();
    if content.is_empty() {
        return None;
    }
    let width = pictures[0].width;
    let height = pictures[0].height;
    let median = |side: fn(&Borders) -> u32| -> u32 {
        let mut values: Vec<u32> = content.iter().map(|b| side(b)).collect();
        values.sort_unstable();
        values[(values.len() - 1) / 2]
    };
    let cap = |value: u32, dimension: u32| {
        if value * 20 > dimension * 9 {
            0
        } else {
            value
        }
    };
    let borders = Borders {
        top: cap(median(|b| b.top), height),
        bottom: cap(median(|b| b.bottom), height),
        left: cap(median(|b| b.left), width),
        right: cap(median(|b| b.right), width),
    };
    if borders.is_empty() {
        None
    } else {
        Some(borders)
    }
}

/// The black borders around the picture content.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Borders {
    /// Lines of black at the top.
    pub top: u32,
    /// Lines of black at the bottom.
    pub bottom: u32,
    /// Columns of black at the left.
    pub left: u32,
    /// Columns of black at the right.
    pub right: u32,
}

impl Borders {
    /// Whether the picture carries no borders at all.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// What kind of crop the borders make.
    pub fn kind(&self) -> CropKind {
        let vertical = self.top > 0 || self.bottom > 0;
        let horizontal = self.left > 0 || self.right > 0;
        match (vertical, horizontal) {
            (true, true) => CropKind::LetterboxAndPillarbox,
            (true, false) => CropKind::Letterbox,
            (false, true) => CropKind::Pillarbox,
            (false, false) => CropKind::None,
        }
    }

    /// The borders as JSON.
    pub fn to_value(&self) -> Value {
        json!({"top": self.top, "bottom": self.bottom, "left": self.left, "right": self.right})
    }
}

/// The shape of a crop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CropKind {
    /// No borders at all.
    None,
    /// Black bars at the top and the bottom.
    Letterbox,
    /// Black bars at the left and the right.
    Pillarbox,
    /// Both at once.
    LetterboxAndPillarbox,
}

impl CropKind {
    /// The name the product uses for the shape.
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Letterbox => "letterbox",
            Self::Pillarbox => "pillarbox",
            Self::LetterboxAndPillarbox => "letterbox-and-pillarbox",
        }
    }
}

/// The kind of a finding.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Defect {
    /// Pictures that carry no picture at all.
    BlackFrames,
    /// Pictures that hold still for a run of frames.
    FrozenFrames,
    /// Rows of the same field that comb against each other.
    Combing,
    /// Block edges that stand out of the picture.
    Macroblocking,
    /// Smooth areas that break into bands.
    ColorBanding,
    /// Black borders around the picture content.
    CropBounds,
    /// Sound that was driven past full scale and held at the ceiling.
    Clipping,
}

impl Defect {
    /// Every kind of defect, in a fixed order, so reports are stable.
    pub const ALL: [Defect; 7] = [
        Self::BlackFrames,
        Self::FrozenFrames,
        Self::Combing,
        Self::Macroblocking,
        Self::ColorBanding,
        Self::CropBounds,
        Self::Clipping,
    ];

    /// The name the product uses for the defect.
    pub fn name(self) -> &'static str {
        match self {
            Self::BlackFrames => "black-frames",
            Self::FrozenFrames => "frozen-frames",
            Self::Combing => "combing",
            Self::Macroblocking => "macroblocking",
            Self::ColorBanding => "color-banding",
            Self::CropBounds => "crop-bounds",
            Self::Clipping => "clipping",
        }
    }

    /// Read a defect name back.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "black-frames" | "black" => Self::BlackFrames,
            "frozen-frames" | "frozen" => Self::FrozenFrames,
            "combing" | "interlace" | "interlacing" => Self::Combing,
            "macroblocking" | "blocking" | "blocks" => Self::Macroblocking,
            "color-banding" | "banding" => Self::ColorBanding,
            "crop-bounds" | "crop" | "borders" => Self::CropBounds,
            "clipping" | "clip" | "over" => Self::Clipping,
            _ => return None,
        })
    }
}

/// One finding with the measurement that caused it.
#[derive(Clone, Debug, PartialEq)]
pub enum Finding {
    /// A run of pictures that carry no picture.
    BlackFrames { run: Run, mean_luma: u16 },
    /// A run of pictures that hold still.
    FrozenFrames { run: Run, difference: u16 },
    /// A run of pictures that comb.
    Combing {
        run: Run,
        ratio_percent: u32,
        motion: u32,
    },
    /// A run of pictures with block edges standing out.
    Macroblocking {
        run: Run,
        grid: u16,
        ratio_percent: u32,
    },
    /// A run of pictures that break into bands.
    ColorBanding {
        run: Run,
        plateau_percent: u32,
        steps_per_kpixel: u32,
    },
    /// Black borders around the picture content.
    CropBounds {
        borders: Borders,
        content_width: u32,
        content_height: u32,
    },
    /// A run of decoded frames whose sound reached the ceiling.
    AudioClipping {
        run: Run,
        peak: i32,
        clipped: u64,
        samples: u64,
    },
}

impl Finding {
    /// The kind of the finding.
    pub fn defect(&self) -> Defect {
        match self {
            Self::BlackFrames { .. } => Defect::BlackFrames,
            Self::FrozenFrames { .. } => Defect::FrozenFrames,
            Self::Combing { .. } => Defect::Combing,
            Self::Macroblocking { .. } => Defect::Macroblocking,
            Self::ColorBanding { .. } => Defect::ColorBanding,
            Self::CropBounds { .. } => Defect::CropBounds,
            Self::AudioClipping { .. } => Defect::Clipping,
        }
    }

    /// The run of pictures the finding covers, when it covers one.
    pub fn run(&self) -> Option<Run> {
        match self {
            Self::BlackFrames { run, .. }
            | Self::FrozenFrames { run, .. }
            | Self::Combing { run, .. }
            | Self::Macroblocking { run, .. }
            | Self::ColorBanding { run, .. }
            | Self::AudioClipping { run, .. } => Some(*run),
            Self::CropBounds { .. } => None,
        }
    }

    /// The one line that says what the finding measured.
    pub fn receipt(&self) -> Receipt {
        Receipt::new(&match self {
            Self::BlackFrames { run, mean_luma } => format!(
                "Frames {} to {} are black: the mean luma stays at {mean_luma}.",
                run.first, run.last()
            ),
            Self::FrozenFrames { run, difference } => format!(
                "The picture holds still from frame {} for {} frames; the pictures differ by at most {difference} levels.",
                run.first, run.frames
            ),
            Self::Combing {
                run,
                ratio_percent,
                ..
            } => format!(
                "Frames {} to {} show combing: rows of the same field differ {ratio_percent} percent of the adjacent-row difference.",
                run.first, run.last()
            ),
            Self::Macroblocking {
                run,
                grid,
                ratio_percent,
            } => format!(
                "Frames {} to {} show block edges at the {grid}-pixel grid: edges stand {ratio_percent} percent of the interior detail.",
                run.first, run.last()
            ),
            Self::ColorBanding {
                run,
                plateau_percent,
                steps_per_kpixel,
            } => format!(
                "Frames {} to {} break into bands: {plateau_percent} percent of the picture sits in flat bands with {steps_per_kpixel} steps per thousand pixels.",
                run.first, run.last()
            ),
            Self::CropBounds {
                borders,
                content_width,
                content_height,
            } => format!(
                "The picture carries {} borders: {} at the top, {} at the bottom, {} at the left and {} at the right; the content is {content_width} by {content_height}.",
                borders.kind().name(),
                borders.top,
                borders.bottom,
                borders.left,
                borders.right
            ),
            Self::AudioClipping {
                run,
                peak,
                clipped,
                samples,
            } => format!(
                "The sound from decoded frame {} to {} is driven to the ceiling: the peak holds at {peak} and {clipped} of {samples} samples sit at full scale.",
                run.first,
                run.last(),
            ),
        })
    }

    /// The finding as JSON.
    pub fn to_value(&self) -> Value {
        let mut value = match self {
            Self::BlackFrames { run, mean_luma } => json!({
                "defect": self.defect().name(),
                "first": run.first,
                "frames": run.frames,
                "mean_luma": mean_luma,
            }),
            Self::FrozenFrames { run, difference } => json!({
                "defect": self.defect().name(),
                "first": run.first,
                "frames": run.frames,
                "difference": difference,
            }),
            Self::Combing {
                run,
                ratio_percent,
                motion,
            } => json!({
                "defect": self.defect().name(),
                "first": run.first,
                "frames": run.frames,
                "ratio_percent": ratio_percent,
                "motion": motion,
            }),
            Self::Macroblocking {
                run,
                grid,
                ratio_percent,
            } => json!({
                "defect": self.defect().name(),
                "first": run.first,
                "frames": run.frames,
                "grid": grid,
                "ratio_percent": ratio_percent,
            }),
            Self::ColorBanding {
                run,
                plateau_percent,
                steps_per_kpixel,
            } => json!({
                "defect": self.defect().name(),
                "first": run.first,
                "frames": run.frames,
                "plateau_percent": plateau_percent,
                "steps_per_kpixel": steps_per_kpixel,
            }),
            Self::CropBounds {
                borders,
                content_width,
                content_height,
            } => json!({
                "defect": self.defect().name(),
                "borders": borders.to_value(),
                "kind": borders.kind().name(),
                "content_width": content_width,
                "content_height": content_height,
            }),
            Self::AudioClipping {
                run,
                peak,
                clipped,
                samples,
            } => json!({
                "defect": self.defect().name(),
                "first": run.first,
                "frames": run.frames,
                "peak": peak,
                "clipped": clipped,
                "samples": samples,
            }),
        };
        value["receipt"] = json!(self.receipt().line());
        value
    }
}

/// What one pass over a sequence of pictures found.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// How many pictures were examined.
    pub frames: u32,
    /// Every finding, in scan order.
    pub findings: Vec<Finding>,
}

impl Report {
    /// Whether the report carries a finding of one kind.
    pub fn finds(&self, defect: Defect) -> bool {
        self.findings.iter().any(|f| f.defect() == defect)
    }

    /// The findings of one kind.
    pub fn findings_of(&self, defect: Defect) -> Vec<&Finding> {
        self.findings
            .iter()
            .filter(|f| f.defect() == defect)
            .collect()
    }

    /// The one line that says what the pass found.
    pub fn receipt(&self) -> Receipt {
        if self.findings.is_empty() {
            return Receipt::new(&format!(
                "Scanned {} pictures: nothing found.",
                self.frames
            ));
        }
        let mut parts = Vec::new();
        for defect in Defect::ALL {
            if !self.finds(defect) {
                continue;
            }
            let found = self.findings_of(defect);
            parts.push(describe_defect(defect, &found));
        }
        Receipt::new(&format!(
            "Scanned {} pictures: {}.",
            self.frames,
            parts.join("; ")
        ))
    }
}

/// What one kind of finding says about the pass.
fn describe_defect(defect: Defect, found: &[&Finding]) -> String {
    let pictures: u32 = found.iter().filter_map(|f| f.run()).map(|r| r.frames).sum();
    match defect {
        Defect::BlackFrames => format!("{} black runs over {pictures} pictures", found.len()),
        Defect::FrozenFrames => format!("{} frozen runs over {pictures} pictures", found.len()),
        Defect::Combing => format!("combing over {pictures} pictures"),
        Defect::Macroblocking => format!("block edges over {pictures} pictures"),
        Defect::ColorBanding => format!("bands over {pictures} pictures"),
        Defect::CropBounds => "borders around the content".to_owned(),
        Defect::Clipping => format!("clipping over {pictures} decoded frames"),
    }
}

/// Scan a sequence of pictures and report every defect the bounds find.
/// The pass runs in full with AI switched off: no peer is asked for
/// anything here.
pub fn scan(pictures: &[Picture], settings: &Settings) -> Report {
    let mut findings = Vec::new();
    for run in black_runs(pictures, settings) {
        findings.push(Finding::BlackFrames {
            run: run.run,
            mean_luma: run.mean_luma,
        });
    }
    for run in frozen_runs(pictures, settings) {
        findings.push(Finding::FrozenFrames {
            run: run.run,
            difference: run.difference,
        });
    }
    for run in combing_runs(pictures, settings) {
        findings.push(Finding::Combing {
            run: run.run,
            ratio_percent: run.ratio_percent,
            motion: run.motion,
        });
    }
    for run in blocking_runs(pictures, settings) {
        findings.push(Finding::Macroblocking {
            run: run.run,
            grid: run.grid,
            ratio_percent: run.ratio_percent,
        });
    }
    for run in banding_runs(pictures, settings) {
        findings.push(Finding::ColorBanding {
            run: run.run,
            plateau_percent: run.plateau_percent,
            steps_per_kpixel: run.steps_per_kpixel,
        });
    }
    if let Some(borders) = crop_bounds(pictures, settings) {
        let width = pictures[0].width;
        let height = pictures[0].height;
        findings.push(Finding::CropBounds {
            borders,
            content_width: width.saturating_sub(borders.left + borders.right),
            content_height: height.saturating_sub(borders.top + borders.bottom),
        });
    }
    Report {
        frames: pictures.len() as u32,
        findings,
    }
}

/// The scene boundaries a sequence carries: the first picture of every new
/// scene. A cut is a picture difference that stands well above the mean
/// difference of the sequence and stands apart from the last cut.
pub fn scene_starts(pictures: &[Picture], settings: &Settings) -> Vec<u32> {
    if pictures.is_empty() {
        return Vec::new();
    }
    let mut starts = vec![0u32];
    if pictures.len() < 2 {
        return starts;
    }
    let mut differences = Vec::with_capacity(pictures.len() - 1);
    for pair in pictures.windows(2) {
        differences.push(picture_difference(&pair[0], &pair[1]));
    }
    let baseline = round_div(
        differences.iter().map(|&d| u64::from(d)).sum(),
        differences.len() as u64,
    );
    let threshold = max(baseline.saturating_mul(settings.scene_change_percent) / 100, 16);
    let mut last = 0u32;
    for (index, &difference) in differences.iter().enumerate() {
        let boundary = index as u32 + 1;
        if difference >= threshold && boundary - last >= settings.scene_gap {
            starts.push(boundary);
            last = boundary;
        }
    }
    starts
}

/// A title card the measurement found: a still, text-rich stretch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TitleCard {
    /// The run of still pictures the card holds.
    pub run: Run,
    /// The strong-edge pixels the run carries.
    pub edges: u32,
}

/// The title cards a sequence carries. A title card is a run of still
/// pictures that carries text-like detail; a flat still carries none and a
/// moving scene is not a card.
pub fn title_cards(pictures: &[Picture], settings: &Settings) -> Vec<TitleCard> {
    still_runs(pictures, settings)
        .into_iter()
        .filter(|(first, end)| *end - *first >= settings.title_frames as usize)
        .filter(|(first, end)| !pictures[*first..*end].iter().all(|p| is_black(p, settings)))
        .filter_map(|(first, end)| {
            let slice = &pictures[first..end];
            let edges = slice
                .iter()
                .map(|p| edge_pixels(p, settings.comb_jump_level))
                .sum::<u32>()
                / slice.len() as u32;
            if edges < settings.title_edge_pixels {
                return None;
            }
            Some(TitleCard {
                run: Run {
                    first: first as u32,
                    frames: (end - first) as u32,
                },
                edges,
            })
        })
        .collect()
}

/// The quality floor a frame has to clear.
///
/// The floor is the per-frame statement of the worst one percent the
/// sequence gate checks: the thresholds are the ones the product's own gate
/// is set from, and a frame that misses any of them is exactly a frame that
/// drags the worst one percent of the sequence below the gate. The
/// re-encode plan targets those frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Floor {
    /// The peak signal to noise ratio a frame must reach, in decibels.
    pub min_psnr_db: f64,
    /// The structural similarity a frame must reach.
    pub min_ssim: f64,
    /// The share of a picture that must not band.
    pub max_banding: f64,
    /// The perceptual score a frame must reach.
    pub min_perceptual: f64,
}

impl Default for Floor {
    fn default() -> Self {
        Self {
            min_psnr_db: 31.0,
            min_ssim: 0.98,
            max_banding: 0.25,
            min_perceptual: 40.0,
        }
    }
}

impl Floor {
    /// Whether one frame misses the floor. A frame sits below the floor when
    /// any of its measurements misses its threshold.
    pub fn misses(&self, quality: &FrameQuality) -> bool {
        quality.psnr_db < self.min_psnr_db
            || quality.ssim < self.min_ssim
            || quality.banding > self.max_banding
            || quality.perceptual < self.min_perceptual
    }
}

/// The measurement of one frame against the frame it came from. The banding
/// and the perceptual measurements are the multi-scale banding index and the
/// multi-scale perceptual distortion the quality module carries; the score
/// weighs the four the way the shot-level guard weighs its own measurements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameQuality {
    /// The peak signal to noise ratio against the reference, in decibels.
    pub psnr_db: f64,
    /// The structural similarity against the reference, between 0 and 1.
    pub ssim: f64,
    /// The share of the picture that bands, between 0 and 1.
    pub banding: f64,
    /// The perceptual score against the reference, from 0 to 100.
    pub perceptual: f64,
    /// The weighted quality score, between 0 and 1.
    pub score: f64,
}

/// The weight of the peak signal to noise ratio in the quality score.
const SCORE_WEIGHT_PSNR: f64 = 0.35;
/// The weight of the structural similarity in the quality score.
const SCORE_WEIGHT_SSIM: f64 = 0.30;
/// The weight of the banding share in the quality score.
const SCORE_WEIGHT_BANDING: f64 = 0.20;
/// The weight of the perceptual score in the quality score.
const SCORE_WEIGHT_PERCEPTUAL: f64 = 0.15;
/// The peak signal to noise ratio that counts as full quality in the score.
const SCORE_PSNR_FULL_SCALE_DB: f64 = 50.0;

/// The weighted quality score of one measurement. The weights are the ones
/// the shot-level guard carries; the perceptual measurement stands in for
/// the distortion measurement, because the frame measurement carries a
/// perceptual score rather than a distortion one.
fn quality_score(psnr_db: f64, ssim: f64, banding: f64, perceptual: f64) -> f64 {
    let psnr = (psnr_db / SCORE_PSNR_FULL_SCALE_DB).clamp(0.0, 1.0);
    SCORE_WEIGHT_PSNR * psnr
        + SCORE_WEIGHT_SSIM * ssim
        + SCORE_WEIGHT_BANDING * (1.0 - banding)
        + SCORE_WEIGHT_PERCEPTUAL * (perceptual / 100.0)
}

/// One stretch of frames the re-encode plan sends back for re-encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    /// The first frame of the stretch.
    pub start: u32,
    /// How many frames the stretch holds.
    pub frames: u32,
}

impl Segment {
    /// The stretch as JSON.
    pub fn to_value(&self) -> Value {
        json!({
            "start": self.start,
            "frames": self.frames,
        })
    }
}

/// The targeted re-encode plan: the micro-GOP stretches that carry the
/// frames below the quality floor, split at the scene cuts they cross and
/// merged where they touch, with the worst one percent of the sequence
/// measured the way the sequence gate measures it.
#[derive(Clone, Debug, PartialEq)]
pub struct ReEncodePlan {
    /// How many frames were measured.
    pub frames: u32,
    /// The size of the worst one percent of the sequence.
    pub worst: u32,
    /// How many frames sit below the floor.
    pub targets: u32,
    /// The stretches to re-encode, in order and never overlapping.
    pub segments: Vec<Segment>,
    /// The worst one percent of the sequence as it stands: the lowest peak
    /// signal to noise ratio, the lowest structural similarity, the highest
    /// banding share and the lowest perceptual score of the worst one
    /// percent.
    pub psnr_p01_db: f64,
    /// The lowest structural similarity of the worst one percent.
    pub ssim_p01: f64,
    /// The highest banding share of the worst one percent.
    pub banding_p99: f64,
    /// The lowest perceptual score of the worst one percent.
    pub perceptual_p01: f64,
    /// Whether the worst one percent clears the floor.
    pub floor_holds: bool,
    /// What the plan decided.
    receipt: Receipt,
}

impl ReEncodePlan {
    /// The receipt of the plan.
    pub fn receipt(&self) -> &Receipt {
        &self.receipt
    }

    /// The plan as JSON.
    pub fn to_value(&self) -> Value {
        let mut value = json!({
            "frames": self.frames,
            "worst": self.worst,
            "targets": self.targets,
            "segments": self.segments.iter().map(Segment::to_value).collect::<Vec<_>>(),
            "psnr_p01_db": self.psnr_p01_db,
            "ssim_p01": self.ssim_p01,
            "banding_p99": self.banding_p99,
            "perceptual_p01": self.perceptual_p01,
            "floor_holds": self.floor_holds,
        });
        value["receipt"] = json!(self.receipt.line());
        value
    }
}

/// A picture as the frame measurement of the quality module reads it.
fn scene_frame(picture: &Picture) -> SceneFrame {
    SceneFrame {
        y: picture.luma.clone(),
        u: picture.cb.clone(),
        v: picture.cr.clone(),
    }
}

/// Plan the targeted re-encode of a measured sequence against the pictures
/// it came from.
///
/// Every frame of the measurement is measured against its reference with
/// the quality module: the peak signal to noise ratio, the structural
/// similarity, the multi-scale banding index and the multi-scale perceptual
/// distortion. A frame that misses the floor is a target; the targets are
/// grouped into the micro-GOP stretches that carry them, neighbouring
/// stretches merge, and a stretch never crosses a scene cut, so it is split
/// at the cuts inside it and a side that carries no target frame is dropped.
/// The worst one percent of the sequence is measured the same way the
/// sequence gate measures it, and the plan says whether it clears the floor.
pub fn re_encode_plan(
    reference: &[Picture],
    measured: &[Picture],
    settings: &Settings,
    floor: &Floor,
) -> R<ReEncodePlan> {
    if reference.is_empty() || measured.is_empty() {
        return Err("The plan needs a reference and a measurement".into());
    }
    if reference.len() != measured.len() {
        return Err(format!(
            "The reference carries {} pictures and the measurement carries {}",
            reference.len(),
            measured.len()
        ));
    }
    let width = reference[0].width;
    let height = reference[0].height;
    if reference
        .iter()
        .chain(measured.iter())
        .any(|picture| picture.width != width || picture.height != height)
    {
        return Err("The pictures of a plan must all be the same size".into());
    }
    let reference_frames: Vec<SceneFrame> = reference.iter().map(scene_frame).collect();
    let measured_frames: Vec<SceneFrame> = measured.iter().map(scene_frame).collect();
    let report = measure_sequence(
        &reference_frames,
        &measured_frames,
        width as usize,
        height as usize,
    )?;
    let frames: Vec<FrameQuality> = report
        .frames
        .iter()
        .map(|frame| FrameQuality {
            psnr_db: frame.psnr_db,
            ssim: frame.ssim,
            banding: frame.banding,
            perceptual: frame.perceptual,
            score: quality_score(frame.psnr_db, frame.ssim, frame.banding, frame.perceptual),
        })
        .collect();
    let count = frames.len();
    let worst = tail_size(count);
    let targets: Vec<usize> = frames
        .iter()
        .enumerate()
        .filter(|(_, frame)| floor.misses(frame))
        .map(|(index, _)| index)
        .collect();
    let segments = plan_segments(&targets, count, settings, reference);
    let floor_holds = report.psnr_p01_db >= floor.min_psnr_db
        && report.ssim_p01 >= floor.min_ssim
        && report.banding_p99 <= floor.max_banding
        && report.perceptual_p01 >= floor.min_perceptual;
    let receipt = if segments.is_empty() {
        Receipt::new(&format!(
            "Measured {count} frames against their reference: every frame clears the floor and the worst one percent measures {:.1} dB, {:.4} similarity, {:.3} banding and {:.1} perceptual; no re-encode is planned.",
            report.psnr_p01_db, report.ssim_p01, report.banding_p99, report.perceptual_p01
        ))
    } else {
        let frames = segments.iter().map(|segment| segment.frames).sum::<u32>();
        Receipt::new(&format!(
            "Measured {count} frames against their reference: {} frames sit below the floor and the worst one percent measures {:.1} dB, {:.4} similarity, {:.3} banding and {:.1} perceptual; {} micro-GOP stretches over {} frames go back for re-encoding.",
            targets.len(),
            report.psnr_p01_db,
            report.ssim_p01,
            report.banding_p99,
            report.perceptual_p01,
            segments.len(),
            frames
        ))
    };
    Ok(ReEncodePlan {
        frames: count as u32,
        worst: worst as u32,
        targets: targets.len() as u32,
        segments,
        psnr_p01_db: report.psnr_p01_db,
        ssim_p01: report.ssim_p01,
        banding_p99: report.banding_p99,
        perceptual_p01: report.perceptual_p01,
        floor_holds,
        receipt,
    })
}

/// The size of the worst one percent of a sequence: one frame in every
/// hundred, and never empty.
fn tail_size(count: usize) -> usize {
    count.div_ceil(100).max(1)
}

/// The micro-GOP stretches that carry the target frames. Every target frame
/// brings the whole micro-GOP that holds it into the plan; neighbouring
/// micro-GOPs merge into one stretch; a stretch never crosses a scene cut,
/// so it is split at the cuts inside it and a side that carries no target
/// frame is dropped.
fn plan_segments(
    targets: &[usize],
    count: usize,
    settings: &Settings,
    reference: &[Picture],
) -> Vec<Segment> {
    if targets.is_empty() {
        return Vec::new();
    }
    let unit = (settings.micro_gop_frames as usize).max(1);
    let mut stretches: Vec<(usize, usize)> = Vec::new();
    for &target in targets {
        let start = target / unit * unit;
        let end = (start + unit).min(count);
        match stretches.last_mut() {
            Some(current) if start <= current.1 => current.1 = current.1.max(end),
            _ => stretches.push((start, end)),
        }
    }
    let cuts: Vec<usize> = scene_starts(reference, settings)
        .iter()
        .map(|&cut| cut as usize)
        .collect();
    let mut segments = Vec::new();
    for (start, end) in stretches {
        let mut from = start;
        let mut boundaries: Vec<usize> = cuts
            .iter()
            .copied()
            .filter(|&cut| cut > start && cut < end)
            .collect();
        boundaries.push(end);
        for cut in boundaries {
            if cut > from && targets.iter().any(|&t| from <= t && t < cut) {
                segments.push(Segment {
                    start: from as u32,
                    frames: (cut - from) as u32,
                });
            }
            from = cut;
        }
    }
    segments
}

// ---------------------------------------------------------------------------
// clipping
// ---------------------------------------------------------------------------

/// One decoded frame of sound and what it did at the ceiling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClipFrame {
    /// The decoded frame this measures, counting from the first.
    pub frame: u32,
    /// The largest magnitude any sample of the frame reaches.
    pub peak: i32,
    /// How many samples of the frame sit at or above the ceiling.
    pub clipped: u64,
    /// How many samples the frame holds across every channel.
    pub samples: u64,
}

impl ClipFrame {
    /// The share of the frame's samples that sit at the ceiling, in percent.
    pub fn clipped_percent(&self) -> u32 {
        round_div(self.clipped.saturating_mul(100), self.samples)
    }
}

/// The clipping measurement of one soundtrack.
///
/// The measurement runs on the samples the pipeline's own decoder produces, so
/// it says what the delivered sound actually did at full scale rather than
/// what a level meter was asked to estimate.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClipMeasurement {
    /// How many channels the sound carries.
    pub channels: usize,
    /// The rate the sound was decoded at, in hertz.
    pub sample_rate: u32,
    /// How many samples the whole soundtrack holds across every channel.
    pub samples: u64,
    /// The largest magnitude any sample of the soundtrack reaches.
    pub peak: i32,
    /// How many samples of the whole soundtrack sit at or above the ceiling.
    pub clipped: u64,
    /// The per-frame measurement, one entry per decoded frame.
    pub frames: Vec<ClipFrame>,
    /// Why the sound could not be measured, when it could not.
    pub note: Option<String>,
}

impl ClipMeasurement {
    /// The headroom the soundtrack kept, in decibels below full scale.
    ///
    /// A soundtrack that reached the ceiling has no headroom left and reads
    /// zero, because a sample cannot exceed full scale in a delivered file.
    pub fn headroom_db(&self) -> f64 {
        if self.peak <= 0 {
            return f64::INFINITY;
        }
        let peak = f64::from(self.peak);
        let ceiling = f64::from(CLIP_CEILING);
        if peak >= ceiling {
            return 0.0;
        }
        20.0 * (ceiling / peak).log10()
    }

    /// The measurement as JSON.
    pub fn to_value(&self) -> Value {
        json!({
            "channels": self.channels,
            "sample_rate": self.sample_rate,
            "samples": self.samples,
            "peak": self.peak,
            "clipped": self.clipped,
            "headroom_db": self.headroom_db(),
            "frames": self.frames.iter().map(|frame| json!({
                "frame": frame.frame,
                "peak": frame.peak,
                "clipped": frame.clipped,
                "samples": frame.samples,
                "clipped_percent": frame.clipped_percent(),
            })).collect::<Vec<_>>(),
            "note": self.note,
        })
    }
}

/// Measure how much of a soundtrack was driven to the ceiling.
///
/// The sound is measured one decoded frame at a time, a frame being the
/// [`FRAME_SAMPLES`](crate::media_pipeline::ac3::FRAME_SAMPLES) samples the
/// codec carries per channel. A sample counts as clipped at or above `ceiling`,
/// which is the sample magnitude a delivered file holds at full scale.
pub fn measure_clipping(planes: &[Vec<i16>], sample_rate: u32, ceiling: i32) -> ClipMeasurement {
    let mut measurement = ClipMeasurement {
        channels: planes.len(),
        sample_rate,
        ..Default::default()
    };
    if planes.is_empty() {
        measurement.note = Some("The soundtrack carries no channels".to_owned());
        return measurement;
    }
    let shortest = planes.iter().map(Vec::len).min().unwrap_or(0);
    let per_frame = FRAME_SAMPLES;
    if per_frame == 0 || shortest == 0 {
        measurement.note = Some("The soundtrack carries no sound".to_owned());
        return measurement;
    }
    let frames = shortest / per_frame;
    for index in 0..frames {
        let from = index * per_frame;
        let to = from + per_frame;
        let mut peak = 0i32;
        let mut clipped = 0u64;
        let mut samples = 0u64;
        for plane in planes {
            for &sample in &plane[from..to] {
                let magnitude = i32::from(sample).abs();
                peak = peak.max(magnitude);
                samples += 1;
                if magnitude >= ceiling {
                    clipped += 1;
                }
            }
        }
        measurement.peak = measurement.peak.max(peak);
        measurement.clipped += clipped;
        measurement.samples += samples;
        measurement.frames.push(ClipFrame {
            frame: index as u32,
            peak,
            clipped,
            samples,
        });
    }
    if measurement.samples == 0 {
        measurement.note = Some("The soundtrack is shorter than one frame".to_owned());
    }
    measurement
}

/// The magnitude a sample must reach to count as driven to the ceiling.
///
/// This is the ceiling of the signed sixteen bit sound the decoder hands over,
/// so a sample at it has no headroom left whatever the level meter said.
const CLIP_CEILING: i32 = 32767;

/// The clipping findings a measurement raises.
///
/// Consecutive clipped frames group into one run, and a run is reported only
/// when it holds at least `settings.clip_frames` frames, so a single over on
/// one frame is counted rather than raised.
pub fn clip_findings(clip: &ClipMeasurement, settings: &Settings) -> Vec<Finding> {
    let flags: Vec<bool> = clip
        .frames
        .iter()
        .map(|frame| frame.clipped_percent() >= settings.clip_percent)
        .collect();
    let mut findings = Vec::new();
    for (first, frames) in group_runs(&flags) {
        if frames < settings.clip_frames {
            continue;
        }
        let last = (first + frames - 1) as usize;
        let mut peak = 0i32;
        let mut clipped = 0u64;
        let mut samples = 0u64;
        for frame in &clip.frames[first as usize..=last] {
            peak = peak.max(frame.peak);
            clipped += frame.clipped;
            samples += frame.samples;
        }
        findings.push(Finding::AudioClipping {
            run: Run { first, frames },
            peak,
            clipped,
            samples,
        });
    }
    findings
}

/// The decoded sound of a source, measured against the default ceiling.
pub fn clipping_of(path: &Path) -> ClipMeasurement {
    clipping_of_with_ceiling(path, Settings::default().clip_ceiling)
}

/// The decoded sound of a source, measured against `ceiling`.
///
/// The audio track is read through the pipeline's own demuxer and decoded with
/// the pipeline's own decoder, so no external program is asked for anything. A
/// source that carries no decoded audio yields an empty measurement with a note
/// that says why, and the quality control then runs on the pictures alone.
pub fn clipping_of_with_ceiling(path: &Path, ceiling: i32) -> ClipMeasurement {
    let kind = match source::detect(path) {
        Ok(kind) => kind,
        Err(fault) => {
            return ClipMeasurement {
                note: Some(fault),
                ..Default::default()
            }
        }
    };
    if kind == SourceKind::Mp4 {
        return clipping_of_mp4(path, ceiling);
    }
    let stream = match audio_stream_of(path, kind) {
        Ok(Some(stream)) => stream,
        Ok(None) => {
            return ClipMeasurement {
                note: Some("The source carries no decoded audio".to_owned()),
                ..Default::default()
            }
        }
        Err(fault) => {
            return ClipMeasurement {
                note: Some(fault),
                ..Default::default()
            }
        }
    };
    match crate::media_pipeline::ac3::decode_pcm(&stream) {
        Ok(pcm) => measure_clipping(&pcm.planes, pcm.sample_rate, ceiling),
        Err(fault) => ClipMeasurement {
            note: Some(format!("The audio could not be decoded: {fault}")),
            ..Default::default()
        },
    }
}

/// Measure audio clipping from an MP4 file carrying AC-3 or AAC audio.
fn clipping_of_mp4(path: &Path, ceiling: i32) -> ClipMeasurement {
    let tracks = match mp4::read_tracks(path) {
        Ok(tracks) => tracks,
        Err(fault) => {
            return ClipMeasurement {
                note: Some(fault),
                ..Default::default()
            }
        }
    };
    let Some(audio) = tracks.iter().find(|t| !t.is_video() && !t.sizes.is_empty()) else {
        return ClipMeasurement {
            note: Some("The source carries no decoded audio".to_owned()),
            ..Default::default()
        };
    };
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) => {
            return ClipMeasurement {
                note: Some(format!("Cannot open the source: {e}")),
                ..Default::default()
            }
        }
    };
    if audio.is_ac3 {
        let mut stream = Vec::new();
        for index in 0..audio.sizes.len() {
            match mp4::read_sample(&mut file, audio, index) {
                Ok(sample) => stream.extend_from_slice(&sample),
                Err(fault) => {
                    return ClipMeasurement {
                        note: Some(fault),
                        ..Default::default()
                    }
                }
            }
        }
        return match crate::media_pipeline::ac3::decode_pcm(&stream) {
            Ok(pcm) => measure_clipping(&pcm.planes, pcm.sample_rate, ceiling),
            Err(fault) => ClipMeasurement {
                note: Some(format!("The audio could not be decoded: {fault}")),
                ..Default::default()
            },
        };
    }
    let channels = usize::from(audio.channels);
    if channels == 0 {
        return ClipMeasurement {
            note: Some("The source carries no decoded audio".to_owned()),
            ..Default::default()
        };
    }
    let mut samples = Vec::with_capacity(audio.sizes.len());
    for index in 0..audio.sizes.len() {
        match mp4::read_sample(&mut file, audio, index) {
            Ok(sample) => samples.push(sample),
            Err(fault) => {
                return ClipMeasurement {
                    note: Some(fault),
                    ..Default::default()
                }
            }
        }
    }
    match crate::media_pipeline::decode_audio(&samples, channels) {
        Ok(interleaved) => {
            let per_channel = interleaved.len() / channels;
            let mut planes = vec![Vec::with_capacity(per_channel); channels];
            for frame in interleaved.chunks_exact(channels) {
                for (ch, &sample) in frame.iter().enumerate() {
                    let scaled = (sample * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
                    planes[ch].push(scaled);
                }
            }
            measure_clipping(&planes, audio.sample_rate.max(1), ceiling)
        }
        Err(fault) => ClipMeasurement {
            note: Some(format!("The audio could not be decoded: {fault}")),
            ..Default::default()
        },
    }
}

/// The complete AC-3 audio elementary stream of a source, with no artificial byte cap.
fn audio_stream_of(path: &Path, kind: SourceKind) -> R<Option<Vec<u8>>> {
    match kind {
        SourceKind::ProgramStream => {
            let mut demuxer = PsDemuxer::open(path)?;
            let mut audio = Vec::new();
            while let Some(chunk) = demuxer.next_chunk()? {
                if chunk.kind == EsKind::Audio {
                    audio.extend_from_slice(&chunk.data);
                }
            }
            Ok(if audio.is_empty() { None } else { Some(audio) })
        }
        SourceKind::TransportStream => {
            let bytes =
                std::fs::read(path).map_err(|e| format!("Cannot read the source: {e}"))?;
            let tracks = transport::demux(&bytes)?;
            let audio = tracks
                .into_iter()
                .find(|track| track.codec == transport::Codec::Ac3)
                .map(|track| track.bytes)
                .filter(|data| !data.is_empty());
            Ok(audio)
        }
        SourceKind::Ac3Elementary => {
            let buffer =
                std::fs::read(path).map_err(|e| format!("Cannot read the source: {e}"))?;
            Ok(if buffer.is_empty() { None } else { Some(buffer) })
        }
        _ => Ok(None),
    }
}

/// The measured facts a review is asked about. They carry no local path.
pub struct ReviewFacts {
    /// The name the review files under.
    pub label: String,
    /// Picture width.
    pub width: u32,
    /// Picture height.
    pub height: u32,
    /// How many pictures were examined.
    pub frames: u32,
    /// What the deterministic pass found.
    pub findings: Vec<Finding>,
    /// The scene boundaries the measurement found.
    pub scene_starts: Vec<u32>,
    /// The title cards the measurement found.
    pub title_cards: Vec<TitleCard>,
    /// The borders the measurement found, when there are any.
    pub borders: Option<Borders>,
    /// The clipping measurement of the soundtrack, when the source carries one.
    pub clipping: ClipMeasurement,
}

impl ReviewFacts {
    /// Measure a sequence of pictures into the facts a review runs on.
    pub fn collect(label: &str, pictures: &[Picture], settings: &Settings) -> Self {
        Self::from_report(label, pictures, settings, scan(pictures, settings))
    }

    /// Measure from a report the product already holds.
    pub fn from_report(
        label: &str,
        pictures: &[Picture],
        settings: &Settings,
        report: Report,
    ) -> Self {
        let borders = report.findings.iter().find_map(|f| match f {
            Finding::CropBounds { borders, .. } => Some(*borders),
            _ => None,
        });
        Self {
            label: clean_label(label),
            width: pictures.first().map_or(0, |p| p.width),
            height: pictures.first().map_or(0, |p| p.height),
            frames: pictures.len() as u32,
            findings: report.findings,
            scene_starts: scene_starts(pictures, settings),
            title_cards: title_cards(pictures, settings),
            borders,
            clipping: ClipMeasurement::default(),
        }
    }

    /// Fold the clipping measurement of the soundtrack into the facts.
    ///
    /// The picture findings stay as they are; the sound adds its own findings,
    /// so a review of a source without decoded audio is unchanged and says so
    /// through the measurement's note.
    pub fn with_audio(mut self, clip: &ClipMeasurement, settings: &Settings) -> Self {
        self.findings.extend(clip_findings(clip, settings));
        self.clipping = clip.clone();
        self
    }
}

/// A scene the review puts in force.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneMark {
    /// The first picture of the scene.
    pub start: u32,
    /// The name a peer gave, when one did.
    pub title: Option<String>,
}

/// A title card the review puts in force.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TitleMark {
    /// The run of still pictures the card holds.
    pub run: Run,
    /// The name a peer gave, when one did.
    pub title: Option<String>,
}

/// A chapter the review puts in force.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChapterMark {
    /// The first picture of the chapter.
    pub start: u32,
    /// The name a peer gave, when one did.
    pub title: Option<String>,
}

/// The scene review the product puts in force.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Review {
    /// The scenes, in picture order.
    pub scenes: Vec<SceneMark>,
    /// The title cards, in picture order.
    pub titles: Vec<TitleMark>,
    /// The chapters, in picture order.
    pub chapters: Vec<ChapterMark>,
    /// The crop in force, when the picture carries borders.
    pub crop: Option<Borders>,
}

impl Review {
    /// What the review holds, in one line of plain words.
    pub fn summary(&self) -> String {
        let mut parts = vec![
            format!("{} scenes", self.scenes.len()),
            format!("{} title cards", self.titles.len()),
            format!("{} chapters", self.chapters.len()),
        ];
        if let Some(crop) = &self.crop {
            parts.push(format!(
                "crop {} top and {} bottom, {} left and {} right",
                crop.top, crop.bottom, crop.left, crop.right
            ));
        }
        parts.join(", ")
    }

    /// The review as JSON.
    pub fn to_value(&self) -> Value {
        json!({
            "scenes": self.scenes.iter().map(|s| json!({"start": s.start, "title": s.title})).collect::<Vec<_>>(),
            "titles": self.titles.iter().map(|t| json!({"first": t.run.first, "frames": t.run.frames, "title": t.title})).collect::<Vec<_>>(),
            "chapters": self.chapters.iter().map(|c| json!({"start": c.start, "title": c.title})).collect::<Vec<_>>(),
            "crop": self.crop.map(|c| c.to_value()),
        })
    }
}

/// The capabilities the review asks a peer for, in order of preference. A
/// picture review asks for vision first, then for planning, then for plain
/// text; a peer that offers any of them can answer.
const NEEDS: [ai_providers::Capability; 3] = [
    ai_providers::Capability::Vision,
    ai_providers::Capability::Plan,
    ai_providers::Capability::Text,
];

/// What the review asks a peer for.
const REVIEW_GOAL: &str = "Review this sequence of pictures: name the scenes, the title cards and the chapters, and confirm the crop.";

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

/// The advisor the scene review runs on.
pub struct SceneAdvisor;

impl Advisor<ReviewFacts, Review> for SceneAdvisor {
    /// The review the measurement puts in force with no peer: scenes at the
    /// measured boundaries, title cards at the measured stills, chapters at
    /// the scene boundaries and the measured crop. Nothing is unnamed and
    /// nothing is missing; a peer can only add names.
    fn propose_deterministic(facts: &ReviewFacts) -> Review {
        let scenes = facts
            .scene_starts
            .iter()
            .map(|&start| SceneMark { start, title: None })
            .collect();
        let titles = facts
            .title_cards
            .iter()
            .map(|card| TitleMark {
                run: card.run,
                title: None,
            })
            .collect();
        let chapters = facts
            .scene_starts
            .iter()
            .map(|&start| ChapterMark { start, title: None })
            .collect();
        Review {
            scenes,
            titles,
            chapters,
            crop: facts.borders,
        }
    }

    /// The refinement through the user's configured peers. A peer may name
    /// the scenes, the title cards and the chapters and confirm the crop; a
    /// peer that cannot answer leaves the measurement in force.
    fn refine_with_ai(
        facts: &ReviewFacts,
        baseline: Review,
        ai: &AiRouter<'_>,
    ) -> VerifiedProposal<Review> {
        let peers = match choose(ai.registry()) {
            Ok(peers) => peers,
            Err((_, note)) => return keep(baseline, note),
        };
        let task = ai_providers::Task::new(REVIEW_GOAL).with_context(&context(facts, &baseline));
        let mut reason = "The peer gave no answer".to_owned();
        let mut candidates = vec![peers.primary];
        candidates.extend(peers.fallback);
        for peer in candidates {
            match peer.call(&task, ai.transport()) {
                Ok(reply) => match refine(&baseline, &reply.text, facts) {
                    Ok(review) => {
                        return VerifiedProposal {
                            proposal: review,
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

/// The review in force when a peer could not improve it.
fn keep(baseline: Review, reason: String) -> VerifiedProposal<Review> {
    VerifiedProposal {
        proposal: baseline,
        source: DecisionSource::Deterministic,
        fallback: Some(reason),
    }
}

impl VerifiedProposal<Review> {
    /// The one line that says what the review put in force.
    pub fn receipt(&self) -> Receipt {
        let mut line = self.proposal.summary();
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

/// The request the review sends a peer.
fn context(facts: &ReviewFacts, review: &Review) -> String {
    format!(
        "Answer with one JSON object and nothing else. \
         The keys are scenes, titles, chapters and crop. \
         scenes is a list of objects with a start and a title; the start is one of the measured scene starts and the title is a short name of at most 80 characters. \
         titles is a list of objects with a start and a title naming the title cards. \
         chapters is a list of objects with a start and a title naming the chapters. \
         crop carries top, bottom, left and right in pictures. \
         Leave out any key you have no answer for. \
         The sequence measures as {}.",
        telemetry(facts, review)
    )
}

/// The compact typed summary of a sequence. It carries no local path.
fn telemetry(facts: &ReviewFacts, review: &Review) -> Value {
    json!({
        "label": facts.label,
        "width": facts.width,
        "height": facts.height,
        "frames": facts.frames,
        "findings": facts.findings.iter().map(|f| json!({"defect": f.defect().name(), "receipt": f.receipt().line()})).collect::<Vec<_>>(),
        "scene_starts": facts.scene_starts,
        "title_cards": facts.title_cards.iter().map(|c| json!({"first": c.run.first, "frames": c.run.frames, "edges": c.edges})).collect::<Vec<_>>(),
        "borders": facts.borders.map(|b| b.to_value()),
        "baseline": review.to_value(),
    })
}

/// Keep only the names and the crop that pass the schema bounds. A peer
/// cannot invent a scene start, a title card or a chapter: it can only name
/// what the measurement found. The crop is clamped to the picture.
fn refine(baseline: &Review, answer: &str, facts: &ReviewFacts) -> Result<Review, String> {
    let body = object(answer).ok_or("The answer carried no JSON object")?;
    let value: Value =
        serde_json::from_str(body).map_err(|e| format!("The answer is not JSON: {e}"))?;
    let fields = value
        .as_object()
        .ok_or("The answer is not a JSON object")?;
    let mut review = baseline.clone();
    let mut applied = false;
    for (key, item) in fields {
        match key.as_str() {
            "scenes" => {
                for entry in item.as_array().ok_or("The answer put a non-list in scenes")? {
                    let start = entry["start"]
                        .as_u64()
                        .ok_or("The answer put a non-number in a scene start")?
                        as u32;
                    let Some(title) = entry["title"].as_str().map(clean_title) else {
                        continue;
                    };
                    if title.is_empty() {
                        continue;
                    }
                    if let Some(mark) = review.scenes.iter_mut().find(|s| s.start == start) {
                        mark.title = Some(title);
                        applied = true;
                    }
                }
            }
            "titles" => {
                for entry in item.as_array().ok_or("The answer put a non-list in titles")? {
                    let start = entry["start"]
                        .as_u64()
                        .ok_or("The answer put a non-number in a title card start")?
                        as u32;
                    let Some(title) = entry["title"].as_str().map(clean_title) else {
                        continue;
                    };
                    if title.is_empty() {
                        continue;
                    }
                    if let Some(mark) = review.titles.iter_mut().find(|t| t.run.first == start) {
                        mark.title = Some(title);
                        applied = true;
                    }
                }
            }
            "chapters" => {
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
                    if let Some(mark) = review.chapters.iter_mut().find(|c| c.start == start) {
                        mark.title = Some(title);
                        applied = true;
                    }
                }
            }
            "crop" => {
                let crop = item
                    .as_object()
                    .ok_or("The answer put a non-object in crop")?;
                let read = |name: &str| -> Result<u32, String> {
                    let number = crop[name]
                        .as_u64()
                        .ok_or_else(|| format!("The answer put a non-number in the crop {name}"))?;
                    Ok(number.min(u64::from(u32::MAX)) as u32)
                };
                review.crop = Some(Borders {
                    top: read("top")?.min(facts.height.saturating_sub(1)),
                    bottom: read("bottom")?.min(facts.height.saturating_sub(1)),
                    left: read("left")?.min(facts.width.saturating_sub(1)),
                    right: read("right")?.min(facts.width.saturating_sub(1)),
                });
                applied = true;
            }
            _ => {}
        }
    }
    if !applied {
        return Err("The answer named nothing usable".to_owned());
    }
    Ok(review)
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
    folded.chars().take(80).collect()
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

/// Review measured facts, with or without the user's peer.
///
/// With no peer the review stands as measured and says so. With a peer the
/// peer may name the scenes, the title cards and the chapters and confirm
/// the crop; a peer that cannot answer leaves the measurement in force.
pub fn review_facts(facts: &ReviewFacts, ai: Option<&AiRouter<'_>>) -> VerifiedProposal<Review> {
    let baseline = SceneAdvisor::propose_deterministic(facts);
    match ai {
        Some(ai) => SceneAdvisor::refine_with_ai(facts, baseline, ai),
        None => VerifiedProposal {
            proposal: baseline,
            source: DecisionSource::Deterministic,
            fallback: Some("AI was not asked".to_owned()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai_providers::{
        Auth, Capability, Endpoint, Provider, ProviderKind, Registry, Request, Transport,
    };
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

    /// A smooth horizontal gradient at 256 bands, with every frame showing
    /// fourteen more bands than the one before it, so the sequence moves
    /// without carrying any defect. The gradient never wraps, so no frame
    /// carries a discontinuity of its own.
    fn smooth_sequence(frames: usize) -> Vec<Picture> {
        let mut pictures = Vec::new();
        for frame in 0..frames {
            let mut luma = vec![0u8; AREA];
            for y in 0..HEIGHT as usize {
                for x in 0..WIDTH as usize {
                    let band = 14 * frame + x * 256 / WIDTH as usize;
                    luma[y * WIDTH as usize + x] = (32 + band * 174 / 255) as u8;
                }
            }
            pictures.push(
                Picture::new(
                    WIDTH,
                    HEIGHT,
                    luma,
                    vec![128; AREA / 4],
                    vec![128; AREA / 4],
                )
                .unwrap(),
            );
        }
        pictures
    }

    /// A sequence quantized to the eight-band ladder the banding fixture
    /// uses: every frame carries wide plateaus the reference does not.
    fn banded_sequence(frames: usize) -> Vec<Picture> {
        vec![Picture::gradient(WIDTH, HEIGHT, 8); frames]
    }

    /// A combed picture: the even rows carry a bar at one place, the odd
    /// rows carry the same bar a few lines lower, the way two fields of
    /// moving content comb against each other.
    fn combed_picture() -> Picture {
        let mut luma = vec![16u8; AREA];
        for y in 0..HEIGHT {
            let bar = if y % 2 == 0 { 100..140 } else { 103..143 };
            for x in 0..WIDTH {
                if bar.contains(&y) {
                    luma[y as usize * WIDTH as usize + x as usize] = 235;
                }
            }
        }
        Picture::new(WIDTH, HEIGHT, luma, vec![128; AREA / 4], vec![128; AREA / 4]).unwrap()
    }

    /// An aligned picture: two bars on every row, the way progressive
    /// content carries them.
    fn aligned_picture() -> Picture {
        let mut luma = vec![16u8; AREA];
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                if (100..140).contains(&y) || (300..340).contains(&y) {
                    luma[y as usize * WIDTH as usize + x as usize] = 235;
                }
            }
        }
        Picture::new(WIDTH, HEIGHT, luma, vec![128; AREA / 4], vec![128; AREA / 4]).unwrap()
    }

    /// A single bar on every row: a still interlaced picture, where the two
    /// fields agree and nothing combs.
    fn single_bar_picture() -> Picture {
        let mut luma = vec![16u8; AREA];
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                if (100..140).contains(&y) {
                    luma[y as usize * WIDTH as usize + x as usize] = 235;
                }
            }
        }
        Picture::new(WIDTH, HEIGHT, luma, vec![128; AREA / 4], vec![128; AREA / 4]).unwrap()
    }

    /// A deterministic noisy sequence: every pixel is a different value
    /// drawn from a narrow band, so no coherent edge exists anywhere.
    fn noisy_sequence(frames: usize) -> Vec<Picture> {
        let mut state = 0x2545_F491u32;
        let mut pictures = Vec::new();
        for _ in 0..frames {
            let mut luma = vec![0u8; AREA];
            for value in luma.iter_mut() {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *value = 16 + ((state >> 24) % 64) as u8;
            }
            pictures.push(
                Picture::new(WIDTH, HEIGHT, luma, vec![128; AREA / 4], vec![128; AREA / 4])
                    .unwrap(),
            );
        }
        pictures
    }

    /// A picture blocked on the 8-pixel grid: every block is one flat value
    /// and neighbouring blocks jump.
    fn blocked_picture() -> Picture {
        let mut luma = vec![0u8; AREA];
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let bx = x as usize / 8;
                let by = y as usize / 8;
                luma[y as usize * WIDTH as usize + x as usize] =
                    (16 + (bx % 2) * 180 + (by % 2) * 40) as u8;
            }
        }
        Picture::new(WIDTH, HEIGHT, luma, vec![128; AREA / 4], vec![128; AREA / 4]).unwrap()
    }

    /// A sequence of moving bars, one bar per picture, shifted by ten lines.
    fn moving_sequence(frames: usize) -> Vec<Picture> {
        let mut pictures = Vec::new();
        for frame in 0..frames {
            let mut picture = solid(16);
            let top = 100 + 10 * frame as u32;
            for y in top..top + 40 {
                for x in 0..WIDTH {
                    picture.luma[y as usize * WIDTH as usize + x as usize] = 235;
                }
            }
            pictures.push(picture);
        }
        pictures
    }

    /// A letterboxed sequence: black bars of 48 lines at the top and the
    /// bottom, content between them.
    fn letterboxed_sequence(frames: usize) -> Vec<Picture> {
        let mut pictures = Vec::new();
        for _ in 0..frames {
            let mut picture = solid(16);
            for y in 48..432 {
                for x in 0..WIDTH {
                    picture.luma[y as usize * WIDTH as usize + x as usize] = 128;
                }
            }
            pictures.push(picture);
        }
        pictures
    }

    /// A pillarboxed sequence: black bars of 40 columns at the left and the
    /// right, content between them.
    fn pillarboxed_sequence(frames: usize) -> Vec<Picture> {
        let mut pictures = Vec::new();
        for _ in 0..frames {
            let mut picture = solid(16);
            for y in 0..HEIGHT {
                for x in 40..680 {
                    picture.luma[y as usize * WIDTH as usize + x as usize] = 128;
                }
            }
            pictures.push(picture);
        }
        pictures
    }

    /// A title sequence: four still pictures carrying a text-like block,
    /// then nine pictures of a moving scene.
    fn title_sequence() -> Vec<Picture> {
        let mut pictures = Vec::new();
        for _ in 0..4 {
            let mut picture = solid(16);
            for y in 150..330 {
                for x in 200..520 {
                    picture.luma[y as usize * WIDTH as usize + x as usize] = 235;
                }
            }
            pictures.push(picture);
        }
        for frame in 0..9 {
            let mut picture = solid(16);
            let top = 100 + 5 * frame;
            for y in top..top + 40 {
                for x in 0..WIDTH {
                    picture.luma[y as usize * WIDTH as usize + x as usize] = 235;
                }
            }
            pictures.push(picture);
        }
        pictures
    }

    /// A peer that answers with a fixed body and records what it was asked.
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

    #[test]
    fn a_clean_sequence_reports_nothing() {
        let pictures = smooth_sequence(6);
        let report = scan(&pictures, &Settings::default());
        assert!(report.findings.is_empty(), "{:?}", report.findings);
        assert_eq!(report.frames, 6);
        assert!(report.receipt().line().contains("nothing found"));
    }

    #[test]
    fn empty_scans_report_nothing() {
        let report = scan(&[], &Settings::default());
        assert_eq!(report.frames, 0);
        assert!(report.findings.is_empty());
        assert!(report.receipt().line().contains("nothing found"));
        assert!(title_cards(&[], &Settings::default()).is_empty());
        assert!(scene_starts(&[], &Settings::default()).is_empty());
        assert!(crop_bounds(&[], &Settings::default()).is_none());
    }

    #[test]
    fn black_frames_are_found_and_grouped() {
        let mut pictures = sequence(128, 4);
        pictures.extend(sequence(0, 8));
        let report = scan(&pictures, &Settings::default());
        assert!(report.finds(Defect::BlackFrames));
        let black = report.findings_of(Defect::BlackFrames);
        assert_eq!(black.len(), 1);
        assert_eq!(black[0].run(), Some(Run { first: 4, frames: 8 }));
        // The frozen pass leaves a black run to the black detector.
        assert!(!report.finds(Defect::FrozenFrames));
        assert!(report.receipt().line().contains("black"));
        assert!(black[0].receipt().line().contains("black"));
    }

    #[test]
    fn a_frozen_run_is_found() {
        let mut pictures = moving_sequence(5);
        pictures.extend(sequence(128, 5));
        let report = scan(&pictures, &Settings::default());
        assert!(report.finds(Defect::FrozenFrames));
        let frozen = report.findings_of(Defect::FrozenFrames);
        assert_eq!(frozen.len(), 1);
        assert_eq!(frozen[0].run(), Some(Run { first: 5, frames: 5 }));
        assert!(frozen[0].receipt().line().contains("holds still"));
    }

    #[test]
    fn a_short_still_run_is_not_frozen() {
        let mut pictures = moving_sequence(5);
        pictures.extend(sequence(128, 4));
        let report = scan(&pictures, &Settings::default());
        assert!(!report.finds(Defect::FrozenFrames));
    }

    #[test]
    fn combing_is_found_in_a_combed_pair() {
        let pictures = vec![combed_picture(), combed_picture(), combed_picture()];
        let report = scan(&pictures, &Settings::default());
        assert!(report.finds(Defect::Combing));
        let combing = report.findings_of(Defect::Combing);
        assert_eq!(combing.len(), 1);
        assert_eq!(combing[0].run(), Some(Run { first: 0, frames: 3 }));
        match combing[0] {
            Finding::Combing {
                ratio_percent, ..
            } => assert!(*ratio_percent <= 130),
            other => panic!("expected combing, got {other:?}"),
        }
        assert!(combing[0].receipt().line().contains("combing"));
    }

    #[test]
    fn an_aligned_sequence_is_not_called_combed() {
        let pictures = vec![aligned_picture(), aligned_picture(), aligned_picture()];
        let report = scan(&pictures, &Settings::default());
        assert!(!report.finds(Defect::Combing));
    }

    #[test]
    fn a_still_interlaced_picture_is_not_called_combed() {
        let pictures = vec![single_bar_picture(), single_bar_picture()];
        let report = scan(&pictures, &Settings::default());
        assert!(!report.finds(Defect::Combing));
    }

    #[test]
    fn a_noisy_sequence_is_not_called_combed() {
        let pictures = noisy_sequence(6);
        let report = scan(&pictures, &Settings::default());
        assert!(!report.finds(Defect::Combing));
    }

    #[test]
    fn macroblocking_is_found_at_the_block_grid() {
        let pictures = vec![blocked_picture(), blocked_picture()];
        let report = scan(&pictures, &Settings::default());
        assert!(report.finds(Defect::Macroblocking));
        let blocking = report.findings_of(Defect::Macroblocking);
        assert_eq!(blocking.len(), 1);
        match blocking[0] {
            Finding::Macroblocking { grid, .. } => assert_eq!(*grid, 8),
            other => panic!("expected macroblocking, got {other:?}"),
        }
        assert!(blocking[0].receipt().line().contains("block edges"));
    }

    #[test]
    fn a_smooth_sequence_is_not_blocked() {
        let pictures = smooth_sequence(2);
        let report = scan(&pictures, &Settings::default());
        assert!(!report.finds(Defect::Macroblocking));
    }

    #[test]
    fn color_banding_is_found_in_a_quantized_gradient() {
        let pictures = vec![
            Picture::gradient(WIDTH, HEIGHT, 8),
            Picture::gradient(WIDTH, HEIGHT, 8),
        ];
        let report = scan(&pictures, &Settings::default());
        assert!(report.finds(Defect::ColorBanding));
        let banding = report.findings_of(Defect::ColorBanding);
        assert_eq!(banding.len(), 1);
        match banding[0] {
            Finding::ColorBanding {
                plateau_percent,
                steps_per_kpixel,
                ..
            } => {
                assert!(*plateau_percent >= 40);
                assert!(*steps_per_kpixel >= 4);
            }
            other => panic!("expected color banding, got {other:?}"),
        }
        assert!(banding[0].receipt().line().contains("bands"));
    }

    #[test]
    fn a_flat_picture_is_not_banded() {
        let pictures = sequence(128, 2);
        let report = scan(&pictures, &Settings::default());
        assert!(!report.finds(Defect::ColorBanding));
    }

    #[test]
    fn a_smooth_gradient_is_not_banded() {
        let pictures = vec![
            Picture::gradient(WIDTH, HEIGHT, 256),
            Picture::gradient(WIDTH, HEIGHT, 256),
        ];
        let report = scan(&pictures, &Settings::default());
        assert!(!report.finds(Defect::ColorBanding));
    }

    #[test]
    fn letterbox_borders_are_found() {
        let pictures = letterboxed_sequence(6);
        let report = scan(&pictures, &Settings::default());
        assert!(report.finds(Defect::CropBounds));
        let crop = report.findings_of(Defect::CropBounds);
        assert_eq!(crop.len(), 1);
        match crop[0] {
            Finding::CropBounds {
                borders,
                content_width,
                content_height,
            } => {
                assert_eq!(*borders, Borders { top: 48, bottom: 48, left: 0, right: 0 });
                assert_eq!(*content_width, WIDTH);
                assert_eq!(*content_height, 384);
                assert_eq!(borders.kind(), CropKind::Letterbox);
            }
            other => panic!("expected crop bounds, got {other:?}"),
        }
        assert!(crop[0].receipt().line().contains("letterbox"));
    }

    #[test]
    fn pillarbox_borders_are_found() {
        let pictures = pillarboxed_sequence(6);
        let report = scan(&pictures, &Settings::default());
        assert!(report.finds(Defect::CropBounds));
        let crop = report.findings_of(Defect::CropBounds);
        assert_eq!(crop.len(), 1);
        match crop[0] {
            Finding::CropBounds { borders, .. } => {
                assert_eq!(*borders, Borders { top: 0, bottom: 0, left: 40, right: 40 });
                assert_eq!(borders.kind(), CropKind::Pillarbox);
            }
            other => panic!("expected crop bounds, got {other:?}"),
        }
    }

    #[test]
    fn borders_in_the_majority_are_a_crop() {
        let mut pictures = letterboxed_sequence(5);
        pictures.push(solid(128));
        let report = scan(&pictures, &Settings::default());
        assert!(report.finds(Defect::CropBounds));
    }

    #[test]
    fn borders_in_the_minority_are_not_a_crop() {
        let mut pictures = letterboxed_sequence(2);
        pictures.extend(sequence(128, 4));
        let report = scan(&pictures, &Settings::default());
        assert!(!report.finds(Defect::CropBounds));
    }

    #[test]
    fn picture_planes_are_checked() {
        assert!(Picture::new(4, 4, vec![0; 15], vec![128; 4], vec![128; 4]).is_err());
        assert!(Picture::new(0, 4, vec![], vec![128; 4], vec![128; 4]).is_err());
        assert!(Picture::new(4, 4, vec![0; 16], vec![128; 4], vec![128; 5]).is_err());
        let picture = Picture::new(4, 4, vec![0; 16], vec![128; 4], vec![128; 4]).unwrap();
        assert_eq!(picture.width, 4);
        assert_eq!(picture.height, 4);
    }

    #[test]
    fn defect_names_round_trip() {
        for defect in Defect::ALL {
            assert_eq!(Defect::parse(defect.name()), Some(defect));
        }
        assert_eq!(Defect::parse("interlacing"), Some(Defect::Combing));
        assert_eq!(Defect::parse("nonsense"), None);
    }

    #[test]
    fn every_receipt_is_one_line() {
        let pictures = letterboxed_sequence(6);
        let report = scan(&pictures, &Settings::default());
        assert!(!report.receipt().line().is_empty());
        assert!(!report.receipt().line().contains('\n'));
        for finding in &report.findings {
            let receipt = finding.receipt();
            let line = receipt.line();
            assert!(!line.is_empty());
            assert!(!line.contains('\n'));
        }
    }

    #[test]
    fn scene_starts_follow_picture_changes() {
        let mut pictures = sequence(80, 40);
        pictures.extend(sequence(160, 40));
        pictures.extend(sequence(40, 40));
        let starts = scene_starts(&pictures, &Settings::default());
        assert_eq!(starts, vec![0, 40, 80]);
    }

    #[test]
    fn title_cards_are_found() {
        let cards = title_cards(&title_sequence(), &Settings::default());
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].run, Run { first: 0, frames: 4 });
        assert!(cards[0].edges >= 64);
    }

    #[test]
    fn a_flat_still_is_not_a_title_card() {
        let pictures = sequence(128, 8);
        assert!(title_cards(&pictures, &Settings::default()).is_empty());
    }

    #[test]
    fn a_review_without_a_peer_stands_as_measured() {
        let facts = ReviewFacts::collect("Home Movie", &title_sequence(), &Settings::default());
        let verified = review_facts(&facts, None);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert!(verified.fallback.is_some());
        assert_eq!(
            verified
                .proposal
                .scenes
                .iter()
                .map(|s| s.start)
                .collect::<Vec<_>>(),
            vec![0, 4]
        );
        assert_eq!(verified.proposal.titles.len(), 1);
        assert!(verified.proposal.titles[0].title.is_none());
        assert!(verified.proposal.chapters.len() >= 2);
        assert!(verified.receipt().line().contains("without a peer"));
    }

    #[test]
    fn a_peer_names_the_scenes_and_the_review_stands() {
        let facts = ReviewFacts::collect("Home Movie", &title_sequence(), &Settings::default());
        let answer = json!({"scenes": [
            {"start": 0, "title": "Opening"},
            {"start": 4, "title": "The Visit"},
        ]})
        .to_string();
        let (peer, seen) = Peer::new(&chat(&answer));
        let registry = registry_with(&[Capability::Vision]);
        let ai = AiRouter::new(&registry, &peer);
        let verified = review_facts(&facts, Some(&ai));
        assert_eq!(verified.source, DecisionSource::Refined);
        assert_eq!(verified.proposal.scenes[0].title.as_deref(), Some("Opening"));
        assert_eq!(verified.proposal.scenes[1].title.as_deref(), Some("The Visit"));
        assert!(verified.receipt().line().contains("peer"));
        let asked = seen.lock().unwrap();
        assert_eq!(asked.len(), 1);
        assert!(asked[0].contains("scene_starts"));
        assert!(!asked[0].contains("/home/"));
        assert!(!asked[0].contains(".mpg"));
    }

    #[test]
    fn a_peer_cannot_invent_scene_starts() {
        let facts = ReviewFacts::collect("Home Movie", &title_sequence(), &Settings::default());
        let answer = json!({"scenes": [{"start": 999, "title": "Made Up"}]}).to_string();
        let (peer, _seen) = Peer::new(&chat(&answer));
        let registry = registry_with(&[Capability::Vision]);
        let ai = AiRouter::new(&registry, &peer);
        let verified = review_facts(&facts, Some(&ai));
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert!(verified
            .proposal
            .scenes
            .iter()
            .all(|s| s.title.is_none()));
    }

    #[test]
    fn a_peer_that_cannot_answer_leaves_the_baseline_in_force() {
        let facts = ReviewFacts::collect("Home Movie", &title_sequence(), &Settings::default());
        let (peer, _seen) = Peer::new(&chat("I would keep it as it is."));
        let registry = registry_with(&[Capability::Vision]);
        let ai = AiRouter::new(&registry, &peer);
        let verified = review_facts(&facts, Some(&ai));
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert_eq!(verified.fallback.as_deref(), Some("The answer carried no JSON object"));
        assert!(verified.proposal.scenes.iter().all(|s| s.title.is_none()));
    }

    #[test]
    fn an_empty_registry_leaves_the_baseline_in_force() {
        let facts = ReviewFacts::collect("Home Movie", &title_sequence(), &Settings::default());
        let (peer, seen) = Peer::new("{}");
        let registry = Registry::empty();
        let ai = AiRouter::new(&registry, &peer);
        let verified = review_facts(&facts, Some(&ai));
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert_eq!(verified.fallback.as_deref(), Some("AI is switched off"));
        assert!(seen.lock().unwrap().is_empty());
    }

    #[test]
    fn a_peer_names_title_cards_and_chapters() {
        let facts = ReviewFacts::collect("Home Movie", &title_sequence(), &Settings::default());
        let answer = json!({
            "titles": [{"start": 0, "title": "The Opening"}],
            "chapters": [
                {"start": 0, "title": "One"},
                {"start": 4, "title": "Two"},
            ],
        })
        .to_string();
        let (peer, _seen) = Peer::new(&chat(&answer));
        let registry = registry_with(&[Capability::Plan]);
        let ai = AiRouter::new(&registry, &peer);
        let verified = review_facts(&facts, Some(&ai));
        assert_eq!(verified.source, DecisionSource::Refined);
        assert_eq!(
            verified.proposal.titles[0].title.as_deref(),
            Some("The Opening")
        );
        assert_eq!(verified.proposal.chapters[0].title.as_deref(), Some("One"));
        assert_eq!(verified.proposal.chapters[1].title.as_deref(), Some("Two"));
    }

    #[test]
    fn a_peer_confirms_the_crop_within_bounds() {
        let facts = ReviewFacts::collect("Letterboxed", &letterboxed_sequence(6), &Settings::default());
        assert!(facts.borders.is_some());
        let answer = json!({"crop": {"top": 48, "bottom": 48, "left": 0, "right": 0}}).to_string();
        let (peer, _seen) = Peer::new(&chat(&answer));
        let registry = registry_with(&[Capability::Text]);
        let ai = AiRouter::new(&registry, &peer);
        let verified = review_facts(&facts, Some(&ai));
        assert_eq!(verified.source, DecisionSource::Refined);
        assert_eq!(
            verified.proposal.crop,
            Some(Borders { top: 48, bottom: 48, left: 0, right: 0 })
        );
    }

    #[test]
    fn a_peer_crop_is_clamped_to_the_picture() {
        let facts = ReviewFacts::collect("Letterboxed", &letterboxed_sequence(6), &Settings::default());
        let answer =
            json!({"crop": {"top": 99999, "bottom": 0, "left": 99999, "right": 0}}).to_string();
        let (peer, _seen) = Peer::new(&chat(&answer));
        let registry = registry_with(&[Capability::Text]);
        let ai = AiRouter::new(&registry, &peer);
        let verified = review_facts(&facts, Some(&ai));
        assert_eq!(verified.source, DecisionSource::Refined);
        assert_eq!(
            verified.proposal.crop,
            Some(Borders {
                top: HEIGHT - 1,
                bottom: 0,
                left: WIDTH - 1,
                right: 0,
            })
        );
    }

    #[test]
    fn a_long_peer_title_is_bounded() {
        let facts = ReviewFacts::collect("Home Movie", &title_sequence(), &Settings::default());
        let long = "x".repeat(200);
        let answer = json!({"scenes": [{"start": 0, "title": long}]}).to_string();
        let (peer, _seen) = Peer::new(&chat(&answer));
        let registry = registry_with(&[Capability::Vision]);
        let ai = AiRouter::new(&registry, &peer);
        let verified = review_facts(&facts, Some(&ai));
        assert_eq!(verified.source, DecisionSource::Refined);
        assert_eq!(verified.proposal.scenes[0].title.as_deref().map(str::len), Some(80));
    }

    #[test]
    fn the_review_receipt_names_what_it_put_in_force() {
        let facts = ReviewFacts::collect("Home Movie", &title_sequence(), &Settings::default());
        let verified = review_facts(&facts, None);
        let receipt = verified.receipt();
        let line = receipt.line();
        assert!(line.contains("scenes"));
        assert!(line.contains("title cards"));
        assert!(!line.contains('\n'));
    }

    #[test]
    fn a_label_is_folded_to_one_line() {
        assert_eq!(clean_label("../../etc/passwd"), "etc passwd");
        assert_eq!(clean_label("a..b"), "a.b");
        assert_eq!(clean_label(""), "Untitled");
        assert_eq!(clean_label(&"x".repeat(100)).chars().count(), 64);
    }

    #[test]
    fn the_floor_targets_each_measurement() {
        let floor = Floor::default();
        let clean = FrameQuality {
            psnr_db: 40.0,
            ssim: 0.99,
            banding: 0.10,
            perceptual: 60.0,
            score: 0.9,
        };
        assert!(!floor.misses(&clean));
        let mut noisy = clean;
        noisy.psnr_db = 30.0;
        assert!(floor.misses(&noisy));
        let mut soft = clean;
        soft.ssim = 0.97;
        assert!(floor.misses(&soft));
        let mut banded = clean;
        banded.banding = 0.30;
        assert!(floor.misses(&banded));
        let mut dull = clean;
        dull.perceptual = 39.0;
        assert!(floor.misses(&dull));
    }

    #[test]
    fn a_clean_measurement_plans_no_re_encode() {
        let reference = vec![Picture::gradient(WIDTH, HEIGHT, 256); 6];
        let measured = reference.clone();
        let plan =
            re_encode_plan(&reference, &measured, &Settings::default(), &Floor::default())
                .unwrap();
        assert_eq!(plan.frames, 6);
        assert_eq!(plan.worst, 1);
        assert_eq!(plan.targets, 0);
        assert!(plan.segments.is_empty());
        assert!(plan.floor_holds);
        assert!(plan.receipt().line().contains("no re-encode is planned"));
        assert!(!plan.receipt().line().contains('\n'));
    }

    #[test]
    fn a_target_frame_pulls_its_whole_micro_gop_into_the_plan() {
        let reference = vec![Picture::gradient(WIDTH, HEIGHT, 256); 16];
        let mut measured = reference.clone();
        measured[9] = Picture::gradient(WIDTH, HEIGHT, 8);
        let plan =
            re_encode_plan(&reference, &measured, &Settings::default(), &Floor::default())
                .unwrap();
        assert_eq!(plan.targets, 1);
        assert_eq!(plan.segments, vec![Segment { start: 8, frames: 8 }]);
        assert!(!plan.floor_holds);
        assert!(plan.receipt().line().contains("micro-GOP"));
    }

    #[test]
    fn a_stretch_is_split_at_the_scene_cut_it_crosses() {
        let mut reference = vec![Picture::gradient(160, 120, 256); 40];
        reference.extend(vec![Picture::solid(160, 120, 200); 40]);
        let measured = vec![Picture::gradient(160, 120, 8); 80];
        let settings = Settings::default();
        assert_eq!(scene_starts(&reference, &settings), vec![0, 40]);
        let plan = re_encode_plan(&reference, &measured, &settings, &Floor::default()).unwrap();
        assert_eq!(plan.targets, 80);
        assert_eq!(
            plan.segments,
            vec![
                Segment { start: 0, frames: 40 },
                Segment { start: 40, frames: 40 },
            ]
        );
    }

    #[test]
    fn the_worst_one_percent_is_measured() {
        let reference = vec![Picture::solid(160, 120, 128); 150];
        let mut measured = reference.clone();
        for index in [10, 50, 90] {
            measured[index] = Picture::gradient(160, 120, 8);
        }
        let plan =
            re_encode_plan(&reference, &measured, &Settings::default(), &Floor::default())
                .unwrap();
        assert_eq!(plan.frames, 150);
        assert_eq!(plan.worst, 2);
        assert_eq!(plan.targets, 3);
        assert_eq!(
            plan.segments,
            vec![
                Segment { start: 8, frames: 8 },
                Segment { start: 48, frames: 8 },
                Segment { start: 88, frames: 8 },
            ]
        );
    }

    #[test]
    fn a_mismatched_pair_is_refused() {
        let settings = Settings::default();
        let floor = Floor::default();
        let reference = vec![Picture::gradient(WIDTH, HEIGHT, 256); 4];
        let measured = vec![Picture::gradient(WIDTH, HEIGHT, 256); 5];
        let fault =
            re_encode_plan(&reference, &measured, &settings, &floor).unwrap_err();
        assert!(fault.contains("pictures"), "{fault}");
        let single = vec![Picture::gradient(WIDTH, HEIGHT, 256)];
        let plan = re_encode_plan(&single, &single, &settings, &floor).unwrap();
        assert_eq!(plan.worst, 1);
        let other = vec![Picture::gradient(WIDTH / 2, HEIGHT / 2, 256)];
        let fault = re_encode_plan(&single, &other, &settings, &floor).unwrap_err();
        assert!(fault.contains("size"), "{fault}");
        let fault = re_encode_plan(&[], &[], &settings, &floor).unwrap_err();
        assert!(fault.contains("reference"), "{fault}");
    }

    #[test]
    fn the_plan_is_deterministic() {
        let reference = vec![Picture::gradient(WIDTH, HEIGHT, 256); 12];
        let mut measured = banded_sequence(12);
        measured[5] = Picture::gradient(WIDTH, HEIGHT, 256);
        let settings = Settings::default();
        let floor = Floor::default();
        let first = re_encode_plan(&reference, &measured, &settings, &floor).unwrap();
        let second = re_encode_plan(&reference, &measured, &settings, &floor).unwrap();
        assert_eq!(first.segments, second.segments);
        assert_eq!(first.receipt().line(), second.receipt().line());
        assert_eq!(first.targets, 11);
        assert_eq!(first.segments, vec![Segment { start: 0, frames: 12 }]);
    }

    // -- clipping -----------------------------------------------------------

    /// One frame of sound holding `clipped` samples at the ceiling and the
    /// rest of the frame below it. Two channels of one frame hold
    /// `FRAME_SAMPLES * 2` samples.
    fn clip_frame(frame: u32, peak: i32, clipped: u32) -> ClipFrame {
        ClipFrame {
            frame,
            peak,
            clipped: clipped as u64,
            samples: (FRAME_SAMPLES * 2) as u64,
        }
    }

    /// A measurement over the given per-frame ceilings.
    fn clip_measurement(frames: Vec<ClipFrame>) -> ClipMeasurement {
        let peak = frames.iter().map(|frame| frame.peak).max().unwrap_or(0);
        let clipped = frames.iter().map(|frame| frame.clipped).sum();
        let samples = frames.iter().map(|frame| frame.samples).sum();
        ClipMeasurement {
            channels: 2,
            sample_rate: 48_000,
            samples,
            peak,
            clipped,
            frames,
            note: None,
        }
    }

    /// The number of samples of one frame that clear the product's own
    /// one percent threshold.
    const CLIPPED_ENOUGH: u32 = 64;

    /// A soundtrack whose samples never reach the ceiling measures no clipping,
    /// and the headroom it kept is the distance to the ceiling.
    #[test]
    fn a_soundtrack_that_never_reaches_the_ceiling_reports_no_clipping() {
        let clip = clip_measurement((0..8).map(|frame| clip_frame(frame, 15_725, 0)).collect());
        let findings = clip_findings(&clip, &Settings::default());
        assert!(findings.is_empty(), "{findings:?}");
        assert_eq!(clip.clipped, 0);
        assert!(clip.headroom_db() > 6.0, "{}", clip.headroom_db());
        assert_eq!(clip.to_value()["clipped"], json!(0));
    }

    /// A run of clipped frames is one finding, and the finding names the run.
    #[test]
    fn a_run_of_clipped_frames_is_one_finding() {
        let mut frames: Vec<ClipFrame> =
            (0..8).map(|frame| clip_frame(frame, 20_000, 0)).collect();
        for frame in frames.iter_mut().take(4) {
            frame.peak = 32_767;
            frame.clipped = CLIPPED_ENOUGH as u64;
        }
        let clip = clip_measurement(frames);
        let findings = clip_findings(&clip, &Settings::default());
        assert_eq!(findings.len(), 1, "{findings:?}");
        let Finding::AudioClipping {
            run,
            peak,
            clipped,
            samples,
        } = findings[0]
        else {
            panic!("the finding is a clipping finding");
        };
        assert_eq!(run, Run { first: 0, frames: 4 });
        assert_eq!(peak, 32_767);
        assert_eq!(clipped, 4 * CLIPPED_ENOUGH as u64);
        assert_eq!(samples, 4 * (FRAME_SAMPLES * 2) as u64);
        assert!(
            findings[0].receipt().line().contains("full scale"),
            "{}",
            findings[0].receipt().line()
        );
        assert_eq!(findings[0].defect(), Defect::Clipping);
        assert_eq!(findings[0].run(), Some(run));
    }

    /// Two clipped frames that are not consecutive are two findings, and one
    /// clipped frame is below the product's own threshold and reported as none.
    #[test]
    fn separate_and_single_over_runs_are_not_one_finding() {
        let mut frames: Vec<ClipFrame> =
            (0..8).map(|frame| clip_frame(frame, 20_000, 0)).collect();
        for index in [1usize, 3] {
            frames[index].peak = 32_767;
            frames[index].clipped = CLIPPED_ENOUGH as u64;
        }
        let clip = clip_measurement(frames);
        let findings = clip_findings(&clip, &Settings::default());
        assert!(findings.is_empty(), "{findings:?}");
        // Lowering the run threshold to one frame reports both over runs.
        let settings = Settings {
            clip_frames: 1,
            ..Settings::default()
        };
        let findings = clip_findings(&clip, &settings);
        assert_eq!(findings.len(), 2, "{findings:?}");
        assert_eq!(findings[0].run(), Some(Run { first: 1, frames: 1 }));
        assert_eq!(findings[1].run(), Some(Run { first: 3, frames: 1 }));
    }

    /// A single clipped frame of a loud soundtrack is measured and counted even
    /// while the findings hold none, and the headroom reads zero.
    #[test]
    fn the_measurement_counts_every_sample_at_the_ceiling() {
        let mut planes = vec![vec![1_000i16; FRAME_SAMPLES * 3]; 2];
        for (index, plane) in planes.iter_mut().enumerate() {
            for sample in plane.iter_mut().take(CLIPPED_ENOUGH as usize / 2) {
                *sample = if index == 0 { 32_767 } else { -32_767 };
            }
        }
        let clip = measure_clipping(&planes, 48_000, Settings::default().clip_ceiling);
        assert_eq!(clip.channels, 2);
        assert_eq!(clip.sample_rate, 48_000);
        assert_eq!(clip.peak, 32_767);
        assert_eq!(clip.clipped, CLIPPED_ENOUGH as u64);
        assert_eq!(clip.samples, (FRAME_SAMPLES * 3 * 2) as u64);
        assert_eq!(clip.frames.len(), 3);
        assert_eq!(clip.frames[0].clipped, CLIPPED_ENOUGH as u64);
        assert_eq!(clip.frames[1].clipped, 0);
        assert_eq!(clip.headroom_db(), 0.0);
        // One clipped frame of a three-frame soundtrack is under the run
        // threshold, so the measurement counts it and the findings hold none.
        assert!(clip_findings(&clip, &Settings::default()).is_empty());
        let settings = Settings {
            clip_frames: 1,
            ..Settings::default()
        };
        let findings = clip_findings(&clip, &settings);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].run(), Some(Run { first: 0, frames: 1 }));
    }

    /// The share of a frame's samples at the ceiling decides whether the frame
    /// counts as clipped, so a threshold above the share reports nothing.
    #[test]
    fn the_clip_threshold_decides_what_counts_as_a_clipped_frame() {
        let mut planes = vec![vec![1_000i16; FRAME_SAMPLES]; 2];
        for (index, plane) in planes.iter_mut().enumerate() {
            for sample in plane.iter_mut().take(FRAME_SAMPLES / 4) {
                *sample = if index == 0 { 32_767 } else { -32_767 };
            }
        }
        let clip = measure_clipping(&planes, 48_000, Settings::default().clip_ceiling);
        assert_eq!(clip.frames[0].clipped_percent(), 25);
        let settings = Settings {
            clip_percent: 50,
            ..Settings::default()
        };
        assert!(clip_findings(&clip, &settings).is_empty());
        let settings = Settings {
            clip_percent: 25,
            clip_frames: 1,
            ..Settings::default()
        };
        assert_eq!(clip_findings(&clip, &settings).len(), 1);
    }

    /// A ceiling below full scale counts samples that never reached the
    /// ceiling, so the same soundtrack clips against a lower ceiling.
    #[test]
    fn a_lower_ceiling_counts_more_samples_as_clipped() {
        let planes = vec![vec![20_000i16; FRAME_SAMPLES * 2]; 2];
        let at_full_scale = measure_clipping(&planes, 48_000, Settings::default().clip_ceiling);
        assert_eq!(at_full_scale.clipped, 0);
        let lowered = measure_clipping(&planes, 48_000, 19_000);
        assert_eq!(lowered.clipped, (FRAME_SAMPLES * 2 * 2) as u64);
        assert_eq!(lowered.frames[0].clipped_percent(), 100);
    }

    /// A soundtrack with no channels, or shorter than one frame, says why
    /// rather than reporting a measurement.
    #[test]
    fn a_soundtrack_that_cannot_be_measured_says_why() {
        let empty = measure_clipping(&[], 48_000, Settings::default().clip_ceiling);
        assert_eq!(
            empty.note.as_deref(),
            Some("The soundtrack carries no channels")
        );
        let short = measure_clipping(&[vec![0i16; 64]], 48_000, Settings::default().clip_ceiling);
        assert_eq!(
            short.note.as_deref(),
            Some("The soundtrack is shorter than one frame")
        );
        assert_eq!(short.frames.len(), 0);
    }

    /// The clipping findings fold into the review facts beside the picture
    /// findings, and a source without sound leaves the facts unchanged.
    #[test]
    fn the_clipping_findings_fold_into_the_review() {
        let pictures = sequence(160, 8);
        let settings = Settings::default();
        let report = scan(&pictures, &settings);
        let plain = ReviewFacts::from_report("Test", &pictures, &settings, report.clone());
        assert_eq!(plain.clipping.note, None);
        let clipping_of = |facts: &ReviewFacts| {
            facts
                .findings
                .iter()
                .filter(|finding| finding.defect() == Defect::Clipping)
                .count()
        };
        assert_eq!(clipping_of(&plain), 0);
        let mut frames: Vec<ClipFrame> =
            (0..4).map(|frame| clip_frame(frame, 20_000, 0)).collect();
        for frame in frames.iter_mut() {
            frame.peak = 32_767;
            frame.clipped = CLIPPED_ENOUGH as u64;
        }
        let clip = clip_measurement(frames);
        let measured = ReviewFacts::from_report("Test", &pictures, &settings, report)
            .with_audio(&clip, &settings);
        assert_eq!(measured.clipping, clip);
        assert_eq!(clipping_of(&measured), 1);
        assert_eq!(measured.frames, 8);
        let finding = measured
            .findings
            .iter()
            .find(|finding| finding.defect() == Defect::Clipping)
            .expect("the clipping finding is in the facts");
        assert_eq!(finding.run(), Some(Run { first: 0, frames: 4 }));
    }
}

/// Drain decoded MPEG-2 frames into `pictures` up to `limit`.
fn drain_mpeg2(reader: &mut Mpeg2Reader, pictures: &mut Vec<Picture>, limit: usize) -> R<()> {
    loop {
        if pictures.len() >= limit {
            return Ok(());
        }
        let frames = reader.next_pictures()?;
        if frames.is_empty() {
            return Ok(());
        }
        for frame in frames {
            pictures.push(Picture::from_frame(&frame)?);
            if pictures.len() >= limit {
                return Ok(());
            }
        }
    }
}

/// The pictures of a source, up to a bound. The pictures are decoded with
/// the in-process pipeline; no external program is started and no artificial
/// byte cap truncates long recordings.
pub(crate) fn pictures_of(path: &Path, limit: usize) -> R<Vec<Picture>> {
    if limit == 0 {
        return Err("frames needs a count".into());
    }
    let pictures = match source::detect(path)? {
        SourceKind::ProgramStream => {
            let mut demuxer = PsDemuxer::open(path)?;
            let mut reader = Mpeg2Reader::new();
            let mut pictures = Vec::new();
            while let Some(chunk) = demuxer.next_chunk()? {
                if chunk.kind == EsKind::Video {
                    reader.push(&chunk.data);
                    drain_mpeg2(&mut reader, &mut pictures, limit)?;
                    if pictures.len() >= limit {
                        break;
                    }
                }
            }
            if pictures.len() < limit {
                reader.finish();
                drain_mpeg2(&mut reader, &mut pictures, limit)?;
            }
            pictures
        }
        SourceKind::Mpeg2Elementary => {
            let mut file =
                std::fs::File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
            let mut reader = Mpeg2Reader::new();
            let mut pictures = Vec::new();
            let mut block = vec![0u8; 1 << 20];
            loop {
                let read = file
                    .read(&mut block)
                    .map_err(|e| format!("Cannot read the source: {e}"))?;
                if read == 0 {
                    break;
                }
                reader.push(&block[..read]);
                drain_mpeg2(&mut reader, &mut pictures, limit)?;
                if pictures.len() >= limit {
                    break;
                }
            }
            if pictures.len() < limit {
                reader.finish();
                drain_mpeg2(&mut reader, &mut pictures, limit)?;
            }
            pictures
        }
        SourceKind::TransportStream => {
            let bytes =
                std::fs::read(path).map_err(|e| format!("Cannot read the source: {e}"))?;
            let tracks = transport::demux(&bytes)?;
            let video = tracks
                .into_iter()
                .find(|track| track.codec == transport::Codec::Video)
                .ok_or("The source carries no video stream")?;
            let mut reader = Mpeg2Reader::new();
            reader.push(&video.bytes);
            reader.finish();
            let mut pictures = Vec::new();
            drain_mpeg2(&mut reader, &mut pictures, limit)?;
            pictures
        }
        SourceKind::Mp4 => {
            let tracks = mp4::read_tracks(path)?;
            let video = tracks
                .iter()
                .find(|t| t.is_video())
                .ok_or("The source carries no video track")?;
            if video.codec != "avc1" {
                return Err(format!("Unsupported MP4 video codec {:?}", video.codec));
            }
            let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)?;
            let mut file =
                std::fs::File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
            let count = video.sizes.len().min(limit);
            let mut pictures = Vec::with_capacity(count);
            for index in 0..count {
                let sample = mp4::read_sample(&mut file, video, index)?;
                let frame = decoder.decode_avcc_sample(&sample)?;
                pictures.push(Picture::new(
                    frame.width as u32,
                    frame.height as u32,
                    frame.y,
                    frame.u,
                    frame.v,
                )?);
            }
            pictures
        }
        _ => return Err("The source cannot be scanned".into()),
    };
    if pictures.is_empty() {
        return Err("The source carries no decodable video pictures".into());
    }
    Ok(pictures)
}

/// The name a dropped file gives the review.
pub(crate) fn label_of(path: &Path) -> String {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    clean_label(&stem)
}

const SCENE_QC_FIELDS: &[&str] = &[
    "source",
    "reference",
    "output",
    "frames",
    "defects",
    "black_luma",
    "black_spread",
    "black_chroma",
    "still_difference",
    "frozen_frames",
    "comb_ratio_percent",
    "comb_motion",
    "comb_edges",
    "comb_jump_level",
    "comb_jump_percent",
    "block_ratio_percent",
    "block_edge_floor",
    "band_plateau_percent",
    "band_steps",
    "band_run_min",
    "border_luma",
    "border_spread",
    "scene_change_percent",
    "scene_gap",
    "title_frames",
    "title_edge_pixels",
    "micro_gop_frames",
    "clip_ceiling",
    "clip_percent",
    "clip_frames",
    "min_psnr_db",
    "min_ssim",
    "max_banding",
    "min_perceptual",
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

fn opt_f64(map: &serde_json::Map<String, Value>, key: &str) -> R<Option<f64>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|n| n.is_finite())
            .map(Some)
            .ok_or_else(|| format!("{key} must be a finite number")),
    }
}

fn parse_defects(map: &serde_json::Map<String, Value>) -> R<Option<Vec<Defect>>> {
    match map.get("defects") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let raw = item
                    .as_str()
                    .ok_or("defects entries must be defect names")?;
                let defect = Defect::parse(raw)
                    .ok_or_else(|| format!("Unknown scene_qc defect {raw:?}"))?;
                if !out.contains(&defect) {
                    out.push(defect);
                }
            }
            Ok(Some(out))
        }
        Some(_) => Err("defects must be an array of defect names".into()),
    }
}

fn parse_settings_and_floor(
    map: &serde_json::Map<String, Value>,
) -> R<(usize, Settings, Floor, Option<Vec<Defect>>)> {
    for key in map.keys() {
        if !SCENE_QC_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown scene_qc field {key:?}"));
        }
    }
    let limit = match map.get("frames") {
        None | Some(Value::Null) => 600,
        Some(count) => count
            .as_u64()
            .filter(|count| *count > 0)
            .ok_or("frames needs a count")?,
    } as usize;
    let mut settings = Settings::default();
    if let Some(v) = opt_u8(map, "black_luma")? { settings.black_luma = v; }
    if let Some(v) = opt_u8(map, "black_spread")? { settings.black_spread = v; }
    if let Some(v) = opt_u8(map, "black_chroma")? { settings.black_chroma = v; }
    if let Some(v) = opt_u8(map, "still_difference")? { settings.still_difference = v; }
    if let Some(v) = opt_u32(map, "frozen_frames", 1)? { settings.frozen_frames = v; }
    if let Some(v) = opt_u32(map, "comb_ratio_percent", 1)? { settings.comb_ratio_percent = v; }
    if let Some(v) = opt_u32(map, "comb_motion", 0)? { settings.comb_motion = v; }
    if let Some(v) = opt_u32(map, "comb_edges", 0)? { settings.comb_edges = v; }
    if let Some(v) = opt_u8(map, "comb_jump_level")? { settings.comb_jump_level = v; }
    if let Some(v) = opt_u32(map, "comb_jump_percent", 1)? { settings.comb_jump_percent = v; }
    if let Some(v) = opt_u32(map, "block_ratio_percent", 1)? { settings.block_ratio_percent = v; }
    if let Some(v) = opt_u32(map, "block_edge_floor", 0)? { settings.block_edge_floor = v; }
    if let Some(v) = opt_u32(map, "band_plateau_percent", 1)? { settings.band_plateau_percent = v; }
    if let Some(v) = opt_u32(map, "band_steps", 1)? { settings.band_steps = v; }
    if let Some(v) = opt_u32(map, "band_run_min", 1)? { settings.band_run_min = v; }
    if let Some(v) = opt_u8(map, "border_luma")? { settings.border_luma = v; }
    if let Some(v) = opt_u8(map, "border_spread")? { settings.border_spread = v; }
    if let Some(v) = opt_u32(map, "scene_change_percent", 1)? { settings.scene_change_percent = v; }
    if let Some(v) = opt_u32(map, "scene_gap", 1)? { settings.scene_gap = v; }
    if let Some(v) = opt_u32(map, "title_frames", 1)? { settings.title_frames = v; }
    if let Some(v) = opt_u32(map, "title_edge_pixels", 0)? { settings.title_edge_pixels = v; }
    if let Some(v) = opt_u32(map, "micro_gop_frames", 1)? { settings.micro_gop_frames = v; }
    if let Some(v) = opt_u32(map, "clip_ceiling", 1)? {
        if v > 32_768 {
            return Err("clip_ceiling must be between 1 and 32768".into());
        }
        settings.clip_ceiling = v as i32;
    }
    if let Some(v) = opt_u32(map, "clip_percent", 0)? {
        if v > 100 {
            return Err("clip_percent must be between 0 and 100".into());
        }
        settings.clip_percent = v;
    }
    if let Some(v) = opt_u32(map, "clip_frames", 1)? { settings.clip_frames = v; }

    let mut floor = Floor::default();
    if let Some(v) = opt_f64(map, "min_psnr_db")? {
        if v < 0.0 {
            return Err("min_psnr_db must be non-negative".into());
        }
        floor.min_psnr_db = v;
    }
    if let Some(v) = opt_f64(map, "min_ssim")? {
        if !(0.0..=1.0).contains(&v) {
            return Err("min_ssim must be between 0 and 1".into());
        }
        floor.min_ssim = v;
    }
    if let Some(v) = opt_f64(map, "max_banding")? {
        if !(0.0..=1.0).contains(&v) {
            return Err("max_banding must be between 0 and 1".into());
        }
        floor.max_banding = v;
    }
    if let Some(v) = opt_f64(map, "min_perceptual")? {
        if !(0.0..=100.0).contains(&v) {
            return Err("min_perceptual must be between 0 and 100".into());
        }
        floor.min_perceptual = v;
    }
    let defects = parse_defects(map)?;
    Ok((limit, settings, floor, defects))
}

/// Validate saved default settings for `scene_qc` in `SettingsRegistry`.
pub fn validate_defaults(values: &serde_json::Map<String, Value>) -> R<()> {
    parse_settings_and_floor(values).map(|_| ())
}

fn validate_output_path(raw: &str) -> R<PathBuf> {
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
    if ext != "json" {
        return Err(format!(
            "Unsupported scene_qc output extension {ext:?}: expected .json"
        ));
    }
    Ok(path)
}

/// Parse positional CLI arguments `--scene-qc <source> [--frames N] [--re-encode-plan REF] [--output PATH]`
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
            "--re-encode-plan" => {
                let reference = a
                    .get(index + 1)
                    .filter(|s| !s.is_empty())
                    .ok_or("--re-encode-plan needs a reference")?;
                request["reference"] = json!(reference);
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
            other => return Err(format!("Unknown --scene-qc argument {other:?}")),
        }
    }
    Ok(request)
}

/// The operation the settings, the bridge and the operations panel speak.
///
/// The request names the `source`, and may bound the pictures it scans with
/// `frames`, configure any QC threshold or quality floor at runtime, name a
/// `reference` the re-encode plan is measured against, and optionally write
/// the JSON report to `output` (`.json` only).
pub fn operation(request: &Value) -> R<Value> {
    let map = request
        .as_object()
        .ok_or("scene_qc input must be a JSON object")?;
    let (limit, settings, floor, defects) = parse_settings_and_floor(map)?;
    let source = match map.get("source") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.as_str(),
        _ => return Err("Name a source".into()),
    };
    let output_path = match map.get("output") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) => Some(validate_output_path(raw)?),
        Some(_) => return Err("output must be a file path".into()),
    };
    let reference_path = match map.get("reference") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) if !raw.trim().is_empty() => Some(PathBuf::from(raw)),
        Some(_) => return Err("reference must be a non-empty file path".into()),
    };
    let path = PathBuf::from(source);
    let pictures = pictures_of(&path, limit)?;
    let clip = clipping_of_with_ceiling(&path, settings.clip_ceiling);
    let mut facts =
        ReviewFacts::collect(&label_of(&path), &pictures, &settings).with_audio(&clip, &settings);
    if let Some(allowed) = defects {
        facts.findings.retain(|finding| allowed.contains(&finding.defect()));
    }
    let receipt = Report {
        frames: facts.frames,
        findings: facts.findings.clone(),
    }
    .receipt()
    .line()
    .to_owned();
    let home = crate::queue::home();
    let verified = match ai_providers::Registry::read(&ai_providers::config_path(&home)) {
        Ok(registry) => {
            let transport = ai_providers::HttpTransport;
            let ai = AiRouter::new(&registry, &transport);
            review_facts(&facts, Some(&ai))
        }
        Err(fault) => {
            let baseline = SceneAdvisor::propose_deterministic(&facts);
            VerifiedProposal {
                proposal: baseline,
                source: DecisionSource::Deterministic,
                fallback: Some(fault),
            }
        }
    };
    let mut value = json!({
        "label": facts.label,
        "frames": facts.frames,
        "size": [facts.width, facts.height],
        "findings": facts.findings.iter().map(Finding::to_value).collect::<Vec<_>>(),
        "receipt": receipt,
        "clipping": facts.clipping.to_value(),
        "review": verified.proposal.to_value(),
        "review_receipt": verified.receipt().line(),
        "source": match verified.source {
            DecisionSource::Refined => "refined",
            DecisionSource::Deterministic => "deterministic",
        },
        "fallback": verified.fallback,
    });
    if let Some(ref_path) = reference_path {
        let reference = pictures_of(&ref_path, limit)?;
        let plan = re_encode_plan(&reference, &pictures, &settings, &floor)?;
        let plan_receipt = plan.receipt().line().to_owned();
        value["re_encode_plan"] = plan.to_value();
        value["re_encode_plan_receipt"] = json!(plan_receipt);
    }
    if let Some(out_path) = output_path {
        let rendered = serde_json::to_string_pretty(&value)
            .map_err(|e| format!("Cannot serialize scene_qc report: {e}"))?;
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create {}: {e}", parent.display()))?;
        }
        std::fs::write(&out_path, rendered.as_bytes())
            .map_err(|e| format!("Cannot write {}: {e}", out_path.display()))?;
        value["exported"] = json!({
            "path": out_path.display().to_string(),
            "bytes": rendered.len(),
            "format": "json",
        });
    }
    Ok(value)
}