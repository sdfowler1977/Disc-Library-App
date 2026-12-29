//! Measurement of the picture quality the encoder delivers.
//!
//! The gate that keeps an encoder honest is a measurement, not a feeling.
//! Every frame of a test sequence is compared with the picture that went in,
//! and the measurement is reduced to the numbers a pass or a fail is decided
//! on: the worst one percent of the frames by peak signal to noise ratio and
//! by structural similarity, the energy that sits on a block boundary, the
//! share of the fine texture that survived, the banding the encoder leaves in
//! a smooth gradient, and the perceptual score of the picture.
//!
//! Banding reads the plateaus a quantised gradient is cut into, at the picture
//! itself and at its two-fold and four-fold area averages. It needs no
//! reference picture, so it reads the picture as it is delivered, and it reads
//! the visibility of a step against the local luma level, so the same step
//! catches the contour a dark sky is left with and leaves a bright one alone.
//!
//! The perceptual score compares a picture with the picture it came from in
//! the XYB colour space over several scales, reading both the structural
//! difference and the detail that is lost along the way. It reports a score
//! from 0 to 100, where the whole hundred is a picture that did not change.
//!
//! The scenes are synthetic on purpose. A busy scene is full of moving fine
//! detail, so an encoder that blurs or smears is caught. A dark scene is full
//! of faint detail and noise, so an encoder that crushes the shadows or that
//! turns the grain into blocking is caught.

use std::fs::File;
use std::path::Path;

use super::compute::ComputeTopology;
use super::h264::{compute_psnr_db, BaselineH264Decoder, H264EncoderConfig, RealH264Encoder};
use super::mp4::Mp4Writer;
use super::types::{MediaTags, MemoryPolicy};

/// The measurement of one frame.
#[derive(Debug, Clone, Copy)]
pub struct FrameQuality {
    /// The peak signal to noise ratio of the luma, in decibels.
    pub psnr_db: f64,
    /// The structural similarity of the luma, between 0 and 1.
    pub ssim: f64,
    /// The share of the picture that bands, between 0 and 1. A whole is a
    /// picture every sample of which sits inside a plateau long enough to be
    /// seen as a contour.
    pub banding: f64,
    /// The perceptual score of the picture against the picture it came from,
    /// from 0 to 100.
    pub perceptual: f64,
}

/// The measurement of a whole sequence.
#[derive(Debug, Clone)]
pub struct QualityReport {
    /// The measurement of every frame, in display order.
    pub frames: Vec<FrameQuality>,
    /// The mean peak signal to noise ratio of the luma, in decibels.
    pub mean_psnr_db: f64,
    /// The lowest peak signal to noise ratio of any frame.
    pub worst_psnr_db: f64,
    /// The worst one percent of the frames by peak signal to noise ratio.
    pub psnr_p01_db: f64,
    /// The mean structural similarity of the luma.
    pub mean_ssim: f64,
    /// The lowest structural similarity of any frame.
    pub worst_ssim: f64,
    /// The worst one percent of the frames by structural similarity.
    pub ssim_p01: f64,
    /// The block boundary energy of the result relative to the source.
    ///
    /// A picture may hold real edges on a block boundary, so the growth is
    /// measured against the picture that went in rather than against a fixed
    /// number. Above one means the encoder put blocks where the source had
    /// none.
    pub blocking_growth: f64,
    /// The share of the fine texture of the source that survived.
    pub grain_retention: f64,
    /// The mean banding of the result, between 0 and 1.
    pub mean_banding: f64,
    /// The highest banding of any frame of the result.
    pub worst_banding: f64,
    /// The worst one percent of the frames by banding.
    pub banding_p99: f64,
    /// The mean perceptual score of the result, from 0 to 100.
    pub mean_perceptual: f64,
    /// The lowest perceptual score of any frame of the result.
    pub worst_perceptual: f64,
    /// The worst one percent of the frames by perceptual score.
    pub perceptual_p01: f64,
}

/// The thresholds a sequence has to clear.
#[derive(Debug, Clone, Copy)]
pub struct QualityGate {
    /// The worst one percent of the frames must reach this ratio.
    pub min_psnr_p01_db: f64,
    /// The worst one percent of the frames must reach this similarity.
    pub min_ssim_p01: f64,
    /// The worst one percent of the frames must not band beyond this share.
    pub max_banding_p99: f64,
    /// The worst one percent of the frames must reach this perceptual score.
    pub min_perceptual_p01: f64,
    /// The block boundary energy must not grow beyond this share.
    pub max_blocking_growth: f64,
    /// The fine texture must keep at least this share.
    pub min_grain_retention: f64,
    /// The fine texture must not grow beyond this share.
    pub max_grain_retention: f64,
}

impl QualityGate {
    /// Check a measurement against the gate and name the first failure.
    pub fn check(&self, report: &QualityReport, scene: &str) -> Result<(), String> {
        if report.psnr_p01_db < self.min_psnr_p01_db {
            return Err(format!(
                "{scene}: the worst one percent of the frames reached {:.2} dB, below the {:.2} dB floor",
                report.psnr_p01_db, self.min_psnr_p01_db
            ));
        }
        if report.ssim_p01 < self.min_ssim_p01 {
            return Err(format!(
                "{scene}: the worst one percent of the frames reached {:.4} similarity, below the {:.4} floor",
                report.ssim_p01, self.min_ssim_p01
            ));
        }
        if report.banding_p99 > self.max_banding_p99 {
            return Err(format!(
                "{scene}: the worst one percent of the frames banded at {:.3}, above the {:.3} ceiling",
                report.banding_p99, self.max_banding_p99
            ));
        }
        if report.perceptual_p01 < self.min_perceptual_p01 {
            return Err(format!(
                "{scene}: the worst one percent of the frames scored {:.1} perceptually, below the {:.1} floor",
                report.perceptual_p01, self.min_perceptual_p01
            ));
        }
        if report.blocking_growth > self.max_blocking_growth {
            return Err(format!(
                "{scene}: the block boundary energy grew to {:.3} of the source, above the {:.3} ceiling",
                report.blocking_growth, self.max_blocking_growth
            ));
        }
        if report.grain_retention < self.min_grain_retention {
            return Err(format!(
                "{scene}: the fine texture kept {:.3} of its share, below the {:.3} floor",
                report.grain_retention, self.min_grain_retention
            ));
        }
        if report.grain_retention > self.max_grain_retention {
            return Err(format!(
                "{scene}: the fine texture kept {:.3} of its share, above the {:.3} ceiling",
                report.grain_retention, self.max_grain_retention
            ));
        }
        Ok(())
    }
}

/// The lowest value that a given share of the measurements falls under.
///
/// The share is a percentage, so one percent is the worst frame of a short
/// sequence. The value is found between the two measurements that bracket it,
/// so a sequence of any length gives a number that moves with the sequence
/// rather than jumping to the last frame.
pub fn percentile(values: &[f64], percent: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if sorted.len() == 1 {
        return sorted[0];
    }
    let rank = (percent / 100.0) * (sorted.len() - 1) as f64;
    let low = rank.floor() as usize;
    let high = rank.ceil() as usize;
    if low == high {
        return sorted[low];
    }
    let weight = rank - low as f64;
    sorted[low] * (1.0 - weight) + sorted[high] * weight
}

/// The structural similarity of two luma planes.
///
/// The windows are eight by eight with a step of four, the constants are the
/// ones of Wang and his co-authors, and the result is the mean over every
/// window.
pub fn ssim(reference: &[u8], test: &[u8], width: usize, height: usize) -> f64 {
    const C1: f64 = (0.01f64 * 255.0) * (0.01f64 * 255.0);
    const C2: f64 = (0.03f64 * 255.0) * (0.03f64 * 255.0);
    if reference.len() != test.len() || width < 8 || height < 8 {
        return 0.0;
    }
    let mut total = 0.0;
    let mut count = 0usize;
    let mut by = 0usize;
    while by + 8 <= height {
        let mut bx = 0usize;
        while bx + 8 <= width {
            let mut sum_x = 0.0;
            let mut sum_y = 0.0;
            let mut sum_xx = 0.0;
            let mut sum_yy = 0.0;
            let mut sum_xy = 0.0;
            for y in by..by + 8 {
                for x in bx..bx + 8 {
                    let a = f64::from(reference[y * width + x]);
                    let b = f64::from(test[y * width + x]);
                    sum_x += a;
                    sum_y += b;
                    sum_xx += a * a;
                    sum_yy += b * b;
                    sum_xy += a * b;
                }
            }
            let n = 64.0;
            let mu_x = sum_x / n;
            let mu_y = sum_y / n;
            let var_x = (sum_xx / n) - mu_x * mu_x;
            let var_y = (sum_yy / n) - mu_y * mu_y;
            let cov = (sum_xy / n) - mu_x * mu_y;
            let numerator = (2.0 * mu_x * mu_y + C1) * (2.0 * cov + C2);
            let denominator = (mu_x * mu_x + mu_y * mu_y + C1) * (var_x + var_y + C2);
            total += numerator / denominator;
            count += 1;
            bx += 4;
        }
        by += 4;
    }
    if count == 0 {
        0.0
    } else {
        total / count as f64
    }
}

/// The energy that sits on a macroblock boundary.
///
/// The luma is measured across every column and every row. The mean step at
/// a boundary of sixteen pixels is compared with the mean step everywhere
/// else. A ratio of one means the boundaries are no worse than the picture,
/// and a ratio well above one means the blocks are showing.
pub fn blocking_index(luma: &[u8], width: usize, height: usize) -> f64 {
    if width < 17 || height < 17 || luma.len() < width * height {
        return 0.0;
    }
    let mut boundary = 0.0;
    let mut boundary_count = 0.0;
    let mut interior = 0.0;
    let mut interior_count = 0.0;
    for y in 0..height {
        for x in 1..width {
            let step = f64::from(luma[y * width + x].abs_diff(luma[y * width + x - 1]));
            if x % 16 == 0 {
                boundary += step;
                boundary_count += 1.0;
            } else {
                interior += step;
                interior_count += 1.0;
            }
        }
    }
    for y in 1..height {
        for x in 0..width {
            let step = f64::from(luma[y * width + x].abs_diff(luma[(y - 1) * width + x]));
            if y % 16 == 0 {
                boundary += step;
                boundary_count += 1.0;
            } else {
                interior += step;
                interior_count += 1.0;
            }
        }
    }
    if boundary_count == 0.0 || interior_count == 0.0 {
        return 0.0;
    }
    let boundary_mean = boundary / boundary_count;
    let interior_mean = interior / interior_count;
    if interior_mean <= 0.0 {
        // A picture whose interior holds no energy at all but whose blocks
        // hold a step is blocked by definition.
        return boundary_mean;
    }
    boundary_mean / interior_mean
}

/// The share of the fine texture of a picture that survived.
///
/// The fine texture is the energy of the second difference of the luma, which
/// rises sharply with detail the eye reads as texture. The energy of the
/// source is compared with the energy of the result.
pub fn grain_retention(reference: &[u8], test: &[u8], width: usize, height: usize) -> f64 {
    if width < 3 || height < 1 || reference.len() < width * height || test.len() < width * height {
        return 0.0;
    }
    let energy = |plane: &[u8]| -> f64 {
        let mut sum = 0.0;
        let mut count = 0.0;
        for y in 0..height {
            for x in 1..width - 1 {
                let left = f64::from(plane[y * width + x - 1]);
                let centre = f64::from(plane[y * width + x]);
                let right = f64::from(plane[y * width + x + 1]);
                let second = left - 2.0 * centre + right;
                sum += second * second;
                count += 1.0;
            }
        }
        if count == 0.0 {
            0.0
        } else {
            sum / count
        }
    };
    let source = energy(reference);
    if source <= 0.0 {
        return 1.0;
    }
    energy(test) / source
}

// ---------------------------------------------------------------------------
// Banding: the quantisation step of a smooth gradient
// ---------------------------------------------------------------------------

/// The region the banding statistic is read over, in samples of the picture.
///
/// A region this large holds several plateaus of a banded gradient and enough
/// samples of a smooth one, so one statistic reads both.
const BAND_REGION: usize = 32;

/// The smallest region the banding statistic is read over, for a picture too
/// small to hold a whole one.
const BAND_MIN_REGION: usize = 8;

/// The number of scales the banding statistic is read at: the picture itself
/// and its two-fold and four-fold area averages.
///
/// Banding whose plateaus are wide reads at the coarse scales and banding
/// whose plateaus are narrow reads at the fine ones, and a gradient masked by
/// grain only shows once the grain is averaged away, so the strongest reading
/// at any scale is the measure.
const BAND_SCALES: usize = 3;

/// The smallest number of contours a region must hold before it is read.
///
/// A region holding one difference in it holds an object boundary rather than a
/// gradient cut into plateaus, and reading it would turn every edge in the
/// picture into banding.
const BAND_MIN_CONTOURS: usize = 4;

/// The shortest run of equal samples that reads as a plateau.
///
/// Dithering leaves one or two equal samples wherever two neighbouring samples
/// happen to land on the same level, and grain does so at random; neither is a
/// contour. A plateau is a run long enough to be seen as a shape of its own,
/// and four samples is the shortest run that is one.
const BAND_MIN_PLATEAU: usize = 4;

/// The share of a region's range that a single step may carry before the
/// region reads as one edge rather than as a banded gradient.
const BAND_MAX_STEP_SHARE: f64 = 0.7;

/// The step that is visible at the darkest levels, in code values.
///
/// A step of one code value is the smoothest gradient an 8 bit picture can
/// carry, so a step of one is never banding at any level.
const BAND_FLOOR_STEP: f64 = 1.0;

/// The share of the local level a step must exceed before it is noticed.
///
/// This is the fraction the eye's own contrast sensitivity works with, so a
/// step of the same size reads as nothing in a bright region and as a contour
/// in a dark one, and a dark sky is caught without a separate rule for it.
const BAND_WEBER_STEP: f64 = 0.01;

/// The visibility at which a region reads as fully banded.
const BAND_FULL_VISIBILITY: f64 = 4.0;

/// The area average of a luma plane over a region of `factor` by `factor`
/// samples, rounded into the code values a plane is stored in.
fn area_average(
    plane: &[u8],
    width: usize,
    height: usize,
    factor: usize,
) -> (Vec<u8>, usize, usize) {
    let factor = factor.min(width.min(height)).max(1);
    let new_width = width / factor;
    let new_height = height / factor;
    let mut out = vec![0u8; new_width * new_height];
    let share = (factor * factor) as u32;
    for row in 0..new_height {
        for column in 0..new_width {
            let mut total = 0u32;
            for dy in 0..factor {
                for dx in 0..factor {
                    let at = (row * factor + dy) * width + column * factor + dx;
                    total += u32::from(plane[at]);
                }
            }
            out[row * new_width + column] = ((total + share / 2) / share) as u8;
        }
    }
    (out, new_width, new_height)
}

/// The banding score of one region of a luma plane, between 0 and 1.
///
/// A smooth gradient carries a different level at every sample, so no two
/// neighbouring samples agree and there is nothing for the eye to see as a
/// contour. A quantised one carries the same level over a run of samples and
/// then steps: the runs are the plateaus and the steps are the contours, and
/// the eye reads the plateaus.
///
/// The score is therefore the share of the region's samples that sit inside a
/// plateau long enough to be seen, multiplied by how visible a step of the size
/// the region actually takes is at the region's own luma level. The second
/// factor is what makes the same step read as banding in a dark region and as
/// nothing in a bright one; the first is what keeps a smooth gradient, however
/// steep, and a dithered one, however coarse, from reading as banding at any
/// level.
fn region_banding_score(plane: &[u8], width: usize, x0: usize, y0: usize, size: usize) -> f64 {
    if size < 2 {
        return 0.0;
    }
    let mut level_total = 0u32;
    let mut lowest = u8::MAX;
    let mut highest = 0u8;
    let mut plateau_samples = 0usize;
    let mut contours = 0usize;
    let mut contour_total = 0u32;
    let mut largest_step = 0u16;
    // Walk one line of `count` samples `stride` apart and count the plateaus
    // and the steps that leave them.
    let mut read = |base: usize, stride: usize, count: usize| {
        let mut start = 0usize;
        let mut previous = plane[base];
        for index in 1..count {
            let value = plane[base + index * stride];
            if value != previous {
                let run = index - start;
                if run >= BAND_MIN_PLATEAU {
                    plateau_samples += run;
                }
                let step = u16::from(previous).abs_diff(u16::from(value));
                contour_total += u32::from(step);
                largest_step = largest_step.max(step);
                contours += 1;
                start = index;
                previous = value;
            }
        }
        let run = count - start;
        if run >= BAND_MIN_PLATEAU {
            plateau_samples += run;
        }
    };
    for row in y0..y0 + size {
        for column in x0..x0 + size {
            let value = plane[row * width + column];
            level_total += u32::from(value);
            lowest = lowest.min(value);
            highest = highest.max(value);
        }
        // Along the line, and then down the column, so that a contour running
        // either way is caught.
        read(row * width + x0, 1, size);
    }
    for column in x0..x0 + size {
        read(y0 * width + column, width, size);
    }
    if contours < BAND_MIN_CONTOURS {
        return 0.0;
    }
    let range = u16::from(highest) - u16::from(lowest);
    if f64::from(range) < 1.0 || f64::from(largest_step) > BAND_MAX_STEP_SHARE * f64::from(range) {
        return 0.0;
    }
    let share = plateau_samples as f64 / (2 * size * size) as f64;
    let mean_step = f64::from(contour_total) / contours as f64;
    let level = f64::from(level_total) / (size * size) as f64;
    let just_noticeable = BAND_FLOOR_STEP + BAND_WEBER_STEP * level;
    let visibility = ((mean_step / just_noticeable - 1.0) / (BAND_FULL_VISIBILITY - 1.0))
        .clamp(0.0, 1.0);
    share * visibility
}

/// The banding score of a whole picture, between 0 and 1.
///
/// Every region contributes its strongest reading at any scale and the score
/// is the mean of those readings, so it reads as the share of the picture that
/// bands. A picture smaller than one region is read as a single region, and a
/// picture too small to hold one at all scores nothing.
pub fn banding_score(y: &[u8], width: usize, height: usize) -> f64 {
    if width < BAND_MIN_REGION || height < BAND_MIN_REGION || y.len() < width * height {
        return 0.0;
    }
    let region = BAND_REGION.min(width).min(height);
    let columns = width / region;
    let rows = height / region;
    let mut strongest = vec![0.0f64; columns * rows];
    for row in 0..rows {
        for column in 0..columns {
            strongest[row * columns + column] =
                region_banding_score(y, width, column * region, row * region, region);
        }
    }
    // The picture is held so that every coarser scale can be read from the
    // scale before it, each one the area average of the one above.
    let mut plane = y.to_vec();
    let mut plane_width = width;
    let mut plane_height = height;
    for scale in 1..BAND_SCALES {
        let (next, next_width, next_height) =
            area_average(&plane, plane_width, plane_height, 2);
        if next_width < 2 || next_height < 2 {
            break;
        }
        plane = next;
        plane_width = next_width;
        plane_height = next_height;
        let factor = 1usize << scale;
        let size = (region / factor).max(1);
        for row in 0..rows {
            for column in 0..columns {
                let x0 = column * region / factor;
                let y0 = row * region / factor;
                if x0 + size > plane_width || y0 + size > plane_height {
                    continue;
                }
                let at = row * columns + column;
                strongest[at] = strongest[at].max(region_banding_score(
                    &plane,
                    plane_width,
                    x0,
                    y0,
                    size,
                ));
            }
        }
    }
    strongest.iter().sum::<f64>() / strongest.len() as f64
}

// ---------------------------------------------------------------------------
// Perceptual quality: the XYB colour space over several scales
// ---------------------------------------------------------------------------

/// The weights of the scales, finest first.
///
/// The finest scale carries the detail the eye reads first, so it carries the
/// most weight, and the coarser scales carry the structure a blur takes.
const PERCEPTUAL_SCALE_WEIGHTS: [f64; 3] = [0.5, 0.3, 0.2];

/// The weights of the three planes of the colour space, luminance first.
///
/// The luminance carries most of the structure the eye reads; the two colour
/// planes carry the colour distortion the luminance cannot show.
const XYB_PLANE_WEIGHTS: [f64; 3] = [0.6, 0.2, 0.2];

/// The window the local statistics are read over, in samples of the scale
/// being measured.
///
/// The same window at every scale keeps every scale comparable with the
/// others.
const PERCEPTUAL_WINDOW: usize = 7;

/// The two constants of the local structural comparison, as the published
/// construction gives them: the first keeps a flat region from dividing by
/// nothing, the second keeps a low contrast region from dividing by its own
/// variance.
const SSIM_K1: f64 = 0.01;
const SSIM_K2: f64 = 0.03;

/// The share of the distortion that the loss of detail carries.
///
/// The rest of the distortion is the structural difference between the two
/// pictures.
const DETAIL_SHARE: f64 = 0.35;

/// The distortion at which the mapping from distortion to score has fallen to
/// a third of the hundred.
///
/// The mapping is monotone, so a picture that did not change scores the whole
/// hundred and no picture can score below zero.
const PERCEPTUAL_DISTORTION_SCALE: f64 = 0.30;

/// The largest excursion of the red minus cyan opponent over the colour cube,
/// reached at the cyan corner, and of the blue minus yellow opponent, reached
/// at the blue corner.
///
/// Dividing by them puts both inside the range the luminance spans, so the
/// three planes are read on comparable terms.
const XYB_RED_EXCURSION: f64 = 0.2493;
const XYB_BLUE_EXCURSION: f64 = 0.8781;

/// The range the luminance plane spans, and the range each opponent plane
/// spans, so that the constants of the structural comparison are taken against
/// the signal each plane actually carries.
const LUMA_RANGE: f64 = 1.0;
const OPPONENT_RANGE: f64 = 2.0;

/// The inverse companding of the display: a code value turned into linear
/// light.
fn linear_light(code: u8) -> f64 {
    let value = f64::from(code) / 255.0;
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

/// The inverse companding of every code value, so that a picture is turned
/// into linear light once and read many times.
fn linear_light_table() -> [f64; 256] {
    let mut table = [0.0f64; 256];
    for (entry, value) in table.iter_mut().enumerate() {
        *value = linear_light(entry as u8);
    }
    table
}

/// The companding the eye applies: the cube root of a signed value.
///
/// It lifts the dark end of the scale, so a change in a shadow is not hidden
/// by the linear domain the colour space is measured in.
fn perceptual_compand(value: f64) -> f64 {
    if value >= 0.0 {
        value.powf(1.0 / 3.0)
    } else {
        -(-value).powf(1.0 / 3.0)
    }
}

/// The three planes of the XYB colour space of one packed colour picture.
///
/// The colour is turned into linear light, into the three primaries of the
/// display, and into the luminance and the two opponent coordinates the eye
/// separates colour into. The luminance keeps the range of linear light and
/// each opponent is divided by the largest excursion it makes over the colour
/// cube, so the three planes are read on comparable terms.
fn xyb_planes(colour: &[u8], table: &[f64; 256]) -> [Vec<f64>; 3] {
    let pixels = colour.len() / 3;
    let mut luminance = Vec::with_capacity(pixels);
    let mut red_cyan = Vec::with_capacity(pixels);
    let mut blue_yellow = Vec::with_capacity(pixels);
    for pixel in colour.chunks_exact(3) {
        let red = table[usize::from(pixel[0])];
        let green = table[usize::from(pixel[1])];
        let blue = table[usize::from(pixel[2])];
        let x = 0.4124564 * red + 0.3575761 * green + 0.1804375 * blue;
        let y = 0.2126729 * red + 0.7151522 * green + 0.0721750 * blue;
        let z = 0.0193339 * red + 0.1191920 * green + 0.9503041 * blue;
        luminance.push(perceptual_compand(y));
        red_cyan.push(perceptual_compand((x - y) / XYB_RED_EXCURSION));
        blue_yellow.push(perceptual_compand((z - y) / XYB_BLUE_EXCURSION));
    }
    [luminance, red_cyan, blue_yellow]
}

/// The summed area table of a plane, so that the sum of any rectangular window
/// is a few table lookups.
fn summed_area(plane: &[f64], width: usize, height: usize) -> Vec<f64> {
    let stride = width + 1;
    let mut table = vec![0.0f64; stride * (height + 1)];
    for row in 0..height {
        let mut carried = 0.0;
        for column in 0..width {
            carried += plane[row * width + column];
            table[(row + 1) * stride + column + 1] = table[row * stride + column + 1] + carried;
        }
    }
    table
}

/// The sum of the rectangle whose corners are `(x0, y0)` and `(x1, y1)`, both
/// included.
fn rectangle_sum(table: &[f64], stride: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> f64 {
    table[(y1 + 1) * stride + x1 + 1]
        - table[y0 * stride + x1 + 1]
        - table[(y1 + 1) * stride + x0]
        + table[y0 * stride + x0]
}

/// The bounds of the window around one sample, held inside the plane.
fn window_bounds(index: usize, extent: usize, radius: usize) -> (usize, usize) {
    (
        index.saturating_sub(radius),
        (index + radius).min(extent.saturating_sub(1)),
    )
}

/// The local structural comparison of two planes over one scale, between 0 and
/// 1.
///
/// Every sample is compared with the local mean, variance and covariance of
/// the window around it, which is what the published construction compares,
/// and the comparison is averaged over the whole plane.
fn plane_similarity(
    reference: &[f64],
    test: &[f64],
    width: usize,
    height: usize,
    dynamic_range: f64,
) -> f64 {
    let radius = PERCEPTUAL_WINDOW / 2;
    let first = (SSIM_K1 * dynamic_range) * (SSIM_K1 * dynamic_range);
    let second = (SSIM_K2 * dynamic_range) * (SSIM_K2 * dynamic_range);
    let squares = |plane: &[f64]| -> Vec<f64> {
        plane.iter().map(|value| value * value).collect()
    };
    let cross: Vec<f64> = reference
        .iter()
        .zip(test.iter())
        .map(|(a, b)| a * b)
        .collect();
    let reference_sum = summed_area(reference, width, height);
    let reference_square = summed_area(&squares(reference), width, height);
    let test_sum = summed_area(test, width, height);
    let test_square = summed_area(&squares(test), width, height);
    let cross_sum = summed_area(&cross, width, height);
    let stride = width + 1;
    let mut total = 0.0;
    for row in 0..height {
        for column in 0..width {
            let (x0, x1) = window_bounds(column, width, radius);
            let (y0, y1) = window_bounds(row, height, radius);
            let count = ((x1 - x0 + 1) * (y1 - y0 + 1)) as f64;
            let mean_reference = rectangle_sum(&reference_sum, stride, x0, y0, x1, y1) / count;
            let mean_test = rectangle_sum(&test_sum, stride, x0, y0, x1, y1) / count;
            let variance_reference =
                rectangle_sum(&reference_square, stride, x0, y0, x1, y1) / count
                    - mean_reference * mean_reference;
            let variance_test =
                rectangle_sum(&test_square, stride, x0, y0, x1, y1) / count - mean_test * mean_test;
            let covariance =
                rectangle_sum(&cross_sum, stride, x0, y0, x1, y1) / count - mean_reference * mean_test;
            let numerator = (2.0 * mean_reference * mean_test + first) * (2.0 * covariance + second);
            let denominator = (mean_reference * mean_reference + mean_test * mean_test + first)
                * (variance_reference + variance_test + second);
            total += numerator / denominator;
        }
    }
    total / (width * height) as f64
}

/// The energy of the high pass of a plane: the part of the picture the local
/// average does not carry, which is the detail the eye reads.
fn high_pass_energy(plane: &[f64], width: usize, height: usize) -> f64 {
    let radius = PERCEPTUAL_WINDOW / 2;
    let table = summed_area(plane, width, height);
    let stride = width + 1;
    let mut total = 0.0;
    for row in 0..height {
        for column in 0..width {
            let (x0, x1) = window_bounds(column, width, radius);
            let (y0, y1) = window_bounds(row, height, radius);
            let count = ((x1 - x0 + 1) * (y1 - y0 + 1)) as f64;
            let local = rectangle_sum(&table, stride, x0, y0, x1, y1) / count;
            let difference = plane[row * width + column] - local;
            total += difference * difference;
        }
    }
    total
}

/// The two-fold area average of every plane of one picture.
fn average_planes(planes: &[Vec<f64>; 3], width: usize, height: usize) -> [Vec<f64>; 3] {
    let new_width = width / 2;
    let new_height = height / 2;
    let mut out: [Vec<f64>; 3] = Default::default();
    for index in 0..planes.len() {
        let source = &planes[index];
        let mut average = Vec::with_capacity(new_width * new_height);
        for row in 0..new_height {
            for column in 0..new_width {
                let at = row * 2 * width + column * 2;
                let total = source[at] + source[at + 1] + source[at + width] + source[at + width + 1];
                average.push(total / 4.0);
            }
        }
        out[index] = average;
    }
    out
}

/// The perceptual score of one packed colour picture against the picture it
/// came from, from 0 to 100.
///
/// Both pictures are read in the XYB colour space over several scales. At
/// every scale the structural comparison reads how far the two pictures
/// differ and the high pass energy reads how much detail the second one lost,
/// and the two are combined into one distortion. The distortion is mapped onto
/// the scale by a monotone curve, so a picture that did not change scores the
/// whole hundred, a lightly changed picture scores near it, and a heavily
/// changed one scores near the bottom.
fn perceptual_score(
    reference: &[u8],
    test: &[u8],
    width: usize,
    height: usize,
    table: &[f64; 256],
) -> f64 {
    let mut reference_planes = xyb_planes(reference, table);
    let mut test_planes = xyb_planes(test, table);
    let mut structural = 0.0;
    let mut detail = 0.0;
    let mut weight = 0.0;
    for (scale, scale_weight) in PERCEPTUAL_SCALE_WEIGHTS.iter().enumerate() {
        let level_width = width >> scale;
        let level_height = height >> scale;
        if level_width < 1 || level_height < 1 {
            break;
        }
        let mut level_structural = 0.0;
        let mut level_detail = 0.0;
        let mut level_weight = 0.0;
        for plane in 0..XYB_PLANE_WEIGHTS.len() {
            let dynamic_range = if plane == 0 {
                LUMA_RANGE
            } else {
                OPPONENT_RANGE
            };
            level_structural += XYB_PLANE_WEIGHTS[plane]
                * (1.0 - plane_similarity(
                    &reference_planes[plane],
                    &test_planes[plane],
                    level_width,
                    level_height,
                    dynamic_range,
                ));
            let reference_energy =
                high_pass_energy(&reference_planes[plane], level_width, level_height);
            let test_energy = high_pass_energy(&test_planes[plane], level_width, level_height);
            // A plane that carries no detail has no detail to lose, so it is
            // not punished for what the second one adds: the structural
            // comparison above is what reads a picture that appeared out of
            // flatness.
            let kept = if reference_energy <= f64::EPSILON {
                1.0
            } else {
                (test_energy / reference_energy).clamp(0.0, 1.0)
            };
            level_detail += XYB_PLANE_WEIGHTS[plane] * (1.0 - kept);
            level_weight += XYB_PLANE_WEIGHTS[plane];
        }
        structural += scale_weight * level_structural / level_weight;
        detail += scale_weight * level_detail / level_weight;
        weight += scale_weight;
        if scale + 1 < PERCEPTUAL_SCALE_WEIGHTS.len() {
            reference_planes = average_planes(&reference_planes, level_width, level_height);
            test_planes = average_planes(&test_planes, level_width, level_height);
        }
    }
    if weight <= 0.0 {
        // A picture too small to read over any scale is not shown to have
        // changed, which is what the whole hundred reads.
        return 100.0;
    }
    let distortion =
        (1.0 - DETAIL_SHARE) * (structural / weight) + DETAIL_SHARE * (detail / weight);
    (100.0 * (-distortion / PERCEPTUAL_DISTORTION_SCALE).exp()).clamp(0.0, 100.0)
}

/// Full-reference multiscale colour and detail score for one pair of RGB24
/// pictures. Partial buffers must never look like a perfect (empty) picture.
pub fn perceptual_rgb24(
    reference: &[u8],
    decoded: &[u8],
    width: usize,
    height: usize,
) -> Result<f64, String> {
    let bytes = width.checked_mul(height).and_then(|n| n.checked_mul(3))
        .ok_or("Perceptual picture dimensions overflow")?;
    if bytes == 0 || reference.len() != bytes || decoded.len() != bytes {
        return Err("Perceptual measurement needs two complete RGB pictures".into());
    }
    static TABLE: std::sync::OnceLock<[f64; 256]> = std::sync::OnceLock::new();
    let score = perceptual_score(reference, decoded, width, height, TABLE.get_or_init(linear_light_table));
    if !score.is_finite() {
        return Err("Perceptual measurement is not finite".into());
    }
    Ok(score)
}

/// Measure a whole sequence against the pictures that went in.
///
/// The two lists must be in the same order: the first picture is compared
/// with the first result.
pub fn measure_sequence(
    reference: &[SceneFrame],
    result: &[SceneFrame],
    width: usize,
    height: usize,
) -> Result<QualityReport, String> {
    let count = reference.len().min(result.len());
    let mut frames = Vec::with_capacity(count);
    let mut psnr_values = Vec::with_capacity(count);
    let mut ssim_values = Vec::with_capacity(count);
    let mut banding_values = Vec::with_capacity(count);
    let mut perceptual_values = Vec::with_capacity(count);
    let mut growth = 0.0;
    let mut retention = 0.0;
    for index in 0..count {
        let psnr = compute_psnr_db(&reference[index].y, &result[index].y);
        let similarity = ssim(&reference[index].y, &result[index].y, width, height);
        let banding = banding_score(&result[index].y, width, height);
        let reference_colour = super::color::yuv420p_to_rgb24(
            &reference[index].y,
            &reference[index].u,
            &reference[index].v,
            width,
            height,
        )?;
        let result_colour = super::color::yuv420p_to_rgb24(
            &result[index].y,
            &result[index].u,
            &result[index].v,
            width,
            height,
        )?;
        let perceptual = perceptual_rgb24(&reference_colour, &result_colour, width, height)?;
        frames.push(FrameQuality {
            psnr_db: psnr,
            ssim: similarity,
            banding,
            perceptual,
        });
        psnr_values.push(psnr);
        ssim_values.push(similarity);
        banding_values.push(banding);
        perceptual_values.push(perceptual);
        let source_blocks = blocking_index(&reference[index].y, width, height);
        let result_blocks = blocking_index(&result[index].y, width, height);
        growth += if source_blocks > 0.0 {
            result_blocks / source_blocks
        } else {
            1.0
        };
        retention += grain_retention(&reference[index].y, &result[index].y, width, height);
    }
    let divisor = count.max(1) as f64;
    Ok(QualityReport {
        worst_psnr_db: psnr_values.iter().copied().fold(f64::INFINITY, f64::min),
        worst_ssim: ssim_values.iter().copied().fold(f64::INFINITY, f64::min),
        mean_psnr_db: psnr_values.iter().sum::<f64>() / divisor,
        mean_ssim: ssim_values.iter().sum::<f64>() / divisor,
        psnr_p01_db: percentile(&psnr_values, 1.0),
        ssim_p01: percentile(&ssim_values, 1.0),
        blocking_growth: growth / divisor,
        grain_retention: retention / divisor,
        mean_banding: banding_values.iter().sum::<f64>() / divisor,
        worst_banding: banding_values
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max),
        banding_p99: percentile(&banding_values, 99.0),
        mean_perceptual: perceptual_values.iter().sum::<f64>() / divisor,
        worst_perceptual: perceptual_values
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min),
        perceptual_p01: percentile(&perceptual_values, 1.0),
        frames,
    })
}

/// One synthetic picture, in the shape the encoder takes.
#[derive(Debug, Clone)]
pub struct SceneFrame {
    /// The luma plane.
    pub y: Vec<u8>,
    /// The blue difference chroma plane.
    pub u: Vec<u8>,
    /// The red difference chroma plane.
    pub v: Vec<u8>,
}

/// A busy scene: fine moving detail over a moving background.
///
/// The detail is a field of small shapes that change from frame to frame, so
/// an encoder that blurs, smears or drops the fine texture loses measurably.
pub fn busy_scene(width: usize, height: usize, frame: usize) -> SceneFrame {
    let mut y = vec![0u8; width * height];
    let mut u = vec![128u8; (width / 2) * (height / 2)];
    let mut v = vec![128u8; (width / 2) * (height / 2)];
    let shift = frame * 3;
    for py in 0..height {
        for px in 0..width {
            // A moving diagonal ramp gives the motion search real work.
            let base = 40 + ((px + shift) * 120 / width.max(1)) + ((py + shift / 2) * 60 / height.max(1));
            // A field of small shapes that move with the frame.
            let cell_x = (px + shift) / 5;
            let cell_y = (py + shift / 2) / 5;
            let shape = ((cell_x * 7 + cell_y * 13 + frame * 5) & 15) as i32;
            let edge = if shape < 4 {
                90
            } else if shape < 8 {
                -60
            } else if shape < 12 {
                35
            } else {
                -20
            };
            y[py * width + px] = (base as i32 + edge).clamp(0, 255) as u8;
        }
    }
    for py in 0..(height / 2) {
        for px in 0..(width / 2) {
            u[py * (width / 2) + px] = (110 + ((px + shift) % 70)) as u8;
            v[py * (width / 2) + px] = (140 - ((py + shift / 2) % 60)) as u8;
        }
    }
    SceneFrame { y, u, v }
}

/// A dark scene: faint detail and sensor noise on a near black picture.
///
/// The picture sits low enough that a quantiser that works on the bright
/// range can crush it, and the noise is fine enough that an encoder that
/// spends its bits on it turns the shadows into blocking.
pub fn dark_scene(width: usize, height: usize, frame: usize) -> SceneFrame {
    let mut y = vec![0u8; width * height];
    let u = vec![128u8; (width / 2) * (height / 2)];
    let v = vec![128u8; (width / 2) * (height / 2)];
    let shift = frame * 2;
    for py in 0..height {
        for px in 0..width {
            // A faint moving shape, kept just above the black point.
            let ramp = ((px + shift) * 12 / width.max(1)) as i32;
            let body = if ((px + shift) / 12) % 3 == 0 && ((py + shift / 2) / 12) % 2 == 0 {
                14
            } else {
                0
            };
            // A fixed noise pattern, so the grain is the same in every frame.
            let noise = (((px * 31 + py * 17) & 15) as i32) - 8;
            y[py * width + px] = (12 + ramp + body + noise).clamp(0, 255) as u8;
        }
    }
    SceneFrame { y, u, v }
}

/// What a run of the pipeline produced.
#[derive(Debug, Clone)]
pub struct SceneRun {
    /// The pictures that went into the encoder.
    pub source: Vec<SceneFrame>,
    /// The pictures that came out of the file, in display order.
    pub decoded: Vec<SceneFrame>,
    /// The measurement of the run.
    pub report: QualityReport,
}

/// Encode a scene into an MP4 file, read the file back and measure it.
///
/// The whole path is walked, not just the encoder: the pictures go in, the
/// file is written, the file is read back and its pictures are decoded and
/// measured. A file that cannot be played is therefore a failure of the
/// measurement and not a surprise later.
pub fn encode_scene_to_mp4(
    scene: &dyn Fn(usize, usize, usize) -> SceneFrame,
    frame_count: usize,
    width: usize,
    height: usize,
    config: H264EncoderConfig,
    target: &Path,
) -> Result<SceneRun, String> {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let fps = config.fps.max(1);
    let mut encoder = RealH264Encoder::with_config(config);
    let mut writer = Mp4Writer::create(
        target,
        width as u32,
        height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )?;
    writer.set_video_config(encoder.avcc_record());
    let mut source = Vec::with_capacity(frame_count);
    for index in 0..frame_count {
        let frame = scene(width, height, index);
        source.push(frame.clone());
        let pts = (index as u64 * 1_000_000) / u64::from(fps);
        for (compressed, _) in encoder.encode_picture(
            &topology,
            &frame.y,
            &frame.u,
            &frame.v,
            pts,
            index == 0,
        ) {
            writer.write_video_sample_at(
                &compressed.avcc_sample,
                compressed.keyframe,
                compressed.composition_offset_frames,
            )?;
        }
    }
    for (compressed, _) in encoder.flush_pictures(&topology) {
        writer.write_video_sample_at(
            &compressed.avcc_sample,
            compressed.keyframe,
            compressed.composition_offset_frames,
        )?;
    }
    writer.finish()?;

    let tracks = super::mp4::read_tracks(target)?;
    let track = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The finished file holds no picture track")?;
    let mut file = File::open(target).map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut decoder = BaselineH264Decoder::from_avcc(&encoder.avcc_record())?;
    let count = track.sizes.len();
    let mut in_decode_order = Vec::with_capacity(count);
    for index in 0..count {
        let sample = super::mp4::read_sample(&mut file, track, index)?;
        let picture = decoder.decode_avcc_sample(&sample)?;
        in_decode_order.push(SceneFrame {
            y: picture.y,
            u: picture.u,
            v: picture.v,
        });
    }
    // A file that shows its pictures in another order says when each one is
    // shown, so the pictures are put back into the order they are seen in.
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|index| {
        *index as i64 * track.sample_delta as i64
            + track.composition_offsets.get(*index).copied().unwrap_or(0) as i64
    });
    let decoded: Vec<SceneFrame> = order
        .iter()
        .map(|index| in_decode_order[*index].clone())
        .collect();
    let report = measure_sequence(&source, &decoded, width, height)?;
    Ok(SceneRun {
        source,
        decoded,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::h264::RateControlMode;

    #[test]
    fn target_quality_requires_complete_colour_and_detects_chroma_loss() {
        let rgb = [160, 69, 50].repeat(64);
        let grey = vec![90; rgb.len()];
        assert!(perceptual_rgb24(&[], &[], 0, 8).is_err());
        assert!(perceptual_rgb24(&rgb, &grey[1..], 8, 8).is_err());
        assert_eq!(perceptual_rgb24(&rgb, &rgb, 8, 8).unwrap(), 100.0);
        assert!(perceptual_rgb24(&rgb, &grey, 8, 8).unwrap() < 100.0);
    }

    #[test]
    fn a_picture_against_itself_is_perfect() {
        let frame = busy_scene(64, 48, 3);
        let report = measure_sequence(&[frame.clone()], &[frame.clone()], 64, 48).expect("measure");
        assert!(report.psnr_p01_db > 90.0, "{}", report.psnr_p01_db);
        assert!(report.ssim_p01 > 0.999, "{}", report.ssim_p01);
        assert!((report.blocking_growth - 1.0).abs() < 1e-9);
        assert!((report.grain_retention - 1.0).abs() < 0.001);
        assert!(
            (report.perceptual_p01 - 100.0).abs() < 1e-9,
            "a picture against itself scored {}",
            report.perceptual_p01
        );
        assert!(
            report.banding_p99 < 0.35,
            "a picture against itself banded at {}",
            report.banding_p99
        );
    }

    #[test]
    fn a_blurred_picture_measures_worse_than_the_original() {
        let frame = busy_scene(64, 48, 3);
        let mut blurred = frame.y.clone();
        for py in 0..48usize {
            for px in 0..64usize {
                let left = blurred[py * 64 + px.saturating_sub(1)];
                let right = blurred[py * 64 + (px + 1).min(63)];
                let here = blurred[py * 64 + px];
                blurred[py * 64 + px] = ((u16::from(left) + u16::from(here) + u16::from(right)) / 3) as u8;
            }
        }
        let soft_frame = SceneFrame {
            y: blurred,
            u: frame.u.clone(),
            v: frame.v.clone(),
        };
        let sharp = measure_sequence(&[frame.clone()], &[frame.clone()], 64, 48).expect("measure");
        let soft = measure_sequence(&[frame.clone()], &[soft_frame], 64, 48).expect("measure");
        assert!(soft.psnr_p01_db < sharp.psnr_p01_db);
        assert!(soft.ssim_p01 < sharp.ssim_p01);
        assert!(soft.grain_retention < sharp.grain_retention);
        assert!(
            soft.perceptual_p01 < sharp.perceptual_p01,
            "a blur scored {} against {} sharp",
            soft.perceptual_p01,
            sharp.perceptual_p01
        );
    }

    #[test]
    fn the_percentile_finds_the_worst_frame() {
        let values = [30.0, 31.0, 32.0, 33.0, 40.0];
        assert!((percentile(&values, 1.0) - 30.04).abs() < 1e-9);
        assert!((percentile(&values, 100.0) - 40.0).abs() < 1e-9);
        assert!((percentile(&[], 1.0)).abs() < 1e-9);
    }

    /// A smooth gradient between two luma levels, running along the diagonal.
    ///
    /// It runs along the diagonal rather than across so that neither axis of
    /// the picture is flat: a gradient with identical rows would read as a
    /// plateau down every column whatever the dither, and the measure would be
    /// proved against a fixture that cannot band.
    fn gradient(width: usize, height: usize, first: f64, last: f64) -> Vec<u8> {
        let mut plane = vec![0u8; width * height];
        for row in 0..height {
            for column in 0..width {
                let across = column as f64 / (width.max(1) - 1) as f64;
                let down = row as f64 / (height.max(1) - 1) as f64;
                plane[row * width + column] = (first + (last - first) * (across + down) / 2.0) as u8;
            }
        }
        plane
    }

    /// The ordered pattern a smooth gradient is spread over so that its
    /// contour is broken up, in the range -1 to 1.
    fn dither(column: usize, row: usize) -> f64 {
        const ORDER: [i32; 16] = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
        let step = ORDER[(row % 4) * 4 + column % 4];
        (f64::from(step) + 0.5) / 8.0 - 1.0
    }

    /// The luma cut into plateaus of `step` code values, which is the shape a
    /// quantiser leaves behind.
    fn plateaus(plane: &[u8], step: u8) -> Vec<u8> {
        let step = u16::from(step.max(1));
        plane
            .iter()
            .map(|value| (u16::from(*value) / step * step) as u8)
            .collect()
    }

    #[test]
    fn a_banded_gradient_scores_sharply_higher_than_a_dithered_one() {
        let smooth = gradient(192, 128, 16.0, 220.0);
        let mut dithered = vec![0u8; smooth.len()];
        for (row, chunk) in dithered.chunks_mut(192).enumerate() {
            for (column, value) in chunk.iter_mut().enumerate() {
                let exact = f64::from(smooth[row * 192 + column]) + dither(column, row);
                *value = exact.clamp(0.0, 255.0).round() as u8;
            }
        }
        let banded = plateaus(&smooth, 8);
        let banded_score = banding_score(&banded, 192, 128);
        let dithered_score = banding_score(&dithered, 192, 128);
        eprintln!(
            "BANDING banded={banded_score:.3} dithered={dithered_score:.3} gap={:.3}",
            banded_score - dithered_score
        );
        assert!(
            banded_score > 0.5,
            "a gradient cut into plateaus of 8 scored only {banded_score:.3}"
        );
        assert!(
            dithered_score < 0.15,
            "a dithered gradient scored {dithered_score:.3}"
        );
        assert!(
            banded_score > dithered_score + 0.35,
            "banded {banded_score:.3} against dithered {dithered_score:.3}"
        );
    }

    #[test]
    fn a_dark_gradient_bands_more_than_a_bright_one_at_the_same_step() {
        let dark = plateaus(&gradient(192, 128, 8.0, 64.0), 3);
        let bright = plateaus(&gradient(192, 128, 150.0, 240.0), 3);
        let dark_score = banding_score(&dark, 192, 128);
        let bright_score = banding_score(&bright, 192, 128);
        assert!(
            dark_score > bright_score + 0.1,
            "a dark gradient banded at {dark_score:.3} against {bright_score:.3} bright"
        );
        assert!(dark_score > 0.2, "the dark gradient scored only {dark_score:.3}");
    }

    #[test]
    fn a_flat_picture_and_a_hard_edge_do_not_band() {
        let flat = vec![120u8; 192 * 128];
        assert!(banding_score(&flat, 192, 128) < 1e-9);
        let mut edged = vec![20u8; 192 * 128];
        for row in 0..128 {
            for column in 100..192 {
                edged[row * 192 + column] = 220;
            }
        }
        assert!(
            banding_score(&edged, 192, 128) < 0.05,
            "a hard edge banded at {}",
            banding_score(&edged, 192, 128)
        );
        let mut noisy = vec![0u8; 192 * 128];
        for (index, value) in noisy.iter_mut().enumerate() {
            *value = (100 + ((index * 37 + index / 192 * 101) % 41)) as u8;
        }
        assert!(
            banding_score(&noisy, 192, 128) < 0.15,
            "grain banded at {}",
            banding_score(&noisy, 192, 128)
        );
    }

    #[test]
    fn a_step_on_a_block_boundary_is_seen_as_blocking() {
        let mut luma = vec![100u8; 64 * 64];
        for row in 0..64 {
            for col in 32..64 {
                luma[row * 64 + col] = 160;
            }
        }
        assert!(blocking_index(&luma, 64, 64) > 2.0);
        let flat = vec![100u8; 64 * 64];
        assert!(blocking_index(&flat, 64, 64) < 0.01);
    }


    /// The gate the busy scene has to clear.
    ///
    /// The busy scene is full of fine moving detail, so the floor on the
    /// worst one percent of the frames is high and the floor on the share of
    /// the fine texture that survives is high too.
    ///
    /// The two banding ceilings and the perceptual floor are set from what the
    /// pipeline actually measures rather than from round numbers. Measured, the
    /// busy scene bands at 0.000 on its worst one percent and the crushed dark
    /// scene at 0.048, while a gradient cut into plateaus of eight code values
    /// reads 0.844 and a dithered one reads 0.000; a ceiling of a quarter
    /// therefore passes every picture this pipeline produces by a wide margin
    /// and refuses a genuinely banded one.
    fn busy_gate() -> QualityGate {
        QualityGate {
            min_psnr_p01_db: 31.0,
            min_ssim_p01: 0.98,
            max_banding_p99: 0.25,
            min_perceptual_p01: 40.0,
            max_blocking_growth: 1.25,
            min_grain_retention: 0.60,
            max_grain_retention: 1.20,
        }
    }

    /// The gate the dark scene has to clear.
    ///
    /// The noise of the dark scene sits under the quantiser, so removing it is
    /// the right answer and the floor on the surviving texture is low. What
    /// the gate does hold is that the noise is not amplified and that the
    /// shadows do not turn into blocks.
    ///
    /// The noise of the dark scene sits under the quantiser, so removing it is
    /// the right answer and the floor on the surviving texture is low. What
    /// the gate does hold is that the noise is not amplified and that the
    /// shadows do not turn into blocks.
    ///
    /// The perceptual floor is set below the busy scene's for the same reason.
    /// The dark scene's own score is carried down by the grain it loses, which
    /// this gate already allows: measured, the dark scene scores 38.7 on its
    /// worst one percent and keeps 0.129 of its grain. The floor is therefore
    /// set to catch a dark picture that loses its *structure*, and
    /// `the_dark_scene_clears_the_quality_gate` proves the floor can fail by
    /// putting the same scene through a quantiser coarse enough to do that,
    /// which scores 10.0.
    fn dark_gate() -> QualityGate {
        QualityGate {
            min_psnr_p01_db: 34.0,
            min_ssim_p01: 0.85,
            max_banding_p99: 0.25,
            min_perceptual_p01: 28.0,
            max_blocking_growth: 1.10,
            min_grain_retention: 0.05,
            max_grain_retention: 1.20,
        }
    }

    #[test]
    fn the_busy_scene_clears_the_quality_gate() {
        let dir = std::env::temp_dir().join(format!("disc-quality-busy-gate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        let target = dir.join("busy.mp4");
        let config = H264EncoderConfig::new(160, 128, 25, 600);
        let run = encode_scene_to_mp4(&busy_scene, 12, 160, 128, config, &target).expect("run");
        assert_eq!(run.decoded.len(), 12);
        eprintln!(
            "BUSY mean_psnr={:.2} p01_psnr={:.2} mean_ssim={:.4} p01_ssim={:.4} blocking_growth={:.3} grain={:.3} banding_p99={:.3} worst_banding={:.3} perceptual_p01={:.1} mean_perceptual={:.1}",
            run.report.mean_psnr_db,
            run.report.psnr_p01_db,
            run.report.mean_ssim,
            run.report.ssim_p01,
            run.report.blocking_growth,
            run.report.grain_retention,
            run.report.banding_p99,
            run.report.worst_banding,
            run.report.perceptual_p01,
            run.report.mean_perceptual
        );
        busy_gate().check(&run.report, "busy").expect("busy gate");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_dark_scene_clears_the_quality_gate() {
        let dir = std::env::temp_dir().join(format!("disc-quality-dark-gate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        let target = dir.join("dark.mp4");
        let config = H264EncoderConfig::new(160, 128, 25, 600);
        let run = encode_scene_to_mp4(&dark_scene, 12, 160, 128, config, &target).expect("run");
        assert_eq!(run.decoded.len(), 12);
        eprintln!(
            "DARK mean_psnr={:.2} p01_psnr={:.2} mean_ssim={:.4} p01_ssim={:.4} blocking_growth={:.3} grain={:.3} banding_p99={:.3} worst_banding={:.3} perceptual_p01={:.1} mean_perceptual={:.1}",
            run.report.mean_psnr_db,
            run.report.psnr_p01_db,
            run.report.mean_ssim,
            run.report.ssim_p01,
            run.report.blocking_growth,
            run.report.grain_retention,
            run.report.banding_p99,
            run.report.worst_banding,
            run.report.perceptual_p01,
            run.report.mean_perceptual
        );
        let gate = dark_gate();
        gate.check(&run.report, "dark").expect("dark gate");

        // A floor that nothing can fail proves nothing, so the same scene is
        // put through a quantiser coarse enough to take the structure of the
        // shadows with it, and the gate is shown to refuse that picture.
        let coarse_target = dir.join("dark-coarse.mp4");
        let mut coarse = H264EncoderConfig::new(160, 128, 25, 600);
        coarse.rate_control = RateControlMode::Cqp { qp: 46 };
        coarse.qp_min = 46;
        coarse.qp_max = 46;
        let crushed =
            encode_scene_to_mp4(&dark_scene, 12, 160, 128, coarse, &coarse_target).expect("run");
        eprintln!(
            "DARK-CRUSHED mean_psnr={:.2} p01_ssim={:.4} grain={:.3} banding_p99={:.3} perceptual_p01={:.1} mean_perceptual={:.1}",
            crushed.report.mean_psnr_db,
            crushed.report.ssim_p01,
            crushed.report.grain_retention,
            crushed.report.banding_p99,
            crushed.report.perceptual_p01,
            crushed.report.mean_perceptual
        );
        assert!(
            crushed.report.perceptual_p01 < gate.min_perceptual_p01,
            "a picture crushed to {} still cleared the floor of {}",
            crushed.report.perceptual_p01,
            gate.min_perceptual_p01
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_file_with_pictures_that_wait_clears_the_quality_gate() {
        let dir = std::env::temp_dir().join(format!("disc-quality-busy-waiting-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        let target = dir.join("busy-waiting.mp4");
        let mut config = H264EncoderConfig::new(160, 128, 25, 600);
        config.b_frames = 1;
        let run = encode_scene_to_mp4(&busy_scene, 12, 160, 128, config, &target).expect("run");
        assert_eq!(run.decoded.len(), 12);
        eprintln!(
            "BUSY-WAITING mean_psnr={:.2} p01_psnr={:.2} mean_ssim={:.4} p01_ssim={:.4} blocking_growth={:.3} grain={:.3} banding_p99={:.3} worst_banding={:.3} perceptual_p01={:.1} mean_perceptual={:.1}",
            run.report.mean_psnr_db,
            run.report.psnr_p01_db,
            run.report.mean_ssim,
            run.report.ssim_p01,
            run.report.blocking_growth,
            run.report.grain_retention,
            run.report.banding_p99,
            run.report.worst_banding,
            run.report.perceptual_p01,
            run.report.mean_perceptual
        );
        busy_gate().check(&run.report, "busy with pictures that wait").expect("busy gate");

        // The file says when each picture is shown, so the pictures come back
        // in the order they were meant to be seen.
        let bytes = std::fs::read(&target).expect("read");
        assert!(
            bytes.windows(4).any(|w| w == b"ctts"),
            "a file with pictures that wait must say when they are shown"
        );
        let tracks = crate::media_pipeline::mp4::read_tracks(&target).expect("tracks");
        let video = tracks.iter().find(|t| t.is_video()).expect("a video track");
        assert_eq!(video.composition_offsets.len(), 12);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The packed colour of one picture of a scene.
    fn colour_of(scene: &SceneFrame, width: usize, height: usize) -> Vec<u8> {
        crate::media_pipeline::color::yuv420p_to_rgb24(
            &scene.y,
            &scene.u,
            &scene.v,
            width,
            height,
        )
        .expect("colour")
    }

    /// Take `passes` three-sample averages over a packed colour picture, which
    /// is what taking detail away looks like.
    fn soften_colour(colour: &[u8], width: usize, height: usize, passes: usize) -> Vec<u8> {
        let mut current = colour.to_vec();
        for _ in 0..passes {
            let mut next = current.clone();
            for row in 0..height {
                for column in 0..width {
                    for channel in 0..3 {
                        let at = (row * width + column) * 3 + channel;
                        let left = current[(row * width + column.saturating_sub(1)) * 3 + channel];
                        let right =
                            current[(row * width + (column + 1).min(width - 1)) * 3 + channel];
                        let total =
                            u16::from(left) + u16::from(current[at]) + u16::from(right);
                        next[at] = (total / 3) as u8;
                    }
                }
            }
            current = next;
        }
        current
    }

    /// Round every sample of a packed colour picture onto a grid of `step`
    /// code values, which is what taking levels away looks like.
    fn quantise_colour(colour: &[u8], step: u8) -> Vec<u8> {
        let step = u16::from(step.max(1));
        colour
            .iter()
            .map(|value| (u16::from(*value) / step * step) as u8)
            .collect()
    }

    /// The perceptual score reads a loss of detail and a loss of levels in the
    /// same direction, and the more of either the lower it goes.
    #[test]
    fn the_perceptual_score_ranks_degradation_monotonically() {
        let width = 96;
        let height = 64;
        let table = linear_light_table();
        let reference = colour_of(&busy_scene(width, height, 1), width, height);
        let lightly = soften_colour(&reference, width, height, 1);
        let more = soften_colour(&reference, width, height, 2);
        let heavily = quantise_colour(&soften_colour(&reference, width, height, 3), 16);

        let clean = perceptual_score(&reference, &reference, width, height, &table);
        let first = perceptual_score(&reference, &lightly, width, height, &table);
        let second = perceptual_score(&reference, &more, width, height, &table);
        let third = perceptual_score(&reference, &heavily, width, height, &table);

        assert!(
            (clean - 100.0).abs() < 1e-9,
            "an unchanged picture scored {clean}"
        );
        assert!(first < clean, "one pass scored {first}");
        assert!(
            second < first,
            "two passes scored {second} against one at {first}"
        );
        assert!(
            third < second,
            "three passes and coarse levels scored {third} against two at {second}"
        );
        assert!(
            first - third > 5.0,
            "the ladder only spans {first:.1} to {third:.1}"
        );
    }

    /// The score also reads a loss of colour, which the luminance alone cannot
    /// show.
    #[test]
    fn the_perceptual_score_reads_a_colour_loss_a_grey_picture_hides() {
        let width = 64;
        let height = 48;
        let table = linear_light_table();
        let reference = colour_of(&busy_scene(width, height, 1), width, height);
        // The same luma with the colour taken out of it.
        let grey = reference
            .chunks_exact(3)
            .flat_map(|pixel| {
                let luma = (u32::from(pixel[0]) * 299 + u32::from(pixel[1]) * 587
                    + u32::from(pixel[2]) * 114)
                    / 1000;
                [luma as u8, luma as u8, luma as u8]
            })
            .collect::<Vec<u8>>();
        let scored = perceptual_score(&reference, &grey, width, height, &table);
        assert!(
            scored < 99.0,
            "colour taken out of a picture still scored {scored}"
        );
    }

    /// A picture that changed is not shown to have changed less than one that
    /// did not, whatever the change was.
    #[test]
    fn the_perceptual_score_is_bounded_and_never_rises_above_the_original() {
        let width = 64;
        let height = 48;
        let table = linear_light_table();
        let scene = busy_scene(width, height, 2);
        let reference = colour_of(&scene, width, height);
        for step in [1u8, 4, 16, 64, 128] {
            let degraded = quantise_colour(&reference, step);
            let scored = perceptual_score(&reference, &degraded, width, height, &table);
            assert!(
                (0.0..=100.0).contains(&scored),
                "a step of {step} scored {scored}"
            );
            assert!(scored <= 100.0, "a step of {step} scored {scored}");
        }
        // A picture too small to read over any scale is not shown to have
        // changed.
        let tiny = colour_of(&busy_scene(4, 4, 0), 4, 4);
        assert!((perceptual_score(&tiny, &tiny, 4, 4, &table) - 100.0).abs() < 1e-9);
    }

    /// Encode the same scene at three quantisers and read the perceptual score
    /// of each run: the coarser the quantiser, the lower the score.
    ///
    /// A fixed quantiser is used rather than a target bitrate because the rate
    /// controller has a floor: below it every target lands on the same
    /// quantiser and the three files come back identical, which would prove
    /// nothing about the score.
    #[test]
    fn a_coarser_quantiser_scores_lower_than_a_finer_one() {
        let width = 96;
        let height = 64;
        let dir = std::env::temp_dir().join(format!("disc-quality-ladder-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        let mut scores = Vec::new();
        for (name, qp) in [("fine", 18u8), ("middle", 30), ("coarse", 42)] {
            let target = dir.join(format!("{name}.mp4"));
            let mut config = H264EncoderConfig::new(width, height, 25, 600);
            config.rate_control = RateControlMode::Cqp { qp };
            config.qp_min = qp;
            config.qp_max = qp;
            let run = encode_scene_to_mp4(&busy_scene, 6, width, height, config, &target)
                .expect("run");
            assert_eq!(run.decoded.len(), 6);
            eprintln!(
                "{name} qp={qp} mean_psnr={:.2} p01_ssim={:.4} perceptual_p01={:.2} mean_perceptual={:.2} banding_p99={:.3}",
                run.report.mean_psnr_db,
                run.report.ssim_p01,
                run.report.perceptual_p01,
                run.report.mean_perceptual,
                run.report.banding_p99
            );
            scores.push(run.report.mean_perceptual);
            let _ = std::fs::remove_file(&target);
        }
        assert!(
            scores[0] > scores[1],
            "a fine quantiser scored {} against a middle one at {}",
            scores[0],
            scores[1]
        );
        assert!(
            scores[1] > scores[2],
            "a middle quantiser scored {} against a coarse one at {}",
            scores[1],
            scores[2]
        );
        assert!(
            scores[0] - scores[2] > 5.0,
            "the ladder only spans {:.1} to {:.1}",
            scores[0],
            scores[2]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
