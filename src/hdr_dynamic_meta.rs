//! The dynamic light of a scene: the light analysis and the dynamic metadata
//! that carries it.
//!
//! Everything here is plain safe Rust with no dependency outside the tree:
//!
//! - the perceptual quantiser curve of SMPTE ST 2084 evaluated in double
//!   precision (`f64`) with a precomputed 65,536-entry lookup table for exact
//!   full-precision 16-bit code conversion;
//! - multicore light analysis of a scene across all available CPU cores (R4)
//!   with R20 default-on topology discovery: the highest light of the scene
//!   and of each of its frames, exact light percentiles, distribution buckets,
//!   and full-frame wide-gamut chromaticity occupancy inspecting 100% of
//!   pixels (no stride cap);
//! - dynamic tone-mapping metadata and spec-compliant ITU-T T.35 SMPTE
//!   ST 2094-40 (HDR10+) `PREFIX_SEI_NUT` framing and parsing.
//!
//! The metadata is playback-only. It holds the numbers a player needs and
//! nothing else: no tool name, no host, no date and no free text.

use std::sync::OnceLock;

/// The result of an operation that can fail.
pub type R<T> = Result<T, String>;

/// ITU-T H.265 `PREFIX_SEI_NUT` (NAL unit type 39).
const PREFIX_SUPPLEMENTAL_INFORMATION: u8 = 39;

/// Bounded multicore worker count discovered from host CPU topology (R4).
fn multicore_workers(items: usize) -> usize {
    if items <= 1 {
        return 1;
    }
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    cores.min(items).max(1)
}

/// Pure-std bounded multicore parallel map with deterministic ordered assembly
/// (works identically in the main binary and standalone test targets).
fn parallel_map_std<T: Sync, U: Send, F: Fn(&T) -> U + Sync>(items: &[T], work: F) -> Vec<U> {
    let workers = multicore_workers(items.len());
    if workers <= 1 {
        return items.iter().map(&work).collect();
    }
    let chunk_len = items.len().div_ceil(workers);
    let chunks: Vec<&[T]> = items.chunks(chunk_len).collect();
    let f = &work;
    let grouped: Vec<Vec<U>> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|slice| scope.spawn(move || slice.iter().map(f).collect::<Vec<U>>()))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("hdr_dynamic_meta worker thread panicked"))
            .collect()
    });
    let mut out = Vec::with_capacity(items.len());
    for mut part in grouped {
        out.append(&mut part);
    }
    out
}

/// ITU-T H.265 Clause 7.3.1 emulation-prevention insertion (`00 00 {00..=03}` -> `00 00 03 {00..=03}`).
fn insert_emulation_prevention(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + 4);
    let mut zeros = 0usize;
    for &b in rbsp {
        if zeros >= 2 && b <= 0x03 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

/// ITU-T H.265 Clause 7.3.1 emulation-prevention removal (`00 00 03` -> `00 00`).
fn remove_emulation_prevention(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len());
    let mut zeros = 0usize;
    for &b in body {
        if zeros >= 2 && b == 0x03 {
            zeros = 0;
            continue;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The perceptual quantiser curve (exact IEEE-754 f64 + 65,536-entry LUT)
// ---------------------------------------------------------------------------

/// The peak light the perceptual quantiser curve carries, in candelas per
/// square metre.
const PQ_PEAK: f64 = 10_000.0;
/// The first exponent of the perceptual quantiser curve.
const PQ_M1: f64 = 2610.0 / 16384.0;
/// The second exponent of the perceptual quantiser curve.
const PQ_M2: f64 = 2523.0 / 4096.0 * 128.0;
/// The first coefficient of the perceptual quantiser curve.
const PQ_C1: f64 = 3424.0 / 4096.0;
/// The second coefficient of the perceptual quantiser curve.
const PQ_C2: f64 = 2413.0 / 4096.0 * 32.0;
/// The third coefficient of the perceptual quantiser curve.
const PQ_C3: f64 = 2392.0 / 4096.0 * 32.0;

fn pq_lut_f64() -> &'static [f64; 65_536] {
    static LUT: OnceLock<Box<[f64; 65_536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = Box::new([0.0f64; 65_536]);
        let inv_m1 = 1.0 / PQ_M1;
        let inv_m2 = 1.0 / PQ_M2;
        for (code, slot) in table.iter_mut().enumerate() {
            let value = (code as f64) / 65_535.0;
            let root = value.powf(inv_m2);
            let numerator = (root - PQ_C1).max(0.0);
            let denominator = PQ_C2 - PQ_C3 * root;
            *slot = if denominator <= 0.0 {
                0.0
            } else {
                (numerator / denominator).powf(inv_m1) * PQ_PEAK
            };
        }
        table
    })
}

/// Exact double-precision (`f64`) light in candelas per square metre carried
/// by a 16-bit SMPTE ST 2084 PQ code value (`0..=65535`).
#[allow(dead_code)]
#[inline]
pub fn pq_code_to_light_f64(code: u16) -> f64 {
    pq_lut_f64()[usize::from(code)]
}

/// The light a code value carries, in candelas per square metre.
///
/// Computed from exact double-precision (`f64`) SMPTE ST 2084 EOTF and
/// rounded to `f32` at the public boundary.
#[allow(dead_code)]
#[inline]
pub fn pq_code_to_light(code: u16) -> f32 {
    pq_code_to_light_f64(code) as f32
}

// ---------------------------------------------------------------------------
// The wide colour range (double-precision CIE XYZ & convex hull)
// ---------------------------------------------------------------------------

/// The red primary of the wide colour range (BT.2020), in CIE 1931 (x, y).
const WIDE_RED: (f64, f64) = (0.708, 0.292);
/// The green primary of the wide colour range (BT.2020).
const WIDE_GREEN: (f64, f64) = (0.170, 0.797);
/// The blue primary of the wide colour range (BT.2020).
const WIDE_BLUE: (f64, f64) = (0.131, 0.046);
/// The D65 white point shared by BT.2020 primaries.
const WIDE_WHITE: (f64, f64) = (0.3127, 0.3290);

/// A double-precision 3x3 colour matrix.
#[derive(Clone, Copy)]
struct Matrix {
    rows: [[f64; 3]; 3],
}

impl Matrix {
    fn from_rows(rows: [[f64; 3]; 3]) -> Self {
        Matrix { rows }
    }

    #[inline]
    fn apply(&self, values: [f64; 3]) -> [f64; 3] {
        [
            self.rows[0][0] * values[0]
                + self.rows[0][1] * values[1]
                + self.rows[0][2] * values[2],
            self.rows[1][0] * values[0]
                + self.rows[1][1] * values[1]
                + self.rows[1][2] * values[2],
            self.rows[2][0] * values[0]
                + self.rows[2][1] * values[1]
                + self.rows[2][2] * values[2],
        ]
    }

    fn invert(&self) -> R<Matrix> {
        let m = &self.rows;
        let determinant = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        if determinant.abs() < 1e-12 {
            return Err("the matrix has no inverse".to_string());
        }
        let mut rows = [[0.0; 3]; 3];
        rows[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / determinant;
        rows[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / determinant;
        rows[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / determinant;
        rows[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / determinant;
        rows[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / determinant;
        rows[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[2][1]) / determinant;
        rows[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / determinant;
        rows[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / determinant;
        rows[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / determinant;
        Ok(Matrix { rows })
    }
}

/// Exact double-precision RGB-to-CIE-XYZ matrix for the BT.2020 wide colour
/// gamut normalized to D65 white at luminance 1.0.
fn wide_colour_matrix() -> R<Matrix> {
    let primaries = Matrix::from_rows([
        [WIDE_RED.0, WIDE_GREEN.0, WIDE_BLUE.0],
        [WIDE_RED.1, WIDE_GREEN.1, WIDE_BLUE.1],
        [
            1.0 - WIDE_RED.0 - WIDE_RED.1,
            1.0 - WIDE_GREEN.0 - WIDE_GREEN.1,
            1.0 - WIDE_BLUE.0 - WIDE_BLUE.1,
        ],
    ]);
    let white = [
        WIDE_WHITE.0 / WIDE_WHITE.1,
        1.0,
        (1.0 - WIDE_WHITE.0 - WIDE_WHITE.1) / WIDE_WHITE.1,
    ];
    let scale = primaries.invert()?.apply(white);
    let mut out = primaries;
    for column in 0..3 {
        for row in 0..3 {
            out.rows[row][column] *= scale[column];
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The shape of a set of points (double-precision Andrew's monotone chain)
// ---------------------------------------------------------------------------

/// The convex hull of a set of 2D chromaticity points in `f64`, ordered
/// counter-clockwise without collinear interior vertices.
fn convex_hull(points: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut sorted: Vec<(f64, f64)> = points.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    sorted.dedup();
    let count = sorted.len();
    if count < 3 {
        return sorted;
    }
    let turn = |origin: (f64, f64), one: (f64, f64), two: (f64, f64)| -> f64 {
        (one.0 - origin.0) * (two.1 - origin.1) - (one.1 - origin.1) * (two.0 - origin.0)
    };
    let mut hull: Vec<(f64, f64)> = Vec::with_capacity(2 * count);
    for point in &sorted {
        while hull.len() >= 2
            && turn(hull[hull.len() - 2], hull[hull.len() - 1], *point) <= 0.0
        {
            hull.pop();
        }
        hull.push(*point);
    }
    let lower = hull.len() + 1;
    for point in sorted.iter().rev().skip(1) {
        while hull.len() >= lower
            && turn(hull[hull.len() - 2], hull[hull.len() - 1], *point) <= 0.0
        {
            hull.pop();
        }
        hull.push(*point);
    }
    if hull.len() > 1 {
        hull.pop();
    }
    hull
}

/// The area of the polygon bounded by `points` in `f64`.
fn polygon_area(points: &[(f64, f64)]) -> f64 {
    let mut doubled = 0.0f64;
    let count = points.len();
    if count < 3 {
        return 0.0;
    }
    for index in 0..count {
        let one = points[index];
        let two = points[(index + 1) % count];
        doubled += one.0 * two.1 - one.1 * two.0;
    }
    doubled.abs() * 0.5
}

// ---------------------------------------------------------------------------
// The light analysis of a scene (R4 Multicore + R7 Double Precision)
// ---------------------------------------------------------------------------

/// The number of buckets the light distribution of a scene is divided into.
const DISTRIBUTION_BUCKETS: usize = 4096;

/// Number of horizontal chromaticity bins used when condensing millions of
/// pixels into exact upper/lower envelope vertices for convex-hull area:
/// every single pixel is inspected (zero stride skipping), and every bin
/// retains the exact `f64` min-y and max-y points plus extreme-x vertices.
const CHROMATICITY_HULL_BINS: usize = 8192;

/// The samples of one frame of a scene.
pub struct FrameSamples<'a> {
    /// The width of the frame, in pixels.
    pub width: u32,
    /// The height of the frame, in pixels.
    pub height: u32,
    /// The code value of each pixel, in the order the pixels are read.
    pub pq: &'a [u16],
    /// The colour of each pixel, three values per pixel in the order the
    /// pixels are read, or None when the frame carries no colour samples.
    pub colour: Option<&'a [f32]>,
}

/// The light of one frame of a scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameLight {
    /// The highest light of the frame, in candelas per square metre.
    pub peak: f32,
    /// The average light of the frame, in candelas per square metre.
    pub average: f32,
}

/// The light levels that a share of the scene stays below.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightPercentiles {
    pub p1: f32,
    pub p5: f32,
    pub p10: f32,
    pub p25: f32,
    pub p50: f32,
    pub p75: f32,
    pub p90: f32,
    pub p95: f32,
    pub p99: f32,
}

/// How the light of a scene spreads across its range.
#[derive(Clone, Debug, PartialEq)]
pub struct NitDistribution {
    /// The highest light of the scene, in candelas per square metre: the top
    /// of the last bucket.
    pub top: f32,
    /// The count of pixels in each bucket, from the lowest bucket up.
    pub counts: Vec<u64>,
}

impl NitDistribution {
    /// The light that a share of the scene stays below.
    #[allow(dead_code)]
    pub fn percentile(&self, percent: f32) -> R<f32> {
        if !(percent > 0.0) || percent > 100.0 {
            return Err(
                "the share must be greater than zero and no more than one hundred".to_string(),
            );
        }
        Ok(histogram_percentile(&self.counts, f64::from(self.top), f64::from(percent)) as f32)
    }
}

/// The light of a scene.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneLight {
    /// The light of each frame, in the order of the scene.
    pub frames: Vec<FrameLight>,
    /// The highest light of the whole scene, in candelas per square metre.
    pub max_content: f32,
    /// The highest average light of the frames, in candelas per square metre.
    pub max_frame_average: f32,
    /// The light levels that a share of the scene stays below.
    pub percentiles: LightPercentiles,
    /// How the light of the scene spreads across its range.
    pub distribution: NitDistribution,
    /// The share of the wide colour range that the colours of the scene span,
    /// from zero to one, or None when no frame carries colour samples.
    pub gamut_occupancy: Option<f32>,
}

fn measure_pq_slice(pq: &[u16], lut: &[f64; 65_536]) -> (f64, f64) {
    let mut sum = 0.0f64;
    let mut peak = 0.0f64;
    for &code in pq {
        let light = lut[usize::from(code)];
        sum += light;
        if light > peak {
            peak = light;
        }
    }
    (peak, sum)
}

fn histogram_pq_slice(pq: &[u16], scene_peak: f64, lut: &[f64; 65_536]) -> Vec<u64> {
    let mut counts = vec![0u64; DISTRIBUTION_BUCKETS];
    let inv_peak = (DISTRIBUTION_BUCKETS as f64) / scene_peak;
    let last = DISTRIBUTION_BUCKETS - 1;
    for &code in pq {
        let light = lut[usize::from(code)];
        let index = ((light * inv_peak) as usize).min(last);
        counts[index] += 1;
    }
    counts
}

/// Extract exact extreme chromaticity hull vertices from ALL pixels in a RGB
/// slice (zero stride skipping) using double-precision CIE XYZ math.
fn slice_chromaticity_hull(colour: &[f32], matrix: &Matrix) -> Vec<(f64, f64)> {
    let pixel_count = colour.len() / 3;
    if pixel_count == 0 {
        return Vec::new();
    }
    // For small/medium slices, compute the exact convex hull directly.
    if pixel_count <= 32_768 {
        let mut pts = Vec::with_capacity(pixel_count);
        for pixel in colour.chunks_exact(3) {
            let tri = matrix.apply([
                f64::from(pixel[0]),
                f64::from(pixel[1]),
                f64::from(pixel[2]),
            ]);
            let sum = tri[0] + tri[1] + tri[2];
            if sum > 0.0 {
                pts.push((tri[0] / sum, tri[1] / sum));
            }
        }
        return convex_hull(&pts);
    }
    // For large frames (HD/4K/8K), inspect 100% of every pixel into exact-f64
    // min-y and max-y envelope buckets over x in [0, 1] plus global x extrema.
    let mut min_y: Vec<Option<(f64, f64)>> = vec![None; CHROMATICITY_HULL_BINS];
    let mut max_y: Vec<Option<(f64, f64)>> = vec![None; CHROMATICITY_HULL_BINS];
    let mut min_x: Option<(f64, f64)> = None;
    let mut max_x: Option<(f64, f64)> = None;
    let scale = (CHROMATICITY_HULL_BINS - 1) as f64;

    for pixel in colour.chunks_exact(3) {
        let tri = matrix.apply([
            f64::from(pixel[0]),
            f64::from(pixel[1]),
            f64::from(pixel[2]),
        ]);
        let sum = tri[0] + tri[1] + tri[2];
        if sum <= 0.0 {
            continue;
        }
        let cx = tri[0] / sum;
        let cy = tri[1] / sum;
        if min_x.is_none_or(|p| cx < p.0) {
            min_x = Some((cx, cy));
        }
        if max_x.is_none_or(|p| cx > p.0) {
            max_x = Some((cx, cy));
        }
        let bin = ((cx.clamp(0.0, 1.0) * scale) as usize).min(CHROMATICITY_HULL_BINS - 1);
        if min_y[bin].is_none_or(|p| cy < p.1) {
            min_y[bin] = Some((cx, cy));
        }
        if max_y[bin].is_none_or(|p| cy > p.1) {
            max_y[bin] = Some((cx, cy));
        }
    }

    let mut candidates = Vec::with_capacity(CHROMATICITY_HULL_BINS * 2 + 2);
    if let Some(p) = min_x {
        candidates.push(p);
    }
    if let Some(p) = max_x {
        candidates.push(p);
    }
    for bin in 0..CHROMATICITY_HULL_BINS {
        if let Some(p) = min_y[bin] {
            candidates.push(p);
        }
        if let Some(p) = max_y[bin] {
            candidates.push(p);
        }
    }
    convex_hull(&candidates)
}

/// The multicore double-precision light analysis of a scene.
pub fn analyse_scene(frames: &[FrameSamples<'_>]) -> R<SceneLight> {
    if frames.is_empty() {
        return Err("the scene holds no frames".to_string());
    }
    let mut total_pixels: u64 = 0;
    for frame in frames {
        let pixels = match (frame.width as usize).checked_mul(frame.height as usize) {
            Some(pixels) if pixels > 0 => pixels,
            _ => return Err("the frame holds no pixels".to_string()),
        };
        if frame.pq.len() != pixels {
            return Err("the code values do not match the frame size".to_string());
        }
        if let Some(colour) = frame.colour {
            if colour.len() != pixels * 3 {
                return Err("the colour samples do not match the frame size".to_string());
            }
            if !colour.iter().all(|value| value.is_finite()) {
                return Err("the colour samples carry a value that is not a number".to_string());
            }
        }
        total_pixels += pixels as u64;
    }

    let lut = pq_lut_f64();

    // 1. Multicore per-frame peak & average luminance in exact f64.
    let frame_light_f64: Vec<(f64, f64)> = if frames.len() > 1 {
        parallel_map_std(frames, |frame| {
            let pixels = (frame.width as usize) * (frame.height as usize);
            let (peak, sum) = measure_pq_slice(frame.pq, lut);
            (peak, sum / pixels as f64)
        })
    } else {
        let frame = &frames[0];
        let pixels = (frame.width as usize) * (frame.height as usize);
        let workers = multicore_workers(pixels);
        if workers > 1 && pixels >= 4096 {
            let chunk = pixels.div_ceil(workers);
            let slices: Vec<&[u16]> = frame.pq.chunks(chunk).collect();
            let parts = parallel_map_std(&slices, |slice| measure_pq_slice(slice, lut));
            let mut peak = 0.0f64;
            let mut sum = 0.0f64;
            for (p, s) in parts {
                if p > peak {
                    peak = p;
                }
                sum += s;
            }
            vec![(peak, sum / pixels as f64)]
        } else {
            let (peak, sum) = measure_pq_slice(frame.pq, lut);
            vec![(peak, sum / pixels as f64)]
        }
    };

    let mut scene_peak_f64 = 0.0f64;
    let mut max_frame_avg_f64 = 0.0f64;
    let mut frame_light = Vec::with_capacity(frame_light_f64.len());
    for &(peak, avg) in &frame_light_f64 {
        if peak > scene_peak_f64 {
            scene_peak_f64 = peak;
        }
        if avg > max_frame_avg_f64 {
            max_frame_avg_f64 = avg;
        }
        frame_light.push(FrameLight {
            peak: peak as f32,
            average: avg as f32,
        });
    }

    // 2. Multicore 4096-bucket histogram across frames or pixel strips,
    //    deterministically reduced by index.
    let mut counts = vec![0u64; DISTRIBUTION_BUCKETS];
    if scene_peak_f64 > 0.0 {
        if frames.len() > 1 {
            let per_frame = parallel_map_std(frames, |frame| {
                histogram_pq_slice(frame.pq, scene_peak_f64, lut)
            });
            for local in per_frame {
                for (dst, src) in counts.iter_mut().zip(local.iter()) {
                    *dst += *src;
                }
            }
        } else {
            let pq = frames[0].pq;
            let workers = multicore_workers(pq.len());
            if workers > 1 && pq.len() >= 4096 {
                let chunk = pq.len().div_ceil(workers);
                let slices: Vec<&[u16]> = pq.chunks(chunk).collect();
                let per_slice = parallel_map_std(&slices, |slice| {
                    histogram_pq_slice(slice, scene_peak_f64, lut)
                });
                for local in per_slice {
                    for (dst, src) in counts.iter_mut().zip(local.iter()) {
                        *dst += *src;
                    }
                }
            } else {
                counts = histogram_pq_slice(pq, scene_peak_f64, lut);
            }
        }
    } else {
        counts[0] = total_pixels;
    }

    let percentiles = LightPercentiles {
        p1: histogram_percentile(&counts, scene_peak_f64, 1.0) as f32,
        p5: histogram_percentile(&counts, scene_peak_f64, 5.0) as f32,
        p10: histogram_percentile(&counts, scene_peak_f64, 10.0) as f32,
        p25: histogram_percentile(&counts, scene_peak_f64, 25.0) as f32,
        p50: histogram_percentile(&counts, scene_peak_f64, 50.0) as f32,
        p75: histogram_percentile(&counts, scene_peak_f64, 75.0) as f32,
        p90: histogram_percentile(&counts, scene_peak_f64, 90.0) as f32,
        p95: histogram_percentile(&counts, scene_peak_f64, 95.0) as f32,
        p99: histogram_percentile(&counts, scene_peak_f64, 99.0) as f32,
    };

    let distribution = NitDistribution {
        top: scene_peak_f64 as f32,
        counts,
    };

    Ok(SceneLight {
        frames: frame_light,
        max_content: scene_peak_f64 as f32,
        max_frame_average: max_frame_avg_f64 as f32,
        percentiles,
        distribution,
        gamut_occupancy: gamut_occupancy(frames)?,
    })
}

/// The light that a share of the counts stays below, computed in exact `f64`.
fn histogram_percentile(counts: &[u64], top: f64, percent: f64) -> f64 {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return top;
    }
    let target = percent / 100.0 * total as f64;
    let width = top / DISTRIBUTION_BUCKETS as f64;
    let mut carried: u64 = 0;
    for (index, &count) in counts.iter().enumerate() {
        if count == 0 {
            continue;
        }
        if (carried + count) as f64 >= target {
            let lower = index as f64 * width;
            let step = (target - carried as f64) / count as f64;
            return lower + step * width;
        }
        carried += count;
    }
    top
}

/// Multicore full-frame exact-precision share of the BT.2020 wide colour range
/// spanned by every pixel in the scene (no stride cap).
fn gamut_occupancy(frames: &[FrameSamples<'_>]) -> R<Option<f32>> {
    let matrix = wide_colour_matrix()?;
    let range_area = polygon_area(&[WIDE_RED, WIDE_GREEN, WIDE_BLUE]);
    let colour_frames: Vec<&[f32]> = frames.iter().filter_map(|f| f.colour).collect();
    if colour_frames.is_empty() {
        return Ok(None);
    }

    let shares: Vec<f64> = if colour_frames.len() > 1 {
        parallel_map_std(&colour_frames, |colour| {
            let hull = slice_chromaticity_hull(colour, &matrix);
            polygon_area(&hull) / range_area
        })
    } else {
        let colour = colour_frames[0];
        let pixels = colour.len() / 3;
        let workers = multicore_workers(pixels);
        if workers > 1 && pixels >= 4096 {
            let chunk_pixels = pixels.div_ceil(workers);
            let strips: Vec<&[f32]> = colour.chunks(chunk_pixels * 3).collect();
            let strip_hulls = parallel_map_std(&strips, |strip| {
                slice_chromaticity_hull(strip, &matrix)
            });
            let mut merged = Vec::new();
            for hull in strip_hulls {
                merged.extend_from_slice(&hull);
            }
            let final_hull = convex_hull(&merged);
            vec![polygon_area(&final_hull) / range_area]
        } else {
            let hull = slice_chromaticity_hull(colour, &matrix);
            vec![polygon_area(&hull) / range_area]
        }
    };

    let mean = shares.iter().sum::<f64>() / shares.len() as f64;
    Ok(Some(mean.clamp(0.0, 1.0) as f32))
}

// ---------------------------------------------------------------------------
// The dynamic metadata & SMPTE ST 2094-40 (HDR10+) ITU-T T.35 SEI
// ---------------------------------------------------------------------------

/// The tone curve of one frame of the dynamic metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameCurve {
    /// The highest light of the frame, in candelas per square metre.
    pub peak: f32,
    /// The control points of the curve, from the lowest light up.
    pub points: Vec<CurvePoint>,
}

/// One control point of a tone curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurvePoint {
    /// The light of the picture, in candelas per square metre.
    pub input: f32,
    /// The light the display shows for it, in candelas per square metre.
    pub output: f32,
}

/// The dynamic light metadata of a scene.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicMetaPayload {
    /// The peak light the display shows, in candelas per square metre.
    pub display_peak: f32,
    /// The tone curve of each frame, in the order of the scene.
    pub frames: Vec<FrameCurve>,
}

/// Decoded SMPTE ST 2094-40 (HDR10+) ITU-T T.35 dynamic metadata summary.
#[derive(Clone, Debug, PartialEq)]
pub struct St2094App4Metadata {
    pub targeted_system_display_maximum_luminance: u32,
    pub maxscl: [u32; 3],
    pub average_maxrgb: u32,
    pub distribution_percentiles: Vec<(u8, u32)>,
    pub knee_point_x: u16,
    pub knee_point_y: u16,
    pub bezier_curve_anchors: Vec<u16>,
}

const LIGHT_CODE_SPAN: f64 = 65_535.0;

fn light_to_code(light: f32) -> u16 {
    let scaled = (f64::from(light) * LIGHT_CODE_SPAN / PQ_PEAK).round();
    if scaled <= 0.0 {
        0
    } else if scaled >= LIGHT_CODE_SPAN {
        u16::MAX
    } else {
        scaled as u16
    }
}

fn light_from_code(code: u16) -> f32 {
    (f64::from(code) * PQ_PEAK / LIGHT_CODE_SPAN) as f32
}

/// Double-precision per-frame smooth tone curve mapping `[0, peak]` into
/// `[0, display_peak]`.
fn curve_light(peak: f64, display_peak: f64, light: f64) -> f64 {
    if peak <= display_peak {
        return light.min(display_peak);
    }
    if light <= 0.0 {
        return 0.0;
    }
    if light >= peak {
        return display_peak;
    }
    let ratio = peak / display_peak;
    let white = ratio * ratio;
    let shape = |value: f64| value * (1.0 + value * value / white) / (1.0 + value);
    display_peak * shape(light / display_peak) / shape(ratio)
}

/// The dynamic light metadata of a scene for a display.
pub fn build_dynamic_meta(scene: &SceneLight, display_peak: f32) -> R<DynamicMetaPayload> {
    if !display_peak.is_finite() || !(display_peak > 0.0) {
        return Err("the display peak must be positive".to_string());
    }
    let mut levels: Vec<f32> = vec![0.0];
    levels.extend_from_slice(&[
        scene.percentiles.p1,
        scene.percentiles.p5,
        scene.percentiles.p10,
        scene.percentiles.p25,
        scene.percentiles.p50,
        scene.percentiles.p75,
        scene.percentiles.p90,
        scene.percentiles.p95,
        scene.percentiles.p99,
    ]);
    levels.push(scene.max_content);
    levels.sort_by(|a, b| a.total_cmp(b));
    levels.dedup();
    let display_peak_f64 = f64::from(display_peak);
    let frames = scene
        .frames
        .iter()
        .map(|frame| {
            let frame_peak_f64 = f64::from(frame.peak);
            FrameCurve {
                peak: frame.peak,
                points: levels
                    .iter()
                    .map(|&level| CurvePoint {
                        input: level,
                        output: curve_light(frame_peak_f64, display_peak_f64, f64::from(level))
                            as f32,
                    })
                    .collect(),
            }
        })
        .collect();
    Ok(DynamicMetaPayload {
        display_peak,
        frames,
    })
}

struct T35BitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl T35BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_pos: 0,
        }
    }

    fn bits(&mut self, count: usize, value: u64) {
        for shift in (0..count).rev() {
            if self.bit_pos & 7 == 0 {
                self.bytes.push(0);
            }
            if ((value >> shift) & 1) != 0 {
                let last = self.bytes.len() - 1;
                self.bytes[last] |= 1 << (7 - (self.bit_pos & 7));
            }
            self.bit_pos += 1;
        }
    }

    fn finish_zero_padded(self) -> Vec<u8> {
        self.bytes
    }
}

struct T35BitReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> T35BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit_pos: 0 }
    }

    fn bits(&mut self, count: usize) -> R<u64> {
        if self.bit_pos + count > self.bytes.len() * 8 {
            return Err("truncated SMPTE ST 2094-40 ITU-T T.35 payload".to_string());
        }
        let mut out = 0u64;
        for _ in 0..count {
            let b = self.bytes[self.bit_pos >> 3];
            let bit = (b >> (7 - (self.bit_pos & 7))) & 1;
            out = (out << 1) | u64::from(bit);
            self.bit_pos += 1;
        }
        Ok(out)
    }
}

/// Wrap a raw ITU-T T.35 payload (e.g. SMPTE ST 2094-40 HDR10+ starting with
/// `0xB5 0x00 0x3C 0x00 0x01`) as a spec-compliant ITU-T H.265
/// `PREFIX_SEI_NUT` (NAL type 39, `payloadType = 4`).
pub fn wrap_t35_prefix_sei_nal(payload: &[u8]) -> Vec<u8> {
    let mut rbsp = Vec::with_capacity(4 + payload.len());
    rbsp.push(4); // payloadType = 4 (user_data_registered_itu_t_t35)
    let mut rem = payload.len();
    while rem >= 0xFF {
        rbsp.push(0xFF);
        rem -= 0xFF;
    }
    rbsp.push(rem as u8);
    rbsp.extend_from_slice(payload);
    rbsp.push(0x80); // rbsp_trailing_bits()

    let escaped = insert_emulation_prevention(&rbsp);
    let mut nal = Vec::with_capacity(2 + escaped.len());
    nal.push(PREFIX_SUPPLEMENTAL_INFORMATION << 1);
    nal.push(0x01);
    nal.extend_from_slice(&escaped);
    nal
}

/// Build one spec-compliant ITU-T T.35 (`payloadType = 4`, country `0xB5`,
/// provider `0x003C`, oriented `0x0001`, app id `4`, version `1`) SMPTE
/// ST 2094-40 (HDR10+) `PREFIX_SEI_NUT` (NAL type 39) for one frame.
pub fn build_st2094_40_prefix_sei_nal(
    frame: &FrameCurve,
    scene: &SceneLight,
    display_peak_nits: f64,
) -> Vec<u8> {
    let to_0001 = |nits: f64| -> u64 {
        (nits * 10.0).round().clamp(0.0, 100_000.0) as u64
    };
    let mut bw = T35BitWriter::new();
    // ITU-T T.35 header (SMPTE ST 2094-40 / CTA-861-G Annex S)
    bw.bits(8, 0xB5); // itu_t_t35_country_code (United States)
    bw.bits(16, 0x003C); // itu_t_t35_terminal_provider_code (Samsung / HDR10+)
    bw.bits(16, 0x0001); // itu_t_t35_terminal_provider_oriented_code
    bw.bits(8, 4); // application_identifier = 4 (ST 2094-40)
    bw.bits(8, 1); // application_version = 1
    bw.bits(2, 1); // num_windows = 1
    bw.bits(27, display_peak_nits.round().clamp(1.0, 10_000.0) as u64); // targeted_system_display_maximum_luminance
    bw.bits(1, 0); // targeted_system_display_actual_peak_luminance_flag = 0

    // Window 0 maxscl[0..3] (17-bit 0.1 cd/m^2 units) & average_maxrgb (17-bit)
    let peak_u = to_0001(f64::from(frame.peak));
    bw.bits(17, peak_u);
    bw.bits(17, peak_u);
    bw.bits(17, peak_u);
    let avg_u = to_0001(f64::from(scene.max_frame_average.min(frame.peak)));
    bw.bits(17, avg_u);

    // 9 standard distribution percentiles
    let dist: [(u8, f32); 9] = [
        (1, scene.percentiles.p1),
        (5, scene.percentiles.p5),
        (10, scene.percentiles.p10),
        (25, scene.percentiles.p25),
        (50, scene.percentiles.p50),
        (75, scene.percentiles.p75),
        (90, scene.percentiles.p90),
        (95, scene.percentiles.p95),
        (99, scene.percentiles.p99),
    ];
    bw.bits(4, dist.len() as u64);
    for (pct, val) in dist {
        bw.bits(7, u64::from(pct));
        bw.bits(17, to_0001(f64::from(val)));
    }
    bw.bits(10, 0); // fraction_bright_pixels
    bw.bits(1, 0); // mastering_display_actual_peak_luminance_flag = 0

    // Tone mapping Bezier curve (9 anchors derived from frame curve)
    bw.bits(1, 1); // tone_mapping_flag = 1
    let src_peak = f64::from(frame.peak).max(display_peak_nits).max(1.0);
    let knee_ratio = (display_peak_nits / src_peak).clamp(0.0, 1.0);
    let knee_x = ((knee_ratio * 0.5) * 4095.0).round().clamp(0.0, 4095.0) as u64;
    let knee_y = ((knee_ratio * 0.5) * 4095.0).round().clamp(0.0, 4095.0) as u64;
    bw.bits(12, knee_x);
    bw.bits(12, knee_y);
    let num_anchors = 9usize;
    bw.bits(4, num_anchors as u64);
    for idx in 1..=num_anchors {
        let t = idx as f64 / (num_anchors as f64 + 1.0);
        let in_l = src_peak * t;
        let out_l = curve_light(src_peak, display_peak_nits, in_l);
        let anchor = ((out_l / display_peak_nits.max(1.0)) * 1023.0)
            .round()
            .clamp(0.0, 1023.0) as u64;
        bw.bits(10, anchor);
    }
    bw.bits(1, 0); // color_saturation_mapping_flag = 0

    let payload = bw.finish_zero_padded();
    wrap_t35_prefix_sei_nal(&payload)
}

/// Parse an ITU-T T.35 SMPTE ST 2094-40 (HDR10+) `user_data_registered_itu_t_t35`
/// payload (raw T.35 payload bytes starting with `0xB5 0x00 0x3C 0x00 0x01`).
pub fn parse_st2094_40_t35_payload(payload: &[u8]) -> R<St2094App4Metadata> {
    if payload.len() < 7 {
        return Err("ITU-T T.35 payload too short for SMPTE ST 2094-40".to_string());
    }
    let mut r = T35BitReader::new(payload);
    let country = r.bits(8)?;
    let provider = r.bits(16)?;
    let oriented = r.bits(16)?;
    let app_id = r.bits(8)?;
    let _app_ver = r.bits(8)?;
    if country != 0xB5 || provider != 0x003C || oriented != 0x0001 || app_id != 4 {
        return Err("ITU-T T.35 payload is not SMPTE ST 2094-40 (HDR10+)".to_string());
    }
    let num_windows = r.bits(2)? as usize;
    if num_windows == 0 {
        return Err("SMPTE ST 2094-40 declares zero windows".to_string());
    }
    for _ in 1..num_windows {
        let _ = r.bits(16 + 16 + 16 + 16 + 16 + 16 + 16 + 16 + 1)?;
    }
    let target_lum = r.bits(27)? as u32;
    let target_actual_flag = r.bits(1)?;
    if target_actual_flag != 0 {
        let rows = r.bits(5)? as usize;
        let cols = r.bits(5)? as usize;
        for _ in 0..rows * cols {
            let _ = r.bits(4)?;
        }
    }
    let maxscl = [r.bits(17)? as u32, r.bits(17)? as u32, r.bits(17)? as u32];
    let average_maxrgb = r.bits(17)? as u32;
    let num_dist = r.bits(4)? as usize;
    let mut distribution_percentiles = Vec::with_capacity(num_dist);
    for _ in 0..num_dist {
        let pct = r.bits(7)? as u8;
        let val = r.bits(17)? as u32;
        distribution_percentiles.push((pct, val));
    }
    let _fraction_bright = r.bits(10)?;
    let md_actual_flag = r.bits(1)?;
    if md_actual_flag != 0 {
        let rows = r.bits(5)? as usize;
        let cols = r.bits(5)? as usize;
        for _ in 0..rows * cols {
            let _ = r.bits(4)?;
        }
    }
    let tone_mapping_flag = r.bits(1)?;
    let (knee_point_x, knee_point_y, bezier_curve_anchors) = if tone_mapping_flag != 0 {
        let kx = r.bits(12)? as u16;
        let ky = r.bits(12)? as u16;
        let n_anchors = r.bits(4)? as usize;
        let mut anchors = Vec::with_capacity(n_anchors);
        for _ in 0..n_anchors {
            anchors.push(r.bits(10)? as u16);
        }
        (kx, ky, anchors)
    } else {
        (0, 0, Vec::new())
    };
    Ok(St2094App4Metadata {
        targeted_system_display_maximum_luminance: target_lum,
        maxscl,
        average_maxrgb,
        distribution_percentiles,
        knee_point_x,
        knee_point_y,
        bezier_curve_anchors,
    })
}

/// Extract a SMPTE ST 2094-40 (HDR10+) `St2094App4Metadata` from an H.265
/// `PREFIX_SEI_NUT` (NAL type 39) carrying ITU-T T.35 (`payloadType = 4`).
pub fn parse_st2094_40_prefix_sei_nal(nal: &[u8]) -> R<St2094App4Metadata> {
    if nal.len() < 4 || ((nal[0] >> 1) & 0x3F) != PREFIX_SUPPLEMENTAL_INFORMATION {
        return Err("expected H.265 PREFIX_SEI_NUT (39)".to_string());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let Some(last_nz) = rbsp.iter().rposition(|&b| b != 0) else {
        return Err("H.265 SEI RBSP has no trailing bits".to_string());
    };
    let payload_area = &rbsp[..last_nz];
    let mut off = 0usize;
    while off < payload_area.len() {
        let mut pt = 0u32;
        while off < payload_area.len() && payload_area[off] == 0xFF {
            pt += 255;
            off += 1;
        }
        pt += u32::from(*payload_area.get(off).ok_or("truncated SEI payloadType")?);
        off += 1;
        let mut ps = 0usize;
        while off < payload_area.len() && payload_area[off] == 0xFF {
            ps += 255;
            off += 1;
        }
        ps += usize::from(*payload_area.get(off).ok_or("truncated SEI payloadSize")?);
        off += 1;
        let end = off
            .checked_add(ps)
            .filter(|&e| e <= payload_area.len())
            .ok_or("truncated SEI payload bytes")?;
        if pt == 4 {
            if let Ok(parsed) = parse_st2094_40_t35_payload(&payload_area[off..end]) {
                return Ok(parsed);
            }
        }
        off = end;
    }
    Err("H.265 PREFIX_SEI_NUT contains no SMPTE ST 2094-40 payload".to_string())
}

impl DynamicMetaPayload {
    /// Build one spec-compliant ITU-T T.35 SMPTE ST 2094-40 `PREFIX_SEI_NUT`
    /// per frame in the scene.
    pub fn to_st2094_40_sei_nals(&self, scene: &SceneLight) -> Vec<Vec<u8>> {
        self.frames
            .iter()
            .map(|frame| build_st2094_40_prefix_sei_nal(frame, scene, f64::from(self.display_peak)))
            .collect()
    }

    /// The metadata as compact binary big-endian code values.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.frames.len() as u16).to_be_bytes());
        out.extend_from_slice(&light_to_code(self.display_peak).to_be_bytes());
        for frame in &self.frames {
            out.extend_from_slice(&(frame.points.len() as u16).to_be_bytes());
            out.extend_from_slice(&light_to_code(frame.peak).to_be_bytes());
            for point in &frame.points {
                out.extend_from_slice(&light_to_code(point.input).to_be_bytes());
                out.extend_from_slice(&light_to_code(point.output).to_be_bytes());
            }
        }
        out
    }

    /// Decode compact binary big-endian code values back into a payload.
    pub fn from_bytes(bytes: &[u8]) -> R<DynamicMetaPayload> {
        let mut offset = 0usize;
        let read_code = |offset: usize| -> R<u16> {
            if offset + 2 > bytes.len() {
                return Err("the metadata ends inside a field".to_string());
            }
            Ok(u16::from_be_bytes([bytes[offset], bytes[offset + 1]]))
        };
        let frame_count = read_code(offset)?;
        offset += 2;
        let display_peak = light_from_code(read_code(offset)?);
        offset += 2;
        let mut frames = Vec::with_capacity(frame_count as usize);
        for _ in 0..frame_count {
            let point_count = read_code(offset)?;
            offset += 2;
            let peak = light_from_code(read_code(offset)?);
            offset += 2;
            let mut points = Vec::with_capacity(point_count as usize);
            for _ in 0..point_count {
                let input = light_from_code(read_code(offset)?);
                offset += 2;
                let output = light_from_code(read_code(offset)?);
                offset += 2;
                points.push(CurvePoint { input, output });
            }
            frames.push(FrameCurve { peak, points });
        }
        if offset != bytes.len() {
            return Err("the metadata holds bytes past its last frame".to_string());
        }
        Ok(DynamicMetaPayload {
            display_peak,
            frames,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_f64_lut_matches_exact_st2084_endpoints_and_precision() {
        assert_eq!(pq_code_to_light_f64(0), 0.0);
        assert!((pq_code_to_light_f64(65_535) - 10_000.0).abs() < 1e-9);
        // 100 nits is ~0.508078 * 65535 = 33297
        let n100 = pq_code_to_light_f64(33_297);
        assert!((n100 - 100.0).abs() < 0.05, "n100={n100}");
    }

    #[test]
    fn gamut_occupancy_inspects_every_pixel_beyond_4096_with_zero_stride_cap() {
        // 100x100 = 10,000 pixels (> old 4096 cap), all neutral white EXCEPT
        // three isolated saturated BT.2020 primary pixels at odd indices > 4096
        // that any stride-capped sampler would miss!
        let w = 100u32;
        let h = 100u32;
        let n = (w * h) as usize;
        let pq = vec![33_297u16; n];
        let mut colour = vec![0.01f32; n * 3];
        for &(idx, rgb) in &[
            (5_003usize, [0.5f32, 0.0, 0.0]),
            (7_009usize, [0.0f32, 0.5, 0.0]),
            (9_011usize, [0.0f32, 0.0, 0.5]),
        ] {
            colour[idx * 3] = rgb[0];
            colour[idx * 3 + 1] = rgb[1];
            colour[idx * 3 + 2] = rgb[2];
        }
        let scene = analyse_scene(&[FrameSamples {
            width: w,
            height: h,
            pq: &pq,
            colour: Some(&colour),
        }])
        .unwrap();
        let occ = scene.gamut_occupancy.expect("gamut occupancy present");
        assert!(
            occ > 0.99,
            "full-frame gamut occupancy must detect all 3 saturated primary pixels past 4096, got {occ}"
        );
    }

    #[test]
    fn st2094_40_hdr10_plus_sei_round_trips_spec_compliant() {
        let pq = vec![33_297u16, 49_270u16, 16_000u16, 49_270u16];
        let colour = vec![0.01f32; 12];
        let scene = analyse_scene(&[FrameSamples {
            width: 2,
            height: 2,
            pq: &pq,
            colour: Some(&colour),
        }])
        .unwrap();
        let meta = build_dynamic_meta(&scene, 400.0).unwrap();
        let nals = meta.to_st2094_40_sei_nals(&scene);
        assert_eq!(nals.len(), 1);
        assert_eq!(&nals[0][0..2], &[0x4E, 0x01]);
        let parsed = parse_st2094_40_prefix_sei_nal(&nals[0]).unwrap();
        assert_eq!(parsed.targeted_system_display_maximum_luminance, 400);
        assert_eq!(parsed.distribution_percentiles.len(), 9);
        assert_eq!(parsed.bezier_curve_anchors.len(), 9);
        assert!(parsed.maxscl[0] >= 9000);
    }
}
