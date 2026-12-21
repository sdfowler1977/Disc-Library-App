//! The dynamic light of a scene: the light analysis and the dynamic metadata
//! that carries it.
//!
//! Everything here is plain safe Rust with no dependency outside the tree:
//!
//! - the perceptual quantiser curve of SMPTE ST 2084, which turns the code
//!   values a high dynamic range video carries into an absolute light;
//! - the light analysis of a scene: the highest light of the scene and of
//!   each of its frames, the light levels that a share of the scene stays
//!   below, how the light of the scene spreads across its range, and the
//!   share of the wide colour range that the colours of the scene span;
//! - the dynamic metadata in the style of SMPTE ST 2094-40: the tone curve of
//!   each frame, which brings the light of that frame into the range of the
//!   display that shows it.
//!
//! The analysis runs at the single precision of the platform, and the
//! metadata carries its light as code values in units of one part in sixty
//! five thousand five hundred and thirty five of ten thousand candelas per
//! square metre, the peak of the curve. The metadata is playback-only. It
//! holds the numbers a player needs and nothing else: no tool name, no host,
//! no date and no free text.

use std::cmp::Ordering;

/// The result of an operation that can fail.
pub type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// The perceptual quantiser curve
// ---------------------------------------------------------------------------

/// The peak light the perceptual quantiser curve carries, in candelas per
/// square metre.
const PQ_PEAK: f32 = 10_000.0;
/// The first exponent of the perceptual quantiser curve.
const PQ_M1: f32 = 2610.0 / 16384.0;
/// The second exponent of the perceptual quantiser curve.
const PQ_M2: f32 = 2523.0 / 4096.0 * 128.0;
/// The first coefficient of the perceptual quantiser curve.
const PQ_C1: f32 = 3424.0 / 4096.0;
/// The second coefficient of the perceptual quantiser curve.
const PQ_C2: f32 = 2413.0 / 4096.0 * 32.0;
/// The third coefficient of the perceptual quantiser curve.
const PQ_C3: f32 = 2392.0 / 4096.0 * 32.0;

/// The light a code value carries, in candelas per square metre.
///
/// The code value is the full-range value the standard carries: the zero
/// carries black and the largest value carries the peak of the curve.
pub fn pq_code_to_light(code: u16) -> f32 {
    let value = f32::from(code) / 65_535.0;
    let root = value.powf(1.0 / PQ_M2);
    let numerator = (root - PQ_C1).max(0.0);
    let denominator = PQ_C2 - PQ_C3 * root;
    if denominator <= 0.0 {
        0.0
    } else {
        (numerator / denominator).powf(1.0 / PQ_M1) * PQ_PEAK
    }
}

// ---------------------------------------------------------------------------
// The wide colour range
// ---------------------------------------------------------------------------

/// The red primary of the wide colour range the analysis assumes, as its
/// position on the chromaticity diagram.
const WIDE_RED: (f32, f32) = (0.708, 0.292);
/// The green primary of the wide colour range.
const WIDE_GREEN: (f32, f32) = (0.170, 0.797);
/// The blue primary of the wide colour range.
const WIDE_BLUE: (f32, f32) = (0.131, 0.046);
/// The white point the primaries of the wide colour range share.
const WIDE_WHITE: (f32, f32) = (0.3127, 0.3290);

/// A matrix of three rows of three values.
struct Matrix {
    rows: [[f32; 3]; 3],
}

impl Matrix {
    /// The matrix with the given rows.
    fn from_rows(rows: [[f32; 3]; 3]) -> Self {
        Matrix { rows }
    }

    /// The matrix applied to a column of three values.
    fn apply(&self, values: [f32; 3]) -> [f32; 3] {
        let mut out = [0.0; 3];
        for row in 0..3 {
            let mut sum = 0.0;
            for index in 0..3 {
                sum += self.rows[row][index] * values[index];
            }
            out[row] = sum;
        }
        out
    }

    /// The inverse of the matrix.
    fn invert(&self) -> R<Matrix> {
        let m = &self.rows;
        let determinant = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        if determinant.abs() < 1e-9 {
            return Err("the matrix has no inverse".to_string());
        }
        let mut rows = [[0.0; 3]; 3];
        rows[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / determinant;
        rows[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / determinant;
        rows[0][2] = (m[0][1] * m[2][2] - m[0][2] * m[2][1]) / determinant;
        rows[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / determinant;
        rows[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / determinant;
        rows[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[2][1]) / determinant;
        rows[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / determinant;
        rows[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / determinant;
        rows[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / determinant;
        Ok(Matrix { rows })
    }
}

/// The matrix that turns the colour values of the wide colour range into the
/// tristimulus values of the standard observer.
///
/// The primaries give the columns of the matrix and the white point fixes how
/// much of each primary the white needs, so the matrix maps the colour values
/// of the range onto the tristimulus values with the white of the range at a
/// light of one.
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
// The shape of a set of points
// ---------------------------------------------------------------------------

/// The convex hull of a set of points, in order around the hull, without the
/// points that sit on an edge of the hull.
fn convex_hull(points: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let mut sorted: Vec<(f32, f32)> = points.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let count = sorted.len();
    if count < 3 {
        return sorted;
    }
    let turn = |origin: (f32, f32), one: (f32, f32), two: (f32, f32)| -> f32 {
        (one.0 - origin.0) * (two.1 - origin.1) - (one.1 - origin.1) * (two.0 - origin.0)
    };
    let mut hull: Vec<(f32, f32)> = Vec::with_capacity(2 * count);
    // The lower hull, from the lowest point to the highest.
    for point in &sorted {
        while hull.len() >= 2
            && turn(hull[hull.len() - 2], hull[hull.len() - 1], *point) <= 0.0
        {
            hull.pop();
        }
        hull.push(*point);
    }
    // The upper hull, back from the highest point to the lowest.
    let lower = hull.len() + 1;
    for point in sorted.iter().rev().skip(1) {
        while hull.len() >= lower
            && turn(hull[hull.len() - 2], hull[hull.len() - 1], *point) <= 0.0
        {
            hull.pop();
        }
        hull.push(*point);
    }
    hull
}

/// The area of the polygon that its points bound, in order.
fn polygon_area(points: &[(f32, f32)]) -> f32 {
    let mut doubled = 0.0;
    let count = points.len();
    for index in 0..count {
        let one = points[index];
        let two = points[(index + 1) % count];
        doubled += one.0 * two.1 - one.1 * two.0;
    }
    doubled.abs() * 0.5
}

// ---------------------------------------------------------------------------
// The light analysis of a scene
// ---------------------------------------------------------------------------

/// The number of buckets the light distribution of a scene is divided into.
const DISTRIBUTION_BUCKETS: usize = 4096;
/// The number of pixels the colour of a frame is sampled at, at most, when
/// the share of the wide colour range its colours span is measured.
const GAMUT_SAMPLE_CAP: usize = 4096;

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
    /// The light that one per cent of the scene stays below, in candelas per
    /// square metre.
    pub p1: f32,
    /// The light that five per cent of the scene stays below, in candelas per
    /// square metre.
    pub p5: f32,
    /// The light that ten per cent of the scene stays below, in candelas per
    /// square metre.
    pub p10: f32,
    /// The light that a quarter of the scene stays below, in candelas per
    /// square metre.
    pub p25: f32,
    /// The light that half of the scene stays below, in candelas per square
    /// metre.
    pub p50: f32,
    /// The light that three quarters of the scene stays below, in candelas
    /// per square metre.
    pub p75: f32,
    /// The light that ninety per cent of the scene stays below, in candelas
    /// per square metre.
    pub p90: f32,
    /// The light that ninety five per cent of the scene stays below, in
    /// candelas per square metre.
    pub p95: f32,
    /// The light that ninety nine per cent of the scene stays below, in
    /// candelas per square metre.
    pub p99: f32,
}

/// How the light of a scene spreads across its range.
///
/// The range from black to the highest light of the scene is divided into a
/// fixed number of buckets of equal width, and each bucket holds the count of
/// the pixels whose light falls inside it.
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
    ///
    /// The share runs from greater than zero up to one hundred. The light is
    /// found inside the bucket that holds it, so it is accurate to the width
    /// of a bucket.
    pub fn percentile(&self, percent: f32) -> R<f32> {
        if !(percent > 0.0) || percent > 100.0 {
            return Err(
                "the share must be greater than zero and no more than one hundred".to_string()
            );
        }
        Ok(histogram_percentile(&self.counts, self.top, percent))
    }
}

/// The light of a scene.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneLight {
    /// The light of each frame, in the order of the scene.
    pub frames: Vec<FrameLight>,
    /// The highest light of the whole scene, in candelas per square metre.
    pub max_content: f32,
    /// The highest average light of the frames, in candelas per square
    /// metre.
    pub max_frame_average: f32,
    /// The light levels that a share of the scene stays below.
    pub percentiles: LightPercentiles,
    /// How the light of the scene spreads across its range.
    pub distribution: NitDistribution,
    /// The share of the wide colour range that the colours of the scene
    /// span, from zero to one, or None when no frame of the scene carries
    /// colour samples.
    pub gamut_occupancy: Option<f32>,
}

/// The light analysis of a scene.
///
/// Every frame of the scene is read once for the highest light of the frame
/// and the average light of the frame, and once more for how the light of the
/// scene spreads across its range, so the analysis holds the scene in the
/// memory of the buckets and nowhere else. The highest light of the scene and
/// the highest average light of its frames are the maximum content light
/// level and the maximum frame average light level the standard names.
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

    // The highest light of each frame and its average, and the highest light
    // of the scene. The average is held at the double precision of the
    // platform so that a long frame keeps its accuracy.
    let mut frame_light = Vec::with_capacity(frames.len());
    let mut scene_peak: f32 = 0.0;
    for frame in frames {
        let pixels = (frame.width as usize) * (frame.height as usize);
        let mut total: f64 = 0.0;
        let mut peak: f32 = 0.0;
        for &code in frame.pq {
            let light = pq_code_to_light(code);
            total += f64::from(light);
            if light > peak {
                peak = light;
            }
        }
        let average = (total / pixels as f64) as f32;
        frame_light.push(FrameLight { peak, average });
        if peak > scene_peak {
            scene_peak = peak;
        }
    }
    let max_frame_average = frame_light.iter().map(|frame| frame.average).fold(0.0, f32::max);

    // How the light of the scene spreads across its range. The buckets run
    // from black to the highest light of the scene, so they are exact at the
    // top of the range and finest at the bottom of it.
    let mut counts = vec![0u64; DISTRIBUTION_BUCKETS];
    if scene_peak > 0.0 {
        for frame in frames {
            for &code in frame.pq {
                let light = pq_code_to_light(code);
                let index = (light / scene_peak * DISTRIBUTION_BUCKETS as f32) as usize;
                counts[index.min(DISTRIBUTION_BUCKETS - 1)] += 1;
            }
        }
    } else {
        counts[0] = total_pixels;
    }

    let percentiles = LightPercentiles {
        p1: histogram_percentile(&counts, scene_peak, 1.0),
        p5: histogram_percentile(&counts, scene_peak, 5.0),
        p10: histogram_percentile(&counts, scene_peak, 10.0),
        p25: histogram_percentile(&counts, scene_peak, 25.0),
        p50: histogram_percentile(&counts, scene_peak, 50.0),
        p75: histogram_percentile(&counts, scene_peak, 75.0),
        p90: histogram_percentile(&counts, scene_peak, 90.0),
        p95: histogram_percentile(&counts, scene_peak, 95.0),
        p99: histogram_percentile(&counts, scene_peak, 99.0),
    };

    Ok(SceneLight {
        frames: frame_light,
        max_content: scene_peak,
        max_frame_average,
        percentiles,
        distribution: NitDistribution {
            top: scene_peak,
            counts,
        },
        gamut_occupancy: gamut_occupancy(frames)?,
    })
}

/// The light that a share of the counts stays below, found inside the bucket
/// that holds it.
fn histogram_percentile(counts: &[u64], top: f32, percent: f32) -> f32 {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return top;
    }
    let target = percent as f64 / 100.0 * total as f64;
    let width = top / DISTRIBUTION_BUCKETS as f32;
    let mut carried: u64 = 0;
    for (index, &count) in counts.iter().enumerate() {
        if count == 0 {
            continue;
        }
        if (carried + count) as f64 >= target {
            let lower = index as f32 * width;
            let step = (target - carried as f64) / count as f64;
            return lower + (step * width as f64) as f32;
        }
        carried += count;
    }
    top
}

/// The share of the wide colour range that the colours of the scene span.
///
/// The colours of a frame are sampled, the shape they bound on the
/// chromaticity diagram is found, and its area is compared with the area of
/// the wide colour range. The share of each frame that carries colour samples
/// is averaged across the scene.
fn gamut_occupancy(frames: &[FrameSamples<'_>]) -> R<Option<f32>> {
    let matrix = wide_colour_matrix()?;
    let range_area = polygon_area(&[WIDE_RED, WIDE_GREEN, WIDE_BLUE]);
    let mut total = 0.0;
    let mut measured = 0usize;
    for frame in frames {
        let Some(colour) = frame.colour else {
            continue;
        };
        let pixels = (frame.width as usize) * (frame.height as usize);
        let stride = (pixels / GAMUT_SAMPLE_CAP).max(1);
        let mut points: Vec<(f32, f32)> = Vec::new();
        for (index, pixel) in colour.chunks(3).enumerate() {
            if index % stride != 0 {
                continue;
            }
            let tristimulus = matrix.apply([pixel[0], pixel[1], pixel[2]]);
            let sum = tristimulus[0] + tristimulus[1] + tristimulus[2];
            if sum <= 0.0 {
                continue;
            }
            points.push((tristimulus[0] / sum, tristimulus[1] / sum));
        }
        let share = polygon_area(&convex_hull(&points)) / range_area;
        total += share;
        measured += 1;
    }
    if measured == 0 {
        return Ok(None);
    }
    Ok(Some((total / measured as f32).clamp(0.0, 1.0)))
}

// ---------------------------------------------------------------------------
// The dynamic metadata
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

/// The code value the metadata holds a light in.
///
/// The code value carries the light in units of one part in sixty five
/// thousand five hundred and thirty five of ten thousand candelas per square
/// metre, the peak of the curve.
const LIGHT_CODE_SPAN: f32 = 65_535.0;

/// The light held by the metadata as a code value.
fn light_to_code(light: f32) -> u16 {
    let scaled = (light * LIGHT_CODE_SPAN / PQ_PEAK).round();
    if scaled <= 0.0 {
        0
    } else if scaled >= LIGHT_CODE_SPAN {
        u16::MAX
    } else {
        scaled as u16
    }
}

/// The light a metadata code value carries.
fn light_from_code(code: u16) -> f32 {
    f32::from(code) * PQ_PEAK / LIGHT_CODE_SPAN
}

/// The light the tone curve of a frame sends to the display.
///
/// A frame whose peak fits the display keeps its light as it is. A frame
/// whose peak is above the display has its light brought down smoothly: the
/// curve is continuous, it sends black to black, the peak of the frame to the
/// peak of the display, and nothing above the peak of the frame.
fn curve_light(peak: f32, display_peak: f32, light: f32) -> f32 {
    if peak <= display_peak {
        return light.min(display_peak);
    }
    if light <= 0.0 {
        return 0.0;
    }
    if light >= peak {
        return display_peak;
    }
    // The curve of the reference, carried over the light of the frame: the
    // light of the frame is the white the curve bends around, so the peak of
    // the frame lands on the peak of the display and the light below it keeps
    // its shape.
    let ratio = peak / display_peak;
    let white = ratio * ratio;
    let shape = |value: f32| value * (1.0 + value * value / white) / (1.0 + value);
    display_peak * shape(light / display_peak) / shape(ratio)
}

/// The dynamic light metadata of a scene for a display.
///
/// Each frame carries the tone curve that brings its light into the range of
/// the display. The curve of each frame runs over the light levels the
/// analysis reports: black, the levels that a share of the scene stays below,
/// and the highest light of the scene. A frame whose peak fits the display
/// keeps its light as it is; a frame whose peak is above the display has its
/// light brought down smoothly, with the peak of the frame landing on the
/// peak of the display.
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
    let frames = scene
        .frames
        .iter()
        .map(|frame| FrameCurve {
            peak: frame.peak,
            points: levels
                .iter()
                .map(|&level| CurvePoint {
                    input: level,
                    output: curve_light(frame.peak, display_peak, level),
                })
                .collect(),
        })
        .collect();
    Ok(DynamicMetaPayload {
        display_peak,
        frames,
    })
}

impl DynamicMetaPayload {
    /// The metadata as the bytes a stream carries.
    ///
    /// Every field is a big-endian code value: the number of frames, the
    /// light of the display, and, for each frame, the number of its control
    /// points, the light of the frame and the light at each control point.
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

    /// The metadata held by the bytes a stream carries.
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