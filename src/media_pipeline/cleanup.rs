//! Picture clean-up applied to the decoded frames before they are encoded.
//!
//! These are the owned equivalents of the filters the encoder used to ask an
//! external program for: a weak deblocker at the 8x8 boundaries of the source
//! picture, a denoiser that looks at the neighbouring picture as well as the
//! current one, a debander that breaks up flat gradients, and a contrast
//! adaptive sharpener. They work on plain YUV 4:2:0 planes, so they can run
//! on the pictures straight out of the decoder.
//!
//! The temporal denoiser follows the motion of every block, so a moving edge
//! is averaged with the place it moved from rather than with the place it
//! came from, and a block that did not match is left out of the average
//! altogether.
//!
//! Every threshold is a fraction of the full sample range, so a setting of
//! zero leaves the picture untouched.
//!
//! When the codec side data of the picture is available, the deblocking
//! strength is modulated per block: a block the encoder quantized coarsely
//! takes a stronger deblocker, and a block that moves takes a weaker one.

use super::compute::{parallel_for, SyncPtr};
use super::h264_deblock::CodecSideData;

/// How much clean-up to apply to the decoded pictures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cleanup {
    /// The deblock strength, from none to strong.
    pub block: usize,
    /// The spatial denoise strength for luma.
    pub denoise_luma: f64,
    /// The spatial denoise strength for chroma.
    pub denoise_chroma: f64,
    /// The temporal denoise strength, which reaches into the previous picture.
    pub denoise_temporal: f64,
    /// The debanding strength.
    pub deband: f64,
    /// The sharpening strength, where zero leaves the picture alone.
    pub sharpen: f64,
}

impl Default for Cleanup {
    fn default() -> Self {
        Self {
            block: 0,
            denoise_luma: 0.0,
            denoise_chroma: 0.0,
            denoise_temporal: 0.0,
            deband: 0.0,
            sharpen: 0.0,
        }
    }
}

/// The deblock strength of each level, as the fraction of the sample range
/// that an edge may differ by before it is left alone.
const BLOCK_LEVELS: [(f64, f64, f64, f64); 4] = [
    (0.0, 0.0, 0.0, 0.0),
    (0.025, 0.008, 0.008, 0.008),
    (0.035, 0.012, 0.012, 0.012),
    (0.065, 0.038, 0.038, 0.038),
];

impl Cleanup {
    /// Build a clean-up from the application's texture choice.
    ///
    /// The block level is the strength of the deblocker, which is chosen by
    /// looking at the source picture. The remaining values follow the grain
    /// setting: grainy film is denoised harder and is not sharpened.
    pub fn from_settings(texture: &str, block: usize) -> Self {
        let grain = texture == "grain";
        let (denoise_luma, denoise_chroma, denoise_temporal, deband, sharpen) = if grain {
            (2.2, 1.9, 3.0, 0.008, 0.0)
        } else {
            (1.25, 1.1, 1.8, 0.006, 0.12)
        };
        Self {
            block: block.min(BLOCK_LEVELS.len() - 1),
            denoise_luma,
            denoise_chroma,
            denoise_temporal,
            deband,
            sharpen,
        }
    }

    /// True when nothing has to be done to the picture.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// The state the denoiser carries between pictures.
#[derive(Debug, Clone, Default)]
pub struct TemporalState {
    luma: Vec<u8>,
    chroma: Vec<u8>,
    blur_scratch: Vec<u8>,
}

/// The result of running the clean-up over one picture.
pub struct Cleaned {
    /// The luma plane.
    pub luma: Vec<u8>,
    /// The blue difference plane.
    pub cb: Vec<u8>,
    /// The red difference plane.
    pub cr: Vec<u8>,
}

impl Cleaned {
    fn from_planes(luma: &[u8], cb: &[u8], cr: &[u8]) -> Self {
        Self {
            luma: luma.to_vec(),
            cb: cb.to_vec(),
            cr: cr.to_vec(),
        }
    }
}

/// The per-block deblock strength modulation that the codec side data
/// produces.
///
/// The map holds one strength per coded block of the picture. The strength
/// scales the thresholds of every deblock boundary the block covers: above
/// one the deblocker runs stronger on that block, below one it runs weaker.
pub struct StrengthMap {
    across: usize,
    down: usize,
    block_w: usize,
    block_h: usize,
    scale: Vec<f64>,
}

impl StrengthMap {
    /// The strength that applies to the coded block at (bx, by). Blocks past
    /// the grid take the strength of the nearest block.
    pub fn block_scale(&self, bx: usize, by: usize) -> f64 {
        if self.scale.is_empty() {
            return 1.0;
        }
        let bx = bx.min(self.across - 1);
        let by = by.min(self.down - 1);
        self.scale[by * self.across + bx]
    }
}

/// The strength gained or lost per quantizer step away from the picture's
/// median quantizer.
const QP_STRENGTH_STEP: f64 = 0.05;
/// The quantizer deviation, in steps, at which the strength reaches its
/// bounds.
const QP_DEVIATION_MIN: f64 = 10.0;
const QP_DEVIATION_MAX: f64 = 15.0;
/// The motion, in samples per frame, beyond which the deblocker is
/// attenuated.
const MOTION_ATTENUATION_START: f64 = 2.0;
/// The strength lost per sample of motion beyond the start.
const MOTION_ATTENUATION_STEP: f64 = 0.1;
/// The bounds of the per-block strength: no block is left completely
/// unfiltered, and no block is pushed past the strongest level's own
/// thresholds.
const STRENGTH_FLOOR: f64 = 0.5;
const STRENGTH_CEILING: f64 = 1.75;

/// Build the per-block strength modulation from the codec side data.
///
/// The quantization map says how coarsely the encoder coded each block. A
/// block quantized more coarsely than the picture's median quantizer carries
/// more blocking and ringing, so it takes a stronger deblocker; a block
/// quantized more finely takes a weaker one. The motion vector field says
/// which blocks move: the deblocker would smear motion across an edge, so a
/// block that moves takes a weaker deblocker. An intra block carries no
/// motion to smear, so its strength follows the quantizer map alone.
pub fn strength_map(side: &CodecSideData) -> StrengthMap {
    let mut quantizers: Vec<f64> = side.qp.iter().map(|&qp| qp as f64).collect();
    let baseline = middle(&mut quantizers).round() as i32;
    let count = side.across * side.down;
    let mut scale = Vec::with_capacity(count);
    for index in 0..count {
        let deviation = i32::from(side.qp[index]) - baseline;
        let mut strength =
            1.0 + QP_STRENGTH_STEP * (deviation as f64).clamp(-QP_DEVIATION_MIN, QP_DEVIATION_MAX);
        if !side.intra[index] {
            let (dx, dy) = side.mv[index];
            let motion = i32::from(dx).abs().max(i32::from(dy).abs()) as f64 / 4.0;
            if motion > MOTION_ATTENUATION_START {
                strength *= (1.0 - MOTION_ATTENUATION_STEP * (motion - MOTION_ATTENUATION_START))
                    .max(STRENGTH_FLOOR);
            }
        }
        scale.push(strength.clamp(STRENGTH_FLOOR, STRENGTH_CEILING));
    }
    StrengthMap {
        across: side.across,
        down: side.down,
        block_w: side.block_w.max(1),
        block_h: side.block_h.max(1),
        scale,
    }
}

/// The strength that applies to the boundary between two neighbouring
/// samples: the average of the strengths of the coded blocks that cover the
/// two sides. A chroma sample covers two luma samples in each direction, so
/// a chroma boundary is taken at twice its coordinates.
fn boundary_scale(
    map: &StrengthMap,
    p_x: usize,
    p_y: usize,
    q_x: usize,
    q_y: usize,
    chroma: bool,
) -> f64 {
    let step = if chroma { 2 } else { 1 };
    let p = map.block_scale(p_x * step / map.block_w, p_y * step / map.block_h);
    let q = map.block_scale(q_x * step / map.block_w, q_y * step / map.block_h);
    (p + q) / 2.0
}

/// The deblock thresholds of one boundary, modulated by the strength of the
/// coded blocks that cover the two samples either side of it.
fn boundary_thresholds(
    map: Option<&StrengthMap>,
    level: (f64, f64, f64, f64),
    p_x: usize,
    p_y: usize,
    q_x: usize,
    q_y: usize,
    chroma: bool,
) -> (i32, i32, i32, i32) {
    let scale = match map {
        Some(map) => boundary_scale(map, p_x, p_y, q_x, q_y, chroma),
        None => 1.0,
    };
    // A strength of one reproduces the plain level exactly, so a picture
    // without side data is filtered the way it always was.
    (
        (level.0 * 255.0 * scale).round() as i32,
        (level.1 * 255.0 * scale).round() as i32,
        (level.2 * 255.0 * scale).round() as i32,
        (level.3 * 255.0 * scale).round() as i32,
    )
}

/// Run the clean-up over one picture.
///
/// The temporal state carries the previous picture so the denoiser can look
/// at both. It is updated in place and must be kept between calls.
pub fn clean(
    cleanup: &Cleanup,
    luma: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
    state: &mut TemporalState,
) -> Cleaned {
    clean_with_side_data(cleanup, luma, cb, cr, width, height, state, None)
}

/// Run the clean-up over one picture with the codec side data modulating
/// the deblocking pass.
///
/// The codec side data says how the encoder coded each block of the picture:
/// the quantizer it used and the motion its blocks carry. The deblocking
/// pass runs stronger on the blocks the encoder quantized coarsely and
/// weaker on the blocks that move. The denoise, deband and sharpen stages
/// keep the picture-wide strengths. Passing no side data leaves the
/// deblocking pass at its picture-wide strength.
pub fn clean_with_side_data(
    cleanup: &Cleanup,
    luma: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
    state: &mut TemporalState,
    side: Option<&CodecSideData>,
) -> Cleaned {
    if cleanup.is_empty() {
        return Cleaned::from_planes(luma, cb, cr);
    }
    let map = side.map(strength_map);
    let mut out = Cleaned::from_planes(luma, cb, cr);
    if cleanup.block > 0 {
        deblock_weak(
            &mut out,
            width,
            height,
            BLOCK_LEVELS[cleanup.block],
            map.as_ref(),
        );
    }
    if cleanup.denoise_luma > 0.0 || cleanup.denoise_temporal > 0.0 {
        denoise(cleanup, &mut out, width, height, state);
    }
    if cleanup.deband > 0.0 {
        deband(&mut out, width, height, cleanup.deband);
    }
    if cleanup.sharpen > 0.0 {
        sharpen(&mut out, width, height, cleanup.sharpen);
    }
    out
}

/// Smooth the 8x8 block boundaries of the picture.
///
/// The source picture is coded in 8x8 blocks, so a hard edge often appears
/// where the blocks meet. Only the pixels either side of the boundary are
/// touched, and only when the step across it is small enough to be an
/// artefact rather than a real edge.
fn deblock_weak(
    out: &mut Cleaned,
    width: usize,
    height: usize,
    level: (f64, f64, f64, f64),
    map: Option<&StrengthMap>,
) {
    let (alpha_f, _, _, _) = level;
    let alpha = (alpha_f * 255.0).round() as i32;
    if alpha <= 0 {
        return;
    }

    // The vertical boundaries.
    for edge in (8..width).step_by(8) {
        for row in 0..height {
            let i = row * width + edge;
            let (p0, p1, p2) = (
                i32::from(out.luma[i - 1]),
                i32::from(out.luma[i - 2]),
                i32::from(out.luma[i - 3]),
            );
            let (q0, q1, q2) = (
                i32::from(out.luma[i]),
                i32::from(out.luma[i + 1]),
                i32::from(out.luma[i + 2]),
            );
            let (alpha, beta, gamma, delta) =
                boundary_thresholds(map, level, edge - 1, row, edge, row, false);
            if let Some((new_p0, new_q0, new_p1, new_q1)) =
                weak_edge(p0, q0, p1, q1, p2, q2, alpha, beta, gamma, delta)
            {
                out.luma[i - 1] = new_p0 as u8;
                out.luma[i - 2] = new_p1 as u8;
                out.luma[i] = new_q0 as u8;
                out.luma[i + 1] = new_q1 as u8;
            }
        }
    }

    // The horizontal boundaries.
    for edge in (8..height).step_by(8) {
        for col in 0..width {
            let i = edge * width + col;
            let (p0, p1, p2) = (
                i32::from(out.luma[i - width]),
                i32::from(out.luma[i - 2 * width]),
                i32::from(out.luma[i - 3 * width]),
            );
            let (q0, q1, q2) = (
                i32::from(out.luma[i]),
                i32::from(out.luma[i + width]),
                i32::from(out.luma[i + 2 * width]),
            );
            let (alpha, beta, gamma, delta) =
                boundary_thresholds(map, level, col, edge - 1, col, edge, false);
            if let Some((new_p0, new_q0, new_p1, new_q1)) =
                weak_edge(p0, q0, p1, q1, p2, q2, alpha, beta, gamma, delta)
            {
                out.luma[i - width] = new_p0 as u8;
                out.luma[i - 2 * width] = new_p1 as u8;
                out.luma[i] = new_q0 as u8;
                out.luma[i + width] = new_q1 as u8;
            }
        }
    }

    // The chroma planes carry the same edges at half the resolution.
    if out.cb.is_empty() || out.cr.is_empty() {
        return;
    }
    let cw = width / 2;
    let ch = height / 2;
    for plane in [0usize, 1] {
        for edge in (4..cw).step_by(4) {
            for row in 0..ch {
                let i = row * cw + edge;
                let p0 = i32::from(chroma_at(&out, plane, i));
                let q0 = i32::from(chroma_at(&out, plane, i + 1));
                let p1 = i32::from(chroma_at(&out, plane, i.saturating_sub(2)));
                let q1 = i32::from(chroma_at(&out, plane, i + 2));
                // The chroma thresholds are half the modulated luma
                // thresholds, which is what keeps a picture without side
                // data at the thresholds it has always been filtered with.
                let (alpha, beta, _, _) =
                    boundary_thresholds(map, level, edge - 1, row, edge, row, true);
                let chroma_alpha = alpha / 2;
                let chroma_beta = beta / 2;
                if (p0 - q0).abs() >= chroma_alpha
                    || (p1 - p0).abs() >= chroma_beta
                    || (q1 - q0).abs() >= chroma_beta
                {
                    continue;
                }
                let step = ((q0 - p0) / 2).clamp(-chroma_beta, chroma_beta);
                let p = (p0 + step).clamp(0, 255) as u8;
                let q = (q0 - step).clamp(0, 255) as u8;
                set_chroma(out, plane, i, p);
                set_chroma(out, plane, i + 1, q);
            }
        }
    }
}

/// Apply the deblocker at every strength and stack the results side by side.
///
/// The four results sit next to each other in every row, which is the shape
/// the block level picker reads. A picture with no chroma is accepted, so a
/// single luma plane can be measured.
pub fn deblock_levels(luma: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut planes = Vec::with_capacity(BLOCK_LEVELS.len());
    for level in BLOCK_LEVELS {
        let mut picture = Cleaned {
            luma: luma.to_vec(),
            cb: Vec::new(),
            cr: Vec::new(),
        };
        deblock_weak(&mut picture, width, height, level, None);
        planes.push(picture.luma);
    }
    let mut out = vec![0u8; width * height * planes.len()];
    for row in 0..height {
        for (n, plane) in planes.iter().enumerate() {
            let start = (row * planes.len() + n) * width;
            out[start..start + width].copy_from_slice(&plane[row * width..(row + 1) * width]);
        }
    }
    out
}

/// The pixel of one of the two chroma planes.
fn chroma_at(out: &Cleaned, plane: usize, index: usize) -> u8 {
    if plane == 0 {
        out.cb[index]
    } else {
        out.cr[index]
    }
}

/// Store a pixel in one of the two chroma planes.
fn set_chroma(out: &mut Cleaned, plane: usize, index: usize, value: u8) {
    if plane == 0 {
        out.cb[index] = value;
    } else {
        out.cr[index] = value;
    }
}

/// The weak edge filter.
///
/// It returns the new values of the four pixels around the edge when the
/// edge is soft enough to be an artefact, and nothing when it is a real edge.
fn weak_edge(
    p0: i32,
    q0: i32,
    p1: i32,
    q1: i32,
    p2: i32,
    q2: i32,
    alpha: i32,
    beta: i32,
    gamma: i32,
    delta: i32,
) -> Option<(i32, i32, i32, i32)> {
    if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
        return None;
    }
    let ap = (p2 - p0).abs();
    let aq = (q2 - q0).abs();
    let tc = 1 + i32::from(ap < beta) + i32::from(aq < beta);
    let step = (((q0 - p0) * 4 + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
    let new_p0 = (p0 + step).clamp(0, 255);
    let new_q0 = (q0 - step).clamp(0, 255);
    let mut new_p1 = p1;
    let mut new_q1 = q1;
    if ap < beta && gamma > 0 {
        let dp = ((p2 + ((new_p0 + new_q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-gamma, gamma);
        new_p1 = (p1 + dp).clamp(0, 255);
    }
    if aq < beta && delta > 0 {
        let dq = ((q2 + ((new_p0 + new_q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-delta, delta);
        new_q1 = (q1 + dq).clamp(0, 255);
    }
    Some((new_p0, new_q0, new_p1, new_q1))
}

// ------------------------------------------------------------------ motion

/// The size of one motion search block, in samples.
pub const MOTION_BLOCK: usize = 8;
/// How far a block is searched in the reference picture, in samples.
pub const MOTION_RANGE: i32 = 8;
/// The size of one sub-block of a motion block, in samples. A sub-block that
/// does not match is left out of the average, which is what keeps a moving
/// edge sharp inside a block that otherwise matched.
const MOTION_SUB_BLOCK: usize = 4;
/// The largest block the search will measure, in samples.
const MOTION_MAX_BLOCK: usize = 16;
/// The step the first pass of the search takes, in samples.
const MOTION_STEP: i32 = 2;
/// How many of the closest matches are told apart by the transform cost.
const MATCH_SHORTLIST: usize = 1;

/// Scratch the search and the transform cost need, so one picture allocates
/// it once instead of once per block.
struct MotionScratch {
    differences: Vec<i32>,
    line: Vec<i32>,
    scored: Vec<(i64, i32, i32)>,
}

impl MotionScratch {
    fn new(block: usize) -> Self {
        Self {
            differences: vec![0; block * block],
            line: vec![0; block],
            scored: Vec::new(),
        }
    }
}

/// One sample of a plane, with the coordinates held inside the picture.
///
/// A block that runs off the edge of the picture reads the edge samples twice
/// in both pictures, so a match at the edge is measured the same way as a
/// match in the middle.
fn sample(plane: &[u8], width: usize, height: usize, x: i32, y: i32) -> u8 {
    let last_x = width.saturating_sub(1) as i32;
    let last_y = height.saturating_sub(1) as i32;
    plane[y.clamp(0, last_y) as usize * width + x.clamp(0, last_x) as usize]
}

/// The sum of absolute differences between one block of a picture and the
/// block of another picture that its own motion says it moved to.
fn block_sad(
    first: &[u8],
    second: &[u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    dx: i32,
    dy: i32,
    size: usize,
) -> i64 {
    let left_x = x as i64;
    let top_y = y as i64;
    let right_x = left_x + i64::from(dx);
    let right_y = top_y + i64::from(dy);
    let span = size as i64;
    if left_x >= 0
        && top_y >= 0
        && right_x >= 0
        && right_y >= 0
        && left_x + span <= width as i64
        && top_y + span <= height as i64
        && right_x + span <= width as i64
        && right_y + span <= height as i64
    {
        let left_x = left_x as usize;
        let top_y = top_y as usize;
        let right_x = right_x as usize;
        let right_y = right_y as usize;
        #[cfg(target_arch = "aarch64")]
        if size == 8 || size == 4 {
            return unsafe {
                let a = first.as_ptr().add(top_y * width + left_x);
                let b = second.as_ptr().add(right_y * width + right_x);
                sad_block_neon(a, b, width, width, size)
            };
        }
        let mut total = 0i64;
        for row in 0..size {
            let lrow = &first[(top_y + row) * width + left_x..][..size];
            let rrow = &second[(right_y + row) * width + right_x..][..size];
            for column in 0..size {
                total += i64::from(rrow[column].abs_diff(lrow[column]));
            }
        }
        return total;
    }
    let mut total = 0i64;
    for row in 0..size {
        let at = (y + row) as i32;
        for column in 0..size {
            let left = sample(first, width, height, x as i32 + column as i32, at);
            let right = sample(
                second,
                width,
                height,
                x as i32 + column as i32 + dx,
                at + dy,
            );
            total += (left as i32 - right as i32).unsigned_abs() as i64;
        }
    }
    total
}

/// Sum of absolute differences of an interior block with NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sad_block_neon(
    a: *const u8,
    b: *const u8,
    stride_a: usize,
    stride_b: usize,
    size: usize,
) -> i64 {
    use std::arch::aarch64::*;
    let mut total = 0u32;
    if size == 4 {
        for row in 0..4 {
            let pa = a.add(row * stride_a) as *const u32;
            let pb = b.add(row * stride_b) as *const u32;
            let va = vreinterpret_u8_u32(vdup_n_u32(std::ptr::read_unaligned(pa)));
            let vb = vreinterpret_u8_u32(vdup_n_u32(std::ptr::read_unaligned(pb)));
            let d = vabd_u8(va, vb);
            let s = vpaddl_u16(vpaddl_u8(d));
            total += vget_lane_u32(s, 0);
        }
        return i64::from(total);
    }
    let chunks = size / 8;
    for row in 0..size {
        let ra = a.add(row * stride_a);
        let rb = b.add(row * stride_b);
        for chunk in 0..chunks {
            let va = vld1_u8(ra.add(chunk * 8));
            let vb = vld1_u8(rb.add(chunk * 8));
            let d = vabd_u8(va, vb);
            let s = vpaddl_u16(vpaddl_u8(d));
            total += vget_lane_u32(s, 0) + vget_lane_u32(s, 1);
        }
        for column in chunks * 8..size {
            total += u32::from((*ra.add(column)).abs_diff(*rb.add(column)));
        }
    }
    i64::from(total)
}

/// The sum of absolute transformed differences of the same two blocks.
///
/// The difference block is transformed along both axes and the absolute value
/// of every coefficient but the direct current term is added. Reading the
/// shape of a mismatch instead of its size is what separates two matches that
/// agree on their average level and disagree on their detail.
fn block_satd(
    first: &[u8],
    second: &[u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    dx: i32,
    dy: i32,
    size: usize,
    differences: &mut [i32],
    line: &mut [i32],
) -> i64 {
    let left_x = x as i64;
    let top_y = y as i64;
    let right_x = left_x + i64::from(dx);
    let right_y = top_y + i64::from(dy);
    let span = size as i64;
    if left_x >= 0
        && top_y >= 0
        && right_x >= 0
        && right_y >= 0
        && left_x + span <= width as i64
        && top_y + span <= height as i64
        && right_x + span <= width as i64
        && right_y + span <= height as i64
    {
        let lx = left_x as usize;
        let ty = top_y as usize;
        let rx = right_x as usize;
        let ry = right_y as usize;
        for row in 0..size {
            let lrow = &first[(ty + row) * width + lx..];
            let rrow = &second[(ry + row) * width + rx..];
            for column in 0..size {
                differences[row * size + column] =
                    i32::from(lrow[column]) - i32::from(rrow[column]);
            }
        }
    } else {
        for row in 0..size {
            let at = (y + row) as i32;
            for column in 0..size {
                let left = sample(first, width, height, x as i32 + column as i32, at);
                let right = sample(
                    second,
                    width,
                    height,
                    x as i32 + column as i32 + dx,
                    at + dy,
                );
                differences[row * size + column] = left as i32 - right as i32;
            }
        }
    }
    // The transform runs along the rows and then along the columns.
    for row in 0..size {
        let start = row * size;
        line[..size].copy_from_slice(&differences[start..start + size]);
        hadamard(line);
        differences[start..start + size].copy_from_slice(line);
    }
    for column in 0..size {
        for row in 0..size {
            line[row] = differences[row * size + column];
        }
        hadamard(line);
        for row in 0..size {
            differences[row * size + column] = line[row];
        }
    }
    differences[1..]
        .iter()
        .map(|&value| value.unsigned_abs() as i64)
        .sum()
}

/// The Hadamard transform of `values`, whose length must be a power of two.
///
/// The transform is the butterfly stages written out for a power of two
/// length, so it needs no table and no multiplication.
fn hadamard(values: &mut [i32]) {
    let count = values.len();
    let mut span = 1;
    while span < count {
        let mut base = 0;
        while base < count {
            for offset in 0..span {
                let low = values[base + offset];
                let high = values[base + offset + span];
                values[base + offset] = low + high;
                values[base + offset + span] = low - high;
            }
            base += span * 2;
        }
        span *= 2;
    }
}

/// The motion of one block of a picture, measured against a reference.
#[derive(Clone, Copy, Debug)]
pub struct Motion {
    /// The horizontal shift of the match, in samples.
    pub dx: i32,
    /// The vertical shift of the match, in samples.
    pub dy: i32,
    /// The mean absolute difference of the matched block, in code values.
    pub residual: f64,
    /// False when the block did not match well enough to be averaged.
    pub matched: bool,
}

/// The measured motion of every block of one picture.
pub struct MotionField {
    /// The size of one block, in samples.
    pub block: usize,
    /// The number of blocks across the picture.
    pub across: usize,
    /// The number of blocks down the picture.
    pub down: usize,
    /// The motion of every block, in row major order.
    pub motion: Vec<Motion>,
    /// The residual a block has to stay inside to be averaged, in code values.
    pub limit: f64,
}

/// The best match a block found, before the pair of pictures has decided
/// whether the block moved at all.
#[derive(Clone, Copy)]
struct Found {
    /// The horizontal shift of the best match, in samples.
    dx: i32,
    /// The vertical shift of the best match, in samples.
    dy: i32,
    /// The mean absolute difference of the best match, in code values.
    residual: f64,
    /// The mean absolute difference with the block left where it is.
    standing: f64,
    /// The absolute mean luma difference with the block left where it is.
    /// Zero-mean static grain has a small DC difference even when per-pixel
    /// MAD is elevated, whereas fast motion / dark-vs-bright edges shift DC.
    standing_dc: f64,
}

/// Measure how every block of a picture moved from a reference picture.
///
/// The search runs in two passes. A coarse pass covers the whole range so no
/// match is lost between two grid points, and a fine pass refines the
/// neighbourhood the coarse pass found; both are scored with the plain
/// difference. The closest few matches are then told apart with the transform
/// cost, which reads the shape of the mismatch.
///
/// A shift is followed only when it explains more of the picture than the
/// noise does. The typical difference between the two pictures where they
/// stand still is their noise, and a still pair scores every shift about the
/// same, so following one of them would average the picture with a place a
/// sample or two away from where it belongs.
///
/// The limit a block has to stay inside is set from the residuals the pictures
/// themselves produce. A block that sits well outside it did not match: it is
/// new content, or it is content the tape or the encoder has covered over, and
/// averaging it would smear.
pub(crate) fn measure_motion(
    current: &[u8],
    reference: &[u8],
    width: usize,
    height: usize,
    block: usize,
    range: i32,
) -> MotionField {
    measure_motion_with_cap(current, reference, width, height, block, range, 0, 11.0)
}

/// Measure how every block of a picture moved from a reference picture,
/// spreading the search over the given number of worker threads.
pub fn measure_motion_with_workers(
    current: &[u8],
    reference: &[u8],
    width: usize,
    height: usize,
    block: usize,
    range: i32,
    workers: usize,
) -> MotionField {
    measure_motion_with_cap(
        current, reference, width, height, block, range, workers, 11.0,
    )
}

pub fn measure_motion_with_cap(
    current: &[u8],
    reference: &[u8],
    width: usize,
    height: usize,
    block: usize,
    range: i32,
    workers: usize,
    limit_cap: f64,
) -> MotionField {
    let block = block.clamp(2, MOTION_MAX_BLOCK);
    let range = range.clamp(1, 16);
    let across = width.div_ceil(block);
    let down = height.div_ceil(block);
    let bands = if workers != 0 {
        workers.min(down.max(1))
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .max(1)
            .min(down.max(1))
    };
    let total = across * down;
    let mut found: Vec<Found> = Vec::with_capacity(total);
    found.resize(
        total,
        Found {
            dx: 0,
            dy: 0,
            residual: 0.0,
            standing: 0.0,
            standing_dc: 0.0,
        },
    );
    let rows_per_band = down.div_ceil(bands.max(1));
    let found_ptr = SyncPtr(found.as_mut_ptr());
    parallel_for(bands.max(1), move |band| {
        let by_start = band * rows_per_band;
        let by_end = (by_start + rows_per_band).min(down);
        let span = by_end.saturating_sub(by_start);
        let mut scratch = MotionScratch::new(block);
        for offset in 0..span * across {
            let by = by_start + offset / across;
            let bx = offset % across;
            let entry = search_block(
                current,
                reference,
                width,
                height,
                bx * block,
                by * block,
                block,
                range,
                &mut scratch,
            );
            unsafe {
                *found_ptr.offset(by * across + bx) = entry;
            }
        }
    });
    let mut standings: Vec<f64> = found.iter().map(|entry| entry.standing).collect();
    let noise = middle(&mut standings);
    let mut motions: Vec<Motion> = found
        .iter()
        .map(|entry| {
            if entry.standing - entry.residual > noise {
                Motion {
                    dx: entry.dx,
                    dy: entry.dy,
                    residual: entry.residual,
                    matched: true,
                }
            } else {
                Motion {
                    dx: 0,
                    dy: 0,
                    residual: entry.standing,
                    matched: true,
                }
            }
        })
        .collect();
    let mut residuals: Vec<f64> = motions.iter().map(|motion| motion.residual).collect();
    let median_residual = middle(&mut residuals);
    let mut mean_shifts: Vec<f64> = Vec::with_capacity(motions.len());
    let mut stationary_blocks = 0usize;
    for by in 0..down {
        for bx in 0..across {
            let m = motions[by * across + bx];
            if m.dx == 0 && m.dy == 0 {
                stationary_blocks += 1;
            }
            mean_shifts.push(block_mean_shift(
                current,
                reference,
                width,
                height,
                bx * block,
                by * block,
                m.dx,
                m.dy,
                block,
            ));
        }
    }
    let mut shifts_sorted = mean_shifts.clone();
    let median_mean_shift = middle(&mut shifts_sorted);
    // Hard ceiling prevents fast-motion / action frames from inflating `limit`
    // to 50-60 luma levels and falsely matching unrelated background blocks.
    // However, a predominantly stationary frame under zero-mean sensor noise or
    // film grain has a tiny signed block-mean shift even when its per-pixel MAD
    // exceeds `limit_cap`; allow those low-mean-shift blocks up to the measured
    // noise floor while keeping any real luminance-shifting motion strictly capped.
    let base_limit = (median_residual * 2.0 + 3.0).min(limit_cap);
    let static_noisy = !motions.is_empty()
        && stationary_blocks * 100 >= motions.len() * 60
        && median_mean_shift <= 4.0
        && median_residual > 0.0
        && median_residual <= 22.0;
    let limit = if static_noisy {
        (median_residual * 1.5 + 3.0).min(24.0).max(base_limit)
    } else {
        base_limit
    };
    let static_noise_limit = (limit_cap * 1.75).max(19.0);
    let mut unmatched = 0usize;
    for ((motion, &shift), entry) in motions.iter_mut().zip(&mean_shifts).zip(&found) {
        let block_limit = if static_noisy && shift <= 6.0 {
            limit
        } else {
            base_limit
        };
        let static_zero_mean_noise = motion.dx == 0
            && motion.dy == 0
            && entry.standing_dc <= 4.5
            && motion.residual <= static_noise_limit;
        motion.matched = motion.residual <= block_limit || static_zero_mean_noise;
        if !motion.matched {
            unmatched += 1;
        }
    }
    // Scene cut / heavy-motion safeguard: when nearly half the frame fails to
    // match, disable temporal blending for this picture so partial block
    // patches never ghost onto fast action.
    if !motions.is_empty() && unmatched * 100 > motions.len() * 45 {
        for motion in motions.iter_mut() {
            motion.matched = false;
        }
    }
    MotionField {
        block,
        across,
        down,
        motion: motions,
        limit,
    }
}

/// Absolute difference of the signed block mean between `current` and `reference`.
/// Zero-mean static noise averages near zero across an 8x8 block, whereas real
/// moving objects or luminance transitions produce a large mean shift.
fn block_mean_shift(
    first: &[u8],
    second: &[u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    dx: i32,
    dy: i32,
    size: usize,
) -> f64 {
    let samples = (size * size) as f64;
    let left_x = x as i64;
    let top_y = y as i64;
    let right_x = left_x + i64::from(dx);
    let right_y = top_y + i64::from(dy);
    let span = size as i64;
    let mut signed_sum = 0i64;
    if left_x >= 0
        && top_y >= 0
        && right_x >= 0
        && right_y >= 0
        && left_x + span <= width as i64
        && top_y + span <= height as i64
        && right_x + span <= width as i64
        && right_y + span <= height as i64
    {
        let lx = left_x as usize;
        let ty = top_y as usize;
        let rx = right_x as usize;
        let ry = right_y as usize;
        for row in 0..size {
            let lrow = &first[(ty + row) * width + lx..][..size];
            let rrow = &second[(ry + row) * width + rx..][..size];
            for col in 0..size {
                signed_sum += i64::from(lrow[col]) - i64::from(rrow[col]);
            }
        }
    } else {
        for row in 0..size {
            let at = (y + row) as i32;
            for col in 0..size {
                let l = sample(first, width, height, x as i32 + col as i32, at);
                let r = sample(second, width, height, x as i32 + col as i32 + dx, at + dy);
                signed_sum += i64::from(l) - i64::from(r);
            }
        }
    }
    signed_sum.unsigned_abs() as f64 / samples
}

/// Find how one block moved, scored twice over.
///
/// Every shift inside the range is within one step of a point on the coarse
/// grid, so the fine pass recovers the whole range rather than a part of it.
fn search_block(
    current: &[u8],
    reference: &[u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    size: usize,
    range: i32,
    scratch: &mut MotionScratch,
) -> Found {
    let scored = &mut scratch.scored;
    scored.clear();
    // Three-level coarse-to-fine search: a four-sample grid covers the whole
    // range, then two shrinking windows recover every integer shift. This
    // reaches the same set of candidate matches with about half the block
    // differences of a flat two-sample grid.
    let coarse = if range <= 2 { 2i32 } else { 4i32 };
    let mut dy = -range;
    while dy <= range {
        let mut dx = -range;
        while dx <= range {
            scored.push((
                block_sad(current, reference, width, height, x, y, dx, dy, size),
                dx,
                dy,
            ));
            dx += coarse;
        }
        dy += coarse;
    }
    let (_, mut cx, mut cy) =
        *scored
            .iter()
            .min_by_key(|entry| entry.0)
            .unwrap_or(&(i64::MAX, 0, 0));
    let refinements: &[(i32, i32)] = if range <= 2 {
        &[(1, 1)]
    } else {
        &[(2, 2), (1, 1)]
    };
    for &(window, step) in refinements {
        let mut best_value = i64::MAX;
        let (mut next_cx, mut next_cy) = (cx, cy);
        let mut oy = (cy - window).max(-range);
        while oy <= (cy + window).min(range) {
            let mut ox = (cx - window).max(-range);
            while ox <= (cx + window).min(range) {
                let value = block_sad(current, reference, width, height, x, y, ox, oy, size);
                scored.push((value, ox, oy));
                if value < best_value {
                    best_value = value;
                    next_cx = ox;
                    next_cy = oy;
                }
                ox += step;
            }
            oy += step;
        }
        cx = next_cx;
        cy = next_cy;
    }
    let shortlist = MATCH_SHORTLIST.min(scored.len());
    if shortlist < scored.len() {
        scored.select_nth_unstable_by_key(shortlist - 1, |entry| (entry.0, entry.1, entry.2));
    }
    scored[..shortlist].sort_unstable_by_key(|entry| (entry.0, entry.1, entry.2));

    let samples = (size * size) as f64;
    let mut best = Found {
        dx: 0,
        dy: 0,
        residual: 0.0,
        standing: 0.0,
        standing_dc: 0.0,
    };
    let mut best_cost = i64::MAX;
    if shortlist <= 1 {
        if let Some(entry) = scored.first() {
            best.dx = entry.1;
            best.dy = entry.2;
            best.residual = entry.0 as f64 / samples;
        }
    } else {
        for entry in scored.iter().take(shortlist) {
            let cost = block_satd(
                current,
                reference,
                width,
                height,
                x,
                y,
                entry.1,
                entry.2,
                size,
                &mut scratch.differences,
                &mut scratch.line,
            );
            if cost < best_cost {
                best_cost = cost;
                best.dx = entry.1;
                best.dy = entry.2;
                best.residual = entry.0 as f64 / samples;
            }
        }
    }
    let mut sum_cur = 0i64;
    let mut sum_ref = 0i64;
    for row in 0..size {
        let at = (y + row) as i32;
        for column in 0..size {
            let cx = (x + column) as i32;
            sum_cur += i64::from(sample(current, width, height, cx, at));
            sum_ref += i64::from(sample(reference, width, height, cx, at));
        }
    }
    best.standing = block_sad(current, reference, width, height, x, y, 0, 0, size) as f64 / samples;
    best.standing_dc = (sum_cur - sum_ref).abs() as f64 / samples;
    best
}

/// The mean absolute difference and absolute mean (DC) shift of one sub-block.
fn sub_residual_and_dc(
    current: &[u8],
    reference: &[u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    dx: i32,
    dy: i32,
    size: usize,
) -> (f64, f64) {
    let samples = (size * size) as f64;
    let rx = x as i64 + i64::from(dx);
    let ry = y as i64 + i64::from(dy);
    let span = size as i64;
    if x as i64 + span <= width as i64
        && y as i64 + span <= height as i64
        && rx >= 0
        && ry >= 0
        && rx + span <= width as i64
        && ry + span <= height as i64
    {
        let rx = rx as usize;
        let ry = ry as usize;
        let mut total = 0u32;
        let mut sum_l = 0i32;
        let mut sum_r = 0i32;
        for row in 0..size {
            let lrow = &current[(y + row) * width + x..][..size];
            let rrow = &reference[(ry + row) * width + rx..][..size];
            for column in 0..size {
                let l = lrow[column];
                let r = rrow[column];
                total += u32::from(l.abs_diff(r));
                sum_l += i32::from(l);
                sum_r += i32::from(r);
            }
        }
        return (
            f64::from(total) / samples,
            f64::from((sum_l - sum_r).abs()) / samples,
        );
    }
    let mut total = 0f64;
    let mut sum_l = 0f64;
    let mut sum_r = 0f64;
    for row in 0..size {
        for column in 0..size {
            let left = sample(
                current,
                width,
                height,
                (x + column) as i32,
                (y + row) as i32,
            ) as f64;
            let right = sample(
                reference,
                width,
                height,
                (x + column) as i32 + dx,
                (y + row) as i32 + dy,
            ) as f64;
            total += (left - right).abs();
            sum_l += left;
            sum_r += right;
        }
    }
    (total / samples, (sum_l - sum_r).abs() / samples)
}

/// Fold one picture into the picture it moved from.
///
/// Every block is averaged with the match its own measured motion points at,
/// so the noise that changes from picture to picture averages out. A block
/// that did not match is left out entirely, and inside a block that did match
/// a sub-block that did not match is left out on its own, so a moving edge is
/// never averaged with the place it came from and stays sharp.
pub fn compensate_with_workers(
    current: &[u8],
    reference: &[u8],
    field: &MotionField,
    width: usize,
    height: usize,
    weight: f64,
    workers: usize,
    out: &mut [u8],
) {
    let clamped = weight.clamp(0.0, 1.0) as f32;
    let (base_sigma, base_cut): (f32, f32) = if clamped > 0.55 {
        (14.0, 26.0)
    } else {
        (5.5, 13.0)
    };
    let sigma = (field.limit as f32 * 0.90).clamp(base_sigma, 20.0);
    let hard_cut = (field.limit as f32 * 1.85).clamp(base_cut, 38.0);
    compensate_with_gate(
        current, reference, field, width, height, weight, workers, sigma, hard_cut, out,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn compensate_with_gate(
    current: &[u8],
    reference: &[u8],
    field: &MotionField,
    width: usize,
    height: usize,
    weight: f64,
    workers: usize,
    sigma: f32,
    hard_cut: f32,
    out: &mut [u8],
) {
    let weight = weight.clamp(0.0, 1.0) as f32;
    let block = field.block;
    let sub = MOTION_SUB_BLOCK.min(block);
    let parts = (block / sub).max(1);
    let limit = field.limit;
    let sub_limit = (limit + 3.0).min(28.0);
    let static_sub_limit = (limit + 8.0).max(20.0);
    // Smooth per-pixel Gaussian consistency gate: guarantees zero hard 4x4/8x8
    // mosaic block boundaries and zero ghost tracers on dark or bright motion.
    let (motion_sigma, motion_hard_cut): (f32, f32) = (sigma.max(1.0), hard_cut.max(1.0));
    let motion_inv_2sigma2 = 0.5 / (motion_sigma * motion_sigma);
    let (static_sigma, static_hard_cut): (f32, f32) = (28.0, 45.0);
    let static_inv_2sigma2 = 0.5 / (static_sigma * static_sigma);
    let static_weight = (weight * 1.45).min(0.68);
    let bands = if workers != 0 {
        workers.min(field.down.max(1))
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .max(1)
            .min(field.down.max(1))
    };
    let across = field.across;
    let down = field.down;
    let motions: &[Motion] = &field.motion;
    let out_ptr = SyncPtr(out.as_mut_ptr());
    let max_x = width.saturating_sub(1) as i32;
    let max_y = height.saturating_sub(1) as i32;
    let rows_per_band = down.div_ceil(bands.max(1));
    parallel_for(bands.max(1), move |band| {
        let by_start = band * rows_per_band;
        let by_end = (by_start + rows_per_band).min(down);
        // 0 = skip, 1 = motion-gated blend, 2 = static zero-mean noise blend
        let mut used =
            [0u8; (MOTION_MAX_BLOCK / MOTION_SUB_BLOCK) * (MOTION_MAX_BLOCK / MOTION_SUB_BLOCK)];
        for by in by_start..by_end {
            for bx in 0..across {
                let motion = motions[by * across + bx];
                let origin_x = bx * block;
                let origin_y = by * block;
                for slot in 0..parts * parts {
                    used[slot] = if !motion.matched {
                        0
                    } else {
                        let (mad, dc_diff) = sub_residual_and_dc(
                            current,
                            reference,
                            width,
                            height,
                            origin_x + (slot % parts) * sub,
                            origin_y + (slot / parts) * sub,
                            motion.dx,
                            motion.dy,
                            sub,
                        );
                        if motion.dx == 0
                            && motion.dy == 0
                            && dc_diff <= 6.0
                            && mad <= static_sub_limit
                        {
                            2
                        } else if mad <= sub_limit {
                            1
                        } else {
                            0
                        }
                    };
                }
                for row in 0..block {
                    let y = origin_y + row;
                    if y >= height {
                        break;
                    }
                    for column in 0..block {
                        let x = origin_x + column;
                        if x >= width {
                            break;
                        }
                        let index = y * width + x;
                        let value = current[index];
                        let mode = used[(row / sub) * parts + column / sub];
                        let result = if mode != 0 {
                            let mx = (x as i32 + motion.dx).clamp(0, max_x) as usize;
                            let my = (y as i32 + motion.dy).clamp(0, max_y) as usize;
                            let matched = reference[my * width + mx];
                            let diff = (matched as f32 - value as f32).abs();
                            let (hard_cut, inv_2sigma2, base_w) = if mode == 2 {
                                (static_hard_cut, static_inv_2sigma2, static_weight)
                            } else {
                                (motion_hard_cut, motion_inv_2sigma2, weight)
                            };
                            if diff >= hard_cut {
                                value
                            } else {
                                let gate = (-diff * diff * inv_2sigma2).exp();
                                let eff_w = base_w * gate;
                                (value as f32 + (matched as f32 - value as f32) * eff_w)
                                    .round()
                                    .clamp(0.0, 255.0) as u8
                            }
                        } else {
                            value
                        };
                        unsafe {
                            *out_ptr.offset(index) = result;
                        }
                    }
                }
            }
        }
    });
}

/// The middle value of a list of numbers.
fn middle(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mid = values.len() / 2;
    let (_, value, _) = values.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    *value
}

/// Edge-preserving horizontal bilateral 3-tap blur for one row.
///
/// `blend_q` is Q16 fraction of the edge-gated neighborhood average to mix in
/// (0 = untouched, larger = stronger flat-area denoising). Real edges with
/// `|neighbor - center| >= edge_thresh` are preserved untouched so AI
/// super-resolution receives crisp native detail.
#[inline]
unsafe fn blur_horizontal_row(
    src: *const u8,
    width: usize,
    row: usize,
    dst: *mut u8,
    blend_q: i32,
    edge_thresh: i32,
) {
    let rowp = src.add(row * width);
    let last = width - 1;
    let c0 = i32::from(*rowp);
    let r0 = i32::from(*rowp.add(1));
    let wr0 = (edge_thresh - (r0 - c0).abs()).max(0);
    let e0 =
        (2 * edge_thresh * c0 + wr0 * r0 + edge_thresh + wr0 / 2) / (2 * edge_thresh + wr0).max(1);
    *dst = (c0 + (((e0 - c0) * blend_q + 32768) >> 16)).clamp(0, 255) as u8;
    let mut x = 1usize;
    while x < last {
        let c = i32::from(*rowp.add(x));
        let l = i32::from(*rowp.add(x - 1));
        let r = i32::from(*rowp.add(x + 1));
        let wl = (edge_thresh - (l - c).abs()).max(0);
        let wr = (edge_thresh - (r - c).abs()).max(0);
        if wl == 0 && wr == 0 {
            *dst.add(x) = c as u8;
        } else {
            let wc = 2 * edge_thresh;
            let wsum = wc + wl + wr;
            let smoothed = (wl * l + wc * c + wr * r + (wsum >> 1)) / wsum;
            let mixed = c + (((smoothed - c) * blend_q + 32768) >> 16);
            *dst.add(x) = mixed.clamp(0, 255) as u8;
        }
        x += 1;
    }
    let cl = i32::from(*rowp.add(last));
    let ll = i32::from(*rowp.add(last - 1));
    let wl_last = (edge_thresh - (ll - cl).abs()).max(0);
    let el = (2 * edge_thresh * cl + wl_last * ll + edge_thresh + wl_last / 2)
        / (2 * edge_thresh + wl_last).max(1);
    *dst.add(last) = (cl + (((el - cl) * blend_q + 32768) >> 16)).clamp(0, 255) as u8;
}

/// Edge-preserving vertical bilateral 3-tap blur for one row.
#[inline]
unsafe fn blur_vertical_row(
    top: *const u8,
    mid: *const u8,
    bottom: *const u8,
    width: usize,
    dst: *mut u8,
    blend_q: i32,
    edge_thresh: i32,
) {
    let wc = 2 * edge_thresh;
    let mut x = 0usize;
    while x < width {
        let c = i32::from(*mid.add(x));
        let t = i32::from(*top.add(x));
        let b = i32::from(*bottom.add(x));
        let wt = (edge_thresh - (t - c).abs()).max(0);
        let wb = (edge_thresh - (b - c).abs()).max(0);
        if wt == 0 && wb == 0 {
            *dst.add(x) = c as u8;
        } else {
            let wsum = wc + wt + wb;
            let smoothed = (wt * t + wc * c + wb * b + (wsum >> 1)) / wsum;
            let mixed = c + (((smoothed - c) * blend_q + 32768) >> 16);
            *dst.add(x) = mixed.clamp(0, 255) as u8;
        }
        x += 1;
    }
}

/// Blur rows y0..y1 of one plane in a single streaming pass.
///
/// The horizontal pass is kept in a three-row ring, so the vertical pass
/// consumes a row as soon as it is ready and the intermediate plane never
/// touches memory outside the task's cache.
#[allow(clippy::too_many_arguments)]
unsafe fn blur_band(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    y0: usize,
    y1: usize,
    blend_q: i32,
    edge_thresh: i32,
) {
    if y1 <= y0 || width < 3 || height < 3 {
        return;
    }
    let mut ring = vec![0u8; width * 3];
    let rp = ring.as_mut_ptr();
    blur_horizontal_row(
        src,
        width,
        y0.saturating_sub(1),
        rp.add(2 * width),
        blend_q,
        edge_thresh,
    );
    blur_horizontal_row(src, width, y0, rp, blend_q, edge_thresh);
    blur_horizontal_row(
        src,
        width,
        (y0 + 1).min(height - 1),
        rp.add(width),
        blend_q,
        edge_thresh,
    );
    let mut idx = 0usize;
    let mut y = y0;
    while y < y1 {
        let top_slot = (idx + 2) % 3;
        let mid_slot = idx % 3;
        let bot_slot = (idx + 1) % 3;
        blur_vertical_row(
            rp.add(top_slot * width),
            rp.add(mid_slot * width),
            rp.add(bot_slot * width),
            width,
            dst.add(y * width),
            blend_q,
            edge_thresh,
        );
        if y + 1 < y1 {
            let next = (y + 2).min(height - 1);
            blur_horizontal_row(
                src,
                width,
                next,
                rp.add(top_slot * width),
                blend_q,
                edge_thresh,
            );
        }
        idx += 1;
        y += 1;
    }
}

/// Blur the luma and both chroma planes of one picture with a single
/// dispatch over streaming row bands.
fn blur_three_planes(
    luma: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
    luma_strength: f64,
    chroma_strength: f64,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let cw = width / 2;
    let ch = height / 2;
    let mut out_luma = vec![0u8; width * height];
    let mut out_cb = vec![0u8; cw * ch];
    let mut out_cr = vec![0u8; cw * ch];
    // Fixed non-inverted strength mapping: 0.0 => 0% blur, larger strength =>
    // gentler monotonic flat-area smoothing capped safely to preserve detail.
    let blend_l = ((luma_strength / (1.0 + luma_strength)) * 0.65 * 65536.0).round() as i32;
    let blend_c = ((chroma_strength / (1.0 + chroma_strength)) * 0.65 * 65536.0).round() as i32;
    let edge_l = (16.0 + luma_strength * 8.0).round().clamp(14.0, 34.0) as i32;
    let edge_c = (12.0 + chroma_strength * 6.0).round().clamp(10.0, 26.0) as i32;
    const BAND: usize = 16;
    let l_tasks = height.div_ceil(BAND);
    let c_tasks = ch.div_ceil(BAND);
    let total = l_tasks + 2 * c_tasks;
    let lsrc = SyncPtr(luma.as_ptr() as *mut u8);
    let cbsrc = SyncPtr(cb.as_ptr() as *mut u8);
    let crsrc = SyncPtr(cr.as_ptr() as *mut u8);
    let ldst = SyncPtr(out_luma.as_mut_ptr());
    let cbdst = SyncPtr(out_cb.as_mut_ptr());
    let crdst = SyncPtr(out_cr.as_mut_ptr());
    parallel_for(total, move |task| unsafe {
        let (lsrc, cbsrc, crsrc, ldst, cbdst, crdst) = (lsrc, cbsrc, crsrc, ldst, cbdst, crdst);
        if task < l_tasks {
            let y0 = task * BAND;
            let y1 = (y0 + BAND).min(height);
            blur_band(lsrc.0, ldst.0, width, height, y0, y1, blend_l, edge_l);
        } else {
            let t = task - l_tasks;
            let plane = t / c_tasks;
            let band = t % c_tasks;
            let y0 = band * BAND;
            let y1 = (y0 + BAND).min(ch);
            if plane == 0 {
                blur_band(cbsrc.0, cbdst.0, cw, ch, y0, y1, blend_c, edge_c);
            } else {
                blur_band(crsrc.0, crdst.0, cw, ch, y0, y1, blend_c, edge_c);
            }
        }
    });
    (out_luma, out_cb, out_cr)
}

/// Turn the per-block search results of one plane into its motion field.
#[allow(dead_code)]
fn finalize_field(found: &[Found], block: usize, across: usize, down: usize) -> MotionField {
    let mut standings: Vec<f64> = found.iter().map(|entry| entry.standing).collect();
    let noise = middle(&mut standings);
    let mut motions: Vec<Motion> = found
        .iter()
        .map(|entry| {
            if entry.standing - entry.residual > noise {
                Motion {
                    dx: entry.dx,
                    dy: entry.dy,
                    residual: entry.residual,
                    matched: true,
                }
            } else {
                Motion {
                    dx: 0,
                    dy: 0,
                    residual: entry.standing,
                    matched: true,
                }
            }
        })
        .collect();
    let mut residuals: Vec<f64> = motions.iter().map(|motion| motion.residual).collect();
    let limit = (middle(&mut residuals) * 2.0 + 3.0).min(11.0);
    let mut unmatched = 0usize;
    for motion in motions.iter_mut() {
        motion.matched = motion.residual <= limit;
        if !motion.matched {
            unmatched += 1;
        }
    }
    if !motions.is_empty() && unmatched * 100 > motions.len() * 45 {
        for motion in motions.iter_mut() {
            motion.matched = false;
        }
    }
    MotionField {
        block,
        across,
        down,
        motion: motions,
        limit,
    }
}

/// Derive a chroma-plane motion field directly from the luma motion field so
/// chroma never detaches into independent colored glitch blocks on dark frames.
fn scale_motion_field_for_chroma(luma_field: &MotionField, cw: usize, ch: usize) -> MotionField {
    let cblock = (luma_field.block / 2).max(2);
    let ca = cw.div_ceil(cblock);
    let cd = ch.div_ceil(cblock);
    let mut motion = Vec::with_capacity(ca * cd);
    for by in 0..cd {
        let ly = by.min(luma_field.down.saturating_sub(1));
        for bx in 0..ca {
            let lx = bx.min(luma_field.across.saturating_sub(1));
            let lm = luma_field.motion[ly * luma_field.across + lx];
            motion.push(Motion {
                dx: lm.dx / 2,
                dy: lm.dy / 2,
                residual: lm.residual,
                matched: lm.matched,
            });
        }
    }
    MotionField {
        block: cblock,
        across: ca,
        down: cd,
        motion,
        limit: (luma_field.limit * 0.75).min(8.0),
    }
}

/// Measure luma and both chroma planes of one picture against the previous
/// picture in a single dispatch.
#[allow(dead_code, clippy::too_many_arguments)]
fn measure_three_planes(
    luma: &[u8],
    luma_ref: &[u8],
    width: usize,
    height: usize,
    cb: &[u8],
    cb_ref: &[u8],
    cr: &[u8],
    cr_ref: &[u8],
    cw: usize,
    ch: usize,
) -> (MotionField, MotionField, MotionField) {
    let lblock = MOTION_BLOCK.clamp(2, MOTION_MAX_BLOCK);
    let lrange = MOTION_RANGE.clamp(1, 16);
    let cblock = (MOTION_BLOCK / 2).clamp(2, MOTION_MAX_BLOCK);
    let crange = (MOTION_RANGE / 2).clamp(1, 16);
    let la = width.div_ceil(lblock);
    let ld = height.div_ceil(lblock);
    let ca = cw.div_ceil(cblock);
    let cd = ch.div_ceil(cblock);
    let zero = Found {
        dx: 0,
        dy: 0,
        residual: 0.0,
        standing: 0.0,
        standing_dc: 0.0,
    };
    let mut lfound = vec![zero; la * ld];
    let mut ufound = vec![zero; ca * cd];
    let mut vfound = vec![zero; ca * cd];
    let lp = SyncPtr(lfound.as_mut_ptr());
    let up = SyncPtr(ufound.as_mut_ptr());
    let vp = SyncPtr(vfound.as_mut_ptr());
    let total_rows = ld + 2 * cd;
    parallel_for(total_rows, move |task| {
        if task < ld {
            let by = task;
            let mut scratch = MotionScratch::new(lblock);
            for bx in 0..la {
                let entry = search_block(
                    luma,
                    luma_ref,
                    width,
                    height,
                    bx * lblock,
                    by * lblock,
                    lblock,
                    lrange,
                    &mut scratch,
                );
                unsafe {
                    *lp.offset(by * la + bx) = entry;
                }
            }
        } else {
            let t = task - ld;
            let plane = t / cd;
            let by = t % cd;
            let (cur, rf) = if plane == 0 {
                (cb, cb_ref)
            } else {
                (cr, cr_ref)
            };
            let mut scratch = MotionScratch::new(cblock);
            for bx in 0..ca {
                let entry = search_block(
                    cur,
                    rf,
                    cw,
                    ch,
                    bx * cblock,
                    by * cblock,
                    cblock,
                    crange,
                    &mut scratch,
                );
                unsafe {
                    if plane == 0 {
                        *up.offset(by * ca + bx) = entry;
                    } else {
                        *vp.offset(by * ca + bx) = entry;
                    }
                }
            }
        }
    });
    (
        finalize_field(&lfound, lblock, la, ld),
        finalize_field(&ufound, cblock, ca, cd),
        finalize_field(&vfound, cblock, ca, cd),
    )
}

/// The mean absolute difference and absolute mean (DC) shift of one sub-block,
/// reading through raw pointers so the caller can average a plane in place.
#[allow(clippy::too_many_arguments)]
unsafe fn sub_residual_and_dc_ptr(
    current: *const u8,
    reference: *const u8,
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    dx: i32,
    dy: i32,
    size: usize,
) -> (f64, f64) {
    let samples = (size * size) as f64;
    let rx = x as i64 + i64::from(dx);
    let ry = y as i64 + i64::from(dy);
    let span = size as i64;
    if x as i64 + span <= width as i64
        && y as i64 + span <= height as i64
        && rx >= 0
        && ry >= 0
        && rx + span <= width as i64
        && ry + span <= height as i64
    {
        let rx = rx as usize;
        let ry = ry as usize;
        let mut total = 0u32;
        let mut sum_l = 0i32;
        let mut sum_r = 0i32;
        for row in 0..size {
            let lrow = current.add((y + row) * width + x);
            let rrow = reference.add((ry + row) * width + rx);
            for column in 0..size {
                let l = *lrow.add(column);
                let r = *rrow.add(column);
                total += u32::from(l.abs_diff(r));
                sum_l += i32::from(l);
                sum_r += i32::from(r);
            }
        }
        return (
            f64::from(total) / samples,
            f64::from((sum_l - sum_r).abs()) / samples,
        );
    }
    let max_x = width.saturating_sub(1) as i32;
    let max_y = height.saturating_sub(1) as i32;
    let mut total = 0f64;
    let mut sum_l = 0f64;
    let mut sum_r = 0f64;
    for row in 0..size {
        let cy = (y as i32 + row as i32).clamp(0, max_y) as usize;
        let ry = (y as i32 + row as i32 + dy).clamp(0, max_y) as usize;
        for column in 0..size {
            let cx = (x as i32 + column as i32).clamp(0, max_x) as usize;
            let rx2 = (x as i32 + column as i32 + dx).clamp(0, max_x) as usize;
            let l = *current.add(cy * width + cx);
            let r = *reference.add(ry * width + rx2);
            total += f64::from(l.abs_diff(r));
            sum_l += f64::from(l);
            sum_r += f64::from(r);
        }
    }
    (total / samples, (sum_l - sum_r).abs() / samples)
}

/// Average one block row of a plane with the previous picture. The output
/// may be the input itself: every block is read completely before any of its
/// samples are overwritten.
#[allow(clippy::too_many_arguments)]
unsafe fn compensate_row(
    current: *const u8,
    reference: *const u8,
    field: &MotionField,
    width: usize,
    height: usize,
    weight: f32,
    out: *mut u8,
    by: usize,
) {
    let block = field.block;
    let sub = MOTION_SUB_BLOCK.min(block);
    let parts = (block / sub).max(1);
    let static_sub_limit = (field.limit + 8.0).max(20.0);
    let sub_limit = (field.limit + 3.0).min(28.0);
    let (base_sigma, base_cut): (f32, f32) = if weight > 0.55 {
        (14.0, 26.0)
    } else {
        (5.5, 13.0)
    };
    let motion_sigma = (field.limit as f32 * 0.90).clamp(base_sigma, 20.0);
    let motion_hard_cut = (field.limit as f32 * 1.85).clamp(base_cut, 38.0);
    let motion_inv_2sigma2 = 0.5 / (motion_sigma * motion_sigma);
    let (static_sigma, static_hard_cut): (f32, f32) = (28.0, 45.0);
    let static_inv_2sigma2 = 0.5 / (static_sigma * static_sigma);
    let static_weight = (weight * 1.45).min(0.68);
    let across = field.across;
    let motions: &[Motion] = &field.motion;
    let max_x = width.saturating_sub(1) as i32;
    let max_y = height.saturating_sub(1) as i32;
    let mut used =
        [0u8; (MOTION_MAX_BLOCK / MOTION_SUB_BLOCK) * (MOTION_MAX_BLOCK / MOTION_SUB_BLOCK)];
    for bx in 0..across {
        let motion = motions[by * across + bx];
        let origin_x = bx * block;
        let origin_y = by * block;
        for slot in 0..parts * parts {
            used[slot] = if !motion.matched {
                0
            } else {
                let (mad, dc_diff) = sub_residual_and_dc_ptr(
                    current,
                    reference,
                    width,
                    height,
                    origin_x + (slot % parts) * sub,
                    origin_y + (slot / parts) * sub,
                    motion.dx,
                    motion.dy,
                    sub,
                );
                if motion.dx == 0 && motion.dy == 0 && dc_diff <= 6.0 && mad <= static_sub_limit {
                    2
                } else if mad <= sub_limit {
                    1
                } else {
                    0
                }
            };
        }
        for row in 0..block {
            let y = origin_y + row;
            if y >= height {
                break;
            }
            for column in 0..block {
                let x = origin_x + column;
                if x >= width {
                    break;
                }
                let index = y * width + x;
                let value = *current.add(index);
                let mode = used[(row / sub) * parts + column / sub];
                let result = if mode != 0 {
                    let mx = (x as i32 + motion.dx).clamp(0, max_x) as usize;
                    let my = (y as i32 + motion.dy).clamp(0, max_y) as usize;
                    let matched = *reference.add(my * width + mx);
                    let diff = (matched as f32 - value as f32).abs();
                    let (hard_cut, inv_2sigma2, base_w) = if mode == 2 {
                        (static_hard_cut, static_inv_2sigma2, static_weight)
                    } else {
                        (motion_hard_cut, motion_inv_2sigma2, weight)
                    };
                    if diff >= hard_cut {
                        value
                    } else {
                        let gate = (-diff * diff * inv_2sigma2).exp();
                        let eff_w = base_w * gate;
                        (value as f32 + (matched as f32 - value as f32) * eff_w)
                            .round()
                            .clamp(0.0, 255.0) as u8
                    }
                } else {
                    value
                };
                *out.add(index) = result;
            }
        }
    }
}

/// Average luma and both chroma planes with the previous picture in one
/// dispatch, each plane updated in place.
#[allow(clippy::too_many_arguments)]
fn compensate_three_planes(
    luma: &mut [u8],
    luma_ref: &[u8],
    luma_field: &MotionField,
    width: usize,
    height: usize,
    weight: f32,
    cb: &mut [u8],
    cb_ref: &[u8],
    cb_field: &MotionField,
    cw: usize,
    ch: usize,
    cr: &mut [u8],
    cr_ref: &[u8],
    cr_field: &MotionField,
) {
    let ld = luma_field.down;
    let cd = cb_field.down;
    let total_rows = ld + 2 * cd;
    let lptr = SyncPtr(luma.as_mut_ptr());
    let uptr = SyncPtr(cb.as_mut_ptr());
    let vptr = SyncPtr(cr.as_mut_ptr());
    let lref = SyncPtr(luma_ref.as_ptr() as *mut u8);
    let uref = SyncPtr(cb_ref.as_ptr() as *mut u8);
    let vref = SyncPtr(cr_ref.as_ptr() as *mut u8);
    parallel_for(total_rows, move |task| unsafe {
        let (lptr, uptr, vptr, lref, uref, vref) = (lptr, uptr, vptr, lref, uref, vref);
        if task < ld {
            compensate_row(
                lptr.0, lref.0, luma_field, width, height, weight, lptr.0, task,
            );
        } else {
            let t = task - ld;
            let plane = t / cd;
            let by = t % cd;
            if plane == 0 {
                compensate_row(uptr.0, uref.0, cb_field, cw, ch, weight, uptr.0, by);
            } else {
                compensate_row(vptr.0, vref.0, cr_field, cw, ch, weight, vptr.0, by);
            }
        }
    });
}

/// Average one plane with the previous picture in place, in one dispatch.
fn compensate_in_place(
    plane: &mut [u8],
    reference: &[u8],
    field: &MotionField,
    width: usize,
    height: usize,
    weight: f32,
) {
    let ptr = SyncPtr(plane.as_mut_ptr());
    let rf = SyncPtr(reference.as_ptr() as *mut u8);
    parallel_for(field.down, move |by| unsafe {
        let (ptr, rf) = (ptr, rf);
        compensate_row(ptr.0, rf.0, field, width, height, weight, ptr.0, by);
    });
}

/// Take the noise out of the picture.
///
/// The luma plane is smoothed with the pixels around it and then averaged
/// with the previous picture, followed by the motion of every block. Noise
/// that changes from picture to picture is therefore taken out without
/// smearing the detail that stays: a block that moved is averaged with the
/// place it moved from, and a block that did not match is left alone.
///
/// Colour follows the same rule at the size colour is measured at, so the two
/// half size planes are matched on a half size grid.
fn denoise(
    cleanup: &Cleanup,
    out: &mut Cleaned,
    width: usize,
    height: usize,
    state: &mut TemporalState,
) {
    let cw = width / 2;
    let ch = height / 2;
    let mut luma;
    let mut cb;
    let mut cr;
    if cleanup.denoise_luma > 0.0
        && cleanup.denoise_chroma > 0.0
        && width >= 3
        && height >= 3
        && cw >= 3
        && ch >= 3
    {
        let (l, c, v) = blur_three_planes(
            &out.luma,
            &out.cb,
            &out.cr,
            width,
            height,
            cleanup.denoise_luma,
            cleanup.denoise_chroma,
        );
        luma = l;
        cb = c;
        cr = v;
    } else {
        luma = spatial_blur_with_scratch(
            &out.luma,
            width,
            height,
            cleanup.denoise_luma,
            &mut state.blur_scratch,
        );
        cb = spatial_blur_with_scratch(
            &out.cb,
            cw,
            ch,
            cleanup.denoise_chroma,
            &mut state.blur_scratch,
        );
        cr = spatial_blur_with_scratch(
            &out.cr,
            cw,
            ch,
            cleanup.denoise_chroma,
            &mut state.blur_scratch,
        );
    }

    if cleanup.denoise_temporal > 0.0 && !luma.is_empty() && state.luma.len() == luma.len() {
        // Bounded temporal weight: standard film and Grain preset (<=3.6) stay
        // under the strict cinema protection envelope (weight <= 0.59, residual
        // ceiling 11.0, tight Gaussian pixel gate) so dark fast motion on CPU /
        // Fast SOTA / Blu-ray / Grain mode can never stamp mosaic blocks.
        let (weight, limit_cap) = if cleanup.denoise_temporal >= 4.0 {
            (
                (cleanup.denoise_temporal / (1.5 + cleanup.denoise_temporal)).min(0.86),
                18.0,
            )
        } else {
            (
                (cleanup.denoise_temporal / (2.5 + cleanup.denoise_temporal)).min(0.55),
                11.0,
            )
        };
        let luma_field = measure_motion_with_cap(
            &luma,
            &state.luma,
            width,
            height,
            MOTION_BLOCK,
            MOTION_RANGE,
            0,
            limit_cap,
        );
        let chroma_ok = !cb.is_empty()
            && cb.len() == cr.len()
            && cw > 0
            && ch > 0
            && state.chroma.len() == 2 * cb.len();
        if chroma_ok {
            let half = cb.len();
            // Share the luma-driven motion field with chroma so noisy 4:2:0
            // Cb/Cr blocks never pick mismatched MVs and detach color squares.
            let chroma_field = scale_motion_field_for_chroma(&luma_field, cw, ch);
            compensate_three_planes(
                &mut luma,
                &state.luma,
                &luma_field,
                width,
                height,
                weight as f32,
                &mut cb,
                &state.chroma[..half],
                &chroma_field,
                cw,
                ch,
                &mut cr,
                &state.chroma[half..],
                &chroma_field,
            );
        } else {
            compensate_in_place(
                &mut luma,
                &state.luma,
                &luma_field,
                width,
                height,
                weight as f32,
            );
        }
    }
    state.luma.clear();
    state.luma.extend_from_slice(&luma);
    state.chroma.clear();
    state.chroma.extend_from_slice(&cb);
    state.chroma.extend_from_slice(&cr);
    out.luma = luma;
    out.cb = cb;
    out.cr = cr;
}

/// Smooth a plane with the pixels around it.
///
/// The strength decides how much of the smoothed picture is kept. A strength
/// of zero leaves the plane alone.
fn spatial_blur(plane: &[u8], width: usize, height: usize, strength: f64) -> Vec<u8> {
    let mut scratch = Vec::new();
    spatial_blur_with_scratch(plane, width, height, strength, &mut scratch)
}

/// Smooth a plane with the pixels around it, reusing the intermediate buffer
/// the caller keeps between pictures.
fn spatial_blur_with_scratch(
    plane: &[u8],
    width: usize,
    height: usize,
    strength: f64,
    scratch: &mut Vec<u8>,
) -> Vec<u8> {
    if strength <= 0.0 || width < 3 || height < 3 {
        return plane.to_vec();
    }
    let blend_q = ((strength / (1.0 + strength)) * 0.65 * 65536.0).round() as i32;
    let edge_thresh = (16.0 + strength * 8.0).round().clamp(14.0, 34.0) as i32;
    let len = width * height;
    if scratch.len() < len {
        scratch.resize(len, 0);
    }
    let chunk = 4usize;
    let tasks = height.div_ceil(chunk);
    {
        let horizontal = &mut scratch[..len];
        let dst_ptr = SyncPtr(horizontal.as_mut_ptr());
        let src = &plane[..len];
        parallel_for(tasks, move |task| unsafe {
            let y0 = task * chunk;
            let y1 = (y0 + chunk).min(height);
            for y in y0..y1 {
                blur_horizontal_row(
                    src.as_ptr(),
                    width,
                    y,
                    dst_ptr.offset(y * width),
                    blend_q,
                    edge_thresh,
                );
            }
        });
    }
    let mut out = vec![0u8; len];
    {
        let dst_ptr = SyncPtr(out.as_mut_ptr());
        let src: &[u8] = &scratch[..len];
        parallel_for(tasks, move |task| unsafe {
            let y0 = task * chunk;
            let y1 = (y0 + chunk).min(height);
            for y in y0..y1 {
                let top = src.as_ptr().add(y.saturating_sub(1) * width);
                let mid = src.as_ptr().add(y * width);
                let bot = src.as_ptr().add((y + 1).min(height - 1) * width);
                blur_vertical_row(
                    top,
                    mid,
                    bot,
                    width,
                    dst_ptr.offset(y * width),
                    blend_q,
                    edge_thresh,
                );
            }
        });
    }
    out
}

/// Break up the flat gradients that show as bands.
///
/// A long run of pixels that steps down by the same tiny amount is a band,
/// not detail. A small alternating offset is added across the run so the eye
/// stops reading it as a step.
fn deband(out: &mut Cleaned, width: usize, height: usize, strength: f64) {
    let amplitude = (strength * 255.0).round() as i32;
    if amplitude <= 0 {
        return;
    }
    let cw = width / 2;
    let ch = height / 2;
    let l_valid = width >= 2 && height > 0 && out.luma.len() >= width * height;
    let c_valid = cw >= 2 && ch > 0 && out.cb.len() >= cw * ch && out.cr.len() >= cw * ch;
    let c_amp = amplitude / 2;
    if !l_valid && !(c_valid && c_amp > 0) {
        return;
    }
    const ROWS: usize = 8;
    let l_tasks = if l_valid { height.div_ceil(ROWS) } else { 0 };
    let c_tasks = if c_valid && c_amp > 0 {
        ch.div_ceil(ROWS)
    } else {
        0
    };
    let total = l_tasks + 2 * c_tasks;
    if total == 0 {
        return;
    }
    let lp = SyncPtr(out.luma.as_mut_ptr());
    let up = SyncPtr(out.cb.as_mut_ptr());
    let vp = SyncPtr(out.cr.as_mut_ptr());
    parallel_for(total, move |task| unsafe {
        let (lp, up, vp) = (lp, up, vp);
        if task < l_tasks {
            let y0 = task * ROWS;
            let y1 = (y0 + ROWS).min(height);
            for row in y0..y1 {
                let line = std::slice::from_raw_parts_mut(lp.offset(row * width), width);
                deband_row(line, amplitude);
            }
        } else {
            let t = task - l_tasks;
            let plane = t / c_tasks;
            let band = t % c_tasks;
            let y0 = band * ROWS;
            let y1 = (y0 + ROWS).min(ch);
            let ptr = if plane == 0 { &up } else { &vp };
            for row in y0..y1 {
                let line = std::slice::from_raw_parts_mut(ptr.offset(row * cw), cw);
                deband_row(line, c_amp);
            }
        }
    });
    let _ = deband_plane;
}

/// Deband every row of a plane, in row chunks handed to the pool.
fn deband_plane(plane: &mut [u8], width: usize, height: usize, amplitude: i32) {
    if amplitude <= 0 || width < 2 || height == 0 || plane.len() < width * height {
        return;
    }
    let ptr = SyncPtr(plane.as_mut_ptr());
    let chunk = 8usize;
    let tasks = height.div_ceil(chunk);
    parallel_for(tasks, move |task| unsafe {
        let y0 = task * chunk;
        let y1 = (y0 + chunk).min(height);
        for row in y0..y1 {
            let line = std::slice::from_raw_parts_mut(ptr.offset(row * width), width);
            deband_row(line, amplitude);
        }
    });
}

/// Find and soften the bands in one row of a plane.
///
/// A band is a run of at least sixteen pixels whose step never changes and
/// never leaves the range of one level. A flat run is only treated as a band
/// when a step meets it, so a plain area of colour is left alone.
fn deband_row(plane: &mut [u8], amplitude: i32) {
    let width = plane.len();
    let half = (amplitude / 2).max(1);
    let mut x = 0usize;
    while x < width {
        let step = if x + 1 < width {
            i32::from(plane[x + 1]) - i32::from(plane[x])
        } else {
            0
        };
        if !(-1..=1).contains(&step) {
            x += 1;
            continue;
        }
        let mut run = 0usize;
        let mut index = x;
        while index + 1 < width {
            let next = i32::from(plane[index + 1]) - i32::from(plane[index]);
            if next != step {
                break;
            }
            run += 1;
            index += 1;
        }
        let pixels = run + 1;
        let meets_a_step = step != 0
            || (x > 0 && plane[x - 1] != plane[x])
            || (x + pixels < width && plane[x + pixels] != plane[x]);
        if pixels >= 16 && meets_a_step {
            for offset in 0..pixels {
                let at = x + offset;
                let sign = if offset % 2 == 0 { half } else { -half };
                let moved = i32::from(plane[at]) + sign;
                plane[at] = moved.clamp(0, 255) as u8;
            }
        }
        // Every run inside this one has the same step and is no longer, so
        // none of them can be a band either; skip the whole run.
        x += pixels;
    }
}

/// Sharpen the picture where it can be sharpened safely.
///
/// The strength decides how much of the detail that the neighbours do not
/// have is added back. A pixel that already sits against the top or the
/// bottom of the range is left alone, because moving it would only make the
/// edge harder.
/// Contrast-Adaptive Sharpening (CAS) on an 8-bit limited-range luma plane.
/// Sharpens soft details strongly while attenuating high-contrast edges so
/// neural super-resolution outputs stay razor-crisp without ringing halos.
pub fn cas_luma(plane: &mut [u8], width: usize, height: usize, strength: f64) {
    let s = strength.clamp(0.0, 1.0) as f32;
    if s <= 0.0 || width < 3 || height < 3 || plane.len() < width * height {
        return;
    }
    let src = plane[..width * height].to_vec();
    let peak = -1.0f32 / (8.0f32 - 3.0f32 * s);
    let run_rows = |y0: usize, y1: usize, out_ptr: super::compute::SyncPtr<u8>| {
        for y in y0..y1 {
            let base = y * width;
            for x in 1..width - 1 {
                let i = base + x;
                let b = f32::from(src[i - width]);
                let d = f32::from(src[i - 1]);
                let e = f32::from(src[i]);
                let f = f32::from(src[i + 1]);
                let h = f32::from(src[i + width]);
                let mn = b.min(d).min(e).min(f).min(h);
                let mx = b.max(d).max(e).max(f).max(h);
                if mx <= 16.0 {
                    continue;
                }
                let amp = (mn.min(235.0 - mx).max(0.0) / mx).clamp(0.0, 1.0).sqrt();
                let w = amp * peak;
                let denom = 1.0 + 4.0 * w;
                let val = if denom > 1e-4 {
                    (e + w * (b + d + f + h)) / denom
                } else {
                    e
                };
                // SAFETY: row bands [y0..y1) are disjoint across tasks.
                unsafe {
                    *out_ptr.offset(i) = val.round().clamp(16.0, 235.0) as u8;
                }
            }
        }
    };
    let out_ptr = super::compute::SyncPtr(plane.as_mut_ptr());
    if height > 34 {
        let interior = height - 2;
        let band = 16usize;
        let bands = interior.div_ceil(band);
        super::compute::parallel_for(bands, |b| {
            let y0 = 1 + b * band;
            let y1 = (y0 + band).min(height - 1);
            run_rows(y0, y1, out_ptr);
        });
    } else {
        run_rows(1, height - 1, out_ptr);
    }
}

fn sharpen(out: &mut Cleaned, width: usize, height: usize, strength: f64) {
    if strength <= 0.0 || width < 3 || height < 3 {
        return;
    }
    let luma = out.luma.clone();
    let sharpen_row = |row: &mut [u8], y: usize| {
        let base = y * width;
        for x in 1..width - 1 {
            let i = base + x;
            let b = i32::from(luma[i - width - 1]);
            let d = i32::from(luma[i + width - 1]);
            let f = i32::from(luma[i - width + 1]);
            let h = i32::from(luma[i + width + 1]);
            let centre = i32::from(luma[i]);
            let mn = b.min(d).min(f).min(h);
            let mx = b.max(d).max(f).max(h);
            let average = (b + d + f + h + 2) / 4;
            let detail = centre - average;
            if detail == 0 {
                continue;
            }
            // The headroom is the room the pixel has before it runs into the
            // end of the range.
            let limit = if detail > 0 { 255 - mx } else { mn };
            if limit <= 0 {
                continue;
            }
            // A strong edge is left alone, because sharpening it only makes
            // it harsher.
            let spread = mx - mn;
            let scale = (1.0 - f64::from(spread) / 64.0).clamp(0.0, 1.0);
            let delta =
                ((f64::from(detail) * strength * scale).round() as i32).clamp(-limit, limit);
            row[x] = (centre + delta).clamp(0, 255) as u8;
        }
    };
    if width <= 16 || height <= 16 {
        for y in 1..height - 1 {
            let base = y * width;
            sharpen_row(&mut out.luma[base..base + width], y);
        }
    } else {
        let dst = SyncPtr(out.luma.as_mut_ptr());
        let chunk = 16usize;
        let rows = height - 2;
        let tasks = (rows + chunk - 1) / chunk;
        parallel_for(tasks, move |task| {
            let y0 = 1 + task * chunk;
            let y1 = (y0 + chunk).min(height - 1);
            for y in y0..y1 {
                let row = unsafe { std::slice::from_raw_parts_mut(dst.offset(y * width), width) };
                sharpen_row(row, y);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::h264_deblock::{extract_side_data, MbDeblockInfo};
    use super::*;

    fn plane(width: usize, height: usize, value: u8) -> Vec<u8> {
        vec![value; width * height]
    }

    fn picture(width: usize, height: usize) -> Cleaned {
        Cleaned {
            luma: plane(width, height, 100),
            cb: plane(width / 2, height / 2, 128),
            cr: plane(width / 2, height / 2, 128),
        }
    }

    /// Deterministic values in 0..1, so every case is reproducible.
    fn noise(index: u64) -> f64 {
        let mut x = index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 31;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }

    /// One scene: a smooth gradient with vertical bars, and no grain.
    fn scene(width: usize, height: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let u = x as f64 / width as f64;
                let v = y as f64 / height as f64;
                let mut value = 90.0 + 70.0 * u + 30.0 * v;
                if x % 16 < 4 {
                    value += 60.0;
                }
                out.push(value.clamp(0.0, 255.0) as u8);
            }
        }
        out
    }

    /// One picture of a still scene with its own grain, so a sequence of them
    /// has nothing to move but noise.
    fn still(width: usize, height: usize, grain: u64) -> Vec<u8> {
        let base = scene(width, height);
        base.iter()
            .enumerate()
            .map(|(index, value)| {
                let n = (noise(grain + index as u64) - 0.5) * 16.0;
                (*value as f64 + n).round().clamp(0.0, 255.0) as u8
            })
            .collect()
    }

    /// One picture of a flat scene with a bright bar and its own grain.
    fn barred(width: usize, height: usize, bar: usize, grain: u64) -> Vec<u8> {
        let mut out = vec![0u8; width * height];
        for y in 0..height {
            for x in 0..width {
                let mut value = 100.0 + (noise(grain + (y * width + x) as u64) - 0.5) * 16.0;
                if x >= bar && x < bar + 8 {
                    value += 130.0;
                }
                out[y * width + x] = value.clamp(0.0, 255.0) as u8;
            }
        }
        out
    }

    /// Mean absolute deviation of a plane from a reference, in code values.
    fn deviation(plane: &[u8], reference: &[u8]) -> f64 {
        plane
            .iter()
            .zip(reference)
            .map(|(a, b)| (*a as i32 - *b as i32).unsigned_abs() as i64)
            .sum::<i64>() as f64
            / plane.len().max(1) as f64
    }

    /// A clean-up that runs the temporal denoiser and nothing else.
    fn temporal_only() -> Cleanup {
        Cleanup {
            denoise_temporal: 9.0,
            ..Cleanup::default()
        }
    }

    #[test]
    fn a_flat_picture_is_left_alone_by_the_deblocker() {
        let (w, h) = (64, 64);
        let mut out = picture(w, h);
        let before = out.luma.clone();
        deblock_weak(&mut out, w, h, BLOCK_LEVELS[1], None);
        assert_eq!(out.luma, before);
    }

    #[test]
    fn a_block_boundary_step_is_smoothed() {
        let (w, h) = (64, 64);
        let mut out = picture(w, h);
        for row in 0..h {
            for col in 32..w {
                out.luma[row * w + col] = 104;
            }
        }
        deblock_weak(&mut out, w, h, BLOCK_LEVELS[1], None);
        let step = i32::from(out.luma[32]) - i32::from(out.luma[31]);
        assert!(
            step < 4,
            "the step across the boundary should be smaller: {step}"
        );
        assert!(step >= 0, "the step should not be reversed: {step}");
    }

    #[test]
    fn a_real_edge_is_left_alone() {
        let (w, h) = (64, 64);
        let mut out = picture(w, h);
        for row in 0..h {
            for col in 0..32 {
                out.luma[row * w + col] = 30;
            }
            for col in 32..w {
                out.luma[row * w + col] = 220;
            }
        }
        deblock_weak(&mut out, w, h, BLOCK_LEVELS[3], None);
        assert_eq!(out.luma[31], 30);
        assert_eq!(out.luma[32], 220);
    }

    #[test]
    fn the_denoiser_removes_the_noise_that_changes() {
        let (w, h) = (32, 32);
        let mut state = TemporalState::default();
        let cleanup = Cleanup {
            denoise_luma: 1.0,
            denoise_temporal: 4.0,
            ..Cleanup::default()
        };
        let mut first = plane(w, h, 100);
        let mut second = plane(w, h, 100);
        for (i, pixel) in first.iter_mut().enumerate() {
            *pixel = if i % 2 == 0 { 100 } else { 116 };
        }
        for (i, pixel) in second.iter_mut().enumerate() {
            *pixel = if i % 2 == 0 { 116 } else { 100 };
        }
        let chroma = plane(w / 2, h / 2, 128);
        clean(&cleanup, &first, &chroma, &chroma, w, h, &mut state);
        let b = clean(&cleanup, &second, &chroma, &chroma, w, h, &mut state);
        let spread = |plane: &[u8]| {
            plane.iter().map(|&p| i32::from(p)).max().unwrap()
                - plane.iter().map(|&p| i32::from(p)).min().unwrap()
        };
        assert!(
            spread(&b.luma) < spread(&second),
            "the noise should be smaller: {} against {}",
            spread(&b.luma),
            spread(&second)
        );
    }

    #[test]
    fn the_denoiser_carries_the_previous_picture() {
        let (w, h) = (32, 32);
        let mut state = TemporalState::default();
        let cleanup = Cleanup {
            denoise_luma: 1.0,
            denoise_temporal: 4.0,
            ..Cleanup::default()
        };
        let chroma = plane(w / 2, h / 2, 128);
        clean(
            &cleanup,
            &plane(w, h, 100),
            &chroma,
            &chroma,
            w,
            h,
            &mut state,
        );
        assert_eq!(state.luma.len(), w * h);
        assert_eq!(state.chroma.len(), 2 * (w / 2) * (h / 2));
    }

    #[test]
    fn the_sharpener_makes_a_lone_pixel_stronger() {
        let (w, h) = (16, 16);
        let mut out = picture(w, h);
        out.luma[8 * w + 8] = 110;
        sharpen(&mut out, w, h, 0.12);
        assert!(
            out.luma[8 * w + 8] > 110,
            "the pixel should stand out more: {}",
            out.luma[8 * w + 8]
        );
    }

    #[test]
    fn the_sharpener_leaves_the_end_of_the_range_alone() {
        let (w, h) = (16, 16);
        let mut out = picture(w, h);
        for pixel in out.luma.iter_mut() {
            *pixel = 255;
        }
        out.luma[8 * w + 8] = 255;
        sharpen(&mut out, w, h, 0.12);
        assert_eq!(out.luma[8 * w + 8], 255);
    }

    #[test]
    fn the_debander_breaks_up_a_flat_gradient() {
        let (w, h) = (64, 16);
        let mut out = picture(w, h);
        for row in 0..h {
            for col in 0..w {
                out.luma[row * w + col] = (100 + col / 16) as u8;
            }
        }
        deband(&mut out, w, h, 0.008);
        let first = out.luma[0];
        let second = out.luma[1];
        assert_ne!(first, second, "the flat run should have been broken up");
    }

    #[test]
    fn the_debander_leaves_a_plain_area_alone() {
        let (w, h) = (64, 16);
        let mut out = picture(w, h);
        deband(&mut out, w, h, 0.008);
        assert!(out.luma.iter().all(|&p| p == 100));
    }

    #[test]
    fn the_clean_up_of_a_flat_picture_changes_nothing() {
        let (w, h) = (32, 32);
        let cleanup = Cleanup::default();
        assert!(cleanup.is_empty());
        let mut state = TemporalState::default();
        let out = clean(
            &cleanup,
            &plane(w, h, 100),
            &plane(w / 2, h / 2, 128),
            &plane(w / 2, h / 2, 128),
            w,
            h,
            &mut state,
        );
        assert!(out.luma.iter().all(|&p| p == 100));
    }

    #[test]
    fn grain_that_changes_between_pictures_averages_out() {
        let (w, h) = (64, 32);
        let cleanup = temporal_only();
        let chroma = plane(w / 2, h / 2, 128);
        let mut state = TemporalState::default();
        let mut last = Vec::new();
        // The first picture has nothing to average against, so it carries its
        // grain into the average; enough later pictures are needed to wash it
        // out before the settled grain can be measured.
        for index in 0..20u64 {
            last = clean(
                &cleanup,
                &still(w, h, index * 7919 + 13),
                &chroma,
                &chroma,
                w,
                h,
                &mut state,
            )
            .luma;
        }
        let scene = scene(w, h);
        let recorded = deviation(&still(w, h, 4242), &scene);
        let settled = deviation(&last, &scene);
        assert!(
            settled < recorded * 0.45,
            "grain that changes from picture to picture must average out, {recorded} down to {settled}"
        );
        // And what falls is grain, not picture: the settled picture sits
        // closer to the scene than the recorded one does.
        assert!(
            deviation(&scene, &last) < deviation(&scene, &still(w, h, 4242)),
            "the denoiser must move the picture towards the scene, not away"
        );
    }

    #[test]
    fn a_moving_edge_is_never_averaged_with_the_place_it_came_from() {
        let (w, h) = (64, 32);
        let cleanup = temporal_only();
        let chroma = plane(w / 2, h / 2, 128);
        let mut state = TemporalState::default();
        // The bar moves twelve samples between the two pictures, which is past
        // the end of the search, so the blocks that hold it do not match.
        let first = barred(w, h, 9, 101);
        let second = barred(w, h, 21, 202);
        clean(&cleanup, &first, &chroma, &chroma, w, h, &mut state);
        let out = clean(&cleanup, &second, &chroma, &chroma, w, h, &mut state).luma;

        // Averaging those blocks with the place the bar came from would have
        // pulled the old position back up towards the bar. A blend of the two
        // pictures would have left it near the bar instead of near the
        // background.
        for y in 0..h {
            for x in 9..17 {
                assert!(
                    out[y * w + x] < 150,
                    "the bar of the first picture must not come back at {x},{y}: {}",
                    out[y * w + x]
                );
            }
        }
        // The bar of the second picture keeps the step it arrived with.
        for y in 0..h {
            let recorded = i32::from(second[y * w + 21]) - i32::from(second[y * w + 20]);
            let kept = i32::from(out[y * w + 21]) - i32::from(out[y * w + 20]);
            assert!(
                kept.unsigned_abs() >= recorded.unsigned_abs(),
                "the leading edge at row {y} must not be softened, {} to {kept}",
                recorded
            );
        }
        // The blocks that did not match are left out, and the background
        // around them is still denoised, which is what tells a rejection apart
        // from a denoiser that did nothing at all.
        let background = |plane: &[u8]| {
            (0..h)
                .flat_map(|y| (32..64).map(move |x| plane[y * w + x]))
                .map(|v| (i32::from(v) - 100).unsigned_abs() as i64)
                .sum::<i64>() as f64
                / (h * 32) as f64
        };
        assert!(
            background(&out) < background(&second),
            "the background must still be denoised, {} down to {}",
            background(&second),
            background(&out)
        );
    }

    #[test]
    fn a_tracked_edge_keeps_its_step_while_its_grain_falls() {
        let (w, h) = (64, 32);
        let cleanup = temporal_only();
        let chroma = plane(w / 2, h / 2, 128);
        let mut state = TemporalState::default();
        // The same bar four samples over, which is inside the search, so the
        // block is followed rather than rejected.
        let first = barred(w, h, 9, 303);
        let second = barred(w, h, 13, 404);
        clean(&cleanup, &first, &chroma, &chroma, w, h, &mut state);
        let out = clean(&cleanup, &second, &chroma, &chroma, w, h, &mut state).luma;

        // The step the bar was built with is the measure, not the step the
        // noisy picture happens to show: averaging the grain away brings the
        // step closer to the one it was built with, and softening or ghosting
        // the edge would take it away from it.
        for y in 0..h {
            let kept = i32::from(out[y * w + 13]) - i32::from(out[y * w + 12]);
            assert!(
                kept >= 100,
                "the tracked edge at row {y} must keep its contrast, only {kept}"
            );
            let trailing = i32::from(out[y * w + 21]) - i32::from(out[y * w + 20]);
            assert!(
                trailing <= -100,
                "the tracked edge at row {y} must keep its contrast, only {trailing}"
            );
        }
        // Following the motion is what lets the grain fall on a picture that
        // moves: the average is taken across the match, not across the place.
        let background = |plane: &[u8]| {
            (0..h)
                .flat_map(|y| (40..64).map(move |x| plane[y * w + x]))
                .map(|v| (i32::from(v) - 100).unsigned_abs() as i64)
                .sum::<i64>() as f64
                / (h * 24) as f64
        };
        assert!(
            background(&out) < background(&second),
            "a tracked picture must still lose its grain, {} down to {}",
            background(&second),
            background(&out)
        );
    }

    #[test]
    fn the_search_finds_a_known_shift() {
        let (w, h): (usize, usize) = (64, 32);
        let reference: Vec<u8> = (0..w * h)
            .map(|index| {
                let row = index / w;
                ((index as i64 * 37 + row as i64 * 91) % 251) as u8
            })
            .collect();
        // The same picture moved three samples right and two up.
        let (dx, dy) = (3i32, -2i32);
        let current: Vec<u8> = (0..w * h)
            .map(|index| {
                let (x, y) = ((index % w) as i32, (index / w) as i32);
                let source_y = (y - dy).clamp(0, h as i32 - 1) as usize;
                let source_x = (x - dx).clamp(0, w as i32 - 1) as usize;
                reference[source_y * w + source_x]
            })
            .collect();
        let field = measure_motion(&current, &reference, w, h, MOTION_BLOCK, MOTION_RANGE);
        // The blocks that reach past the edge read the edge twice, so only the
        // ones well inside the picture are held to the exact answer.
        for by in 2..field.down - 2 {
            for bx in 2..field.across - 2 {
                let motion = field.motion[by * field.across + bx];
                assert_eq!(
                    (motion.dx, motion.dy),
                    (dx, dy),
                    "block {bx},{by} must be followed to its match"
                );
                assert_eq!(motion.residual, 0.0, "block {bx},{by} must match exactly");
                assert!(motion.matched, "block {bx},{by} must be averaged");
            }
        }
    }

    #[test]
    fn a_block_that_did_not_match_is_marked_and_left_alone() {
        let (w, h) = (64, 32);
        // A texture that no shift of itself can imitate, with one band covered
        // over by a flat picture. The content underneath the band is gone, so
        // the blocks that hold it have nothing to match against.
        let texture = |x: usize, y: usize| ((x * 37 + y * 91 + (x * y) % 13) % 251) as u8;
        let reference: Vec<u8> = (0..h)
            .flat_map(|y| (0..w).map(move |x| texture(x, y)))
            .collect();
        let mut current = reference.clone();
        for y in 0..h {
            for x in 24..40 {
                current[y * w + x] = 128;
            }
        }
        let field = measure_motion(&current, &reference, w, h, MOTION_BLOCK, MOTION_RANGE);
        let mut compensated = current.clone();
        compensate_with_workers(&current, &reference, &field, w, h, 1.0, 0, &mut compensated);

        let mut left_out = 0;
        for by in 0..field.down {
            for bx in 0..field.across {
                let motion = field.motion[by * field.across + bx];
                // The band covers the fourth and fifth block columns, and the
                // rest of the picture is untouched, so the untouched majority
                // is what the picture measures its own noise against.
                let covered = bx == 3 || bx == 4;
                for row in 0..MOTION_BLOCK {
                    for column in 0..MOTION_BLOCK {
                        let x = bx * MOTION_BLOCK + column;
                        let y = by * MOTION_BLOCK + row;
                        if x >= w || y >= h {
                            continue;
                        }
                        if covered {
                            assert!(
                                !motion.matched,
                                "block {bx},{by} holds covered content and must be left out"
                            );
                            assert_eq!(
                                compensated[y * w + x],
                                current[y * w + x],
                                "block {bx},{by} must keep what it arrived with"
                            );
                        } else {
                            assert!(
                                motion.matched,
                                "block {bx},{by} is untouched and must be averaged"
                            );
                        }
                    }
                }
                if covered {
                    left_out += 1;
                }
            }
        }
        assert_eq!(left_out, 8, "two block columns of four must be left out");
    }

    #[test]
    fn the_transform_cost_separates_two_matches_of_one_size() {
        let (w, h) = (8, 8);
        let current = plane(w, h, 128);
        // Both references differ from the picture by forty code values on
        // every sample, so both cost the same under the plain difference.
        let mut shifted = current.clone();
        let mut checkerboard = current.clone();
        for y in 0..h {
            for x in 0..w {
                shifted[y * w + x] = 168;
                checkerboard[y * w + x] = if (x + y) % 2 == 0 { 168 } else { 88 };
            }
        }
        let sad = |second: &[u8]| block_sad(&current, second, w, h, 0, 0, 0, 0, 8);
        let satd = |second: &[u8]| {
            block_satd(
                &current,
                second,
                w,
                h,
                0,
                0,
                0,
                0,
                8,
                &mut vec![0i32; 64],
                &mut vec![0i32; 8],
            )
        };
        assert_eq!(sad(&shifted), sad(&checkerboard));
        // A difference that is one plain level sits entirely in the direct
        // current term and costs nothing; one that changes the detail is what
        // the transform cost is there to see.
        assert_eq!(satd(&shifted), 0);
        assert!(
            satd(&checkerboard) > 0,
            "a difference in the detail must cost something"
        );
        assert_eq!(satd(&current), 0, "an identical block must cost nothing");
        assert_eq!(
            block_sad(&current, &current, w, h, 0, 0, 0, 0, 8),
            0,
            "an identical block must cost nothing"
        );
    }

    #[test]
    fn the_hadamard_transform_keeps_a_flat_input_at_its_direct_current() {
        let mut values = vec![1i32; 8];
        hadamard(&mut values);
        assert_eq!(values[0], 8);
        assert!(values[1..].iter().all(|&value| value == 0));
        let mut short = vec![1i32; 4];
        hadamard(&mut short);
        assert_eq!(short[0], 4);
        assert!(short[1..].iter().all(|&value| value == 0));
    }

    #[test]
    fn the_texture_settings_pick_the_strengths() {
        let grain = Cleanup::from_settings("grain", 2);
        assert_eq!(grain.block, 2);
        assert!(grain.denoise_luma > 1.25);
        assert_eq!(grain.sharpen, 0.0);
        let balanced = Cleanup::from_settings("balanced", 0);
        assert_eq!(balanced.block, 0);
        assert_eq!(balanced.denoise_luma, 1.25);
        assert_eq!(balanced.sharpen, 0.12);
    }

    #[test]
    fn the_side_data_strength_follows_the_quantizer_map() {
        let blocks = vec![
            MbDeblockInfo {
                is_intra: false,
                qp: 20,
                ..MbDeblockInfo::default()
            },
            MbDeblockInfo {
                is_intra: false,
                qp: 30,
                ..MbDeblockInfo::default()
            },
            MbDeblockInfo {
                is_intra: false,
                qp: 40,
                ..MbDeblockInfo::default()
            },
            MbDeblockInfo {
                is_intra: false,
                qp: 30,
                ..MbDeblockInfo::default()
            },
        ];
        let side = extract_side_data(32, 32, 16, 16, &blocks);
        let map = strength_map(&side);
        // The median quantizer of the picture is 30, so the coarsely coded
        // block takes the strongest deblocker of the three and the finely
        // coded block the weakest, and every strength stays inside the
        // bounds.
        let fine = map.block_scale(0, 0);
        let median = map.block_scale(1, 0);
        let coarse = map.block_scale(0, 1);
        assert!(
            fine < median,
            "a finely coded block must take a weaker deblocker"
        );
        assert!(
            median < coarse,
            "a coarsely coded block must take a stronger deblocker"
        );
        assert!((STRENGTH_FLOOR..=STRENGTH_CEILING).contains(&fine));
        assert!((STRENGTH_FLOOR..=STRENGTH_CEILING).contains(&coarse));
    }

    #[test]
    fn the_motion_of_a_block_attenuates_its_strength() {
        let still = MbDeblockInfo {
            is_intra: false,
            qp: 30,
            ..MbDeblockInfo::default()
        };
        let moving = MbDeblockInfo {
            is_intra: false,
            qp: 30,
            mv_l0: (24, 0),
            ..MbDeblockInfo::default()
        };
        let far = MbDeblockInfo {
            is_intra: false,
            qp: 30,
            mv_l0: (200, 200),
            ..MbDeblockInfo::default()
        };
        let side = extract_side_data(48, 16, 16, 16, &[still, moving, far]);
        let map = strength_map(&side);
        // All three blocks carry the same quantizer, so the quantizer map
        // gives them the same strength; the one that moves takes a weaker
        // deblocker, and the attenuation reaches the floor and no further.
        let base = map.block_scale(0, 0);
        let moved = map.block_scale(1, 0);
        let far_moved = map.block_scale(2, 0);
        assert!(moved < base, "a moving block must take a weaker deblocker");
        assert!(
            moved > STRENGTH_FLOOR,
            "six samples of motion must not reach the floor"
        );
        assert_eq!(
            far_moved, STRENGTH_FLOOR,
            "the attenuation must stop at the floor"
        );
        // An intra block carries no motion to smear, so its strength follows
        // the quantizer map alone even when a stale vector sits in the field.
        let intra = MbDeblockInfo {
            is_intra: true,
            qp: 30,
            mv_l0: (24, 0),
            ..MbDeblockInfo::default()
        };
        let side = extract_side_data(32, 16, 16, 16, &[still, intra]);
        let map = strength_map(&side);
        assert_eq!(map.block_scale(1, 0), map.block_scale(0, 0));
    }

    #[test]
    fn the_modulated_deblock_is_stronger_where_the_quantizer_is_coarse() {
        let (w, h) = (64, 64);
        // A picture with a four-code-value step at every sixteen samples,
        // the blocking the deblocker exists to take out.
        let mut luma = plane(w, h, 100);
        for row in 0..h {
            for col in 0..w {
                luma[row * w + col] = if col % 16 < 8 { 100 } else { 104 };
            }
        }
        let chroma = plane(w / 2, h / 2, 128);
        // The quantizer map makes the first column of blocks finely coded,
        // the middle columns median and the last column coarsely coded.
        let mut blocks = Vec::new();
        for _by in 0..4 {
            for bx in 0..4 {
                let qp = match bx {
                    0 => 20,
                    1 | 2 => 35,
                    _ => 50,
                };
                blocks.push(MbDeblockInfo {
                    is_intra: false,
                    qp,
                    ..MbDeblockInfo::default()
                });
            }
        }
        let side = extract_side_data(w, h, 16, 16, &blocks);
        let cleanup = Cleanup {
            block: 2,
            ..Cleanup::default()
        };
        let mut state = TemporalState::default();
        let out = clean_with_side_data(
            &cleanup,
            &luma,
            &chroma,
            &chroma,
            w,
            h,
            &mut state,
            Some(&side),
        );

        // The step inside the finely coded block is left alone: its weakened
        // deblocker no longer reaches it.
        assert_eq!(out.luma[7], 100);
        assert_eq!(out.luma[8], 104);
        // The step inside the coarsely coded block is taken out.
        assert_eq!(i32::from(out.luma[55]) - i32::from(out.luma[56]), 0);
        // Without the side data the finely coded block is filtered too.
        let mut plain_state = TemporalState::default();
        let plain = clean_with_side_data(
            &cleanup,
            &luma,
            &chroma,
            &chroma,
            w,
            h,
            &mut plain_state,
            None,
        );
        assert_eq!(plain.luma[7], 102);
        assert_eq!(plain.luma[8], 102);
    }

    #[test]
    fn the_clean_without_side_data_is_the_clean_that_was() {
        let (w, h) = (64, 32);
        let cleanup = Cleanup {
            block: 2,
            denoise_luma: 1.0,
            denoise_temporal: 2.0,
            deband: 0.006,
            sharpen: 0.12,
            ..Cleanup::default()
        };
        let luma = still(w, h, 7);
        let chroma = plane(w / 2, h / 2, 128);
        let mut plain_state = TemporalState::default();
        let mut none_state = TemporalState::default();
        let plain = clean(&cleanup, &luma, &chroma, &chroma, w, h, &mut plain_state);
        let with_none = clean_with_side_data(
            &cleanup,
            &luma,
            &chroma,
            &chroma,
            w,
            h,
            &mut none_state,
            None,
        );
        assert_eq!(plain.luma, with_none.luma);
        assert_eq!(plain.cb, with_none.cb);
        assert_eq!(plain.cr, with_none.cr);
    }

    #[test]
    fn fast_dark_motion_produces_zero_block_tracers_and_preserves_edges() {
        let (w, h) = (96usize, 64usize);
        let cleanup = Cleanup {
            block: 0,
            denoise_luma: 0.8,
            denoise_chroma: 1.0,
            denoise_temporal: 2.0,
            deband: 0.006,
            sharpen: 0.0,
        };
        // Frame 0: dark left half + bright stone wall (115) on right half.
        let mut f0 = vec![20u8; w * h];
        let mut f1 = vec![20u8; w * h];
        let mut cb0 = vec![128u8; (w / 2) * (h / 2)];
        let mut cr0 = vec![128u8; (w / 2) * (h / 2)];
        let mut cb1 = vec![128u8; (w / 2) * (h / 2)];
        let mut cr1 = vec![128u8; (w / 2) * (h / 2)];
        for y in 0..h {
            for x in 0..w {
                if x < 48 {
                    f0[y * w + x] = 115;
                }
                // Fast whip-pan moves the dark armor 22 px across the wall.
                if x < 26 {
                    f1[y * w + x] = 115;
                } else if x < 72 {
                    f1[y * w + x] = 24;
                } else {
                    f1[y * w + x] = 95;
                }
            }
        }
        for i in 0..cb0.len() {
            cb0[i] = 152;
            cr0[i] = 118;
            cb1[i] = 128;
            cr1[i] = 128;
        }
        let mut state = TemporalState::default();
        let _ = clean(&cleanup, &f0, &cb0, &cr0, w, h, &mut state);
        let out = clean(&cleanup, &f1, &cb1, &cr1, w, h, &mut state);
        // Dark armor region (x = 30..68) must never receive bright wall blocks!
        for y in 4..h - 4 {
            for x in 30..68 {
                let v = out.luma[y * w + x];
                assert!(
                    v <= 30,
                    "ghost wall block leaked into dark armor at ({x},{y}): got {v}"
                );
            }
        }
        // Spatial blur strength must be monotonic (not inverted!) and keep sharp edges.
        let mut edge = vec![20u8; w * h];
        for y in 0..h {
            for x in 48..w {
                edge[y * w + x] = 140;
            }
        }
        let light = spatial_blur(&edge, w, h, 0.4);
        assert_eq!(light[10 * w + 47], 20, "sharp edge left side must not blur");
        assert_eq!(
            light[10 * w + 48],
            140,
            "sharp edge right side must not blur"
        );

        // Grain preset (denoise_temporal = 3.6) must also keep strict dark-scene protection.
        let grain_cleanup = Cleanup {
            block: 0,
            denoise_luma: 2.2,
            denoise_chroma: 1.9,
            denoise_temporal: 3.6,
            deband: 0.008,
            sharpen: 0.0,
        };
        let mut grain_state = TemporalState::default();
        let _ = clean(&grain_cleanup, &f0, &cb0, &cr0, w, h, &mut grain_state);
        let grain_out = clean(&grain_cleanup, &f1, &cb1, &cr1, w, h, &mut grain_state);
        for y in 4..h - 4 {
            for x in 30..68 {
                let v = grain_out.luma[y * w + x];
                assert!(
                    v <= 30,
                    "grain preset leaked ghost wall block into dark armor at ({x},{y}): got {v}"
                );
            }
        }
    }
}
