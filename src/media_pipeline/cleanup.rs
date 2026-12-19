//! Picture clean-up applied to the decoded frames before they are encoded.
//!
//! These are the owned equivalents of the filters the encoder used to ask an
//! external program for: a weak deblocker at the 8x8 boundaries of the source
//! picture, a denoiser that looks at the neighbouring picture as well as the
//! current one, a debander that breaks up flat gradients, and a contrast
//! adaptive sharpener. They work on plain YUV 4:2:0 planes, so they can run
//! on the pictures straight out of the decoder.
//!
//! Every threshold is a fraction of the full sample range, so a setting of
//! zero leaves the picture untouched.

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
    if cleanup.is_empty() {
        return Cleaned::from_planes(luma, cb, cr);
    }
    let mut out = Cleaned::from_planes(luma, cb, cr);
    if cleanup.block > 0 {
        deblock_weak(&mut out, width, height, BLOCK_LEVELS[cleanup.block]);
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
fn deblock_weak(out: &mut Cleaned, width: usize, height: usize, level: (f64, f64, f64, f64)) {
    let (alpha_f, beta_f, gamma_f, delta_f) = level;
    let alpha = (alpha_f * 255.0).round() as i32;
    let beta = (beta_f * 255.0).round() as i32;
    let gamma = (gamma_f * 255.0).round() as i32;
    let delta = (delta_f * 255.0).round() as i32;
    if alpha <= 0 {
        return;
    }
    let chroma_alpha = alpha / 2;
    let chroma_beta = beta / 2;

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
        deblock_weak(&mut picture, width, height, level);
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
fn chroma_at(out: &Cleaned, plane: usize, index: usize) -> u8 {    if plane == 0 {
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

/// Take the noise out of the picture.
///
/// The luma plane is smoothed with the pixels around it and then blended
/// with the same place in the previous picture, so noise that changes from
/// picture to picture is taken out without smearing the detail that stays.
fn denoise(
    cleanup: &Cleanup,
    out: &mut Cleaned,
    width: usize,
    height: usize,
    state: &mut TemporalState,
) {
    let mut luma = spatial_blur(&out.luma, width, height, cleanup.denoise_luma);
    let cw = width / 2;
    let ch = height / 2;
    let mut cb = spatial_blur(&out.cb, cw, ch, cleanup.denoise_chroma);
    let mut cr = spatial_blur(&out.cr, cw, ch, cleanup.denoise_chroma);

    if cleanup.denoise_temporal > 0.0 && state.luma.len() == luma.len() {
        let weight = (cleanup.denoise_temporal / (1.0 + cleanup.denoise_temporal)) as f32;
        for (current, previous) in luma.iter_mut().zip(state.luma.iter()) {
            *current =
                ((*current as f32 * (1.0 - weight)) + (*previous as f32 * weight)).round() as u8;
        }
        let half = cb.len();
        for (current, previous) in cb.iter_mut().zip(state.chroma.iter()) {
            *current =
                ((*current as f32 * (1.0 - weight)) + (*previous as f32 * weight)).round() as u8;
        }
        for (current, previous) in cr.iter_mut().zip(state.chroma[half..].iter()) {
            *current =
                ((*current as f32 * (1.0 - weight)) + (*previous as f32 * weight)).round() as u8;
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
    if strength <= 0.0 || width < 3 || height < 3 {
        return plane.to_vec();
    }
    let keep = (1.0 / (1.0 + strength)) as f32;
    let mut out = plane.to_vec();
    let mut row = vec![0u8; width];
    for y in 0..height {
        for x in 0..width {
            let left = if x == 0 { 0 } else { x - 1 };
            let right = if x + 1 >= width { width - 1 } else { x + 1 };
            let value = (f32::from(plane[y * width + left])
                + 2.0 * f32::from(plane[y * width + x])
                + f32::from(plane[y * width + right]))
                / 4.0;
            row[x] = (value * keep + f32::from(plane[y * width + x]) * (1.0 - keep)).round() as u8;
        }
        out[y * width..(y + 1) * width].copy_from_slice(&row);
    }
    // The same smoothing down the columns.
    let mut column = vec![0u8; height];
    let mut smoothed = out.clone();
    for x in 0..width {
        for y in 0..height {
            let top = if y == 0 { 0 } else { y - 1 };
            let bottom = if y + 1 >= height { height - 1 } else { y + 1 };
            let value = (f32::from(out[top * width + x])
                + 2.0 * f32::from(out[y * width + x])
                + f32::from(out[bottom * width + x]))
                / 4.0;
            column[y] = (value * keep + f32::from(out[y * width + x]) * (1.0 - keep)).round() as u8;
        }
        for y in 0..height {
            smoothed[y * width + x] = column[y];
        }
    }
    smoothed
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
    for row in 0..height {
        deband_row(&mut out.luma, row * width, width, amplitude);
    }
    let cw = width / 2;
    let ch = height / 2;
    for row in 0..ch {
        deband_row(&mut out.cb, row * cw, cw, amplitude / 2);
        deband_row(&mut out.cr, row * cw, cw, amplitude / 2);
    }
}

/// Find and soften the bands in one row of a plane.
///
/// A band is a run of at least sixteen pixels whose step never changes and
/// never leaves the range of one level. A flat run is only treated as a band
/// when a step meets it, so a plain area of colour is left alone.
fn deband_row(plane: &mut [u8], start: usize, width: usize, amplitude: i32) {
    let half = (amplitude / 2).max(1);
    let mut x = 0usize;
    while x < width {
        let step = if x + 1 < width {
            i32::from(plane[start + x + 1]) - i32::from(plane[start + x])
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
            let next = i32::from(plane[start + index + 1]) - i32::from(plane[start + index]);
            if next != step {
                break;
            }
            run += 1;
            index += 1;
        }
        let pixels = run + 1;
        let meets_a_step = step != 0
            || (x > 0 && i32::from(plane[start + x - 1]) != i32::from(plane[start + x]))
            || (x + pixels < width
                && i32::from(plane[start + x + pixels]) != i32::from(plane[start + x]));
        if pixels >= 16 && meets_a_step {
            for offset in 0..pixels {
                let at = start + x + offset;
                let sign = if offset % 2 == 0 { half } else { -half };
                let moved = i32::from(plane[at]) + sign;
                plane[at] = moved.clamp(0, 255) as u8;
            }
            x += pixels;
        } else {
            x += 1;
        }
    }
}

/// Sharpen the picture where it can be sharpened safely.
///
/// The strength decides how much of the detail that the neighbours do not
/// have is added back. A pixel that already sits against the top or the
/// bottom of the range is left alone, because moving it would only make the
/// edge harder.
fn sharpen(out: &mut Cleaned, width: usize, height: usize, strength: f64) {
    if strength <= 0.0 || width < 3 || height < 3 {
        return;
    }
    let luma = out.luma.clone();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let i = y * width + x;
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
            let delta = ((f64::from(detail) * strength * scale).round() as i32).clamp(-limit, limit);
            out.luma[i] = (centre + delta).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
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

    #[test]
    fn a_flat_picture_is_left_alone_by_the_deblocker() {
        let (w, h) = (64, 64);
        let mut out = picture(w, h);
        let before = out.luma.clone();
        deblock_weak(&mut out, w, h, BLOCK_LEVELS[1]);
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
        deblock_weak(&mut out, w, h, BLOCK_LEVELS[1]);
        let step = i32::from(out.luma[32]) - i32::from(out.luma[31]);
        assert!(step < 4, "the step across the boundary should be smaller: {step}");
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
        deblock_weak(&mut out, w, h, BLOCK_LEVELS[3]);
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
        clean(&cleanup, &plane(w, h, 100), &chroma, &chroma, w, h, &mut state);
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
}
