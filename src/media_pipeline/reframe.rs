//! Owned reframe helpers for the picture pipeline.
//!
//! The reframe changes the shape of a picture without ever stretching it and
//! without ever leaving a black bar behind. The engine that decides what part
//! of each picture is kept lives beside the engine; this module holds the
//! decisions it makes and the work the pipeline does to carry them out.
//!
//! Two decisions are possible. A cut takes a part out of the picture and the
//! pipeline scales that part to the shape the delivery is written at. A fill
//! keeps the whole picture, fits it inside the shape and fills the rest of
//! the shape with a blurred copy of the picture.

use super::scale::{Resampler, Scratch};

type R<T> = Result<T, String>;

/// What the reframe engine decided to do with one picture.
///
/// The engine is given each decoded picture and answers with the part of it
/// the delivery keeps. The picture is never stretched and the delivery never
/// carries a black bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReframePlan {
    /// Keep the picture whole.
    Keep,
    /// Keep this part of the picture and scale it to the written shape.
    Crop {
        /// Where the kept part starts, in pixels from the left.
        x: usize,
        /// Where the kept part starts, in pixels from the top.
        y: usize,
        /// The width of the kept part, in pixels.
        width: usize,
        /// The height of the kept part, in pixels.
        height: usize,
    },
    /// Keep the picture whole, fit it inside the written shape, and fill the
    /// rest of the shape with a blurred copy of the picture.
    Filled,
    /// Keep the picture whole, fit it inside the written shape, and fill the
    /// rest of the shape with a blurred copy of the picture using a chosen
    /// blur radius (0 selects the automatic frame-scaled radius).
    FilledWithRadius {
        /// Blur kernel radius in luma pixels, or zero for automatic sizing.
        radius: usize,
    },
}

/// The engine that decides what part of each picture is kept.
///
/// The engine is given the three planes of a picture at the size of the
/// source and answers with the part of the picture the delivery keeps.
pub type ReframeHook = Box<dyn FnMut(&[u8], &[u8], &[u8], usize, usize) -> R<ReframePlan>>;

/// Cut the given part out of the three planes of a picture.
///
/// The cut has to start on an even pixel and carry even sides, so the colour
/// planes fall on the same pixels they fell on in the whole picture.
pub fn crop_yuv420(
    luma: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    crop_width: usize,
    crop_height: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if crop_width < 2 || crop_height < 2 {
        return Err("The kept part of a picture needs a width and a height".into());
    }
    if crop_width % 2 != 0 || crop_height % 2 != 0 {
        return Err("The kept part of a picture needs even sides".into());
    }
    if x % 2 != 0 || y % 2 != 0 {
        return Err("The kept part of a picture needs to start on an even pixel".into());
    }
    if x + crop_width > width || y + crop_height > height {
        return Err("The kept part of a picture lies outside it".into());
    }
    let mut out_luma = vec![0u8; crop_width * crop_height];
    for row in 0..crop_height {
        let from = (y + row) * width + x;
        out_luma[row * crop_width..(row + 1) * crop_width]
            .copy_from_slice(&luma[from..from + crop_width]);
    }
    let chroma_width = width / 2;
    let mut out_cb = vec![128u8; crop_width / 2 * crop_height / 2];
    let mut out_cr = vec![128u8; crop_width / 2 * crop_height / 2];
    for row in 0..crop_height / 2 {
        let from = (y / 2 + row) * chroma_width + x / 2;
        out_cb[row * crop_width / 2..(row + 1) * crop_width / 2]
            .copy_from_slice(&cb[from..from + crop_width / 2]);
        out_cr[row * crop_width / 2..(row + 1) * crop_width / 2]
            .copy_from_slice(&cr[from..from + crop_width / 2]);
    }
    Ok((out_luma, out_cb, out_cr))
}

/// The size a picture takes when it is fitted inside a frame.
///
/// The whole picture is kept, so both sides stay inside the frame and the
/// picture is never stretched.
pub fn fit_inside(
    source_width: usize,
    source_height: usize,
    frame_width: usize,
    frame_height: usize,
) -> (usize, usize) {
    let scale =
        (frame_width as f64 / source_width as f64).min(frame_height as f64 / source_height as f64);
    let width = ((source_width as f64 * scale).round() as usize).max(2) & !1;
    let height = ((source_height as f64 * scale).round() as usize).max(2) & !1;
    (width.min(frame_width & !1), height.min(frame_height & !1))
}

/// Put a picture into a frame and fill the rest of the frame with a blurred
/// copy of the picture.
///
/// The background is the whole picture stretched over the frame and blurred
/// until it reads as a colour rather than as a picture. The picture itself
/// then sits in the middle of it, so the delivery never carries a black bar.
#[allow(clippy::too_many_arguments)]
pub fn compose_filled(
    rescale: &mut Scratch,
    resampler: Resampler,
    luma: &[u8],
    cb: &[u8],
    cr: &[u8],
    source_width: usize,
    source_height: usize,
    active: (&[u8], &[u8], &[u8]),
    active_width: usize,
    active_height: usize,
    frame_width: usize,
    frame_height: usize,
    out_y: &mut Vec<u8>,
    out_u: &mut Vec<u8>,
    out_v: &mut Vec<u8>,
) {
    compose_filled_with_radius(
        rescale,
        resampler,
        luma,
        cb,
        cr,
        source_width,
        source_height,
        active,
        active_width,
        active_height,
        frame_width,
        frame_height,
        0,
        out_y,
        out_u,
        out_v,
    );
}

/// Put a picture into a frame and fill the rest of the frame with a blurred
/// copy of the picture using an explicit blur radius (0 = automatic).
#[allow(clippy::too_many_arguments)]
pub fn compose_filled_with_radius(
    rescale: &mut Scratch,
    resampler: Resampler,
    luma: &[u8],
    cb: &[u8],
    cr: &[u8],
    source_width: usize,
    source_height: usize,
    active: (&[u8], &[u8], &[u8]),
    active_width: usize,
    active_height: usize,
    frame_width: usize,
    frame_height: usize,
    blur_radius: usize,
    out_y: &mut Vec<u8>,
    out_u: &mut Vec<u8>,
    out_v: &mut Vec<u8>,
) {
    let luma_len = frame_width * frame_height;
    let chroma_width = frame_width / 2;
    let chroma_height = frame_height / 2;
    let chroma_len = chroma_width * chroma_height;
    if out_y.len() != luma_len {
        *out_y = vec![0u8; luma_len];
    }
    if out_u.len() != chroma_len {
        *out_u = vec![128u8; chroma_len];
        *out_v = vec![128u8; chroma_len];
    }
    rescale.rescale_plane_into(
        resampler,
        luma,
        source_width,
        source_height,
        frame_width,
        frame_height,
        out_y,
        frame_width,
        0,
        0,
    );
    rescale.rescale_plane_into(
        resampler,
        cb,
        source_width / 2,
        source_height / 2,
        chroma_width,
        chroma_height,
        out_u,
        chroma_width,
        0,
        0,
    );
    rescale.rescale_plane_into(
        resampler,
        cr,
        source_width / 2,
        source_height / 2,
        chroma_width,
        chroma_height,
        out_v,
        chroma_width,
        0,
        0,
    );
    let radius = if blur_radius > 0 {
        blur_radius
    } else {
        (frame_width.min(frame_height) / 24).max(2) | 1
    };
    blur_plane(out_y, frame_width, frame_height, radius);
    blur_plane(out_u, chroma_width, chroma_height, (radius / 2).max(1));
    blur_plane(out_v, chroma_width, chroma_height, (radius / 2).max(1));
    let offset_x = (frame_width - active_width) / 2;
    let offset_y = (frame_height - active_height) / 2;
    rescale.rescale_yuv_into(
        resampler,
        active.0,
        active.1,
        active.2,
        active_width,
        active_height,
        active_width,
        active_height,
        out_y,
        out_u,
        out_v,
        frame_width,
        offset_y,
        offset_x,
        chroma_width,
        offset_y / 2,
        offset_x / 2,
    );
}

/// Blur a plane with a box filter, in place.
fn blur_plane(plane: &mut [u8], width: usize, height: usize, radius: usize) {
    if radius < 1 || width < 2 || height < 2 {
        return;
    }
    let mut blurred = vec![0u8; width];
    for row in 0..height {
        let start = row * width;
        blur_line(&plane[start..start + width], radius, &mut blurred);
        plane[start..start + width].copy_from_slice(&blurred);
    }
    let mut column = vec![0u8; height];
    let mut blurred_column = vec![0u8; height];
    for x in 0..width {
        for (y, value) in column.iter_mut().enumerate() {
            *value = plane[y * width + x];
        }
        blur_line(&column, radius, &mut blurred_column);
        for (y, value) in blurred_column.iter().enumerate() {
            plane[y * width + x] = *value;
        }
    }
}

/// Blur one line of pixels with a box filter.
///
/// The window moves along the line and keeps a running total, so the cost of
/// the blur does not grow with the size of the window.
fn blur_line(line: &[u8], radius: usize, out: &mut [u8]) {
    let count = line.len();
    let mut total: u64 = 0;
    let mut low = 0usize;
    let mut high = 0usize;
    for (index, value) in out.iter_mut().enumerate().take(count) {
        let wanted_high = (index + radius + 1).min(count);
        while high < wanted_high {
            total += u64::from(line[high]);
            high += 1;
        }
        let wanted_low = index.saturating_sub(radius);
        while low < wanted_low {
            total -= u64::from(line[low]);
            low += 1;
        }
        *value = (total / (high - low).max(1) as u64) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_takes_the_part_it_names_out_of_the_picture() {
        let luma: Vec<u8> = (0..16u8 * 4).collect();
        let cb = vec![128u8; 16];
        let cr = vec![128u8; 16];
        let (out_luma, out_cb, out_cr) = crop_yuv420(&luma, &cb, &cr, 8, 4, 2, 0, 4, 4).unwrap();
        assert_eq!(
            out_luma,
            vec![2, 3, 4, 5, 10, 11, 12, 13, 18, 19, 20, 21, 26, 27, 28, 29]
        );
        assert_eq!(out_cb, vec![128; 4]);
        assert_eq!(out_cr, vec![128; 4]);
    }

    #[test]
    fn a_cut_that_leaves_the_picture_is_refused() {
        let luma = vec![0u8; 32];
        let cb = vec![128u8; 8];
        let cr = vec![128u8; 8];
        assert!(crop_yuv420(&luma, &cb, &cr, 8, 4, 6, 0, 4, 4).is_err());
        assert!(crop_yuv420(&luma, &cb, &cr, 8, 4, 1, 0, 4, 4).is_err());
        assert!(crop_yuv420(&luma, &cb, &cr, 8, 4, 0, 0, 3, 4).is_err());
    }

    #[test]
    fn a_picture_is_fitted_inside_the_frame_it_is_written_in() {
        // A wide picture in a tall frame keeps its width and loses its sides.
        assert_eq!(fit_inside(1920, 1080, 1080, 1920), (1080, 608));
        // A picture that is already the shape of the frame is left alone.
        assert_eq!(fit_inside(1080, 1920, 1080, 1920), (1080, 1920));
        // A small picture in a wide frame grows until it fills the height.
        assert_eq!(fit_inside(640, 480, 1920, 1080), (1440, 1080));
    }

    #[test]
    fn the_blurred_fill_leaves_no_black_bar() {
        let luma = vec![200u8; 32 * 32];
        let cb = vec![90u8; 16 * 16];
        let cr = vec![200u8; 16 * 16];
        let mut out_y = Vec::new();
        let mut out_u = Vec::new();
        let mut out_v = Vec::new();
        let mut rescale = Scratch::new();
        compose_filled(
            &mut rescale,
            Resampler::Bicubic,
            &luma,
            &cb,
            &cr,
            32,
            32,
            (&luma[..], &cb[..], &cr[..]),
            16,
            32,
            32,
            64,
            &mut out_y,
            &mut out_u,
            &mut out_v,
        );
        assert_eq!(out_y.len(), 32 * 64);
        // The bar above and below the picture carries the blurred picture, so
        // it never reads as a black bar.
        assert!(out_y[..32].iter().all(|value| *value > 100));
        assert!(out_y[32 * 40..32 * 48].iter().all(|value| *value > 100));
    }
}
