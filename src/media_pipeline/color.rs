//! Owned conversion between the YUV420p planes and packed colour.
//!
//! The neural engine works on packed colour pictures, so the pictures the
//! pipeline decodes are turned into colour for it and turned back again
//! afterwards. The conversion is the one the television system uses for
//! ordinary definition video, with the range that the standard gives.

type R<T> = Result<T, String>;

/// Turn a YUV420p picture into packed colour.
///
/// The blue difference and the red difference planes are sampled at half the
/// width and half the height, so each colour sample is shared by four of the
/// luma samples.
pub fn yuv420p_to_rgb24(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
) -> R<Vec<u8>> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("A planar picture requires positive even dimensions".into());
    }
    if y.len() < width * height || cb.len() < width * height / 4 || cr.len() < width * height / 4 {
        return Err("The picture does not hold the planes it needs".into());
    }
    let mut out = vec![0u8; width * height * 3];
    let chroma_width = width / 2;
    let out_ptr = super::compute::SyncPtr(out.as_mut_ptr());
    let run_rows = |y0: usize, y1: usize| {
        for row in y0..y1 {
            let chroma_row = (row / 2) * chroma_width;
            let y_row = row * width;
            for column in 0..width {
                let chroma = chroma_row + column / 2;
                let luma = i32::from(y[y_row + column]);
                let blue = i32::from(cb[chroma]) - 128;
                let red = i32::from(cr[chroma]) - 128;
                // Limited-range BT.601. Round only after combining components.
                let luma = (luma - 16) * 298 + 128;
                let r = ((luma + red * 409) >> 8).clamp(0, 255);
                let g = ((luma - blue * 100 - red * 208) >> 8).clamp(0, 255);
                let b = ((luma + blue * 516) >> 8).clamp(0, 255);
                let at = (y_row + column) * 3;
                // SAFETY: row ranges [y0..y1) are disjoint across tasks.
                unsafe {
                    *out_ptr.offset(at) = r as u8;
                    *out_ptr.offset(at + 1) = g as u8;
                    *out_ptr.offset(at + 2) = b as u8;
                }
            }
        }
    };
    if height >= 32 {
        let band = 16usize;
        let bands = height.div_ceil(band);
        super::compute::parallel_for(bands, |b| {
            let y0 = b * band;
            let y1 = (y0 + band).min(height);
            run_rows(y0, y1);
        });
    } else {
        run_rows(0, height);
    }
    Ok(out)
}

/// Turn packed colour into a YUV420p picture.
///
/// The colour is averaged over the four luma samples that share a pair of
/// difference samples, so the difference planes match the luma plane.
pub fn rgb24_to_yuv420p(
    rgb: &[u8],
    width: usize,
    height: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("A planar picture requires positive even dimensions".into());
    }
    if rgb.len() < width * height * 3 {
        return Err("The picture does not hold the colour it needs".into());
    }
    let mut y = vec![0u8; width * height];
    let mut cb = vec![0u8; width * height / 4];
    let mut cr = vec![0u8; width * height / 4];
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    let y_ptr = super::compute::SyncPtr(y.as_mut_ptr());
    let cb_ptr = super::compute::SyncPtr(cb.as_mut_ptr());
    let cr_ptr = super::compute::SyncPtr(cr.as_mut_ptr());
    let run_chroma_rows = |cy0: usize, cy1: usize| {
        for cy in cy0..cy1 {
            let r0 = cy * 2;
            let r1 = r0 + 1;
            let y0_off = r0 * width;
            let y1_off = r1 * width;
            let c_off = cy * chroma_width;
            for cx in 0..chroma_width {
                let col0 = cx * 2;
                let mut blue_total = 0i32;
                let mut red_total = 0i32;
                for (y_off, c_add) in [(y0_off, 0usize), (y0_off, 1), (y1_off, 0), (y1_off, 1)] {
                    let px = y_off + col0 + c_add;
                    let at = px * 3;
                    let r = i32::from(rgb[at]);
                    let g = i32::from(rgb[at + 1]);
                    let b = i32::from(rgb[at + 2]);
                    // SAFETY: chroma row bands [cy0..cy1) cover disjoint luma rows [2*cy0..2*cy1).
                    unsafe {
                        *y_ptr.offset(px) = (16 + ((r * 66 + g * 129 + b * 25 + 128) >> 8)) as u8;
                    }
                    blue_total += 112 * b - 38 * r - 74 * g;
                    red_total += 112 * r - 94 * g - 18 * b;
                }
                // SAFETY: chroma row bands [cy0..cy1) are disjoint across tasks.
                unsafe {
                    *cb_ptr.offset(c_off + cx) = (128 + ((blue_total + 512) >> 10)) as u8;
                    *cr_ptr.offset(c_off + cx) = (128 + ((red_total + 512) >> 10)) as u8;
                }
            }
        }
    };
    if chroma_height >= 16 {
        let band = 8usize;
        let bands = chroma_height.div_ceil(band);
        super::compute::parallel_for(bands, |b| {
            let cy0 = b * band;
            let cy1 = (cy0 + band).min(chroma_height);
            run_chroma_rows(cy0, cy1);
        });
    } else {
        run_chroma_rows(0, chroma_height);
    }
    Ok((y, cb, cr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saturated_primary_colours_keep_the_full_chroma_range() {
        for rgb in [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]] {
            let (y, cb, cr) = rgb24_to_yuv420p(&rgb.repeat(4), 2, 2).unwrap();
            let pixels = yuv420p_to_rgb24(&y, &cb, &cr, 2, 2).unwrap();
            assert!(pixels.iter().zip(rgb.repeat(4)).all(|(x, y)| x.abs_diff(y) <= 2));
        }
    }

    #[test]
    fn a_grey_picture_stays_grey() {
        let width = 4;
        let height = 4;
        let y = vec![128u8; width * height];
        let cb = vec![128u8; width * height / 4];
        let cr = vec![128u8; width * height / 4];
        let rgb = yuv420p_to_rgb24(&y, &cb, &cr, width, height).expect("colour");
        assert_eq!(rgb.len(), width * height * 3);
        for pixel in rgb.chunks(3) {
            assert_eq!(pixel[0], pixel[1]);
            assert_eq!(pixel[1], pixel[2]);
        }
    }

    #[test]
    fn a_colour_picture_keeps_its_colour() {
        let width = 2;
        let height = 2;
        let y = vec![128u8; width * height];
        let cb = vec![110u8; width * height / 4];
        let cr = vec![150u8; width * height / 4];
        let rgb = yuv420p_to_rgb24(&y, &cb, &cr, width, height).expect("colour");
        assert!(rgb[0] > rgb[2], "the picture should be warm, got {rgb:?}");
    }

    #[test]
    fn a_picture_goes_back_to_what_it_was() {
        let width = 4;
        let height = 4;
        let y = vec![120u8; width * height];
        let cb = vec![128u8; width * height / 4];
        let cr = vec![128u8; width * height / 4];
        let rgb = yuv420p_to_rgb24(&y, &cb, &cr, width, height).expect("colour");
        let (back_y, back_cb, back_cr) = rgb24_to_yuv420p(&rgb, width, height).expect("planes");
        // The trip through colour rounds the samples, so the picture comes
        // back close to what it was rather than exactly what it was.
        let close = |back: &[u8], was: &[u8]| {
            assert_eq!(back.len(), was.len());
            for (a, b) in back.iter().zip(was) {
                assert!(a.abs_diff(*b) <= 2, "{back:?} is not close to {was:?}");
            }
        };
        close(&back_y, &y);
        close(&back_cb, &cb);
        close(&back_cr, &cr);
    }
}
