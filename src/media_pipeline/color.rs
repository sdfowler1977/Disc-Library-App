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
    for row in 0..height {
        for column in 0..width {
            let chroma = (row / 2) * chroma_width + column / 2;
            let luma = i32::from(y[row * width + column]);
            let blue = i32::from(cb[chroma]) - 128;
            let red = i32::from(cr[chroma]) - 128;
            // Limited-range BT.601. Round only after combining components.
            let luma = (luma - 16) * 298 + 128;
            let r = ((luma + red * 409) >> 8).clamp(0, 255);
            let g = ((luma - blue * 100 - red * 208) >> 8).clamp(0, 255);
            let b = ((luma + blue * 516) >> 8).clamp(0, 255);
            let at = (row * width + column) * 3;
            out[at] = r as u8;
            out[at + 1] = g as u8;
            out[at + 2] = b as u8;
        }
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
    let mut blue_total = vec![0i64; width * height / 4];
    let mut red_total = vec![0i64; width * height / 4];
    for row in 0..height {
        for column in 0..width {
            let at = (row * width + column) * 3;
            let r = i32::from(rgb[at]);
            let g = i32::from(rgb[at + 1]);
            let b = i32::from(rgb[at + 2]);
            y[row * width + column] = (16 + ((r * 66 + g * 129 + b * 25 + 128) >> 8)) as u8;
            let chroma = (row / 2) * chroma_width + column / 2;
            blue_total[chroma] += i64::from(112 * b - 38 * r - 74 * g);
            red_total[chroma] += i64::from(112 * r - 94 * g - 18 * b);
        }
    }
    for index in 0..cb.len() {
        cb[index] = (128 + ((blue_total[index] + 512) >> 10)) as u8;
        cr[index] = (128 + ((red_total[index] + 512) >> 10)) as u8;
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
    fn a_saturated_colour_comes_back_as_it_was() {
        let width = 2;
        let height = 2;
        for colour in [
            [205u8, 0, 0],
            [0, 205, 0],
            [0, 0, 205],
            [205, 205, 0],
            [0, 205, 205],
            [205, 0, 205],
            [128, 64, 192],
        ] {
            let mut rgb = Vec::new();
            for _ in 0..width * height {
                rgb.extend_from_slice(&colour);
            }
            let (y, cb, cr) = rgb24_to_yuv420p(&rgb, width, height).expect("planes");
            let back = yuv420p_to_rgb24(&y, &cb, &cr, width, height).expect("colour");
            for pixel in back.chunks(3) {
                for channel in 0..3 {
                    assert!(
                        pixel[channel].abs_diff(colour[channel]) <= 4,
                        "{colour:?} came back as {pixel:?}",
                    );
                }
            }
        }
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
