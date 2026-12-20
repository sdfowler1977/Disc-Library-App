//! Keying: the one implementation every path in the product uses.
//!
//! A chroma key turns a keyed colour into transparency, a luma key turns a
//! brightness range into transparency, and the two operations a matte needs
//! afterwards - choking it in from its edge and feathering that edge soft -
//! live here too. The live capture path and the file compositor both key, so
//! the algorithm is written once and both call it.
//!
//! Every function works on four byte pixels in red, green, blue, alpha order.

use crate::studio_compositor::Rgb;

/// How far a pixel sits from the key colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyDistance {
    /// The distance between the two chroma values, so a pixel of the key
    /// colour at any brightness is keyed out.
    Chroma,
    /// The largest difference between the three colour channels.
    Chebyshev,
}

/// The settings of a chroma key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChromaKeySettings {
    /// The colour that is keyed out.
    pub color: [u8; 3],
    /// How much of the colour range is keyed out outright, 0..1.
    pub similarity: f32,
    /// The width of the band the matte fades across, 0..1.
    pub smoothness: f32,
    /// How much of the key colour is taken out of the edges, 0..1.
    pub spill: f32,
    /// The width of the soft edge of the matte, in pixels.
    pub feather: f32,
    /// How far the matte is pulled in from its edge, in pixels. A negative
    /// value spreads the matte out instead.
    pub choke: f32,
    /// How the distance from the key colour is measured.
    pub distance: KeyDistance,
}

impl Default for ChromaKeySettings {
    fn default() -> Self {
        Self {
            color: [0, 255, 0],
            similarity: 0.3,
            smoothness: 0.1,
            spill: 0.0,
            feather: 0.0,
            choke: 0.0,
            distance: KeyDistance::Chroma,
        }
    }
}

impl ChromaKeySettings {
    /// The settings of a key that measures the distance the way the live
    /// capture path does, so both paths agree on the same numbers.
    pub fn chebyshev(color: [u8; 3], similarity: f32, smoothness: f32) -> Self {
        Self {
            color,
            similarity,
            smoothness,
            distance: KeyDistance::Chebyshev,
            ..Self::default()
        }
    }
}

/// Which end of the brightness range a luma key removes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LumaKeyRange {
    /// The dark end is keyed out.
    Dark,
    /// The bright end is keyed out.
    Bright,
}

/// The settings of a luma key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LumaKeySettings {
    /// The brightness the key turns on, 0..1.
    pub threshold: f32,
    /// The width of the band the matte fades across, 0..1.
    pub softness: f32,
    /// Which end of the range is keyed out.
    pub range: LumaKeyRange,
    /// The matte is inverted.
    pub inverted: bool,
}

impl Default for LumaKeySettings {
    fn default() -> Self {
        Self {
            threshold: 0.1,
            softness: 0.1,
            range: LumaKeyRange::Dark,
            inverted: false,
        }
    }
}

/// The colour channel the key colour holds most of.
pub fn dominant_channel(color: [u8; 3]) -> usize {
    let mut best = 0;
    for channel in 1..3 {
        if color[channel] > color[best] {
            best = channel;
        }
    }
    best
}

/// Take the key colour out of a pixel that kept some of it.
///
/// The key colour is the one the key was made for, so the spill is the
/// amount by which that channel runs above the other two. Only that excess
/// is removed, so a pixel that holds no key colour at all is untouched.
pub fn suppress_spill(pixel: &mut [u8], dominant: usize, amount: f32) {
    let amount = amount.clamp(0.0, 1.0);
    if amount <= 0.0 {
        return;
    }
    let mut highest = 0u8;
    for channel in 0..3 {
        if channel != dominant && pixel[channel] > highest {
            highest = pixel[channel];
        }
    }
    if pixel[dominant] <= highest {
        return;
    }
    let excess = pixel[dominant] - highest;
    let cut = ((excess as f32) * amount).round().min(excess as f32) as u8;
    pixel[dominant] -= cut;
}

/// Key a picture against a colour.
///
/// The alpha of every pixel becomes the matte the key produced: zero where
/// the pixel is the key colour, full where it is far from it, and a ramp
/// across the smoothing band between the two. The colour of a pixel is left
/// alone apart from the spill suppression the settings ask for.
pub fn key_chroma(pixels: &mut [u8], width: u32, height: u32, settings: &ChromaKeySettings) {
    let similarity = settings.similarity.clamp(0.0, 1.0);
    let smoothness = settings.smoothness.clamp(0.0, 1.0);
    match settings.distance {
        KeyDistance::Chebyshev => {
            let inner = similarity * 255.0;
            let outer = (similarity + smoothness) * 255.0;
            let key = settings.color;
            for pixel in pixels.chunks_exact_mut(4) {
                let distance = chebyshev([pixel[0], pixel[1], pixel[2]], key);
                let kept = band(distance, inner, outer);
                let alpha = pixel[3] as f32 / 255.0;
                pixel[3] = (alpha * kept * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        KeyDistance::Chroma => {
            let key = Rgb::from_rgb8(settings.color);
            let (_, key_cb, key_cr) = key.ycbcr();
            let span = ((key_cb - 0.5).powi(2) + (key_cr - 0.5).powi(2)).sqrt();
            // A key colour with no chroma of its own, such as grey, has no
            // scale to measure against, so the whole range is used.
            let span = if span > 1.0e-6 { span } else { 1.0 };
            let inner = similarity * span;
            let outer = (similarity + smoothness) * span;
            let dominant = dominant_channel(settings.color);
            for pixel in pixels.chunks_exact_mut(4) {
                let colour = Rgb::from_rgb8([pixel[0], pixel[1], pixel[2]]);
                let (_, cb, cr) = colour.ycbcr();
                let distance = ((cb - key_cb).powi(2) + (cr - key_cr).powi(2)).sqrt();
                let kept = band(distance, inner, outer);
                let alpha = pixel[3] as f32 / 255.0;
                pixel[3] = (alpha * kept * 255.0).round().clamp(0.0, 255.0) as u8;
                if settings.spill > 0.0 {
                    suppress_spill(pixel, dominant, settings.spill * (1.0 - kept));
                }
            }
        }
    }
    choke_alpha(pixels, width, height, settings.choke);
    feather_alpha(pixels, width, height, settings.feather);
}

/// The share of a pixel that survives a band of distances.
///
/// Everything inside the inner distance is keyed out, everything outside the
/// outer distance is kept whole, and the band between the two fades.
fn band(distance: f32, inner: f32, outer: f32) -> f32 {
    if distance <= inner {
        0.0
    } else if distance >= outer {
        1.0
    } else if outer > inner {
        (distance - inner) / (outer - inner)
    } else {
        1.0
    }
}

/// The largest difference between the three colour channels.
fn chebyshev(a: [u8; 3], b: [u8; 3]) -> f32 {
    let mut best = 0.0f32;
    for channel in 0..3 {
        let difference = (a[channel] as i32 - b[channel] as i32).unsigned_abs() as f32;
        if difference > best {
            best = difference;
        }
    }
    best
}

/// Key a picture against its own brightness.
///
/// The pixels of the chosen end of the brightness range become transparent,
/// the band around the threshold fades, and the rest is kept whole.
pub fn key_luma(pixels: &mut [u8], settings: &LumaKeySettings) {
    let threshold = settings.threshold.clamp(0.0, 1.0);
    let half = (settings.softness.clamp(0.0, 1.0) / 2.0).min(threshold).min(1.0 - threshold);
    let low = threshold - half;
    let high = threshold + half;
    for pixel in pixels.chunks_exact_mut(4) {
        let colour = Rgb::from_rgb8([pixel[0], pixel[1], pixel[2]]);
        let luma = colour.luma();
        let kept = match settings.range {
            LumaKeyRange::Dark => band(luma, low, high),
            LumaKeyRange::Bright => 1.0 - band(luma, low, high),
        };
        let kept = if settings.inverted { 1.0 - kept } else { kept };
        let alpha = pixel[3] as f32 / 255.0;
        pixel[3] = (alpha * kept * 255.0).round().clamp(0.0, 255.0) as u8;
    }
}

/// Pull the matte in from its edge, or spread it out when the amount is
/// negative.
///
/// The matte is eroded by the given number of pixels, so the subject keeps
/// only the part that stands clear of the edge.
pub fn choke_alpha(pixels: &mut [u8], width: u32, height: u32, amount: f32) {
    if amount == 0.0 || width == 0 || height == 0 {
        return;
    }
    let radius = amount.abs().round() as i32;
    if radius <= 0 {
        return;
    }
    let mut plane = alpha_plane(pixels, width, height);
    let filtered = if amount > 0.0 {
        minimum_filter(&plane, width, height, radius)
    } else {
        maximum_filter(&plane, width, height, radius)
    };
    plane = filtered;
    write_alpha_plane(pixels, &plane);
}

/// Soften the edge of the matte.
///
/// The alpha of every pixel becomes the average of the alpha around it, so a
/// hard edge becomes a ramp that reaches across the feather width.
pub fn feather_alpha(pixels: &mut [u8], width: u32, height: u32, radius: f32) {
    if radius <= 0.0 || width == 0 || height == 0 {
        return;
    }
    let reach = radius.round() as i32;
    if reach <= 0 {
        return;
    }
    let plane = alpha_plane(pixels, width, height);
    let blurred = box_blur(&plane, width, height, reach);
    write_alpha_plane(pixels, &blurred);
}

/// The alpha of every pixel as its own plane.
pub fn alpha_plane(pixels: &[u8], width: u32, height: u32) -> Vec<u8> {
    let mut plane = vec![0u8; (width as usize) * (height as usize)];
    for index in 0..plane.len() {
        plane[index] = pixels[index * 4 + 3];
    }
    plane
}

/// Soften a mask of one byte per pixel.
///
/// The mask becomes the average of the mask around every pixel, so a hard
/// edge becomes a ramp that reaches across the given width.
pub fn feather_alpha_mask(mask: &mut [u8], width: u32, height: u32, radius: f32) {
    if radius <= 0.0 || width == 0 || height == 0 {
        return;
    }
    let reach = radius.round() as i32;
    if reach <= 0 {
        return;
    }
    let blurred = box_blur(mask, width, height, reach);
    mask.copy_from_slice(&blurred);
}

/// Grow a mask of one byte per pixel outwards.
///
/// The mask reaches the given number of pixels beyond the pixels it already
/// holds, which is how a border is drawn around a shape.
pub fn grow_mask(mask: &[u8], width: u32, height: u32, radius: i32) -> Vec<u8> {
    if radius <= 0 || width == 0 || height == 0 {
        return mask.to_vec();
    }
    maximum_filter(mask, width, height, radius)
}

/// Put an alpha plane back into the pixels.
pub fn write_alpha_plane(pixels: &mut [u8], plane: &[u8]) {
    for index in 0..plane.len().min(pixels.len() / 4) {
        pixels[index * 4 + 3] = plane[index];
    }
}

/// The smallest alpha in a neighbourhood, which erodes the matte.
fn minimum_filter(plane: &[u8], width: u32, height: u32, radius: i32) -> Vec<u8> {
    filter_extreme(plane, width, height, radius, true)
}

/// The largest alpha in a neighbourhood, which spreads the matte.
fn maximum_filter(plane: &[u8], width: u32, height: u32, radius: i32) -> Vec<u8> {
    filter_extreme(plane, width, height, radius, false)
}

/// A separable minimum or maximum filter over a square neighbourhood.
///
/// The area outside the picture holds no matte, so it counts as transparent
/// in both passes: a minimum filter takes it in and a maximum filter leaves
/// it out.
fn filter_extreme(plane: &[u8], width: u32, height: u32, radius: i32, minimum: bool) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut horizontal = vec![0u8; plane.len()];
    for y in 0..h {
        for x in 0..w {
            let mut best = plane[y * w + x];
            for neighbour in (x as i32 - radius)..=(x as i32 + radius) {
                let value = if neighbour < 0 || neighbour >= w as i32 {
                    0
                } else {
                    plane[y * w + neighbour as usize]
                };
                if (minimum && value < best) || (!minimum && value > best) {
                    best = value;
                }
            }
            horizontal[y * w + x] = best;
        }
    }
    let mut out = vec![0u8; plane.len()];
    for y in 0..h {
        for x in 0..w {
            let mut best = horizontal[y * w + x];
            for neighbour in (y as i32 - radius)..=(y as i32 + radius) {
                let value = if neighbour < 0 || neighbour >= h as i32 {
                    0
                } else {
                    horizontal[neighbour as usize * w + x]
                };
                if (minimum && value < best) || (!minimum && value > best) {
                    best = value;
                }
            }
            out[y * w + x] = best;
        }
    }
    out
}

/// A separable box blur over the alpha plane.
///
/// The area outside the picture holds no matte, so it counts as transparent
/// and the whole window divides the sum.
fn box_blur(plane: &[u8], width: u32, height: u32, radius: i32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let window = (2 * radius + 1) as u32;
    let mut horizontal = vec![0u8; plane.len()];
    for y in 0..h {
        for x in 0..w {
            let mut total = 0u32;
            for neighbour in (x as i32 - radius)..=(x as i32 + radius) {
                let value = if neighbour < 0 || neighbour >= w as i32 {
                    0
                } else {
                    plane[y * w + neighbour as usize]
                };
                total += u32::from(value);
            }
            horizontal[y * w + x] = (total / window).min(255) as u8;
        }
    }
    let mut out = vec![0u8; plane.len()];
    for y in 0..h {
        for x in 0..w {
            let mut total = 0u32;
            for neighbour in (y as i32 - radius)..=(y as i32 + radius) {
                let value = if neighbour < 0 || neighbour >= h as i32 {
                    0
                } else {
                    horizontal[neighbour as usize * w + x]
                };
                total += u32::from(value);
            }
            out[y * w + x] = (total / window).min(255) as u8;
        }
    }
    out
}

/// Take a premultiplied picture back to straight alpha.
///
/// A premultiplied pixel holds its colour already scaled by its own
/// transparency, so a partly transparent pixel has a dark colour. Dividing
/// the colour by the alpha gives the straight colour back, so an edge does
/// not carry a dark fringe into the picture below it.
pub fn unpremultiply(pixels: &mut [u8]) {
    for pixel in pixels.chunks_exact_mut(4) {
        let alpha = pixel[3];
        if alpha == 0 || alpha == 255 {
            continue;
        }
        for channel in 0..3 {
            let value = (u32::from(pixel[channel]) * 255 + u32::from(alpha) / 2) / u32::from(alpha);
            pixel[channel] = value.min(255) as u8;
        }
    }
}

/// Scale a picture's colour by its alpha.
pub fn premultiply(pixels: &mut [u8]) {
    for pixel in pixels.chunks_exact_mut(4) {
        let alpha = u32::from(pixel[3]);
        for channel in 0..3 {
            pixel[channel] = ((u32::from(pixel[channel]) * alpha + 127) / 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixel(colour: [u8; 3]) -> Vec<u8> {
        vec![colour[0], colour[1], colour[2], 255]
    }

    #[test]
    fn a_chroma_key_removes_the_key_colour_and_keeps_the_subject() {
        let mut pixels = vec![];
        pixels.extend(pixel([0, 255, 0]));
        pixels.extend(pixel([255, 0, 0]));
        let settings = ChromaKeySettings {
            similarity: 0.3,
            smoothness: 0.1,
            ..ChromaKeySettings::default()
        };
        key_chroma(&mut pixels, 2, 1, &settings);
        assert_eq!(pixels[3], 0, "the key colour is keyed out");
        assert_eq!(pixels[7], 255, "the subject is kept");
        assert_eq!(&pixels[4..7], &[255, 0, 0], "the subject keeps its colour");
    }

    #[test]
    fn a_blue_key_and_an_arbitrary_key_work_the_same_way() {
        for key in [[0, 0, 255], [255, 0, 255], [0, 255, 255]] {
            let mut pixels = vec![];
            pixels.extend(pixel(key));
            pixels.extend(pixel([255, 255, 255]));
            let settings = ChromaKeySettings {
                color: key,
                ..ChromaKeySettings::default()
            };
            key_chroma(&mut pixels, 2, 1, &settings);
            assert_eq!(pixels[3], 0, "the key colour {key:?} is keyed out");
            assert_eq!(pixels[7], 255, "white is kept");
        }
    }

    #[test]
    fn the_spill_is_taken_out_of_the_edge() {
        let mut pixels = vec![];
        // A green edge pixel with a little red in it.
        pixels.extend(pixel([40, 200, 40]));
        let settings = ChromaKeySettings {
            similarity: 0.3,
            smoothness: 0.5,
            spill: 1.0,
            ..ChromaKeySettings::default()
        };
        key_chroma(&mut pixels, 1, 1, &settings);
        assert!(
            pixels[1] < 200,
            "the green must come down, got {}",
            pixels[1]
        );
        assert_eq!(pixels[0], 40, "the red must stay");
    }

    #[test]
    fn the_matte_is_choked_in_and_spread_out() {
        let mut pixels = vec![0u8; 4 * 16 * 16];
        for index in 0..16 * 16 {
            pixels[index * 4 + 3] = 255;
        }
        let mut choked = pixels.clone();
        choke_alpha(&mut choked, 16, 16, 2.0);
        assert_eq!(choked[3], 0, "the edge is pulled in");
        assert_eq!(choked[(4 * 8 + 8) * 4 + 3], 255, "the middle is untouched");
        let mut spread = vec![0u8; 4 * 16 * 16];
        for y in 4..12 {
            for x in 4..12 {
                spread[(y * 16 + x) * 4 + 3] = 255;
            }
        }
        choke_alpha(&mut spread, 16, 16, -2.0);
        assert_eq!(spread[(4 * 16 + 2) * 4 + 3], 255, "the edge is spread out");
        assert_eq!(spread[(4 * 16 + 1) * 4 + 3], 0, "the spread stops there");
    }

    #[test]
    fn the_feather_gives_the_edge_a_partial_alpha() {
        let mut pixels = vec![0u8; 4 * 16 * 16];
        for y in 0..16 {
            for x in 0..8 {
                pixels[(y * 16 + x) * 4 + 3] = 255;
            }
        }
        feather_alpha(&mut pixels, 16, 16, 2.0);
        assert!(pixels[3] > 0 && pixels[3] < 255, "the edge is soft");
        assert_eq!(pixels[(4 * 16 + 4) * 4 + 3], 255, "the middle is untouched");
    }

    #[test]
    fn the_luma_key_removes_the_dark_end_and_the_bright_end() {
        let mut pixels = vec![];
        pixels.extend(pixel([0, 0, 0]));
        pixels.extend(pixel([255, 255, 255]));
        key_luma(
            &mut pixels,
            &LumaKeySettings {
                threshold: 0.2,
                softness: 0.0,
                range: LumaKeyRange::Dark,
                inverted: false,
            },
        );
        assert_eq!(pixels[3], 0, "black is keyed out");
        assert_eq!(pixels[7], 255, "white is kept");

        let mut pixels = vec![];
        pixels.extend(pixel([0, 0, 0]));
        pixels.extend(pixel([255, 255, 255]));
        key_luma(
            &mut pixels,
            &LumaKeySettings {
                threshold: 0.8,
                softness: 0.0,
                range: LumaKeyRange::Bright,
                inverted: false,
            },
        );
        assert_eq!(pixels[3], 255, "black is kept");
        assert_eq!(pixels[7], 0, "white is keyed out");
    }

    #[test]
    fn a_premultiplied_picture_is_taken_back_to_straight_alpha() {
        let mut pixels = vec![128, 64, 32, 128];
        unpremultiply(&mut pixels);
        assert_eq!(pixels[0], 255, "the colour is scaled back up");
        assert_eq!(pixels[3], 128, "the alpha is untouched");
        premultiply(&mut pixels);
        assert_eq!(pixels[0], 128, "the colour is scaled back down");
    }

    #[test]
    fn the_chebyshev_distance_keys_a_colour_band_around_the_key() {
        let settings = ChromaKeySettings::chebyshev([0, 255, 0], 0.2, 0.1);
        assert_eq!(settings.distance, KeyDistance::Chebyshev);
        // A colour near the key falls inside the band and loses its alpha.
        let mut near = pixel([10, 240, 10]);
        key_chroma(&mut near, 1, 1, &settings);
        assert!(near[3] < 255, "a colour near the key is keyed out");
        // A colour far from the key keeps its alpha.
        let mut far = pixel([255, 0, 255]);
        key_chroma(&mut far, 1, 1, &settings);
        assert_eq!(far[3], 255, "a colour far from the key is kept whole");
    }

    #[test]
    fn the_mask_helpers_soften_and_widen_a_shape() {
        // One lit pixel in the middle of a dark field.
        let mut mask = vec![0u8; 16];
        mask[5] = 255;
        // The soft edge spreads the shape over its neighbours.
        let mut softened = mask.clone();
        feather_alpha_mask(&mut softened, 4, 4, 1.0);
        assert!(
            softened.iter().any(|&value| value > 0 && value < 255),
            "the edge of the shape is soft"
        );
        // The grown shape reaches the pixels around it.
        let grown = grow_mask(&mask, 4, 4, 1);
        assert!(
            grown.iter().filter(|&&value| value > 0).count() > 1,
            "the shape reaches its neighbours"
        );
        assert_eq!(grown[5], 255, "the shape itself survives the growth");
    }
}
