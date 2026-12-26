//! Per-layer picture filters: chroma key, colour correction and the
//! fit/fill geometry transform.
//!
//! Every filter is a pure function over [`Frame`] buffers, so the compositor
//! output is testable without a camera or a display. Scaling goes through the
//! same bicubic path the shared upscaler uses, so a layer resized here is
//! identical to the same resize in the Basic mode.

use super::super::frame::{blend_over, Frame, Rect, R};
use super::super::upscale;
use crate::sr_engine::bicubic_resize_chw;

/// How a layer's pixels are mapped onto its transform box:
/// `Fit` letterboxes (whole picture visible, black bars),
/// `Fill` pillar-crops (box completely covered, edges cut).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FitMode {
    #[default]
    Fit,
    Fill,
}

impl FitMode {
    pub fn name(&self) -> &'static str {
        match self {
            FitMode::Fit => "fit",
            FitMode::Fill => "fill",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "fit" => FitMode::Fit,
            "fill" => FitMode::Fill,
            _ => return None,
        })
    }
}

/// Chroma key: pixels close to the key colour become transparent so the
/// layers below show through. `similarity` and `smoothing` are fractions of
/// the 0..255 colour-distance range: everything within `similarity` of the
/// key is fully keyed out, everything beyond `similarity + smoothing` is
/// fully kept, and the band between ramps linearly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChromaKey {
    pub color: [u8; 4],
    pub similarity: f32,
    pub smoothing: f32,
}

impl Default for ChromaKey {
    fn default() -> Self {
        Self {
            color: [0, 255, 0, 255],
            similarity: 0.2,
            smoothing: 0.1,
        }
    }
}

impl ChromaKey {
    pub fn validate(&self) -> R<()> {
        if !(0.0..=1.0).contains(&self.similarity) || !(0.0..=1.0).contains(&self.smoothing) {
            return Err("Chroma key similarity and smoothing must be between 0 and 1".into());
        }
        Ok(())
    }
}

/// Chebyshev distance between two BGRA pixels over the three colour channels:
/// the maximum per-channel difference, 0..255.
pub fn colour_distance(a: [u8; 4], b: [u8; 4]) -> u32 {
    (a[0] as i32 - b[0] as i32)
        .unsigned_abs()
        .max((a[1] as i32 - b[1] as i32).unsigned_abs())
        .max((a[2] as i32 - b[2] as i32).unsigned_abs())
}

/// Drop the keyed pixels: their alpha becomes 0, their colour is kept so a
/// later un-key restores it. Pixels outside the key keep alpha 255.
pub fn apply_chroma_key(frame: &mut Frame, key: &ChromaKey) {
    let sim = (key.similarity.clamp(0.0, 1.0) * 255.0) as u32;
    let smooth = (key.smoothing.clamp(0.0, 1.0) * 255.0) as u32;
    for pixel in frame.bgra.chunks_exact_mut(4) {
        let colour = [pixel[0], pixel[1], pixel[2], pixel[3]];
        let distance = colour_distance(colour, key.color);
        pixel[3] = if distance <= sim {
            0
        } else if smooth == 0 || distance >= sim + smooth {
            255
        } else {
            ((distance - sim) * 255 / smooth) as u8
        };
    }
}

/// Colour correction: brightness, contrast, gamma and saturation, applied in
/// that order. Neutral values (0, 1, 1, 1) leave every pixel untouched.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorCorrection {
    /// -1..1 additive levels; the extremes move a pixel 128 levels.
    pub brightness: f32,
    /// 0..2 multiplier about mid-grey; 1 is neutral.
    pub contrast: f32,
    /// 0.1..10 tone curve; 1 is neutral.
    pub gamma: f32,
    /// 0..2 colour amount about luma; 1 is neutral, 0 is black and white.
    pub saturation: f32,
}

impl Default for ColorCorrection {
    fn default() -> Self {
        Self {
            brightness: 0.0,
            contrast: 1.0,
            gamma: 1.0,
            saturation: 1.0,
        }
    }
}

impl ColorCorrection {
    pub fn is_neutral(&self) -> bool {
        self.brightness == 0.0 && self.contrast == 1.0 && self.gamma == 1.0 && self.saturation == 1.0
    }

    pub fn validate(&self) -> R<()> {
        if !(-1.0..=1.0).contains(&self.brightness) {
            return Err("Colour brightness must be between -1 and 1".into());
        }
        if !(0.0..=2.0).contains(&self.contrast) {
            return Err("Colour contrast must be between 0 and 2".into());
        }
        if !(0.1..=10.0).contains(&self.gamma) {
            return Err("Colour gamma must be between 0.1 and 10".into());
        }
        if !(0.0..=2.0).contains(&self.saturation) {
            return Err("Colour saturation must be between 0 and 2".into());
        }
        Ok(())
    }
}

/// Rec. 601 luma weights, the same the analysis module uses.
fn luma_of(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

pub fn apply_color_correction(frame: &mut Frame, cc: &ColorCorrection) {
    if cc.is_neutral() {
        return;
    }
    let brightness = cc.brightness.clamp(-1.0, 1.0);
    let contrast = cc.contrast.clamp(0.0, 2.0);
    let gamma = cc.gamma.clamp(0.1, 10.0);
    let saturation = cc.saturation.clamp(0.0, 2.0);
    for pixel in frame.bgra.chunks_exact_mut(4) {
        let mut channels = [pixel[0] as f32, pixel[1] as f32, pixel[2] as f32];
        for value in channels.iter_mut() {
            // Brightness, then contrast about mid-grey, then gamma.
            *value = *value + brightness * 128.0;
            *value = (*value - 128.0) * contrast + 128.0;
            *value = 255.0 * (*value / 255.0).powf(1.0 / gamma);
        }
        // Saturation about luma.
        let luma = luma_of(channels[0], channels[1], channels[2]);
        for value in channels.iter_mut() {
            *value = luma + (*value - luma) * saturation;
            *value = value.round().clamp(0.0, 255.0);
        }
        pixel[0] = channels[0] as u8;
        pixel[1] = channels[1] as u8;
        pixel[2] = channels[2] as u8;
    }
}

/// Resize through the shared bicubic path: the identical filter the upscaler
/// module runs, so both modes upscale the same way.
fn resize(frame: &Frame, width: u32, height: u32) -> R<Frame> {
    if width == 0 || height == 0 {
        return Err("The target box is empty".into());
    }
    let rgb = upscale::bgra_to_rgb24(frame);
    let src = upscale::rgb24_to_chw(&rgb, frame.width as usize, frame.height as usize);
    let dst = bicubic_resize_chw(
        &src,
        3,
        frame.height as usize,
        frame.width as usize,
        height as usize,
        width as usize,
    );
    let out_rgb = upscale::chw_to_rgb24(&dst, width as usize, height as usize);
    Frame::from_bgra(width, height, frame.pts_ms, upscale::rgb24_to_bgra(&out_rgb))
}

/// Map one frame onto a target box. `Fit` scales the whole picture inside the
/// box and pads the remainder black; `Fill` scales to cover the box and
/// centre-crops the overflow. Frames already at the target size come back
/// unchanged.
pub fn fit_frame(frame: &Frame, target: (u32, u32), mode: FitMode) -> R<Frame> {
    let (tw, th) = target;
    if tw == 0 || th == 0 {
        return Err("The target box is empty".into());
    }
    if frame.width == 0 || frame.height == 0 {
        return Err("Cannot fit an empty frame".into());
    }
    if frame.width == tw && frame.height == th {
        return Ok(frame.clone());
    }
    let sw = frame.width as f32;
    let sh = frame.height as f32;
    match mode {
        FitMode::Fit => {
            let scale = (tw as f32 / sw).min(th as f32 / sh);
            let nw = (sw * scale).round().max(1.0) as u32;
            let nh = (sh * scale).round().max(1.0) as u32;
            let scaled = resize(frame, nw, nh)?;
            // The bars are opaque black: the fitted picture is the whole
            // output, and a letterbox is not a transparent hole.
            let mut out = Frame::solid([0, 0, 0, 255], tw, th, frame.pts_ms);
            blend_over(&mut out, &scaled, ((tw - nw) / 2) as i32, ((th - nh) / 2) as i32);
            Ok(out)
        }
        FitMode::Fill => {
            let scale = (tw as f32 / sw).max(th as f32 / sh);
            let nw = (sw * scale).ceil().max(1.0) as u32;
            let nh = (sh * scale).ceil().max(1.0) as u32;
            let scaled = resize(frame, nw, nh)?;
            scaled.crop(Rect::new(
                ((nw - tw) / 2) as i32,
                ((nh - th) / 2) as i32,
                tw,
                th,
            ))
        }
    }
}

/// Crop/Pad filter trimming edges before scaling onto the canvas.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CropPad {
    pub left: u32,
    pub right: u32,
    pub top: u32,
    pub bottom: u32,
}

impl CropPad {
    pub fn is_empty(&self) -> bool {
        self.left == 0 && self.right == 0 && self.top == 0 && self.bottom == 0
    }
}

pub fn apply_crop_pad(frame: &Frame, crop: &CropPad) -> R<Frame> {
    if crop.is_empty() {
        return Ok(frame.clone());
    }
    let keep_w = frame.width.saturating_sub(crop.left.saturating_add(crop.right));
    let keep_h = frame.height.saturating_sub(crop.top.saturating_add(crop.bottom));
    if keep_w == 0 || keep_h == 0 {
        return Err("Crop/Pad filter trims the entire frame away".into());
    }
    frame.crop(Rect::new(crop.left as i32, crop.top as i32, keep_w, keep_h))
}

/// Color key filter: keys out pixels near a target BGRA colour by Euclidean RGB distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorKey {
    pub color: [u8; 4],
    pub similarity: f32,
    pub smoothness: f32,
}

impl Default for ColorKey {
    fn default() -> Self {
        Self {
            color: [0, 255, 0, 255],
            similarity: 0.15,
            smoothness: 0.08,
        }
    }
}

impl ColorKey {
    pub fn validate(&self) -> R<()> {
        if !(0.0..=1.0).contains(&self.similarity) || !(0.0..=1.0).contains(&self.smoothness) {
            return Err("Color key similarity and smoothness must be between 0 and 1".into());
        }
        Ok(())
    }
}

pub fn apply_color_key(frame: &mut Frame, key: &ColorKey) {
    let sim = key.similarity.clamp(0.0, 1.0) * 441.673;
    let smooth = key.smoothness.clamp(0.0, 1.0) * 441.673;
    let kb = f32::from(key.color[0]);
    let kg = f32::from(key.color[1]);
    let kr = f32::from(key.color[2]);
    for px in frame.bgra.chunks_exact_mut(4) {
        let db = f32::from(px[0]) - kb;
        let dg = f32::from(px[1]) - kg;
        let dr = f32::from(px[2]) - kr;
        let dist = (db * db + dg * dg + dr * dr).sqrt();
        let alpha_factor = if dist <= sim {
            0.0
        } else if smooth <= 1e-4 || dist >= sim + smooth {
            1.0
        } else {
            (dist - sim) / smooth
        };
        px[3] = (f32::from(px[3]) * alpha_factor).round().clamp(0.0, 255.0) as u8;
    }
}

/// Luma key filter: keys out pixels outside `[luma_min, luma_max]` with feathered edges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LumaKey {
    pub luma_min: f32,
    pub luma_max: f32,
    pub smooth_min: f32,
    pub smooth_max: f32,
}

impl Default for LumaKey {
    fn default() -> Self {
        Self {
            luma_min: 0.0,
            luma_max: 1.0,
            smooth_min: 0.0,
            smooth_max: 0.0,
        }
    }
}

impl LumaKey {
    pub fn validate(&self) -> R<()> {
        if !(0.0..=1.0).contains(&self.luma_min)
            || !(0.0..=1.0).contains(&self.luma_max)
            || self.luma_min > self.luma_max
            || !(0.0..=1.0).contains(&self.smooth_min)
            || !(0.0..=1.0).contains(&self.smooth_max)
        {
            return Err("Luma key thresholds and smoothing must lie in 0..=1 with min <= max".into());
        }
        Ok(())
    }
}

pub fn apply_luma_key(frame: &mut Frame, key: &LumaKey) {
    for px in frame.bgra.chunks_exact_mut(4) {
        let luma = (0.114 * f32::from(px[0]) + 0.587 * f32::from(px[1]) + 0.299 * f32::from(px[2])) / 255.0;
        let lo_a = if luma < key.luma_min {
            0.0
        } else if key.smooth_min > 1e-4 && luma < key.luma_min + key.smooth_min {
            (luma - key.luma_min) / key.smooth_min
        } else {
            1.0
        };
        let hi_a = if luma > key.luma_max {
            0.0
        } else if key.smooth_max > 1e-4 && luma > key.luma_max - key.smooth_max {
            (key.luma_max - luma) / key.smooth_max
        } else {
            1.0
        };
        let keep = lo_a.min(hi_a).clamp(0.0, 1.0);
        px[3] = (f32::from(px[3]) * keep).round().clamp(0.0, 255.0) as u8;
    }
}

/// 3x3 unsharp-mask sharpen filter (`strength` in `0.0..=1.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sharpen {
    pub strength: f32,
}

impl Sharpen {
    pub fn validate(&self) -> R<()> {
        if !(0.0..=1.0).contains(&self.strength) {
            return Err("Sharpen strength must be between 0 and 1".into());
        }
        Ok(())
    }
}

pub fn apply_sharpen(frame: &mut Frame, sharpen: &Sharpen) {
    let s = sharpen.strength.clamp(0.0, 1.0);
    if s <= 1e-4 || frame.width < 3 || frame.height < 3 {
        return;
    }
    let w = frame.width as usize;
    let h = frame.height as usize;
    let src = frame.bgra.clone();
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = (y * w + x) * 4;
            for c in 0..3 {
                let center = f32::from(src[idx + c]);
                let avg = (f32::from(src[((y - 1) * w + x) * 4 + c])
                    + f32::from(src[((y + 1) * w + x) * 4 + c])
                    + f32::from(src[(y * w + (x - 1)) * 4 + c])
                    + f32::from(src[(y * w + (x + 1)) * 4 + c]))
                    * 0.25;
                let sharp = center + (center - avg) * (s * 2.0);
                frame.bgra[idx + c] = sharp.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Separable box blur filter (`radius` in `0..=32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blur {
    pub radius: u32,
}

impl Blur {
    pub fn validate(&self) -> R<()> {
        if self.radius > 32 {
            return Err("Blur radius must be at most 32".into());
        }
        Ok(())
    }
}

pub fn apply_blur(frame: &mut Frame, blur: &Blur) {
    let r = blur.radius.min(32) as isize;
    if r == 0 || frame.width == 0 || frame.height == 0 {
        return;
    }
    let w = frame.width as usize;
    let h = frame.height as usize;
    let mut tmp = vec![0u8; frame.bgra.len()];
    let denom = (2 * r + 1) as u32;
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0u32; 4];
            for dx in -r..=r {
                let sx = (x as isize + dx).clamp(0, (w - 1) as isize) as usize;
                let p = (y * w + sx) * 4;
                for c in 0..4 {
                    sum[c] += u32::from(frame.bgra[p + c]);
                }
            }
            let d = (y * w + x) * 4;
            for c in 0..4 {
                tmp[d + c] = (sum[c] / denom) as u8;
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0u32; 4];
            for dy in -r..=r {
                let sy = (y as isize + dy).clamp(0, (h - 1) as isize) as usize;
                let p = (sy * w + x) * 4;
                for c in 0..4 {
                    sum[c] += u32::from(tmp[p + c]);
                }
            }
            let d = (y * w + x) * 4;
            for c in 0..4 {
                frame.bgra[d + c] = (sum[c] / denom) as u8;
            }
        }
    }
}

/// Looping scroll filter (pixels per second) for tickers and banners.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Scroll {
    pub speed_x: f32,
    pub speed_y: f32,
}

impl Scroll {
    pub fn validate(&self) -> R<()> {
        if !self.speed_x.is_finite() || !self.speed_y.is_finite() {
            return Err("Scroll speeds must be finite".into());
        }
        Ok(())
    }
}

pub fn apply_scroll(frame: &mut Frame, scroll: &Scroll, pts_ms: u64) {
    if scroll.speed_x.abs() < 1e-4 && scroll.speed_y.abs() < 1e-4 {
        return;
    }
    let w = frame.width as i64;
    let h = frame.height as i64;
    if w == 0 || h == 0 {
        return;
    }
    let sec = (pts_ms as f64) / 1000.0;
    let ox = ((scroll.speed_x as f64 * sec).round() as i64).rem_euclid(w) as usize;
    let oy = ((scroll.speed_y as f64 * sec).round() as i64).rem_euclid(h) as usize;
    if ox == 0 && oy == 0 {
        return;
    }
    let src = frame.bgra.clone();
    let wu = w as usize;
    let hu = h as usize;
    for y in 0..hu {
        let sy = (y + oy) % hu;
        for x in 0..wu {
            let sx = (x + ox) % wu;
            let s = (sy * wu + sx) * 4;
            let d = (y * wu + x) * 4;
            frame.bgra[d..d + 4].copy_from_slice(&src[s..s + 4]);
        }
    }
}

/// Layer compositing blend mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlendMode {
    #[default]
    Normal,
    Additive,
    Multiply,
    Screen,
}

impl BlendMode {
    pub fn name(&self) -> &'static str {
        match self {
            BlendMode::Normal => "normal",
            BlendMode::Additive => "additive",
            BlendMode::Multiply => "multiply",
            BlendMode::Screen => "screen",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "normal" => BlendMode::Normal,
            "additive" | "add" => BlendMode::Additive,
            "multiply" => BlendMode::Multiply,
            "screen" => BlendMode::Screen,
            _ => return None,
        })
    }
}

pub fn apply_opacity(frame: &mut Frame, opacity: f32) {
    let op = opacity.clamp(0.0, 1.0);
    if (op - 1.0).abs() <= 1e-4 {
        return;
    }
    for px in frame.bgra.chunks_exact_mut(4) {
        px[3] = (f32::from(px[3]) * op).round().clamp(0.0, 255.0) as u8;
    }
}

pub fn apply_flip(frame: &mut Frame, flip_h: bool, flip_v: bool) {
    if !flip_h && !flip_v {
        return;
    }
    let w = frame.width as usize;
    let h = frame.height as usize;
    let src = frame.bgra.clone();
    for y in 0..h {
        let sy = if flip_v { h - 1 - y } else { y };
        for x in 0..w {
            let sx = if flip_h { w - 1 - x } else { x };
            let s = (sy * w + sx) * 4;
            let d = (y * w + x) * 4;
            frame.bgra[d..d + 4].copy_from_slice(&src[s..s + 4]);
        }
    }
}

pub fn blend_over_with_mode(
    canvas: &mut Frame,
    overlay: &Frame,
    ox: i32,
    oy: i32,
    mode: BlendMode,
) {
    if mode == BlendMode::Normal {
        blend_over(canvas, overlay, ox, oy);
        return;
    }
    let cw = canvas.width as i32;
    let ch = canvas.height as i32;
    for y in 0..overlay.height as i32 {
        let dy = oy + y;
        if dy < 0 || dy >= ch {
            continue;
        }
        for x in 0..overlay.width as i32 {
            let dx = ox + x;
            if dx < 0 || dx >= cw {
                continue;
            }
            let src = overlay.pixel(x as u32, y as u32);
            let a = f32::from(src[3]) / 255.0;
            if a <= 0.0 {
                continue;
            }
            let dst = canvas.pixel(dx as u32, dy as u32);
            let mut out = [0u8; 4];
            for c in 0..3 {
                let s = f32::from(src[c]) / 255.0;
                let d = f32::from(dst[c]) / 255.0;
                let blended = match mode {
                    BlendMode::Normal => s,
                    BlendMode::Additive => (d + s).min(1.0),
                    BlendMode::Multiply => d * s,
                    BlendMode::Screen => 1.0 - (1.0 - d) * (1.0 - s),
                };
                let mixed = d * (1.0 - a) + blended * a;
                out[c] = (mixed * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            out[3] = 255;
            canvas.set_pixel(dx as u32, dy as u32, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_with(color: [u8; 4], width: u32, height: u32) -> Frame {
        Frame::solid(color, width, height, 77)
    }

    #[test]
    fn fit_mode_names_round_trip() {
        assert_eq!(FitMode::parse(FitMode::Fit.name()), Some(FitMode::Fit));
        assert_eq!(FitMode::parse(FitMode::Fill.name()), Some(FitMode::Fill));
        assert_eq!(FitMode::parse("squash"), None);
        assert_eq!(FitMode::default(), FitMode::Fit);
    }

    #[test]
    fn chroma_key_drops_the_key_colour_and_keeps_the_rest() {
        let key = ChromaKey::default();
        assert!(key.validate().is_ok());
        let mut frame = frame_with([0, 255, 0, 255], 8, 8);
        // A red square inside the green field.
        for y in 2..6 {
            for x in 2..6 {
                frame.set_pixel(x, y, [255, 0, 0, 255]);
            }
        }
        apply_chroma_key(&mut frame, &key);
        assert_eq!(frame.pixel(0, 0)[3], 0, "pure key colour must be keyed out");
        assert_eq!(frame.pixel(3, 3)[3], 255, "distant colour must survive");
        // The key colour itself is preserved underneath the dead alpha.
        assert_eq!(frame.pixel(0, 0), [0, 255, 0, 0]);
    }

    #[test]
    fn chroma_key_ramps_across_the_smoothing_band() {
        let key = ChromaKey {
            color: [0, 255, 0, 255],
            similarity: 0.2,
            smoothing: 0.2,
        };
        let mut frame = Frame::new(4, 4, 0);
        // Distance 51 (similarity edge) -> alpha 0; distance 102 (sim+smooth)
        // -> alpha 255; the middle ramps.
        frame.set_pixel(0, 0, [51, 255, 0, 255]);
        frame.set_pixel(1, 0, [102, 255, 0, 255]);
        frame.set_pixel(2, 0, [76, 255, 0, 255]);
        frame.set_pixel(3, 0, [0, 255, 0, 255]);
        apply_chroma_key(&mut frame, &key);
        assert_eq!(frame.pixel(0, 0)[3], 0);
        assert_eq!(frame.pixel(1, 0)[3], 255);
        let ramp = frame.pixel(2, 0)[3];
        assert!(ramp > 0 && ramp < 255, "the smoothing band must ramp, got {ramp}");
        // Zero smoothing is a hard cut.
        let hard = ChromaKey {
            color: [0, 255, 0, 255],
            similarity: 0.2,
            smoothing: 0.0,
        };
        let mut cut = Frame::new(2, 1, 0);
        cut.set_pixel(0, 0, [51, 255, 0, 255]);
        cut.set_pixel(1, 0, [52, 255, 0, 255]);
        apply_chroma_key(&mut cut, &hard);
        assert_eq!(cut.pixel(0, 0)[3], 0);
        assert_eq!(cut.pixel(1, 0)[3], 255);
    }

    #[test]
    fn chroma_key_validate_refuses_out_of_range() {
        let mut key = ChromaKey::default();
        assert!(key.validate().is_ok());
        key.similarity = 1.5;
        assert!(key.validate().is_err());
        key.similarity = 0.2;
        key.smoothing = -0.1;
        assert!(key.validate().is_err());
    }

    #[test]
    fn neutral_colour_correction_is_the_identity() {
        let mut frame = Frame::new(4, 4, 0);
        frame.set_pixel(0, 0, [10, 200, 30, 255]);
        frame.set_pixel(1, 0, [255, 128, 0, 255]);
        let before = frame.clone();
        apply_color_correction(&mut frame, &ColorCorrection::default());
        assert_eq!(frame, before);
        // An almost-neutral correction stays within a rounding level.
        let near = ColorCorrection {
            brightness: 0.0,
            contrast: 1.0,
            gamma: 1.0000001,
            saturation: 1.0,
        };
        apply_color_correction(&mut frame, &near);
        for (a, b) in frame.bgra.iter().zip(before.bgra.iter()) {
            assert!(a.abs_diff(*b) <= 1);
        }
    }

    #[test]
    fn colour_correction_moves_brightness_contrast_saturation_gamma() {
        let mut frame = frame_with([100, 100, 100, 255], 4, 4);
        apply_color_correction(
            &mut frame,
            &ColorCorrection {
                brightness: 0.5,
                ..ColorCorrection::default()
            },
        );
        // +0.5 brightness adds 64 levels.
        assert_eq!(frame.pixel(0, 0), [164, 164, 164, 255]);

        let mut frame = frame_with([64, 64, 64, 255], 2, 2);
        apply_color_correction(
            &mut frame,
            &ColorCorrection {
                contrast: 2.0,
                ..ColorCorrection::default()
            },
        );
        // (64-128)*2+128 = 0: dark doubles its distance from mid-grey.
        assert_eq!(frame.pixel(0, 0), [0, 0, 0, 255]);

        let mut frame = frame_with([200, 50, 50, 255], 2, 2);
        apply_color_correction(
            &mut frame,
            &ColorCorrection {
                saturation: 0.0,
                ..ColorCorrection::default()
            },
        );
        // Full desaturation: every channel becomes the luma.
        let p = frame.pixel(0, 0);
        assert_eq!(p[0], p[1]);
        assert_eq!(p[1], p[2]);

        let mut frame = frame_with([64, 64, 64, 255], 2, 2);
        apply_color_correction(
            &mut frame,
            &ColorCorrection {
                gamma: 2.0,
                ..ColorCorrection::default()
            },
        );
        // gamma 2 brightens mid-tones: 255*(64/255)^0.5 is above 64.
        assert!(frame.pixel(0, 0)[0] > 64);

        let mut bad = ColorCorrection::default();
        assert!(bad.validate().is_ok());
        bad.brightness = 1.5;
        assert!(bad.validate().is_err());
        bad.brightness = 0.0;
        bad.contrast = 3.0;
        assert!(bad.validate().is_err());
        bad.contrast = 1.0;
        bad.gamma = 0.05;
        assert!(bad.validate().is_err());
        bad.gamma = 1.0;
        bad.saturation = 2.5;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn fit_letterboxes_and_fill_crops() {
        // A 4:3 source: red on the left half, green on the right half.
        let mut source = Frame::solid([0, 255, 0, 255], 40, 30, 9);
        for y in 0..30 {
            for x in 0..20 {
                source.set_pixel(x, y, [255, 0, 0, 255]);
            }
        }
        let fitted = fit_frame(&source, (32, 18), FitMode::Fit).unwrap();
        assert_eq!((fitted.width, fitted.height), (32, 18));
        assert_eq!(fitted.pts_ms, 9, "the presentation timestamp must survive");
        // 4:3 is narrower than 16:9, so the whole picture is kept and the
        // bars are on the sides: the picture is 24 wide, centred, with four
        // black pixels of bar at each end.
        assert_eq!(fitted.pixel(2, 9), [0, 0, 0, 255], "the left bar must be black");
        assert_eq!(fitted.pixel(30, 9), [0, 0, 0, 255], "the right bar must be black");
        assert_eq!(fitted.pixel(0, 0), [0, 0, 0, 255], "the left bar must be black");
        // Inside the picture the source halves keep their colours.
        assert_eq!(fitted.pixel(8, 9), [255, 0, 0, 255], "the red half must survive");
        assert_eq!(fitted.pixel(22, 9), [0, 255, 0, 255], "the green half must survive");

        // Fill into the same box: the picture covers the box, so no bar is
        // left anywhere.
        let filled = fit_frame(&source, (32, 18), FitMode::Fill).unwrap();
        assert_eq!((filled.width, filled.height), (32, 18));
        for y in 0..18 {
            for x in 0..32 {
                assert_ne!(filled.pixel(x, y), [0, 0, 0, 255], "fill must leave no bars");
            }
        }
        assert_eq!(filled.pixel(8, 9), [255, 0, 0, 255]);
        assert_eq!(filled.pixel(24, 9), [0, 255, 0, 255]);
    }

    #[test]
    fn fit_is_identity_at_target_size_and_refuses_empty_boxes() {
        let source = frame_with([1, 2, 3, 255], 16, 9);
        let same = fit_frame(&source, (16, 9), FitMode::Fit).unwrap();
        assert_eq!(same, source);
        let same_fill = fit_frame(&source, (16, 9), FitMode::Fill).unwrap();
        assert_eq!(same_fill, source);
        assert!(fit_frame(&source, (0, 9), FitMode::Fit).is_err());
        assert!(fit_frame(&source, (16, 0), FitMode::Fill).is_err());
        // Downscaling keeps the aspect: 16:9 source into an 8x8 box letterboxes.
        let small = fit_frame(&source, (8, 8), FitMode::Fit).unwrap();
        assert_eq!((small.width, small.height), (8, 8));
        // The picture inside is 8 wide and 4 or 5 tall, centred.
        let mut rows_with_picture = 0;
        for y in 0..8 {
            if small.pixel(4, y) != [0, 0, 0, 255] {
                rows_with_picture += 1;
            }
        }
        assert!((4..=5).contains(&rows_with_picture), "got {rows_with_picture} picture rows");
    }
}
