//! Per-layer picture filters matching the full OBS Studio Filters Guide
//! surface: chroma key (with spill reduction), color key, luma key, color
//! correction (brightness/contrast/gamma/saturation/hue/opacity), 3D `.cube`
//! LUT, crop/pad, scale/aspect ratio, sharpen, scroll, image mask/blend,
//! render delay, HDR tone mapping, blend modes, and fit/fill geometry.
//!
//! Core filter primitives and blend modes are backed directly by the product's
//! [`disc_library::studio_compositor`] module so Studio capture and the
//! compositor share one verified pixel-processing engine.

use std::collections::VecDeque;

use disc_library::studio_compositor as sc;

use super::super::frame::{blend_over, Frame, Rect, R};
use super::super::upscale;
use super::sources::{bgra_frame_to_compositor, compositor_frame_to_bgra, load_image_frame};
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

// ---------------------------------------------------------------------------
// Full OBS Filters Guide parity wired to `disc_library::studio_compositor`
// ---------------------------------------------------------------------------

/// Layer blend mode delegating directly to `studio_compositor::BlendMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LayerBlendMode {
    #[default]
    Normal,
    Add,
    Multiply,
    Screen,
    Overlay,
    Lighten,
    Darken,
    Difference,
}

impl LayerBlendMode {
    pub fn name(self) -> &'static str {
        self.to_compositor().name()
    }

    pub fn parse(name: &str) -> Option<Self> {
        Some(match sc::BlendMode::parse(name)? {
            sc::BlendMode::Normal => Self::Normal,
            sc::BlendMode::Add => Self::Add,
            sc::BlendMode::Multiply => Self::Multiply,
            sc::BlendMode::Screen => Self::Screen,
            sc::BlendMode::Overlay => Self::Overlay,
            sc::BlendMode::Lighten => Self::Lighten,
            sc::BlendMode::Darken => Self::Darken,
            sc::BlendMode::Difference => Self::Difference,
        })
    }

    pub fn to_compositor(self) -> sc::BlendMode {
        match self {
            Self::Normal => sc::BlendMode::Normal,
            Self::Add => sc::BlendMode::Add,
            Self::Multiply => sc::BlendMode::Multiply,
            Self::Screen => sc::BlendMode::Screen,
            Self::Overlay => sc::BlendMode::Overlay,
            Self::Lighten => sc::BlendMode::Lighten,
            Self::Darken => sc::BlendMode::Darken,
            Self::Difference => sc::BlendMode::Difference,
        }
    }
}

/// RGB Color Key filter (OBS Color Key).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorKey {
    pub color: [u8; 4],
    pub similarity: f32,
    pub smoothness: f32,
    pub opacity: f32,
}

impl ColorKey {
    pub fn validate(&self) -> R<()> {
        if !(0.0..=1.0).contains(&self.similarity)
            || !(0.0..=1.0).contains(&self.smoothness)
            || !(0.0..=1.0).contains(&self.opacity)
        {
            return Err("ColorKey similarity, smoothness and opacity must be in 0..=1".into());
        }
        Ok(())
    }
}

/// Luma Key filter (OBS Luma Key).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LumaKey {
    pub luma_min: f32,
    pub luma_min_smooth: f32,
    pub luma_max: f32,
    pub luma_max_smooth: f32,
}

impl LumaKey {
    pub fn validate(&self) -> R<()> {
        for v in [
            self.luma_min,
            self.luma_min_smooth,
            self.luma_max,
            self.luma_max_smooth,
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err("LumaKey parameters must be between 0 and 1".into());
            }
        }
        if self.luma_min > self.luma_max {
            return Err("LumaKey luma_min cannot exceed luma_max".into());
        }
        Ok(())
    }
}

/// Image Mask / Blend filter modes (OBS Image Mask/Blend).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MaskBlendType {
    #[default]
    AlphaColor,
    AlphaChannel,
    Add,
    Subtract,
    Multiply,
}

impl MaskBlendType {
    pub fn name(self) -> &'static str {
        match self {
            Self::AlphaColor => "alpha_color",
            Self::AlphaChannel => "alpha_channel",
            Self::Add => "add",
            Self::Subtract => "subtract",
            Self::Multiply => "multiply",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "alpha_color" => Self::AlphaColor,
            "alpha_channel" => Self::AlphaChannel,
            "add" => Self::Add,
            "subtract" => Self::Subtract,
            "multiply" => Self::Multiply,
            _ => return None,
        })
    }
}

/// HDR Tone Mapping override operator (OBS HDR Tone Mapping).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ToneMapMethod {
    #[default]
    Reinhard,
    Hable,
    MaxRgb,
}

impl ToneMapMethod {
    pub fn name(self) -> &'static str {
        match self {
            Self::Reinhard => "reinhard",
            Self::Hable => "hable",
            Self::MaxRgb => "maxrgb",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "reinhard" => Self::Reinhard,
            "hable" => Self::Hable,
            "maxrgb" => Self::MaxRgb,
            _ => return None,
        })
    }
}

/// Complete ordered OBS-parity video filter chain entry on a Studio scene [`Layer`].
#[derive(Clone, Debug, PartialEq)]
pub enum LayerFilter {
    ChromaKey {
        color: [u8; 4],
        similarity: f32,
        smoothness: f32,
        spill: f32,
        opacity: f32,
    },
    ColorKey(ColorKey),
    LumaKey(LumaKey),
    ColorCorrection {
        brightness: f32,
        contrast: f32,
        saturation: f32,
        gamma: f32,
        hue_shift: f32,
        opacity: f32,
    },
    ApplyLut {
        lut_path: String,
        amount: f32,
    },
    CropPad {
        left: u32,
        top: u32,
        right: u32,
        bottom: u32,
        pad_left: u32,
        pad_top: u32,
        pad_right: u32,
        pad_bottom: u32,
        fill_color: [u8; 4],
    },
    ScaleAspect {
        width: u32,
        height: u32,
        filter: String,
    },
    Sharpen {
        amount: f32,
    },
    Scroll {
        horizontal_speed: f32,
        vertical_speed: f32,
        loop_wrap: bool,
    },
    ImageMaskBlend {
        mode: MaskBlendType,
        mask_path: String,
        color: [u8; 4],
        opacity: f32,
    },
    RenderDelay {
        delay_ms: u32,
    },
    HdrToneMapping {
        method: ToneMapMethod,
        sdr_white_nits: f32,
        hdr_peak_nits: f32,
    },
}

impl LayerFilter {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::ChromaKey { .. } => "chroma_key",
            Self::ColorKey(_) => "color_key",
            Self::LumaKey(_) => "luma_key",
            Self::ColorCorrection { .. } => "color_correction",
            Self::ApplyLut { .. } => "apply_lut",
            Self::CropPad { .. } => "crop_pad",
            Self::ScaleAspect { .. } => "scale_aspect",
            Self::Sharpen { .. } => "sharpen",
            Self::Scroll { .. } => "scroll",
            Self::ImageMaskBlend { .. } => "image_mask_blend",
            Self::RenderDelay { .. } => "render_delay",
            Self::HdrToneMapping { .. } => "hdr_tone_mapping",
        }
    }

    pub fn validate(&self) -> R<()> {
        match self {
            Self::ChromaKey {
                similarity,
                smoothness,
                spill,
                opacity,
                ..
            } => {
                for v in [*similarity, *smoothness, *spill, *opacity] {
                    if !(0.0..=1.0).contains(&v) {
                        return Err("ChromaKey filter values must be in 0..=1".into());
                    }
                }
                Ok(())
            }
            Self::ColorKey(k) => k.validate(),
            Self::LumaKey(k) => k.validate(),
            Self::ColorCorrection {
                brightness,
                contrast,
                saturation,
                gamma,
                hue_shift,
                opacity,
            } => {
                if !(-1.0..=1.0).contains(brightness)
                    || !(0.0..=2.0).contains(contrast)
                    || !(0.0..=2.0).contains(saturation)
                    || !(0.1..=10.0).contains(gamma)
                    || !(-180.0..=180.0).contains(hue_shift)
                    || !(0.0..=1.0).contains(opacity)
                {
                    return Err("ColorCorrection filter parameter out of range".into());
                }
                Ok(())
            }
            Self::ApplyLut { amount, .. } => {
                if !(0.0..=1.0).contains(amount) {
                    return Err("ApplyLut amount must be in 0..=1".into());
                }
                Ok(())
            }
            Self::CropPad { .. } => Ok(()),
            Self::ScaleAspect {
                width,
                height,
                filter,
            } => {
                if *width == 0 || *height == 0 {
                    return Err("ScaleAspect width and height must be positive".into());
                }
                if !matches!(
                    filter.as_str(),
                    "bicubic" | "bilinear" | "lanczos" | "area" | "point"
                ) {
                    return Err(format!("Unknown ScaleAspect filter '{filter}'"));
                }
                Ok(())
            }
            Self::Sharpen { amount } => {
                if !(0.0..=1.0).contains(amount) {
                    return Err("Sharpen amount must be in 0..=1".into());
                }
                Ok(())
            }
            Self::Scroll {
                horizontal_speed,
                vertical_speed,
                ..
            } => {
                if !horizontal_speed.is_finite() || !vertical_speed.is_finite() {
                    return Err("Scroll speeds must be finite".into());
                }
                Ok(())
            }
            Self::ImageMaskBlend { opacity, .. } => {
                if !(0.0..=1.0).contains(opacity) {
                    return Err("ImageMaskBlend opacity must be in 0..=1".into());
                }
                Ok(())
            }
            Self::RenderDelay { delay_ms } => {
                if *delay_ms > 5_000 {
                    return Err("RenderDelay cannot exceed 5000 ms".into());
                }
                Ok(())
            }
            Self::HdrToneMapping {
                sdr_white_nits,
                hdr_peak_nits,
                ..
            } => {
                if *sdr_white_nits <= 0.0 || *hdr_peak_nits <= 0.0 {
                    return Err("HdrToneMapping luminance bounds must be positive".into());
                }
                Ok(())
            }
        }
    }
}

/// Stateful per-layer frame queue implementing OBS Render Delay (`delay_ms`).
#[derive(Default)]
pub struct RenderDelayBuffer {
    queue: VecDeque<Frame>,
}

impl RenderDelayBuffer {
    pub fn push_and_pop(&mut self, frame: Frame, delay_ms: u32) -> Frame {
        if delay_ms == 0 {
            return frame;
        }
        let target_pts = frame.pts_ms.saturating_sub(u64::from(delay_ms));
        self.queue.push_back(frame);
        let mut ready = None;
        while self.queue.len() > 1 && self.queue[0].pts_ms <= target_pts {
            ready = self.queue.pop_front();
        }
        ready.unwrap_or_else(|| self.queue.front().cloned().expect("non-empty delay queue"))
    }
}

/// Apply one [`LayerFilter`] in place, delegating core filter primitives to
/// [`disc_library::studio_compositor`].
pub fn apply_layer_filter(frame: &mut Frame, filter: &LayerFilter) -> R<()> {
    let pts_ms = frame.pts_ms;
    match filter {
        LayerFilter::ChromaKey {
            color,
            similarity,
            smoothness,
            spill,
            opacity,
        } => {
            let mut sc_frame = bgra_frame_to_compositor(frame)?;
            sc::apply_filter(
                &mut sc_frame,
                &sc::Filter::ChromaKey {
                    key: sc::Rgb::from_rgb8([color[2], color[1], color[0]]),
                    similarity: *similarity,
                    smoothness: *smoothness,
                    spill: *spill,
                },
            )?;
            *frame = compositor_frame_to_bgra(&sc_frame, pts_ms)?;
            if *opacity < 1.0 {
                let scale = opacity.clamp(0.0, 1.0);
                for px in frame.bgra.chunks_exact_mut(4) {
                    px[3] = (f32::from(px[3]) * scale).round().clamp(0.0, 255.0) as u8;
                }
            }
            Ok(())
        }
        LayerFilter::ColorKey(k) => {
            let sim = (k.similarity.clamp(0.0, 1.0) * 255.0) as u32;
            let smooth = (k.smoothness.clamp(0.0, 1.0) * 255.0) as u32;
            let op = k.opacity.clamp(0.0, 1.0);
            for px in frame.bgra.chunks_exact_mut(4) {
                let d = colour_distance([px[0], px[1], px[2], px[3]], k.color);
                let kept = if d <= sim {
                    0.0
                } else if smooth == 0 || d >= sim + smooth {
                    1.0
                } else {
                    (d - sim) as f32 / smooth as f32
                };
                px[3] = (f32::from(px[3]) * kept * op).round().clamp(0.0, 255.0) as u8;
            }
            Ok(())
        }
        LayerFilter::LumaKey(k) => {
            if k.luma_max >= 0.999 && k.luma_max_smooth <= 1e-6 {
                let mut sc_frame = bgra_frame_to_compositor(frame)?;
                let low = k.luma_min.clamp(0.0, 1.0);
                let high = (low + k.luma_min_smooth).clamp(low, 1.0);
                sc::apply_filter(&mut sc_frame, &sc::Filter::LumaKey { low, high })?;
                *frame = compositor_frame_to_bgra(&sc_frame, pts_ms)?;
            } else {
                for px in frame.bgra.chunks_exact_mut(4) {
                    let y = sc::Rgb::from_rgb8([px[2], px[1], px[0]]).luma();
                    let lo_keep = if y <= k.luma_min {
                        0.0
                    } else if k.luma_min_smooth <= 1e-6 || y >= k.luma_min + k.luma_min_smooth {
                        1.0
                    } else {
                        (y - k.luma_min) / k.luma_min_smooth
                    };
                    let hi_keep = if y >= k.luma_max {
                        0.0
                    } else if k.luma_max_smooth <= 1e-6 || y <= k.luma_max - k.luma_max_smooth {
                        1.0
                    } else {
                        (k.luma_max - y) / k.luma_max_smooth
                    };
                    let kept = lo_keep.min(hi_keep).clamp(0.0, 1.0);
                    px[3] = (f32::from(px[3]) * kept).round().clamp(0.0, 255.0) as u8;
                }
            }
            Ok(())
        }
        LayerFilter::ColorCorrection {
            brightness,
            contrast,
            saturation,
            gamma,
            hue_shift,
            opacity,
        } => {
            let mut sc_frame = bgra_frame_to_compositor(frame)?;
            sc::apply_filter(
                &mut sc_frame,
                &sc::Filter::ColorCorrection {
                    brightness: *brightness,
                    contrast: *contrast,
                    saturation: *saturation,
                    gamma: *gamma,
                    hue_degrees: *hue_shift,
                },
            )?;
            *frame = compositor_frame_to_bgra(&sc_frame, pts_ms)?;
            if *opacity < 1.0 {
                let scale = opacity.clamp(0.0, 1.0);
                for px in frame.bgra.chunks_exact_mut(4) {
                    px[3] = (f32::from(px[3]) * scale).round().clamp(0.0, 255.0) as u8;
                }
            }
            Ok(())
        }
        LayerFilter::ApplyLut { lut_path, amount } => {
            if lut_path.trim().is_empty() || *amount <= 0.0 {
                return Ok(());
            }
            let text = std::fs::read_to_string(lut_path)
                .map_err(|e| format!("apply_lut: cannot read {lut_path}: {e}"))?;
            let lut = sc::Lut3d::parse_cube(&text)?;
            let orig = frame.bgra.clone();
            let mut sc_frame = bgra_frame_to_compositor(frame)?;
            sc::apply_filter(&mut sc_frame, &sc::Filter::Lut3d { lut })?;
            let mapped = compositor_frame_to_bgra(&sc_frame, pts_ms)?;
            let blend = amount.clamp(0.0, 1.0);
            for (dst, (a, b)) in frame
                .bgra
                .chunks_exact_mut(4)
                .zip(orig.chunks_exact(4).zip(mapped.bgra.chunks_exact(4)))
            {
                for c in 0..3 {
                    dst[c] = (f32::from(a[c]) * (1.0 - blend) + f32::from(b[c]) * blend)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
                dst[3] = a[3];
            }
            Ok(())
        }
        LayerFilter::CropPad {
            left,
            top,
            right,
            bottom,
            pad_left,
            pad_top,
            pad_right,
            pad_bottom,
            fill_color,
        } => {
            let crop_w = frame.width.saturating_sub(left.saturating_add(*right)).max(1);
            let crop_h = frame.height.saturating_sub(top.saturating_add(*bottom)).max(1);
            let crop = (*left > 0 || *top > 0 || *right > 0 || *bottom > 0).then_some(sc::Rect::new(
                (*left).min(frame.width.saturating_sub(1)) as i32,
                (*top).min(frame.height.saturating_sub(1)) as i32,
                crop_w,
                crop_h,
            ));
            let pad = (*pad_left > 0 || *pad_top > 0 || *pad_right > 0 || *pad_bottom > 0).then_some(
                sc::Pad {
                    left: *pad_left,
                    top: *pad_top,
                    right: *pad_right,
                    bottom: *pad_bottom,
                },
            );
            let mut sc_frame = bgra_frame_to_compositor(frame)?;
            sc::apply_filter(
                &mut sc_frame,
                &sc::Filter::CropPad {
                    crop,
                    pad,
                    fill: sc::Rgb::from_rgb8([fill_color[2], fill_color[1], fill_color[0]]),
                },
            )?;
            *frame = compositor_frame_to_bgra(&sc_frame, pts_ms)?;
            Ok(())
        }
        LayerFilter::ScaleAspect {
            width,
            height,
            filter,
        } => {
            if frame.width == *width && frame.height == *height {
                return Ok(());
            }
            if filter == "bicubic" || filter == "lanczos" {
                *frame = resize(frame, *width, *height)?;
            } else {
                let mut sc_frame = bgra_frame_to_compositor(frame)?;
                sc::apply_filter(
                    &mut sc_frame,
                    &sc::Filter::Scale {
                        width: *width,
                        height: *height,
                    },
                )?;
                *frame = compositor_frame_to_bgra(&sc_frame, pts_ms)?;
            }
            Ok(())
        }
        LayerFilter::Sharpen { amount } => {
            if *amount <= 0.0 {
                return Ok(());
            }
            let mut sc_frame = bgra_frame_to_compositor(frame)?;
            sc::apply_filter(&mut sc_frame, &sc::Filter::Sharpen { amount: *amount })?;
            *frame = compositor_frame_to_bgra(&sc_frame, pts_ms)?;
            Ok(())
        }
        LayerFilter::Scroll {
            horizontal_speed,
            vertical_speed,
            loop_wrap,
        } => {
            let secs = pts_ms as f32 / 1000.0;
            let dx = (horizontal_speed * secs).round() as i32;
            let dy = (vertical_speed * secs).round() as i32;
            if dx == 0 && dy == 0 {
                return Ok(());
            }
            let w = frame.width as i32;
            let h = frame.height as i32;
            let src = frame.bgra.clone();
            frame.bgra.fill(0);
            for y in 0..h {
                for x in 0..w {
                    let sx = if *loop_wrap {
                        (x - dx).rem_euclid(w)
                    } else {
                        x - dx
                    };
                    let sy = if *loop_wrap {
                        (y - dy).rem_euclid(h)
                    } else {
                        y - dy
                    };
                    if sx >= 0 && sx < w && sy >= 0 && sy < h {
                        let s_idx = (sy as usize * frame.width as usize + sx as usize) * 4;
                        let d_idx = (y as usize * frame.width as usize + x as usize) * 4;
                        frame.bgra[d_idx..d_idx + 4].copy_from_slice(&src[s_idx..s_idx + 4]);
                    }
                }
            }
            Ok(())
        }
        LayerFilter::ImageMaskBlend {
            mode,
            mask_path,
            color,
            opacity,
        } => {
            let mask_frame = if mask_path.trim().is_empty() {
                None
            } else {
                let loaded = load_image_frame(std::path::Path::new(mask_path), pts_ms)?;
                Some(if loaded.width == frame.width && loaded.height == frame.height {
                    loaded
                } else {
                    resize(&loaded, frame.width, frame.height)?
                })
            };
            let op = opacity.clamp(0.0, 1.0);
            for (i, px) in frame.bgra.chunks_exact_mut(4).enumerate() {
                let m = match &mask_frame {
                    Some(mf) => {
                        let o = i * 4;
                        [mf.bgra[o], mf.bgra[o + 1], mf.bgra[o + 2], mf.bgra[o + 3]]
                    }
                    None => *color,
                };
                match mode {
                    MaskBlendType::AlphaColor => {
                        let luma = sc::Rgb::from_rgb8([m[2], m[1], m[0]]).luma();
                        px[3] = (f32::from(px[3]) * luma * op).round().clamp(0.0, 255.0) as u8;
                    }
                    MaskBlendType::AlphaChannel => {
                        let ma = f32::from(m[3]) / 255.0;
                        px[3] = (f32::from(px[3]) * ma * op).round().clamp(0.0, 255.0) as u8;
                    }
                    MaskBlendType::Add => {
                        for c in 0..3 {
                            px[c] = (f32::from(px[c]) + f32::from(m[c]) * op)
                                .round()
                                .clamp(0.0, 255.0) as u8;
                        }
                    }
                    MaskBlendType::Subtract => {
                        for c in 0..3 {
                            px[c] = (f32::from(px[c]) - f32::from(m[c]) * op)
                                .round()
                                .clamp(0.0, 255.0) as u8;
                        }
                    }
                    MaskBlendType::Multiply => {
                        for c in 0..3 {
                            let mult = (f32::from(m[c]) / 255.0) * op + (1.0 - op);
                            px[c] = (f32::from(px[c]) * mult).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
            Ok(())
        }
        LayerFilter::RenderDelay { .. } => Ok(()),
        LayerFilter::HdrToneMapping {
            method,
            sdr_white_nits,
            hdr_peak_nits,
        } => {
            let ratio = (*hdr_peak_nits / sdr_white_nits.max(1.0)).max(1.0);
            for px in frame.bgra.chunks_exact_mut(4) {
                let rgb = [
                    (f32::from(px[2]) / 255.0).powf(2.2) * ratio,
                    (f32::from(px[1]) / 255.0).powf(2.2) * ratio,
                    (f32::from(px[0]) / 255.0).powf(2.2) * ratio,
                ];
                let mapped = match method {
                    ToneMapMethod::Reinhard => {
                        let scale = 1.0 + 1.0 / (ratio * ratio);
                        [
                            (rgb[0] / (1.0 + rgb[0])) * scale,
                            (rgb[1] / (1.0 + rgb[1])) * scale,
                            (rgb[2] / (1.0 + rgb[2])) * scale,
                        ]
                    }
                    ToneMapMethod::Hable => {
                        let h = |x: f32| -> f32 {
                            ((x * (0.15 * x + 0.05) + 0.004) / (x * (0.15 * x + 0.50) + 0.06))
                                - 0.02 / 0.30
                        };
                        let white = h(ratio).max(1e-5);
                        [h(rgb[0]) / white, h(rgb[1]) / white, h(rgb[2]) / white]
                    }
                    ToneMapMethod::MaxRgb => {
                        let mx = rgb[0].max(rgb[1]).max(rgb[2]).max(1e-5);
                        let target = mx / (1.0 + mx / ratio);
                        let s = target / mx;
                        [rgb[0] * s, rgb[1] * s, rgb[2] * s]
                    }
                };
                px[2] = (mapped[0].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
                px[1] = (mapped[1].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
                px[0] = (mapped[2].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
            }
            Ok(())
        }
    }
}

/// Apply an entire ordered [`LayerFilter`] chain in place.
pub fn apply_layer_filters(frame: &mut Frame, filters: &[LayerFilter]) -> R<()> {
    for filter in filters {
        apply_layer_filter(frame, filter)?;
    }
    Ok(())
}

/// Apply optional flip and rotation transforms via `studio_compositor::apply_transform`.
pub fn apply_layer_geometry(
    frame: &Frame,
    flip_horizontal: bool,
    flip_vertical: bool,
    rotation_degrees: f32,
) -> R<Frame> {
    let mut current = frame.clone();
    if flip_horizontal || flip_vertical {
        let w = current.width as usize;
        let h = current.height as usize;
        let src = current.bgra.clone();
        for y in 0..h {
            let sy = if flip_vertical { h - 1 - y } else { y };
            for x in 0..w {
                let sx = if flip_horizontal { w - 1 - x } else { x };
                let s = (sy * w + sx) * 4;
                let d = (y * w + x) * 4;
                current.bgra[d..d + 4].copy_from_slice(&src[s..s + 4]);
            }
        }
    }
    if rotation_degrees.abs() > 1e-4 {
        let sc_frame = bgra_frame_to_compositor(&current)?;
        let rotated = sc::apply_transform(
            &sc_frame,
            &sc::Transform {
                rotation_degrees,
                ..sc::Transform::default()
            },
        )?;
        current = compositor_frame_to_bgra(&rotated, frame.pts_ms)?;
    }
    Ok(current)
}

/// Composite `layer` over `canvas` at `(offset_x, offset_y)` using the layer's
/// [`LayerBlendMode`] and `opacity`, powered by `studio_compositor::blend_pixel`.
pub fn blend_layer_over(
    canvas: &mut Frame,
    layer: &Frame,
    offset_x: i32,
    offset_y: i32,
    mode: LayerBlendMode,
    opacity: f32,
) {
    if mode == LayerBlendMode::Normal && (opacity - 1.0).abs() < 1e-6 {
        blend_over(canvas, layer, offset_x, offset_y);
        return;
    }
    let sc_mode = mode.to_compositor();
    let op = opacity.clamp(0.0, 1.0);
    for y in 0..layer.height as i32 {
        let cy = offset_y + y;
        if cy < 0 || cy >= canvas.height as i32 {
            continue;
        }
        for x in 0..layer.width as i32 {
            let cx = offset_x + x;
            if cx < 0 || cx >= canvas.width as i32 {
                continue;
            }
            let s = (y as usize * layer.width as usize + x as usize) * 4;
            let d = (cy as usize * canvas.width as usize + cx as usize) * 4;
            let below_rgba = [
                canvas.bgra[d + 2],
                canvas.bgra[d + 1],
                canvas.bgra[d],
                canvas.bgra[d + 3],
            ];
            let above_rgba = [
                layer.bgra[s + 2],
                layer.bgra[s + 1],
                layer.bgra[s],
                layer.bgra[s + 3],
            ];
            let out = sc::blend_pixel(below_rgba, above_rgba, sc_mode, op);
            canvas.bgra[d] = out[2];
            canvas.bgra[d + 1] = out[1];
            canvas.bgra[d + 2] = out[0];
            canvas.bgra[d + 3] = out[3];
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
