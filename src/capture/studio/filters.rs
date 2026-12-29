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
use disc_library::chroma_key::{KeyColor, KeySpace, MattePreview, Spill, SpillMode};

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
/// layers below show through. Every control is a runtime setting - the key
/// colour or colours, the space the distance is measured in, the similarity
/// and smoothness shares, the black and white clips, the shadow and highlight
/// lifts, the edge choke and feather, the spill suppression, the alpha matte
/// preview and the worker count - and the measurement, the ramp and the edge
/// work are the shared keying engine's, so a layer keyed here keys exactly as
/// a picture keyed through the offline chain does.
#[derive(Clone, Debug, PartialEq)]
pub struct ChromaKey {
    /// The primary key colour, in the frame's own channel order.
    pub color: [u8; 4],
    /// Further key colours keyed out beside the primary one.
    pub colours: Vec<[u8; 4]>,
    /// The space the key distance is measured in.
    pub space: KeySpace,
    /// The distance at which a pixel starts to be kept.
    pub similarity: f32,
    /// The distance band over which a pixel ramps from keyed out to kept.
    pub smoothing: f32,
    /// Whether the matte is inverted before anything else reads it.
    pub invert: bool,
    /// The matte level below which a pixel is forced fully keyed out.
    pub clip_black: f32,
    /// The matte level above which a pixel is forced fully kept.
    pub clip_white: f32,
    /// How much a dark pixel's matte is raised.
    pub shadow: f32,
    /// How much a bright pixel's matte is raised.
    pub highlight: f32,
    /// How many pixels the matte edge is eroded or dilated, signed.
    pub choke: f32,
    /// How many pixels the matte edge is blurred over.
    pub feather: f32,
    /// Which colour the spill suppression pulls out.
    pub spill_mode: SpillMode,
    /// How much of the spill the suppression removes.
    pub spill_strength: f32,
    /// Which of the keyed picture and the alpha matte is written out.
    pub preview: MattePreview,
    /// How many bands the picture is keyed in. Zero lets the engine choose.
    pub workers: usize,
}

impl Default for ChromaKey {
    fn default() -> Self {
        Self {
            color: [0, 255, 0, 255],
            colours: Vec::new(),
            space: KeySpace::Chebyshev,
            similarity: 0.2,
            smoothing: 0.1,
            invert: false,
            clip_black: 0.0,
            clip_white: 1.0,
            shadow: 0.0,
            highlight: 0.0,
            choke: 0.0,
            feather: 0.0,
            spill_mode: SpillMode::default(),
            spill_strength: 0.0,
            preview: MattePreview::default(),
            workers: 0,
        }
    }
}

/// One key colour in the frame's own channel order, as the engine holds it.
fn key_colour(colour: [u8; 4]) -> KeyColor {
    KeyColor {
        r: colour[2],
        g: colour[1],
        b: colour[0],
    }
}

impl ChromaKey {
    /// The control set the shared keying engine runs this layer with.
    pub fn settings(&self) -> disc_library::chroma_key::Settings {
        let mut keys = Vec::with_capacity(self.colours.len() + 1);
        keys.push(key_colour(self.color));
        for colour in &self.colours {
            keys.push(key_colour(*colour));
        }
        disc_library::chroma_key::Settings {
            enabled: true,
            space: self.space,
            keys,
            similarity: self.similarity,
            smoothness: self.smoothing,
            invert: self.invert,
            clip_black: self.clip_black,
            clip_white: self.clip_white,
            shadow: self.shadow,
            highlight: self.highlight,
            choke: self.choke,
            feather: self.feather,
            spill: Spill {
                mode: self.spill_mode,
                strength: self.spill_strength,
            },
            preview: self.preview,
            workers: self.workers,
        }
    }

    /// Build the shared keying engine control set under `policy`, reserving the
    /// key-colour list before allocating and returning its active memory lease.
    pub fn try_settings_with_policy_leased(
        &self,
        policy: &disc_library::memory_budget::BudgetPolicy,
    ) -> R<(
        disc_library::chroma_key::Settings,
        disc_library::memory_budget::DispatchLease,
    )> {
        let count = self
            .colours
            .len()
            .checked_add(1)
            .ok_or("Chroma key colour list length overflows")?;
        let key_bytes = u64::try_from(
            count
                .checked_mul(std::mem::size_of::<KeyColor>())
                .ok_or("Chroma key colour list byte size overflows")?,
        )
        .map_err(|_| "Chroma key colour list byte size overflows".to_owned())?;
        let lease = disc_library::memory_budget::reserve_dispatch(policy, key_bytes, None)
            .map_err(|err| {
                format!(
                    "Layer chroma key colour list ({count} entries, {key_bytes} bytes) requires {key_bytes} bytes under the {} memory policy: {err}",
                    policy.mode.label()
                )
            })?;
        let mut keys = Vec::new();
        keys.try_reserve_exact(count)
            .map_err(|err| format!("Layer chroma key could not allocate colour list: {err}"))?;
        keys.push(key_colour(self.color));
        for colour in &self.colours {
            keys.push(key_colour(*colour));
        }
        let settings = disc_library::chroma_key::Settings {
            enabled: true,
            space: self.space,
            keys,
            similarity: self.similarity,
            smoothness: self.smoothing,
            invert: self.invert,
            clip_black: self.clip_black,
            clip_white: self.clip_white,
            shadow: self.shadow,
            highlight: self.highlight,
            choke: self.choke,
            feather: self.feather,
            spill: Spill {
                mode: self.spill_mode,
                strength: self.spill_strength,
            },
            preview: self.preview,
            workers: self.workers,
        };
        settings.validate()?;
        Ok((settings, lease))
    }

    pub fn validate(&self) -> R<()> {
        let check_only = disc_library::chroma_key::Settings {
            enabled: true,
            space: self.space,
            keys: vec![key_colour(self.color)],
            similarity: self.similarity,
            smoothness: self.smoothing,
            invert: self.invert,
            clip_black: self.clip_black,
            clip_white: self.clip_white,
            shadow: self.shadow,
            highlight: self.highlight,
            choke: self.choke,
            feather: self.feather,
            spill: Spill {
                mode: self.spill_mode,
                strength: self.spill_strength,
            },
            preview: self.preview,
            workers: self.workers,
        };
        check_only.validate()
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

/// Drop the keyed pixels under the active memory policy, returning a scoped
/// error if the keyer working buffers cannot be reserved.
pub fn try_apply_chroma_key(
    frame: &mut Frame,
    key: &ChromaKey,
) -> R<disc_library::chroma_key::KeyReport> {
    let policy = disc_library::memory_budget::shared_system_policy();
    let (settings, _key_list_lease) = key.try_settings_with_policy_leased(&policy)?;
    disc_library::chroma_key::try_key_bytes_with_policy(
        &mut frame.bgra,
        frame.width as usize,
        frame.height as usize,
        true,
        &settings,
        &policy,
    )
}

/// Drop the keyed pixels: their alpha becomes the matte the engine measured,
/// their colour is kept so a later un-key restores it. Pixels outside the key
/// keep the alpha they carried.
pub fn apply_chroma_key(frame: &mut Frame, key: &ChromaKey) {
    let _ = try_apply_chroma_key(frame, key);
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
        self.brightness == 0.0
            && self.contrast == 1.0
            && self.gamma == 1.0
            && self.saturation == 1.0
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
    Frame::from_bgra(
        width,
        height,
        frame.pts_ms,
        upscale::rgb24_to_bgra(&out_rgb),
    )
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
            blend_over(
                &mut out,
                &scaled,
                ((tw - nw) / 2) as i32,
                ((th - nh) / 2) as i32,
            );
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
            ..ChromaKey::default()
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
        assert!(
            ramp > 0 && ramp < 255,
            "the smoothing band must ramp, got {ramp}"
        );
        // Zero smoothing is a hard cut.
        let hard = ChromaKey {
            color: [0, 255, 0, 255],
            similarity: 0.2,
            smoothing: 0.0,
            ..ChromaKey::default()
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
    fn chroma_key_layer_colour_list_honors_memory_policy_and_yolo() {
        use disc_library::memory_budget::{BudgetPolicy, Ceiling, MemoryCapacity, ResourceMode};
        let key = ChromaKey {
            colours: vec![[0, 255, 0, 255]; 2048],
            ..ChromaKey::default()
        };
        let cap = MemoryCapacity::new(64 << 20, 64 << 20, 0, 0, false);
        let tight_std =
            BudgetPolicy::with_ceiling(ResourceMode::Standard, cap, 0, Ceiling::Bytes(1024));
        let err = key
            .try_settings_with_policy_leased(&tight_std)
            .map(|(s, _)| s)
            .expect_err("Standard 1 KiB ceiling must refuse 2,049-entry layer colour list");
        assert!(err.contains("Standard") && err.contains("ceiling"), "{err}");

        let yolo = BudgetPolicy::with_ceiling(ResourceMode::Yolo, cap, 0, Ceiling::Bytes(1024));
        let (settings, _lease) = key
            .try_settings_with_policy_leased(&yolo)
            .expect("YOLO must remain uncapped for layer colour list");
        assert_eq!(settings.keys.len(), 2049);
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
        assert_eq!(
            fitted.pixel(2, 9),
            [0, 0, 0, 255],
            "the left bar must be black"
        );
        assert_eq!(
            fitted.pixel(30, 9),
            [0, 0, 0, 255],
            "the right bar must be black"
        );
        assert_eq!(
            fitted.pixel(0, 0),
            [0, 0, 0, 255],
            "the left bar must be black"
        );
        // Inside the picture the source halves keep their colours.
        assert_eq!(
            fitted.pixel(8, 9),
            [255, 0, 0, 255],
            "the red half must survive"
        );
        assert_eq!(
            fitted.pixel(22, 9),
            [0, 255, 0, 255],
            "the green half must survive"
        );

        // Fill into the same box: the picture covers the box, so no bar is
        // left anywhere.
        let filled = fit_frame(&source, (32, 18), FitMode::Fill).unwrap();
        assert_eq!((filled.width, filled.height), (32, 18));
        for y in 0..18 {
            for x in 0..32 {
                assert_ne!(
                    filled.pixel(x, y),
                    [0, 0, 0, 255],
                    "fill must leave no bars"
                );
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
        assert!(
            (4..=5).contains(&rows_with_picture),
            "got {rows_with_picture} picture rows"
        );
    }
}
