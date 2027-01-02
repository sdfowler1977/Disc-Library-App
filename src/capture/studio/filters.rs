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

