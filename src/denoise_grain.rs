//! Deterministic noise suppression and film-grain handling for decoded
//! YUV 4:2:0 pictures: a temporal and spatial bilateral and NL-means-style
//! denoiser, film-grain synthesis and preservation, VHS chroma-bleed
//! cleanup, and MPEG mosquito-noise reduction.
//!
//! Every pass is pure arithmetic over the decoded planes. The same input
//! frames and settings always produce the same output bytes: the loops run
//! in raster order, the weights are plain floating-point functions of the
//! samples, and the synthesized grain is drawn from a stateless hash of the
//! pixel position and the seed, so no clock, address or thread order can
//! change a result. The module launches no external program and holds no
//! unsafe code; it depends on no crate beyond the standard library and the
//! crate's own result type.

type R<T> = Result<T, String>;

/// Processing policy shared by the UI, command line, and frame API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Remove,
    Preserve,
    Synthesize,
}

impl Mode {
    pub fn parse(value: &str) -> R<Self> {
        match value {
            "off" => Ok(Self::Off),
            "remove" => Ok(Self::Remove),
            "preserve" => Ok(Self::Preserve),
            "synthesize" => Ok(Self::Synthesize),
            _ => Err(format!("Unknown denoise grain mode: {value}")),
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Remove => "remove",
            Self::Preserve => "preserve",
            Self::Synthesize => "synthesize",
        }
    }
}

/// Treat interleaved RGB pixels. Geometry and buffer length must agree.
pub fn process_rgb24(width: usize, height: usize, rgb: &mut [u8], mode: Mode) -> R<()> {
    process_interleaved(width, height, rgb, 3, mode)
}

/// Treat interleaved RGBA pixels without changing alpha.
pub fn process_rgba(width: usize, height: usize, rgba: &mut [u8], mode: Mode) -> R<()> {
    process_interleaved(width, height, rgba, 4, mode)
}

fn process_interleaved(
    width: usize,
    height: usize,
    pixels: &mut [u8],
    stride: usize,
    mode: Mode,
) -> R<()> {
    let count = width
        .checked_mul(height)
        .ok_or("Image dimensions overflow")?;
    let expected = count
        .checked_mul(stride)
        .ok_or("Image buffer size overflow")?;
    if width == 0 || height == 0 || pixels.len() != expected {
        return Err(format!(
            "Expected {width}x{height} image with {expected} bytes, received {}",
            pixels.len()
        ));
    }
    if mode == Mode::Off {
        return Ok(());
    }
    let mut frame = YuvFrame::new(width, height);
    for (index, pixel) in pixels.chunks_exact(stride).enumerate() {
        frame.luma[index] =
            ((77u32 * pixel[0] as u32 + 150u32 * pixel[1] as u32 + 29u32 * pixel[2] as u32 + 128)
                >> 8) as u8;
    }
    frame.cb.fill(128);
    frame.cr.fill(128);
    let filtered = denoise(&frame, None, &DenoiseSettings::default())?;
    let result = match mode {
        Mode::Remove => filtered,
        Mode::Preserve | Mode::Synthesize => apply_grain(
            &filtered,
            &frame,
            &GrainSettings {
                policy: if mode == Mode::Preserve {
                    GrainPolicy::Preserve
                } else {
                    GrainPolicy::Synthesize
                },
                ..GrainSettings::default()
            },
        )?,
        Mode::Off => unreachable!(),
    };
    for (index, pixel) in pixels.chunks_exact_mut(stride).enumerate() {
        let delta = result.luma[index] as i16 - frame.luma[index] as i16;
        for channel in &mut pixel[..3] {
            *channel = (*channel as i16 + delta).clamp(0, 255) as u8;
        }
    }
    Ok(())
}

/// A decoded picture: 8-bit luma plus the two chroma planes of a 4:2:0
/// layout, each subsampled by two in both directions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YuvFrame {
    /// The width in pixels.
    pub width: usize,
    /// The height in pixels.
    pub height: usize,
    /// The luma plane, `width * height` samples in raster order.
    pub luma: Vec<u8>,
    /// The blue-difference chroma plane at half resolution.
    pub cb: Vec<u8>,
    /// The red-difference chroma plane at half resolution.
    pub cr: Vec<u8>,
}

impl YuvFrame {
    /// A frame of the given geometry with every plane zeroed.
    pub fn new(width: usize, height: usize) -> Self {
        let (luma_samples, chroma_samples) = Self::plane_sizes(width, height);
        Self {
            width,
            height,
            luma: vec![0; luma_samples],
            cb: vec![0; chroma_samples],
            cr: vec![0; chroma_samples],
        }
    }

    /// A frame of the given geometry filled with one uniform level per plane.
    pub fn solid(width: usize, height: usize, luma: u8, cb: u8, cr: u8) -> Self {
        let (luma_samples, chroma_samples) = Self::plane_sizes(width, height);
        Self {
            width,
            height,
            luma: vec![luma; luma_samples],
            cb: vec![cb; chroma_samples],
            cr: vec![cr; chroma_samples],
        }
    }

    /// The plane sample counts a frame of this geometry carries: the luma
    /// plane holds one sample per pixel, each chroma plane one sample per
    /// two by two block of pixels.
    pub fn plane_sizes(width: usize, height: usize) -> (usize, usize) {
        (
            width.saturating_mul(height),
            ((width + 1) / 2).saturating_mul((height + 1) / 2),
        )
    }

    /// The width of the chroma planes.
    pub fn chroma_width(&self) -> usize {
        (self.width + 1) / 2
    }

    /// The height of the chroma planes.
    pub fn chroma_height(&self) -> usize {
        (self.height + 1) / 2
    }

    /// The geometry check every pass runs before it touches the planes.
    pub fn validate(&self) -> R<()> {
        if self.width == 0 || self.height == 0 {
            return Err(format!(
                "denoise_grain: a frame must carry at least one pixel, got {}x{}",
                self.width, self.height
            ));
        }
        let (luma_samples, chroma_samples) = Self::plane_sizes(self.width, self.height);
        if self.luma.len() != luma_samples {
            return Err(format!(
                "denoise_grain: the luma plane carries {} samples, the {}x{} geometry needs {}",
                self.luma.len(),
                self.width,
                self.height,
                luma_samples
            ));
        }
        if self.cb.len() != chroma_samples {
            return Err(format!(
                "denoise_grain: the cb plane carries {} samples, the {}x{} geometry needs {}",
                self.cb.len(),
                self.width,
                self.height,
                chroma_samples
            ));
        }
        if self.cr.len() != chroma_samples {
            return Err(format!(
                "denoise_grain: the cr plane carries {} samples, the {}x{} geometry needs {}",
                self.cr.len(),
                self.width,
                self.height,
                chroma_samples
            ));
        }
        Ok(())
    }
}

/// The knobs of the denoise pass. Every value is a plain physical quantity:
/// a pixel distance, a spread in pixels, or a spread in 8-bit levels.
#[derive(Clone, Debug)]
pub struct DenoiseSettings {
    /// The half-size of the bilateral neighbourhood in pixels.
    pub spatial_radius: usize,
    /// The spatial spread of the bilateral kernel in pixels.
    pub spatial_sigma: f64,
    /// The range spread of the bilateral kernel in levels; a neighbour whose
    /// level differs from the centre by more than a few of these carries no
    /// weight, which is what keeps edges sharp.
    pub range_sigma: f64,
    /// The half-size of the NL-means patch in pixels.
    pub nl_patch_radius: usize,
    /// The half-extent of the NL-means search window in pixels.
    pub nl_search_radius: usize,
    /// The NL-means fading factor: a patch distance above fading squared
    /// times the patch area carries almost no weight.
    pub nl_fading: f64,
    /// How strongly the temporal estimate replaces the spatial one where the
    /// previous picture contains matching content, from 0 to 1.
    pub temporal_strength: f64,
}

impl Default for DenoiseSettings {
    fn default() -> Self {
        Self {
            spatial_radius: 2,
            spatial_sigma: 1.2,
            range_sigma: 14.0,
            nl_patch_radius: 1,
            nl_search_radius: 2,
            nl_fading: 24.0,
            temporal_strength: 0.7,
        }
    }
}

impl DenoiseSettings {
    fn validate(&self) -> R<()> {
        if self.spatial_sigma <= 0.0 || !self.spatial_sigma.is_finite() {
            return Err("denoise_grain: spatial_sigma must be a positive finite number".into());
        }
        if self.range_sigma <= 0.0 || !self.range_sigma.is_finite() {
            return Err("denoise_grain: range_sigma must be a positive finite number".into());
        }
        if self.nl_fading <= 0.0 || !self.nl_fading.is_finite() {
            return Err("denoise_grain: nl_fading must be a positive finite number".into());
        }
        if !(0.0..=1.0).contains(&self.temporal_strength) {
            return Err("denoise_grain: temporal_strength must be within 0 and 1".into());
        }
        Ok(())
    }
}

/// What the grain pass does with the detail the denoise pass removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrainPolicy {
    /// The denoised picture ships as it is.
    Remove,
    /// The measured detail goes back into the picture at the requested
    /// strength, which preserves the film grain of the source.
    Preserve,
    /// The picture carries grain the denoiser removed, generated from the
    /// seed at the amplitude the source measured.
    Synthesize,
}

/// The knobs of the grain pass.
#[derive(Clone, Debug)]
pub struct GrainSettings {
    /// What the pass does with the removed detail.
    pub policy: GrainPolicy,
    /// The share of the detail put back, or of the generated grain, 0 to 1.
    pub strength: f64,
    /// The seed of the synthesized grain; the same seed always draws the
    /// same grain.
    pub seed: u64,
}

impl Default for GrainSettings {
    fn default() -> Self {
        Self {
            policy: GrainPolicy::Remove,
            strength: 0.6,
            seed: 0x9E3779B9,
        }
    }
}

impl GrainSettings {
    fn validate(&self) -> R<()> {
        if !(0.0..=1.0).contains(&self.strength) {
            return Err("denoise_grain: grain strength must be within 0 and 1".into());
        }
        Ok(())
    }
}

/// The knobs of the VHS chroma-bleed cleanup. VHS records the chroma at a
/// fraction of the luma bandwidth, so colour smears across the edges that
/// carry no colour of their own. The cleanup replaces every chroma sample
/// with the median of the neighbourhood samples that sit on the same side of
/// the luma edges as it does: the luma structure decides the sides, so
/// colour that crossed an edge is outvoted by its own side and pulled back,
/// and the impulse-like colour speckle of the tape is removed on the way.
#[derive(Clone, Debug)]
pub struct ChromaBleedSettings {
    /// The half-size of the chroma neighbourhood in chroma pixels.
    pub radius: usize,
    /// The luma gap, in levels, within which a candidate counts as sitting on
    /// the same side of the luma edges as the sample it would feed.
    pub luma_gate: f64,
}

impl Default for ChromaBleedSettings {
    fn default() -> Self {
        Self {
            radius: 2,
            luma_gate: 64.0,
        }
    }
}

impl ChromaBleedSettings {
    fn validate(&self) -> R<()> {
        if self.luma_gate <= 0.0 || !self.luma_gate.is_finite() {
            return Err(
                "denoise_grain: the chroma luma gate must be a positive finite number".into(),
            );
        }
        Ok(())
    }
}

/// The knobs of the mosquito-noise reduction. MPEG quantisation leaves
/// ringing around hard edges: the samples beside an edge oscillate above and
/// below the level of their own side. The pass finds the strong edges, and
/// pulls every sample of the ring around an edge toward the mean of the band
/// that sits between the sample and the edge on its own side of it.
#[derive(Clone, Debug)]
pub struct MosquitoSettings {
    /// The gradient magnitude, in levels across a four-pixel baseline, at or
    /// above which a sample counts as an edge.
    pub edge_threshold: f64,
    /// The width of the ring around an edge that the pass treats, in pixels.
    pub ring_width: usize,
    /// The share of the deviation from the band mean the pass removes, 0 to 1.
    pub strength: f64,
    /// The deviation from the band mean, in levels, that the pass leaves
    /// alone; it protects the flat regions beside the edge.
    pub deadband: f64,
}

impl Default for MosquitoSettings {
    fn default() -> Self {
        Self {
            edge_threshold: 100.0,
            ring_width: 2,
            strength: 0.8,
            deadband: 2.0,
        }
    }
}

impl MosquitoSettings {
    fn validate(&self) -> R<()> {
        if self.edge_threshold <= 0.0 || !self.edge_threshold.is_finite() {
            return Err(
                "denoise_grain: the edge threshold must be a positive finite number".into(),
            );
        }
        if self.ring_width == 0 {
            return Err("denoise_grain: the ring width must be at least one pixel".into());
        }
        if !(0.0..=1.0).contains(&self.strength) {
            return Err("denoise_grain: the mosquito strength must be within 0 and 1".into());
        }
        if self.deadband < 0.0 || !self.deadband.is_finite() {
            return Err("denoise_grain: the deadband must not be negative".into());
        }
        Ok(())
    }
}

/// One complete restoration profile: the knobs of every pass.
#[derive(Clone, Debug)]
pub struct Profile {
    /// The denoise pass.
    pub denoise: DenoiseSettings,
    /// The grain pass.
    pub grain: GrainSettings,
    /// The chroma-bleed cleanup.
    pub chroma_bleed: ChromaBleedSettings,
    /// The mosquito-noise reduction.
    pub mosquito: MosquitoSettings,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            denoise: DenoiseSettings::default(),
            grain: GrainSettings::default(),
            chroma_bleed: ChromaBleedSettings::default(),
            mosquito: MosquitoSettings::default(),
        }
    }
}

/// A computed level brought back into the 8-bit range: clamped and rounded
/// half away from zero, so the result never depends on the platform.
fn round_clamp(value: f64) -> u8 {
    value.clamp(0.0, 255.0).round() as u8
}

/// The denoise pass of one picture: a spatial bilateral pass over every
/// plane, then the temporal NL-means pass against the previous picture where
/// the previous picture contains matching content. `previous` is the output
/// of the previous picture of the sequence, or None for the first picture,
/// which the pass handles by shipping the spatial result alone.
pub fn denoise(
    frame: &YuvFrame,
    previous: Option<&YuvFrame>,
    settings: &DenoiseSettings,
) -> R<YuvFrame> {
    frame.validate()?;
    settings.validate()?;
    if let Some(prev) = previous {
        prev.validate()?;
        if prev.width != frame.width || prev.height != frame.height {
            return Err(format!(
                "denoise_grain: the previous picture is {}x{}, the current one is {}x{}",
                prev.width, prev.height, frame.width, frame.height
            ));
        }
    }
    // Spatial luma filtering remains deterministic for the CPU baseline.
    let spatial_luma = bilateral_self(
        &frame.luma,
        frame.width,
        frame.height,
        settings.spatial_radius,
        settings.spatial_sigma,
        settings.range_sigma,
    );
    let spatial_cb = bilateral_self(
        &frame.cb,
        frame.chroma_width(),
        frame.chroma_height(),
        settings.spatial_radius,
        settings.spatial_sigma,
        settings.range_sigma,
    );
    let spatial_cr = bilateral_self(
        &frame.cr,
        frame.chroma_width(),
        frame.chroma_height(),
        settings.spatial_radius,
        settings.spatial_sigma,
        settings.range_sigma,
    );
    let Some(prev) = previous else {
        return Ok(YuvFrame {
            width: frame.width,
            height: frame.height,
            luma: spatial_luma,
            cb: spatial_cb,
            cr: spatial_cr,
        });
    };
    let (temporal_luma, quality_luma) = temporal_nl_means(
        &spatial_luma,
        frame.width,
        frame.height,
        &prev.luma,
        settings.nl_patch_radius,
        settings.nl_search_radius,
        settings.nl_fading,
    );
    let (temporal_cb, quality_cb) = temporal_nl_means(
        &spatial_cb,
        frame.chroma_width(),
        frame.chroma_height(),
        &prev.cb,
        settings.nl_patch_radius,
        settings.nl_search_radius,
        settings.nl_fading,
    );
    let (temporal_cr, quality_cr) = temporal_nl_means(
        &spatial_cr,
        frame.chroma_width(),
        frame.chroma_height(),
        &prev.cr,
        settings.nl_patch_radius,
        settings.nl_search_radius,
        settings.nl_fading,
    );
    let mut out = YuvFrame {
        width: frame.width,
        height: frame.height,
        luma: spatial_luma.clone(),
        cb: spatial_cb.clone(),
        cr: spatial_cr.clone(),
    };
    blend_planes(
        &mut out.luma,
        &spatial_luma,
        &temporal_luma,
        &quality_luma,
        settings.temporal_strength,
    );
    blend_planes(
        &mut out.cb,
        &spatial_cb,
        &temporal_cb,
        &quality_cb,
        settings.temporal_strength,
    );
    blend_planes(
        &mut out.cr,
        &spatial_cr,
        &temporal_cr,
        &quality_cr,
        settings.temporal_strength,
    );
    Ok(out)
}

/// One pass of the bilateral filter over a plane: every sample is replaced
/// by the weighted mean of its neighbourhood, where a neighbour's weight is
/// the product of a spatial Gaussian over the distance and a range Gaussian
/// over the level difference. The range term is what keeps an edge sharp:
/// samples across the edge differ enough in level that they carry no weight.
/// Samples outside the picture are replaced by the nearest sample of the
/// picture, so the border behaves like the picture itself.
fn bilateral_self(
    plane: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    spatial_sigma: f64,
    range_sigma: f64,
) -> Vec<u8> {
    let mut out = vec![0u8; plane.len()];
    let two_ss = 2.0 * spatial_sigma * spatial_sigma;
    let two_rr = 2.0 * range_sigma * range_sigma;
    let last_x = width as i64 - 1;
    let last_y = height as i64 - 1;
    for y in 0..height {
        for x in 0..width {
            let centre = plane[y * width + x] as f64;
            let mut acc = 0.0f64;
            let mut weight_sum = 0.0f64;
            for dy in -(radius as i64)..=(radius as i64) {
                let yy = (y as i64 + dy).clamp(0, last_y);
                for dx in -(radius as i64)..=(radius as i64) {
                    let xx = (x as i64 + dx).clamp(0, last_x);
                    let value = plane[yy as usize * width + xx as usize] as f64;
                    let spatial = ((dx * dx + dy * dy) as f64) / two_ss;
                    let range = ((centre - value) * (centre - value)) / two_rr;
                    let weight = (-spatial - range).exp();
                    acc += weight * value;
                    weight_sum += weight;
                }
            }
            out[y * width + x] = round_clamp(acc / weight_sum);
        }
    }
    out
}

/// The temporal NL-means estimate of one plane against the previous picture:
/// every sample is replaced by the weighted mean of the previous picture's
/// samples whose surrounding patches resemble the patch around the sample.
/// The second half of the result is the match quality of every sample — the
/// largest weight the search found — which is near one where the previous
/// picture contains the same content and near zero where it does not, so
/// motion is left alone. Both pictures carry the same geometry.
fn temporal_nl_means(
    current: &[u8],
    width: usize,
    height: usize,
    previous: &[u8],
    patch_radius: usize,
    search_radius: usize,
    fading: f64,
) -> (Vec<u8>, Vec<f64>) {
    let mut out = vec![0u8; current.len()];
    let mut quality = vec![0.0f64; current.len()];
    let patch_area = ((2 * patch_radius + 1) * (2 * patch_radius + 1)) as f64;
    let fading_scale = fading * fading * patch_area;
    let last_x = width as i64 - 1;
    let last_y = height as i64 - 1;
    for y in 0..height {
        for x in 0..width {
            let mut acc = 0.0f64;
            let mut weight_sum = 0.0f64;
            let mut best = 0.0f64;
            for dy in -(search_radius as i64)..=(search_radius as i64) {
                let yy = (y as i64 + dy).clamp(0, last_y);
                for dx in -(search_radius as i64)..=(search_radius as i64) {
                    let xx = (x as i64 + dx).clamp(0, last_x);
                    let mut distance = 0.0f64;
                    for py in -(patch_radius as i64)..=(patch_radius as i64) {
                        let cy = (y as i64 + dy + py).clamp(0, last_y);
                        for px in -(patch_radius as i64)..=(patch_radius as i64) {
                            let cx = (x as i64 + dx + px).clamp(0, last_x);
                            let ay = (y as i64 + py).clamp(0, last_y);
                            let ax = (x as i64 + px).clamp(0, last_x);
                            let a = current[ay as usize * width + ax as usize] as f64;
                            let b = previous[cy as usize * width + cx as usize] as f64;
                            distance += (a - b) * (a - b);
                        }
                    }
                    let weight = (-distance / fading_scale).exp();
                    let candidate = previous[yy as usize * width + xx as usize] as f64;
                    acc += weight * candidate;
                    weight_sum += weight;
                    if weight > best {
                        best = weight;
                    }
                }
            }
            out[y * width + x] = round_clamp(acc / weight_sum);
            quality[y * width + x] = best;
        }
    }
    (out, quality)
}

/// The motion-gated blend: where the match quality is high the temporal
/// estimate replaces the spatial one, and where it is low — motion the
/// previous picture does not contain — the spatial one ships.
fn blend_planes(out: &mut [u8], spatial: &[u8], temporal: &[u8], quality: &[f64], strength: f64) {
    for i in 0..out.len() {
        let weight = (strength * quality[i]).clamp(0.0, 1.0);
        let value = (1.0 - weight) * spatial[i] as f64 + weight * temporal[i] as f64;
        out[i] = round_clamp(value);
    }
}

/// The luma level the chroma sample at (x, y) sits on: the mean of the luma
/// samples of the block the chroma grid covers, clamped at the picture
/// border, where the block collapses onto fewer distinct samples.
fn luma_at_chroma(frame: &YuvFrame, x: usize, y: usize) -> f64 {
    let last_x = frame.width - 1;
    let last_y = frame.height - 1;
    let x0 = (2 * x).min(last_x);
    let y0 = (2 * y).min(last_y);
    let x_count = if x0 + 1 <= last_x { 2 } else { 1 };
    let y_count = if y0 + 1 <= last_y { 2 } else { 1 };
    let mut sum = 0.0f64;
    for yy in y0..y0 + y_count {
        for xx in x0..x0 + x_count {
            sum += frame.luma[yy * frame.width + xx] as f64;
        }
    }
    sum / (x_count * y_count) as f64
}

/// The VHS chroma-bleed cleanup of one picture: both chroma planes are
/// filtered against the luma structure, which pulls colour that smeared
/// across a luma edge back onto its own side of it and removes the colour
/// speckle of the tape.
pub fn clean_chroma_bleed(frame: &YuvFrame, settings: &ChromaBleedSettings) -> R<YuvFrame> {
    frame.validate()?;
    settings.validate()?;
    let mut out = frame.clone();
    out.cb = chroma_bleed_pass(&frame.cb, frame, settings);
    out.cr = chroma_bleed_pass(&frame.cr, frame, settings);
    Ok(out)
}

/// The chroma-bleed cleanup of one chroma plane: every sample is replaced by
/// the median of the neighbourhood samples that sit on the same side of the
/// luma edges as it does. The median outvotes an impulse-like bled sample by
/// its own side's consensus, and the luma gate keeps the samples across a
/// luma edge from feeding each other at all.
fn chroma_bleed_pass(plane: &[u8], frame: &YuvFrame, settings: &ChromaBleedSettings) -> Vec<u8> {
    let cw = frame.chroma_width();
    let ch = frame.chroma_height();
    let centre_luma: Vec<f64> = (0..cw * ch)
        .map(|i| luma_at_chroma(frame, i % cw, i / cw))
        .collect();
    let mut out = vec![0u8; plane.len()];
    let mut window: Vec<f64> =
        Vec::with_capacity((2 * settings.radius + 1) * (2 * settings.radius + 1));
    let ring = settings.radius as i64;
    let last_x = cw as i64 - 1;
    let last_y = ch as i64 - 1;
    for y in 0..ch {
        for x in 0..cw {
            let index = y * cw + x;
            let centre_guide = centre_luma[index];
            window.clear();
            for dy in -ring..=ring {
                let yy = (y as i64 + dy).clamp(0, last_y);
                for dx in -ring..=ring {
                    let xx = (x as i64 + dx).clamp(0, last_x);
                    let candidate = yy as usize * cw + xx as usize;
                    if (centre_guide - centre_luma[candidate]).abs() > settings.luma_gate {
                        continue;
                    }
                    window.push(plane[candidate] as f64);
                }
            }
            out[index] = round_clamp(median_of(&mut window));
        }
    }
    out
}

/// The median of the collected levels: the middle sample, or the mean of the
/// two middle samples, so the result never depends on the order the samples
/// were collected in. The caller always hands it a non-empty window: the
/// sample itself always passes the luma gate.
fn median_of(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        values[middle]
    } else {
        (values[middle - 1] + values[middle]) * 0.5
    }
}

/// The mosquito-noise reduction of one picture. The luma plane is the only
/// plane the pass touches: ringing is a luma artefact.
pub fn reduce_mosquito(frame: &YuvFrame, settings: &MosquitoSettings) -> R<YuvFrame> {
    frame.validate()?;
    settings.validate()?;
    let width = frame.width;
    let height = frame.height;
    let luma = &frame.luma;

    // The gradient of the luma over a four-pixel baseline: the true edge
    // outweighs the ringing flanks beside it, which the narrow baseline of a
    // one-pixel difference would not separate.
    let mut gradient_x = vec![0.0f64; width * height];
    let mut gradient_y = vec![0.0f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let left = luma[y * width + x.saturating_sub(2).min(width - 1)] as f64;
            let right = luma[y * width + (x + 2).min(width - 1)] as f64;
            let up = luma[y.saturating_sub(2).min(height - 1) * width + x] as f64;
            let down = luma[(y + 2).min(height - 1) * width + x] as f64;
            gradient_x[y * width + x] = right - left;
            gradient_y[y * width + x] = down - up;
        }
    }
    let magnitude = |index: usize| gradient_x[index].abs() + gradient_y[index].abs();
    let is_edge = |index: usize| magnitude(index) >= settings.edge_threshold;

    let ring = settings.ring_width as i64;
    let mut out = frame.clone();
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            if is_edge(index) {
                continue;
            }
            // The nearest edge sample within the ring. Ties go to the first
            // sample found in raster order, so the choice never depends on
            // anything but the picture.
            let mut edge: Option<(usize, usize)> = None;
            let mut best_distance = i64::MAX;
            for dy in -ring..=ring {
                let yy = y as i64 + dy;
                if yy < 0 || yy >= height as i64 {
                    continue;
                }
                for dx in -ring..=ring {
                    let xx = x as i64 + dx;
                    if xx < 0 || xx >= width as i64 {
                        continue;
                    }
                    let candidate = yy as usize * width + xx as usize;
                    if !is_edge(candidate) {
                        continue;
                    }
                    let distance = dy.abs().max(dx.abs());
                    if distance < best_distance {
                        best_distance = distance;
                        edge = Some((xx as usize, yy as usize));
                    }
                }
            }
            let Some((ex, ey)) = edge else { continue };
            let mean = band_mean(luma, width, height, x, y, ex, ey, settings.ring_width);
            let value = luma[index] as f64;
            let deviation = mean - value;
            if deviation.abs() <= settings.deadband {
                continue;
            }
            out.luma[index] = round_clamp(value + settings.strength * deviation);
        }
    }
    Ok(out)
}

/// The mean of the band that sits between the sample and the edge on the
/// sample's own side of it: `ring_width` samples from the edge line toward
/// the sample, extended `ring_width` in both directions along the edge. The
/// orientation of the band follows the gradient of the edge sample: a
/// horizontal gradient runs a vertical band beside the edge column, and a
/// vertical gradient a horizontal band beside the edge row. Samples outside
/// the picture are replaced by the nearest sample of the picture.
fn band_mean(
    luma: &[u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    ex: usize,
    ey: usize,
    ring_width: usize,
) -> f64 {
    let gradient_x = luma[ey * width + (ex + 2).min(width - 1)] as f64
        - luma[ey * width + ex.saturating_sub(2).min(width - 1)] as f64;
    let gradient_y = luma[(ey + 2).min(height - 1) * width + ex] as f64
        - luma[ey.saturating_sub(2).min(height - 1) * width + ex] as f64;
    let vertical = gradient_x.abs() >= gradient_y.abs();
    let ring = ring_width as i64;
    let last_x = width as i64 - 1;
    let last_y = height as i64 - 1;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    let mut push = |xx: i64, yy: i64| {
        sum += luma[yy as usize * width + xx as usize] as f64;
        count += 1;
    };
    if vertical {
        if x == ex {
            // The sample sits on the edge column past the end of the edge:
            // the band runs beside the row of the edge sample instead.
            let side = if y < ey { -1i64 } else { 1i64 };
            for k in 1..=ring {
                let yy = (ey as i64 + side * k).clamp(0, last_y);
                for xx in (ex as i64 - ring)..=(ex as i64 + ring) {
                    push(xx.clamp(0, last_x), yy);
                }
            }
        } else {
            let side = if x < ex { -1i64 } else { 1i64 };
            for k in 1..=ring {
                let xx = (ex as i64 + side * k).clamp(0, last_x);
                for yy in (ey as i64 - ring)..=(ey as i64 + ring) {
                    push(xx, yy.clamp(0, last_y));
                }
            }
        }
    } else if y == ey {
        let side = if x < ex { -1i64 } else { 1i64 };
        for k in 1..=ring {
            let xx = (ex as i64 + side * k).clamp(0, last_x);
            for yy in (ey as i64 - ring)..=(ey as i64 + ring) {
                push(xx.clamp(0, last_x), yy.clamp(0, last_y));
            }
        }
    } else {
        let side = if y < ey { -1i64 } else { 1i64 };
        for k in 1..=ring {
            let yy = (ey as i64 + side * k).clamp(0, last_y);
            for xx in (ex as i64 - ring)..=(ex as i64 + ring) {
                push(xx.clamp(0, last_x), yy);
            }
        }
    }
    if count == 0 {
        luma[y * width + x] as f64
    } else {
        sum / count as f64
    }
}

/// The grain the denoise pass removed, measured as the root-mean-square of
/// the luma difference between the two pictures: the amplitude the source
/// grain carries, which the synthesis pass matches.
pub fn measure_grain(original: &YuvFrame, denoised: &YuvFrame) -> R<f64> {
    original.validate()?;
    denoised.validate()?;
    if original.width != denoised.width || original.height != denoised.height {
        return Err(format!(
            "denoise_grain: the grain pair differs in geometry, {}x{} against {}x{}",
            original.width, original.height, denoised.width, denoised.height
        ));
    }
    let mut sum = 0.0f64;
    for (a, b) in original.luma.iter().zip(denoised.luma.iter()) {
        let diff = *a as f64 - *b as f64;
        sum += diff * diff;
    }
    Ok((sum / original.luma.len() as f64).sqrt())
}

/// The grain pass: the detail the denoise pass removed is put back at the
/// requested strength (Preserve), grain generated from the seed at the
/// amplitude the source measured is added (Synthesize), or the denoised
/// picture ships as it is (Remove). `original` is the picture the denoise
/// pass received, the source of the measured detail.
pub fn apply_grain(
    denoised: &YuvFrame,
    original: &YuvFrame,
    settings: &GrainSettings,
) -> R<YuvFrame> {
    denoised.validate()?;
    original.validate()?;
    settings.validate()?;
    if denoised.width != original.width || denoised.height != original.height {
        return Err(format!(
            "denoise_grain: the grain pair differs in geometry, {}x{} against {}x{}",
            denoised.width, denoised.height, original.width, original.height
        ));
    }
    let amplitude = measure_grain(original, denoised)?;
    let mut out = denoised.clone();
    match settings.policy {
        GrainPolicy::Remove => {}
        GrainPolicy::Preserve => {
            for i in 0..out.luma.len() {
                let base = denoised.luma[i] as f64;
                let detail = original.luma[i] as f64 - base;
                out.luma[i] = round_clamp(base + settings.strength * detail);
            }
        }
        GrainPolicy::Synthesize => {
            for y in 0..denoised.height {
                for x in 0..denoised.width {
                    let index = y * denoised.width + x;
                    let visibility = grain_visibility(denoised.luma[index]);
                    let noise = grain_noise(settings.seed, x, y, denoised.width);
                    out.luma[index] = round_clamp(
                        denoised.luma[index] as f64
                            + visibility * settings.strength * amplitude * noise,
                    );
                }
            }
        }
    }
    Ok(out)
}

/// The film-grain visibility curve: grain is strongest in the midtones and
/// halves at the black and white ends of the picture, the way grain sits on
/// film.
fn grain_visibility(luma: u8) -> f64 {
    1.0 - 0.5 * ((2.0 * luma as f64) / 255.0 - 1.0).abs()
}

/// The stateless grain hash: the splitmix64 mixer of the seed and the pixel
/// position, so the same seed and position always draw the same value, in
/// any order, and the grain never depends on a clock or a thread.
fn grain_hash(seed: u64, x: usize, y: usize, width: usize) -> u64 {
    let mut mixed = seed.wrapping_add((y * width + x) as u64);
    mixed = mixed.wrapping_add(0x9E3779B97F4A7C15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D049BB133111EB);
    mixed ^ (mixed >> 31)
}

/// One synthesized grain sample: uniform within minus one and one, scaled so
/// its root-mean-square is one, which lets the strength knob speak in levels.
fn grain_noise(seed: u64, x: usize, y: usize, width: usize) -> f64 {
    let unit = grain_hash(seed, x, y, width) as f64 / u64::MAX as f64;
    (unit * 2.0 - 1.0) * 1.7320508075688772
}

/// The full restoration chain of one picture: the mosquito-noise reduction,
/// the chroma-bleed cleanup, the denoise pass, then the grain pass.
/// `previous` is the output of the previous picture of the sequence, or None
/// for the first picture. The grain pass measures the detail the denoise
/// pass removed from the picture the chain hands it.
pub fn process(frame: &YuvFrame, previous: Option<&YuvFrame>, profile: &Profile) -> R<YuvFrame> {
    let mosquito = reduce_mosquito(frame, &profile.mosquito)?;
    let cleaned = clean_chroma_bleed(&mosquito, &profile.chroma_bleed)?;
    let denoised = denoise(&cleaned, previous, &profile.denoise)?;
    apply_grain(&denoised, &cleaned, &profile.grain)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic pseudo-noise sample: the splitmix64 mixer of the
    /// index, mapped into the range around zero the noise needs.
    fn test_noise(index: usize, amplitude: f64) -> f64 {
        let mut mixed = (index as u64)
            .wrapping_mul(0x9E3779B97F4A7C15)
            .wrapping_add(0x1234_5678_9ABC_DEF0);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D049BB133111EB);
        mixed ^= mixed >> 31;
        let unit = mixed as f64 / u64::MAX as f64;
        (unit * 2.0 - 1.0) * amplitude
    }

    /// A picture at one level with deterministic noise of the given
    /// amplitude on the luma plane; the offset gives every caller its own
    /// noise draw.
    fn grainy_frame(
        width: usize,
        height: usize,
        base: u8,
        amplitude: f64,
        offset: usize,
    ) -> YuvFrame {
        let mut frame = YuvFrame::solid(width, height, base, 128, 128);
        for (index, sample) in frame.luma.iter_mut().enumerate() {
            let noise = test_noise(index + offset * 4096, amplitude);
            *sample = round_clamp(noise + base as f64);
        }
        frame
    }

    fn mean_of(plane: &[u8]) -> f64 {
        plane.iter().map(|&v| v as f64).sum::<f64>() / plane.len() as f64
    }

    fn variance_of(plane: &[u8]) -> f64 {
        let mean = mean_of(plane);
        plane
            .iter()
            .map(|&v| (v as f64 - mean) * (v as f64 - mean))
            .sum::<f64>()
            / plane.len() as f64
    }

    fn region_variance(frame: &YuvFrame, x0: usize, x1: usize, y0: usize, y1: usize) -> f64 {
        let mut region = Vec::with_capacity((x1 - x0) * (y1 - y0));
        for y in y0..y1 {
            for x in x0..x1 {
                region.push(frame.luma[y * frame.width + x]);
            }
        }
        variance_of(&region)
    }

    /// A picture with the artefacts the cleanup chain exists for: luma
    /// noise, an edge with ringing beside it, chroma that smeared across the
    /// edge, and colour speckle on both sides.
    fn vhs_like_frame(width: usize, height: usize) -> YuvFrame {
        let mut frame = YuvFrame::new(width, height);
        let edge = width / 2;
        let chroma_edge = edge / 2;
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                let base = if x + 2 == edge {
                    40
                } else if x + 1 == edge {
                    85
                } else if x == edge {
                    130
                } else if x == edge + 1 {
                    180
                } else if x == edge + 2 {
                    215
                } else if x < edge {
                    60
                } else {
                    200
                };
                frame.luma[index] = round_clamp(base as f64 + test_noise(index, 5.0));
            }
        }
        let cw = frame.chroma_width();
        for y in 0..frame.chroma_height() {
            for x in 0..cw {
                let index = y * cw + x;
                let bleed = if x + 2 == chroma_edge {
                    12.0
                } else if x + 1 == chroma_edge {
                    28.0
                } else {
                    0.0
                };
                let base = if x < chroma_edge { 100.0 } else { 150.0 };
                frame.cb[index] = round_clamp(base + bleed + test_noise(index, 6.0));
                frame.cr[index] = round_clamp(128.0 + test_noise(index + 7, 6.0));
            }
        }
        frame
    }

    #[test]
    fn a_frame_reports_its_planes_and_rejects_a_bad_geometry() {
        let frame = YuvFrame::new(5, 3);
        assert_eq!(frame.luma.len(), 15);
        assert_eq!(frame.cb.len(), 6);
        assert_eq!(frame.cr.len(), 6);
        assert_eq!(frame.chroma_width(), 3);
        assert_eq!(frame.chroma_height(), 2);
        assert!(frame.validate().is_ok());

        let solid = YuvFrame::solid(4, 4, 90, 100, 110);
        assert!(solid.luma.iter().all(|&v| v == 90));
        assert!(solid.cb.iter().all(|&v| v == 100));
        assert!(solid.cr.iter().all(|&v| v == 110));
        assert!(solid.validate().is_ok());

        let mut short_luma = solid.clone();
        short_luma.luma.pop();
        let error = short_luma.validate().unwrap_err();
        assert!(error.contains("luma plane"), "{error}");

        let mut short_cb = solid.clone();
        short_cb.cb.pop();
        let error = short_cb.validate().unwrap_err();
        assert!(error.contains("cb plane"), "{error}");

        let mut short_cr = solid.clone();
        short_cr.cr.pop();
        let error = short_cr.validate().unwrap_err();
        assert!(error.contains("cr plane"), "{error}");

        let empty = YuvFrame::new(0, 0);
        let error = empty.validate().unwrap_err();
        assert!(error.contains("at least one pixel"), "{error}");
    }

    #[test]
    fn the_bilateral_pass_calm_a_noisy_flat_region() {
        let frame = grainy_frame(32, 24, 128, 12.0, 0);
        let settings = DenoiseSettings {
            range_sigma: 10.0,
            ..Default::default()
        };
        let out = denoise(&frame, None, &settings).unwrap();
        let input_variance = variance_of(&frame.luma);
        let output_variance = variance_of(&out.luma);
        assert!(
            output_variance < 0.6 * input_variance,
            "the variance went from {input_variance} to {output_variance}"
        );
        assert!((mean_of(&out.luma) - mean_of(&frame.luma)).abs() < 2.0);
    }

    #[test]
    fn the_denoise_pass_leaves_a_clean_two_level_picture_alone() {
        // A clean step edge is what the range term protects: every sample's
        // neighbourhood is uniform on its own side, so the pass is the
        // identity on the picture and the edge keeps its exact levels.
        let mut frame = YuvFrame::solid(32, 24, 40, 128, 128);
        for y in 0..24 {
            for x in 16..32 {
                frame.luma[y * 32 + x] = 210;
            }
        }
        let out = denoise(&frame, None, &DenoiseSettings::default()).unwrap();
        assert_eq!(out.luma, frame.luma);
        assert_eq!(out.cb, frame.cb);
        assert_eq!(out.cr, frame.cr);
    }

    #[test]
    fn the_temporal_pass_cleans_a_static_scene_further() {
        let current = grainy_frame(32, 24, 128, 10.0, 0);
        let previous = grainy_frame(32, 24, 128, 10.0, 77);
        let settings = DenoiseSettings::default();
        let spatial_only = denoise(&current, None, &settings).unwrap();
        let temporal = denoise(&current, Some(&previous), &settings).unwrap();
        let input_variance = variance_of(&current.luma);
        let spatial_variance = variance_of(&spatial_only.luma);
        let temporal_variance = variance_of(&temporal.luma);
        assert!(
            spatial_variance < input_variance,
            "the spatial pass left the variance at {spatial_variance} against {input_variance}"
        );
        assert!(
            temporal_variance < 0.7 * spatial_variance,
            "the temporal pass left the variance at {temporal_variance} against {spatial_variance}"
        );
        assert!((mean_of(&temporal.luma) - 128.0).abs() < 3.0);
    }

    #[test]
    fn the_temporal_pass_does_not_smear_a_new_object() {
        // The previous picture carries no object; the current one does. The
        // match quality of the object's samples collapses, so the temporal
        // estimate cannot reach them and the object ships with its level and
        // its edge intact, while the background still averages down.
        let previous = grainy_frame(32, 24, 128, 6.0, 0);
        let mut current = previous.clone();
        for y in 8..16 {
            for x in 12..20 {
                current.luma[y * 32 + x] = 220;
            }
        }
        let out = denoise(&current, Some(&previous), &DenoiseSettings::default()).unwrap();
        for y in 9..15 {
            for x in 13..19 {
                assert_eq!(
                    out.luma[y * 32 + x],
                    220,
                    "the object interior moved at {x},{y}"
                );
            }
        }
        // The object edge stands.
        for y in 9..15 {
            assert!(out.luma[y * 32 + 12] >= 200);
        }
        // The background noise dropped.
        let before: Vec<u8> = (0..24)
            .flat_map(|y| current.luma[y * 32..y * 32 + 10].to_vec())
            .collect();
        let after: Vec<u8> = (0..24)
            .flat_map(|y| out.luma[y * 32..y * 32 + 10].to_vec())
            .collect();
        assert!(
            variance_of(&after) < variance_of(&before),
            "the background variance went from {} to {}",
            variance_of(&before),
            variance_of(&after)
        );
    }

    #[test]
    fn the_same_input_always_produces_the_same_output() {
        let current = grainy_frame(32, 24, 128, 10.0, 0);
        let previous = grainy_frame(32, 24, 128, 10.0, 77);
        let profile = Profile {
            grain: GrainSettings {
                policy: GrainPolicy::Synthesize,
                strength: 0.6,
                seed: 42,
            },
            ..Default::default()
        };
        let first = process(&current, Some(&previous), &profile).unwrap();
        let second = process(&current, Some(&previous), &profile).unwrap();
        assert_eq!(first, second);
        let plain = denoise(&current, None, &DenoiseSettings::default()).unwrap();
        let again = denoise(&current, None, &DenoiseSettings::default()).unwrap();
        assert_eq!(plain, again);
    }

    #[test]
    fn grain_preservation_puts_the_removed_detail_back() {
        let frame = grainy_frame(32, 24, 128, 12.0, 0);
        let denoised = denoise(&frame, None, &DenoiseSettings::default()).unwrap();
        let amplitude = measure_grain(&frame, &denoised).unwrap();
        assert!(amplitude > 4.0, "the grain measurement found {amplitude}");

        // Strength one puts the picture back exactly.
        let back = apply_grain(
            &denoised,
            &frame,
            &GrainSettings {
                policy: GrainPolicy::Preserve,
                strength: 1.0,
                seed: 0,
            },
        )
        .unwrap();
        assert_eq!(back.luma, frame.luma);

        // Strength zero ships the denoised picture.
        let none = apply_grain(
            &denoised,
            &frame,
            &GrainSettings {
                policy: GrainPolicy::Preserve,
                strength: 0.0,
                seed: 0,
            },
        )
        .unwrap();
        assert_eq!(none.luma, denoised.luma);

        // An intermediate strength lands between the two, sample by sample.
        let half = apply_grain(
            &denoised,
            &frame,
            &GrainSettings {
                policy: GrainPolicy::Preserve,
                strength: 0.5,
                seed: 0,
            },
        )
        .unwrap();
        for i in 0..frame.luma.len() {
            let base = denoised.luma[i] as f64;
            let detail = frame.luma[i] as f64 - base;
            assert_eq!(half.luma[i], round_clamp(base + 0.5 * detail));
        }

        // The Remove policy ships the denoised picture untouched.
        let removed = apply_grain(
            &denoised,
            &frame,
            &GrainSettings {
                policy: GrainPolicy::Remove,
                strength: 0.6,
                seed: 0,
            },
        )
        .unwrap();
        assert_eq!(removed.luma, denoised.luma);
    }

    #[test]
    fn the_grain_measurement_reports_the_removed_detail() {
        let frame = grainy_frame(32, 24, 128, 12.0, 0);
        let denoised = denoise(&frame, None, &DenoiseSettings::default()).unwrap();
        assert!(measure_grain(&frame, &denoised).unwrap() > 4.0);
        // A flat picture denoises to itself and carries no removed detail.
        let clean = YuvFrame::solid(32, 24, 128, 128, 128);
        let clean_out = denoise(&clean, None, &DenoiseSettings::default()).unwrap();
        assert_eq!(clean_out.luma, clean.luma);
        assert!(measure_grain(&clean, &clean_out).unwrap() < 0.001);
        // A mismatched pair is refused.
        let other = YuvFrame::new(16, 24);
        assert!(measure_grain(&frame, &other).is_err());
    }

    #[test]
    fn grain_synthesis_is_seeded_and_deterministic() {
        let frame = grainy_frame(48, 32, 128, 12.0, 0);
        let denoised = denoise(&frame, None, &DenoiseSettings::default()).unwrap();
        let grain = |seed: u64, strength: f64| {
            apply_grain(
                &denoised,
                &frame,
                &GrainSettings {
                    policy: GrainPolicy::Synthesize,
                    strength,
                    seed,
                },
            )
            .unwrap()
        };
        let a = grain(42, 0.6);
        let b = grain(42, 0.6);
        let c = grain(43, 0.6);
        assert_eq!(a.luma, b.luma, "the same seed drew different grain");
        assert!(a.luma != c.luma, "a different seed drew the same grain");
        // Strength zero ships the denoised picture.
        let none = grain(42, 0.0);
        assert_eq!(none.luma, denoised.luma);
        // The added grain carries the amplitude the source measured.
        let mut sum = 0.0f64;
        for i in 0..denoised.luma.len() {
            let diff = a.luma[i] as f64 - denoised.luma[i] as f64;
            sum += diff * diff;
        }
        let rms = (sum / denoised.luma.len() as f64).sqrt();
        let expected = 0.6 * measure_grain(&frame, &denoised).unwrap();
        assert!(
            rms > 0.5 * expected && rms < 1.5 * expected,
            "the synthesized grain measured {rms} against the expected {expected}"
        );
    }

    #[test]
    fn grain_visibility_peaks_in_the_midtones() {
        assert!(grain_visibility(128) > grain_visibility(0));
        assert!(grain_visibility(128) > grain_visibility(255));
        assert!((grain_visibility(0) - 0.5).abs() < 0.01);
        assert!((grain_visibility(255) - 0.5).abs() < 0.01);
    }

    #[test]
    fn chroma_bleed_is_pulled_back_to_its_side() {
        // A 32x24 picture: luma dark 60 left of the column-16 edge, bright
        // 200 right of it. The chroma carries the correct levels with colour
        // speckle, and one whole bled column: the bright side's chroma sits
        // across the edge on the dark side.
        let mut frame = YuvFrame::solid(32, 24, 60, 90, 160);
        for y in 0..24 {
            for x in 16..32 {
                frame.luma[y * 32 + x] = 200;
            }
        }
        let cw = frame.chroma_width();
        for y in 0..frame.chroma_height() {
            for x in 0..cw {
                let index = y * cw + x;
                let base = if x < 8 { 90.0 } else { 160.0 };
                frame.cb[index] = round_clamp(base + test_noise(index, 8.0));
            }
        }
        for y in 0..frame.chroma_height() {
            frame.cb[y * cw + 7] = 150;
        }
        let out = clean_chroma_bleed(&frame, &ChromaBleedSettings::default()).unwrap();
        // The bled sample moves toward its own side's level.
        let before_error = (frame.cb[7] as f64 - 90.0).abs();
        let after_error = (out.cb[7] as f64 - 90.0).abs();
        assert!(
            after_error < 0.25 * before_error,
            "the bled sample went from {before_error} to {after_error} of the error"
        );
        // The correct side keeps its level.
        assert!(out.cb[8] as f64 >= 145.0);
        // The speckle calms down across the dark side.
        let left_before: Vec<f64> = (0..frame.chroma_height())
            .flat_map(|y| frame.cb[y * cw..y * cw + 6].iter().map(|&v| v as f64))
            .collect();
        let left_after: Vec<f64> = (0..frame.chroma_height())
            .flat_map(|y| out.cb[y * cw..y * cw + 6].iter().map(|&v| v as f64))
            .collect();
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let var = |v: &[f64]| {
            let m = mean(v);
            v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64
        };
        assert!(
            var(&left_after) < 0.6 * var(&left_before),
            "the speckle variance went from {} to {}",
            var(&left_before),
            var(&left_after)
        );
        assert!((mean(&left_after) - 90.0).abs() < 4.0);
    }

    #[test]
    fn mosquito_ringing_collapses_and_the_edge_stands() {
        // A 32x16 picture with a step edge at the column-12 edge and Gibbs
        // ringing beside it: the undershoot at the column 10 and the
        // overshoot at the column 14, against side levels 60 and 200.
        let mut frame = YuvFrame::solid(32, 16, 60, 128, 128);
        for y in 0..16 {
            frame.luma[y * 32 + 10] = 40;
            frame.luma[y * 32 + 11] = 85;
            frame.luma[y * 32 + 12] = 130;
            frame.luma[y * 32 + 13] = 180;
            frame.luma[y * 32 + 14] = 215;
            for x in 15..32 {
                frame.luma[y * 32 + x] = 200;
            }
        }
        let out = reduce_mosquito(&frame, &MosquitoSettings::default()).unwrap();
        // The ringing energy against the side levels drops.
        let ring_energy = |picture: &YuvFrame| {
            let mut sum = 0.0f64;
            for y in 0..16 {
                for &x in &[9usize, 10, 14, 15] {
                    let level = if x < 12 { 60.0 } else { 200.0 };
                    let diff = picture.luma[y * 32 + x] as f64 - level;
                    sum += diff * diff;
                }
            }
            sum
        };
        let before = ring_energy(&frame);
        let after = ring_energy(&out);
        assert!(before > 400.0, "the fixture rings at {before}");
        assert!(
            after < 0.65 * before,
            "the ringing energy went from {before} to {after}"
        );
        // The edge samples themselves are untouched.
        for y in 0..16 {
            for x in 11..14 {
                assert_eq!(out.luma[y * 32 + x], frame.luma[y * 32 + x]);
            }
        }
        // The far field is untouched.
        for y in 0..16 {
            for x in 16..32 {
                assert_eq!(out.luma[y * 32 + x], frame.luma[y * 32 + x]);
            }
            assert_eq!(out.luma[y * 32], frame.luma[y * 32]);
        }
        // The edge contrast stands.
        let dark = mean_of(&frame.luma[0..10].iter().copied().collect::<Vec<u8>>());
        let dark_out = mean_of(&out.luma[0..10].iter().copied().collect::<Vec<u8>>());
        let bright = mean_of(&frame.luma[16..32].iter().copied().collect::<Vec<u8>>());
        let bright_out = mean_of(&out.luma[16..32].iter().copied().collect::<Vec<u8>>());
        assert!((dark_out - dark).abs() < 3.0);
        assert!((bright_out - bright).abs() < 3.0);
    }

    #[test]
    fn mosquito_ringing_on_a_horizontal_edge_collapses_too() {
        // The same ringing on a horizontal edge: the pass follows the
        // gradient orientation, so the band runs beside the edge row.
        let mut frame = YuvFrame::solid(16, 32, 60, 128, 128);
        for y in 0..32 {
            for x in 0..16 {
                frame.luma[y * 16 + x] = match y {
                    10 => 40,
                    11 => 85,
                    12 => 130,
                    13 => 180,
                    14 => 215,
                    _ if y < 12 => 60,
                    _ => 200,
                };
            }
        }
        let out = reduce_mosquito(&frame, &MosquitoSettings::default()).unwrap();
        let ring_energy = |picture: &YuvFrame| {
            let mut sum = 0.0f64;
            for x in 0..16 {
                for &y in &[9usize, 10, 14, 15] {
                    let level = if y < 12 { 60.0 } else { 200.0 };
                    let diff = picture.luma[y * 16 + x] as f64 - level;
                    sum += diff * diff;
                }
            }
            sum
        };
        let before = ring_energy(&frame);
        let after = ring_energy(&out);
        assert!(before > 400.0, "the fixture rings at {before}");
        assert!(
            after < 0.65 * before,
            "the ringing energy went from {before} to {after}"
        );
        for x in 0..16 {
            for y in 11..14 {
                assert_eq!(out.luma[y * 16 + x], frame.luma[y * 16 + x]);
            }
        }
    }

    #[test]
    fn the_full_chain_cleans_a_vhs_like_picture() {
        let frame = vhs_like_frame(48, 32);
        // The cleanup assertions run against the chain with the grain
        // removed: the Preserve policy deliberately puts part of the
        // measured detail back, which would inflate any variance claim.
        let cleaned = process(
            &frame,
            None,
            &Profile {
                grain: GrainSettings::default(),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((cleaned.width, cleaned.height), (48, 32));
        assert_eq!(cleaned.luma.len(), 48 * 32);
        assert_eq!(cleaned.cb.len(), 24 * 16);

        // The flat dark region loses its noise.
        let before = region_variance(&frame, 2, 16, 2, 30);
        let after = region_variance(&cleaned, 2, 16, 2, 30);
        assert!(
            after < 0.5 * before,
            "the flat noise went from {before} to {after}"
        );

        // The edge contrast stands.
        let dark_mean = mean_of(
            &(2..10)
                .flat_map(|y| frame.luma[y * 48..y * 48 + 8].to_vec())
                .collect::<Vec<u8>>(),
        );
        let dark_out = mean_of(
            &(2..10)
                .flat_map(|y| cleaned.luma[y * 48..y * 48 + 8].to_vec())
                .collect::<Vec<u8>>(),
        );
        let bright_mean = mean_of(
            &(2..10)
                .flat_map(|y| frame.luma[y * 48 + 40..y * 48 + 48].to_vec())
                .collect::<Vec<u8>>(),
        );
        let bright_out = mean_of(
            &(2..10)
                .flat_map(|y| cleaned.luma[y * 48 + 40..y * 48 + 48].to_vec())
                .collect::<Vec<u8>>(),
        );
        assert!((dark_out - dark_mean).abs() < 8.0);
        assert!((bright_out - bright_mean).abs() < 8.0);

        // The bled chroma sample moves toward its own side.
        let cw = frame.chroma_width();
        let bled_index = 8 * cw + 11;
        let before_error = (frame.cb[bled_index] as f64 - 100.0).abs();
        let after_error = (cleaned.cb[bled_index] as f64 - 100.0).abs();
        assert!(
            after_error < 0.7 * before_error,
            "the bleed went from {before_error} to {after_error}"
        );

        // The Preserve chain puts the measured grain back and stays
        // deterministic, and the bleed cleanup holds under it too.
        let preserved_profile = Profile {
            grain: GrainSettings {
                policy: GrainPolicy::Preserve,
                strength: 0.6,
                seed: 7,
            },
            ..Default::default()
        };
        let preserved = process(&frame, None, &preserved_profile).unwrap();
        let again = process(&frame, None, &preserved_profile).unwrap();
        assert_eq!(preserved, again);
        assert!(
            preserved.luma != cleaned.luma,
            "the preserved chain carries no grain"
        );
        let preserved_error = (preserved.cb[bled_index] as f64 - 100.0).abs();
        assert!(
            preserved_error < 0.7 * before_error,
            "the preserved bleed went from {before_error} to {preserved_error}"
        );
    }

    #[test]
    fn a_one_pixel_frame_and_odd_dimensions_survive_every_pass() {
        let single = grainy_frame(1, 1, 128, 10.0, 0);
        let out = process(&single, None, &Profile::default()).unwrap();
        assert_eq!((out.width, out.height), (1, 1));
        assert_eq!(out.luma.len(), 1);
        assert_eq!(out.cb.len(), 1);

        let odd = grainy_frame(5, 3, 128, 10.0, 0);
        let out = process(&odd, None, &Profile::default()).unwrap();
        assert_eq!((out.width, out.height), (5, 3));
        assert_eq!(out.luma.len(), 15);
        assert_eq!(out.cb.len(), 6);

        // And with a previous picture threaded through.
        let previous = grainy_frame(5, 3, 128, 10.0, 9);
        let out = process(&odd, Some(&previous), &Profile::default()).unwrap();
        assert_eq!(out.luma.len(), 15);
        assert_eq!(out.cb.len(), 6);
    }

    #[test]
    fn a_bad_setting_or_geometry_is_refused_with_a_message() {
        let frame = YuvFrame::new(4, 4);
        let mut settings = DenoiseSettings::default();
        settings.spatial_sigma = 0.0;
        assert!(denoise(&frame, None, &settings).is_err());
        settings.spatial_sigma = -1.0;
        assert!(denoise(&frame, None, &settings).is_err());
        settings.spatial_sigma = 1.0;
        settings.temporal_strength = 1.5;
        assert!(denoise(&frame, None, &settings).is_err());

        let mut wrong = frame.clone();
        wrong.luma.pop();
        let error = denoise(&wrong, None, &DenoiseSettings::default()).unwrap_err();
        assert!(error.contains("luma plane"), "{error}");

        let other = YuvFrame::new(6, 4);
        let error = denoise(&frame, Some(&other), &DenoiseSettings::default()).unwrap_err();
        assert!(error.contains("previous picture"), "{error}");

        let mosquito = MosquitoSettings {
            ring_width: 0,
            ..Default::default()
        };
        assert!(reduce_mosquito(&frame, &mosquito).is_err());

        let grain = GrainSettings {
            strength: 2.0,
            ..Default::default()
        };
        assert!(apply_grain(&frame, &frame, &grain).is_err());

        let bleed = ChromaBleedSettings {
            luma_gate: -1.0,
            ..Default::default()
        };
        assert!(clean_chroma_bleed(&frame, &bleed).is_err());
    }

    #[test]
    fn the_module_holds_no_unsafe_and_launches_no_external_program() {
        let source = include_str!("denoise_grain.rs");
        let product = source
            .split_once("#[cfg(test)]")
            .map(|(head, _tail)| head)
            .unwrap_or(source);
        for needle in [
            "unsafe {",
            "unsafe fn",
            "unsafe impl",
            "unsafe extern",
            "process::",
            "Command",
            "extern crate",
        ] {
            assert!(
                !product.contains(needle),
                "the product section carries {needle:?}"
            );
        }
    }
}
