//! Sixteen-bit precision debanding, blue-noise ordered dither and organic
//! film grain for decoded eight-bit and ten-bit YUV planes.
//!
//! Quantisation leaves banding behind: a slow gradient turns into a stack of
//! flat plateaus separated by hard steps, and the steps read as contours
//! across the sky. The deband pass finds every plateau boundary whose step
//! is small and smooths it in a precision domain that carries far more than
//! the sixteen bits the storage depths hold, so the contour turns back into
//! a ramp. The dither pass quantises the precision plane back to eight bits
//! or ten bits against a blue-noise threshold matrix, which scatters the
//! rounding steps so no contour can form again. The grain pass synthesises
//! organic film grain, spatially correlated noise drawn from a stateless
//! hash of the pixel position and the seed, and adds it at the amplitude the
//! settings ask for, weighted by the visibility curve that puts grain in the
//! midtones.
//!
//! Every pass is pure arithmetic over the planes. The same input planes and
//! settings always produce the same output bytes: the loops run in raster
//! order, the weights are plain floating-point functions of the samples, the
//! threshold matrix follows from its side alone, and the grain is drawn from
//! a stateless hash, so no clock, address or thread order can change a
//! result. The module launches no external program and holds no unsafe code;
//! it depends on nothing beyond the standard library.

/// The result of an operation that can fail.
type R<T> = Result<T, String>;

/// The sample depth a plane carries.
///
/// Two depths are implemented: eight bits, the standard storage of
/// definition and high definition video, and ten bits, the storage of
/// wide gamut and high dynamic range video. A ten-bit plane holds unpacked
/// samples in the range zero to one thousand and twenty-three; the packed
/// word layout a container stores them in is a container concern and not
/// part of this module.
pub trait Depth: Copy + Send {
    /// The highest sample this depth stores.
    const MAX: u32;

    /// Widen a stored sample into the precision domain, exactly.
    fn widen_sample(sample: Self) -> f64;

    /// Bring a precision value back into this depth: clamp it to the range
    /// the depth carries, then round half away from zero, so the result
    /// never depends on the platform.
    fn narrow_sample(value: f64) -> Self;
}

impl Depth for u8 {
    const MAX: u32 = 255;

    fn widen_sample(sample: u8) -> f64 {
        sample as f64
    }

    fn narrow_sample(value: f64) -> Self {
        value.clamp(0.0, <Self as Depth>::MAX as f64).round() as u8
    }
}

impl Depth for u16 {
    const MAX: u32 = 1023;

    fn widen_sample(sample: u16) -> f64 {
        sample as f64
    }

    fn narrow_sample(value: f64) -> Self {
        value.clamp(0.0, <Self as Depth>::MAX as f64).round() as u16
    }
}

/// One plane of a picture: the samples in raster order and the geometry they
/// carry.
#[derive(Clone, Debug)]
pub struct Plane<T> {
    /// The width in pixels.
    pub width: usize,
    /// The height in pixels.
    pub height: usize,
    /// The samples, `width * height` of them in raster order.
    pub samples: Vec<T>,
}

impl<T: Depth> Plane<T> {
    /// A plane of the given geometry carrying the given samples.
    pub fn new(width: usize, height: usize, samples: Vec<T>) -> Self {
        Self {
            width,
            height,
            samples,
        }
    }

    /// A plane of the given geometry filled with one uniform sample.
    pub fn solid(width: usize, height: usize, sample: T) -> Self {
        Self {
            width,
            height,
            samples: vec![sample; width * height],
        }
    }

    /// The geometry check every pass runs before it touches the samples.
    pub fn validate(&self) -> R<()> {
        if self.width == 0 || self.height == 0 {
            return Err(format!(
                "grain_dither: a plane must carry at least one sample, got {}x{}",
                self.width, self.height
            ));
        }
        if self.samples.len() != self.width * self.height {
            return Err(format!(
                "grain_dither: the plane carries {} samples, the {}x{} geometry needs {}",
                self.samples.len(),
                self.width,
                self.height,
                self.width * self.height
            ));
        }
        Ok(())
    }

    /// Widen every stored sample into the precision domain. The widening is
    /// exact: every sample keeps its value, and the precision plane records
    /// the highest sample the source depth carries.
    pub fn widen(&self) -> PrecisionPlane {
        PrecisionPlane {
            width: self.width,
            height: self.height,
            samples: self
                .samples
                .iter()
                .map(|&sample| T::widen_sample(sample))
                .collect(),
            max: <T as Depth>::MAX as f64,
        }
    }
}

/// A plane in the precision domain: one floating-point sample per pixel.
///
/// The precision domain carries every sample of the source plane exactly and
/// keeps the fractional detail the deband and grain passes compute. It holds
/// far more than the sixteen bits the storage depths carry, which is what
/// lets the deband pass smooth a band step below one level instead of
/// rounding it away. `max` records the highest sample the source depth
/// carries; it is the range the grain visibility curve is defined over.
#[derive(Clone, Debug)]
pub struct PrecisionPlane {
    /// The width in pixels.
    pub width: usize,
    /// The height in pixels.
    pub height: usize,
    /// The samples, `width * height` of them in raster order.
    pub samples: Vec<f64>,
    /// The highest sample the source depth carries.
    pub max: f64,
}

impl PrecisionPlane {
    /// A precision plane of the given geometry carrying the given samples.
    pub fn new(width: usize, height: usize, samples: Vec<f64>, max: f64) -> Self {
        Self {
            width,
            height,
            samples,
            max,
        }
    }

    /// A precision plane of the given geometry filled with one uniform value.
    pub fn solid(width: usize, height: usize, value: f64, max: f64) -> Self {
        Self {
            width,
            height,
            samples: vec![value; width * height],
            max,
        }
    }

    /// The check every pass runs before it touches the samples: the geometry
    /// carries samples, the source range is a positive finite number, and
    /// every sample is a finite number.
    pub fn validate(&self) -> R<()> {
        if self.width == 0 || self.height == 0 {
            return Err(format!(
                "grain_dither: a plane must carry at least one sample, got {}x{}",
                self.width, self.height
            ));
        }
        if self.samples.len() != self.width * self.height {
            return Err(format!(
                "grain_dither: the plane carries {} samples, the {}x{} geometry needs {}",
                self.samples.len(),
                self.width,
                self.height,
                self.width * self.height
            ));
        }
        if self.max <= 0.0 || !self.max.is_finite() {
            return Err(format!(
                "grain_dither: the source range must be a positive finite number, got {}",
                self.max
            ));
        }
        if self.samples.iter().any(|value| !value.is_finite()) {
            return Err("grain_dither: the plane carries a sample that is not a finite number".into());
        }
        Ok(())
    }
}

/// A decoded picture: the luma plane and the two chroma planes of a
/// four-two-zero layout, each chroma plane subsampled by two in both
/// directions.
#[derive(Clone, Debug)]
pub struct Yuv<T> {
    /// The luma plane, one sample per pixel.
    pub luma: Plane<T>,
    /// The blue-difference chroma plane at half resolution.
    pub cb: Plane<T>,
    /// The red-difference chroma plane at half resolution.
    pub cr: Plane<T>,
}

impl<T: Depth> Yuv<T> {
    /// A picture of the three planes handed over.
    pub fn new(luma: Plane<T>, cb: Plane<T>, cr: Plane<T>) -> Self {
        Self { luma, cb, cr }
    }

    /// The geometry check every pass runs before it touches the planes: every
    /// plane carries its samples, and the two chroma planes carry the half
    /// resolution of the luma plane the four-two-zero layout defines.
    pub fn validate(&self) -> R<()> {
        self.luma.validate()?;
        self.cb.validate()?;
        self.cr.validate()?;
        let chroma_width = (self.luma.width + 1) / 2;
        let chroma_height = (self.luma.height + 1) / 2;
        if self.cb.width != chroma_width || self.cb.height != chroma_height {
            return Err(format!(
                "grain_dither: the cb plane is {}x{}, the {}x{} luma plane needs {}x{}",
                self.cb.width,
                self.cb.height,
                self.luma.width,
                self.luma.height,
                chroma_width,
                chroma_height
            ));
        }
        if self.cr.width != chroma_width || self.cr.height != chroma_height {
            return Err(format!(
                "grain_dither: the cr plane is {}x{}, the {}x{} luma plane needs {}x{}",
                self.cr.width,
                self.cr.height,
                self.luma.width,
                self.luma.height,
                chroma_width,
                chroma_height
            ));
        }
        Ok(())
    }
}

/// The knobs of the deband pass. Every value is a plain physical quantity:
/// a step in levels or a share of a smoothing.
#[derive(Clone, Debug)]
pub struct DebandSettings {
    /// The largest neighbour step, in levels, that counts as a band boundary.
    /// A step above this belongs to a real edge and the pass leaves it
    /// alone; a step at or below it is a quantisation step the pass smooths.
    pub max_step: f64,
    /// The share of the smoothing applied, from zero to one. Zero ships the
    /// plane unchanged; one replaces every gated sample with the smoothed
    /// estimate.
    pub strength: f64,
    /// The number of smoothing passes. Each further pass spreads the steps
    /// a band boundary carries over more samples.
    pub iterations: usize,
}

impl Default for DebandSettings {
    fn default() -> Self {
        Self {
            max_step: 3.0,
            strength: 1.0,
            iterations: 2,
        }
    }
}

impl DebandSettings {
    fn validate(&self) -> R<()> {
        if self.max_step <= 0.0 || !self.max_step.is_finite() {
            return Err("grain_dither: the band step must be a positive finite number".into());
        }
        if !(0.0..=1.0).contains(&self.strength) {
            return Err("grain_dither: the deband strength must be within 0 and 1".into());
        }
        if self.iterations == 0 {
            return Err("grain_dither: the deband pass needs at least one iteration".into());
        }
        Ok(())
    }
}

/// The deband pass of one plane: every sample whose four-neighbour steps are
/// all within the band step is replaced by a weighted estimate that spreads
/// the quantisation step over the samples around it, and the plateau boundary
/// turns into a ramp. Samples that sit beside a real edge, a step larger than
/// the band step, are left alone, so the edges of the picture stand. The pass
/// works in the precision domain and ships a precision plane: the smoothing
/// it computes lives below one level, and the rounding to a storage depth is
/// the dither pass's work, not this one's.
pub fn deband<T: Depth>(plane: &Plane<T>, settings: &DebandSettings) -> R<PrecisionPlane> {
    plane.validate()?;
    settings.validate()?;
    let wide = plane.widen();
    let smoothed = deband_pass(&wide, settings);
    Ok(PrecisionPlane::new(wide.width, wide.height, smoothed, wide.max))
}

/// The smoothing of the deband pass: `iterations` passes of a gated binomial
/// estimate over the precision plane. A gated sample is replaced by the
/// weighted mean of its three-by-three neighbourhood, which leaves any
/// linear ramp exactly as it is and spreads every step below the band step
/// over the samples around it. Samples beside a real edge are left alone.
/// Samples outside the picture are replaced by the nearest sample of the
/// picture, so the border behaves like the picture itself.
fn worker_count(width: usize, height: usize) -> usize {
    if width.saturating_mul(height) < 32_768 || height < 2 {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(height)
        .max(1)
}

fn deband_pass(plane: &PrecisionPlane, settings: &DebandSettings) -> Vec<f64> {
    let mut current = plane.samples.clone();
    let width = plane.width;
    let height = plane.height;
    let last_x = width as i64 - 1;
    let last_y = height as i64 - 1;
    let workers = worker_count(width, height);
    let max_step = settings.max_step;
    let strength = settings.strength;
    let process_rows = |src: &[f64], dst: &mut [f64], start_y: usize| {
        let rows = dst.len() / width;
        for local_y in 0..rows {
            let y = start_y + local_y;
            let row_off = y * width;
            let dst_off = local_y * width;
            let up_off = (y as i64 - 1).clamp(0, last_y) as usize * width;
            let down_off = (y as i64 + 1).clamp(0, last_y) as usize * width;
            for x in 0..width {
                let index = row_off + x;
                let centre = src[index];
                let lx = (x as i64 - 1).clamp(0, last_x) as usize;
                let rx = (x as i64 + 1).clamp(0, last_x) as usize;
                let left = src[row_off + lx];
                let right = src[row_off + rx];
                let up = src[up_off + x];
                let down = src[down_off + x];
                let step = (centre - left)
                    .abs()
                    .max((centre - right).abs())
                    .max((centre - up).abs())
                    .max((centre - down).abs());
                if step > max_step {
                    dst[dst_off + x] = centre;
                    continue;
                }
                let mut acc = 4.0 * centre;
                acc += 2.0 * right;
                acc += 2.0 * left;
                acc += 2.0 * down;
                acc += 2.0 * up;
                acc += src[down_off + rx];
                acc += src[up_off + rx];
                acc += src[down_off + lx];
                acc += src[up_off + lx];
                let smoothed = acc / 16.0;
                dst[dst_off + x] = centre + strength * (smoothed - centre);
            }
        }
    };
    let mut next = vec![0.0f64; current.len()];
    for _ in 0..settings.iterations {
        if workers <= 1 {
            process_rows(&current, &mut next, 0);
        } else {
            let rows_per = height.div_ceil(workers);
            let src_ref = &current;
            std::thread::scope(|scope| {
                for (band, chunk) in next.chunks_mut(rows_per * width).enumerate() {
                    let start_y = band * rows_per;
                    scope.spawn(move || process_rows(src_ref, chunk, start_y));
                }
            });
        }
        std::mem::swap(&mut current, &mut next);
    }
    current
}

/// The knobs of the dither pass.
#[derive(Clone, Debug)]
pub struct DitherSettings {
    /// The side of the blue-noise threshold matrix, in samples. The matrix
    /// tiles at this period over the picture; a larger side carries a larger
    /// dither pattern and costs more to generate.
    pub matrix_side: usize,
    /// The horizontal offset the matrix tiling starts at. Shifting the phase
    /// moves the dither pattern across the picture without changing what it
    /// carries.
    pub phase_x: usize,
    /// The vertical offset the matrix tiling starts at.
    pub phase_y: usize,
}

impl Default for DitherSettings {
    fn default() -> Self {
        Self {
            matrix_side: 16,
            phase_x: 0,
            phase_y: 0,
        }
    }
}

impl DitherSettings {
    fn validate(&self) -> R<()> {
        if self.matrix_side < 2 || self.matrix_side > 64 {
            return Err(format!(
                "grain_dither: the dither matrix side must be within 2 and 64, got {}",
                self.matrix_side
            ));
        }
        Ok(())
    }
}

/// The blue-noise threshold matrix the dither pass compares the signal
/// against.
#[derive(Clone, Debug)]
pub struct DitherMatrix {
    side: usize,
    ranks: Vec<u16>,
}

impl DitherMatrix {
    /// The blue-noise matrix of the given side.
    ///
    /// Every sample of the matrix is selected in turn at the position
    /// furthest from every sample already selected, with a small Gaussian
    /// spread around each selected sample that pushes the next selection away
    /// from it. The sample selected first sits at the largest void in the
    /// matrix, so every prefix of the selection order is spread without
    /// clumps or lattices. The threshold of a sample is its selection rank
    /// reversed into the open interval zero to one, so the samples that round
    /// up at a given fractional level form one of those prefixes: the dither
    /// scatters its rounding steps the way blue noise does.
    pub fn blue_noise(side: usize) -> R<Self> {
        if side < 2 || side > 64 {
            return Err(format!(
                "grain_dither: the dither matrix side must be within 2 and 64, got {}",
                side
            ));
        }
        let count = side * side;
        // The void field: every unselected sample carries the sum of the
        // spreads around the samples already selected, plus a tiny
        // deterministic perturbation that breaks the ties of the empty field,
        // so the first selections scatter instead of following the raster
        // order. The perturbation stays below the spread of the third sample
        // ring, so a sample further from every selection always outranks a
        // sample closer to one.
        let mut field: Vec<f64> = (0..count).map(|index| 0.01 * mix_unit(index as u64)).collect();
        let mut selected = vec![false; count];
        let mut ranks = vec![0u16; count];
        let sigma = side as f64 / 16.0;
        let radius = (3.0 * sigma).ceil() as i64;
        let two_sigma_squared = 2.0 * sigma * sigma;
        for rank in 0..count {
            // The largest void: the unselected sample carrying the lowest
            // field value. Ties go to the first sample in raster order, so
            // the selection never depends on anything but the side.
            let mut best = usize::MAX;
            let mut best_value = f64::INFINITY;
            for index in 0..count {
                if selected[index] {
                    continue;
                }
                if field[index] < best_value {
                    best = index;
                    best_value = field[index];
                }
            }
            selected[best] = true;
            ranks[best] = rank as u16;
            // The spread around the selected sample: the neighbouring voids
            // carry less value, so the next selection lands further away.
            let by = best / side;
            let bx = best % side;
            for dy in -radius..=radius {
                let yy = (by as i64 + dy).rem_euclid(side as i64) as usize;
                for dx in -radius..=radius {
                    let xx = (bx as i64 + dx).rem_euclid(side as i64) as usize;
                    let distance = (dx * dx + dy * dy) as f64;
                    field[yy * side + xx] += (-distance / two_sigma_squared).exp();
                }
            }
        }
        Ok(Self { side, ranks })
    }

    /// The side of the matrix, in samples.
    pub fn side(&self) -> usize {
        self.side
    }

    /// The threshold of the sample at (x, y), in the open interval zero to
    /// one. The matrix tiles at the period of its side, so coordinates
    /// outside the matrix wrap.
    pub fn threshold(&self, x: usize, y: usize) -> f64 {
        let count = (self.side * self.side) as f64;
        let xx = x % self.side;
        let yy = y % self.side;
        let rank = self.ranks[yy * self.side + xx] as f64;
        (count - rank - 0.5) / count
    }
}

/// The dither pass: the precision plane is quantised to the storage depth
/// against the blue-noise threshold matrix. Every sample is replaced by the
/// floor of the sample plus its threshold, clamped to the range the depth
/// carries: a sample rounds up exactly where the threshold of its position
/// crosses the fractional part of the signal, so the rounding steps land on
/// the blue-noise positions of the matrix and the mean of the rounded samples
/// equals the signal.
pub fn dither<T: Depth>(plane: &PrecisionPlane, settings: &DitherSettings) -> R<Plane<T>> {
    plane.validate()?;
    settings.validate()?;
    let side = settings.matrix_side;
    let matrix = cached_blue_noise(side)?;
    let phase_x = settings.phase_x % side;
    let phase_y = settings.phase_y % side;
    let mut thresholds = Vec::with_capacity(side * side);
    for my in 0..side {
        let ty = (my + phase_y) % side;
        for mx in 0..side {
            thresholds.push(matrix.threshold((mx + phase_x) % side, ty));
        }
    }
    let width = plane.width;
    let height = plane.height;
    let workers = worker_count(width, height);
    let mut samples = vec![T::narrow_sample(0.0); plane.samples.len()];
    let dither_rows = |src: &[f64], dst: &mut [T], start_y: usize| {
        let rows = dst.len() / width;
        for local_y in 0..rows {
            let y = start_y + local_y;
            let trow = &thresholds[(y % side) * side..((y % side) + 1) * side];
            let srow = &src[local_y * width..(local_y + 1) * width];
            let drow = &mut dst[local_y * width..(local_y + 1) * width];
            for x in 0..width {
                let stepped = (srow[x] + trow[x % side]).floor();
                drow[x] = T::narrow_sample(stepped);
            }
        }
    };
    if workers <= 1 {
        dither_rows(&plane.samples, &mut samples, 0);
    } else {
        let rows_per = height.div_ceil(workers);
        let chunk_elems = rows_per * width;
        std::thread::scope(|scope| {
            for (band, (src_chunk, dst_chunk)) in plane
                .samples
                .chunks(chunk_elems)
                .zip(samples.chunks_mut(chunk_elems))
                .enumerate()
            {
                let start_y = band * rows_per;
                scope.spawn(move || dither_rows(src_chunk, dst_chunk, start_y));
            }
        });
    }
    Ok(Plane::new(width, height, samples))
}

fn cached_blue_noise(side: usize) -> R<DitherMatrix> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<usize, DitherMatrix>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = map.lock() {
        if let Some(m) = guard.get(&side) {
            return Ok(m.clone());
        }
    }
    let built = DitherMatrix::blue_noise(side)?;
    if let Ok(mut guard) = map.lock() {
        guard.insert(side, built.clone());
    }
    Ok(built)
}

/// The knobs of the grain pass.
#[derive(Clone, Debug)]
pub struct GrainSettings {
    /// The root-mean-square deviation the grain carries, in levels of the
    /// plane's own depth, at full visibility.
    pub amplitude: f64,
    /// The seed of the grain field; the same seed always draws the same
    /// grain.
    pub seed: u64,
    /// The share of the grain amplitude the chroma planes carry, from zero
    /// to one: grain sits mostly on the luma, the way grain sits on film.
    pub chroma_scale: f64,
}

impl Default for GrainSettings {
    fn default() -> Self {
        Self {
            amplitude: 2.0,
            seed: 0x9E3779B9,
            chroma_scale: 0.5,
        }
    }
}

impl GrainSettings {
    fn validate(&self) -> R<()> {
        if self.amplitude < 0.0 || !self.amplitude.is_finite() {
            return Err("grain_dither: the grain amplitude must not be negative".into());
        }
        if !(0.0..=1.0).contains(&self.chroma_scale) {
            return Err("grain_dither: the chroma grain scale must be within 0 and 1".into());
        }
        Ok(())
    }
}

/// The grain pass of one precision plane: the organic grain field is added at
/// the requested amplitude, weighted by the visibility curve that puts grain
/// in the midtones and halves it at the ends of the picture. The field is
/// normalised to unit root-mean-square over the plane, so the grain the pass
/// adds measures exactly the amplitude at full visibility.
pub fn add_grain(plane: &PrecisionPlane, settings: &GrainSettings) -> R<PrecisionPlane> {
    plane.validate()?;
    settings.validate()?;
    if settings.amplitude == 0.0 {
        return Ok(plane.clone());
    }
    let field = grain_field(plane.width, plane.height, settings.seed);
    let mut sum = 0.0f64;
    for &value in &field {
        sum += value * value;
    }
    let rms = (sum / field.len() as f64).sqrt();
    let scale = if rms > 0.0 {
        settings.amplitude / rms
    } else {
        0.0
    };
    let mut out = plane.clone();
    let max = plane.max;
    let workers = worker_count(plane.width, plane.height);
    if workers <= 1 {
        for (dst, &f) in out.samples.iter_mut().zip(field.iter()) {
            let base = *dst;
            let visibility = grain_visibility(base, max);
            *dst = base + scale * f * visibility;
        }
    } else {
        let chunk_elems = plane.height.div_ceil(workers) * plane.width;
        std::thread::scope(|scope| {
            for (dst_chunk, field_chunk) in out
                .samples
                .chunks_mut(chunk_elems)
                .zip(field.chunks(chunk_elems))
            {
                scope.spawn(move || {
                    for (dst, &f) in dst_chunk.iter_mut().zip(field_chunk.iter()) {
                        let base = *dst;
                        let visibility = grain_visibility(base, max);
                        *dst = base + scale * f * visibility;
                    }
                });
            }
        });
    }
    Ok(out)
}

/// The film-grain visibility curve: grain is strongest in the midtones and
/// halves at the black and white ends of the picture, the way grain sits on
/// film. The curve is defined over the range the source depth carries.
fn grain_visibility(value: f64, max: f64) -> f64 {
    let position = (2.0 * value / max - 1.0).clamp(-1.0, 1.0);
    1.0 - 0.5 * position.abs()
}

/// The organic grain field: multi-octave value noise over a lattice of
/// sixteen, eight and four pixel spacings, interpolated with the quintic that
/// is flat to the second derivative at the cell boundaries. The coarse
/// octaves carry the clumps of the grain and the fine octaves carry its
/// texture; the sum carries no pixel-level white speckle, which is what
/// separates grain from noise. The field is normalised by the octave amplitudes,
/// so its values sit near the range minus one to one.
fn grain_field(width: usize, height: usize, seed: u64) -> Vec<f64> {
    let mut field = vec![0.0f64; width * height];
    let amplitude_sum = 1.0 + 0.5 + 0.25;
    let workers = worker_count(width, height);
    for octave in 0..3u64 {
        let spacing = (16u64 >> octave) as usize;
        let amplitude = 1.0 / (1u64 << octave) as f64;
        let gw = width / spacing + 2;
        let gh = height / spacing + 2;
        let mut nodes = Vec::with_capacity(gw * gh);
        for gy in 0..gh {
            for gx in 0..gw {
                nodes.push(grain_node(seed, octave, gx as i64, gy as i64));
            }
        }
        let step_lut: Vec<f64> = (0..spacing)
            .map(|r| smooth_step(r as f64 / spacing as f64))
            .collect();
        let inv_sum = if octave == 2 {
            Some(1.0 / amplitude_sum)
        } else {
            None
        };
        let eval_rows = |dst: &mut [f64], start_y: usize| {
            let rows = dst.len() / width;
            for local_y in 0..rows {
                let y = start_y + local_y;
                let gy = y / spacing;
                let ty = step_lut[y % spacing];
                let row0 = &nodes[gy * gw..(gy + 1) * gw];
                let row1 = &nodes[(gy + 1) * gw..(gy + 2) * gw];
                let out_row = &mut dst[local_y * width..(local_y + 1) * width];
                for x in 0..width {
                    let gx = x / spacing;
                    let tx = step_lut[x % spacing];
                    let v00 = row0[gx];
                    let v10 = row0[gx + 1];
                    let v01 = row1[gx];
                    let v11 = row1[gx + 1];
                    let top = v00 + tx * (v10 - v00);
                    let bottom = v01 + tx * (v11 - v01);
                    let val = out_row[x] + amplitude * (top + ty * (bottom - top));
                    out_row[x] = match inv_sum {
                        Some(_) => val / amplitude_sum,
                        None => val,
                    };
                }
            }
        };
        if workers <= 1 {
            eval_rows(&mut field, 0);
        } else {
            let rows_per = height.div_ceil(workers);
            let chunk_elems = rows_per * width;
            std::thread::scope(|scope| {
                for (band, chunk) in field.chunks_mut(chunk_elems).enumerate() {
                    let start_y = band * rows_per;
                    scope.spawn(move || eval_rows(chunk, start_y));
                }
            });
        }
    }
    field
}

/// The stateless hash of one grain lattice node: the splitmix64 mixer of the
/// seed, the octave and the node position, so the same seed and node always
/// draw the same value, in any order, and the grain never depends on a clock
/// or a thread. The value sits in the range minus one to one.
fn grain_node(seed: u64, octave: u64, x: i64, y: i64) -> f64 {
    let mixed = seed
        ^ ((x as u64) << 32)
        ^ ((y as u64) & 0xFFFF_FFFF)
        ^ octave.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    mix_unit(mixed) * 2.0 - 1.0
}

/// The splitmix64 finalizer mapped into the range zero to one: the mixer the
/// grain hash and the threshold matrix share, so the same input always draws
/// the same value.
fn mix_unit(mixed: u64) -> f64 {
    let mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D049BB133111EB);
    let mixed = mixed ^ (mixed >> 31);
    (mixed >> 11) as f64 / ((1u64 << 53) as f64 - 1.0)
}

/// The smooth interpolation curve: the quintic that is flat to the second
/// derivative at both ends of its interval, so the grain clumps carry no grid
/// lines.
fn smooth_step(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// The knobs of the full pipeline: the knobs of every pass.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The deband pass.
    pub deband: DebandSettings,
    /// The grain pass.
    pub grain: GrainSettings,
    /// The dither pass.
    pub dither: DitherSettings,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            deband: DebandSettings::default(),
            grain: GrainSettings::default(),
            dither: DitherSettings::default(),
        }
    }
}

impl Settings {
    fn validate(&self) -> R<()> {
        self.deband.validate()?;
        self.grain.validate()?;
        self.dither.validate()?;
        Ok(())
    }
}

/// The full chain of one picture: the deband pass, the grain pass, then the
/// dither pass back to the storage depth of the picture. The chroma planes
/// carry the grain at the share the grain settings ask for.
pub fn process<T: Depth>(picture: &Yuv<T>, settings: &Settings) -> R<Yuv<T>> {
    picture.validate()?;
    settings.validate()?;
    let chroma = GrainSettings {
        amplitude: settings.grain.amplitude * settings.grain.chroma_scale,
        ..settings.grain.clone()
    };
    let luma = add_grain(&deband(&picture.luma, &settings.deband)?, &settings.grain)?;
    let cb = add_grain(&deband(&picture.cb, &settings.deband)?, &chroma)?;
    let cr = add_grain(&deband(&picture.cr, &settings.deband)?, &chroma)?;
    Ok(Yuv {
        luma: dither(&luma, &settings.dither)?,
        cb: dither(&cb, &settings.dither)?,
        cr: dither(&cr, &settings.dither)?,
    })
}

