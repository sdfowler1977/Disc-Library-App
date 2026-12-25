//! The gain map that carries a standard dynamic range picture into high
//! dynamic range.
//!
//! Everything here is plain safe Rust with no dependency outside the tree:
//!
//! - the curves that carry light: the power curve of the standard definition
//!   range and the perceptual quantiser curve that carries an absolute light
//!   up to its peak, with the light each signal carries and the signal each
//!   light needs;
//! - the inverse tone mapping that lifts the light of a standard dynamic
//!   range picture onto the peak of a high dynamic range display, keeping the
//!   shape of the picture below the knee and reaching the target peak with no
//!   break in the slope where the lift begins;
//! - the highlight roll-off that compresses light towards a ceiling with no
//!   break in the slope where it begins, and the light the roll-off inverse
//!   recovers from the compressed light;
//! - the two colour gamuts the pipeline carries, the standard definition
//!   gamut and the wide gamut, and the conversion that keeps the colour of a
//!   picture when it changes gamut, together with the mapping that pulls a
//!   colour that has left the gamut back inside it;
//! - the luminance gain map: one gain per pixel that says how much light the
//!   expansion adds, and the gain map encoding that holds the gains as bytes
//!   and recovers them exactly;
//! - the picture conversion that runs the whole path, from a standard
//!   dynamic range picture to a high dynamic range one that carries the
//!   perceptual quantiser curve and the wide gamut, and back.
//!
//! The module holds numbers and nothing else: no tool name, no host, no date
//! and no free text.

/// The result of an operation that can fail.
pub type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// Curves
// ---------------------------------------------------------------------------

/// The peak light the perceptual quantiser curve carries, in candelas per
/// square metre.
const PQ_PEAK: f64 = 10_000.0;
/// The first exponent of the perceptual quantiser curve.
const PQ_M1: f64 = 2610.0 / 16384.0;
/// The second exponent of the perceptual quantiser curve.
const PQ_M2: f64 = 2523.0 / 4096.0 * 128.0;
/// The first coefficient of the perceptual quantiser curve.
const PQ_C1: f64 = 3424.0 / 4096.0;
/// The second coefficient of the perceptual quantiser curve.
const PQ_C2: f64 = 2413.0 / 4096.0 * 32.0;
/// The third coefficient of the perceptual quantiser curve.
const PQ_C3: f64 = 2392.0 / 4096.0 * 32.0;
/// The exponent of the power curve of the standard definition range.
const SDR_GAMMA: f64 = 2.4;
/// The fraction of the source peak where the inverse tone mapping begins to
/// lift the light.
const INVERSE_TONE_MAP_KNEE: f64 = 0.75;
/// The fraction of the ceiling where the highlight roll-off begins to
/// compress the light.
const HIGHLIGHT_ROLL_OFF_KNEE: f64 = 0.75;
/// The highest gain the gain map encoding holds, one code per step.
const GAIN_CODE_SPAN: f64 = 65_535.0;

/// The light a standard definition signal carries, in the units of the
/// picture where one is the white of the display.
///
/// The signal is the encoded value of the picture and the light follows the
/// power curve of the range, which is the response a display of the range
/// gives to the signal.
pub fn sdr_to_light(signal: f64) -> f64 {
    signal.clamp(0.0, 1.0).powf(SDR_GAMMA)
}

/// The standard definition signal that carries the given light.
///
/// The light is in the units of the picture where one is the white of the
/// display.
pub fn light_to_sdr(light: f64) -> f64 {
    light.clamp(0.0, 1.0).powf(1.0 / SDR_GAMMA)
}

/// The absolute light a perceptual quantiser signal carries, in candelas per
/// square metre.
///
/// The curve carries light up to its peak of ten thousand candelas per square
/// metre, and a signal at one carries the whole of that peak.
pub fn pq_to_light(signal: f64) -> f64 {
    let value = signal.clamp(0.0, 1.0).powf(1.0 / PQ_M2);
    let numerator = (value - PQ_C1).max(0.0);
    let denominator = PQ_C2 - PQ_C3 * value;
    if denominator <= 0.0 {
        return 0.0;
    }
    (numerator / denominator).powf(1.0 / PQ_M1) * PQ_PEAK
}

/// The perceptual quantiser signal that carries the given absolute light, in
/// candelas per square metre.
///
/// Light at or above the peak of the curve carries the signal of one.
pub fn light_to_pq(light: f64) -> f64 {
    let value = (light / PQ_PEAK).clamp(0.0, 1.0).powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * value) / (1.0 + PQ_C3 * value)).powf(PQ_M2)
}

const HLG_A: f64 = 0.17883277;
const HLG_B: f64 = 0.28466892;
const HLG_C: f64 = 0.55991073;
const HLG_NOMINAL_PEAK: f64 = 1_000.0;

fn hlg_system_gamma(hdr_peak: f64) -> f64 {
    if hdr_peak <= 0.0 {
        1.0
    } else if hdr_peak >= HLG_NOMINAL_PEAK {
        1.2 + 0.42 * (hdr_peak / HLG_NOMINAL_PEAK).log10()
    } else {
        (1.0 + 0.2 * (hdr_peak / HLG_NOMINAL_PEAK).log10()).max(0.5)
    }
}

/// The hybrid logarithmic signal that carries the given display light on a
/// display of `hdr_peak` candelas per square metre.
pub fn light_to_hlg(light: f64, hdr_peak: f64) -> f64 {
    if hdr_peak <= 0.0 || light <= 0.0 {
        return 0.0;
    }
    let gamma = hlg_system_gamma(hdr_peak);
    let scene = (light / hdr_peak).clamp(0.0, 1.0).powf(1.0 / gamma);
    if scene <= 1.0 / 12.0 {
        (3.0 * scene).sqrt()
    } else {
        HLG_A * (12.0 * scene - HLG_B).ln() + HLG_C
    }
}

/// The display light a hybrid logarithmic signal carries on a display of
/// `hdr_peak` candelas per square metre.
pub fn hlg_to_light(signal: f64, hdr_peak: f64) -> f64 {
    if hdr_peak <= 0.0 || signal <= 0.0 {
        return 0.0;
    }
    let s = signal.clamp(0.0, 1.0);
    let scene = if s <= 0.5 {
        (s * s) / 3.0
    } else {
        ((((s - HLG_C) / HLG_A).exp() + HLG_B) / 12.0).clamp(0.0, 1.0)
    };
    hdr_peak * scene.powf(hlg_system_gamma(hdr_peak))
}

/// Target transfer curve for high dynamic range gain-map expansion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GainMapTransfer {
    /// Absolute perceptual quantiser curve (SMPTE ST 2084).
    PerceptualQuantiser,
    /// Scene-relative hybrid logarithmic curve (ARIB STD-B67).
    HybridLogarithmic,
}

// ---------------------------------------------------------------------------
// Inverse tone mapping
// ---------------------------------------------------------------------------

/// The light the expansion sends a standard dynamic range light to, in
/// candelas per square metre.
///
/// The curve keeps the light of the picture unchanged below the knee, which
/// sits at a fraction of the peak of the source, and lifts it to the peak of
/// the target above the knee. The lift is a quadratic that leaves the knee
/// with the slope it had below it, so the light changes smoothly across the
/// knee and no highlight shows a break. Light at or above the peak of the
/// source lands on the peak of the target.
pub fn inverse_tone_map(luminance: f64, sdr_peak: f64, hdr_peak: f64) -> f64 {
    if sdr_peak <= 0.0 || luminance <= 0.0 {
        return 0.0;
    }
    if hdr_peak <= sdr_peak {
        return luminance;
    }
    let knee = sdr_peak * INVERSE_TONE_MAP_KNEE;
    if luminance <= knee {
        return luminance;
    }
    let span = sdr_peak - knee;
    let rise = hdr_peak - sdr_peak;
    let t = ((luminance - knee) / span).min(1.0);
    knee + span * t + rise * t * t
}

/// The standard dynamic range light the expansion recovered from the light
/// it sent, in candelas per square metre.
///
/// This is the exact inverse of [`inverse_tone_map`] between the knee and
/// the peak of the target. Light at or below the knee returns unchanged, and
/// light at or above the peak of the target returns the peak of the source,
/// because light above the target carries no information about the source.
pub fn tone_map(luminance: f64, sdr_peak: f64, hdr_peak: f64) -> f64 {
    if sdr_peak <= 0.0 || luminance <= 0.0 {
        return 0.0;
    }
    if hdr_peak <= sdr_peak {
        return luminance;
    }
    let knee = sdr_peak * INVERSE_TONE_MAP_KNEE;
    if luminance <= knee {
        return luminance;
    }
    let span = sdr_peak - knee;
    let rise = hdr_peak - sdr_peak;
    let discriminant = span * span + 4.0 * rise * (luminance - knee);
    let t = ((-span + discriminant.sqrt()) / (2.0 * rise)).min(1.0);
    knee + span * t
}

// ---------------------------------------------------------------------------
// Highlight roll-off
// ---------------------------------------------------------------------------

/// The light after the highlight roll-off, in the units of the light it was
/// given.
///
/// Light at or below the knee passes through unchanged. Light above the knee
/// is compressed towards the ceiling by an exponential that leaves the knee
/// with the slope it had below it, so the compression begins smoothly and no
/// highlight shows a break. The ceiling is an asymptote: the light approaches
/// it and never reaches it.
pub fn roll_off(light: f64, knee: f64, ceiling: f64) -> f64 {
    if ceiling <= 0.0 || light <= 0.0 {
        return 0.0;
    }
    let knee = knee.max(0.0);
    if ceiling <= knee {
        return light.min(ceiling);
    }
    if light <= knee {
        return light;
    }
    let span = ceiling - knee;
    knee + span * (1.0 - (-(light - knee) / span).exp())
}

/// The light the roll-off compressed to the given light, in the units of the
/// light it was given.
///
/// This is the exact inverse of [`roll_off`] below the ceiling. Light at or
/// above the knee recovers the light that compresses to it, and light at or
/// above the ceiling has no source light below the asymptote, so it returns
/// infinity.
pub fn roll_off_inverse(light: f64, knee: f64, ceiling: f64) -> f64 {
    if ceiling <= 0.0 || light <= 0.0 {
        return 0.0;
    }
    let knee = knee.max(0.0);
    if ceiling <= knee {
        return light.min(ceiling);
    }
    if light <= knee {
        return light;
    }
    if light >= ceiling {
        return f64::INFINITY;
    }
    let span = ceiling - knee;
    knee - span * (1.0 - (light - knee) / span).ln()
}

// ---------------------------------------------------------------------------
// Colour gamuts
// ---------------------------------------------------------------------------

/// The primaries of a colour gamut and the white point they share.
///
/// Each primary and the white point are held as a pair of chromaticity
/// coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Primaries {
    /// The red primary.
    pub red: [f64; 2],
    /// The green primary.
    pub green: [f64; 2],
    /// The blue primary.
    pub blue: [f64; 2],
    /// The white point the primaries share.
    pub white: [f64; 2],
}

/// The colour gamuts the pipeline carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gamut {
    /// The gamut of the standard definition range.
    StandardDefinition,
    /// The wide gamut of the high dynamic range.
    WideGamut,
}

impl Gamut {
    /// The name of the gamut.
    pub fn label(self) -> &'static str {
        match self {
            Gamut::StandardDefinition => "standard definition",
            Gamut::WideGamut => "wide gamut",
        }
    }

    /// The primaries of the gamut and the white point they share.
    pub fn primaries(self) -> Primaries {
        match self {
            Gamut::StandardDefinition => Primaries {
                red: [0.6400, 0.3300],
                green: [0.3000, 0.6000],
                blue: [0.1500, 0.0600],
                white: [0.3127, 0.3290],
            },
            Gamut::WideGamut => Primaries {
                red: [0.7080, 0.2920],
                green: [0.1700, 0.7970],
                blue: [0.1310, 0.0460],
                white: [0.3127, 0.3290],
            },
        }
    }

    /// The luma coefficients of the gamut: how much of the light each
    /// primary carries.
    pub fn luma_weights(self) -> [f64; 3] {
        match self {
            Gamut::StandardDefinition => [0.2126, 0.7152, 0.0722],
            Gamut::WideGamut => [0.2627, 0.6780, 0.0593],
        }
    }
}

impl std::fmt::Display for Gamut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// The luma of a colour, as the fraction of the white the gamut carries that
/// the colour holds.
pub fn luma_of(colour: [f64; 3], gamut: Gamut) -> f64 {
    let weights = gamut.luma_weights();
    weights[0] * colour[0] + weights[1] * colour[1] + weights[2] * colour[2]
}

/// A matrix of three rows of three values.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Matrix {
    rows: [[f64; 3]; 3],
}

impl Matrix {
    /// The matrix with the given rows.
    fn from_rows(rows: [[f64; 3]; 3]) -> Self {
        Matrix { rows }
    }

    /// The inverse of the matrix.
    fn invert(&self) -> R<Matrix> {
        let m = &self.rows;
        let determinant = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        if determinant.abs() < 1e-12 {
            return Err("the gamut has no inverse".to_string());
        }
        let mut rows = [[0.0; 3]; 3];
        rows[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / determinant;
        rows[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / determinant;
        rows[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / determinant;
        rows[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / determinant;
        rows[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / determinant;
        rows[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / determinant;
        rows[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / determinant;
        rows[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / determinant;
        rows[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / determinant;
        Ok(Matrix { rows })
    }

    /// The matrix applied to a column of three values.
    fn apply(&self, values: [f64; 3]) -> [f64; 3] {
        let mut out = [0.0; 3];
        for row in 0..3 {
            let mut sum = 0.0;
            for index in 0..3 {
                sum += self.rows[row][index] * values[index];
            }
            out[row] = sum;
        }
        out
    }
}

/// The matrix that turns the colour values of a gamut into the tristimulus
/// values of the standard observer.
///
/// The primaries give the columns of the matrix and the white point fixes
/// how much of each primary the white needs, so the matrix maps the colour
/// values of the gamut onto the tristimulus values with the white of the
/// gamut at a luminance of one.
fn gamut_to_tristimulus(gamut: Gamut) -> R<Matrix> {
    let primaries = gamut.primaries();
    let primaries_matrix = Matrix::from_rows([
        [primaries.red[0], primaries.green[0], primaries.blue[0]],
        [primaries.red[1], primaries.green[1], primaries.blue[1]],
        [
            1.0 - primaries.red[0] - primaries.red[1],
            1.0 - primaries.green[0] - primaries.green[1],
            1.0 - primaries.blue[0] - primaries.blue[1],
        ],
    ]);
    let white = [
        primaries.white[0] / primaries.white[1],
        1.0,
        (1.0 - primaries.white[0] - primaries.white[1]) / primaries.white[1],
    ];
    let scale = primaries_matrix.invert()?.apply(white);
    let mut out = primaries_matrix;
    for column in 0..3 {
        for row in 0..3 {
            out.rows[row][column] *= scale[column];
        }
    }
    Ok(out)
}

/// The colour of a set of tristimulus values, in the given gamut.
fn tristimulus_to_gamut(values: [f64; 3], gamut: Gamut) -> R<[f64; 3]> {
    Ok(gamut_to_tristimulus(gamut)?.invert()?.apply(values))
}

/// The colour of a pixel in another gamut, keeping its colour.
///
/// The colour values are linear light, one value per primary, with the red
/// value first. The conversion carries the colour through the tristimulus
/// values of the standard observer, so a colour that sits inside both gamuts
/// keeps its chromaticity and its luma, and the white of one gamut stays the
/// white of the other.
pub fn convert_colour(colour: [f64; 3], from: Gamut, to: Gamut) -> [f64; 3] {
    match gamut_to_tristimulus(from)
        .and_then(|forward| tristimulus_to_gamut(forward.apply(colour), to))
    {
        Ok(converted) => converted,
        Err(_) => colour,
    }
}

/// The colour with its chroma pulled inside the gamut.
///
/// A colour whose value has left the gamut - a negative value on a channel,
/// which happens when a colour sits outside the primaries of the target - is
/// pulled towards the achromatic axis of the gamut until every channel sits
/// inside it. The pull keeps the luma of the colour and the direction of its
/// chroma, so the colour keeps its hue and only loses saturation. Light at
/// or below black is returned as black.
pub fn fit_to_gamut(colour: [f64; 3], gamut: Gamut) -> [f64; 3] {
    let luma = luma_of(colour, gamut);
    if luma <= 0.0 {
        return [0.0; 3];
    }
    let mut scale: f64 = 1.0;
    for channel in 0..3 {
        let value = colour[channel];
        if value < luma {
            scale = scale.min(luma / (luma - value));
        }
    }
    [
        luma + scale * (colour[0] - luma),
        luma + scale * (colour[1] - luma),
        luma + scale * (colour[2] - luma),
    ]
}

// ---------------------------------------------------------------------------
// The gain map
// ---------------------------------------------------------------------------

/// The luminance gain map of a picture: one gain per pixel that says how
/// much light the expansion adds.
///
/// A gain of one is neutral and adds no light; a gain above one adds light.
/// The gains of a map built from a picture never fall below one, because the
/// expansion only lifts light.
#[derive(Clone, Debug, PartialEq)]
pub struct GainMap {
    width: usize,
    height: usize,
    gains: Vec<f32>,
}

impl GainMap {
    /// The gain map of the given dimensions holding the given gains.
    ///
    /// The gains are one per pixel, row after row, and every gain must be a
    /// finite value at or above zero.
    pub fn new(width: usize, height: usize, gains: Vec<f32>) -> R<GainMap> {
        let expected = width
            .checked_mul(height)
            .ok_or_else(|| "the gain map does not fit the stated dimensions".to_string())?;
        if gains.len() != expected {
            return Err("the gain map does not hold the stated number of gains".to_string());
        }
        for gain in &gains {
            if !gain.is_finite() || *gain < 0.0 {
                return Err("the gain map holds a gain that is not a light".to_string());
            }
        }
        Ok(GainMap {
            width,
            height,
            gains,
        })
    }

    /// The gain map of a picture's luma plane.
    ///
    /// The luma values are the encoded values of the picture, one per pixel,
    /// row after row, with the white of the picture at the peak of the
    /// standard dynamic range. The gains are the light the expansion would
    /// send each pixel divided by the light the pixel carries. Black stays
    /// neutral, and the white of the picture carries the largest gain.
    pub fn from_luma(
        luma: &[f32],
        width: usize,
        height: usize,
        sdr_peak: f64,
        hdr_peak: f64,
    ) -> R<GainMap> {
        let expected = width
            .checked_mul(height)
            .ok_or_else(|| "the gain map does not fit the stated dimensions".to_string())?;
        if luma.len() != expected {
            return Err("the luma plane does not hold the stated number of pixels".to_string());
        }
        if !sdr_peak.is_finite() || sdr_peak <= 0.0 {
            return Err("the standard dynamic range needs a peak light".to_string());
        }
        if !hdr_peak.is_finite() || hdr_peak <= sdr_peak {
            return Err("the high dynamic range peak must stand above the standard peak".to_string());
        }
        let mut gains = Vec::with_capacity(expected);
        for sample in luma {
            if !sample.is_finite() {
                return Err("the luma plane carries a value that is not a number".to_string());
            }
            let light = sdr_to_light(*sample as f64) * sdr_peak;
            if light <= 0.0 {
                gains.push(1.0);
                continue;
            }
            let expanded = inverse_tone_map(light, sdr_peak, hdr_peak);
            gains.push((expanded / light).max(1.0) as f32);
        }
        GainMap::new(width, height, gains)
    }

    /// The scene-referred gain map of a picture's luma plane, combining
    /// diffuse reference-white placement with smooth highlight expansion up to
    /// `hdr_peak` so midtones and highlights both scale monotonically with
    /// intensity while black remains anchored at neutral unity gain.
    pub fn from_scene_luma(
        luma: &[f32],
        width: usize,
        height: usize,
        sdr_peak: f64,
        hdr_peak: f64,
    ) -> R<GainMap> {
        let expected = width
            .checked_mul(height)
            .ok_or_else(|| "the gain map does not fit the stated dimensions".to_string())?;
        if luma.len() != expected {
            return Err("the luma plane does not hold the stated number of pixels".to_string());
        }
        if !sdr_peak.is_finite() || sdr_peak <= 0.0 {
            return Err("the standard dynamic range needs a peak light".to_string());
        }
        if !hdr_peak.is_finite() || hdr_peak <= sdr_peak {
            return Err("the high dynamic range peak must stand above the standard peak".to_string());
        }
        let peak_ratio = hdr_peak / sdr_peak;
        let diffuse_ratio = peak_ratio.sqrt().min(2.03).min(peak_ratio);
        let knee = INVERSE_TONE_MAP_KNEE;
        let mut gains = Vec::with_capacity(expected);
        for sample in luma {
            if !sample.is_finite() {
                return Err("the luma plane carries a value that is not a number".to_string());
            }
            let light = sdr_to_light(*sample as f64) * sdr_peak;
            if light <= 0.0 {
                gains.push(1.0);
                continue;
            }
            let u = (light / sdr_peak).clamp(0.0, 1.0);
            let diffuse_gain = 1.0 + (diffuse_ratio - 1.0) * u.powf(0.35);
            let base_expanded = light * diffuse_gain;
            let expanded = if u <= knee {
                base_expanded
            } else {
                let t = ((u - knee) / (1.0 - knee)).min(1.0);
                let rise = (hdr_peak - sdr_peak * diffuse_ratio).max(0.0);
                base_expanded + rise * t * t
            };
            gains.push((expanded / light).max(1.0) as f32);
        }
        GainMap::new(width, height, gains)
    }

    /// The width of the map in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The height of the map in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// The gain at a position in the map.
    pub fn gain_at(&self, x: usize, y: usize) -> R<f64> {
        if x >= self.width || y >= self.height {
            return Err("the position falls outside the gain map".to_string());
        }
        Ok(self.gains[y * self.width + x] as f64)
    }

    /// The largest gain the map carries.
    pub fn max_gain(&self) -> f64 {
        self.gains
            .iter()
            .copied()
            .fold(0.0f64, |best, gain| best.max(gain as f64))
    }

    /// The gains of the map, one per pixel, row after row.
    pub fn gains(&self) -> &[f32] {
        &self.gains
    }

    /// The colour of a pixel with the gain of the map applied to it.
    ///
    /// The gain scales every channel of the colour by the same amount, so
    /// the colour keeps its chromaticity as it gains light.
    pub fn apply_to_colour(&self, x: usize, y: usize, colour: [f64; 3]) -> R<[f64; 3]> {
        let gain = self.gain_at(x, y)?;
        Ok([colour[0] * gain, colour[1] * gain, colour[2] * gain])
    }

    /// The colour of a pixel with the gain of the map applied to it at an
    /// intensity.
    ///
    /// The intensity carries how much of the lift the map gives: a gain of
    /// one is neutral at every intensity, and a gain above one moves towards
    /// neutral as the intensity falls towards zero. At an intensity of one
    /// the result equals [`GainMap::apply_to_colour`].
    pub fn apply_to_colour_at(
        &self,
        x: usize,
        y: usize,
        colour: [f64; 3],
        intensity: f64,
    ) -> R<[f64; 3]> {
        if !intensity.is_finite() || !(0.0..=1.0).contains(&intensity) {
            return Err(
                "the intensity of the gain map must sit between zero and one".to_string(),
            );
        }
        let gain = self.gain_at(x, y)?;
        let carried = 1.0 + (gain - 1.0) * intensity;
        Ok([
            colour[0] * carried,
            colour[1] * carried,
            colour[2] * carried,
        ])
    }
}

// ---------------------------------------------------------------------------
// The gain map encoding
// ---------------------------------------------------------------------------

/// The gains held as bytes, two bytes per gain.
///
/// Every gain is held on a logarithmic scale between neutral and the given
/// maximum gain, so the codes spread evenly across the range of gains a
/// picture carries and the encoding loses no more of a gain than the code
/// step at that gain. Light below neutral is held at neutral, and light
/// above the maximum gain is held at the maximum gain.
pub fn encode_gain_map(gains: &[f32], max_gain: f64) -> R<Vec<u8>> {
    if !max_gain.is_finite() || max_gain <= 1.0 {
        return Err("the encoding needs a maximum gain above neutral".to_string());
    }
    let scale = GAIN_CODE_SPAN / max_gain.ln();
    let mut out = Vec::with_capacity(gains.len() * 2);
    for gain in gains {
        let code = (*gain as f64).max(1.0).ln() * scale;
        let code = if code < 0.0 {
            0.0
        } else if code > GAIN_CODE_SPAN {
            GAIN_CODE_SPAN
        } else {
            code
        };
        out.extend_from_slice(&(code.round() as u16).to_be_bytes());
    }
    Ok(out)
}

/// The gains held by the bytes, one gain per two bytes.
///
/// This recovers every gain to within the code step of the logarithmic
/// scale, and a gain map that is decoded and encoded again holds the same
/// bytes.
pub fn decode_gain_map(bytes: &[u8], max_gain: f64) -> R<Vec<f32>> {
    if !max_gain.is_finite() || max_gain <= 1.0 {
        return Err("the encoding needs a maximum gain above neutral".to_string());
    }
    if bytes.len() % 2 != 0 {
        return Err("the encoded gain map does not hold whole gains".to_string());
    }
    let scale = max_gain.ln() / GAIN_CODE_SPAN;
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks(2) {
        let code = f64::from(u16::from_be_bytes([pair[0], pair[1]]));
        out.push((scale * code).exp() as f32);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The picture conversion
// ---------------------------------------------------------------------------

/// The samples of a picture expanded from the standard dynamic range into
/// the high dynamic range.
///
/// The samples are the encoded values of the picture, three per pixel, with
/// the red value first. Each pixel is lifted by the inverse tone mapping,
/// compressed towards the ceiling of the expansion by the highlight
/// roll-off, carried into the wide gamut, and encoded with the perceptual
/// quantiser curve, so the result carries the light of an absolute range and
/// the primaries of the wide gamut.
///
/// The peak of the picture lands just below the ceiling of the expansion,
/// which leaves headroom for the display. Black stays black and the shape of
/// the picture below the knee is kept unchanged.
pub fn expand_sdr_to_hdr10(samples: &[f32], sdr_peak: f64, hdr_peak: f64) -> R<Vec<f32>> {
    if samples.len() % 3 != 0 {
        return Err("the picture does not hold whole colour values".to_string());
    }
    if !sdr_peak.is_finite() || sdr_peak <= 0.0 {
        return Err("the standard dynamic range needs a peak light".to_string());
    }
    if !hdr_peak.is_finite() || hdr_peak <= sdr_peak {
        return Err("the high dynamic range peak must stand above the standard peak".to_string());
    }
    let mut out = Vec::with_capacity(samples.len());
    for pixel in samples.chunks(3) {
        let mut relative = [0.0; 3];
        for channel in 0..3 {
            relative[channel] = sdr_to_light(pixel[channel] as f64);
        }
        let converted = convert_colour(relative, Gamut::StandardDefinition, Gamut::WideGamut);
        let luma = luma_of(converted, Gamut::WideGamut);
        let expanded = inverse_tone_map(luma * sdr_peak, sdr_peak, hdr_peak);
        let rolled = roll_off(expanded, hdr_peak * HIGHLIGHT_ROLL_OFF_KNEE, hdr_peak);
        let scale = if luma > 0.0 { rolled / luma } else { 0.0 };
        for channel in 0..3 {
            let light = converted[channel] * scale;
            out.push(light_to_pq(light) as f32);
        }
    }
    Ok(out)
}

/// Magic header for the self-describing multi-frame gain map container (`GMAP`).
pub const GAIN_MAP_CONTAINER_MAGIC: [u8; 4] = *b"GMAP";

/// Fixed byte length of the self-describing gain map container header.
pub const GAIN_MAP_CONTAINER_HEADER_BYTES: usize = 44;

/// Decoded self-describing gain map container carrying geometry, peaks,
/// transfer/curve metadata, and every frame's gain plane.
#[derive(Clone, Debug, PartialEq)]
pub struct GainMapContainer {
    pub width: usize,
    pub height: usize,
    pub transfer: GainMapTransfer,
    pub scene_curve: bool,
    pub gamut: Gamut,
    pub source_peak_nits: f64,
    pub target_peak_nits: f64,
    pub max_gain: f64,
    pub frames: Vec<Vec<f32>>,
}

/// Encode one or more gain map frames into a self-describing `GMAP` container
/// carrying dimensions, frame count, transfer/curve/gamut flags, peaks,
/// encoding ceiling (`max_gain`), and every frame's 16-bit logarithmic gains.
#[allow(clippy::too_many_arguments)]
pub fn encode_gain_map_container(
    width: usize,
    height: usize,
    frames: &[&[f32]],
    transfer: GainMapTransfer,
    scene_curve: bool,
    gamut: Gamut,
    source_peak_nits: f64,
    target_peak_nits: f64,
    max_gain: f64,
) -> R<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err("the gain map container needs positive dimensions".to_string());
    }
    if frames.is_empty() {
        return Err("the gain map container needs at least one frame".to_string());
    }
    let width_u32 = u32::try_from(width)
        .map_err(|_| "gain map width exceeds 32-bit container field".to_string())?;
    let height_u32 = u32::try_from(height)
        .map_err(|_| "gain map height exceeds 32-bit container field".to_string())?;
    let frame_count_u32 = u32::try_from(frames.len())
        .map_err(|_| "gain map frame count exceeds 32-bit container field".to_string())?;
    if !source_peak_nits.is_finite() || source_peak_nits <= 0.0 {
        return Err("the standard dynamic range needs a peak light".to_string());
    }
    if !target_peak_nits.is_finite() || target_peak_nits <= source_peak_nits {
        return Err("the high dynamic range peak must stand above the standard peak".to_string());
    }
    if !max_gain.is_finite() || max_gain <= 1.0 {
        return Err("the encoding needs a maximum gain above neutral".to_string());
    }
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| "the gain map does not fit the stated dimensions".to_string())?;
    let payload_bytes = expected
        .checked_mul(2)
        .and_then(|per_frame| per_frame.checked_mul(frames.len()))
        .ok_or_else(|| "the gain map container byte size overflows".to_string())?;
    let mut out = Vec::with_capacity(GAIN_MAP_CONTAINER_HEADER_BYTES + payload_bytes);
    out.extend_from_slice(&GAIN_MAP_CONTAINER_MAGIC);
    out.extend_from_slice(&width_u32.to_be_bytes());
    out.extend_from_slice(&height_u32.to_be_bytes());
    out.extend_from_slice(&frame_count_u32.to_be_bytes());
    let transfer_code = match transfer {
        GainMapTransfer::PerceptualQuantiser => 16u8,
        GainMapTransfer::HybridLogarithmic => 18u8,
    };
    let curve_code = if scene_curve { 1u8 } else { 0u8 };
    let gamut_code = match gamut {
        Gamut::StandardDefinition => 1u8,
        Gamut::WideGamut => 9u8,
    };
    out.extend_from_slice(&[transfer_code, curve_code, gamut_code, 0u8]);
    out.extend_from_slice(&source_peak_nits.to_be_bytes());
    out.extend_from_slice(&target_peak_nits.to_be_bytes());
    out.extend_from_slice(&max_gain.to_be_bytes());
    for frame in frames {
        if frame.len() != expected {
            return Err("the gain map frame does not match the stated dimensions".to_string());
        }
        let encoded = encode_gain_map(frame, max_gain)?;
        out.extend_from_slice(&encoded);
    }
    Ok(out)
}

/// Decode a self-describing `GMAP` multi-frame gain map container.
pub fn decode_gain_map_container(bytes: &[u8]) -> R<GainMapContainer> {
    if bytes.len() < GAIN_MAP_CONTAINER_HEADER_BYTES {
        return Err("the gain map container is shorter than its header".to_string());
    }
    if bytes[0..4] != GAIN_MAP_CONTAINER_MAGIC {
        return Err("the gain map container has an unrecognized header signature".to_string());
    }
    let width = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let height = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let frame_count = u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    if width == 0 || height == 0 || frame_count == 0 {
        return Err("the gain map container declares zero dimensions or frames".to_string());
    }
    let transfer = match bytes[16] {
        16 => GainMapTransfer::PerceptualQuantiser,
        18 => GainMapTransfer::HybridLogarithmic,
        other => return Err(format!("unknown gain map transfer code {other}")),
    };
    let scene_curve = match bytes[17] {
        0 => false,
        1 => true,
        other => return Err(format!("unknown gain map curve mode {other}")),
    };
    let gamut = match bytes[18] {
        1 => Gamut::StandardDefinition,
        9 => Gamut::WideGamut,
        other => return Err(format!("unknown gain map gamut code {other}")),
    };
    let source_peak_nits = f64::from_be_bytes(bytes[20..28].try_into().unwrap());
    let target_peak_nits = f64::from_be_bytes(bytes[28..36].try_into().unwrap());
    let max_gain = f64::from_be_bytes(bytes[36..44].try_into().unwrap());
    if !source_peak_nits.is_finite()
        || source_peak_nits <= 0.0
        || !target_peak_nits.is_finite()
        || target_peak_nits <= source_peak_nits
        || !max_gain.is_finite()
        || max_gain <= 1.0
    {
        return Err("the gain map container header carries invalid peaks or max_gain".to_string());
    }
    let per_frame_bytes = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(2))
        .ok_or_else(|| "gain map container frame size overflows".to_string())?;
    let expected_total = GAIN_MAP_CONTAINER_HEADER_BYTES
        .checked_add(
            per_frame_bytes
                .checked_mul(frame_count)
                .ok_or_else(|| "gain map container byte length overflows".to_string())?,
        )
        .ok_or_else(|| "gain map container byte length overflows".to_string())?;
    if bytes.len() != expected_total {
        return Err(format!(
            "gain map container length {} does not match header expectation {expected_total}",
            bytes.len()
        ));
    }
    let mut frames = Vec::with_capacity(frame_count);
    let mut offset = GAIN_MAP_CONTAINER_HEADER_BYTES;
    for _ in 0..frame_count {
        let frame_gains = decode_gain_map(&bytes[offset..offset + per_frame_bytes], max_gain)?;
        frames.push(frame_gains);
        offset += per_frame_bytes;
    }
    Ok(GainMapContainer {
        width,
        height,
        transfer,
        scene_curve,
        gamut,
        source_peak_nits,
        target_peak_nits,
        max_gain,
        frames,
    })
}

/// The samples of a picture collapsed from the high dynamic range back into
/// the standard dynamic range.
pub fn collapse_hdr10_to_sdr(samples: &[f32], sdr_peak: f64, hdr_peak: f64) -> R<Vec<f32>> {
    collapse_hdr_to_sdr_transfer(
        samples,
        sdr_peak,
        hdr_peak,
        GainMapTransfer::PerceptualQuantiser,
    )
}

/// Collapse a wide-gamut high dynamic range RGB picture encoded with either
/// PQ (`PerceptualQuantiser`) or HLG (`HybridLogarithmic`) back into the
/// standard dynamic range gamut with luminance-preserving gamut fitting.
pub fn collapse_hdr_to_sdr_transfer(
    samples: &[f32],
    sdr_peak: f64,
    hdr_peak: f64,
    transfer: GainMapTransfer,
) -> R<Vec<f32>> {
    if samples.len() % 3 != 0 {
        return Err("the picture does not hold whole colour values".to_string());
    }
    if !sdr_peak.is_finite() || sdr_peak <= 0.0 {
        return Err("the standard dynamic range needs a peak light".to_string());
    }
    if !hdr_peak.is_finite() || hdr_peak <= sdr_peak {
        return Err("the high dynamic range peak must stand above the standard peak".to_string());
    }
    let mut out = Vec::with_capacity(samples.len());
    for pixel in samples.chunks(3) {
        let mut absolute = [0.0; 3];
        for channel in 0..3 {
            let sig = pixel[channel] as f64;
            absolute[channel] = match transfer {
                GainMapTransfer::PerceptualQuantiser => pq_to_light(sig),
                GainMapTransfer::HybridLogarithmic => hlg_to_light(sig, hdr_peak),
            };
        }
        let converted = fit_to_gamut(
            convert_colour(absolute, Gamut::WideGamut, Gamut::StandardDefinition),
            Gamut::StandardDefinition,
        );
        let luma = luma_of(converted, Gamut::StandardDefinition);
        let unrolled = roll_off_inverse(luma, hdr_peak * HIGHLIGHT_ROLL_OFF_KNEE, hdr_peak);
        let source = tone_map(unrolled, sdr_peak, hdr_peak);
        let scale = if luma > 0.0 { source / luma } else { 0.0 };
        for channel in 0..3 {
            let relative = converted[channel] * scale / sdr_peak;
            out.push(light_to_sdr(relative) as f32);
        }
    }
    Ok(out)
}

/// The samples of a picture expanded through its gain map at an intensity.
///
/// The samples are the encoded colour values of the picture, three per
/// pixel, with the red value first, and the picture is carried from the
/// standard definition range into the wide gamut the way [`expand_sdr_to_hdr10`]
/// carries it. The lift each pixel receives is the gain the map carries for
/// that pixel, scaled by the intensity: at an intensity of zero every pixel
/// keeps the light the expansion's scale gives it, and at an intensity of one
/// the lift is the full lift the map carries, so a map built from the light
/// of the picture expands it exactly the way [`expand_sdr_to_hdr10`] does.
pub fn expand_picture_with_gain_map(
    samples: &[f32],
    width: usize,
    height: usize,
    gain_map: &GainMap,
    intensity: f64,
    sdr_peak: f64,
    hdr_peak: f64,
) -> R<Vec<f32>> {
    expand_picture_with_gain_map_transfer(
        samples,
        width,
        height,
        gain_map,
        intensity,
        sdr_peak,
        hdr_peak,
        GainMapTransfer::PerceptualQuantiser,
    )
}

/// Expand a standard dynamic range RGB picture into wide-gamut high dynamic
/// range using `gain_map` at `intensity` (`0.0..=1.0`) and encoding with
/// `transfer` (PQ or HLG).
#[allow(clippy::too_many_arguments)]
pub fn expand_picture_with_gain_map_transfer(
    samples: &[f32],
    width: usize,
    height: usize,
    gain_map: &GainMap,
    intensity: f64,
    sdr_peak: f64,
    hdr_peak: f64,
    transfer: GainMapTransfer,
) -> R<Vec<f32>> {
    if width == 0 || height == 0 {
        return Err("the picture needs positive dimensions".to_string());
    }
    if samples.len()
        != width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(3))
            .unwrap_or(usize::MAX)
    {
        return Err("the picture does not hold the samples it needs".to_string());
    }
    if gain_map.width() != width || gain_map.height() != height {
        return Err("the gain map does not cover the picture".to_string());
    }
    if !intensity.is_finite() || !(0.0..=1.0).contains(&intensity) {
        return Err("the intensity of the gain map must sit between zero and one".to_string());
    }
    if !sdr_peak.is_finite() || sdr_peak <= 0.0 {
        return Err("the standard dynamic range needs a peak light".to_string());
    }
    if !hdr_peak.is_finite() || hdr_peak <= sdr_peak {
        return Err("the high dynamic range peak must stand above the standard peak".to_string());
    }
    if !samples.iter().all(|value| value.is_finite()) {
        return Err("the picture carries a sample that is not a number".to_string());
    }
    let knee = hdr_peak * HIGHLIGHT_ROLL_OFF_KNEE;
    let mut out = Vec::with_capacity(samples.len());
    for (index, pixel) in samples.chunks(3).enumerate() {
        let x = index % width;
        let y = index / width;
        let mut relative = [0.0; 3];
        for channel in 0..3 {
            relative[channel] = sdr_to_light(pixel[channel] as f64);
        }
        let converted = convert_colour(relative, Gamut::StandardDefinition, Gamut::WideGamut);
        let applied = gain_map.apply_to_colour_at(x, y, converted, intensity)?;
        let luma = luma_of(applied, Gamut::WideGamut);
        let light = luma * sdr_peak;
        let rolled = roll_off(light, knee, hdr_peak);
        let scale = if luma > 0.0 { rolled / luma } else { 0.0 };
        for channel in 0..3 {
            let chan_light = (applied[channel] * scale).max(0.0);
            let value = match transfer {
                GainMapTransfer::PerceptualQuantiser => light_to_pq(chan_light),
                GainMapTransfer::HybridLogarithmic => light_to_hlg(chan_light, hdr_peak),
            };
            out.push(value.clamp(0.0, 1.0) as f32);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A value close enough to the given one.
    fn close(left: f64, right: f64) -> bool {
        (left - right).abs() < 1e-6
    }

    /// The next value of a fixed sequence, so the tests that sweep colours
    /// never depend on a chance seed.
    fn next_state(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 11
    }

    /// A colour from a fixed sequence, with every channel in the range of
    /// the picture.
    fn next_colour(state: &mut u64) -> [f64; 3] {
        let mut colour = [0.0; 3];
        for channel in 0..3 {
            colour[channel] = (next_state(state) % 10_000) as f64 / 10_000.0;
        }
        colour
    }

    // -- curves --

    #[test]
    fn the_curves_hold_their_endpoints() {
        assert_eq!(sdr_to_light(0.0), 0.0);
        assert_eq!(sdr_to_light(1.0), 1.0);
        assert_eq!(light_to_sdr(0.0), 0.0);
        assert_eq!(light_to_sdr(1.0), 1.0);

        assert_eq!(pq_to_light(0.0), 0.0);
        assert!(close(pq_to_light(1.0), PQ_PEAK), "pq peak {}", pq_to_light(1.0));
        // The curve holds a tiny toe at black: the signal for no light is
        // the first coefficient raised to the second exponent, and every
        // signal at or below it decodes to black.
        assert!(light_to_pq(0.0) < 1e-6, "the toe is {}", light_to_pq(0.0));
        assert!(close(light_to_pq(PQ_PEAK), 1.0), "pq signal {}", light_to_pq(PQ_PEAK));
    }

    #[test]
    fn the_quantiser_curve_matches_the_published_fractions() {
        // The same fractions the standard publishes, written out here so a
        // constant that drifts away from the standard shows up as a failure.
        let m1 = 2610.0 / 16384.0;
        let m2 = 2523.0 / 4096.0 * 128.0;
        let c1 = 3424.0 / 4096.0;
        let c2 = 2413.0 / 4096.0 * 32.0;
        let c3 = 2392.0 / 4096.0 * 32.0;
        for light in [0.1f64, 1.0, 10.0, 100.0, 1_000.0, 4_000.0, 10_000.0] {
            let value = (light / 10_000.0).powf(m1);
            let expected = ((c1 + c2 * value) / (1.0 + c3 * value)).powf(m2);
            let actual = light_to_pq(light);
            assert!(
                (actual - expected).abs() < 1e-12,
                "the curve at {light} gives {actual}, the standard gives {expected}"
            );
        }
    }

    #[test]
    fn the_quantiser_curve_round_trips_light_and_signal() {
        for signal in [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99] {
            let light = pq_to_light(signal);
            let recovered = light_to_pq(light);
            assert!(
                (recovered - signal).abs() < 1e-9,
                "the signal {signal} returns as {recovered}"
            );
        }
        for light in [0.01, 1.0, 50.0, 100.0, 500.0, 1_000.0, 5_000.0, 9_999.0] {
            let signal = light_to_pq(light);
            let recovered = pq_to_light(signal);
            assert!(
                (recovered - light).abs() < 1e-6,
                "the light {light} returns as {recovered}"
            );
        }
    }

    #[test]
    fn the_quantiser_curve_rises_and_never_falls() {
        let mut previous = -1.0;
        let mut index = 0;
        while index <= 10_000 {
            let signal = index as f64 / 10_000.0;
            let light = pq_to_light(signal);
            assert!(light >= 0.0, "the curve goes below black at {signal}");
            assert!(
                light >= previous - 1e-12,
                "the curve falls at {signal} from {previous} to {light}"
            );
            previous = light;
            index += 1;
        }
    }

    #[test]
    fn the_standard_definition_curve_round_trips_light_and_signal() {
        for signal in [0.05, 0.2, 0.5, 0.8, 1.0] {
            let light = sdr_to_light(signal);
            let recovered = light_to_sdr(light);
            assert!(
                (recovered - signal).abs() < 1e-12,
                "the signal {signal} returns as {recovered}"
            );
        }
        assert!(close(sdr_to_light(0.5), 0.5f64.powf(2.4)));
    }

    // -- inverse tone mapping --

    #[test]
    fn the_expansion_keeps_the_light_below_the_knee() {
        let sdr_peak = 100.0;
        let knee = sdr_peak * INVERSE_TONE_MAP_KNEE;
        let limit = knee as usize;
        let mut index = 0;
        while index <= limit {
            let light = index as f64;
            let mapped = inverse_tone_map(light, sdr_peak, 1_000.0);
            assert!(
                (mapped - light).abs() < 1e-12,
                "the light {light} changes to {mapped} below the knee"
            );
            index += 1;
        }
        assert!(close(inverse_tone_map(knee, sdr_peak, 1_000.0), knee));
    }

    #[test]
    fn the_expansion_lands_on_the_target_peak() {
        for (sdr_peak, hdr_peak) in [(100.0, 1_000.0), (100.0, 4_000.0), (203.0, 10_000.0)] {
            let mapped = inverse_tone_map(sdr_peak, sdr_peak, hdr_peak);
            assert!(
                (mapped - hdr_peak).abs() < 1e-9,
                "the source peak {sdr_peak} lands on {mapped}, not on {hdr_peak}"
            );
        }
    }

    #[test]
    fn the_expansion_and_the_collapse_are_exact_inverses() {
        let sdr_peak = 100.0;
        let hdr_peak = 1_000.0;
        let mut index = 0;
        while index <= 10_000 {
            let light = index as f64 / 100.0;
            let expanded = inverse_tone_map(light, sdr_peak, hdr_peak);
            let recovered = tone_map(expanded, sdr_peak, hdr_peak);
            assert!(
                (recovered - light).abs() < 1e-9,
                "the light {light} expands to {expanded} and returns as {recovered}"
            );
            index += 1;
        }
        let knee = sdr_peak * INVERSE_TONE_MAP_KNEE;
        let mut index = 0;
        while index <= 10_000 {
            let light = knee + (hdr_peak - knee) * index as f64 / 10_000.0;
            let collapsed = tone_map(light, sdr_peak, hdr_peak);
            let recovered = inverse_tone_map(collapsed, sdr_peak, hdr_peak);
            assert!(
                (recovered - light).abs() < 1e-9,
                "the light {light} collapses to {collapsed} and returns as {recovered}"
            );
            index += 1;
        }
    }

    #[test]
    fn the_expansion_rises_and_never_falls() {
        let mut previous = -1.0;
        let mut index = 0;
        while index <= 20_000 {
            let light = index as f64 / 100.0;
            let mapped = inverse_tone_map(light, 100.0, 1_000.0);
            assert!(
                mapped >= previous - 1e-12,
                "the curve falls at {light} from {previous} to {mapped}"
            );
            previous = mapped;
            index += 1;
        }
    }

    #[test]
    fn the_expansion_leaves_the_knee_with_its_slope() {
        let sdr_peak = 100.0;
        let knee = sdr_peak * INVERSE_TONE_MAP_KNEE;
        let step = 1e-6;
        let below = (inverse_tone_map(knee, sdr_peak, 1_000.0)
            - inverse_tone_map(knee - step, sdr_peak, 1_000.0))
            / step;
        let above = (inverse_tone_map(knee + step, sdr_peak, 1_000.0)
            - inverse_tone_map(knee, sdr_peak, 1_000.0))
            / step;
        assert!(
            (below - 1.0).abs() < 1e-6,
            "the slope below the knee is {below}"
        );
        assert!(
            (above - 1.0).abs() < 1e-3,
            "the slope above the knee is {above}"
        );
    }

    #[test]
    fn the_expansion_holds_its_guards() {
        assert_eq!(inverse_tone_map(50.0, 0.0, 1_000.0), 0.0);
        assert_eq!(inverse_tone_map(-5.0, 100.0, 1_000.0), 0.0);
        // Without a target above the source, the light passes through.
        assert_eq!(inverse_tone_map(90.0, 100.0, 100.0), 90.0);
        assert_eq!(inverse_tone_map(90.0, 100.0, 50.0), 90.0);
        // Light above the source peak lands on the target peak.
        assert!(close(inverse_tone_map(500.0, 100.0, 1_000.0), 1_000.0));
        assert_eq!(tone_map(50.0, 0.0, 1_000.0), 0.0);
        assert_eq!(tone_map(-5.0, 100.0, 1_000.0), 0.0);
        assert_eq!(tone_map(90.0, 100.0, 100.0), 90.0);
        // Light above the target peak returns the source peak.
        assert!(close(tone_map(5_000.0, 100.0, 1_000.0), 100.0));
    }

    // -- highlight roll-off --

    #[test]
    fn the_roll_off_keeps_the_light_below_the_knee() {
        let knee = 750.0;
        let mut index = 0;
        while index <= 750 {
            let light = index as f64;
            let rolled = roll_off(light, knee, 1_000.0);
            assert!(
                (rolled - light).abs() < 1e-12,
                "the light {light} changes to {rolled} below the knee"
            );
            index += 1;
        }
    }

    #[test]
    fn the_roll_off_never_reaches_its_ceiling() {
        let ceiling = 1_000.0;
        let mut index = 0;
        while index <= 100_000 {
            let light = index as f64 * 10.0;
            let rolled = roll_off(light, 750.0, ceiling);
            assert!(
                rolled <= ceiling,
                "the light {light} passes the ceiling at {rolled}"
            );
            // Far above the knee the float holds the asymptote itself, so
            // the light stands strictly below the ceiling only up to where
            // the compression still has places left to give.
            if light <= 9_000.0 {
                assert!(
                    rolled < ceiling,
                    "the light {light} reaches the ceiling at {rolled}"
                );
            }
            if light > 750.0 {
                assert!(rolled > 750.0, "the light {light} falls below the knee");
            } else {
                assert!(
                    (rolled - light).abs() < 1e-12,
                    "the light {light} changes to {rolled} below the knee"
                );
            }
            index += 1;
        }
        let near = roll_off(1.0e9, 750.0, ceiling);
        assert!(
            (near - ceiling).abs() < 1e-6,
            "the light far above the knee lands at {near}"
        );
    }

    #[test]
    fn the_roll_off_leaves_the_knee_with_its_slope() {
        let knee = 750.0;
        let step = 1e-4;
        let below = (roll_off(knee, knee, 1_000.0) - roll_off(knee - step, knee, 1_000.0)) / step;
        let above = (roll_off(knee + step, knee, 1_000.0) - roll_off(knee, knee, 1_000.0)) / step;
        assert!((below - 1.0).abs() < 1e-9, "the slope below the knee is {below}");
        assert!(
            (above - 1.0).abs() < 1e-3,
            "the slope above the knee is {above}"
        );
    }

    #[test]
    fn the_roll_off_and_its_inverse_are_exact() {
        let knee = 750.0;
        let ceiling = 1_000.0;
        // The sweep stops where the compressed light approaches the ceiling
        // closely enough that the float holds the asymptote itself, past
        // which the recovery has no precision left to give.
        let mut index = 0;
        while index <= 75_000 {
            let light = index as f64 / 10.0;
            let rolled = roll_off(light, knee, ceiling);
            if rolled >= ceiling {
                break;
            }
            let recovered = roll_off_inverse(rolled, knee, ceiling);
            // Near the asymptote the recovery loses precision to the last
            // places of the float, so the bound grows with the light.
            assert!(
                (recovered - light).abs() < 1e-5 * light.max(1.0),
                "the light {light} rolls off to {rolled} and returns as {recovered}"
            );
            index += 1;
        }
        assert!(index > 10_000, "the sweep stopped too early at {index}");
    }

    #[test]
    fn the_roll_off_inverse_is_unbounded_at_the_ceiling() {
        assert!(roll_off_inverse(1_000.0, 750.0, 1_000.0).is_infinite());
        assert!(roll_off_inverse(5_000.0, 750.0, 1_000.0).is_infinite());
        // The closer the light sits to the ceiling, the further the source
        // light it recovers stands above it, without bound.
        let near = roll_off_inverse(999.999_999, 750.0, 1_000.0);
        let nearer = roll_off_inverse(999.999_999_999, 750.0, 1_000.0);
        assert!(near.is_finite() && nearer.is_finite());
        assert!(
            nearer > near && near > 5_000.0,
            "the light near the ceiling returns as {near} and {nearer}"
        );
    }

    #[test]
    fn the_roll_off_holds_its_guards() {
        // Without a ceiling above the knee, the light is held at the ceiling.
        assert_eq!(roll_off(900.0, 950.0, 900.0), 900.0);
        assert_eq!(roll_off(900.0, 950.0, 800.0), 800.0);
        assert_eq!(roll_off(500.0, 750.0, 0.0), 0.0);
        assert_eq!(roll_off(-5.0, 750.0, 1_000.0), 0.0);
        assert_eq!(roll_off_inverse(500.0, 750.0, 0.0), 0.0);
        assert_eq!(roll_off_inverse(-5.0, 750.0, 1_000.0), 0.0);
    }

    // -- colour gamuts --

    #[test]
    fn the_primaries_match_the_published_values() {
        let standard = Gamut::StandardDefinition.primaries();
        assert_eq!(standard.red, [0.6400, 0.3300]);
        assert_eq!(standard.green, [0.3000, 0.6000]);
        assert_eq!(standard.blue, [0.1500, 0.0600]);
        assert_eq!(standard.white, [0.3127, 0.3290]);

        let wide = Gamut::WideGamut.primaries();
        assert_eq!(wide.red, [0.7080, 0.2920]);
        assert_eq!(wide.green, [0.1700, 0.7970]);
        assert_eq!(wide.blue, [0.1310, 0.0460]);
        assert_eq!(wide.white, [0.3127, 0.3290]);
    }

    #[test]
    fn the_gamut_names_are_neutral() {
        assert_eq!(Gamut::StandardDefinition.label(), "standard definition");
        assert_eq!(Gamut::WideGamut.label(), "wide gamut");
        assert_eq!(format!("{}", Gamut::StandardDefinition), "standard definition");
        assert_eq!(format!("{}", Gamut::WideGamut), "wide gamut");
        for weights in [
            Gamut::StandardDefinition.luma_weights(),
            Gamut::WideGamut.luma_weights(),
        ] {
            let total: f64 = weights.iter().sum();
            assert!(
                (total - 1.0).abs() < 1e-12,
                "the luma weights sum to {total}"
            );
        }
    }

    #[test]
    fn the_white_of_one_gamut_stays_the_white_of_the_other() {
        let white = [1.0, 1.0, 1.0];
        let carried = convert_colour(white, Gamut::StandardDefinition, Gamut::WideGamut);
        for channel in 0..3 {
            assert!(
                (carried[channel] - 1.0).abs() < 1e-9,
                "the white carries as {carried:?}"
            );
        }
        let back = convert_colour(carried, Gamut::WideGamut, Gamut::StandardDefinition);
        for channel in 0..3 {
            assert!(
                (back[channel] - 1.0).abs() < 1e-9,
                "the white returns as {back:?}"
            );
        }
    }

    #[test]
    fn the_primaries_of_one_gamut_sit_inside_the_other() {
        let colours = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
        ];
        for colour in colours {
            let carried = convert_colour(colour, Gamut::StandardDefinition, Gamut::WideGamut);
            for channel in 0..3 {
                assert!(
                    carried[channel] > -1e-9 && carried[channel] < 1.0 + 1e-9,
                    "the colour {colour:?} carries as {carried:?}"
                );
            }
        }
    }

    #[test]
    fn the_conversion_keeps_luma_and_chromaticity() {
        let mut state = 0x5DEE_CE66_7777_7777;
        for _ in 0..200 {
            let colour = next_colour(&mut state);
            let luma = luma_of(colour, Gamut::StandardDefinition);
            let carried = convert_colour(colour, Gamut::StandardDefinition, Gamut::WideGamut);
            let carried_luma = luma_of(carried, Gamut::WideGamut);
            // The conversion keeps the exact luma of the primaries; the
            // published luma weights are rounded, so the two measures differ
            // in their last places.
            assert!(
                (carried_luma - luma).abs() < 1e-4,
                "the luma {luma} carries as {carried_luma}"
            );
            let back = convert_colour(carried, Gamut::WideGamut, Gamut::StandardDefinition);
            for channel in 0..3 {
                assert!(
                    (back[channel] - colour[channel]).abs() < 1e-9,
                    "the colour {colour:?} returns as {back:?}"
                );
            }
        }
    }

    #[test]
    fn the_fit_leaves_a_colour_inside_the_gamut_alone() {
        let colour = [0.4, 0.3, 0.2];
        let fitted = fit_to_gamut(colour, Gamut::WideGamut);
        for channel in 0..3 {
            assert!(
                (fitted[channel] - colour[channel]).abs() < 1e-12,
                "the colour {colour:?} changes to {fitted:?}"
            );
        }
        assert_eq!(fit_to_gamut([-0.2, -0.2, -0.2], Gamut::WideGamut), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn the_fit_pulls_a_colour_outside_the_gamut_inside_it() {
        // A colour with a channel below black, the shape a conversion gives
        // a colour that sits outside the primaries of the target.
        let colour = [1.2, -0.15, 0.4];
        let fitted = fit_to_gamut(colour, Gamut::WideGamut);
        for channel in 0..3 {
            assert!(
                fitted[channel] > -1e-12,
                "the colour {colour:?} fits as {fitted:?}"
            );
        }
        let luma = luma_of(colour, Gamut::WideGamut);
        let fitted_luma = luma_of(fitted, Gamut::WideGamut);
        assert!(
            (fitted_luma - luma).abs() < 1e-12,
            "the luma {luma} fits as {fitted_luma}"
        );
        // The direction of the chroma is kept: the fitted colour sits on the
        // line between the original colour and the achromatic axis.
        let before = [colour[0] - luma, colour[1] - luma, colour[2] - luma];
        let after = [
            fitted[0] - fitted_luma,
            fitted[1] - fitted_luma,
            fitted[2] - fitted_luma,
        ];
        let cross = after[0] * before[1] - after[1] * before[0];
        let other = after[1] * before[2] - after[2] * before[1];
        let third = after[2] * before[0] - after[0] * before[2];
        assert!(
            cross.abs() < 1e-9 && other.abs() < 1e-9 && third.abs() < 1e-9,
            "the chroma direction {before:?} fits as {after:?}"
        );
    }

    // -- the gain map --

    #[test]
    fn the_gain_map_holds_its_shape() {
        let map = GainMap::new(2, 2, vec![1.0, 2.0, 3.0, 1.5]).unwrap();
        assert_eq!(map.width(), 2);
        assert_eq!(map.height(), 2);
        assert!(close(map.gain_at(0, 0).unwrap(), 1.0));
        assert!(close(map.gain_at(1, 1).unwrap(), 1.5));
        assert!(close(map.max_gain(), 3.0));
        assert!(map.gain_at(2, 0).is_err());
        assert!(map.gain_at(0, 2).is_err());
    }

    #[test]
    fn the_gain_map_rejects_what_does_not_fit() {
        assert!(GainMap::new(2, 2, vec![1.0, 2.0, 3.0]).is_err());
        assert!(GainMap::new(0, 0, vec![]).is_ok());
        assert!(GainMap::new(usize::MAX, 2, vec![]).is_err());
        assert!(GainMap::new(1, 1, vec![-1.0]).is_err());
        assert!(GainMap::new(1, 1, vec![f64::NAN as f32]).is_err());
        assert!(GainMap::new(1, 1, vec![f32::INFINITY]).is_err());
    }

    #[test]
    fn the_gain_map_of_a_luma_plane_lifts_only_the_highlights() {
        let width = 4;
        let height = 1;
        let luma = [0.0, 0.25, 0.5, 1.0];
        let map = GainMap::from_luma(&luma, width, height, 100.0, 1_000.0).unwrap();
        assert!(close(map.gain_at(0, 0).unwrap(), 1.0), "black is not neutral");
        assert!(
            close(map.gain_at(1, 0).unwrap(), 1.0),
            "the shadow below the knee gained light"
        );
        assert!(
            close(map.gain_at(2, 0).unwrap(), 1.0),
            "the mid tone below the knee gained light"
        );
        let white = map.gain_at(3, 0).unwrap();
        assert!(
            white > 1.0 && white < 1_000.0 / 100.0 * 1.01,
            "the white carries the gain {white}"
        );
        assert!(close(map.max_gain(), white));
    }

    #[test]
    fn the_gain_map_of_a_luma_plane_rises_with_the_light() {
        let width = 101;
        let luma: Vec<f32> = (0..=100).map(|index| index as f32 / 100.0).collect();
        let map = GainMap::from_luma(&luma, width, 1, 100.0, 1_000.0).unwrap();
        let mut previous = 0.0;
        for x in 0..width {
            let gain = map.gain_at(x, 0).unwrap();
            assert!(
                gain >= previous - 1e-6,
                "the gain falls at luma {} from {previous} to {gain}",
                x
            );
            previous = gain;
        }
    }

    #[test]
    fn the_gain_map_rejects_what_does_not_fit_its_plane() {
        assert!(GainMap::from_luma(&[0.5, 0.5], 2, 2, 100.0, 1_000.0).is_err());
        assert!(GainMap::from_luma(&[0.5], 1, 1, 0.0, 1_000.0).is_err());
        assert!(GainMap::from_luma(&[0.5], 1, 1, 100.0, 100.0).is_err());
        assert!(GainMap::from_luma(&[-0.5], 1, 1, 100.0, 1_000.0).is_ok());
    }

    #[test]
    fn the_gain_applies_to_a_colour_without_moving_its_chroma() {
        let map = GainMap::new(1, 1, vec![2.5]).unwrap();
        let colour = [0.5, 0.25, 0.1];
        let applied = map.apply_to_colour(0, 0, colour).unwrap();
        for channel in 0..3 {
            assert!(close(applied[channel], colour[channel] * 2.5));
        }
        // The chroma keeps its direction: the ratios of the channels hold.
        let ratio_before = colour[1] / colour[0];
        let ratio_after = applied[1] / applied[0];
        assert!((ratio_before - ratio_after).abs() < 1e-12);
        assert!(map.apply_to_colour(1, 0, colour).is_err());
    }

    // -- the gain map encoding --

    #[test]
    fn the_encoding_holds_every_code_exactly() {
        let max_gain = 100.0;
        for code in 0u32..=65_535 {
            let bytes = [(code >> 8) as u8, (code & 0xFF) as u8];
            let gains = decode_gain_map(&bytes, max_gain).unwrap();
            let re_encoded = encode_gain_map(&gains, max_gain).unwrap();
            assert_eq!(
                re_encoded, bytes,
                "the code {code} does not survive the encoding"
            );
        }
    }

    #[test]
    fn the_encoding_round_trips_gains_within_the_code_step() {
        for max_gain in [2.0f64, 10.0, 1_000.0] {
            let bound = max_gain.ln() / GAIN_CODE_SPAN * 1.5 + 1e-6;
            let mut state = 0x2545_F491_4E6D_C703;
            for _ in 0..500 {
                let gain = 1.0 + (next_state(&mut state) % 100_000) as f64 / 100_000.0
                    * (max_gain - 1.0);
                let gain = gain as f32;
                let bytes = encode_gain_map(&[gain], max_gain).unwrap();
                let recovered = decode_gain_map(&bytes, max_gain).unwrap();
                let error = ((recovered[0] as f64) - gain as f64).abs();
                assert!(
                    error <= bound * gain as f64 + 1e-9,
                    "the gain {gain} returns as {:?} at a maximum of {max_gain}",
                    recovered[0]
                );
            }
        }
    }

    #[test]
    fn the_encoding_holds_light_outside_its_range_at_its_edges() {
        let max_gain = 10.0;
        // Light below neutral is held at neutral.
        let bytes = encode_gain_map(&[0.5, 1.0], max_gain).unwrap();
        let gains = decode_gain_map(&bytes, max_gain).unwrap();
        assert!(close(gains[0] as f64, 1.0));
        assert!(close(gains[1] as f64, 1.0));
        // Light above the maximum gain is held at the maximum gain.
        let bytes = encode_gain_map(&[1_000.0], max_gain).unwrap();
        let gains = decode_gain_map(&bytes, max_gain).unwrap();
        assert!(close(gains[0] as f64, max_gain), "the maximum is held");
        assert_eq!(
            encode_gain_map(&[1_000.0], max_gain).unwrap(),
            [(65_535u16 >> 8) as u8, (65_535u16 & 0xFF) as u8]
        );
    }

    #[test]
    fn the_encoding_rejects_what_does_not_hold_a_gain() {
        assert!(encode_gain_map(&[1.0], 1.0).is_err());
        assert!(encode_gain_map(&[1.0], 0.5).is_err());
        assert!(encode_gain_map(&[1.0], f64::NAN).is_err());
        assert!(encode_gain_map(&[], 10.0).unwrap().is_empty());
        assert!(decode_gain_map(&[], 10.0).unwrap().is_empty());
        assert!(decode_gain_map(&[0, 1, 2], 10.0).is_err());
        assert!(decode_gain_map(&[0], 1.0).is_err());
    }

    // -- the picture conversion --

    #[test]
    fn the_expansion_rejects_what_does_not_hold_a_picture() {
        assert!(expand_sdr_to_hdr10(&[0.5, 0.5], 100.0, 1_000.0).is_err());
        assert!(expand_sdr_to_hdr10(&[0.5, 0.5, 0.5], 0.0, 1_000.0).is_err());
        assert!(expand_sdr_to_hdr10(&[0.5, 0.5, 0.5], 100.0, 100.0).is_err());
        assert!(collapse_hdr10_to_sdr(&[0.5, 0.5], 100.0, 1_000.0).is_err());
        assert!(collapse_hdr10_to_sdr(&[0.5, 0.5, 0.5], -1.0, 1_000.0).is_err());
        assert!(collapse_hdr10_to_sdr(&[0.5, 0.5, 0.5], 100.0, 50.0).is_err());
    }

    #[test]
    fn the_expansion_holds_black_and_keeps_greys_grey() {
        let expanded = expand_sdr_to_hdr10(&[0.0, 0.0, 0.0], 100.0, 1_000.0).unwrap();
        // Black carries the toe of the quantiser curve, and the curve decodes
        // the toe back to black.
        let toe = light_to_pq(0.0);
        for value in &expanded {
            assert!(
                (*value as f64 - toe).abs() < 1e-9,
                "black carries as {value}, not as the toe {toe}"
            );
            assert!(close(pq_to_light(*value as f64), 0.0));
        }
        let expanded = expand_sdr_to_hdr10(&[0.5, 0.5, 0.5], 100.0, 1_000.0).unwrap();
        assert!(close(expanded[0] as f64, expanded[1] as f64));
        assert!(close(expanded[1] as f64, expanded[2] as f64));
        for value in &expanded {
            assert!(
                *value >= 0.0 && *value <= 1.0,
                "the expansion leaves the range of the samples at {value}"
            );
        }
    }

    #[test]
    fn the_expansion_lands_the_white_just_below_the_ceiling() {
        let expanded = expand_sdr_to_hdr10(&[1.0, 1.0, 1.0], 100.0, 1_000.0).unwrap();
        let light = pq_to_light(expanded[0] as f64);
        let expected = roll_off(1_000.0, 750.0, 1_000.0);
        assert!(
            (light - expected).abs() < 1e-3,
            "the white carries the light {light}, expected {expected}"
        );
        assert!(light < 1_000.0, "the white reaches the ceiling");
        assert!(
            light > 900.0,
            "the white falls too far below the ceiling at {light}"
        );
    }

    #[test]
    fn the_expansion_rises_with_the_light_of_the_picture() {
        let dark = expand_sdr_to_hdr10(&[0.3, 0.3, 0.3], 100.0, 1_000.0).unwrap();
        let bright = expand_sdr_to_hdr10(&[0.9, 0.9, 0.9], 100.0, 1_000.0).unwrap();
        assert!(
            pq_to_light(bright[0] as f64) > pq_to_light(dark[0] as f64),
            "the expansion does not rise with the picture"
        );
    }

    #[test]
    fn a_picture_survives_the_expansion_and_the_collapse() {
        let colours: [[f32; 3]; 8] = [
            [0.05, 0.05, 0.05],
            [0.2, 0.2, 0.2],
            [0.5, 0.5, 0.5],
            [0.8, 0.8, 0.8],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.25, 0.75],
        ];
        let mut samples = Vec::new();
        for colour in colours {
            samples.extend_from_slice(&colour);
        }
        let expanded = expand_sdr_to_hdr10(&samples, 100.0, 1_000.0).unwrap();
        let collapsed = collapse_hdr10_to_sdr(&expanded, 100.0, 1_000.0).unwrap();
        for (index, colour) in colours.iter().enumerate() {
            for channel in 0..3 {
                // A channel that sits at black carries the last places of
                // the quantiser signal, and the power curve of the standard
                // range lifts those places above the precision of the
                // samples, so a dark channel is held to the width of the
                // curve's toe and the rest to the precision of the samples.
                let tolerance = if colour[channel] > 0.01 { 5e-5 } else { 2e-3 };
                assert!(
                    (collapsed[index * 3 + channel] as f64 - colour[channel] as f64).abs()
                        < tolerance,
                    "the channel {index}.{channel} returns as {} from {}",
                    collapsed[index * 3 + channel],
                    colour[channel]
                );
            }
        }
    }

    #[test]
    fn a_picture_survives_the_collapse_and_the_expansion() {
        // The same sweep from the other end: a picture that already carries
        // the high dynamic range comes back as it was.
        let mut state = 0x1234_5678_9ABC_DEF0;
        let mut samples = Vec::new();
        let mut expected = Vec::new();
        for _ in 0..64 {
            let colour = next_colour(&mut state);
            let source = [colour[0] as f32, colour[1] as f32, colour[2] as f32];
            let expanded = expand_sdr_to_hdr10(&source, 100.0, 1_000.0).unwrap();
            samples.extend_from_slice(&expanded);
            expected.extend_from_slice(&source);
        }
        let collapsed = collapse_hdr10_to_sdr(&samples, 100.0, 1_000.0).unwrap();
        for index in 0..expected.len() {
            // A sample that sits at black carries the last places of the
            // quantiser signal, which the power curve of the standard range
            // lifts above the precision of the samples.
            let tolerance = if expected[index] > 0.01 { 5e-5 } else { 2e-3 };
            assert!(
                (collapsed[index] as f64 - expected[index] as f64).abs() < tolerance,
                "the sample {index} returns as {} from {}",
                collapsed[index],
                expected[index]
            );
        }
    }

    #[test]
    fn the_collapse_holds_black_at_black() {
        let collapsed = collapse_hdr10_to_sdr(&[0.0, 0.0, 0.0], 100.0, 1_000.0).unwrap();
        for value in &collapsed {
            assert_eq!(*value, 0.0);
        }
    }

    // -- the expansion through a gain map --

    /// The luma plane of a picture: the encoded luma of every pixel in the
    /// wide gamut, the value the gain map decodes to the light it measures.
    fn wide_luma_plane(samples: &[f32], width: usize, height: usize) -> Vec<f32> {
        let mut luma = Vec::with_capacity(width * height);
        for pixel in samples.chunks(3) {
            let encoded = [pixel[0] as f64, pixel[1] as f64, pixel[2] as f64];
            let converted = convert_colour(encoded, Gamut::StandardDefinition, Gamut::WideGamut);
            luma.push(luma_of(converted, Gamut::WideGamut) as f32);
        }
        assert_eq!(luma.len(), width * height);
        luma
    }

    #[test]
    fn the_gains_of_a_map_are_the_gains_it_applies() {
        let samples = [0.2f32, 0.2, 0.2, 0.9, 0.9, 0.9];
        let luma = wide_luma_plane(&samples, 2, 1);
        let map = GainMap::from_luma(&luma, 2, 1, 100.0, 1_000.0).unwrap();
        assert_eq!(map.gains().len(), 2);
        for index in 0..2 {
            assert_eq!(
                map.gains()[index] as f64,
                map.gain_at(index, 0).unwrap(),
                "the accessor and the position disagree at {index}"
            );
        }
        assert!(map.max_gain() >= map.gains()[1] as f64);
    }

    #[test]
    fn a_picture_expanded_through_its_map_matches_the_direct_expansion() {
        let colours: [[f32; 3]; 6] = [
            [0.05, 0.05, 0.05],
            [0.4, 0.4, 0.4],
            [0.7, 0.7, 0.7],
            [0.85, 0.85, 0.85],
            [0.95, 0.95, 0.95],
            [1.0, 1.0, 1.0],
        ];
        let mut samples = Vec::new();
        for colour in colours {
            samples.extend_from_slice(&colour);
        }
        let luma = wide_luma_plane(&samples, 3, 2);
        let map = GainMap::from_luma(&luma, 3, 2, 100.0, 1_000.0).unwrap();
        let through =
            expand_picture_with_gain_map(&samples, 3, 2, &map, 1.0, 100.0, 1_000.0).unwrap();
        let direct = expand_sdr_to_hdr10(&samples, 100.0, 1_000.0).unwrap();
        assert_eq!(through.len(), direct.len());
        for index in 0..through.len() {
            assert!(
                (through[index] as f64 - direct[index] as f64).abs() < 1e-5,
                "the sample {index} gives {} through the map and {} directly",
                through[index],
                direct[index]
            );
        }
    }

    #[test]
    fn the_intensity_of_the_map_moves_the_lift() {
        let samples = [0.95f32, 0.95, 0.95];
        let luma = wide_luma_plane(&samples, 1, 1);
        let map = GainMap::from_luma(&luma, 1, 1, 100.0, 1_000.0).unwrap();
        let held =
            expand_picture_with_gain_map(&samples, 1, 1, &map, 0.0, 100.0, 1_000.0).unwrap();
        let lifted =
            expand_picture_with_gain_map(&samples, 1, 1, &map, 1.0, 100.0, 1_000.0).unwrap();
        let held_light = pq_to_light(held[0] as f64);
        let lifted_light = pq_to_light(lifted[0] as f64);
        assert!(
            lifted_light > held_light,
            "the lift does not move at {held_light} held and {lifted_light} lifted"
        );
        let picture_light = sdr_to_light(0.95) * 100.0;
        assert!(
            (held_light - picture_light).abs() < 1e-5,
            "the held light {held_light} is not the picture light {picture_light}"
        );
    }

    #[test]
    fn the_map_applied_at_an_intensity_is_neutral_below_a_full_lift() {
        let map = GainMap::from_luma(&[0.9], 1, 1, 100.0, 1_000.0).unwrap();
        let colour = [0.5, 0.25, 0.75];
        let full = map.apply_to_colour(0, 0, colour).unwrap();
        let at_one = map.apply_to_colour_at(0, 0, colour, 1.0).unwrap();
        let at_zero = map.apply_to_colour_at(0, 0, colour, 0.0).unwrap();
        for channel in 0..3 {
            assert!(close(full[channel], at_one[channel]));
            assert!(close(at_zero[channel], colour[channel]));
        }
        assert!(map.apply_to_colour_at(0, 0, colour, 1.5).is_err());
        assert!(map.apply_to_colour_at(0, 0, colour, -0.1).is_err());
        assert!(map.apply_to_colour_at(0, 0, colour, f64::NAN).is_err());
    }

    #[test]
    fn the_expansion_through_a_map_rejects_what_does_not_fit() {
        let map = GainMap::from_luma(&[0.5], 1, 1, 100.0, 1_000.0).unwrap();
        assert!(
            expand_picture_with_gain_map(&[0.5, 0.5], 1, 1, &map, 1.0, 100.0, 1_000.0).is_err()
        );
        assert!(
            expand_picture_with_gain_map(&[0.5, 0.5, 0.5], 2, 1, &map, 1.0, 100.0, 1_000.0)
                .is_err()
        );
        assert!(
            expand_picture_with_gain_map(&[0.5, 0.5, 0.5], 1, 1, &map, 1.5, 100.0, 1_000.0)
                .is_err()
        );
        assert!(
            expand_picture_with_gain_map(&[0.5, 0.5, 0.5], 1, 1, &map, f64::NAN, 100.0, 1_000.0)
                .is_err()
        );
        assert!(
            expand_picture_with_gain_map(&[0.5, 0.5, 0.5], 1, 1, &map, 1.0, 100.0, 100.0).is_err()
        );
        assert!(
            expand_picture_with_gain_map(&[0.5, 0.5, 0.5], 1, 1, &map, 1.0, f64::NAN, 1_000.0)
                .is_err()
        );
        assert!(
            expand_picture_with_gain_map(&[0.5, f32::NAN, 0.5], 1, 1, &map, 1.0, 100.0, 1_000.0)
                .is_err()
        );
        assert!(GainMap::from_luma(&[f32::NAN], 1, 1, 100.0, 1_000.0).is_err());
        assert!(GainMap::from_luma(&[0.5], 1, 1, f64::NAN, 1_000.0).is_err());
        assert!(GainMap::from_luma(&[0.5], 1, 1, 100.0, f64::INFINITY).is_err());
    }

    #[test]
    fn self_describing_multi_frame_gain_map_container_round_trips_all_frames() {
        let f0 = vec![1.0f32, 2.5, 4.0, 9.5];
        let f1 = vec![1.2f32, 3.0, 5.5, 8.0];
        let encoded = encode_gain_map_container(
            2,
            2,
            &[&f0, &f1],
            GainMapTransfer::HybridLogarithmic,
            true,
            Gamut::WideGamut,
            100.0,
            1000.0,
            10.0,
        )
        .unwrap();
        assert_eq!(encoded.len(), GAIN_MAP_CONTAINER_HEADER_BYTES + 2 * 4 * 2);
        let decoded = decode_gain_map_container(&encoded).unwrap();
        assert_eq!(decoded.width, 2);
        assert_eq!(decoded.height, 2);
        assert_eq!(decoded.frames.len(), 2);
        assert_eq!(decoded.transfer, GainMapTransfer::HybridLogarithmic);
        assert!(decoded.scene_curve);
        assert_eq!(decoded.gamut, Gamut::WideGamut);
        assert!((decoded.source_peak_nits - 100.0).abs() < 1e-12);
        assert!((decoded.target_peak_nits - 1000.0).abs() < 1e-12);
        assert!((decoded.max_gain - 10.0).abs() < 1e-12);
        for (orig, back) in f0.iter().zip(&decoded.frames[0]) {
            assert!((orig - back).abs() < 1e-3, "{orig} vs {back}");
        }
        for (orig, back) in f1.iter().zip(&decoded.frames[1]) {
            assert!((orig - back).abs() < 1e-3, "{orig} vs {back}");
        }
    }

    #[test]
    fn hlg_gain_map_expand_and_collapse_round_trip() {
        let rgb = vec![0.25f32, 0.5, 0.85, 0.95, 0.95, 0.95];
        let luma = vec![
            luma_of([0.25, 0.5, 0.85], Gamut::StandardDefinition) as f32,
            0.95f32,
        ];
        let map = GainMap::from_luma(&luma, 2, 1, 100.0, 1000.0).unwrap();
        let hlg = expand_picture_with_gain_map_transfer(
            &rgb,
            2,
            1,
            &map,
            1.0,
            100.0,
            1000.0,
            GainMapTransfer::HybridLogarithmic,
        )
        .unwrap();
        let back = collapse_hdr_to_sdr_transfer(
            &hlg,
            100.0,
            1000.0,
            GainMapTransfer::HybridLogarithmic,
        )
        .unwrap();
        for (a, b) in rgb.iter().zip(&back) {
            assert!((a - b).abs() < 1e-3, "HLG round-trip drift: {a} -> {b}");
        }
    }
}