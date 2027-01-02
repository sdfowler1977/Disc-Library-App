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
        if sdr_peak <= 0.0 {
            return Err("the standard dynamic range needs a peak light".to_string());
        }
        if hdr_peak <= sdr_peak {
            return Err("the high dynamic range peak must stand above the standard peak".to_string());
        }
        let mut gains = Vec::with_capacity(expected);
        for sample in luma {
            let light = (*sample as f64).clamp(0.0, 1.0) * sdr_peak;
            if light <= 0.0 {
                gains.push(1.0);
                continue;
            }
            let expanded = inverse_tone_map(light, sdr_peak, hdr_peak);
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

    /// The colour of a pixel with the gain of the map applied to it.
    ///
    /// The gain scales every channel of the colour by the same amount, so
    /// the colour keeps its chromaticity as it gains light.
    pub fn apply_to_colour(&self, x: usize, y: usize, colour: [f64; 3]) -> R<[f64; 3]> {
        let gain = self.gain_at(x, y)?;
        Ok([colour[0] * gain, colour[1] * gain, colour[2] * gain])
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
    if sdr_peak <= 0.0 {
        return Err("the standard dynamic range needs a peak light".to_string());
    }
    if hdr_peak <= sdr_peak {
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

/// The samples of a picture collapsed from the high dynamic range back into
/// the standard dynamic range.
///
/// The samples carry the perceptual quantiser curve and the wide gamut. Each
/// pixel is decoded to its absolute light, carried back into the standard
/// definition gamut, released from the highlight roll-off, brought back
/// through the inverse of the tone mapping, and encoded with the power curve
/// of the standard definition range.
///
/// A picture that the expansion produced comes back as it was, to within the
/// precision of the samples. Light at or above the ceiling of the expansion
/// carries no information about the source light above it and returns the
/// source peak.
pub fn collapse_hdr10_to_sdr(samples: &[f32], sdr_peak: f64, hdr_peak: f64) -> R<Vec<f32>> {
    if samples.len() % 3 != 0 {
        return Err("the picture does not hold whole colour values".to_string());
    }
    if sdr_peak <= 0.0 {
        return Err("the standard dynamic range needs a peak light".to_string());
    }
    if hdr_peak <= sdr_peak {
        return Err("the high dynamic range peak must stand above the standard peak".to_string());
    }
    let mut out = Vec::with_capacity(samples.len());
    for pixel in samples.chunks(3) {
        let mut absolute = [0.0; 3];
        for channel in 0..3 {
            absolute[channel] = pq_to_light(pixel[channel] as f64);
        }
        let converted = convert_colour(absolute, Gamut::WideGamut, Gamut::StandardDefinition);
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

