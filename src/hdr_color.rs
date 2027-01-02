//! High dynamic range colour, from the pixels to the display.
//!
//! Everything here is plain safe Rust with no dependency outside the tree:
//!
//! - the colour spaces of the standard definition, high definition and wide
//!   ranges, with the luma and chroma matrices that turn colour values into
//!   the luma and chroma a video carries and back;
//! - the curves a picture can carry: the power curves of the two standard
//!   ranges, the perceptual quantiser curve that carries an absolute light and
//!   the hybrid logarithmic curve that carries a light relative to a scene;
//! - the tone mapping curves that bring a picture's light into the range of a
//!   display: the global operator, the filmic curve and the curve of the
//!   reference;
//! - the framing of the high dynamic range information a picture carries: the
//!   colour volume of the display it was mastered on and the light levels of
//!   the picture itself.
//!
//! The framing is playback-only. It holds the numbers a player needs and
//! nothing else: no tool name, no host, no date and no free text.

use std::fmt;

use crate::hevc_av1::{
    insert_emulation_prevention, PAYLOAD_CONTENT_LIGHT_LEVEL, PAYLOAD_MASTERING_DISPLAY,
    PREFIX_SUPPLEMENTAL_INFORMATION,
};

/// The result of an operation that can fail.
pub type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// Colour spaces
// ---------------------------------------------------------------------------

/// A point on the chromaticity diagram: where a colour sits in a space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chromaticity {
    /// The position along the horizontal axis.
    pub x: f64,
    /// The position along the vertical axis.
    pub y: f64,
}

impl Chromaticity {
    /// The point at the given position.
    pub fn new(x: f64, y: f64) -> Self {
        Chromaticity { x, y }
    }
}

/// The primaries of a colour space and the white point they share.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Primaries {
    /// The red primary.
    pub red: Chromaticity,
    /// The green primary.
    pub green: Chromaticity,
    /// The blue primary.
    pub blue: Chromaticity,
    /// The white point the primaries share.
    pub white: Chromaticity,
}

/// The colour spaces the pipeline knows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourSpace {
    /// The colour space of the standard definition range.
    StandardDefinition,
    /// The colour space of the high definition range.
    HighDefinition,
    /// The colour space of the wide range.
    WideGamut,
}

impl ColourSpace {
    /// The primaries of the space and the white point they share.
    pub fn primaries(self) -> Primaries {
        match self {
            ColourSpace::StandardDefinition => Primaries {
                red: Chromaticity::new(0.6300, 0.3300),
                green: Chromaticity::new(0.3100, 0.6000),
                blue: Chromaticity::new(0.1550, 0.0700),
                white: Chromaticity::new(0.3127, 0.3290),
            },
            ColourSpace::HighDefinition => Primaries {
                red: Chromaticity::new(0.6400, 0.3300),
                green: Chromaticity::new(0.3000, 0.6000),
                blue: Chromaticity::new(0.1500, 0.0600),
                white: Chromaticity::new(0.3127, 0.3290),
            },
            ColourSpace::WideGamut => Primaries {
                red: Chromaticity::new(0.7080, 0.2920),
                green: Chromaticity::new(0.1700, 0.7970),
                blue: Chromaticity::new(0.1310, 0.0460),
                white: Chromaticity::new(0.3127, 0.3290),
            },
        }
    }

    /// The luma and chroma coefficients the space is defined by.
    ///
    /// These are the coefficients the standard itself publishes for the
    /// space, which is not always what the primaries of the space would
    /// give: the standard definition range inherited its luma from the
    /// television systems it grew out of and kept the primaries of the
    /// digital range.
    pub fn luma_weights(self) -> [f64; 3] {
        match self {
            ColourSpace::StandardDefinition => [0.2990, 0.5870, 0.1140],
            ColourSpace::HighDefinition => [0.2126, 0.7152, 0.0722],
            ColourSpace::WideGamut => [0.2627, 0.6780, 0.0593],
        }
    }

    /// The name of the space.
    pub fn label(self) -> &'static str {
        match self {
            ColourSpace::StandardDefinition => "standard definition",
            ColourSpace::HighDefinition => "high definition",
            ColourSpace::WideGamut => "wide gamut",
        }
    }
}

impl fmt::Display for ColourSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

// ---------------------------------------------------------------------------
// Matrices
// ---------------------------------------------------------------------------

/// A matrix of three rows of three values.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Matrix {
    rows: [[f64; 3]; 3],
}

impl Matrix {
    /// The matrix that changes nothing.
    fn identity() -> Self {
        Matrix {
            rows: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// The matrix with the given rows.
    fn from_rows(rows: [[f64; 3]; 3]) -> Self {
        Matrix { rows }
    }

    /// The determinant of the matrix.
    fn determinant(&self) -> f64 {
        let m = &self.rows;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    /// The inverse of the matrix.
    fn invert(&self) -> R<Matrix> {
        let determinant = self.determinant();
        if determinant.abs() < 1e-12 {
            return Err("the colour space has no inverse".to_string());
        }
        let m = &self.rows;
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

/// The matrix that turns the colour values of a space into the tristimulus
/// values of the standard observer.
///
/// The primaries give the columns of the matrix and the white point fixes how
/// much of each primary the white needs, so the matrix maps the colour values
/// of the space onto the tristimulus values with the white of the space at a
/// luminance of one.
fn rgb_to_xyz(primaries: &Primaries) -> R<Matrix> {
    let primaries_matrix = Matrix::from_rows([
        [primaries.red.x, primaries.green.x, primaries.blue.x],
        [primaries.red.y, primaries.green.y, primaries.blue.y],
        [
            1.0 - primaries.red.x - primaries.red.y,
            1.0 - primaries.green.x - primaries.green.y,
            1.0 - primaries.blue.x - primaries.blue.y,
        ],
    ]);
    let white = [
        primaries.white.x / primaries.white.y,
        1.0,
        (1.0 - primaries.white.x - primaries.white.y) / primaries.white.y,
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

// ---------------------------------------------------------------------------
// Luma and chroma
// ---------------------------------------------------------------------------

/// The range of the luma and chroma values a video carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignalRange {
    /// The narrow range, where the luma runs from the black level to the
    /// white level and the chroma runs around its centre.
    Studio,
    /// The full range, where the luma and the chroma use the whole of the
    /// code values.
    Full,
}

impl SignalRange {
    /// The lowest luma value of the range, as a fraction of the code values.
    pub fn luma_black(self) -> f64 {
        match self {
            SignalRange::Studio => 16.0 / 255.0,
            SignalRange::Full => 0.0,
        }
    }

    /// The highest luma value of the range, as a fraction of the code values.
    pub fn luma_white(self) -> f64 {
        match self {
            SignalRange::Studio => 235.0 / 255.0,
            SignalRange::Full => 1.0,
        }
    }

    /// The centre of the chroma values, as a fraction of the code values.
    pub fn chroma_centre(self) -> f64 {
        match self {
            SignalRange::Studio => 128.0 / 255.0,
            SignalRange::Full => 0.5,
        }
    }

    /// The span of the chroma values, as a fraction of the code values.
    pub fn chroma_span(self) -> f64 {
        match self {
            SignalRange::Studio => 224.0 / 255.0,
            SignalRange::Full => 1.0,
        }
    }

    /// The name of the range.
    pub fn label(self) -> &'static str {
        match self {
            SignalRange::Studio => "studio range",
            SignalRange::Full => "full range",
        }
    }
}

impl fmt::Display for SignalRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// The matrix that turns the colour values of a space into the luma and the
/// chroma a video carries, and back.
///
/// The luma is computed from the encoded colour values and the chroma holds
/// the difference between a colour and the luma, scaled so that a fully
/// saturated colour fills the range of the chroma.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorMatrix {
    forward: Matrix,
    inverse: Matrix,
    range: SignalRange,
}

impl ColorMatrix {
    /// The matrix of the colour space and the range of the video.
    pub fn for_space(space: ColourSpace, range: SignalRange) -> R<ColorMatrix> {
        let weights = space.luma_weights();
        let (red_weight, green_weight, blue_weight) = (weights[0], weights[1], weights[2]);
        // The chroma of a colour is the difference between the colour and the
        // luma, scaled so that the difference between a primary and the luma
        // fills half of the chroma range.
        let blue_scale = 1.0 / (2.0 * (1.0 - blue_weight));
        let red_scale = 1.0 / (2.0 * (1.0 - red_weight));
        let forward = Matrix::from_rows([
            [red_weight, green_weight, blue_weight],
            [-red_weight * blue_scale, -green_weight * blue_scale, 0.5],
            [0.5, -green_weight * red_scale, -blue_weight * red_scale],
        ]);
        // The colour of a luma and chroma pair: the red and the blue are
        // recovered from the luma and the chroma that sits opposite them, and
        // the green follows from the luma and the two of them.
        let inverse = Matrix::from_rows([
            [1.0, 0.0, 2.0 * (1.0 - red_weight)],
            [
                1.0,
                -(blue_weight * 2.0 * (1.0 - blue_weight)) / green_weight,
                -(red_weight * 2.0 * (1.0 - red_weight)) / green_weight,
            ],
            [1.0, 2.0 * (1.0 - blue_weight), 0.0],
        ]);
        Ok(ColorMatrix {
            forward,
            inverse,
            range,
        })
    }

    /// The range the matrix carries.
    pub fn range(&self) -> SignalRange {
        self.range
    }

    /// The luma and chroma values of a colour.
    pub fn rgb_to_luma_chroma(&self, rgb: [f64; 3]) -> [f64; 3] {
        let converted = self.forward.apply(rgb);
        let luma = self.range.luma_black()
            + (self.range.luma_white() - self.range.luma_black()) * converted[0];
        let blue = self.range.chroma_centre() + self.range.chroma_span() * converted[1];
        let red = self.range.chroma_centre() + self.range.chroma_span() * converted[2];
        [luma, blue, red]
    }

    /// The colour of a set of luma and chroma values.
    pub fn luma_chroma_to_rgb(&self, luma_chroma: [f64; 3]) -> [f64; 3] {
        let luma = (luma_chroma[0] - self.range.luma_black())
            / (self.range.luma_white() - self.range.luma_black());
        let blue = (luma_chroma[1] - self.range.chroma_centre()) / self.range.chroma_span();
        let red = (luma_chroma[2] - self.range.chroma_centre()) / self.range.chroma_span();
        self.inverse.apply([luma, blue, red])
    }

    /// The luma weights of the space: how much of the light each primary
    /// carries.
    pub fn luma_weights(&self) -> [f64; 3] {
        self.forward.rows[0]
    }
}

// ---------------------------------------------------------------------------
// Curves
// ---------------------------------------------------------------------------

/// The peak light the perceptual quantiser curve carries, in candelas per
/// square metre.
pub const QUANTISER_PEAK: f64 = 10_000.0;
/// The first exponent of the perceptual quantiser curve.
const QUANTISER_M1: f64 = 2610.0 / 16384.0;
/// The second exponent of the perceptual quantiser curve.
const QUANTISER_M2: f64 = 2523.0 / 4096.0 * 128.0;
/// The first coefficient of the perceptual quantiser curve.
const QUANTISER_C1: f64 = 3424.0 / 4096.0;
/// The second coefficient of the perceptual quantiser curve.
const QUANTISER_C2: f64 = 2413.0 / 4096.0 * 32.0;
/// The third coefficient of the perceptual quantiser curve.
const QUANTISER_C3: f64 = 2392.0 / 4096.0 * 32.0;
/// The first coefficient of the logarithmic curve.
const LOGARITHMIC_A: f64 = 0.17883277;
/// The second coefficient of the logarithmic curve.
const LOGARITHMIC_B: f64 = 0.28466892;
/// The third coefficient of the logarithmic curve.
const LOGARITHMIC_C: f64 = 0.55991073;
/// The nominal peak of the scene the logarithmic curve describes, in candelas
/// per square metre.
const LOGARITHMIC_NOMINAL_PEAK: f64 = 1000.0;

/// The curve a picture carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferFunction {
    /// The power curve of the standard definition range.
    StandardDefinition,
    /// The power curve of the high definition range.
    HighDefinition,
    /// The curve that carries an absolute light.
    PerceptualQuantiser,
    /// The curve that carries a light relative to a scene.
    HybridLogarithmic,
}

impl TransferFunction {
    /// The name of the curve.
    pub fn label(self) -> &'static str {
        match self {
            TransferFunction::StandardDefinition => "standard definition curve",
            TransferFunction::HighDefinition => "high definition curve",
            TransferFunction::PerceptualQuantiser => "perceptual quantiser curve",
            TransferFunction::HybridLogarithmic => "hybrid logarithmic curve",
        }
    }

    /// The light the signal carries, relative to the peak of the system.
    pub fn to_linear(self, signal: f64) -> f64 {
        match self {
            TransferFunction::StandardDefinition => signal.powf(2.4),
            TransferFunction::HighDefinition => {
                if signal < 0.081 {
                    signal / 4.5
                } else {
                    ((signal + 0.099) / 1.099).powf(1.0 / 0.45)
                }
            }
            TransferFunction::PerceptualQuantiser => {
                let value = signal.clamp(0.0, 1.0).powf(1.0 / QUANTISER_M2);
                let numerator = (value - QUANTISER_C1).max(0.0);
                let denominator = QUANTISER_C2 - QUANTISER_C3 * value;
                if denominator <= 0.0 {
                    0.0
                } else {
                    (numerator / denominator).powf(1.0 / QUANTISER_M1)
                }
            }
            TransferFunction::HybridLogarithmic => {
                // The knee of the curve sits at the signal value that carries
                // the light of one twelfth, which is one half of the signal
                // range.
                if signal <= 0.5 {
                    (signal * signal) / 3.0
                } else {
                    ((((signal - LOGARITHMIC_C) / LOGARITHMIC_A).exp() + LOGARITHMIC_B) / 12.0)
                        .clamp(0.0, 1.0)
                }
            }
        }
    }

    /// The signal that carries the given light, relative to the peak of the
    /// system.
    pub fn from_linear(self, light: f64) -> f64 {
        let light = light.clamp(0.0, 1.0);
        match self {
            TransferFunction::StandardDefinition => light.powf(1.0 / 2.4),
            TransferFunction::HighDefinition => {
                if light < 0.018 {
                    4.5 * light
                } else {
                    1.099 * light.powf(0.45) - 0.099
                }
            }
            TransferFunction::PerceptualQuantiser => {
                let value = light.powf(QUANTISER_M1);
                ((QUANTISER_C1 + QUANTISER_C2 * value) / (1.0 + QUANTISER_C3 * value))
                    .powf(QUANTISER_M2)
            }
            TransferFunction::HybridLogarithmic => {
                if light <= 1.0 / 12.0 {
                    (3.0 * light).sqrt()
                } else {
                    LOGARITHMIC_A * (12.0 * light - LOGARITHMIC_B).ln() + LOGARITHMIC_C
                }
            }
        }
    }

    /// Whether the curve carries an absolute light, which the quantiser
    /// curve does and the others do not.
    pub fn carries_absolute_light(self) -> bool {
        matches!(self, TransferFunction::PerceptualQuantiser)
    }
}

impl fmt::Display for TransferFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// The system gamma of a display: it rises with the peak of the display.
///
/// The logarithmic curve carries a light relative to a scene, and the display
/// turns that scene light into the light it shows. A display with a higher
/// peak shows the shadows of the scene with less of a lift than a display
/// with a lower peak does.
pub fn display_gamma(display_peak: f64) -> f64 {
    if display_peak <= 0.0 {
        return 1.0;
    }
    if display_peak >= LOGARITHMIC_NOMINAL_PEAK {
        1.2 + 0.42 * (display_peak / LOGARITHMIC_NOMINAL_PEAK).log10()
    } else {
        1.0 + 0.2 * (display_peak / LOGARITHMIC_NOMINAL_PEAK).log10()
    }
}

// ---------------------------------------------------------------------------
// Tone mapping
// ---------------------------------------------------------------------------

/// The curve of the standard definition range, in the units of a display
/// where one is the white of the display.
fn standard_curve(value: f64) -> f64 {
    if value <= 0.081 {
        value / 4.5
    } else {
        1.099 * value.powf(0.45) - 0.099
    }
}

/// The filmic curve.
fn filmic_curve(value: f64) -> f64 {
    const A: f64 = 0.15;
    const B: f64 = 0.50;
    const C: f64 = 0.10;
    const D: f64 = 0.20;
    const E: f64 = 0.02;
    const F: f64 = 0.30;
    ((value * (A * value + C * B) + D * E) / (value * (A * value + B) + D * F) - E) / F
}

/// The curve that turns a light into the light of a target, with the light of
/// the target as the unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ToneMapper {
    /// The global operator, extended with a white point.
    ///
    /// The light of the picture is scaled down so that the peak of the
    /// picture lands on the peak of the target. The white point is the light
    /// the curve treats as white, relative to the peak of the picture: a
    /// white point of one makes the peak of the picture the white, and a
    /// larger white point lifts the light of the picture.
    Reinhard {
        /// The light the curve treats as white, relative to the peak of the
        /// picture.
        white_point: f64,
    },
    /// The filmic curve, with the peak of the picture on the peak of the
    /// target.
    Hable,
    /// The curve of the reference, with the shape of the standard definition
    /// range and the peak of the picture on the peak of the target.
    Bt2390,
}

impl ToneMapper {
    /// The light the curve sends to the target, in candelas per square metre.
    ///
    /// The curve is defined between the peak of the picture and the peak of
    /// the target. It sends black to black and the peak of the picture to the
    /// peak of the target, and it never sends more light than the target can
    /// show.
    pub fn map(self, luminance: f64, source_peak: f64, target_peak: f64) -> f64 {
        if source_peak <= 0.0 || target_peak <= 0.0 || luminance <= 0.0 {
            return 0.0;
        }
        let edge = (luminance / source_peak).clamp(0.0, 1.0);
        let ratio = source_peak / target_peak;
        let curve = match self {
            ToneMapper::Reinhard { white_point } => {
                // The operator is normalised so that the peak of the picture
                // lands on the peak of the target whatever white point the
                // curve is given.
                let white = ratio * white_point.max(1e-6);
                let shape = |value: f64| value * (1.0 + value / (white * white)) / (1.0 + value);
                shape(ratio * edge) / shape(ratio)
            }
            ToneMapper::Hable => filmic_curve(ratio * edge) / filmic_curve(ratio),
            ToneMapper::Bt2390 => standard_curve(ratio * edge) / standard_curve(ratio),
        };
        target_peak * curve.clamp(0.0, 1.0)
    }
}

// ---------------------------------------------------------------------------
// Pictures
// ---------------------------------------------------------------------------

/// The settings that describe a picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PictureSettings {
    /// The colour space the picture uses.
    pub space: ColourSpace,
    /// The curve the picture carries.
    pub transfer: TransferFunction,
    /// The peak light of the picture's content, in candelas per square metre.
    pub content_peak: f64,
    /// The peak light of the display the picture is shown on, in candelas per
    /// square metre. The logarithmic curve needs it, because the light it
    /// carries is relative to a scene and the display turns that scene light
    /// into the light it shows.
    pub display_peak: f64,
    /// The reference white of the picture, in candelas per square metre.
    pub white: f64,
}

impl PictureSettings {
    /// The settings of a picture in the standard definition range.
    pub fn standard_definition() -> Self {
        PictureSettings {
            space: ColourSpace::StandardDefinition,
            transfer: TransferFunction::StandardDefinition,
            content_peak: 100.0,
            display_peak: 100.0,
            white: 100.0,
        }
    }

    /// The settings of a picture in the high definition range.
    pub fn high_definition() -> Self {
        PictureSettings {
            space: ColourSpace::HighDefinition,
            transfer: TransferFunction::HighDefinition,
            content_peak: 100.0,
            display_peak: 100.0,
            white: 100.0,
        }
    }

    /// The settings of a picture that carries an absolute light, with the
    /// given peak.
    pub fn perceptual_quantiser(peak: f64) -> Self {
        PictureSettings {
            space: ColourSpace::WideGamut,
            transfer: TransferFunction::PerceptualQuantiser,
            content_peak: peak,
            display_peak: peak,
            white: 203.0,
        }
    }

    /// The settings of a picture that carries a light relative to a scene,
    /// shown on a display with the given peak.
    pub fn hybrid_logarithmic(display_peak: f64) -> Self {
        PictureSettings {
            space: ColourSpace::WideGamut,
            transfer: TransferFunction::HybridLogarithmic,
            content_peak: display_peak,
            display_peak,
            white: 203.0,
        }
    }
}

/// The light a signal carries, in candelas per square metre.
fn absolute_light(settings: &PictureSettings, signal: f64) -> f64 {
    match settings.transfer {
        TransferFunction::PerceptualQuantiser => {
            settings.transfer.to_linear(signal) * QUANTISER_PEAK
        }
        TransferFunction::HybridLogarithmic => {
            let scene = settings.transfer.to_linear(signal);
            let gamma = display_gamma(settings.display_peak);
            settings.display_peak * scene.powf(gamma)
        }
        _ => settings.white * settings.transfer.to_linear(signal),
    }
}

/// The signal that carries a light, given the settings of the target.
fn signal_for_light(settings: &PictureSettings, luminance: f64) -> f64 {
    match settings.transfer {
        TransferFunction::PerceptualQuantiser => {
            settings.transfer.from_linear(luminance / QUANTISER_PEAK)
        }
        TransferFunction::HybridLogarithmic => {
            let gamma = display_gamma(settings.display_peak);
            let scene = (luminance / settings.display_peak).clamp(0.0, 1.0).powf(1.0 / gamma);
            settings.transfer.from_linear(scene)
        }
        _ => settings.transfer.from_linear(luminance / settings.white),
    }
}

/// The light the target shows for the light of the picture.
///
/// A picture whose light is above the peak of the target is brought into the
/// range of the target by the tone mapping curve. A picture whose light is
/// within the range keeps its shape: the reference white of the picture lands
/// on the reference white of the target and the light above the peak of the
/// target rolls off.
fn mapped_light(
    source: &PictureSettings,
    target: &PictureSettings,
    luminance: f64,
    tone_map: ToneMapper,
) -> f64 {
    if source.content_peak > target.content_peak {
        return tone_map.map(luminance, source.content_peak, target.content_peak);
    }
    let gain = if source.white > 0.0 {
        target.white / source.white
    } else {
        1.0
    };
    let scaled = luminance * gain;
    if scaled <= target.content_peak {
        return scaled;
    }
    // The light above the peak of the target rolls off smoothly, with no
    // break in the slope where it begins.
    let excess = (scaled - target.content_peak) / target.content_peak.max(1e-6);
    target.content_peak * (1.0 + (1.0 - (-excess).exp()))
}

/// Convert a picture from one set of settings to another.
///
/// The samples are the colour values of the picture, three per pixel, with
/// the red value first. The values are converted from the curve and the
/// colour space of the source into the curve and the colour space of the
/// target, and the light of the picture is brought into the range of the
/// target on the way.
///
/// The conversion keeps the light of the picture: a colour that is inside the
/// gamut of both spaces keeps its brightness, and the light of the target is
/// the light the tone mapping curve sends to it. A colour outside the gamut
/// of the target is left where the conversion puts it and clipped by the
/// range of the target, because mapping a colour back into a smaller gamut
/// needs a model of how a person sees colour.
pub fn convert_picture(
    samples: &[f32],
    source: PictureSettings,
    target: PictureSettings,
    tone_map: ToneMapper,
) -> R<Vec<f32>> {
    if samples.len() % 3 != 0 {
        return Err("the picture does not hold whole colour values".to_string());
    }
    if source.white <= 0.0 || target.white <= 0.0 {
        return Err("the picture needs a reference white".to_string());
    }
    let source_xyz = rgb_to_xyz(&source.space.primaries())?;
    let target_rgb = rgb_to_xyz(&target.space.primaries())?.invert()?;
    let mut out = Vec::with_capacity(samples.len());
    for pixel in samples.chunks(3) {
        let mut relative = [0.0; 3];
        for channel in 0..3 {
            let signal = pixel[channel] as f64;
            relative[channel] = absolute_light(&source, signal) / source.white;
        }
        let tristimulus = source_xyz.apply(relative);
        let luminance = source.white * tristimulus[1];
        let converted = target_rgb.apply(tristimulus);
        let out_light = mapped_light(&source, &target, luminance, tone_map);
        // The colour of the target keeps the shape it has and takes the light
        // the tone mapping curve sent to the target. The colour is relative
        // to the white of the target, so the light of the target is divided
        // by the white of the target to reach the same scale.
        let target_light = out_light / target.white;
        let scale = if tristimulus[1] > 0.0 {
            target_light / tristimulus[1]
        } else {
            0.0
        };
        for channel in 0..3 {
            let value = signal_for_light(&target, converted[channel] * scale * target.white);
            out.push(value.clamp(0.0, 1.0) as f32);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The high dynamic range information of a picture
// ---------------------------------------------------------------------------

/// The colour volume of the display a picture was mastered on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MasteringDisplay {
    /// The red primary of the display.
    pub red: Chromaticity,
    /// The green primary of the display.
    pub green: Chromaticity,
    /// The blue primary of the display.
    pub blue: Chromaticity,
    /// The white point of the display.
    pub white: Chromaticity,
    /// The highest light the display reaches, in candelas per square metre.
    pub max_luminance: f64,
    /// The lowest light the display reaches, in candelas per square metre.
    pub min_luminance: f64,
}

impl MasteringDisplay {
    /// The display of a colour space with the given peak and black level.
    pub fn for_space(
        space: ColourSpace,
        max_luminance: f64,
        min_luminance: f64,
    ) -> MasteringDisplay {
        let primaries = space.primaries();
        MasteringDisplay {
            red: primaries.red,
            green: primaries.green,
            blue: primaries.blue,
            white: primaries.white,
            max_luminance,
            min_luminance,
        }
    }

    /// The colour volume as the payload that carries it holds it.
    ///
    /// The primaries and the white point are held in units of one part in
    /// fifty thousand, and the light of the display is held in units of one
    /// part in ten thousand of a candela per square metre.
    pub fn to_payload(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(24);
        for chromaticity in [self.red, self.green, self.blue] {
            out.extend_from_slice(&chromaticity_value(chromaticity.x));
            out.extend_from_slice(&chromaticity_value(chromaticity.y));
        }
        out.extend_from_slice(&chromaticity_value(self.white.x));
        out.extend_from_slice(&chromaticity_value(self.white.y));
        out.extend_from_slice(&luminance_value(self.max_luminance));
        out.extend_from_slice(&luminance_value(self.min_luminance));
        out
    }

    /// The colour volume held by a payload.
    pub fn from_payload(bytes: &[u8]) -> R<MasteringDisplay> {
        if bytes.len() < 24 {
            return Err("the mastering display payload is too short".to_string());
        }
        let chromaticity = |index: usize| {
            Chromaticity::new(
                chromaticity_from_bytes(&bytes[index * 2..index * 2 + 2]),
                chromaticity_from_bytes(&bytes[index * 2 + 2..index * 2 + 4]),
            )
        };
        Ok(MasteringDisplay {
            red: chromaticity(0),
            green: chromaticity(2),
            blue: chromaticity(4),
            white: Chromaticity::new(
                chromaticity_from_bytes(&bytes[12..14]),
                chromaticity_from_bytes(&bytes[14..16]),
            ),
            max_luminance: luminance_from_bytes(&bytes[16..20]),
            min_luminance: luminance_from_bytes(&bytes[20..24]),
        })
    }
}

/// The light levels of a picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContentLightLevel {
    /// The highest light in the picture, in candelas per square metre.
    pub max_content: f64,
    /// The highest average light of a frame, in candelas per square metre.
    pub max_frame_average: f64,
}

impl ContentLightLevel {
    /// The light levels as the payload that carries them holds them.
    ///
    /// Both levels are held in candelas per square metre.
    pub fn to_payload(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8);
        out.extend_from_slice(&light_level_value(self.max_content));
        out.extend_from_slice(&light_level_value(self.max_frame_average));
        out
    }

    /// The light levels held by a payload.
    pub fn from_payload(bytes: &[u8]) -> R<ContentLightLevel> {
        if bytes.len() < 8 {
            return Err("the content light level payload is too short".to_string());
        }
        Ok(ContentLightLevel {
            max_content: light_level_from_bytes(&bytes[0..4]),
            max_frame_average: light_level_from_bytes(&bytes[4..8]),
        })
    }
}

/// The high dynamic range information of a picture.
///
/// The information is playback-only. It holds the colour volume of the
/// display the picture was mastered on and the light levels of the picture
/// itself, and nothing else: no tool name, no host, no date and no free
/// text.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrMetadata {
    /// The colour volume of the display the picture was mastered on.
    pub mastering: MasteringDisplay,
    /// The light levels of the picture.
    pub light: ContentLightLevel,
}

impl HdrMetadata {
    /// The information as the payload area of a supplemental unit holds it:
    /// each block names its type, gives its size and carries its bytes.
    pub fn frame(&self) -> Vec<u8> {
        let mastering = self.mastering.to_payload();
        let light = self.light.to_payload();
        let mut out = Vec::with_capacity(mastering.len() + light.len() + 10);
        out.push(PAYLOAD_MASTERING_DISPLAY);
        out.extend_from_slice(&(mastering.len() as u32).to_be_bytes());
        out.extend_from_slice(&mastering);
        out.push(PAYLOAD_CONTENT_LIGHT_LEVEL);
        out.extend_from_slice(&(light.len() as u32).to_be_bytes());
        out.extend_from_slice(&light);
        out
    }

    /// The information held by a frame.
    ///
    /// A block the module does not know is passed over, the way a player
    /// passes over information it has no use for.
    pub fn parse(bytes: &[u8]) -> R<HdrMetadata> {
        let mut offset = 0usize;
        let mut mastering = None;
        let mut light = None;
        while offset < bytes.len() {
            let payload_type = bytes[offset];
            offset += 1;
            if offset + 4 > bytes.len() {
                return Err("the frame ends inside a payload size".to_string());
            }
            let size = u32::from_be_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]) as usize;
            offset += 4;
            if offset + size > bytes.len() {
                return Err("the frame ends inside a payload".to_string());
            }
            let payload = &bytes[offset..offset + size];
            offset += size;
            match payload_type {
                PAYLOAD_MASTERING_DISPLAY => {
                    mastering = Some(MasteringDisplay::from_payload(payload)?)
                }
                PAYLOAD_CONTENT_LIGHT_LEVEL => {
                    light = Some(ContentLightLevel::from_payload(payload)?)
                }
                _ => {}
            }
        }
        match (mastering, light) {
            (Some(mastering), Some(light)) => Ok(HdrMetadata { mastering, light }),
            _ => Err("the frame carries no high dynamic range information".to_string()),
        }
    }

    /// The information as a supplemental unit carries it: the payload blocks,
    /// the bytes that keep a start code from appearing inside them, and the
    /// trailing bits that end the unit.
    pub fn supplemental_unit(&self) -> Vec<u8> {
        let mut payload = insert_emulation_prevention(&self.frame());
        payload.push(0x80);
        let mut unit = vec![PREFIX_SUPPLEMENTAL_INFORMATION << 1, 0x01];
        unit.extend_from_slice(&payload);
        unit
    }
}

/// Whether a block of bytes carries any of the fingerprints the product keeps
/// out of the files it writes.
///
/// The high dynamic range information is framed as numbers, so it never
/// carries one. The check is here so that the property is proved rather than
/// assumed.
pub fn carries_provenance(bytes: &[u8]) -> bool {
    crate::media_pipeline::metadata::FORBIDDEN_STRINGS
        .iter()
        .any(|needle| bytes.windows(needle.len()).any(|window| window == *needle))
}

/// The value of a chromaticity in the units the payload uses.
fn chromaticity_value(value: f64) -> [u8; 2] {
    let scaled = (value * 50_000.0).round();
    let scaled = if scaled < 0.0 {
        0.0
    } else if scaled > 65_535.0 {
        65_535.0
    } else {
        scaled
    };
    (scaled as u16).to_be_bytes()
}

/// The chromaticity held by two bytes.
fn chromaticity_from_bytes(bytes: &[u8]) -> f64 {
    f64::from(u16::from_be_bytes([bytes[0], bytes[1]])) / 50_000.0
}

/// The value of a light in the units the payload uses.
fn luminance_value(value: f64) -> [u8; 4] {
    let scaled = (value * 10_000.0).round();
    let scaled = if scaled < 0.0 {
        0.0
    } else if scaled > 4_294_967_295.0 {
        4_294_967_295.0
    } else {
        scaled
    };
    (scaled as u32).to_be_bytes()
}

/// The light held by four bytes.
fn luminance_from_bytes(bytes: &[u8]) -> f64 {
    f64::from(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])) / 10_000.0
}

/// The value of a light level in the units the payload uses.
fn light_level_value(value: f64) -> [u8; 4] {
    let scaled = value.round();
    let scaled = if scaled < 0.0 {
        0.0
    } else if scaled > 4_294_967_295.0 {
        4_294_967_295.0
    } else {
        scaled
    };
    (scaled as u32).to_be_bytes()
}

/// The light level held by four bytes.
fn light_level_from_bytes(bytes: &[u8]) -> f64 {
    f64::from(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

