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

/// The 3x3 linear-light matrix transforming RGB coordinates from `from`
/// primaries into `to` primaries through CIE XYZ.
pub fn gamut_transform(from: ColourSpace, to: ColourSpace) -> R<[[f64; 3]; 3]> {
    if from == to {
        return Ok([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    }
    let forward = rgb_to_xyz(&from.primaries())?;
    let inverse = rgb_to_xyz(&to.primaries())?.invert()?;
    let mut out = [[0.0; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            let mut sum = 0.0;
            for k in 0..3 {
                sum += inverse.rows[row][k] * forward.rows[k][col];
            }
            out[row][col] = sum;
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
const QUANTISER_PEAK: f64 = 10_000.0;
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
    /// The piecewise curve of standard computer and web displays.
    Srgb,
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
            TransferFunction::Srgb => "piecewise display curve",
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
            TransferFunction::Srgb => {
                let s = signal.clamp(0.0, 1.0);
                if s <= 0.04045 {
                    s / 12.92
                } else {
                    ((s + 0.055) / 1.055).powf(2.4)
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
            TransferFunction::Srgb => {
                if light <= 0.0031308 {
                    12.92 * light
                } else {
                    1.055 * light.powf(1.0 / 2.4) - 0.055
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

    /// The settings of a picture on a standard piecewise-curve display with
    /// high-definition primaries.
    pub fn display_standard() -> Self {
        PictureSettings {
            space: ColourSpace::HighDefinition,
            transfer: TransferFunction::Srgb,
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
    convert_picture_with_intensity(samples, source, target, tone_map, 1.0)
}

/// Convert a picture from one set of settings to another with controllable
/// tone-map compression intensity (`0.0..=1.0`).
///
/// At `intensity == 1.0`, full tone-map compression is applied (identical to
/// [`convert_picture`]). At `intensity == 0.0`, scene luminance is scaled by
/// the reference-white ratio without dynamic-range compression and clamped to
/// the target peak; intermediate values blend linear target luminance
/// monotonically between the un-compressed reference response and the
/// tone-mapped response.
pub fn convert_picture_with_intensity(
    samples: &[f32],
    source: PictureSettings,
    target: PictureSettings,
    tone_map: ToneMapper,
    intensity: f64,
) -> R<Vec<f32>> {
    if !intensity.is_finite() || !(0.0..=1.0).contains(&intensity) {
        return Err("the tone-map intensity must sit between zero and one".to_string());
    }
    if samples.len() % 3 != 0 {
        return Err("the picture does not hold whole colour values".to_string());
    }
    if !source.white.is_finite()
        || source.white <= 0.0
        || !target.white.is_finite()
        || target.white <= 0.0
    {
        return Err("the picture needs a reference white".to_string());
    }
    if !source.content_peak.is_finite()
        || source.content_peak <= 0.0
        || !source.display_peak.is_finite()
        || source.display_peak <= 0.0
        || !target.content_peak.is_finite()
        || target.content_peak <= 0.0
        || !target.display_peak.is_finite()
        || target.display_peak <= 0.0
        || !(source.content_peak / target.content_peak).is_finite()
    {
        return Err("the peaks of the conversion must be finite and above zero".to_string());
    }
    if !samples.iter().all(|value| value.is_finite()) {
        return Err("the picture carries a sample that is not a number".to_string());
    }
    let source_xyz = rgb_to_xyz(&source.space.primaries())?;
    let target_rgb = rgb_to_xyz(&target.space.primaries())?.invert()?;
    let white_gain = target.white / source.white;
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
        let mapped = mapped_light(&source, &target, luminance, tone_map);
        let out_light = if (intensity - 1.0).abs() <= f64::EPSILON {
            mapped
        } else {
            let direct = (luminance * white_gain).clamp(0.0, target.content_peak);
            direct + (mapped - direct) * intensity
        };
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

    /// The colour volume in ITU-T H.265 Annex D.2.28 / ISO 14496-12 `mdcv`
    /// syntax: 24 bytes with primaries ordered Green, Blue, Red, White
    /// (0.00002 chromaticity units) followed by max and min luminance
    /// (0.0001 cd/m^2 units).
    pub fn to_itu_h265_payload(&self) -> [u8; 24] {
        let mut out = [0u8; 24];
        let mut at = 0usize;
        for chromaticity in [self.green, self.blue, self.red, self.white] {
            out[at..at + 2].copy_from_slice(&chromaticity_value(chromaticity.x));
            out[at + 2..at + 4].copy_from_slice(&chromaticity_value(chromaticity.y));
            at += 4;
        }
        out[16..20].copy_from_slice(&luminance_value(self.max_luminance));
        out[20..24].copy_from_slice(&luminance_value(self.min_luminance));
        out
    }

    /// Parse a 24-byte ITU-T H.265 Annex D.2.28 mastering display payload
    /// (GBR + white point + max/min luminance).
    pub fn from_itu_h265_payload(bytes: &[u8]) -> R<MasteringDisplay> {
        if bytes.len() != 24 {
            return Err("the ITU-T H.265 mastering display payload must be 24 bytes".to_string());
        }
        let chromaticity = |offset: usize| {
            Chromaticity::new(
                chromaticity_from_bytes(&bytes[offset..offset + 2]),
                chromaticity_from_bytes(&bytes[offset + 2..offset + 4]),
            )
        };
        Ok(MasteringDisplay {
            green: chromaticity(0),
            blue: chromaticity(4),
            red: chromaticity(8),
            white: chromaticity(12),
            max_luminance: luminance_from_bytes(&bytes[16..20]),
            min_luminance: luminance_from_bytes(&bytes[20..24]),
        })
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

    /// The light levels in ITU-T H.265 Annex D.2.35 / ISO 14496-12 `clli`
    /// syntax: 4 bytes holding big-endian `u16` MaxCLL and MaxFALL in cd/m^2.
    pub fn to_itu_h265_payload(&self) -> [u8; 4] {
        let max_cll = self.max_content.round().clamp(0.0, f64::from(u16::MAX)) as u16;
        let max_fall = self
            .max_frame_average
            .round()
            .clamp(0.0, f64::from(u16::MAX)) as u16;
        let mut out = [0u8; 4];
        out[0..2].copy_from_slice(&max_cll.to_be_bytes());
        out[2..4].copy_from_slice(&max_fall.to_be_bytes());
        out
    }

    /// Parse a 4-byte ITU-T H.265 Annex D.2.35 content light level payload.
    pub fn from_itu_h265_payload(bytes: &[u8]) -> R<ContentLightLevel> {
        if bytes.len() != 4 {
            return Err(
                "the ITU-T H.265 content light level payload must be 4 bytes".to_string(),
            );
        }
        Ok(ContentLightLevel {
            max_content: f64::from(u16::from_be_bytes([bytes[0], bytes[1]])),
            max_frame_average: f64::from(u16::from_be_bytes([bytes[2], bytes[3]])),
        })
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

    /// Spec-compliant ITU-T H.265 Clause 7.3.5 / Annex D `sei_rbsp()` carrying
    /// Mastering Display Colour Volume (`payloadType = 137`, `payloadSize = 24`,
    /// GBR order) and Content Light Level Information (`payloadType = 144`,
    /// `payloadSize = 4`, `u16` MaxCLL/MaxFALL), terminated by `0x80`
    /// `rbsp_trailing_bits()` before emulation prevention.
    pub fn itu_h265_sei_rbsp(&self) -> Vec<u8> {
        fn push_ff_coded(out: &mut Vec<u8>, mut value: usize) {
            while value >= 0xFF {
                out.push(0xFF);
                value -= 0xFF;
            }
            out.push(value as u8);
        }

        let mdcv = self.mastering.to_itu_h265_payload();
        let clli = self.light.to_itu_h265_payload();
        let mut rbsp = Vec::with_capacity(1 + 1 + mdcv.len() + 1 + 1 + clli.len() + 1);
        push_ff_coded(&mut rbsp, usize::from(PAYLOAD_MASTERING_DISPLAY));
        push_ff_coded(&mut rbsp, mdcv.len());
        rbsp.extend_from_slice(&mdcv);
        push_ff_coded(&mut rbsp, usize::from(PAYLOAD_CONTENT_LIGHT_LEVEL));
        push_ff_coded(&mut rbsp, clli.len());
        rbsp.extend_from_slice(&clli);
        rbsp.push(0x80); // rbsp_trailing_bits() before emulation prevention
        rbsp
    }

    /// Spec-compliant ITU-T H.265 `PREFIX_SEI_NUT` (NAL type 39) NAL unit
    /// (`[0x4E, 0x01]` header followed by emulation-prevented `sei_rbsp()`).
    pub fn itu_h265_prefix_sei_nal(&self) -> Vec<u8> {
        let rbsp = self.itu_h265_sei_rbsp();
        let escaped = insert_emulation_prevention(&rbsp);
        let mut nal = Vec::with_capacity(2 + escaped.len());
        nal.push(PREFIX_SUPPLEMENTAL_INFORMATION << 1);
        nal.push(0x01);
        nal.extend_from_slice(&escaped);
        nal
    }

    /// Strictly parse an ITU-T H.265 `PREFIX_SEI_NUT` (NAL type 39) carrying
    /// Annex D.2.28 Mastering Display Colour Volume (`payloadType = 137`,
    /// 24 bytes GBR) and Annex D.2.35 Content Light Level Information
    /// (`payloadType = 144`, 4 bytes `u16` MaxCLL/MaxFALL).
    pub fn parse_itu_h265_prefix_sei_nal(nal: &[u8]) -> R<HdrMetadata> {
        if nal.len() < 3 {
            return Err("the H.265 PREFIX_SEI_NUT NAL unit is too short".to_string());
        }
        if (nal[0] & 0x80) != 0 {
            return Err("the H.265 NAL header forbidden_zero_bit is non-zero".to_string());
        }
        let nal_unit_type = (nal[0] >> 1) & 0x3F;
        if nal_unit_type != PREFIX_SUPPLEMENTAL_INFORMATION {
            return Err(format!(
                "expected H.265 PREFIX_SEI_NUT (39), found NAL type {nal_unit_type}"
            ));
        }
        let nuh_layer_id = ((nal[0] & 0x01) << 5) | (nal[1] >> 3);
        let nuh_temporal_id_plus1 = nal[1] & 0x07;
        if nuh_layer_id != 0 || nuh_temporal_id_plus1 == 0 {
            return Err("invalid H.265 NAL header layer or temporal id".to_string());
        }

        // Strict Annex B / Clause 7.3.1 emulation-prevention removal.
        let body = &nal[2..];
        let mut rbsp = Vec::with_capacity(body.len());
        let mut zeros = 0usize;
        let mut i = 0usize;
        while i < body.len() {
            let b = body[i];
            if zeros >= 2 {
                if b <= 0x02 {
                    return Err(format!(
                        "unescaped start-code emulation sequence 00 00 {b:02X} at byte {}",
                        i + 2
                    ));
                }
                if b == 0x03 {
                    let next = *body.get(i + 1).ok_or_else(|| {
                        "dangling emulation_prevention_three_byte at end of NAL".to_string()
                    })?;
                    if next > 0x03 {
                        return Err(format!(
                            "invalid byte {next:02X} after emulation_prevention_three_byte"
                        ));
                    }
                    zeros = 0;
                    i += 1;
                    continue;
                }
            }
            rbsp.push(b);
            if b == 0 {
                zeros += 1;
            } else {
                zeros = 0;
            }
            i += 1;
        }

        // Strict rbsp_trailing_bits(): byte-aligned 0x80 (with optional zero cabac padding).
        let Some(last_nz) = rbsp.iter().rposition(|&b| b != 0) else {
            return Err("the H.265 SEI RBSP carries no rbsp_trailing_bits".to_string());
        };
        if rbsp[last_nz] != 0x80 {
            return Err(format!(
                "expected byte-aligned rbsp_trailing_bits 0x80, found 0x{:02X}",
                rbsp[last_nz]
            ));
        }
        let payload_area = &rbsp[..last_nz];

        let mut offset = 0usize;
        let mut mastering = None;
        let mut light = None;
        while offset < payload_area.len() {
            let mut payload_type = 0u32;
            while offset < payload_area.len() && payload_area[offset] == 0xFF {
                payload_type = payload_type.saturating_add(255);
                offset += 1;
            }
            let last_type = *payload_area
                .get(offset)
                .ok_or_else(|| "truncated H.265 SEI payloadType".to_string())?;
            payload_type = payload_type.saturating_add(u32::from(last_type));
            offset += 1;

            let mut payload_size = 0usize;
            while offset < payload_area.len() && payload_area[offset] == 0xFF {
                payload_size = payload_size.saturating_add(255);
                offset += 1;
            }
            let last_size = *payload_area
                .get(offset)
                .ok_or_else(|| "truncated H.265 SEI payloadSize".to_string())?;
            payload_size = payload_size.saturating_add(usize::from(last_size));
            offset += 1;

            let end = offset
                .checked_add(payload_size)
                .filter(|&end| end <= payload_area.len())
                .ok_or_else(|| "truncated H.265 SEI payload bytes".to_string())?;
            let payload = &payload_area[offset..end];
            offset = end;

            match payload_type {
                137 => mastering = Some(MasteringDisplay::from_itu_h265_payload(payload)?),
                144 => light = Some(ContentLightLevel::from_itu_h265_payload(payload)?),
                _ => {}
            }
        }

        match (mastering, light) {
            (Some(mastering), Some(light)) => Ok(HdrMetadata { mastering, light }),
            _ => Err("the H.265 PREFIX_SEI_NUT lacks MDCV (137) or CLLI (144)".to_string()),
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The tolerance a value rounded through a matrix may differ by.
    const CLOSE: f64 = 1e-9;

    /// A light level close enough to the given one.
    fn close(left: f64, right: f64) -> bool {
        (left - right).abs() < 1e-6
    }

    // -- colour spaces --

    #[test]
    fn luma_weights_match_the_published_values() {
        let standard = ColorMatrix::for_space(ColourSpace::StandardDefinition, SignalRange::Full)
            .unwrap()
            .luma_weights();
        assert!(close(standard[0], 0.299), "standard red {standard:?}");
        assert!(close(standard[1], 0.587), "standard green {standard:?}");
        assert!(close(standard[2], 0.114), "standard blue {standard:?}");

        let high = ColorMatrix::for_space(ColourSpace::HighDefinition, SignalRange::Full)
            .unwrap()
            .luma_weights();
        assert!(close(high[0], 0.2126), "high red {high:?}");
        assert!(close(high[1], 0.7152), "high green {high:?}");
        assert!(close(high[2], 0.0722), "high blue {high:?}");

        let wide = ColorMatrix::for_space(ColourSpace::WideGamut, SignalRange::Full)
            .unwrap()
            .luma_weights();
        assert!(close(wide[0], 0.2627), "wide red {wide:?}");
        assert!(close(wide[1], 0.6780), "wide green {wide:?}");
        assert!(close(wide[2], 0.0593), "wide blue {wide:?}");
    }

    #[test]
    fn luma_weights_add_up_to_one() {
        for space in [
            ColourSpace::StandardDefinition,
            ColourSpace::HighDefinition,
            ColourSpace::WideGamut,
        ] {
            let weights = ColorMatrix::for_space(space, SignalRange::Full)
                .unwrap()
                .luma_weights();
            assert!(
                close(weights.iter().sum::<f64>(), 1.0),
                "{space} weights {weights:?}"
            );
        }
    }

    #[test]
    fn chroma_matches_the_published_values() {
        let matrix = ColorMatrix::for_space(ColourSpace::HighDefinition, SignalRange::Full).unwrap();
        // The published matrix of the high definition range.
        let blue_scale = 1.0 / (2.0 * (1.0 - 0.0722));
        let red_scale = 1.0 / (2.0 * (1.0 - 0.2126));
        let red = matrix.rgb_to_luma_chroma([1.0, 0.0, 0.0]);
        assert!(close(red[0], 0.2126), "red luma {red:?}");
        assert!(close(red[1], 0.5 - 0.2126 * blue_scale), "red blue chroma {red:?}");
        assert!(close(red[2], 1.0), "red red chroma {red:?}");
        let green = matrix.rgb_to_luma_chroma([0.0, 1.0, 0.0]);
        assert!(close(green[0], 0.7152), "green luma {green:?}");
        assert!(close(green[1], 0.5 - 0.7152 * blue_scale), "green blue chroma {green:?}");
        assert!(close(green[2], 0.5 - 0.7152 * red_scale), "green red chroma {green:?}");
        let blue = matrix.rgb_to_luma_chroma([0.0, 0.0, 1.0]);
        assert!(close(blue[0], 0.0722), "blue luma {blue:?}");
        assert!(close(blue[1], 1.0), "blue blue chroma {blue:?}");
        assert!(close(blue[2], 0.5 - 0.0722 * red_scale), "blue red chroma {blue:?}");
    }

    #[test]
    fn luma_and_chroma_round_trip_in_every_space_and_range() {
        for space in [
            ColourSpace::StandardDefinition,
            ColourSpace::HighDefinition,
            ColourSpace::WideGamut,
        ] {
            for range in [SignalRange::Studio, SignalRange::Full] {
                let matrix = ColorMatrix::for_space(space, range).unwrap();
                for colour in [
                    [0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.25, 0.5, 0.75],
                ] {
                    let converted = matrix.rgb_to_luma_chroma(colour);
                    let back = matrix.luma_chroma_to_rgb(converted);
                    for channel in 0..3 {
                        assert!(
                            (back[channel] - colour[channel]).abs() < CLOSE,
                            "{space} {range} {colour:?} came back as {back:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_neutral_colour_has_no_chroma() {
        for space in [
            ColourSpace::StandardDefinition,
            ColourSpace::HighDefinition,
            ColourSpace::WideGamut,
        ] {
            let matrix = ColorMatrix::for_space(space, SignalRange::Full).unwrap();
            let converted = matrix.rgb_to_luma_chroma([0.5, 0.5, 0.5]);
            assert!(close(converted[0], 0.5), "{space} luma {converted:?}");
            assert!(close(converted[1], 0.5), "{space} blue chroma {converted:?}");
            assert!(close(converted[2], 0.5), "{space} red chroma {converted:?}");
        }
    }

    #[test]
    fn the_studio_range_leaves_the_code_values_it_reserves() {
        let matrix = ColorMatrix::for_space(ColourSpace::HighDefinition, SignalRange::Studio).unwrap();
        // Black sits at the black level and white at the white level.
        let black = matrix.rgb_to_luma_chroma([0.0, 0.0, 0.0]);
        assert!(close(black[0], 16.0 / 255.0), "black luma {black:?}");
        let white = matrix.rgb_to_luma_chroma([1.0, 1.0, 1.0]);
        assert!(close(white[0], 235.0 / 255.0), "white luma {white:?}");
        // The chroma sits around the centre of the range.
        let neutral = matrix.rgb_to_luma_chroma([0.5, 0.5, 0.5]);
        assert!(close(neutral[1], 128.0 / 255.0), "blue chroma {neutral:?}");
        assert!(close(neutral[2], 128.0 / 255.0), "red chroma {neutral:?}");
    }

    #[test]
    fn the_full_range_covers_the_whole_of_the_code_values() {
        let matrix = ColorMatrix::for_space(ColourSpace::HighDefinition, SignalRange::Full).unwrap();
        let black = matrix.rgb_to_luma_chroma([0.0, 0.0, 0.0]);
        assert!(close(black[0], 0.0), "black luma {black:?}");
        let white = matrix.rgb_to_luma_chroma([1.0, 1.0, 1.0]);
        assert!(close(white[0], 1.0), "white luma {white:?}");
    }

    #[test]
    fn the_wide_primaries_match_the_published_values() {
        let primaries = ColourSpace::WideGamut.primaries();
        assert!(close(primaries.red.x, 0.7080), "red {primaries:?}");
        assert!(close(primaries.red.y, 0.2920), "red {primaries:?}");
        assert!(close(primaries.green.x, 0.1700), "green {primaries:?}");
        assert!(close(primaries.green.y, 0.7970), "green {primaries:?}");
        assert!(close(primaries.blue.x, 0.1310), "blue {primaries:?}");
        assert!(close(primaries.blue.y, 0.0460), "blue {primaries:?}");
        assert!(close(primaries.white.x, 0.3127), "white {primaries:?}");
        assert!(close(primaries.white.y, 0.3290), "white {primaries:?}");
    }

    #[test]
    fn the_narrow_primaries_match_the_published_values() {
        let primaries = ColourSpace::HighDefinition.primaries();
        assert!(close(primaries.red.x, 0.6400), "red {primaries:?}");
        assert!(close(primaries.red.y, 0.3300), "red {primaries:?}");
        assert!(close(primaries.green.x, 0.3000), "green {primaries:?}");
        assert!(close(primaries.green.y, 0.6000), "green {primaries:?}");
        assert!(close(primaries.blue.x, 0.1500), "blue {primaries:?}");
        assert!(close(primaries.blue.y, 0.0600), "blue {primaries:?}");
        assert!(close(primaries.white.x, 0.3127), "white {primaries:?}");
        assert!(close(primaries.white.y, 0.3290), "white {primaries:?}");
        let primaries = ColourSpace::StandardDefinition.primaries();
        assert!(close(primaries.red.x, 0.6300), "red {primaries:?}");
        assert!(close(primaries.red.y, 0.3300), "red {primaries:?}");
        assert!(close(primaries.green.x, 0.3100), "green {primaries:?}");
        assert!(close(primaries.green.y, 0.6000), "green {primaries:?}");
        assert!(close(primaries.blue.x, 0.1550), "blue {primaries:?}");
        assert!(close(primaries.blue.y, 0.0700), "blue {primaries:?}");
        assert!(close(primaries.white.x, 0.3127), "white {primaries:?}");
        assert!(close(primaries.white.y, 0.3290), "white {primaries:?}");
    }

    #[test]
    fn the_white_of_every_space_maps_to_its_own_white() {
        for space in [
            ColourSpace::StandardDefinition,
            ColourSpace::HighDefinition,
            ColourSpace::WideGamut,
        ] {
            let primaries = space.primaries();
            let xyz = rgb_to_xyz(&primaries).unwrap();
            let white = xyz.apply([1.0, 1.0, 1.0]);
            assert!(
                close(white[0], primaries.white.x / primaries.white.y),
                "{space} white {white:?}"
            );
            assert!(close(white[1], 1.0), "{space} white {white:?}");
            assert!(
                close(
                    white[2],
                    (1.0 - primaries.white.x - primaries.white.y) / primaries.white.y
                ),
                "{space} white {white:?}"
            );
        }
    }

    #[test]
    fn the_names_carry_no_number_and_no_brand() {
        assert_eq!(ColourSpace::StandardDefinition.label(), "standard definition");
        assert_eq!(ColourSpace::HighDefinition.label(), "high definition");
        assert_eq!(ColourSpace::WideGamut.label(), "wide gamut");
        assert_eq!(SignalRange::Studio.label(), "studio range");
        assert_eq!(SignalRange::Full.label(), "full range");
        assert_eq!(
            TransferFunction::StandardDefinition.label(),
            "standard definition curve"
        );
        assert_eq!(
            TransferFunction::HighDefinition.label(),
            "high definition curve"
        );
        assert_eq!(
            TransferFunction::PerceptualQuantiser.label(),
            "perceptual quantiser curve"
        );
        assert_eq!(
            TransferFunction::HybridLogarithmic.label(),
            "hybrid logarithmic curve"
        );
        for label in [
            ColourSpace::StandardDefinition.label(),
            ColourSpace::HighDefinition.label(),
            ColourSpace::WideGamut.label(),
            SignalRange::Studio.label(),
            SignalRange::Full.label(),
            TransferFunction::StandardDefinition.label(),
            TransferFunction::HighDefinition.label(),
            TransferFunction::PerceptualQuantiser.label(),
            TransferFunction::HybridLogarithmic.label(),
        ] {
            assert!(
                !label.chars().any(|c| c.is_ascii_digit()),
                "the label {label:?} carries a digit"
            );
        }
    }

    // -- curves --

    #[test]
    fn the_quantiser_curve_round_trips() {
        let curve = TransferFunction::PerceptualQuantiser;
        for step in 0..=100 {
            let signal = f64::from(step) / 100.0;
            let light = curve.to_linear(signal);
            let back = curve.from_linear(light);
            // The curve holds black at the bottom of its range, so the
            // signal of black is the smallest one the curve can carry.
            assert!(
                (back - signal).abs() < 2e-6,
                "the signal {signal} came back as {back}"
            );
        }
        for step in 1..=100 {
            let light = f64::from(step) / 100.0;
            let signal = curve.from_linear(light);
            let back = curve.to_linear(signal);
            assert!(
                (back - light).abs() < 1e-9,
                "the light {light} came back as {back}"
            );
        }
    }

    #[test]
    fn the_quantiser_curve_carries_an_absolute_light() {
        let curve = TransferFunction::PerceptualQuantiser;
        assert!(curve.carries_absolute_light());
        assert!(!TransferFunction::StandardDefinition.carries_absolute_light());
        // The bottom of the curve is black and the top is the peak of the
        // system.
        assert!(close(curve.to_linear(0.0), 0.0));
        assert!(close(curve.to_linear(1.0), 1.0));
        // The light of a hundred candelas per square metre sits near the
        // middle of the curve.
        let signal = curve.from_linear(100.0 / QUANTISER_PEAK);
        assert!(
            signal > 0.45 && signal < 0.58,
            "the signal for a hundred candelas is {signal}"
        );
        let light = curve.to_linear(signal) * QUANTISER_PEAK;
        assert!((light - 100.0).abs() < 1.0, "the light came back as {light}");
    }

    #[test]
    fn the_quantiser_curve_rises() {
        let curve = TransferFunction::PerceptualQuantiser;
        let mut previous = -1.0;
        for step in 0..=1000 {
            let light = curve.to_linear(f64::from(step) / 1000.0);
            assert!(light > previous, "the curve fell at {step}");
            previous = light;
        }
    }

    #[test]
    fn the_logarithmic_curve_round_trips() {
        let curve = TransferFunction::HybridLogarithmic;
        for step in 0..=1000 {
            let signal = f64::from(step) / 1000.0;
            let light = curve.to_linear(signal);
            let back = curve.from_linear(light);
            // The published constants of the curve are rounded, so the top
            // of the curve lands a few parts in a billion away from one.
            assert!(
                (back - signal).abs() < 1e-8,
                "the signal {signal} came back as {back}"
            );
        }
    }

    #[test]
    fn the_logarithmic_curve_joins_at_the_knee() {
        let curve = TransferFunction::HybridLogarithmic;
        // The curve joins its two parts at a light of a twelfth, where the
        // signal is one half.
        assert!(close(curve.from_linear(1.0 / 12.0), 0.5));
        assert!(close(curve.to_linear(0.5), 1.0 / 12.0));
        // The parts meet without a jump.
        let below = curve.from_linear((1.0 / 12.0) - 1e-9);
        let above = curve.from_linear((1.0 / 12.0) + 1e-9);
        assert!((below - above).abs() < 1e-6, "the curve jumped at the knee");
    }

    #[test]
    fn the_logarithmic_curve_carries_the_diffuse_white() {
        let curve = TransferFunction::HybridLogarithmic;
        // The signal of the diffuse white holds the light of the scene that
        // the reference white stands for.
        let scene = curve.to_linear(0.75);
        assert!(
            (scene - 0.265).abs() < 0.001,
            "the diffuse white is {scene} of the scene"
        );
        // A display with the nominal peak turns it into the reference white.
        let gamma = display_gamma(LOGARITHMIC_NOMINAL_PEAK);
        let light = LOGARITHMIC_NOMINAL_PEAK * scene.powf(gamma);
        assert!(
            (light - 203.0).abs() < 2.0,
            "the diffuse white is {light} candelas on the reference display"
        );
    }

    #[test]
    fn the_display_gamma_rises_with_the_peak() {
        assert!(close(display_gamma(LOGARITHMIC_NOMINAL_PEAK), 1.2));
        assert!(display_gamma(4000.0) > display_gamma(1000.0));
        assert!(close(display_gamma(0.0), 1.0));
    }

    #[test]
    fn the_power_curves_round_trip() {
        for curve in [
            TransferFunction::StandardDefinition,
            TransferFunction::HighDefinition,
        ] {
            for step in 0..=100 {
                let signal = f64::from(step) / 100.0;
                let light = curve.to_linear(signal);
                let back = curve.from_linear(light);
                // The two halves of the high definition curve are published
                // with rounded constants, so they meet a little apart at the
                // knee and the round trip is exact everywhere else.
                let tolerance = if curve == TransferFunction::HighDefinition {
                    1e-3
                } else {
                    1e-9
                };
                assert!(
                    (back - signal).abs() < tolerance,
                    "the {curve} signal {signal} came back as {back}"
                );
            }
        }
    }

    #[test]
    fn the_high_definition_curve_joins_at_the_knee() {
        let curve = TransferFunction::HighDefinition;
        // The light of eighteen thousandths is the signal of eighty-one
        // thousandths, to within the rounding of the published constants.
        assert!((curve.from_linear(0.018) - 0.081).abs() < 1e-3);
        assert!((curve.to_linear(0.081) - 0.018).abs() < 1e-3);
        // The two halves meet without a jump.
        let below = curve.from_linear(0.018 - 1e-9);
        let above = curve.from_linear(0.018 + 1e-9);
        assert!((below - above).abs() < 1e-3, "the curve jumped at the knee");
    }

    #[test]
    fn the_power_curves_rise() {
        for curve in [
            TransferFunction::StandardDefinition,
            TransferFunction::HighDefinition,
            TransferFunction::HybridLogarithmic,
        ] {
            let mut previous = -1.0;
            for step in 0..=1000 {
                let light = curve.to_linear(f64::from(step) / 1000.0);
                assert!(light > previous, "the {curve} curve fell at {step}");
                previous = light;
            }
        }
    }

    // -- tone mapping --

    #[test]
    fn every_curve_sends_the_peak_of_the_picture_to_the_peak_of_the_target() {
        let mappers = [
            ToneMapper::Reinhard { white_point: 1.0 },
            ToneMapper::Hable,
            ToneMapper::Bt2390,
        ];
        for mapper in mappers {
            assert!(close(mapper.map(0.0, 1000.0, 100.0), 0.0), "{mapper:?}");
            assert!(
                close(mapper.map(1000.0, 1000.0, 100.0), 100.0),
                "{mapper:?} did not land the peak on the peak"
            );
        }
    }

    #[test]
    fn every_curve_rises_and_stays_inside_the_target() {
        let mappers = [
            ToneMapper::Reinhard { white_point: 1.0 },
            ToneMapper::Hable,
            ToneMapper::Bt2390,
        ];
        for mapper in mappers {
            let mut previous = -1.0;
            for step in 0..=1000 {
                let light = f64::from(step);
                let mapped = mapper.map(light, 1000.0, 100.0);
                assert!(mapped > previous, "{mapper:?} fell at {step}");
                assert!(mapped <= 100.0, "{mapper:?} sent {mapped} to the target");
                previous = mapped;
            }
        }
    }

    #[test]
    fn every_curve_keeps_the_light_below_the_peak_below_the_target() {
        let mappers = [
            ToneMapper::Reinhard { white_point: 1.0 },
            ToneMapper::Hable,
            ToneMapper::Bt2390,
        ];
        for mapper in mappers {
            let mapped = mapper.map(100.0, 1000.0, 100.0);
            assert!(mapped > 0.0, "{mapper:?} sent the white to black");
            assert!(mapped < 100.0, "{mapper:?} sent the white to the peak");
        }
    }

    #[test]
    fn the_global_operator_leaves_a_picture_that_fits_alone() {
        let mapper = ToneMapper::Reinhard { white_point: 1.0 };
        // A picture whose peak is the peak of the target keeps its light.
        for step in 0..=100 {
            let light = f64::from(step);
            let mapped = mapper.map(light, 100.0, 100.0);
            assert!(
                (mapped - light).abs() < 1e-9,
                "the light {light} came back as {mapped}"
            );
        }
    }

    #[test]
    fn the_global_operator_lifts_the_picture_when_the_white_point_rises() {
        let low = ToneMapper::Reinhard { white_point: 1.0 };
        let high = ToneMapper::Reinhard { white_point: 4.0 };
        assert!(
            high.map(100.0, 1000.0, 100.0) > low.map(100.0, 1000.0, 100.0),
            "the lifted picture is not brighter"
        );
    }

    #[test]
    fn a_picture_with_no_light_maps_to_no_light() {
        let mappers = [
            ToneMapper::Reinhard { white_point: 1.0 },
            ToneMapper::Hable,
            ToneMapper::Bt2390,
        ];
        for mapper in mappers {
            assert!(close(mapper.map(0.0, 1000.0, 100.0), 0.0), "{mapper:?}");
            assert!(close(mapper.map(50.0, 0.0, 100.0), 0.0), "{mapper:?}");
            assert!(close(mapper.map(50.0, 1000.0, 0.0), 0.0), "{mapper:?}");
        }
    }

    // -- pictures --

    #[test]
    fn a_neutral_picture_keeps_its_neutrality() {
        let source = PictureSettings::high_definition();
        let target = PictureSettings::high_definition();
        let converted =
            convert_picture(&[0.5, 0.5, 0.5], source, target, ToneMapper::Hable).unwrap();
        assert_eq!(converted.len(), 3);
        assert!(
            (converted[0] - converted[1]).abs() < 1e-6
                && (converted[1] - converted[2]).abs() < 1e-6,
            "the picture is no longer neutral: {converted:?}"
        );
    }

    #[test]
    fn a_picture_that_fits_is_left_alone() {
        let source = PictureSettings::high_definition();
        let target = PictureSettings::high_definition();
        let converted =
            convert_picture(&[0.25, 0.5, 0.75], source, target, ToneMapper::Hable).unwrap();
        for channel in 0..3 {
            assert!(
                (converted[channel] - [0.25, 0.5, 0.75][channel]).abs() < 1e-3,
                "the channel {channel} came back as {converted:?}"
            );
        }
    }

    #[test]
    fn a_picture_brighter_than_the_target_is_brought_into_its_range() {
        let source = PictureSettings::perceptual_quantiser(1000.0);
        let target = PictureSettings::standard_definition();
        let converted =
            convert_picture(&[1.0, 1.0, 1.0], source, target, ToneMapper::Bt2390).unwrap();
        // The peak of the picture lands on the peak of the target.
        assert!(
            converted[0] <= 1.0 && converted[1] <= 1.0,
            "the picture is brighter than the target: {converted:?}"
        );
        assert!(converted[0] > 0.9, "the picture is too dark: {converted:?}");
    }

    #[test]
    fn a_picture_that_fits_the_target_keeps_its_light() {
        let source = PictureSettings::standard_definition();
        let target = PictureSettings::standard_definition();
        let converted = convert_picture(
            &[0.0, 0.0, 0.0],
            source,
            target,
            ToneMapper::Reinhard { white_point: 1.0 },
        )
        .unwrap();
        assert!(converted.iter().all(|value| *value == 0.0), "{converted:?}");
    }

    #[test]
    fn the_light_of_the_picture_is_kept_when_the_space_changes() {
        let source = PictureSettings {
            space: ColourSpace::WideGamut,
            transfer: TransferFunction::StandardDefinition,
            content_peak: 100.0,
            display_peak: 100.0,
            white: 100.0,
        };
        let target = PictureSettings {
            space: ColourSpace::HighDefinition,
            transfer: TransferFunction::StandardDefinition,
            content_peak: 100.0,
            display_peak: 100.0,
            white: 100.0,
        };
        // A grey stays grey and keeps its light.
        let converted = convert_picture(
            &[0.5, 0.5, 0.5],
            source,
            target,
            ToneMapper::Reinhard { white_point: 1.0 },
        )
        .unwrap();
        assert!(
            (converted[0] - 0.5).abs() < 1e-6,
            "the grey came back as {converted:?}"
        );
        // A colour of the wide space that the smaller space cannot show keeps
        // its light and loses only what it cannot hold.
        let converted = convert_picture(
            &[1.0, 0.0, 0.0],
            source,
            target,
            ToneMapper::Reinhard { white_point: 1.0 },
        )
        .unwrap();
        assert!(
            (converted[0] - converted[1]).abs() > 0.01,
            "the red stayed grey: {converted:?}"
        );
    }

    #[test]
    fn a_picture_that_does_not_hold_whole_colours_is_refused() {
        let source = PictureSettings::high_definition();
        let target = PictureSettings::high_definition();
        assert!(convert_picture(&[0.1, 0.2], source, target, ToneMapper::Hable).is_err());
    }

    // -- the high dynamic range information --

    /// The information of a picture mastered on a wide display.
    fn sample_metadata() -> HdrMetadata {
        HdrMetadata {
            mastering: MasteringDisplay::for_space(ColourSpace::WideGamut, 1000.0, 0.05),
            light: ContentLightLevel {
                max_content: 987.0,
                max_frame_average: 321.0,
            },
        }
    }

    #[test]
    fn the_colour_volume_holds_the_primaries_in_the_units_of_the_payload() {
        let metadata = sample_metadata();
        let payload = metadata.mastering.to_payload();
        assert_eq!(payload.len(), 24);
        // The red primary of the wide space is at seven tenths and three
        // tenths of a hundredth.
        assert_eq!(&payload[0..2], &35400u16.to_be_bytes());
        assert_eq!(&payload[2..4], &14600u16.to_be_bytes());
        // The peak of the display is a thousand candelas, held in units of a
        // ten thousandth.
        assert_eq!(&payload[16..20], &10_000_000u32.to_be_bytes());
        // The black level of the display is a fiftieth of a candela.
        assert_eq!(&payload[20..24], &500u32.to_be_bytes());
    }

    #[test]
    fn the_colour_volume_round_trips() {
        let metadata = sample_metadata();
        let back = MasteringDisplay::from_payload(&metadata.mastering.to_payload()).unwrap();
        assert!(close(back.red.x, metadata.mastering.red.x), "{back:?}");
        assert!(close(back.red.y, metadata.mastering.red.y), "{back:?}");
        assert!(close(back.green.x, metadata.mastering.green.x), "{back:?}");
        assert!(close(back.blue.y, metadata.mastering.blue.y), "{back:?}");
        assert!(close(back.white.x, metadata.mastering.white.x), "{back:?}");
        assert!(
            close(back.max_luminance, metadata.mastering.max_luminance),
            "{back:?}"
        );
        assert!(
            close(back.min_luminance, metadata.mastering.min_luminance),
            "{back:?}"
        );
    }

    #[test]
    fn the_light_levels_round_trip() {
        let metadata = sample_metadata();
        let payload = metadata.light.to_payload();
        assert_eq!(payload.len(), 8);
        assert_eq!(&payload[0..4], &987u32.to_be_bytes());
        assert_eq!(&payload[4..8], &321u32.to_be_bytes());
        let back = ContentLightLevel::from_payload(&payload).unwrap();
        assert!(close(back.max_content, 987.0), "{back:?}");
        assert!(close(back.max_frame_average, 321.0), "{back:?}");
    }

    #[test]
    fn a_short_payload_is_refused() {
        assert!(MasteringDisplay::from_payload(&[0u8; 23]).is_err());
        assert!(ContentLightLevel::from_payload(&[0u8; 7]).is_err());
    }

    #[test]
    fn the_frame_round_trips() {
        let metadata = sample_metadata();
        let frame = metadata.frame();
        let back = HdrMetadata::parse(&frame).unwrap();
        assert!(close(back.mastering.max_luminance, 1000.0), "{back:?}");
        assert!(close(back.light.max_content, 987.0), "{back:?}");
        assert!(close(back.light.max_frame_average, 321.0), "{back:?}");
    }

    #[test]
    fn a_frame_that_ends_inside_a_payload_is_refused() {
        let metadata = sample_metadata();
        let mut frame = metadata.frame();
        frame.truncate(frame.len() - 3);
        assert!(HdrMetadata::parse(&frame).is_err());
        let mut frame = metadata.frame();
        frame.truncate(3);
        assert!(HdrMetadata::parse(&frame).is_err());
    }

    #[test]
    fn a_frame_without_the_information_is_refused() {
        assert!(HdrMetadata::parse(&[]).is_err());
        assert!(HdrMetadata::parse(&[200, 0, 0, 0, 4, 1, 2, 3, 4]).is_err());
    }

    #[test]
    fn the_frame_carries_no_provenance() {
        let metadata = sample_metadata();
        assert!(!carries_provenance(&metadata.frame()));
        assert!(!carries_provenance(&metadata.supplemental_unit()));
        // The check finds a fingerprint when there is one.
        assert!(carries_provenance(b"made by Disc Library"));
    }

    #[test]
    fn the_information_is_read_by_the_reader_of_the_picture_coders() {
        let metadata = sample_metadata();
        let unit = metadata.supplemental_unit();
        let read = crate::hevc_av1::parse_supplemental_information(&unit).unwrap();
        // The primaries of the wide space, in the units the payload uses.
        assert_eq!(read.display_primaries[0], (35400, 14600));
        assert_eq!(read.display_primaries[1], (8500, 39850));
        assert_eq!(read.display_primaries[2], (6550, 2300));
        assert_eq!(read.white_point, (15635, 16450));
        // The light of the display, in the units the payload uses.
        assert_eq!(read.max_display_mastering_luminance, 10_000_000);
        assert_eq!(read.min_display_mastering_luminance, 500);
        // The light levels of the picture, in candelas per square metre.
        assert_eq!(read.max_content_light_level, 987);
        assert_eq!(read.max_frame_average_light_level, 321);
    }

    #[test]
    fn the_information_of_a_picture_can_be_read_back_from_its_own_frame() {
        let metadata = sample_metadata();
        let frame = metadata.frame();
        let back = HdrMetadata::parse(&frame).unwrap();
        // The reader of the picture coders and this module agree on the
        // numbers they hold.
        let unit = back.supplemental_unit();
        let read = crate::hevc_av1::parse_supplemental_information(&unit).unwrap();
        assert_eq!(read.max_content_light_level, 987);
        assert_eq!(read.max_display_mastering_luminance, 10_000_000);
    }

    #[test]
    fn itu_h265_prefix_sei_nal_matches_annex_d_syntax_and_gbr_order() {
        let metadata = HdrMetadata {
            mastering: MasteringDisplay::for_space(ColourSpace::WideGamut, 1000.0, 0.005),
            light: ContentLightLevel {
                max_content: 987.0,
                max_frame_average: 321.0,
            },
        };
        let rbsp = metadata.itu_h265_sei_rbsp();
        // Exact RBSP layout:
        // [0]     payloadType = 137 (0x89)
        // [1]     payloadSize = 24  (0x18)
        // [2..26] MDCV in GBR + White order + max/min luminance
        // [26]    payloadType = 144 (0x90)
        // [27]    payloadSize = 4   (0x04)
        // [28..32] CLLI: u16 MaxCLL (987) + u16 MaxFALL (321)
        // [32]    rbsp_trailing_bits = 0x80
        assert_eq!(rbsp.len(), 33);
        assert_eq!(rbsp[0], 137);
        assert_eq!(rbsp[1], 24);
        // BT.2020 Green (8500, 39850), Blue (6550, 2300), Red (35400, 14600), D65 White (15635, 16450)
        assert_eq!(&rbsp[2..4], &8500u16.to_be_bytes());
        assert_eq!(&rbsp[4..6], &39850u16.to_be_bytes());
        assert_eq!(&rbsp[6..8], &6550u16.to_be_bytes());
        assert_eq!(&rbsp[8..10], &2300u16.to_be_bytes());
        assert_eq!(&rbsp[10..12], &35400u16.to_be_bytes());
        assert_eq!(&rbsp[12..14], &14600u16.to_be_bytes());
        assert_eq!(&rbsp[14..16], &15635u16.to_be_bytes());
        assert_eq!(&rbsp[16..18], &16450u16.to_be_bytes());
        assert_eq!(&rbsp[18..22], &10_000_000u32.to_be_bytes());
        assert_eq!(&rbsp[22..26], &50u32.to_be_bytes());
        assert_eq!(rbsp[26], 144);
        assert_eq!(rbsp[27], 4);
        assert_eq!(&rbsp[28..30], &987u16.to_be_bytes());
        assert_eq!(&rbsp[30..32], &321u16.to_be_bytes());
        assert_eq!(rbsp[32], 0x80);

        let nal = metadata.itu_h265_prefix_sei_nal();
        assert_eq!(&nal[0..2], &[0x4E, 0x01]);
        // min_luminance = 50 = 00 00 00 32 must be emulation-prevented to 00 00 03 00 32.
        assert!(!nal[2..].windows(3).any(|w| w == [0, 0, 0] || w == [0, 0, 1] || w == [0, 0, 2]));
        assert!(nal[2..].windows(5).any(|w| w == [0x00, 0x00, 0x03, 0x00, 0x32]));

        let parsed = HdrMetadata::parse_itu_h265_prefix_sei_nal(&nal).unwrap();
        assert!(close(parsed.mastering.green.x, metadata.mastering.green.x));
        assert!(close(parsed.mastering.green.y, metadata.mastering.green.y));
        assert!(close(parsed.mastering.blue.x, metadata.mastering.blue.x));
        assert!(close(parsed.mastering.blue.y, metadata.mastering.blue.y));
        assert!(close(parsed.mastering.red.x, metadata.mastering.red.x));
        assert!(close(parsed.mastering.red.y, metadata.mastering.red.y));
        assert!(close(parsed.mastering.white.x, metadata.mastering.white.x));
        assert!(close(parsed.mastering.white.y, metadata.mastering.white.y));
        assert!(close(parsed.mastering.max_luminance, 1000.0));
        assert!(close(parsed.mastering.min_luminance, 0.005));
        assert!(close(parsed.light.max_content, 987.0));
        assert!(close(parsed.light.max_frame_average, 321.0));
        assert!(!carries_provenance(&nal));

        // Legacy internal TLV supplemental_unit MUST be rejected by the strict ITU-T H.265 parser.
        let legacy = metadata.supplemental_unit();
        assert!(HdrMetadata::parse_itu_h265_prefix_sei_nal(&legacy).is_err());
    }
}
