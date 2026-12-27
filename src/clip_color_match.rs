//! Clip colour matching.
//!
//! A reference clip or frame is measured, one or more target clips are
//! measured, and the grading that carries the targets' exposure, white
//! balance, contrast, saturation and colour distribution onto the reference
//! is solved and applied through the product's own colour and export
//! pipeline.
//!
//! The measurement is taken from the picture itself: the mean luma is the
//! exposure, the mean of each channel over the mean luma is the white
//! balance, the spread of the luma is the contrast, the mean saturation is
//! the saturation, and the share of the colour in each hue band is the
//! colour distribution. A grading is then solved by measuring the target
//! again after every pass, so the answer is the one the pipeline actually
//! produces rather than the one a formula predicts.
//!
//! The solved grading is expressed in the colour operation's own controls:
//! the three wheels carry the exposure, the white balance and the contrast,
//! and the keys carry the saturation and the colour distribution. The
//! matched clips are written by the colour operation itself, so they keep
//! the picture formats, the delivery options and the report that operation
//! already writes.

use crate::color_scopes::{
    self, Frame, Grade, GradingPipeline, Hsl, HslRange, Key, KeyCorrection, Keyer, ToneMaps,
    VideoSelection, Wheel,
};
use serde_json::{json, Map, Value};
use std::io::Write;
use std::path::{Path, PathBuf};

/// The name the operation answers under.
pub const OPERATION: &str = "clip_color_match";

/// The actions the operation answers.
pub const ACTIONS: [&str; 4] = ["analyze", "preview", "match", "export_lut"];

/// The attributes a match can carry.
///
/// The attributes are the measurements a grading can move. A request that
/// names some of them leaves the rest of the picture alone.
pub const ATTRIBUTES: [&str; 5] = [
    "exposure",
    "white_balance",
    "contrast",
    "saturation",
    "color_distribution",
];

/// The ways a sequence of shots can be held to one look.
pub const CONSISTENCY_MODES: [&str; 3] = ["off", "sequence", "smoothed"];

/// The default number of frames a clip is measured over.
pub const DEFAULT_ANALYSIS_FRAMES: usize = 6;

/// The default number of hue bands a colour distribution is measured in.
pub const DEFAULT_DISTRIBUTION_BINS: usize = 12;

/// The default number of solver passes a match takes.
pub const DEFAULT_ITERATIONS: usize = 12;

/// The default number of shots the smoothing window reaches across.
pub const DEFAULT_CONSISTENCY_WINDOW: usize = 3;

/// The default strength of a match: the whole correction.
pub const DEFAULT_MATCH_STRENGTH: f64 = 1.0;

/// The largest number of hue bands a distribution may be measured in.
///
/// The bands are a resolution of the colour circle, not a limit on the work:
/// a request may ask for as many as the picture can carry.
pub const MAX_DISTRIBUTION_BINS: usize = 256;

/// The largest number of frames a clip may be measured over.
pub const MAX_ANALYSIS_FRAMES: usize = 256;

/// The largest number of solver passes a request may ask for.
pub const MAX_ITERATIONS: usize = 64;

/// The result of an operation that can fail.
pub type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// The measurement
// ---------------------------------------------------------------------------

/// The measured colour of a clip or a frame.
///
/// The measurements are the parts of a picture a grading can move. They are
/// taken in the normalised range, so every one of them is a part of full
/// scale and none of them depends on the depth the picture was stored at.
#[derive(Clone, Debug, PartialEq)]
pub struct ColorSignature {
    /// The mean luma of the picture.
    pub exposure: f64,
    /// The mean of each channel over the mean luma.
    pub white_balance: [f64; 3],
    /// The spread of the luma around its mean.
    pub contrast: f64,
    /// The mean saturation of the picture.
    pub saturation: f64,
    /// The share of the picture's colour in each hue band.
    pub distribution: Vec<f64>,
    /// The mean of each channel.
    pub mean_rgb: [f64; 3],
    /// The number of frames the measurement covers.
    pub frames: usize,
}

impl ColorSignature {
    /// The measurement as JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "exposure": self.exposure,
            "white_balance": {
                "red": self.white_balance[0],
                "green": self.white_balance[1],
                "blue": self.white_balance[2],
            },
            "contrast": self.contrast,
            "saturation": self.saturation,
            "mean_rgb": {
                "red": self.mean_rgb[0],
                "green": self.mean_rgb[1],
                "blue": self.mean_rgb[2],
            },
            "distribution": self.distribution,
            "frames": self.frames,
        })
    }
}

/// The running sums of a measurement over one or more frames.
///
/// The sums are gathered over every sample of every frame, so a clip
/// measured over several frames carries one measurement of the whole clip
/// rather than one measurement per frame.
#[derive(Clone, Debug)]
pub struct Measurement {
    bins: usize,
    frames: usize,
    samples: u64,
    luma: f64,
    luma_square: f64,
    channel: [f64; 3],
    saturation: f64,
    histogram: Vec<f64>,
    colour_weight: f64,
}

impl Measurement {
    /// A measurement over an empty set of frames.
    pub fn new(bins: usize) -> Measurement {
        Measurement {
            bins: bins.max(1),
            frames: 0,
            samples: 0,
            luma: 0.0,
            luma_square: 0.0,
            channel: [0.0; 3],
            saturation: 0.0,
            histogram: vec![0.0; bins.max(1)],
            colour_weight: 0.0,
        }
    }

    /// Adds one frame to the measurement.
    pub fn add(&mut self, frame: &Frame) {
        let weights = frame.weights();
        let step = 360.0 / self.bins as f64;
        for index in 0..frame.red.len() {
            let red = color_scopes::unit(frame.red[index]);
            let green = color_scopes::unit(frame.green[index]);
            let blue = color_scopes::unit(frame.blue[index]);
            let luma = weights[0] * red + weights[1] * green + weights[2] * blue;
            self.luma += luma;
            self.luma_square += luma * luma;
            self.channel[0] += red;
            self.channel[1] += green;
            self.channel[2] += blue;
            let colour = Hsl::from_channels(red, green, blue);
            self.saturation += colour.saturation;
            if colour.saturation > 0.0 {
                let weight = colour.saturation * luma.max(0.0);
                let bin = ((colour.hue / step).floor() as usize).min(self.bins - 1);
                self.histogram[bin] += weight;
                self.colour_weight += weight;
            }
        }
        self.samples += frame.red.len() as u64;
        self.frames += 1;
    }

    /// The measurement of everything added so far.
    pub fn signature(&self) -> ColorSignature {
        let samples = self.samples.max(1) as f64;
        let exposure = self.luma / samples;
        let mean_rgb = [
            self.channel[0] / samples,
            self.channel[1] / samples,
            self.channel[2] / samples,
        ];
        let variance = (self.luma_square / samples - exposure * exposure).max(0.0);
        // A picture with no light in it carries no cast to correct, so the
        // white balance of a black picture reads as neutral.
        let level = if exposure > 1e-9 { exposure } else { 1.0 };
        let white_balance = [
            mean_rgb[0] / level,
            mean_rgb[1] / level,
            mean_rgb[2] / level,
        ];
        let mut distribution = vec![0.0; self.bins];
        if self.colour_weight > 0.0 {
            for (slot, value) in distribution.iter_mut().zip(self.histogram.iter()) {
                *slot = value / self.colour_weight;
            }
        }
        ColorSignature {
            exposure,
            white_balance,
            contrast: variance.sqrt(),
            saturation: self.saturation / samples,
            distribution,
            mean_rgb,
            frames: self.frames,
        }
    }
}

// ---------------------------------------------------------------------------
// The grading a match solves
// ---------------------------------------------------------------------------

/// The grading that carries a target onto a reference.
///
/// The parameters are the neutral picture's own values when they are set to
/// their neutral reading: a gain of one, an exponent of one, a lift of
/// nothing, a saturation of one and a hue turn of nothing leave the picture
/// exactly as it was.
#[derive(Clone, Debug, PartialEq)]
pub struct MatchParameters {
    /// The factor each channel is scaled by.
    pub gain: [f64; 3],
    /// The power each channel's midtones are raised to.
    pub exponent: [f64; 3],
    /// The amount each channel's black point moves by.
    pub lift: [f64; 3],
    /// The mid grey the exponents turn around.
    pub pivot: f64,
    /// The factor the saturation is scaled by.
    pub saturation: f64,
    /// The turn applied to the hue, in degrees.
    pub hue_turn: f64,
    /// The factor the saturation is scaled by inside each hue band.
    pub band_saturation: Vec<f64>,
    /// The factor the luminance is scaled by inside each hue band.
    pub band_luminance: Vec<f64>,
}

impl MatchParameters {
    /// The grading that leaves the picture alone.
    pub fn neutral(bins: usize) -> MatchParameters {
        MatchParameters {
            gain: [1.0; 3],
            exponent: [1.0; 3],
            lift: [0.0; 3],
            pivot: color_scopes::MID_GREY,
            saturation: 1.0,
            hue_turn: 0.0,
            band_saturation: vec![1.0; bins],
            band_luminance: vec![1.0; bins],
        }
    }

    /// The grading that carries the picture part of the way toward a solved
    /// grading.
    ///
    /// The strength is the share of the correction the picture takes. A
    /// strength of nothing leaves the picture alone and a strength of
    /// everything takes the whole correction. The factors that scale the
    /// picture are blended in the logarithmic scale, because a factor of two
    /// and a factor of half are the same distance apart.
    pub fn blended(neutral: &MatchParameters, solved: &MatchParameters, strength: f64) -> MatchParameters {
        let share = strength.clamp(0.0, 1.0);
        let geometric = |solved: f64| solved.max(1e-6).powf(share);
        let mut band_saturation = Vec::with_capacity(solved.band_saturation.len());
        for (index, factor) in solved.band_saturation.iter().enumerate() {
            let base = neutral
                .band_saturation
                .get(index)
                .copied()
                .unwrap_or(1.0);
            band_saturation.push(base.powf(1.0 - share) * factor.max(1e-6).powf(share));
        }
        let mut band_luminance = Vec::with_capacity(solved.band_luminance.len());
        for (index, factor) in solved.band_luminance.iter().enumerate() {
            let base = neutral.band_luminance.get(index).copied().unwrap_or(1.0);
            band_luminance.push(base.powf(1.0 - share) * factor.max(1e-6).powf(share));
        }
        MatchParameters {
            gain: [
                geometric(solved.gain[0]),
                geometric(solved.gain[1]),
                geometric(solved.gain[2]),
            ],
            exponent: [
                geometric(solved.exponent[0]),
                geometric(solved.exponent[1]),
                geometric(solved.exponent[2]),
            ],
            lift: [
                neutral.lift[0] + (solved.lift[0] - neutral.lift[0]) * share,
                neutral.lift[1] + (solved.lift[1] - neutral.lift[1]) * share,
                neutral.lift[2] + (solved.lift[2] - neutral.lift[2]) * share,
            ],
            pivot: solved.pivot,
            saturation: geometric(solved.saturation),
            hue_turn: neutral.hue_turn + (solved.hue_turn - neutral.hue_turn) * share,
            band_saturation,
            band_luminance,
        }
    }

    /// The grading as the colour pipeline's own pipeline.
    ///
    /// The wheels carry the exposure, the white balance and the contrast.
    /// The keys carry the saturation and the colour distribution: one key per
    /// hue band holds the colours of that band, and a key that holds every
    /// colour carries the turn the hue is given. The keys are applied in
    /// order, so the band keys read the picture before the turn is applied
    /// and the turn lands on the bands the picture was already in.
    pub fn to_pipeline(&self) -> GradingPipeline {
        let mut keys = Vec::new();
        let bins = self.band_saturation.len();
        if bins > 0 {
            let step = 360.0 / bins as f64;
            for band in 0..bins {
                let saturation = self.band_saturation[band];
                let luminance = self
                    .band_luminance
                    .get(band)
                    .copied()
                    .unwrap_or(1.0);
                if (saturation - 1.0).abs() < 1e-9 && (luminance - 1.0).abs() < 1e-9 {
                    continue;
                }
                let centre = band as f64 * step;
                keys.push(Key {
                    range: HslRange {
                        hue_low: centre - step * 0.5,
                        hue_high: centre + step * 0.5,
                        hue_softness: step * 0.5,
                        saturation_low: 0.0,
                        saturation_high: 1.0,
                        saturation_softness: 0.0,
                        luminance_low: 0.0,
                        luminance_high: 1.0,
                        luminance_softness: 0.0,
                    },
                    correction: KeyCorrection {
                        hue_turn: 0.0,
                        saturation,
                        luminance,
                    },
                });
            }
        }
        if (self.saturation - 1.0).abs() > 1e-9 || self.hue_turn.abs() > 1e-9 {
            keys.push(Key {
                range: HslRange::everything(),
                correction: KeyCorrection {
                    hue_turn: self.hue_turn,
                    saturation: self.saturation,
                    luminance: 1.0,
                },
            });
        }
        GradingPipeline {
            grade: Grade {
                lift: Wheel::new(self.lift[0], self.lift[1], self.lift[2]),
                gamma: Wheel::new(
                    self.exponent[0] - 1.0,
                    self.exponent[1] - 1.0,
                    self.exponent[2] - 1.0,
                ),
                gain: Wheel::new(self.gain[0] - 1.0, self.gain[1] - 1.0, self.gain[2] - 1.0),
                pivot: self.pivot,
            },
            tone: ToneMaps::neutral(),
            keys: Keyer::new(keys),
            table: None,
        }
    }

    /// The grading as the colour operation's own request fields.
    pub fn to_json(&self) -> Value {
        let keys = self
            .to_pipeline()
            .keys
            .keys
            .iter()
            .map(|key| {
                json!({
                    "hue_low": key.range.hue_low,
                    "hue_high": key.range.hue_high,
                    "hue_softness": key.range.hue_softness,
                    "saturation_low": key.range.saturation_low,
                    "saturation_high": key.range.saturation_high,
                    "saturation_softness": key.range.saturation_softness,
                    "luminance_low": key.range.luminance_low,
                    "luminance_high": key.range.luminance_high,
                    "luminance_softness": key.range.luminance_softness,
                    "hue_turn": key.correction.hue_turn,
                    "saturation": key.correction.saturation,
                    "luminance": key.correction.luminance,
                })
            })
            .collect::<Vec<Value>>();
        json!({
            "shadow_red": self.lift[0],
            "shadow_green": self.lift[1],
            "shadow_blue": self.lift[2],
            "midtone_red": self.exponent[0] - 1.0,
            "midtone_green": self.exponent[1] - 1.0,
            "midtone_blue": self.exponent[2] - 1.0,
            "highlight_red": self.gain[0] - 1.0,
            "highlight_green": self.gain[1] - 1.0,
            "highlight_blue": self.gain[2] - 1.0,
            "pivot": self.pivot,
            "keys": keys,
        })
    }

    /// The grading as JSON, in the form the operation reports it.
    pub fn to_report(&self) -> Value {
        json!({
            "gain": {
                "red": self.gain[0],
                "green": self.gain[1],
                "blue": self.gain[2],
            },
            "exponent": {
                "red": self.exponent[0],
                "green": self.exponent[1],
                "blue": self.exponent[2],
            },
            "lift": {
                "red": self.lift[0],
                "green": self.lift[1],
                "blue": self.lift[2],
            },
            "pivot": self.pivot,
            "saturation": self.saturation,
            "hue_turn": self.hue_turn,
            "band_saturation": self.band_saturation,
            "band_luminance": self.band_luminance,
        })
    }
}

// ---------------------------------------------------------------------------
// The options a request carries
// ---------------------------------------------------------------------------

/// The options a match is solved under.
#[derive(Clone, Debug)]
pub struct MatchOptions {
    /// The attributes the match carries.
    pub attributes: Vec<String>,
    /// The share of the correction the picture takes.
    pub strength: f64,
    /// The way the sequence of shots is held to one look.
    pub consistency: String,
    /// The number of shots the smoothing window reaches across.
    pub consistency_window: usize,
    /// The number of hue bands the colour distribution is measured in.
    pub bins: usize,
    /// The number of frames a clip is measured over.
    pub analysis_frames: usize,
    /// The number of solver passes the match takes.
    pub iterations: usize,
    /// The number of workers the picture is worked on.
    pub workers: usize,
}

impl MatchOptions {
    /// Whether the match carries an attribute.
    pub fn carries(&self, attribute: &str) -> bool {
        self.attributes.iter().any(|name| name == attribute)
    }
}

/// How far a corrected target still sits from the reference.
#[derive(Clone, Debug, PartialEq)]
pub struct Residual {
    /// The share of the exposure the corrected target is still away by.
    pub exposure: f64,
    /// The share of the white balance the corrected target is still away by.
    pub white_balance: [f64; 3],
    /// The share of the contrast the corrected target is still away by.
    pub contrast: f64,
    /// The share of the saturation the corrected target is still away by.
    pub saturation: f64,
    /// The distance between the colour distributions of the corrected target
    /// and the reference.
    pub distribution: f64,
}

impl Residual {
    /// The distance between a corrected target and the reference.
    pub fn between(reference: &ColorSignature, corrected: &ColorSignature) -> Residual {
        Residual {
            exposure: relative(reference.exposure, corrected.exposure),
            white_balance: [
                relative(reference.white_balance[0], corrected.white_balance[0]),
                relative(reference.white_balance[1], corrected.white_balance[1]),
                relative(reference.white_balance[2], corrected.white_balance[2]),
            ],
            contrast: relative(reference.contrast, corrected.contrast),
            saturation: relative(reference.saturation, corrected.saturation),
            distribution: distribution_distance(&reference.distribution, &corrected.distribution),
        }
    }

    /// The distance as JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "exposure": self.exposure,
            "white_balance": {
                "red": self.white_balance[0],
                "green": self.white_balance[1],
                "blue": self.white_balance[2],
            },
            "contrast": self.contrast,
            "saturation": self.saturation,
            "distribution": self.distribution,
        })
    }
}

/// The share one measurement is away from another.
fn relative(reference: f64, corrected: f64) -> f64 {
    let scale = reference.abs().max(corrected.abs());
    if scale <= 1e-9 {
        return 0.0;
    }
    ((corrected - reference) / scale).abs()
}

/// The distance between two colour distributions.
///
/// The distance is the share of the colour the two distributions do not
/// share, so zero means the distributions are the same and one means they
/// share nothing at all.
fn distribution_distance(reference: &[f64], corrected: &[f64]) -> f64 {
    let bins = reference.len().min(corrected.len());
    if bins == 0 {
        return 0.0;
    }
    let mut total = 0.0;
    for index in 0..bins {
        total += (reference[index] - corrected[index]).abs();
    }
    0.5 * total
}

// ---------------------------------------------------------------------------
// The solver
// ---------------------------------------------------------------------------

/// The share of a correction one solver pass takes.
const DAMPING: f64 = 0.7;

/// The share of a correction one solver pass takes when it moves the
/// contrast.
const CONTRAST_DAMPING: f64 = 0.6;

/// The smallest gain a solver pass will leave behind.
const MIN_GAIN: f64 = 0.05;

/// The largest gain a solver pass will leave behind.
const MAX_GAIN: f64 = 20.0;

/// The smallest exponent a solver pass will leave behind.
const MIN_EXPONENT: f64 = 0.2;

/// The largest exponent a solver pass will leave behind.
const MAX_EXPONENT: f64 = 5.0;

/// The largest correction a solver pass will make in one go.
const MAX_STEP: f64 = 1.4;

/// The smallest correction a solver pass will make in one go.
const MIN_STEP: f64 = 1.0 / MAX_STEP;

/// A solved match.
#[derive(Clone, Debug)]
pub struct SolvedMatch {
    /// The grading that carries the target onto the reference.
    pub parameters: MatchParameters,
    /// The measurement the target carries once the grading is applied.
    pub corrected: ColorSignature,
}

/// Measures the frames and reads the measurement.
fn measure_frames(frames: &[Frame], bins: usize) -> ColorSignature {
    let mut measurement = Measurement::new(bins);
    for frame in frames {
        measurement.add(frame);
    }
    measurement.signature()
}

/// Measures the frames once the grading has been applied.
fn measure_graded(
    frames: &[Frame],
    parameters: &MatchParameters,
    options: &MatchOptions,
) -> R<ColorSignature> {
    let pipeline = parameters.to_pipeline();
    let mut measurement = Measurement::new(options.bins);
    for frame in frames {
        let graded = pipeline.apply(frame, options.workers)?;
        measurement.add(&graded);
    }
    Ok(measurement.signature())
}

/// Solves the grading that carries a target onto a reference.
///
/// The solver measures the target, applies a candidate grading, measures the
/// result and moves the candidate toward the reference by what the last
/// measurement showed. Every pass therefore reads the picture the pipeline
/// really produces, and the answer is the one the grading reaches rather
/// than the one a formula predicts.
pub fn solve(
    reference: &ColorSignature,
    frames: &[Frame],
    options: &MatchOptions,
) -> R<SolvedMatch> {
    let target = measure_frames(frames, options.bins);
    let mut parameters = MatchParameters::neutral(options.bins);

    // The first candidate comes from the ratios the attributes show.
    if options.carries("exposure") && target.exposure > 1e-9 {
        let scale = (reference.exposure / target.exposure).clamp(MIN_GAIN, MAX_GAIN);
        for slot in parameters.gain.iter_mut() {
            *slot = scale;
        }
    }
    if options.carries("white_balance") {
        for channel in 0..3 {
            if target.white_balance[channel] > 1e-9 {
                let ratio =
                    (reference.white_balance[channel] / target.white_balance[channel]).clamp(MIN_GAIN, MAX_GAIN);
                parameters.gain[channel] *= ratio;
            }
        }
    }
    if options.carries("contrast") && target.contrast > 1e-9 {
        let ratio = (reference.contrast / target.contrast).clamp(MIN_EXPONENT, MAX_EXPONENT);
        for slot in parameters.exponent.iter_mut() {
            *slot = ratio;
        }
    }

    let mut corrected = measure_graded(frames, &parameters, options)?;
    for _ in 0..options.iterations {
        if options.carries("exposure") && corrected.exposure > 1e-9 {
            let scale = (reference.exposure / corrected.exposure)
                .clamp(MIN_STEP, MAX_STEP)
                .powf(DAMPING);
            for slot in parameters.gain.iter_mut() {
                *slot = (*slot * scale).clamp(MIN_GAIN, MAX_GAIN);
            }
        }
        if options.carries("white_balance") {
            for channel in 0..3 {
                if corrected.white_balance[channel] > 1e-9 {
                    let ratio = (reference.white_balance[channel] / corrected.white_balance[channel])
                        .clamp(MIN_STEP, MAX_STEP)
                        .powf(DAMPING);
                    parameters.gain[channel] =
                        (parameters.gain[channel] * ratio).clamp(MIN_GAIN, MAX_GAIN);
                }
            }
        }
        if options.carries("contrast") && corrected.contrast > 1e-9 {
            let ratio = (reference.contrast / corrected.contrast)
                .clamp(MIN_STEP, MAX_STEP)
                .powf(CONTRAST_DAMPING);
            for slot in parameters.exponent.iter_mut() {
                *slot = (*slot * ratio).clamp(MIN_EXPONENT, MAX_EXPONENT);
            }
        }
        if options.carries("saturation") && corrected.saturation > 1e-9 {
            let ratio = (reference.saturation / corrected.saturation)
                .clamp(MIN_STEP, MAX_STEP)
                .powf(DAMPING);
            parameters.saturation = (parameters.saturation * ratio).clamp(0.0, 8.0);
        }
        if options.carries("color_distribution") {
            let (turn, bands) = distribution_correction(&reference.distribution, &corrected.distribution);
            parameters.hue_turn = turn;
            parameters.band_saturation = bands;
            parameters.band_luminance = vec![1.0; options.bins];
        }
    }

    // The last pass measures the candidate it has, so the picture the
    // operation reports is the picture the grading really carries.
    corrected = measure_graded(frames, &parameters, options)?;
    Ok(SolvedMatch {
        parameters,
        corrected,
    })
}

/// The turn and the per-band factors that carry a colour distribution onto
/// the reference's.
///
/// The turn is the rotation of the colour circle that carries the target's
/// colour onto the reference's, found by the strongest agreement between
/// the two distributions. The per-band factors then even out the colour
/// inside each band, and are scaled so that the amount of colour in the
/// picture as a whole is left where it was.
fn distribution_correction(reference: &[f64], target: &[f64]) -> (f64, Vec<f64>) {
    let bins = reference.len().min(target.len());
    if bins == 0 {
        return (0.0, Vec::new());
    }
    let score = |rotation: usize| -> f64 {
        let mut total = 0.0;
        for index in 0..bins {
            let rotated = (index + bins - rotation % bins) % bins;
            total += reference[index] * target[rotated];
        }
        total
    };
    let mut best = 0usize;
    let mut best_score = f64::MIN;
    for rotation in 0..bins {
        let value = score(rotation);
        if value > best_score {
            best_score = value;
            best = rotation;
        }
    }
    // The agreement rises and falls around the best rotation, so the place
    // between two bands that agrees most is read off the curve.
    let before = score((best + bins - 1) % bins);
    let after = score((best + 1) % bins);
    let curve = before - 2.0 * best_score + after;
    let shift = if curve.abs() > 1e-12 {
        (0.5 * (before - after) / curve).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let turn = (best as f64 + shift) * 360.0 / bins as f64;

    let mut bands = vec![1.0; bins];
    for index in 0..bins {
        let landed = (index + best) % bins;
        let have = target[index];
        if have > 1e-9 {
            let want = reference[landed];
            bands[index] = (want / have).sqrt().clamp(0.25, 4.0);
        }
    }
    // The factors are scaled so that they move the colour between the bands
    // without moving the amount of colour in the picture as a whole.
    let mean = bands
        .iter()
        .filter(|factor| **factor > 0.0)
        .map(|factor| factor.ln())
        .sum::<f64>()
        / bands.len().max(1) as f64;
    let scale = mean.exp();
    for factor in bands.iter_mut() {
        *factor = (*factor / scale).clamp(0.25, 4.0);
    }
    (turn, bands)
}

// ---------------------------------------------------------------------------
// The sequence of shots
// ---------------------------------------------------------------------------

/// One shot of the sequence: a target clip and the grading it carries.
struct Shot {
    path: PathBuf,
    frames: Vec<Frame>,
    before: ColorSignature,
    parameters: MatchParameters,
    after: ColorSignature,
}

/// Solves the sequence of shots against the reference.
///
/// The three ways of holding a sequence to one look are:
///
/// - `off` leaves every shot to its own correction.
/// - `sequence` solves one correction over the whole sequence and gives it
///   to every shot, so the sequence reads as one look.
/// - `smoothed` solves every shot on its own and then evens the
///   corrections out along the sequence, so the correction moves from shot
///   to shot without jumping.
fn solve_sequence(
    reference: &ColorSignature,
    shots: &mut [Shot],
    options: &MatchOptions,
) -> R<()> {
    match options.consistency.as_str() {
        "sequence" => {
            let mut pooled = Vec::new();
            for shot in shots.iter() {
                pooled.extend(shot.frames.iter().cloned());
            }
            let solved = solve(reference, &pooled, options)?;
            for shot in shots.iter_mut() {
                shot.parameters = solved.parameters.clone();
                shot.after = measure_graded(&shot.frames, &shot.parameters, options)?;
            }
        }
        "smoothed" => {
            for shot in shots.iter_mut() {
                let solved = solve(reference, &shot.frames, options)?;
                shot.parameters = solved.parameters;
                shot.after = solved.corrected;
            }
            let smoothed = smooth_parameters(shots, options.consistency_window);
            for (shot, parameters) in shots.iter_mut().zip(smoothed.into_iter()) {
                shot.parameters = parameters;
                shot.after = measure_graded(&shot.frames, &shot.parameters, options)?;
            }
        }
        _ => {
            for shot in shots.iter_mut() {
                let solved = solve(reference, &shot.frames, options)?;
                shot.parameters = solved.parameters;
                shot.after = solved.corrected;
            }
        }
    }
    Ok(())
}

/// Evens the corrections of a sequence out along the sequence.
///
/// The corrections of the shots inside the window are averaged together, so
/// the correction a shot carries moves along the sequence the way the shots
/// do rather than jumping from one shot to the next.
fn smooth_parameters(shots: &[Shot], window: usize) -> Vec<MatchParameters> {
    let radius = window.saturating_sub(1) / 2;
    shots
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let mut gain = [0.0f64; 3];
            let mut exponent = [0.0f64; 3];
            let mut lift = [0.0f64; 3];
            let mut saturation = 0.0f64;
            let mut hue_turn = 0.0f64;
            let mut band_saturation = vec![0.0f64; shots[0].parameters.band_saturation.len()];
            let mut band_luminance = vec![0.0f64; shots[0].parameters.band_luminance.len()];
            let mut count = 0usize;
            for offset in -(radius as isize)..=(radius as isize) {
                let at = index as isize + offset;
                if at < 0 || at as usize >= shots.len() {
                    continue;
                }
                let parameters = &shots[at as usize].parameters;
                for channel in 0..3 {
                    gain[channel] += parameters.gain[channel].ln();
                    exponent[channel] += parameters.exponent[channel].ln();
                    lift[channel] += parameters.lift[channel];
                }
                saturation += parameters.saturation.ln();
                hue_turn += parameters.hue_turn;
                for band in 0..band_saturation.len() {
                    band_saturation[band] += parameters
                        .band_saturation
                        .get(band)
                        .copied()
                        .unwrap_or(1.0)
                        .ln();
                    band_luminance[band] += parameters
                        .band_luminance
                        .get(band)
                        .copied()
                        .unwrap_or(1.0)
                        .ln();
                }
                count += 1;
            }
            let count = count.max(1) as f64;
            MatchParameters {
                gain: [
                    (gain[0] / count).exp(),
                    (gain[1] / count).exp(),
                    (gain[2] / count).exp(),
                ],
                exponent: [
                    (exponent[0] / count).exp(),
                    (exponent[1] / count).exp(),
                    (exponent[2] / count).exp(),
                ],
                lift: [lift[0] / count, lift[1] / count, lift[2] / count],
                pivot: shots[index].parameters.pivot,
                saturation: (saturation / count).exp(),
                hue_turn: hue_turn / count,
                band_saturation: band_saturation
                    .iter()
                    .map(|value| (value / count).exp())
                    .collect(),
                band_luminance: band_luminance
                    .iter()
                    .map(|value| (value / count).exp())
                    .collect(),
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------

/// The fields the operation reads for each action.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    Ok(match action {
        "analyze" => &[
            "action",
            "reference",
            "targets",
            "report",
            "match_strength",
            "attributes",
            "consistency",
            "consistency_window",
            "distribution_bins",
            "analysis_frames",
            "iterations",
            "workers",
        ],
        "preview" => &[
            "action",
            "reference",
            "targets",
            "report",
            "match_strength",
            "attributes",
            "consistency",
            "consistency_window",
            "distribution_bins",
            "analysis_frames",
            "iterations",
            "workers",
            "frame",
            "timestamp_ms",
            "timestamp_seconds",
        ],
        "match" => &[
            "action",
            "reference",
            "targets",
            "output",
            "output_dir",
            "report",
            "match_strength",
            "attributes",
            "consistency",
            "consistency_window",
            "distribution_bins",
            "analysis_frames",
            "iterations",
            "workers",
            "alpha",
            "output_depth",
        ],
        "export_lut" => &[
            "action",
            "reference",
            "targets",
            "output",
            "report",
            "match_strength",
            "attributes",
            "consistency",
            "consistency_window",
            "distribution_bins",
            "analysis_frames",
            "iterations",
            "workers",
        ],
        other => {
            return Err(format!(
                "Unknown clip colour match action {other}; the actions are {}",
                ACTIONS.join(", ")
            ))
        }
    })
}

/// Refuses a request the operation cannot answer.
pub fn validate_request(input: &Value) -> R<String> {
    let object = input
        .as_object()
        .ok_or("The clip colour match request must be an object")?;
    let action = match input.get("action") {
        // A request that names no action reads nothing, so the keys outside
        // the whole operation are refused before the missing action is
        // reported.
        None => {
            let allowed = all_fields();
            refuse_unknown(object, &allowed, "no action reads")?;
            return Err("The clip colour match request carries no action".into());
        }
        Some(Value::String(text)) => text.clone(),
        Some(value) => {
            return Err(format!(
                "The clip colour match action must be text, not {value}"
            ))
        }
    };
    if !ACTIONS.contains(&action.as_str()) {
        return Err(format!(
            "Unknown clip colour match action {action}; the actions are {}",
            ACTIONS.join(", ")
        ));
    }
    let allowed = allowed_fields_for_action(&action)?;
    refuse_unknown(object, allowed, &format!("the {action} action does not read"))?;
    Ok(action)
}

/// Refuses the keys the operation does not read.
fn refuse_unknown(object: &Map<String, Value>, allowed: &[&str], refusal: &str) -> R<()> {
    let mut unknown = object
        .keys()
        .map(String::as_str)
        .filter(|key| !allowed.contains(key))
        .collect::<Vec<_>>();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    Err(format!(
        "The clip colour match request carries {}, which {refusal}. It reads {}.",
        unknown.join(", "),
        allowed.join(", ")
    ))
}

/// The fields the operation reads across every action.
fn all_fields() -> Vec<&'static str> {
    let mut fields = Vec::new();
    for action in ACTIONS {
        let allowed = allowed_fields_for_action(action)
            .expect("every clip colour match action names its own fields");
        for field in allowed {
            if !fields.contains(field) {
                fields.push(field);
            }
        }
    }
    fields.sort_unstable();
    fields
}

/// The fields a saved default may carry: the runtime controls only.
const DEFAULT_FIELDS: [&str; 8] = [
    "match_strength",
    "attributes",
    "consistency",
    "consistency_window",
    "distribution_bins",
    "analysis_frames",
    "iterations",
    "workers",
];

/// The fields that name one run and cannot be saved as a default.
const REQUEST_ONLY_DEFAULT_FIELDS: [&str; 9] = [
    "action",
    "reference",
    "targets",
    "output",
    "output_dir",
    "report",
    "frame",
    "timestamp_ms",
    "timestamp_seconds",
];

/// Validates saved `clip_color_match` defaults before writing or loading
/// `studio.json`, rejecting unknown, request-only, null, blank, wrong-type and
/// out-of-range fields.
pub fn validate_defaults(input: &Value) -> R<()> {
    let map = input
        .as_object()
        .ok_or("The saved defaults are not a JSON object")?;
    for field in REQUEST_ONLY_DEFAULT_FIELDS {
        if map.contains_key(field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    let mut unknown = map
        .keys()
        .map(String::as_str)
        .filter(|key| !DEFAULT_FIELDS.contains(key))
        .collect::<Vec<_>>();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        return Err(format!(
            "The saved defaults carry {}, which the clip colour match operation does not read. \
             It reads {}.",
            unknown.join(", "),
            DEFAULT_FIELDS.join(", ")
        ));
    }
    let _ = options_of(input)?;
    Ok(())
}

/// The options a request asks for.
fn options_of(input: &Value) -> R<MatchOptions> {
    let requested = match input.get("attributes") {
        None => ATTRIBUTES.iter().map(|name| name.to_string()).collect(),
        Some(Value::Array(rows)) => {
            let mut names = Vec::with_capacity(rows.len());
            for row in rows.iter() {
                let name = row
                    .as_str()
                    .ok_or("Every attribute must be text")?;
                names.push(name.to_string());
            }
            names
        }
        // The live configuration panel carries the attributes as one comma
        // separated line, so a request may name them either way.
        Some(Value::String(text)) => text
            .split(',')
            .map(|part| part.trim().to_string())
            .filter(|part| !part.is_empty())
            .collect(),
        Some(value) => {
            return Err(format!(
                "attributes carries {value}, which is not a list of attribute names"
            ))
        }
    };
    let mut attributes = Vec::with_capacity(requested.len());
    for name in requested {
        if !ATTRIBUTES.contains(&name.as_str()) {
            return Err(format!(
                "Unknown attribute {name}; the attributes are {}",
                ATTRIBUTES.join(", ")
            ));
        }
        if !attributes.iter().any(|held: &String| held == &name) {
            attributes.push(name);
        }
    }
    if attributes.is_empty() {
        return Err("The request names no attribute to match".into());
    }
    let strength = match color_scopes::number_of(input, "match_strength")? {
        None => DEFAULT_MATCH_STRENGTH,
        Some(value) => value,
    };
    if !(0.0..=1.0).contains(&strength) {
        return Err(format!(
            "match_strength carries {strength}, which is outside the range from nothing to \
             everything"
        ));
    }
    let consistency = match input.get("consistency") {
        None => "sequence".to_string(),
        Some(Value::String(text)) => {
            if !CONSISTENCY_MODES.contains(&text.as_str()) {
                return Err(format!(
                    "Unknown consistency {text}; the ways are {}",
                    CONSISTENCY_MODES.join(", ")
                ));
            }
            text.clone()
        }
        Some(value) => {
            return Err(format!(
                "consistency carries {value}, which is not one of {}",
                CONSISTENCY_MODES.join(", ")
            ))
        }
    };
    let consistency_window = match color_scopes::count_of(input, "consistency_window")? {
        None => DEFAULT_CONSISTENCY_WINDOW,
        Some(value) => value,
    };
    if consistency_window == 0 {
        return Err("consistency_window carries nothing, which reaches across no shot".into());
    }
    let bins = match color_scopes::count_of(input, "distribution_bins")? {
        None => DEFAULT_DISTRIBUTION_BINS,
        Some(value) => value,
    };
    if !(2..=MAX_DISTRIBUTION_BINS).contains(&bins) {
        return Err(format!(
            "distribution_bins carries {bins}, which is outside the range from two to \
             {MAX_DISTRIBUTION_BINS}"
        ));
    }
    let analysis_frames = match color_scopes::count_of(input, "analysis_frames")? {
        None => DEFAULT_ANALYSIS_FRAMES,
        Some(value) => value,
    };
    if analysis_frames == 0 {
        return Err("analysis_frames carries nothing, which measures no frame".into());
    }
    if analysis_frames > MAX_ANALYSIS_FRAMES {
        return Err(format!(
            "analysis_frames carries {analysis_frames}, which is more than the \
             {MAX_ANALYSIS_FRAMES} frames a clip may be measured over"
        ));
    }
    let iterations = match color_scopes::count_of(input, "iterations")? {
        None => DEFAULT_ITERATIONS,
        Some(value) => value,
    };
    if iterations == 0 {
        return Err("iterations carries nothing, which solves no match".into());
    }
    if iterations > MAX_ITERATIONS {
        return Err(format!(
            "iterations carries {iterations}, which is more than the {MAX_ITERATIONS} passes a \
             match may take"
        ));
    }
    let workers = match color_scopes::count_of(input, "workers")? {
        None => 0,
        Some(value) => value,
    };
    Ok(MatchOptions {
        attributes,
        strength,
        consistency,
        consistency_window,
        bins,
        analysis_frames,
        iterations,
        workers: color_scopes::worker_count(workers),
    })
}

/// The paths a request names for the targets.
fn targets_of(input: &Value) -> R<Vec<PathBuf>> {
    let mut targets = Vec::new();
    if let Some(value) = input.get("targets") {
        let rows = value
            .as_array()
            .ok_or("targets carries a value that is not a list of paths")?;
        for row in rows.iter() {
            // The operations panel edits a target list, so a row may arrive as
            // one path written as text or as one row holding that path.
            let text = match row {
                Value::String(text) => text.as_str(),
                Value::Object(fields) => fields
                    .get("path")
                    .and_then(Value::as_str)
                    .ok_or("Every target must name a path")?,
                _ => return Err("Every target must be a path written as text".into()),
            };
            if text.trim().is_empty() {
                return Err("A target carries empty text".into());
            }
            targets.push(PathBuf::from(text));
        }
    }
    if targets.is_empty() {
        if let Some(path) = color_scopes::path_of(input, "target")? {
            targets.push(path);
        }
    }
    if targets.is_empty() {
        return Err("The clip colour match request names no target to match".into());
    }
    Ok(targets)
}

/// The frame or timestamp a request selects.
fn selection_of(input: &Value) -> R<VideoSelection> {
    let frame = color_scopes::count_of(input, "frame")?;
    let timestamp_ms = color_scopes::count_of(input, "timestamp_ms")?;
    let timestamp_seconds = color_scopes::number_of(input, "timestamp_seconds")?;
    match (frame, timestamp_ms, timestamp_seconds) {
        (Some(_), Some(_), _) => Err("The request selects a frame and a timestamp at once".into()),
        (Some(_), None, Some(_)) => {
            Err("The request selects a frame and a timestamp at once".into())
        }
        (None, Some(_), Some(_)) => {
            Err("The request selects a timestamp in milliseconds and in seconds at once".into())
        }
        (Some(frame), None, None) => Ok(VideoSelection::Frame(frame)),
        (None, Some(milliseconds), None) => Ok(VideoSelection::TimestampNs(
            u64::try_from(milliseconds)
                .ok()
                .and_then(|value| value.checked_mul(1_000_000))
                .ok_or("timestamp_ms carries a time the container cannot hold")?,
        )),
        (None, None, Some(seconds)) => {
            if seconds < 0.0 {
                return Err(format!("timestamp_seconds carries {seconds}, which is negative"));
            }
            Ok(VideoSelection::TimestampNs(
                (seconds * 1_000_000_000.0) as u64,
            ))
        }
        (None, None, None) => Ok(VideoSelection::Default),
    }
}

/// Reads the frames a clip is measured over.
///
/// The frames are spread across the clip, so a clip whose colour changes
/// over its length is measured over the length rather than at its head
/// alone. A still picture carries one frame and is measured over it.
fn sample_frames(path: &Path, count: usize, preserve: bool) -> R<Vec<Frame>> {
    let first = color_scopes::read_source(path, VideoSelection::Default, preserve)?;
    let total = first.total_frames.max(1);
    let mut frames = vec![first.frame];
    if count > 1 && total > 1 {
        for index in 1..count {
            let at = index * (total - 1) / (count - 1);
            let decoded = color_scopes::read_source(path, VideoSelection::Frame(at), preserve)?;
            frames.push(decoded.frame);
        }
    }
    Ok(frames)
}

/// Reads the frame a request selects out of a clip.
fn selected_frame(path: &Path, selection: VideoSelection, preserve: bool) -> R<Frame> {
    Ok(color_scopes::read_source(path, selection, preserve)?.frame)
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Runs the operation.
pub fn operation(input: &Value) -> R<Value> {
    let action = validate_request(input)?;
    let options = options_of(input)?;
    let reference_path = color_scopes::required_path(input, "reference")?;
    let targets = targets_of(input)?;
    let preserve = match input.get("alpha") {
        None => false,
        Some(Value::String(mode)) if mode == "black" => false,
        Some(Value::String(mode)) if mode == "preserve" => true,
        Some(value) => {
            return Err(format!(
                "alpha carries {value}, which is not black or preserve"
            ))
        }
    };
    let report = color_scopes::write_path_of(input, "report")?;
    if let Some(path) = &report {
        color_scopes::validate_report_output_path(path)?;
        color_scopes::refuse_existing_destination(path, "report")?;
    }

    let reference_frames =
        sample_frames(&reference_path, options.analysis_frames, preserve)?;
    let reference = measure_frames(&reference_frames, options.bins);

    let mut shots = Vec::with_capacity(targets.len());
    for target in targets.iter() {
        let frames = sample_frames(target, options.analysis_frames, preserve)?;
        let before = measure_frames(&frames, options.bins);
        shots.push(Shot {
            path: target.clone(),
            frames,
            parameters: MatchParameters::neutral(options.bins),
            after: before.clone(),
            before,
        });
    }

    solve_sequence(&reference, &mut shots, &options)?;

    // The strength is the share of the correction the picture takes, so it
    // is applied once the whole correction is known.
    let neutral = MatchParameters::neutral(options.bins);
    if options.strength < 1.0 {
        for shot in shots.iter_mut() {
            shot.parameters =
                MatchParameters::blended(&neutral, &shot.parameters, options.strength);
            shot.after = measure_graded(&shot.frames, &shot.parameters, &options)?;
        }
    }

    match action.as_str() {
        "analyze" => publish(
            analysis_result(&action, &options, &reference_path, &reference, &shots),
            report,
        ),
        "preview" => publish(
            preview_result(input, &action, &options, &reference_path, &reference, &shots)?,
            report,
        ),
        "match" => {
            let outputs = match_targets(input, &options, &shots)?;
            let mut result = analysis_result(&action, &options, &reference_path, &reference, &shots);
            result["outputs"] = json!(outputs);
            publish(result, report)
        }
        "export_lut" => {
            let output = color_scopes::required_write_path(input, "output")?;
            color_scopes::validate_cube_output_path(&output)?;
            color_scopes::refuse_existing_destination(&output, "output")?;
            let grading = shots
                .first()
                .map(|shot| shot.parameters.to_json())
                .unwrap_or_else(|| Value::Object(Map::new()));
            let mut request = grading.as_object().cloned().unwrap_or_default();
            request.insert("action".into(), json!("export_lut"));
            request.insert("output".into(), json!(output));
            request.insert("workers".into(), json!(options.workers));
            let graded = color_scopes::operation(&Value::Object(request))?;
            let mut result =
                analysis_result(&action, &options, &reference_path, &reference, &shots);
            result["lut"] = graded.get("output").cloned().unwrap_or(json!(output));
            publish(result, report)
        }
        other => Err(format!("Unknown clip colour match action {other}")),
    }
}

/// The measurements and the grading a match solved, as JSON.
fn analysis_result(
    action: &str,
    options: &MatchOptions,
    reference_path: &Path,
    reference: &ColorSignature,
    shots: &[Shot],
) -> Value {
    let mut entries = Vec::with_capacity(shots.len());
    for shot in shots.iter() {
        let residual = Residual::between(reference, &shot.after);
        entries.push(json!({
            "target": shot.path,
            "before": shot.before.to_json(),
            "after": shot.after.to_json(),
            "grading": shot.parameters.to_report(),
            "residual": residual.to_json(),
        }));
    }
    json!({
        "action": action,
        "operation": OPERATION,
        "reference": {
            "path": reference_path,
            "signature": reference.to_json(),
        },
        "attributes": options.attributes,
        "match_strength": options.strength,
        "consistency": options.consistency,
        "consistency_window": options.consistency_window,
        "distribution_bins": options.bins,
        "analysis_frames": options.analysis_frames,
        "iterations": options.iterations,
        "shots": entries,
        "workers": options.workers,
    })
}

/// The measurement of the frame a request selects, before and after the
/// match.
fn preview_result(
    input: &Value,
    action: &str,
    options: &MatchOptions,
    reference_path: &Path,
    reference: &ColorSignature,
    shots: &[Shot],
) -> R<Value> {
    let selection = selection_of(input)?;
    let mut entries = Vec::with_capacity(shots.len());
    for shot in shots.iter() {
        let frame = selected_frame(&shot.path, selection, false)?;
        let before = measure_frames(&[frame.clone()], options.bins);
        let pipeline = shot.parameters.to_pipeline();
        let graded = pipeline.apply(&frame, options.workers)?;
        let after = measure_frames(&[graded], options.bins);
        entries.push(json!({
            "target": shot.path,
            "before": before.to_json(),
            "after": after.to_json(),
            "residual": Residual::between(reference, &after).to_json(),
        }));
    }
    let mut result = analysis_result(action, options, reference_path, reference, shots);
    result["preview"] = json!(entries);
    Ok(result)
}

/// The output path a matched clip is written to.
fn output_for(input: &Value, options: &MatchOptions, shots: &[Shot]) -> R<Vec<(PathBuf, PathBuf)>> {
    let directory = color_scopes::write_path_of(input, "output_dir")?;
    let output = color_scopes::write_path_of(input, "output")?;
    if directory.is_some() && output.is_some() {
        return Err("The request names both an output and an output directory".into());
    }
    let mut written = Vec::with_capacity(shots.len());
    for shot in shots.iter() {
        let path = match (&directory, &output) {
            (Some(directory), _) => directory.join(output_name(shot)),
            (None, Some(output)) if shots.len() == 1 => output.clone(),
            (None, Some(output)) => output.join(output_name(shot)),
            (None, None) => {
                return Err(
                    "The clip colour match request names no output to write the match to".into()
                )
            }
        };
        written.push((shot.path.clone(), path));
    }
    let _ = options;
    Ok(written)
}

/// The name a matched clip carries inside an output directory.
fn output_name(shot: &Shot) -> String {
    let stem = shot
        .path
        .file_stem()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "clip".to_string());
    let extension = shot
        .path
        .extension()
        .map(|name| name.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    // A movie is written as a movie, and everything else as a picture of
    // the frame the colour operation grades.
    if ["mov", "mp4", "m4v", "qt"].contains(&extension.as_str()) {
        format!("{stem}.matched.mov")
    } else {
        format!("{stem}.matched.png")
    }
}

/// Writes the matched clips through the colour operation.
fn match_targets(
    input: &Value,
    options: &MatchOptions,
    shots: &[Shot],
) -> R<Vec<Value>> {
    let written = output_for(input, options, shots)?;
    let mut results = Vec::with_capacity(written.len());
    for (shot, (source, output)) in shots.iter().zip(written.iter()) {
        let request = shot.parameters.to_json();
        let object = request.as_object().cloned().unwrap_or_default();
        let mut request = object;
        request.insert("action".into(), json!("grade"));
        request.insert("source".into(), json!(source));
        request.insert("output".into(), json!(output));
        request.insert("workers".into(), json!(options.workers));
        if let Some(alpha) = input.get("alpha") {
            request.insert("alpha".into(), alpha.clone());
        }
        if let Some(depth) = input.get("output_depth") {
            request.insert("output_depth".into(), depth.clone());
        }
        let graded = color_scopes::operation(&Value::Object(request))?;
        results.push(json!({
            "target": source,
            "output": output,
            "output_format": graded.get("output_format").cloned().unwrap_or(Value::Null),
            "frames": graded.get("frames").cloned().unwrap_or(Value::Null),
        }));
    }
    Ok(results)
}

/// Writes the report, when the request names one.
fn publish(result: Value, report: Option<PathBuf>) -> R<Value> {
    let Some(path) = report else {
        return Ok(result);
    };
    let mut result = result;
    result["report"] = json!(path);
    let written = result.clone();
    let stage = color_scopes::Staged::new(&path, "report", |file| {
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, &written).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())
    })?;
    stage.publish()?;
    Ok(result)
}
