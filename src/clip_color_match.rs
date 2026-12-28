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
    mean_luma: f64,
    luma_deviation: f64,
    channel: [f64; 3],
    saturation: f64,
    histogram: Vec<f64>,
    colour_weight: f64,
}

impl Measurement {
    /// A measurement over an empty set of frames.
    fn new(bins: usize) -> R<Measurement> {
        let mut histogram = Vec::new();
        histogram
            .try_reserve_exact(bins)
            .map_err(|e| format!("Cannot allocate distribution_bins: {e}"))?;
        histogram.resize(bins, 0.0);
        Ok(Measurement {
            bins,
            frames: 0,
            samples: 0,
            luma: 0.0,
            mean_luma: 0.0,
            luma_deviation: 0.0,
            channel: [0.0; 3],
            saturation: 0.0,
            histogram,
            colour_weight: 0.0,
        })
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
            // Online variance remains stable for flat and nearly flat clips.
            self.samples += 1;
            let delta = luma - self.mean_luma;
            self.mean_luma += delta / self.samples as f64;
            self.luma_deviation += delta * (luma - self.mean_luma);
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
        self.frames += 1;
    }

    /// The measurement of everything added so far.
    fn signature(self) -> ColorSignature {
        let samples = self.samples.max(1) as f64;
        let exposure = self.luma / samples;
        let mean_rgb = [
            self.channel[0] / samples,
            self.channel[1] / samples,
            self.channel[2] / samples,
        ];
        let variance = (self.luma_deviation / samples).max(0.0);
        // A picture with no light in it carries no cast to correct, so the
        // white balance of a black picture reads as neutral.
        let level = if exposure > 0.0 { exposure } else { 1.0 };
        let white_balance = [
            mean_rgb[0] / level,
            mean_rgb[1] / level,
            mean_rgb[2] / level,
        ];
        let mut distribution = self.histogram;
        if self.colour_weight > 0.0 {
            for weight in &mut distribution {
                *weight /= self.colour_weight;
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
    pub fn blended(
        neutral: &MatchParameters,
        solved: &MatchParameters,
        strength: f64,
    ) -> MatchParameters {
        let share = strength.clamp(0.0, 1.0);
        let geometric = |solved: f64| solved.powf(share);
        let mut band_saturation = Vec::with_capacity(solved.band_saturation.len());
        for (index, factor) in solved.band_saturation.iter().enumerate() {
            let base = neutral.band_saturation.get(index).copied().unwrap_or(1.0);
            band_saturation.push(base.powf(1.0 - share) * factor.powf(share));
        }
        let mut band_luminance = Vec::with_capacity(solved.band_luminance.len());
        for (index, factor) in solved.band_luminance.iter().enumerate() {
            let base = neutral.band_luminance.get(index).copied().unwrap_or(1.0);
            band_luminance.push(base.powf(1.0 - share) * factor.powf(share));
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
                let luminance = self.band_luminance.get(band).copied().unwrap_or(1.0);
                if saturation == 1.0 && luminance == 1.0 {
                    continue;
                }
                let centre = (band as f64 + 0.5) * step;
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
        if self.saturation != 1.0 || self.hue_turn != 0.0 {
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
    /// Fraction of the measured log correction taken on each pass.
    pub damping: f64,
    pub contrast_damping: f64,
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
    if scale == 0.0 {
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

/// A solved match.
#[derive(Clone, Debug)]
pub struct SolvedMatch {
    /// The grading that carries the target onto the reference.
    pub parameters: MatchParameters,
    /// The measurement the target carries once the grading is applied.
    pub corrected: ColorSignature,
}

/// Measures the frames and reads the measurement.
fn measure_frames<'a>(
    frames: impl IntoIterator<Item = &'a Frame>,
    bins: usize,
) -> R<ColorSignature> {
    let mut measurement = Measurement::new(bins)?;
    for frame in frames {
        measurement.add(frame);
    }
    Ok(measurement.signature())
}

/// Measures the frames once the grading has been applied.
fn measure_graded<'a>(
    frames: impl IntoIterator<Item = &'a Frame>,
    parameters: &MatchParameters,
    options: &MatchOptions,
) -> R<ColorSignature> {
    let pipeline = parameters.to_pipeline();
    let mut measurement = Measurement::new(options.bins)?;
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
fn solve<'a>(
    reference: &ColorSignature,
    frames: impl IntoIterator<Item = &'a Frame> + Clone,
    options: &MatchOptions,
) -> R<SolvedMatch> {
    let target = measure_frames(frames.clone(), options.bins)?;
    let mut parameters = MatchParameters::neutral(options.bins);
    let score = |signature: &ColorSignature| {
        let residual = Residual::between(reference, signature);
        options
            .attributes
            .iter()
            .map(|attribute| match attribute.as_str() {
                "exposure" => residual.exposure,
                "white_balance" => residual.white_balance.iter().sum::<f64>() / 3.0,
                "contrast" => residual.contrast,
                "saturation" => residual.saturation,
                "color_distribution" => residual.distribution,
                _ => unreachable!("attributes are validated before solving"),
            })
            .sum::<f64>()
    };
    let mut best_score = score(&target);
    let mut best = SolvedMatch {
        parameters: parameters.clone(),
        corrected: target.clone(),
    };
    if best_score == 0.0 {
        return Ok(best);
    }

    // A ratio is undefined for an absent signal. Zero is valid for a
    // gain or saturation, but the midtone wheel requires a positive power.
    let ratio = |want: f64, have: f64| if have > 0.0 { want / have } else { 1.0 };
    if options.carries("exposure") {
        parameters
            .gain
            .fill(ratio(reference.exposure, target.exposure));
    }
    if options.carries("white_balance") {
        for i in 0..3 {
            parameters.gain[i] *= ratio(reference.white_balance[i], target.white_balance[i]);
        }
    }
    if options.carries("contrast") && reference.contrast > 0.0 {
        parameters
            .exponent
            .fill(ratio(reference.contrast, target.contrast));
    }

    // The initial estimate and each refinement are evaluated on the original
    // frames. Keep the best measured result if gamut clipping causes a later
    // pass to overshoot. No gain or step ceiling is imposed.
    for pass in 0..=options.iterations {
        if !parameters
            .gain
            .iter()
            .chain(&parameters.exponent)
            .chain(&parameters.band_saturation)
            .chain([&parameters.saturation])
            .all(|n| n.is_finite())
            || parameters.exponent.iter().any(|n| 1.0 + (n - 1.0) <= 0.0)
        {
            // This candidate is outside the representable wheel domain.
            break;
        }
        let corrected = measure_graded(frames.clone(), &parameters, options)?;
        let error = score(&corrected);
        if error < best_score {
            best_score = error;
            best = SolvedMatch {
                parameters: parameters.clone(),
                corrected: corrected.clone(),
            };
        }
        if best_score == 0.0 || pass == options.iterations {
            break;
        }
        let previous = parameters.clone();
        let step = |want, have| ratio(want, have).powf(options.damping);
        if options.carries("exposure") {
            let scale = step(reference.exposure, corrected.exposure);
            for gain in &mut parameters.gain {
                *gain *= scale;
            }
        }
        if options.carries("white_balance") {
            for i in 0..3 {
                parameters.gain[i] *= step(reference.white_balance[i], corrected.white_balance[i]);
            }
        }
        if options.carries("contrast") && reference.contrast > 0.0 {
            let scale =
                ratio(reference.contrast, corrected.contrast).powf(options.contrast_damping);
            for exponent in &mut parameters.exponent {
                *exponent *= scale;
            }
        }
        if options.carries("saturation") {
            parameters.saturation *= step(reference.saturation, corrected.saturation);
        }
        if options.carries("color_distribution") {
            let (turn, bands) =
                distribution_correction(&reference.distribution, &corrected.distribution);
            // Keys operate before the global rotation, whereas the residual
            // is measured after it. Map the correction back to source hues.
            let offset = (parameters.hue_turn.rem_euclid(360.0) * options.bins as f64 / 360.0)
                .round() as usize;
            for (i, factor) in parameters.band_saturation.iter_mut().enumerate() {
                *factor *= bands[(i + offset) % options.bins].powf(options.damping);
            }
            parameters.hue_turn = (parameters.hue_turn + turn + 180.0).rem_euclid(360.0) - 180.0;
        }
        if parameters == previous {
            break;
        }
    }
    Ok(best)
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
    // Sparse histograms need work proportional to populated pairs, not
    // every possible pair of bins in a high-resolution request.
    let populated: Vec<_> = target
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0.0)
        .collect();
    let mut scores = vec![0.0; bins];
    for (i, &weight) in reference.iter().enumerate().filter(|(_, n)| **n > 0.0) {
        for &(j, &amount) in &populated {
            scores[(i + bins - j) % bins] += weight * amount;
        }
    }
    let mut best = 0;
    for i in 1..bins {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    let best_score = scores[best];
    let before = scores[(best + bins - 1) % bins];
    let after = scores[(best + 1) % bins];
    let curve = before - 2.0 * best_score + after;
    let shift = if curve < 0.0 {
        0.5 * (before - after) / curve
    } else {
        0.0
    };
    let turn = (best as f64 + shift) * 360.0 / bins as f64;

    let mut bands = vec![1.0; bins];
    for index in 0..bins {
        let landed = (index + best) % bins;
        let have = target[index];
        if have > 0.0 {
            let want = reference[landed];
            bands[index] = (want / have).sqrt();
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
        *factor /= scale;
    }
    (turn, bands)
}

// ---------------------------------------------------------------------------
// The sequence of shots
// ---------------------------------------------------------------------------

/// One shot of the sequence: a target clip and the grading it carries.
struct Shot {
    path: PathBuf,
    samples: Samples,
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
fn solve_sequence(reference: &ColorSignature, shots: &mut [Shot], options: &MatchOptions) -> R<()> {
    match options.consistency.as_str() {
        "sequence" => {
            let pooled = shots.iter().flat_map(|shot| &shot.samples.frames);
            let solved = solve(reference, pooled, options)?;
            for shot in shots.iter_mut() {
                shot.parameters = solved.parameters.clone();
                shot.after = measure_graded(&shot.samples.frames, &shot.parameters, options)?;
            }
        }
        "smoothed" => {
            for shot in shots.iter_mut() {
                let solved = solve(reference, &shot.samples.frames, options)?;
                shot.parameters = solved.parameters;
                shot.after = solved.corrected;
            }
            let smoothed = smooth_parameters(shots, options.consistency_window);
            for (shot, parameters) in shots.iter_mut().zip(smoothed.into_iter()) {
                shot.parameters = parameters;
                shot.after = measure_graded(&shot.samples.frames, &shot.parameters, options)?;
            }
        }
        _ => {
            for shot in shots.iter_mut() {
                let solved = solve(reference, &shot.samples.frames, options)?;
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
            let (mut hue_x, mut hue_y) = (0.0, 0.0);
            let mut band_saturation = vec![0.0f64; shots[0].parameters.band_saturation.len()];
            let mut band_luminance = vec![0.0f64; shots[0].parameters.band_luminance.len()];
            let mut count = 0usize;
            let start = index.saturating_sub(radius);
            let end = index.saturating_add(window - radius).min(shots.len());
            for shot in &shots[start..end] {
                let parameters = &shot.parameters;
                for channel in 0..3 {
                    gain[channel] += parameters.gain[channel].ln();
                    exponent[channel] += parameters.exponent[channel].ln();
                    lift[channel] += parameters.lift[channel];
                }
                saturation += parameters.saturation.ln();
                let (sin, cos) = parameters.hue_turn.to_radians().sin_cos();
                hue_x += cos;
                hue_y += sin;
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
                hue_turn: hue_y.atan2(hue_x).to_degrees(),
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
            "damping",
            "contrast_damping",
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
            "damping",
            "contrast_damping",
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
            "damping",
            "contrast_damping",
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
            "damping",
            "contrast_damping",
            "workers",
            "lut_edge",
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
    refuse_unknown(
        object,
        allowed,
        &format!("the {action} action does not read"),
    )?;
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
const DEFAULT_FIELDS: [&str; 11] = [
    "damping",
    "contrast_damping",
    "lut_edge",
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
    color_scopes::validate_lut_edge(input)?;
    Ok(())
}

/// The options a request asks for.
fn options_of(input: &Value) -> R<MatchOptions> {
    let requested = match input.get("attributes") {
        None => ATTRIBUTES.iter().map(|name| name.to_string()).collect(),
        Some(Value::Array(rows)) => {
            let mut names = Vec::with_capacity(rows.len());
            for row in rows.iter() {
                let name = row.as_str().ok_or("Every attribute must be text")?;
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
    if bins < 2 {
        return Err("distribution_bins must be at least two".into());
    }
    std::alloc::Layout::array::<f64>(bins)
        .map_err(|_| "distribution_bins exceeds the addressable sample range")?;
    let analysis_frames = match color_scopes::count_of(input, "analysis_frames")? {
        None => DEFAULT_ANALYSIS_FRAMES,
        Some(value) => value,
    };
    if analysis_frames == 0 {
        return Err("analysis_frames carries nothing, which measures no frame".into());
    }
    let iterations = match color_scopes::count_of(input, "iterations")? {
        None => DEFAULT_ITERATIONS,
        Some(value) => value,
    };
    if iterations == 0 {
        return Err("iterations carries nothing, which solves no match".into());
    }
    let damping = |name: &str, default| -> R<f64> {
        let value = color_scopes::number_of(input, name)?.unwrap_or(default);
        if !(value > 0.0 && value <= 1.0) {
            return Err(format!("{name} must be greater than zero and at most one"));
        }
        Ok(value)
    };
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
        damping: damping("damping", DAMPING)?,
        contrast_damping: damping("contrast_damping", CONTRAST_DAMPING)?,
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
                Value::Object(fields) => {
                    refuse_unknown(fields, &["path"], "a target row does not read")?;
                    fields
                        .get("path")
                        .and_then(Value::as_str)
                        .ok_or("Every target must name a path")?
                }
                _ => return Err("Every target must be a path written as text".into()),
            };
            if text.trim().is_empty() {
                return Err("A target carries empty text".into());
            }
            targets.push(PathBuf::from(text));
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
                return Err(format!(
                    "timestamp_seconds carries {seconds}, which is negative"
                ));
            }
            Ok(VideoSelection::TimestampNs(
                (seconds * 1_000_000_000.0) as u64,
            ))
        }
        (None, None, None) => Ok(VideoSelection::Default),
    }
}

struct Samples {
    frames: Vec<Frame>,
    movie: bool,
    lease: Option<color_scopes::BudgetLease>,
}

/// Classify the decoded content, including one-frame movies and sources
/// without a conventional extension. Never duplicate short clips to fill
/// a sampling request.
fn sample_frames(path: &Path, count: usize, preserve: bool) -> R<Samples> {
    let first = color_scopes::read_source(path, VideoSelection::Default, preserve)?;
    let movie = !matches!(first.format, "ppm" | "png" | "jpeg" | "bmp");
    let count = count.min(first.total_frames);
    let bytes = color_scopes::frame_resident_bytes(&first.frame)
        .checked_mul(count as u64)
        .ok_or("Analysis frame storage overflows")?;
    let lease = color_scopes::reserve_budget(bytes)?;
    let frames = if count > 1 {
        drop(first.frame);
        crate::engine_cli::scope_samples(path, first.format, first.total_frames, count, preserve)?
    } else {
        vec![first.frame]
    };
    Ok(Samples {
        frames,
        movie,
        lease: Some(lease),
    })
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

    // Account for retained per-shot signatures and factors, plus the
    // solver's working distributions. Respect the active resource policy.
    let rows = targets
        .len()
        .checked_mul(8)
        .and_then(|n| n.checked_add(16))
        .ok_or("Too many clips to address")?;
    let bytes = rows
        .checked_mul(options.bins)
        .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()))
        .ok_or("distribution_bins overflows analysis storage")?;
    let _distributions = color_scopes::reserve_budget(bytes as u64)?;
    let reference = {
        let samples = sample_frames(&reference_path, options.analysis_frames, preserve)?;
        measure_frames(&samples.frames, options.bins)?
    };

    let mut shots = Vec::with_capacity(targets.len());
    for target in targets.iter() {
        let samples = sample_frames(target, options.analysis_frames, preserve)?;
        let before = measure_frames(&samples.frames, options.bins)?;
        shots.push(Shot {
            path: target.clone(),
            samples,
            parameters: MatchParameters::neutral(options.bins),
            after: before.clone(),
            before,
        });
    }

    if options.strength > 0.0 {
        solve_sequence(&reference, &mut shots, &options)?;
    }

    // The strength is the share of the correction the picture takes, so it
    // is applied once the whole correction is known.
    if options.strength > 0.0 && options.strength < 1.0 {
        let neutral = MatchParameters::neutral(options.bins);
        for shot in shots.iter_mut() {
            shot.parameters =
                MatchParameters::blended(&neutral, &shot.parameters, options.strength);
            shot.after = measure_graded(&shot.samples.frames, &shot.parameters, &options)?;
        }
    }

    // Only the solved grade and measurements are needed for publication.
    // Reclaim the decoded planes before opening a second full timeline.
    for shot in &mut shots {
        shot.samples.frames.clear();
        shot.samples.lease = None;
    }

    match action.as_str() {
        "analyze" => publish(
            analysis_result(&action, &options, &reference_path, &reference, &shots),
            report,
        ),
        "preview" => publish(
            preview_result(
                input,
                &action,
                &options,
                &reference_path,
                &reference,
                &shots,
            )?,
            report,
        ),
        "match" => {
            let outputs = match_targets(input, &options, &shots)?;
            let mut result =
                analysis_result(&action, &options, &reference_path, &reference, &shots);
            result["outputs"] = json!(outputs);
            publish(result, report)
        }
        "export_lut" => {
            let output = color_scopes::required_write_path(input, "output")?;
            color_scopes::validate_cube_output_path(&output)?;
            color_scopes::refuse_existing_destination(&output, "output")?;
            let grading = shots[0].parameters.to_json();
            let mut request = grading.as_object().ok_or("Invalid grade controls")?.clone();
            request.insert("action".into(), json!("export_lut"));
            request.insert(
                "lut_edge".into(),
                json!(color_scopes::validate_lut_edge(input)?),
            );
            request.insert("output".into(), json!(output));
            request.insert("workers".into(), json!(options.workers));
            let graded = color_scopes::operation(&Value::Object(request))?;
            let mut result =
                analysis_result(&action, &options, &reference_path, &reference, &shots);
            result["lut"] = graded["output"].clone();
            result["lut_edge"] = graded["lut_edge"].clone();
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
        "damping": options.damping,
        "contrast_damping": options.contrast_damping,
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
        let before = measure_frames(std::slice::from_ref(&frame), options.bins)?;
        let pipeline = shot.parameters.to_pipeline();
        let graded = pipeline.apply(&frame, options.workers)?;
        let after = measure_frames(&[graded], options.bins)?;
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
fn output_for(input: &Value, shots: &[Shot]) -> R<Vec<(PathBuf, PathBuf)>> {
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
                    "The clip colour match request names no output to write the match to".into(),
                )
            }
        };
        color_scopes::refuse_existing_destination(&path, "output")?;
        if written.iter().any(|(_, previous)| previous == &path) {
            return Err(format!("Multiple targets would write {}", path.display()));
        }
        written.push((shot.path.clone(), path));
    }
    Ok(written)
}

/// The name a matched clip carries inside an output directory.
fn output_name(shot: &Shot) -> String {
    let stem = shot
        .path
        .file_stem()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "clip".to_string());
    if shot.samples.movie {
        format!("{stem}.matched.mov")
    } else {
        format!("{stem}.matched.png")
    }
}

/// Writes the matched clips through the colour operation.
fn match_targets(input: &Value, options: &MatchOptions, shots: &[Shot]) -> R<Vec<Value>> {
    let written = output_for(input, shots)?;
    let mut results = Vec::with_capacity(written.len());
    for (shot, (source, output)) in shots.iter().zip(written.iter()) {
        let request = shot.parameters.to_json();
        let mut request = request.as_object().ok_or("Invalid grade controls")?.clone();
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
            "output_format": graded["output_format"],
            "frames": if graded["output_format"] == "mov" { graded["frames"].clone() } else { json!(1) },
            "output_depth": graded["output_depth"],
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
    let published = color_scopes::Staged::new(&path, "report", |file| {
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, &result).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())
    })
    .and_then(|stage| stage.publish());
    if let Err(error) = published {
        // A late report failure cannot undo an already delivered movie or LUT.
        if result.get("outputs").is_none() && result.get("lut").is_none() {
            return Err(error);
        }
        result.as_object_mut().unwrap().remove("report");
        result["report_error"] = json!(error);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distribution_factors_retain_extreme_ratios_and_empty_bands() {
        let (turn, factors) = distribution_correction(&[0.8, 0.2, 0.0], &[0.99999, 0.00001, 0.0]);
        assert!(turn.abs() < 60.0);
        assert!(factors[1] > 4.0 && factors[0] < 0.25, "{factors:?}");
        assert!(factors.iter().all(|f| f.is_finite()));
        let (_, factors) = distribution_correction(&[1.0, 0.0], &[0.9, 0.1]);
        assert_eq!(factors[1], 0.0);
    }

    #[test]
    fn impossible_storage_and_unknown_target_fields_fail_locally() {
        let error = options_of(&json!({"distribution_bins":usize::MAX})).unwrap_err();
        assert!(error.contains("distribution_bins"));
        let error = targets_of(&json!({"targets":[{"path":"clip.avi","typo":1}]})).unwrap_err();
        assert!(error.contains("typo"));
        assert_eq!(
            options_of(&json!({"iterations":usize::MAX}))
                .unwrap()
                .iterations,
            usize::MAX
        );
    }
}
