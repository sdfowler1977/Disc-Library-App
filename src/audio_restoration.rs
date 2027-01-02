// Pure-Rust restoration of broadcast and VHS sound tracks.
//
// Five stages run over one sound track held in memory, in this order:
//
// 1. Impulse repair. A click, a pop or a dropout burst is found by the
//    deviation from the median of the samples around it and by the
//    deviation from the linear prediction of the samples before it, and the
//    run of damaged samples is rebuilt either by a cubic curve through the
//    clean samples on either side or by the prediction of the samples
//    before it, as the caller asks.
// 2. Hum removal. A bank of biquad notches sits on the mains frequency and
//    on as many of its harmonics as the caller asks for, so a fifty hertz
//    or sixty hertz hum and its harmonics leave the programme while the
//    rest of the spectrum is left alone.
// 3. Noise reduction. The signal is cut into overlapping frames, each frame
//    is transformed, and every bin is pulled down by the noise profile the
//    denoiser learned from the quietest frames of the same programme or
//    from the frames inside the head of it, as the caller asks. The
//    gain rule is either the decision-directed Wiener gain or the spectral
//    subtraction; both read the same profile and both are deterministic.
// 4. Sibilance control. The band above the split is measured, and when it
//    stands above the threshold that band is pulled down by the requested
//    amount while the band below the split is left as it is.
// 5. Leveling. The programme is measured, either by its root-mean-square
//    level or by the gated loudness of the published weighting, and the
//    whole programme is brought to the requested target without passing
//    the peak ceiling.
//
// The order is deliberate: the impulses go first so the spectral analysis
// sees clean frames, the hum goes next so the noise profile is not polluted
// by the mains, the noise profile is learned after both so it holds only
// what the programme itself carries, the sibilance is controlled on the
// cleaned signal and the level is set last so the programme is delivered at
// the level it was asked for.
//
// Everything is plain arithmetic over samples already in memory: no outside
// program, no clock, no random state and no thread order. A programme with
// any number of channels is restored channel by channel with the same
// settings, and the result does not depend on the order of the channels.

use std::f64::consts::PI;

/// The result of a fallible call in this module.
pub type R<T> = Result<T, String>;

/// The offset the published loudness weighting carries, in loudness units.
const LOUDNESS_OFFSET: f64 = -0.691;

/// The corner of the high shelf of the published loudness weighting, in
/// hertz.
const SHELF_CUTOFF: f64 = 1681.9744509555319;

/// The resonance of the high shelf of the published loudness weighting.
const SHELF_RESONANCE: f64 = 0.7071752369554193;

/// The gain of the high shelf of the published loudness weighting, in
/// decibels.
const SHELF_GAIN: f64 = 3.999843853973364;

/// The corner of the low-frequency removal of the published loudness
/// weighting, in hertz.
const RUMBLE_CUTOFF: f64 = 38.13547087613982;

/// The resonance of the low-frequency removal of the published loudness
/// weighting.
const RUMBLE_RESONANCE: f64 = 0.5003270373253953;

/// The absolute gate of the loudness measurement, in loudness units.
pub(crate) const ABSOLUTE_GATE: f64 = -70.0;

/// The relative gate sits this far below the gated average.
const RELATIVE_GATE_STEP: f64 = 10.0;

/// The length of one block of the loudness measurement, in tenths of a
/// second.
const BLOCK_TENTHS: usize = 4;

/// The quality of a filter that is flat at the top and rolls off at the
/// rate of two poles.
const BUTTERWORTH_QUALITY: f64 = 0.7071067811865476;

/// The eight-times oversampled peak kernel: a symmetric Kaiser-windowed sinc
/// with 33 taps per phase across 8 phases (264-tap polyphase FIR).
pub const OVERSAMPLE_PHASES: usize = 8;

/// The half of the oversampling kernel that reaches to either side of the
/// position it measures.
pub const OVERSAMPLE_HALF: usize = 16;

/// The number of taps of one phase of the oversampling kernel.
pub const OVERSAMPLE_WIDTH: usize = 2 * OVERSAMPLE_HALF + 1;

/// The width of the window of the oversampling kernel.
const OVERSAMPLE_WINDOW: f64 = 8.5;

/// The radius the window of the oversampling kernel reaches to.
const OVERSAMPLE_RADIUS: f64 = 17.0;

/// The guard the true-peak limiter holds its ceiling under, so a peak that
/// sits between two samples stays under the ceiling.
pub const LIMITER_GUARD: f64 = 0.985;

/// The modified Bessel function of the first kind at zero order, by its
/// series. It shapes the interpolation kernel.
fn bessel_zero(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    for step in 1..80 {
        term *= x * x / (4.0 * (step * step) as f64);
        sum += term;
    }
    sum
}

/// The eight interpolation phases of the true-peak kernel.
///
/// Each phase holds one eighth-sample position between two samples, so the
/// eight together capture inter-sample peaks with sub-0.01 dB passband ripple.
/// The kernel is a Kaiser-windowed sinc whose window follows the fractional
/// position of each tap so every phase stays symmetric around its own centre
/// and sums to one for exact DC reconstruction.
pub fn interpolation_phases() -> [[f64; OVERSAMPLE_WIDTH]; OVERSAMPLE_PHASES] {
    let scale = bessel_zero(OVERSAMPLE_WINDOW);
    let mut phases = [[0.0f64; OVERSAMPLE_WIDTH]; OVERSAMPLE_PHASES];
    for (phase_index, row) in phases.iter_mut().enumerate() {
        let phase = phase_index as f64 / OVERSAMPLE_PHASES as f64;
        let mut sum = 0.0;
        for (index, tap) in row.iter_mut().enumerate() {
            let offset = OVERSAMPLE_HALF as f64 - index as f64;
            let argument = offset + phase;
            let sinc = if argument == 0.0 {
                1.0
            } else {
                (PI * argument).sin() / (PI * argument)
            };
            let edge = (argument / OVERSAMPLE_RADIUS).abs().min(1.0);
            let window =
                bessel_zero(OVERSAMPLE_WINDOW * (1.0 - edge * edge).max(0.0).sqrt()) / scale;
            *tap = sinc * window;
            sum += *tap;
        }
        if sum != 0.0 {
            for tap in row.iter_mut() {
                *tap /= sum;
            }
        }
    }
    phases
}

/// A rendered PCM channel's loudspeaker position for advanced loudness
/// measurement. Angles use the BS.1770 convention: zero azimuth is in front,
/// positive azimuth is to the right, and positive elevation is above the
/// listener. LFE channels are excluded from loudness but remain in peak
/// detection.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoudnessChannelPosition {
    pub azimuth_degrees: f64,
    pub elevation_degrees: f64,
    #[serde(default)]
    pub low_frequency_effect: bool,
}

/// Metadata for object-based audio that has already been rendered to PCM.
/// BS.1770-6 Annex 4 measures after rendering and asks that both the
/// loudspeaker configuration and rendering method be reported.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoudnessRenderContext {
    pub loudspeaker_configuration: String,
    pub rendering_algorithm: String,
}

/// ITU-R BS.1770-6 Annex 3 Table 7, in listener-centred spherical coordinates.
/// One full turn gives azimuth ±180°, the two poles give elevation ±90°.
/// The middle layer excludes both ±30° elevation boundaries.
///
/// A channel is weighted 1.41 when it is in the middle layer, at an absolute
/// azimuth from 60 through 120 degrees. Other main channels carry weight 1.0;
/// LFE channels carry 0.0. Supplying a position for every rendered channel is
/// required so an advanced layout is never silently treated as an equal-weight
/// array.
pub fn speaker_measurement_weights(positions: &[LoudnessChannelPosition]) -> R<Vec<f64>> {
    if positions.is_empty() {
        return Err("advanced loudness measurement needs at least one speaker position".into());
    }
    for (index, position) in positions.iter().enumerate() {
        if !position.azimuth_degrees.is_finite()
            || !(-180.0..=180.0).contains(&position.azimuth_degrees)
        {
            return Err(format!(
                "speaker position {index} azimuth must be between -180 and 180 degrees"
            ));
        }
        if !position.elevation_degrees.is_finite()
            || !(-90.0..=90.0).contains(&position.elevation_degrees)
        {
            return Err(format!(
                "speaker position {index} elevation must be between -90 and 90 degrees"
            ));
        }
    }
    Ok(positions
        .iter()
        .map(|position| {
            if position.low_frequency_effect {
                0.0
            } else if position.elevation_degrees.abs() < 30.0
                && (60.0..=120.0).contains(&position.azimuth_degrees.abs())
            {
                1.41
            } else {
                1.0
            }
        })
        .collect())
}

/// Studio PCM order (see docs/live-loudness.md) defines 1–8 channels up
/// through 7.1. Quad has two fronts, 5.0 has three, and 5.1–7.1 put LFE
/// at zero-based index 3. Larger layouts use explicit positions.
/// Standard channel weights for PCM in the published speaker order. The
/// low-frequency effects channel is excluded from loudness, but remains in
/// true-peak detection. Advanced layouts need explicit speaker positions and
/// return an empty vector here rather than receiving fabricated equal weights.
pub fn measurement_weights(channels: usize) -> Vec<f64> {
    let mut weights = vec![1.0; channels];
    let surround = match channels {
        4 => 2,
        5 => 3,
        6..=8 => {
            weights[3] = 0.0;
            4
        }
        1..=3 => return weights,
        _ => return Vec::new(),
    };
    weights[surround..].fill(1.41);
    weights
}

/// The measurement weight of every channel of a layout a header never names.
///
/// An undocumented layout has no published surround and no named LFE, so
/// there is nothing to down-weight or exclude: ReplayGain 2.0 and
/// ITU-R BS.1770-4 Annex 1 weight each channel 1.0 and count all of them.
/// Returning one weight per channel keeps the measurement truthful for
/// layouts beyond the published 1–8 order, which [`measurement_weights`]
/// answers with an empty vector rather than fabricating.
pub fn undocumented_measurement_weights(channels: usize) -> Vec<f64> {
    vec![1.0; channels]
}

/// The measurement weights of one programme layout.
///
/// A standard layout takes the published weights of its channel order. Any
/// other layout - an advanced one, or one a caller describes - takes the
/// Annex 3 weights of the positions supplied for it. A layout that is neither
/// standard nor described has no weights, because inventing them would move
/// the measured loudness without anything having chosen it.
pub fn measurement_weights_for(
    channels: usize,
    positions: Option<&[LoudnessChannelPosition]>,
) -> R<Vec<f64>> {
    match positions {
        Some(positions) => {
            if positions.len() != channels {
                return Err(format!(
                    "ITU-R BS.1770-6 Annex 3 needs one speaker position for each of the {channels} channels, got {}",
                    positions.len()
                ));
            }
            speaker_measurement_weights(positions)
        }
        None => {
            let weights = measurement_weights(channels);
            if weights.len() == channels {
                Ok(weights)
            } else {
                Err(format!(
                    "ITU-R BS.1770-6 Annex 3 needs one speaker position for each of the {channels} channels"
                ))
            }
        }
    }
}

/// A sound track held in memory: a sample rate and any number of channels.
#[derive(Clone, Debug)]
pub struct AudioProgram {
    /// The rate every channel of the programme runs at.
    sample_rate: u32,
    /// The channels of the programme, each holding its own samples.
    channels: Vec<Vec<f64>>,
}

impl AudioProgram {
    /// A programme of `channels` silent channels at the given rate.
    pub fn new(sample_rate: u32, channels: usize) -> R<Self> {
        if sample_rate == 0 {
            return Err("audio_restoration: a programme needs a rate above zero".to_string());
        }
        if channels == 0 {
            return Err("audio_restoration: a programme needs at least one channel".to_string());
        }
        Ok(Self {
            sample_rate,
            channels: vec![Vec::new(); channels],
        })
    }

    /// A programme of one channel carrying the given samples.
    pub fn mono(sample_rate: u32, samples: Vec<f64>) -> Self {
        Self {
            sample_rate,
            channels: vec![samples],
        }
    }

    /// The rate every channel of the programme runs at.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The rate every channel of the programme runs at, as a number the
    /// filters are designed against.
    pub fn rate(&self) -> f64 {
        self.sample_rate as f64
    }

    /// The number of channels the programme carries.
    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }

    /// The samples of one channel.
    pub fn channel(&self, index: usize) -> R<&[f64]> {
        self.channels
            .get(index)
            .map(|channel| channel.as_slice())
            .ok_or_else(|| {
                format!(
                    "audio_restoration: the programme carries {} channels, asked for {}",
                    self.channels.len(),
                    index
                )
            })
    }

    /// The samples of one channel, to be changed in place.
    pub fn channel_mut(&mut self, index: usize) -> R<&mut [f64]> {
        let count = self.channels.len();
        self.channels
            .get_mut(index)
            .map(|channel| channel.as_mut_slice())
            .ok_or_else(|| {
                format!("audio_restoration: the programme carries {count} channels, asked for {index}")
            })
    }

    /// Replace the samples of one channel.
    pub fn set_channel(&mut self, index: usize, samples: Vec<f64>) -> R<()> {
        let count = self.channels.len();
        let channel = self.channels.get_mut(index).ok_or_else(|| {
            format!("audio_restoration: the programme carries {count} channels, asked for {index}")
        })?;
        *channel = samples;
        Ok(())
    }

    /// Add a channel carrying the given samples.
    pub fn add_channel(&mut self, samples: Vec<f64>) {
        self.channels.push(samples);
    }

    /// The number of samples the shortest channel carries.
    pub fn length(&self) -> usize {
        self.channels.iter().map(|channel| channel.len()).min().unwrap_or(0)
    }
}

/// How the denoiser learns the noise profile it subtracts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NoiseLearning {
    /// The profile is averaged from the quietest frames of the programme.
    QuietestFrames {
        /// The share of the frames the profile is learned from, as a
        /// fraction of all the frames.
        share: f64,
    },
    /// The profile is averaged from the frames inside the first samples of
    /// the programme.
    LeadingSamples {
        /// The number of samples at the head of the programme the profile is
        /// learned from.
        count: usize,
    },
}

/// The rule the denoiser applies to every bin of every frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenoiseMethod {
    /// The decision-directed Wiener gain: the a priori signal-to-noise
    /// ratio of a bin is carried forward from the frame before it, and the
    /// gain follows from that ratio.
    Wiener,
    /// The spectral subtraction: the noise is taken out of the power of
    /// every bin, and what is left of the bin is the signal.
    SpectralSubtraction,
}

/// The deviation a sample must show before it is read as an impulse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImpulseDetector {
    /// The deviation from the median of the samples around the sample.
    Median,
    /// The deviation from the linear prediction of the samples before it.
    LinearPrediction,
    /// Whichever of the two shows the larger deviation.
    Both,
}

/// How a run of damaged samples is rebuilt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImpulseRepair {
    /// A cubic curve through the clean samples on either side of the run.
    Interpolate,
    /// The linear prediction of the signal carried through the run.
    Prediction,
}

/// The measurement the leveler brings the programme to its target with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelMeasure {
    /// The root-mean-square level of the programme, read in decibels below
    /// full scale.
    Rms,
    /// The gated loudness of the programme, read in loudness units.
    Loudness,
}

/// The settings of the impulse repair.
#[derive(Clone, Debug)]
pub struct DeClickSettings {
    /// Run the stage.
    pub enabled: bool,
    /// The deviation that marks an impulse.
    pub detector: ImpulseDetector,
    /// Half the width of the median window, in samples.
    pub window: usize,
    /// The deviation, as a multiple of the spread of the deviations
    /// themselves, that marks an impulse.
    pub threshold: f64,
    /// The smallest deviation that counts, as a fraction of the largest
    /// sample of the programme.
    pub floor: f64,
    /// The longest run of samples treated as one impulse. A longer run is
    /// programme content and is left alone.
    pub max_run: usize,
    /// The longest run still read as a click rather than as a pop.
    pub click_run: usize,
    /// The order of the linear predictor.
    pub ar_order: usize,
    /// How a run of damaged samples is rebuilt.
    pub repair: ImpulseRepair,
}

impl Default for DeClickSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            detector: ImpulseDetector::Both,
            window: 8,
            threshold: 8.0,
            floor: 0.02,
            max_run: 32,
            click_run: 2,
            ar_order: 4,
            repair: ImpulseRepair::Interpolate,
        }
    }
}

/// The settings of the hum removal.
#[derive(Clone, Debug)]
pub struct DeHumSettings {
    /// Run the stage.
    pub enabled: bool,
    /// The mains frequency the notches sit on, in hertz.
    pub base_hz: f64,
    /// How many harmonics of the mains frequency are notched. The first
    /// harmonic is the mains frequency itself.
    pub harmonics: usize,
    /// The width of one notch, in hertz.
    pub bandwidth_hz: f64,
    /// The quality of every notch. Zero takes the quality from the
    /// bandwidth and the frequency of the notch.
    pub quality: f64,
    /// How much of the notched signal is kept, from zero to one.
    pub mix: f64,
}

impl Default for DeHumSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            base_hz: 60.0,
            harmonics: 6,
            bandwidth_hz: 4.0,
            quality: 0.0,
            mix: 1.0,
        }
    }
}

/// The settings of the noise reduction.
#[derive(Clone, Debug)]
pub struct DenoiseSettings {
    /// Run the stage.
    pub enabled: bool,
    /// The rule every bin follows.
    pub method: DenoiseMethod,
    /// The length of one frame, in samples. It is rounded up to a power of
    /// two.
    pub frame: usize,
    /// How many frames lie on top of each other. One leaves no overlap.
    pub overlap: usize,
    /// Where the noise profile comes from.
    pub learning: NoiseLearning,
    /// How far the noise is over-estimated, as a multiple of the level of
    /// the learned profile. The factor multiplies the noise itself, so the
    /// noise power that is taken away is the factor squared.
    pub oversubtraction: f64,
    /// The smallest gain any bin is given, as a fraction of its own level.
    pub floor: f64,
    /// How much of the previous frame's estimate is carried forward, from
    /// zero to one.
    pub tracking: f64,
}

impl Default for DenoiseSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            method: DenoiseMethod::Wiener,
            frame: 1024,
            overlap: 4,
            learning: NoiseLearning::QuietestFrames { share: 0.15 },
            oversubtraction: 1.0,
            floor: 0.02,
            tracking: 0.85,
        }
    }
}

/// The settings of the sibilance control.
#[derive(Clone, Debug, PartialEq)]
pub struct DeEsserSettings {
    /// Run the stage.
    pub enabled: bool,
    /// The frequency the band is split at, in hertz.
    pub split_hz: f64,
    /// The quality of the filter that splits the band. Zero takes the
    /// Butterworth quality.
    pub quality: f64,
    /// The level of the band above the split at which the control starts to
    /// act, in decibels below full scale.
    pub threshold_db: f64,
    /// The range of levels over which the control reaches its full
    /// reduction, in decibels.
    pub range_db: f64,
    /// The largest reduction the control applies to the band above the
    /// split, in decibels.
    pub max_reduction_db: f64,
    /// How quickly the control closes on a sibilant, in milliseconds.
    pub attack_ms: f64,
    /// How quickly the control lets go again, in milliseconds.
    pub release_ms: f64,
    /// How much of the controlled signal is kept, from zero to one.
    pub mix: f64,
}

impl Default for DeEsserSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            split_hz: 5000.0,
            quality: 0.0,
            threshold_db: -30.0,
            range_db: 6.0,
            max_reduction_db: 12.0,
            attack_ms: 5.0,
            release_ms: 60.0,
            mix: 1.0,
        }
    }
}

/// The settings of the leveler.
#[derive(Clone, Debug)]
pub struct LevelerSettings {
    /// Run the stage.
    pub enabled: bool,
    /// The measurement the target is read against.
    pub measure: LevelMeasure,
    /// The level the programme is brought to, in decibels below full scale
    /// or in loudness units, as the measurement asks.
    pub target: f64,
    /// The loudest sample the programme may carry after the gain is
    /// applied, in decibels below full scale.
    pub ceiling_dbfs: f64,
    /// The largest boost the leveler applies, in decibels.
    pub max_boost_db: f64,
    /// A programme quieter than this is left alone, in decibels below full
    /// scale.
    pub silence_floor_dbfs: f64,
    /// The time the gain takes to reach its value, in milliseconds.
    pub ramp_ms: f64,
}

impl Default for LevelerSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            measure: LevelMeasure::Rms,
            target: -16.0,
            ceiling_dbfs: -1.0,
            max_boost_db: 24.0,
            silence_floor_dbfs: -70.0,
            ramp_ms: 50.0,
        }
    }
}

/// The settings of the whole rack.
#[derive(Clone, Debug, Default)]
pub struct RestorationSettings {
    /// The settings of the impulse repair.
    pub de_click: DeClickSettings,
    /// The settings of the hum removal.
    pub de_hum: DeHumSettings,
    /// The settings of the noise reduction.
    pub denoise: DenoiseSettings,
    /// The settings of the sibilance control.
    pub de_esser: DeEsserSettings,
    /// The settings of the leveler.
    pub leveler: LevelerSettings,
}

/// What the rack measured while it ran.
#[derive(Clone, Debug, Default)]
pub struct RestorationReport {
    /// The number of impulse runs the repair rebuilt.
    pub clicks_repaired: usize,
    /// The number of longer thumps the repair rebuilt.
    pub pops_repaired: usize,
    /// The frequencies the notch bank sits on, in hertz.
    pub hum_frequencies_hz: Vec<f64>,
    /// The number of notches the bank holds.
    pub hum_notches: usize,
    /// The number of bins the noise profile holds.
    pub noise_profile_bins: usize,
    /// The number of frames the noise profile was learned from.
    pub noise_frames: usize,
    /// The average level of the learned noise profile, in decibels below
    /// full scale.
    pub noise_floor_db: f64,
    /// The number of frames in which the sibilance control acted.
    pub sibilance_frames: usize,
    /// The largest reduction the sibilance control applied, in decibels.
    pub sibilance_reduction_db: f64,
    /// The level the programme was measured at before the leveling, in
    /// decibels below full scale.
    pub level_in_db: f64,
    /// The level the programme was measured at after the leveling, in
    /// decibels below full scale.
    pub level_out_db: f64,
    /// The gain the leveling applied, in decibels.
    pub gain_db: f64,
}

/// The rack of restoration stages.
///
/// The rack owns the settings and runs the stages over a programme it is
/// given. The same settings may be used for any number of programmes, and
/// the rack holds no state between them: every stage reads the programme it
/// is given and nothing else.
#[derive(Clone, Debug)]
pub struct RestorationRack {
    settings: RestorationSettings,
}

impl RestorationRack {
    /// A rack that runs with the given settings. The settings are checked
    /// before the rack is built, so a rack that exists is a rack whose
    /// settings can be run.
    pub fn new(settings: RestorationSettings) -> R<Self> {
        validate(&settings)?;
        Ok(Self { settings })
    }

    /// The settings the rack runs with.
    pub fn settings(&self) -> &RestorationSettings {
        &self.settings
    }

    /// The settings the rack runs with, to be changed in place.
    pub fn settings_mut(&mut self) -> &mut RestorationSettings {
        &mut self.settings
    }

    /// Restore the programme in place and report what was measured.
    pub fn process(&mut self, programme: &mut AudioProgram) -> R<RestorationReport> {
        validate(&self.settings)?;
        let rate = programme.rate();
        let mut report = RestorationReport::default();

        if self.settings.de_click.enabled {
            for index in 0..programme.channel_count() {
                let samples = programme.channel_mut(index)?;
                let repaired = repair_impulses(samples, &self.settings.de_click);
                report.clicks_repaired += repaired.clicks;
                report.pops_repaired += repaired.pops;
            }
        }

        if self.settings.de_hum.enabled {
            let bank = HumNotchBank::build(&self.settings.de_hum, rate)?;
            report.hum_frequencies_hz = bank.frequencies();
            report.hum_notches = bank.len();
            for index in 0..programme.channel_count() {
                let samples = programme.channel_mut(index)?;
                bank.apply(samples);
            }
        }

        if self.settings.denoise.enabled {
            for index in 0..programme.channel_count() {
                let samples = programme.channel_mut(index)?;
                let profile = learn_noise_profile(samples, &self.settings.denoise);
                report.noise_profile_bins = profile.bins;
                report.noise_frames = profile.frames_used;
                report.noise_floor_db = profile.level_db;
                denoise_channel(samples, &profile, &self.settings.denoise);
            }
        }

        if self.settings.de_esser.enabled {
            for index in 0..programme.channel_count() {
                let samples = programme.channel_mut(index)?;
                let acted = control_sibilance(samples, &self.settings.de_esser, rate);
                report.sibilance_frames += acted.frames;
                if acted.reduction_db > report.sibilance_reduction_db {
                    report.sibilance_reduction_db = acted.reduction_db;
                }
            }
        }

        if self.settings.leveler.enabled {
            let measured = measure_level(programme, &self.settings.leveler, rate);
            report.level_in_db = measured.level_db;
            let gain_db = level_gain(measured.level_db, programme, &self.settings.leveler);
            report.gain_db = gain_db;
            for index in 0..programme.channel_count() {
                let samples = programme.channel_mut(index)?;
                apply_gain(samples, gain_db, &self.settings.leveler, rate);
            }
            report.level_out_db = measure_level(programme, &self.settings.leveler, rate).level_db;
        }

        Ok(report)
    }
}

/// Check the settings before a rack runs them.
fn validate(settings: &RestorationSettings) -> R<()> {
    if settings.de_click.window == 0 {
        return Err("audio_restoration: the median window must hold at least one sample".to_string());
    }
    if settings.de_click.threshold <= 0.0 {
        return Err("audio_restoration: the impulse threshold must be above zero".to_string());
    }
    if settings.de_click.max_run == 0 {
        return Err("audio_restoration: a run of impulses must hold at least one sample".to_string());
    }
    if settings.de_click.click_run > settings.de_click.max_run {
        return Err(
            "audio_restoration: a click cannot be longer than the longest run of impulses".to_string(),
        );
    }
    if settings.de_click.ar_order == 0 {
        return Err("audio_restoration: the linear predictor must hold at least one order".to_string());
    }
    if settings.de_hum.base_hz <= 0.0 {
        return Err("audio_restoration: the mains frequency must be above zero".to_string());
    }
    if settings.de_hum.harmonics == 0 {
        return Err("audio_restoration: the notch bank must hold at least one harmonic".to_string());
    }
    if settings.de_hum.bandwidth_hz <= 0.0 && settings.de_hum.quality <= 0.0 {
        return Err("audio_restoration: the notches need a width or a quality".to_string());
    }
    if settings.denoise.frame < 32 {
        return Err("audio_restoration: a frame must hold at least thirty-two samples".to_string());
    }
    if settings.denoise.overlap == 0 {
        return Err("audio_restoration: a frame must overlap at least once".to_string());
    }
    if settings.denoise.floor < 0.0 || settings.denoise.floor > 1.0 {
        return Err("audio_restoration: the spectral floor must lie between zero and one".to_string());
    }
    if settings.denoise.oversubtraction < 0.0 {
        return Err("audio_restoration: the over-subtraction must not be negative".to_string());
    }
    if settings.denoise.tracking < 0.0 || settings.denoise.tracking > 1.0 {
        return Err("audio_restoration: the tracking must lie between zero and one".to_string());
    }
    match settings.denoise.learning {
        NoiseLearning::QuietestFrames { share } => {
            if share <= 0.0 || share > 1.0 {
                return Err("audio_restoration: the share of quiet frames must lie between zero and one".to_string());
            }
        }
        NoiseLearning::LeadingSamples { count } => {
            if count == 0 {
                return Err("audio_restoration: the noise profile needs at least one sample".to_string());
            }
        }
    }
    if settings.de_esser.split_hz <= 0.0 {
        return Err("audio_restoration: the split frequency must be above zero".to_string());
    }
    if settings.de_esser.quality < 0.0 {
        return Err("audio_restoration: the quality of the split must not be negative".to_string());
    }
    if settings.de_esser.max_reduction_db < 0.0 {
        return Err("audio_restoration: the sibilance reduction must not be negative".to_string());
    }
    if settings.de_esser.range_db <= 0.0 {
        return Err("audio_restoration: the sibilance range must be above zero".to_string());
    }
    if settings.leveler.ceiling_dbfs > 0.0 {
        return Err("audio_restoration: the peak ceiling must sit below full scale".to_string());
    }
    Ok(())
}

// ---------------------------------------------------------------- the maths

/// A number with an imaginary part.
#[derive(Clone, Copy, Debug, Default)]
struct Complex {
    /// The real part.
    re: f64,
    /// The imaginary part.
    im: f64,
}

impl Complex {
    /// A number with the given parts.
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// The number multiplied by a plain factor.
    fn scaled(self, factor: f64) -> Self {
        Self::new(self.re * factor, self.im * factor)
    }

    /// The product of two numbers.
    fn product(self, other: Complex) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }

    /// The sum of two numbers.
    fn sum(self, other: Complex) -> Self {
        Self::new(self.re + other.re, self.im + other.im)
    }

    /// The difference of two numbers.
    fn difference(self, other: Complex) -> Self {
        Self::new(self.re - other.re, self.im - other.im)
    }

    /// The length of the number.
    fn magnitude(self) -> f64 {
        self.re.hypot(self.im)
    }
}

/// An in-place radix-two transform of `data`. The inverse carries the
/// scaling of the transform, so a signal that goes through a transform and
/// back comes out unchanged.
fn transform(data: &mut [Complex], inverse: bool) {
    let length = data.len();
    if length < 2 {
        return;
    }
    debug_assert!(length.is_power_of_two());
    // Put the data in bit-reversed order so the butterflies walk the
    // transform in place.
    let mut target = 0;
    for index in 1..length {
        let mut bit = length >> 1;
        while target & bit != 0 {
            target ^= bit;
            bit >>= 1;
        }
        target |= bit;
        if index < target {
            data.swap(index, target);
        }
    }
    let mut width = 2;
    while width <= length {
        let angle = if inverse {
            2.0 * PI / width as f64
        } else {
            -2.0 * PI / width as f64
        };
        let step = Complex::new(angle.cos(), angle.sin());
        let half = width / 2;
        let mut start = 0;
        while start < length {
            let mut twiddle = Complex::new(1.0, 0.0);
            for offset in 0..half {
                let even = data[start + offset];
                let odd = data[start + offset + half].product(twiddle);
                data[start + offset] = even.sum(odd);
                data[start + offset + half] = even.difference(odd);
                twiddle = twiddle.product(step);
            }
            start += width;
        }
        width <<= 1;
    }
    if inverse {
        let scale = 1.0 / length as f64;
        for value in data.iter_mut() {
            *value = value.scaled(scale);
        }
    }
}

/// The analysis and synthesis window of the spectral stage: a raised cosine
/// over one frame.
fn hann(length: usize) -> Vec<f64> {
    (0..length)
        .map(|index| 0.5 - 0.5 * (2.0 * PI * index as f64 / length as f64).cos())
        .collect()
}

/// The mean square of the window over one frame. It corrects the level the
/// spectral stage reads out of a windowed frame.
const WINDOW_POWER: f64 = 0.375;

/// A copy of a sound track with both of its ends mirrored back into it.
///
/// The frames of the spectral stage reach past both ends of a track, and a
/// frame that runs off the end of the signal has no samples to work with.
/// The mirror keeps the programme continuous at the join and gives every
/// frame of the original track the same set of windows to lay back down,
/// so the level of the track does not sag at either end.
fn mirror_pad(samples: &[f64], pad: usize) -> Vec<f64> {
    let length = samples.len();
    let mut padded = Vec::with_capacity(length + 2 * pad);
    for index in 0..pad {
        let position = pad.saturating_sub(index + 1).min(length.saturating_sub(1));
        padded.push(samples[position]);
    }
    padded.extend_from_slice(samples);
    for index in 0..pad {
        let position = length.saturating_sub(index + 1);
        padded.push(samples[position]);
    }
    padded
}

/// A second-order section of a filter.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Biquad {
    /// The feed-forward of the first sample.
    b0: f64,
    /// The feed-forward of the second sample.
    b1: f64,
    /// The feed-forward of the third sample.
    b2: f64,
    /// The feedback of the first sample.
    a1: f64,
    /// The feedback of the second sample.
    a2: f64,
    /// The sample before the one being filtered.
    x1: f64,
    /// The sample before that.
    x2: f64,
    /// The output before the one being produced.
    y1: f64,
    /// The output before that.
    y2: f64,
}

impl Biquad {
    /// A section with the given coefficients.
    pub(crate) fn new(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    /// A notch at the given frequency with the given quality.
    fn notch(frequency: f64, quality: f64, rate: f64) -> R<Self> {
        if frequency <= 0.0 || frequency >= rate / 2.0 {
            return Err(format!(
                "audio_restoration: the notch at {frequency} hertz does not fit under the rate {rate}"
            ));
        }
        if quality <= 0.0 {
            return Err("audio_restoration: a notch needs a quality above zero".to_string());
        }
        let omega = 2.0 * PI * frequency / rate;
        let alpha = omega.sin() / (2.0 * quality);
        let cosine = omega.cos();
        let a0 = 1.0 + alpha;
        Ok(Self::new(
            1.0 / a0,
            -2.0 * cosine / a0,
            1.0 / a0,
            -2.0 * cosine / a0,
            (1.0 - alpha) / a0,
        ))
    }

    /// A low pass at the given frequency with the given quality.
    pub(crate) fn low_pass(frequency: f64, quality: f64, rate: f64) -> R<Self> {
        if frequency <= 0.0 || frequency >= rate / 2.0 {
            return Err(format!(
                "audio_restoration: the low pass at {frequency} hertz does not fit under the rate {rate}"
            ));
        }
        if quality <= 0.0 {
            return Err("audio_restoration: a low pass needs a quality above zero".to_string());
        }
        let omega = 2.0 * PI * frequency / rate;
        let alpha = omega.sin() / (2.0 * quality);
        let cosine = omega.cos();
        let a0 = 1.0 + alpha;
        Ok(Self::new(
            (1.0 - cosine) / (2.0 * a0),
            (1.0 - cosine) / a0,
            (1.0 - cosine) / (2.0 * a0),
            -2.0 * cosine / a0,
            (1.0 - alpha) / a0,
        ))
    }

    /// A high pass at the given frequency with the given quality.
    pub(crate) fn high_pass(frequency: f64, quality: f64, rate: f64) -> R<Self> {
        if frequency <= 0.0 || frequency >= rate / 2.0 {
            return Err(format!(
                "audio_restoration: the high pass at {frequency} hertz does not fit under the rate \
                 {rate}"
            ));
        }
        if quality <= 0.0 {
            return Err("audio_restoration: a high pass needs a quality above zero".to_string());
        }
        let omega = 2.0 * PI * frequency / rate;
        let alpha = omega.sin() / (2.0 * quality);
        let cosine = omega.cos();
        let a0 = 1.0 + alpha;
        Ok(Self::new(
            (1.0 + cosine) / (2.0 * a0),
            -(1.0 + cosine) / a0,
            (1.0 + cosine) / (2.0 * a0),
            -2.0 * cosine / a0,
            (1.0 - alpha) / a0,
        ))
    }

    /// The output of the section for one input sample.
    pub(crate) fn process(&mut self, sample: f64) -> f64 {
        let output = self.b0 * sample + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = sample;
        self.y2 = self.y1;
        self.y1 = output;
        output
    }

    /// Run the section over a whole sound track.
    fn process_block(&mut self, samples: &mut [f64]) {
        for sample in samples.iter_mut() {
            *sample = self.process(*sample);
        }
    }
}

/// The bank of notches that takes the mains hum out of a sound track.
struct HumNotchBank {
    /// The notches, in the order they run.
    filters: Vec<Biquad>,
    /// The frequency of every notch, in hertz.
    frequencies: Vec<f64>,
    /// How much of the notched signal is kept.
    mix: f64,
}

impl HumNotchBank {
    /// The bank the settings ask for.
    fn build(settings: &DeHumSettings, rate: f64) -> R<Self> {
        let mut filters = Vec::new();
        let mut frequencies = Vec::new();
        let nyquist = rate / 2.0;
        for harmonic in 1..=settings.harmonics {
            let frequency = settings.base_hz * harmonic as f64;
            if frequency >= nyquist {
                break;
            }
            let quality = if settings.quality > 0.0 {
                settings.quality
            } else {
                frequency / settings.bandwidth_hz
            };
            filters.push(Biquad::notch(frequency, quality, rate)?);
            frequencies.push(frequency);
        }
        if filters.is_empty() {
            return Err(
                "audio_restoration: the notch bank holds no frequency under the rate".to_string(),
            );
        }
        Ok(Self {
            filters,
            frequencies,
            mix: settings.mix.clamp(0.0, 1.0),
        })
    }

    /// The frequency of every notch, in hertz.
    fn frequencies(&self) -> Vec<f64> {
        self.frequencies.clone()
    }

    /// The number of notches in the bank.
    fn len(&self) -> usize {
        self.filters.len()
    }

    /// Run the bank over a sound track.
    fn apply(&self, samples: &mut [f64]) {
        for filter in &self.filters {
            let original = if self.mix < 1.0 {
                Some(samples.to_vec())
            } else {
                None
            };
            let mut state = *filter;
            state.process_block(samples);
            if let Some(original) = original {
                for (index, sample) in samples.iter_mut().enumerate() {
                    *sample = self.mix * *sample + (1.0 - self.mix) * original[index];
                }
            }
        }
    }
}

/// The noise the denoiser takes out of a sound track, one value per bin.
struct NoiseProfile {
    /// The number of bins the profile holds.
    bins: usize,
    /// The mean power of the noise in every bin.
    power: Vec<f64>,
    /// The number of frames the profile was learned from.
    frames_used: usize,
    /// The level of the learned noise, in decibels below full scale.
    level_db: f64,
}

/// Learn the noise profile of a sound track.
///
/// The profile is the average of the spectra of the frames the settings
/// point at: the quietest frames of the programme, or the frames inside
/// the first samples of it. The average is taken over the power of every
/// bin, so a bin that carries no noise at all keeps a very small value
/// rather than a division by zero later on.
fn learn_noise_profile(samples: &[f64], settings: &DenoiseSettings) -> NoiseProfile {
    let frame = settings.frame.next_power_of_two();
    let hop = (frame / settings.overlap.max(1)).max(1);
    let bins = frame / 2 + 1;
    let window = hann(frame);
    let padded = mirror_pad(samples, frame);
    let count = (padded.len() - frame) / hop + 1;
    let mut spectra: Vec<Vec<f64>> = Vec::with_capacity(count);
    let mut energies: Vec<f64> = Vec::with_capacity(count);
    let mut buffer = vec![Complex::default(); frame];
    for index in 0..count {
        let start = index * hop;
        for position in 0..frame {
            buffer[position] = Complex::new(padded[start + position] * window[position], 0.0);
        }
        transform(&mut buffer, false);
        let mut power = vec![0.0; bins];
        let mut total = 0.0;
        for bin in 0..bins {
            let value = buffer[bin].re * buffer[bin].re + buffer[bin].im * buffer[bin].im;
            power[bin] = value;
            total += value;
        }
        spectra.push(power);
        energies.push(total);
    }

    let chosen: Vec<usize> = match settings.learning {
        NoiseLearning::LeadingSamples { count: samples_count } => {
            let mut chosen: Vec<usize> = (0..count)
                .filter(|index| index * hop < samples_count)
                .collect();
            if chosen.is_empty() {
                chosen.push(quietest_frame(&energies));
            }
            chosen
        }
        NoiseLearning::QuietestFrames { share } => {
            let wanted = (((count as f64) * share).ceil() as usize).max(1).min(count);
            let mut order: Vec<usize> = (0..count).collect();
            order.sort_by(|left, right| {
                energies[*left]
                    .partial_cmp(&energies[*right])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut chosen: Vec<usize> = order.into_iter().take(wanted).collect();
            chosen.sort_unstable();
            chosen
        }
    };

    let mut power = vec![0.0; bins];
    for index in &chosen {
        for bin in 0..bins {
            power[bin] += spectra[*index][bin];
        }
    }
    let used = chosen.len().max(1) as f64;
    let mut total = 0.0;
    for bin in 0..bins {
        power[bin] = (power[bin] / used).max(1e-30);
        total += power[bin];
    }
    // The profile holds the power of the noise in the bins of one half of
    // the spectrum, so the whole spectrum carries twice that, and the
    // window takes the mean square of the frame away from it.
    let mean_square = 2.0 * total / (WINDOW_POWER * frame as f64 * frame as f64);
    NoiseProfile {
        bins,
        power,
        frames_used: chosen.len(),
        level_db: 10.0 * mean_square.max(1e-20).log10(),
    }
}

/// The frame with the least energy in it.
fn quietest_frame(energies: &[f64]) -> usize {
    let mut quietest = 0;
    for index in 1..energies.len() {
        if energies[index] < energies[quietest] {
            quietest = index;
        }
    }
    quietest
}

/// Take the learned noise out of a sound track.
///
/// Every frame is transformed, every bin is given the gain the rule asks
/// for, and the frames are laid back on top of each other. The frames are
/// weighted by the square of the window, so a signal that is left alone
/// comes out of the stage unchanged.
fn denoise_channel(samples: &mut [f64], profile: &NoiseProfile, settings: &DenoiseSettings) {
    if samples.is_empty() {
        return;
    }
    let frame = settings.frame.next_power_of_two();
    let hop = (frame / settings.overlap.max(1)).max(1);
    let bins = frame / 2 + 1;
    let window = hann(frame);
    let length = samples.len();
    let mut padded = mirror_pad(samples, frame);
    let count = (padded.len() - frame) / hop + 1;
    if count < 2 {
        // One frame carries no quiet stretch to learn a profile from, so the
        // programme is left alone rather than taken apart.
        return;
    }
    let mut output = vec![0.0; padded.len()];
    let mut weight = vec![0.0; padded.len()];
    // The estimate of the noise in every bin, and the share of the frame
    // before it that survives into this one. The decision-directed rule
    // carries the second forward from one frame to the next.
    let mut carried_power = vec![0.0; bins];
    let mut gain = vec![0.0; frame];
    let mut buffer = vec![Complex::default(); frame];

    for index in 0..count {
        let start = index * hop;
        for position in 0..frame {
            buffer[position] = Complex::new(padded[start + position] * window[position], 0.0);
        }
        transform(&mut buffer, false);

        for bin in 0..bins {
            let magnitude = buffer[bin].magnitude();
            let power = magnitude * magnitude;
            let applied = match settings.method {
                DenoiseMethod::Wiener => {
                    // The noise of the bin, over-estimated by the factor the
                    // settings ask for.
                    let noise =
                        profile.power[bin] * settings.oversubtraction * settings.oversubtraction;
                    let noise = noise.max(1e-30);
                    // The ratio of the signal to the noise in this bin, and
                    // the share of the frame before it that carries signal.
                    let ratio = power / noise;
                    let carried = settings.tracking * carried_power[bin] / noise;
                    let prior = carried + (1.0 - settings.tracking) * (ratio - 1.0).max(0.0);
                    let applied = prior / (1.0 + prior);
                    // What is left of this bin is what the next frame
                    // carries forward.
                    carried_power[bin] = (applied * magnitude) * (applied * magnitude);
                    applied
                }
                DenoiseMethod::SpectralSubtraction => {
                    // The noise of the bin, over-estimated by the factor
                    // the settings ask for.
                    let noise =
                        profile.power[bin] * settings.oversubtraction * settings.oversubtraction;
                    if power > 1e-30 {
                        ((power - noise).max(0.0) / power).sqrt()
                    } else {
                        1.0
                    }
                }
            };
            gain[bin] = applied.clamp(settings.floor, 1.0);
        }
        for bin in bins..frame {
            gain[bin] = gain[frame - bin];
        }
        for bin in 0..frame {
            buffer[bin] = buffer[bin].scaled(gain[bin]);
        }
        transform(&mut buffer, true);

        for position in 0..frame {
            let target = start + position;
            if target >= output.len() {
                break;
            }
            output[target] += buffer[position].re * window[position];
            weight[target] += window[position] * window[position];
        }
    }

    for index in 0..padded.len() {
        padded[index] = if weight[index] > 1e-9 {
            output[index] / weight[index]
        } else {
            // The window gives the very first and the very last samples no
            // weight at all, so they keep the samples they came in with.
            padded[index]
        };
    }
    samples.copy_from_slice(&padded[frame..frame + length]);
}

/// What the impulse repair found and rebuilt.
struct ImpulseRepairResult {
    /// The number of short runs that were rebuilt.
    clicks: usize,
    /// The number of longer runs that were rebuilt.
    pops: usize,
}

/// Find the impulses in a sound track and rebuild them.
///
/// A sample is an impulse when it stands away from the median of the
/// samples around it, or away from the linear prediction of the samples
/// before it, by more than the threshold times the spread of those
/// deviations themselves and by more than the floor times the largest
/// sample of the programme. A run of impulse samples no longer than the
/// longest run the settings allow is one damaged stretch and is rebuilt; a
/// longer run is programme content and is left alone.
fn repair_impulses(samples: &mut [f64], settings: &DeClickSettings) -> ImpulseRepairResult {
    let mut result = ImpulseRepairResult {
        clicks: 0,
        pops: 0,
    };
    let length = samples.len();
    if length < 3 {
        return result;
    }
    let peak = samples
        .iter()
        .fold(0.0f64, |largest, value| largest.max(value.abs()));
    if peak <= 0.0 {
        return result;
    }

    let median_deviation = match settings.detector {
        ImpulseDetector::LinearPrediction => Vec::new(),
        _ => median_deviations(samples, settings.window),
    };
    let floor = settings.floor * peak;
    let model = if settings.detector == ImpulseDetector::Median
        && settings.repair != ImpulseRepair::Prediction
    {
        None
    } else {
        fit_predictor(samples, settings.ar_order)
    };
    let prediction_deviation = match (&model, settings.detector) {
        (Some(_), ImpulseDetector::Median) => Vec::new(),
        (Some(model), _) => {
            // The spread of the deviations is read from the first pass,
            // where the prediction is made on the untouched track.
            let untouched = prediction_residuals(samples, model, settings.ar_order);
            let scale = robust_scale(&untouched);
            prediction_deviations(
                samples,
                model,
                settings.ar_order,
                scale,
                settings.threshold,
                floor,
            )
        }
        (None, _) => Vec::new(),
    };
    let median_scale = robust_scale(&median_deviation);
    let prediction_scale = robust_scale(&prediction_deviation);

    let mut flagged = vec![false; length];
    for index in 0..length {
        let mut hit = false;
        if !median_deviation.is_empty() {
            let value = median_deviation[index].abs();
            hit = value > floor && value > settings.threshold * median_scale;
        }
        if !prediction_deviation.is_empty() {
            let value = prediction_deviation[index].abs();
            hit = hit || (value > floor && value > settings.threshold * prediction_scale);
        }
        flagged[index] = hit;
    }

    let mut index = 0;
    while index < length {
        if !flagged[index] {
            index += 1;
            continue;
        }
        let mut end = index + 1;
        while end < length && flagged[end] {
            end += 1;
        }
        if end - index <= settings.max_run {
            match settings.repair {
                ImpulseRepair::Interpolate => rebuild_by_curve(samples, index, end),
                ImpulseRepair::Prediction => {
                    if let Some(model) = &model {
                        rebuild_by_prediction(samples, index, end, model);
                    } else {
                        rebuild_by_curve(samples, index, end);
                    }
                }
            }
            if end - index <= settings.click_run {
                result.clicks += 1;
            } else {
                result.pops += 1;
            }
        }
        index = end;
    }
    result
}

/// The deviation of every sample from the median of the samples around it.
///
/// The window slides one sample at a time and keeps its contents in order,
/// so the median of each window costs a removal and an insertion rather
/// than a fresh sort. The samples at the two ends of the track have no
/// full window around them and are left alone, so the ends of a track are
/// never read as damage.
fn median_deviations(samples: &[f64], window: usize) -> Vec<f64> {
    let length = samples.len();
    let mut deviations = vec![0.0; length];
    if length == 0 || window == 0 || length <= 2 * window {
        return deviations;
    }
    let mut sorted: Vec<f64> = Vec::with_capacity(2 * window + 1);
    let mut left = 0;
    let mut right = 0;
    for index in 0..length {
        let wanted_left = index.saturating_sub(window);
        let wanted_right = (index + window).min(length - 1);
        while right <= wanted_right {
            insert_ordered(&mut sorted, samples[right]);
            right += 1;
        }
        while left < wanted_left {
            remove_ordered(&mut sorted, samples[left]);
            left += 1;
        }
        if index >= window && index + window < length {
            let median = sorted[sorted.len() / 2];
            deviations[index] = samples[index] - median;
        }
    }
    deviations
}

/// Put a value into an ordered list at its own place.
fn insert_ordered(values: &mut Vec<f64>, value: f64) {
    let position = values
        .binary_search_by(|probe| probe.total_cmp(&value))
        .unwrap_or_else(|position| position);
    values.insert(position, value);
}

/// Take a value out of an ordered list.
fn remove_ordered(values: &mut Vec<f64>, value: f64) {
    if let Ok(position) = values.binary_search_by(|probe| probe.total_cmp(&value)) {
        values.remove(position);
    }
}

/// The spread of a set of deviations.
///
/// The deviations of a clean waveform sit at nothing for most of the track
/// and stand up sharply where the waveform turns over, so the middle of
/// them says nothing about the spread. The scale is therefore read from
/// the loudest of them, the level below which ninety-nine of every hundred
/// sit, and it falls back to the mean square of the set when even that is
/// nothing.
fn robust_scale(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut magnitudes: Vec<f64> = values.iter().map(|value| value.abs()).collect();
    magnitudes.sort_by(f64::total_cmp);
    let position = (magnitudes.len() * 99 / 100).min(magnitudes.len() - 1);
    let scale = magnitudes[position];
    if scale > 0.0 {
        return scale;
    }
    let sum: f64 = values.iter().map(|value| value * value).sum();
    (sum / values.len() as f64).sqrt()
}

/// The deviation of every sample from the linear prediction of the samples
/// before it.
///
/// The prediction is carried forward on the repaired signal: a sample that
/// reads as an impulse is handed to the next prediction by its own
/// prediction rather than by itself, so one click does not run into the
/// samples that follow it.
fn prediction_deviations(
    samples: &[f64],
    model: &[f64],
    order: usize,
    scale: f64,
    threshold: f64,
    floor: f64,
) -> Vec<f64> {
    let length = samples.len();
    let mut deviations = vec![0.0; length];
    let mut history: Vec<f64> = Vec::with_capacity(order);
    for index in 0..length {
        if index < order {
            history.push(samples[index]);
            continue;
        }
        let mut predicted = 0.0;
        for step in 1..=order {
            predicted += model[step - 1] * history[history.len() - step];
        }
        let residual = samples[index] - predicted;
        deviations[index] = residual;
        let repaired = if residual.abs() > floor && residual.abs() > threshold * scale {
            predicted
        } else {
            samples[index]
        };
        history.push(repaired);
    }
    deviations
}

/// The linear predictor of a sound track.
///
/// The predictor is fitted on the autocorrelation of the samples that do
/// not look like impulses, so a few clicks cannot bend the model. The fit
/// is repeated on the cleaned set until the outliers are out of it.
fn fit_predictor(samples: &[f64], order: usize) -> Option<Vec<f64>> {
    let length = samples.len();
    if order == 0 || length < 4 * order + 8 {
        return None;
    }
    let mut coefficients = correlation_predictor(samples, order, &(0..length).collect::<Vec<usize>>());
    for _ in 0..3 {
        let Some(current) = coefficients.clone() else {
            break;
        };
        let residuals = prediction_residuals(samples, &current, order);
        let scale = robust_scale(&residuals);
        if scale <= 0.0 {
            break;
        }
        let limit = 6.0 * scale;
        let kept: Vec<usize> = (0..length)
            .filter(|index| residuals[*index].abs() <= limit)
            .collect();
        if kept.len() < 4 * order + 8 {
            break;
        }
        coefficients = correlation_predictor(samples, order, &kept);
    }
    coefficients
}

/// The predictor coefficients of the given samples, from their
/// autocorrelation.
fn correlation_predictor(
    samples: &[f64],
    order: usize,
    keep: &[usize],
) -> Option<Vec<f64>> {
    if keep.len() < order + 2 {
        return None;
    }
    let mut correlation = vec![0.0; order + 1];
    for index in keep {
        if *index < order {
            continue;
        }
        for lag in 0..=order {
            correlation[lag] += samples[*index] * samples[*index - lag];
        }
    }
    for value in &mut correlation {
        *value /= keep.len() as f64;
    }
    levinson(&correlation, order)
}

/// The predictor coefficients of an autocorrelation, by the recursion of
/// Levinson and Durbin. The reflection coefficients are held inside the
/// unit circle, so the predictor stays stable.
fn levinson(correlation: &[f64], order: usize) -> Option<Vec<f64>> {
    if correlation.is_empty() || correlation[0] <= 0.0 {
        return None;
    }
    let mut coefficients = vec![0.0; order + 1];
    coefficients[0] = 1.0;
    let mut error = correlation[0];
    for step in 1..=order {
        let mut sum = 0.0;
        for lag in 1..step {
            sum += coefficients[lag] * correlation[step - lag];
        }
        let mut reflection = (correlation[step] - sum) / error;
        if !reflection.is_finite() {
            return None;
        }
        reflection = reflection.clamp(-0.999, 0.999);
        let previous = coefficients.clone();
        coefficients[step] = reflection;
        for lag in 1..step {
            coefficients[lag] = previous[lag] - reflection * previous[step - lag];
        }
        error *= 1.0 - reflection * reflection;
        if error <= 0.0 {
            return None;
        }
    }
    Some(coefficients[1..].to_vec())
}

/// The residuals of a predictor over a sound track.
fn prediction_residuals(samples: &[f64], model: &[f64], order: usize) -> Vec<f64> {
    let length = samples.len();
    let mut residuals = vec![0.0; length];
    for index in order..length {
        let mut predicted = 0.0;
        for step in 1..=order {
            predicted += model[step - 1] * samples[index - step];
        }
        residuals[index] = samples[index] - predicted;
    }
    residuals
}

/// Rebuild a run of damaged samples by a cubic curve through the clean
/// samples on either side of it.
fn rebuild_by_curve(samples: &mut [f64], start: usize, end: usize) {
    let length = samples.len();
    if start == 0 || end >= length {
        // One side of the run has no anchor, so the nearest clean sample is
        // held across it.
        let value = if start == 0 {
            samples[end.min(length - 1)]
        } else {
            samples[start - 1]
        };
        for sample in samples.iter_mut().take(end).skip(start) {
            *sample = value;
        }
        return;
    }
    let left = start - 1;
    let right = end;
    let first = samples[left];
    let last = samples[right];
    let span = (right - left) as f64;
    let first_slope = if left > 0 {
        (samples[left] - samples[left - 1]) * span
    } else {
        0.0
    };
    let last_slope = if right + 1 < length {
        (samples[right + 1] - samples[right]) * span
    } else {
        0.0
    };
    for (offset, sample) in samples.iter_mut().take(end).skip(start).enumerate() {
        let t = (offset + 1) as f64 / span;
        let squared = t * t;
        let cubed = squared * t;
        let first_weight = 2.0 * cubed - 3.0 * squared + 1.0;
        let first_slope_weight = cubed - 2.0 * squared + t;
        let last_weight = -2.0 * cubed + 3.0 * squared;
        let last_slope_weight = cubed - squared;
        *sample = first_weight * first
            + first_slope_weight * first_slope
            + last_weight * last
            + last_slope_weight * last_slope;
    }
}

/// Rebuild a run of damaged samples from the linear prediction of the
/// signal.
fn rebuild_by_prediction(samples: &mut [f64], start: usize, end: usize, model: &[f64]) {
    let mut history: Vec<f64> = samples[..start].to_vec();
    for index in start..end {
        let mut predicted = 0.0;
        for step in 1..=model.len() {
            let position = index as i64 - step as i64;
            if position < 0 {
                break;
            }
            predicted += model[step - 1] * history[position as usize];
        }
        samples[index] = predicted;
        history.push(predicted);
    }
}

/// What the sibilance control did.
pub struct SibilanceOutcome {
    /// The number of samples in which the control held the band down.
    pub frames: usize,
    /// The largest reduction the control applied, in decibels.
    pub reduction_db: f64,
}

/// The coefficient of a one-pole smoother with the given time constant.
fn time_coefficient(milliseconds: f64, rate: f64) -> f64 {
    let seconds = (milliseconds / 1000.0).max(1e-6);
    1.0 - (-1.0 / (seconds * rate)).exp()
}

/// The sibilance control as a stage that carries its state from one buffer to
/// the next.
///
/// The rack holds this control over a whole sound track. A live capture
/// receives the voice in pieces, so the control is built here as a stage of
/// its own: the band filters, the measured level and the held reduction ride
/// across the pieces, and the control acts on the signal as one continuous
/// sound instead of restarting on every buffer.
pub struct SibilanceControl {
    /// The band below the split.
    low_first: Biquad,
    /// The band below the split, filtered a second time.
    low_second: Biquad,
    /// The band above the split.
    sibilance: Biquad,
    /// How quickly the control closes on a sibilant.
    attack: f64,
    /// How quickly the control lets go again.
    release: f64,
    /// How much of the controlled signal is kept.
    mix: f64,
    /// The level of the band above the split the control starts at.
    threshold_db: f64,
    /// The range of levels over which the control reaches its full reduction.
    range_db: f64,
    /// The largest reduction the control applies.
    max_reduction_db: f64,
    /// The measured level of the band above the split.
    envelope: f64,
    /// The reduction the control is holding.
    gain_db: f64,
}

impl SibilanceControl {
    /// A control that works to the given settings at the given rate.
    pub fn new(settings: &DeEsserSettings, rate: f64) -> Option<Self> {
        let quality = if settings.quality > 0.0 {
            settings.quality
        } else {
            BUTTERWORTH_QUALITY
        };
        let low_first = Biquad::low_pass(settings.split_hz, quality, rate).ok()?;
        let low_second = Biquad::low_pass(settings.split_hz, quality, rate).ok()?;
        let sibilance = Biquad::high_pass(settings.split_hz, quality, rate).ok()?;
        Some(Self {
            low_first,
            low_second,
            sibilance,
            attack: time_coefficient(settings.attack_ms, rate),
            release: time_coefficient(settings.release_ms, rate),
            mix: settings.mix.clamp(0.0, 1.0),
            threshold_db: settings.threshold_db,
            range_db: settings.range_db,
            max_reduction_db: settings.max_reduction_db,
            envelope: 0.0,
            gain_db: 0.0,
        })
    }

    /// Hold the sibilant band of the samples down.
    ///
    /// The samples are split in two at the split frequency: the body of the
    /// voice below it and the sibilance above it. The sibilance is measured
    /// in the band above the split and, when it stands above the threshold,
    /// that band is pulled down. The body of the voice is left alone, so it
    /// keeps its level while the hiss of the sibilance goes down with it.
    pub fn process(&mut self, samples: &mut [f64]) -> SibilanceOutcome {
        let mut outcome = SibilanceOutcome {
            frames: 0,
            reduction_db: 0.0,
        };
        for sample in samples.iter_mut() {
            let input = *sample;
            let low_pass = self.low_second.process(self.low_first.process(input));
            let high = input - low_pass;
            // The crossover cannot keep the body of the voice out of its own
            // high band, so the band that is measured is taken above the split
            // once more.
            let band = self.sibilance.process(high);
            let power = band * band;
            let coefficient = if power > self.envelope {
                self.attack
            } else {
                self.release
            };
            self.envelope += coefficient * (power - self.envelope);
            let level_db = 10.0 * self.envelope.max(1e-20).log10();
            let target = if self.range_db > 0.0 && level_db > self.threshold_db {
                ((level_db - self.threshold_db) / self.range_db).clamp(0.0, 1.0)
                    * self.max_reduction_db
            } else {
                0.0
            };
            let coefficient = if target > self.gain_db {
                self.attack
            } else {
                self.release
            };
            self.gain_db += coefficient * (target - self.gain_db);
            let gain = 10f64.powf(-self.gain_db / 20.0);
            // The meter follows the high band after the wet/dry blend.
            // With zero mix the detector can still run, but no cut is heard.
            let reduction = if self.mix == 1.0 {
                self.gain_db
            } else {
                -20.0 * ((1.0 - self.mix) + self.mix * gain).log10()
            };
            if reduction > 0.01 {
                outcome.frames += 1;
            }
            outcome.reduction_db = outcome.reduction_db.max(reduction);
            let controlled = low_pass + gain * high;
            *sample = self.mix * controlled + (1.0 - self.mix) * input;
        }
        outcome
    }
}

/// Hold the sibilant band of a sound track down.
///
/// The control is built for the whole track, so the rack keeps the behaviour
/// it has always had while the live chain drives the same control across the
/// pieces of a capture.
fn control_sibilance(samples: &mut [f64], settings: &DeEsserSettings, rate: f64) -> SibilanceOutcome {
    let Some(mut control) = SibilanceControl::new(settings, rate) else {
        return SibilanceOutcome {
            frames: 0,
            reduction_db: 0.0,
        };
    };
    control.process(samples)
}

/// A level the programme was measured at.
struct LevelReading {
    /// The level, in decibels below full scale.
    level_db: f64,
}

/// Measure the programme with the measurement the settings ask for.
fn measure_level(programme: &AudioProgram, settings: &LevelerSettings, rate: f64) -> LevelReading {
    match settings.measure {
        LevelMeasure::Rms => {
            let mut sum = 0.0;
            let mut count = 0usize;
            for index in 0..programme.channel_count() {
                if let Ok(samples) = programme.channel(index) {
                    for sample in samples {
                        sum += sample * sample;
                    }
                    count += samples.len();
                }
            }
            let mean_square = if count == 0 {
                0.0
            } else {
                sum / count as f64
            };
            LevelReading {
                level_db: 10.0 * mean_square.max(1e-20).log10(),
            }
        }
        LevelMeasure::Loudness => LevelReading {
            level_db: measure_loudness(programme, rate),
        },
    }
}

/// The loudness of a programme in loudness units.
///
/// The programme is weighted with the published filter, cut into blocks of
/// four tenths of a second that overlap by three quarters, and the blocks
/// are gated twice: first by the absolute gate and then by a gate ten
/// units below the average of the blocks that passed the first one.
fn measure_loudness(programme: &AudioProgram, rate: f64) -> f64 {
    let (shelf, rumble) = weighting_filters(rate);
    let mut weighted: Vec<Vec<f64>> = Vec::new();
    for index in 0..programme.channel_count() {
        let Ok(samples) = programme.channel(index) else {
            continue;
        };
        let mut first = shelf;
        let mut second = rumble;
        let mut channel = Vec::with_capacity(samples.len());
        for sample in samples {
            let value = second.process(first.process(*sample));
            channel.push(value);
        }
        weighted.push(channel);
    }
    if weighted.is_empty() {
        return ABSOLUTE_GATE;
    }
    let length = weighted.iter().map(|channel| channel.len()).min().unwrap_or(0);
    let block = ((rate * BLOCK_TENTHS as f64) / 10.0).round() as usize;
    if block == 0 || length < block {
        return ABSOLUTE_GATE;
    }
    let hop = (block / 4).max(1);
    let mut blocks: Vec<f64> = Vec::new();
    let mut start = 0;
    while start + block <= length {
        let mut sum = 0.0;
        for channel in &weighted {
            for sample in &channel[start..start + block] {
                sum += sample * sample;
            }
        }
        blocks.push(sum / (block as f64 * weighted.len() as f64));
        start += hop;
    }
    if blocks.is_empty() {
        return ABSOLUTE_GATE;
    }
    let gated: Vec<f64> = blocks
        .iter()
        .copied()
        .filter(|value| loudness_of(*value) > ABSOLUTE_GATE)
        .collect();
    if gated.is_empty() {
        return ABSOLUTE_GATE;
    }
    let mean = gated.iter().sum::<f64>() / gated.len() as f64;
    let threshold = loudness_of(mean) - RELATIVE_GATE_STEP;
    let kept: Vec<f64> = blocks
        .iter()
        .copied()
        .filter(|value| loudness_of(*value) > threshold)
        .collect();
    if kept.is_empty() {
        return ABSOLUTE_GATE;
    }
    loudness_of(kept.iter().sum::<f64>() / kept.len() as f64)
}

/// The loudness of a mean square, in loudness units.
pub(crate) fn loudness_of(mean_square: f64) -> f64 {
    LOUDNESS_OFFSET + 10.0 * mean_square.max(1e-20).log10()
}

/// The two sections of the published loudness weighting, built for the rate
/// the programme runs at.
pub(crate) fn weighting_filters(rate: f64) -> (Biquad, Biquad) {
    let shelf_k = (PI * SHELF_CUTOFF / rate).tan();
    let shelf_gain = 10f64.powf(SHELF_GAIN / 20.0);
    let shelf_body = shelf_gain.powf(0.4996667741545416);
    let shelf_a0 = 1.0 + shelf_k / SHELF_RESONANCE + shelf_k * shelf_k;
    let shelf = Biquad::new(
        (shelf_gain + shelf_body * shelf_k / SHELF_RESONANCE + shelf_k * shelf_k) / shelf_a0,
        2.0 * (shelf_k * shelf_k - shelf_gain) / shelf_a0,
        (shelf_gain - shelf_body * shelf_k / SHELF_RESONANCE + shelf_k * shelf_k) / shelf_a0,
        2.0 * (shelf_k * shelf_k - 1.0) / shelf_a0,
        (1.0 - shelf_k / SHELF_RESONANCE + shelf_k * shelf_k) / shelf_a0,
    );
    let rumble_k = (PI * RUMBLE_CUTOFF / rate).tan();
    let rumble_denominator = 1.0 + rumble_k / RUMBLE_RESONANCE + rumble_k * rumble_k;
    let rumble = Biquad::new(
        1.0,
        -2.0,
        1.0,
        2.0 * (rumble_k * rumble_k - 1.0) / rumble_denominator,
        (1.0 - rumble_k / RUMBLE_RESONANCE + rumble_k * rumble_k) / rumble_denominator,
    );
    (shelf, rumble)
}

/// The gain the leveler applies to bring the programme to its target.
fn level_gain(measured_db: f64, programme: &AudioProgram, settings: &LevelerSettings) -> f64 {
    if !measured_db.is_finite() || measured_db <= settings.silence_floor_dbfs {
        return 0.0;
    }
    let mut gain_db = (settings.target - measured_db).min(settings.max_boost_db);
    let mut peak = 0.0f64;
    for index in 0..programme.channel_count() {
        if let Ok(samples) = programme.channel(index) {
            for sample in samples {
                peak = peak.max(sample.abs());
            }
        }
    }
    if peak > 0.0 {
        let peak_db = 20.0 * peak.log10();
        if peak_db + gain_db > settings.ceiling_dbfs {
            gain_db = settings.ceiling_dbfs - peak_db;
        }
    }
    gain_db
}

/// Apply the gain of the leveler to a sound track, ramping it in so the
/// change of level does not click.
fn apply_gain(samples: &mut [f64], gain_db: f64, settings: &LevelerSettings, rate: f64) {
    if gain_db == 0.0 {
        return;
    }
    let target = 10f64.powf(gain_db / 20.0);
    let ramp = ((settings.ramp_ms / 1000.0) * rate).round() as usize;
    for (index, sample) in samples.iter_mut().enumerate() {
        let weight = if ramp == 0 {
            1.0
        } else {
            ((index as f64 + 1.0) / ramp as f64).min(1.0)
        };
        *sample *= 1.0 + (target - 1.0) * weight;
    }
}
