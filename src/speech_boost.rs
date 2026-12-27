//! Owned derivation of a speech-boost audio track.
//!
//! A soundtrack is read, the part of it that carries speech is lifted and the
//! noise and music around speech are pulled down, and the result is written as
//! one more audio track beside the tracks that were already there. The source
//! tracks are only read, never written: the derivation adds a track and leaves
//! everything else in the output alone.
//!
//! Every number is deterministic arithmetic over samples already held in
//! memory. A two-pole band split decides which part of a channel carries speech
//! and which part does not, a peaking section lifts the dialogue band, and a
//! gate keyed on the measured speech evidence pulls the rest down. No outside
//! program, no hosted service and no random state takes part.
//!
//! The same chain runs over a finished soundtrack and over a live block of
//! samples, so an exported track and a recorded track are produced by one
//! implementation and not by two that have to be kept in step.

use crate::audio_mastering::{Section, Soundtrack, SpeechCleanup, SpeechFrontEnd};
use crate::disc::R;
use crate::media_pipeline::compute::{parallel_map, ComputeTopology};
use crate::media_pipeline::types::MemoryPolicy;
use std::collections::VecDeque;

fn active_topology() -> ComputeTopology {
    let policy = match crate::memory_budget::shared_config().mode {
        crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
        crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
        crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
    };
    ComputeTopology::discover(policy, crate::overrides::accelerators_enabled())
}

/// How much of the measured speech evidence a channel needs before the gate
/// holds it open. Below this the channel is treated as carrying no speech.
const SPEECH_EVIDENCE: f64 = 0.5;

/// The part of the speech evidence that comes from band concentration alone.
/// The rest comes from the envelope moving like speech rather than holding
/// like music, so steady content is never mistaken for a voice.
const BAND_EVIDENCE_SHARE: f64 = 0.35;

/// What one speech-boost derivation does.
///
/// Every field is a runtime setting. The defaults lift a dialogue band and
/// pull the noise and music around speech down by nine decibels; a reduction
/// of zero leaves a pure lift with nothing pulled down.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechBoostSettings {
    /// Whether the extra track is written at all.
    pub enabled: bool,
    /// How far the dialogue band is lifted, in decibels.
    pub boost_db: f64,
    /// The centre of the dialogue band, in hertz.
    pub band_center_hz: f64,
    /// The width of the dialogue band, in hertz.
    pub band_width_hz: f64,
    /// How far the noise and music around speech are pulled down, in decibels.
    pub reduction_db: f64,
    /// The low edge of the band speech is judged in. Zero leaves it open.
    pub band_low_hz: f64,
    /// The high edge of the band speech is judged in. Zero leaves it open.
    pub band_high_hz: f64,
    /// The band ratio at or below which nothing counts as speech, in decibels.
    pub gate_floor_db: f64,
    /// The band ratio at or above which everything counts as speech, in decibels.
    pub gate_ceiling_db: f64,
    /// How long one measurement frame is, in milliseconds.
    pub analysis_ms: f64,
    /// How many milliseconds of envelope movement are judged together.
    pub modulation_window_ms: f64,
    /// The envelope movement at or below which content counts as music.
    pub modulation_floor: f64,
    /// The envelope movement at or above which content counts as speech.
    pub modulation_ceiling: f64,
    /// How fast the gate opens, in milliseconds.
    pub attack_ms: f64,
    /// How fast the gate closes, in milliseconds.
    pub release_ms: f64,
    /// A high-pass that removes subsonic content. Zero leaves it off.
    pub rumble_cutoff_hz: f64,
    /// The frequency of the mains hum. Zero leaves it off.
    pub hum_frequency_hz: f64,
    /// How many harmonics of the hum are removed along with it.
    pub hum_harmonics: usize,
    /// How narrow the hum cut is.
    pub hum_resonance: f64,
    /// The band the presence lift is centred on. Zero leaves it off.
    pub presence_frequency_hz: f64,
    /// How much the presence band is lifted, in decibels.
    pub presence_gain_db: f64,
    /// A fixed gain applied to the finished track, in decibels.
    pub trim_db: f64,
    /// The name the extra track carries in the output.
    pub name: String,
    /// The language the extra track is labelled with.
    pub language: [u8; 3],
}

impl Default for SpeechBoostSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            boost_db: 6.0,
            band_center_hz: 1_800.0,
            band_width_hz: 2_400.0,
            reduction_db: 9.0,
            band_low_hz: 120.0,
            band_high_hz: 8_000.0,
            gate_floor_db: -6.0,
            gate_ceiling_db: 6.0,
            analysis_ms: 10.0,
            modulation_window_ms: 120.0,
            modulation_floor: 0.08,
            modulation_ceiling: 0.25,
            attack_ms: 20.0,
            release_ms: 200.0,
            rumble_cutoff_hz: 0.0,
            hum_frequency_hz: 0.0,
            hum_harmonics: 2,
            hum_resonance: 20.0,
            presence_frequency_hz: 0.0,
            presence_gain_db: 0.0,
            trim_db: 0.0,
            name: "Speech Boost".into(),
            language: *b"eng",
        }
    }
}

impl SpeechBoostSettings {
    /// The clean-up the derivation applies before it lifts anything.
    ///
    /// The rumble removal, the hum notches and the presence lift are the ones
    /// file speech clean-up already owns, so they are reused rather than built
    /// a second time.
    fn cleanup(&self) -> SpeechCleanup {
        SpeechCleanup {
            rumble_cutoff: self.rumble_cutoff_hz,
            hum_frequency: self.hum_frequency_hz,
            hum_harmonics: self.hum_harmonics,
            hum_resonance: self.hum_resonance,
            presence_frequency: self.presence_frequency_hz,
            presence_gain: self.presence_gain_db,
            ..SpeechCleanup::default()
        }
    }
}

/// What one derivation measured while it ran.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechBoostReport {
    /// How many measurement frames the derivation ran over.
    pub frames: usize,
    /// How many of those frames carried speech.
    pub speech_frames: usize,
    /// The mean speech evidence across every frame and channel.
    pub mean_activity: f64,
    /// The loudest sample the source carried, in decibels relative to full scale.
    pub peak_before_db: f64,
    /// The loudest sample the finished track carries, in decibels.
    pub peak_after_db: f64,
    /// The fixed gain the derivation applied, in decibels.
    pub trim_db: f64,
}

/// One channel of a speech-boost derivation.
///
/// The chain is held in one place so that a finished soundtrack and a live
/// block of samples take exactly the same path through it: the clean-up the
/// file workflow already owns, a band split that separates speech from the
/// noise and music around it, a lift on the dialogue band, and a gate that
/// pulls the rest down wherever no speech was measured.
struct SpeechBoostChannel {
    front: SpeechFrontEnd,
    band_low: Option<Section>,
    band_high: Option<Section>,
    lift: Option<Section>,
    analysis_samples: usize,
    frame_samples: usize,
    band_energy: f64,
    total_energy: f64,
    activity: f64,
    band_gain: f64,
    rest_gain: f64,
    envelope: VecDeque<f64>,
    modulation_window: usize,
    attack: f64,
    release: f64,
    reduction_db: f64,
    gate_floor_db: f64,
    gate_ceiling_db: f64,
    modulation_floor: f64,
    modulation_ceiling: f64,
    trim: f64,
    frames: usize,
    speech_frames: usize,
    activity_sum: f64,
    peak_before: f64,
    peak_after: f64,
}

/// What one channel measured.
struct ChannelMeasurement {
    frames: usize,
    speech_frames: usize,
    activity_sum: f64,
    peak_before: f64,
    peak_after: f64,
}

fn clamp01(value: f64) -> f64 {
    value.clamp(0.0, 1.0)
}

fn decibels(amplitude: f64) -> f64 {
    20.0 * (amplitude.max(f64::EPSILON)).log10()
}

fn frame_samples(millis: f64, sample_rate: u32) -> usize {
    ((millis * f64::from(sample_rate)) / 1_000.0).round().max(1.0) as usize
}

/// The one-pole coefficient that moves a smoothed value a given share of the
/// way towards a new target over one frame.
fn smoothing_coefficient(frame_ms: f64, time_ms: f64) -> f64 {
    (frame_ms / (frame_ms + time_ms.max(f64::EPSILON))).clamp(f64::EPSILON, 1.0)
}

impl SpeechBoostChannel {
    fn new(settings: &SpeechBoostSettings, sample_rate: u32) -> Self {
        let rate = f64::from(sample_rate);
        let front = SpeechFrontEnd::new(&settings.cleanup(), sample_rate);
        let band_low = (settings.band_low_hz > 0.0 && settings.band_low_hz < rate / 2.0)
            .then(|| Section::high_pass(settings.band_low_hz, rate));
        let band_high = (settings.band_high_hz > 0.0 && settings.band_high_hz < rate / 2.0)
            .then(|| Section::low_pass(settings.band_high_hz, rate));
        let lift = (settings.band_center_hz > 0.0
            && settings.band_center_hz < rate / 2.0
            && settings.boost_db != 0.0)
            .then(|| {
                Section::peaking(
                    settings.band_center_hz,
                    (settings.band_center_hz / settings.band_width_hz).max(0.1),
                    settings.boost_db,
                    rate,
                )
            });
        let analysis_ms = settings.analysis_ms;
        let analysis_samples = frame_samples(analysis_ms, sample_rate);
        Self {
            front,
            band_low,
            band_high,
            lift,
            analysis_samples,
            frame_samples: 0,
            band_energy: 0.0,
            total_energy: 0.0,
            activity: 0.0,
            band_gain: 10f64.powf(-settings.reduction_db / 20.0),
            rest_gain: 10f64.powf(-settings.reduction_db / 20.0),
            envelope: VecDeque::new(),
            modulation_window: (settings.modulation_window_ms / analysis_ms)
                .round()
                .max(2.0) as usize,
            attack: smoothing_coefficient(analysis_ms, settings.attack_ms),
            release: smoothing_coefficient(analysis_ms, settings.release_ms),
            reduction_db: settings.reduction_db,
            gate_floor_db: settings.gate_floor_db,
            gate_ceiling_db: settings.gate_ceiling_db,
            modulation_floor: settings.modulation_floor,
            modulation_ceiling: settings.modulation_ceiling,
            trim: 10f64.powf(settings.trim_db / 20.0),
            frames: 0,
            speech_frames: 0,
            activity_sum: 0.0,
            peak_before: 0.0,
            peak_after: 0.0,
        }
    }

    /// Push one block of one channel through the chain and get the boosted
    /// block back. The block may be any length; the chain carries its state.
    fn process(&mut self, samples: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(samples.len());
        for sample in samples {
            let value = f64::from(*sample);
            self.peak_before = self.peak_before.max(value.abs());
            let shaped = self.front.process(value);
            let mut band = shaped;
            if let Some(section) = self.band_low.as_mut() {
                band = section.process(band);
            }
            if let Some(section) = self.band_high.as_mut() {
                band = section.process(band);
            }
            let rest = shaped - band;
            let mut lifted = band;
            if let Some(section) = self.lift.as_mut() {
                lifted = section.process(band);
            }
            self.band_energy += band * band;
            self.total_energy += shaped * shaped;
            let value = (lifted * self.band_gain + rest * self.rest_gain) * self.trim;
            self.peak_after = self.peak_after.max(value.abs());
            out.push(value as f32);
            self.frame_samples += 1;
            if self.frame_samples >= self.analysis_samples {
                self.close_frame();
            }
        }
        out
    }

    /// Turn one finished measurement frame into the speech evidence it
    /// supports and move the gate towards it.
    fn close_frame(&mut self) {
        self.frame_samples = 0;
        let band = self.band_energy;
        let total = self.total_energy;
        self.band_energy = 0.0;
        self.total_energy = 0.0;
        let rest = (total - band).max(0.0);
        let ratio = 10.0 * ((band + f64::EPSILON).log10() - (rest + f64::EPSILON).log10());
        let band_evidence = clamp01((ratio - self.gate_floor_db) / (self.gate_ceiling_db - self.gate_floor_db));
        let envelope = ((band + rest) / self.analysis_samples as f64).sqrt();
        self.envelope.push_back(envelope);
        if self.envelope.len() > self.modulation_window {
            self.envelope.pop_front();
        }
        let syllabic = if self.envelope.len() >= 2 {
            let mean = self.envelope.iter().sum::<f64>() / self.envelope.len() as f64;
            let variance = self.envelope.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>()
                / self.envelope.len() as f64;
            let depth = variance.sqrt() / mean.max(f64::EPSILON);
            clamp01(
                (depth - self.modulation_floor)
                    / (self.modulation_ceiling - self.modulation_floor),
            )
        } else {
            0.0
        };
        let evidence = band_evidence * (BAND_EVIDENCE_SHARE + (1.0 - BAND_EVIDENCE_SHARE) * syllabic);
        let coefficient = if evidence > self.activity {
            self.attack
        } else {
            self.release
        };
        self.activity += (evidence - self.activity) * coefficient;
        self.band_gain = 10f64.powf(-self.reduction_db * (1.0 - self.activity) / 20.0);
        self.frames += 1;
        self.activity_sum += self.activity;
        if self.activity >= SPEECH_EVIDENCE {
            self.speech_frames += 1;
        }
    }

    fn measurement(&self) -> ChannelMeasurement {
        ChannelMeasurement {
            frames: self.frames,
            speech_frames: self.speech_frames,
            activity_sum: self.activity_sum,
            peak_before: self.peak_before,
            peak_after: self.peak_after,
        }
    }
}

/// A speech-boost derivation held over the channels of one soundtrack.
///
/// This is the live form of the chain: a block of interleaved samples goes in
/// and the boosted block of the same geometry comes out. A recording pushes
/// each block of captured audio through it as it arrives.
pub struct SpeechBoostStream {
    channels: Vec<SpeechBoostChannel>,
    width: usize,
}

impl SpeechBoostStream {
    /// A derivation over `channels` channels of audio at `sample_rate`.
    pub fn new(settings: &SpeechBoostSettings, sample_rate: u32, channels: usize) -> Self {
        let width = channels.max(1);
        Self {
            channels: (0..width)
                .map(|_| SpeechBoostChannel::new(settings, sample_rate))
                .collect(),
            width,
        }
    }

    /// Push one block of interleaved samples through the derivation.
    pub fn process(&mut self, interleaved: &[f32]) -> Vec<f32> {
        let width = self.width;
        let frames = interleaved.len() / width;
        let mut shaped = vec![0.0f32; frames * width];
        if frames == 0 {
            return shaped;
        }
        let mut per_channel = vec![Vec::with_capacity(frames); width];
        for frame in 0..frames {
            for channel in 0..width {
                per_channel[channel].push(interleaved[frame * width + channel]);
            }
        }
        for (index, channel) in self.channels.iter_mut().enumerate() {
            let boosted = channel.process(&per_channel[index]);
            for (frame, value) in boosted.iter().enumerate() {
                shaped[frame * width + index] = *value;
            }
        }
        shaped
    }
}

/// Derive the extra speech-boost track from one soundtrack.
///
/// Every channel is judged and shaped on its own, so the channels run
/// independently across the cores the machine exposes and the result is
/// assembled in a fixed order. The finished track carries the geometry of the
/// source and the name and language the settings ask for.
pub fn boost(
    track: &Soundtrack,
    settings: &SpeechBoostSettings,
) -> R<(Soundtrack, SpeechBoostReport)> {
    validate(settings, track.sample_rate)?;
    if track.frames() == 0 {
        return Err("The soundtrack holds no samples".into());
    }
    let channels: Vec<usize> = (0..track.channels).collect();
    let extracted: Vec<Vec<f32>> = channels.iter().map(|&index| track.channel(index)).collect();
    let topology = active_topology();
    let (results, _) = parallel_map(&topology, "speech-boost", &channels, |&index| {
        let mut channel = SpeechBoostChannel::new(settings, track.sample_rate);
        let samples = channel.process(&extracted[index]);
        (samples, channel.measurement())
    });
    let width = track.channels;
    let frames = track.frames();
    let mut interleaved = vec![0.0f32; frames * width];
    let mut measured = ChannelMeasurement {
        frames: 0,
        speech_frames: 0,
        activity_sum: 0.0,
        peak_before: 0.0,
        peak_after: 0.0,
    };
    for (index, (samples, measurement)) in results.iter().enumerate() {
        for (frame, value) in samples.iter().enumerate() {
            interleaved[frame * width + index] = *value;
        }
        measured.frames = measured.frames.max(measurement.frames);
        measured.speech_frames += measurement.speech_frames;
        measured.activity_sum += measurement.activity_sum;
        measured.peak_before = measured.peak_before.max(measurement.peak_before);
        measured.peak_after = measured.peak_after.max(measurement.peak_after);
    }
    let mut finished = Soundtrack::new(track.sample_rate, width, interleaved);
    finished.name = settings.name.clone();
    finished.language = settings.language;
    let channels = width.max(1) as f64;
    let report = SpeechBoostReport {
        frames: measured.frames,
        speech_frames: (measured.speech_frames as f64 / channels).round() as usize,
        mean_activity: measured.activity_sum / (measured.frames.max(1) as f64 * channels),
        peak_before_db: decibels(measured.peak_before),
        peak_after_db: decibels(measured.peak_after),
        trim_db: settings.trim_db,
    };
    Ok((finished, report))
}

fn number(name: &str, value: f64) -> R<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(format!("Invalid {name}: expected a number"))
    }
}

fn positive(name: &str, value: f64) -> R<()> {
    number(name, value)?;
    if value > 0.0 {
        Ok(())
    } else {
        Err(format!("The {name} must be positive"))
    }
}

fn at_least(name: &str, value: f64, floor: f64) -> R<()> {
    number(name, value)?;
    if value >= floor {
        Ok(())
    } else {
        Err(format!("The {name} must be {floor} or more"))
    }
}

/// Refuse settings the chain cannot run with, before any track is read.
///
/// The refusals are structural: a band with no width, a gate whose ceiling
/// sits below its floor, a frame shorter than the movement it is meant to
/// measure. Nothing here is a cap on how loud or how far a setting may go.
pub fn validate_structure(settings: &SpeechBoostSettings) -> R<()> {
    number("boost_db", settings.boost_db)?;
    at_least("band_width_hz", settings.band_width_hz, f64::EPSILON)?;
    at_least("band_center_hz", settings.band_center_hz, f64::EPSILON)?;
    at_least("reduction_db", settings.reduction_db, 0.0)?;
    at_least("band_low_hz", settings.band_low_hz, 0.0)?;
    at_least("band_high_hz", settings.band_high_hz, 0.0)?;
    if settings.band_high_hz > 0.0 && settings.band_high_hz <= settings.band_low_hz {
        return Err("The band_high_hz must sit above the band_low_hz".into());
    }
    number("gate_floor_db", settings.gate_floor_db)?;
    number("gate_ceiling_db", settings.gate_ceiling_db)?;
    if settings.gate_ceiling_db <= settings.gate_floor_db {
        return Err("The gate_ceiling_db must sit above the gate_floor_db".into());
    }
    positive("analysis_ms", settings.analysis_ms)?;
    at_least(
        "modulation_window_ms",
        settings.modulation_window_ms,
        settings.analysis_ms,
    )?;
    at_least("modulation_floor", settings.modulation_floor, 0.0)?;
    positive("modulation_ceiling", settings.modulation_ceiling)?;
    if settings.modulation_ceiling <= settings.modulation_floor {
        return Err("The modulation_ceiling must sit above the modulation_floor".into());
    }
    positive("attack_ms", settings.attack_ms)?;
    positive("release_ms", settings.release_ms)?;
    at_least("rumble_cutoff_hz", settings.rumble_cutoff_hz, 0.0)?;
    at_least("hum_frequency_hz", settings.hum_frequency_hz, 0.0)?;
    if settings.hum_harmonics < 1 {
        return Err("The hum_harmonics must be one or more".into());
    }
    positive("hum_resonance", settings.hum_resonance)?;
    at_least("presence_frequency_hz", settings.presence_frequency_hz, 0.0)?;
    number("presence_gain_db", settings.presence_gain_db)?;
    number("trim_db", settings.trim_db)?;
    if settings.name.trim().is_empty() {
        return Err("The name must be non-empty text".into());
    }
    Ok(())
}

/// Refuse settings the chain cannot run with for a track at `sample_rate`.
///
/// On top of the structural refusals this refuses any frequency that sits at
/// or above the Nyquist limit of the track, because a filter built there has
/// nothing left to filter.
pub fn validate(settings: &SpeechBoostSettings, sample_rate: u32) -> R<()> {
    validate_structure(settings)?;
    let nyquist = f64::from(sample_rate) / 2.0;
    let below_nyquist = |name: &str, value: f64| -> R<()> {
        if value < nyquist {
            Ok(())
        } else {
            Err(format!(
                "The {name} must sit below the {nyquist} hertz Nyquist limit of this sample rate"
            ))
        }
    };
    for (name, value) in [
        ("band_center_hz", settings.band_center_hz),
        ("band_low_hz", settings.band_low_hz),
        ("band_high_hz", settings.band_high_hz),
        ("rumble_cutoff_hz", settings.rumble_cutoff_hz),
        ("hum_frequency_hz", settings.hum_frequency_hz),
        ("presence_frequency_hz", settings.presence_frequency_hz),
    ] {
        if value > 0.0 {
            below_nyquist(name, value)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, frames: usize, frequency: f64, amplitude: f32) -> Vec<f32> {
        (0..frames)
            .map(|index| {
                let value =
                    (2.0 * std::f64::consts::PI * frequency * index as f64 / f64::from(rate)).sin()
                        * f64::from(amplitude);
                value as f32
            })
            .collect()
    }

    #[test]
    fn a_lifted_band_comes_out_louder_than_the_source() {
        let settings = SpeechBoostSettings {
            boost_db: 12.0,
            reduction_db: 0.0,
            ..SpeechBoostSettings::default()
        };
        let source = Soundtrack::new(48_000, 1, tone(48_000, 48_000, 1_000.0, 0.1));
        let (boosted, report) = boost(&source, &settings).unwrap();
        let before = source.samples.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        let after = boosted.samples.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(after > before, "the lift must raise the peak: {report:?}");
        assert_eq!(boosted.frames(), source.frames());
    }

    /// The root-mean-square level of a block of samples.
    fn rms(samples: &[f32]) -> f64 {
        (samples
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum::<f64>()
            / samples.len().max(1) as f64)
            .sqrt()
    }

    /// A passage that holds steady carries no syllabic movement and is pulled
    /// down by the reduction; a passage that moves like speech is left alone.
    #[test]
    fn the_reduction_pulls_down_what_is_not_speech() {
        let rate: u32 = 48_000;
        let carrier = |index: usize| {
            (2.0 * std::f64::consts::PI * 1_000.0 * index as f64 / f64::from(rate)).sin()
        };
        let steady: Vec<f32> = (0..rate as usize)
            .map(|i| carrier(i) as f32 * 0.2)
            .collect();
        let speech: Vec<f32> = (0..rate as usize)
            .map(|i| {
                let movement =
                    0.5 + 0.5 * (2.0 * std::f64::consts::PI * 6.0 * i as f64 / f64::from(rate)).sin();
                carrier(i) as f32 * 0.2 * movement as f32
            })
            .collect();
        let plain = SpeechBoostSettings {
            reduction_db: 0.0,
            ..SpeechBoostSettings::default()
        };
        let reduced = SpeechBoostSettings::default();
        for (name, samples, expected_quieter) in [
            ("steady", &steady, true),
            ("speech", &speech, false),
        ] {
            let source = Soundtrack::new(rate, 1, samples.clone());
            let (left, _) = boost(&source, &plain).unwrap();
            let (right, report) = boost(&source, &reduced).unwrap();
            let half = left.samples.len() / 2;
            let left_rms = rms(&left.samples[half..]);
            let right_rms = rms(&right.samples[half..]);
            assert!(left_rms > 0.0, "{name} produced nothing");
            let quieter = right_rms < left_rms * 0.6;
            assert_eq!(
                quieter, expected_quieter,
                "{name}: plain={left_rms} reduced={right_rms} speech_frames={}",
                report.speech_frames
            );
        }
    }

    #[test]
    fn the_stream_and_the_soundtrack_path_agree() {
        let settings = SpeechBoostSettings::default();
        let left = tone(48_000, 4_800, 900.0, 0.2);
        let right = tone(48_000, 4_800, 1_400.0, 0.15);
        let interleaved: Vec<f32> = left
            .iter()
            .zip(right.iter())
            .flat_map(|(l, r)| [*l, *r])
            .collect();
        let mut stream = SpeechBoostStream::new(&settings, 48_000, 2);
        let live = stream.process(&interleaved);
        let source = Soundtrack::new(48_000, 2, interleaved);
        let (offline, _) = boost(&source, &settings).unwrap();
        assert_eq!(live.len(), offline.samples.len());
        for (live, offline) in live.iter().zip(offline.samples.iter()) {
            assert!(
                (live - offline).abs() < 1e-4,
                "the live and offline chains must agree: {live} vs {offline}"
            );
        }
    }

    #[test]
    fn a_band_with_no_width_is_refused() {
        let settings = SpeechBoostSettings {
            band_width_hz: 0.0,
            ..SpeechBoostSettings::default()
        };
        let error = validate(&settings, 48_000).unwrap_err();
        assert!(error.contains("band_width_hz"), "{error}");
    }

    #[test]
    fn a_gate_with_its_ceiling_below_its_floor_is_refused() {
        let settings = SpeechBoostSettings {
            gate_floor_db: 6.0,
            gate_ceiling_db: -6.0,
            ..SpeechBoostSettings::default()
        };
        let error = validate(&settings, 48_000).unwrap_err();
        assert!(error.contains("gate_ceiling_db"), "{error}");
    }

    #[test]
    fn a_band_above_the_nyquist_limit_is_refused() {
        let settings = SpeechBoostSettings {
            band_center_hz: 30_000.0,
            ..SpeechBoostSettings::default()
        };
        let error = validate(&settings, 48_000).unwrap_err();
        assert!(error.contains("Nyquist"), "{error}");
    }
}