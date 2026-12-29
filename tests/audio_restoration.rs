//! The proof that the restoration rack does what it says it does.
//!
//! Every stage is measured against a signal the test builds itself, so the
//! answer comes from the samples and not from the report the rack writes.

#[path = "../src/audio_restoration.rs"]
mod audio_restoration;

use audio_restoration::{
    interpolation_phases, AudioProgram, DenoiseMethod, ImpulseDetector, LevelMeasure,
    NoiseLearning, RestorationRack, RestorationSettings, LIMITER_GUARD, OVERSAMPLE_HALF,
    OVERSAMPLE_PHASES, OVERSAMPLE_WIDTH,
};

const RATE: u32 = 48_000;

/// The two radians of a full turn, used by the test signals.
const TAU: f64 = std::f64::consts::TAU;

/// The root-mean-square level of a set of samples.
fn rms(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|sample| sample * sample).sum();
    (sum / samples.len() as f64).sqrt()
}

/// The amplitude of a tone at a given frequency inside a set of samples.
///
/// The measurement is the discrete transform of the samples at exactly that
/// frequency, so a tone that sits on the frequency reads back its own
/// amplitude and nothing else does.
fn amplitude_at(samples: &[f64], frequency: f64, from: usize, count: usize) -> f64 {
    let end = (from + count).min(samples.len());
    if end <= from {
        return 0.0;
    }
    let mut real = 0.0;
    let mut imaginary = 0.0;
    for index in from..end {
        let phase = TAU * frequency * index as f64 / RATE as f64;
        real += samples[index] * phase.cos();
        imaginary -= samples[index] * phase.sin();
    }
    2.0 * real.hypot(imaginary) / (end - from) as f64
}

/// The signal-to-noise ratio of a restored signal against the clean signal
/// it came from, in decibels.
fn signal_to_noise(clean: &[f64], restored: &[f64]) -> f64 {
    let mut signal = 0.0;
    let mut noise = 0.0;
    for index in 0..clean.len().min(restored.len()) {
        signal += clean[index] * clean[index];
        let difference = restored[index] - clean[index];
        noise += difference * difference;
    }
    10.0 * (signal / noise.max(1e-30)).log10()
}

/// A voice-like signal: a harmonic stack under a syllable envelope, with
/// silence between the syllables so the denoiser has quiet frames to learn
/// the noise profile from.
fn voice_like(seconds: f64) -> Vec<f64> {
    let count = (RATE as f64 * seconds) as usize;
    let mut samples = vec![0.0; count];
    for index in 0..count {
        let time = index as f64 / RATE as f64;
        let mut value = 0.0;
        for harmonic in 1..=24usize {
            let frequency = 110.0 * harmonic as f64;
            if frequency >= RATE as f64 / 2.0 {
                break;
            }
            let amplitude = 1.0 / (harmonic as f64).powf(1.2);
            value += amplitude * (TAU * frequency * time).sin();
        }
        // A syllable of two hundred milliseconds in every four hundred.
        let phase = (time % 0.4) / 0.4;
        let envelope = if phase < 0.5 {
            0.5 * (1.0 - (TAU * phase / 0.5).cos())
        } else {
            0.0
        };
        samples[index] = value * envelope * 0.02;
    }
    samples
}

/// White noise of a given level, drawn from a fixed generator so the test
/// always sees the same noise.
fn white_noise(count: usize, level: f64) -> Vec<f64> {
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut samples = Vec::with_capacity(count);
    for _ in 0..count {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = ((state >> 11) as f64) / (1u64 << 53) as f64 * 2.0 - 1.0;
        samples.push(unit);
    }
    let measured = rms(&samples);
    let scale = if measured > 0.0 {
        level / measured
    } else {
        0.0
    };
    samples.iter().map(|sample| sample * scale).collect()
}

/// Settings with every stage but the one under test switched off.
fn quiet_settings() -> RestorationSettings {
    let mut settings = RestorationSettings::default();
    settings.de_click.enabled = false;
    settings.de_hum.enabled = false;
    settings.denoise.enabled = false;
    settings.de_esser.enabled = false;
    settings.leveler.enabled = false;
    settings
}

/// Run a programme through the rack and hand back the samples and the
/// report.
fn run(
    settings: RestorationSettings,
    samples: Vec<f64>,
) -> (Vec<f64>, audio_restoration::RestorationReport) {
    let mut programme = AudioProgram::mono(RATE, samples);
    let mut rack = RestorationRack::new(settings).expect("the settings must be accepted");
    let report = rack
        .process(&mut programme)
        .expect("the programme must run");
    let output = programme
        .channel(0)
        .expect("the programme carries a channel")
        .to_vec();
    (output, report)
}

#[test]
fn the_denoiser_lifts_a_noisy_voice_ten_decibels() {
    let clean = voice_like(2.0);
    let clean_level = rms(&clean);
    let noise = white_noise(clean.len(), clean_level / 4.0);
    let noisy: Vec<f64> = clean
        .iter()
        .zip(noise.iter())
        .map(|(sample, hiss)| sample + hiss)
        .collect();

    let mut settings = quiet_settings();
    settings.denoise.enabled = true;
    settings.denoise.method = DenoiseMethod::Wiener;
    settings.denoise.frame = 1024;
    settings.denoise.overlap = 4;
    settings.denoise.oversubtraction = 1.0;
    settings.denoise.floor = 0.02;
    settings.denoise.tracking = 0.85;
    let (restored, report) = run(settings, noisy.clone());

    let before = signal_to_noise(&clean, &noisy);
    let after = signal_to_noise(&clean, &restored);
    let improvement = after - before;
    assert!(
        improvement >= 10.0,
        "the denoiser must lift the signal by ten decibels, it lifted it by {improvement:.2} \
         (from {before:.2} to {after:.2})"
    );
    assert!(
        report.noise_frames > 0,
        "the denoiser must learn the noise profile from the quiet frames"
    );
    assert!(
        report.noise_profile_bins > 0,
        "the learned profile must hold the bins of the frame"
    );
}

#[test]
fn the_spectral_subtraction_lifts_the_same_voice() {
    let clean = voice_like(2.0);
    let clean_level = rms(&clean);
    let noise = white_noise(clean.len(), clean_level / 4.0);
    let noisy: Vec<f64> = clean
        .iter()
        .zip(noise.iter())
        .map(|(sample, hiss)| sample + hiss)
        .collect();

    let mut settings = quiet_settings();
    settings.denoise.enabled = true;
    settings.denoise.method = DenoiseMethod::SpectralSubtraction;
    settings.denoise.oversubtraction = 2.0;
    let (restored, _) = run(settings, noisy.clone());

    let improvement = signal_to_noise(&clean, &restored) - signal_to_noise(&clean, &noisy);
    assert!(
        improvement >= 10.0,
        "the spectral subtraction must lift the signal by ten decibels, it lifted it by \
         {improvement:.2}"
    );
}

#[test]
fn the_denoiser_leaves_a_clean_signal_alone() {
    let clean = voice_like(1.0);
    let mut settings = quiet_settings();
    settings.denoise.enabled = true;
    settings.denoise.method = DenoiseMethod::SpectralSubtraction;
    settings.denoise.oversubtraction = 0.0;
    let (restored, _) = run(settings, clean.clone());

    let mut largest = 0.0f64;
    for index in 0..clean.len() {
        largest = largest.max((restored[index] - clean[index]).abs());
    }
    assert!(
        largest < 1e-9,
        "a stage that takes nothing out must leave the signal as it was, it moved a sample by \
         {largest}"
    );
}

#[test]
fn the_noise_profile_can_be_learned_from_the_leading_samples() {
    let voice = voice_like(2.0);
    let level = rms(&voice);
    // The track opens with half a second of hiss on its own, so the
    // profile can be learned from the head instead of from the quiet
    // frames.
    let head = 24_000usize;
    let mut track = vec![0.0; head + voice.len()];
    let hiss = white_noise(track.len(), level / 4.0);
    track[..head].copy_from_slice(&hiss[..head]);
    for index in 0..voice.len() {
        track[head + index] = voice[index] + hiss[head + index];
    }

    let mut settings = quiet_settings();
    settings.denoise.enabled = true;
    settings.denoise.method = DenoiseMethod::Wiener;
    settings.denoise.learning = NoiseLearning::LeadingSamples { count: head };
    settings.denoise.frame = 1024;
    settings.denoise.overlap = 4;
    settings.denoise.oversubtraction = 1.5;
    settings.denoise.floor = 0.02;
    settings.denoise.tracking = 0.85;
    let (restored, report) = run(settings, track.clone());

    let before = signal_to_noise(&voice, &track[head..]);
    let after = signal_to_noise(&voice, &restored[head..]);
    assert!(
        after - before >= 10.0,
        "a profile learned from the leading samples must lift the signal by ten decibels, it \
         lifted it by {:.2}",
        after - before
    );
    assert!(
        report.noise_frames > 0,
        "the denoiser must learn the profile from the frames the settings point at"
    );
}

#[test]
fn the_notch_bank_takes_the_mains_hum_out_and_keeps_the_tone() {
    let count = (RATE as f64 * 3.0) as usize;
    let hum: Vec<f64> = (0..count)
        .map(|index| {
            let time = index as f64 / RATE as f64;
            0.4 * (TAU * 1000.0 * time).sin()
                + 0.25 * (TAU * 60.0 * time).sin()
                + 0.15 * (TAU * 120.0 * time).sin()
                + 0.1 * (TAU * 180.0 * time).sin()
        })
        .collect();

    let mut settings = quiet_settings();
    settings.de_hum.enabled = true;
    settings.de_hum.base_hz = 60.0;
    settings.de_hum.harmonics = 3;
    settings.de_hum.bandwidth_hz = 2.0;
    let (restored, report) = run(settings, hum.clone());

    for frequency in [60.0, 120.0, 180.0] {
        let before = amplitude_at(&hum, frequency, 0, count);
        let after = amplitude_at(&restored, frequency, 0, count);
        let attenuation = 20.0 * (before / after.max(1e-12)).log10();
        assert!(
            attenuation >= 25.0,
            "the hum at {frequency} hertz must fall by twenty-five decibels, it fell by \
             {attenuation:.2}"
        );
    }

    let before = amplitude_at(&hum, 1000.0, 0, count);
    let after = amplitude_at(&restored, 1000.0, 0, count);
    let change = 20.0 * (before / after).log10();
    assert!(
        change.abs() < 0.1,
        "the tone at a thousand hertz must survive the notches, it moved by {change:.4} decibels"
    );
    assert_eq!(
        report.hum_notches, 3,
        "the bank holds one notch per harmonic"
    );
    assert_eq!(
        report.hum_frequencies_hz,
        vec![60.0, 120.0, 180.0],
        "the notches sit on the harmonics of the mains frequency"
    );
}

#[test]
fn the_notch_bank_follows_the_harmonics_it_is_asked_for() {
    let count = (RATE as f64 * 2.0) as usize;
    let hum: Vec<f64> = (0..count)
        .map(|index| {
            let time = index as f64 / RATE as f64;
            0.3 * (TAU * 50.0 * time).sin()
                + 0.2 * (TAU * 150.0 * time).sin()
                + 0.1 * (TAU * 250.0 * time).sin()
        })
        .collect();

    let mut settings = quiet_settings();
    settings.de_hum.enabled = true;
    settings.de_hum.base_hz = 50.0;
    settings.de_hum.harmonics = 5;
    settings.de_hum.bandwidth_hz = 3.0;
    let (restored, report) = run(settings, hum.clone());

    for frequency in [50.0, 150.0, 250.0] {
        let before = amplitude_at(&hum, frequency, 0, count);
        let after = amplitude_at(&restored, frequency, 0, count);
        let attenuation = 20.0 * (before / after.max(1e-12)).log10();
        assert!(
            attenuation >= 25.0,
            "the hum at {frequency} hertz must fall by twenty-five decibels, it fell by \
             {attenuation:.2}"
        );
    }
    assert_eq!(
        report.hum_notches, 5,
        "the bank holds every harmonic asked for"
    );
}

#[test]
fn the_impulse_repair_finds_every_click_and_puts_the_signal_back() {
    let count = (RATE as f64 * 1.0) as usize;
    let clean: Vec<f64> = (0..count)
        .map(|index| {
            let time = index as f64 / RATE as f64;
            0.5 * (TAU * 200.0 * time).sin()
        })
        .collect();
    let clicks = [12_000usize, 24_000, 36_000];
    let mut damaged = clean.clone();
    for position in clicks {
        damaged[position] += 0.8;
    }

    let mut settings = quiet_settings();
    settings.de_click.enabled = true;
    settings.de_click.detector = ImpulseDetector::Both;
    let (restored, report) = run(settings, damaged.clone());

    assert_eq!(
        report.clicks_repaired,
        clicks.len(),
        "the repair must find every click that was planted, it found {}",
        report.clicks_repaired
    );

    // The repair touches the damaged samples and nothing else.
    for index in 0..count {
        let near_a_click = clicks.iter().any(|position| {
            let distance = (*position as i64 - index as i64).abs();
            distance <= 1
        });
        if !near_a_click {
            assert!(
                (restored[index] - damaged[index]).abs() < 1e-12,
                "the repair moved the clean sample at {index}"
            );
        }
    }

    // The clicks themselves are gone: what is left sits on the clean signal.
    let mut largest = 0.0f64;
    for position in clicks {
        largest = largest.max((restored[position] - clean[position]).abs());
    }
    assert!(
        largest < 0.01,
        "the rebuilt clicks must sit on the clean signal, the largest error was {largest}"
    );
    let error = rms(&restored
        .iter()
        .zip(clean.iter())
        .map(|(restored, clean)| restored - clean)
        .collect::<Vec<f64>>());
    assert!(
        error < 0.002,
        "the rebuilt signal must sit on the clean signal, the error was {error}"
    );
}

#[test]
fn the_impulse_repair_reads_a_thump_as_a_pop() {
    let count = (RATE as f64 * 1.0) as usize;
    let clean: Vec<f64> = (0..count)
        .map(|index| {
            let time = index as f64 / RATE as f64;
            0.4 * (TAU * 150.0 * time).sin()
        })
        .collect();
    let mut damaged = clean.clone();
    // A thump five samples long, the shape a tape splice leaves behind.
    for offset in 0..5 {
        damaged[20_000 + offset] += 0.6;
    }

    let mut settings = quiet_settings();
    settings.de_click.enabled = true;
    let (restored, report) = run(settings, damaged.clone());

    assert_eq!(
        report.pops_repaired, 1,
        "a thump must be read as one pop, the repair read {}",
        report.pops_repaired
    );
    assert_eq!(report.clicks_repaired, 0, "a thump is not a click");
    let mut largest = 0.0f64;
    for offset in 0..5 {
        largest = largest.max((restored[20_000 + offset] - clean[20_000 + offset]).abs());
    }
    assert!(
        largest < 0.05,
        "the rebuilt thump must sit on the clean signal, the largest error was {largest}"
    );
}

#[test]
fn the_impulse_repair_can_read_the_impulses_on_its_own() {
    let count = (RATE as f64 * 1.0) as usize;
    let clean: Vec<f64> = (0..count)
        .map(|index| {
            let time = index as f64 / RATE as f64;
            0.5 * (TAU * 200.0 * time).sin()
        })
        .collect();
    let clicks = [12_000usize, 24_000];
    let mut damaged = clean.clone();
    for position in clicks {
        damaged[position] += 0.8;
    }

    let mut settings = quiet_settings();
    settings.de_click.enabled = true;
    settings.de_click.detector = ImpulseDetector::LinearPrediction;
    let (restored, report) = run(settings, damaged.clone());

    assert_eq!(
        report.clicks_repaired,
        clicks.len(),
        "the prediction alone must find every click that was planted, it found {}",
        report.clicks_repaired
    );
    let mut largest = 0.0f64;
    for position in clicks {
        largest = largest.max((restored[position] - clean[position]).abs());
    }
    assert!(
        largest < 0.01,
        "the rebuilt clicks must sit on the clean signal, the largest error was {largest}"
    );
}

#[test]
fn the_sibilance_control_holds_the_hiss_band_down() {
    let count = (RATE as f64 * 2.0) as usize;
    let track: Vec<f64> = (0..count)
        .map(|index| {
            let time = index as f64 / RATE as f64;
            let mut value = 0.2 * (TAU * 300.0 * time).sin();
            if (0.5..1.5).contains(&time) {
                value += 0.25 * (TAU * 8000.0 * time).sin();
            }
            value
        })
        .collect();

    let mut settings = quiet_settings();
    settings.de_esser.enabled = true;
    settings.de_esser.split_hz = 4000.0;
    settings.de_esser.threshold_db = -30.0;
    settings.de_esser.range_db = 6.0;
    settings.de_esser.max_reduction_db = 12.0;
    let (restored, report) = run(settings, track.clone());

    let from = (0.8 * RATE as f64) as usize;
    let length = (0.4 * RATE as f64) as usize;
    let before = amplitude_at(&track, 8000.0, from, length);
    let after = amplitude_at(&restored, 8000.0, from, length);
    let attenuation = 20.0 * (before / after.max(1e-12)).log10();
    assert!(
        attenuation >= 8.0,
        "the sibilance must fall by at least eight decibels, it fell by {attenuation:.2}"
    );
    assert!(
        report.sibilance_reduction_db > 8.0,
        "the control must report the reduction it applied, it reported {}",
        report.sibilance_reduction_db
    );

    let before = amplitude_at(&track, 300.0, 0, count);
    let after = amplitude_at(&restored, 300.0, 0, count);
    let change = 20.0 * (before / after).log10();
    assert!(
        change.abs() < 0.2,
        "the body of the voice must keep its level, it moved by {change:.4} decibels"
    );
}

#[test]
fn the_sibilance_control_leaves_a_voice_without_hiss_alone() {
    let count = (RATE as f64 * 1.0) as usize;
    let voice: Vec<f64> = (0..count)
        .map(|index| {
            let time = index as f64 / RATE as f64;
            0.3 * (TAU * 220.0 * time).sin()
        })
        .collect();

    let mut settings = quiet_settings();
    settings.de_esser.enabled = true;
    let (restored, report) = run(settings, voice.clone());

    let mut largest = 0.0f64;
    for index in 0..count {
        largest = largest.max((restored[index] - voice[index]).abs());
    }
    assert!(
        largest < 1e-9,
        "a signal without sibilance must pass through untouched, it moved a sample by {largest}"
    );
    assert_eq!(
        report.sibilance_frames, 0,
        "the control must not act on a signal without sibilance"
    );
}

#[test]
fn the_leveler_brings_the_programme_to_its_target() {
    let count = (RATE as f64 * 2.0) as usize;
    let track: Vec<f64> = (0..count)
        .map(|index| {
            let time = index as f64 / RATE as f64;
            0.1 * (TAU * 440.0 * time).sin()
        })
        .collect();
    let before = 20.0 * rms(&track).log10();

    let mut settings = quiet_settings();
    settings.leveler.enabled = true;
    settings.leveler.measure = LevelMeasure::Rms;
    settings.leveler.target = -16.0;
    settings.leveler.ceiling_dbfs = -1.0;
    let (restored, report) = run(settings, track.clone());

    let after = 20.0 * rms(&restored).log10();
    assert!(
        (after + 16.0).abs() < 0.2,
        "the programme must land on the target, it landed on {after:.2} decibels"
    );
    assert!(
        (report.gain_db - (after - before)).abs() < 0.2,
        "the reported gain must match the level the programme moved by"
    );
    let peak = restored
        .iter()
        .fold(0.0f64, |largest, value| largest.max(value.abs()));
    assert!(
        20.0 * peak.log10() <= -1.0 + 1e-6,
        "the programme must stay under the peak ceiling, its peak was {}",
        20.0 * peak.log10()
    );
}

#[test]
fn the_leveler_reads_the_loudness_of_the_programme() {
    let count = (RATE as f64 * 3.0) as usize;
    let track: Vec<f64> = (0..count)
        .map(|index| {
            let time = index as f64 / RATE as f64;
            0.05 * (TAU * 1000.0 * time).sin()
        })
        .collect();

    let mut settings = quiet_settings();
    settings.leveler.enabled = true;
    settings.leveler.measure = LevelMeasure::Loudness;
    settings.leveler.target = -23.0;
    settings.leveler.ceiling_dbfs = -1.0;
    let (restored, report) = run(settings, track.clone());

    assert!(
        (report.level_out_db + 23.0).abs() < 0.3,
        "the programme must land on the loudness target, it landed on {}",
        report.level_out_db
    );
    assert!(
        report.gain_db > 0.0,
        "a quiet programme must be lifted, the leveler lifted it by {}",
        report.gain_db
    );
    assert!(
        rms(&restored) > rms(&track),
        "the lifted programme must be louder than the one it came from"
    );
}

#[test]
fn the_leveler_leaves_a_silent_programme_alone() {
    let count = (RATE as f64) as usize;
    let silence = vec![0.0; count];

    let mut settings = quiet_settings();
    settings.leveler.enabled = true;
    settings.leveler.target = -16.0;
    let (restored, report) = run(settings, silence.clone());

    assert!(
        restored.iter().all(|sample| *sample == 0.0),
        "silence must stay silent"
    );
    assert_eq!(report.gain_db, 0.0, "silence must not be lifted");
}

#[test]
fn the_rack_restores_every_channel_the_same_way() {
    let count = (RATE as f64) as usize;
    let left: Vec<f64> = (0..count)
        .map(|index| {
            let time = index as f64 / RATE as f64;
            0.4 * (TAU * 300.0 * time).sin()
        })
        .collect();
    let mut right = left.clone();
    right[500] += 0.7;

    let mut settings = RestorationSettings::default();
    settings.de_click.enabled = true;
    settings.de_hum.enabled = false;
    settings.denoise.enabled = false;
    settings.de_esser.enabled = false;
    settings.leveler.enabled = false;

    let mut programme = AudioProgram::new(RATE, 2).expect("two channels");
    programme
        .set_channel(0, left.clone())
        .expect("the first channel");
    programme
        .set_channel(1, right.clone())
        .expect("the second channel");
    let mut rack = RestorationRack::new(settings.clone()).expect("the settings must be accepted");
    rack.process(&mut programme)
        .expect("the programme must run");

    let restored_left = programme.channel(0).expect("the first channel").to_vec();
    let restored_right = programme.channel(1).expect("the second channel").to_vec();

    // The first channel carries no click, so it must come through the
    // repair untouched.
    let mut largest = 0.0f64;
    for index in 0..count {
        largest = largest.max((restored_left[index] - left[index]).abs());
    }
    assert!(
        largest < 1e-12,
        "a channel without a click must come through the repair untouched, it moved a sample by \
         {largest}"
    );

    // The second channel must come out the same as the first one would
    // have come out with the same click in it.
    let mut single = AudioProgram::mono(RATE, right.clone());
    let mut rack = RestorationRack::new(settings).expect("the settings must be accepted");
    rack.process(&mut single).expect("the programme must run");
    let single = single.channel(0).expect("the channel").to_vec();
    let mut difference = 0.0f64;
    for index in 0..count {
        difference = difference.max((restored_right[index] - single[index]).abs());
    }
    assert!(
        difference < 1e-12,
        "a channel must not be changed by the channel beside it, they differ by {difference}"
    );
}

#[test]
fn the_programme_carries_its_own_rate_and_channels() {
    let mut programme = AudioProgram::new(RATE, 1).expect("the programme must be built");
    assert_eq!(programme.sample_rate(), RATE);
    assert_eq!(programme.channel_count(), 1);
    programme
        .set_channel(0, vec![0.0; 1_000])
        .expect("the first channel");
    programme.add_channel(vec![0.0; 400]);
    assert_eq!(programme.channel_count(), 2);
    assert_eq!(
        programme.length(),
        400,
        "the length of a programme is the length of its shortest channel"
    );
    assert!(
        programme.channel(2).is_err(),
        "a programme must refuse a channel it does not carry"
    );
}

#[test]
fn the_settings_are_checked_before_the_rack_runs() {
    let mut settings = RestorationSettings::default();
    settings.denoise.overlap = 0;
    assert!(
        RestorationRack::new(settings).is_err(),
        "a frame that overlaps nothing must be refused"
    );

    let mut settings = RestorationSettings::default();
    settings.de_hum.base_hz = 0.0;
    assert!(
        RestorationRack::new(settings).is_err(),
        "a mains frequency of zero must be refused"
    );

    let mut settings = RestorationSettings::default();
    settings.leveler.ceiling_dbfs = 1.0;
    assert!(
        RestorationRack::new(settings).is_err(),
        "a peak ceiling above full scale must be refused"
    );
}

#[test]
fn the_rack_holds_the_settings_it_runs_with() {
    let mut rack = RestorationRack::new(quiet_settings()).expect("the settings must be accepted");
    assert!(
        !rack.settings().de_esser.enabled,
        "the rack must run with the settings it was built with"
    );
    rack.settings_mut().de_esser.enabled = true;
    assert!(
        rack.settings().de_esser.enabled,
        "a change to the settings must be held by the rack"
    );

    // A rack whose settings are broken after it was built must refuse to
    // run rather than run with them.
    rack.settings_mut().denoise.overlap = 0;
    let mut programme = AudioProgram::mono(RATE, vec![0.0; 1_000]);
    assert!(
        rack.process(&mut programme).is_err(),
        "a rack must refuse to run with settings it cannot run"
    );
}

#[test]
fn the_true_peak_kernel_puts_the_peak_between_two_samples_back() {
    // A sine at a tenth of the rate puts its crest between two samples, so
    // the samples alone under-read the peak that is really there.
    let frequency = RATE as f64 * 0.1;
    let count = 4_096;
    let samples: Vec<f64> = (0..count)
        .map(|index| (TAU * frequency * index as f64 / RATE as f64).sin())
        .collect();
    let sample_peak = samples.iter().fold(0.0f64, |peak, s| peak.max(s.abs()));

    let phases = interpolation_phases();
    assert_eq!(phases.len(), OVERSAMPLE_PHASES);
    assert_eq!(phases[0].len(), OVERSAMPLE_WIDTH);
    let mut kernel_peak = 0.0f64;
    for phase in phases.iter() {
        for position in OVERSAMPLE_HALF..count - OVERSAMPLE_HALF {
            let mut value = 0.0f64;
            for (index, &tap) in phase.iter().enumerate() {
                let source = position as isize + index as isize - OVERSAMPLE_HALF as isize;
                value += tap * samples[source as usize];
            }
            kernel_peak = kernel_peak.max(value.abs());
        }
    }

    assert!(
        kernel_peak > sample_peak + 0.02,
        "the kernel must find the peak the samples miss, it found {kernel_peak} against {sample_peak}"
    );
    assert!(
        (kernel_peak - 1.0).abs() < 0.02,
        "the kernel must put the crest of the sine back where it belongs, it found {kernel_peak}"
    );
}

#[test]
fn the_limiter_guard_holds_the_ceiling_under_it() {
    for ceiling_db in [-1.0, -3.0, -6.0, -9.0] {
        let ceiling = 10f64.powf(ceiling_db / 20.0);
        let guarded = ceiling * LIMITER_GUARD;
        assert!(
            guarded < ceiling,
            "the guard must leave the ceiling under itself at {ceiling_db} dB"
        );
        assert!(
            guarded > ceiling * 0.97,
            "the guard must not throw away more than a twentieth of the ceiling at {ceiling_db} dB"
        );
    }
}
