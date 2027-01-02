//! The studio mixer, exercised through its own module.
//!
//! The module under test is pulled in directly, so the desk is driven the
//! way a host drives it: sources in, two mixes out, and the numbers the desk
//! reports checked against what the signal path has to produce.

use disc_library::memory_budget::{
    apply_shared_config, shared_status, BudgetConfig, Ceiling, ResourceMode, SharedBudgetTestGuard,
};
use disc_library::studio_audio_mixer::*;

const RATE: u32 = 48_000;

/// A tone of the given frequency, amplitude and phase.
fn tone(frames: usize, frequency_hz: f64, amplitude: f64, phase: f64) -> Vec<f64> {
    (0..frames)
        .map(|index| {
            amplitude
                * (2.0 * std::f64::consts::PI * frequency_hz * index as f64 / RATE as f64 + phase)
                    .sin()
        })
        .collect()
}

/// The same tone on both channels of a stereo block.
fn stereo_of(samples: &[f64]) -> Block {
    let mut interleaved = Vec::with_capacity(samples.len() * 2);
    for sample in samples {
        interleaved.push(*sample as f32);
        interleaved.push(*sample as f32);
    }
    Block::new(2, interleaved).expect("a stereo block")
}

/// The level of a block, in decibels below full scale.
fn level_db(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return f64::NEG_INFINITY;
    }
    let sum: f64 = samples
        .iter()
        .map(|sample| f64::from(*sample) * f64::from(*sample))
        .sum();
    20.0 * (sum / samples.len() as f64).sqrt().max(1e-12).log10()
}

/// The position of the largest sample of a block.
fn loudest_frame(samples: &[f32]) -> usize {
    let mut best = 0usize;
    let mut loudest = 0.0f32;
    for (index, sample) in samples.iter().enumerate() {
        if sample.abs() > loudest {
            loudest = sample.abs();
            best = index;
        }
    }
    best
}

/// A desk with one program bus and one monitor bus.
fn desk_with_two_buses() -> (Mixer, usize, usize) {
    let mut mixer = Mixer::new(RATE);
    let program = mixer
        .add_bus(BusSettings {
            name: "Program".to_string(),
            destination: Destination::Output,
            channels: 2,
            gain_db: 0.0,
            mute: false,
        })
        .expect("a program bus");
    let monitor = mixer
        .add_bus(BusSettings {
            name: "Monitor".to_string(),
            destination: Destination::Monitor,
            channels: 2,
            gain_db: 0.0,
            mute: false,
        })
        .expect("a monitor bus");
    (mixer, program, monitor)
}

#[test]
fn the_routing_matrix_keeps_the_two_mixes_apart() {
    let (mut mixer, program, monitor) = desk_with_two_buses();

    let mut first = TrackSettings::default();
    first.name = "First".to_string();
    first.gain_db = -6.0;
    first.routes = vec![
        Route::post_fader(program, 0.0),
        Route::pre_fader(monitor, 0.0),
    ];
    mixer.add_track(first).expect("the first track");

    let mut second = TrackSettings::default();
    second.name = "Second".to_string();
    second.routes = vec![Route::post_fader(program, 0.0)];
    mixer.add_track(second).expect("the second track");

    let frames = 256;
    let first_source = stereo_of(&vec![0.5; frames]);
    let second_source = stereo_of(&vec![0.25; frames]);
    let report = mixer
        .mix(&[first_source, second_source])
        .expect("a mix of two tracks");

    // The program bus takes both tracks after their faders, so the first
    // track arrives at its fader setting and the second at unity.
    let fader = 10f64.powf(-6.0 / 20.0);
    let program_level = 0.5 * fader + 0.25;
    for sample in report.output.samples() {
        assert!(
            (f64::from(*sample) - program_level).abs() < 1e-4,
            "the program mix holds {program_level}, found {sample}"
        );
    }

    // The monitor bus takes the first track before its fader, so the fader
    // does not reach the cue, and the second track does not reach it at all.
    for sample in report.monitor.samples() {
        assert!(
            (f64::from(*sample) - 0.5).abs() < 1e-4,
            "the monitor mix holds the pre-fader level, found {sample}"
        );
    }

    // The bus signals carry the same two numbers before they are folded into
    // their mixes.
    for sample in report.bus_signals[program].samples() {
        assert!(
            (f64::from(*sample) - program_level).abs() < 1e-4,
            "the program bus holds {program_level}, found {sample}"
        );
    }
    for sample in report.bus_signals[monitor].samples() {
        assert!(
            (f64::from(*sample) - 0.5).abs() < 1e-4,
            "the monitor bus holds 0.5, found {sample}"
        );
    }
}

#[test]
fn a_silent_track_and_a_muted_track_stay_out_of_the_mix() {
    let (mut mixer, program, _monitor) = desk_with_two_buses();

    let mut loud = TrackSettings::default();
    loud.name = "Loud".to_string();
    loud.routes = vec![Route::post_fader(program, 0.0)];
    mixer.add_track(loud).expect("the loud track");

    let mut muted = TrackSettings::default();
    muted.name = "Muted".to_string();
    muted.mute = true;
    muted.routes = vec![Route::post_fader(program, 0.0)];
    mixer.add_track(muted).expect("the muted track");

    let mut silent = TrackSettings::default();
    silent.name = "Silent".to_string();
    silent.routes = vec![Route::post_fader(program, 0.0)];
    mixer.add_track(silent).expect("the silent track");

    let frames = 64;
    let loud_source = stereo_of(&vec![0.5; frames]);
    let muted_source = stereo_of(&vec![0.75; frames]);
    let report = mixer
        .mix(&[loud_source, muted_source, Block::silent(2, frames)])
        .expect("a mix of three tracks");

    for sample in report.output.samples() {
        assert!(
            (f64::from(*sample) - 0.5).abs() < 1e-4,
            "the mix holds 0.5, found {sample}"
        );
    }
}

#[test]
fn the_sync_offset_places_the_source_on_the_timeline() {
    let frames = 1024;
    let mut samples = vec![0.0f64; frames];
    samples[240] = 1.0;
    let source = stereo_of(&samples);

    // Five milliseconds at forty-eight kilohertz is exactly two hundred and
    // forty samples, so the offsets land on whole samples.
    for (offset_ms, expected) in [(0.0, 240usize), (5.0, 480), (-5.0, 0)] {
        let mut mixer = Mixer::new(RATE);
        let bus = mixer.add_bus(BusSettings::default()).expect("a bus");
        let mut settings = TrackSettings::default();
        settings.sync_offset_ms = offset_ms;
        settings.routes = vec![Route::post_fader(bus, 0.0)];
        mixer.add_track(settings).expect("a track");

        let report = mixer.mix(&[source.clone()]).expect("a mix of one track");
        let peak = loudest_frame(report.output.samples()) / report.output.channels();
        assert_eq!(
            peak, expected,
            "an offset of {offset_ms} milliseconds places the source at frame {expected}"
        );
        let value = report.output.samples()[peak * report.output.channels()];
        assert!(
            (f64::from(value) - 1.0).abs() < 1e-6,
            "the source keeps its level, found {value}"
        );
    }
}

#[test]
fn a_delayed_source_lands_where_the_offset_asked_for() {
    let frames = 512;
    let samples: Vec<f64> = (0..frames)
        .map(|index| (index as f64 * 0.05).sin())
        .collect();
    let source = stereo_of(&samples);

    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("a bus");
    let mut settings = TrackSettings::default();
    settings.sync_offset_ms = 5.0;
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    mixer.add_track(settings).expect("a track");

    let report = mixer.mix(&[source]).expect("a mix of one track");
    let output = report.output.samples();
    let channels = report.output.channels();
    let delay = 240usize;
    for frame in 0..frames - delay {
        for channel in 0..channels {
            let delayed = f64::from(output[(frame + delay) * channels + channel]);
            let original = f64::from(samples[frame]);
            assert!(
                (delayed - original).abs() < 1e-6,
                "the delayed source at frame {} holds {original}, found {delayed}",
                frame + delay
            );
        }
    }
    for frame in 0..delay {
        assert_eq!(
            output[frame * channels],
            0.0,
            "the front of the delayed source is silent"
        );
    }
}

#[test]
fn the_equalizer_boosts_and_cuts_its_band() {
    let frames = RATE as usize;
    let source = stereo_of(&tone(frames, 1000.0, 0.5, 0.0));
    let input_level = level_db(source.samples());

    for (gain_db, expected) in [(6.0, input_level + 6.0), (-6.0, input_level - 6.0)] {
        let mut mixer = Mixer::new(RATE);
        let bus = mixer.add_bus(BusSettings::default()).expect("a bus");
        let mut settings = TrackSettings::default();
        settings.eq = EqSettings {
            bands: vec![
                EqBand::low_shelf(120.0, 0.0, 0.7071752369554193),
                EqBand::peaking(1000.0, gain_db, 1.0),
                EqBand::high_shelf(8000.0, 0.0, 0.7071752369554193),
            ],
        };
        settings.routes = vec![Route::post_fader(bus, 0.0)];
        mixer.add_track(settings).expect("a track");

        let report = mixer.mix(&[source.clone()]).expect("a mix of one track");
        // The second half of the block, so the filter has settled.
        let settled = &report.output.samples()[report.output.channels() * frames / 2..];
        let measured = level_db(settled);
        assert!(
            (measured - expected).abs() < 0.1,
            "a band at {gain_db} decibels holds {expected} decibels, found {measured}"
        );
    }
}

#[test]
fn an_equalizer_at_zero_holds_the_source_where_it_is() {
    let frames = RATE as usize;
    let source = stereo_of(&tone(frames, 1000.0, 0.5, 0.0));
    let input_level = level_db(source.samples());

    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("a bus");
    let mut settings = TrackSettings::default();
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    mixer.add_track(settings).expect("a track");

    let report = mixer.mix(&[source]).expect("a mix of one track");
    let measured = level_db(&report.output.samples()[report.output.channels() * frames / 2..]);
    assert!(
        (measured - input_level).abs() < 0.05,
        "the equalizer holds {input_level} decibels, found {measured}"
    );
}

#[test]
fn a_sidechain_key_ducks_the_track_it_drives() {
    let frames = RATE as usize;
    // The key is a low tone, so its peaks are wide enough for the key
    // follower to hold them.
    let key = stereo_of(&tone(frames, 50.0, 0.5, 0.0));
    let voice = stereo_of(&tone(frames, 1000.0, 0.5, 0.0));

    // The key sits six decibels below full scale, the duck starts twenty
    // decibels below it and follows a ratio of four, so the duck reaches
    // (6 - 20) * (1 - 1/4) = 10.5 decibels.
    let expected = 10.5;
    let ducked = ducked_level(&key, &voice, true);
    let plain = ducked_level(&key, &voice, false);
    assert!(
        (plain - ducked - expected).abs() < 0.5,
        "the duck holds {expected} decibels, found {}",
        plain - ducked
    );

    // A key that stays silent leaves the track where it was.
    let quiet_key = stereo_of(&vec![0.0; frames]);
    let with_quiet_key = ducked_level(&quiet_key, &voice, true);
    let without_key = ducked_level(&quiet_key, &voice, false);
    assert!(
        (with_quiet_key - without_key).abs() < 0.1,
        "a silent key holds the track where it was, found {}",
        with_quiet_key - without_key
    );
}

#[test]
fn the_sidechain_hold_keeps_the_duck_closed_after_the_key_goes_quiet() {
    let frames = RATE as usize;
    let half = frames / 2;
    // The key speaks for the first half second and falls silent for the
    // second. The voice plays throughout.
    let mut key_samples = tone(half, 50.0, 0.5, 0.0);
    key_samples.extend(std::iter::repeat(0.0).take(half));
    let key = stereo_of(&key_samples);
    let voice = stereo_of(&tone(frames, 1000.0, 0.5, 0.0));

    // The level of the voice during the silent half of the program, under a
    // duck with the given hold. The fast envelope release opens the duck
    // again the moment the hold runs out, so the two cases must separate.
    let silent_tail_level = |hold_ms: f64| -> f64 {
        let mut mixer = Mixer::new(RATE);
        let bus = mixer.add_bus(BusSettings::default()).expect("a bus");
        let mut key_track = TrackSettings::default();
        key_track.name = "Key".to_string();
        mixer.add_track(key_track).expect("the key track");
        let mut voice_track = TrackSettings::default();
        voice_track.name = "Voice".to_string();
        voice_track.routes = vec![Route::post_fader(bus, 0.0)];
        voice_track.compressor = Some(CompressorSettings {
            threshold_db: 0.0,
            ratio: 4.0,
            knee_db: 0.0,
            attack_ms: 5.0,
            release_ms: 120.0,
            makeup_db: 0.0,
            sidechain: Some(SidechainSettings {
                source_track: 0,
                threshold_db: -20.0,
                ratio: 4.0,
                depth_db: 12.0,
                attack_ms: 1.0,
                release_ms: 50.0,
                hold_ms,
            }),
        });
        mixer.add_track(voice_track).expect("the voice track");
        let report = mixer.mix(&[key.clone(), voice.clone()]).expect("a mix of two tracks");
        let samples = report.output.samples();
        // Measure the last quarter of the block: by then the key has been
        // silent for three quarters of a second.
        let start = samples.len() * 3 / 4;
        level_db(&samples[start..])
    };

    let held = silent_tail_level(2000.0);
    let released = silent_tail_level(0.0);
    // The key sits six decibels above the twenty-decibel threshold at a
    // ratio of four, so the duck closes (20 - 6) * (1 - 1/4) = 10.5
    // decibels. The held tail stays well below the voice alone, while the
    // released tail reopens to the voice itself.
    assert!(
        held < -12.0,
        "the held tail stays ducked, found {held} decibels"
    );
    assert!(
        released > -12.0,
        "the released tail reopens to the voice, found {released} decibels"
    );
    assert!(
        released - held > 5.0,
        "the hold keeps the duck closed: held {held} dB, released {released} dB"
    );
}

/// The level of the ducked track, with or without a key driving it.
fn ducked_level(key: &Block, voice: &Block, with_key: bool) -> f64 {
    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("a bus");

    let mut key_track = TrackSettings::default();
    key_track.name = "Key".to_string();
    mixer.add_track(key_track).expect("the key track");

    let mut voice_track = TrackSettings::default();
    voice_track.name = "Voice".to_string();
    voice_track.routes = vec![Route::post_fader(bus, 0.0)];
    voice_track.compressor = Some(CompressorSettings {
        threshold_db: 0.0,
        ratio: 4.0,
        knee_db: 0.0,
        attack_ms: 5.0,
        release_ms: 120.0,
        makeup_db: 0.0,
        sidechain: if with_key {
            Some(SidechainSettings {
                source_track: 0,
                threshold_db: -20.0,
                ratio: 4.0,
                depth_db: 12.0,
                attack_ms: 1.0,
                release_ms: 500.0,
                hold_ms: 0.0,
            })
        } else {
            None
        },
    });
    mixer.add_track(voice_track).expect("the voice track");

    let report = mixer
        .mix(&[key.clone(), voice.clone()])
        .expect("a mix of two tracks");
    level_db(report.output.samples())
}

#[test]
fn the_limiter_holds_the_true_peak_under_the_ceiling() {
    let frames = RATE as usize;
    // Twelve kilohertz at forty-eight kilohertz puts its peak between the
    // samples: the samples stay under the ceiling while the true peak does
    // not, so only a limiter that watches the true peak can hold the ceiling.
    let source = stereo_of(&tone(frames, 12000.0, 1.0, std::f64::consts::FRAC_PI_4));
    let ceiling_db = -2.0;
    let ceiling = 10f64.powf(ceiling_db / 20.0);

    let mut open = Mixer::new(RATE);
    let bus = open.add_bus(BusSettings::default()).expect("a bus");
    let mut settings = TrackSettings::default();
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    open.add_track(settings).expect("a track");
    let report = open.mix(&[source.clone()]).expect("a mix of one track");
    assert!(
        true_peak(&report.output) > ceiling,
        "the signal reaches over the ceiling, found {}",
        true_peak(&report.output)
    );
    assert!(
        report.output.peak() < ceiling,
        "the samples alone stay under the ceiling, found {}",
        report.output.peak()
    );

    let mut limited = Mixer::new(RATE);
    let bus = limited.add_bus(BusSettings::default()).expect("a bus");
    let mut settings = TrackSettings::default();
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    limited.add_track(settings).expect("a track");
    limited.set_output_limiter(Some(LimiterSettings {
        ceiling_db,
        lookahead_ms: 5.0,
        attack_ms: 0.5,
        release_ms: 80.0,
    }));
    let report = limited.mix(&[source]).expect("a mix of one track");
    let held = true_peak(&report.output);
    assert!(
        held <= ceiling * 1.001,
        "the limiter holds the true peak under {ceiling}, found {held}"
    );
    assert!(
        report.output_gain_reduction_db < -1.0,
        "the limiter reduced the signal, found {} decibels",
        report.output_gain_reduction_db
    );
}

#[test]
fn the_loudness_meter_reads_the_programme_level() {
    // A one kilohertz sine at twelve decibels below full scale reads twelve
    // loudness units, because the weighting curve is flat at that frequency.
    let frames = RATE as usize * 5;
    let amplitude = 10f64.powf(-12.0 / 20.0);
    let source = stereo_of(&tone(frames, 1000.0, amplitude, 0.0));

    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("a bus");
    let mut settings = TrackSettings::default();
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    mixer.add_track(settings).expect("a track");

    let report = mixer.mix(&[source]).expect("a mix of one track");
    let integrated = report
        .output_loudness
        .integrated_lufs
        .expect("an integrated reading");
    assert!(
        (integrated - (-12.0)).abs() < 0.2,
        "the programme reads {integrated} loudness units"
    );
    let momentary = report
        .output_loudness
        .momentary_lufs
        .expect("a momentary reading");
    assert!(
        (momentary - (-12.0)).abs() < 0.2,
        "the last four hundred milliseconds read {momentary} loudness units"
    );
}

#[test]
fn the_loudness_meter_follows_a_quiet_programme_down() {
    let frames = RATE as usize * 5;
    let amplitude = 10f64.powf(-30.0 / 20.0);
    let source = stereo_of(&tone(frames, 1000.0, amplitude, 0.0));

    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("a bus");
    let mut settings = TrackSettings::default();
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    mixer.add_track(settings).expect("a track");

    let report = mixer.mix(&[source]).expect("a mix of one track");
    let integrated = report
        .output_loudness
        .integrated_lufs
        .expect("an integrated reading");
    assert!(
        (integrated - (-30.0)).abs() < 0.2,
        "the programme reads {integrated} loudness units"
    );
}

#[test]
fn the_weighting_coefficients_reproduce_the_published_pair() {
    let (shelf, high_pass) = k_weighting_coefficients(RATE);
    // The published shelving filter at forty-eight kilohertz.
    let published = [1.53512485958697, -2.69169618940638, 1.19839281085285];
    for (index, expected) in published.iter().enumerate() {
        assert!(
            (shelf[index] - expected).abs() < 1e-9,
            "coefficient {index} holds {expected}, found {}",
            shelf[index]
        );
    }
    // The published high-pass filter at forty-eight kilohertz.
    let published = [1.0, -2.0, 1.0];
    for (index, expected) in published.iter().enumerate() {
        assert!(
            (high_pass[index] - expected).abs() < 1e-9,
            "coefficient {index} holds {expected}, found {}",
            high_pass[index]
        );
    }
}

#[test]
fn the_monitor_mix_carries_its_own_limiter_and_its_own_meter() {
    let (mut mixer, program, monitor) = desk_with_two_buses();
    let mut settings = TrackSettings::default();
    settings.routes = vec![
        Route::post_fader(program, 0.0),
        Route::post_fader(monitor, 0.0),
    ];
    mixer.add_track(settings).expect("a track");

    let frames = RATE as usize;
    let source = stereo_of(&tone(frames, 12000.0, 1.0, std::f64::consts::FRAC_PI_4));
    let ceiling_db = -6.0;
    let ceiling = 10f64.powf(ceiling_db / 20.0);

    mixer.set_monitor_limiter(Some(LimiterSettings {
        ceiling_db,
        lookahead_ms: 5.0,
        attack_ms: 0.5,
        release_ms: 80.0,
    }));
    let report = mixer.mix(&[source]).expect("a mix of one track");

    // The program mix carries no limiter of its own.
    assert!(
        true_peak(&report.output) > ceiling,
        "the program mix is left alone, found {}",
        true_peak(&report.output)
    );
    assert_eq!(report.output_gain_reduction_db, 0.0);

    // The monitor mix is held under its ceiling.
    assert!(
        true_peak(&report.monitor) <= ceiling * 1.001,
        "the monitor mix holds the ceiling, found {}",
        true_peak(&report.monitor)
    );
    assert!(
        report.monitor_gain_reduction_db < -1.0,
        "the monitor limiter reduced the signal, found {} decibels",
        report.monitor_gain_reduction_db
    );

    // Each mix is metered on its own, and the monitor limiter takes the
    // monitor mix down by what it reduced.
    let monitor_reading = report
        .monitor_loudness
        .integrated_lufs
        .expect("an integrated reading of the monitor mix");
    let program_reading = report
        .output_loudness
        .integrated_lufs
        .expect("an integrated reading of the program mix");
    assert!(
        (program_reading - monitor_reading + report.monitor_gain_reduction_db).abs() < 1.0,
        "the monitor mix reads {monitor_reading} loudness units against {program_reading}, reduced by {} decibels",
        report.monitor_gain_reduction_db
    );
}

#[test]
fn a_bus_fader_holds_the_bus_where_it_is() {
    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("a bus");
    let mut settings = TrackSettings::default();
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    mixer.add_track(settings).expect("a track");

    let frames = 128;
    let source = stereo_of(&vec![0.5; frames]);
    let report = mixer.mix(&[source.clone()]).expect("a mix of one track");
    for sample in report.output.samples() {
        assert!(
            (f64::from(*sample) - 0.5).abs() < 1e-4,
            "the bus holds 0.5, found {sample}"
        );
    }

    let mut faded = BusSettings::default();
    faded.gain_db = -6.0;
    mixer
        .set_bus_settings(bus, faded)
        .expect("the bus takes the new settings");
    let report = mixer.mix(&[source]).expect("a mix of one track");
    let fader = 10f64.powf(-6.0 / 20.0);
    for sample in report.output.samples() {
        assert!(
            (f64::from(*sample) - 0.5 * fader).abs() < 1e-4,
            "the faded bus holds {}, found {sample}",
            0.5 * fader
        );
    }
}

#[test]
fn the_desk_reports_its_own_shape_and_its_refusals() {
    let (mut mixer, program, _monitor) = desk_with_two_buses();
    assert_eq!(mixer.sample_rate(), RATE);
    assert_eq!(mixer.bus_count(), 2);

    let mut settings = TrackSettings::default();
    settings.name = "Voice".to_string();
    settings.routes = vec![Route::post_fader(program, 0.0)];
    let track = mixer.add_track(settings.clone()).expect("a track");
    assert_eq!(mixer.track_count(), 1);
    assert_eq!(
        mixer.track_settings(track).expect("the track").name,
        "Voice"
    );
    assert_eq!(
        mixer.bus_settings(program).expect("the bus").destination,
        Destination::Output
    );

    // A setting that names a bus the desk does not hold is refused.
    let mut broken = settings.clone();
    broken.routes = vec![Route::post_fader(99, 0.0)];
    mixer
        .set_track_settings(track, broken)
        .expect("the track takes the new settings");
    let report = mixer
        .mix(&[Block::silent(2, 8)])
        .expect_err("the desk refuses the bus");
    assert!(
        matches!(report, MixerError::UnknownBus { index: 99 }),
        "the desk refuses the bus, found {report:?}"
    );

    // A source that does not carry the channel count of its track is
    // refused.
    let report = mixer
        .mix(&[Block::silent(1, 8)])
        .expect_err("the desk refuses the channel count");
    assert!(
        matches!(report, MixerError::ChannelMismatch { track: 0, .. }),
        "the desk refuses the channel count, found {report:?}"
    );

    // More sources than tracks is refused.
    let report = mixer
        .mix(&[Block::silent(2, 8), Block::silent(2, 8)])
        .expect_err("the desk refuses the extra source");
    assert!(
        matches!(report, MixerError::TooManyInputs { .. }),
        "the desk refuses the extra source, found {report:?}"
    );

    // A track that does not exist is refused.
    let report = mixer
        .track_settings(7)
        .expect_err("the desk refuses the track");
    assert!(
        matches!(report, MixerError::UnknownTrack { index: 7 }),
        "the desk refuses the track, found {report:?}"
    );
}

#[test]
fn equalizer_accepts_more_than_three_bands() {
    let source = stereo_of(&tone(RATE as usize, 1000.0, 0.2, 0.0));
    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("bus");
    let mut settings = TrackSettings::default();
    settings.eq.bands = vec![EqBand::peaking(1000.0, 2.0, 1.0); 5];
    settings.routes.push(Route::post_fader(bus, 0.0));
    mixer.add_track(settings).expect("track");
    let report = mixer.mix(&[source.clone()]).expect("mix");
    assert!(level_db(report.output.samples()) > level_db(source.samples()) + 7.0);
}

#[test]
fn balance_and_constant_power_panning_shape_left_and_right_gains() {
    assert_eq!(PanLaw::ALL.len(), 3);
    assert_eq!(PanLaw::parse("constant_power"), Some(PanLaw::ConstantPower));
    assert_eq!(PanLaw::ConstantPower.as_str(), "constant_power");

    // Linear balance keeps unity at center and attenuates the opposite side.
    assert_eq!(pan_gains(0.0, PanLaw::Balance), (1.0, 1.0));
    assert_eq!(pan_gains(0.5, PanLaw::Balance), (0.5, 1.0));
    assert_eq!(pan_gains(-1.0, PanLaw::Balance), (1.0, 0.0));

    // Constant-power panning satisfies left^2 + right^2 == 1.0 across the sweep.
    for pan in [-1.0, -0.5, 0.0, 0.5, 1.0] {
        let (l, r) = pan_gains(pan, PanLaw::ConstantPower);
        let power = l * l + r * r;
        assert!(
            (power - 1.0).abs() < 1e-12,
            "constant-power pan at {pan} must preserve unit power, got {power}"
        );
    }

    // Unity-centered cosine balance is 0 dB at center and 0 at extremes.
    let (cl, cr) = pan_gains(0.0, PanLaw::EqualPowerBalance);
    assert!((cl - 1.0).abs() < 1e-12 && (cr - 1.0).abs() < 1e-12);
    let (rl, rr) = pan_gains(1.0, PanLaw::EqualPowerBalance);
    assert!(rl.abs() < 1e-12 && (rr - 1.0).abs() < 1e-12);

    // Mixer applies PanLaw::ConstantPower across stereo tracks.
    let frames = 256;
    let source = stereo_of(&vec![0.5; frames]);
    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("bus");
    let mut settings = TrackSettings::default();
    settings.pan = 0.0;
    settings.pan_law = PanLaw::ConstantPower;
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    mixer.add_track(settings).expect("track");
    let report = mixer.mix(&[source]).expect("mix");
    let expected = 0.5 * std::f64::consts::FRAC_1_SQRT_2;
    for &sample in report.output.samples() {
        assert!(
            (f64::from(sample) - expected).abs() < 1e-5,
            "constant-power center expected {expected}, found {sample}"
        );
    }
}

#[test]
fn stereo_to_mono_downmix_and_panning_on_mono_fold() {
    let frames = 256;
    let mut interleaved = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let l = 0.8 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / RATE as f64).sin();
        let r = 0.4 * (2.0 * std::f64::consts::PI * 880.0 * i as f64 / RATE as f64).sin();
        interleaved.push(l as f32);
        interleaved.push(r as f32);
    }
    let source = Block::new(2, interleaved.clone()).expect("stereo block");

    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("bus");
    let mut settings = TrackSettings::default();
    settings.mono_downmix = true;
    settings.pan = 0.0;
    settings.pan_law = PanLaw::Balance;
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    let track = mixer.add_track(settings.clone()).expect("track");

    let report = mixer.mix(&[source.clone()]).expect("mono downmix");
    for frame in 0..frames {
        let expected = 0.5 * (f64::from(interleaved[frame * 2]) + f64::from(interleaved[frame * 2 + 1]));
        let out_l = f64::from(report.output.samples()[frame * 2]);
        let out_r = f64::from(report.output.samples()[frame * 2 + 1]);
        assert!((out_l - expected).abs() < 1e-5);
        assert!((out_r - expected).abs() < 1e-5);
    }

    // Panning the mono-downmixed track hard right with constant power routes
    // the full mono sum to the right channel and silences the left channel.
    settings.pan = 1.0;
    settings.pan_law = PanLaw::ConstantPower;
    mixer.set_track_settings(track, settings).expect("update");
    let panned = mixer.mix(&[source]).expect("panned mono downmix");
    for frame in 0..frames {
        let expected = 0.5 * (f64::from(interleaved[frame * 2]) + f64::from(interleaved[frame * 2 + 1]));
        let out_l = f64::from(panned.output.samples()[frame * 2]);
        let out_r = f64::from(panned.output.samples()[frame * 2 + 1]);
        assert!(out_l.abs() < 1e-5, "left channel must be silent at pan=+1, got {out_l}");
        assert!((out_r - expected).abs() < 1e-5);
    }
}

#[test]
fn multichannel_5_1_and_7_1_balance_preserves_center_and_lfe() {
    let frames = 128;
    // 5.1 layout: FL, FR, FC, LFE, BL, BR
    let mut samples_51 = Vec::with_capacity(frames * 6);
    for _ in 0..frames {
        samples_51.extend_from_slice(&[0.6f32, 0.4, 0.8, 0.5, 0.3, 0.2]);
    }
    let block_51 = Block::new(6, samples_51).expect("5.1 block");

    let mut mixer = Mixer::new(RATE);
    let bus = mixer
        .add_bus(BusSettings {
            channels: 6,
            ..Default::default()
        })
        .expect("5.1 bus");
    let mut settings = TrackSettings::default();
    settings.channels = 6;
    settings.pan = 0.5;
    settings.pan_law = PanLaw::Balance;
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    mixer.add_track(settings).expect("5.1 track");

    let report = mixer.mix(&[block_51.clone()]).expect("5.1 balance mix");
    let out = report.output.samples();
    // FL and BL attenuate by 0.5; FR and BR stay 1.0; FC and LFE stay untouched at 1.0.
    assert!((f64::from(out[0]) - 0.30).abs() < 1e-5, "FL={}", out[0]);
    assert!((f64::from(out[1]) - 0.40).abs() < 1e-5, "FR={}", out[1]);
    assert!((f64::from(out[2]) - 0.80).abs() < 1e-5, "FC={}", out[2]);
    assert!((f64::from(out[3]) - 0.50).abs() < 1e-5, "LFE={}", out[3]);
    assert!((f64::from(out[4]) - 0.15).abs() < 1e-5, "BL={}", out[4]);
    assert!((f64::from(out[5]) - 0.20).abs() < 1e-5, "BR={}", out[5]);

    // 7.1 layout: FL, FR, FC, LFE, BL, BR, SL, SR
    let mut samples_71 = Vec::with_capacity(frames * 8);
    for _ in 0..frames {
        samples_71.extend_from_slice(&[0.6f32, 0.4, 0.8, 0.5, 0.3, 0.2, 0.7, 0.9]);
    }
    let block_71 = Block::new(8, samples_71).expect("7.1 block");
    let mut mixer71 = Mixer::new(RATE);
    let bus71 = mixer71
        .add_bus(BusSettings {
            channels: 8,
            ..Default::default()
        })
        .expect("7.1 bus");
    let mut s71 = TrackSettings::default();
    s71.channels = 8;
    s71.pan = -0.5;
    s71.pan_law = PanLaw::Balance;
    s71.routes = vec![Route::post_fader(bus71, 0.0)];
    mixer71.add_track(s71).expect("7.1 track");
    let r71 = mixer71.mix(&[block_71]).expect("7.1 balance mix");
    let o71 = r71.output.samples();
    assert!((f64::from(o71[0]) - 0.60).abs() < 1e-5);
    assert!((f64::from(o71[1]) - 0.20).abs() < 1e-5);
    assert!((f64::from(o71[2]) - 0.80).abs() < 1e-5, "FC preserved");
    assert!((f64::from(o71[3]) - 0.50).abs() < 1e-5, "LFE preserved");
    assert!((f64::from(o71[4]) - 0.30).abs() < 1e-5);
    assert!((f64::from(o71[5]) - 0.10).abs() < 1e-5);
    assert!((f64::from(o71[6]) - 0.70).abs() < 1e-5);
    assert!((f64::from(o71[7]) - 0.45).abs() < 1e-5);

    // ITU-R BS.775 5.1 mono downmix excludes LFE while preserving front/center/surrounds.
    let mono_from_51 = downmix_frame_to_mono(&[0.6, 0.4, 0.8, 10.0, 0.3, 0.2]);
    let expected_mono =
        0.5 * (0.6 + 0.4) + std::f64::consts::FRAC_1_SQRT_2 * 0.8 + 0.5 * std::f64::consts::FRAC_1_SQRT_2 * (0.3 + 0.2);
    assert!((mono_from_51 - expected_mono).abs() < 1e-9);
}

#[test]
fn smooth_runtime_transitions_eliminate_clicks_for_balance_mono_and_sync() {
    let block_frames = 960; // 20 ms at 48 kHz
    let mut proc = SourceBalanceSyncProcessor::new(
        2,
        RATE,
        SourceBalanceSyncConfig {
            balance: -1.0,
            pan_law: PanLaw::Balance,
            mono_downmix: false,
            sync_offset_ms: 0.0,
            smoothing_ms: 10.0,
        },
    )
    .expect("initial processor allocation must succeed");
    let make_block = |start: usize| -> Vec<f64> {
        let mut out = Vec::with_capacity(block_frames * 2);
        for i in 0..block_frames {
            let n = (start + i) as f64;
            let l = 0.7 * (2.0 * std::f64::consts::PI * 220.0 * n / RATE as f64).sin();
            let r = 0.7 * (2.0 * std::f64::consts::PI * 220.0 * n / RATE as f64).cos();
            out.push(l);
            out.push(r);
        }
        out
    };
    let mut b0 = make_block(0);
    let init_cfg = SourceBalanceSyncConfig {
        balance: -1.0,
        pan_law: PanLaw::Balance,
        mono_downmix: false,
        sync_offset_ms: 0.0,
        smoothing_ms: 10.0,
    };
    proc.process_interleaved_f64(&mut b0, 2, RATE, init_cfg, 0.0)
        .expect("initial zero-delay block");

    // Mid-stream jump: hard left -> hard right, constant-power, mono downmix on, +12 ms delay.
    let mut b1 = make_block(block_frames);
    let next_cfg = SourceBalanceSyncConfig {
        balance: 1.0,
        pan_law: PanLaw::ConstantPower,
        mono_downmix: true,
        sync_offset_ms: 12.0,
        smoothing_ms: 10.0,
    };
    proc.process_interleaved_f64(&mut b1, 2, RATE, next_cfg, 12.0)
        .expect("12 ms smooth delay transition");
    assert!(proc.held_delay_frames() > 500);
    let drained = proc
        .drain_interleaved_f64(64, next_cfg, 12.0)
        .expect("drain 64 frames");
    assert_eq!(drained.len(), 128);

    // Check continuity across the block boundary and throughout the transition window.
    let mut max_step_l = (b1[0] - b0[(block_frames - 1) * 2]).abs();
    let mut max_step_r = (b1[1] - b0[(block_frames - 1) * 2 + 1]).abs();
    for f in 1..block_frames {
        max_step_l = max_step_l.max((b1[f * 2] - b1[(f - 1) * 2]).abs());
        max_step_r = max_step_r.max((b1[f * 2 + 1] - b1[(f - 1) * 2 + 1]).abs());
    }
    // An unsmoothed hard step at 0.7 amplitude creates a ~0.7 discontinuity; smooth
    // 10 ms ramping keeps the maximum per-sample derivative tiny (< 0.05).
    assert!(
        max_step_l < 0.05 && max_step_r < 0.05,
        "smooth runtime transition must not click: max_step_l={max_step_l}, max_step_r={max_step_r}"
    );
}

#[test]
fn group_sync_delays_and_application_inputs_validate_cleanly() {
    let (master_align, delays) = compute_group_sync_delays(&[0.0, -30.0, 25.0], 10.0);
    assert!((master_align - (-20.0)).abs() < 1e-9);
    assert_eq!(delays, vec![30.0, 0.0, 55.0]);
    for (i, &orig) in [0.0, -30.0, 25.0].iter().enumerate() {
        assert!(((master_align + delays[i]) - (10.0 + orig)).abs() < 1e-9);
    }

    let valid_cfg = SourceBalanceSyncConfig {
        balance: -0.25,
        pan_law: PanLaw::ConstantPower,
        mono_downmix: true,
        sync_offset_ms: -45.0,
        smoothing_ms: 15.0,
    };
    assert!(valid_cfg.validate().is_ok());
    assert!(!valid_cfg.is_identity());
    assert!(SourceBalanceSyncConfig::default().is_identity());
    assert!(SourceBalanceSyncConfig { balance: 1.5, ..Default::default() }.validate().is_err());

    let parsed = application_inputs(
        r#"[{"label":"Game","executable":"game.exe","balance":-0.4,"pan_law":"constant_power","mono_downmix":true,"sync_offset_ms":-25.0}]"#,
    )
    .expect("valid application input with balance and sync");
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].balance, -0.4);
    assert_eq!(parsed[0].pan_law, PanLaw::ConstantPower);
    assert!(parsed[0].mono_downmix);
    assert_eq!(parsed[0].sync_offset_ms, -25.0);
    assert_eq!(parsed[0].target()["executable"], "game.exe");

    assert!(application_inputs(
        r#"[{"label":"Bad","executable":"bad.exe","balance":2.0}]"#
    )
    .is_err());

    // Verify mix_buses with runtime smoothing produces smooth output across blocks.
    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("bus");
    let mut settings = TrackSettings::default();
    settings.smoothing_ms = 5.0;
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    let t = mixer.add_track(settings.clone()).expect("track");
    let block = stereo_of(&vec![0.5; 256]);
    let b0 = mixer.mix_buses(&[block.clone()]).expect("first bus mix");
    settings.pan = 1.0;
    settings.pan_law = PanLaw::ConstantPower;
    mixer.set_track_settings(t, settings).expect("update track");
    let b1 = mixer.mix_buses(&[block]).expect("second bus mix");
    let step = (b1[0].samples()[0] - b0[0].samples()[510]).abs();
    assert!(step < 0.05, "mixer bus smoothing must avoid click, got {step}");
}

#[test]
fn sync_delay_enforces_active_memory_budget_and_recovers_without_fixed_cap() {
    let _guard = SharedBudgetTestGuard::lock();
    let ceiling = 16 * 1024 * 1024; // 16 MiB Standard ceiling
    apply_shared_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Bytes(ceiling),
        reserve: None,
    });

    // 1. A small valid offset succeeds and reserves live delay-line bytes in the R16 ledger.
    let mut proc_a = SourceBalanceSyncProcessor::new(
        2,
        RATE,
        SourceBalanceSyncConfig {
            sync_offset_ms: 50.0,
            smoothing_ms: 5.0,
            ..Default::default()
        },
    )
    .expect("50 ms stereo delay fits in 16 MiB");
    let reserved_a = proc_a.reserved_delay_bytes();
    assert!(
        reserved_a >= 38_400,
        "50 ms stereo f64 delay must reserve at least 38,400 bytes, got {reserved_a}"
    );
    assert!(
        shared_status().resident_system >= reserved_a,
        "shared R16 ledger must account for live delay-line reservation"
    );

    // 2. Requesting a 60 s stereo delay (~46 MiB) exceeds the 16 MiB Standard budget,
    // returns a scoped error, and preserves proc_a's prior 50 ms state untouched.
    let mut block = vec![0.25f64; 128 * 2];
    let err = proc_a
        .process_interleaved_f64(
            &mut block,
            2,
            RATE,
            SourceBalanceSyncConfig {
                sync_offset_ms: 60_000.0,
                smoothing_ms: 5.0,
                ..Default::default()
            },
            60_000.0,
        )
        .expect_err("60 s delay (~46 MiB) must be refused under 16 MiB Standard budget");
    assert!(
        err.contains("memory") || err.contains("budget"),
        "error must truthfully explain memory budget refusal: {err}"
    );
    assert_eq!(
        proc_a.held_delay_frames(),
        2_400,
        "refused delay increase must preserve prior 50 ms delay"
    );
    // Subsequent valid processing continues cleanly without corruption.
    proc_a
        .process_interleaved_f64(
            &mut block,
            2,
            RATE,
            SourceBalanceSyncConfig {
                sync_offset_ms: 50.0,
                smoothing_ms: 5.0,
                ..Default::default()
            },
            50.0,
        )
        .expect("processor must remain usable after scoped budget refusal");

    // 3. Multiple valid sources share the same active Standard budget:
    // 1 second of 48 kHz stereo f64 delay history is 768,000 bytes (~0.73 MiB).
    // Source 1 holds 12 s (~9.22 MB), so source 2 requesting 15 s (~11.52 MB;
    // combined ~20.74 MB > 16 MiB = 16.78 MB) is refused until source 1 shrinks.
    let mut src1 = SourceBalanceSyncProcessor::new(
        2,
        RATE,
        SourceBalanceSyncConfig {
            sync_offset_ms: 12_000.0,
            smoothing_ms: 0.0,
            ..Default::default()
        },
    )
    .expect("12 s delay (~9.22 MB) fits in 16 MiB");
    let src1_bytes = src1.reserved_delay_bytes();
    assert!(src1_bytes >= 9_000_000, "12 s stereo f64 delay must reserve > 9 MB, got {src1_bytes}");

    let err_second = SourceBalanceSyncProcessor::new(
        2,
        RATE,
        SourceBalanceSyncConfig {
            sync_offset_ms: 15_000.0,
            smoothing_ms: 0.0,
            ..Default::default()
        },
    )
    .expect_err("second source pushing combined residency (~20.7 MB) over 16 MiB must be refused");
    assert!(
        err_second.contains("memory") || err_second.contains("budget"),
        "{err_second}"
    );

    // Lowering src1 back to 0 ms immediately shrinks and returns its budget.
    let mut small = vec![0.0f64; 32 * 2];
    src1.process_interleaved_f64(
        &mut small,
        2,
        RATE,
        SourceBalanceSyncConfig {
            sync_offset_ms: 0.0,
            smoothing_ms: 0.0,
            ..Default::default()
        },
        0.0,
    )
    .expect("shrinking delay to 0 ms must succeed");
    assert!(
        src1.reserved_delay_bytes() < 4_096,
        "shrinking back to 0 ms must release delay bytes, got {}",
        src1.reserved_delay_bytes()
    );
    drop(src1);
    drop(proc_a);

    // 4. YOLO mode lifts software budget caps (no arbitrary fixed millisecond cap!):
    // a 30 s stereo delay (~23 MiB, larger than the prior 16 MiB Standard ceiling) succeeds.
    apply_shared_config(BudgetConfig {
        mode: ResourceMode::Yolo,
        ceiling: Ceiling::Bytes(ceiling),
        reserve: None,
    });
    let mut yolo_proc = SourceBalanceSyncProcessor::new(
        2,
        RATE,
        SourceBalanceSyncConfig {
            sync_offset_ms: 30_000.0,
            smoothing_ms: 0.0,
            ..Default::default()
        },
    )
    .expect("YOLO mode must allow delays exceeding the prior 16 MiB Standard ceiling");
    assert_eq!(yolo_proc.held_delay_frames(), 1_440_000);
    assert_eq!(
        yolo_proc.reserved_delay_bytes(),
        0,
        "YOLO mode lifts software ledger caps"
    );

    // 5. Even in YOLO mode, impossible finite offsets return a truthful scoped
    // allocation/overflow error without aborting or disturbing existing state.
    for huge_ms in [1e10_f64, 1e12_f64, 1e18_f64, f64::MAX] {
        let mut s = vec![0.1f64; 16 * 2];
        let huge_err = yolo_proc
            .process_interleaved_f64(
                &mut s,
                2,
                RATE,
                SourceBalanceSyncConfig {
                    sync_offset_ms: huge_ms,
                    smoothing_ms: 0.0,
                    ..Default::default()
                },
                huge_ms,
            )
            .expect_err("impossible finite delay must fail fallibly instead of aborting");
        assert!(
            huge_err.contains("overflow")
                || huge_err.contains("allocate")
                || huge_err.contains("capacity")
                || huge_err.contains("finite"),
            "unexpected error for {huge_ms}: {huge_err}"
        );
    }
    assert_eq!(
        yolo_proc.held_delay_frames(),
        1_440_000,
        "prior valid YOLO delay state must remain intact after fallible allocation error"
    );
}

#[test]
fn mixer_streaming_sync_delay_refuses_over_budget_and_preserves_state() {
    let _guard = SharedBudgetTestGuard::lock();
    apply_shared_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Bytes(16 * 1024 * 1024),
        reserve: None,
    });

    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("bus");
    let mut settings = TrackSettings::default();
    settings.smoothing_ms = 5.0;
    settings.sync_offset_ms = 10.0;
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    let t0 = mixer.add_track(settings.clone()).expect("10 ms track fits");

    let block = stereo_of(&vec![0.5; 128]);
    mixer.mix(&[block.clone()]).expect("initial mix succeeds");

    // Over-budget streaming delay on track 0 must fail cleanly and preserve track 0 settings.
    let mut too_large = settings.clone();
    too_large.sync_offset_ms = 60_000.0; // ~46 MiB > 16 MiB
    let err = mixer
        .set_track_settings(t0, too_large)
        .expect_err("60 s smoothed track delay must exceed 16 MiB Standard budget");
    assert!(matches!(err, MixerError::MemoryBudgetExceeded { .. }), "{err:?}");
    assert_eq!(mixer.track_settings(t0).unwrap().sync_offset_ms, 10.0);

    // Two tracks whose individual delays fit (~9.22 MB each < 16 MiB) fail when combined
    // in mix() (~18.43 MB > 16 MiB) because both streaming delay lines pin resident bytes
    // in the shared R16 ledger.
    let mut t1_settings = settings.clone();
    t1_settings.sync_offset_ms = 12_000.0;
    let t1 = mixer.add_track(t1_settings).expect("first 12 s track fits individually");
    let mut t0_large = settings.clone();
    t0_large.sync_offset_ms = 12_000.0;
    mixer
        .set_track_settings(t0, t0_large)
        .expect("second 12 s track fits individually before concurrent residency");
    let combined_err = mixer
        .mix(&[block.clone(), block.clone()])
        .expect_err("two concurrent 12 s stereo f64 delay lines (~18.4 MB) must exceed 16 MiB Standard budget");
    assert!(
        matches!(combined_err, MixerError::MemoryBudgetExceeded { .. }),
        "{combined_err:?}"
    );

    // Lowering track 1 back to 10 ms lets the desk recover cleanly.
    let mut recovered = settings;
    recovered.sync_offset_ms = 10.0;
    mixer.set_track_settings(t0, recovered.clone()).unwrap();
    mixer.set_track_settings(t1, recovered).unwrap();
    mixer
        .mix(&[block.clone(), block])
        .expect("mixer must recover cleanly after scoped budget refusal");
}
