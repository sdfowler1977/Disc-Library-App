//! The studio mixer, exercised through its own module.
//!
//! The module under test is pulled in directly, so the desk is driven the
//! way a host drives it: sources in, two mixes out, and the numbers the desk
//! reports checked against what the signal path has to produce.

pub use disc_library::memory_budget;
#[path = "../src/studio_audio_mixer.rs"]
mod studio_audio_mixer;

use studio_audio_mixer::*;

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
            ..BusSettings::default()
        })
        .expect("a program bus");
    let monitor = mixer
        .add_bus(BusSettings {
            name: "Monitor".to_string(),
            destination: Destination::Monitor,
            channels: 2,
            gain_db: 0.0,
            mute: false,
            ..BusSettings::default()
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
            ..EqSettings::default()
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
                ..SidechainSettings::default()
            })
        } else {
            None
        },
        ..CompressorSettings::default()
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
fn the_high_pass_and_low_pass_shape_the_ends_of_the_track() {
    let filtered = |frequency: f64, high_pass: Option<f64>, low_pass: Option<f64>| {
        let source = stereo_of(&tone(RATE as usize / 2, frequency, 0.5, 0.0));
        let mut mixer = Mixer::new(RATE);
        let bus = mixer.add_bus(BusSettings::default()).expect("bus");
        let mut settings = TrackSettings::default();
        settings.eq.high_pass_hz = high_pass;
        settings.eq.low_pass_hz = low_pass;
        settings.routes.push(Route::post_fader(bus, 0.0));
        mixer.add_track(settings).expect("track");
        let report = mixer.mix(&[source.clone()]).expect("mix");
        level_db(report.output.samples()) - level_db(source.samples())
    };
    assert!(filtered(60.0, Some(1000.0), None) < -20.0);
    assert!(filtered(6000.0, Some(1000.0), None) > -1.0);
    assert!(filtered(6000.0, None, Some(3000.0)) < -8.0);
    assert!(filtered(60.0, None, Some(3000.0)) > -1.0);
}

#[test]
fn the_de_esser_pulls_sibilance_down_and_reports_its_reduction() {
    let source = stereo_of(&tone(RATE as usize / 2, 6500.0, 0.5, 0.0));
    let mut mixer = Mixer::new(RATE);
    let bus = mixer
        .add_bus(BusSettings {
            name: "Program".to_string(),
            destination: Destination::Output,
            channels: 2,
            gain_db: 0.0,
            mute: false,
            ..BusSettings::default()
        })
        .expect("bus");
    let mut settings = TrackSettings::default();
    settings.name = "Voice".to_string();
    settings.de_esser = Some(DeEsserSettings {
        threshold_db: -30.0,
        ratio: 6.0,
        max_reduction_db: 12.0,
        ..DeEsserSettings::default()
    });
    settings.routes.push(Route::post_fader(bus, 0.0));
    mixer.add_track(settings.clone()).expect("track");
    let report = mixer.mix(&[source.clone()]).expect("mix");
    let reduction = report.track_reductions[0].de_esser_reduction_db;
    assert!(reduction < -3.0, "de-esser reduction {reduction}");
    let gain = level_db(report.output.samples()) - level_db(source.samples());
    assert!(gain < -3.0, "de-esser gain {gain}");
    assert_eq!(report.track_reductions[0].name, "Voice");
    assert_eq!(report.bus_levels.len(), 1);
    assert_eq!(report.bus_levels[0].name, "Program");
    assert!(report.bus_levels[0].peak_db.is_finite());

    // Listen mode passes the sibilance band the detector listens to instead
    // of the full track, so a low tone is almost entirely gone.
    let low = stereo_of(&tone(RATE as usize / 2, 60.0, 0.5, 0.0));
    mixer
        .set_track_settings(
            0,
            TrackSettings {
                de_esser: Some(DeEsserSettings {
                    listen: true,
                    ..settings.de_esser.expect("de-esser settings")
                }),
                ..settings
            },
        )
        .expect("listen settings");
    let listened = mixer.mix(&[low.clone()]).expect("listen mix");
    assert!(
        level_db(listened.output.samples()) - level_db(low.samples()) < -20.0,
        "listen mode kept the low tone"
    );
}

#[test]
fn the_preset_chains_cover_the_desk_jobs_and_serialize() {
    let chains = preset_chains();
    let names: Vec<&str> = chains.iter().map(|chain| chain.name).collect();
    assert_eq!(
        names,
        [
            "voice_dialogue",
            "music_master",
            "program_loudness",
            "film_stereo",
            "podcast_broadcast",
            "live_stream_master"
        ]
    );
    for chain in &chains {
        let found = preset_chain(chain.name).expect("named chain");
        assert_eq!(found.description, chain.description);
        assert_eq!(found.eq, chain.eq);
        assert!(found.compressor.is_some());
        assert!(found.output_limiter.is_some());
    }
    assert!(preset_chain("missing").is_none());
    assert!(preset_chain("voice_dialogue")
        .expect("voice chain")
        .de_esser
        .is_some());
    assert!(preset_chain("podcast_broadcast")
        .expect("podcast chain")
        .gate
        .is_some());
    let json = preset_chains_json();
    assert_eq!(json.len(), 6);
    assert_eq!(json[0]["name"], "voice_dialogue");
    assert!(json[0]["preset"]["de_esser"].is_object());
    assert!(json[0]["preset"]["output_limiter"]["ceiling_db"].is_number());
    assert_eq!(json[0]["preset"]["eq"]["high_pass_slope"], 24);
}

#[test]
fn the_topology_admits_workers_under_cores_and_memory_ceiling() {
    let topology = MixerTopology {
        mode: memory_budget::ResourceMode::Standard,
        cores: 4,
        memory_ceiling_bytes: 4096,
        software_caps_lifted: false,
        accelerators_uncapped: false,
        unified_memory: false,
        effective_memory_bytes: 4096,
        vector_width_bits: 128,
        gpu_count: 0,
        npu_count: 0,
        dsp_count: 0,
    };
    assert_eq!(topology.workers(0, 1024), 0);
    assert_eq!(topology.workers(10, 1024), 4);
    assert_eq!(topology.workers(2, 1024), 2);
    assert_eq!(topology.workers(10, 2048), 2);
    assert_eq!(topology.workers(10, 1_000_000), 1);
    assert_eq!(topology.workers(10, 0), 4);

    // YOLO topology lifts software memory throttling completely.
    let yolo_topology = MixerTopology {
        mode: memory_budget::ResourceMode::Yolo,
        cores: 8,
        memory_ceiling_bytes: memory_budget::UNBOUNDED_CEILING,
        software_caps_lifted: true,
        accelerators_uncapped: true,
        unified_memory: true,
        effective_memory_bytes: 32 * 1024 * 1024 * 1024,
        vector_width_bits: 128,
        gpu_count: 1,
        npu_count: 1,
        dsp_count: 0,
    };
    assert_eq!(yolo_topology.workers(16, 1_000_000_000), 8);

    let mut mixer = Mixer::new(RATE);
    let discovered = mixer.topology();
    assert!(discovered.cores >= 1);
    assert!(discovered.memory_ceiling_bytes > 0);
    mixer.set_resource_mode(memory_budget::ResourceMode::Yolo);
    let yolo = mixer.topology();
    assert_eq!(yolo.mode, memory_budget::ResourceMode::Yolo);
    assert!(yolo.software_caps_lifted);
    assert!(yolo.accelerators_uncapped);
    assert_eq!(yolo.memory_ceiling_bytes, memory_budget::UNBOUNDED_CEILING);
    assert!(yolo.cores >= 1);
}

#[test]
fn multi_slope_eq_notch_bandpass_tilt_and_response_curve() {
    // Compare 12 dB/oct vs 48 dB/oct high-pass at 100 Hz measured at 40 Hz.
    let mut eq12 = EqSettings {
        bands: Vec::new(),
        high_pass_hz: Some(200.0),
        high_pass_slope: EqSlope::Db12,
        low_pass_hz: None,
        low_pass_slope: EqSlope::Db12,
        ..EqSettings::default()
    };
    let eq48 = EqSettings {
        high_pass_slope: EqSlope::Db48,
        ..eq12.clone()
    };
    assert!(
        eq48.magnitude_db(60.0, RATE) < eq12.magnitude_db(60.0, RATE) - 18.0,
        "48 dB/oct HPF must cut far deeper than 12 dB/oct: 48={}, 12={}",
        eq48.magnitude_db(60.0, RATE),
        eq12.magnitude_db(60.0, RATE)
    );
    // Surgical notch at 1000 Hz removes 1 kHz while leaving 200 Hz intact.
    eq12.high_pass_hz = None;
    eq12.bands = vec![EqBand::notch(1000.0, 8.0)];
    assert!(eq12.magnitude_db(1000.0, RATE) < -40.0);
    assert!(eq12.magnitude_db(200.0, RATE).abs() < 0.2);

    // Tilt shelf +6 dB pivoted at 1 kHz: ~-3 dB lows, ~0 dB at 1 kHz, ~+3 dB highs.
    let tilt = EqSettings {
        bands: vec![EqBand::tilt_shelf(1000.0, 6.0, 0.7071)],
        high_pass_hz: None,
        high_pass_slope: EqSlope::Db12,
        low_pass_hz: None,
        low_pass_slope: EqSlope::Db12,
        ..EqSettings::default()
    };
    assert!((tilt.magnitude_db(80.0, RATE) - (-3.0)).abs() < 0.3);
    assert!(tilt.magnitude_db(1000.0, RATE).abs() < 0.3);
    assert!((tilt.magnitude_db(10000.0, RATE) - 3.0).abs() < 0.5);

    // Band-pass at 2000 Hz passes 2 kHz at unity and cuts 200 Hz.
    let bp = EqSettings {
        bands: vec![EqBand::band_pass(2000.0, 2.0)],
        high_pass_hz: None,
        high_pass_slope: EqSlope::Db12,
        low_pass_hz: None,
        low_pass_slope: EqSlope::Db12,
        ..EqSettings::default()
    };
    assert!(bp.magnitude_db(2000.0, RATE).abs() < 0.1);
    assert!(bp.magnitude_db(200.0, RATE) < -18.0);

    // Individual HighPass/LowPass band constructors, EqKind::parse round-trip, and EqSlope parsing.
    let hp_lp = EqSettings {
        bands: vec![EqBand::high_pass(300.0, 0.7071), EqBand::low_pass(4000.0, 0.7071)],
        high_pass_hz: None,
        high_pass_slope: EqSlope::from_db_per_octave(24).expect("24 dB/oct"),
        low_pass_hz: None,
        low_pass_slope: EqSlope::from_db_per_octave(48).expect("48 dB/oct"),
        ..EqSettings::default()
    };
    assert_eq!(EqSlope::from_db_per_octave(12), Some(EqSlope::Db12));
    assert_eq!(EqSlope::from_db_per_octave(36), Some(EqSlope::Db36));
    assert_eq!(EqSlope::from_db_per_octave(96), Some(EqSlope::Db96));
    assert_eq!(EqSlope::from_db_per_octave(0), None);
    assert!(hp_lp.magnitude_db(1000.0, RATE).abs() < 0.5);
    assert!(hp_lp.magnitude_db(50.0, RATE) < -24.0);
    assert!(hp_lp.magnitude_db(12000.0, RATE) < -16.0);
    for kind in [
        EqKind::LowShelf,
        EqKind::Peaking,
        EqKind::HighShelf,
        EqKind::HighPass,
        EqKind::LowPass,
        EqKind::BandPass,
        EqKind::Notch,
        EqKind::TiltShelf,
    ] {
        assert_eq!(EqKind::parse(kind.key()), Some(kind));
    }
    assert_eq!(EqKind::parse("unknown"), None);
}

#[test]
fn compressor_release_trajectory_rms_parallel_mix_and_sidechain_hpf() {
    // 1. Release timing verification: burst for 0.2 s followed by quiet tail;
    // with 200 ms release, attenuation right after burst must still be recovering
    // smoothly rather than snapping back in 1 sample.
    let n = RATE as usize;
    let mut sig = vec![0.05f64; n];
    for (i, s) in sig.iter_mut().enumerate().take(n / 4) {
        *s = 0.9 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / RATE as f64).sin();
    }
    for (i, s) in sig.iter_mut().enumerate().skip(n / 4) {
        *s = 0.05 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / RATE as f64).sin();
    }
    let source = stereo_of(&sig);
    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("bus");
    let mut track = TrackSettings::default();
    track.routes.push(Route::post_fader(bus, 0.0));
    track.compressor = Some(CompressorSettings {
        threshold_db: -20.0,
        ratio: 8.0,
        attack_ms: 1.0,
        release_ms: 250.0,
        ..CompressorSettings::default()
    });
    mixer.add_track(track).expect("track");
    let report = mixer.mix(&[source]).expect("mix");
    let out = report.output.samples();
    let early_tail = level_db(&out[(n / 4 + 240) * 2..(n / 4 + 1200) * 2]);
    let late_tail = level_db(&out[(n - 4800) * 2..n * 2]);
    assert!(
        late_tail > early_tail + 2.0,
        "250 ms release must recover gradually: early={early_tail:.2} dB, late={late_tail:.2} dB"
    );

    // 2. Internal sidechain HPF prevents sub-bass (40 Hz) from triggering compression.
    let sub = stereo_of(&tone(RATE as usize / 2, 40.0, 0.8, 0.0));
    let mut m_hpf = Mixer::new(RATE);
    let b = m_hpf.add_bus(BusSettings::default()).expect("bus");
    let mut t = TrackSettings::default();
    t.routes.push(Route::post_fader(b, 0.0));
    t.compressor = Some(CompressorSettings {
        threshold_db: -20.0,
        ratio: 6.0,
        rms_ms: 10.0,
        sidechain_hpf_hz: Some(300.0),
        ..CompressorSettings::default()
    });
    m_hpf.add_track(t).expect("track");
    let r_hpf = m_hpf.mix(&[sub.clone()]).expect("mix");
    assert!(
        r_hpf.track_reductions[0].compressor_reduction_db > -2.0,
        "300 Hz sidechain HPF should stop 40 Hz rumble from pumping compressor, got {}",
        r_hpf.track_reductions[0].compressor_reduction_db
    );

    // 3. Parallel dry/wet mix=0.0 bypasses compression completely.
    let hot = stereo_of(&tone(RATE as usize / 2, 1000.0, 0.8, 0.0));
    let mut m_dry = Mixer::new(RATE);
    let bd = m_dry.add_bus(BusSettings::default()).expect("bus");
    let mut td = TrackSettings::default();
    td.routes.push(Route::post_fader(bd, 0.0));
    td.compressor = Some(CompressorSettings {
        threshold_db: -24.0,
        ratio: 8.0,
        mix: 0.0,
        ..CompressorSettings::default()
    });
    m_dry.add_track(td).expect("track");
    let r_dry = m_dry.mix(&[hot.clone()]).expect("mix");
    assert!(
        (level_db(r_dry.output.samples()) - level_db(hot.samples())).abs() < 0.05,
        "mix=0.0 must preserve dry signal"
    );
}

#[test]
fn gate_floor_range_and_per_bus_dsp_with_lra_and_correlation() {
    // Gate with -18 dB floor attenuates quiet noise by ~18 dB instead of hard muting.
    let quiet = stereo_of(&tone(RATE as usize / 2, 1000.0, 0.005, 0.0));
    let mut gm = Mixer::new(RATE);
    let gbus = gm.add_bus(BusSettings::default()).expect("bus");
    let mut gt = TrackSettings::default();
    gt.routes.push(Route::post_fader(gbus, 0.0));
    gt.gate = Some(GateSettings {
        threshold_db: -20.0,
        hysteresis_db: 4.0,
        hold_ms: 10.0,
        attack_ms: 1.0,
        release_ms: 20.0,
        range_db: -18.0,
        lookahead_ms: 2.0,
    });
    gm.add_track(gt).expect("track");
    let greport = gm.mix(&[quiet.clone()]).expect("mix");
    let gdelta = level_db(greport.output.samples()) - level_db(quiet.samples());
    assert!(
        gdelta < -14.0 && gdelta > -22.0,
        "gate range_db=-18 should attenuate by ~18 dB, got {gdelta:.2} dB"
    );
    assert!(greport.track_reductions[0].gate_reduction_db < -15.0);

    // Per-bus DSP rack (EQ + Compressor + Limiter) + LRA + stereo phase correlation.
    // Construct a 6-second dynamic stereo signal (quiet half + loud half) so LRA is non-zero.
    let frames = RATE as usize * 6;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    for i in 0..frames {
        let amp = if i < frames / 2 { 0.12 } else { 0.75 };
        let s = amp * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / RATE as f64).sin();
        left.push(s as f32);
        right.push(s as f32);
    }
    let mut interleaved = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        interleaved.push(left[i]);
        interleaved.push(right[i]);
    }
    let dyn_block = Block::new(2, interleaved).expect("stereo block");
    let mut bm = Mixer::new(RATE);
    let bus_idx = bm
        .add_bus(BusSettings {
            name: "MasterBus".into(),
            destination: Destination::Output,
            channels: 2,
            gain_db: 0.0,
            mute: false,
            eq: Some(EqSettings {
                bands: vec![EqBand::peaking(1000.0, 3.0, 1.0)],
                ..EqSettings::default()
            }),
            compressor: Some(CompressorSettings {
                threshold_db: -14.0,
                ratio: 4.0,
                ..CompressorSettings::default()
            }),
            limiter: Some(LimiterSettings {
                ceiling_db: -2.0,
                ..LimiterSettings::default()
            }),
            ..BusSettings::default()
        })
        .expect("bus");
    let mon_bus = bm
        .add_bus(BusSettings {
            name: "MonitorBus".into(),
            destination: Destination::Monitor,
            channels: 2,
            ..BusSettings::default()
        })
        .expect("monitor bus");
    let mut bt = TrackSettings::default();
    bt.routes.push(Route::post_fader(bus_idx, 0.0));
    bt.routes.push(Route::pre_fader(mon_bus, 0.0));
    bm.add_track(bt).expect("track");
    let report = bm.mix(&[dyn_block]).expect("mix");
    let bl = &report.bus_levels[0];
    assert_eq!(bl.name, "MasterBus");
    assert!(bl.compressor_reduction_db < -1.0, "bus comp GR {}", bl.compressor_reduction_db);
    assert!(bl.true_peak_db <= -1.9, "bus limiter ceiling held: {}", bl.true_peak_db);
    assert!(bl.rms_db.is_finite());
    assert!(report.output_rms_db.is_finite());
    assert!(report.monitor_rms_db.is_finite());
    let lra = report.output_loudness_range_lu.expect("LRA measured over 6s");
    assert!(lra > 2.0, "dynamic 6s clip must report positive LRA, got {lra}");
    let mon_lra = report.monitor_loudness_range_lu.expect("monitor LRA over 6s");
    assert!(mon_lra > 2.0, "dynamic 6s monitor clip must report positive LRA, got {mon_lra}");
    let corr = report.output_stereo_correlation.expect("stereo correlation");
    assert!((corr - 1.0).abs() < 1e-3, "in-phase stereo correlation must be +1.0, got {corr}");
    let mon_corr = report.monitor_stereo_correlation.expect("monitor stereo correlation");
    assert!((mon_corr - 1.0).abs() < 1e-3, "monitor in-phase correlation must be +1.0, got {mon_corr}");
}

#[test]
fn realtime_strip_and_multicore_determinism() {
    let mut t = TrackSettings::default();
    t.de_esser = Some(DeEsserSettings {
        wideband: true,
        threshold_db: -30.0,
        ratio: 5.0,
        ..DeEsserSettings::default()
    });
    let mut strip = RealTimeStrip::new(&t, Some(LimiterSettings::default()), RATE);
    let mut buf: Vec<f64> = (0..4096)
        .flat_map(|i| {
            let s = 0.8 * (2.0 * std::f64::consts::PI * 6500.0 * i as f64 / RATE as f64).sin();
            [s, s]
        })
        .collect();
    let before_rms: f64 = (buf.iter().map(|s| s * s).sum::<f64>() / buf.len() as f64).sqrt();
    strip.process_interleaved(&mut buf, None);
    let after_rms: f64 = (buf.iter().map(|s| s * s).sum::<f64>() / buf.len() as f64).sqrt();
    assert!(after_rms < before_rms * 0.75, "realtime wideband de-esser must attenuate 6.5 kHz");

    // Bit-identical determinism across repeated multicore mixes with 8 tracks.
    let sources: Vec<Block> = (0..8)
        .map(|k| stereo_of(&tone(4096, 220.0 * (k + 1) as f64, 0.12, 0.0)))
        .collect();
    let run_once = || {
        let mut m = Mixer::new(RATE);
        m.set_resource_mode(memory_budget::ResourceMode::Yolo);
        let b = m.add_bus(BusSettings::default()).expect("bus");
        for k in 0..8 {
            let mut ts = TrackSettings::default();
            ts.name = format!("T{k}");
            ts.routes.push(Route::post_fader(b, 0.0));
            ts.compressor = Some(CompressorSettings::default());
            m.add_track(ts).expect("track");
        }
        m.set_output_limiter(Some(LimiterSettings::default()));
        m.mix(&sources).expect("mix").output.samples().to_vec()
    };
    assert_eq!(run_once(), run_once(), "multicore mixer must be bit-deterministic");
}

#[test]
fn standalone_sidechain_ducks_without_phantom_self_compression() {
    let frames = RATE as usize / 2;
    let loud_music = stereo_of(&tone(frames, 1000.0, 0.7, 0.0));
    let silent_key = stereo_of(&vec![0.0; frames]);
    let active_key = stereo_of(&tone(frames, 80.0, 0.5, 0.0));

    let run = |key: &Block, sc: Option<SidechainSettings>| {
        let mut mixer = Mixer::new(RATE);
        let bus = mixer.add_bus(BusSettings::default()).expect("bus");
        let key_track = TrackSettings {
            name: "Key".into(),
            ..TrackSettings::default()
        };
        mixer.add_track(key_track).expect("key track");
        let music_track = TrackSettings {
            name: "Music".into(),
            compressor: None,
            sidechain: sc,
            routes: vec![Route::post_fader(bus, 0.0)],
            ..TrackSettings::default()
        };
        mixer.add_track(music_track).expect("music track");
        mixer.mix(&[key.clone(), loud_music.clone()]).expect("mix")
    };

    let clean = run(&silent_key, None);
    let sc_cfg = SidechainSettings {
        source_track: 0,
        threshold_db: -20.0,
        ratio: 4.0,
        depth_db: 12.0,
        attack_ms: 1.0,
        release_ms: 200.0,
        key_hpf_hz: None,
    };
    let with_silent_key = run(&silent_key, Some(sc_cfg));
    assert_eq!(
        with_silent_key.track_reductions[1].compressor_reduction_db, 0.0,
        "standalone sidechain must not engage self-compression"
    );
    assert!(
        (level_db(with_silent_key.output.samples()) - level_db(clean.output.samples())).abs() < 0.05,
        "silent key must leave clean audio untouched"
    );

    let with_active_key = run(&active_key, Some(sc_cfg));
    assert_eq!(with_active_key.track_reductions[1].compressor_reduction_db, 0.0);
    assert!(
        with_active_key.track_reductions[1].sidechain_reduction_db < -6.0,
        "active key must duck via standalone sidechain"
    );
}

#[test]
fn realtime_strip_chunk_continuity_sidechain_and_causal_true_peak_limiter() {
    // 1. Causal streaming limiter produces bit-identical output regardless of chunk size
    //    (64-frame chunks vs 2048-frame chunks), proving zero chunk-boundary discontinuities.
    let total_frames = 4096usize;
    let source: Vec<f64> = (0..total_frames)
        .flat_map(|i| {
            let amp = if (1000..2200).contains(&i) { 1.25 } else { 0.35 };
            let s = amp
                * (2.0 * std::f64::consts::PI * 12_000.0 * i as f64 / RATE as f64
                    + std::f64::consts::FRAC_PI_4)
                    .sin();
            [s, s]
        })
        .collect();
    let lim = LimiterSettings {
        ceiling_db: -2.0,
        lookahead_ms: 5.0,
        attack_ms: 0.5,
        release_ms: 60.0,
    };
    let mut strip_small = RealTimeStrip::new(&TrackSettings::default(), Some(lim), RATE);
    let mut out_small = source.clone();
    for chunk in out_small.chunks_mut(64 * 2) {
        strip_small.process_interleaved(chunk, None);
    }

    let mut strip_large = RealTimeStrip::new(&TrackSettings::default(), Some(lim), RATE);
    let mut out_large = source.clone();
    for chunk in out_large.chunks_mut(2048 * 2) {
        strip_large.process_interleaved(chunk, None);
    }

    assert!(strip_small.latency_frames() > 0);
    let max_diff = out_small
        .iter()
        .zip(&out_large)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_diff < 1e-12,
        "streaming limiter must be chunk-size invariant, max_diff={max_diff}"
    );
    let ceiling = 10f64.powf(-2.0 / 20.0);
    let out_block = Block::new(2, out_small.iter().map(|&v| v as f32).collect()).unwrap();
    assert!(
        true_peak(&out_block) <= ceiling * 1.01,
        "streaming limiter must hold true peak near ceiling {ceiling}, got {}",
        true_peak(&out_block)
    );

    // 2. Continuous streaming sidechain preserves key HPF and configured attack/release
    //    identically across 64-frame and 1024-frame chunks.
    let sc_track = TrackSettings {
        sidechain: Some(SidechainSettings {
            source_track: 0,
            threshold_db: -20.0,
            ratio: 4.0,
            depth_db: 12.0,
            attack_ms: 8.0,
            release_ms: 300.0,
            key_hpf_hz: Some(200.0),
        }),
        ..TrackSettings::default()
    };
    let sig: Vec<f64> = (0..total_frames)
        .flat_map(|i| {
            let s = 0.5 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / RATE as f64).sin();
            [s, s]
        })
        .collect();
    let key: Vec<f64> = (0..total_frames)
        .flat_map(|i| {
            let amp = if (500..2500).contains(&i) { 0.8 } else { 0.0 };
            let s = amp * (2.0 * std::f64::consts::PI * 600.0 * i as f64 / RATE as f64).sin();
            [s, s]
        })
        .collect();
    let mut sc_small = RealTimeStrip::new(&sc_track, None, RATE);
    let mut sc_out_small = sig.clone();
    for (c, k) in sc_out_small.chunks_mut(64 * 2).zip(key.chunks(64 * 2)) {
        sc_small.process_interleaved(c, Some(k));
    }
    let mut sc_large = RealTimeStrip::new(&sc_track, None, RATE);
    let mut sc_out_large = sig.clone();
    for (c, k) in sc_out_large.chunks_mut(1024 * 2).zip(key.chunks(1024 * 2)) {
        sc_large.process_interleaved(c, Some(k));
    }
    let sc_diff = sc_out_small
        .iter()
        .zip(&sc_out_large)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        sc_diff < 1e-12,
        "streaming sidechain must be chunk-size invariant, sc_diff={sc_diff}"
    );
}

#[test]
fn multichannel_loudness_weights_folddown_lr4_deesser_and_automatic_pdc() {
    // 1. ITU-R BS.1770-4 channel weights on 5.1 (6-channel) bus:
    //    LFE (ch 3) has G=0.0 (excluded -> None), surround Ls (ch 4) has G=1.41 (+1.49 dB vs Front L).
    let frames = RATE as usize * 2;
    let sine_1k = tone(frames, 1000.0, 0.25, 0.0);
    let measure_ch = |active_ch: usize| {
        let mut samples = vec![0.0f32; frames * 6];
        for f in 0..frames {
            samples[f * 6 + active_ch] = sine_1k[f] as f32;
        }
        let block = Block::new(6, samples).unwrap();
        let mut m = Mixer::new(RATE);
        let b = m
            .add_bus(BusSettings {
                channels: 6,
                ..BusSettings::default()
            })
            .unwrap();
        m.add_track(TrackSettings {
            channels: 6,
            routes: vec![Route::post_fader(b, 0.0)],
            ..TrackSettings::default()
        })
        .unwrap();
        m.mix(&[block]).unwrap().output_loudness.integrated_lufs
    };
    assert_eq!(
        measure_ch(3),
        None,
        "5.1 LFE channel (index 3) must carry weight 0.0 per ITU-R BS.1770-4"
    );
    let front_l = measure_ch(0).expect("front L loudness");
    let surround_l = measure_ch(4).expect("surround Ls loudness");
    let expected_delta = 10.0 * 1.41f64.log10();
    assert!(
        ((surround_l - front_l) - expected_delta).abs() < 0.05,
        "surround must read +{expected_delta:.2} dB above front, got {:.2}",
        surround_l - front_l
    );

    // 2. 6-channel (5.1) fold-down to mono divides by 6 (not 2).
    let mut m_fold = Mixer::new(RATE);
    let mono_bus = m_fold
        .add_bus(BusSettings {
            channels: 1,
            ..BusSettings::default()
        })
        .unwrap();
    m_fold
        .add_track(TrackSettings {
            channels: 6,
            routes: vec![Route::post_fader(mono_bus, 0.0)],
            ..TrackSettings::default()
        })
        .unwrap();
    let six_ch = Block::new(6, vec![0.5f32; 64 * 6]).unwrap();
    let folded = m_fold.mix(&[six_ch]).unwrap();
    for &s in folded.output.samples() {
        assert!(
            (f64::from(s) - 0.5).abs() < 1e-5,
            "5.1 mono fold-down must preserve unity 0.5, got {s}"
        );
    }

    // 3. Linkwitz-Riley LR4 de-esser crossover has ZERO +1.76 dB bump at split_hz
    //    both when bypassed (high threshold) and under active attenuation.
    let split_tone = stereo_of(&tone(RATE as usize / 2, 3000.0, 0.4, 0.0));
    let in_db = level_db(split_tone.samples());
    for (thresh, label) in [(0.0, "unattenuated"), (-36.0, "attenuated")] {
        let mut dm = Mixer::new(RATE);
        let db = dm.add_bus(BusSettings::default()).unwrap();
        dm.add_track(TrackSettings {
            de_esser: Some(DeEsserSettings {
                frequency_hz: 3000.0,
                split_hz: 3000.0,
                threshold_db: thresh,
                ratio: 6.0,
                max_reduction_db: 12.0,
                wideband: false,
                ..DeEsserSettings::default()
            }),
            routes: vec![Route::post_fader(db, 0.0)],
            ..TrackSettings::default()
        })
        .unwrap();
        let rep = dm.mix(&[split_tone.clone()]).unwrap();
        let out_db = level_db(&rep.output.samples()[rep.output.channels() * (RATE as usize / 4)..]);
        assert!(
            out_db <= in_db + 0.08,
            "LR4 de-esser ({label}) must have zero crossover bump at split_hz: in={in_db:.2}, out={out_db:.2}"
        );
    }

    // 4. Automatic Plugin Delay Compensation (PDC) aligns a 5 ms lookahead-gated track
    //    with a zero-latency sibling track to the exact sample (polarity-inverted pair cancels).
    let sig_pdc = stereo_of(&tone(RATE as usize / 2, 1000.0, 0.5, 0.0));
    let mut pm = Mixer::new(RATE);
    let pb = pm.add_bus(BusSettings::default()).unwrap();
    pm.add_track(TrackSettings {
        name: "Gated".into(),
        gate: Some(GateSettings {
            threshold_db: -60.0,
            hysteresis_db: 2.0,
            hold_ms: 10.0,
            attack_ms: 0.0,
            release_ms: 50.0,
            range_db: -40.0,
            lookahead_ms: 5.0,
        }),
        routes: vec![Route::post_fader(pb, 0.0)],
        ..TrackSettings::default()
    })
    .unwrap();
    pm.add_track(TrackSettings {
        name: "SiblingInverted".into(),
        polarity_invert: true,
        routes: vec![Route::post_fader(pb, 0.0)],
        ..TrackSettings::default()
    })
    .unwrap();
    let pdc_rep = pm.mix(&[sig_pdc.clone(), sig_pdc]).unwrap();
    assert_eq!(pdc_rep.pdc_latency_frames, 240);
    // Settled region after gate opens: exact phase cancellation proves sample-accurate PDC.
    let settled = &pdc_rep.output.samples()[2 * 4000..];
    let residual_db = level_db(settled);
    assert!(
        residual_db < -80.0,
        "PDC must phase-align lookahead track with sibling (expected <-80 dB cancel, got {residual_db:.2} dB)"
    );
}

#[test]
fn workstation_submix_aux_vca_ms_dyneq_multiband_transient_automation_and_simd() {
    let frames = RATE as usize;
    let tone_1k = stereo_of(&tone(frames, 1000.0, 0.3, 0.0));

    // 1. Submix bus -> Program bus + Aux FX Reverb return + VCA group scaling post-fader only.
    let mut m = Mixer::new(RATE);
    let vca = m.add_vca_group(VcaGroupSettings {
        name: "DrumsVCA".into(),
        gain_db: -6.0,
        mute: false,
    });
    let prog = m
        .add_bus(BusSettings {
            name: "Program".into(),
            destination: Destination::Output,
            ..BusSettings::default()
        })
        .unwrap();
    let cue = m
        .add_bus(BusSettings {
            name: "Cue".into(),
            destination: Destination::Monitor,
            ..BusSettings::default()
        })
        .unwrap();
    let submix = m
        .add_bus(BusSettings {
            name: "Submix".into(),
            destination: Destination::Submix,
            routes: vec![Route::post_fader(prog, 0.0)],
            ..BusSettings::default()
        })
        .unwrap();
    let aux_reverb = m
        .add_bus(BusSettings {
            name: "HallAux".into(),
            destination: Destination::Aux,
            aux_fx: Some(AuxFxSettings {
                kind: AuxFxKind::Reverb,
                decay_seconds: 1.2,
                damping: 0.3,
                pre_delay_ms: 10.0,
                wet: 1.0,
                ..AuxFxSettings::default()
            }),
            routes: vec![Route::post_fader(prog, -12.0)],
            ..BusSettings::default()
        })
        .unwrap();
    m.add_track(TrackSettings {
        name: "Snare".into(),
        vca_group: Some(vca),
        routes: vec![
            Route::post_fader(submix, 0.0),
            Route::post_fader(aux_reverb, -6.0),
            Route::pre_fader(cue, 0.0),
        ],
        ..TrackSettings::default()
    })
    .unwrap();
    let rep = m.mix(&[tone_1k.clone()]).unwrap();
    let cue_db = level_db(rep.monitor.samples());
    let sub_db = level_db(rep.bus_signals[submix].samples());
    assert!(
        ((cue_db - sub_db) - 6.0).abs() < 0.2,
        "VCA -6 dB must attenuate post-fader submix while leaving pre-fader cue untouched: cue={cue_db:.2}, sub={sub_db:.2}"
    );
    assert!(
        rep.bus_levels[aux_reverb].rms_db > -60.0,
        "Aux reverb return must produce audible wet tail"
    );
    assert!(!rep.simd_backend.is_empty());

    // Bus routing cycle detection must refuse cycles cleanly.
    let mut cyc = Mixer::new(RATE);
    let b0 = cyc
        .add_bus(BusSettings {
            destination: Destination::Submix,
            routes: vec![Route::post_fader(1, 0.0)],
            ..BusSettings::default()
        })
        .unwrap();
    let _b1 = cyc
        .add_bus(BusSettings {
            destination: Destination::Output,
            routes: vec![Route::post_fader(b0, 0.0)],
            ..BusSettings::default()
        })
        .unwrap();
    cyc.add_track(TrackSettings {
        routes: vec![Route::post_fader(b0, 0.0)],
        ..TrackSettings::default()
    })
    .unwrap();
    assert!(
        matches!(
            cyc.mix(&[Block::silent(2, 64)]),
            Err(MixerError::InvalidSetting { field: "buses", .. })
        ),
        "cyclic bus routing must be refused"
    );

    // 2. Stereo width=0.0 collapses opposite-phase L/R to silence; width=1.0 preserves it.
    let mut anti_phase = Vec::with_capacity(512 * 2);
    for i in 0..512 {
        let s = (2.0 * std::f64::consts::PI * 500.0 * i as f64 / RATE as f64).sin() as f32 * 0.5;
        anti_phase.push(s);
        anti_phase.push(-s);
    }
    let anti_block = Block::new(2, anti_phase).unwrap();
    let mut wm = Mixer::new(RATE);
    let wb = wm.add_bus(BusSettings::default()).unwrap();
    wm.add_track(TrackSettings {
        stereo_width: 0.0,
        routes: vec![Route::post_fader(wb, 0.0)],
        ..TrackSettings::default()
    })
    .unwrap();
    let wrep = wm.mix(&[anti_block.clone()]).unwrap();
    assert!(wrep.output.peak() < 1e-6, "width=0.0 must cancel pure side signal");

    // 3. Per-band Mid/Side EQ: cutting Side only leaves Mid intact.
    let mut ms_m = Mixer::new(RATE);
    let ms_b = ms_m.add_bus(BusSettings::default()).unwrap();
    ms_m.add_track(TrackSettings {
        eq: EqSettings {
            bands: vec![EqBand::peaking(1000.0, -12.0, 1.0).with_channel(EqChannelTarget::Side)],
            ..EqSettings::default()
        },
        routes: vec![Route::post_fader(ms_b, 0.0)],
        ..TrackSettings::default()
    })
    .unwrap();
    let ms_mid_rep = ms_m.mix(&[tone_1k.clone()]).unwrap();
    assert!(
        (level_db(ms_mid_rep.output.samples()) - level_db(tone_1k.samples())).abs() < 0.1,
        "Side-only EQ cut must leave pure Mid signal untouched"
    );

    // 4. Dynamic EQ cuts loud 3 kHz resonance while leaving 200 Hz unaffected.
    let loud_3k = stereo_of(&tone(RATE as usize / 2, 3000.0, 0.6, 0.0));
    let mut deq_m = Mixer::new(RATE);
    let deq_b = deq_m.add_bus(BusSettings::default()).unwrap();
    deq_m
        .add_track(TrackSettings {
            dynamic_eq: vec![DynamicEqBand {
                frequency_hz: 3000.0,
                q: 2.0,
                threshold_db: -24.0,
                ratio: 6.0,
                range_db: -10.0,
                attack_ms: 2.0,
                release_ms: 40.0,
                channel: EqChannelTarget::Stereo,
            }],
            routes: vec![Route::post_fader(deq_b, 0.0)],
            ..TrackSettings::default()
        })
        .unwrap();
    let deq_rep = deq_m.mix(&[loud_3k.clone()]).unwrap();
    let deq_delta = level_db(&deq_rep.output.samples()[RATE as usize / 2..])
        - level_db(loud_3k.samples());
    assert!(
        deq_delta < -4.0,
        "dynamic EQ must attenuate loud 3 kHz resonance, delta={deq_delta:.2} dB"
    );

    // 5. 3-band LR4 Multiband compressor: unity flat when thresholds above signal; compresses low band when loud.
    let mut mb_m = Mixer::new(RATE);
    let mb_b = mb_m.add_bus(BusSettings::default()).unwrap();
    mb_m.add_track(TrackSettings {
        multiband: Some(MultibandSettings {
            low_crossover_hz: 250.0,
            high_crossover_hz: 3500.0,
            low: CompressorSettings { threshold_db: 0.0, ratio: 1.0, ..CompressorSettings::default() },
            mid: CompressorSettings { threshold_db: 0.0, ratio: 1.0, ..CompressorSettings::default() },
            high: CompressorSettings { threshold_db: 0.0, ratio: 1.0, ..CompressorSettings::default() },
        }),
        routes: vec![Route::post_fader(mb_b, 0.0)],
        ..TrackSettings::default()
    })
    .unwrap();
    let mb_flat = mb_m.mix(&[tone_1k.clone()]).unwrap();
    let mb_err = (level_db(&mb_flat.output.samples()[RATE as usize..]) - level_db(tone_1k.samples())).abs();
    assert!(
        mb_err < 0.05,
        "3-band LR4 multiband with AP2 phase alignment must sum flat to unity, err={mb_err:.3} dB"
    );

    // 6. Transient shaper boosts percussive attack transient.
    let mut burst = vec![0.0f64; RATE as usize / 2];
    for (i, s) in burst.iter_mut().enumerate().take(4800).skip(2400) {
        let env = (-(i as f64 - 2400.0) / 800.0).exp();
        *s = 0.25 * env * (2.0 * std::f64::consts::PI * 800.0 * i as f64 / RATE as f64).sin();
    }
    let burst_block = stereo_of(&burst);
    let mut ts_m = Mixer::new(RATE);
    let ts_b = ts_m.add_bus(BusSettings::default()).unwrap();
    ts_m.add_track(TrackSettings {
        transient_shaper: Some(TransientShaperSettings {
            attack_db: 12.0,
            sustain_db: 0.0,
            attack_ms: 4.0,
            release_ms: 80.0,
        }),
        routes: vec![Route::post_fader(ts_b, 0.0)],
        ..TrackSettings::default()
    })
    .unwrap();
    let ts_rep = ts_m.mix(&[burst_block.clone()]).unwrap();
    assert!(
        ts_rep.output.peak() > burst_block.peak() * 1.2,
        "transient shaper +12 dB attack must boost transient peak"
    );

    // 7. Timeline automation lane ramps track gain from -24 dB to 0 dB across 1 second.
    let mut auto_m = Mixer::new(RATE);
    let auto_b = auto_m.add_bus(BusSettings::default()).unwrap();
    auto_m
        .add_track(TrackSettings {
            automation: vec![AutomationLane {
                target: AutomationTarget::GainDb,
                curve: AutomationCurve::Linear,
                points: vec![
                    AutomationPoint { time_seconds: 0.0, value: -24.0 },
                    AutomationPoint { time_seconds: 1.0, value: 0.0 },
                ],
            }],
            routes: vec![Route::post_fader(auto_b, 0.0)],
            ..TrackSettings::default()
        })
        .unwrap();
    let auto_rep = auto_m.mix(&[tone_1k]).unwrap();
    let start_db = level_db(&auto_rep.output.samples()[..4800 * 2]);
    let end_db = level_db(&auto_rep.output.samples()[(frames - 4800) * 2..]);
    assert!(
        end_db > start_db + 18.0,
        "gain automation must ramp from -24 dB to 0 dB: start={start_db:.2}, end={end_db:.2}"
    );

    // 8. Exercise AuxFxKind::Delay, VCA update/count, EqChannelTarget/AuxFxKind/AutomationCurve
    //    parsing, Hold/SmoothStep curves, and MixerTopology::simd_backend().
    assert_eq!(m.vca_group_count(), 1);
    m.set_vca_group(
        vca,
        VcaGroupSettings {
            name: "DrumsMuted".into(),
            gain_db: 0.0,
            mute: true,
        },
    )
    .expect("vca update");
    assert_eq!(m.topology().simd_backend(), simd_backend_name());

    for target in [
        EqChannelTarget::Stereo,
        EqChannelTarget::Mid,
        EqChannelTarget::Side,
        EqChannelTarget::Left,
        EqChannelTarget::Right,
        EqChannelTarget::Center,
        EqChannelTarget::Lfe,
        EqChannelTarget::Surround,
        EqChannelTarget::Height,
        EqChannelTarget::Channel(5),
    ] {
        assert_eq!(EqChannelTarget::parse(&target.key()), Some(target));
    }
    assert_eq!(AuxFxKind::parse("reverb"), Some(AuxFxKind::Reverb));
    assert_eq!(AuxFxKind::parse("delay"), Some(AuxFxKind::Delay));
    assert_eq!(AutomationCurve::parse("linear"), Some(AutomationCurve::Linear));
    assert_eq!(AutomationCurve::parse("hold"), Some(AutomationCurve::Hold));
    assert_eq!(
        AutomationCurve::parse("smooth_step"),
        Some(AutomationCurve::SmoothStep)
    );
    let hold_lane = AutomationLane {
        target: AutomationTarget::GainDb,
        curve: AutomationCurve::Hold,
        points: vec![
            AutomationPoint { time_seconds: 0.0, value: -12.0 },
            AutomationPoint { time_seconds: 1.0, value: 0.0 },
        ],
    };
    assert_eq!(hold_lane.evaluate(0.5), Some(-12.0));
    let smooth_lane = AutomationLane {
        target: AutomationTarget::GainDb,
        curve: AutomationCurve::SmoothStep,
        points: vec![
            AutomationPoint { time_seconds: 0.0, value: 0.0 },
            AutomationPoint { time_seconds: 1.0, value: 1.0 },
        ],
    };
    assert!((smooth_lane.evaluate(0.5).unwrap() - 0.5).abs() < 1e-9);

    let mut dly_m = Mixer::new(RATE);
    let dly_prog = dly_m.add_bus(BusSettings::default()).unwrap();
    let dly_aux = dly_m
        .add_bus(BusSettings {
            name: "EchoAux".into(),
            destination: Destination::Aux,
            aux_fx: Some(AuxFxSettings {
                kind: AuxFxKind::Delay,
                delay_ms: 20.0,
                right_delay_ms: 30.0,
                feedback: 0.4,
                damping: 0.2,
                wet: 1.0,
                ..AuxFxSettings::default()
            }),
            routes: vec![Route::post_fader(dly_prog, 0.0)],
            ..BusSettings::default()
        })
        .unwrap();
    dly_m
        .add_track(TrackSettings {
            routes: vec![Route::post_fader(dly_aux, 0.0)],
            ..TrackSettings::default()
        })
        .unwrap();
    let mut imp = vec![0.0f64; RATE as usize / 4];
    imp[0] = 0.8;
    let dly_rep = dly_m.mix(&[stereo_of(&imp)]).unwrap();
    let echo_sample = dly_rep.output.samples()[960 * 2].abs();
    assert!(
        echo_sample > 0.5,
        "20 ms Aux delay must echo impulse at sample 960, got {echo_sample}"
    );
}

#[test]
fn bus_to_bus_routing_post_fader_and_pre_fader_apply_exact_gain_without_double_attenuation() {
    let frames = RATE as usize / 2;
    let src = stereo_of(&tone(frames, 1000.0, 0.5, 0.0));
    let input_db = level_db(src.samples());

    // 1. Submix (-6 dB) -> post_fader (0 dB) -> Program (0 dB): must output -6.00 dB, NOT -12.00 dB.
    let mut post_m = Mixer::new(RATE);
    let post_prog = post_m
        .add_bus(BusSettings {
            name: "Program".into(),
            destination: Destination::Output,
            ..BusSettings::default()
        })
        .unwrap();
    let post_sub = post_m
        .add_bus(BusSettings {
            name: "Submix".into(),
            destination: Destination::Submix,
            gain_db: -6.0,
            routes: vec![Route::post_fader(post_prog, 0.0)],
            ..BusSettings::default()
        })
        .unwrap();
    post_m
        .add_track(TrackSettings {
            routes: vec![Route::post_fader(post_sub, 0.0)],
            ..TrackSettings::default()
        })
        .unwrap();
    let post_rep = post_m.mix(&[src.clone()]).unwrap();
    let post_sub_delta = level_db(post_rep.bus_signals[post_sub].samples()) - input_db;
    let post_prog_delta = level_db(post_rep.output.samples()) - input_db;
    assert!(
        (post_sub_delta - (-6.0)).abs() < 0.01,
        "Submix bus must be -6.00 dB relative to input, got {post_sub_delta:.4} dB"
    );
    assert!(
        (post_prog_delta - (-6.0)).abs() < 0.01,
        "post_fader bus-to-bus send must output -6.00 dB (no double attenuation), got {post_prog_delta:.4} dB"
    );

    // 2. Submix (-6 dB) -> pre_fader (0 dB) -> Program (0 dB): must output 0.00 dB, NOT -6.00 dB.
    let mut pre_m = Mixer::new(RATE);
    let pre_prog = pre_m
        .add_bus(BusSettings {
            name: "Program".into(),
            destination: Destination::Output,
            ..BusSettings::default()
        })
        .unwrap();
    let pre_sub = pre_m
        .add_bus(BusSettings {
            name: "Submix".into(),
            destination: Destination::Submix,
            gain_db: -6.0,
            routes: vec![Route::pre_fader(pre_prog, 0.0)],
            ..BusSettings::default()
        })
        .unwrap();
    pre_m
        .add_track(TrackSettings {
            routes: vec![Route::post_fader(pre_sub, 0.0)],
            ..TrackSettings::default()
        })
        .unwrap();
    let pre_rep = pre_m.mix(&[src.clone()]).unwrap();
    let pre_sub_delta = level_db(pre_rep.bus_signals[pre_sub].samples()) - input_db;
    let pre_prog_delta = level_db(pre_rep.output.samples()) - input_db;
    assert!(
        (pre_sub_delta - (-6.0)).abs() < 0.01,
        "Submix post-fader meter must still reflect -6.00 dB, got {pre_sub_delta:.4} dB"
    );
    assert!(
        pre_prog_delta.abs() < 0.01,
        "pre_fader bus-to-bus send must output 0.00 dB relative to input, got {pre_prog_delta:.4} dB"
    );

    // 3. Muted Submix (-6 dB, mute=true): post_fader to Program must be silent, while
    //    pre_fader to Cue Monitor must still receive exact 0.00 dB.
    let mut mute_m = Mixer::new(RATE);
    let mute_prog = mute_m
        .add_bus(BusSettings {
            name: "Program".into(),
            destination: Destination::Output,
            ..BusSettings::default()
        })
        .unwrap();
    let mute_cue = mute_m
        .add_bus(BusSettings {
            name: "Cue".into(),
            destination: Destination::Monitor,
            ..BusSettings::default()
        })
        .unwrap();
    let mute_sub = mute_m
        .add_bus(BusSettings {
            name: "Submix".into(),
            destination: Destination::Submix,
            gain_db: -6.0,
            mute: true,
            routes: vec![
                Route::post_fader(mute_prog, 0.0),
                Route::pre_fader(mute_cue, 0.0),
            ],
            ..BusSettings::default()
        })
        .unwrap();
    mute_m
        .add_track(TrackSettings {
            routes: vec![Route::post_fader(mute_sub, 0.0)],
            ..TrackSettings::default()
        })
        .unwrap();
    let mute_rep = mute_m.mix(&[src.clone()]).unwrap();
    assert!(
        mute_rep.output.peak() < 1e-6,
        "muted Submix post_fader route must output silence, got peak {}",
        mute_rep.output.peak()
    );
    let cue_delta = level_db(mute_rep.monitor.samples()) - input_db;
    assert!(
        cue_delta.abs() < 0.01,
        "muted Submix pre_fader route must still output 0.00 dB, got {cue_delta:.4} dB"
    );

    // 4. Non-zero send level (-3 dB) + Submix GainDb automation (-6 dB):
    //    post_fader = -9.00 dB, pre_fader (0 dB send) = 0.00 dB.
    let mut auto_m = Mixer::new(RATE);
    let auto_prog = auto_m
        .add_bus(BusSettings {
            name: "Program".into(),
            destination: Destination::Output,
            ..BusSettings::default()
        })
        .unwrap();
    let auto_cue = auto_m
        .add_bus(BusSettings {
            name: "Cue".into(),
            destination: Destination::Monitor,
            ..BusSettings::default()
        })
        .unwrap();
    let auto_sub = auto_m
        .add_bus(BusSettings {
            name: "Submix".into(),
            destination: Destination::Submix,
            gain_db: 0.0,
            automation: vec![AutomationLane {
                target: AutomationTarget::GainDb,
                curve: AutomationCurve::Hold,
                points: vec![AutomationPoint {
                    time_seconds: 0.0,
                    value: -6.0,
                }],
            }],
            routes: vec![
                Route::post_fader(auto_prog, -3.0),
                Route::pre_fader(auto_cue, 0.0),
            ],
            ..BusSettings::default()
        })
        .unwrap();
    auto_m
        .add_track(TrackSettings {
            routes: vec![Route::post_fader(auto_sub, 0.0)],
            ..TrackSettings::default()
        })
        .unwrap();
    let auto_rep = auto_m.mix(&[src]).unwrap();
    let auto_prog_delta = level_db(auto_rep.output.samples()) - input_db;
    let auto_cue_delta = level_db(auto_rep.monitor.samples()) - input_db;
    assert!(
        (auto_prog_delta - (-9.0)).abs() < 0.01,
        "automated Submix (-6 dB) + post_fader send (-3 dB) must output -9.00 dB, got {auto_prog_delta:.4} dB"
    );
    assert!(
        auto_cue_delta.abs() < 0.01,
        "automated Submix pre_fader send must output 0.00 dB, got {auto_cue_delta:.4} dB"
    );
}

#[test]
fn mid_side_strip_with_per_band_channel_targets_preserves_stereo_symmetry_and_matches_lr_domain() {
    let frames = RATE as usize / 2;
    let sym_3k = stereo_of(&tone(frames, 3000.0, 0.6, 0.0));
    let channel_levels = |samples: &[f32]| -> (f64, f64) {
        let start = (samples.len() / 2) & !1;
        let left: Vec<f32> = samples[start..].iter().step_by(2).copied().collect();
        let right: Vec<f32> = samples[start + 1..].iter().step_by(2).copied().collect();
        (level_db(&left), level_db(&right))
    };

    // 1. Track: mid_side=true + DynamicEqBand(Mid, -10 dB) must cut L and R identically
    //    (zero phantom L/R imbalance) and match mid_side=false + DynamicEqBand(Mid).
    let dyneq_mid = DynamicEqBand {
        frequency_hz: 3000.0,
        q: 2.0,
        threshold_db: -30.0,
        ratio: 8.0,
        range_db: -10.0,
        attack_ms: 1.0,
        release_ms: 40.0,
        channel: EqChannelTarget::Mid,
    };
    let run_track = |mid_side: bool, eq: EqSettings, dynamic_eq: Vec<DynamicEqBand>, input: &Block| {
        let mut m = Mixer::new(RATE);
        let b = m.add_bus(BusSettings::default()).unwrap();
        m.add_track(TrackSettings {
            mid_side,
            eq,
            dynamic_eq,
            routes: vec![Route::post_fader(b, 0.0)],
            ..TrackSettings::default()
        })
        .unwrap();
        m.mix(&[input.clone()]).unwrap().output
    };

    let ms_dyneq = run_track(true, EqSettings::default(), vec![dyneq_mid], &sym_3k);
    let lr_dyneq = run_track(false, EqSettings::default(), vec![dyneq_mid], &sym_3k);
    let (in_l, _) = channel_levels(sym_3k.samples());
    let (ms_l, ms_r) = channel_levels(ms_dyneq.samples());
    assert!(
        (ms_l - ms_r).abs() < 1e-4,
        "mid_side=true + DynamicEq(Mid) must preserve exact L/R symmetry, got L={ms_l:.3} dB R={ms_r:.3} dB"
    );
    assert!(
        (ms_l - in_l) < -8.0,
        "mid_side=true + DynamicEq(Mid) must actively attenuate 3 kHz Mid tone, delta={:.2} dB",
        ms_l - in_l
    );
    let max_diff_dyneq = ms_dyneq
        .samples()
        .iter()
        .zip(lr_dyneq.samples())
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff_dyneq < 1e-5,
        "mid_side=true and mid_side=false must match for DynamicEq(Mid), max diff={max_diff_dyneq}"
    );

    // 2. Track: mid_side=true + static EqBand(Mid) and EqBand(Side) match mid_side=false.
    let eq_mid = EqSettings {
        bands: vec![EqBand::peaking(3000.0, -10.0, 2.0).with_channel(EqChannelTarget::Mid)],
        ..EqSettings::default()
    };
    let ms_eq_mid = run_track(true, eq_mid.clone(), vec![], &sym_3k);
    let lr_eq_mid = run_track(false, eq_mid, vec![], &sym_3k);
    let (eq_l, eq_r) = channel_levels(ms_eq_mid.samples());
    assert!(
        (eq_l - eq_r).abs() < 1e-4 && ((eq_l - in_l) - (-10.0)).abs() < 0.1,
        "mid_side=true + Eq(Mid, -10 dB) must cut L and R equally by -10 dB: L={eq_l:.3}, R={eq_r:.3}, in={in_l:.3}"
    );
    let max_diff_eq = ms_eq_mid
        .samples()
        .iter()
        .zip(lr_eq_mid.samples())
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff_eq < 1e-5, "static Eq(Mid) mismatch: {max_diff_eq}");

    let eq_side = EqSettings {
        bands: vec![EqBand::peaking(3000.0, -10.0, 2.0).with_channel(EqChannelTarget::Side)],
        ..EqSettings::default()
    };
    let ms_eq_side = run_track(true, eq_side, vec![], &sym_3k);
    let (side_l, side_r) = channel_levels(ms_eq_side.samples());
    assert!(
        (side_l - in_l).abs() < 0.01 && (side_r - in_l).abs() < 0.01,
        "mid_side=true + Eq(Side) must leave pure Mid (L==R) untouched: L={side_l:.3}, R={side_r:.3}, in={in_l:.3}"
    );

    // 3. Track: mid_side=true + EqBand(Left, -10 dB) cuts only Left and leaves Right intact.
    let eq_left = EqSettings {
        bands: vec![EqBand::peaking(3000.0, -10.0, 2.0).with_channel(EqChannelTarget::Left)],
        ..EqSettings::default()
    };
    let ms_eq_left = run_track(true, eq_left.clone(), vec![], &sym_3k);
    let lr_eq_left = run_track(false, eq_left, vec![], &sym_3k);
    let (left_l, left_r) = channel_levels(ms_eq_left.samples());
    assert!(
        ((left_l - in_l) - (-10.0)).abs() < 0.1 && (left_r - in_l).abs() < 0.01,
        "mid_side=true + Eq(Left, -10 dB) must cut only L: L_delta={:.3}, R_delta={:.3}",
        left_l - in_l,
        left_r - in_l
    );
    let max_diff_left = ms_eq_left
        .samples()
        .iter()
        .zip(lr_eq_left.samples())
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff_left < 1e-5, "Eq(Left) mismatch with mid_side=true: {max_diff_left}");

    // 4. Bus: mid_side=true + DynamicEqBand(Mid) preserves exact L/R symmetry.
    let mut bm = Mixer::new(RATE);
    let bus_id = bm
        .add_bus(BusSettings {
            name: "MSBus".into(),
            destination: Destination::Output,
            mid_side: true,
            dynamic_eq: vec![dyneq_mid],
            ..BusSettings::default()
        })
        .unwrap();
    bm.add_track(TrackSettings {
        routes: vec![Route::post_fader(bus_id, 0.0)],
        ..TrackSettings::default()
    })
    .unwrap();
    let bus_rep = bm.mix(&[sym_3k.clone()]).unwrap();
    let (bus_l, bus_r) = channel_levels(bus_rep.output.samples());
    assert!(
        (bus_l - bus_r).abs() < 1e-4 && (bus_l - in_l) < -8.0,
        "Bus mid_side=true + DynamicEq(Mid) must preserve L/R symmetry: L={bus_l:.3}, R={bus_r:.3}"
    );

    // 5. RealTimeStrip: mid_side=true + DynamicEqBand(Mid) preserves exact L/R symmetry.
    let mut rt = RealTimeStrip::new(
        &TrackSettings {
            mid_side: true,
            dynamic_eq: vec![dyneq_mid],
            ..TrackSettings::default()
        },
        None,
        RATE,
    );
    let mut rt_buf: Vec<f64> = sym_3k.samples().iter().map(|&s| f64::from(s)).collect();
    rt.process_interleaved(&mut rt_buf, None);
    let rt_f32: Vec<f32> = rt_buf.iter().map(|&s| s as f32).collect();
    let (rt_l, rt_r) = channel_levels(&rt_f32);
    assert!(
        (rt_l - rt_r).abs() < 1e-4 && (rt_l - in_l) < -8.0,
        "RealTimeStrip mid_side=true + DynamicEq(Mid) must preserve L/R symmetry: L={rt_l:.3}, R={rt_r:.3}"
    );
}

fn sine_block(freq_hz: f64, amplitude: f64, frames: usize, channels: usize) -> Block {
    let mut out = Vec::with_capacity(frames * channels);
    for n in 0..frames {
        let s = (amplitude
            * (2.0 * std::f64::consts::PI * freq_hz * n as f64 / RATE as f64).sin())
            as f32;
        for _ in 0..channels {
            out.push(s);
        }
    }
    Block::new(channels, out).expect("sine block")
}

#[test]
fn active_workers_reports_actual_admitted_workers_not_core_capacity() {
    let tone = sine_block(440.0, 0.25, 4800, 2);
    let mut single = Mixer::new(RATE);
    let bus = single.add_bus(BusSettings::default()).unwrap();
    single
        .add_track(TrackSettings {
            name: "SoloTrack".into(),
            routes: vec![Route::post_fader(bus, 0.0)],
            ..TrackSettings::default()
        })
        .unwrap();
    let rep1 = single.mix(&[tone.clone()]).unwrap();
    assert_eq!(
        rep1.active_workers, 1,
        "single-track, single-bus mix must admit exactly 1 active worker, not host core count ({})",
        rep1.worker_capacity
    );
    assert_eq!(rep1.track_workers_admitted, 1);
    assert_eq!(rep1.bus_workers_admitted, 1);
    assert!(rep1.worker_capacity >= 1);

    // Multi-track mix scales admitted workers up to min(tracks, policy cores).
    let mut multi = Mixer::new(RATE);
    let mbus = multi.add_bus(BusSettings::default()).unwrap();
    let track_count = 6usize;
    for i in 0..track_count {
        multi
            .add_track(TrackSettings {
                name: format!("Track-{i}"),
                routes: vec![Route::post_fader(mbus, -6.0)],
                ..TrackSettings::default()
            })
            .unwrap();
    }
    let blocks = vec![tone; track_count];
    let rep_multi = multi.mix(&blocks).unwrap();
    let expected_tracks = multi.topology().cores.min(track_count).max(1);
    assert_eq!(rep_multi.track_workers_admitted, expected_tracks);
    assert_eq!(rep_multi.active_workers, expected_tracks);
    assert!(rep_multi.active_workers <= rep_multi.worker_capacity);
}

#[test]
fn heterogeneous_compute_and_unified_memory_topology_receipt() {
    let tone = sine_block(1000.0, 0.2, 2400, 2);
    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).unwrap();
    mixer
        .add_track(TrackSettings {
            routes: vec![Route::post_fader(bus, 0.0)],
            ..TrackSettings::default()
        })
        .unwrap();
    mixer.set_compute_policy(ComputePolicy {
        preferred_backend: ComputeBackendPreference::Auto,
        disabled_accelerators: Vec::new(),
    });
    let rep = mixer.mix(&[tone.clone()]).unwrap();
    let receipt = &rep.compute_receipt;
    assert_eq!(receipt.requested_backend, "auto");
    assert!(!receipt.operation_receipts.is_empty());
    if disc_os_ffi::audio_gpu::is_available() {
        assert!(
            receipt.executed_device.contains("gpu_compute"),
            "GPU compute should execute by default on GPU-capable host: {receipt:?}"
        );
        assert!(
            receipt.transfer_bytes > 0,
            "GPU compute dispatch must measure real transfer bytes"
        );
        assert!(
            receipt
                .operation_receipts
                .iter()
                .any(|op| op.operation == "bus_matrix_mix" && op.executed_device == "gpu_compute"),
            "expected per-operation gpu_compute receipt for bus_matrix_mix: {:?}",
            receipt.operation_receipts
        );
    } else {
        assert_eq!(receipt.executed_device, "cpu_simd");
    }
    assert!(!receipt.cpu_arch.is_empty());
    assert!(receipt.vector_width_bits >= 64);
    assert!(receipt.effective_memory_bytes > 0);
    assert!(receipt.execution_time_us < 10_000_000);
    if receipt.unified_memory {
        assert!(
            receipt.effective_memory_bytes <= receipt.system_memory_bytes.max(1),
            "unified memory must be single-counted (never double-counted as host + VRAM)"
        );
    }

    // Explicitly disabling accelerators yields deterministic CPU SIMD fallback with exact numerical match.
    mixer.set_compute_policy(ComputePolicy {
        preferred_backend: ComputeBackendPreference::Gpu,
        disabled_accelerators: vec!["all".into()],
    });
    let rep_disabled = mixer.mix(&[tone]).unwrap();
    assert_eq!(rep_disabled.compute_receipt.executed_device, "cpu_simd");
    assert_eq!(rep_disabled.compute_receipt.transfer_bytes, 0);
    assert!(
        rep_disabled
            .compute_receipt
            .operation_receipts
            .iter()
            .all(|op| op.executed_device == "cpu_simd"),
        "disabled GPU must dispatch every operation to cpu_simd"
    );
    let max_diff = rep
        .output
        .samples()
        .iter()
        .zip(rep_disabled.output.samples().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "GPU and CPU SIMD outputs must agree within studio precision, got max_diff={max_diff}"
    );
    assert!(
        rep_disabled
            .compute_receipt
            .discovered_accelerators
            .iter()
            .all(|a| !a.enabled),
        "all accelerators should report enabled=false when disabled"
    );
    assert!(
        rep_disabled.compute_receipt.fallback_reason.is_some(),
        "expected truthful fallback reason when requesting disabled GPU"
    );
}

#[test]
fn pro_eq_phase_modes_spectral_dynamic_slopes_and_multichannel_targets() {
    // 1. Extended slopes: 6, 18, 30, 36, 72, 96, brickwall, fractional 15.5 dB/oct.
    let s6 = EqSlope::parse_str("6").unwrap();
    let s18 = EqSlope::parse_str("18db").unwrap();
    let s36 = EqSlope::parse_str("36").unwrap();
    let s72 = EqSlope::parse_str("72").unwrap();
    let s96 = EqSlope::parse_str("96").unwrap();
    let sbw = EqSlope::parse_str("brickwall").unwrap();
    let sfrac = EqSlope::parse_str("15.5").unwrap();
    assert_eq!(s6, EqSlope::Db6);
    assert_eq!(s18, EqSlope::Db18);
    assert_eq!(s36, EqSlope::Db36);
    assert_eq!(s72, EqSlope::Db72);
    assert_eq!(s96, EqSlope::Db96);
    assert_eq!(sbw, EqSlope::Brickwall);
    assert_eq!(sfrac, EqSlope::Fractional(155));

    let make_hpf = |slope| EqSettings {
        high_pass_hz: Some(250.0),
        high_pass_slope: slope,
        ..EqSettings::default()
    };
    let m6 = make_hpf(s6).magnitude_db(60.0, RATE);
    let m155 = make_hpf(sfrac).magnitude_db(60.0, RATE);
    let m36 = make_hpf(s36).magnitude_db(60.0, RATE);
    let m96 = make_hpf(s96).magnitude_db(60.0, RATE);
    let mbw = make_hpf(sbw).magnitude_db(60.0, RATE);
    assert!(m6 > m155 && m155 > m36 && m36 > m96, "slopes must steepen monotonically: {m6}, {m155}, {m36}, {m96}");
    assert!(mbw < -60.0, "brickwall HPF must attenuate far below cutoff: {mbw}");

    // 2. Natural Phase (2x oversampled) reduces high-frequency Nyquist cramping compared to Zero Latency.
    let bell_16k = EqBand::peaking(16_000.0, 6.0, 2.0);
    let zl = EqSettings {
        phase_mode: EqPhaseMode::ZeroLatency,
        bands: vec![bell_16k],
        ..EqSettings::default()
    };
    let np = EqSettings {
        phase_mode: EqPhaseMode::NaturalPhase,
        bands: vec![bell_16k],
        ..EqSettings::default()
    };
    let high_tone = sine_block(18_500.0, 0.25, 4800, 2);
    let run_eq = |eq: EqSettings, blk: &Block| {
        let mut m = Mixer::new(RATE);
        let b = m.add_bus(BusSettings::default()).unwrap();
        m.add_track(TrackSettings {
            routes: vec![Route::post_fader(b, 0.0)],
            eq,
            ..TrackSettings::default()
        })
        .unwrap();
        m.mix(&[blk.clone()]).unwrap()
    };
    let rep_zl = run_eq(zl, &high_tone);
    let rep_np = run_eq(np, &high_tone);
    assert!(rep_np.pdc_latency_frames > 0, "Natural Phase reports half-band oversampling PDC latency");
    assert!(
        (rep_np.output_rms_db - rep_zl.output_rms_db).abs() > 0.1,
        "Natural Phase 2x oversampling must produce distinct uncramped high-frequency response"
    );

    // 3. Linear Phase symmetric FIR produces linear-phase symmetric impulse response and PDC compensation.
    let mut impulse = vec![0.0f32; 4096 * 2];
    impulse[512 * 2] = 0.8;
    impulse[512 * 2 + 1] = 0.8;
    let imp_block = Block::new(2, impulse).unwrap();
    let lp = EqSettings {
        phase_mode: EqPhaseMode::LinearPhase,
        linear_phase_taps: 129,
        bands: vec![EqBand::peaking(2000.0, -6.0, 1.5)],
        ..EqSettings::default()
    };
    let rep_lp = run_eq(lp, &imp_block);
    assert_eq!(rep_lp.pdc_latency_frames, 64, "129-tap linear-phase FIR has 64-frame PDC latency");
    // Locate peak sample in left channel and verify symmetry around peak.
    let left: Vec<f32> = rep_lp.output.samples().iter().step_by(2).copied().collect();
    let (peak_idx, _) = left
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap();
    assert!(peak_idx >= 512 + 60 && peak_idx <= 512 + 68, "peak delayed by FIR half-length: {peak_idx}");
    for offset in 1..=20 {
        let before = left[peak_idx - offset];
        let after = left[peak_idx + offset];
        assert!(
            (before - after).abs() < 1e-4,
            "Linear Phase impulse must be symmetric at offset {offset}: before={before}, after={after}"
        );
    }

    // 4. Spectral Dynamic EQ: attenuates a loud resonant frequency bin while preserving a quiet neighboring bin.
    let frames = 16_384usize;
    let mut two_tones = Vec::with_capacity(frames * 2);
    for n in 0..frames {
        let t = n as f64 / RATE as f64;
        // Loud 1500 Hz resonance (-6 dBFS) + quiet 4500 Hz harmonic (-24 dBFS).
        let s = (0.5 * (2.0 * std::f64::consts::PI * 1500.0 * t).sin()
            + 0.06 * (2.0 * std::f64::consts::PI * 4500.0 * t).sin()) as f32;
        two_tones.push(s);
        two_tones.push(s);
    }
    let spec_blk = Block::new(2, two_tones).unwrap();
    let mut sm = Mixer::new(RATE);
    let sb = sm.add_bus(BusSettings::default()).unwrap();
    sm.add_track(TrackSettings {
        routes: vec![Route::post_fader(sb, 0.0)],
        spectral_dynamic_eq: vec![SpectralDynamicEqBand {
            frequency_hz: 1500.0,
            q: 1.5,
            threshold_db: -26.0,
            ratio: 6.0,
            range_db: -18.0,
            attack_ms: 5.0,
            release_ms: 40.0,
            tilt_db_per_oct: 0.0,
            channel: EqChannelTarget::Stereo,
        }],
        ..TrackSettings::default()
    })
    .unwrap();
    let spec_rep = sm.mix(&[spec_blk.clone()]).unwrap();
    // Measure Goertzel bin energy at 1500 Hz vs 4500 Hz in second half of signal.
    let goertzel = |samples: &[f32], freq: f64| -> f64 {
        let start = frames / 2;
        let len = frames - start;
        let mut re = 0.0;
        let mut im = 0.0;
        for i in 0..len {
            let v = f64::from(samples[(start + i) * 2]);
            let ph = 2.0 * std::f64::consts::PI * freq * (start + i) as f64 / RATE as f64;
            re += v * ph.cos();
            im -= v * ph.sin();
        }
        (re * re + im * im).sqrt() / len as f64
    };
    let in_1500 = goertzel(spec_blk.samples(), 1500.0);
    let out_1500 = goertzel(spec_rep.output.samples(), 1500.0);
    let in_4500 = goertzel(spec_blk.samples(), 4500.0);
    let out_4500 = goertzel(spec_rep.output.samples(), 4500.0);
    let cut_1500_db = 20.0 * (out_1500 / in_1500.max(1e-12)).log10();
    let cut_4500_db = 20.0 * (out_4500 / in_4500.max(1e-12)).log10();
    assert!(
        cut_1500_db < -6.0 && cut_4500_db > -2.5,
        "Spectral Dynamic EQ must surgically cut loud 1500 Hz ({cut_1500_db:.2} dB) without crushing quiet 4500 Hz ({cut_4500_db:.2} dB)"
    );

    // 5. Multichannel per-band EQ targeting (Center channel only in 5.1 bed).
    let mut bed51 = vec![0.0f32; 4800 * 6];
    for f in 0..4800 {
        let s = (0.3 * (2.0 * std::f64::consts::PI * 1000.0 * f as f64 / RATE as f64).sin()) as f32;
        for c in 0..6 {
            bed51[f * 6 + c] = s;
        }
    }
    let blk51 = Block::new(6, bed51).unwrap();
    let mut m51 = Mixer::new(RATE);
    let b51 = m51
        .add_bus(BusSettings {
            channels: 6,
            layout: Some(SpeakerLayout::Surround51),
            ..BusSettings::default()
        })
        .unwrap();
    m51.add_track(TrackSettings {
        channels: 6,
        source_layout: Some(SpeakerLayout::Surround51),
        routes: vec![Route::post_fader(b51, 0.0)],
        eq: EqSettings {
            bands: vec![EqBand::peaking(1000.0, -12.0, 2.0).with_channel(EqChannelTarget::Center)],
            ..EqSettings::default()
        },
        ..TrackSettings::default()
    })
    .unwrap();
    let rep51 = m51.mix(&[blk51]).unwrap();
    let ch_rms = |ch: usize| -> f64 {
        let mut sum = 0.0;
        for f in 1200..4800 {
            let v = f64::from(rep51.output.samples()[f * 6 + ch]);
            sum += v * v;
        }
        20.0 * (sum / 3600.0).sqrt().max(1e-12).log10()
    };
    let l_db = ch_rms(0);
    let c_db = ch_rms(2);
    assert!(
        (c_db - l_db) < -10.0,
        "Center-targeted EQ band must cut only Center (ch 2={c_db:.2} dB) vs Left (ch 0={l_db:.2} dB)"
    );
}

#[test]
fn immersive_spatial_beds_3d_objects_ambisonics_binaural_and_downmix() {
    let mono_tone = sine_block(600.0, 0.4, 4800, 1);

    let to_planar = |blk: &Block| -> Vec<Vec<f64>> {
        let chs = blk.channels();
        let frames = blk.frames();
        let mut out = vec![vec![0.0f64; frames]; chs];
        for f in 0..frames {
            for c in 0..chs {
                out[c][f] = f64::from(blk.samples()[f * chs + c]);
            }
        }
        out
    };
    let planar_energy = |ch: &[f64]| -> f64 {
        let s: f64 = ch.iter().map(|v| v * v).sum();
        (s / ch.len().max(1) as f64).sqrt()
    };
    let ch_energy = |blk: &Block, ch: usize| -> f64 {
        let chs = blk.channels();
        let mut s = 0.0;
        for f in 0..blk.frames() {
            let v = f64::from(blk.samples()[f * chs + ch]);
            s += v * v;
        }
        (s / blk.frames().max(1) as f64).sqrt()
    };

    // 1. 7.1.4 Immersive Bed with an elevated front-right 3D audio object.
    let mut m714 = Mixer::new(RATE);
    let b714 = m714
        .add_bus(BusSettings {
            name: "ImmersiveMaster".into(),
            channels: 12,
            layout: Some(SpeakerLayout::Immersive714),
            ..BusSettings::default()
        })
        .unwrap();
    m714.add_track(TrackSettings {
        name: "HeightObject".into(),
        channels: 1,
        source_layout: Some(SpeakerLayout::Mono),
        spatial_object: Some(SpatialObjectSettings {
            azimuth_deg: 35.0,
            elevation_deg: 45.0,
            distance: 1.0,
            spread: 0.0,
            lfe_send_db: f64::NEG_INFINITY,
            binaural: false,
        }),
        routes: vec![Route::post_fader(b714, 0.0)],
        ..TrackSettings::default()
    })
    .unwrap();
    let rep714 = m714.mix(&[mono_tone.clone()]).unwrap();
    assert_eq!(rep714.output.channels(), 12);
    assert_eq!(rep714.spatial_output_layout, Some(SpeakerLayout::Immersive714));
    // Channel 9 in 7.1.4 is Top Front Right (Rtf); Channel 8 is Top Front Left (Ltf).
    let tfr = ch_energy(&rep714.output, 9);
    let tfl = ch_energy(&rep714.output, 8);
    assert!(
        tfr > tfl * 2.5 && tfr > 0.05,
        "elevated right object must route strongly to Rtf ({tfr:.4}) vs Ltf ({tfl:.4})"
    );

    // 2. Layout-aware ITU-R BS.775 Lo/Ro downmix from 7.1.4 to Stereo.
    let planar714 = to_planar(&rep714.output);
    let stereo_dm = convert_layout(
        &planar714,
        SpeakerLayout::Immersive714,
        SpeakerLayout::Stereo,
        DownmixSettings::default(),
        RATE,
    );
    assert_eq!(stereo_dm.len(), 2);
    assert!(
        planar_energy(&stereo_dm[1]) > planar_energy(&stereo_dm[0]) * 1.8,
        "Lo/Ro downmix must preserve right-side localization"
    );

    // 3. Ambisonics FOA encode -> yaw rotation (+90 deg) -> Binaural HRTF decode.
    let mut m_ambi = Mixer::new(RATE);
    let b_foa = m_ambi
        .add_bus(BusSettings {
            name: "FoaBus".into(),
            channels: 4,
            layout: Some(SpeakerLayout::AmbisonicsFoa),
            ambisonics_rotation_deg: Some([90.0, 0.0, 0.0]),
            ..BusSettings::default()
        })
        .unwrap();
    let b_bin = m_ambi
        .add_bus(BusSettings {
            name: "BinauralMonitor".into(),
            destination: Destination::Monitor,
            channels: 2,
            layout: Some(SpeakerLayout::Binaural),
            downmix: Some(DownmixSettings {
                mode: DownmixMode::Binaural,
                ..DownmixSettings::default()
            }),
            ..BusSettings::default()
        })
        .unwrap();
    m_ambi
        .add_track(TrackSettings {
            name: "FrontObject".into(),
            channels: 1,
            spatial_object: Some(SpatialObjectSettings {
                azimuth_deg: 90.0,
                elevation_deg: 0.0,
                distance: 1.0,
                spread: 0.0,
                lfe_send_db: f64::NEG_INFINITY,
                binaural: true,
            }),
            routes: vec![Route::post_fader(b_foa, 0.0), Route::post_fader(b_bin, 0.0)],
            ..TrackSettings::default()
        })
        .unwrap();
    let rep_ambi = m_ambi.mix(&[mono_tone.clone()]).unwrap();
    assert_eq!(rep_ambi.output.channels(), 4);
    assert_eq!(rep_ambi.spatial_output_layout, Some(SpeakerLayout::AmbisonicsFoa));
    assert_eq!(rep_ambi.monitor.channels(), 2);
    assert_eq!(rep_ambi.spatial_monitor_layout, Some(SpeakerLayout::Binaural));
    let bin_l = ch_energy(&rep_ambi.monitor, 0);
    let bin_r = ch_energy(&rep_ambi.monitor, 1);
    assert!(
        bin_r > bin_l * 1.15,
        "right-side Binaural HRTF object must produce right-ear ILD cue (L={bin_l:.4}, R={bin_r:.4})"
    );

    // 4. 9.1.6 and Ambisonics HOA3 channel counts + layout conversion.
    assert_eq!(SpeakerLayout::Immersive916.channels(), 16);
    assert_eq!(SpeakerLayout::AmbisonicsHoa3.channels(), 16);
    let planar_mono = to_planar(&mono_tone);
    let hoa3 = convert_layout(
        &planar_mono,
        SpeakerLayout::Mono,
        SpeakerLayout::AmbisonicsHoa3,
        DownmixSettings::default(),
        RATE,
    );
    assert_eq!(hoa3.len(), 16);
    assert!(planar_energy(&hoa3[0]) > 0.1);
}

#[test]
fn plugin_rack_builtin_dsp_and_strict_external_path_validation() {
    let tone = sine_block(500.0, 0.35, 4800, 2);
    let plugins_meta = builtin_plugins_json();
    assert!(plugins_meta.len() >= 6);

    // Built-in tape saturator adds odd harmonics (total energy changes cleanly & stays bounded).
    let mut m = Mixer::new(RATE);
    let b = m.add_bus(BusSettings::default()).unwrap();
    let mut params = std::collections::BTreeMap::new();
    params.insert("drive".into(), 3.0);
    m.add_track(TrackSettings {
        routes: vec![Route::post_fader(b, 0.0)],
        plugins: vec![PluginSlotSettings {
            id: "builtin:tape_saturator".into(),
            path: None,
            bypass: false,
            mix: 1.0,
            params,
        }],
        ..TrackSettings::default()
    })
    .unwrap();
    let rep = m.mix(&[tone.clone()]).unwrap();
    assert_eq!(rep.plugin_reports.len(), 1);
    assert_eq!(rep.plugin_reports[0].abi, "builtin");
    assert!(!rep.plugin_reports[0].bypassed);
    let max_diff = rep
        .output
        .samples()
        .iter()
        .zip(tone.samples().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff > 0.05, "tape saturator must measurably shape signal: {max_diff}");

    // Strict fail-fast refusal of parent-traversal and external binary plugin paths.
    let mut m_bad = Mixer::new(RATE);
    let b_bad = m_bad.add_bus(BusSettings::default()).unwrap();
    let err = m_bad
        .add_track(TrackSettings {
            routes: vec![Route::post_fader(b_bad, 0.0)],
            plugins: vec![PluginSlotSettings {
                id: "external:evil".into(),
                path: Some("../evil.dll".into()),
                bypass: false,
                mix: 1.0,
                params: std::collections::BTreeMap::new(),
            }],
            ..TrackSettings::default()
        })
        .expect_err("parent-dir traversal plugin path must be refused");
    assert!(
        err.to_string().contains("plugin.path"),
        "expected plugin.path refusal, got {err}"
    );

    // Local declarative JSON DSP recipe runs in pure Rust (zero dynamic library loading)
    // and binary payloads (including .clap/.dll/.so or disguised ELF/PE magic) are refused.
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("disc-mixer-recipe-{stamp}"));
    std::fs::create_dir_all(&dir).unwrap();
    let recipe_path = dir.join("warm_rack.json");
    std::fs::write(
        &recipe_path,
        r#"{"name":"Warm Rack","stages":[{"id":"builtin:waveshaper","params":{"drive":4.0,"asymmetry":0.1}},{"id":"builtin:dc_blocker","params":{"cutoff_hz":20.0}}]}"#,
    )
    .unwrap();
    let mut m_rec = Mixer::new(RATE);
    let b_rec = m_rec.add_bus(BusSettings::default()).unwrap();
    m_rec
        .add_track(TrackSettings {
            routes: vec![Route::post_fader(b_rec, 0.0)],
            plugins: vec![PluginSlotSettings {
                id: "recipe:warm_rack".into(),
                path: Some(recipe_path.to_string_lossy().into_owned()),
                bypass: false,
                mix: 1.0,
                params: std::collections::BTreeMap::new(),
            }],
            ..TrackSettings::default()
        })
        .unwrap();
    let rec_rep = m_rec.mix(&[tone.clone()]).unwrap();
    assert_eq!(rec_rep.plugin_reports.len(), 1);
    assert_eq!(rec_rep.plugin_reports[0].abi, "declarative_dsp_recipe");
    assert_eq!(rec_rep.plugin_reports[0].name, "Warm Rack");
    let rec_diff = rec_rep
        .output
        .samples()
        .iter()
        .zip(tone.samples().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(rec_diff > 0.05, "declarative DSP recipe must measurably shape signal: {rec_diff}");

    // External binary file extension (.clap) must be refused cleanly, never reported as a silent no-op.
    let fake_clap = dir.join("dummy.clap");
    std::fs::write(&fake_clap, b"MZ\x90\x00").unwrap();
    let mut m_bin = Mixer::new(RATE);
    let b_bin = m_bin.add_bus(BusSettings::default()).unwrap();
    assert!(m_bin
        .add_track(TrackSettings {
            routes: vec![Route::post_fader(b_bin, 0.0)],
            plugins: vec![PluginSlotSettings {
                id: "binary:dummy".into(),
                path: Some(fake_clap.to_string_lossy().into_owned()),
                bypass: false,
                mix: 1.0,
                params: std::collections::BTreeMap::new(),
            }],
            ..TrackSettings::default()
        })
        .is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
