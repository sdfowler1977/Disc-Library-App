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
    };
    assert_eq!(EqSlope::from_db_per_octave(12), Some(EqSlope::Db12));
    assert_eq!(EqSlope::from_db_per_octave(36), None);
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
