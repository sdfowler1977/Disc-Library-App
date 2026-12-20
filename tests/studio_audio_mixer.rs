//! The studio mixer, exercised through its own module.
//!
//! The module under test is pulled in directly, so the desk is driven the
//! way a host drives it: sources in, two mixes out, and the numbers the desk
//! reports checked against what the signal path has to produce.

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
        .mix(&[
            loud_source,
            muted_source,
            Block::silent(2, frames),
        ])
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

        let report = mixer
            .mix(&[source.clone()])
            .expect("a mix of one track");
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
            output[frame * channels], 0.0,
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
fn the_default_equalizer_holds_three_bands() {
    assert_eq!(
        EqSettings::default().bands.len(),
        3,
        "the default equalizer holds three bands"
    );
}

#[test]
fn the_equalizer_carries_whatever_number_of_bands_it_is_given() {
    let frames = RATE as usize;
    let source = stereo_of(&tone(frames, 1000.0, 0.5, 0.0));
    let input_level = level_db(source.samples());

    // Seven bands, the fourth of which peaks on the tone itself. A band the
    // track is given has to be a band the equalizer carries and processes,
    // whatever the count.
    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("a bus");
    let mut settings = TrackSettings::default();
    settings.eq = EqSettings {
        bands: vec![
            EqBand::peaking(250.0, 0.0, 1.0),
            EqBand::peaking(500.0, 0.0, 1.0),
            EqBand::peaking(750.0, 0.0, 1.0),
            EqBand::peaking(1000.0, 6.0, 1.0),
            EqBand::peaking(1500.0, 0.0, 1.0),
            EqBand::peaking(2000.0, 0.0, 1.0),
            EqBand::peaking(4000.0, 0.0, 1.0),
        ],
    };
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    mixer.add_track(settings).expect("a track");

    let report = mixer.mix(&[source]).expect("a mix of one track");
    // The second half of the block, so the filters have settled.
    let settled = &report.output.samples()[report.output.channels() * frames / 2..];
    let measured = level_db(settled);
    let expected = input_level + 6.0;
    assert!(
        (measured - expected).abs() < 0.1,
        "the fourth band of seven holds the tone at {expected} decibels, found {measured}"
    );
}

#[test]
fn a_track_takes_more_bands_when_it_is_given_them() {
    let frames = RATE as usize;
    let source = stereo_of(&tone(frames, 1000.0, 0.5, 0.0));
    let input_level = level_db(source.samples());

    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("a bus");
    let mut settings = TrackSettings::default();
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    let track = mixer.add_track(settings.clone()).expect("a track");

    let report = mixer.mix(&[source.clone()]).expect("a mix of one track");
    let settled = &report.output.samples()[report.output.channels() * frames / 2..];
    assert!(
        (level_db(settled) - input_level).abs() < 0.05,
        "the default equalizer holds the tone where it is"
    );

    // Five bands, the last of which peaks on the tone. The track has to take
    // the bands it is given, whatever their count.
    settings.eq = EqSettings {
        bands: vec![
            EqBand::peaking(250.0, 0.0, 1.0),
            EqBand::peaking(500.0, 0.0, 1.0),
            EqBand::peaking(750.0, 0.0, 1.0),
            EqBand::peaking(1500.0, 0.0, 1.0),
            EqBand::peaking(1000.0, 6.0, 1.0),
        ],
    };
    mixer
        .set_track_settings(track, settings)
        .expect("the new settings");

    let report = mixer.mix(&[source]).expect("a mix of one track");
    let settled = &report.output.samples()[report.output.channels() * frames / 2..];
    let measured = level_db(settled);
    let expected = input_level + 6.0;
    assert!(
        (measured - expected).abs() < 0.1,
        "the fifth band of five holds the tone at {expected} decibels, found {measured}"
    );
}

#[test]
fn no_count_refuses_the_bands() {
    let frames = RATE as usize;
    let source = stereo_of(&tone(frames, 1000.0, 0.5, 0.0));
    let input_level = level_db(source.samples());

    // Sixty-four bands, every one of them flat: nothing counts the bands and
    // refuses them, so the whole equalizer passes the tone through.
    let mut mixer = Mixer::new(RATE);
    let bus = mixer.add_bus(BusSettings::default()).expect("a bus");
    let mut settings = TrackSettings::default();
    settings.eq = EqSettings {
        bands: (0..64)
            .map(|index| EqBand::peaking(200.0 + index as f64 * 100.0, 0.0, 1.0))
            .collect(),
    };
    settings.routes = vec![Route::post_fader(bus, 0.0)];
    mixer.add_track(settings).expect("a track");

    let report = mixer.mix(&[source]).expect("a mix of one track");
    let settled = &report.output.samples()[report.output.channels() * frames / 2..];
    let measured = level_db(settled);
    assert!(
        (measured - input_level).abs() < 0.05,
        "sixty-four flat bands hold {input_level} decibels, found {measured}"
    );
}

#[test]
fn two_desks_of_the_same_settings_hold_the_same_numbers() {
    // The channel strips run across the cores the machine has and the results
    // are put back together in a fixed order, so two desks of the same
    // settings hold the same numbers, sample for sample.
    let frames = 2048;
    let sources: Vec<Block> = (0..8)
        .map(|index| stereo_of(&tone(frames, 300.0 + index as f64 * 150.0, 0.4, 0.0)))
        .collect();

    let build = || {
        let mut mixer = Mixer::new(RATE);
        let bus = mixer.add_bus(BusSettings::default()).expect("a bus");
        for index in 0..8usize {
            let mut settings = TrackSettings::default();
            settings.name = format!("Track {index}");
            settings.eq = EqSettings {
                bands: vec![
                    EqBand::peaking(400.0 + index as f64 * 200.0, 3.0, 1.0),
                    EqBand::peaking(2000.0, -2.0, 0.7),
                ],
            };
            settings.routes = vec![Route::post_fader(bus, 0.0)];
            mixer.add_track(settings).expect("a track");
        }
        mixer
    };

    let first = build().mix(&sources).expect("a mix of eight tracks");
    let second = build().mix(&sources).expect("a mix of eight tracks");
    assert_eq!(
        first.output.samples(),
        second.output.samples(),
        "two desks of the same settings hold the same numbers"
    );
    assert_eq!(
        first.monitor.samples(),
        second.monitor.samples(),
        "two desks of the same settings hold the same monitor numbers"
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
    let source = stereo_of(&tone(
        frames,
        12000.0,
        1.0,
        std::f64::consts::FRAC_PI_4,
    ));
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
    let source = stereo_of(&tone(
        frames,
        12000.0,
        1.0,
        std::f64::consts::FRAC_PI_4,
    ));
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
    assert_eq!(mixer.track_settings(track).expect("the track").name, "Voice");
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
    let report = mixer.mix(&[Block::silent(2, 8)]).expect_err("the desk refuses the bus");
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
    let report = mixer.track_settings(7).expect_err("the desk refuses the track");
    assert!(
        matches!(report, MixerError::UnknownTrack { index: 7 }),
        "the desk refuses the track, found {report:?}"
    );
}
