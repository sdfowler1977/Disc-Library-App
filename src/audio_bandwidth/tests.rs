use super::*;
use crate::media_pipeline::compute::ConversionSchedule;
use std::f64::consts::TAU;

fn options() -> Options {
    let defaults = crate::settings_registry::OPERATIONS
        .iter()
        .find(|op| op.0 == "audio_bandwidth_extension")
        .unwrap()
        .2;
    Options::parse(serde_json::from_str(defaults).unwrap()).unwrap()
}

fn tones(rate: u32, freq: f64, length: usize) -> Soundtrack {
    Soundtrack::new(
        rate,
        2,
        (0..length)
            .flat_map(|i| {
                let x = 0.25 * (freq * TAU * i as f64 / rate as f64).sin() as f32;
                [x, -x]
            })
            .collect(),
    )
}

fn amplitude(pcm: &[f64], freq: f64, rate: u32) -> f64 {
    let middle = pcm.len() / 4;
    let data = &pcm[middle..pcm.len() - middle];
    let (mut x, mut y) = (0.0, 0.0);
    for (i, &s) in data.iter().step_by(2).enumerate() {
        let (a, b) = (TAU * i as f64 * freq / rate as f64).sin_cos();
        x += s * a;
        y += s * b;
    }
    4.0 * x.hypot(y) / data.len() as f64
}

#[test]
fn off_bin_harmonics_preserve_phase_and_ignore_worker_order() {
    let input = tones(16000, 3078.0, 16000);
    let mut config = options();
    config.sample_rate = 48000;
    let run = |workers, options: &Options, cross| {
        let schedule = ConversionSchedule::new(workers, 65536);
        let stop = AtomicBool::new(false);
        let engine = Spectrum::new(options, &schedule, &stop);
        let edge = engine.edge(&input).unwrap();
        assert!((edge - 3078.0).abs() < 8.0, "{edge}");
        let dry = engine.resample(&input).unwrap();
        assert_eq!(dry.len(), 96000);
        assert!((amplitude(&dry, 3078.0, 48000) - 0.25).abs() < 0.0001);
        let high = engine.extend(&dry, 2, cross, edge).unwrap();
        assert_eq!(schedule.observed_workers(), workers);
        high
    };
    let high = run(1, &config, 8000.);
    assert_eq!(run(4, &config, 8000.), high);
    assert!(amplitude(&high, 9234., 48000) > 0.015);
    assert!(amplitude(&high, 6156., 48000) < 0.00001);
    assert!(amplitude(&high, 3078., 48000) < 0.00001);
    assert!(amplitude(&run(2, &config, 10000.), 9234., 48000) < 0.00001);
    config.strength = 0.25;
    let half = run(2, &config, 8000.);
    assert!(half.iter().zip(high).all(|(a, b)| a * 2.0 == b));
}

#[test]
fn silence_dc_and_bypass_add_no_tones() {
    let mut opts = options();
    opts.sample_rate = 44100;
    let schedule = ConversionSchedule::new(3, 65536);
    let stop = AtomicBool::new(false);
    for value in [0.0, 0.25] {
        let input = Soundtrack::new(44100, 1, vec![value; 5001]);
        let engine = Spectrum::new(&opts, &schedule, &stop);
        assert_eq!(engine.edge(&input).unwrap(), 0.0);
        assert!(engine
            .extend(&engine.resample(&input).unwrap(), 1, 0., 0.)
            .unwrap()
            .iter()
            .all(|v| *v == 0.0));
    }
    opts.strength = 0.0;
    let input = tones(44100, 5500., 6001);
    let engine = Spectrum::new(&opts, &schedule, &stop);
    let dry = engine.resample(&input).unwrap();
    assert!(dry.iter().zip(&input.samples).all(|(&a, &b)| a == b as f64));
    assert!(engine
        .extend(&dry, 2, 8000., 5500.)
        .unwrap()
        .iter()
        .all(|v| *v == 0.0));
}

#[test]
fn non_integer_conversion_preserves_duration_and_rejects_aliases() {
    let mut opts = options();
    opts.sample_rate = 22050;
    let schedule = ConversionSchedule::new(3, 65536);
    let stop = AtomicBool::new(false);
    let engine = Spectrum::new(&opts, &schedule, &stop);
    let audio = tones(48000, 17000., 48001);
    let dry = engine.resample(&audio).unwrap();
    assert_eq!(dry.len(), 44100);
    assert!(dry[300..dry.len() - 300].iter().all(|v| v.abs() < 0.00001));
}

#[test]
fn cancellation_is_local_and_cannot_replace_a_delivery() {
    let _lock = crate::overrides::test_env_lock();
    let data = crate::overrides::TestDataDir::new("bandwidth-cancel");
    let from = data.path.join("in.wav");
    let to = data.path.join("out.wav");
    crate::audio_mastering::write_wave(
        &from,
        &tones(24000, 4000., 2400),
        crate::audio_mastering::WaveFormat::Float32,
    )
    .unwrap();
    std::fs::write(&to, b"original").unwrap();
    let request = json!({"source":from,"output":to,"overwrite":true,"workers":2});
    let flag = AtomicBool::new(true);
    let render = || {
        crate::engine_cli::operation_cancellable(
            "audio_bandwidth_extension",
            &request.to_string(),
            &flag,
        )
    };
    let error = render().unwrap_err();
    assert!(error.contains("cancelled"), "{error}");
    assert_eq!(std::fs::read(&to).unwrap(), b"original");
    flag.store(false, Ordering::Release);
    let result = render().unwrap();
    assert_eq!(result["tracks"][0]["output_frames"], 9600);
    assert!(crate::audio_mastering::read_wave(&to).is_ok());
}

#[test]
fn fractional_legacy_picture_rate_survives_the_soundtrack_path() {
    let video = audio_io::DecodedVideo {
        width: 32,
        height: 16,
        fps: (30000, 1001),
        frames: vec![vec![128; 32 * 16 * 3]; 3],
    };
    let encoded = audio_io::encode_decoded_video(&video).unwrap();
    assert_eq!(encoded.timescale, 30000);
    assert_eq!(encoded.durations, [1001, 1001, 1001]);
    assert_eq!(encoded.fps, video.fps);
}

#[test]
fn detection_threshold_and_harmonic_decay_control_the_added_band() {
    let mut source = tones(16000, 2000., 16000);
    let quiet = tones(16000, 5125., 16000);
    for (s, q) in source.samples.iter_mut().zip(quiet.samples) {
        *s += q * 0.01;
    }
    let mut opts = options();
    opts.sample_rate = 48000;
    let stop = AtomicBool::new(false);
    let schedule = ConversionSchedule::new(2, 65536);
    let engine = Spectrum::new(&opts, &schedule, &stop);
    assert!((engine.edge(&source).unwrap() - 5125.).abs() < 1.);
    opts.threshold_db = -30.;
    let engine = Spectrum::new(&opts, &schedule, &stop);
    let edge = engine.edge(&source).unwrap();
    assert!((edge - 2000.).abs() < 1.);
    let dry = engine.resample(&source).unwrap();
    let high = engine.extend(&dry, 2, 7000., edge).unwrap();
    opts.harmonic_decay += 1.;
    let softer = Spectrum::new(&opts, &schedule, &stop)
        .extend(&dry, 2, 7000., edge)
        .unwrap();
    let strength = amplitude(&high, 8000., 48000);
    assert!(strength > 0.01);
    assert!((strength / amplitude(&softer, 8000., 48000) - 4.).abs() < 0.01);
}

#[test]
fn aperiodic_texture_is_reconstructed_deterministically_without_tonal_leakage() {
    let noise = Soundtrack::new(
        16000,
        1,
        (0..16000)
            .scan(0x9e37_79b9_7f4a_7c15u64, |state, _| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                Some(((*state >> 40) as i32 - (1 << 23)) as f32 / (1 << 24) as f32)
            })
            .collect(),
    );
    let mut config = options();
    config.sample_rate = 48000;
    config.strength = 0.75;
    let render = |workers| {
        let schedule = ConversionSchedule::new(workers, 65536);
        let stop = AtomicBool::new(false);
        let engine = Spectrum::new(&config, &schedule, &stop);
        let edge = engine.edge(&noise).unwrap();
        assert!(edge > 7000.0, "measured noise edge was {edge}");
        let dry = engine.resample(&noise).unwrap();
        let high = engine.extend(&dry, 1, edge, edge).unwrap();
        let rms = (high.iter().map(|value| value * value).sum::<f64>() / high.len() as f64).sqrt();
        assert!(rms > 0.02, "aperiodic output RMS was {rms}");
        high
    };
    let single = render(1);
    assert_eq!(render(4), single);

    let tone = Soundtrack::new(
        16000,
        1,
        (0..16000)
            .map(|frame| (0.25 * (TAU * 2000.0 * frame as f64 / 16000.0).sin()) as f32)
            .collect(),
    );
    let stop = AtomicBool::new(false);
    let schedule = ConversionSchedule::new(2, 65536);
    let engine = Spectrum::new(&config, &schedule, &stop);
    let edge = engine.edge(&tone).unwrap();
    let dry = engine.resample(&tone).unwrap();
    let high = engine.extend(&dry, 1, edge, edge).unwrap();
    let start = high.len() / 4;
    let end = high.len() - start;
    let (mut in_phase, mut quadrature) = (0.0, 0.0);
    for (frame, sample) in high[start..end].iter().enumerate() {
        let angle = TAU * 9000.0 * frame as f64 / config.sample_rate as f64;
        in_phase += sample * angle.sin();
        quadrature += sample * angle.cos();
    }
    let leakage = 2.0 * in_phase.hypot(quadrature) / (end - start) as f64;
    assert!(leakage < 0.0001, "tonal leakage was {leakage}");
}
