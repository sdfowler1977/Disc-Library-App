use super::*;
use std::f64::consts::TAU;

fn settings() -> Config {
    Config {
        stages: 4,
        rate_hz: 1.75,
        depth: 0.85,
        center_hz: 1200.0,
        stereo_phase_deg: 90.0,
        feedback: -0.35,
        mix: 0.5,
    }
}

fn apply(
    config: Config,
    samples: &[f64],
    channels: usize,
    workers: usize,
    block: usize,
) -> Vec<f64> {
    let mut filter = Phaser::new(config, 48_000, channels, None).unwrap();
    let mut out = samples.to_vec();
    let schedule = ConversionSchedule::new(workers, 65536);
    for part in out.chunks_mut(block * channels) {
        filter
            .process(part, &schedule, &AtomicBool::new(false))
            .unwrap();
    }
    out
}

#[test]
fn stationary_cascade_is_all_pass_and_half_mix_cancels_at_center() {
    let config = Config {
        stages: 2,
        depth: 0.0,
        feedback: 0.0,
        mix: 1.0,
        ..settings()
    };
    let mut impulse = vec![0.0; 8192];
    impulse[0] = 1.0;
    let response = apply(config, &impulse, 1, 2, 512);
    let energy = response.iter().map(|v| v * v).sum::<f64>();
    assert!((energy - 1.0).abs() < 1e-12);
    let input: Vec<_> = (0..8192).map(|i| (i as f64 * TAU / 40.0).sin()).collect();
    let notch = apply(Config { mix: 0.5, ..config }, &input, 1, 2, 777);
    assert!(notch[1024..].iter().all(|v| v.abs() < 1e-11));
    let peak = apply(
        Config {
            mix: 0.5,
            stages: 4,
            ..config
        },
        &input,
        1,
        2,
        777,
    );
    assert!(peak[1024..].iter().any(|v| *v > 0.99));
}

#[test]
fn modulation_is_continuous_across_blocks_and_worker_counts() {
    let samples: Vec<_> = (0..32000)
        .map(|i| ((i / 2) as f64 * 0.031).sin() * 0.3)
        .collect();
    let config = settings();
    let whole = apply(config, &samples, 2, 1, 16000);
    assert_eq!(whole, apply(config, &samples, 2, 5, 599));
    assert!(whole.chunks_exact(2).any(|p| (p[0] - p[1]).abs() > 0.05));
    let aligned = apply(
        Config {
            stereo_phase_deg: 360.0,
            ..config
        },
        &samples,
        2,
        3,
        1024,
    );
    assert!(aligned.chunks_exact(2).all(|p| p[0] == p[1]));
    assert_eq!(
        samples,
        apply(Config { mix: 0.0, ..config }, &samples, 2, 2, 913)
    );
}

#[test]
fn every_control_changes_the_render_and_mono_ignores_stereo_offset() {
    let input: Vec<_> = (0..6000).map(|i| (i as f64 * 0.32).sin() * 0.1).collect();
    let c = settings();
    let base = apply(c, &input, 2, 2, 3000);
    for other in [
        Config { stages: 5, ..c },
        Config { rate_hz: 0.13, ..c },
        Config { depth: 0.0, ..c },
        Config {
            center_hz: 150.0,
            ..c
        },
        Config { feedback: 0.6, ..c },
        Config {
            stereo_phase_deg: 0.0,
            ..c
        },
        Config { mix: 1.0, ..c },
    ] {
        let changed = apply(other, &input, 2, 2, 3000);
        assert!(base.iter().zip(changed).any(|(a, b)| (a - b).abs() > 0.001));
    }
    assert_eq!(
        apply(c, &input, 1, 2, 4096),
        apply(
            Config {
                stereo_phase_deg: -150.0,
                ..c
            },
            &input,
            1,
            2,
            4096
        )
    );
}

#[test]
fn high_feedback_full_depth_and_fast_sweeps_stay_bounded_without_channel_bleed() {
    for feedback in [-1.0 + f64::EPSILON, 1.0 - f64::EPSILON] {
        let mut input = vec![0.0; 24000 * 6];
        for (i, frame) in input.chunks_exact_mut(6).take(12000).enumerate() {
            frame[4] = (0.37 * i as f64).sin();
        }
        let config = Config {
            stages: 33,
            rate_hz: 12000.0,
            depth: 1.0,
            feedback,
            mix: 1.0,
            ..settings()
        };
        let response = apply(config, &input, 6, 4, 4800);
        assert!(response.iter().all(|v| v.is_finite() && v.abs() < 16.0));
        assert!(response
            .chunks_exact(6)
            .all(|f| f[..4] == [0.0; 4] && f[5] == 0.0));
        assert!(response.chunks_exact(6).any(|f| f[4].abs() > 0.05));
    }
}

#[test]
fn speaker_mask_controls_stereo_pairs_not_channel_parity() {
    let mut filter = Phaser::new(settings(), 48_000, 5, Some(0x607)).unwrap();
    let mut data = vec![0.25; 5000];
    filter
        .process(
            &mut data,
            &ConversionSchedule::new(3, 8192),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert!(data
        .chunks_exact(5)
        .all(|p| p[0] == p[2] && p[0] == p[3] && p[1] == p[4]));
    assert!(data.chunks_exact(5).any(|p| p[0] != p[1]));
}

#[test]
fn full_depth_extremes_at_the_representable_frequency_limits_remain_finite() {
    for center_hz in [f64::from_bits(1), 24000.0_f64.next_down()] {
        let config = Config {
            center_hz,
            rate_hz: 12000.0,
            depth: 1.0,
            feedback: 1.0_f64.next_down(),
            stereo_phase_deg: 90.0,
            ..settings()
        };
        let samples = apply(config, &[0.25; 4096], 2, 3, 512);
        assert!(samples.iter().all(|x| x.is_finite() && x.abs() < 4.0));
    }
}

#[test]
fn cancellation_at_publication_and_pre_cancelled_cli_preserve_existing_file() {
    let _guard = crate::overrides::test_env_lock();
    let dir = crate::overrides::TestDataDir::new("phaser-cancel");
    let source = dir.path.join("audio.wav");
    crate::audio_mastering::write_wave(
        &source,
        &Soundtrack::new(48000, 1, vec![0.1; 4096]),
        crate::audio_mastering::WaveFormat::Float32,
    )
    .unwrap();
    let output = dir.path.join("result.wav");
    fs::write(&output, b"keep this file").unwrap();
    let stop = AtomicBool::new(true);
    let input = json!({"source":source,"output":output,"overwrite":true});
    let error = crate::engine_cli::operation_cancellable("audio_phaser", &input.to_string(), &stop)
        .unwrap_err();
    assert!(error.contains("cancelled"), "{error}");
    {
        let stage = Staging::new(&output).unwrap();
        fs::copy(source, &stage.0).unwrap();
        assert!(stage
            .publish(&output, true, &stop)
            .unwrap_err()
            .contains("cancelled"));
    }
    assert_eq!(fs::read(&output).unwrap(), b"keep this file");
    assert!(!fs::read_dir(&dir.path)
        .unwrap()
        .flatten()
        .any(|f| f.file_name().to_string_lossy().starts_with(".phaser-")));
}

#[test]
fn control_contract_and_registry_agree_with_the_operations_widget() {
    let doc: Value = serde_json::from_str(include_str!(
        "../../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .unwrap();
    let fields = doc["controls"]["audio_phaser"]["fields"]
        .as_array()
        .unwrap();
    let tool = crate::operation_contract::tool("audio_phaser", "", "");
    let properties = tool["inputSchema"]["properties"].as_object().unwrap();
    for spec in fields {
        let name = spec.as_str().unwrap().split(':').next().unwrap();
        assert!(properties.contains_key(name), "{name}");
    }
    assert_eq!(properties.len(), fields.len() + 1);
    for invalid in [
        json!({"feedback":1}),
        json!({"feedback":-1}),
        json!({"depth":1.1}),
        json!({"stages":0}),
        json!({"center_hz":0}),
        json!({"rate_hz":-1}),
        json!({"mix":-0.5}),
        json!({"workers":2.5}),
        json!({"stereo_phase_deg":null}),
        json!({"unknown":true}),
        json!({"overwrite":true}),
        json!({"track":1}),
        json!({"source":"a.wav"}),
    ] {
        assert!(
            crate::engine_cli::validate_operation_defaults("audio_phaser", &invalid.to_string())
                .is_err(),
            "{invalid}"
        );
    }
}
