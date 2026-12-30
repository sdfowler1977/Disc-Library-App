// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::*;
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::compute::ConversionSchedule;

fn effect() -> Chorus {
    Chorus {
        voices: 1,
        delay_ms: 2.0,
        rate_hz: 0.0,
        depth_ms: 0.0,
        stereo_spread: 0.0,
        feedback: 0.0,
        mix: 1.0,
    }
}

fn render(config: Chorus, input: &[f32], channels: usize, workers: usize) -> Vec<f32> {
    let mut track = Soundtrack::new(1000, channels, input.to_vec());
    let schedule = ConversionSchedule::new(workers, 4096);
    config.apply(&mut track, &schedule, None).unwrap();
    if config.mix != 0.0 {
        assert_eq!(schedule.observed_workers(), workers);
    }
    track.samples
}

#[test]
fn fractional_taps_and_signed_feedback_follow_the_impulse_response() {
    let impulse = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut config = effect();
    config.delay_ms = 2.25;
    config.mix = 0.5;
    assert_eq!(
        render(config, &impulse, 1, 3),
        [0.5, 0.0, 0.375, 0.125, 0.0, 0.0, 0.0, 0.0]
    );
    config = effect();
    config.feedback = -0.5;
    assert_eq!(
        render(config, &impulse, 1, 4),
        [0.0, 0.0, 1.0, 0.0, -0.5, 0.0, 0.25, 0.0]
    );
    config.mix = 0.0;
    assert_eq!(render(config, &impulse, 1, 1), impulse);
}

#[test]
fn multiple_voices_have_distinct_delays_and_smooth_absolute_phase() {
    // Linear ramps read back the exact fractional source position. Compare
    // all frames against independently evaluated sinusoidal taps.
    let config = Chorus {
        voices: 3,
        delay_ms: 10.0,
        depth_ms: 4.0,
        rate_hz: 2.25,
        ..effect()
    };
    let ramp: Vec<_> = (0..2003).map(|n| n as f32 / 2048.0).collect();
    let samples = render(config, &ramp, 1, 7);
    for i in 14..samples.len() {
        let mut expected = 0.0;
        for v in 0..3 {
            let angle = std::f64::consts::PI * (2.0 * i as f64 * 2.25 / 1000.0 + v as f64 / 3.0);
            expected += (i as f64 - 10.0 - 4.0 * angle.sin()) / 2048.0 / 3.0;
        }
        assert!((f64::from(samples[i]) - expected).abs() < 0.00000004);
    }
    assert_ne!(
        samples,
        render(
            Chorus {
                voices: 1,
                ..config
            },
            &ramp,
            1,
            2
        )
    );
    assert_ne!(
        samples,
        render(
            Chorus {
                rate_hz: 0.5,
                ..config
            },
            &ramp,
            1,
            2
        )
    );
}

#[test]
fn stereo_phase_works_for_even_voice_counts_without_channel_leakage_or_worker_seams() {
    let input: Vec<f32> = (0..2049)
        .flat_map(|i| {
            let a = (i as f32 * 0.27).sin() * 0.25;
            [a, a, 0.0, a * 0.4, 0.0, 0.0]
        })
        .collect();
    for feedback in [0.0, 0.62] {
        let mut config = Chorus {
            voices: 4,
            delay_ms: 12.0,
            depth_ms: 6.0,
            rate_hz: 1.3,
            feedback,
            ..effect()
        };
        let narrow = render(config, &input, 6, 3);
        assert!(narrow.chunks_exact(6).all(|f| f[0] == f[1]));
        config.stereo_spread = 1.0;
        let wide = render(config, &input, 6, 7);
        assert_eq!(wide, render(config, &input, 6, 1));
        assert!(wide.chunks_exact(6).any(|f| (f[0] - f[1]).abs() > 0.05));
        assert!(wide
            .chunks_exact(6)
            .all(|f| f[2] == 0.0 && f[4] == 0.0 && f[5] == 0.0));
    }
}

#[test]
fn unstable_and_noncausal_settings_are_scoped_errors() {
    for config in [
        Chorus {
            voices: 0,
            ..effect()
        },
        Chorus {
            feedback: 1.0,
            ..effect()
        },
        Chorus {
            feedback: -1.0,
            ..effect()
        },
        Chorus {
            depth_ms: 2.01,
            ..effect()
        },
        Chorus {
            rate_hz: f64::INFINITY,
            ..effect()
        },
        Chorus {
            mix: f64::NAN,
            ..effect()
        },
        Chorus {
            stereo_spread: -0.01,
            ..effect()
        },
    ] {
        assert!(config.validate().is_err());
    }
    let mut track = Soundtrack::new(1000, 1, vec![1.0; 40]);
    let schedule = ConversionSchedule::new(3, 4096);
    for config in [
        Chorus {
            rate_hz: 500.0,
            ..effect()
        },
        Chorus {
            depth_ms: 2.0,
            feedback: 0.5,
            ..effect()
        },
    ] {
        assert!(config.apply(&mut track, &schedule, None).is_err());
    }
    assert_eq!(track.samples, vec![1.0; 40]);
}

#[test]
fn cancelled_dispatch_never_replaces_an_existing_file() {
    let _guard = crate::overrides::test_env_lock();
    let dir = crate::overrides::TestDataDir::new("chorus-cancel");
    let source = dir.path.join("source.wav");
    let output = dir.path.join("mix.wav");
    crate::audio_mastering::write_wave(
        &source,
        &Soundtrack::new(48000, 1, vec![0.25; 4800]),
        crate::audio_mastering::WaveFormat::Pcm16,
    )
    .unwrap();
    fs::copy(&source, &output).unwrap();
    let previous = fs::read(&output).unwrap();
    let request = json!({"source":source,"output":output,"overwrite":true}).to_string();
    let cancel = AtomicBool::new(true);
    let err =
        crate::engine_cli::operation_cancellable("audio_chorus", &request, &cancel).unwrap_err();
    assert!(err.contains("cancelled"), "{err}");
    assert_eq!(fs::read(&output).unwrap(), previous);
    cancel.store(false, Ordering::Release);
    crate::engine_cli::operation_cancellable("audio_chorus", &request, &cancel).unwrap();
    assert_ne!(fs::read(output).unwrap(), previous);
}

#[test]
fn movie_keeps_varying_picture_timing_edits_chapters_and_unselected_track() {
    use crate::media_pipeline::{
        analysis,
        compute::ComputeTopology,
        h264::RealH264Encoder,
        mp4::{self, AudioTrackSpec, Mp4Writer, PcmDepth},
        types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
    };
    let _lock = crate::overrides::test_env_lock();
    let dir = crate::overrides::TestDataDir::new("chorus-movie");
    let source = dir.path.join("source.mov");
    let output = dir.path.join("output.mov");
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::new(64, 48, 25, 800);
    let chapter = MarkerSpan {
        start_ms: 0,
        end_ms: 200,
        kind: MarkerKind::Chapter,
        label: "Harbour".into(),
    };
    let mut movie =
        Mp4Writer::create(&source, 64, 48, 25, &MediaTags::default(), &[chapter]).unwrap();
    movie.set_video_config(encoder.avcc_record());
    movie.set_picture_rate(25_000, 1000).unwrap();
    for frame in 0..5 {
        let (sample, _) = encoder.encode_yuv420p(
            &topo,
            &[60 + frame; 64 * 48],
            &[128; 32 * 24],
            &[128; 32 * 24],
            u64::from(frame) * 40_000,
            frame == 0,
        );
        movie
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    movie
        .set_video_durations(&[1000, 750, 1250, 1000, 1000])
        .unwrap();
    for (name, language, default) in [("Original", *b"spa", false), ("Commentary", *b"eng", true)] {
        let track = movie.add_audio(AudioTrackSpec::pcm(
            name,
            language,
            48000,
            2,
            PcmDepth::Bits16,
        ));
        movie.set_audio_lead_ms(track, 15);
        movie.set_audio_default(track, default);
        let samples = (0..17760)
            .map(|n| (n as f32 * 0.032).sin() * 0.12)
            .collect::<Vec<_>>();
        movie.write_pcm_samples(track, &samples).unwrap();
    }
    movie.finish().unwrap();
    let request = json!({"source":source, "output":output, "track":1, "workers":3}).to_string();
    let result = crate::engine_cli::operation("audio_chorus", &request).unwrap();
    assert_eq!(result["video_preserved"], true);
    assert_eq!(
        analysis::count_decoded_frames_software_with_progress(&output, None, 0).unwrap(),
        5
    );
    let before = mp4::read_tracks(&source).unwrap();
    let after = mp4::read_tracks(&output).unwrap();
    assert_eq!(after.len(), 3);
    assert_eq!(
        mp4::read_chapters(&source).unwrap()[0].label,
        mp4::read_chapters(&output).unwrap()[0].label
    );
    let mut input = fs::File::open(&source).unwrap();
    let mut out = fs::File::open(&output).unwrap();
    for (n, (a, b)) in before.iter().zip(&after).enumerate() {
        assert_eq!(
            (
                a.width,
                a.height,
                a.timescale,
                a.duration_ticks,
                a.media_start,
                a.start_delay_ticks
            ),
            (
                b.width,
                b.height,
                b.timescale,
                b.duration_ticks,
                b.media_start,
                b.start_delay_ticks
            )
        );
        assert_eq!((a.language, a.enabled), (b.language, b.enabled));
        if a.is_audio() {
            assert_eq!(a.name, b.name);
        }
        if n < 2 {
            assert_eq!(a.sample_durations, b.sample_durations);
            assert_eq!(a.composition_offsets, b.composition_offsets);
            assert_eq!(a.avcc_record, b.avcc_record);
            for i in 0..a.sizes.len() {
                assert_eq!(
                    mp4::read_sample(&mut input, a, i).unwrap(),
                    mp4::read_sample(&mut out, b, i).unwrap()
                );
            }
        }
    }
    let (dry, _) = audio_io::read_media_container_order(&source).unwrap();
    let (wet, _) = audio_io::read_media_container_order(&output).unwrap();
    assert_eq!(dry.audio[0].samples, wet.audio[0].samples);
    assert_ne!(dry.audio[1].samples, wet.audio[1].samples);
    assert_eq!(dry.audio[1].frames(), wet.audio[1].frames());

    // A lossy delivery adds decoder warm-up. It must preserve the original
    // empty edit and expose exactly the original number of audible samples.
    let delivery = dir.path.join("delivery.mp4");
    let request = json!({"source":source, "output":delivery, "track":1,
        "bitrate_kbps":160, "workers":3})
    .to_string();
    crate::engine_cli::operation("audio_chorus", &request).unwrap();
    let tracks = mp4::read_tracks(&delivery).unwrap();
    assert_eq!(tracks[1].codec, before[1].codec);
    let (old, new) = (&before[2], &tracks[2]);
    assert_eq!(new.codec, "mp4a");
    assert_eq!(new.edit_delay_ticks, old.edit_delay_ticks);
    assert_eq!(new.start_delay_ms, 15);
    assert_eq!(new.media_start, old.media_start + 1024);
    assert_eq!(
        new.duration_ticks - new.media_start,
        old.duration_ticks - old.media_start
    );
}

#[test]
fn flush_staged_file_uses_writable_handle_without_truncating_and_rejects_readonly() {
    let _guard = crate::overrides::test_env_lock();
    let dir = crate::overrides::TestDataDir::new("chorus-flush");
    let staged = dir.path.join("staged.wav");
    let payload = b"RIFF\x24\x00\x00\x00WAVEfmt chorus-staged-bytes";
    fs::write(&staged, payload).unwrap();

    let size = flush_staged_file(&staged).unwrap();
    assert_eq!(size, payload.len() as u64);
    assert_eq!(fs::read(&staged).unwrap(), payload);

    // Regression check for Windows FlushFileBuffers (os error 5 on read-only handles):
    // opening with write access must reject a read-only file rather than succeeding
    // via a read-only descriptor.
    let mut perms = fs::metadata(&staged).unwrap().permissions();
    perms.set_readonly(true);
    fs::set_permissions(&staged, perms).unwrap();
    let err = flush_staged_file(&staged).unwrap_err();
    let mut restore = fs::metadata(&staged).unwrap().permissions();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        restore.set_mode(0o644);
    }
    #[cfg(not(unix))]
    {
        restore.set_readonly(false);
    }
    let _ = fs::set_permissions(&staged, restore);
    assert!(
        err.contains("Cannot open chorus output for flush"),
        "expected writable open check error, got: {err}"
    );
    assert_eq!(stage_parent(Path::new("ensemble.wav")), Path::new("."));
    assert_eq!(
        stage_parent(Path::new("out/ensemble.wav")),
        Path::new("out")
    );
}

#[test]
fn publish_creates_new_output_and_overwrites_when_explicitly_permitted() {
    let _guard = crate::overrides::test_env_lock();
    let dir = crate::overrides::TestDataDir::new("chorus-publish");
    let source = dir.path.join("source.wav");
    let output = dir.path.join("published.wav");
    let samples: Vec<f32> = (0..4800)
        .map(|i| (i as f32 * 0.05).sin() * 0.2)
        .collect();
    crate::audio_mastering::write_wave(
        &source,
        &Soundtrack::new(48000, 1, samples),
        crate::audio_mastering::WaveFormat::Pcm16,
    )
    .unwrap();

    let first = crate::engine_cli::operation(
        "audio_chorus",
        &json!({
            "source": source,
            "output": output,
            "voices": 3,
            "delay_ms": 12.0,
            "depth_ms": 2.0,
            "mix": 0.4,
            "workers": 2
        })
        .to_string(),
    )
    .unwrap();
    let first_bytes = fs::read(&output).unwrap();
    assert_eq!(first["bytes"], first_bytes.len() as u64);
    assert_ne!(first_bytes, fs::read(&source).unwrap());

    let refused = crate::engine_cli::operation(
        "audio_chorus",
        &json!({
            "source": source,
            "output": output,
            "mix": 0.8
        })
        .to_string(),
    )
    .unwrap_err();
    assert!(refused.contains("Output already exists"), "{refused}");
    assert_eq!(fs::read(&output).unwrap(), first_bytes);

    let second = crate::engine_cli::operation(
        "audio_chorus",
        &json!({
            "source": source,
            "output": output,
            "mix": 0.8,
            "overwrite": true,
            "workers": 2
        })
        .to_string(),
    )
    .unwrap();
    let second_bytes = fs::read(&output).unwrap();
    assert_eq!(second["bytes"], second_bytes.len() as u64);
    assert_ne!(second_bytes, first_bytes);
    assert!(fs::read_dir(&dir.path).unwrap().all(|entry| !entry
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".chorus-")));
}
