//! The white-box tests of the audio input capture module.
//!
//! The module is pulled in by its real path, so these tests reach the parts
//! the product keeps to itself: the gain, the rate conversion, the level
//! measurement, multichannel RMS, 24-bit sample preservation, exact frame
//! capture, uncapped settings, and partial WAVE cleanup on finish failure.
//! They live in their own target because the library test binary runs its
//! tests in parallel and the audio track splitter's budget test measures the
//! shared reservation ledger of the whole process.

#![allow(dead_code)]

#[path = "../src/audio_input_capture.rs"]
mod audio_input_capture;

#[cfg(test)]
mod tests {
    use super::audio_input_capture::{
        apply_gain, apply_gain_f64, config_from_request, duration_from_request, list_devices,
        measure_level, measure_level_f64, read_wav_f64, remap_channels_f64, resolve_device,
        run_capture_from_source, target_frames_for_duration, wav_header, wav_header_for_format,
        Capture, CaptureConfig, CaptureError, InputBackend, InputDevice, Resampler, ResamplerF64,
        SampleFormat, StallTimeouts, WavWriter, DEFAULT_MID_STREAM_STALL_TIMEOUT_MS,
        DEFAULT_STALL_TIMEOUT_MS,
    };
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

    fn temp_wav(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "disc-library-audio-input-unit-{}-{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(format!("{tag}.wav"))
    }

    fn make_device(id: &str, is_default: bool) -> InputDevice {
        InputDevice {
            id: id.to_owned(),
            name: id.to_owned(),
            backend: InputBackend::Alsa,
            channels: 2,
            sample_rate: 48_000,
            is_default,
            min_channels: 1,
            max_channels: 16,
            min_sample_rate: 8_000,
            max_sample_rate: 192_000,
            sample_formats: SampleFormat::ALL.to_vec(),
        }
    }

    #[test]
    fn gain_scales_the_samples_without_clipping_the_format() {
        let mut samples = vec![1000i16, -1000, 0];
        apply_gain(&mut samples, 6.0);
        assert!(samples[0] > 1000 && samples[0] < 2000);
        assert!(samples[1] < -1000 && samples[1] > -2000);
        assert_eq!(samples[2], 0);
    }

    #[test]
    fn gain_saturates_instead_of_wrapping() {
        let mut samples = vec![i16::MAX];
        apply_gain(&mut samples, 12.0);
        assert_eq!(samples[0], i16::MAX);

        let mut f64_samples = vec![0.8f64, -0.8f64];
        apply_gain_f64(&mut f64_samples, 12.0);
        assert_eq!(f64_samples, vec![1.0, -1.0]);
    }

    #[test]
    fn the_resampler_keeps_the_rate_of_the_capture() {
        let mut resampler = Resampler::new(48_000, 44_100, 1);
        let source: Vec<i16> = (0..480).map(|value| value as i16).collect();
        let converted = resampler.process(&source);
        assert_eq!(converted.len(), 441);

        let mut resampler_f64 = ResamplerF64::new(48_000, 44_100, 1);
        let source_f64: Vec<f64> = (0..480).map(|v| v as f64 / 1000.0).collect();
        assert_eq!(resampler_f64.process(&source_f64).len(), 441);
    }

    #[test]
    fn the_resampler_carries_its_phase_across_blocks() {
        let mut resampler = Resampler::new(48_000, 24_000, 1);
        let first: Vec<i16> = (0..480).map(|value| value as i16).collect();
        let second: Vec<i16> = (480..960).map(|value| value as i16).collect();
        let mut converted = resampler.process(&first);
        converted.extend(resampler.process(&second));
        assert_eq!(converted.len(), 480);
        // Every output frame keeps the value of the source frame it reads.
        assert_eq!(converted[0], 0);
        assert_eq!(converted[1], 2);
        assert_eq!(converted[240], 480);
    }

    #[test]
    fn the_level_reports_the_loudest_sample() {
        let level = measure_level(&[0, 16384, -32768]);
        assert!((level.peak - 1.0).abs() < 0.0001);
        assert!(level.rms_db < 0.0);
    }

    #[test]
    fn multichannel_rms_normalizes_by_total_samples_not_frames() {
        // Full-scale DC across 2, 6, and 8 channels must report 0.0 dBFS (never +3.01 / +7.78 / +9.03 dB).
        for channels in [1usize, 2, 6, 8, 16] {
            let frames = 256usize;
            let samples = vec![1.0f64; frames * channels];
            let level = measure_level_f64(&samples);
            assert!((level.peak - 1.0).abs() < 1e-5);
            assert!(
                level.rms_db.abs() < 0.01,
                "{channels}ch full-scale DC must be 0.0 dBFS, got {}",
                level.rms_db
            );

            // Also verify through the streaming capture loop on real chunks.
            let mut sent = false;
            let report = run_capture_from_source(
                frames as u64,
                48_000,
                channels as u16,
                SampleFormat::S24Le,
                "test-multichannel",
                InputBackend::Alsa,
                StallTimeouts::from_ms(500, 500),
                None,
                || {
                    if !sent {
                        sent = true;
                        Ok(samples.clone())
                    } else {
                        Ok(Vec::new())
                    }
                },
            )
            .unwrap();
            assert!(
                report.rms_db.abs() < 0.01,
                "{channels}ch capture RMS must be 0.0 dBFS, got {}",
                report.rms_db
            );
        }
        // Full-scale 6-channel sine wave must report ~-3.01 dBFS.
        let frames = 4800usize;
        let mut sine_6ch = Vec::with_capacity(frames * 6);
        for i in 0..frames {
            let v = (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 48_000.0).sin();
            for _ in 0..6 {
                sine_6ch.push(v);
            }
        }
        let level = measure_level_f64(&sine_6ch);
        assert!(
            (level.rms_db - (-3.0103)).abs() < 0.05,
            "6ch full-scale sine must be ~-3.01 dBFS, got {}",
            level.rms_db
        );
    }

    #[test]
    fn the_wav_header_carries_the_capture_format() {
        let header = wav_header(48_000, 2, 400);
        assert_eq!(&header[0..4], b"RIFF");
        assert_eq!(&header[8..12], b"WAVE");
        assert_eq!(u16::from_le_bytes([header[20], header[21]]), 1);
        assert_eq!(
            u32::from_le_bytes([header[24], header[25], header[26], header[27]]),
            48_000
        );
        assert_eq!(u16::from_le_bytes([header[22], header[23]]), 2);
        assert_eq!(u16::from_le_bytes([header[34], header[35]]), 16);
        assert_eq!(
            u32::from_le_bytes([header[40], header[41], header[42], header[43]]),
            400
        );

        let hdr24 = wav_header_for_format(96_000, 4, SampleFormat::S24Le, 1200);
        assert_eq!(u16::from_le_bytes([hdr24[20], hdr24[21]]), 1);
        assert_eq!(u16::from_le_bytes([hdr24[32], hdr24[33]]), 12);
        assert_eq!(u16::from_le_bytes([hdr24[34], hdr24[35]]), 24);

        let hdr_f32 = wav_header_for_format(48_000, 2, SampleFormat::F32Le, 800);
        assert_eq!(u16::from_le_bytes([hdr_f32[20], hdr_f32[21]]), 3);
        assert_eq!(u16::from_le_bytes([hdr_f32[32], hdr_f32[33]]), 8);
        assert_eq!(u16::from_le_bytes([hdr_f32[34], hdr_f32[35]]), 32);
    }

    #[test]
    fn wav_writer_preserves_24bit_lsbs_and_supports_all_sample_formats() {
        let exact_24bit_ints: &[i32] = &[
            -8_388_608, -257, -1, 0, 1, 127, 255, 0x12_3456, 8_388_607, -0x34_5678,
        ];
        let f64_24: Vec<f64> = exact_24bit_ints
            .iter()
            .map(|&v| f64::from(v) / 8_388_608.0)
            .collect();
        let path24 = temp_wav("preserve-24bit");
        let mut writer =
            WavWriter::create_with_format(&path24, 96_000, 2, SampleFormat::S24Le).unwrap();
        writer.write_f64_samples(&f64_24).unwrap();
        writer.finish().unwrap();

        let (rate, ch, fmt, read_back) = read_wav_f64(&path24).unwrap();
        assert_eq!((rate, ch, fmt), (96_000, 2, SampleFormat::S24Le));
        let recovered: Vec<i32> = read_back
            .iter()
            .map(|&v| (v * 8_388_608.0).round() as i32)
            .collect();
        assert_eq!(
            recovered, exact_24bit_ints,
            "24-bit WAV output must preserve all 24 bits including LSBs"
        );
        let _ = std::fs::remove_dir_all(path24.parent().unwrap());

        for fmt in SampleFormat::ALL {
            let p = temp_wav(fmt.name());
            let mut w = WavWriter::create_with_format(&p, 48_000, 2, fmt).unwrap();
            let src = vec![0.25f64, -0.5f64, 0.0, 0.75];
            w.write_f64_samples(&src).unwrap();
            w.finish().unwrap();
            let (r, c, got_fmt, got) = read_wav_f64(&p).unwrap();
            assert_eq!((r, c, got_fmt), (48_000, 2, fmt));
            assert_eq!(got.len(), src.len());
            for (a, b) in got.iter().zip(src.iter()) {
                assert!((a - b).abs() < 1e-4, "format {:?}: {a} vs {b}", fmt);
            }
            let _ = std::fs::remove_dir_all(p.parent().unwrap());
        }
    }

    #[test]
    fn wav_writer_removes_partial_output_when_finish_fails() {
        let path = temp_wav("finish-fail");
        let mut writer =
            WavWriter::create_with_format(&path, 48_000, 2, SampleFormat::S16Le).unwrap();
        writer.write_samples(&[100, -100, 200, -200]).unwrap();
        assert!(path.exists(), "file exists before finish");
        // Simulate RIFF 4 GiB header size overflow so finish() returns Err.
        writer.set_bytes_for_test(u64::from(u32::MAX));
        let err = writer.finish().expect_err("RIFF overflow must fail finish");
        assert!(err.to_string().contains("RIFF"));
        assert!(
            !path.exists(),
            "partial output file must be removed when WAV finish fails"
        );
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn capture_loop_delivers_exact_requested_frame_count() {
        assert_eq!(target_frames_for_duration(48_000, 800), 38_400);
        assert_eq!(target_frames_for_duration(44_100, 500), 22_050);

        let path = temp_wav("exact-frames");
        let mut writer =
            WavWriter::create_with_format(&path, 48_000, 2, SampleFormat::S24Le).unwrap();
        // Feed irregular chunks (including empty poll ticks and an oversized final chunk)
        // to verify exact frame count and exact trailing truncation.
        let mut chunks: std::collections::VecDeque<Vec<f64>> = std::collections::VecDeque::from([
            Vec::new(),
            vec![0.25; 333 * 2],
            Vec::new(),
            vec![-0.25; 400 * 2],
            vec![0.5; 600 * 2], // 333 + 400 + 600 = 1333 > 1000 requested
        ]);
        let report = run_capture_from_source(
            1_000,
            48_000,
            2,
            SampleFormat::S24Le,
            "exact-test-mic",
            InputBackend::Wasapi,
            StallTimeouts::from_ms(500, 500),
            Some(&mut writer),
            || Ok(chunks.pop_front().unwrap_or_default()),
        )
        .unwrap();
        writer.finish().unwrap();

        assert_eq!(report.frames, 1_000);
        let (rate, ch, fmt, samples) = read_wav_f64(&path).unwrap();
        assert_eq!((rate, ch, fmt), (48_000, 2, SampleFormat::S24Le));
        assert_eq!(samples.len(), 1_000 * 2);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn channel_remapping_honors_requested_channel_counts() {
        // Mono -> Stereo broadcast.
        assert_eq!(remap_channels_f64(&[0.5, -0.25], 1, 2), vec![0.5, 0.5, -0.25, -0.25]);
        // Stereo -> Mono average.
        assert_eq!(remap_channels_f64(&[0.5, -0.5, 0.8, 0.2], 2, 1), vec![0.0, 0.5]);
        // 4ch -> 2ch keeps first 2 channels.
        assert_eq!(remap_channels_f64(&[0.1, 0.2, 0.3, 0.4], 4, 2), vec![0.1, 0.2]);
        // 2ch -> 4ch zero-pads extra channels.
        assert_eq!(remap_channels_f64(&[0.1, 0.2], 2, 4), vec![0.1, 0.2, 0.0, 0.0]);
    }

    #[test]
    fn operational_requests_have_no_artificial_ceilings() {
        let cfg = config_from_request(&json!({
            "sample_rate": 768_000,
            "channels": 32,
            "sample_format": "s24le",
            "gain_db": -18.5,
            "stall_timeout_ms": 25,
            "mid_stream_stall_timeout_ms": 90_000
        }))
        .expect("high sample rate, >8 channels, and uncapped stall timeouts must not be artificially capped");
        assert_eq!(cfg.sample_rate, 768_000);
        assert_eq!(cfg.channels, 32);
        assert_eq!(cfg.sample_format, SampleFormat::S24Le);
        assert_eq!(cfg.gain_db, -18.5);
        assert_eq!(cfg.stall_timeout_ms, 25);
        assert_eq!(cfg.mid_stream_stall_timeout_ms, 90_000);
        assert_eq!(
            cfg.stall_timeouts(),
            StallTimeouts {
                initial: Some(Duration::from_millis(25)),
                mid_stream: Some(Duration::from_millis(90_000)),
            }
        );

        // Zero disables each stall timeout independently; omission uses the defaults.
        let disabled = config_from_request(&json!({
            "stall_timeout_ms": 0,
            "mid_stream_stall_timeout_ms": 0
        }))
        .expect("0 ms disables stall timeouts");
        assert_eq!(disabled.stall_timeouts(), StallTimeouts { initial: None, mid_stream: None });
        let defaults = config_from_request(&json!({})).unwrap();
        assert_eq!(defaults.stall_timeout_ms, DEFAULT_STALL_TIMEOUT_MS);
        assert_eq!(
            defaults.mid_stream_stall_timeout_ms,
            DEFAULT_MID_STREAM_STALL_TIMEOUT_MS
        );
        assert!(config_from_request(&json!({"stall_timeout_ms": -1})).is_err());
        assert!(config_from_request(&json!({"mid_stream_stall_timeout_ms": -5})).is_err());

        assert_eq!(
            duration_from_request(&json!({"duration_ms": 7_200_000})).unwrap(),
            7_200_000
        );
        assert!(config_from_request(&json!({"channels": 0})).is_err());
        assert!(config_from_request(&json!({"sample_rate": 0})).is_err());
        assert!(duration_from_request(&json!({"duration_ms": 0})).is_err());
    }

    #[test]
    fn runtime_configurable_initial_and_mid_stream_stall_timeouts_have_no_hardcoded_bounds() {
        // 1. Initial stall timeout below the old 250 ms clamp (25 ms) triggers promptly.
        let started = Instant::now();
        let err = run_capture_from_source(
            480,
            48_000,
            2,
            SampleFormat::S16Le,
            "silent-start-mic",
            InputBackend::Alsa,
            StallTimeouts::from_ms(25, 5_000),
            None,
            || Ok(Vec::new()),
        )
        .expect_err("initial stall at 25 ms must fail without waiting 250 ms");
        assert!(err.contains("delivered no audio"), "unexpected error: {err}");
        assert!(
            started.elapsed() < Duration::from_millis(200),
            "25 ms initial stall timeout took {:?} (clamped?)",
            started.elapsed()
        );

        // 2. Mid-stream stall timeout below the old 5000 ms floor (30 ms) triggers promptly
        //    after delivering the first block.
        let mut sent_first = false;
        let mid_started = Instant::now();
        let err = run_capture_from_source(
            1_000,
            48_000,
            2,
            SampleFormat::S16Le,
            "mid-stall-mic",
            InputBackend::Alsa,
            StallTimeouts::from_ms(5_000, 30),
            None,
            || {
                if !sent_first {
                    sent_first = true;
                    Ok(vec![0.25; 100 * 2])
                } else {
                    Ok(Vec::new())
                }
            },
        )
        .expect_err("mid-stream stall at 30 ms must fail without being forced to 5 s");
        assert!(
            err.contains("stalled after 100 of 1000 frames"),
            "unexpected mid-stream stall error: {err}"
        );
        assert!(
            mid_started.elapsed() < Duration::from_millis(1_000),
            "30 ms mid-stream stall timeout took {:?} (forced to 5s?)",
            mid_started.elapsed()
        );

        // 3. Disabling timeouts (0 ms -> None) lets a paused stream finish cleanly.
        let mut polls = 0u32;
        let report = run_capture_from_source(
            200,
            48_000,
            2,
            SampleFormat::S16Le,
            "paused-then-resumed-mic",
            InputBackend::Alsa,
            StallTimeouts::from_ms(0, 0),
            None,
            || {
                polls += 1;
                if polls == 5 || polls == 10 {
                    Ok(vec![0.5; 100 * 2])
                } else {
                    Ok(Vec::new())
                }
            },
        )
        .expect("0 ms disabled stall timeouts must allow delayed blocks to complete");
        assert_eq!(report.frames, 200);
    }

    #[test]
    fn a_capture_without_a_device_reports_the_scoped_failure() {
        let devices = list_devices();
        if devices.is_empty() {
            let error = match Capture::open(CaptureConfig::default()) {
                Err(error) => error,
                Ok(_) => panic!("A capture opened on a machine without an input device"),
            };
            assert_eq!(error, CaptureError::NoInputDevice);
        }
    }

    #[test]
    fn a_machine_without_an_input_device_refuses_the_capture_alone() {
        assert_eq!(resolve_device(&[], ""), Err(CaptureError::NoInputDevice));
        assert_eq!(
            resolve_device(&[], "default"),
            Err(CaptureError::NoInputDevice)
        );
        assert_eq!(
            resolve_device(&[], "hw:1,0"),
            Err(CaptureError::NoInputDevice)
        );
        assert_eq!(
            CaptureError::NoInputDevice.to_string(),
            "No audio input device is present on this machine"
        );
    }

    #[test]
    fn unspecified_or_default_device_resolves_to_host_default() {
        let devices = vec![
            make_device("hw:0,0", false),
            make_device("hw:1,0", true),
        ];
        assert_eq!(
            resolve_device(&devices, "hw:9,9"),
            Err(CaptureError::UnknownDevice("hw:9,9".to_owned()))
        );
        assert_eq!(resolve_device(&devices, "hw:0,0"), Ok("hw:0,0".to_owned()));
        // Empty and "default" both select the host default device (hw:1,0), not index 0.
        assert_eq!(resolve_device(&devices, ""), Ok("hw:1,0".to_owned()));
        assert_eq!(resolve_device(&devices, "default"), Ok("hw:1,0".to_owned()));
    }

    #[test]
    fn probe_streams_under_memory_budget_without_retaining_samples_and_keeps_yolo_uncapped() {
        use disc_library::memory_budget::{
            apply_shared_config, shared_config, shared_ledger, BudgetConfig, Ceiling, ResourceMode,
        };
        use std::sync::Mutex;

        static BUDGET_TEST_LOCK: Mutex<()> = Mutex::new(());
        let _lock = BUDGET_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved = shared_config();
        struct Restore(BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = apply_shared_config(self.0);
            }
        }
        let _restore = Restore(saved);

        // 1. Tight 64 KiB Standard-mode ceiling: stream 2,048 blocks of 512 stereo
        //    frames (1,048,576 frames = 16 MiB of f64 audio, >250x the ceiling!).
        //    Because probe streams block-by-block instead of retaining every sample,
        //    peak live working memory is one 8 KiB block and the probe must succeed
        //    with exact peak & RMS dBFS and 0 bytes left reserved afterward.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(64 * 1024),
            reserve: None,
        });
        let block_frames = 512usize;
        let total_blocks = 2_048u64;
        let target_frames = total_blocks * block_frames as u64;
        let mut produced = 0u64;
        // Real 1 kHz stereo sine wave at 48 kHz (exact peak ~1.0, RMS ~-3.01 dBFS).
        let report = run_capture_from_source(
            target_frames,
            48_000,
            2,
            SampleFormat::S24Le,
            "streaming-probe-mic",
            InputBackend::Alsa,
            StallTimeouts::from_ms(500, 500),
            None,
            || {
                let base_frame = produced * block_frames as u64;
                produced += 1;
                let mut block = Vec::with_capacity(block_frames * 2);
                for i in 0..block_frames {
                    let t = (base_frame + i as u64) as f64 / 48_000.0;
                    let sample = (2.0 * std::f64::consts::PI * 1000.0 * t).sin();
                    block.push(sample);
                    block.push(sample);
                }
                Ok(block)
            },
        )
        .expect("long streaming probe must fit within a 64 KiB budget without retaining all samples");
        assert_eq!(report.frames, target_frames);
        assert!((report.peak - 1.0).abs() < 1e-4, "peak={}", report.peak);
        assert!(
            (report.rms_db - (-3.0103)).abs() < 0.05,
            "expected ~-3.01 dBFS for full-scale sine, got {}",
            report.rms_db
        );
        {
            let ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(
                ledger.resident_system(),
                0,
                "probe must release its memory-budget reservation on completion"
            );
        }

        // 2. A single probe block that itself exceeds the active Standard-mode ceiling
        //    must be truthfully refused against the memory budget (and leave 0 bytes reserved).
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(4 * 1024),
            reserve: None,
        });
        let err = run_capture_from_source(
            1_024,
            48_000,
            2,
            SampleFormat::S16Le,
            "oversized-block-mic",
            InputBackend::Alsa,
            StallTimeouts::from_ms(500, 500),
            None,
            || Ok(vec![0.5f64; 1_024 * 2]), // 16 KiB > 4 KiB ceiling
        )
        .expect_err("single probe block exceeding Standard memory budget must be refused");
        assert!(
            err.contains("memory budget") && err.contains("audio_input_capture:probe"),
            "unexpected budget refusal error: {err}"
        );
        {
            let ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(
                ledger.resident_system(),
                0,
                "failed probe must release any ledger reservation"
            );
        }

        // 3. In YOLO mode, software ceiling caps are lifted and the exact same
        //    16 KiB block succeeds cleanly (R16).
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(4 * 1024),
            reserve: None,
        });
        let yolo_report = run_capture_from_source(
            1_024,
            48_000,
            2,
            SampleFormat::S16Le,
            "yolo-block-mic",
            InputBackend::Alsa,
            StallTimeouts::from_ms(500, 500),
            None,
            || Ok(vec![0.5f64; 1_024 * 2]),
        )
        .expect("YOLO mode must lift software budget ceiling for probe capture");
        assert_eq!(yolo_report.frames, 1_024);
        assert!((yolo_report.peak - 0.5).abs() < 1e-5);
    }
}
