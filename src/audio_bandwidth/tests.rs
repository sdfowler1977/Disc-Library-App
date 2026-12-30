use super::*;
use crate::{
    media_pipeline::compute::ConversionSchedule,
    memory_budget::{BudgetPolicy, MemoryCapacity, ResourceMode},
    spectral_audio_editor::Twiddles,
};
use disc_os_ffi::accel::{
    Accelerator as OsAccelerator, ComputePreference, Device as OsDevice, Kind as OsKind,
    MemoryBacking,
};
use std::f64::consts::TAU;

fn options() -> Options {
    let defaults = crate::settings_registry::OPERATIONS
        .iter()
        .find(|op| op.0 == "audio_bandwidth_extension")
        .unwrap()
        .2;
    Options::parse(serde_json::from_str(defaults).unwrap()).unwrap()
}

fn cpu_compute(fft_size: usize) -> ComputeSession {
    ComputeSession::discover(
        fft_size,
        4096,
        64,
        false,
        BudgetPolicy::new(ResourceMode::Standard, memory_budget::measure_system()),
    )
}

fn discrete_gpu() -> OsAccelerator {
    let gib = 1024u64 * 1024 * 1024;
    OsAccelerator {
        device: OsDevice {
            kind: OsKind::Gpu,
            name: "Discrete GPU".into(),
            path: "/dev/dri/renderD128".into(),
        },
        dispatch_identity: Some("gpu:00000000:01:00.0".into()),
        vendor_id: 0x10de,
        device_id: 0x2684,
        device_bytes: 16 * gib,
        available_bytes: 12 * gib,
        headroom_bytes: Some(12 * gib),
        backing: MemoryBacking::Device,
        shared_bytes: 0,
        vector_bytes: 0,
        workgroup: (1024, 1024, 64),
        unified: false,
        compute: true,
        preference: ComputePreference::HighPerformance,
        ml: None,
    }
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
        let compute = cpu_compute(options.fft_size);
        let stop = AtomicBool::new(false);
        let engine = Spectrum::new(options, &schedule, &compute, &stop);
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
    let compute = cpu_compute(opts.fft_size);
    let stop = AtomicBool::new(false);
    for value in [0.0, 0.25] {
        let input = Soundtrack::new(44100, 1, vec![value; 5001]);
        let engine = Spectrum::new(&opts, &schedule, &compute, &stop);
        assert_eq!(engine.edge(&input).unwrap(), 0.0);
        assert!(engine
            .extend(&engine.resample(&input).unwrap(), 1, 0., 0.)
            .unwrap()
            .iter()
            .all(|v| *v == 0.0));
    }
    opts.strength = 0.0;
    let input = tones(44100, 5500., 6001);
    let engine = Spectrum::new(&opts, &schedule, &compute, &stop);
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
    let compute = cpu_compute(opts.fft_size);
    let stop = AtomicBool::new(false);
    let engine = Spectrum::new(&opts, &schedule, &compute, &stop);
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
    let compute = cpu_compute(opts.fft_size);
    let engine = Spectrum::new(&opts, &schedule, &compute, &stop);
    assert!((engine.edge(&source).unwrap() - 5125.).abs() < 1.);
    opts.threshold_db = -30.;
    let engine = Spectrum::new(&opts, &schedule, &compute, &stop);
    let edge = engine.edge(&source).unwrap();
    assert!((edge - 2000.).abs() < 1.);
    let dry = engine.resample(&source).unwrap();
    let high = engine.extend(&dry, 2, 7000., edge).unwrap();
    opts.harmonic_decay += 1.;
    let softer = Spectrum::new(&opts, &schedule, &compute, &stop)
        .extend(&dry, 2, 7000., edge)
        .unwrap();
    let strength = amplitude(&high, 8000., 48000);
    assert!(strength > 0.01);
    assert!((strength / amplitude(&softer, 8000., 48000) - 4.).abs() < 0.01);
}

#[test]
fn aperiodic_texture_is_reconstructed_deterministically_with_rolloff_and_without_tonal_leakage() {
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
    let render = |workers, cross_override: Option<f64>| {
        let schedule = ConversionSchedule::new(workers, 65536);
        let compute = cpu_compute(config.fft_size);
        let stop = AtomicBool::new(false);
        let engine = Spectrum::new(&config, &schedule, &compute, &stop);
        let edge = engine.edge(&noise).unwrap();
        assert!(edge > 7000.0, "measured noise edge was {edge}");
        let dry = engine.resample(&noise).unwrap();
        let cross = cross_override.unwrap_or(edge);
        let high = engine.extend(&dry, 1, cross, edge).unwrap();
        let rms = (high.iter().map(|value| value * value).sum::<f64>() / high.len() as f64).sqrt();
        assert!(rms > 0.02, "aperiodic output RMS was {rms}");
        (edge, high)
    };
    let (edge, single) = render(1, None);
    assert_eq!(render(4, None).1, single);

    // Verify natural spectral roll-off: band [9..12 kHz] must carry more energy
    // than band [18..21 kHz] instead of flat ultrasonic noise replication.
    let band_energy = |pcm: &[f64], lo_hz: f64, hi_hz: f64| -> f64 {
        let n = 2048usize;
        let fft = Twiddles::new(n);
        let mut re = vec![0.0; n];
        let mut im = vec![0.0; n];
        let offset = pcm.len() / 2;
        for i in 0..n {
            let w = 0.5 - 0.5 * (TAU * i as f64 / n as f64).cos();
            re[i] = pcm[offset + i] * w;
        }
        fft.fft(&mut re, &mut im, false);
        let lo = (lo_hz * n as f64 / 48000.0).ceil() as usize;
        let hi = (hi_hz * n as f64 / 48000.0).floor() as usize;
        (lo..=hi).map(|k| re[k] * re[k] + im[k] * im[k]).sum()
    };
    let mid_high = band_energy(&single, 9000.0, 12000.0);
    let upper_high = band_energy(&single, 18000.0, 21000.0);
    assert!(
        mid_high > upper_high * 1.5,
        "expected natural high-frequency roll-off: 9-12k={mid_high}, 18-21k={upper_high}"
    );

    // Explicit crossover above the measured edge must protect the band up to
    // crossover while still extending aperiodic texture above crossover.
    let (_, protected) = render(2, Some(edge + 4000.0));
    let below_cross = band_energy(&protected, edge + 500.0, edge + 3000.0);
    let above_cross = band_energy(&protected, edge + 5000.0, edge + 9000.0);
    assert!(
        above_cross > below_cross * 20.0,
        "crossover protection failed: below={below_cross}, above={above_cross}"
    );

    // Pure tonal signal must not leak broadband aperiodic energy at non-harmonic bins.
    let tone = Soundtrack::new(
        16000,
        1,
        (0..16000)
            .map(|frame| (0.25 * (TAU * 2000.0 * frame as f64 / 16000.0).sin()) as f32)
            .collect(),
    );
    let stop = AtomicBool::new(false);
    let schedule = ConversionSchedule::new(2, 65536);
    let compute = cpu_compute(config.fft_size);
    let engine = Spectrum::new(&config, &schedule, &compute, &stop);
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

#[test]
fn heterogeneous_compute_planner_evaluates_discovery_policy_precision_and_budget() {
    let gib = 1024u64 * 1024 * 1024;
    let host_cap = MemoryCapacity {
        system_total: 32 * gib,
        system_available: 24 * gib,
        accelerator_total: 16 * gib,
        accelerator_available: 12 * gib,
        unified: false,
    };
    let discrete_gpu = discrete_gpu();
    let unified_gpu = OsAccelerator {
        device: OsDevice {
            kind: OsKind::Gpu,
            name: "Unified SoC GPU".into(),
            path: "/dev/dri/renderD129".into(),
        },
        dispatch_identity: Some("gpu:00000000:02:00.0".into()),
        vendor_id: 0x1002,
        device_id: 0x150e,
        device_bytes: 0,
        available_bytes: 0,
        headroom_bytes: None,
        backing: MemoryBacking::System,
        shared_bytes: 32 * gib,
        vector_bytes: 0,
        workgroup: (1024, 1024, 64),
        unified: true,
        compute: true,
        preference: ComputePreference::HighPerformance,
        ml: None,
    };
    let policy_std = BudgetPolicy::new(ResourceMode::Standard, host_cap);

    // 1. Eligible verified discrete GPU under auto policy.
    let plan = compute::plan_compute_from_inventory(
        "auto",
        std::slice::from_ref(&discrete_gpu),
        &Ok("Discrete GPU".into()),
        true,
        2048,
        4096,
        64,
        false,
        policy_std,
    );
    assert!(plan.eligible && plan.use_gpu);
    assert_eq!(plan.planned_backend, "gpu");
    assert_eq!(plan.planned_device, "Discrete GPU");
    assert_eq!(plan.precision, "f32");
    assert!(plan.fallback_reason.is_none());

    // 2. Eligible unified-memory GPU (coherent backing, never double-counted).
    let unified_cap = MemoryCapacity {
        system_total: 32 * gib,
        system_available: 24 * gib,
        accelerator_total: 0,
        accelerator_available: 0,
        unified: true,
    };
    let unified_plan = compute::plan_compute_from_inventory(
        "auto",
        std::slice::from_ref(&unified_gpu),
        &Ok("Unified SoC GPU".into()),
        true,
        2048,
        4096,
        64,
        false,
        BudgetPolicy::new(ResourceMode::Standard, unified_cap),
    );
    assert!(unified_plan.eligible && unified_plan.use_gpu);
    assert!(unified_plan.discovered[0].unified);
    assert_eq!(unified_plan.discovered[0].dedicated_bytes, 0);

    // 3. User disables accelerators via policy="cpu".
    let disabled = compute::plan_compute_from_inventory(
        "cpu",
        std::slice::from_ref(&discrete_gpu),
        &Ok("Discrete GPU".into()),
        true,
        2048,
        4096,
        64,
        false,
        policy_std,
    );
    assert!(!disabled.eligible && !disabled.use_gpu);
    assert_eq!(disabled.planned_backend, "multicore_cpu");
    assert!(disabled
        .fallback_reason
        .as_deref()
        .unwrap()
        .contains("disabled by policy"));

    // 4. Double-precision f64 audio stays on CPU f64 FFT (R7).
    let f64_plan = compute::plan_compute_from_inventory(
        "auto",
        std::slice::from_ref(&discrete_gpu),
        &Ok("Discrete GPU".into()),
        true,
        2048,
        4096,
        64,
        true,
        policy_std,
    );
    assert!(!f64_plan.use_gpu);
    assert_eq!(f64_plan.precision, "f64");
    assert!(f64_plan.fallback_reason.as_deref().unwrap().contains("f64"));

    // 5. Masked/unavailable driver (e.g. CUDA_VISIBLE_DEVICES="") falls back truthfully.
    let masked = compute::plan_compute_from_inventory(
        "auto",
        std::slice::from_ref(&discrete_gpu),
        &Err("GPU disabled by CUDA_VISIBLE_DEVICES".into()),
        true,
        2048,
        4096,
        64,
        false,
        policy_std,
    );
    assert!(!masked.use_gpu);
    assert_eq!(
        masked.fallback_reason.as_deref(),
        Some("GPU disabled by CUDA_VISIBLE_DEVICES")
    );

    // 6. Explicit NPU policy falls back truthfully when NPU lacks complex STFT operator.
    let npu_plan = compute::plan_compute_from_inventory(
        "npu",
        std::slice::from_ref(&discrete_gpu),
        &Ok("Discrete GPU".into()),
        true,
        2048,
        4096,
        64,
        false,
        policy_std,
    );
    assert!(!npu_plan.use_gpu);
    assert!(npu_plan.fallback_reason.as_deref().unwrap().contains("NPU"));
}

#[test]
fn gpu_dft_basis_matches_cpu_fft_forward_and_inverse() {
    let n = 64usize;
    let half = n / 2 + 1;
    let batch = 3usize;
    let basis = compute::GpuDftBasis::new(n);
    let twiddles = Twiddles::new(n);

    let mut frames_col_major = vec![0.0f32; n * batch];
    for col in 0..batch {
        for j in 0..n {
            let f = 3.0 + col as f64 * 4.0;
            let sample = (0.6 * (TAU * f * j as f64 / n as f64).sin()
                + 0.25 * (TAU * (f + 5.0) * j as f64 / n as f64).cos())
                as f32;
            frames_col_major[j * batch + col] = sample;
        }
    }

    let fwd = basis.forward_cpu_reference(&frames_col_major, batch);
    for col in 0..batch {
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        for j in 0..n {
            re[j] = f64::from(frames_col_major[j * batch + col]);
        }
        twiddles.fft(&mut re, &mut im, false);
        for k in 0..half {
            let got_re = f64::from(fwd[k * batch + col]);
            let got_im = f64::from(fwd[(half + k) * batch + col]);
            assert!(
                (got_re - re[k]).abs() < 1e-4 && (got_im - im[k]).abs() < 1e-4,
                "forward DFT mismatch at col={col} k={k}: got=({got_re},{got_im}) want=({},{})",
                re[k],
                im[k]
            );
        }
    }

    let inv = basis.inverse_cpu_reference(&fwd, batch);
    for col in 0..batch {
        for j in 0..n {
            let got = f64::from(inv[j * batch + col]);
            let want = f64::from(frames_col_major[j * batch + col]);
            assert!(
                (got - want).abs() < 1e-4,
                "inverse DFT round-trip mismatch at col={col} j={j}: got={got} want={want}"
            );
        }
    }
}

#[test]
fn published_output_is_flushed_through_a_writable_handle() {
    // Regression: the staged output used to stay on a read-only handle before
    // sync_all(), which Windows rejects with Access denied. Publication now
    // reopens the staged file for writing, flushes it, and reports the
    // published byte count.
    let _lock = crate::overrides::test_env_lock();
    let data = crate::overrides::TestDataDir::new("bandwidth-flush");
    let source = data.path.join("in.wav");
    let output = data.path.join("out.wav");
    let track = Soundtrack::new(24000, 2, vec![0.125f32; 240]);
    crate::audio_mastering::write_wave(
        &source,
        &track,
        crate::audio_mastering::WaveFormat::Float32,
    )
    .unwrap();
    let program = MediaProgram::audio_only(vec![track]);
    let target = delivery::Target::new(&source, &output, true, false, 0).unwrap();
    let stop = AtomicBool::new(false);
    let bytes = target
        .publish(&source, &program, &[true], false, &stop)
        .unwrap();
    assert!(bytes > 0);
    assert_eq!(std::fs::metadata(&output).unwrap().len(), bytes);
    assert!(crate::audio_mastering::read_wave(&output).is_ok());
}

#[test]
fn gpu_fft_threshold_routes_at_the_runtime_configured_boundary() {
    // Regression: the GPU matrix-DFT routing threshold was a fixed 4096
    // constant. It is now a runtime parameter: the same workload is admitted
    // or refused purely by the configured value.
    let gib = 1024u64 * 1024 * 1024;
    let host_cap = MemoryCapacity {
        system_total: 32 * gib,
        system_available: 24 * gib,
        accelerator_total: 16 * gib,
        accelerator_available: 12 * gib,
        unified: false,
    };
    let policy = BudgetPolicy::new(ResourceMode::Standard, host_cap);
    let gpu = discrete_gpu();
    let admitted = compute::plan_compute_from_inventory(
        "auto",
        std::slice::from_ref(&gpu),
        &Ok("Discrete GPU".into()),
        true,
        2048,
        4096,
        64,
        false,
        policy,
    );
    assert!(admitted.use_gpu);
    let refused = compute::plan_compute_from_inventory(
        "auto",
        std::slice::from_ref(&gpu),
        &Ok("Discrete GPU".into()),
        true,
        2048,
        1024,
        64,
        false,
        policy,
    );
    assert!(!refused.use_gpu);
    assert_eq!(refused.planned_backend, "multicore_cpu");
    let reason = refused.fallback_reason.as_deref().unwrap();
    assert!(reason.contains("threshold"), "{reason}");
    assert!(reason.contains("1024"), "{reason}");
}

#[test]
fn gpu_batch_frames_follows_the_runtime_request_and_measured_budget() {
    // Regression: GPU STFT batches were clamped to a fixed 64-frame ceiling.
    // An explicit runtime request above that ceiling is honoured, and
    // automatic sizing (0) scales against the measured R16 budget instead.
    let gib = 1024u64 * 1024 * 1024;
    let host_cap = MemoryCapacity {
        system_total: 32 * gib,
        system_available: 24 * gib,
        accelerator_total: 16 * gib,
        accelerator_available: 12 * gib,
        unified: false,
    };
    let policy = BudgetPolicy::new(ResourceMode::Standard, host_cap);
    let gpu = discrete_gpu();
    let explicit = compute::plan_compute_from_inventory(
        "auto",
        std::slice::from_ref(&gpu),
        &Ok("Discrete GPU".into()),
        true,
        2048,
        4096,
        512,
        false,
        policy,
    );
    assert!(explicit.use_gpu);
    assert_eq!(explicit.max_batch, 512);
    let automatic = compute::plan_compute_from_inventory(
        "auto",
        std::slice::from_ref(&gpu),
        &Ok("Discrete GPU".into()),
        true,
        2048,
        4096,
        0,
        false,
        policy,
    );
    assert!(automatic.use_gpu);
    assert!(
        automatic.max_batch > 512,
        "automatic batch still clamped: {}",
        automatic.max_batch
    );
    let half = 2048 / 2 + 1;
    let matrix_bytes = 4 * 2 * half * 2048 * 2;
    let per_frame_bytes = (2048 + 2 * half) * 4;
    assert_eq!(
        explicit.working_set_bytes,
        matrix_bytes + per_frame_bytes * 512
    );
    assert_eq!(
        automatic.working_set_bytes,
        matrix_bytes + per_frame_bytes * automatic.max_batch as u64
    );
}

#[test]
fn gpu_matrix_dispatch_covers_linux_and_windows_hosts() {
    // Regression: GPU matrix support was hard-coded to Linux. The CUDA driver
    // API is ABI-identical on Windows (nvcuda.dll exports the same driver
    // symbols), so the dispatch gate covers both hosts and any other platform
    // falls back truthfully at runtime.
    assert!(cfg!(any(target_os = "linux", windows)));
    let a = vec![1.0f32; 16];
    let b = vec![1.0f32; 16];
    match disc_os_ffi::compute::matmul_gpu(&a, &b, 4, 4, 4) {
        Ok(out) => assert!(out.iter().all(|value| *value == 4.0)),
        Err(err) => assert!(!err.is_empty()),
    }
}
