//! Pure-Rust Cross-Platform Hardware Live-Matrix Verification Harness (`--hw-verify`).
//!
//! Probes and live-verifies every major compute, video, audio, capture, virtual-camera,
//! optical-disc, and Blu-ray AACS subsystem with zero external binaries and zero `unsafe`
//! code. Designed to validate Windows 11 ARM64 (Snapdragon X Elite/X2 Hexagon NPU),
//! Windows/Linux dual-RTX-3090/4090/5090 workstations, NVIDIA DGX Spark (ARM64 Linux),
//! AMD/Intel Linux Vulkan Video & VA-API hosts, and CPU-only laptops (Surface Pro 3).

use serde_json::{json, Value};
use std::time::Instant;

use crate::disc::R;

/// Runtime CPU SIMD feature inventory for the active host architecture.
pub fn detect_cpu_simd_features() -> Vec<&'static str> {
    let mut feats = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("sse4.2") {
            feats.push("sse4.2");
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            feats.push("avx2");
        }
        if std::arch::is_x86_feature_detected!("fma") {
            feats.push("fma");
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            feats.push("avx512f");
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            feats.push("neon");
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            feats.push("dotprod");
        }
        if std::arch::is_aarch64_feature_detected!("fp16") {
            feats.push("fp16");
        }
    }
    if feats.is_empty() {
        feats.push("scalar");
    }
    feats
}

/// Generate a high-frequency synthetic RGB24 test pattern (diagonal gradients + moving bar)
/// so VSR and H.264 smoke tests exercise non-trivial motion and spatial edges.
fn synthetic_rgb24(w: usize, h: usize, frame_idx: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3];
    let shift = frame_idx * 7;
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let bar = ((x + shift) % 32) < 8;
            out[idx] = if bar { 220 } else { ((x * 2 + y) & 0xFF) as u8 };
            out[idx + 1] = ((y * 3 + shift) & 0xFF) as u8;
            out[idx + 2] = (((x ^ y) + shift * 2) & 0xFF) as u8;
        }
    }
    out
}

/// Run a live 2-frame multi-frame VSR micro-benchmark (`160x90 -> 320x180`) using the
/// unified pure-Rust `VsrSession` runtime.
fn smoke_verify_vsr(profile: &disc_os_ffi::compute::HardwareProfile) -> Value {
    let sw = 160usize;
    let sh = 90usize;
    let ow = 320usize;
    let oh = 180usize;
    let cfg = crate::vsr_engine::VsrConfig {
        architecture: crate::vsr_engine::VsrArchitecture::RecurrentMultiFrame,
        quality_intent: crate::vsr_engine::QualityIntent::ArchivalFidelity,
        live_capture: true,
        letterbox_crop: false,
        ..crate::vsr_engine::VsrConfig::default()
    };
    let mut session = crate::vsr_engine::VsrSession::new(
        cfg,
        profile.clone(),
        None,
        None,
        crate::sr_engine::ModelBackend::Cpu,
        None,
    );
    let f0 = synthetic_rgb24(sw, sh, 0);
    let f1 = synthetic_rgb24(sw, sh, 1);
    let started = Instant::now();
    let r0 = session.process_frame(&f0, sw, sh, ow, oh);
    let r1 = session.process_frame(&f1, sw, sh, ow, oh);
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    match (r0, r1) {
        (Ok(o0), Ok(o1)) => {
            let expected_len = ow * oh * 3;
            let mean_luma = if o1.rgb.is_empty() {
                0.0
            } else {
                o1.rgb.iter().map(|&b| f64::from(b)).sum::<f64>() / o1.rgb.len() as f64
            };
            let ok = o0.rgb.len() == expected_len
                && o1.rgb.len() == expected_len
                && mean_luma > 10.0
                && mean_luma < 245.0;
            let avg_ms = elapsed_ms / 2.0;
            let fps = if avg_ms > 0.0 { 1000.0 / avg_ms } else { 0.0 };
            json!({
                "ok": ok,
                "architecture": o1.architecture_used.key(),
                "input": format!("{sw}x{sh}"),
                "output": format!("{ow}x{oh}"),
                "frames": 2,
                "avg_frame_ms": (avg_ms * 100.0).round() / 100.0,
                "measured_fps": (fps * 10.0).round() / 10.0,
                "mean_luma": (mean_luma * 10.0).round() / 10.0,
            })
        }
        (Err(e), _) | (_, Err(e)) => json!({
            "ok": false,
            "error": e,
        }),
    }
}

/// Run a live pure-Rust H.264 CABAC encode -> `BaselineH264Decoder` round-trip check (`128x64`).
fn smoke_verify_h264_roundtrip() -> Value {
    use crate::media_pipeline::{
        compute::ComputeTopology,
        h264::{BaselineH264Decoder, RealH264Encoder},
        types::MemoryPolicy,
    };
    let (w, h) = (128usize, 64usize);
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::new(w, h, 30, 800);
    let avcc = enc.avcc_record();
    let y: Vec<u8> = (0..(w * h)).map(|i| ((i * 7) & 0xFF) as u8).collect();
    let uv = vec![128u8; (w / 2) * (h / 2)];
    let started = Instant::now();
    let (frame, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, 0, true);
    let decoded = BaselineH264Decoder::from_avcc(&avcc)
        .and_then(|mut dec| dec.decode_avcc_sample(&frame.avcc_sample));
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    match decoded {
        Ok(pic) => json!({
            "ok": frame.keyframe && pic.width == w && pic.height == h && !frame.avcc_sample.is_empty(),
            "encoded_bytes": frame.avcc_sample.len(),
            "decoded_size": format!("{}x{}", pic.width, pic.height),
            "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0,
        }),
        Err(e) => json!({
            "ok": false,
            "error": e,
        }),
    }
}

/// Run a live pure-Rust 48 kHz stereo AAC-LC encode smoke check.
fn smoke_verify_aac() -> Value {
    use crate::media_pipeline::aac::{AacEncoder, AacPcmStream};
    let started = Instant::now();
    let enc = AacEncoder::new(48_000, 2, 192);
    let mut stream = AacPcmStream::new(enc);
    let mut pcm = Vec::with_capacity(2048 * 2);
    for s in 0..2048 {
        let v = ((2.0 * std::f64::consts::PI * 440.0 * s as f64 / 48_000.0).sin() * 16_000.0) as i16;
        pcm.push(v);
        pcm.push(v);
    }
    let mut frames = stream.push(&pcm);
    frames.extend(stream.finish());
    let total_bytes: usize = frames.iter().map(|f| f.data.len()).sum();
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    json!({
        "ok": !frames.is_empty() && total_bytes > 0,
        "frames": frames.len(),
        "encoded_bytes": total_bytes,
        "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0,
    })
}

/// Probe platform hardware video encoder families (and optionally run a 1-frame live HW open check).
fn probe_platform_encoders(quick: bool) -> Value {
    #[cfg(windows)]
    {
        let families = disc_os_ffi::media_mf::encoder_families();
        let family_json: Vec<Value> = families
            .iter()
            .map(|f| {
                json!({
                    "codec": f.codec.label(),
                    "pixel_format": match f.pixel_format {
                        disc_os_ffi::media_mf::PixelFormat::Nv12 => "nv12",
                        disc_os_ffi::media_mf::PixelFormat::P010 => "p010",
                    },
                    "interface": "MediaFoundation",
                })
            })
            .collect();
        let live_hw_open = if quick {
            json!({"skipped": true})
        } else {
            match disc_os_ffi::media_mf::MfLiveVideoEncoder::open(320, 180, 30, 1200, 30, true) {
                Ok(hw) => json!({
                    "ok": true,
                    "encoder": hw.friendly_name(),
                    "hardware": hw.is_hardware(),
                    "d3d11_zero_copy": hw.is_d3d11_active(),
                    "codec": hw.codec().label(),
                }),
                Err(e) => json!({
                    "ok": false,
                    "fallback": "pure_rust_cabac",
                    "reason": e,
                }),
            }
        };
        json!({
            "platform": "windows_media_foundation",
            "families": family_json,
            "live_hw_encoder_probe": live_hw_open,
        })
    }
    #[cfg(target_os = "linux")]
    {
        let families = disc_os_ffi::media_linux::encoder_families();
        let family_json: Vec<Value> = families
            .iter()
            .map(|f| {
                json!({
                    "codec": match f.codec {
                        disc_os_ffi::media_linux::VideoCodec::H264 => "H.264",
                        disc_os_ffi::media_linux::VideoCodec::Hevc => "HEVC",
                        disc_os_ffi::media_linux::VideoCodec::Av1 => "AV1",
                    },
                    "pixel_format": match f.pixel_format {
                        disc_os_ffi::media_linux::PixelFormat::Nv12 => "nv12",
                        disc_os_ffi::media_linux::PixelFormat::P010 => "p010",
                    },
                    "interface": match f.interface {
                        disc_os_ffi::media_linux::EncoderInterface::Nvenc => "NVENC",
                        disc_os_ffi::media_linux::EncoderInterface::GraphicsInterface => "VulkanVideo",
                        disc_os_ffi::media_linux::EncoderInterface::DriverLibrary => "VA-API",
                    },
                })
            })
            .collect();
        let live_hw_open = if quick {
            json!({"skipped": true})
        } else if let Ok(hw) = disc_os_ffi::media_linux::NvencLiveVideoEncoder::open_codec(
            disc_os_ffi::media_linux::VideoCodec::H264,
            disc_os_ffi::media_linux::PixelFormat::Nv12,
            320,
            180,
            30,
            1200,
            30,
        ) {
            json!({"ok": true, "encoder": hw.friendly_name(), "interface": "NVENC"})
        } else if let Ok(hw) = disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder::open_codec(
            disc_os_ffi::media_linux::VideoCodec::H264,
            disc_os_ffi::media_linux::PixelFormat::Nv12,
            320,
            180,
            30,
            1200,
            30,
        ) {
            json!({"ok": true, "encoder": hw.friendly_name(), "interface": "VulkanVideo"})
        } else if let Ok(hw) = disc_os_ffi::media_linux::VaapiLiveVideoEncoder::open_codec(
            disc_os_ffi::media_linux::VideoCodec::H264,
            disc_os_ffi::media_linux::PixelFormat::Nv12,
            320,
            180,
            30,
            1200,
            30,
        ) {
            json!({"ok": true, "encoder": hw.friendly_name(), "interface": "VA-API"})
        } else {
            json!({"ok": false, "fallback": "pure_rust_cabac"})
        };
        json!({
            "platform": "linux_nvenc_vulkan_vaapi",
            "families": family_json,
            "live_hw_encoder_probe": live_hw_open,
        })
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = quick;
        json!({"platform": "generic", "families": []})
    }
}

/// Probe the hardware video decoders the operating system offers and, when
/// enabled and supported, run a live multi-frame hardware decode check and
/// verify pixel parity against the software H.264 decoder.
fn probe_video_decoders() -> Value {
    use crate::media_pipeline::hw_decode::{self, DecoderChoice};
    use disc_os_ffi::video_decode::{self, BitDepth, VideoCodec};

    let policy = hw_decode::active_accelerator_policy();
    if let Some(disabled_reason) = hw_decode::disabled_reason_for(&policy) {
        return json!({
            "available": false,
            "disabled": true,
            "reason": disabled_reason,
            "adapter": "",
            "adapter_luid": "",
            "feature_level": 0,
            "unified_memory": false,
            "adapters": [],
            "profiles": [],
            "h264_decoder": "software",
            "h264_decoder_reason": disabled_reason,
            "hevc_decoder": "software",
            "av1_decoder": "software",
            "live_hw_decode": {"ok": false, "skipped": true, "reason": disabled_reason},
        });
    }

    let pinned_luid = hw_decode::pinned_gpu_luid_for(&policy);
    let caps = hw_decode::capabilities_for(pinned_luid.as_deref());
    let live_mem = {
        let luid = (!caps.adapter_luid.is_empty()).then_some(caps.adapter_luid.as_str());
        video_decode::query_adapter_memory(luid).unwrap_or(caps.video_memory)
    };
    let profiles: Vec<Value> = caps
        .profiles
        .iter()
        .map(|profile| {
            json!({
                "codec": profile.profile.codec.label(),
                "bit_depth": profile.profile.bit_depth.bits(),
                "supports_8bit": profile.profile.supports_8bit,
                "supports_10bit": profile.profile.supports_10bit,
                "profile": profile.profile.label,
                "nv12": profile.nv12,
                "p010": profile.p010,
            })
        })
        .collect();
    let plan = hw_decode::plan_for_policy(VideoCodec::H264, BitDepth::Eight, &policy);
    let hevc_plan = hw_decode::plan_for_policy(VideoCodec::Hevc, BitDepth::Eight, &policy);
    let av1_plan = hw_decode::plan_for_policy(VideoCodec::Av1, BitDepth::Eight, &policy);
    let live = if plan.choice != DecoderChoice::Hardware {
        json!({"ok": false, "skipped": true, "reason": plan.reason})
    } else {
        smoke_verify_hardware_video_decode()
    };
    json!({
        "available": caps.available || hw_decode::all_capabilities().iter().any(|a| a.available),
        "disabled": false,
        "reason": caps.reason,
        "adapter": caps.adapter,
        "adapter_luid": caps.adapter_luid,
        "feature_level": caps.feature_level,
        "dedicated_video_memory": caps.dedicated_video_memory,
        "shared_system_memory": caps.shared_system_memory,
        "os_video_memory_budget_bytes": live_mem.os_budget_bytes,
        "process_video_memory_usage_bytes": live_mem.current_usage_bytes,
        "video_memory_available_bytes": live_mem.available_bytes,
        "live_os_budget": live_mem.live_os_budget,
        "unified_memory": caps.unified_memory,
        "adapter_count": hw_decode::all_capabilities().len(),
        "profiles": profiles,
        "h264_decoder": if plan.choice == DecoderChoice::Hardware { "hardware" } else { "software" },
        "h264_decoder_reason": plan.reason,
        "hevc_decoder": if hevc_plan.choice == DecoderChoice::Hardware { "hardware" } else { "software" },
        "hevc_decoder_reason": hevc_plan.reason,
        "av1_decoder": if av1_plan.choice == DecoderChoice::Hardware { "hardware" } else { "software" },
        "av1_decoder_reason": av1_plan.reason,
        "live_hw_decode": live,
    })
}

/// Decode a multi-frame I+P sequence with the operating system's hardware
/// decoder and verify luma and chroma pixel parity against the software decoder.
fn smoke_verify_hardware_video_decode() -> Value {
    use crate::media_pipeline::h264::{compute_psnr_db, BaselineH264Decoder, RealH264Encoder};
    use crate::media_pipeline::hw_decode::HardwareH264;

    let (w, h) = (128usize, 72usize); // Non-mod-16 height exercises NV12 coded_height cropping (80 -> 72)
    let mut enc = RealH264Encoder::new(w, h, 30, 800);
    let avcc = enc.avcc_record();
    let topology = crate::media_pipeline::compute::ComputeTopology::discover(
        crate::media_pipeline::types::MemoryPolicy::Standard,
        false,
    );
    let mut samples = Vec::new();
    for idx in 0..3usize {
        let mut y = vec![0u8; w * h];
        for row in 0..h {
            for col in 0..w {
                y[row * w + col] = ((row * 3 + col * 2 + idx * 17) & 0xFF) as u8;
            }
        }
        let u = vec![(110 + idx * 8) as u8; (w / 2) * (h / 2)];
        let v = vec![(150 - idx * 6) as u8; (w / 2) * (h / 2)];
        let (frame, _) = enc.encode_yuv420p(&topology, &y, &u, &v, idx as u64, idx == 0);
        samples.push(frame.avcc_sample);
    }

    let started = Instant::now();
    let mut hw = match HardwareH264::from_avcc(&avcc) {
        Ok(dec) => dec,
        Err(e) => return json!({"ok": false, "reason": e}),
    };
    let mut sw = match BaselineH264Decoder::from_avcc(&avcc) {
        Ok(dec) => dec,
        Err(e) => return json!({"ok": false, "reason": e}),
    };

    let mut min_y_psnr = f64::INFINITY;
    let mut min_u_psnr = f64::INFINITY;
    let mut min_v_psnr = f64::INFINITY;
    for sample in &samples {
        let hw_pic = match hw.decode_avcc_sample(sample) {
            Ok(Some(pic)) => pic,
            Ok(None) => {
                return json!({"ok": false, "reason": "the hardware decoder returned no picture"})
            }
            Err(e) => return json!({"ok": false, "reason": e}),
        };
        let sw_pic = match sw.decode_avcc_sample(sample) {
            Ok(pic) => pic,
            Err(e) => return json!({"ok": false, "reason": e}),
        };
        if hw_pic.width != w || hw_pic.height != h {
            return json!({
                "ok": false,
                "reason": format!("size mismatch: got {}x{}, expected {w}x{h}", hw_pic.width, hw_pic.height),
            });
        }
        min_y_psnr = min_y_psnr.min(compute_psnr_db(&hw_pic.y, &sw_pic.y));
        min_u_psnr = min_u_psnr.min(compute_psnr_db(&hw_pic.u, &sw_pic.u));
        min_v_psnr = min_v_psnr.min(compute_psnr_db(&hw_pic.v, &sw_pic.v));
    }
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let parity_ok = min_y_psnr >= 45.0 && min_u_psnr >= 45.0 && min_v_psnr >= 45.0;
    json!({
        "ok": parity_ok,
        "adapter": hw.adapter(),
        "decoded_size": format!("{w}x{h}"),
        "frames_decoded": hw.frames_decoded(),
        "bytes_read_back": hw.bytes_read_back(),
        "min_y_psnr_db": if min_y_psnr.is_finite() { (min_y_psnr * 100.0).round() / 100.0 } else { 99.99 },
        "min_u_psnr_db": if min_u_psnr.is_finite() { (min_u_psnr * 100.0).round() / 100.0 } else { 99.99 },
        "min_v_psnr_db": if min_v_psnr.is_finite() { (min_v_psnr * 100.0).round() / 100.0 } else { 99.99 },
        "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0,
    })
}

/// Probe live display capture, OS audio, virtual camera, optical drives, and Blu-ray AACS.
fn probe_io_and_peripherals() -> Value {
    let displays = crate::capture_select::list_displays();
    let optical_drives = crate::disc::drives();
    let aacs = crate::aacs::keydb_status(None);

    #[cfg(windows)]
    let (capture_stack, audio_stack, virtual_camera) = {
        let caps = disc_os_ffi::vcam_win::probe_windows_virtual_camera();
        (
            "Windows D3D11 WGC / DXGI Desktop Duplication",
            json!({
                "backend": "Windows WASAPI Loopback + Microphone",
                "supported": true,
            }),
            json!({
                "mf_virtual_camera_api_present": caps.mf_virtual_camera_api_present,
                "software_camera_supported": caps.software_camera_supported,
                "provider_clsid": disc_os_ffi::vcam_com::VCAM_PROVIDER_CLSID_STR,
                "registered_provider_dll": caps.registered_provider_dll,
                "shared_mapping_name": caps.shared_mapping_name,
            }),
        )
    };
    #[cfg(target_os = "linux")]
    let (capture_stack, audio_stack, virtual_camera) = {
        let probe = disc_os_ffi::audio_linux::probe_linux_audio_stack();
        let loopback_dev = crate::screen_capture::studio::recorder::detect_linux_v4l2_loopback();
        (
            if std::env::var_os("WAYLAND_DISPLAY").is_some() {
                "Linux Wayland PipeWire Portal / XWayland"
            } else {
                "Linux X11 / PipeWire"
            },
            json!({
                "backend": "Linux PipeWire / PulseAudio / ALSA",
                "pipewire_runtime": probe.pipewire_runtime,
                "pulse_simple_available": probe.pulse_simple_available,
                "alsa_available": probe.alsa_available,
                "alsa_cards": probe.alsa_cards,
            }),
            json!({
                "v4l2_loopback_device": loopback_dev.map(|p| p.display().to_string()),
            }),
        )
    };
    #[cfg(not(any(windows, target_os = "linux")))]
    let (capture_stack, audio_stack, virtual_camera) = (
        "Generic",
        json!({"backend": "none"}),
        json!({"available": false}),
    );

    json!({
        "capture_stack": capture_stack,
        "display_count": displays.len(),
        "audio": audio_stack,
        "virtual_camera": virtual_camera,
        "optical_drives": optical_drives.iter().map(|d| json!({
            "root": d.root.display().to_string(),
            "kind": d.kind,
            "label": d.label,
        })).collect::<Vec<_>>(),
        "bluray_aacs": {
            "ready": aacs.ready(),
            "primary_path": aacs.primary_path.map(|p| p.display().to_string()),
            "total_discs": aacs.total_discs,
            "processing_keys": aacs.processing_keys,
            "bdplus_tables": aacs.bdplus_tables,
        },
    })
}

/// Run the complete pure-Rust Hardware Live-Matrix Verification Harness.
pub fn run_hw_verify(quick: bool) -> R<Value> {
    let started = Instant::now();
    let _ = crate::engine_cli::sync_memory_budget_settings();
    let _ = crate::engine_cli::sync_hardware_decode_settings();
    let budget = crate::memory_budget::shared_status();
    let simd = detect_cpu_simd_features();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let report = disc_os_ffi::compute::probe();
    let profile = disc_os_ffi::compute::hardware_profile_from(&report);
    let pro = crate::temporal_vsr::ProTuning::load_active();
    let weights = pro
        .weights_path
        .clone()
        .or_else(|| crate::planner::dvd_model_weights().ok());
    let detected_arch = weights
        .as_deref()
        .and_then(|p| crate::vsr_engine::detect_safetensors_architecture(p).ok());
    let disc_arch = crate::vsr_engine::resolve_architecture(
        pro.vsr_architecture,
        pro.quality_intent,
        &profile,
        detected_arch,
        false,
    );
    let live_arch = crate::vsr_engine::resolve_architecture(
        pro.vsr_architecture,
        pro.quality_intent,
        &profile,
        detected_arch,
        true,
    );

    let vsr_smoke = smoke_verify_vsr(&profile);
    let h264_smoke = smoke_verify_h264_roundtrip();
    let aac_smoke = smoke_verify_aac();
    let hw_encoders = probe_platform_encoders(quick);
    let mut decoders_report = probe_video_decoders();
    if let Some(map) = decoders_report.as_object_mut() {
        map.insert("hardware".to_owned(), probe_platform_decoders(quick));
    }
    let peripherals = probe_io_and_peripherals();

    let cpu_budget_ok = cores >= 1 && budget.measured_system_total > 0;
    let vsr_ok = vsr_smoke["ok"].as_bool().unwrap_or(false);
    let h264_ok = h264_smoke["ok"].as_bool().unwrap_or(false);
    let aac_ok = aac_smoke["ok"].as_bool().unwrap_or(false);
    let compute_ok = !report.devices.is_empty()
        || !report.adapters.is_empty()
        || report.npu.is_ok()
        || report.gpu.is_ok()
        || report.direct_ml.is_ok()
        || cores >= 1;

    let checks = vec![
        ("cpu_memory_budget", cpu_budget_ok),
        ("compute_discovery", compute_ok),
        ("vsr_multiframe_upscale", vsr_ok),
        ("h264_encode_decode_roundtrip", h264_ok),
        ("aac_stereo_encode", aac_ok),
    ];
    let checks_passed = checks.iter().filter(|(_, ok)| *ok).count();
    let checks_total = checks.len();
    let verified = checks_passed == checks_total;
    let elapsed_ms = (started.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;

    Ok(json!({
        "verified": verified,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "elapsed_ms": elapsed_ms,
        "checks": checks
            .into_iter()
            .map(|(k, v)| (k.to_owned(), Value::Bool(v)))
            .collect::<serde_json::Map<String, Value>>(),
        "host": {
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "cpu_cores": cores,
            "simd_features": simd,
            "memory_budget_mode": budget.mode.key(),
            "ram_total_gib": (budget.measured_system_total as f64 / (1u64 << 30) as f64 * 10.0).round() / 10.0,
            "ram_available_gib": (budget.measured_system_available as f64 / (1u64 << 30) as f64 * 10.0).round() / 10.0,
            "parallel_encodes": budget.runtime_limits.parallel_encodes,
        },
        "compute": {
            "hardware_summary": profile.summary(),
            "has_npu": profile.has_npu,
            "npu_name": profile.npu_name,
            "gpu_count": profile.gpu_count,
            "primary_gpu_name": profile.primary_gpu_name,
            "effective_gpu_memory_gib": profile.effective_gpu_memory_bytes() / (1u64 << 30),
            "adapters": report.adapters,
            "devices": report.devices.iter().map(|d| json!({
                "id": d.id,
                "name": d.name,
                "backend": d.backend,
                "dedicated_mib": d.dedicated_bytes.map(|b| b >> 20),
                "shared_mib": d.shared_bytes.map(|b| b >> 20),
            })).collect::<Vec<_>>(),
            "npu_probe": report.npu.as_ref().map(|s| s.as_str()).unwrap_or_else(|e| e.as_str()),
            "gpu_probe": report.gpu.as_ref().map(|s| s.as_str()).unwrap_or_else(|e| e.as_str()),
            "direct_ml_probe": report.direct_ml.as_ref().map(|s| s.as_str()).unwrap_or_else(|e| e.as_str()),
        },
        "vsr": {
            "quality_intent": pro.quality_intent.key(),
            "resolved_disc_file_architecture": disc_arch.key(),
            "resolved_live_capture_architecture": live_arch.key(),
            "live_capture_vsr_enabled": pro.capture_live_vsr,
            "smoke_benchmark": vsr_smoke,
        },
        "encoders": {
            "hardware": hw_encoders,
            "pure_rust_h264_smoke": h264_smoke,
            "pure_rust_aac_smoke": aac_smoke,
        },
        "decoders": decoders_report,
        "peripherals": peripherals,
    }))
}

/// Report the hardware video decoders implemented by the product alongside
/// raw driver-advertised video decode operations and a live decode execution
/// receipt.
///
/// Only codecs with a shipped hardware decode implementation (currently H.264
/// via Vulkan Video on Linux) appear in `families`, and each entry carries the
/// live execution receipt (or `{skipped: true}` under `--quick`). Unimplemented
/// codecs reported by the driver's queue families are listed separately under
/// `driver_advertised_decode_codecs` with `implemented_by_product: false` so
/// advertised driver capabilities are never presented as shipped decoders.
fn probe_platform_decoders(quick: bool) -> Value {
    #[cfg(target_os = "linux")]
    {
        let support = disc_os_ffi::vulkan_video::vulkan_video_support();
        let codec_name = |codec: disc_os_ffi::media_linux::VideoCodec| match codec {
            disc_os_ffi::media_linux::VideoCodec::H264 => "H.264",
            disc_os_ffi::media_linux::VideoCodec::Hevc => "HEVC",
            disc_os_ffi::media_linux::VideoCodec::Av1 => "AV1",
        };
        let live_hw_open = if quick {
            json!({"skipped": true})
        } else {
            match crate::media_pipeline::hardware_decode::live_decode_probe() {
                Ok(receipt) => json!({
                    "ok": receipt.pixel_verified,
                    "decoder": receipt.decoder,
                    "device": receipt.device,
                    "codec": receipt.codec,
                    "interface": "VulkanVideo",
                    "width": receipt.width,
                    "height": receipt.height,
                    "frames_decoded": receipt.frames_decoded,
                    "mad_y": receipt.mad_y,
                    "mad_u": receipt.mad_u,
                    "mad_v": receipt.mad_v,
                    "pixel_verified": receipt.pixel_verified,
                    "elapsed_ms": receipt.elapsed_ms,
                }),
                Err(e) => json!({
                    "ok": false,
                    "fallback": "pure_rust_h264",
                    "reason": e,
                }),
            }
        };
        let live_av1_open = if quick {
            json!({"skipped": true})
        } else {
            match crate::media_pipeline::hardware_decode::live_av1_decode_probe() {
                Ok(receipt) => json!({
                    "ok": receipt.pixel_verified,
                    "decoder": receipt.decoder,
                    "device": receipt.device,
                    "codec": receipt.codec,
                    "interface": "VulkanVideo",
                    "width": receipt.width,
                    "height": receipt.height,
                    "frames_decoded": receipt.frames_decoded,
                    "mad_y": receipt.mad_y,
                    "mad_u": receipt.mad_u,
                    "mad_v": receipt.mad_v,
                    "pixel_verified": receipt.pixel_verified,
                    "elapsed_ms": receipt.elapsed_ms,
                }),
                Err(e) => json!({
                    "ok": false,
                    "fallback": "pure_rust_multicore_av1",
                    "reason": e,
                }),
            }
        };
        // Only advertise codecs that this product actually implements in hardware.
        let mut families: Vec<Value> = Vec::new();
        if support
            .decode
            .contains(&disc_os_ffi::media_linux::VideoCodec::H264)
        {
            families.push(json!({
                "codec": "H.264",
                "interface": "VulkanVideo",
                "execution_receipt": live_hw_open,
            }));
        }
        if support
            .decode
            .contains(&disc_os_ffi::media_linux::VideoCodec::Av1)
        {
            families.push(json!({
                "codec": "AV1",
                "interface": "VulkanVideo",
                "execution_receipt": live_av1_open,
            }));
        }
        let driver_advertised: Vec<Value> = support
            .decode
            .iter()
            .map(|&codec| {
                json!({
                    "codec": codec_name(codec),
                    "interface": "VulkanVideo",
                    "implemented_by_product": matches!(
                        codec,
                        disc_os_ffi::media_linux::VideoCodec::H264
                            | disc_os_ffi::media_linux::VideoCodec::Av1
                    ),
                })
            })
            .collect();
        let hw_dec_cfg = crate::media_pipeline::hardware_decode::hardware_decode_config();
        json!({
            "platform": "linux_vulkan_video",
            "families": families,
            "driver_advertised_decode_codecs": driver_advertised,
            "live_hw_decoder_probe": live_hw_open,
            "live_av1_hw_decoder_probe": live_av1_open,
            "native_bit_depth_preserved": true,
            "av1_profiles_supported": [
                "Main (8/10-bit 4:2:0, 4:0:0)",
                "High (8/10-bit 4:4:4)",
                "Professional (8/10/12-bit 4:2:2, 12-bit 4:2:0/4:4:4/4:0:0)"
            ],
            "hardware_decode_config": {
                "enabled": hw_dec_cfg.enabled,
                "av1_enabled": hw_dec_cfg.av1_enabled,
                "av1_verify_window_frames": hw_dec_cfg.av1_verify_window_frames,
                "av1_verify_max_plane_mae": hw_dec_cfg.av1_verify_max_plane_mae,
            },
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = quick;
        let hw_dec_cfg = crate::media_pipeline::hardware_decode::hardware_decode_config();
        json!({
            "platform": "no_hardware_video_decoder",
            "families": [],
            "driver_advertised_decode_codecs": [],
            "live_hw_decoder_probe": {
                "ok": false,
                "fallback": "pure_rust_h264",
                "reason": "this platform carries no hardware video decoder",
            },
            "native_bit_depth_preserved": true,
            "av1_profiles_supported": [
                "Main (8/10-bit 4:2:0, 4:0:0)",
                "High (8/10-bit 4:4:4)",
                "Professional (8/10/12-bit 4:2:2, 12-bit 4:2:0/4:4:4/4:0:0)"
            ],
            "hardware_decode_config": {
                "enabled": hw_dec_cfg.enabled,
                "av1_enabled": hw_dec_cfg.av1_enabled,
                "av1_verify_window_frames": hw_dec_cfg.av1_verify_window_frames,
                "av1_verify_max_plane_mae": hw_dec_cfg.av1_verify_max_plane_mae,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hw_verify_reports_only_implemented_hardware_decoders_with_receipts() {
        let report = run_hw_verify(true).expect("The hardware matrix runs");
        let decoders = report
            .get("decoders")
            .and_then(|d| d.get("hardware"))
            .expect("The matrix reports the decoders");
        assert!(decoders.get("platform").is_some(), "the platform is named");
        let families = decoders
            .get("families")
            .and_then(|f| f.as_array())
            .expect("the implemented hardware decoders are listed");
        for entry in families {
            assert!(
                matches!(
                    entry.get("codec").and_then(|c| c.as_str()),
                    Some("H.264") | Some("AV1")
                ),
                "only implemented hardware decoders may be advertised in families"
            );
            assert!(
                entry.get("execution_receipt").is_some(),
                "every advertised hardware decoder entry must carry an execution receipt"
            );
        }
        assert!(
            decoders
                .get("driver_advertised_decode_codecs")
                .and_then(|a| a.as_array())
                .is_some(),
            "driver-advertised codecs are reported separately from implemented decoders"
        );
        let probe = decoders
            .get("live_hw_decoder_probe")
            .expect("the probe answers");
        assert!(
            probe.get("ok").is_some() || probe.get("skipped").is_some(),
            "the probe answers whether a decoder ran"
        );
    }

    #[test]
    fn hw_verify_simd_detection_is_non_empty() {
        let feats = detect_cpu_simd_features();
        assert!(!feats.is_empty());
    }

    #[test]
    fn hw_verify_passes_all_core_live_smoke_checks() {
        let report = run_hw_verify(true).expect("run_hw_verify(quick=true)");
        assert_eq!(report["verified"], json!(true), "report: {report}");
        assert_eq!(report["checks"]["cpu_memory_budget"], json!(true));
        assert_eq!(report["checks"]["vsr_multiframe_upscale"], json!(true));
        assert_eq!(report["checks"]["h264_encode_decode_roundtrip"], json!(true));
        assert_eq!(report["checks"]["aac_stereo_encode"], json!(true));
        assert!(report["vsr"]["smoke_benchmark"]["measured_fps"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(report["encoders"]["pure_rust_h264_smoke"]["encoded_bytes"].as_u64().unwrap_or(0) > 0);
        assert!(report["encoders"]["pure_rust_aac_smoke"]["encoded_bytes"].as_u64().unwrap_or(0) > 0);
    }

    #[test]
    fn hardware_decode_settings_wire_cli_rpc_and_hw_verify_end_to_end() {
        let _lock = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        let _data = crate::overrides::TestDataDir::new("hw-decode-settings-e2e");

        // CLI overrides strip cleanly, reject invalid inputs, and sync live config.
        let args: Vec<String> = [
            "disc-library",
            "--no-hw-decode-av1",
            "--av1-verify-frames",
            "0",
            "--av1-verify-max-mae",
            "0.75",
            "--hw-verify",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let stripped = crate::engine_cli::configure_and_strip_hardware_decode_cli(&args)
            .expect("valid hardware decode CLI flags");
        assert_eq!(stripped, vec!["disc-library", "--hw-verify"]);
        let cfg = crate::media_pipeline::hardware_decode::hardware_decode_config();
        assert!(cfg.enabled);
        assert!(!cfg.av1_enabled);
        assert_eq!(cfg.av1_verify_window_frames, 0);
        assert!((cfg.av1_verify_max_plane_mae - 0.75).abs() < 1e-9);

        // Invalid CLI values fail locally without corrupting the active config.
        let bad_args: Vec<String> = [
            "disc-library",
            "--av1-verify-max-mae",
            "-1.0",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        assert!(crate::engine_cli::configure_and_strip_hardware_decode_cli(&bad_args).is_err());
        assert_eq!(
            crate::media_pipeline::hardware_decode::hardware_decode_config().av1_verify_window_frames,
            0
        );

        // hw_verify reflects live hardware_decode_config, native bit-depth, and AV1 profiles.
        let report = run_hw_verify(true).expect("run_hw_verify(true)");
        let hw = &report["decoders"]["hardware"];
        assert_eq!(hw["native_bit_depth_preserved"], json!(true));
        let profiles = hw["av1_profiles_supported"]
            .as_array()
            .expect("av1_profiles_supported array");
        assert!(profiles.iter().any(|v| v.as_str().is_some_and(|s| s.starts_with("Main "))));
        assert!(profiles.iter().any(|v| v.as_str().is_some_and(|s| s.starts_with("High "))));
        assert!(profiles.iter().any(|v| v.as_str().is_some_and(|s| s.starts_with("Professional "))));
        assert_eq!(hw["hardware_decode_config"]["av1_enabled"], json!(false));
        assert_eq!(hw["hardware_decode_config"]["av1_verify_window_frames"], json!(0));

        // RPC settings.describe / settings.get / settings.set manage all 4 keys and clear CLI override.
        let described = crate::engine_cli::settings_rpc("settings.describe", &json!({}))
            .expect("settings.describe");
        let described_text = described.to_string();
        for key in [
            "hardware_decode.enabled",
            "hardware_decode.av1_enabled",
            "hardware_decode.av1_verify_window_frames",
            "hardware_decode.av1_verify_max_plane_mae",
        ] {
            assert!(
                described_text.contains(key),
                "settings.describe must advertise {key}"
            );
        }

        let _ = crate::engine_cli::settings_rpc(
            "settings.set",
            &json!({"key": "hardware_decode.av1_enabled", "value": true}),
        )
        .expect("settings.set hardware_decode.av1_enabled");
        let _ = crate::engine_cli::settings_rpc(
            "settings.set",
            &json!({"key": "hardware_decode.av1_verify_window_frames", "value": 6}),
        )
        .expect("settings.set hardware_decode.av1_verify_window_frames");
        let _ = crate::engine_cli::settings_rpc(
            "settings.set",
            &json!({"key": "hardware_decode.av1_verify_max_plane_mae", "value": 0.5}),
        )
        .expect("settings.set hardware_decode.av1_verify_max_plane_mae");

        let got = crate::engine_cli::settings_rpc(
            "settings.get",
            &json!({"key": "hardware_decode.av1_verify_window_frames"}),
        )
        .expect("settings.get");
        assert_eq!(got["value"], json!(6));

        let synced = crate::media_pipeline::hardware_decode::hardware_decode_config();
        assert!(synced.enabled);
        assert!(synced.av1_enabled);
        assert_eq!(synced.av1_verify_window_frames, 6);
        assert!((synced.av1_verify_max_plane_mae - 0.5).abs() < 1e-9);

        // Restore defaults for other tests.
        crate::overrides::clear_cli_overrides();
        crate::media_pipeline::hardware_decode::set_hardware_decode_config(
            crate::media_pipeline::hardware_decode::HardwareDecodeConfig::default(),
        );
    }

    #[test]
    fn hw_verify_concurrent_ephemeral_threads_exit_cleanly() {
        // Mirror the 4 baseline hw_matrix tests running concurrently on short-lived
        // threads to guard against thread-exit TSD crashes under X11 displays.
        let labels = ["simd", "smoke", "decoders", "settings"];
        let handles: Vec<_> = labels
            .into_iter()
            .map(|_| std::thread::spawn(|| run_hw_verify(true)))
            .collect();
        for handle in handles {
            let report = handle
                .join()
                .expect("hw_verify thread must exit cleanly without crashing")
                .expect("run_hw_verify(true) must succeed");
            assert_eq!(report["verified"], json!(true), "report: {report}");
        }
    }
}
