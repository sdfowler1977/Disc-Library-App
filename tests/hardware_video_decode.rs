//! Hardware video decoder verification, accelerator policy honor, R16 memory
//! budget integration, and live hardware-vs-software pixel-parity E2E tests.
//!
//! On hosts with a live Direct3D 11 video decoder, these tests execute genuine
//! GPU hardware decoding across I+P+B GOPs, 1080p cropped (1088 -> 1080)
//! streams, multi-slice High-profile CABAC streams, and mid-stream SPS
//! resolution changes, asserting pixel parity against the software decoder.

use std::sync::Mutex;

use disc_library::media_pipeline::analysis;
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{
    compute_psnr_db, BaselineH264Decoder, H264EncoderConfig, RealH264Encoder,
};
use disc_library::media_pipeline::hw_decode::{self, DecoderChoice, HardwareH264};
use disc_library::media_pipeline::mp4::Mp4Writer;
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};
use disc_library::media_pipeline::video_track;
use disc_library::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};
use disc_os_ffi::d3d11va::{
    self, BitDepth, BufferKind, CropRect, DecodeRequest, DecoderBuffer, PixelFormat, Planes,
    VideoCodec,
};

static POLICY_TEST_LOCK: Mutex<()> = Mutex::new(());

fn request(codec: VideoCodec, bit_depth: BitDepth) -> DecodeRequest {
    DecodeRequest {
        codec,
        bit_depth,
        pixel_format: match bit_depth {
            BitDepth::Eight => PixelFormat::Nv12,
            BitDepth::Ten => PixelFormat::P010,
        },
        coded_width: 1920,
        coded_height: 1088,
        crop: CropRect {
            left: 0,
            top: 0,
            width: 1920,
            height: 1080,
        },
        surface_count: 4,
    }
}

fn synthetic_yuv_frame(w: usize, h: usize, frame_idx: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y = vec![0u8; w * h];
    for row in 0..h {
        for col in 0..w {
            let block = ((row / 16) * 23 + (col / 16) * 19 + frame_idx * 11) & 0x7F;
            let grad = ((row * 255 / h.max(1)) + (col * 255 / w.max(1))) / 4;
            y[row * w + col] = (16 + ((block + grad) % 210)) as u8;
        }
    }
    let cw = w / 2;
    let ch = h / 2;
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    for row in 0..ch {
        for col in 0..cw {
            // Distinct quadrant chroma so any NV12 chroma-offset bug fails immediately.
            let right = col >= cw / 2;
            let bottom = row >= ch / 2;
            let (base_u, base_v) = match (right, bottom) {
                (false, false) => (64usize, 192usize),
                (true, false) => (192usize, 72usize),
                (false, true) => (88usize, 96usize),
                (true, true) => (176usize, 184usize),
            };
            u[row * cw + col] = ((base_u + frame_idx * 5) % 240).max(20) as u8;
            v[row * cw + col] = ((base_v + 240 - (frame_idx * 3) % 40) % 240).max(20) as u8;
        }
    }
    (y, u, v)
}

#[test]
fn every_codec_maps_to_the_profile_the_operating_system_knows() {
    let h264 = d3d11va::profiles_for(VideoCodec::H264, BitDepth::Eight);
    assert!(!h264.is_empty());
    for profile in h264 {
        assert_eq!(profile.codec, VideoCodec::H264);
        assert!(profile.supports(VideoCodec::H264, BitDepth::Eight));
    }
    let hevc = d3d11va::profiles_for(VideoCodec::Hevc, BitDepth::Ten);
    assert!(!hevc.is_empty());
    for profile in hevc {
        assert_eq!(profile.codec, VideoCodec::Hevc);
        assert!(profile.supports(VideoCodec::Hevc, BitDepth::Ten));
    }
    // AV1 Profile 0 carries both 8-bit NV12 and 10-bit P010 4:2:0 streams.
    let av1_8 = d3d11va::profiles_for(VideoCodec::Av1, BitDepth::Eight);
    assert_eq!(av1_8[0].guid, d3d11va::AV1_VLD_PROFILE0);
    let av1_10 = d3d11va::profiles_for(VideoCodec::Av1, BitDepth::Ten);
    assert_eq!(av1_10[0].guid, d3d11va::AV1_VLD_PROFILE0);

    let mut seen = Vec::new();
    for profile in d3d11va::decoder_profiles() {
        assert!(!seen.contains(&profile.guid), "duplicate profile");
        seen.push(profile.guid);
    }
}

#[test]
fn the_capability_report_says_what_the_host_can_do() {
    let caps = d3d11va::probe();
    if caps.available {
        assert!(!caps.profiles.is_empty());
        assert!(!caps.adapter.is_empty());
        assert_ne!(caps.adapter, "Direct3D 11 device");
        assert!(!caps.adapter_luid.is_empty());
    } else {
        assert!(!caps.reason.is_empty());
        assert!(caps.profiles.is_empty());
    }
}

#[test]
fn the_decoder_choice_follows_policy_and_truthful_codec_implementation() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap();
    hw_decode::set_session_accelerator(Some("auto"));

    let caps = d3d11va::probe();
    let h264_plan = hw_decode::plan(VideoCodec::H264, BitDepth::Eight);
    assert!(!h264_plan.reason.is_empty());
    if caps.available
        && caps
            .profiles
            .iter()
            .any(|profile| profile.carries(VideoCodec::H264, BitDepth::Eight))
    {
        assert_eq!(h264_plan.choice, DecoderChoice::Hardware);
    } else {
        assert_eq!(h264_plan.choice, DecoderChoice::Software);
    }

    // Truthfulness (R5 / R20): HEVC and AV1 must report software until their
    // hardware bitstream-to-DXVA decode drivers are implemented.
    for codec in [VideoCodec::Hevc, VideoCodec::Av1] {
        let plan = hw_decode::plan(codec, BitDepth::Eight);
        assert_eq!(plan.choice, DecoderChoice::Software);
        assert!(!plan.reason.is_empty());
    }

    // Explicit user accelerator disable (`--accelerator cpu`) must disable
    // hardware decode without opening D3D11VA.
    hw_decode::set_session_accelerator(Some("cpu"));
    let cpu_plan = hw_decode::plan(VideoCodec::H264, BitDepth::Eight);
    assert_eq!(cpu_plan.choice, DecoderChoice::Software);
    assert_eq!(cpu_plan.reason, "CPU requested");
    assert_eq!(
        hw_decode::disabled_reason().as_deref(),
        Some("CPU requested")
    );

    hw_decode::set_session_accelerator(None);
}

#[test]
fn a_request_is_checked_before_a_device_is_opened() {
    assert!(request(VideoCodec::H264, BitDepth::Eight).validate().is_ok());

    let odd = DecodeRequest {
        coded_width: 1919,
        ..request(VideoCodec::H264, BitDepth::Eight)
    };
    assert!(odd.validate().is_err());

    let mixed = DecodeRequest {
        bit_depth: BitDepth::Ten,
        pixel_format: PixelFormat::Nv12,
        ..request(VideoCodec::H264, BitDepth::Eight)
    };
    assert!(mixed.validate().is_err());

    let outside = DecodeRequest {
        crop: CropRect {
            left: 2,
            top: 0,
            width: 1920,
            height: 1080,
        },
        ..request(VideoCodec::H264, BitDepth::Eight)
    };
    assert!(outside.validate().is_err());
}

#[test]
fn a_session_can_open_only_when_host_supports_it() {
    let caps = d3d11va::probe();
    let opened = d3d11va::Decoder::open(&request(VideoCodec::H264, BitDepth::Eight));
    if caps.available
        && caps
            .profiles
            .iter()
            .any(|p| p.carries(VideoCodec::H264, BitDepth::Eight))
    {
        let dec = opened.expect("adapter reporting H264_VLD must open a 4-slice decoder array");
        assert!(dec.surface_count() >= 4);
        assert!(!dec.adapter().is_empty());
        assert_ne!(dec.adapter(), "Direct3D 11 device");
    } else {
        match opened {
            Ok(_) => panic!("a host without the decoder opens no session"),
            Err(reason) => assert!(!reason.is_empty()),
        }
    }
}

#[test]
fn a_surface_becomes_the_planes_the_product_uses() {
    let width = 8usize;
    let height = 4usize;
    let stride = 16usize;
    let mut surface = vec![0u8; stride * height + stride * height / 2];
    for row in 0..height {
        for column in 0..width {
            surface[row * stride + column] = (row * 20 + column) as u8;
        }
    }
    for row in 0..height / 2 {
        for column in 0..width {
            surface[stride * height + row * stride + column] = (90 + column) as u8;
        }
    }
    let planes = d3d11va::planar_from_nv12(
        &surface,
        stride,
        height as u32,
        CropRect {
            left: 0,
            top: 0,
            width: width as u32,
            height: height as u32,
        },
    )
    .expect("planar planes");
    match planes {
        Planes::Eight { y, u, v } => {
            assert_eq!(y.len(), width * height);
            assert_eq!(u.len(), width * height / 4);
            assert_eq!(v.len(), width * height / 4);
            assert_eq!(y[width], 20);
            assert_eq!(u[0], 90);
            assert_eq!(v[0], 91);
        }
        other => panic!("unexpected planes: {other:?}"),
    }
}

#[test]
fn a_cropped_surface_keeps_coded_height_chroma_base_and_bounds() {
    let stride = 16usize;
    let coded_h = 8usize;
    let mut surface = vec![0u8; stride * coded_h + stride * coded_h / 2];
    for row in 0..coded_h {
        for column in 0..stride {
            surface[row * stride + column] = (row * 30 + column) as u8;
        }
    }
    let chroma_base = stride * coded_h;
    for crow in 0..coded_h / 2 {
        for pair in 0..stride / 2 {
            surface[chroma_base + crow * stride + pair * 2] = (120 + crow * 8 + pair) as u8;
            surface[chroma_base + crow * stride + pair * 2 + 1] = (180 + crow * 8 + pair) as u8;
        }
    }
    let planes = d3d11va::planar_from_nv12(
        &surface,
        stride,
        coded_h as u32,
        CropRect {
            left: 4,
            top: 2,
            width: 8,
            height: 4,
        },
    )
    .expect("planar planes");
    match planes {
        Planes::Eight { y, u, v } => {
            assert_eq!(y.len(), 32);
            assert_eq!(u.len(), 8);
            assert_eq!(v.len(), 8);
            assert_eq!(y[0], 2 * 30 + 4);
            assert_eq!(y[8], 3 * 30 + 4);
            assert_eq!(u[0], 120 + 8 + 2);
            assert_eq!(v[0], 180 + 8 + 2);
            assert_eq!(u[4], 120 + 16 + 2);
            assert_eq!(v[4], 180 + 16 + 2);
        }
        other => panic!("unexpected planes: {other:?}"),
    }
}

#[test]
fn a_surface_that_is_too_short_is_refused() {
    assert!(d3d11va::planar_from_nv12(
        &[0u8; 4],
        16,
        4,
        CropRect {
            left: 0,
            top: 0,
            width: 8,
            height: 4,
        }
    )
    .is_err());
}

#[test]
fn the_decoder_needs_the_compressed_data_of_a_picture() {
    let caps = d3d11va::probe();
    if !caps.available {
        return;
    }
    let Ok(mut decoder) = d3d11va::Decoder::open(&request(VideoCodec::H264, BitDepth::Eight)) else {
        return;
    };
    assert!(decoder.decode(0, &[]).is_err());
    assert!(decoder
        .decode(0, &[DecoderBuffer::new(BufferKind::PictureParameters, &[0u8; 8])])
        .is_err());
    assert!(decoder
        .decode(0, &[DecoderBuffer::new(BufferKind::Bitstream, &[])])
        .is_err());
}

#[test]
fn live_hardware_decode_matches_software_on_ipb_gop_and_records_telemetry() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap();
    hw_decode::set_session_accelerator(Some("auto"));

    let caps = d3d11va::probe();
    if !caps.available
        || !caps
            .profiles
            .iter()
            .any(|p| p.carries(VideoCodec::H264, BitDepth::Eight))
    {
        hw_decode::set_session_accelerator(None);
        return;
    }

    let (w, h) = (320usize, 180usize); // Non-mod-16 height (192 -> 180) + CABAC High + B-frames
    let mut cfg = H264EncoderConfig::new(w, h, 30, 1500);
    cfg.use_cabac = true;
    cfg.b_frames = 2;
    cfg.max_ref_frames = 2;
    cfg.keyframe_interval = 8;
    let mut enc = RealH264Encoder::with_config(cfg);
    let avcc = enc.avcc_record();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);

    let dir = std::env::temp_dir().join(format!(
        "dl-hw-decode-ipb-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let mp4_path = dir.join("ipb_gop.mp4");
    let mut writer = Mp4Writer::create(
        &mp4_path,
        w as u32,
        h as u32,
        30,
        &MediaTags::default(),
        &[],
    )
    .expect("mp4 writer");
    writer.set_video_config(avcc);

    let frame_count = 10usize;
    for idx in 0..frame_count {
        let (y, u, v) = synthetic_yuv_frame(w, h, idx);
        for (pkt, _) in enc.encode_picture(&topology, &y, &u, &v, idx as u64, idx == 0) {
            writer
                .write_video_sample_at(&pkt.avcc_sample, pkt.keyframe, pkt.composition_offset_frames)
                .expect("write sample");
        }
    }
    for (pkt, _) in enc.flush_pictures(&topology) {
        writer
            .write_video_sample_at(&pkt.avcc_sample, pkt.keyframe, pkt.composition_offset_frames)
            .expect("flush sample");
    }
    writer.finish().expect("finish mp4");

    let hw_track = video_track::decode_video(&mp4_path).expect("hardware MP4 decode");
    let receipt = hw_decode::execution_telemetry()
        .last
        .expect("measured execution receipt recorded");
    assert_eq!(receipt.actual_decoder, "hardware");
    assert_eq!(receipt.planned_decoder, "hardware");
    assert!(!receipt.adapter.is_empty());
    assert_ne!(receipt.adapter, "Direct3D 11 device");
    assert_eq!(receipt.frames_decoded, frame_count as u64);
    assert!(receipt.bytes_read_back > 0);
    assert!(receipt.surface_pool_bytes > 0);
    assert!(receipt.fallback_reason.is_none());

    let sw_track = analysis::decode_video_software(&mp4_path).expect("software MP4 decode");
    assert_eq!(hw_track.width, w);
    assert_eq!(hw_track.height, h);
    assert_eq!(hw_track.frames.len(), sw_track.frames.len());
    assert_eq!(hw_track.frames.len(), frame_count);

    for (idx, (hw_f, sw_f)) in hw_track
        .frames
        .iter()
        .zip(sw_track.frames.iter())
        .enumerate()
    {
        let y_psnr = compute_psnr_db(&hw_f.y, &sw_f.y);
        let u_psnr = compute_psnr_db(&hw_f.u, &sw_f.u);
        let v_psnr = compute_psnr_db(&hw_f.v, &sw_f.v);
        assert!(
            y_psnr >= 45.0 && u_psnr >= 45.0 && v_psnr >= 45.0,
            "I+P+B frame {idx} parity mismatch: Y={y_psnr:.2}dB U={u_psnr:.2}dB V={v_psnr:.2}dB"
        );
    }

    // Verify `--accelerator cpu` routes the exact same MP4 to software.
    hw_decode::set_session_accelerator(Some("cpu"));
    let cpu_track = video_track::decode_video(&mp4_path).expect("cpu MP4 decode");
    let cpu_receipt = hw_decode::execution_telemetry()
        .last
        .expect("cpu receipt recorded");
    assert_eq!(cpu_receipt.actual_decoder, "software");
    assert_eq!(cpu_receipt.planned_decoder, "software");
    assert_eq!(cpu_track.frames.len(), frame_count);

    let _ = std::fs::remove_dir_all(&dir);
    hw_decode::set_session_accelerator(None);
}

#[test]
fn live_hardware_decode_matches_software_on_1080p_cropped_multi_slice_frames() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap();
    hw_decode::set_session_accelerator(Some("auto"));

    let caps = d3d11va::probe();
    if !caps.available
        || !caps
            .profiles
            .iter()
            .any(|p| p.carries(VideoCodec::H264, BitDepth::Eight))
    {
        hw_decode::set_session_accelerator(None);
        return;
    }

    // 1920x1080 has coded_height = 1088 cropped to 1080 AND emits multi-slice
    // High-profile CABAC pictures on multi-core hosts, exercising both the
    // NV12 coded_height chroma base and 10-byte DXVA_Slice_H264_Short alignment.
    let (w, h) = (1920usize, 1080usize);
    let mut cfg = H264EncoderConfig::new(w, h, 30, 8000);
    cfg.use_cabac = true;
    cfg.b_frames = 0;
    cfg.max_ref_frames = 2;
    let mut enc = RealH264Encoder::with_config(cfg);
    let avcc = enc.avcc_record();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);

    let mut hw = HardwareH264::from_avcc(&avcc).expect("hw decoder");
    let mut sw = BaselineH264Decoder::from_avcc(&avcc).expect("sw decoder");

    for idx in 0..3usize {
        let (y, u, v) = synthetic_yuv_frame(w, h, idx);
        let (pkt, _) = enc.encode_yuv420p(&topology, &y, &u, &v, idx as u64, idx == 0);
        let hw_pic = hw
            .decode_avcc_sample(&pkt.avcc_sample)
            .expect("hw 1080p decode")
            .expect("hw frame");
        let sw_pic = sw
            .decode_avcc_sample(&pkt.avcc_sample)
            .expect("sw 1080p decode");
        assert_eq!((hw_pic.width, hw_pic.height), (w, h));
        let y_psnr = compute_psnr_db(&hw_pic.y, &sw_pic.y);
        let u_psnr = compute_psnr_db(&hw_pic.u, &sw_pic.u);
        let v_psnr = compute_psnr_db(&hw_pic.v, &sw_pic.v);
        assert!(
            y_psnr >= 45.0 && u_psnr >= 45.0 && v_psnr >= 45.0,
            "1080p frame {idx} parity mismatch: Y={y_psnr:.2}dB U={u_psnr:.2}dB V={v_psnr:.2}dB"
        );
    }

    hw_decode::set_session_accelerator(None);
}

#[test]
fn live_hardware_decode_handles_mid_stream_sps_resolution_change() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap();
    hw_decode::set_session_accelerator(Some("auto"));

    let caps = d3d11va::probe();
    if !caps.available
        || !caps
            .profiles
            .iter()
            .any(|p| p.carries(VideoCodec::H264, BitDepth::Eight))
    {
        hw_decode::set_session_accelerator(None);
        return;
    }

    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc1 = RealH264Encoder::new(128, 72, 30, 800);
    let (y1, u1, v1) = synthetic_yuv_frame(128, 72, 0);
    let (pkt1, _) = enc1.encode_yuv420p(&topology, &y1, &u1, &v1, 0, true);

    let mut enc2 = RealH264Encoder::new(256, 144, 30, 1200);
    let (y2, u2, v2) = synthetic_yuv_frame(256, 144, 1);
    let (pkt2, _) = enc2.encode_yuv420p(&topology, &y2, &u2, &v2, 1, true);

    // Prepend SPS + PPS NALs to pkt2 (avc3 mid-stream parameter set change).
    let avcc2 = enc2.avcc_record();
    let sps2_len = u16::from_be_bytes([avcc2[6], avcc2[7]]) as usize;
    let sps2 = &avcc2[8..8 + sps2_len];
    let pps2_pos = 8 + sps2_len + 1;
    let pps2_len = u16::from_be_bytes([avcc2[pps2_pos], avcc2[pps2_pos + 1]]) as usize;
    let pps2 = &avcc2[pps2_pos + 2..pps2_pos + 2 + pps2_len];
    let mut sample2 = Vec::new();
    sample2.extend_from_slice(&(sps2.len() as u32).to_be_bytes());
    sample2.extend_from_slice(sps2);
    sample2.extend_from_slice(&(pps2.len() as u32).to_be_bytes());
    sample2.extend_from_slice(pps2);
    sample2.extend_from_slice(&pkt2.avcc_sample);

    let mut hw = HardwareH264::from_avcc(&enc1.avcc_record()).expect("hw decoder");
    let pic1 = hw
        .decode_avcc_sample(&pkt1.avcc_sample)
        .expect("decode 128x72")
        .expect("pic1");
    assert_eq!((pic1.width, pic1.height), (128, 72));

    let pic2 = hw
        .decode_avcc_sample(&sample2)
        .expect("reconfigure and decode 256x144")
        .expect("pic2");
    assert_eq!((pic2.width, pic2.height), (256, 144));

    let mut sw2 = BaselineH264Decoder::from_avcc(&avcc2).expect("sw2");
    let sw_pic2 = sw2.decode_avcc_sample(&pkt2.avcc_sample).expect("sw pic2");
    assert!(compute_psnr_db(&pic2.y, &sw_pic2.y) >= 45.0);
    assert!(compute_psnr_db(&pic2.u, &sw_pic2.u) >= 45.0);
    assert!(compute_psnr_db(&pic2.v, &sw_pic2.v) >= 45.0);

    hw_decode::set_session_accelerator(None);
}

#[test]
fn r16_memory_budget_bounds_decoder_surfaces_and_releases_on_drop() {
    let _guard = POLICY_TEST_LOCK.lock().unwrap();
    hw_decode::set_session_accelerator(Some("auto"));

    let caps = d3d11va::probe();
    if !caps.available
        || !caps
            .profiles
            .iter()
            .any(|p| p.carries(VideoCodec::H264, BitDepth::Eight))
    {
        hw_decode::set_session_accelerator(None);
        return;
    }

    let previous_budget = memory_budget::shared_config();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::new(128, 64, 30, 800);
    let (y, u, v) = synthetic_yuv_frame(128, 64, 0);
    let (pkt, _) = enc.encode_yuv420p(&topology, &y, &u, &v, 0, true);

    // Tight Standard ceiling smaller than the surface pool must reject cleanly.
    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Bytes(1024),
        reserve: None,
    });
    let mut hw_tight = HardwareH264::from_avcc(&enc.avcc_record()).expect("from_avcc");
    let err = hw_tight
        .decode_avcc_sample(&pkt.avcc_sample)
        .expect_err("tight Standard memory budget must refuse surface allocation");
    assert!(
        err.contains("memory budget"),
        "expected budget refusal reason, got: {err}"
    );
    assert!(!hw_tight.is_open());

    // Switching to YOLO lifts software memory caps even with a small configured ceiling.
    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Yolo,
        ceiling: Ceiling::Bytes(1024),
        reserve: None,
    });
    {
        let mut hw_yolo = HardwareH264::from_avcc(&enc.avcc_record()).expect("from_avcc");
        let pic = hw_yolo
            .decode_avcc_sample(&pkt.avcc_sample)
            .expect("YOLO mode lifts budget cap")
            .expect("decoded picture");
        assert_eq!((pic.width, pic.height), (128, 64));
        let status = memory_budget::shared_status();
        assert!(
            status
                .modules
                .iter()
                .any(|m| m.name.starts_with("hw_video_decode:h264:")),
            "active hardware decoder session must be accounted in memory_budget ledger"
        );
    }
    // Dropping HardwareH264 must release its ledger reservation cleanly.
    let after_drop = memory_budget::shared_status();
    assert!(
        !after_drop
            .modules
            .iter()
            .any(|m| m.name.starts_with("hw_video_decode:h264:")),
        "dropped hardware decoder must unload its reservation from memory_budget ledger"
    );

    memory_budget::apply_shared_config(previous_budget);
    hw_decode::set_session_accelerator(None);
}
