//! Decoding the picture track of a file with measured hardware-first routing.
//!
//! When the active accelerator policy enables GPU hardware video decoding and
//! a compatible host adapter supports the stream (H.264 8-bit, HEVC 8/10-bit,
//! or AV1 8/10-bit), the operating system's hardware decoder executes and
//! records a measured execution receipt. Whenever hardware is disabled
//! (`--accelerator cpu`), over the active R16 live OS video-memory budget, or
//! declines a stream, the product's own multicore CPU decoder runs and the
//! exact fallback reason and measured execution telemetry are preserved.
//!
//! Consumer callback errors are strictly isolated from hardware decoder errors
//! and always propagate unchanged without triggering a software fallback.

use std::path::Path;
use std::time::Instant;

use disc_os_ffi::video_decode::{BitDepth, PlanarFrame, SurfaceFootprint, VideoCodec};

use super::analysis::{self, VideoTrack};
use super::av1_cpu::Av1SoftwareDecoder;
use super::h264::{DecodedYuvFrame, H264FieldOrder};
use super::hw_decode::{
    self, DecodeExecutionReceipt, DecoderChoice, HardwareAv1, HardwareH264, HardwareHevc,
};
use super::mp4;

type R<T> = Result<T, String>;

/// Strict distinction between a hardware decode failure (eligible for truthful
/// CPU software fallback) and a downstream consumer error (which must
/// propagate unchanged without retry or frame skipping).
enum StreamError {
    Hardware(String),
    Consumer {
        error: String,
        stats: HardwareRunStats,
    },
}

#[derive(Clone, Debug, Default)]
struct HardwareRunStats {
    adapter: String,
    adapter_luid: String,
    frames_decoded: u64,
    bytes_read_back: u64,
    host_transfers: u64,
    surface_pool_bytes: u64,
    footprint: SurfaceFootprint,
    unified_memory: bool,
}

impl HardwareRunStats {
    fn into_receipt(self, codec: VideoCodec, started: Instant) -> DecodeExecutionReceipt {
        DecodeExecutionReceipt {
            codec: codec.label().to_owned(),
            planned_decoder: "hardware".to_owned(),
            actual_decoder: "hardware".to_owned(),
            adapter: self.adapter,
            adapter_luid: self.adapter_luid,
            frames_decoded: self.frames_decoded,
            bytes_read_back: self.bytes_read_back,
            host_transfers: self.host_transfers,
            transfer_mode: "staging_readback".to_owned(),
            surface_pool_bytes: self.surface_pool_bytes,
            measured_residency_bytes: self.footprint.measured_os_residency_delta_bytes,
            process_video_memory_usage_bytes: self.footprint.process_video_memory_usage_bytes,
            os_video_memory_budget_bytes: self.footprint.os_video_memory_budget_bytes,
            unified_memory: self.unified_memory,
            elapsed_ms: elapsed_ms(started),
            fallback_reason: None,
        }
    }
}

fn elapsed_ms(started: Instant) -> f64 {
    (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0
}

fn software_receipt(
    codec: VideoCodec,
    planned_decoder: &str,
    frames_decoded: u64,
    started: Instant,
    fallback_reason: Option<String>,
) -> DecodeExecutionReceipt {
    DecodeExecutionReceipt {
        codec: codec.label().to_owned(),
        planned_decoder: planned_decoder.to_owned(),
        actual_decoder: "software".to_owned(),
        adapter: String::new(),
        adapter_luid: String::new(),
        frames_decoded,
        bytes_read_back: 0,
        host_transfers: 0,
        transfer_mode: "cpu_software".to_owned(),
        surface_pool_bytes: 0,
        measured_residency_bytes: 0,
        process_video_memory_usage_bytes: 0,
        os_video_memory_budget_bytes: 0,
        unified_memory: false,
        elapsed_ms: elapsed_ms(started),
        fallback_reason,
    }
}

/// Choose the sync-sample decode entry index for a reordered track when the
/// caller requests output beginning at `requested_start`.
pub(crate) fn reordered_decode_start(video: &mp4::Mp4Track, requested_start: usize) -> usize {
    analysis::reordered_decode_start(video, requested_start)
}

fn track_has_reorder(video: &mp4::Mp4Track) -> bool {
    let mut decode_tick = 0i128;
    let mut prev_display = i128::MIN;
    for index in 0..video.sizes.len() {
        let display =
            decode_tick + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
        if display < prev_display {
            return true;
        }
        prev_display = display;
        let dur = video
            .sample_durations
            .get(index)
            .copied()
            .unwrap_or(video.sample_delta.max(1));
        decode_tick += i128::from(dur.max(1));
    }
    false
}

fn decode_tick_at(video: &mp4::Mp4Track, sample_index: usize) -> i128 {
    let mut tick = 0i128;
    for index in 0..sample_index.min(video.sizes.len()) {
        let dur = video
            .sample_durations
            .get(index)
            .copied()
            .unwrap_or(video.sample_delta.max(1));
        tick += i128::from(dur.max(1));
    }
    tick
}

/// Decoded full-precision planar picture track (8-bit `Planes::Eight` or
/// 10-bit `Planes::Ten`) preserving end-to-end bit depth across hardware and
/// CPU software decoders (R7).
pub struct PlanarVideoTrack {
    pub width: usize,
    pub height: usize,
    pub bit_depth: BitDepth,
    pub frames: Vec<PlanarFrame>,
}

/// Inspect the container configuration record (`hvcC`) to determine whether an
/// HEVC track carries 8-bit Main or 10-bit Main 10 pictures.
pub(crate) fn detect_hevc_bit_depth(video: &mp4::Mp4Track) -> BitDepth {
    if let Ok(cfg) = crate::hevc_av1::parse_hvcc(&video.avcc_record) {
        if cfg.bit_depth_luma >= 10 {
            return BitDepth::Ten;
        }
        for arr in &cfg.arrays {
            for nal in &arr.units {
                if let Ok(hdr) = crate::hevc_av1::parse_nal_header(nal) {
                    if hdr.unit_type == crate::hevc_av1::SEQUENCE_PARAMETER_SET && nal.len() > 2 {
                        let rbsp = crate::hevc_av1::remove_emulation_prevention(&nal[2..]);
                        if let Ok(sps) = crate::hevc_root::hevc::syntax::parse_sps_any_depth(&rbsp) {
                            if sps.bit_depth_luma_minus8 >= 2 {
                                return BitDepth::Ten;
                            }
                        }
                    }
                }
            }
        }
    }
    BitDepth::Eight
}

/// Inspect the container configuration record (`av1C`) to determine whether an
/// AV1 track carries 8-bit or 10-bit pictures.
pub(crate) fn detect_av1_bit_depth(video: &mp4::Mp4Track) -> BitDepth {
    if let Ok(cfg) = crate::hevc_av1::parse_av1c(&video.avcc_record) {
        if cfg.bit_depth >= 10 {
            return BitDepth::Ten;
        }
    }
    BitDepth::Eight
}

fn detect_track_bit_depth(video: &mp4::Mp4Track, codec: VideoCodec) -> BitDepth {
    match codec {
        VideoCodec::H264 => BitDepth::Eight,
        VideoCodec::Hevc => detect_hevc_bit_depth(video),
        VideoCodec::Av1 => detect_av1_bit_depth(video),
    }
}

/// Decode the picture track of an MP4 file (H.264, HEVC 8/10-bit, or AV1
/// 8/10-bit) into full-precision planar frames (`Planes::Eight` or `Planes::Ten`).
pub fn decode_video_planar(path: &Path) -> R<PlanarVideoTrack> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The file has no picture track")?;
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut frames = Vec::with_capacity(video.sizes.len());
    stream_ordered_video_planar_from(&mut file, video, 0, |_, frame| {
        frames.push(frame);
        Ok(true)
    })?;
    let (width, height, bit_depth) = frames.first().map_or(
        (video.width as usize, video.height as usize, BitDepth::Eight),
        |f| {
            let bd = match f.planes {
                disc_os_ffi::video_decode::Planes::Ten { .. } => BitDepth::Ten,
                disc_os_ffi::video_decode::Planes::Eight { .. } => BitDepth::Eight,
            };
            (f.width as usize, f.height as usize, bd)
        },
    );
    Ok(PlanarVideoTrack {
        width,
        height,
        bit_depth,
        frames,
    })
}

/// Stream full-precision 8-bit or 10-bit planar frames from an H.264, HEVC,
/// or AV1 MP4 track in display order.
pub fn stream_ordered_video_planar_from(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    mut on_frame: impl FnMut(usize, PlanarFrame) -> R<bool>,
) -> R<()> {
    stream_ordered_video_frames_from(file, video, start, |idx, yuv| {
        on_frame(idx, yuv.to_planar_frame())
    })
}

/// Decode the picture track of an MP4 file (H.264, HEVC, or AV1) in display order.
pub fn decode_video(path: &Path) -> R<VideoTrack> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The file has no picture track")?;
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut frames = Vec::with_capacity(video.sizes.len());
    stream_ordered_video_frames_from(&mut file, video, 0, |_, frame| {
        frames.push(frame);
        Ok(true)
    })?;
    let (width, height) = frames
        .first()
        .map_or((video.width as usize, video.height as usize), |f| {
            (f.width, f.height)
        });
    Ok(VideoTrack {
        width,
        height,
        frames,
    })
}

/// Stream ordered video frames (`avc1`/`avc3`, `hvc1`/`hev1`, `av01`) using
/// the active platform hardware-first pipeline:
/// - On Windows: D3D11VA hardware decode (`hw_decode`) with CPU fallback.
/// - On non-Windows (Linux): Vulkan Video (`hardware_decode`) via
///   `analysis::stream_ordered_video_frames` for H.264/AV1 when hardware is
///   not disabled by the active accelerator policy, and `video_track` for HEVC
///   or explicit CPU policy.
pub fn stream_ordered_platform_video_frames(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    #[cfg(windows)]
    {
        stream_ordered_video_frames_from(file, video, 0, on_frame)
    }
    #[cfg(not(windows))]
    {
        if matches!(video.codec.as_str(), "avc1" | "avc3" | "av01")
            && hw_decode::disabled_reason().is_none()
        {
            analysis::stream_ordered_video_frames(file, video, on_frame)
        } else {
            stream_ordered_video_frames_from(file, video, 0, on_frame)
        }
    }
}

/// Stream the pictures of an H.264, HEVC, or AV1 MP4 track starting from
/// `start` in display order, preferring hardware decode when enabled by policy
/// and falling back truthfully to CPU software.
pub fn stream_ordered_video_frames_from(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    match video.codec.as_str() {
        "avc1" | "avc3" => stream_ordered_avc_frames_from(file, video, start, on_frame),
        "hvc1" | "hev1" => stream_ordered_hevc_frames_from(file, video, start, on_frame),
        "av01" => stream_ordered_av1_frames_from(file, video, start, on_frame),
        other => Err(format!("Unsupported MP4 video codec {other:?}")),
    }
}

/// Stream the H.264 pictures of an MP4 track in display order, preferring the
/// hardware decoder when enabled by policy and falling back truthfully to CPU.
pub fn stream_ordered_avc_frames(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    stream_ordered_avc_frames_from(file, video, 0, on_frame)
}

/// Stream the H.264 pictures of an MP4 track starting from `start` in display
/// order, preferring hardware decode when enabled by policy and preserving
/// exact fallback diagnostics and measured execution receipts.
///
/// Consumer errors returned by `on_frame` are never treated as hardware decode
/// failures and propagate unchanged.
pub fn stream_ordered_avc_frames_from(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    mut on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    if !matches!(video.codec.as_str(), "avc1" | "avc3") {
        return Err("The file does not hold H.264 video".into());
    }
    let plan = hw_decode::plan(VideoCodec::H264, BitDepth::Eight);
    if plan.choice == DecoderChoice::Hardware {
        let started = Instant::now();
        let mut emitted_by_hw = 0usize;
        match stream_ordered_hardware_avc_frames_from(file, video, start, |idx, frame| {
            let keep_going = on_frame(idx, frame)?;
            emitted_by_hw += 1;
            Ok(keep_going)
        }) {
            Ok(hw_stats) => {
                hw_decode::record_execution(hw_stats.into_receipt(VideoCodec::H264, started));
                return Ok(());
            }
            Err(StreamError::Consumer { error, stats }) => {
                hw_decode::record_execution(stats.into_receipt(VideoCodec::H264, started));
                return Err(error);
            }
            Err(StreamError::Hardware(hw_err)) => {
                // Fall back truthfully to the product's own software decoder,
                // skipping only frames already accepted by `on_frame`.
                let sw_started = Instant::now();
                let mut sw_seen = 0usize;
                let mut sw_frames = 0u64;
                let sw_res = analysis::stream_ordered_avc_frames_from_software(
                    file,
                    video,
                    start,
                    |idx, frame| {
                        sw_seen += 1;
                        if sw_seen <= emitted_by_hw {
                            return Ok(true);
                        }
                        sw_frames += 1;
                        on_frame(idx, frame)
                    },
                );
                hw_decode::record_execution(software_receipt(
                    VideoCodec::H264,
                    "hardware",
                    sw_frames.max(emitted_by_hw as u64),
                    sw_started,
                    Some(hw_err),
                ));
                return sw_res;
            }
        }
    }

    let started = Instant::now();
    let mut sw_frames = 0u64;
    let sw_res =
        analysis::stream_ordered_avc_frames_from_software(file, video, start, |idx, frame| {
            sw_frames += 1;
            on_frame(idx, frame)
        });
    hw_decode::record_execution(software_receipt(
        VideoCodec::H264,
        "software",
        sw_frames,
        started,
        None,
    ));
    sw_res
}

/// Stream the HEVC (`hvc1` / `hev1`) pictures of an MP4 track in display order,
/// preferring hardware decode when enabled by policy and falling back truthfully
/// to the pure-Rust HEVC software decoder.
pub fn stream_ordered_hevc_frames_from(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    mut on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    if !matches!(video.codec.as_str(), "hvc1" | "hev1") {
        return Err("The file does not hold HEVC video".into());
    }
    let bit_depth = detect_hevc_bit_depth(video);
    let plan = hw_decode::plan(VideoCodec::Hevc, bit_depth);
    if plan.choice == DecoderChoice::Hardware {
        let started = Instant::now();
        let mut emitted_by_hw = 0usize;
        match stream_ordered_hardware_hevc_frames_from(file, video, start, |idx, frame| {
            let keep_going = on_frame(idx, frame)?;
            emitted_by_hw += 1;
            Ok(keep_going)
        }) {
            Ok(hw_stats) => {
                hw_decode::record_execution(hw_stats.into_receipt(VideoCodec::Hevc, started));
                return Ok(());
            }
            Err(StreamError::Consumer { error, stats }) => {
                hw_decode::record_execution(stats.into_receipt(VideoCodec::Hevc, started));
                return Err(error);
            }
            Err(StreamError::Hardware(hw_err)) => {
                let sw_started = Instant::now();
                let mut sw_seen = 0usize;
                let mut sw_frames = 0u64;
                let sw_res =
                    stream_ordered_hevc_frames_from_software(file, video, start, |idx, frame| {
                        sw_seen += 1;
                        if sw_seen <= emitted_by_hw {
                            return Ok(true);
                        }
                        sw_frames += 1;
                        on_frame(idx, frame)
                    });
                hw_decode::record_execution(software_receipt(
                    VideoCodec::Hevc,
                    "hardware",
                    sw_frames.max(emitted_by_hw as u64),
                    sw_started,
                    Some(hw_err),
                ));
                return sw_res;
            }
        }
    }

    let started = Instant::now();
    let mut sw_frames = 0u64;
    let sw_res = stream_ordered_hevc_frames_from_software(file, video, start, |idx, frame| {
        sw_frames += 1;
        on_frame(idx, frame)
    });
    hw_decode::record_execution(software_receipt(
        VideoCodec::Hevc,
        "software",
        sw_frames,
        started,
        None,
    ));
    sw_res
}

fn infer_chroma_format(width: usize, height: usize, chroma_len: usize) -> super::h264::YuvChromaFormat {
    use super::h264::YuvChromaFormat;
    if chroma_len == 0 {
        YuvChromaFormat::Monochrome400
    } else if chroma_len == width.saturating_mul(height) {
        YuvChromaFormat::Yuv444
    } else if chroma_len == width.div_ceil(2).saturating_mul(height) {
        YuvChromaFormat::Yuv422
    } else {
        YuvChromaFormat::Yuv420
    }
}

fn hevc_frame_to_decoded_yuv(
    frame: crate::hevc_root::hevc::dec::DecodedHevcFrame,
) -> DecodedYuvFrame {
    if frame.bit_depth_luma >= 10 {
        if let (Some(y16), Some(u16), Some(v16)) = (frame.y16, frame.u16, frame.v16) {
            let chroma_format = infer_chroma_format(frame.width, frame.height, u16.len());
            if frame.bit_depth_luma == 10 && chroma_format == super::h264::YuvChromaFormat::Yuv420 {
                return DecodedYuvFrame::from_ten_bit(
                    frame.width,
                    frame.height,
                    y16,
                    u16,
                    v16,
                    H264FieldOrder::Progressive,
                );
            }
            return DecodedYuvFrame {
                width: frame.width,
                height: frame.height,
                bit_depth: frame.bit_depth_luma,
                chroma_format,
                y: frame.y,
                u: frame.u,
                v: frame.v,
                y16: y16.clone(),
                u16_plane: u16.clone(),
                v16_plane: v16.clone(),
                field_order: H264FieldOrder::Progressive,
                high_bit_depth: Some(super::h264::HighBitDepthPlanes {
                    bit_depth: frame.bit_depth_luma,
                    y: y16,
                    u: u16,
                    v: v16,
                }),
            };
        }
    }
    let chroma_format = infer_chroma_format(frame.width, frame.height, frame.u.len());
    DecodedYuvFrame {
        width: frame.width,
        height: frame.height,
        bit_depth: 8,
        chroma_format,
        y: frame.y,
        u: frame.u,
        v: frame.v,
        y16: Vec::new(),
        u16_plane: Vec::new(),
        v16_plane: Vec::new(),
        field_order: H264FieldOrder::Progressive,
        high_bit_depth: None,
    }
}

pub(crate) fn stream_ordered_hevc_frames_from_software(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    mut on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    let requested_start = start.min(video.sizes.len());
    if requested_start >= video.sizes.len() {
        return Ok(());
    }
    let decode_start = reordered_decode_start(video, requested_start);
    let mut dec = crate::hevc_root::hevc::dec::HvccStreamDecoder::from_hvcc(&video.avcc_record)?;
    let mut emitted = 0usize;
    let mut skip_before = requested_start.saturating_sub(decode_start);
    let mut stopped = false;
    for index in decode_start..video.sizes.len() {
        let sample = mp4::read_sample(file, video, index)?;
        for frame in dec.push_sample(&sample)? {
            if skip_before > 0 {
                skip_before -= 1;
                continue;
            }
            let out_idx = requested_start + emitted;
            emitted += 1;
            let converted = hevc_frame_to_decoded_yuv(frame);
            if !on_frame(out_idx, converted)? {
                stopped = true;
                break;
            }
        }
        if stopped {
            break;
        }
    }
    if !stopped {
        for frame in dec.flush() {
            if skip_before > 0 {
                skip_before -= 1;
                continue;
            }
            let out_idx = requested_start + emitted;
            emitted += 1;
            let converted = hevc_frame_to_decoded_yuv(frame);
            if !on_frame(out_idx, converted)? {
                break;
            }
        }
    }
    Ok(())
}

/// Stream the AV1 (`av01`) pictures of an MP4 track in display order,
/// preferring hardware decode when supported by an adapter and falling back
/// truthfully to the product's own multicore CPU AV1 decoder whenever
/// hardware is absent, disabled, over budget, or returns a hardware error
/// (R4 / R7).
///
/// Consumer callback errors propagate unchanged without software retry.
pub fn stream_ordered_av1_frames_from(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    if video.codec != "av01" {
        return Err("The file does not hold AV1 video".into());
    }
    let bit_depth = detect_av1_bit_depth(video);
    let plan = hw_decode::plan(VideoCodec::Av1, bit_depth);
    stream_ordered_av1_frames_with_plan(
        file,
        video,
        start,
        plan.choice == DecoderChoice::Hardware,
        stream_ordered_hardware_av1_frames_from,
        on_frame,
    )
}

fn stream_ordered_av1_frames_with_plan<F, H>(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    try_hardware: bool,
    mut run_hardware: H,
    mut on_frame: F,
) -> R<()>
where
    F: FnMut(usize, DecodedYuvFrame) -> R<bool>,
    H: FnMut(
        &mut std::fs::File,
        &mp4::Mp4Track,
        usize,
        &mut dyn FnMut(usize, DecodedYuvFrame) -> R<bool>,
    ) -> Result<HardwareRunStats, StreamError>,
{
    if try_hardware {
        let started = Instant::now();
        let mut emitted_by_hw = 0usize;
        let hw_res = {
            let mut hw_cb = |idx: usize, frame: DecodedYuvFrame| -> R<bool> {
                let keep_going = on_frame(idx, frame)?;
                emitted_by_hw += 1;
                Ok(keep_going)
            };
            run_hardware(file, video, start, &mut hw_cb)
        };
        match hw_res {
            Ok(stats) => {
                hw_decode::record_execution(stats.into_receipt(VideoCodec::Av1, started));
                return Ok(());
            }
            Err(StreamError::Consumer { error, stats }) => {
                hw_decode::record_execution(stats.into_receipt(VideoCodec::Av1, started));
                return Err(error);
            }
            Err(StreamError::Hardware(hw_err)) => {
                let sw_started = Instant::now();
                let mut sw_seen = 0usize;
                let mut sw_frames = 0u64;
                let sw_res =
                    stream_ordered_av1_frames_from_software(file, video, start, |idx, frame| {
                        sw_seen += 1;
                        if sw_seen <= emitted_by_hw {
                            return Ok(true);
                        }
                        sw_frames += 1;
                        on_frame(idx, frame)
                    });
                hw_decode::record_execution(software_receipt(
                    VideoCodec::Av1,
                    "hardware",
                    sw_frames.max(emitted_by_hw as u64),
                    sw_started,
                    Some(hw_err),
                ));
                return sw_res;
            }
        }
    }

    let started = Instant::now();
    let mut sw_frames = 0u64;
    let sw_res = stream_ordered_av1_frames_from_software(file, video, start, |idx, frame| {
        sw_frames += 1;
        on_frame(idx, frame)
    });
    hw_decode::record_execution(software_receipt(
        VideoCodec::Av1,
        "software",
        sw_frames,
        started,
        None,
    ));
    sw_res
}

pub(crate) fn stream_ordered_av1_frames_from_software(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    mut on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    let requested_start = start.min(video.sizes.len());
    if requested_start >= video.sizes.len() {
        return Ok(());
    }
    let decode_start = reordered_decode_start(video, requested_start);
    let mut dec = Av1SoftwareDecoder::from_av1c(&video.avcc_record)?;
    let mut emitted = 0usize;
    let mut skip_before = requested_start.saturating_sub(decode_start);
    for index in decode_start..video.sizes.len() {
        let sample = mp4::read_sample(file, video, index)?;
        let Some(frame) = dec.decode_obu_sample(&sample)? else {
            continue;
        };
        if skip_before > 0 {
            skip_before -= 1;
            continue;
        }
        let out_idx = requested_start + emitted;
        emitted += 1;
        if !on_frame(out_idx, frame)? {
            break;
        }
    }
    Ok(())
}

/// Count every decoded picture of an MP4 file (H.264, HEVC, or AV1), preferring
/// hardware decode when enabled by policy and falling back truthfully to CPU.
pub fn count_decoded_frames(path: &Path) -> R<u64> {
    count_decoded_frames_with_progress(path, None, 0)
}

/// Count every decoded picture of an MP4 file (H.264, HEVC, or AV1), using
/// hardware decode when enabled by policy and falling back truthfully to CPU.
pub fn count_decoded_frames_with_progress(
    path: &Path,
    progress: Option<&Path>,
    duration_us: u64,
) -> R<u64> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The file has no picture track")?;
    let codec = match video.codec.as_str() {
        "avc1" | "avc3" => VideoCodec::H264,
        "hvc1" | "hev1" => VideoCodec::Hevc,
        "av01" => VideoCodec::Av1,
        _ => return Err("The file does not hold H.264, HEVC, or AV1 video".into()),
    };
    let total = video.sizes.len();
    let bit_depth = detect_track_bit_depth(video, codec);
    let plan = hw_decode::plan(codec, bit_depth);
    if plan.choice == DecoderChoice::Hardware {
        let started = Instant::now();
        match count_hardware_frames(path, video, codec, progress, duration_us) {
            Ok((counted, hw_stats)) if counted == total as u64 => {
                hw_decode::record_execution(hw_stats.into_receipt(codec, started));
                return Ok(counted);
            }
            Ok((counted, _)) => {
                let reason = format!(
                    "hardware decoder counted {counted} pictures, expected {total}; verifying in software"
                );
                let sw_started = Instant::now();
                let res = count_decoded_frames_software(path, video, codec, progress, duration_us);
                hw_decode::record_execution(software_receipt(
                    codec,
                    "hardware",
                    res.as_ref().copied().unwrap_or(0),
                    sw_started,
                    Some(reason),
                ));
                return res;
            }
            Err(hw_err) => {
                let sw_started = Instant::now();
                let res = count_decoded_frames_software(path, video, codec, progress, duration_us);
                hw_decode::record_execution(software_receipt(
                    codec,
                    "hardware",
                    res.as_ref().copied().unwrap_or(0),
                    sw_started,
                    Some(hw_err),
                ));
                return res;
            }
        }
    }

    let started = Instant::now();
    let res = count_decoded_frames_software(path, video, codec, progress, duration_us);
    hw_decode::record_execution(software_receipt(
        codec,
        "software",
        res.as_ref().copied().unwrap_or(0),
        started,
        None,
    ));
    res
}

fn count_decoded_frames_software(
    path: &Path,
    video: &mp4::Mp4Track,
    codec: VideoCodec,
    progress: Option<&Path>,
    duration_us: u64,
) -> R<u64> {
    match codec {
        VideoCodec::H264 => {
            analysis::count_decoded_frames_software_with_progress(path, progress, duration_us)
        }
        VideoCodec::Hevc => {
            let mut file =
                std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
            let mut count = 0u64;
            stream_ordered_hevc_frames_from_software(&mut file, video, 0, |_, _| {
                count += 1;
                Ok(true)
            })?;
            Ok(count)
        }
        VideoCodec::Av1 => {
            let mut file =
                std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
            let mut count = 0u64;
            stream_ordered_av1_frames_from_software(&mut file, video, 0, |_, _| {
                count += 1;
                Ok(true)
            })?;
            Ok(count)
        }
    }
}

fn count_hardware_frames(
    path: &Path,
    video: &mp4::Mp4Track,
    codec: VideoCodec,
    progress: Option<&Path>,
    duration_us: u64,
) -> R<(u64, HardwareRunStats)> {
    let total = video.sizes.len();
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut count = 0u64;
    let mut sample = Vec::new();
    match codec {
        VideoCodec::H264 => {
            let mut decoder = HardwareH264::from_avcc(&video.avcc_record)?;
            for index in 0..total {
                mp4::read_sample_into(&mut file, video, index, &mut sample)?;
                if decoder.decode_avcc_sample(&sample)?.is_some() {
                    count += 1;
                }
                write_progress(progress, index, total, count, duration_us);
            }
            Ok((count, h264_stats(&decoder)))
        }
        VideoCodec::Hevc => {
            let mut decoder = HardwareHevc::from_hvcc(&video.avcc_record)?;
            for index in 0..total {
                mp4::read_sample_into(&mut file, video, index, &mut sample)?;
                if decoder.decode_hvcc_sample_planar(&sample)?.is_some() {
                    count += 1;
                }
                write_progress(progress, index, total, count, duration_us);
            }
            Ok((count, hevc_stats(&decoder)))
        }
        VideoCodec::Av1 => {
            let mut decoder = HardwareAv1::from_av1c(&video.avcc_record)?;
            for index in 0..total {
                mp4::read_sample_into(&mut file, video, index, &mut sample)?;
                if decoder.decode_obu_sample_planar(&sample)?.is_some() {
                    count += 1;
                }
                write_progress(progress, index, total, count, duration_us);
            }
            Ok((count, av1_stats(&decoder)))
        }
    }
}

fn write_progress(
    progress: Option<&Path>,
    index: usize,
    total: usize,
    count: u64,
    duration_us: u64,
) {
    if let Some(target) = progress {
        if index % 64 == 63 || index + 1 == total {
            let us = if total > 0 {
                (u128::from(duration_us) * u128::from(count) / u128::from(total as u64)) as u64
            } else {
                0
            };
            let _ = std::fs::write(target, format!("out_time_us={us}\n"));
        }
    }
}

fn h264_stats(decoder: &HardwareH264) -> HardwareRunStats {
    HardwareRunStats {
        adapter: decoder.adapter().to_owned(),
        adapter_luid: decoder.adapter_luid().to_owned(),
        frames_decoded: decoder.frames_decoded(),
        bytes_read_back: decoder.bytes_read_back(),
        host_transfers: decoder.host_transfers(),
        surface_pool_bytes: decoder.surface_pool_bytes(),
        footprint: decoder.surface_footprint(),
        unified_memory: decoder.unified_memory(),
    }
}

fn hevc_stats(decoder: &HardwareHevc) -> HardwareRunStats {
    HardwareRunStats {
        adapter: decoder.adapter().to_owned(),
        adapter_luid: decoder.adapter_luid().to_owned(),
        frames_decoded: decoder.frames_decoded(),
        bytes_read_back: decoder.bytes_read_back(),
        host_transfers: decoder.host_transfers(),
        surface_pool_bytes: decoder.surface_pool_bytes(),
        footprint: decoder.surface_footprint(),
        unified_memory: decoder.unified_memory(),
    }
}

fn av1_stats(decoder: &HardwareAv1) -> HardwareRunStats {
    HardwareRunStats {
        adapter: decoder.adapter().to_owned(),
        adapter_luid: decoder.adapter_luid().to_owned(),
        frames_decoded: decoder.frames_decoded(),
        bytes_read_back: decoder.bytes_read_back(),
        host_transfers: decoder.host_transfers(),
        surface_pool_bytes: decoder.surface_pool_bytes(),
        footprint: decoder.surface_footprint(),
        unified_memory: decoder.unified_memory(),
    }
}

/// Shared hardware display-order streaming loop honoring `start` on both
/// non-reordered and B-frame reordered tracks while strictly isolating
/// consumer errors from hardware decode errors.
fn stream_ordered_with_decoder(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    mut decode_sample: impl FnMut(&[u8]) -> R<Option<DecodedYuvFrame>>,
    mut collect_stats: impl FnMut() -> HardwareRunStats,
    mut on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> Result<HardwareRunStats, StreamError> {
    let requested_start = start.min(video.sizes.len());
    if requested_start >= video.sizes.len() {
        return Ok(collect_stats());
    }
    let has_reorder = track_has_reorder(video);
    if !has_reorder {
        for index in requested_start..video.sizes.len() {
            let sample = mp4::read_sample(file, video, index).map_err(StreamError::Hardware)?;
            let Some(frame) = decode_sample(&sample).map_err(StreamError::Hardware)? else {
                continue;
            };
            match on_frame(index, frame) {
                Ok(true) => {}
                Ok(false) => break,
                Err(error) => {
                    return Err(StreamError::Consumer {
                        error,
                        stats: collect_stats(),
                    });
                }
            }
        }
        return Ok(collect_stats());
    }

    const REORDER_WINDOW: usize = 32;
    let decode_start = reordered_decode_start(video, requested_start);
    let min_display_tick = if requested_start > decode_start {
        decode_tick_at(video, requested_start)
            + i128::from(
                video
                    .composition_offsets
                    .get(requested_start)
                    .copied()
                    .unwrap_or(0),
            )
    } else {
        i128::MIN
    };
    let mut decode_tick = decode_tick_at(video, decode_start);
    let mut window: Vec<(i128, usize, DecodedYuvFrame)> = Vec::with_capacity(REORDER_WINDOW + 1);
    let mut emitted = 0usize;
    let mut stopped = false;

    for index in decode_start..video.sizes.len() {
        let sample = mp4::read_sample(file, video, index).map_err(StreamError::Hardware)?;
        let Some(frame) = decode_sample(&sample).map_err(StreamError::Hardware)? else {
            continue;
        };
        let display =
            decode_tick + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
        let dur = video
            .sample_durations
            .get(index)
            .copied()
            .unwrap_or(video.sample_delta.max(1));
        decode_tick += i128::from(dur.max(1));
        window.push((display, index, frame));
        if window.len() > REORDER_WINDOW {
            let min_pos = window
                .iter()
                .enumerate()
                .min_by_key(|(_, (tick, idx, _))| (*tick, *idx))
                .map(|(pos, _)| pos)
                .unwrap_or(0);
            let (frame_display, _, next_frame) = window.swap_remove(min_pos);
            if frame_display < min_display_tick {
                continue;
            }
            let out_idx = requested_start + emitted;
            match on_frame(out_idx, next_frame) {
                Ok(true) => emitted += 1,
                Ok(false) => {
                    stopped = true;
                    break;
                }
                Err(error) => {
                    return Err(StreamError::Consumer {
                        error,
                        stats: collect_stats(),
                    });
                }
            }
        }
    }
    if !stopped {
        window.sort_by_key(|(tick, idx, _)| (*tick, *idx));
        for (frame_display, _, next_frame) in window {
            if frame_display < min_display_tick {
                continue;
            }
            let out_idx = requested_start + emitted;
            match on_frame(out_idx, next_frame) {
                Ok(true) => emitted += 1,
                Ok(false) => break,
                Err(error) => {
                    return Err(StreamError::Consumer {
                        error,
                        stats: collect_stats(),
                    });
                }
            }
        }
    }
    Ok(collect_stats())
}

fn stream_ordered_hardware_avc_frames_from(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> Result<HardwareRunStats, StreamError> {
    if !matches!(video.codec.as_str(), "avc1" | "avc3") {
        return Err(StreamError::Hardware(
            "The file does not hold H.264 video".into(),
        ));
    }
    let decoder = std::cell::RefCell::new(
        HardwareH264::from_avcc(&video.avcc_record).map_err(StreamError::Hardware)?,
    );
    stream_ordered_with_decoder(
        file,
        video,
        start,
        |sample| decoder.borrow_mut().decode_avcc_sample(sample),
        || h264_stats(&decoder.borrow()),
        on_frame,
    )
}

fn stream_ordered_hardware_hevc_frames_from(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    on_frame: impl FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> Result<HardwareRunStats, StreamError> {
    if !matches!(video.codec.as_str(), "hvc1" | "hev1") {
        return Err(StreamError::Hardware(
            "The file does not hold HEVC video".into(),
        ));
    }
    let decoder = std::cell::RefCell::new(
        HardwareHevc::from_hvcc(&video.avcc_record).map_err(StreamError::Hardware)?,
    );
    stream_ordered_with_decoder(
        file,
        video,
        start,
        |sample| decoder.borrow_mut().decode_hvcc_sample(sample),
        || hevc_stats(&decoder.borrow()),
        on_frame,
    )
}

fn stream_ordered_hardware_av1_frames_from(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    on_frame: &mut dyn FnMut(usize, DecodedYuvFrame) -> R<bool>,
) -> Result<HardwareRunStats, StreamError> {
    if video.codec != "av01" {
        return Err(StreamError::Hardware(
            "The file does not hold AV1 video".into(),
        ));
    }
    let decoder = std::cell::RefCell::new(
        HardwareAv1::from_av1c(&video.avcc_record).map_err(StreamError::Hardware)?,
    );
    stream_ordered_with_decoder(
        file,
        video,
        start,
        |sample| decoder.borrow_mut().decode_obu_sample(sample),
        || av1_stats(&decoder.borrow()),
        |idx, frame| on_frame(idx, frame),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::av1_cpu::Av1SoftwareEncoder;
    use crate::media_pipeline::mp4::Mp4Writer;
    use crate::media_pipeline::types::MediaTags;

    #[test]
    fn the_decoder_is_chosen_from_what_the_host_offers() {
        let plan = hw_decode::plan(VideoCodec::H264, BitDepth::Eight);
        assert!(!plan.reason.is_empty());
    }

    #[test]
    fn av1_hardware_error_falls_back_to_cpu_while_consumer_error_propagates_without_retry() {
        let dir = crate::media_pipeline::scratch_dir("av1-fb", "fallback");
        let path = dir.join("av1_test.mp4");
        let (w, h) = (64usize, 64usize);
        let y0 = vec![140u8; w * h];
        let y1 = vec![200u8; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];

        let mut enc = Av1SoftwareEncoder::new(w, h, 8, 0, 1, 1).expect("av1 enc");
        let (p0, k0) = enc.encode_yuv420p_8bit(&y0, &u, &v, true).expect("p0");
        let (p1, k1) = enc.encode_yuv420p_8bit(&y1, &u, &v, false).expect("p1");
        let mut writer = Mp4Writer::create(&path, w as u32, h as u32, 30, &MediaTags::default(), &[])
            .expect("writer");
        writer.set_video_codec(*b"av01", *b"av1C", enc.av1c_record().to_vec());
        writer.write_video_sample_at(&p0, k0, 0).expect("w0");
        writer.write_video_sample_at(&p1, k1, 0).expect("w1");
        writer.finish().expect("finish");

        let tracks = mp4::read_tracks(&path).expect("tracks");
        let video = tracks.iter().find(|t| t.is_video()).expect("video");

        // 1. Hardware decode error must fall back cleanly to multicore CPU AV1
        //    and deliver all frames with recorded fallback reason.
        let mut f1 = std::fs::File::open(&path).expect("open");
        let mut got = Vec::new();
        stream_ordered_av1_frames_with_plan(
            &mut f1,
            video,
            0,
            true,
            |_file, _track, _start, _cb| Err(StreamError::Hardware("simulated AV1 GPU rejection".into())),
            |_idx, frame| {
                got.push(frame.y[0]);
                Ok(true)
            },
        )
        .expect("AV1 hardware error must fall back to CPU");
        assert_eq!(got, vec![140, 200]);
        let receipt = hw_decode::execution_telemetry().last.expect("receipt");
        assert_eq!(receipt.codec, "av1");
        assert_eq!(receipt.planned_decoder, "hardware");
        assert_eq!(receipt.actual_decoder, "software");
        assert_eq!(
            receipt.fallback_reason.as_deref(),
            Some("simulated AV1 GPU rejection")
        );

        // 2. Consumer callback error must propagate unchanged without CPU retry.
        let mut f2 = std::fs::File::open(&path).expect("open2");
        let mut calls = 0usize;
        let err = stream_ordered_av1_frames_with_plan(
            &mut f2,
            video,
            0,
            true,
            |_file, _track, _start, cb| {
                let dummy = DecodedYuvFrame::from_8bit_420(
                    w,
                    h,
                    y0.clone(),
                    u.clone(),
                    v.clone(),
                    H264FieldOrder::Progressive,
                );
                match cb(0, dummy) {
                    Ok(_) => Ok(HardwareRunStats::default()),
                    Err(error) => Err(StreamError::Consumer {
                        error,
                        stats: HardwareRunStats::default(),
                    }),
                }
            },
            |_idx, _frame| {
                calls += 1;
                Err("consumer stopped".into())
            },
        )
        .expect_err("consumer error must propagate");
        assert_eq!(err, "consumer stopped");
        assert_eq!(calls, 1, "consumer error must not trigger CPU software retry");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
