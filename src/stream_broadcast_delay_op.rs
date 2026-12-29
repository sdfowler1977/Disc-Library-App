//! Production runtime, non-blocking delayed packet sink, and operation surface
//! for `stream_broadcast_delay`.
//!
//! Wraps live streaming transports (`RtmpStreamSink`, `SrtStreamSink`,
//! `RistStreamSink`, `WhipStreamSink`) behind a dedicated background release
//! dispatcher driven by [`disc_library::stream_broadcast_delay::BroadcastDelayBuffer`],
//! ensuring that local preview, local recording, and unrelated sources never
//! block while streaming video and synchronized audio are held for the
//! configured broadcast delay.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use disc_library::memory_budget::{
    effective_config, enter_local_config, shared_system_policy, BudgetConfig, BudgetLease,
    ResourceMode, UNBOUNDED_CEILING,
};
use disc_library::preview_media_io::{read_source_frame, FrameSelector};
use disc_library::stream_broadcast_delay::{
    frame_audio_sample_range, live_status_snapshot, redact_endpoint, reset_live_status,
    scheduled_frame_offset_us, slice_audio_pcm_i16, AudioEndBehavior, BroadcastDelayConfig,
    BroadcastDelayStatus, FlushPace, StopBehavior, DEFAULT_CONNECT_TIMEOUT_MS,
};
use disc_os_ffi::h264_annexb::LiveVideoCodec;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::audio_mastering::Soundtrack;
use crate::footage::{probe_precision_header, PrecisionFrame, PrecisionVideoReader};
use crate::media_pipeline::aac::{resample_pcm_i16, AacEncoder, AacPcmStream};
use crate::media_pipeline::color::rgb24_to_yuv420p;
use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
use crate::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
use crate::media_pipeline::types::MediaTags;
use crate::screen_capture::studio::encoder::{Packet, PacketKind, PacketSink};
use crate::screen_capture::studio::recorder::{active_studio_delay_config, DelayedPacketSink};
use crate::screen_capture::studio::stream::{
    Endpoint, RistStreamSink, RtmpAudioMode, RtmpStreamMetadata, RtmpStreamSink, RtmpVideoCodec,
    SrtStreamSink, StreamTracks,
};
use crate::screen_capture::studio::whip::{WhipEncoderFeedback, WhipStreamSink};

pub type R<T> = Result<T, String>;

const STATE_FILE: &str = "stream_broadcast_delay.json";

fn default_connect_timeout_ms() -> u64 {
    DEFAULT_CONNECT_TIMEOUT_MS
}

pub(crate) fn current_delay_config() -> BroadcastDelayConfig {
    active_studio_delay_config()
}

// ---------------------------------------------------------------------------
// Persisted state & transport wrapper for wire-byte reporting
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct BroadcastDelaySettings {
    config: BroadcastDelayConfig,
    fps: u32,
    frame_count: u32,
    pacing_ms: u32,
    #[serde(default)]
    min_pacing_ms: u32,
    #[serde(default = "default_connect_timeout_ms")]
    connect_timeout_ms: u64,
    #[serde(default)]
    audio_end_behavior: AudioEndBehavior,
    video_bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
    keyframe_interval_seconds: u32,
    workers: u32,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct BroadcastDelayHistory {
    // Older state documents stored settings alongside the last result. Keep
    // those values as fallbacks, but never copy a resolved run into them.
    #[serde(flatten)]
    legacy: Option<BroadcastDelaySettings>,
    last_endpoint: Option<String>,
    last_status: BroadcastDelayStatus,
    last_run_summary: Option<Value>,
}

fn state_path() -> PathBuf {
    crate::queue::home().join(STATE_FILE)
}

fn load_history() -> BroadcastDelayHistory {
    let path = state_path();
    fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

pub(crate) fn legacy_defaults() -> R<serde_json::Map<String, Value>> {
    let Some(previous) = load_history().legacy else {
        return Ok(serde_json::Map::new());
    };
    let Value::Object(mut fields) = serde_json::to_value(previous).map_err(|e| e.to_string())? else {
        return Err("Invalid broadcast delay settings".into());
    };
    if let Some(Value::Object(policy)) = fields.remove("config") {
        fields.extend(policy);
    }
    Ok(fields)
}

fn save_history(state: &BroadcastDelayHistory) -> R<()> {
    let path = state_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let body = serde_json::to_string_pretty(state).map_err(|e| e.to_string())?;
    crate::queue::save(&path, &body)
}

// History is descriptive. Settings and stream publication have their own
// required writes, which must succeed before returning a response.
fn with_history_warning(mut response: Value, saved: R<()>) -> Value {
    if let Err(reason) = saved {
        response["history_warning"] =
            json!(format!("Could not save broadcast delay history · {reason}"));
    }
    response
}

enum ConnectedTransport {
    Rtmp(RtmpStreamSink),
    Srt(SrtStreamSink),
    Rist(RistStreamSink),
    Whip(WhipStreamSink),
}

struct MeteredTransportSink {
    transport: ConnectedTransport,
    wire_bytes: Arc<Mutex<u64>>,
    aac_for_srt_or_rist: Option<AacPcmStream>,
    needs_annex_b_video: bool,
    sps_pps: Option<(Vec<u8>, Vec<u8>)>,
}

impl MeteredTransportSink {
    fn update_wire_bytes(&self) {
        let bytes = match &self.transport {
            ConnectedTransport::Rtmp(s) => s.wire_bytes_sent(),
            ConnectedTransport::Srt(s) => s.wire_bytes_sent(),
            ConnectedTransport::Rist(s) => s.wire_bytes_sent(),
            ConnectedTransport::Whip(s) => s.wire_bytes_sent(),
        };
        if let Ok(mut guard) = self.wire_bytes.lock() {
            *guard = bytes;
        }
    }
}

fn length_prefixed_to_annex_b(sample: &[u8], param_sets: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.len() + 64);
    for ps in param_sets {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(ps);
    }
    let mut offset = 0usize;
    while offset + 4 <= sample.len() {
        let len = u32::from_be_bytes([
            sample[offset],
            sample[offset + 1],
            sample[offset + 2],
            sample[offset + 3],
        ]) as usize;
        offset += 4;
        if offset + len > sample.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&sample[offset..offset + len]);
        offset += len;
    }
    if out.is_empty() {
        out.extend_from_slice(sample);
    }
    out
}

impl PacketSink for MeteredTransportSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        let res = match &mut self.transport {
            ConnectedTransport::Rtmp(rtmp) => rtmp.write_packet(packet),
            ConnectedTransport::Whip(whip) => whip.write_packet(packet),
            ConnectedTransport::Srt(srt) => {
                if self.needs_annex_b_video
                    && matches!(packet.kind, PacketKind::KeyFrame | PacketKind::DeltaFrame)
                {
                    let param_sets: Vec<&[u8]> = if packet.kind == PacketKind::KeyFrame {
                        self.sps_pps
                            .as_ref()
                            .map(|(sps, pps)| vec![sps.as_slice(), pps.as_slice()])
                            .unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                    let annex_b = length_prefixed_to_annex_b(&packet.bytes, &param_sets);
                    srt.write_packet(&Packet {
                        kind: packet.kind,
                        pts_ms: packet.pts_ms,
                        bytes: annex_b,
                    })
                } else if packet.kind == PacketKind::Audio {
                    if let Some(ref mut aac) = self.aac_for_srt_or_rist {
                        let samples: Vec<i16> = packet
                            .bytes
                            .chunks_exact(2)
                            .map(|p| i16::from_le_bytes([p[0], p[1]]))
                            .collect();
                        for frame in aac.push(&samples) {
                            srt.write_packet(&Packet {
                                kind: PacketKind::Audio,
                                pts_ms: packet.pts_ms,
                                bytes: frame.data,
                            })?;
                        }
                        Ok(())
                    } else {
                        srt.write_packet(packet)
                    }
                } else {
                    srt.write_packet(packet)
                }
            }
            ConnectedTransport::Rist(rist) => {
                if self.needs_annex_b_video
                    && matches!(packet.kind, PacketKind::KeyFrame | PacketKind::DeltaFrame)
                {
                    let param_sets: Vec<&[u8]> = if packet.kind == PacketKind::KeyFrame {
                        self.sps_pps
                            .as_ref()
                            .map(|(sps, pps)| vec![sps.as_slice(), pps.as_slice()])
                            .unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                    let annex_b = length_prefixed_to_annex_b(&packet.bytes, &param_sets);
                    rist.write_packet(&Packet {
                        kind: packet.kind,
                        pts_ms: packet.pts_ms,
                        bytes: annex_b,
                    })
                } else if packet.kind == PacketKind::Audio {
                    if let Some(ref mut aac) = self.aac_for_srt_or_rist {
                        let samples: Vec<i16> = packet
                            .bytes
                            .chunks_exact(2)
                            .map(|p| i16::from_le_bytes([p[0], p[1]]))
                            .collect();
                        for frame in aac.push(&samples) {
                            rist.write_packet(&Packet {
                                kind: PacketKind::Audio,
                                pts_ms: packet.pts_ms,
                                bytes: frame.data,
                            })?;
                        }
                        Ok(())
                    } else {
                        rist.write_packet(packet)
                    }
                } else {
                    rist.write_packet(packet)
                }
            }
        };
        self.update_wire_bytes();
        res
    }

    fn finish(&mut self) -> R<()> {
        let res = match &mut self.transport {
            ConnectedTransport::Rtmp(s) => s.finish(),
            ConnectedTransport::Srt(s) => s.finish(),
            ConnectedTransport::Rist(s) => s.finish(),
            ConnectedTransport::Whip(s) => s.finish(),
        };
        self.update_wire_bytes();
        res
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust streaming video & photo decoding under R16 BudgetLease
// ---------------------------------------------------------------------------

enum StreamingVideoBackend {
    StillPhoto {
        even_rgb: Vec<u8>,
        even_yuv: (Vec<u8>, Vec<u8>, Vec<u8>),
    },
    VideoReader {
        reader: PrecisionVideoReader,
        source_width: usize,
        source_height: usize,
        source_frame_count: usize,
        clear_cache_after_frame: bool,
    },
}

struct StreamingMediaSource {
    source_kind: &'static str,
    width: usize,
    height: usize,
    fps: u32,
    total_frames: usize,
    audio_48k_stereo_i16: Vec<i16>,
    audio_source_kind: &'static str,
    backend: StreamingVideoBackend,
    decode_lease: BudgetLease,
    _audio_lease: BudgetLease,
    decode_window_frames: usize,
    peak_decode_lease_bytes: u64,
}

fn soundtrack_to_48k_stereo(track: &Soundtrack) -> Vec<i16> {
    if track.samples.is_empty() || track.channels == 0 || track.sample_rate == 0 {
        return Vec::new();
    }
    let frames = track.samples.len() / track.channels;
    let mut stereo = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let l = (track.samples[i * track.channels].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r_idx = if track.channels > 1 { 1 } else { 0 };
        let r =
            (track.samples[i * track.channels + r_idx].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        stereo.push(l);
        stereo.push(r);
    }
    if track.sample_rate != 48_000 {
        resample_pcm_i16(&stereo, 2, track.sample_rate, 48_000)
    } else {
        stereo
    }
}

fn crop_rgb24_even(rgb: &[u8], src_w: usize, src_h: usize) -> (usize, usize, Vec<u8>) {
    let dst_w = (src_w & !1).max(2);
    let dst_h = (src_h & !1).max(2);
    if dst_w == src_w && dst_h == src_h {
        return (dst_w, dst_h, rgb.to_vec());
    }
    let mut out = vec![0u8; dst_w * dst_h * 3];
    for y in 0..dst_h {
        let sy = y.min(src_h.saturating_sub(1));
        for x in 0..dst_w {
            let sx = x.min(src_w.saturating_sub(1));
            let s = (sy * src_w + sx) * 3;
            let d = (y * dst_w + x) * 3;
            out[d..d + 3].copy_from_slice(&rgb[s..s + 3]);
        }
    }
    (dst_w, dst_h, out)
}

fn precision_frame_to_even_rgb24(
    frame: PrecisionFrame,
    src_w: usize,
    src_h: usize,
) -> (usize, usize, Vec<u8>) {
    let rgb = match frame {
        PrecisionFrame::Rgb16(picture) => picture.to_rgb24(),
        PrecisionFrame::Yuv(picture) => picture.to_rgb24(),
    };
    crop_rgb24_even(&rgb, src_w, src_h)
}

fn is_likely_still_photo(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    matches!(
        ext.as_str(),
        "png" | "jpg" | "jpeg" | "bmp" | "tif" | "tiff" | "tga" | "qoi" | "webp" | "ppm" | "pgm" | "pbm" | "pcx" | "dpx"
    )
}

fn active_system_ceiling_opt(yolo: bool) -> Option<u64> {
    if yolo || effective_config().mode.is_yolo() {
        return None;
    }
    let ceiling = shared_system_policy().system_ceiling();
    (ceiling > 0 && ceiling != UNBOUNDED_CEILING).then_some(ceiling)
}

fn load_audio_override(path: &Path, yolo: bool) -> R<(Vec<i16>, BudgetLease)> {
    if !path.is_file() {
        return Err(format!(
            "Audio source '{}' does not exist or is not a readable file",
            path.display()
        ));
    }
    let file_len = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let _preflight = BudgetLease::reserve("stream_broadcast_delay:audio_file", file_len, yolo)?;
    if let Ok(wave) = crate::audio_mastering::read_wave(path) {
        let pcm = soundtrack_to_48k_stereo(&wave);
        if !pcm.is_empty() {
            let bytes = (pcm.len().saturating_mul(std::mem::size_of::<i16>())) as u64;
            let lease = BudgetLease::reserve("stream_broadcast_delay:audio_pcm", bytes, yolo)?;
            return Ok((pcm, lease));
        }
    }
    if let Ok(mut reader) = PrecisionVideoReader::open(path, 2) {
        if reader.header().audio_tracks > 0 {
            let (track, _) = reader.read_audio_track(0, active_system_ceiling_opt(yolo))?;
            let pcm = soundtrack_to_48k_stereo(&track);
            if !pcm.is_empty() {
                let bytes = (pcm.len().saturating_mul(std::mem::size_of::<i16>())) as u64;
                let lease = BudgetLease::reserve("stream_broadcast_delay:audio_pcm", bytes, yolo)?;
                return Ok((pcm, lease));
            }
        }
    }
    if let Ok(clip) = crate::footage::read(path) {
        if let Some(track) = clip.audio.first() {
            let pcm = soundtrack_to_48k_stereo(track);
            if !pcm.is_empty() {
                let bytes = (pcm.len().saturating_mul(std::mem::size_of::<i16>())) as u64;
                let lease = BudgetLease::reserve("stream_broadcast_delay:audio_pcm", bytes, yolo)?;
                return Ok((pcm, lease));
            }
        }
    }
    Err(format!(
        "Could not decode audio track from '{}'",
        path.display()
    ))
}

fn open_still_photo_source(
    source_path: &Path,
    requested_frames: u32,
    yolo: bool,
) -> R<(
    usize,
    usize,
    u32,
    usize,
    StreamingVideoBackend,
    BudgetLease,
    u64,
)> {
    let file_len = fs::metadata(source_path).map(|m| m.len()).unwrap_or(0);
    let _file_lease =
        BudgetLease::reserve("stream_broadcast_delay:photo_file", file_len, yolo)?;
    let frame = read_source_frame(
        source_path,
        &FrameSelector {
            frame: Some(0),
            time_ms: None,
            timecode: None,
        },
        0,
    )
    .map_err(|e| format!("Could not decode photo '{}': {e}", source_path.display()))?;
    let src_w = frame.width as usize;
    let src_h = frame.height as usize;
    if src_w < 2 || src_h < 2 {
        return Err(format!(
            "Photo '{}' dimensions {}x{} must be at least 2x2",
            source_path.display(),
            src_w,
            src_h
        ));
    }
    let rgba = frame.to_rgba8();
    let mut rgb = Vec::with_capacity(src_w * src_h * 3);
    for px in rgba.chunks_exact(4) {
        rgb.extend_from_slice(&[px[0], px[1], px[2]]);
    }
    drop(rgba);
    let (w, h, even_rgb) = crop_rgb24_even(&rgb, src_w, src_h);
    drop(rgb);
    let even_yuv = rgb24_to_yuv420p(&even_rgb, w, h)?;
    let working_bytes = (even_rgb.len()
        + even_yuv.0.len()
        + even_yuv.1.len()
        + even_yuv.2.len()) as u64;
    let lease = BudgetLease::reserve("stream_broadcast_delay:decode_window", working_bytes, yolo)?;
    let total_frames = if requested_frames > 0 {
        requested_frames as usize
    } else {
        12usize
    };
    Ok((
        w,
        h,
        15u32,
        total_frames,
        StreamingVideoBackend::StillPhoto { even_rgb, even_yuv },
        lease,
        working_bytes,
    ))
}

fn plan_decode_window_lease(
    header_w: usize,
    header_h: usize,
    has_alpha: bool,
    supports_streaming: bool,
    source_frame_count: usize,
    total_frames: usize,
    eff_workers: usize,
    yolo: bool,
) -> R<(usize, usize, bool, BudgetLease, u64)> {
    let w = (header_w & !1).max(2);
    let h = (header_h & !1).max(2);
    let rgb_bytes = (w.saturating_mul(h).saturating_mul(3)) as u64;
    let yuv_bytes = (w
        .saturating_mul(h)
        .saturating_add((w / 2).saturating_mul(h / 2).saturating_mul(2))) as u64;
    let per_batch_bytes = rgb_bytes.saturating_add(yuv_bytes);
    let raw_dec_bytes = (header_w
        .saturating_mul(header_h)
        .saturating_mul(if has_alpha { 8 } else { 6 })) as u64;

    // One frame per requested worker, limited by the work left and the live lease.
    let mut candidate_batch = eff_workers.max(1).min(total_frames.max(1));
    let base_reader_frames = if supports_streaming {
        2usize
    } else {
        source_frame_count.max(1)
    };

    loop {
        let reader_bytes = (base_reader_frames as u64).saturating_mul(raw_dec_bytes);
        let needed = reader_bytes.saturating_add((candidate_batch as u64).saturating_mul(per_batch_bytes));
        match BudgetLease::reserve("stream_broadcast_delay:decode_window", needed, yolo) {
            Ok(lease) => {
                return Ok((candidate_batch, 2usize, false, lease, needed));
            }
            Err(_) if candidate_batch > 1 => {
                candidate_batch = (candidate_batch / 2).max(1);
            }
            Err(first_err) => {
                if supports_streaming {
                    // Single-frame streaming fallback: clear reader cache after each frame.
                    let minimal = raw_dec_bytes.saturating_add(per_batch_bytes);
                    let lease =
                        BudgetLease::reserve("stream_broadcast_delay:decode_window", minimal, yolo)?;
                    return Ok((1usize, 2usize, true, lease, minimal));
                }
                return Err(first_err);
            }
        }
    }
}

fn open_media_source(
    source_path: &Path,
    audio_source_path: Option<&Path>,
    requested_fps: u32,
    requested_frames: u32,
    eff_workers: usize,
    yolo: bool,
) -> R<StreamingMediaSource> {
    let _yolo_guard = yolo.then(|| enter_local_config(BudgetConfig::new(ResourceMode::Yolo)));
    if !source_path.is_file() {
        return Err(format!(
            "Media source '{}' does not exist or is not a readable file",
            source_path.display()
        ));
    }

    let (
        source_kind,
        width,
        height,
        default_fps,
        total_frames,
        backend,
        mut decode_lease,
        decode_window_frames,
        mut peak_decode_lease_bytes,
        mut audio_pcm,
        mut audio_kind,
        mut audio_lease,
    ) = if is_likely_still_photo(source_path) {
        let (w, h, fps, count, backend, lease, working_bytes) =
            open_still_photo_source(source_path, requested_frames, yolo)?;
        (
            "photo",
            w,
            h,
            fps,
            count,
            backend,
            lease,
            1usize,
            working_bytes,
            Vec::new(),
            "digital_silence",
            BudgetLease::empty(),
        )
    } else {
        match probe_precision_header(source_path) {
            Ok(header) => {
                if header.frame_count == 0 {
                    return Err(format!(
                        "Video source '{}' contains no decodable video frames",
                        source_path.display()
                    ));
                }
                if header.width < 2 || header.height < 2 {
                    return Err(format!(
                        "Video source '{}' has invalid dimensions {}x{}",
                        source_path.display(),
                        header.width,
                        header.height
                    ));
                }
                let fps = if header.fps.0 > 0 && header.fps.1 > 0 {
                    ((u64::from(header.fps.0) + u64::from(header.fps.1) / 2)
                        / u64::from(header.fps.1))
                    .max(1) as u32
                } else {
                    24
                };
                let w = (header.width & !1).max(2);
                let h = (header.height & !1).max(2);
                let total_frames = if requested_frames > 0 {
                    requested_frames as usize
                } else {
                    header.frame_count
                };
                let (batch_frames, cache_frames, clear_after, mut lease, planned_bytes) =
                    plan_decode_window_lease(
                        header.width,
                        header.height,
                        header.has_alpha,
                        header.supports_streaming,
                        header.frame_count,
                        total_frames,
                        eff_workers,
                        yolo,
                    )?;
                let mut reader = PrecisionVideoReader::open(source_path, cache_frames)?;
                let mut peak_bytes = planned_bytes;
                if !reader.is_streaming() {
                    let per_frame_rgb_yuv = ((w * h * 3) + (w * h) + (w / 2) * (h / 2) * 2) as u64;
                    let actual_needed = reader
                        .cache_resident_bytes()
                        .saturating_add((batch_frames as u64).saturating_mul(per_frame_rgb_yuv));
                    lease.resize("stream_broadcast_delay:decode_window", actual_needed, yolo)?;
                    peak_bytes = peak_bytes.max(actual_needed);
                }
                let (audio, kind, a_lease) = if audio_source_path.is_none() && header.audio_tracks > 0 {
                    let budget_cap = active_system_ceiling_opt(yolo);
                    let (track, _peak) = reader.read_audio_track(0, budget_cap)?;
                    let pcm = soundtrack_to_48k_stereo(&track);
                    if pcm.is_empty() {
                        (Vec::new(), "digital_silence", BudgetLease::empty())
                    } else {
                        let pcm_bytes =
                            (pcm.len().saturating_mul(std::mem::size_of::<i16>())) as u64;
                        let a_lease = BudgetLease::reserve(
                            "stream_broadcast_delay:audio_pcm",
                            pcm_bytes,
                            yolo,
                        )?;
                        (pcm, "source_video_audio", a_lease)
                    }
                } else {
                    (Vec::new(), "digital_silence", BudgetLease::empty())
                };
                let src_w = header.width;
                let src_h = header.height;
                let src_count = header.frame_count;
                (
                    "video",
                    w,
                    h,
                    fps,
                    total_frames,
                    StreamingVideoBackend::VideoReader {
                        reader,
                        source_width: src_w,
                        source_height: src_h,
                        source_frame_count: src_count,
                        clear_cache_after_frame: clear_after,
                    },
                    lease,
                    batch_frames,
                    peak_bytes,
                    audio,
                    kind,
                    a_lease,
                )
            }
            Err(video_err) => {
                // Fallback to still photo decoder if extension was nonstandard.
                let (w, h, fps, count, backend, lease, working_bytes) =
                    open_still_photo_source(source_path, requested_frames, yolo).map_err(
                        |still_err| {
                            format!(
                                "Could not decode media source '{}': video error ({video_err}); photo error ({still_err})",
                                source_path.display()
                            )
                        },
                    )?;
                (
                    "photo",
                    w,
                    h,
                    fps,
                    count,
                    backend,
                    lease,
                    1usize,
                    working_bytes,
                    Vec::new(),
                    "digital_silence",
                    BudgetLease::empty(),
                )
            }
        }
    };

    if let Some(audio_path) = audio_source_path {
        let (pcm, lease) = load_audio_override(audio_path, yolo)?;
        audio_pcm = pcm;
        audio_kind = "external_audio_file";
        audio_lease = lease;
    }

    let fps = if requested_fps > 0 {
        requested_fps
    } else {
        default_fps.max(1)
    };

    peak_decode_lease_bytes = peak_decode_lease_bytes.max(decode_lease.reserved_bytes());
    let _ = &mut decode_lease;

    Ok(StreamingMediaSource {
        source_kind,
        width,
        height,
        fps,
        total_frames,
        audio_48k_stereo_i16: audio_pcm,
        audio_source_kind: audio_kind,
        backend,
        decode_lease,
        _audio_lease: audio_lease,
        decode_window_frames,
        peak_decode_lease_bytes,
    })
}

/// Convert a bounded batch of RGB24 frames to YUV420p across `effective_workers`
/// threads in deterministic frame order (R4 multicore CPU baseline + R16 worker honoring).
fn prepare_yuv_frames_multicore(
    frames_rgb: &[Vec<u8>],
    width: usize,
    height: usize,
    effective_workers: usize,
) -> R<Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>> {
    let total = frames_rgb.len();
    if total == 0 {
        return Ok(Vec::new());
    }
    // A large requested window can be processed in chunks on the usable CPUs.
    let worker_count = effective_workers.max(1).min(total).min(available_cores());
    if worker_count == 1 {
        let mut out = Vec::with_capacity(total);
        for rgb in frames_rgb {
            out.push(rgb24_to_yuv420p(rgb, width, height)?);
        }
        return Ok(out);
    }

    let chunk_size = total.div_ceil(worker_count);
    let mut results: Vec<R<Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>>> = Vec::new();
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for chunk in frames_rgb.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for rgb in chunk {
                    local.push(rgb24_to_yuv420p(rgb, width, height)?);
                }
                Ok::<_, String>(local)
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(res) => results.push(res),
                Err(_) => results.push(Err("Multicore frame preparation worker panicked".into())),
            }
        }
    });

    let mut out = Vec::with_capacity(total);
    for res in results {
        out.extend(res?);
    }
    Ok(out)
}

fn write_preview_png(path: &Path, width: usize, height: usize, rgb: &[u8]) -> R<u64> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Could not create preview output directory '{}': {e}",
                    parent.display()
                )
            })?;
        }
    }
    let mut xrgb = Vec::with_capacity(width * height);
    for px in rgb.chunks_exact(3) {
        xrgb.push(((px[0] as u32) << 16) | ((px[1] as u32) << 8) | (px[2] as u32));
    }
    let png_bytes = disc_library::snapshot_png::encode(width, height, &xrgb, &[]);
    fs::write(path, &png_bytes).map_err(|e| {
        format!(
            "Could not write immediate preview PNG '{}': {e}",
            path.display()
        )
    })?;
    Ok(png_bytes.len() as u64)
}

fn pcm_i16_to_le_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Input parsing helpers
// ---------------------------------------------------------------------------

fn opt_bool(input: &Value, key: &str) -> R<Option<bool>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("stream_broadcast_delay.{key} must be a boolean")),
    }
}

fn opt_u64(input: &Value, key: &str) -> R<Option<u64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .ok_or_else(|| format!("stream_broadcast_delay.{key} must be a non-negative integer"))
            .map(Some),
    }
}

fn opt_u32(input: &Value, key: &str) -> R<Option<u32>> {
    match opt_u64(input, key)? {
        None => Ok(None),
        Some(n) => u32::try_from(n)
            .map(Some)
            .map_err(|_| format!("stream_broadcast_delay.{key} exceeds 32-bit unsigned range")),
    }
}

fn opt_text<'a>(input: &'a Value, key: &str) -> R<Option<&'a str>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(format!("stream_broadcast_delay.{key} must be text")),
    }
}

fn broadcast_delay_settings(input: &Value) -> R<BroadcastDelaySettings> {
    let mut state = BroadcastDelaySettings::default();
    if let Some(enabled) = opt_bool(input, "enabled")? {
        state.config.enabled = enabled;
    }
    if let Some(delay_ms) = opt_u64(input, "delay_ms")? {
        state.config.delay_ms = delay_ms;
    }
    let limit_bytes = opt_u64(input, "memory_limit_bytes")?;
    let limit_mb = opt_u64(input, "memory_limit_mb")?;
    if let Some(bytes) = limit_bytes {
        if bytes > 0 {
            state.config.memory_limit_bytes = bytes;
        } else if let Some(mb) = limit_mb {
            state.config.memory_limit_bytes = mb.saturating_mul(1024 * 1024);
        } else {
            state.config.memory_limit_bytes = 0;
        }
    } else if let Some(mb) = limit_mb {
        state.config.memory_limit_bytes = mb.saturating_mul(1024 * 1024);
    }
    if let Some(stop_raw) = opt_text(input, "stop_behavior")? {
        state.config.stop_behavior = StopBehavior::parse(stop_raw)?;
    }
    if let Some(pace_raw) = opt_text(input, "flush_pace")? {
        state.config.flush_pace = FlushPace::parse(pace_raw)?;
    }
    if let Some(preserve_sync) = opt_bool(input, "preserve_sync")? {
        state.config.preserve_sync = preserve_sync;
    }
    if let Some(yolo) = opt_bool(input, "yolo")? {
        state.config.yolo = yolo;
    }
    if let Some(fps) = opt_u32(input, "fps")? {
        state.fps = fps;
    }
    if let Some(frame_count) = opt_u32(input, "frame_count")? {
        state.frame_count = frame_count;
    }
    if let Some(pacing_ms) = opt_u32(input, "pacing_ms")? {
        state.pacing_ms = pacing_ms;
    }
    if let Some(min_pacing_ms) = opt_u32(input, "min_pacing_ms")? {
        state.min_pacing_ms = min_pacing_ms;
    }
    if let Some(connect_timeout_ms) = opt_u64(input, "connect_timeout_ms")? {
        if connect_timeout_ms == 0 {
            return Err("stream_broadcast_delay.connect_timeout_ms must be > 0".into());
        }
        state.connect_timeout_ms = connect_timeout_ms;
    }
    if let Some(audio_end_raw) = opt_text(input, "audio_end_behavior")? {
        state.audio_end_behavior = AudioEndBehavior::parse(audio_end_raw)?;
    }
    if let Some(video_kbps) = opt_u32(input, "video_bitrate_kbps")? {
        if video_kbps == 0 {
            return Err("stream_broadcast_delay.video_bitrate_kbps must be > 0".into());
        }
        state.video_bitrate_kbps = video_kbps;
    }
    if let Some(audio_kbps) = opt_u32(input, "audio_bitrate_kbps")? {
        if audio_kbps == 0 {
            return Err("stream_broadcast_delay.audio_bitrate_kbps must be > 0".into());
        }
        state.audio_bitrate_kbps = audio_kbps;
    }
    if let Some(kf) = opt_u32(input, "keyframe_interval_seconds")? {
        if kf == 0 {
            return Err("stream_broadcast_delay.keyframe_interval_seconds must be > 0".into());
        }
        state.keyframe_interval_seconds = kf;
    }
    if let Some(workers) = opt_u32(input, "workers")? {
        state.workers = workers;
    }
    Ok(state)
}

fn available_cores() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1)
}

fn effective_workers(requested: u32) -> usize {
    // R4 + R16: multicore CPU by default when 0; honor explicit user worker count without clamping.
    if requested == 0 {
        available_cores()
    } else {
        requested as usize
    }
}

fn active_resource_mode(yolo: bool) -> &'static str {
    use disc_library::memory_budget::ResourceMode;
    if yolo || effective_config().mode.is_yolo() {
        "yolo"
    } else {
        match effective_config().mode {
            ResourceMode::Standard => "standard",
            ResourceMode::Performance => "performance",
            ResourceMode::Yolo => "yolo",
        }
    }
}

// ---------------------------------------------------------------------------
// Operation entry point (CLI, served RPC, native Operations UI)
// ---------------------------------------------------------------------------

pub(crate) fn operation(input: &Value, request: &Value) -> R<Value> {
    let obj = input
        .as_object()
        .ok_or("stream_broadcast_delay request must be a JSON object")?;
    let action = match obj.get("action") {
        None => "status",
        Some(v) => v
            .as_str()
            .ok_or("stream_broadcast_delay action must be text")?,
    };
    let allowed = disc_library::stream_broadcast_delay::allowed_fields_for_action(action)?;
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("Unknown stream_broadcast_delay field {key:?}"));
        }
    }

    match action.trim().to_ascii_lowercase().as_str() {
        "status" => action_status(),
        "configure" => action_configure(input, request),
        "reset" => action_reset(request),
        "stream" => action_stream(input),
        other => Err(format!(
            "Unknown stream_broadcast_delay action {other:?} (expected stream, configure, status, or reset)"
        )),
    }
}

fn current_settings() -> R<BroadcastDelaySettings> {
    // Status and reset accept no stream parameters. Resolve the same registry
    // fields as a run without media or request overrides, without saving them.
    let defaults = crate::engine_cli::operation_fields(
        "stream_broadcast_delay",
        &json!({"action": "configure"}),
        false,
    )?;
    broadcast_delay_settings(&defaults)
}

fn configuration_response(
    action: &str,
    settings: &BroadcastDelaySettings,
    status: &BroadcastDelayStatus,
) -> R<Value> {
    let mut response = serde_json::to_value(settings).map_err(|e| e.to_string())?;
    response["ok"] = json!(true);
    response["operation"] = json!("stream_broadcast_delay");
    response["action"] = json!(action);
    response["config"] = settings.config.to_json();
    response["status"] = status.to_json();
    response["effective_workers"] = json!(effective_workers(settings.workers));
    response["available_cores"] = json!(available_cores());
    response["resource_mode"] = json!(active_resource_mode(settings.config.yolo));
    Ok(response)
}

fn action_status() -> R<Value> {
    use disc_library::stream_broadcast_delay::DelayState;
    let settings = current_settings()?;
    let history = load_history();
    let live = live_status_snapshot();
    let mut status = if matches!(live.state, DelayState::Disabled | DelayState::Idle) {
        history.last_status
    } else {
        live
    };
    if matches!(status.state, DelayState::Disabled | DelayState::Idle) {
        status = BroadcastDelayStatus::from_config(&settings.config);
    } else if status.state == DelayState::Stopped {
        // Retain the delivery counters while showing the next stream's policy.
        status.enabled = settings.config.enabled;
        status.configured_delay_ms = settings.config.delay_ms;
        status.memory_limit_bytes = settings.config.memory_limit_bytes;
        status.effective_memory_limit_bytes = settings.config.effective_memory_limit_bytes().unwrap_or(0);
        status.stop_behavior = settings.config.stop_behavior;
        status.flush_pace = settings.config.flush_pace;
        status.preserve_sync = settings.config.preserve_sync;
        status.yolo = settings.config.effective_yolo();
    }
    let mut response = configuration_response("status", &settings, &status)?;
    response["last_endpoint"] = json!(history.last_endpoint);
    response["last_run"] = history.last_run_summary.unwrap_or(Value::Null);
    response["local_preview_immediate"] = json!(true);
    response["local_recording_immediate"] = json!(true);
    response["unrelated_sources_blocked"] = json!(false);
    Ok(response)
}

fn action_configure(input: &Value, request: &Value) -> R<Value> {
    let settings = broadcast_delay_settings(input)?;
    crate::engine_cli::save_broadcast_delay_settings(request)?;
    let mut history = load_history();
    history.last_status = BroadcastDelayStatus::from_config(&settings.config);
    reset_live_status(&settings.config);
    let response = configuration_response("configure", &settings, &history.last_status)?;
    Ok(with_history_warning(response, save_history(&history)))
}

fn action_reset(request: &Value) -> R<Value> {
    crate::engine_cli::save_broadcast_delay_settings(request)?;
    let saved = save_history(&BroadcastDelayHistory::default());
    let settings = current_settings()?;
    reset_live_status(&settings.config);
    let status = BroadcastDelayStatus::from_config(&settings.config);
    let response = configuration_response("reset", &settings, &status)?;
    Ok(with_history_warning(response, saved))
}

fn action_stream(input: &Value) -> R<Value> {
    let run_state = broadcast_delay_settings(input)?;

    let source_raw = opt_text(input, "source")?
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("Provide a readable media 'source' path (playable video or photo)")?;
    let endpoint_raw = opt_text(input, "endpoint")?
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("Provide a streaming 'endpoint' URL (rtmp://, rtmps://, srt://, rist://, or whip://)")?;
    let stream_key = opt_text(input, "stream_key")?.unwrap_or("");
    let audio_source_opt = opt_text(input, "audio_source")?
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let recording_output_opt = opt_text(input, "recording_output")?
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let preview_output_opt = opt_text(input, "preview_output")?
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let endpoint = Endpoint::parse(endpoint_raw)?;
    let protocol_label = match &endpoint {
        Endpoint::Rtmp { .. } => "rtmp",
        Endpoint::Rtmps { .. } => "rtmps",
        Endpoint::Srt { .. } => "srt",
        Endpoint::Rist { .. } => "rist",
        Endpoint::Whip { .. } => "whip",
    };
    let redacted_endpoint = redact_endpoint(endpoint_raw);

    let eff_workers = effective_workers(run_state.workers);
    let yolo = run_state.config.effective_yolo();
    let _yolo_guard = yolo.then(|| enter_local_config(BudgetConfig::new(ResourceMode::Yolo)));
    let mut media = open_media_source(
        Path::new(source_raw),
        audio_source_opt.as_deref(),
        run_state.fps,
        run_state.frame_count,
        eff_workers,
        yolo,
    )?;

    let width = media.width;
    let height = media.height;
    let fps = media.fps.max(1);
    let total_frames = media.total_frames;
    let gop = fps
        .saturating_mul(run_state.keyframe_interval_seconds.max(1))
        .max(1);
    let connect_timeout = Duration::from_millis(run_state.connect_timeout_ms.max(1));

    // Configure multicore pure-Rust CABAC H.264 encoder.
    let video_kbps = run_state.video_bitrate_kbps.max(1);
    let audio_kbps = run_state.audio_bitrate_kbps.max(1);
    let mut h264_cfg = H264EncoderConfig::new(width, height, fps, video_kbps);
    h264_cfg.keyframe_interval = gop;
    h264_cfg.b_frames = 0;
    let mut h264 = RealH264Encoder::with_config(h264_cfg);
    h264.set_frame_rate(fps, 1);
    h264.mv_track_threads = eff_workers;
    let avcc_record = h264.avcc_record();
    let sps_pps = (h264.sps_nal().to_vec(), h264.pps_nal().to_vec());
    let topo = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());

    // Connect real streaming transport to receiver using runtime-configured timeout.
    let wire_bytes = Arc::new(Mutex::new(0u64));
    let transport_sink: MeteredTransportSink = match &endpoint {
        Endpoint::Rtmp { .. } | Endpoint::Rtmps { .. } => {
            let meta = RtmpStreamMetadata {
                width: width as u32,
                height: height as u32,
                fps,
                video_bitrate_kbps: video_kbps,
                audio_bitrate_kbps: audio_kbps,
                video_codec: RtmpVideoCodec::H264,
            };
            let sink = RtmpStreamSink::connect_with_metadata_and_audio_tracks(
                &endpoint,
                StreamTracks::BOTH,
                meta,
                RtmpAudioMode::AacLc,
                1,
                connect_timeout,
            )?;
            MeteredTransportSink {
                transport: ConnectedTransport::Rtmp(sink),
                wire_bytes: Arc::clone(&wire_bytes),
                aac_for_srt_or_rist: None,
                needs_annex_b_video: false,
                sps_pps: None,
            }
        }
        Endpoint::Srt { .. } => {
            let sink = SrtStreamSink::connect_with_passphrase(
                &endpoint,
                StreamTracks::BOTH,
                stream_key,
                connect_timeout,
            )?;
            MeteredTransportSink {
                transport: ConnectedTransport::Srt(sink),
                wire_bytes: Arc::clone(&wire_bytes),
                aac_for_srt_or_rist: Some(AacPcmStream::new(AacEncoder::new(
                    48_000,
                    2,
                    audio_kbps,
                ))),
                needs_annex_b_video: true,
                sps_pps: Some(sps_pps),
            }
        }
        Endpoint::Rist { .. } => {
            let sink = RistStreamSink::connect_with_passphrase(
                &endpoint,
                StreamTracks::BOTH,
                stream_key,
                connect_timeout,
            )?;
            MeteredTransportSink {
                transport: ConnectedTransport::Rist(sink),
                wire_bytes: Arc::clone(&wire_bytes),
                aac_for_srt_or_rist: Some(AacPcmStream::new(AacEncoder::new(
                    48_000,
                    2,
                    audio_kbps,
                ))),
                needs_annex_b_video: true,
                sps_pps: Some(sps_pps),
            }
        }
        Endpoint::Whip { .. } => {
            let feedback = Arc::new(Mutex::new(WhipEncoderFeedback::default()));
            let bearer = (!stream_key.is_empty()).then_some(stream_key);
            let sink = WhipStreamSink::connect_with_codec(
                &endpoint,
                StreamTracks::BOTH,
                LiveVideoCodec::H264,
                video_kbps,
                bearer,
                feedback,
                connect_timeout,
            )?;
            MeteredTransportSink {
                transport: ConnectedTransport::Whip(sink),
                wire_bytes: Arc::clone(&wire_bytes),
                aac_for_srt_or_rist: None,
                needs_annex_b_video: false,
                sps_pps: None,
            }
        }
    };

    // Wrap ONLY the streaming transport with the non-blocking DelayedPacketSink.
    let mut delayed_sink = DelayedPacketSink::new(
        Box::new(transport_sink),
        run_state.config.clone(),
        true,
    )?;

    // Open immediate local MP4 recorder if requested (never wrapped in broadcast delay!).
    let mut local_recorder: Option<(Mp4Writer, usize, AacPcmStream, PathBuf)> =
        if let Some(ref rec_path) = recording_output_opt {
            if let Some(parent) = rec_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| {
                        format!(
                            "Could not create recording directory '{}': {e}",
                            parent.display()
                        )
                    })?;
                }
            }
            let mut writer = Mp4Writer::create(
                rec_path,
                width as u32,
                height as u32,
                fps,
                &MediaTags::default(),
                &[],
            )?;
            writer.set_picture_rate(fps, 1)?;
            writer.set_video_config(avcc_record.clone());
            let aac = AacPcmStream::new(AacEncoder::new(48_000, 2, audio_kbps));
            let audio_track = writer.add_audio(AudioTrackSpec::aac(
                "Program Mix",
                *b"und",
                48_000,
                2,
                aac.audio_specific_config(),
            ));
            Some((writer, audio_track, aac, rec_path.clone()))
        } else {
            None
        };

    // Start live clock for measuring immediate preview & recording vs delayed streaming.
    let session_start = Instant::now();

    let mut preview_frames = 0u64;
    let mut first_preview_offset_ms: Option<u64> = None;
    let mut last_preview_offset_ms: Option<u64> = None;
    let mut preview_bytes_written = 0u64;
    let mut preview_written_offset_ms: Option<u64> = None;

    let mut record_video_packets = 0u64;
    let mut record_audio_packets = 0u64;
    let mut first_record_offset_ms: Option<u64> = None;
    let mut last_record_offset_ms: Option<u64> = None;

    let mut audio_packets_encoded = 0u64;
    let mut audio_samples_encoded = 0u64;
    let mut peak_live_status = delayed_sink.status_snapshot();

    // Send initial codec config packet into the streaming delay buffer.
    delayed_sink.write_packet(&Packet {
        kind: PacketKind::Config,
        pts_ms: 0,
        bytes: avcc_record.clone(),
    })?;

    let mut batch_start = 0usize;
    while batch_start < total_frames {
        let batch_end = batch_start
            .saturating_add(media.decode_window_frames.max(1))
            .min(total_frames);
        let batch_len = batch_end - batch_start;

        // Decode and prepare ONLY this bounded batch under `media.decode_lease`.
        let batch_decoded: Option<(Vec<Vec<u8>>, Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>)> =
            match &mut media.backend {
                StreamingVideoBackend::StillPhoto { .. } => None,
                StreamingVideoBackend::VideoReader {
                    reader,
                    source_width,
                    source_height,
                    source_frame_count,
                    clear_cache_after_frame,
                } => {
                    let mut batch_rgb = Vec::new();
                    batch_rgb.try_reserve_exact(batch_len)
                        .map_err(|e| format!("Cannot allocate the video decode window: {e}"))?;
                    for idx in batch_start..batch_end {
                        let frame_idx = idx % (*source_frame_count).max(1);
                        let frame = reader.load_frame(frame_idx)?;
                        let (_, _, even_rgb) =
                            precision_frame_to_even_rgb24(frame, *source_width, *source_height);
                        if *clear_cache_after_frame {
                            reader.clear_cache();
                        }
                        batch_rgb.push(even_rgb);
                    }
                    let batch_yuv =
                        prepare_yuv_frames_multicore(&batch_rgb, width, height, eff_workers)?;
                    let batch_bytes: u64 = batch_rgb
                        .iter()
                        .map(|r| r.len() as u64)
                        .sum::<u64>()
                        .saturating_add(
                            batch_yuv
                                .iter()
                                .map(|(y, u, v)| (y.len() + u.len() + v.len()) as u64)
                                .sum::<u64>(),
                        )
                        .saturating_add(reader.cache_resident_bytes());
                    media.decode_lease.resize(
                        "stream_broadcast_delay:decode_window",
                        batch_bytes,
                        yolo,
                    )?;
                    media.peak_decode_lease_bytes =
                        media.peak_decode_lease_bytes.max(batch_bytes);
                    Some((batch_rgb, batch_yuv))
                }
            };

        for local_i in 0..batch_len {
            let idx = batch_start + local_i;
            let scheduled_us = scheduled_frame_offset_us(
                idx,
                fps,
                run_state.pacing_ms,
                run_state.min_pacing_ms,
            );
            let elapsed_us = session_start.elapsed().as_micros() as u64;
            if scheduled_us > elapsed_us {
                thread::sleep(Duration::from_micros(scheduled_us - elapsed_us));
            }

            let frame_now_ms = session_start.elapsed().as_millis() as u64;
            let pts_ms = (idx as u64).saturating_mul(1_000) / u64::from(fps);

            let (rgb_ref, yuv_ref): (&[u8], &(Vec<u8>, Vec<u8>, Vec<u8>)) =
                match (&batch_decoded, &media.backend) {
                    (Some((rgbs, yuvs)), _) => (&rgbs[local_i], &yuvs[local_i]),
                    (None, StreamingVideoBackend::StillPhoto { even_rgb, even_yuv }) => {
                        (even_rgb.as_slice(), even_yuv)
                    }
                    _ => unreachable!("video reader always yields a decoded batch"),
                };

            // 1. Local Preview: IMMEDIATE (never delayed).
            if first_preview_offset_ms.is_none() {
                first_preview_offset_ms = Some(frame_now_ms);
                if let Some(ref preview_path) = preview_output_opt {
                    preview_bytes_written =
                        write_preview_png(preview_path, width, height, rgb_ref)?;
                    preview_written_offset_ms = Some(session_start.elapsed().as_millis() as u64);
                }
            }
            last_preview_offset_ms = Some(frame_now_ms);
            preview_frames = preview_frames.saturating_add(1);

            // 2. Encode video frame + slice exact interval-derived audio block.
            let (ref y, ref u, ref v) = *yuv_ref;
            let force_key = idx == 0 || (idx as u32) % gop == 0;
            let (compressed, _receipt) =
                h264.encode_yuv420p(&topo, y, u, v, pts_ms.saturating_mul(1_000), force_key);
            let (sample_start, sample_end) = frame_audio_sample_range(idx, fps, 48_000);
            let audio_slice = slice_audio_pcm_i16(
                &media.audio_48k_stereo_i16,
                sample_start,
                sample_end,
                run_state.audio_end_behavior,
            );

            // 3. Local Recording: IMMEDIATE (never delayed).
            if let Some((ref mut writer, audio_track, ref mut rec_aac, _)) = local_recorder {
                writer.write_video_sample(&compressed.avcc_sample, compressed.keyframe)?;
                record_video_packets = record_video_packets.saturating_add(1);
                if let Some(ref pcm_i16) = audio_slice {
                    for aac_frame in rec_aac.push(pcm_i16) {
                        writer.set_audio_frame_samples(
                            audio_track,
                            aac_frame.samples_per_channel as u32,
                        );
                        writer.write_audio_sample(audio_track, &aac_frame.data)?;
                        record_audio_packets = record_audio_packets.saturating_add(1);
                    }
                }
                let rec_now = session_start.elapsed().as_millis() as u64;
                if first_record_offset_ms.is_none() {
                    first_record_offset_ms = Some(rec_now);
                }
                last_record_offset_ms = Some(rec_now);
            }

            // 4. Streaming Output: DELAYED through BroadcastDelayBuffer (non-blocking enqueue).
            let video_kind = if compressed.keyframe {
                PacketKind::KeyFrame
            } else {
                PacketKind::DeltaFrame
            };
            delayed_sink.write_packet(&Packet {
                kind: video_kind,
                pts_ms,
                bytes: compressed.avcc_sample,
            })?;
            if let Some(ref pcm_i16) = audio_slice {
                let pcm_bytes = pcm_i16_to_le_bytes(pcm_i16);
                delayed_sink.write_packet(&Packet {
                    kind: PacketKind::Audio,
                    pts_ms,
                    bytes: pcm_bytes,
                })?;
                audio_packets_encoded = audio_packets_encoded.saturating_add(1);
                audio_samples_encoded =
                    audio_samples_encoded.saturating_add((pcm_i16.len() / 2) as u64);
            }

            let snap = delayed_sink.status_snapshot();
            if snap.buffered_duration_ms > peak_live_status.buffered_duration_ms
                || snap.buffered_bytes > peak_live_status.buffered_bytes
            {
                peak_live_status = snap;
            }
        }

        drop(batch_decoded);
        batch_start = batch_end;
    }

    let video_duration_ms = (((total_frames as u128) * 1_000 + u128::from(fps) / 2)
        / u128::from(fps)) as u64;
    let audio_duration_ms =
        (((audio_samples_encoded as u128) * 1_000 + 24_000) / 48_000) as u64;

    let producer_finished_offset_ms = session_start.elapsed().as_millis() as u64;

    // Finalize immediate local recording BEFORE waiting on delayed stream flush/discard!
    let mut recording_bytes = 0u64;
    let mut recording_finished_offset_ms: Option<u64> = None;
    if let Some((mut writer, audio_track, mut rec_aac, rec_path)) = local_recorder {
        for aac_frame in rec_aac.finish() {
            writer.set_audio_frame_samples(audio_track, aac_frame.samples_per_channel as u32);
            writer.write_audio_sample(audio_track, &aac_frame.data)?;
            record_audio_packets = record_audio_packets.saturating_add(1);
        }
        writer.finish()?;
        recording_bytes = fs::metadata(&rec_path).map(|m| m.len()).unwrap_or(0);
        recording_finished_offset_ms = Some(session_start.elapsed().as_millis() as u64);
    }

    // Stop streaming output according to configured stop_behavior (flush vs discard).
    let stop_started_offset_ms = session_start.elapsed().as_millis() as u64;
    delayed_sink.finish()?;
    let stream_finished_offset_ms = session_start.elapsed().as_millis() as u64;

    let final_status = delayed_sink.status_snapshot();
    let (
        first_stream_offset_ms,
        first_video_offset_ms,
        first_audio_offset_ms,
        last_stream_offset_ms,
    ) = delayed_sink.delivery_timings();
    let total_wire_bytes = wire_bytes
        .lock()
        .map(|g| *g)
        .unwrap_or(0);

    let observed_delay_ms = match (first_stream_offset_ms, first_preview_offset_ms) {
        (Some(stream_t), Some(prev_t)) => stream_t.saturating_sub(prev_t),
        (Some(stream_t), None) => stream_t,
        _ => 0,
    };

    let preview_immediate = json!({
        "frames": preview_frames,
        "first_frame_offset_ms": first_preview_offset_ms,
        "last_frame_offset_ms": last_preview_offset_ms,
        "output_path": preview_output_opt.as_ref().map(|p| p.display().to_string()),
        "output_bytes": preview_bytes_written,
        "written_offset_ms": preview_written_offset_ms,
    });
    let recording_immediate = json!({
        "enabled": recording_output_opt.is_some(),
        "output_path": recording_output_opt.as_ref().map(|p| p.display().to_string()),
        "video_packets_written": record_video_packets,
        "audio_packets_written": record_audio_packets,
        "first_packet_offset_ms": first_record_offset_ms,
        "last_packet_offset_ms": last_record_offset_ms,
        "finished_offset_ms": recording_finished_offset_ms,
        "bytes_written": recording_bytes,
    });
    let mut stream_delivery = serde_json::Map::new();
    stream_delivery.insert("protocol".into(), json!(protocol_label));
    stream_delivery.insert("endpoint".into(), json!(redacted_endpoint));
    stream_delivery.insert(
        "producer_finished_offset_ms".into(),
        json!(producer_finished_offset_ms),
    );
    stream_delivery.insert("stop_started_offset_ms".into(), json!(stop_started_offset_ms));
    stream_delivery.insert(
        "stream_finished_offset_ms".into(),
        json!(stream_finished_offset_ms),
    );
    stream_delivery.insert(
        "first_packet_sent_offset_ms".into(),
        json!(first_stream_offset_ms),
    );
    stream_delivery.insert(
        "first_video_sent_offset_ms".into(),
        json!(first_video_offset_ms),
    );
    stream_delivery.insert(
        "first_audio_sent_offset_ms".into(),
        json!(first_audio_offset_ms),
    );
    stream_delivery.insert(
        "last_packet_sent_offset_ms".into(),
        json!(last_stream_offset_ms),
    );
    stream_delivery.insert("observed_delay_ms".into(), json!(observed_delay_ms));
    stream_delivery.insert(
        "peak_buffered_duration_ms".into(),
        json!(final_status
            .peak_buffered_duration_ms
            .max(peak_live_status.buffered_duration_ms)),
    );
    stream_delivery.insert(
        "peak_buffered_bytes".into(),
        json!(final_status
            .peak_buffered_bytes
            .max(peak_live_status.buffered_bytes)),
    );
    stream_delivery.insert("packets_enqueued".into(), json!(final_status.packets_enqueued));
    stream_delivery.insert("packets_sent".into(), json!(final_status.packets_sent));
    stream_delivery.insert(
        "video_packets_sent".into(),
        json!(final_status.video_packets_sent),
    );
    stream_delivery.insert(
        "audio_packets_sent".into(),
        json!(final_status.audio_packets_sent),
    );
    stream_delivery.insert("packets_flushed".into(), json!(final_status.packets_flushed));
    stream_delivery.insert(
        "packets_discarded".into(),
        json!(final_status.packets_discarded),
    );
    stream_delivery.insert("bytes_discarded".into(), json!(final_status.bytes_discarded));
    stream_delivery.insert("packets_evicted".into(), json!(final_status.packets_evicted));
    stream_delivery.insert("bytes_evicted".into(), json!(final_status.bytes_evicted));
    stream_delivery.insert(
        "memory_limit_hits".into(),
        json!(final_status.memory_limit_hits),
    );
    stream_delivery.insert(
        "max_av_sync_drift_ms".into(),
        json!(final_status.max_av_sync_drift_ms),
    );
    stream_delivery.insert("wire_bytes_sent".into(), json!(total_wire_bytes));

    let summary = json!({
        "ok": true,
        "operation": "stream_broadcast_delay",
        "action": "stream",
        "source_kind": media.source_kind,
        "audio_source_kind": media.audio_source_kind,
        "width": width,
        "height": height,
        "fps": fps,
        "frames_encoded": total_frames,
        "pacing_ms": run_state.pacing_ms,
        "keyframe_interval_seconds": run_state.keyframe_interval_seconds,
        "video_duration_ms": video_duration_ms,
        "audio_packets_encoded": audio_packets_encoded,
        "audio_samples_encoded": audio_samples_encoded,
        "audio_duration_ms": audio_duration_ms,
        "audio_end_behavior": run_state.audio_end_behavior.id(),
        "video_bitrate_kbps": video_kbps,
        "audio_bitrate_kbps": audio_kbps,
        "connect_timeout_ms": run_state.connect_timeout_ms,
        "min_pacing_ms": run_state.min_pacing_ms,
        "streaming_decode": true,
        "decode_window_frames": media.decode_window_frames,
        "decode_lease_bytes": media.peak_decode_lease_bytes,
        "config": run_state.config.to_json(),
        "status": final_status.to_json(),
        "workers": run_state.workers,
        "effective_workers": eff_workers,
        "available_cores": available_cores(),
        "resource_mode": active_resource_mode(run_state.config.yolo),
        "preview_immediate": preview_immediate,
        "recording_immediate": recording_immediate,
        "stream_delivery": Value::Object(stream_delivery),
        "local_preview_immediate": true,
        "local_recording_immediate": true,
        "unrelated_sources_blocked": false,
    });

    // Request overrides apply only to this stream. Keep its measurements
    // separate from the settings used to start the next stream.
    let mut history = load_history();
    history.last_endpoint = Some(redacted_endpoint);
    history.last_status = final_status;
    history.last_run_summary = Some(summary.clone());
    Ok(with_history_warning(summary, save_history(&history)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use disc_library::memory_budget::{enter_local_config, BudgetConfig, Ceiling, ResourceMode};

    #[test]
    fn streaming_decode_enforces_memory_budget_lease_and_bounds_window() {
        let _lock = disc_library::memory_budget::shared_budget_test_lock();
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("sbd-op-budget-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let photo_path = dir.join("sample.png");
        let xrgb = vec![0x0022_4466u32; 64 * 48];
        let png = disc_library::snapshot_png::encode(64, 48, &xrgb, &[]);
        fs::write(&photo_path, png).unwrap();

        // Tight Standard-mode local budget (1024 bytes) must refuse decode cleanly.
        {
            let _guard = enter_local_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(1_024),
                reserve: Some(0),
            });
            let err = open_media_source(&photo_path, None, 60, 120, 4, false)
                .err()
                .expect("tight memory budget must refuse decode");
            assert!(
                err.contains("resident memory") || err.contains("memory budget"),
                "expected memory budget refusal, got: {err}"
            );
        }

        // YOLO mode lifts the software budget cap and still keeps photo decode O(1) frame.
        {
            let _guard = enter_local_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(1_024),
                reserve: Some(0),
            });
            let media = open_media_source(&photo_path, None, 60, 120, 4, true)
                .expect("YOLO lifts software budget ceiling");
            assert_eq!(media.total_frames, 120);
            assert_eq!(media.decode_window_frames, 1);
            // Single RGB + YUV frame is 64*48*3 + 64*48*3/2 = 13824 bytes, not 120x.
            assert_eq!(media.peak_decode_lease_bytes, (64 * 48 * 3 + 64 * 48 * 3 / 2) as u64);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn video_window_tracks_workers_remaining_frames_and_memory() {
        let _lock = disc_library::memory_budget::shared_budget_test_lock();
        let reader = 2 * 64 * 48 * 6;
        let frame = 64 * 48 * 9 / 2;
        let plan = |frames, workers, yolo| {
            plan_decode_window_lease(64, 48, false, true, 200, frames, workers, yolo).unwrap()
        };
        for mode in [ResourceMode::Standard, ResourceMode::Performance] {
            let _guard = enter_local_config(BudgetConfig {
                mode,
                ceiling: Ceiling::Bytes(reader + 64 * frame),
                reserve: Some(0),
            });
            for (frames, workers, expected) in [(200, 64, 64), (23, 64, 23), (200, 3, 3)] {
                let (window, _, _, lease, bytes) = plan(frames, workers, false);
                assert_eq!(window, expected);
                assert_eq!(bytes, reader + expected as u64 * frame);
                assert_eq!(lease.reserved_bytes(), bytes);
            }
        }

        let _guard = enter_local_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(reader + 4 * frame),
            reserve: Some(0),
        });
        let (window, _, _, lease, _) = plan(200, 64, false);
        assert_eq!(window, 4);
        assert_eq!(lease.reserved_bytes(), reader + 4 * frame);
        let (window, _, _, lease, _) = plan(200, 64, true);
        assert_eq!(window, 64);
        assert_eq!(lease.reserved_bytes(), 0);
    }
}
