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

use disc_library::memory_budget::shared_config;
use disc_library::preview_media_io::{read_source_frame, FrameSelector};
use disc_library::stream_broadcast_delay::{
    live_status_snapshot, redact_endpoint, reset_live_status, BroadcastDelayConfig,
    BroadcastDelayStatus, FlushPace, StopBehavior,
};
use disc_os_ffi::h264_annexb::LiveVideoCodec;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::audio_mastering::Soundtrack;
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
const DEFAULT_TRANSPORT_TIMEOUT: Duration = Duration::from_secs(15);

pub(crate) fn current_delay_config() -> BroadcastDelayConfig {
    active_studio_delay_config()
}

// ---------------------------------------------------------------------------
// Persisted state & transport wrapper for wire-byte reporting
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct PersistedBroadcastDelay {
    config: BroadcastDelayConfig,
    fps: u32,
    frame_count: u32,
    pacing_ms: u32,
    video_bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
    keyframe_interval_seconds: u32,
    workers: u32,
    last_endpoint: Option<String>,
    last_status: BroadcastDelayStatus,
    last_run_summary: Option<Value>,
}

impl PersistedBroadcastDelay {
    fn with_defaults() -> Self {
        let config = active_studio_delay_config();
        let last_status = BroadcastDelayStatus::from_config(&config);
        Self {
            config,
            fps: 0,
            frame_count: 0,
            pacing_ms: 0,
            video_bitrate_kbps: 1500,
            audio_bitrate_kbps: 128,
            keyframe_interval_seconds: 1,
            workers: 0,
            last_endpoint: None,
            last_status,
            last_run_summary: None,
        }
    }
}

fn state_path() -> PathBuf {
    crate::queue::home().join(STATE_FILE)
}

fn load_state() -> PersistedBroadcastDelay {
    let path = state_path();
    fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str::<PersistedBroadcastDelay>(&raw).ok())
        .unwrap_or_else(PersistedBroadcastDelay::with_defaults)
}

fn save_state(state: &PersistedBroadcastDelay) -> R<()> {
    let path = state_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create state directory {}: {e}", parent.display()))?;
    }
    let body = serde_json::to_string_pretty(state)
        .map_err(|e| format!("Failed to serialize stream_broadcast_delay state: {e}"))?;
    fs::write(&path, body)
        .map_err(|e| format!("Failed to save stream_broadcast_delay state: {e}"))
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
// Pure-Rust real video & photo loading and multicore frame preparation
// ---------------------------------------------------------------------------

struct LoadedMedia {
    source_kind: &'static str,
    width: usize,
    height: usize,
    fps: u32,
    frames_rgb: Vec<Vec<u8>>,
    audio_48k_stereo_i16: Vec<i16>,
    audio_source_kind: &'static str,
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

fn load_audio_override(path: &Path) -> R<Vec<i16>> {
    if !path.is_file() {
        return Err(format!(
            "Audio source '{}' does not exist or is not a readable file",
            path.display()
        ));
    }
    if let Ok(wave) = crate::audio_mastering::read_wave(path) {
        let pcm = soundtrack_to_48k_stereo(&wave);
        if !pcm.is_empty() {
            return Ok(pcm);
        }
    }
    if let Ok(clip) = crate::footage::read(path) {
        if let Some(track) = clip.audio.first() {
            let pcm = soundtrack_to_48k_stereo(track);
            if !pcm.is_empty() {
                return Ok(pcm);
            }
        }
    }
    Err(format!(
        "Could not decode audio track from '{}'",
        path.display()
    ))
}

fn load_media_source(
    source_path: &Path,
    audio_source_path: Option<&Path>,
    requested_fps: u32,
    requested_frames: u32,
) -> R<LoadedMedia> {
    if !source_path.is_file() {
        return Err(format!(
            "Media source '{}' does not exist or is not a readable file",
            source_path.display()
        ));
    }

    let (source_kind, width, height, default_fps, mut frames_rgb, mut audio_pcm, mut audio_kind) =
        if is_likely_still_photo(source_path) {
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
            let rgba = frame.to_rgba8();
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
            let mut rgb = Vec::with_capacity(src_w * src_h * 3);
            for px in rgba.chunks_exact(4) {
                rgb.extend_from_slice(&[px[0], px[1], px[2]]);
            }
            let (w, h, even_rgb) = crop_rgb24_even(&rgb, src_w, src_h);
            let count = if requested_frames > 0 {
                requested_frames as usize
            } else {
                12usize
            };
            let frames = vec![even_rgb; count];
            ("photo", w, h, 15u32, frames, Vec::new(), "digital_silence")
        } else {
            match crate::footage::read(source_path) {
                Ok(clip) => {
                    if clip.frames.is_empty() {
                        return Err(format!(
                            "Video source '{}' contains no decodable video frames",
                            source_path.display()
                        ));
                    }
                    if clip.width < 2 || clip.height < 2 {
                        return Err(format!(
                            "Video source '{}' has invalid dimensions {}x{}",
                            source_path.display(),
                            clip.width,
                            clip.height
                        ));
                    }
                    let fps = if clip.fps.0 > 0 && clip.fps.1 > 0 {
                        ((u64::from(clip.fps.0) + u64::from(clip.fps.1) / 2)
                            / u64::from(clip.fps.1))
                        .max(1) as u32
                    } else {
                        24
                    };
                    let (w, h, _) = crop_rgb24_even(&clip.frames[0], clip.width, clip.height);
                    let mut normalized = Vec::with_capacity(clip.frames.len());
                    for raw in &clip.frames {
                        let (_, _, even) = crop_rgb24_even(raw, clip.width, clip.height);
                        normalized.push(even);
                    }
                    let (audio, kind) = if let Some(track) = clip.audio.first() {
                        let pcm = soundtrack_to_48k_stereo(track);
                        if pcm.is_empty() {
                            (Vec::new(), "digital_silence")
                        } else {
                            (pcm, "source_video_audio")
                        }
                    } else {
                        (Vec::new(), "digital_silence")
                    };
                    ("video", w, h, fps, normalized, audio, kind)
                }
                Err(video_err) => {
                    // Fallback to still photo decoder if extension was nonstandard.
                    let frame = read_source_frame(
                        source_path,
                        &FrameSelector {
                            frame: Some(0),
                            time_ms: None,
                            timecode: None,
                        },
                        0,
                    )
                        .map_err(|still_err| {
                            format!(
                                "Could not decode media source '{}': video error ({video_err}); photo error ({still_err})",
                                source_path.display()
                            )
                        })?;
                    let rgba = frame.to_rgba8();
                    let src_w = frame.width as usize;
                    let src_h = frame.height as usize;
                    let mut rgb = Vec::with_capacity(src_w * src_h * 3);
                    for px in rgba.chunks_exact(4) {
                        rgb.extend_from_slice(&[px[0], px[1], px[2]]);
                    }
                    let (w, h, even_rgb) = crop_rgb24_even(&rgb, src_w, src_h);
                    let count = if requested_frames > 0 {
                        requested_frames as usize
                    } else {
                        12usize
                    };
                    (
                        "photo",
                        w,
                        h,
                        15u32,
                        vec![even_rgb; count],
                        Vec::new(),
                        "digital_silence",
                    )
                }
            }
        };

    if let Some(audio_path) = audio_source_path {
        audio_pcm = load_audio_override(audio_path)?;
        audio_kind = "external_audio_file";
    }

    let fps = if requested_fps > 0 {
        requested_fps
    } else {
        default_fps.max(1)
    };
    if requested_frames > 0 {
        let target = requested_frames as usize;
        if frames_rgb.len() > target {
            frames_rgb.truncate(target);
        } else if !frames_rgb.is_empty() {
            let base_len = frames_rgb.len();
            while frames_rgb.len() < target {
                let next = frames_rgb[frames_rgb.len() % base_len].clone();
                frames_rgb.push(next);
            }
        }
    }

    Ok(LoadedMedia {
        source_kind,
        width,
        height,
        fps,
        frames_rgb,
        audio_48k_stereo_i16: audio_pcm,
        audio_source_kind: audio_kind,
    })
}

/// Convert all RGB24 frames to YUV420p across `effective_workers` threads in
/// deterministic frame order (R4 multicore CPU baseline + R16 worker honoring).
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
    let worker_count = effective_workers.max(1).min(total);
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

fn slice_audio_pcm_i16(
    source: &[i16],
    frame_index: usize,
    samples_per_frame: usize,
) -> Vec<i16> {
    let target_i16 = samples_per_frame * 2;
    if source.is_empty() {
        return vec![0i16; target_i16];
    }
    let total_frames = source.len() / 2;
    if total_frames == 0 {
        return vec![0i16; target_i16];
    }
    let start = (frame_index.saturating_mul(samples_per_frame)) % total_frames;
    let mut out = Vec::with_capacity(target_i16);
    for offset in 0..samples_per_frame {
        let idx = (start + offset) % total_frames;
        out.push(source[idx * 2]);
        out.push(source[idx * 2 + 1]);
    }
    out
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

fn apply_config_overrides(
    state: &mut PersistedBroadcastDelay,
    input: &Value,
) -> R<()> {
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
    Ok(())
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
    if yolo || shared_config().mode.is_yolo() {
        "yolo"
    } else {
        match shared_config().mode {
            ResourceMode::Standard => "standard",
            ResourceMode::Performance => "performance",
            ResourceMode::Yolo => "yolo",
        }
    }
}

// ---------------------------------------------------------------------------
// Operation entry point (CLI, served RPC, native Operations UI)
// ---------------------------------------------------------------------------

pub(crate) fn operation(input: &Value) -> R<Value> {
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
        "configure" => action_configure(input),
        "reset" => action_reset(),
        "stream" => action_stream(input),
        other => Err(format!(
            "Unknown stream_broadcast_delay action {other:?} (expected stream, configure, status, or reset)"
        )),
    }
}

fn action_status() -> R<Value> {
    let state = load_state();
    let live = live_status_snapshot();
    // Prefer active live status when packets have flowed in this process, else persisted status.
    let status = if live.packets_enqueued > 0
        || live.buffered_packets > 0
        || live.configured_delay_ms != 0
        || live.enabled
    {
        live
    } else {
        let mut s = state.last_status.clone();
        s.enabled = state.config.enabled;
        s.configured_delay_ms = state.config.delay_ms;
        s.memory_limit_bytes = state.config.memory_limit_bytes;
        s.effective_memory_limit_bytes = state.config.effective_memory_limit_bytes().unwrap_or(0);
        s.stop_behavior = state.config.stop_behavior;
        s.flush_pace = state.config.flush_pace;
        s.preserve_sync = state.config.preserve_sync;
        s.yolo = state.config.effective_yolo();
        s
    };
    let workers = effective_workers(state.workers);
    Ok(json!({
        "ok": true,
        "operation": "stream_broadcast_delay",
        "action": "status",
        "config": state.config.to_json(),
        "status": status.to_json(),
        "workers": state.workers,
        "effective_workers": workers,
        "available_cores": available_cores(),
        "resource_mode": active_resource_mode(state.config.yolo),
        "last_endpoint": state.last_endpoint,
        "last_run": state.last_run_summary,
        "local_preview_immediate": true,
        "local_recording_immediate": true,
        "unrelated_sources_blocked": false,
    }))
}

fn action_configure(input: &Value) -> R<Value> {
    let mut state = load_state();
    apply_config_overrides(&mut state, input)?;
    let status = BroadcastDelayStatus::from_config(&state.config);
    state.last_status = status.clone();
    reset_live_status(&state.config);
    save_state(&state)?;

    let workers = effective_workers(state.workers);
    Ok(json!({
        "ok": true,
        "operation": "stream_broadcast_delay",
        "action": "configure",
        "config": state.config.to_json(),
        "status": status.to_json(),
        "fps": state.fps,
        "frame_count": state.frame_count,
        "pacing_ms": state.pacing_ms,
        "video_bitrate_kbps": state.video_bitrate_kbps,
        "audio_bitrate_kbps": state.audio_bitrate_kbps,
        "keyframe_interval_seconds": state.keyframe_interval_seconds,
        "workers": state.workers,
        "effective_workers": workers,
        "available_cores": available_cores(),
        "resource_mode": active_resource_mode(state.config.yolo),
    }))
}

fn action_reset() -> R<Value> {
    let state = PersistedBroadcastDelay {
        config: BroadcastDelayConfig::default(),
        fps: 0,
        frame_count: 0,
        pacing_ms: 0,
        video_bitrate_kbps: 1500,
        audio_bitrate_kbps: 128,
        keyframe_interval_seconds: 1,
        workers: 0,
        last_endpoint: None,
        last_status: BroadcastDelayStatus::default(),
        last_run_summary: None,
    };
    reset_live_status(&state.config);
    save_state(&state)?;
    Ok(json!({
        "ok": true,
        "operation": "stream_broadcast_delay",
        "action": "reset",
        "config": state.config.to_json(),
        "status": state.last_status.to_json(),
        "workers": 0,
        "effective_workers": available_cores(),
        "available_cores": available_cores(),
        "resource_mode": active_resource_mode(false),
    }))
}

fn action_stream(input: &Value) -> R<Value> {
    let mut run_state = load_state();
    apply_config_overrides(&mut run_state, input)?;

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
    let media = load_media_source(
        Path::new(source_raw),
        audio_source_opt.as_deref(),
        run_state.fps,
        run_state.frame_count,
    )?;

    let width = media.width;
    let height = media.height;
    let fps = media.fps.max(1);
    let total_frames = media.frames_rgb.len();
    let pacing_ms = if run_state.pacing_ms > 0 {
        u64::from(run_state.pacing_ms)
    } else {
        (1_000 / u64::from(fps)).max(10)
    };
    let gop = fps
        .saturating_mul(run_state.keyframe_interval_seconds.max(1))
        .max(1);

    // Parallel multicore RGB24 -> YUV420p preparation across effective_workers.
    let yuv_frames = prepare_yuv_frames_multicore(&media.frames_rgb, width, height, eff_workers)?;

    // Configure multicore pure-Rust CABAC H.264 encoder.
    let mut h264_cfg = H264EncoderConfig::new(
        width,
        height,
        fps,
        run_state.video_bitrate_kbps.max(1),
    );
    h264_cfg.keyframe_interval = gop;
    h264_cfg.b_frames = 0;
    let mut h264 = RealH264Encoder::with_config(h264_cfg);
    h264.set_frame_rate(fps, 1);
    h264.mv_track_threads = eff_workers;
    let avcc_record = h264.avcc_record();
    let sps_pps = (h264.sps_nal().to_vec(), h264.pps_nal().to_vec());
    let topo = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());

    // Connect real streaming transport to receiver.
    let wire_bytes = Arc::new(Mutex::new(0u64));
    let audio_kbps = run_state.audio_bitrate_kbps.clamp(32, 576);
    let transport_sink: MeteredTransportSink = match &endpoint {
        Endpoint::Rtmp { .. } | Endpoint::Rtmps { .. } => {
            let meta = RtmpStreamMetadata {
                width: width as u32,
                height: height as u32,
                fps,
                video_bitrate_kbps: run_state.video_bitrate_kbps.max(1),
                audio_bitrate_kbps: audio_kbps,
                video_codec: RtmpVideoCodec::H264,
            };
            let sink = RtmpStreamSink::connect_with_metadata_and_audio_tracks(
                &endpoint,
                StreamTracks::BOTH,
                meta,
                RtmpAudioMode::AacLc,
                1,
                DEFAULT_TRANSPORT_TIMEOUT,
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
                DEFAULT_TRANSPORT_TIMEOUT,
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
                DEFAULT_TRANSPORT_TIMEOUT,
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
                run_state.video_bitrate_kbps.max(1),
                bearer,
                feedback,
                DEFAULT_TRANSPORT_TIMEOUT,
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
    let samples_per_frame = (48_000 / fps as usize).max(960);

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
    let mut peak_live_status = delayed_sink.status_snapshot();

    // Send initial codec config packet into the streaming delay buffer.
    delayed_sink.write_packet(&Packet {
        kind: PacketKind::Config,
        pts_ms: 0,
        bytes: avcc_record.clone(),
    })?;

    for idx in 0..total_frames {
        let scheduled_ms = (idx as u64).saturating_mul(pacing_ms);
        let elapsed_ms = session_start.elapsed().as_millis() as u64;
        if scheduled_ms > elapsed_ms {
            thread::sleep(Duration::from_millis(scheduled_ms - elapsed_ms));
        }

        let frame_now_ms = session_start.elapsed().as_millis() as u64;
        let pts_ms = (idx as u64).saturating_mul(1_000) / u64::from(fps);

        // 1. Local Preview: IMMEDIATE (never delayed).
        if first_preview_offset_ms.is_none() {
            first_preview_offset_ms = Some(frame_now_ms);
            if let Some(ref preview_path) = preview_output_opt {
                preview_bytes_written =
                    write_preview_png(preview_path, width, height, &media.frames_rgb[idx])?;
                preview_written_offset_ms = Some(session_start.elapsed().as_millis() as u64);
            }
        }
        last_preview_offset_ms = Some(frame_now_ms);
        preview_frames = preview_frames.saturating_add(1);

        // 2. Encode video frame + slice synchronized audio block.
        let (ref y, ref u, ref v) = yuv_frames[idx];
        let force_key = idx == 0 || (idx as u32) % gop == 0;
        let (compressed, _receipt) =
            h264.encode_yuv420p(&topo, y, u, v, pts_ms.saturating_mul(1_000), force_key);
        let pcm_i16 = slice_audio_pcm_i16(&media.audio_48k_stereo_i16, idx, samples_per_frame);
        let pcm_bytes = pcm_i16_to_le_bytes(&pcm_i16);

        // 3. Local Recording: IMMEDIATE (never delayed).
        if let Some((ref mut writer, audio_track, ref mut rec_aac, _)) = local_recorder {
            writer.write_video_sample(&compressed.avcc_sample, compressed.keyframe)?;
            record_video_packets = record_video_packets.saturating_add(1);
            for aac_frame in rec_aac.push(&pcm_i16) {
                writer.set_audio_frame_samples(audio_track, aac_frame.samples_per_channel as u32);
                writer.write_audio_sample(audio_track, &aac_frame.data)?;
                record_audio_packets = record_audio_packets.saturating_add(1);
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
        delayed_sink.write_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms,
            bytes: pcm_bytes,
        })?;
        audio_packets_encoded = audio_packets_encoded.saturating_add(1);

        let snap = delayed_sink.status_snapshot();
        if snap.buffered_duration_ms > peak_live_status.buffered_duration_ms
            || snap.buffered_bytes > peak_live_status.buffered_bytes
        {
            peak_live_status = snap;
        }
    }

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
        "audio_packets_encoded": audio_packets_encoded,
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

    run_state.last_endpoint = Some(redacted_endpoint);
    run_state.last_status = final_status;
    run_state.last_run_summary = Some(summary.clone());
    save_state(&run_state)?;

    Ok(summary)
}
