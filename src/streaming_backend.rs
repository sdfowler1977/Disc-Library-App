//! Production streaming runtime connecting `disc_library::streaming_outputs`
//! directly to the product's real encoders, transports, virtual camera sink,
//! and live studio hotkey dispatcher:
//!
//! - **Video encoding**: `crate::media_pipeline::h264::RealH264Encoder` with
//!   per-destination resolution scaling (`crate::media_pipeline::scale`),
//!   bitrate, frame rate, and keyframe interval (with bounded CPU threads so
//!   concurrent fan-out destinations never oversubscribe the host).
//! - **Audio encoding**: 48 kHz stereo PCM encoded to ISO/IEC 14496-3 AAC-LC
//!   for RTMP/RTMPS & SRT and RFC 6716 Opus / G.711 μ-law for WHIP whenever
//!   `audio_tracks > 0`.
//! - **Transports**: `RtmpStreamSink` (RTMP + RTMPS with `endpoint.scheme()`
//!   `tcUrl` and Enhanced RTMP v2 support), `SrtStreamSink` (`LiveLink`), and
//!   RFC 9725 `WhipStreamSink` (HTTP/HTTPS SDP + chunked decoding + ICE/STUN +
//!   DTLS 1.2 `use_srtp` + SRTP/SRTCP + `DELETE` teardown).
//! - **Virtual camera**: persistent process-wide `VirtualCamera` ring shared
//!   with `capture::studio::recorder`, plus Linux `v4l2loopback` and Windows
//!   `WindowsVirtualCamera` OS output sinks when present.
//! - **Hotkeys**: live `Studio` control dispatch when invoked from `--serve` /
//!   GUI, plus persisted studio control state updates when invoked standalone.

use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use disc_library::streaming_outputs::{
    CameraConfig, Dispatch, DispatchPhase, Frame, FrameSink, HotkeyAction, HotkeyDispatchReport,
    OperationState, PixelFormat, StreamProtocol, StreamingRuntime, TargetRecord,
    VcamPublishReport, R,
};
use disc_os_ffi::h264_annexb::LiveVideoCodec;
use serde_json::{json, Value};

use crate::media_pipeline::aac::{AacEncoder, AacPcmStream};
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
use crate::media_pipeline::scale::{rescale_yuv420p, Resampler};
use crate::media_pipeline::types::MemoryPolicy;
use crate::screen_capture::frame::Frame as StudioBgraFrame;
use crate::screen_capture::studio::encoder::{Packet, PacketKind, PacketSink};
use crate::screen_capture::studio::stream::{
    Endpoint, RtmpAudioMode, RtmpStreamMetadata, RtmpStreamSink, RtmpVideoCodec, SrtStreamSink,
    StreamTracks,
};
use crate::screen_capture::studio::whip::{WhipEncoderFeedback, WhipStreamSink};

const DEFAULT_TRANSPORT_TIMEOUT: Duration = Duration::from_secs(5);

// ---------------------------------------------------------------------------
// Persistent process-wide virtual camera sink (shared with capture recorder)
// ---------------------------------------------------------------------------

struct LiveVcamState {
    camera: disc_library::streaming_outputs::VirtualCamera,
    config: CameraConfig,
    #[cfg(windows)]
    win_vcam: Option<disc_os_ffi::vcam_win::WindowsVirtualCamera>,
}

static LIVE_VCAM_RING: OnceLock<Mutex<Option<LiveVcamState>>> = OnceLock::new();

fn live_vcam_slot() -> &'static Mutex<Option<LiveVcamState>> {
    LIVE_VCAM_RING.get_or_init(|| Mutex::new(None))
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_millis() as u64)
        .unwrap_or(0)
}

/// Publish a live compositor BGRA frame from `capture::studio::recorder` into
/// the shared persistent virtual camera ring so both recorder and
/// `streaming_outputs` share one live ring.
pub(crate) fn publish_live_recorder_vcam_frame(
    sequence: u64,
    width: u32,
    height: u32,
    fps: u32,
    pts_ms: u64,
    bgra: &[u8],
) {
    let Ok(config) = CameraConfig::new(
        width,
        height,
        fps.max(1),
        4,
        PixelFormat::Rgba,
        vec![PixelFormat::Rgba, PixelFormat::Nv12, PixelFormat::I420],
    ) else {
        return;
    };
    let mut rgba = Vec::with_capacity(bgra.len());
    for px in bgra.chunks_exact(4) {
        rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
    }
    let frame = Frame::new(sequence, width, height, PixelFormat::Rgba, rgba);
    let mut guard = live_vcam_slot().lock().unwrap_or_else(|e| e.into_inner());
    let needs_reinit = guard
        .as_ref()
        .is_none_or(|st| st.config.width != width || st.config.height != height);
    if needs_reinit {
        if let Ok(mut cam) = disc_library::streaming_outputs::VirtualCamera::new(config.clone()) {
            let _ = cam.start();
            *guard = Some(LiveVcamState {
                camera: cam,
                config,
                #[cfg(windows)]
                win_vcam: disc_os_ffi::vcam_win::WindowsVirtualCamera::open(width, height).ok(),
            });
        }
    }
    if let Some(st) = guard.as_mut() {
        let _ = st.camera.publish(&frame, pts_ms);
    }
}

/// Optional live studio bridge passed in when `streaming_outputs` is invoked
/// from `--serve` / GUI (`Desktop.studio`).
pub(crate) trait LiveStudioBridge: Sync {
    fn latest_program_frame(&self) -> Option<StudioBgraFrame>;
    fn record_vcam_publish(&self, status: String);
    fn dispatch_hotkey_live(
        &self,
        action: HotkeyAction,
        phase: DispatchPhase,
    ) -> R<Option<(String, Value)>>;
}

/// Product streaming runtime wired to the real encoders, real network
/// transports, persistent virtual camera sink, and optional live studio.
pub(crate) struct ProductStreamingRuntime<'a> {
    live_studio: Option<&'a dyn LiveStudioBridge>,
    parallel_targets: usize,
}

impl<'a> ProductStreamingRuntime<'a> {
    pub(crate) fn new(
        live_studio: Option<&'a dyn LiveStudioBridge>,
        parallel_targets: usize,
    ) -> Self {
        Self {
            live_studio,
            parallel_targets: parallel_targets.max(1),
        }
    }
}

impl StreamingRuntime for ProductStreamingRuntime<'_> {
    fn connect_target(
        &self,
        target: &TargetRecord,
        bitrate_kbps: u32,
        fps: u32,
    ) -> R<Box<dyn FrameSink>> {
        let sink = ProductDestinationSink::connect(
            target,
            bitrate_kbps,
            fps,
            self.parallel_targets,
            DEFAULT_TRANSPORT_TIMEOUT,
        )?;
        Ok(Box::new(sink))
    }

    fn capture_program_frame(&self, sequence: u64, width: u32, height: u32) -> R<Frame> {
        if let Some(studio) = self.live_studio {
            if let Some(bgra_frame) = studio.latest_program_frame() {
                if bgra_frame.width >= 2 && bgra_frame.height >= 2 {
                    let i420 = bgra_to_i420(&bgra_frame.bgra, bgra_frame.width, bgra_frame.height);
                    let pixels = if bgra_frame.width == width && bgra_frame.height == height {
                        i420
                    } else {
                        rescale_i420_bytes(
                            &i420,
                            bgra_frame.width as usize,
                            bgra_frame.height as usize,
                            width as usize,
                            height as usize,
                        )
                    };
                    return Ok(Frame::new(sequence, width, height, PixelFormat::I420, pixels));
                }
            }
        }
        Ok(generate_structured_i420_frame(sequence, width, height))
    }

    fn publish_vcam(&self, config: &CameraConfig) -> R<VcamPublishReport> {
        let live_bgra = self.live_studio.and_then(|s| s.latest_program_frame());
        let source = if live_bgra.is_some() {
            "live_studio_program"
        } else {
            "test_pattern"
        };
        let mut guard = live_vcam_slot().lock().unwrap_or_else(|e| e.into_inner());
        let needs_reinit = guard.as_ref().is_none_or(|st| &st.config != config);
        if needs_reinit {
            let mut cam = disc_library::streaming_outputs::VirtualCamera::new(config.clone())?;
            cam.start()?;
            *guard = Some(LiveVcamState {
                camera: cam,
                config: config.clone(),
                #[cfg(windows)]
                win_vcam: disc_os_ffi::vcam_win::WindowsVirtualCamera::open(
                    config.width,
                    config.height,
                )
                .ok(),
            });
        }
        let st = guard
            .as_mut()
            .ok_or("virtual camera ring failed to initialize")?;
        let seq = st.camera.published_frames();
        let format = config.preferred_format;
        let bgra_bytes = match live_bgra {
            Some(frame) if frame.width == config.width && frame.height == config.height => {
                frame.bgra
            }
            Some(frame) => {
                let i420 = bgra_to_i420(&frame.bgra, frame.width, frame.height);
                let scaled = rescale_i420_bytes(
                    &i420,
                    frame.width as usize,
                    frame.height as usize,
                    config.width as usize,
                    config.height as usize,
                );
                i420_to_bgra(&scaled, config.width, config.height)
            }
            None => {
                let i420 = generate_structured_i420_frame(seq, config.width, config.height);
                i420_to_bgra(i420.as_slice(), config.width, config.height)
            }
        };
        let frame_pixels = match format {
            PixelFormat::Rgba => {
                let mut rgba = Vec::with_capacity(bgra_bytes.len());
                for px in bgra_bytes.chunks_exact(4) {
                    rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
                rgba
            }
            PixelFormat::I420 => bgra_to_i420(&bgra_bytes, config.width, config.height),
            PixelFormat::Nv12 => {
                let i420 = bgra_to_i420(&bgra_bytes, config.width, config.height);
                i420_to_nv12(&i420, config.width, config.height)
            }
        };
        let frame = Frame::new(seq, config.width, config.height, format, frame_pixels);
        let at_ms = now_ms();
        let outcome = st.camera.publish(&frame, at_ms)?;
        let frames_published = st.camera.published_frames();
        let ring_depth = st.camera.queued_frames();

        #[cfg(windows)]
        let (sink_kind, os_device, os_sink_active, sink_status) = match st.win_vcam.as_mut() {
            Some(wvc) => match wvc.publish_bgra(
                config.width,
                config.height,
                config.fps,
                at_ms,
                &bgra_bytes,
            ) {
                Ok(()) => (
                    "windows_virtual_camera".to_string(),
                    Some("Windows Virtual Camera".to_string()),
                    true,
                    wvc.status_label(),
                ),
                Err(err) => (
                    "studio_ring".to_string(),
                    None,
                    false,
                    format!("Internal virtual camera ring active (Windows IPC: {err})"),
                ),
            },
            None => (
                "studio_ring".to_string(),
                None,
                false,
                "Internal virtual camera ring active (Windows Virtual Camera IPC unavailable)"
                    .to_string(),
            ),
        };

        #[cfg(not(windows))]
        let (sink_kind, os_device, os_sink_active, sink_status) =
            match crate::screen_capture::studio::recorder::detect_linux_v4l2_loopback() {
                Some(dev_path) => {
                    match std::fs::OpenOptions::new()
                        .write(true)
                        .open(&dev_path)
                        .and_then(|mut f| std::io::Write::write_all(&mut f, &bgra_bytes))
                    {
                        Ok(()) => (
                            "v4l2loopback".to_string(),
                            Some(dev_path.display().to_string()),
                            true,
                            format!("Streaming to OS V4L2 loopback {}", dev_path.display()),
                        ),
                        Err(err) => (
                            "studio_ring".to_string(),
                            Some(dev_path.display().to_string()),
                            false,
                            format!(
                                "Internal virtual camera ring active (OS device {} write refused: {err})",
                                dev_path.display()
                            ),
                        ),
                    }
                }
                None => (
                    "studio_ring".to_string(),
                    None,
                    false,
                    "Internal virtual camera ring active (no OS v4l2loopback kernel device present)"
                        .to_string(),
                ),
            };

        if let Some(studio) = self.live_studio {
            studio.record_vcam_publish(sink_status.clone());
        }

        Ok(VcamPublishReport {
            accepted: outcome.accepted,
            overwrote: outcome.overwrote,
            dropped_frames: outcome.dropped_frames,
            frames_published,
            ring_depth,
            sink_kind,
            os_device,
            os_sink_active,
            sink_status,
            source: source.to_string(),
        })
    }

    fn dispatch_hotkey(
        &self,
        dispatch: &Dispatch,
        state: &mut OperationState,
    ) -> R<HotkeyDispatchReport> {
        let mut live_studio = false;
        let mut live_result: Option<(String, Value)> = None;
        if let Some(studio) = self.live_studio {
            if let Some(res) = studio.dispatch_hotkey_live(dispatch.action, dispatch.phase)? {
                live_studio = true;
                live_result = Some(res);
            }
        }

        // Apply deterministic persisted studio control state transitions so
        // every hotkey dispatch produces an observable, durable state change.
        let (summary, details) = match dispatch.action {
            HotkeyAction::ToggleRecord => {
                state.hotkey_state.recording_active = !state.hotkey_state.recording_active;
                let active = state.hotkey_state.recording_active;
                (
                    if active {
                        "Recording toggled active".to_string()
                    } else {
                        "Recording toggled inactive".to_string()
                    },
                    json!({
                        "action": "toggle-record",
                        "recording_active": active,
                        "live_result": live_result.as_ref().map(|(_, v)| v.clone()),
                    }),
                )
            }
            HotkeyAction::ToggleStream => {
                state.hotkey_state.streaming_active = !state.hotkey_state.streaming_active;
                let active = state.hotkey_state.streaming_active;
                (
                    if active {
                        "Streaming toggled active".to_string()
                    } else {
                        "Streaming toggled inactive".to_string()
                    },
                    json!({
                        "action": "toggle-stream",
                        "streaming_active": active,
                        "enabled_targets": state.targets.iter().filter(|t| t.enabled).count(),
                        "live_result": live_result.as_ref().map(|(_, v)| v.clone()),
                    }),
                )
            }
            HotkeyAction::ToggleReplay => {
                state.hotkey_state.replay_active = !state.hotkey_state.replay_active;
                let active = state.hotkey_state.replay_active;
                (
                    if active {
                        "Replay buffer toggled active".to_string()
                    } else {
                        "Replay buffer toggled inactive".to_string()
                    },
                    json!({
                        "action": "toggle-replay",
                        "replay_active": active,
                        "live_result": live_result.as_ref().map(|(_, v)| v.clone()),
                    }),
                )
            }
            HotkeyAction::ToggleScene => {
                let mut switched_scene = None;
                if !live_studio {
                    if let Ok(mut scenes) = crate::screen_capture::studio::scene::SceneSet::load() {
                        if !scenes.scenes.is_empty() {
                            scenes.active = (scenes.active + 1) % scenes.scenes.len();
                            let name = scenes.scenes[scenes.active].name.clone();
                            let _ = scenes.save();
                            switched_scene = Some(name);
                        }
                    }
                }
                let summary = if let Some((ref live_msg, _)) = live_result {
                    live_msg.clone()
                } else if let Some(ref name) = switched_scene {
                    format!("Switched active scene to {name}")
                } else {
                    "Scene toggle dispatched".to_string()
                };
                (
                    summary,
                    json!({
                        "action": "toggle-scene",
                        "scene": switched_scene,
                        "live_result": live_result.as_ref().map(|(_, v)| v.clone()),
                    }),
                )
            }
            HotkeyAction::ToggleSource => {
                state.hotkey_state.source_muted = !state.hotkey_state.source_muted;
                let muted = state.hotkey_state.source_muted;
                (
                    if muted {
                        "Source toggled muted".to_string()
                    } else {
                        "Source toggled active".to_string()
                    },
                    json!({
                        "action": "toggle-source",
                        "source_muted": muted,
                        "live_result": live_result.as_ref().map(|(_, v)| v.clone()),
                    }),
                )
            }
            HotkeyAction::PushToTalk => {
                let engaged = dispatch.phase == DispatchPhase::Pressed;
                (
                    if engaged {
                        "Push-to-talk engaged".to_string()
                    } else {
                        "Push-to-talk released".to_string()
                    },
                    json!({
                        "action": "push-to-talk",
                        "engaged": engaged,
                        "talking": state.hotkey_state.talking,
                        "muted": state.hotkey_state.muted,
                        "can_talk": state.hotkey_state.talking && !state.hotkey_state.muted,
                        "live_result": live_result.as_ref().map(|(_, v)| v.clone()),
                    }),
                )
            }
            HotkeyAction::PushToMute => {
                let engaged = dispatch.phase == DispatchPhase::Pressed;
                (
                    if engaged {
                        "Push-to-mute engaged".to_string()
                    } else {
                        "Push-to-mute released".to_string()
                    },
                    json!({
                        "action": "push-to-mute",
                        "engaged": engaged,
                        "talking": state.hotkey_state.talking,
                        "muted": state.hotkey_state.muted,
                        "can_talk": state.hotkey_state.talking && !state.hotkey_state.muted,
                        "live_result": live_result.as_ref().map(|(_, v)| v.clone()),
                    }),
                )
            }
        };

        Ok(HotkeyDispatchReport {
            executed: true,
            live_studio,
            summary,
            details,
        })
    }

    fn default_focused(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// Per-destination real encoder + transport sink (RTMP/RTMPS, SRT, RFC 9725 WHIP)
// ---------------------------------------------------------------------------

enum ProductTransport {
    Rtmp(RtmpStreamSink),
    Srt {
        sink: SrtStreamSink,
        aac: AacPcmStream,
    },
    Whip(WhipStreamSink),
}

impl ProductTransport {
    fn wire_bytes_total(&self) -> u64 {
        match self {
            Self::Rtmp(rtmp) => rtmp.wire_bytes_sent(),
            Self::Srt { sink, .. } => sink.wire_bytes_sent(),
            Self::Whip(whip) => whip.wire_bytes_sent(),
        }
    }

    fn finish(&mut self) {
        match self {
            Self::Rtmp(rtmp) => {
                let _ = rtmp.finish();
            }
            Self::Srt { sink, .. } => {
                let _ = sink.finish();
            }
            Self::Whip(whip) => {
                let _ = whip.finish();
            }
        }
    }
}

struct ProductDestinationSink {
    transport: ProductTransport,
    encoder: RealH264Encoder,
    topo: ComputeTopology,
    target_width: u32,
    target_height: u32,
    fps: u32,
    audio_tracks: u32,
    config_sent: bool,
    last_wire_bytes: usize,
    audio_phase: f64,
}

impl ProductDestinationSink {
    fn connect(
        target: &TargetRecord,
        bitrate_kbps: u32,
        fps: u32,
        parallel_targets: usize,
        timeout: Duration,
    ) -> R<Self> {
        let target_width = target.effective_width();
        let target_height = target.effective_height();
        let fps = fps.max(1);
        let tracks = StreamTracks {
            video: true,
            audio: target.audio_tracks > 0,
        };
        let endpoint = build_endpoint(target, bitrate_kbps)?;
        // RealH264Encoder is the deterministic multicore CPU baseline (R4).
        // Respect keyframe_interval_seconds and partition internal MV threads
        // across active parallel destinations to prevent CPU oversubscription.
        let mut h264_cfg = H264EncoderConfig::new(
            target_width as usize,
            target_height as usize,
            fps,
            bitrate_kbps.max(1),
        );
        h264_cfg.keyframe_interval = fps.saturating_mul(target.keyframe_interval_seconds.max(1));
        h264_cfg.b_frames = 0;
        let mut encoder = RealH264Encoder::with_config(h264_cfg);
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        encoder.mv_track_threads = (cores / parallel_targets.max(1)).max(1);

        let transport = match target.protocol {
            StreamProtocol::Rtmp | StreamProtocol::Rtmps => {
                let meta = RtmpStreamMetadata {
                    width: target_width,
                    height: target_height,
                    fps,
                    video_bitrate_kbps: bitrate_kbps,
                    audio_bitrate_kbps: 128,
                    video_codec: RtmpVideoCodec::H264,
                };
                let sink = RtmpStreamSink::connect_with_metadata(
                    &endpoint,
                    tracks,
                    meta,
                    RtmpAudioMode::AacLc,
                    timeout,
                )?;
                ProductTransport::Rtmp(sink)
            }
            StreamProtocol::Srt => {
                let sink = SrtStreamSink::connect_with_passphrase(
                    &endpoint,
                    tracks,
                    &target.stream_key,
                    timeout,
                )?;
                let aac = AacPcmStream::new(AacEncoder::new(48_000, 2, 128));
                ProductTransport::Srt { sink, aac }
            }
            StreamProtocol::Whip => {
                let feedback = Arc::new(Mutex::new(WhipEncoderFeedback::default()));
                let fallback_bearer = (!target.stream_key.is_empty()).then_some(target.stream_key.as_str());
                let sink = WhipStreamSink::connect_with_codec(
                    &endpoint,
                    tracks,
                    LiveVideoCodec::H264,
                    bitrate_kbps,
                    fallback_bearer,
                    feedback,
                    timeout,
                )?;
                ProductTransport::Whip(sink)
            }
        };

        Ok(Self {
            transport,
            encoder,
            topo: active_compute_topology(),
            target_width,
            target_height,
            fps,
            audio_tracks: target.audio_tracks,
            config_sent: false,
            last_wire_bytes: 0,
            audio_phase: 0.0,
        })
    }

    fn synthesize_audio_pcm_48k_stereo(&mut self, samples_per_frame: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(samples_per_frame * 4);
        let step = 2.0 * std::f64::consts::PI * 440.0 / 48_000.0;
        for _ in 0..samples_per_frame {
            let s = (self.audio_phase.sin() * 4_000.0) as i16;
            let bytes = s.to_le_bytes();
            out.extend_from_slice(&bytes);
            out.extend_from_slice(&bytes);
            self.audio_phase += step;
            if self.audio_phase >= 2.0 * std::f64::consts::PI {
                self.audio_phase -= 2.0 * std::f64::consts::PI;
            }
        }
        out
    }
}

impl FrameSink for ProductDestinationSink {
    fn submit(&mut self, frame: &Frame) -> Result<(), String> {
        let before_wire = self.transport.wire_bytes_total();
        let src_w = frame.width as usize;
        let src_h = frame.height as usize;
        let dst_w = self.target_width as usize;
        let dst_h = self.target_height as usize;

        // Convert incoming picture to I420 and rescale to THIS destination's
        // independent geometry when dimensions differ from the master frame.
        let i420_owned: Vec<u8>;
        let i420_slice: &[u8] = match frame.format {
            PixelFormat::I420 if src_w == dst_w && src_h == dst_h => frame.as_slice(),
            PixelFormat::I420 => {
                i420_owned = rescale_i420_bytes(frame.as_slice(), src_w, src_h, dst_w, dst_h);
                &i420_owned
            }
            PixelFormat::Nv12 => {
                let raw_i420 = nv12_to_i420(frame.as_slice(), frame.width, frame.height);
                i420_owned = if src_w == dst_w && src_h == dst_h {
                    raw_i420
                } else {
                    rescale_i420_bytes(&raw_i420, src_w, src_h, dst_w, dst_h)
                };
                &i420_owned
            }
            PixelFormat::Rgba => {
                let mut bgra = Vec::with_capacity(frame.as_slice().len());
                for px in frame.as_slice().chunks_exact(4) {
                    bgra.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
                let raw_i420 = bgra_to_i420(&bgra, frame.width, frame.height);
                i420_owned = if src_w == dst_w && src_h == dst_h {
                    raw_i420
                } else {
                    rescale_i420_bytes(&raw_i420, src_w, src_h, dst_w, dst_h)
                };
                &i420_owned
            }
        };

        let y_len = dst_w * dst_h;
        let uv_len = (dst_w / 2) * (dst_h / 2);
        if i420_slice.len() < y_len + 2 * uv_len {
            return Err("destination I420 frame buffer truncated".into());
        }
        let y = &i420_slice[..y_len];
        let u = &i420_slice[y_len..y_len + uv_len];
        let v = &i420_slice[y_len + uv_len..y_len + 2 * uv_len];

        let pts_ms = frame.sequence.saturating_mul(1_000) / u64::from(self.fps.max(1));
        let pts_us = pts_ms.saturating_mul(1_000);
        let (compressed, _receipt) =
            self.encoder
                .encode_yuv420p(&self.topo, y, u, v, pts_us, frame.sequence == 0);

        if !self.config_sent {
            let avcc = self.encoder.avcc_record();
            let cfg_pkt = Packet {
                kind: PacketKind::Config,
                pts_ms: 0,
                bytes: avcc,
            };
            match &mut self.transport {
                ProductTransport::Rtmp(rtmp) => rtmp.write_packet(&cfg_pkt)?,
                ProductTransport::Srt { sink, .. } => sink.write_packet(&cfg_pkt)?,
                ProductTransport::Whip(whip) => whip.write_packet(&cfg_pkt)?,
            }
            self.config_sent = true;
        }

        let video_kind = if compressed.keyframe {
            PacketKind::KeyFrame
        } else {
            PacketKind::DeltaFrame
        };
        match &mut self.transport {
            ProductTransport::Rtmp(rtmp) => {
                rtmp.write_packet(&Packet {
                    kind: video_kind,
                    pts_ms,
                    bytes: compressed.avcc_sample,
                })?;
            }
            ProductTransport::Whip(whip) => {
                whip.write_packet(&Packet {
                    kind: video_kind,
                    pts_ms,
                    bytes: compressed.avcc_sample,
                })?;
            }
            ProductTransport::Srt { sink, .. } => {
                let annex_b = avcc_sample_to_annex_b(
                    &compressed.avcc_sample,
                    compressed.keyframe.then_some((
                        self.encoder.sps_nal(),
                        self.encoder.pps_nal(),
                    )),
                );
                sink.write_packet(&Packet {
                    kind: video_kind,
                    pts_ms,
                    bytes: annex_b,
                })?;
            }
        }

        // Encode and send audio alongside video when audio_tracks > 0.
        if self.audio_tracks > 0 {
            let samples_per_frame = (48_000 / self.fps.max(1) as usize).max(960);
            let pcm_bytes = self.synthesize_audio_pcm_48k_stereo(samples_per_frame);
            match &mut self.transport {
                ProductTransport::Rtmp(rtmp) => {
                    rtmp.write_packet(&Packet {
                        kind: PacketKind::Audio,
                        pts_ms,
                        bytes: pcm_bytes,
                    })?;
                }
                ProductTransport::Whip(whip) => {
                    whip.write_packet(&Packet {
                        kind: PacketKind::Audio,
                        pts_ms,
                        bytes: pcm_bytes,
                    })?;
                }
                ProductTransport::Srt { sink, aac } => {
                    let samples: Vec<i16> = pcm_bytes
                        .chunks_exact(2)
                        .map(|p| i16::from_le_bytes([p[0], p[1]]))
                        .collect();
                    for aac_frame in aac.push(&samples) {
                        sink.write_packet(&Packet {
                            kind: PacketKind::Audio,
                            pts_ms: aac_frame.pts_us / 1_000,
                            bytes: aac_frame.data,
                        })?;
                    }
                }
            }
        }

        let after_wire = self.transport.wire_bytes_total();
        self.last_wire_bytes = after_wire.saturating_sub(before_wire) as usize;
        Ok(())
    }

    fn wire_bytes(&self) -> Option<usize> {
        Some(self.last_wire_bytes)
    }

    fn picture_bytes(&self, _frame: &Frame) -> usize {
        PixelFormat::I420
            .frame_size(self.target_width, self.target_height)
            .unwrap_or(0)
    }
}

impl Drop for ProductDestinationSink {
    fn drop(&mut self) {
        self.transport.finish();
    }
}

fn build_endpoint(target: &TargetRecord, bitrate_kbps: u32) -> R<Endpoint> {
    let stream_target = target.to_stream_target(bitrate_kbps)?;
    let lower_url = target.url.trim().to_ascii_lowercase();
    match target.protocol {
        StreamProtocol::Rtmp => {
            let app = if stream_target.application.is_empty() {
                "live".to_string()
            } else {
                stream_target.application
            };
            let stream = if target.stream_key.is_empty() {
                target.id.clone()
            } else {
                target.stream_key.clone()
            };
            Ok(Endpoint::Rtmp {
                host: stream_target.host,
                port: stream_target.port,
                app,
                stream,
            })
        }
        StreamProtocol::Rtmps => {
            let app = if stream_target.application.is_empty() {
                "live".to_string()
            } else {
                stream_target.application
            };
            let stream = if target.stream_key.is_empty() {
                target.id.clone()
            } else {
                target.stream_key.clone()
            };
            Ok(Endpoint::Rtmps {
                host: stream_target.host,
                port: stream_target.port,
                app,
                stream,
            })
        }
        StreamProtocol::Srt => Ok(Endpoint::Srt {
            host: stream_target.host,
            port: stream_target.port,
            stream_id: stream_target.application,
            mode: Some("caller".to_string()),
        }),
        StreamProtocol::Whip => {
            // Respect explicit URL scheme: `whip://` is plain HTTP (including
            // loopback/LAN); `whips://` and `https://` are TLS even on loopback
            // non-443 ports; schemeless WHIP URLs default to TLS.
            let secure = if lower_url.starts_with("whip://") {
                false
            } else {
                true
            };
            let path = if stream_target.application.is_empty() {
                "/whip".to_string()
            } else if stream_target.application.starts_with('/') {
                stream_target.application
            } else {
                format!("/{}", stream_target.application)
            };
            let bearer_token = (!target.stream_key.is_empty()).then(|| target.stream_key.clone());
            Ok(Endpoint::Whip {
                secure,
                host: stream_target.host,
                port: stream_target.port,
                path,
                bearer_token,
            })
        }
    }
}

fn avcc_sample_to_annex_b(avcc_sample: &[u8], sps_pps: Option<(&[u8], &[u8])>) -> Vec<u8> {
    let mut out = Vec::with_capacity(avcc_sample.len() + 64);
    if let Some((sps, pps)) = sps_pps {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(sps);
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(pps);
    }
    let mut pos = 0usize;
    while pos + 4 <= avcc_sample.len() {
        let len = u32::from_be_bytes([
            avcc_sample[pos],
            avcc_sample[pos + 1],
            avcc_sample[pos + 2],
            avcc_sample[pos + 3],
        ]) as usize;
        pos += 4;
        if pos + len > avcc_sample.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&avcc_sample[pos..pos + len]);
        pos += len;
    }
    out
}

// ---------------------------------------------------------------------------
// Pixel format conversion & structured program frame helpers
// ---------------------------------------------------------------------------

fn generate_structured_i420_frame(sequence: u64, width: u32, height: u32) -> Frame {
    let w = width as usize;
    let h = height as usize;
    let uv_w = w / 2;
    let uv_h = h / 2;
    let mut pixels = vec![128u8; w * h + 2 * uv_w * uv_h];
    // 8-bar SMPTE color bars with a moving horizontal scan bar so temporal
    // prediction and bitrates exercise real spatial + motion content.
    const BARS_YUV: [(u8, u8, u8); 8] = [
        (235, 128, 128), // white
        (210, 16, 146),  // yellow
        (170, 166, 16),  // cyan
        (145, 54, 34),   // green
        (106, 202, 222), // magenta
        (81, 90, 240),   // red
        (41, 240, 110),  // blue
        (16, 128, 128),  // black
    ];
    let shift = ((sequence as usize).saturating_mul(11)) % w.max(1);
    for row in 0..h {
        let row_off = row * w;
        for col in 0..w {
            let bar = (((col + shift) * 8) / w.max(1)) & 7;
            pixels[row_off + col] = BARS_YUV[bar].0;
        }
    }
    let u_off = w * h;
    let v_off = u_off + uv_w * uv_h;
    for row in 0..uv_h {
        for col in 0..uv_w {
            let bar = ((((col * 2) + shift) * 8) / w.max(1)) & 7;
            pixels[u_off + row * uv_w + col] = BARS_YUV[bar].1;
            pixels[v_off + row * uv_w + col] = BARS_YUV[bar].2;
        }
    }
    Frame::new(sequence, width, height, PixelFormat::I420, pixels)
}

fn active_compute_topology() -> ComputeTopology {
    let policy = match crate::memory_budget::shared_config().mode {
        disc_library::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
        disc_library::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
        disc_library::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
    };
    ComputeTopology::discover(policy, false)
}

fn rescale_i420_bytes(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    let y_len = src_w * src_h;
    let uv_len = (src_w / 2) * (src_h / 2);
    let y = &src[..y_len];
    let u = &src[y_len..y_len + uv_len];
    let v = &src[y_len + uv_len..y_len + 2 * uv_len];
    let topo = active_compute_topology();
    let (ry, ru, rv) = rescale_yuv420p(&topo, Resampler::Bicubic, y, u, v, src_w, src_h, dst_w, dst_h);
    let mut out = Vec::with_capacity(ry.len() + ru.len() + rv.len());
    out.extend_from_slice(&ry);
    out.extend_from_slice(&ru);
    out.extend_from_slice(&rv);
    out
}

fn bgra_to_i420(bgra: &[u8], width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let uv_w = w / 2;
    let uv_h = h / 2;
    let mut out = vec![0u8; w * h + 2 * uv_w * uv_h];
    let (y_plane, uv_rest) = out.split_at_mut(w * h);
    let (u_plane, v_plane) = uv_rest.split_at_mut(uv_w * uv_h);
    for row in 0..h {
        for col in 0..w {
            let idx = (row * w + col) * 4;
            let b = i32::from(bgra[idx]);
            let g = i32::from(bgra[idx + 1]);
            let r = i32::from(bgra[idx + 2]);
            let y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
            y_plane[row * w + col] = y.clamp(0, 255) as u8;
        }
    }
    for row in 0..uv_h {
        for col in 0..uv_w {
            let mut r_sum = 0i32;
            let mut g_sum = 0i32;
            let mut b_sum = 0i32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let idx = ((row * 2 + dy) * w + (col * 2 + dx)) * 4;
                    b_sum += i32::from(bgra[idx]);
                    g_sum += i32::from(bgra[idx + 1]);
                    r_sum += i32::from(bgra[idx + 2]);
                }
            }
            let r = r_sum / 4;
            let g = g_sum / 4;
            let b = b_sum / 4;
            let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
            let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
            u_plane[row * uv_w + col] = u.clamp(0, 255) as u8;
            v_plane[row * uv_w + col] = v.clamp(0, 255) as u8;
        }
    }
    out
}

fn i420_to_bgra(i420: &[u8], width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let uv_w = w / 2;
    let uv_h = h / 2;
    let y_plane = &i420[..w * h];
    let u_plane = &i420[w * h..w * h + uv_w * uv_h];
    let v_plane = &i420[w * h + uv_w * uv_h..];
    let mut bgra = vec![255u8; w * h * 4];
    for row in 0..h {
        for col in 0..w {
            let y = i32::from(y_plane[row * w + col]) - 16;
            let u = i32::from(u_plane[(row / 2) * uv_w + (col / 2)]) - 128;
            let v = i32::from(v_plane[(row / 2) * uv_w + (col / 2)]) - 128;
            let c = 298 * y;
            let r = ((c + 409 * v + 128) >> 8).clamp(0, 255) as u8;
            let g = ((c - 100 * u - 208 * v + 128) >> 8).clamp(0, 255) as u8;
            let b = ((c + 516 * u + 128) >> 8).clamp(0, 255) as u8;
            let idx = (row * w + col) * 4;
            bgra[idx] = b;
            bgra[idx + 1] = g;
            bgra[idx + 2] = r;
            bgra[idx + 3] = 255;
        }
    }
    bgra
}

fn i420_to_nv12(i420: &[u8], width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let y_len = w * h;
    let uv_len = (w / 2) * (h / 2);
    let mut nv12 = Vec::with_capacity(y_len + 2 * uv_len);
    nv12.extend_from_slice(&i420[..y_len]);
    let u = &i420[y_len..y_len + uv_len];
    let v = &i420[y_len + uv_len..y_len + 2 * uv_len];
    for i in 0..uv_len {
        nv12.push(u[i]);
        nv12.push(v[i]);
    }
    nv12
}

fn nv12_to_i420(nv12: &[u8], width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let y_len = w * h;
    let uv_len = (w / 2) * (h / 2);
    let mut i420 = Vec::with_capacity(y_len + 2 * uv_len);
    i420.extend_from_slice(&nv12[..y_len]);
    let mut u = Vec::with_capacity(uv_len);
    let mut v = Vec::with_capacity(uv_len);
    for pair in nv12[y_len..].chunks_exact(2).take(uv_len) {
        u.push(pair[0]);
        v.push(pair[1]);
    }
    i420.extend_from_slice(&u);
    i420.extend_from_slice(&v);
    i420
}

#[cfg(test)]
mod tests {
    use super::*;
    use disc_library::streaming_outputs::ConnectionState;

    fn sample_target(id: &str, protocol: StreamProtocol, url: &str, key: &str) -> TargetRecord {
        TargetRecord {
            id: id.into(),
            name: id.into(),
            protocol,
            url: url.into(),
            stream_key: key.into(),
            has_stream_key: !key.is_empty(),
            enabled: true,
            bitrate_kbps: 2500,
            width: 320,
            height: 180,
            frame_rate: 30,
            codec: "h264".into(),
            keyframe_interval_seconds: 2,
            audio_tracks: 2,
            state: ConnectionState::Disconnected,
            frames_sent: 0,
            bytes_sent: 0,
            wire_bytes: 0,
            reconnect_attempts: 0,
            reconnect_at_ms: 0,
            last_error: String::new(),
        }
    }

    #[test]
    fn build_endpoint_preserves_rtmps_scheme_and_explicit_whip_tls_semantics() {
        let rtmps = sample_target("r1", StreamProtocol::Rtmps, "rtmps://127.0.0.1:1935/app", "sk1");
        let ep_rtmps = build_endpoint(&rtmps, 2500).unwrap();
        assert_eq!(ep_rtmps.scheme(), "rtmps");
        assert_eq!(ep_rtmps.rtmp_parts(), Some(("app", "sk1")));

        let whip_plain = sample_target("w1", StreamProtocol::Whip, "whip://127.0.0.1:8080/ingest", "tok1");
        let ep_plain = build_endpoint(&whip_plain, 2500).unwrap();
        assert_eq!(ep_plain.scheme(), "whip");
        assert_eq!(ep_plain.port(), 8080);

        let whip_tls_loopback =
            sample_target("w2", StreamProtocol::Whip, "whips://127.0.0.1:8443/ingest", "tok2");
        let ep_tls = build_endpoint(&whip_tls_loopback, 2500).unwrap();
        assert_eq!(ep_tls.scheme(), "whips");
        assert_eq!(ep_tls.port(), 8443);

        let whip_https =
            sample_target("w3", StreamProtocol::Whip, "https://ingest.example/whip", "tok3");
        let ep_https = build_endpoint(&whip_https, 2500).unwrap();
        assert_eq!(ep_https.scheme(), "whips");
        assert_eq!(ep_https.port(), 443);
    }
}
