//! Production streaming runtime connecting `disc_library::streaming_outputs`
//! directly to the product's real encoders, transports, virtual camera sink,
//! live studio audio/video pipeline, and live studio hotkey dispatcher:
//!
//! - **Video encoding**: honors each destination's configured `codec`
//!   (`h264`, `hevc`, `av1`) via the shared R20 hardware encoder stack
//!   (Media Foundation on Windows; NVENC, Vulkan Video, and VA-API on Linux)
//!   with deterministic pure-Rust multicore CPU CABAC H.264 fallback for
//!   `h264` and truthful refusal when `hevc` or `av1` has no available
//!   hardware encoder on the host. Performs per-destination bicubic YUV420p
//!   rescaling and partitions CPU motion threads across concurrent fan-out
//!   destinations so parallel outputs never oversubscribe the host.
//! - **Audio encoding**: pulls real multi-track 48 kHz stereo PCM audio from
//!   the live studio audio mixer (`LiveCaptureControl.latest_program_audio`)
//!   or the studio replay buffer (`ReplayBuffer`), falling back truthfully to
//!   digital silence when no live studio audio source is active (never a
//!   hardcoded test sine wave). Honors the transport's audio track IDs: Track 0 on
//!   standard RTMP AAC-LC / SRT `kind=3` / WHIP `m=audio`, and auxiliary
//!   tracks `1..N` via Enhanced RTMP v2 Multitrack Audio (`mp4a`, `trackId`)
//!   and SRT high-bit auxiliary track packets (`0x80 | track_id`).
//! - **Transports**: `RtmpStreamSink` (RTMP + RTMPS with Enhanced RTMP v2
//!   `hvc1`/`av01`/`mp4a` negotiation), `SrtStreamSink` (`LiveLink`), and
//!   RFC 9725 `WhipStreamSink` (HTTP/HTTPS SDP + chunked decoding + ICE/STUN +
//!   DTLS 1.2 `use_srtp` + SRTP/SRTCP + `DELETE` teardown + negotiated codec
//!   verification).
//! - **Virtual camera**: shared publication ring with device priority
//!   for the continuous Studio program camera.
//! - **Hotkeys**: live `Studio` control dispatch when invoked from `--serve` /
//!   GUI, plus persisted studio control state updates when invoked standalone.

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use disc_library::memory_budget::{budget_config_epoch, shared_config, BudgetLease};
use disc_library::simulcast_failover::{FailbackPolicy, FailoverPolicy};
use disc_library::streaming_outputs::{
    CameraConfig, Dispatch, DispatchPhase, Frame, FrameSink, HotkeyAction, HotkeyDispatchReport,
    MediaSourceSelection, OperationState, PixelFormat, SinkNegotiation, StreamProtocol,
    StreamingRuntime, TargetRecord, VcamPublishReport, R,
};
use disc_os_ffi::h264_annexb::{EncodedVideoFrame, LiveVideoCodec};
use serde_json::{json, Value};

use crate::media_pipeline::aac::{AacEncoder, AacPcmStream};
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
use crate::media_pipeline::scale::{rescale_yuv420p, Resampler};
use crate::replay_buffer::ReplayBuffer;
use crate::screen_capture::config::EncoderPreference;
use crate::screen_capture::frame::Frame as StudioBgraFrame;
use crate::screen_capture::studio::encoder::{Packet, PacketKind, PacketSink};
use crate::screen_capture::studio::recorder::{
    LiveCaptureControl, LiveVideoEncoder, StreamEncoderSettings,
};
use crate::screen_capture::studio::stream::{
    Endpoint, RistStreamSink, RtmpAudioMode, RtmpStreamMetadata, RtmpStreamSink, RtmpVideoCodec,
    SrtStreamSink, StreamTracks,
};
use crate::screen_capture::studio::whip::{WhipEncoderFeedback, WhipStreamSink};

const DEFAULT_TRANSPORT_TIMEOUT: Duration = Duration::from_secs(15);

mod camera;
pub(crate) use camera::{publish_live_recorder_vcam_frame, publish_recorder_frame};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_millis() as u64)
        .unwrap_or(0)
}

/// Shared handles to the live studio audio mixer ring and replay buffer so
/// streaming destinations transmit real studio program audio whenever active.
#[derive(Clone)]
pub(crate) struct LiveStudioAudioFeed {
    pub control: Arc<Mutex<LiveCaptureControl>>,
    pub replay: Arc<Mutex<ReplayBuffer>>,
}

/// Optional live studio bridge passed in when `streaming_outputs` is invoked
/// from `--serve` / GUI (`Desktop.studio`).
pub(crate) trait LiveStudioBridge: Sync {
    fn latest_program_frame(&self) -> Option<StudioBgraFrame>;
    fn live_audio_feed(&self) -> Option<LiveStudioAudioFeed>;
    fn camera_status(&self) -> crate::program_camera::Status;
    fn dispatch_hotkey_live(
        &self,
        action: HotkeyAction,
        phase: DispatchPhase,
    ) -> R<Option<(String, Value)>>;
}

/// Bounded media-file source for streaming fan-out and virtual-camera publish.
///
/// MP4/MOV/M4V sources stream one presentation picture and one audio packet at
/// a time (retaining only the codec's bounded reorder window and the current
/// frame's I420/PCM slice) with every live buffer accounted through the active
/// R16 `disc_library::memory_budget` policy. Non-MP4 containers decode under
/// the same `BudgetLease` policy while converting RGB frames destructively so
/// two full decoded video representations never coexist.
struct StreamingMediaSource {
    inner: MediaSourceImpl,
}

enum MediaSourceImpl {
    Mp4Streaming(Mp4StreamingSource),
    BudgetedClip(BudgetedClipSource),
}

enum Mp4VideoDecoder {
    Avc(crate::media_pipeline::h264::BaselineH264Decoder),
    Hevc(crate::legacy_footage::hevc::dec::HvccStreamDecoder),
    ProRes,
    Png,
}

struct Mp4VideoStreamState {
    file: std::fs::File,
    order: Vec<usize>,
    _order_lease: BudgetLease,
    decoder: Mp4VideoDecoder,
    next_decode_sample: usize,
    next_display_index: usize,
    pending_avc: BTreeMap<usize, (crate::media_pipeline::h264::DecodedYuvFrame, BudgetLease)>,
    ready_hevc: VecDeque<(Vec<u8>, BudgetLease)>,
    sample_buf: Vec<u8>,
    sample_buf_lease: BudgetLease,
    cached_frame: Option<(u64, Vec<u8>, BudgetLease)>,
    working_lease: BudgetLease,
}

impl Mp4VideoStreamState {
    fn reserved_bytes(&self) -> u64 {
        let pending_bytes: u64 = self
            .pending_avc
            .values()
            .map(|(_, l)| l.reserved_bytes())
            .sum();
        let hevc_bytes: u64 = self
            .ready_hevc
            .iter()
            .map(|(_, l)| l.reserved_bytes())
            .sum();
        let cached_bytes = self
            .cached_frame
            .as_ref()
            .map_or(0, |(_, _, l)| l.reserved_bytes());
        self._order_lease
            .reserved_bytes()
            .saturating_add(self.sample_buf_lease.reserved_bytes())
            .saturating_add(self.working_lease.reserved_bytes())
            .saturating_add(pending_bytes)
            .saturating_add(hevc_bytes)
            .saturating_add(cached_bytes)
    }
}

enum Mp4AudioCodec {
    Aac {
        decoder: crate::media_pipeline::aac_lc::AacLcStreamDecoder,
        channels: usize,
        sample_rate: u32,
    },
    Alac {
        decoder: disc_library::audio_codecs::alac::AlacStreamDecoder,
        channels: usize,
        sample_rate: u32,
    },
    Pcm {
        codec: String,
        channels: usize,
        sample_rate: u32,
    },
    BufferedBudgeted {
        pcm_48k_stereo: Vec<i16>,
        cursor: usize,
        lease: BudgetLease,
    },
}

struct Mp4AudioTrackCursor {
    track_index: usize,
    codec: Mp4AudioCodec,
    next_sample: usize,
    pending_48k_stereo: VecDeque<i16>,
    pending_lease: BudgetLease,
    sample_buf: Vec<u8>,
    sample_buf_lease: BudgetLease,
    scratch_f32: Vec<f32>,
}

impl Mp4AudioTrackCursor {
    fn reserved_bytes(&self) -> u64 {
        let buffered = match &self.codec {
            Mp4AudioCodec::BufferedBudgeted { lease, .. } => lease.reserved_bytes(),
            _ => 0,
        };
        buffered
            .saturating_add(self.pending_lease.reserved_bytes())
            .saturating_add(self.sample_buf_lease.reserved_bytes())
    }
}

struct CachedAudioSlice {
    sequence: u64,
    samples_per_frame: usize,
    tracks: Vec<Vec<u8>>,
    lease: BudgetLease,
}

struct Mp4AudioStreamState {
    file: std::fs::File,
    cursors: Vec<Mp4AudioTrackCursor>,
    cached_slice: Option<CachedAudioSlice>,
}

impl Mp4AudioStreamState {
    fn reserved_bytes(&self) -> u64 {
        let cursor_bytes: u64 = self
            .cursors
            .iter()
            .map(Mp4AudioTrackCursor::reserved_bytes)
            .sum();
        let slice_bytes = self
            .cached_slice
            .as_ref()
            .map_or(0, |s| s.lease.reserved_bytes());
        cursor_bytes.saturating_add(slice_bytes)
    }
}

struct Mp4StreamingSource {
    path: std::path::PathBuf,
    width: u32,
    height: u32,
    frame_count: usize,
    presentation_ms: Vec<u64>,
    has_audio: bool,
    yolo: bool,
    tracks: crate::media_pipeline::mp4::BudgetedMp4Tracks,
    video_track_index: usize,
    video_state: Mutex<Mp4VideoStreamState>,
    audio_state: Mutex<Mp4AudioStreamState>,
}

struct BudgetedClipSource {
    fps: (u32, u32),
    width: u32,
    height: u32,
    frames_i420: Vec<Vec<u8>>,
    audio_tracks_48k_stereo: Vec<Vec<i16>>,
    lease: BudgetLease,
}

fn is_budget_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("memory budget")
        || lower.contains("resident memory")
        || lower.contains("memory ceiling")
}

fn looks_like_mp4_container(path: &Path) -> bool {
    if let Ok(mut file) = std::fs::File::open(path) {
        let mut header = [0u8; 12];
        if std::io::Read::read(&mut file, &mut header).unwrap_or(0) >= 8 {
            if matches!(
                &header[4..8],
                b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free"
            ) {
                return true;
            }
        }
    }
    path.extension().is_some_and(|ext| {
        ["mp4", "mov", "m4v", "3gp", "3g2"]
            .iter()
            .any(|alias| ext.eq_ignore_ascii_case(alias))
    })
}

fn build_mp4_video_decoder(
    track: &crate::media_pipeline::mp4::Mp4Track,
) -> R<Option<Mp4VideoDecoder>> {
    match track.codec.as_str() {
        "avc1" | "avc3" => Ok(Some(Mp4VideoDecoder::Avc(
            crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&track.avcc_record)?,
        ))),
        "hvc1" | "hev1" => Ok(Some(Mp4VideoDecoder::Hevc(
            crate::legacy_footage::hevc::dec::HvccStreamDecoder::from_hvcc(&track.avcc_record)?,
        ))),
        "apch" | "apcn" | "apcs" | "apco" => Ok(Some(Mp4VideoDecoder::ProRes)),
        "png " => Ok(Some(Mp4VideoDecoder::Png)),
        _ => Ok(None),
    }
}

fn yuv420_planes_to_i420(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> R<Vec<u8>> {
    let dst_uv_w = dst_w / 2;
    let dst_uv_h = dst_h / 2;
    let total = dst_w * dst_h + 2 * dst_uv_w * dst_uv_h;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|e| format!("could not allocate streaming I420 frame buffer: {e}"))?;
    if src_w == dst_w
        && src_h == dst_h
        && y.len() == dst_w * dst_h
        && u.len() == dst_uv_w * dst_uv_h
        && v.len() == dst_uv_w * dst_uv_h
    {
        out.extend_from_slice(y);
        out.extend_from_slice(u);
        out.extend_from_slice(v);
        return Ok(out);
    }
    out.resize(total, 0u8);
    let (y_dst, uv_dst) = out.split_at_mut(dst_w * dst_h);
    let (u_dst, v_dst) = uv_dst.split_at_mut(dst_uv_w * dst_uv_h);
    for row in 0..dst_h {
        let sr = row.min(src_h.saturating_sub(1));
        for col in 0..dst_w {
            let sc = col.min(src_w.saturating_sub(1));
            y_dst[row * dst_w + col] = *y.get(sr * src_w + sc).unwrap_or(&16);
        }
    }
    let src_uv_w = (src_w / 2).max(1);
    let src_uv_h = (src_h / 2).max(1);
    for row in 0..dst_uv_h {
        let sr = row.min(src_uv_h.saturating_sub(1));
        for col in 0..dst_uv_w {
            let sc = col.min(src_uv_w.saturating_sub(1));
            u_dst[row * dst_uv_w + col] = *u.get(sr * src_uv_w + sc).unwrap_or(&128);
            v_dst[row * dst_uv_w + col] = *v.get(sr * src_uv_w + sc).unwrap_or(&128);
        }
    }
    Ok(out)
}

fn signal_picture_to_i420(
    signal: &crate::legacy_footage::hevc::SignalPicture,
    dst_w: usize,
    dst_h: usize,
) -> R<Vec<u8>> {
    let shift = signal.depth.saturating_sub(8);
    let y8: Vec<u8> = signal
        .y
        .iter()
        .map(|&s| (s >> shift).min(255) as u8)
        .collect();
    let u8p: Vec<u8> = signal
        .u
        .iter()
        .map(|&s| (s >> shift).min(255) as u8)
        .collect();
    let v8p: Vec<u8> = signal
        .v
        .iter()
        .map(|&s| (s >> shift).min(255) as u8)
        .collect();
    yuv420_planes_to_i420(&y8, &u8p, &v8p, signal.width, signal.height, dst_w, dst_h)
}

fn prores_to_i420(
    decoded: &crate::media_pipeline::prores::DecodedProResFrame,
    dst_w: usize,
    dst_h: usize,
) -> R<Vec<u8>> {
    let dst_uv_w = dst_w / 2;
    let dst_uv_h = dst_h / 2;
    let total = dst_w * dst_h + 2 * dst_uv_w * dst_uv_h;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|e| format!("could not allocate ProRes I420 frame buffer: {e}"))?;
    out.resize(total, 0u8);
    let (y_dst, uv_dst) = out.split_at_mut(dst_w * dst_h);
    let (u_dst, v_dst) = uv_dst.split_at_mut(dst_uv_w * dst_uv_h);
    let sw = decoded.width;
    let sh = decoded.height;
    let scw = (sw / 2).max(1);
    for row in 0..dst_h {
        let sr = row.min(sh.saturating_sub(1));
        for col in 0..dst_w {
            let sc = col.min(sw.saturating_sub(1));
            let y10 = *decoded.y10.get(sr * sw + sc).unwrap_or(&64);
            y_dst[row * dst_w + col] = (y10 >> 2).min(255) as u8;
        }
    }
    for row in 0..dst_uv_h {
        let sr0 = (row * 2).min(sh.saturating_sub(1));
        let sr1 = (row * 2 + 1).min(sh.saturating_sub(1));
        for col in 0..dst_uv_w {
            let sc = col.min(scw.saturating_sub(1));
            let cb = (u32::from(*decoded.cb10.get(sr0 * scw + sc).unwrap_or(&512))
                + u32::from(*decoded.cb10.get(sr1 * scw + sc).unwrap_or(&512)))
                / 2;
            let cr = (u32::from(*decoded.cr10.get(sr0 * scw + sc).unwrap_or(&512))
                + u32::from(*decoded.cr10.get(sr1 * scw + sc).unwrap_or(&512)))
                / 2;
            u_dst[row * dst_uv_w + col] = (cb >> 2).min(255) as u8;
            v_dst[row * dst_uv_w + col] = (cr >> 2).min(255) as u8;
        }
    }
    Ok(out)
}

fn resample_f32_to_48k_stereo_i16(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    out: &mut VecDeque<i16>,
) {
    let ch = channels.max(1);
    let src_rate = sample_rate.max(1) as f64;
    let src_frames = samples.len() / ch;
    if src_frames == 0 {
        return;
    }
    if sample_rate == 48_000 {
        out.reserve(src_frames * 2);
        for f in 0..src_frames {
            let l = samples[f * ch];
            let r = if ch >= 2 { samples[f * ch + 1] } else { l };
            out.push_back((l.clamp(-1.0, 1.0) * 32_767.0).round() as i16);
            out.push_back((r.clamp(-1.0, 1.0) * 32_767.0).round() as i16);
        }
        return;
    }
    let dst_frames = ((src_frames as f64 * 48_000.0) / src_rate).round().max(1.0) as usize;
    out.reserve(dst_frames * 2);
    let sample_at = |frame: usize, chan: usize| -> f32 {
        let f = frame.min(src_frames - 1);
        let c = chan.min(ch - 1);
        samples[f * ch + c]
    };
    for i in 0..dst_frames {
        let pos = (i as f64) * (src_rate / 48_000.0);
        let idx = (pos.floor() as usize).min(src_frames - 1);
        let next = (idx + 1).min(src_frames - 1);
        let frac = (pos - idx as f64) as f32;
        let l = sample_at(idx, 0) * (1.0 - frac) + sample_at(next, 0) * frac;
        let r = if ch >= 2 {
            sample_at(idx, 1) * (1.0 - frac) + sample_at(next, 1) * frac
        } else {
            l
        };
        out.push_back((l.clamp(-1.0, 1.0) * 32_767.0).round() as i16);
        out.push_back((r.clamp(-1.0, 1.0) * 32_767.0).round() as i16);
    }
}

fn decode_pcm_sample_to_f32(codec: &str, raw: &[u8], out: &mut Vec<f32>) {
    match codec {
        "sowt" => {
            out.reserve(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                out.push(f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0);
            }
        }
        "twos" | "lpcm" => {
            out.reserve(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                out.push(f32::from(i16::from_be_bytes([c[0], c[1]])) / 32768.0);
            }
        }
        "in24" => {
            out.reserve(raw.len() / 3);
            for c in raw.chunks_exact(3) {
                let v =
                    ((i32::from(c[0]) << 24) | (i32::from(c[1]) << 16) | (i32::from(c[2]) << 8))
                        >> 8;
                out.push((f64::from(v) / 8_388_608.0) as f32);
            }
        }
        "in32" => {
            out.reserve(raw.len() / 4);
            for c in raw.chunks_exact(4) {
                let v = i32::from_be_bytes([c[0], c[1], c[2], c[3]]);
                out.push((f64::from(v) / 2_147_483_648.0) as f32);
            }
        }
        "fl32" => {
            out.reserve(raw.len() / 4);
            for c in raw.chunks_exact(4) {
                out.push(f32::from_be_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        _ => {}
    }
}

impl Mp4StreamingSource {
    fn try_open(path: &Path, yolo: bool) -> R<Option<Self>> {
        if !looks_like_mp4_container(path) {
            return Ok(None);
        }
        let tracks = match crate::media_pipeline::mp4::read_tracks_budgeted(path, yolo) {
            Ok(tracks) => tracks,
            Err(err) if is_budget_error(&err) => return Err(err),
            Err(_) => return Ok(None),
        };
        let Some(video_track_index) = tracks.iter().position(|t| t.is_video()) else {
            return Ok(None);
        };
        let video = &tracks[video_track_index];
        if video.sizes.is_empty() {
            return Err(format!(
                "streaming media source '{}' contains no decodable video frames",
                path.display()
            ));
        }
        if video.width < 2 || video.height < 2 {
            return Err(format!(
                "streaming media source '{}' has invalid dimensions {}x{}",
                path.display(),
                video.width,
                video.height
            ));
        }
        if video.timescale == 0 {
            return Err("streaming media video track has a zero time scale".into());
        }
        let Some(decoder) = build_mp4_video_decoder(video)? else {
            return Ok(None);
        };
        let even_w = ((video.width as usize) & !1).max(2);
        let even_h = ((video.height as usize) & !1).max(2);
        let frame_count = video.sizes.len();

        let mut timed: Vec<(i128, usize)> = Vec::new();
        timed
            .try_reserve_exact(frame_count)
            .map_err(|e| format!("could not allocate video presentation order: {e}"))?;
        let mut tick = 0i128;
        let default_delta = video.sample_delta.max(1);
        for index in 0..frame_count {
            let delta = video
                .sample_durations
                .get(index)
                .copied()
                .filter(|&d| d > 0)
                .unwrap_or(default_delta);
            let offset = video
                .composition_offsets
                .get(index)
                .copied()
                .unwrap_or_default() as i128;
            timed.push((tick + offset, index));
            tick += i128::from(delta);
        }
        timed.sort_unstable();
        let mut order = Vec::new();
        order
            .try_reserve_exact(frame_count)
            .map_err(|e| format!("could not allocate presentation index table: {e}"))?;
        let origin = timed
            .first()
            .map(|entry| entry.0)
            .ok_or("streaming media source contains no timed video frames")?;
        let mut presentation_ms = Vec::new();
        presentation_ms
            .try_reserve_exact(frame_count)
            .map_err(|e| e.to_string())?;
        for (tick, idx) in timed {
            // Convert source ticks to whole milliseconds using the declared
            // nonzero track time scale; refuse overflow instead of truncating.
            let elapsed_ms = tick
                .checked_sub(origin)
                .and_then(|delta| delta.checked_mul(1000))
                .ok_or("streaming media presentation time overflow")?
                / i128::from(video.timescale);
            presentation_ms.push(
                u64::try_from(elapsed_ms)
                    .map_err(|_| "streaming media presentation time exceeds u64 milliseconds")?,
            );
            order.push(idx);
        }
        let order_bytes = (order.capacity() * std::mem::size_of::<usize>()
            + presentation_ms.capacity() * std::mem::size_of::<u64>())
            as u64;
        let order_lease = BudgetLease::reserve("streaming_media:video_order", order_bytes, yolo)?;

        // Bounded per-frame decode working set (independent of total clip length).
        let frame_i420_bytes = (even_w as u64)
            .saturating_mul(even_h as u64)
            .saturating_mul(3)
            / 2;
        let working_lease = BudgetLease::reserve(
            "streaming_media:video_working_set",
            frame_i420_bytes.saturating_mul(2),
            yolo,
        )?;

        let video_file = std::fs::File::open(path).map_err(|e| {
            format!(
                "could not open streaming media source '{}': {e}",
                path.display()
            )
        })?;
        let audio_file = std::fs::File::open(path).map_err(|e| {
            format!(
                "could not open streaming media audio '{}': {e}",
                path.display()
            )
        })?;

        let mut sound_indices: Vec<usize> = tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| &t.handler == b"soun" && !t.sizes.is_empty())
            .map(|(idx, _)| idx)
            .collect();
        sound_indices.sort_by_key(|&idx| {
            let track = &tracks[idx];
            let english = track.language.eq_ignore_ascii_case(b"eng");
            match (english, track.enabled) {
                (true, true) => 0,
                (true, false) => 1,
                (false, true) => 2,
                (false, false) => 3,
            }
        });

        let mut cursors = Vec::with_capacity(sound_indices.len());
        let mut audio_read_file = std::fs::File::open(path).map_err(|e| {
            format!(
                "could not open streaming media audio track '{}': {e}",
                path.display()
            )
        })?;
        for idx in sound_indices {
            let track = &tracks[idx];
            let codec = if track.codec == "mp4a" {
                let (rate, channels) =
                    crate::media_pipeline::aac_lc::validate_aac_lc_config(track.aac_config())?;
                let ch = usize::from(channels);
                let dec = crate::media_pipeline::aac_lc::AacLcStreamDecoder::new(ch, rate)?;
                Mp4AudioCodec::Aac {
                    decoder: dec,
                    channels: ch,
                    sample_rate: rate,
                }
            } else if track.codec == "alac" {
                let dec =
                    disc_library::audio_codecs::alac::AlacStreamDecoder::new(&track.alac_cookie)?;
                let ch = dec.channels();
                let rate = dec.sample_rate();
                Mp4AudioCodec::Alac {
                    decoder: dec,
                    channels: ch,
                    sample_rate: rate,
                }
            } else if matches!(
                track.codec.as_str(),
                "sowt" | "twos" | "fl32" | "in24" | "in32" | "lpcm"
            ) {
                Mp4AudioCodec::Pcm {
                    codec: track.codec.clone(),
                    channels: usize::from(track.channels.max(1)),
                    sample_rate: track.sample_rate.max(1),
                }
            } else {
                // Non-streaming compressed track inside MP4 (AC-3 / MP2 / MP3):
                // account for its live buffer under the active R16 memory budget.
                let total_bytes: u64 = track.sizes.iter().map(|&s| u64::from(s)).sum();
                let _compressed_lease =
                    BudgetLease::reserve("streaming_media:audio_compressed", total_bytes, yolo)?;
                let mut raw = Vec::new();
                raw.try_reserve_exact(total_bytes as usize)
                    .map_err(|e| format!("could not allocate audio track buffer: {e}"))?;
                let mut sample = Vec::new();
                for s_idx in 0..track.sizes.len() {
                    crate::media_pipeline::mp4::read_sample_into(
                        &mut audio_read_file,
                        track,
                        s_idx,
                        &mut sample,
                    )?;
                    raw.extend_from_slice(&sample);
                }
                let soundtrack = if track.is_ac3 {
                    crate::footage::pcm_from_ac3(&raw)?
                } else {
                    crate::footage::pcm_from_mp2(&raw)?
                };
                drop(raw);
                drop(_compressed_lease);
                let pcm_48k = soundtrack_to_48k_stereo_i16(&soundtrack);
                drop(soundtrack);
                let pcm_bytes = (pcm_48k.capacity() * std::mem::size_of::<i16>()) as u64;
                let lease = BudgetLease::reserve("streaming_media:audio_pcm", pcm_bytes, yolo)?;
                Mp4AudioCodec::BufferedBudgeted {
                    pcm_48k_stereo: pcm_48k,
                    cursor: 0,
                    lease,
                }
            };
            cursors.push(Mp4AudioTrackCursor {
                track_index: idx,
                codec,
                next_sample: 0,
                pending_48k_stereo: VecDeque::new(),
                pending_lease: BudgetLease::empty(),
                sample_buf: Vec::new(),
                sample_buf_lease: BudgetLease::empty(),
                scratch_f32: Vec::new(),
            });
        }

        let has_audio = !cursors.is_empty();
        Ok(Some(Self {
            path: path.to_path_buf(),
            width: even_w as u32,
            height: even_h as u32,
            frame_count,
            presentation_ms,
            has_audio,
            yolo,
            tracks,
            video_track_index,
            video_state: Mutex::new(Mp4VideoStreamState {
                file: video_file,
                order,
                _order_lease: order_lease,
                decoder,
                next_decode_sample: 0,
                next_display_index: 0,
                pending_avc: BTreeMap::new(),
                ready_hevc: VecDeque::new(),
                sample_buf: Vec::new(),
                sample_buf_lease: BudgetLease::empty(),
                cached_frame: None,
                working_lease,
            }),
            audio_state: Mutex::new(Mp4AudioStreamState {
                file: audio_file,
                cursors,
                cached_slice: None,
            }),
        }))
    }

    fn reset_video_state(&self, st: &mut Mp4VideoStreamState) -> R<()> {
        let video = &self.tracks[self.video_track_index];
        st.decoder = build_mp4_video_decoder(video)?
            .ok_or_else(|| "video decoder unavailable on stream wrap".to_string())?;
        st.next_decode_sample = 0;
        st.next_display_index = 0;
        st.pending_avc.clear();
        st.ready_hevc.clear();
        Ok(())
    }

    fn decode_next_display_i420(&self, st: &mut Mp4VideoStreamState) -> R<Vec<u8>> {
        let video = &self.tracks[self.video_track_index];
        let target_sample = st.order[st.next_display_index];
        let dst_w = self.width as usize;
        let dst_h = self.height as usize;

        let i420 = match &mut st.decoder {
            Mp4VideoDecoder::Avc(avc) => {
                while st.next_decode_sample <= target_sample {
                    crate::media_pipeline::mp4::read_sample_into(
                        &mut st.file,
                        video,
                        st.next_decode_sample,
                        &mut st.sample_buf,
                    )?;
                    st.sample_buf_lease.resize(
                        "streaming_media:video_sample_buf",
                        st.sample_buf.capacity() as u64,
                        self.yolo,
                    )?;
                    let decoded = avc.decode_avcc_sample(&st.sample_buf)?;
                    let yuv_bytes =
                        (decoded.y.capacity() + decoded.u.capacity() + decoded.v.capacity()) as u64;
                    let lease =
                        BudgetLease::reserve("streaming_media:avc_reorder", yuv_bytes, self.yolo)?;
                    st.pending_avc
                        .insert(st.next_decode_sample, (decoded, lease));
                    st.next_decode_sample += 1;
                }
                let (decoded, _lease) = st.pending_avc.remove(&target_sample).ok_or_else(|| {
                    "streaming media source is missing a decoded H.264 frame".to_string()
                })?;
                yuv420_planes_to_i420(
                    &decoded.y,
                    &decoded.u,
                    &decoded.v,
                    decoded.width,
                    decoded.height,
                    dst_w,
                    dst_h,
                )?
            }
            Mp4VideoDecoder::Hevc(hevc) => {
                while st.ready_hevc.is_empty() && st.next_decode_sample < self.frame_count {
                    crate::media_pipeline::mp4::read_sample_into(
                        &mut st.file,
                        video,
                        st.next_decode_sample,
                        &mut st.sample_buf,
                    )?;
                    st.sample_buf_lease.resize(
                        "streaming_media:video_sample_buf",
                        st.sample_buf.capacity() as u64,
                        self.yolo,
                    )?;
                    for signal in hevc.push_signal(&st.sample_buf)? {
                        let i420 = signal_picture_to_i420(&signal, dst_w, dst_h)?;
                        let lease = BudgetLease::reserve(
                            "streaming_media:hevc_reorder",
                            i420.capacity() as u64,
                            self.yolo,
                        )?;
                        st.ready_hevc.push_back((i420, lease));
                    }
                    st.next_decode_sample += 1;
                }
                if st.ready_hevc.is_empty() {
                    for signal in hevc.flush_signal() {
                        let i420 = signal_picture_to_i420(&signal, dst_w, dst_h)?;
                        let lease = BudgetLease::reserve(
                            "streaming_media:hevc_reorder",
                            i420.capacity() as u64,
                            self.yolo,
                        )?;
                        st.ready_hevc.push_back((i420, lease));
                    }
                }
                let (i420, _lease) = st.ready_hevc.pop_front().ok_or_else(|| {
                    "streaming media source is missing a decoded HEVC frame".to_string()
                })?;
                i420
            }
            Mp4VideoDecoder::ProRes => {
                crate::media_pipeline::mp4::read_sample_into(
                    &mut st.file,
                    video,
                    target_sample,
                    &mut st.sample_buf,
                )?;
                st.sample_buf_lease.resize(
                    "streaming_media:video_sample_buf",
                    st.sample_buf.capacity() as u64,
                    self.yolo,
                )?;
                let decoded = crate::media_pipeline::prores::decode_prores_frame(&st.sample_buf)?;
                prores_to_i420(&decoded, dst_w, dst_h)?
            }
            Mp4VideoDecoder::Png => {
                crate::media_pipeline::mp4::read_sample_into(
                    &mut st.file,
                    video,
                    target_sample,
                    &mut st.sample_buf,
                )?;
                st.sample_buf_lease.resize(
                    "streaming_media:video_sample_buf",
                    st.sample_buf.capacity() as u64,
                    self.yolo,
                )?;
                let (frame, _) =
                    crate::color_scopes::decode_still_picture(&self.path, &st.sample_buf, false)?;
                let mut rgb = Vec::new();
                rgb.try_reserve_exact(frame.width * frame.height * 3)
                    .map_err(|e| format!("could not allocate PNG RGB buffer: {e}"))?;
                for i in 0..(frame.width * frame.height) {
                    rgb.push((frame.red[i] >> 8) as u8);
                    rgb.push((frame.green[i] >> 8) as u8);
                    rgb.push((frame.blue[i] >> 8) as u8);
                }
                rgb24_to_i420(&rgb, frame.width, frame.height, dst_w, dst_h)
            }
        };
        st.next_display_index += 1;
        Ok(i420)
    }

    fn frame_i420(&self, sequence: u64, width: u32, height: u32) -> R<Frame> {
        let mut st = self.video_state.lock().unwrap_or_else(|e| e.into_inner());
        let needs_decode = st
            .cached_frame
            .as_ref()
            .is_none_or(|(cached_seq, _, _)| *cached_seq != sequence);
        if needs_decode {
            let target_display = (sequence as usize) % self.frame_count;
            if target_display < st.next_display_index {
                self.reset_video_state(&mut st)?;
            }
            let mut produced = Vec::new();
            while st.next_display_index <= target_display {
                produced = self.decode_next_display_i420(&mut st)?;
            }
            // Drop the prior frame before reserving the new one so only ONE
            // current I420 frame is ever held in the cache.
            st.cached_frame = None;
            let lease = BudgetLease::reserve(
                "streaming_media:current_video_frame",
                produced.capacity() as u64,
                self.yolo,
            )?;
            st.cached_frame = Some((sequence, produced, lease));
        }
        let src = &st.cached_frame.as_ref().expect("current frame populated").1;
        let pixels = if self.width == width && self.height == height {
            src.clone()
        } else {
            rescale_i420_bytes(
                src,
                self.width as usize,
                self.height as usize,
                width as usize,
                height as usize,
            )
        };
        Ok(Frame::new(
            sequence,
            width,
            height,
            PixelFormat::I420,
            pixels,
        ))
    }

    fn reset_audio_cursors(&self, st: &mut Mp4AudioStreamState) {
        for cursor in &mut st.cursors {
            cursor.next_sample = 0;
            cursor.pending_48k_stereo.clear();
            cursor.pending_lease.release();
            let track = &self.tracks[cursor.track_index];
            match &mut cursor.codec {
                Mp4AudioCodec::Aac {
                    decoder,
                    channels,
                    sample_rate,
                } => {
                    if let Ok(fresh) = crate::media_pipeline::aac_lc::AacLcStreamDecoder::new(
                        *channels,
                        *sample_rate,
                    ) {
                        *decoder = fresh;
                    }
                }
                Mp4AudioCodec::Alac { decoder, .. } => {
                    if let Ok(fresh) =
                        disc_library::audio_codecs::alac::AlacStreamDecoder::new(&track.alac_cookie)
                    {
                        *decoder = fresh;
                    }
                }
                Mp4AudioCodec::Pcm { .. } => {}
                Mp4AudioCodec::BufferedBudgeted { cursor: pos, .. } => {
                    *pos = 0;
                }
            }
        }
    }

    fn pull_track_slice(
        tracks: &[crate::media_pipeline::mp4::Mp4Track],
        file: &mut std::fs::File,
        cursor: &mut Mp4AudioTrackCursor,
        samples_per_frame: usize,
        yolo: bool,
    ) -> Vec<u8> {
        let wanted_i16 = samples_per_frame * 2;
        let track = &tracks[cursor.track_index];
        if let Mp4AudioCodec::BufferedBudgeted {
            pcm_48k_stereo,
            cursor: pos,
            ..
        } = &mut cursor.codec
        {
            if pcm_48k_stereo.is_empty() {
                return vec![0u8; samples_per_frame * 4];
            }
            let total_frames = pcm_48k_stereo.len() / 2;
            if total_frames == 0 {
                return vec![0u8; samples_per_frame * 4];
            }
            let mut out = Vec::with_capacity(samples_per_frame * 4);
            for _ in 0..samples_per_frame {
                let idx = *pos % total_frames;
                *pos = (*pos + 1) % total_frames;
                out.extend_from_slice(&pcm_48k_stereo[idx * 2].to_le_bytes());
                out.extend_from_slice(&pcm_48k_stereo[idx * 2 + 1].to_le_bytes());
            }
            return out;
        }

        let max_packets = track.sizes.len().max(1).saturating_mul(2).max(4);
        let mut decoded_packets = 0usize;
        while cursor.pending_48k_stereo.len() < wanted_i16 && decoded_packets < max_packets {
            if track.sizes.is_empty() {
                break;
            }
            if cursor.next_sample >= track.sizes.len() {
                cursor.next_sample = 0;
                match &mut cursor.codec {
                    Mp4AudioCodec::Aac {
                        decoder,
                        channels,
                        sample_rate,
                    } => {
                        if let Ok(fresh) = crate::media_pipeline::aac_lc::AacLcStreamDecoder::new(
                            *channels,
                            *sample_rate,
                        ) {
                            *decoder = fresh;
                        }
                    }
                    Mp4AudioCodec::Alac { decoder, .. } => {
                        if let Ok(fresh) = disc_library::audio_codecs::alac::AlacStreamDecoder::new(
                            &track.alac_cookie,
                        ) {
                            *decoder = fresh;
                        }
                    }
                    Mp4AudioCodec::Pcm { .. } | Mp4AudioCodec::BufferedBudgeted { .. } => {}
                }
            }
            if crate::media_pipeline::mp4::read_sample_into(
                file,
                track,
                cursor.next_sample,
                &mut cursor.sample_buf,
            )
            .is_err()
            {
                break;
            }
            let _ = cursor.sample_buf_lease.resize(
                "streaming_media:audio_sample_buf",
                cursor.sample_buf.capacity() as u64,
                yolo,
            );
            cursor.next_sample += 1;
            decoded_packets += 1;
            cursor.scratch_f32.clear();
            let (ch, rate) = match &mut cursor.codec {
                Mp4AudioCodec::Aac {
                    decoder,
                    channels,
                    sample_rate,
                } => {
                    if decoder
                        .decode_frame(&cursor.sample_buf, &mut cursor.scratch_f32)
                        .is_err()
                    {
                        continue;
                    }
                    (*channels, *sample_rate)
                }
                Mp4AudioCodec::Alac {
                    decoder,
                    channels,
                    sample_rate,
                } => {
                    if decoder
                        .decode_packet_with_limit(&cursor.sample_buf, &mut cursor.scratch_f32, None)
                        .is_err()
                    {
                        continue;
                    }
                    (*channels, *sample_rate)
                }
                Mp4AudioCodec::Pcm {
                    codec,
                    channels,
                    sample_rate,
                } => {
                    decode_pcm_sample_to_f32(codec, &cursor.sample_buf, &mut cursor.scratch_f32);
                    (*channels, *sample_rate)
                }
                Mp4AudioCodec::BufferedBudgeted { .. } => unreachable!(),
            };
            resample_f32_to_48k_stereo_i16(
                &cursor.scratch_f32,
                ch,
                rate,
                &mut cursor.pending_48k_stereo,
            );
        }

        let mut out = Vec::with_capacity(samples_per_frame * 4);
        for _ in 0..wanted_i16 {
            let sample = cursor.pending_48k_stereo.pop_front().unwrap_or(0i16);
            out.extend_from_slice(&sample.to_le_bytes());
        }
        let pending_bytes =
            (cursor.pending_48k_stereo.capacity() * std::mem::size_of::<i16>()) as u64;
        let _ =
            cursor
                .pending_lease
                .resize("streaming_media:audio_pending_pcm", pending_bytes, yolo);
        out
    }

    fn audio_slice_le_bytes(
        &self,
        track_idx: usize,
        sequence: u64,
        samples_per_frame: usize,
    ) -> Option<Vec<u8>> {
        if !self.has_audio {
            return None;
        }
        let mut st = self.audio_state.lock().unwrap_or_else(|e| e.into_inner());
        if track_idx >= st.cursors.len() {
            return None;
        }
        let cache_hit = st
            .cached_slice
            .as_ref()
            .is_some_and(|c| c.sequence == sequence && c.samples_per_frame == samples_per_frame);
        if !cache_hit {
            let prev_seq = st.cached_slice.as_ref().map(|c| c.sequence);
            if sequence == 0 || prev_seq.is_some_and(|prev| sequence < prev) {
                self.reset_audio_cursors(&mut st);
                for _ in 0..sequence {
                    let Mp4AudioStreamState { file, cursors, .. } = &mut *st;
                    for cursor in cursors.iter_mut() {
                        let _ = Self::pull_track_slice(
                            &self.tracks,
                            file,
                            cursor,
                            samples_per_frame,
                            self.yolo,
                        );
                    }
                }
            } else if let Some(prev) = prev_seq {
                let skip = sequence.saturating_sub(prev).saturating_sub(1);
                for _ in 0..skip {
                    let Mp4AudioStreamState { file, cursors, .. } = &mut *st;
                    for cursor in cursors.iter_mut() {
                        let _ = Self::pull_track_slice(
                            &self.tracks,
                            file,
                            cursor,
                            samples_per_frame,
                            self.yolo,
                        );
                    }
                }
            }
            let mut slice_tracks = Vec::with_capacity(st.cursors.len());
            let mut slice_bytes = 0u64;
            {
                let Mp4AudioStreamState { file, cursors, .. } = &mut *st;
                for cursor in cursors.iter_mut() {
                    let bytes = Self::pull_track_slice(
                        &self.tracks,
                        file,
                        cursor,
                        samples_per_frame,
                        self.yolo,
                    );
                    slice_bytes = slice_bytes.saturating_add(bytes.capacity() as u64);
                    slice_tracks.push(bytes);
                }
            }
            st.cached_slice = None;
            let lease = BudgetLease::reserve(
                "streaming_media:current_audio_slice",
                slice_bytes,
                self.yolo,
            )
            .unwrap_or_else(|_| BudgetLease::empty());
            st.cached_slice = Some(CachedAudioSlice {
                sequence,
                samples_per_frame,
                tracks: slice_tracks,
                lease,
            });
        }
        st.cached_slice
            .as_ref()
            .and_then(|c| c.tracks.get(track_idx).cloned())
    }

    fn resident_bytes(&self) -> u64 {
        let video_b = self
            .video_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reserved_bytes();
        let audio_b = self
            .audio_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reserved_bytes();
        self.tracks
            .reserved_bytes()
            .saturating_add(video_b)
            .saturating_add(audio_b)
    }
}

impl BudgetedClipSource {
    fn load(path: &Path, yolo: bool) -> R<Self> {
        let file_len = std::fs::metadata(path)
            .map_err(|e| {
                format!(
                    "could not stat streaming media source '{}': {e}",
                    path.display()
                )
            })?
            .len();
        let _preflight = BudgetLease::reserve("streaming_media:clip_file", file_len, yolo)?;
        let clip = crate::footage::read(path).map_err(|e| {
            format!(
                "could not decode streaming media source '{}': {e}",
                path.display()
            )
        })?;
        drop(_preflight);
        if clip.frames.is_empty() {
            return Err(format!(
                "streaming media source '{}' contains no decodable video frames",
                path.display()
            ));
        }
        if clip.width < 2 || clip.height < 2 {
            return Err(format!(
                "streaming media source '{}' has invalid dimensions {}x{}",
                path.display(),
                clip.width,
                clip.height
            ));
        }
        let src_w = clip.width;
        let src_h = clip.height;
        let even_w = (src_w & !1).max(2);
        let even_h = (src_h & !1).max(2);

        let mut remaining_rgb_bytes: u64 = clip
            .frames
            .iter()
            .map(|f| f.capacity() as u64)
            .fold(0u64, u64::saturating_add);
        let mut remaining_audio_f32_bytes: u64 = clip
            .audio
            .iter()
            .map(|a| (a.samples.capacity() * std::mem::size_of::<f32>()) as u64)
            .fold(0u64, u64::saturating_add);
        let mut lease = BudgetLease::reserve(
            "streaming_media:clip_resident",
            remaining_rgb_bytes.saturating_add(remaining_audio_f32_bytes),
            yolo,
        )?;

        // Drain RGB frames destructively one by one so a second full decoded
        // video copy never coexists alongside the source RGB clip.
        let mut frames_i420 = Vec::new();
        frames_i420
            .try_reserve_exact(clip.frames.len())
            .map_err(|e| format!("could not allocate streaming I420 frame list: {e}"))?;
        let mut i420_bytes = 0u64;
        let per_i420 = ((even_w * even_h * 3) / 2) as u64;
        for rgb in clip.frames {
            let rgb_cap = rgb.capacity() as u64;
            let live_during = remaining_rgb_bytes
                .saturating_add(remaining_audio_f32_bytes)
                .saturating_add(i420_bytes)
                .saturating_add(per_i420);
            lease.resize("streaming_media:clip_resident", live_during, yolo)?;
            let i420 = rgb24_to_i420(&rgb, src_w, src_h, even_w, even_h);
            drop(rgb);
            remaining_rgb_bytes = remaining_rgb_bytes.saturating_sub(rgb_cap);
            i420_bytes = i420_bytes.saturating_add(i420.capacity() as u64);
            frames_i420.push(i420);
        }

        let mut audio_tracks_48k_stereo = Vec::with_capacity(clip.audio.len());
        let mut audio_i16_bytes = 0u64;
        for track in clip.audio {
            let track_f32_cap = (track.samples.capacity() * std::mem::size_of::<f32>()) as u64;
            let pcm = soundtrack_to_48k_stereo_i16(&track);
            drop(track);
            remaining_audio_f32_bytes = remaining_audio_f32_bytes.saturating_sub(track_f32_cap);
            if !pcm.is_empty() {
                audio_i16_bytes = audio_i16_bytes
                    .saturating_add((pcm.capacity() * std::mem::size_of::<i16>()) as u64);
                audio_tracks_48k_stereo.push(pcm);
            }
            lease.resize(
                "streaming_media:clip_resident",
                i420_bytes
                    .saturating_add(remaining_audio_f32_bytes)
                    .saturating_add(audio_i16_bytes),
                yolo,
            )?;
        }
        lease.resize(
            "streaming_media:clip_resident",
            i420_bytes.saturating_add(audio_i16_bytes),
            yolo,
        )?;
        Ok(Self {
            fps: clip.fps,
            width: even_w as u32,
            height: even_h as u32,
            frames_i420,
            audio_tracks_48k_stereo,
            lease,
        })
    }

    fn frame_i420(&self, sequence: u64, width: u32, height: u32) -> Frame {
        let idx = (sequence as usize) % self.frames_i420.len();
        let src = &self.frames_i420[idx];
        let pixels = if self.width == width && self.height == height {
            src.clone()
        } else {
            rescale_i420_bytes(
                src,
                self.width as usize,
                self.height as usize,
                width as usize,
                height as usize,
            )
        };
        Frame::new(sequence, width, height, PixelFormat::I420, pixels)
    }

    fn audio_slice_le_bytes(
        &self,
        track_idx: usize,
        sequence: u64,
        samples_per_frame: usize,
    ) -> Option<Vec<u8>> {
        let track = self.audio_tracks_48k_stereo.get(track_idx)?;
        if track.is_empty() {
            return None;
        }
        let total_frames = track.len() / 2;
        if total_frames == 0 {
            return None;
        }
        let start_frame = ((sequence as usize).saturating_mul(samples_per_frame)) % total_frames;
        let mut out = Vec::with_capacity(samples_per_frame * 4);
        for offset in 0..samples_per_frame {
            let frame_idx = (start_frame + offset) % total_frames;
            let l = track[frame_idx * 2];
            let r = track[frame_idx * 2 + 1];
            out.extend_from_slice(&l.to_le_bytes());
            out.extend_from_slice(&r.to_le_bytes());
        }
        Some(out)
    }
}

impl StreamingMediaSource {
    fn open(path: &str, yolo: bool) -> R<Self> {
        let p = Path::new(path);
        if let Some(mp4) = Mp4StreamingSource::try_open(p, yolo)? {
            return Ok(Self {
                inner: MediaSourceImpl::Mp4Streaming(mp4),
            });
        }
        let clip = BudgetedClipSource::load(p, yolo)?;
        Ok(Self {
            inner: MediaSourceImpl::BudgetedClip(clip),
        })
    }

    fn has_audio(&self) -> bool {
        match &self.inner {
            MediaSourceImpl::Mp4Streaming(mp4) => mp4.has_audio,
            MediaSourceImpl::BudgetedClip(clip) => !clip.audio_tracks_48k_stereo.is_empty(),
        }
    }

    fn frame_i420(&self, sequence: u64, width: u32, height: u32) -> R<Frame> {
        let policy = crate::private_data_redaction::live()?;
        if policy.enabled && policy.targets() {
            // Detect before output resampling can erase small glyphs. Use the
            // picture clock, including variable-rate timing and loop restarts.
            // The exact 1000 ms/s conversion and 7-byte working estimate are
            // recorded in docs/private-data-redaction.md.
            let (w, h, pts_ms) = match &self.inner {
                MediaSourceImpl::Mp4Streaming(m) => {
                    let frame_count = u64::try_from(m.frame_count)
                        .map_err(|_| "streaming frame count exceeds u64")?;
                    if frame_count == 0 || m.presentation_ms.len() != m.frame_count {
                        return Err("streaming video timing table is empty or inconsistent".into());
                    }
                    let index = usize::try_from(sequence % frame_count)
                        .map_err(|_| "streaming frame index exceeds usize")?;
                    (m.width, m.height, m.presentation_ms[index])
                }
                MediaSourceImpl::BudgetedClip(c) => {
                    let frame_count = u64::try_from(c.frames_i420.len())
                        .map_err(|_| "streaming clip frame count exceeds u64")?;
                    if frame_count == 0 || c.fps.0 == 0 || c.fps.1 == 0 {
                        return Err("streaming clip has no timed frames".into());
                    }
                    let i = sequence % frame_count;
                    let elapsed_ms = u128::from(i)
                        .checked_mul(1000)
                        .and_then(|n| n.checked_mul(u128::from(c.fps.1)))
                        .ok_or("streaming clip presentation time overflow")?
                        / u128::from(c.fps.0);
                    let pts_ms = u64::try_from(elapsed_ms)
                        .map_err(|_| "streaming clip presentation time exceeds u64 milliseconds")?;
                    (c.width, c.height, pts_ms)
                }
            };
            // One source and one output I420 picture plus the BGRA working
            // raster reserve 3/2 + 3/2 + 4 = 7 bytes per source pixel.
            let redaction_bytes = u64::from(w)
                .checked_mul(u64::from(h))
                .and_then(|pixels| pixels.checked_mul(7))
                .ok_or("streaming redaction frame size overflow")?;
            let _lease = BudgetLease::reserve(
                "streaming media redaction",
                redaction_bytes,
                shared_config().mode.is_yolo(),
            )?;
            let src = match &self.inner {
                MediaSourceImpl::Mp4Streaming(m) => m.frame_i420(sequence, w, h)?,
                MediaSourceImpl::BudgetedClip(c) => c.frame_i420(sequence, w, h),
            };
            let mut frame =
                StudioBgraFrame::from_bgra(w, h, pts_ms, i420_to_bgra(src.as_slice(), w, h))?;
            let masked = if policy.frame(&mut frame)? {
                bgra_to_i420(&frame.bgra, w, h)
            } else {
                if (width, height) == (w, h) {
                    return Ok(src);
                }
                src.as_slice().to_vec()
            };
            let pixels = if (width, height) == (w, h) {
                masked
            } else {
                rescale_i420_bytes(
                    &masked,
                    w as usize,
                    h as usize,
                    width as usize,
                    height as usize,
                )
            };
            return Ok(Frame::new(
                sequence,
                width,
                height,
                PixelFormat::I420,
                pixels,
            ));
        }
        match &self.inner {
            MediaSourceImpl::Mp4Streaming(mp4) => mp4.frame_i420(sequence, width, height),
            MediaSourceImpl::BudgetedClip(clip) => Ok(clip.frame_i420(sequence, width, height)),
        }
    }

    fn audio_slice_le_bytes(
        &self,
        track_idx: usize,
        sequence: u64,
        samples_per_frame: usize,
    ) -> Option<Vec<u8>> {
        match &self.inner {
            MediaSourceImpl::Mp4Streaming(mp4) => {
                mp4.audio_slice_le_bytes(track_idx, sequence, samples_per_frame)
            }
            MediaSourceImpl::BudgetedClip(clip) => {
                clip.audio_slice_le_bytes(track_idx, sequence, samples_per_frame)
            }
        }
    }

    #[cfg(test)]
    fn is_mp4_streaming(&self) -> bool {
        matches!(self.inner, MediaSourceImpl::Mp4Streaming(_))
    }

    #[cfg(test)]
    fn resident_bytes(&self) -> u64 {
        match &self.inner {
            MediaSourceImpl::Mp4Streaming(mp4) => mp4.resident_bytes(),
            MediaSourceImpl::BudgetedClip(clip) => clip.lease.reserved_bytes(),
        }
    }
}

fn rgb24_to_i420(rgb: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<u8> {
    let uv_w = dst_w / 2;
    let uv_h = dst_h / 2;
    let mut out = vec![0u8; dst_w * dst_h + 2 * uv_w * uv_h];
    let (y_plane, uv_rest) = out.split_at_mut(dst_w * dst_h);
    let (u_plane, v_plane) = uv_rest.split_at_mut(uv_w * uv_h);
    let stride = src_w * 3;
    for row in 0..dst_h {
        let row_src = row.min(src_h.saturating_sub(1)) * stride;
        for col in 0..dst_w {
            let idx = row_src + col.min(src_w.saturating_sub(1)) * 3;
            let r = i32::from(*rgb.get(idx).unwrap_or(&0));
            let g = i32::from(*rgb.get(idx + 1).unwrap_or(&0));
            let b = i32::from(*rgb.get(idx + 2).unwrap_or(&0));
            let y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
            y_plane[row * dst_w + col] = y.clamp(0, 255) as u8;
        }
    }
    for row in 0..uv_h {
        for col in 0..uv_w {
            let mut r_sum = 0i32;
            let mut g_sum = 0i32;
            let mut b_sum = 0i32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let sy = (row * 2 + dy).min(src_h.saturating_sub(1));
                    let sx = (col * 2 + dx).min(src_w.saturating_sub(1));
                    let idx = sy * stride + sx * 3;
                    r_sum += i32::from(*rgb.get(idx).unwrap_or(&0));
                    g_sum += i32::from(*rgb.get(idx + 1).unwrap_or(&0));
                    b_sum += i32::from(*rgb.get(idx + 2).unwrap_or(&0));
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

fn soundtrack_to_48k_stereo_i16(track: &crate::audio_mastering::Soundtrack) -> Vec<i16> {
    let ch = track.channels.max(1);
    let src_rate = track.sample_rate.max(1) as f64;
    let src_frames = track.samples.len() / ch;
    if src_frames == 0 {
        return Vec::new();
    }
    let dst_frames = ((src_frames as f64 * 48_000.0) / src_rate).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(dst_frames * 2);
    let sample_at = |frame: usize, chan: usize| -> f32 {
        let f = frame.min(src_frames - 1);
        let c = chan.min(ch - 1);
        track.samples[f * ch + c]
    };
    for i in 0..dst_frames {
        let pos = (i as f64) * (src_rate / 48_000.0);
        let idx = (pos.floor() as usize).min(src_frames - 1);
        let next = (idx + 1).min(src_frames - 1);
        let frac = (pos - idx as f64) as f32;
        let l = sample_at(idx, 0) * (1.0 - frac) + sample_at(next, 0) * frac;
        let r = if ch >= 2 {
            sample_at(idx, 1) * (1.0 - frac) + sample_at(next, 1) * frac
        } else {
            l
        };
        out.push((l.clamp(-1.0, 1.0) * 32_767.0).round() as i16);
        out.push((r.clamp(-1.0, 1.0) * 32_767.0).round() as i16);
    }
    out
}

fn encoder_share_key(
    width: u32,
    height: u32,
    fps: u32,
    codec: LiveVideoCodec,
    bitrate_kbps: u32,
    max_bitrate_kbps: Option<u32>,
    rate_control: &str,
    gop: u32,
) -> String {
    format!(
        "{width}x{height}@{fps} {} {bitrate_kbps}k max{max_bitrate_kbps:?} rc:{rate_control} gop{gop}",
        codec_id_str(codec),
    )
}

/// Pool of live encoders shared across destinations whose resolved picture
/// signature (width, height, fps, codec, bitrate, peak bitrate, rate control,
/// and keyframe interval) matches.
struct SharedEncoderPool {
    encoders: Mutex<BTreeMap<String, Arc<SharedVideoEncoder>>>,
    next_encoder_id: AtomicUsize,
    opened_count: AtomicUsize,
    total_encode_calls: Arc<AtomicU64>,
}

impl SharedEncoderPool {
    fn new() -> Self {
        Self {
            encoders: Mutex::new(BTreeMap::new()),
            next_encoder_id: AtomicUsize::new(1),
            opened_count: AtomicUsize::new(0),
            total_encode_calls: Arc::new(AtomicU64::new(0)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn acquire(
        &self,
        share_key: &str,
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        rate_control: &str,
        gop: u32,
        preference: EncoderPreference,
        requested: LiveVideoCodec,
        cpu_mv_threads: usize,
    ) -> R<Arc<SharedVideoEncoder>> {
        let mut map = self.encoders.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(share_key) {
            existing.attach_consumer();
            return Ok(Arc::clone(existing));
        }
        let encoder = SendLiveEncoder::open_strict_codec(
            width,
            height,
            fps,
            bitrate_kbps,
            max_bitrate_kbps,
            rate_control,
            gop,
            preference,
            requested,
            cpu_mv_threads,
        )?;
        let encoder_id = self.next_encoder_id.fetch_add(1, Ordering::SeqCst);
        self.opened_count.fetch_add(1, Ordering::SeqCst);
        let shared = Arc::new(SharedVideoEncoder::new(
            encoder_id,
            encoder,
            requested,
            rate_control.to_string(),
            width as u32,
            height as u32,
            fps,
            bitrate_kbps,
            max_bitrate_kbps,
            gop,
            cpu_mv_threads,
        ));
        map.insert(share_key.to_string(), Arc::clone(&shared));
        Ok(shared)
    }

    /// Adapt one consumer from `old_share_key` to `new_share_key`.
    ///
    /// - If another live encoder already matches `new_share_key`, the consumer
    ///   detaches from `current` and joins that encoder without opening another.
    /// - Otherwise, if `current` is shared with sibling destinations, this
    ///   consumer detaches from `current` and opens a fresh encoder tracked in
    ///   this pool (incrementing `opened_count`).
    /// - Otherwise (`current` has only this consumer), `current` adapts in
    ///   place and is re-keyed to `new_share_key` without opening another
    ///   encoder.
    #[allow(clippy::too_many_arguments)]
    fn adapt_bitrate(
        &self,
        old_share_key: &str,
        new_share_key: &str,
        current: &Arc<SharedVideoEncoder>,
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        rate_control: &str,
        gop: u32,
        preference: EncoderPreference,
        requested: LiveVideoCodec,
        cpu_mv_threads: usize,
    ) -> R<Arc<SharedVideoEncoder>> {
        let mut map = self.encoders.lock().unwrap_or_else(|e| e.into_inner());
        if old_share_key == new_share_key {
            return Ok(Arc::clone(current));
        }
        if let Some(existing) = map.get(new_share_key).cloned() {
            if !Arc::ptr_eq(&existing, current) {
                existing.attach_consumer();
                if current.detach_consumer() == 0
                    && map
                        .get(old_share_key)
                        .is_some_and(|entry| Arc::ptr_eq(entry, current))
                {
                    map.remove(old_share_key);
                }
                return Ok(existing);
            }
        }
        if current.is_shared() {
            let fresh = SendLiveEncoder::open_strict_codec(
                width,
                height,
                fps,
                bitrate_kbps,
                max_bitrate_kbps,
                rate_control,
                gop,
                preference,
                requested,
                cpu_mv_threads,
            )?;
            current.detach_consumer();
            let encoder_id = self.next_encoder_id.fetch_add(1, Ordering::SeqCst);
            self.opened_count.fetch_add(1, Ordering::SeqCst);
            let shared = Arc::new(SharedVideoEncoder::new(
                encoder_id,
                fresh,
                requested,
                rate_control.to_string(),
                width as u32,
                height as u32,
                fps,
                bitrate_kbps,
                max_bitrate_kbps,
                gop,
                cpu_mv_threads,
            ));
            map.insert(new_share_key.to_string(), Arc::clone(&shared));
            return Ok(shared);
        }

        current.set_bitrate_in_place(bitrate_kbps, max_bitrate_kbps)?;
        if map
            .get(old_share_key)
            .is_some_and(|entry| Arc::ptr_eq(entry, current))
        {
            map.remove(old_share_key);
        }
        map.insert(new_share_key.to_string(), Arc::clone(current));
        Ok(Arc::clone(current))
    }

    fn release_unused(&self, share_key: &str, encoder: &Arc<SharedVideoEncoder>) {
        let mut map = self.encoders.lock().unwrap_or_else(|e| e.into_inner());
        if encoder.detach_consumer() == 0 {
            if map.get(share_key).is_some_and(|e| Arc::ptr_eq(e, encoder)) {
                map.remove(share_key);
                if encoder.encode_calls() == 0 {
                    self.opened_count.fetch_sub(1, Ordering::SeqCst);
                }
            }
        }
    }

    fn detach_on_drop(&self, share_key: &str, encoder: &Arc<SharedVideoEncoder>) {
        let mut map = self.encoders.lock().unwrap_or_else(|e| e.into_inner());
        if encoder.detach_consumer() == 0
            && map.get(share_key).is_some_and(|e| Arc::ptr_eq(e, encoder))
        {
            map.remove(share_key);
        }
    }

    fn opened_count(&self) -> usize {
        self.opened_count.load(Ordering::SeqCst)
    }

    fn total_encode_calls(&self) -> u64 {
        self.total_encode_calls.load(Ordering::SeqCst)
    }
}

struct SharedEncoderState {
    encoder: SendLiveEncoder,
    rate_control: String,
    target_width: u32,
    target_height: u32,
    fps: u32,
    bitrate_kbps: u32,
    max_bitrate_kbps: Option<u32>,
    gop: u32,
    cpu_mv_threads: usize,
    last_sequence: Option<u64>,
    last_frames: Vec<EncodedVideoFrame>,
    cached_config_record: Option<Vec<u8>>,
    flushed_frames: Option<Vec<EncodedVideoFrame>>,
}

struct SharedVideoEncoder {
    encoder_id: usize,
    consumers: AtomicUsize,
    encode_calls: AtomicU64,
    state: Mutex<SharedEncoderState>,
}

impl SharedVideoEncoder {
    #[allow(clippy::too_many_arguments)]
    fn new(
        encoder_id: usize,
        encoder: SendLiveEncoder,
        _requested_codec: LiveVideoCodec,
        rate_control: String,
        target_width: u32,
        target_height: u32,
        fps: u32,
        bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        gop: u32,
        cpu_mv_threads: usize,
    ) -> Self {
        Self {
            encoder_id,
            consumers: AtomicUsize::new(1),
            encode_calls: AtomicU64::new(0),
            state: Mutex::new(SharedEncoderState {
                encoder,
                rate_control,
                target_width,
                target_height,
                fps,
                bitrate_kbps,
                max_bitrate_kbps,
                gop,
                cpu_mv_threads,
                last_sequence: None,
                last_frames: Vec::new(),
                cached_config_record: None,
                flushed_frames: None,
            }),
        }
    }

    fn attach_consumer(&self) {
        self.consumers.fetch_add(1, Ordering::SeqCst);
    }

    fn detach_consumer(&self) -> usize {
        self.consumers
            .fetch_sub(1, Ordering::SeqCst)
            .saturating_sub(1)
    }

    fn encoder_id(&self) -> usize {
        self.encoder_id
    }

    fn encode_calls(&self) -> u64 {
        self.encode_calls.load(Ordering::SeqCst)
    }

    fn is_shared(&self) -> bool {
        self.consumers.load(Ordering::SeqCst) > 1
    }

    fn codec(&self) -> LiveVideoCodec {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .encoder
            .codec()
    }

    fn label(&self) -> String {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .encoder
            .label()
    }

    fn is_hardware(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .encoder
            .is_hardware()
    }

    fn software_sps_pps(&self) -> Option<(Vec<u8>, Vec<u8>)> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .encoder
            .software_sps_pps()
            .map(|(sps, pps)| (sps.to_vec(), pps.to_vec()))
    }

    /// Encode `frame` once per `(sequence, encoder_signature)` and reuse the
    /// compressed access units across all destinations sharing this encoder.
    fn encode_or_reuse(
        &self,
        frame: &Frame,
        topo: &ComputeTopology,
        pts_ms: u64,
        need_keyframe: bool,
        encode_counter: &AtomicU64,
    ) -> R<(Vec<EncodedVideoFrame>, Option<Vec<u8>>)> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.last_sequence == Some(frame.sequence)
            && !st.last_frames.is_empty()
            && (!need_keyframe || st.last_frames.iter().any(|f| f.keyframe))
        {
            return Ok((st.last_frames.clone(), st.cached_config_record.clone()));
        }

        let src_w = frame.width as usize;
        let src_h = frame.height as usize;
        let dst_w = st.target_width as usize;
        let dst_h = st.target_height as usize;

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

        let active_codec = st.encoder.codec();
        let fps = st.fps;
        let encoded_frames = match st
            .encoder
            .encode_i420(topo, y, u, v, fps, pts_ms, need_keyframe)
        {
            Ok(frames) => frames,
            Err(hw_err) => {
                if !st.encoder.is_hardware() || active_codec != LiveVideoCodec::H264 {
                    return Err(format!(
                        "{} live encoder failed: {hw_err}",
                        active_codec.label()
                    ));
                }
                let bitrate = st.bitrate_kbps;
                let max_br = st.max_bitrate_kbps;
                let rc = st.rate_control.clone();
                let gop = st.gop;
                let mv_threads = st.cpu_mv_threads;
                st.encoder.fallback_to_software_h264(
                    dst_w, dst_h, fps, bitrate, max_br, &rc, gop, mv_threads,
                );
                st.cached_config_record = None;
                st.encoder.encode_i420(topo, y, u, v, fps, pts_ms, true)?
            }
        };
        self.encode_calls.fetch_add(1, Ordering::SeqCst);
        encode_counter.fetch_add(1, Ordering::SeqCst);
        for encoded in &encoded_frames {
            if let Some(ref cfg) = encoded.config_record {
                st.cached_config_record = Some(cfg.clone());
            }
        }
        st.last_sequence = Some(frame.sequence);
        st.last_frames = encoded_frames.clone();
        Ok((encoded_frames, st.cached_config_record.clone()))
    }

    fn set_bitrate_in_place(&self, safe_bitrate: u32, max_bitrate_kbps: Option<u32>) -> R<()> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let width = st.target_width as usize;
        let height = st.target_height as usize;
        let fps = st.fps;
        let rc = st.rate_control.clone();
        let gop = st.gop;
        let mv_threads = st.cpu_mv_threads;
        st.encoder.set_bitrate_kbps(
            safe_bitrate,
            max_bitrate_kbps,
            &rc,
            width,
            height,
            fps,
            gop,
            mv_threads,
        )?;
        st.bitrate_kbps = safe_bitrate;
        st.max_bitrate_kbps = max_bitrate_kbps;
        st.last_sequence = None;
        st.last_frames.clear();
        if !st.encoder.is_hardware() {
            st.cached_config_record = None;
        }
        Ok(())
    }

    fn flush_once(&self) -> (Vec<EncodedVideoFrame>, Option<Vec<u8>>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.flushed_frames.is_none() {
            let trailing = st.encoder.flush_frames();
            for encoded in &trailing {
                if let Some(ref cfg) = encoded.config_record {
                    st.cached_config_record = Some(cfg.clone());
                }
            }
            st.flushed_frames = Some(trailing);
        }
        (
            st.flushed_frames.clone().unwrap_or_default(),
            st.cached_config_record.clone(),
        )
    }
}

/// Product streaming runtime wired to the real encoders, real network
/// transports, persistent virtual camera sink, live studio audio/video, and
/// optional live studio hotkey dispatcher.
pub(crate) struct ProductStreamingRuntime<'a> {
    live_studio: Option<&'a dyn LiveStudioBridge>,
    parallel_targets: usize,
    yolo: bool,
    encoder_pool: Arc<SharedEncoderPool>,
    media_cache: Mutex<Option<(String, u64, bool, Arc<StreamingMediaSource>)>>,
}

impl<'a> ProductStreamingRuntime<'a> {
    pub(crate) fn new(
        live_studio: Option<&'a dyn LiveStudioBridge>,
        parallel_targets: usize,
    ) -> Self {
        Self::new_with_yolo(live_studio, parallel_targets, false)
    }

    pub(crate) fn new_with_yolo(
        live_studio: Option<&'a dyn LiveStudioBridge>,
        parallel_targets: usize,
        yolo: bool,
    ) -> Self {
        Self {
            live_studio,
            parallel_targets: parallel_targets.max(1),
            yolo,
            encoder_pool: Arc::new(SharedEncoderPool::new()),
            media_cache: Mutex::new(None),
        }
    }

    fn effective_yolo(&self) -> bool {
        self.yolo || shared_config().mode.is_yolo()
    }

    fn load_media_file(&self, path: &str) -> R<Arc<StreamingMediaSource>> {
        let epoch = budget_config_epoch();
        let yolo = self.effective_yolo();
        let mut guard = self.media_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((ref cached_path, cached_epoch, cached_yolo, ref media)) = *guard {
            if cached_path == path && cached_epoch == epoch && cached_yolo == yolo {
                return Ok(Arc::clone(media));
            }
        }
        // Release any prior cached reader before opening the replacement so
        // its BudgetLease frees immediately.
        *guard = None;
        let loaded = Arc::new(StreamingMediaSource::open(path, yolo)?);
        *guard = Some((path.to_string(), epoch, yolo, Arc::clone(&loaded)));
        Ok(loaded)
    }
}

impl StreamingRuntime for ProductStreamingRuntime<'_> {
    fn connect_target(
        &self,
        target: &TargetRecord,
        bitrate_kbps: u32,
        fps: u32,
    ) -> R<Box<dyn FrameSink>> {
        self.connect_target_for_source(target, bitrate_kbps, fps, &MediaSourceSelection::LiveStudio)
    }

    fn connect_target_for_source(
        &self,
        target: &TargetRecord,
        bitrate_kbps: u32,
        fps: u32,
        source: &MediaSourceSelection,
    ) -> R<Box<dyn FrameSink>> {
        let audio_feed = self.live_studio.and_then(|s| s.live_audio_feed());
        let media_source = match source {
            MediaSourceSelection::MediaFile(path) => Some(self.load_media_file(path)?),
            _ => None,
        };
        let sink = ProductDestinationSink::connect_shared(
            target,
            bitrate_kbps,
            fps,
            self.parallel_targets,
            DEFAULT_TRANSPORT_TIMEOUT,
            audio_feed,
            media_source,
            &self.encoder_pool,
        )?;
        Ok(Box::new(sink))
    }

    fn capture_program_frame(&self, sequence: u64, width: u32, height: u32) -> R<Frame> {
        self.capture_program_frame_with_source(
            sequence,
            width,
            height,
            &MediaSourceSelection::LiveStudio,
        )
        .map(|(frame, _)| frame)
    }

    fn capture_program_frame_with_source(
        &self,
        sequence: u64,
        width: u32,
        height: u32,
        source: &MediaSourceSelection,
    ) -> R<(Frame, String)> {
        let _scratch = (!self.yolo)
            .then(|| picture_memory(width, height))
            .transpose()?;
        match source {
            MediaSourceSelection::LiveStudio => {
                if let Some(studio) = self.live_studio {
                    if let Some(bgra_frame) = studio.latest_program_frame() {
                        if bgra_frame.width >= 2 && bgra_frame.height >= 2 {
                            let i420 =
                                bgra_to_i420(&bgra_frame.bgra, bgra_frame.width, bgra_frame.height);
                            let pixels = if bgra_frame.width == width && bgra_frame.height == height
                            {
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
                            return Ok((
                                Frame::new(sequence, width, height, PixelFormat::I420, pixels),
                                "live_studio_program".to_string(),
                            ));
                        }
                    }
                }
                Err("no live studio program frame is active; start a studio program source, pass a real media 'source' path, or explicitly set 'test_pattern': true to send a test pattern".into())
            }
            MediaSourceSelection::MediaFile(path) => {
                let media = self.load_media_file(path)?;
                Ok((
                    media.frame_i420(sequence, width, height)?,
                    "media_file".to_string(),
                ))
            }
            MediaSourceSelection::TestPattern => Ok((
                generate_structured_i420_frame(sequence, width, height),
                "test_pattern".to_string(),
            )),
        }
    }

    fn publish_vcam(&self, config: &CameraConfig) -> R<VcamPublishReport> {
        self.publish_vcam_with_source(config, &MediaSourceSelection::LiveStudio)
    }

    fn publish_vcam_with_source(
        &self,
        config: &CameraConfig,
        media_source: &MediaSourceSelection,
    ) -> R<VcamPublishReport> {
        let _scratch = (!self.yolo)
            .then(|| picture_memory(config.width, config.height))
            .transpose()?;
        let seq = disc_library::streaming_outputs::live_recorder_vcam_last_receipt()
            .map_or(0, |receipt| receipt.frames_published);
        let format = config.preferred_format;
        let (bgra_bytes, source) = match media_source {
            MediaSourceSelection::LiveStudio => {
                let Some(frame) = self.live_studio.and_then(|s| s.latest_program_frame()) else {
                    return Err("no live studio program frame is active for virtual camera publish; start a studio program source, pass a real media 'source' path, or explicitly set 'test_pattern': true to send a test pattern".into());
                };
                let bgra = if frame.width == config.width && frame.height == config.height {
                    frame.bgra
                } else {
                    let i420 = bgra_to_i420(&frame.bgra, frame.width, frame.height);
                    let scaled = rescale_i420_bytes(
                        &i420,
                        frame.width as usize,
                        frame.height as usize,
                        config.width as usize,
                        config.height as usize,
                    );
                    i420_to_bgra(&scaled, config.width, config.height)
                };
                (bgra, "live_studio_program")
            }
            MediaSourceSelection::MediaFile(path) => {
                let media = self.load_media_file(path)?;
                let i420 = media.frame_i420(seq, config.width, config.height)?;
                (
                    i420_to_bgra(i420.as_slice(), config.width, config.height),
                    "media_file",
                )
            }
            MediaSourceSelection::TestPattern => {
                let i420 = generate_structured_i420_frame(seq, config.width, config.height);
                (
                    i420_to_bgra(i420.as_slice(), config.width, config.height),
                    "test_pattern",
                )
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
        let receipt = disc_library::streaming_outputs::publish_live_vcam_frame_with_config(
            config,
            now_ms(),
            frame_pixels,
            &bgra_bytes,
        )?;
        Ok(VcamPublishReport {
            accepted: receipt.accepted,
            overwrote: receipt.overwrote,
            dropped_frames: receipt.dropped_frames,
            frames_published: receipt.frames_published,
            ring_depth: receipt.ring_depth,
            sink_kind: receipt.sink_kind,
            os_device: receipt.os_device,
            os_sink_active: receipt.os_sink_active,
            sink_status: receipt.sink_status,
            source: source.to_string(),
        })
    }

    fn default_failover_policy(&self) -> FailoverPolicy {
        failover_policy_from_runtime_settings()
    }

    fn actual_encoder_stats(&self) -> Option<(usize, u64)> {
        Some((
            self.encoder_pool.opened_count(),
            self.encoder_pool.total_encode_calls(),
        ))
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
                state.hotkey_state.recording_active = live_result
                    .as_ref()
                    .map_or(!state.hotkey_state.recording_active, |(_, v)| {
                        v["running"] == true
                    });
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
                state.hotkey_state.streaming_active = live_result
                    .as_ref()
                    .map_or(!state.hotkey_state.streaming_active, |(_, v)| {
                        v["running"] == true
                    });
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
                if !live_studio {
                    state.hotkey_state.replay_active = !state.hotkey_state.replay_active;
                }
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
                    let mut scenes = crate::screen_capture::studio::scene::SceneSet::load()?;
                    if scenes.scenes.is_empty() {
                        return Err("No scene is available to switch to".into());
                    }
                    scenes.active = (scenes.active + 1) % scenes.scenes.len();
                    scenes.save()?;
                    switched_scene = Some(scenes.scenes[scenes.active].name.clone());
                }
                let summary = if let Some((ref live_msg, _)) = live_result {
                    live_msg.clone()
                } else if let Some(ref name) = switched_scene {
                    format!("Switched active scene to {name}")
                } else {
                    return Err("No scene was selected".into());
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
                state.hotkey_state.source_muted = live_result
                    .as_ref()
                    .map_or(!state.hotkey_state.source_muted, |(_, v)| {
                        v["muted"] == true
                    });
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
            summary: live_result.map_or(summary, |(message, _)| message),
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
        aac_tracks: Vec<AacPcmStream>,
    },
    Rist {
        sink: RistStreamSink,
        aac_tracks: Vec<AacPcmStream>,
    },
    Whip(WhipStreamSink),
}

impl ProductTransport {
    fn wire_bytes_total(&self) -> u64 {
        match self {
            Self::Rtmp(rtmp) => rtmp.wire_bytes_sent(),
            Self::Srt { sink, .. } => sink.wire_bytes_sent(),
            Self::Rist { sink, .. } => sink.wire_bytes_sent(),
            Self::Whip(whip) => whip.wire_bytes_sent(),
        }
    }

    /// The round-trip time the transport's own acknowledgements measure.
    /// Only the SRT link answers with acknowledgements, so the RTMP and
    /// WHIP paths report `None` and the status panel shows no RTT for them.
    fn network_rtt_ms(&self) -> Option<u64> {
        match self {
            Self::Srt { sink, .. } => sink.network_rtt_ms(),
            Self::Rtmp(_) | Self::Whip(_) | Self::Rist { .. } => None,
        }
    }

    fn audio_tracks_transmitted(&self, configured: u32) -> u32 {
        if configured == 0 {
            return 0;
        }
        match self {
            Self::Rtmp(_) | Self::Srt { .. } | Self::Rist { .. } => configured,
            // RFC 9725 WHIP negotiates a single bundled WebRTC m=audio track.
            Self::Whip(_) => 1,
        }
    }

    fn telemetry_counters(
        &self,
        local_tx_bitrate_kbps: Option<f64>,
    ) -> disc_library::stream_health::ProtocolCounters {
        match self {
            Self::Rtmp(rtmp) => rtmp.telemetry_counters(local_tx_bitrate_kbps),
            Self::Srt { sink, .. } => sink.telemetry_counters(local_tx_bitrate_kbps),
            Self::Rist { sink, .. } => sink.telemetry_counters(local_tx_bitrate_kbps),
            Self::Whip(whip) => whip.telemetry_counters(local_tx_bitrate_kbps),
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
            Self::Rist { sink, .. } => {
                let _ = sink.finish();
            }
            Self::Whip(whip) => {
                let _ = whip.finish();
            }
        }
    }
}

enum HwEncoderMsg {
    Encode {
        topo: ComputeTopology,
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
        fps: u32,
        pts_ms: u64,
        force_key: bool,
        reply: std::sync::mpsc::SyncSender<R<Vec<EncodedVideoFrame>>>,
    },
    SetBitrate {
        bitrate_kbps: u32,
        reply: std::sync::mpsc::SyncSender<bool>,
    },
    Flush {
        reply: std::sync::mpsc::SyncSender<Vec<EncodedVideoFrame>>,
    },
}

enum HwInitOutcome {
    Software(Box<RealH264Encoder>),
    Hardware {
        codec: LiveVideoCodec,
        label: String,
        tx: std::sync::mpsc::SyncSender<HwEncoderMsg>,
    },
}

/// Thread-safe, zero-`unsafe` wrapper around [`LiveVideoEncoder`]: pure-Rust
/// CPU H.264 runs directly inline; R20 hardware encoders (NVENC / Vulkan
/// Video / VA-API / Media Foundation) live on a dedicated OS thread from open
/// through flush and drop so CUDA/COM/VAAPI/Vulkan contexts stay thread-affine.
enum SendLiveEncoder {
    Hardware {
        codec: LiveVideoCodec,
        label: String,
        tx: Option<std::sync::mpsc::SyncSender<HwEncoderMsg>>,
        join: Option<std::thread::JoinHandle<()>>,
    },
    Software(Box<RealH264Encoder>),
}

impl SendLiveEncoder {
    #[allow(clippy::too_many_arguments)]
    fn open_strict_codec(
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        rate_control: &str,
        gop: u32,
        preference: EncoderPreference,
        requested: LiveVideoCodec,
        cpu_mv_threads: usize,
    ) -> R<Self> {
        if preference == EncoderPreference::Software {
            return match LiveVideoEncoder::open_strict_codec_with_rc(
                width,
                height,
                fps,
                bitrate_kbps,
                max_bitrate_kbps,
                rate_control,
                gop,
                preference,
                requested,
                cpu_mv_threads,
            )? {
                LiveVideoEncoder::SoftwareCabac(sw) => Ok(Self::Software(Box::new(sw))),
                _ => unreachable!("Software preference always opens SoftwareCabac"),
            };
        }

        let rate_control_owned = rate_control.to_owned();
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<R<HwInitOutcome>>(1);
        let join = std::thread::Builder::new()
            .name("stream-hw-enc".to_string())
            .spawn(move || {
                match LiveVideoEncoder::open_strict_codec_with_rc(
                    width,
                    height,
                    fps,
                    bitrate_kbps,
                    max_bitrate_kbps,
                    &rate_control_owned,
                    gop,
                    preference,
                    requested,
                    cpu_mv_threads,
                ) {
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                    }
                    Ok(LiveVideoEncoder::SoftwareCabac(sw)) => {
                        let _ = init_tx.send(Ok(HwInitOutcome::Software(Box::new(sw))));
                    }
                    Ok(mut hw) => {
                        let codec = hw.codec();
                        let label = hw.label();
                        let (cmd_tx, cmd_rx) = std::sync::mpsc::sync_channel::<HwEncoderMsg>(1);
                        if init_tx
                            .send(Ok(HwInitOutcome::Hardware {
                                codec,
                                label,
                                tx: cmd_tx,
                            }))
                            .is_err()
                        {
                            return;
                        }
                        let mut pixel_buf = Vec::new();
                        while let Ok(msg) = cmd_rx.recv() {
                            match msg {
                                HwEncoderMsg::Encode {
                                    topo,
                                    y,
                                    u,
                                    v,
                                    fps,
                                    pts_ms,
                                    force_key,
                                    reply,
                                } => {
                                    let res = hw.encode_i420(
                                        &topo,
                                        &y,
                                        &u,
                                        &v,
                                        &mut pixel_buf,
                                        fps,
                                        pts_ms,
                                        force_key,
                                    );
                                    let _ = reply.send(res);
                                }
                                HwEncoderMsg::SetBitrate {
                                    bitrate_kbps,
                                    reply,
                                } => {
                                    let _ = reply.send(hw.set_hardware_bitrate_kbps(bitrate_kbps));
                                }
                                HwEncoderMsg::Flush { reply } => {
                                    let _ = reply.send(hw.flush_frames());
                                    break;
                                }
                            }
                        }
                    }
                }
            })
            .map_err(|e| format!("spawn live encoder worker: {e}"))?;

        match init_rx
            .recv()
            .map_err(|_| "live encoder worker exited before initialization".to_string())?
        {
            Ok(HwInitOutcome::Software(sw)) => {
                let _ = join.join();
                Ok(Self::Software(sw))
            }
            Ok(HwInitOutcome::Hardware { codec, label, tx }) => Ok(Self::Hardware {
                codec,
                label,
                tx: Some(tx),
                join: Some(join),
            }),
            Err(e) => {
                let _ = join.join();
                Err(e)
            }
        }
    }

    fn codec(&self) -> LiveVideoCodec {
        match self {
            Self::Hardware { codec, .. } => *codec,
            Self::Software(_) => LiveVideoCodec::H264,
        }
    }

    fn label(&self) -> String {
        match self {
            Self::Hardware { label, .. } => label.clone(),
            Self::Software(_) => "Pure-Rust CABAC H.264".into(),
        }
    }

    fn is_hardware(&self) -> bool {
        matches!(self, Self::Hardware { .. })
    }

    fn software_sps_pps(&self) -> Option<(&[u8], &[u8])> {
        match self {
            Self::Software(sw) => Some((sw.sps_nal(), sw.pps_nal())),
            Self::Hardware { .. } => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_i420(
        &mut self,
        topo: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        fps: u32,
        pts_ms: u64,
        force_key: bool,
    ) -> R<Vec<EncodedVideoFrame>> {
        match self {
            Self::Software(sw) => {
                let pts_us = pts_ms.saturating_mul(1_000);
                let (compressed, _receipt) = if sw.config.max_bitrate_kbps.is_some()
                    || matches!(
                        sw.config.rate_control,
                        crate::media_pipeline::h264::RateControlMode::Cbr
                    ) {
                    sw.encode_yuv420p_checked(topo, y, u, v, pts_us, force_key)?
                } else {
                    sw.encode_yuv420p(topo, y, u, v, pts_us, force_key)
                };
                let config_record = compressed.keyframe.then(|| sw.avcc_record());
                Ok(vec![EncodedVideoFrame {
                    codec: LiveVideoCodec::H264,
                    sample: compressed.avcc_sample,
                    keyframe: compressed.keyframe,
                    config_record,
                }])
            }
            Self::Hardware { tx, .. } => {
                let sender = tx
                    .as_ref()
                    .ok_or_else(|| "hardware live encoder worker stopped".to_string())?;
                let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
                sender
                    .send(HwEncoderMsg::Encode {
                        topo: topo.clone(),
                        y: y.to_vec(),
                        u: u.to_vec(),
                        v: v.to_vec(),
                        fps,
                        pts_ms,
                        force_key,
                        reply: reply_tx,
                    })
                    .map_err(|_| "hardware live encoder channel closed".to_string())?;
                reply_rx.recv().map_err(|_| {
                    "hardware live encoder worker terminated during encode".to_string()
                })?
            }
        }
    }

    fn flush_frames(&mut self) -> Vec<EncodedVideoFrame> {
        match self {
            Self::Software(_) => Vec::new(),
            Self::Hardware { tx, join, .. } => {
                let trailing = if let Some(sender) = tx.take() {
                    let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
                    if sender.send(HwEncoderMsg::Flush { reply: reply_tx }).is_ok() {
                        reply_rx.recv().unwrap_or_default()
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                if let Some(handle) = join.take() {
                    let _ = handle.join();
                }
                trailing
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fallback_to_software_h264(
        &mut self,
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        rate_control: &str,
        gop: u32,
        cpu_mv_threads: usize,
    ) {
        let mut h264_cfg = H264EncoderConfig::new(width, height, fps.max(1), bitrate_kbps.max(1));
        h264_cfg.rate_control = StreamEncoderSettings::h264_rate_control_mode(rate_control);
        h264_cfg.max_bitrate_kbps = match h264_cfg.rate_control {
            crate::media_pipeline::h264::RateControlMode::Cbr => Some(
                max_bitrate_kbps
                    .unwrap_or(bitrate_kbps.max(1))
                    .max(bitrate_kbps.max(1)),
            ),
            _ => max_bitrate_kbps.map(|m| m.max(bitrate_kbps.max(1))),
        };
        h264_cfg.keyframe_interval = gop.max(1);
        h264_cfg.b_frames = 0;
        let mut sw = RealH264Encoder::with_config(h264_cfg);
        sw.set_frame_rate(fps.max(1), 1);
        sw.mv_track_threads = cpu_mv_threads.max(1);
        *self = Self::Software(Box::new(sw));
    }

    #[allow(clippy::too_many_arguments)]
    fn set_bitrate_kbps(
        &mut self,
        bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        rate_control: &str,
        width: usize,
        height: usize,
        fps: u32,
        gop: u32,
        cpu_mv_threads: usize,
    ) -> R<()> {
        let safe_bitrate = bitrate_kbps.max(1);
        match self {
            Self::Software(_) => {
                self.fallback_to_software_h264(
                    width,
                    height,
                    fps,
                    safe_bitrate,
                    max_bitrate_kbps,
                    rate_control,
                    gop,
                    cpu_mv_threads,
                );
                Ok(())
            }
            Self::Hardware { tx, .. } => {
                let sender = tx
                    .as_ref()
                    .ok_or_else(|| "hardware live encoder worker stopped".to_string())?;
                let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
                sender
                    .send(HwEncoderMsg::SetBitrate {
                        bitrate_kbps: safe_bitrate,
                        reply: reply_tx,
                    })
                    .map_err(|_| "hardware live encoder channel closed".to_string())?;
                let _ = reply_rx.recv();
                Ok(())
            }
        }
    }
}

impl Drop for SendLiveEncoder {
    fn drop(&mut self) {
        if let Self::Hardware { tx, join, .. } = self {
            tx.take();
            if let Some(handle) = join.take() {
                let _ = handle.join();
            }
        }
    }
}

fn failover_policy_from_runtime_settings() -> FailoverPolicy {
    let mut policy = FailoverPolicy::default();
    if let Ok(settings) = crate::engine_cli::runtime_settings() {
        if let Ok(promote) = settings.get_int("stream.failover_promote_after_failures") {
            if let Ok(val) = u32::try_from(promote) {
                if val >= 1 {
                    policy.promote_after_failures = val;
                }
            }
        }
        if let Ok(hold) = settings.get_int("stream.failover_hold_ms") {
            if let Ok(val) = u64::try_from(hold) {
                policy.hold_ms = val;
            }
        }
        if let Ok(fb) = settings.get_text("stream.failover_failback") {
            if let Some(parsed) = FailbackPolicy::parse(&fb.trim().to_ascii_lowercase()) {
                policy.failback = parsed;
            }
        }
    }
    policy
}

struct ProductDestinationSink {
    _picture_memory: disc_library::memory_budget::BudgetLease,
    transport: ProductTransport,
    encoder_pool: Arc<SharedEncoderPool>,
    share_key: String,
    encoder: Arc<SharedVideoEncoder>,
    total_encode_calls: Arc<AtomicU64>,
    requested_codec: LiveVideoCodec,
    rate_control: String,
    topo: ComputeTopology,
    target_width: u32,
    target_height: u32,
    fps: u32,
    bitrate_kbps: u32,
    max_bitrate_kbps: Option<u32>,
    audio_bitrate_kbps: u32,
    keyframe_interval_seconds: u32,
    gop: u32,
    cpu_mv_threads: usize,
    audio_tracks: u32,
    audio_feed: Option<LiveStudioAudioFeed>,
    media_source: Option<Arc<StreamingMediaSource>>,
    audio_source: String,
    cached_config_record: Option<Vec<u8>>,
    config_sent: bool,
    force_next_keyframe: bool,
    frames_submitted: u64,
    last_pts_ms: u64,
    last_wire_bytes: usize,
}

fn parse_target_codec(raw: &str) -> R<LiveVideoCodec> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "h264" => Ok(LiveVideoCodec::H264),
        "hevc" => Ok(LiveVideoCodec::Hevc),
        "av1" => Ok(LiveVideoCodec::Av1),
        other => Err(format!(
            "unsupported streaming_outputs video codec '{other}' (expected h264, hevc, or av1)"
        )),
    }
}

fn codec_id_str(codec: LiveVideoCodec) -> &'static str {
    match codec {
        LiveVideoCodec::H264 => "h264",
        LiveVideoCodec::Hevc => "hevc",
        LiveVideoCodec::Av1 => "av1",
    }
}

fn accelerators_enabled_by_policy() -> bool {
    if let Ok(settings) = crate::engine_cli::runtime_settings() {
        if settings.get_bool("enc.force_software").unwrap_or(false) {
            return false;
        }
        if let Ok((val, origin)) = settings.get_with_origin("enc.device") {
            if origin != disc_library::settings_registry::Origin::BuiltInDefault {
                return !val
                    .as_text()
                    .is_some_and(|dev| dev.trim().eq_ignore_ascii_case("cpu"));
            }
        }
    }
    if crate::queue_device::saved_device_is_cpu(&crate::queue::home()) {
        return false;
    }
    true
}

fn encoder_preference_from_settings() -> EncoderPreference {
    if accelerators_enabled_by_policy() {
        EncoderPreference::Auto
    } else {
        EncoderPreference::Software
    }
}

fn picture_memory(width: u32, height: u32) -> R<disc_library::memory_budget::BudgetLease> {
    // Working BGRA picture and conversion/output buffers. Reserve only for
    // live work, never for the configured maximum number of queued frames.
    let bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(8))
        .ok_or("Picture size overflow")?;
    disc_library::memory_budget::BudgetLease::reserve("studio.stream_picture", bytes, false)
}

impl ProductDestinationSink {
    #[cfg(test)]
    fn connect(
        target: &TargetRecord,
        bitrate_kbps: u32,
        fps: u32,
        parallel_targets: usize,
        timeout: Duration,
        audio_feed: Option<LiveStudioAudioFeed>,
    ) -> R<Self> {
        let pool = Arc::new(SharedEncoderPool::new());
        Self::connect_shared(
            target,
            bitrate_kbps,
            fps,
            parallel_targets,
            timeout,
            audio_feed,
            None,
            &pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn connect_shared(
        target: &TargetRecord,
        bitrate_kbps: u32,
        fps: u32,
        parallel_targets: usize,
        timeout: Duration,
        audio_feed: Option<LiveStudioAudioFeed>,
        media_source: Option<Arc<StreamingMediaSource>>,
        encoder_pool: &Arc<SharedEncoderPool>,
    ) -> R<Self> {
        let stream_cfg = StreamEncoderSettings::from_runtime_settings();
        let target_width = target.effective_width();
        let target_height = target.effective_height();
        let picture_memory = picture_memory(target_width, target_height)?;
        let fps = fps.max(1);
        // Apply independent `stream.*` encoder settings as the authoritative
        // streaming defaults while preserving explicit per-target overrides.
        let safe_bitrate = if target.bitrate_kbps > 0 {
            target.bitrate_kbps
        } else if stream_cfg.video_bitrate_explicit {
            stream_cfg.video_bitrate_kbps.max(1)
        } else {
            bitrate_kbps.max(1)
        };
        let max_bitrate_kbps = stream_cfg.effective_max_bitrate_kbps(safe_bitrate);
        crate::streaming_outputs::validate_audio_tracks(target.audio_tracks, target.protocol)?;
        let tracks = StreamTracks {
            video: true,
            audio: target.audio_tracks > 0,
        };
        let audio_bitrate_kbps = if tracks.audio && target.protocol != StreamProtocol::Whip {
            let registry = crate::engine_cli::runtime_settings().ok();
            let applications = registry
                .as_ref()
                .and_then(|r| r.get_text("capture.app_audio_inputs").ok())
                .and_then(|text| disc_library::studio_audio_mixer::application_inputs(&text).ok())
                .is_some_and(|inputs| !inputs.is_empty());
            let output_explicit = registry.as_ref().and_then(|r| {
                use disc_library::settings_registry::Origin;
                let (value, origin) = r.get_with_origin("output.audio_bitrate_kbps").ok()?;
                if applications
                    || matches!(
                        origin,
                        Origin::UserOverride | Origin::Profile | Origin::CliOrServeSession
                    )
                {
                    value.as_int()
                } else {
                    None
                }
            });
            let raw: i128 = if stream_cfg.audio_bitrate_explicit {
                i128::from(stream_cfg.audio_bitrate_kbps)
            } else if let Some(val) = output_explicit {
                val
            } else {
                i128::from(stream_cfg.audio_bitrate_kbps)
            };
            if applications && raw > 576 {
                return Err("48 kHz stereo AAC-LC supports at most 576 kbps".into());
            }
            u32::try_from(if applications {
                raw.max(192)
            } else {
                raw.clamp(32, 576)
            })
            .map_err(|_| "Audio bitrate exceeds the codec field range")?
        } else {
            0
        };
        let keyframe_interval_seconds = if stream_cfg.keyframe_interval_explicit
            && stream_cfg.keyframe_interval_sec > 0
            && target.keyframe_interval_seconds == 2
        {
            stream_cfg.keyframe_interval_sec
        } else {
            target.keyframe_interval_seconds.max(1)
        };
        let gop = fps
            .checked_mul(keyframe_interval_seconds)
            .ok_or("The keyframe interval exceeds the encoder frame counter")?;
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let cpu_mv_threads = (cores / parallel_targets.max(1)).max(1);
        let effective_codec_str = if target.codec.trim().is_empty()
            || target.codec.eq_ignore_ascii_case("auto")
            || (target.codec.eq_ignore_ascii_case("h264")
                && stream_cfg.video_encoder_explicit
                && !stream_cfg.video_encoder.eq_ignore_ascii_case("auto"))
        {
            if stream_cfg.video_encoder.eq_ignore_ascii_case("auto") {
                "h264"
            } else {
                stream_cfg.video_encoder.as_str()
            }
        } else {
            target.codec.as_str()
        };
        let requested_codec = parse_target_codec(effective_codec_str)?;
        let preference = encoder_preference_from_settings();

        // Acquire a shared encoder for this resolved picture signature so
        // destinations asking for the same picture share ONE real encoder
        // instance rather than opening one per destination.
        let share_key = encoder_share_key(
            target_width,
            target_height,
            fps,
            requested_codec,
            safe_bitrate,
            max_bitrate_kbps,
            &stream_cfg.rate_control,
            gop,
        );
        let encoder = encoder_pool.acquire(
            &share_key,
            target_width as usize,
            target_height as usize,
            fps,
            safe_bitrate,
            max_bitrate_kbps,
            &stream_cfg.rate_control,
            gop,
            preference,
            requested_codec,
            cpu_mv_threads,
        )?;
        let active_codec = encoder.codec();
        let endpoint = match build_endpoint(target, safe_bitrate) {
            Ok(ep) => ep,
            Err(err) => {
                encoder_pool.release_unused(&share_key, &encoder);
                return Err(err);
            }
        };

        let transport_res: R<ProductTransport> = match target.protocol {
            StreamProtocol::Rtmp | StreamProtocol::Rtmps => {
                let meta = RtmpStreamMetadata {
                    width: target_width,
                    height: target_height,
                    fps,
                    video_bitrate_kbps: safe_bitrate,
                    audio_bitrate_kbps,
                    video_codec: RtmpVideoCodec::from_live_codec(active_codec),
                };
                RtmpStreamSink::connect_with_metadata_and_audio_tracks(
                    &endpoint,
                    tracks,
                    meta,
                    RtmpAudioMode::AacLc,
                    target.audio_tracks,
                    timeout,
                )
                .map(ProductTransport::Rtmp)
            }
            StreamProtocol::Srt => SrtStreamSink::connect_with_passphrase(
                &endpoint,
                tracks,
                &target.stream_key,
                timeout,
            )
            .map(|sink| {
                let mut aac_tracks = Vec::with_capacity(target.audio_tracks as usize);
                for _ in 0..target.audio_tracks {
                    aac_tracks.push(AacPcmStream::new(AacEncoder::new(
                        48_000,
                        2,
                        audio_bitrate_kbps,
                    )));
                }
                ProductTransport::Srt { sink, aac_tracks }
            }),
            StreamProtocol::Rist => {
                let sink = RistStreamSink::connect_with_passphrase(
                    &endpoint,
                    tracks,
                    &target.stream_key,
                    timeout,
                )?;
                let mut aac_tracks = Vec::with_capacity(target.audio_tracks as usize);
                for _ in 0..target.audio_tracks {
                    aac_tracks.push(AacPcmStream::new(AacEncoder::new(
                        48_000,
                        2,
                        audio_bitrate_kbps,
                    )));
                }
                Ok(ProductTransport::Rist { sink, aac_tracks })
            }
            StreamProtocol::Whip => {
                let feedback = Arc::new(Mutex::new(WhipEncoderFeedback::default()));
                let fallback_bearer =
                    (!target.stream_key.is_empty()).then_some(target.stream_key.as_str());
                WhipStreamSink::connect_with_codec(
                    &endpoint,
                    tracks,
                    active_codec,
                    safe_bitrate,
                    fallback_bearer,
                    feedback,
                    timeout,
                )
                .and_then(|mut sink| {
                    let negotiated = sink.negotiated_video_codec();
                    if negotiated != active_codec {
                        let _ = sink.finish();
                        return Err(format!(
                            "WHIP server negotiated {} instead of configured codec {}",
                            negotiated.label(),
                            active_codec.label()
                        ));
                    }
                    Ok(ProductTransport::Whip(sink))
                })
            }
        };
        let transport = match transport_res {
            Ok(t) => t,
            Err(err) => {
                encoder_pool.release_unused(&share_key, &encoder);
                return Err(err);
            }
        };

        let initial_audio_source = if target.audio_tracks == 0 {
            "disabled".to_string()
        } else {
            probe_audio_source_kind(audio_feed.as_ref(), media_source.as_deref()).to_string()
        };

        Ok(Self {
            _picture_memory: picture_memory,
            transport,
            encoder_pool: Arc::clone(encoder_pool),
            share_key,
            encoder,
            total_encode_calls: Arc::clone(&encoder_pool.total_encode_calls),
            requested_codec,
            rate_control: stream_cfg.rate_control,
            topo: active_compute_topology(),
            target_width,
            target_height,
            fps,
            bitrate_kbps: safe_bitrate,
            max_bitrate_kbps,
            audio_bitrate_kbps,
            keyframe_interval_seconds,
            gop,
            cpu_mv_threads,
            audio_tracks: target.audio_tracks,
            audio_feed,
            media_source,
            audio_source: initial_audio_source,
            cached_config_record: None,
            config_sent: false,
            force_next_keyframe: false,
            frames_submitted: 0,
            last_pts_ms: 0,
            last_wire_bytes: 0,
        })
    }

    fn emit_encoded_video_frames(
        &mut self,
        frames: Vec<EncodedVideoFrame>,
        shared_config_record: Option<Vec<u8>>,
        pts_ms: u64,
    ) -> R<()> {
        // When a destination shares an encoder or just failed over to a backup
        // endpoint, ensure it emits the decoder configuration record first even
        // if another consumer already received it on an earlier frame.
        if !self.config_sent {
            if let Some(cfg) = shared_config_record
                .clone()
                .or_else(|| frames.iter().find_map(|f| f.config_record.clone()))
            {
                self.cached_config_record = Some(cfg.clone());
                let cfg_pkt = Packet {
                    kind: PacketKind::Config,
                    pts_ms: 0,
                    bytes: cfg,
                };
                match &mut self.transport {
                    ProductTransport::Rtmp(rtmp) => rtmp.write_packet(&cfg_pkt)?,
                    ProductTransport::Srt { sink, .. } => sink.write_packet(&cfg_pkt)?,
                    ProductTransport::Rist { sink, .. } => sink.write_packet(&cfg_pkt)?,
                    ProductTransport::Whip(whip) => whip.write_packet(&cfg_pkt)?,
                }
                self.config_sent = true;
            }
        }
        for encoded in frames {
            if let Some(cfg) = encoded.config_record {
                let changed = self.cached_config_record.as_deref() != Some(cfg.as_slice());
                self.cached_config_record = Some(cfg.clone());
                if !self.config_sent || changed {
                    let cfg_pkt = Packet {
                        kind: PacketKind::Config,
                        pts_ms: if self.config_sent { pts_ms } else { 0 },
                        bytes: cfg,
                    };
                    match &mut self.transport {
                        ProductTransport::Rtmp(rtmp) => rtmp.write_packet(&cfg_pkt)?,
                        ProductTransport::Srt { sink, .. } => sink.write_packet(&cfg_pkt)?,
                        ProductTransport::Rist { sink, .. } => sink.write_packet(&cfg_pkt)?,
                        ProductTransport::Whip(whip) => whip.write_packet(&cfg_pkt)?,
                    }
                    self.config_sent = true;
                }
            }

            let video_kind = if encoded.keyframe {
                PacketKind::KeyFrame
            } else {
                PacketKind::DeltaFrame
            };
            match &mut self.transport {
                ProductTransport::Rtmp(rtmp) => {
                    rtmp.write_packet(&Packet {
                        kind: video_kind,
                        pts_ms,
                        bytes: encoded.sample,
                    })?;
                }
                ProductTransport::Whip(whip) => {
                    whip.write_packet(&Packet {
                        kind: video_kind,
                        pts_ms,
                        bytes: encoded.sample,
                    })?;
                }
                ProductTransport::Srt { sink, .. } => {
                    let payload = match encoded.codec {
                        LiveVideoCodec::H264 => {
                            let param_sets = if encoded.keyframe {
                                if let Some((sps, pps)) = self.encoder.software_sps_pps() {
                                    vec![sps, pps]
                                } else {
                                    self.cached_config_record
                                        .as_deref()
                                        .map(avcc_extract_parameter_sets)
                                        .unwrap_or_default()
                                }
                            } else {
                                Vec::new()
                            };
                            length_prefixed_to_annex_b(&encoded.sample, &param_sets)
                        }
                        LiveVideoCodec::Hevc => {
                            let param_sets = if encoded.keyframe {
                                self.cached_config_record
                                    .as_deref()
                                    .map(hvcc_extract_parameter_sets)
                                    .unwrap_or_default()
                            } else {
                                Vec::new()
                            };
                            length_prefixed_to_annex_b(&encoded.sample, &param_sets)
                        }
                        LiveVideoCodec::Av1 => encoded.sample,
                    };
                    sink.write_packet(&Packet {
                        kind: video_kind,
                        pts_ms,
                        bytes: payload,
                    })?;
                }
                ProductTransport::Rist { sink, .. } => {
                    let payload = match encoded.codec {
                        LiveVideoCodec::H264 => {
                            let param_sets = if encoded.keyframe {
                                if let Some((sps, pps)) = self.encoder.software_sps_pps() {
                                    vec![sps.to_vec(), pps.to_vec()]
                                } else {
                                    self.cached_config_record
                                        .as_deref()
                                        .map(avcc_extract_parameter_sets)
                                        .unwrap_or_default()
                                }
                            } else {
                                Vec::new()
                            };
                            length_prefixed_to_annex_b(&encoded.sample, &param_sets)
                        }
                        LiveVideoCodec::Hevc => {
                            let param_sets = if encoded.keyframe {
                                self.cached_config_record
                                    .as_deref()
                                    .map(hvcc_extract_parameter_sets)
                                    .unwrap_or_default()
                            } else {
                                Vec::new()
                            };
                            length_prefixed_to_annex_b(&encoded.sample, &param_sets)
                        }
                        LiveVideoCodec::Av1 => encoded.sample,
                    };
                    sink.write_packet(&Packet {
                        kind: video_kind,
                        pts_ms,
                        bytes: payload,
                    })?;
                }
            }
        }
        Ok(())
    }

    /// Capture one frame-duration block of 48 kHz stereo PCM for every
    /// configured audio track (`0..self.audio_tracks`) from the live studio
    /// capture/recording pipeline (`LiveCaptureControl.latest_program_audio`)
    /// or replay ring, falling back truthfully to digital silence when no
    /// live audio source is active.
    fn capture_audio_tracks_pcm(
        &mut self,
        sequence: u64,
        samples_per_frame: usize,
    ) -> Vec<Vec<u8>> {
        let track_count = self.audio_tracks as usize;
        let pcm_byte_len = samples_per_frame * 4;
        if track_count == 0 {
            self.audio_source = "disabled".to_string();
            return Vec::new();
        }

        if let Some(ref feed) = self.audio_feed {
            // 1. Live running studio capture/recording mixer ring (highest priority).
            if let Ok(ctrl) = feed.control.lock() {
                if !ctrl.latest_program_audio.is_empty() {
                    let idx = (sequence as usize) % ctrl.latest_program_audio.len();
                    let audio_frame = &ctrl.latest_program_audio[idx];
                    self.audio_source = "live_studio_mixer".to_string();
                    let mut out = Vec::with_capacity(track_count);
                    for track_idx in 0..track_count {
                        let buf = audio_frame
                            .tracks
                            .get(track_idx)
                            .filter(|s| !s.is_empty())
                            .map(|samples| fit_i16_stereo_to_le_bytes(samples, samples_per_frame))
                            .unwrap_or_else(|| vec![0u8; pcm_byte_len]);
                        out.push(buf);
                    }
                    return out;
                }
            }

            // 2. Studio replay ring multi-track audio packets (real captured PCM).
            if let Ok(replay) = feed.replay.lock() {
                // Recording stems may explicitly be excluded from the stream.
                let retained = if replay.recording_labels.is_empty() {
                    replay.retained_audio_packets(64.max(track_count))
                } else {
                    Vec::new()
                };
                if !retained.is_empty() {
                    let mut by_track: BTreeMap<u32, Vec<Vec<u8>>> = BTreeMap::new();
                    for (track_idx, _pts, bytes) in retained {
                        by_track.entry(track_idx).or_default().push(bytes);
                    }
                    if !by_track.is_empty() {
                        self.audio_source = "studio_replay_buffer".to_string();
                        let mut out = Vec::with_capacity(track_count);
                        for track_idx in 0..track_count {
                            let buf = by_track
                                .get(&(track_idx as u32))
                                .filter(|list| !list.is_empty())
                                .map(|list| {
                                    let chosen = &list[(sequence as usize) % list.len()];
                                    fit_pcm_le_bytes(chosen, pcm_byte_len)
                                })
                                .unwrap_or_else(|| vec![0u8; pcm_byte_len]);
                            out.push(buf);
                        }
                        return out;
                    }
                }
            }
        }

        // 3. Real audio tracks decoded from an explicit media file source.
        if let Some(ref media) = self.media_source {
            if media.has_audio() {
                self.audio_source = "media_file".to_string();
                let mut out = Vec::with_capacity(track_count);
                for track_idx in 0..track_count {
                    let buf = media
                        .audio_slice_le_bytes(track_idx, sequence, samples_per_frame)
                        .unwrap_or_else(|| vec![0u8; pcm_byte_len]);
                    out.push(buf);
                }
                return out;
            }
        }

        // 4. No live studio or media-file audio track present: emit truthful
        //    digital silence (PCM zeros), never a fabricated 440 Hz tone.
        self.audio_source = "digital_silence".to_string();
        (0..track_count).map(|_| vec![0u8; pcm_byte_len]).collect()
    }
}

fn probe_audio_source_kind(
    feed: Option<&LiveStudioAudioFeed>,
    media: Option<&StreamingMediaSource>,
) -> &'static str {
    if let Some(feed) = feed {
        if let Ok(ctrl) = feed.control.lock() {
            if !ctrl.latest_program_audio.is_empty() {
                return "live_studio_mixer";
            }
        }
        if let Ok(replay) = feed.replay.lock() {
            if replay.recording_labels.is_empty() && !replay.retained_audio_packets(1).is_empty() {
                return "studio_replay_buffer";
            }
        }
    }
    if media.is_some_and(StreamingMediaSource::has_audio) {
        return "media_file";
    }
    "digital_silence"
}

fn fit_i16_stereo_to_le_bytes(samples: &[i16], samples_per_frame: usize) -> Vec<u8> {
    let target_i16 = samples_per_frame * 2;
    let mut out = Vec::with_capacity(target_i16 * 2);
    let take = samples.len().min(target_i16);
    for &s in &samples[..take] {
        out.extend_from_slice(&s.to_le_bytes());
    }
    if take < target_i16 {
        out.resize(target_i16 * 2, 0u8);
    }
    out
}

fn fit_pcm_le_bytes(raw: &[u8], target_bytes: usize) -> Vec<u8> {
    let aligned_raw = raw.len() & !3usize;
    let take = aligned_raw.min(target_bytes);
    let mut out = Vec::with_capacity(target_bytes);
    out.extend_from_slice(&raw[..take]);
    if take < target_bytes {
        out.resize(target_bytes, 0u8);
    }
    out
}

impl FrameSink for ProductDestinationSink {
    fn submit(&mut self, frame: &Frame) -> Result<(), String> {
        let before_wire = self.transport.wire_bytes_total();
        let pts_ms = frame.sequence.saturating_mul(1_000) / u64::from(self.fps.max(1));
        self.last_pts_ms = pts_ms;
        let need_key =
            frame.sequence == 0 || self.frames_submitted == 0 || self.force_next_keyframe;
        self.force_next_keyframe = false;

        let (encoded_frames, shared_cfg) = self.encoder.encode_or_reuse(
            frame,
            &self.topo,
            pts_ms,
            need_key,
            &self.total_encode_calls,
        )?;
        self.emit_encoded_video_frames(encoded_frames, shared_cfg, pts_ms)?;

        // Encode and send audio tracks from the real studio audio mixer /
        // replay buffer (or digital silence when idle), honoring `audio_tracks`.
        if self.audio_tracks > 0 {
            let samples_per_frame = (48_000 / self.fps.max(1) as usize).max(960);
            let tracks_pcm = self.capture_audio_tracks_pcm(frame.sequence, samples_per_frame);
            match &mut self.transport {
                ProductTransport::Rtmp(rtmp) => {
                    if let Some(primary) = tracks_pcm.first() {
                        rtmp.write_packet(&Packet {
                            kind: PacketKind::Audio,
                            pts_ms,
                            bytes: primary.clone(),
                        })?;
                    }
                    for (track_idx, aux_pcm) in tracks_pcm.iter().enumerate().skip(1) {
                        rtmp.send_aux_audio_pcm(track_idx as u8, pts_ms, aux_pcm)?;
                    }
                }
                ProductTransport::Whip(whip) => {
                    if let Some(primary) = tracks_pcm.first() {
                        whip.write_packet(&Packet {
                            kind: PacketKind::Audio,
                            pts_ms,
                            bytes: primary.clone(),
                        })?;
                    }
                }
                ProductTransport::Srt { sink, aac_tracks } => {
                    for (track_idx, track_pcm) in tracks_pcm.iter().enumerate() {
                        let Some(aac) = aac_tracks.get_mut(track_idx) else {
                            continue;
                        };
                        let samples: Vec<i16> = track_pcm
                            .chunks_exact(2)
                            .map(|p| i16::from_le_bytes([p[0], p[1]]))
                            .collect();
                        for aac_frame in aac.push(&samples) {
                            let aac_pts_ms = aac_frame.pts_us / 1_000;
                            if track_idx == 0 {
                                sink.write_packet(&Packet {
                                    kind: PacketKind::Audio,
                                    pts_ms: aac_pts_ms,
                                    bytes: aac_frame.data,
                                })?;
                            } else {
                                sink.send_aux_audio(track_idx as u8, aac_pts_ms, aac_frame.data)?;
                            }
                        }
                    }
                }
                ProductTransport::Rist { sink, aac_tracks } => {
                    for (track_idx, track_pcm) in tracks_pcm.iter().enumerate() {
                        let Some(aac) = aac_tracks.get_mut(track_idx) else {
                            continue;
                        };
                        let samples: Vec<i16> = track_pcm
                            .chunks_exact(2)
                            .map(|p| i16::from_le_bytes([p[0], p[1]]))
                            .collect();
                        for aac_frame in aac.push(&samples) {
                            let aac_pts_ms = aac_frame.pts_us / 1_000;
                            if track_idx == 0 {
                                sink.write_packet(&Packet {
                                    kind: PacketKind::Audio,
                                    pts_ms: aac_pts_ms,
                                    bytes: aac_frame.data,
                                })?;
                            } else {
                                sink.send_aux_audio(track_idx as u8, aac_pts_ms, aac_frame.data)?;
                            }
                        }
                    }
                }
            }
        }

        if let ProductTransport::Whip(whip) = &mut self.transport {
            whip.poll_rtcp_feedback();
        }
        let after_wire = self.transport.wire_bytes_total();
        self.last_wire_bytes = after_wire.saturating_sub(before_wire) as usize;
        self.frames_submitted = self.frames_submitted.saturating_add(1);
        Ok(())
    }

    fn wire_bytes(&self) -> Option<usize> {
        Some(self.last_wire_bytes)
    }

    fn network_rtt_ms(&self) -> Option<u64> {
        self.transport.network_rtt_ms()
    }

    fn picture_bytes(&self, _frame: &Frame) -> usize {
        PixelFormat::I420
            .frame_size(self.target_width, self.target_height)
            .unwrap_or(0)
    }

    fn negotiation(&self) -> Option<SinkNegotiation> {
        Some(SinkNegotiation {
            requested_codec: codec_id_str(self.requested_codec).to_string(),
            codec: codec_id_str(self.encoder.codec()).to_string(),
            encoder: self.encoder.label(),
            rate_control: self.rate_control.clone(),
            video_bitrate_kbps: self.bitrate_kbps,
            video_max_bitrate_kbps: self.max_bitrate_kbps,
            audio_bitrate_kbps: self.audio_bitrate_kbps,
            keyframe_interval_seconds: self.keyframe_interval_seconds,
            hardware_accelerated: self.encoder.is_hardware(),
            audio_source: self.audio_source.clone(),
            audio_tracks_configured: self.audio_tracks,
            audio_tracks_transmitted: self.transport.audio_tracks_transmitted(self.audio_tracks),
            encoder_instance_id: self.encoder.encoder_id(),
            shared_encoder: self.encoder.is_shared(),
        })
    }

    fn telemetry_counters(&self) -> Option<disc_library::stream_health::ProtocolCounters> {
        let fps = f64::from(self.fps.max(1));
        let total_wire = self.transport.wire_bytes_total();
        // Local wire transmit-rate estimate from locally written wire bytes
        // over submitted-frame media duration (not confirmed receiver
        // throughput; tagged `LocalEstimate` inside `ProtocolCounters`).
        let local_tx_kbps = if self.frames_submitted > 0 && total_wire > 0 {
            let media_secs = self.frames_submitted as f64 / fps;
            let rate = (total_wire as f64 * 8.0) / (media_secs * 1_000.0);
            (rate.is_finite() && rate >= 0.0).then_some(rate)
        } else {
            None
        };
        Some(self.transport.telemetry_counters(local_tx_kbps))
    }

    fn set_bitrate_kbps(&mut self, bitrate_kbps: u32) -> Result<(), String> {
        let safe_bitrate = bitrate_kbps.max(1);
        if safe_bitrate == self.bitrate_kbps {
            return Ok(());
        }
        let next_max_bitrate =
            StreamEncoderSettings::from_runtime_settings().effective_max_bitrate_kbps(safe_bitrate);
        let new_share_key = encoder_share_key(
            self.target_width,
            self.target_height,
            self.fps,
            self.requested_codec,
            safe_bitrate,
            next_max_bitrate,
            &self.rate_control,
            self.gop,
        );
        let preference = encoder_preference_from_settings();
        let next_encoder = self.encoder_pool.adapt_bitrate(
            &self.share_key,
            &new_share_key,
            &self.encoder,
            self.target_width as usize,
            self.target_height as usize,
            self.fps,
            safe_bitrate,
            next_max_bitrate,
            &self.rate_control,
            self.gop,
            preference,
            self.requested_codec,
            self.cpu_mv_threads,
        )?;
        self.encoder = next_encoder;
        self.share_key = new_share_key;
        self.bitrate_kbps = safe_bitrate;
        self.max_bitrate_kbps = next_max_bitrate;
        self.force_next_keyframe = true;
        Ok(())
    }

    fn finish(&mut self) {
        let (trailing, shared_cfg) = self.encoder.flush_once();
        if !trailing.is_empty() {
            let _ = self.emit_encoded_video_frames(trailing, shared_cfg, self.last_pts_ms);
        }
        self.transport.finish();
    }
}

impl Drop for ProductDestinationSink {
    fn drop(&mut self) {
        // Close transport on drop without flushing a shared encoder that may
        // still be in use by sibling destinations or a failover backup sink;
        // normal end-of-stream flushing runs in `FrameSink::finish()`.
        if !self.encoder.is_shared() {
            let (trailing, shared_cfg) = self.encoder.flush_once();
            if !trailing.is_empty() {
                let _ = self.emit_encoded_video_frames(trailing, shared_cfg, self.last_pts_ms);
            }
        }
        self.encoder_pool
            .detach_on_drop(&self.share_key, &self.encoder);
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
        StreamProtocol::Rist => {
            let full_url = if lower_url.starts_with("rist://") {
                target.url.trim().to_string()
            } else if stream_target.application.is_empty() {
                format!("rist://{}:{}", stream_target.host, stream_target.port)
            } else {
                format!(
                    "rist://{}:{}/{}",
                    stream_target.host, stream_target.port, stream_target.application
                )
            };
            Endpoint::parse(&full_url)
        }
        StreamProtocol::Whip => {
            // Respect explicit URL scheme: `whip://` is plain HTTP (including
            // loopback/LAN); `whips://` and `https://` are TLS even on loopback
            // non-443 ports; schemeless WHIP URLs default to TLS.
            let secure = !lower_url.starts_with("whip://");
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

/// Extract SPS and PPS NAL units from an ISO/IEC 14496-15 `AVCDecoderConfigurationRecord`.
fn avcc_extract_parameter_sets(avcc: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    if avcc.len() < 7 || avcc[0] != 1 {
        return out;
    }
    let mut pos = 5usize;
    let num_sps = (avcc[pos] & 0x1F) as usize;
    pos += 1;
    for _ in 0..num_sps {
        if pos + 2 > avcc.len() {
            return out;
        }
        let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
        pos += 2;
        if pos + len > avcc.len() {
            return out;
        }
        out.push(avcc[pos..pos + len].to_vec());
        pos += len;
    }
    if pos >= avcc.len() {
        return out;
    }
    let num_pps = avcc[pos] as usize;
    pos += 1;
    for _ in 0..num_pps {
        if pos + 2 > avcc.len() {
            return out;
        }
        let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
        pos += 2;
        if pos + len > avcc.len() {
            return out;
        }
        out.push(avcc[pos..pos + len].to_vec());
        pos += len;
    }
    out
}

/// Extract VPS/SPS/PPS NAL units from an ISO/IEC 14496-15 `HEVCDecoderConfigurationRecord`.
fn hvcc_extract_parameter_sets(hvcc: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    if hvcc.len() < 23 || hvcc[0] != 1 {
        return out;
    }
    let num_arrays = hvcc[22] as usize;
    let mut pos = 23usize;
    for _ in 0..num_arrays {
        if pos + 3 > hvcc.len() {
            return out;
        }
        let _nal_type = hvcc[pos] & 0x3F;
        let num_nalus = u16::from_be_bytes([hvcc[pos + 1], hvcc[pos + 2]]) as usize;
        pos += 3;
        for _ in 0..num_nalus {
            if pos + 2 > hvcc.len() {
                return out;
            }
            let len = u16::from_be_bytes([hvcc[pos], hvcc[pos + 1]]) as usize;
            pos += 2;
            if pos + len > hvcc.len() {
                return out;
            }
            out.push(hvcc[pos..pos + len].to_vec());
            pos += len;
        }
    }
    out
}

fn length_prefixed_to_annex_b(sample: &[u8], param_sets: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.len() + 64);
    for ps in param_sets {
        if !ps.is_empty() {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(ps);
        }
    }
    let mut pos = 0usize;
    while pos + 4 <= sample.len() {
        let len = u32::from_be_bytes([
            sample[pos],
            sample[pos + 1],
            sample[pos + 2],
            sample[pos + 3],
        ]) as usize;
        pos += 4;
        if pos + len > sample.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&sample[pos..pos + len]);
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
    crate::media_pipeline::active_topology(accelerators_enabled_by_policy())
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
    let (ry, ru, rv) = rescale_yuv420p(
        &topo,
        Resampler::Bicubic,
        y,
        u,
        v,
        src_w,
        src_h,
        dst_w,
        dst_h,
    );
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
    use crate::replay_buffer::{PacketKind as ReplayKind, ReplayConfig, ReplayPacket};
    use crate::screen_capture::studio::recorder::LiveProgramAudioFrame;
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
            backup_url: String::new(),
            backup_stream_key: String::new(),
            has_backup_stream_key: false,
            backup_stream_key_ref: String::new(),
            failover_policy: disc_library::simulcast_failover::FailoverPolicy::default(),
            failover: disc_library::simulcast_failover::FailoverRecord::default(),
            dropped_frames: 0,
            rtt_ms: 0,
        }
    }

    #[test]
    fn build_endpoint_preserves_rtmps_scheme_and_explicit_whip_tls_semantics() {
        let rtmps = sample_target(
            "r1",
            StreamProtocol::Rtmps,
            "rtmps://127.0.0.1:1935/app",
            "sk1",
        );
        let ep_rtmps = build_endpoint(&rtmps, 2500).unwrap();
        assert_eq!(ep_rtmps.scheme(), "rtmps");
        assert_eq!(ep_rtmps.rtmp_parts(), Some(("app", "sk1")));

        let whip_plain = sample_target(
            "w1",
            StreamProtocol::Whip,
            "whip://127.0.0.1:8080/ingest",
            "tok1",
        );
        let ep_plain = build_endpoint(&whip_plain, 2500).unwrap();
        assert_eq!(ep_plain.scheme(), "whip");
        assert_eq!(ep_plain.port(), 8080);

        let whip_tls_loopback = sample_target(
            "w2",
            StreamProtocol::Whip,
            "whips://127.0.0.1:8443/ingest",
            "tok2",
        );
        let ep_tls = build_endpoint(&whip_tls_loopback, 2500).unwrap();
        assert_eq!(ep_tls.scheme(), "whips");
        assert_eq!(ep_tls.port(), 8443);

        let whip_https = sample_target(
            "w3",
            StreamProtocol::Whip,
            "https://ingest.example/whip",
            "tok3",
        );
        let ep_https = build_endpoint(&whip_https, 2500).unwrap();
        assert_eq!(ep_https.scheme(), "whips");
        assert_eq!(ep_https.port(), 443);
    }

    #[test]
    fn open_strict_codec_refuses_hevc_and_av1_truthfully_in_software_mode() {
        let hevc_err = LiveVideoEncoder::open_strict_codec(
            320,
            180,
            30,
            2500,
            60,
            EncoderPreference::Software,
            LiveVideoCodec::Hevc,
            1,
        )
        .err()
        .expect("HEVC must refuse truthfully when hardware encoders are disabled");
        assert!(hevc_err.contains("hevc"), "{hevc_err}");
        assert!(hevc_err.contains("enc.device=cpu"), "{hevc_err}");

        let av1_err = LiveVideoEncoder::open_strict_codec(
            320,
            180,
            30,
            2500,
            60,
            EncoderPreference::Software,
            LiveVideoCodec::Av1,
            1,
        )
        .err()
        .expect("AV1 must refuse truthfully when hardware encoders are disabled");
        assert!(av1_err.contains("av1"), "{av1_err}");

        let h264 = LiveVideoEncoder::open_strict_codec(
            320,
            180,
            30,
            2500,
            60,
            EncoderPreference::Software,
            LiveVideoCodec::H264,
            1,
        )
        .expect("H.264 CPU baseline must open");
        assert_eq!(h264.codec(), LiveVideoCodec::H264);
        assert!(!h264.is_hardware());
    }

    #[test]
    fn avcc_and_hvcc_parameter_set_extraction_produces_annex_b_headers() {
        let avcc = vec![
            0x01, 0x42, 0xE0, 0x1F, 0xFF, 0xE1, 0x00, 0x04, 0x67, 0x42, 0xE0, 0x1F, 0x01, 0x00,
            0x03, 0x68, 0xCE, 0x3C,
        ];
        let ps = avcc_extract_parameter_sets(&avcc);
        assert_eq!(ps.len(), 2);
        assert_eq!(ps[0][0] & 0x1F, 7);
        assert_eq!(ps[1][0] & 0x1F, 8);
        let annex = length_prefixed_to_annex_b(&[0, 0, 0, 3, 0x65, 0x88, 0x84], &ps);
        assert_eq!(&annex[..5], &[0, 0, 0, 1, 0x67]);

        // Minimal hvcC with 1 VPS array (type 32) and 1 SPS array (type 33).
        let mut hvcc = vec![0u8; 23];
        hvcc[0] = 1;
        hvcc[22] = 2; // numOfArrays
        hvcc.extend_from_slice(&[32, 0, 1, 0, 3, 0x40, 0x01, 0x0C]);
        hvcc.extend_from_slice(&[33, 0, 1, 0, 3, 0x42, 0x01, 0x01]);
        let hps = hvcc_extract_parameter_sets(&hvcc);
        assert_eq!(hps.len(), 2);
        assert_eq!(hps[0], vec![0x40, 0x01, 0x0C]);
        assert_eq!(hps[1], vec![0x42, 0x01, 0x01]);
    }

    #[test]
    fn live_audio_feed_reads_real_mixer_and_replay_pcm_and_falls_back_to_silence() {
        let control = Arc::new(Mutex::new(LiveCaptureControl::default()));
        let replay = Arc::new(Mutex::new(ReplayBuffer::new(ReplayConfig::default())));
        let feed = LiveStudioAudioFeed {
            control: control.clone(),
            replay: replay.clone(),
        };
        assert_eq!(
            probe_audio_source_kind(Some(&feed), None),
            "digital_silence"
        );

        // Populate replay buffer with real multi-track PCM (Track 0 & Track 1).
        let mut t0_bytes = Vec::new();
        let mut t1_bytes = Vec::new();
        for i in 0..960usize {
            let a = (i as i16).wrapping_mul(17);
            let b = (i as i16).wrapping_mul(-23);
            t0_bytes.extend_from_slice(&a.to_le_bytes());
            t0_bytes.extend_from_slice(&a.to_le_bytes());
            t1_bytes.extend_from_slice(&b.to_le_bytes());
            t1_bytes.extend_from_slice(&b.to_le_bytes());
        }
        {
            let mut r = replay.lock().unwrap();
            r.push(ReplayPacket {
                kind: ReplayKind::Audio,
                pts_ms: 0,
                bytes: t0_bytes.clone(),
            })
            .unwrap();
            r.push(ReplayPacket {
                kind: ReplayKind::AudioAux(1),
                pts_ms: 0,
                bytes: t1_bytes.clone(),
            })
            .unwrap();
        }
        assert_eq!(
            probe_audio_source_kind(Some(&feed), None),
            "studio_replay_buffer"
        );
        replay.lock().unwrap().recording_labels = vec!["Program Mix".into(), "Private".into()];
        assert_eq!(
            probe_audio_source_kind(Some(&feed), None),
            "digital_silence"
        );

        // Populate live studio mixer control: takes priority over replay buffer.
        {
            let mut c = control.lock().unwrap();
            c.latest_program_audio.push_back(LiveProgramAudioFrame {
                pts_ms: 33,
                sample_rate: 48_000,
                channels: 2,
                tracks: vec![vec![1234i16; 3200], vec![-5678i16; 3200]],
            });
        }
        assert_eq!(
            probe_audio_source_kind(Some(&feed), None),
            "live_studio_mixer"
        );
    }

    #[test]
    fn application_tracks_use_the_full_transport_id_field() {
        use crate::streaming_outputs::validate_audio_tracks;
        for (protocol, count) in [
            (StreamProtocol::Rtmp, 256),
            (StreamProtocol::Rtmps, 256),
            (StreamProtocol::Srt, 128),
        ] {
            assert_eq!(validate_audio_tracks(count, protocol).unwrap(), count);
            assert!(validate_audio_tracks(count + 1, protocol).is_err());
        }
    }

    #[test]
    fn live_studio_mixer_audio_streams_real_multitrack_pcm_over_rtmp_and_srt() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("streaming-backend-live-audio");
        // Pin software mode so this deterministic loopback test runs identically on all hosts.
        let _ = crate::engine_cli::settings_command(&[
            "--settings-set".to_string(),
            "enc.device=cpu".to_string(),
        ]);

        // Minimal loopback RTMP listener capturing all audio messages.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = std::thread::spawn(move || {
            use std::io::{Read, Write};
            let (mut s, _) = listener.accept().unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut c0c1 = vec![0u8; 1537];
            s.read_exact(&mut c0c1).unwrap();
            let mut s0s1s2 = vec![3u8];
            let s1 = vec![0x42u8; 1536];
            s0s1s2.extend_from_slice(&s1);
            s0s1s2.extend_from_slice(&c0c1[1..]);
            s.write_all(&s0s1s2).unwrap();
            let mut c2 = vec![0u8; 1536];
            s.read_exact(&mut c2).unwrap();

            let mut chunk_size = 128usize;
            let mut headers: std::collections::HashMap<u32, (usize, u8, u32)> =
                std::collections::HashMap::new();
            let mut audio_tags: Vec<Vec<u8>> = Vec::new();
            let read_basic = |st: &mut std::net::TcpStream| -> Option<(u8, u32)> {
                let mut b = [0u8; 1];
                st.read_exact(&mut b).ok()?;
                let fmt = b[0] >> 6;
                let low = (b[0] & 0x3F) as u32;
                let csid = if low == 0 {
                    let mut x = [0u8; 1];
                    st.read_exact(&mut x).ok()?;
                    u32::from(x[0]) + 64
                } else if low == 1 {
                    let mut x = [0u8; 2];
                    st.read_exact(&mut x).ok()?;
                    u32::from(u16::from_le_bytes(x)) + 64
                } else {
                    low
                };
                Some((fmt, csid))
            };
            let send_reply = |st: &mut std::net::TcpStream, csid: u8, sid: u32, payload: &[u8]| {
                let len = payload.len() as u32;
                let mut out = vec![
                    csid,
                    0,
                    0,
                    0,
                    (len >> 16) as u8,
                    (len >> 8) as u8,
                    len as u8,
                    0x14,
                ];
                out.extend_from_slice(&sid.to_le_bytes());
                for (i, ch) in payload.chunks(128).enumerate() {
                    if i > 0 {
                        out.push(0xC0 | csid);
                    }
                    out.extend_from_slice(ch);
                }
                let _ = st.write_all(&out);
            };

            while let Some((fmt, csid)) = read_basic(&mut s) {
                let prev = headers.get(&csid).copied();
                let (len, mtype, sid) = match fmt {
                    0 => {
                        let mut raw = [0u8; 11];
                        if s.read_exact(&mut raw).is_err() {
                            break;
                        }
                        let ts = u32::from_be_bytes([0, raw[0], raw[1], raw[2]]);
                        if ts == 0x00FF_FFFF {
                            let mut ext = [0u8; 4];
                            let _ = s.read_exact(&mut ext);
                        }
                        (
                            u32::from_be_bytes([0, raw[3], raw[4], raw[5]]) as usize,
                            raw[6],
                            u32::from_le_bytes([raw[7], raw[8], raw[9], raw[10]]),
                        )
                    }
                    1 => {
                        let mut raw = [0u8; 7];
                        if s.read_exact(&mut raw).is_err() {
                            break;
                        }
                        let (_, _, psid) = prev.unwrap();
                        (
                            u32::from_be_bytes([0, raw[3], raw[4], raw[5]]) as usize,
                            raw[6],
                            psid,
                        )
                    }
                    2 => {
                        let mut raw = [0u8; 3];
                        if s.read_exact(&mut raw).is_err() {
                            break;
                        }
                        prev.unwrap()
                    }
                    _ => prev.unwrap(),
                };
                headers.insert(csid, (len, mtype, sid));
                let mut payload = Vec::with_capacity(len);
                while payload.len() < len {
                    if !payload.is_empty() && read_basic(&mut s).is_none() {
                        break;
                    }
                    let want = (len - payload.len()).min(chunk_size);
                    let mut part = vec![0u8; want];
                    if s.read_exact(&mut part).is_err() {
                        break;
                    }
                    payload.extend_from_slice(&part);
                }
                match mtype {
                    0x01 if payload.len() >= 4 => {
                        chunk_size =
                            (u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]])
                                & 0x7FFF_FFFF) as usize;
                    }
                    0x14 => {
                        if payload.windows(7).any(|w| w == b"connect") {
                            let mut rep = Vec::new();
                            rep.extend_from_slice(&[0x02, 0x00, 0x07]);
                            rep.extend_from_slice(b"_result");
                            rep.push(0x00);
                            rep.extend_from_slice(&1.0f64.to_be_bytes());
                            rep.push(0x05);
                            rep.push(0x05);
                            send_reply(&mut s, 3, 0, &rep);
                        } else if payload.windows(12).any(|w| w == b"createStream") {
                            let mut rep = Vec::new();
                            rep.extend_from_slice(&[0x02, 0x00, 0x07]);
                            rep.extend_from_slice(b"_result");
                            rep.push(0x00);
                            rep.extend_from_slice(&2.0f64.to_be_bytes());
                            rep.push(0x05);
                            rep.push(0x00);
                            rep.extend_from_slice(&1.0f64.to_be_bytes());
                            send_reply(&mut s, 3, 0, &rep);
                        } else if payload.windows(7).any(|w| w == b"publish") {
                            let mut rep = Vec::new();
                            rep.extend_from_slice(&[0x02, 0x00, 0x08]);
                            rep.extend_from_slice(b"onStatus");
                            rep.push(0x00);
                            rep.extend_from_slice(&0.0f64.to_be_bytes());
                            rep.push(0x05);
                            rep.push(0x05);
                            send_reply(&mut s, 5, 1, &rep);
                        }
                    }
                    0x08 => audio_tags.push(payload),
                    _ => {}
                }
            }
            audio_tags
        });

        // Build live studio bridge with distinct real non-zero PCM on Track 0 and Track 1!
        let control = Arc::new(Mutex::new(LiveCaptureControl::default()));
        let replay = Arc::new(Mutex::new(ReplayBuffer::new(ReplayConfig::default())));
        let mut t0 = Vec::with_capacity(3200);
        let mut t1 = Vec::with_capacity(3200);
        for i in 0..1600usize {
            let s0 = ((i as f64 * 2.0 * std::f64::consts::PI * 1000.0 / 48_000.0).sin() * 14_000.0)
                as i16;
            let s1 = ((i as f64 * 2.0 * std::f64::consts::PI * 250.0 / 48_000.0).sin() * 10_000.0)
                as i16;
            t0.push(s0);
            t0.push(s0);
            t1.push(s1);
            t1.push(s1);
        }
        control
            .lock()
            .unwrap()
            .latest_program_audio
            .push_back(LiveProgramAudioFrame {
                pts_ms: 0,
                sample_rate: 48_000,
                channels: 2,
                tracks: std::iter::once(t0)
                    .chain((1..=9).map(|gain| t1.iter().map(|s| *s / gain).collect()))
                    .collect(),
            });
        let feed = LiveStudioAudioFeed { control, replay };

        let mut target = sample_target(
            "live",
            StreamProtocol::Rtmp,
            &format!("rtmp://127.0.0.1:{port}/live"),
            "k",
        );
        target.width = 64;
        target.height = 48;
        target.audio_tracks = 10;

        let mut sink = ProductDestinationSink::connect(
            &target,
            1000,
            30,
            1,
            Duration::from_secs(5),
            Some(feed),
        )
        .unwrap();
        for seq in 0..3u64 {
            let frame = generate_structured_i420_frame(seq, 64, 48);
            sink.submit(&frame).unwrap();
        }
        let neg = sink.negotiation().expect("negotiation metadata");
        assert_eq!(neg.codec, "h264");
        assert_eq!(neg.audio_source, "live_studio_mixer");
        assert_eq!(neg.audio_tracks_configured, 10);
        assert_eq!(neg.audio_tracks_transmitted, 10);
        drop(sink);

        let audio_tags = srv.join().unwrap();
        let t0_frames: Vec<&[u8]> = audio_tags
            .iter()
            .filter(|p| p.len() >= 2 && p[0] == 0xAF && p[1] == 0x01)
            .map(Vec::as_slice)
            .collect();
        let t1_frames: Vec<&[u8]> = audio_tags
            .iter()
            .filter(|p| {
                p.len() >= 7 && p[0] == 0x95 && p[1] == 0x01 && &p[2..6] == b"mp4a" && p[6] == 1
            })
            .map(Vec::as_slice)
            .collect();
        assert!(!t0_frames.is_empty(), "Track 0 AAC-LC frames missing");
        assert!(
            !t1_frames.is_empty(),
            "Track 1 Enhanced RTMP v2 AAC-LC frames missing"
        );
        for id in 2..=9 {
            assert!(
                audio_tags
                    .iter()
                    .any(|p| p.len() > 7 && p.starts_with(&[0x95, 1, b'm', b'p', b'4', b'a', id])),
                "Track {id} AAC-LC frames missing"
            );
        }
        // Track 0 (1000 Hz) and Track 1 (250 Hz) carry distinct real studio audio bitstreams!
        assert_ne!(
            &t0_frames[0][2..],
            &t1_frames[0][7..],
            "Track 0 and Track 1 must encode their distinct live studio buses"
        );
    }

    #[test]
    fn private_data_redaction_masks_file_stream_before_scaling_and_on_loop() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("redaction-stream");
        let path = dir.path.join("stream.mp4");
        let clip = crate::footage::Clip {
            width: 64,
            height: 48,
            fps: (25, 1),
            frames: vec![vec![220; 64 * 48 * 3]; 3],
            audio: vec![],
        };
        crate::footage::write(&path, &clip, 400).unwrap();
        let media = StreamingMediaSource::open(&path.to_string_lossy(), false).unwrap();
        let baseline = media.frame_i420(0, 32, 24).unwrap();
        assert!(baseline.as_slice()[8 * 32 + 8] > 180);
        crate::engine_cli::operation(
            crate::private_data_redaction::NAME,
            r#"{"action":"configure","enabled":true,"emails":false,"cards":false,"phones":false,
                "regions":[{"x":8,"y":8,"width":24,"height":24,"end_ms":40},{"x":700,"y":0,"width":5,"height":5}],"workers":2}"#,
        )
        .unwrap();
        for sequence in 0..6 {
            let frame = media.frame_i420(sequence, 32, 24).unwrap();
            let y = frame.as_slice();
            assert!(y[20 * 32 + 24] > 180);
            if sequence % 3 == 0 {
                assert!(y[8 * 32 + 8] < 30);
            } else {
                assert!(y[8 * 32 + 8] > 180);
            }
        }
    }

    #[test]
    fn streaming_mp4_media_source_bounds_live_memory_and_honors_budget_policy() {
        use disc_library::memory_budget::{
            apply_shared_config, shared_config, BudgetConfig, Ceiling, ResourceMode,
            SharedBudgetTestGuard,
        };
        let _lock = crate::overrides::test_env_lock();
        let _budget_guard = SharedBudgetTestGuard::lock();
        let prev_cfg = shared_config();
        let dir =
            std::env::temp_dir().join(format!("dl-streaming-media-budget-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mp4_path = dir.join("long_clip.mp4");

        // Write a real 40-frame playable H.264 + AAC MP4 clip.
        let width = 160usize;
        let height = 120usize;
        let frame_count = 40usize;
        let mut frames = Vec::with_capacity(frame_count);
        for f in 0..frame_count {
            let mut rgb = vec![0u8; width * height * 3];
            for y in 0..height {
                for x in 0..width {
                    let idx = (y * width + x) * 3;
                    rgb[idx] = ((x + f * 5) & 0xFF) as u8;
                    rgb[idx + 1] = ((y + f * 3) & 0xFF) as u8;
                    rgb[idx + 2] = (((x ^ y) + f * 7) & 0xFF) as u8;
                }
            }
            frames.push(rgb);
        }
        let samples: Vec<f32> = (0..(48_000 * 2))
            .map(|i| ((i as f32) * 0.02).sin() * 0.25)
            .collect();
        let clip = crate::footage::Clip {
            width,
            height,
            fps: (30, 1),
            frames,
            audio: vec![crate::audio_mastering::Soundtrack::new(48_000, 2, samples)],
        };
        crate::footage::write(&mp4_path, &clip, 400).unwrap();

        // Standard mode with normal auto ceiling: MP4 streams in O(1) memory,
        // NOT buffering all 40 frames (40 * 160 * 120 * 1.5 = 1,152,000 bytes I420
        // + 40 * 160 * 120 * 3 = 2,304,000 bytes RGB).
        apply_shared_config(BudgetConfig::default());
        let source = StreamingMediaSource::open(&mp4_path.to_string_lossy(), false).unwrap();
        assert!(source.is_mp4_streaming(), "MP4 must use streaming reader");
        assert!(source.has_audio(), "MP4 audio track must be detected");
        let full_clip_i420_bytes = (frame_count * width * height * 3 / 2) as u64;
        let mut peak_resident = source.resident_bytes();
        for seq in 0..(frame_count as u64 + 4) {
            let frame = source
                .frame_i420(seq, width as u32, height as u32)
                .expect("streamed frame decodes");
            assert_eq!(frame.as_slice().len(), width * height * 3 / 2);
            let pcm = source
                .audio_slice_le_bytes(0, seq, 1600)
                .expect("streamed audio slice decodes");
            assert_eq!(pcm.len(), 1600 * 4);
            peak_resident = peak_resident.max(source.resident_bytes());
        }
        assert!(
            peak_resident < full_clip_i420_bytes / 2,
            "streaming MP4 must keep resident bytes O(1) ({peak_resident} bytes) well below full decoded clip ({full_clip_i420_bytes} bytes)"
        );
        drop(source);

        // Tight ceiling refuses truthfully in Standard mode, while YOLO lifts it.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(8_192),
            reserve: Some(0),
        });
        let err = StreamingMediaSource::open(&mp4_path.to_string_lossy(), false)
            .err()
            .expect("tight memory ceiling must refuse working set outside YOLO");
        assert!(
            is_budget_error(&err),
            "refusal must report memory budget: {err}"
        );
        let yolo_source = StreamingMediaSource::open(&mp4_path.to_string_lossy(), true)
            .expect("YOLO mode lifts the software memory ceiling");
        assert!(yolo_source
            .frame_i420(0, width as u32, height as u32)
            .is_ok());
        drop(yolo_source);

        apply_shared_config(prev_cfg);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn spawn_loopback_rtmp_collector() -> (u16, std::thread::JoinHandle<Vec<Vec<u8>>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = std::thread::spawn(move || {
            use std::io::{Read, Write};
            let (mut s, _) = listener.accept().unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut c0c1 = vec![0u8; 1537];
            s.read_exact(&mut c0c1).unwrap();
            let mut s0s1s2 = vec![3u8];
            let s1 = vec![0x42u8; 1536];
            s0s1s2.extend_from_slice(&s1);
            s0s1s2.extend_from_slice(&c0c1[1..]);
            s.write_all(&s0s1s2).unwrap();
            let mut c2 = vec![0u8; 1536];
            s.read_exact(&mut c2).unwrap();

            let mut chunk_size = 128usize;
            let mut headers: std::collections::HashMap<u32, (usize, u8, u32)> =
                std::collections::HashMap::new();
            let mut video_tags: Vec<Vec<u8>> = Vec::new();
            let read_basic = |st: &mut std::net::TcpStream| -> Option<(u8, u32)> {
                let mut b = [0u8; 1];
                st.read_exact(&mut b).ok()?;
                let fmt = b[0] >> 6;
                let low = (b[0] & 0x3F) as u32;
                let csid = if low == 0 {
                    let mut x = [0u8; 1];
                    st.read_exact(&mut x).ok()?;
                    u32::from(x[0]) + 64
                } else if low == 1 {
                    let mut x = [0u8; 2];
                    st.read_exact(&mut x).ok()?;
                    u32::from(u16::from_le_bytes(x)) + 64
                } else {
                    low
                };
                Some((fmt, csid))
            };
            let send_reply = |st: &mut std::net::TcpStream, csid: u8, sid: u32, payload: &[u8]| {
                let len = payload.len() as u32;
                let mut out = vec![
                    csid,
                    0,
                    0,
                    0,
                    (len >> 16) as u8,
                    (len >> 8) as u8,
                    len as u8,
                    0x14,
                ];
                out.extend_from_slice(&sid.to_le_bytes());
                for (i, ch) in payload.chunks(128).enumerate() {
                    if i > 0 {
                        out.push(0xC0 | csid);
                    }
                    out.extend_from_slice(ch);
                }
                let _ = st.write_all(&out);
            };

            while let Some((fmt, csid)) = read_basic(&mut s) {
                let prev = headers.get(&csid).copied();
                let (len, mtype, sid) = match fmt {
                    0 => {
                        let mut raw = [0u8; 11];
                        if s.read_exact(&mut raw).is_err() {
                            break;
                        }
                        let ts = u32::from_be_bytes([0, raw[0], raw[1], raw[2]]);
                        if ts == 0x00FF_FFFF {
                            let mut ext = [0u8; 4];
                            let _ = s.read_exact(&mut ext);
                        }
                        (
                            u32::from_be_bytes([0, raw[3], raw[4], raw[5]]) as usize,
                            raw[6],
                            u32::from_le_bytes([raw[7], raw[8], raw[9], raw[10]]),
                        )
                    }
                    1 => {
                        let mut raw = [0u8; 7];
                        if s.read_exact(&mut raw).is_err() {
                            break;
                        }
                        let (_, _, psid) = prev.unwrap();
                        (
                            u32::from_be_bytes([0, raw[3], raw[4], raw[5]]) as usize,
                            raw[6],
                            psid,
                        )
                    }
                    2 => {
                        let mut raw = [0u8; 3];
                        if s.read_exact(&mut raw).is_err() {
                            break;
                        }
                        prev.unwrap()
                    }
                    _ => prev.unwrap(),
                };
                headers.insert(csid, (len, mtype, sid));
                let mut payload = Vec::with_capacity(len);
                while payload.len() < len {
                    if !payload.is_empty() && read_basic(&mut s).is_none() {
                        break;
                    }
                    let want = (len - payload.len()).min(chunk_size);
                    let mut part = vec![0u8; want];
                    if s.read_exact(&mut part).is_err() {
                        break;
                    }
                    payload.extend_from_slice(&part);
                }
                match mtype {
                    0x01 if payload.len() >= 4 => {
                        chunk_size =
                            (u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]])
                                & 0x7FFF_FFFF) as usize;
                    }
                    0x14 => {
                        if payload.windows(7).any(|w| w == b"connect") {
                            let mut rep = Vec::new();
                            rep.extend_from_slice(&[0x02, 0x00, 0x07]);
                            rep.extend_from_slice(b"_result");
                            rep.push(0x00);
                            rep.extend_from_slice(&1.0f64.to_be_bytes());
                            rep.push(0x05);
                            rep.push(0x05);
                            send_reply(&mut s, 3, 0, &rep);
                        } else if payload.windows(12).any(|w| w == b"createStream") {
                            let mut rep = Vec::new();
                            rep.extend_from_slice(&[0x02, 0x00, 0x07]);
                            rep.extend_from_slice(b"_result");
                            rep.push(0x00);
                            rep.extend_from_slice(&2.0f64.to_be_bytes());
                            rep.push(0x05);
                            rep.push(0x00);
                            rep.extend_from_slice(&1.0f64.to_be_bytes());
                            send_reply(&mut s, 3, 0, &rep);
                        } else if payload.windows(7).any(|w| w == b"publish") {
                            let mut rep = Vec::new();
                            rep.extend_from_slice(&[0x02, 0x00, 0x08]);
                            rep.extend_from_slice(b"onStatus");
                            rep.push(0x00);
                            rep.extend_from_slice(&0.0f64.to_be_bytes());
                            rep.push(0x05);
                            rep.push(0x05);
                            send_reply(&mut s, 5, 1, &rep);
                        }
                    }
                    0x09 => video_tags.push(payload),
                    _ => {}
                }
            }
            video_tags
        });
        (port, srv)
    }

    #[test]
    fn shared_encoder_pool_tracks_detached_rejoined_and_in_place_bitrate_adaptations() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("streaming-backend-encoder-pool-abr");
        let _ = crate::engine_cli::settings_command(&[
            "--settings-set".to_string(),
            "enc.device=cpu".to_string(),
        ]);

        let (port_a, srv_a) = spawn_loopback_rtmp_collector();
        let (port_b, srv_b) = spawn_loopback_rtmp_collector();
        let (port_c, srv_c) = spawn_loopback_rtmp_collector();

        let pool = Arc::new(SharedEncoderPool::new());
        let mk_target = |id: &str, port: u16| {
            let mut t = sample_target(
                id,
                StreamProtocol::Rtmp,
                &format!("rtmp://127.0.0.1:{port}/live"),
                "k",
            );
            t.width = 64;
            t.height = 48;
            t.bitrate_kbps = 2000;
            t.audio_tracks = 0;
            t
        };

        let ta = mk_target("a", port_a);
        let tb = mk_target("b", port_b);
        let tc = mk_target("c", port_c);

        let mut sink_a = ProductDestinationSink::connect_shared(
            &ta,
            2000,
            30,
            3,
            Duration::from_secs(5),
            None,
            None,
            &pool,
        )
        .unwrap();
        let mut sink_b = ProductDestinationSink::connect_shared(
            &tb,
            2000,
            30,
            3,
            Duration::from_secs(5),
            None,
            None,
            &pool,
        )
        .unwrap();
        let mut sink_c = ProductDestinationSink::connect_shared(
            &tc,
            2000,
            30,
            3,
            Duration::from_secs(5),
            None,
            None,
            &pool,
        )
        .unwrap();

        // Initially all three matching destinations share 1 opened encoder.
        assert_eq!(pool.opened_count(), 1);
        let enc_1 = sink_a.negotiation().unwrap().encoder_instance_id;
        assert_eq!(sink_b.negotiation().unwrap().encoder_instance_id, enc_1);
        assert_eq!(sink_c.negotiation().unwrap().encoder_instance_id, enc_1);
        assert!(sink_a.negotiation().unwrap().shared_encoder);
        assert!(sink_b.negotiation().unwrap().shared_encoder);
        assert!(sink_c.negotiation().unwrap().shared_encoder);

        let f0 = generate_structured_i420_frame(0, 64, 48);
        sink_a.submit(&f0).unwrap();
        sink_b.submit(&f0).unwrap();
        sink_c.submit(&f0).unwrap();
        assert_eq!(pool.total_encode_calls(), 1);

        // Detach sink_c via ABR step-down to 1200 kbps: opens encoder #2 and
        // updates pool.opened_count() from 1 -> 2.
        sink_c.set_bitrate_kbps(1200).unwrap();
        assert_eq!(pool.opened_count(), 2);
        let enc_2 = sink_c.negotiation().unwrap().encoder_instance_id;
        assert_ne!(enc_2, enc_1);
        assert!(!sink_c.negotiation().unwrap().shared_encoder);
        assert!(sink_a.negotiation().unwrap().shared_encoder);
        assert!(sink_b.negotiation().unwrap().shared_encoder);
        assert_eq!(sink_a.negotiation().unwrap().video_bitrate_kbps, 2000);
        assert_eq!(sink_c.negotiation().unwrap().video_bitrate_kbps, 1200);

        let f1 = generate_structured_i420_frame(1, 64, 48);
        sink_a.submit(&f1).unwrap();
        sink_b.submit(&f1).unwrap();
        sink_c.submit(&f1).unwrap();
        assert_eq!(pool.total_encode_calls(), 3);

        // Stepping sink_c down again (1200 -> 800 kbps) adapts its unshared
        // encoder in place without opening a 3rd encoder.
        sink_c.set_bitrate_kbps(800).unwrap();
        assert_eq!(pool.opened_count(), 2);
        assert_eq!(sink_c.negotiation().unwrap().encoder_instance_id, enc_2);
        assert!(!sink_c.negotiation().unwrap().shared_encoder);

        // Stepping sink_b down to 800 kbps detaches from enc_1 and joins
        // sink_c's active 800 kbps encoder (enc_2): opened_count stays 2,
        // sink_b and sink_c now share enc_2, and sink_a truthfully becomes
        // unshared on enc_1.
        sink_b.set_bitrate_kbps(800).unwrap();
        assert_eq!(pool.opened_count(), 2);
        assert_eq!(sink_b.negotiation().unwrap().encoder_instance_id, enc_2);
        assert!(sink_b.negotiation().unwrap().shared_encoder);
        assert!(sink_c.negotiation().unwrap().shared_encoder);
        assert_eq!(sink_a.negotiation().unwrap().encoder_instance_id, enc_1);
        assert!(!sink_a.negotiation().unwrap().shared_encoder);

        let f2 = generate_structured_i420_frame(2, 64, 48);
        sink_a.submit(&f2).unwrap();
        sink_b.submit(&f2).unwrap();
        sink_c.submit(&f2).unwrap();
        assert_eq!(pool.total_encode_calls(), 5);

        drop(sink_a);
        drop(sink_b);
        drop(sink_c);
        let _ = srv_a.join();
        let _ = srv_b.join();
        let _ = srv_c.join();
    }

    #[test]
    fn streaming_backend_camera_module_publishes_real_bgra_frames_and_rejects_bad_payloads() {
        disc_library::streaming_outputs::reset_live_vcam_ring();
        // Mismatched BGRA buffer length must be refused locally without
        // corrupting subsequent valid frames.
        let err = publish_live_recorder_vcam_frame(1, 64, 48, 30, 0, &[0u8; 12])
            .expect_err("short BGRA payload must be refused");
        assert!(
            err.contains("does not match"),
            "unexpected payload length error: {err}"
        );

        let mut bgra = vec![0u8; 64 * 48 * 4];
        for (idx, px) in bgra.chunks_exact_mut(4).enumerate() {
            px[0] = (idx % 251) as u8;
            px[1] = ((idx * 3) % 251) as u8;
            px[2] = ((idx * 7) % 251) as u8;
            px[3] = 255;
        }
        let r1 = publish_live_recorder_vcam_frame(1, 64, 48, 30, 33, &bgra)
            .expect("streaming_backend::camera publishes into shared vcam ring");
        assert!(r1.accepted);
        assert_eq!(r1.width, 64);
        assert_eq!(r1.height, 48);
        assert_eq!(r1.pts_ms, 33);
        assert_eq!(r1.frames_published, 1);

        let r2 = publish_recorder_frame(2, 64, 48, 30, 66, &bgra, 8)
            .expect("streaming_backend::camera honors explicit ring capacity");
        assert!(r2.accepted);
        assert_eq!(r2.frames_published, 2);
        assert!(r2.ring_depth <= 8);
        disc_library::streaming_outputs::reset_live_vcam_ring();
    }
}
