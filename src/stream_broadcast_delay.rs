//! Live streaming broadcast delay buffer for encoded video and synchronized audio.
//!
//! Sits strictly on the streaming output path so local preview, local recording,
//! and unrelated sources remain immediate and non-blocking. Encoded packets
//! (`Config`, `KeyFrame`, `DeltaFrame`, primary `Audio`, and auxiliary
//! `AudioAux(track)`) are queued in a bounded, memory-budget-aware ring until
//! `enqueued_at + configured_delay` elapses, preserving codec configuration,
//! keyframe boundaries, and audio/video presentation-timestamp synchronization.
//!
//! When stopping, the caller chooses whether remaining buffered packets are
//! flushed to the streaming output (`StopBehavior::Flush`, paced at real time
//! or drained fast) or immediately discarded (`StopBehavior::Discard`).

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::memory_budget::{shared_config, shared_system_policy, BudgetLease};

/// Action taken for remaining buffered packets when live streaming stops.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopBehavior {
    /// Deliver all remaining buffered packets before closing the streaming sink.
    Flush,
    /// Immediately drop all remaining buffered packets and close the streaming sink.
    Discard,
}

impl Default for StopBehavior {
    fn default() -> Self {
        Self::Flush
    }
}

impl StopBehavior {
    pub fn id(self) -> &'static str {
        match self {
            Self::Flush => "flush",
            Self::Discard => "discard",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Flush => "Flush buffered stream",
            Self::Discard => "Discard buffered stream",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "flush" => Ok(Self::Flush),
            "discard" => Ok(Self::Discard),
            other => Err(format!(
                "Invalid stream_broadcast_delay stop_behavior {other:?} (expected \"flush\" or \"discard\")"
            )),
        }
    }
}

impl fmt::Display for StopBehavior {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// Pacing applied while flushing remaining buffered packets on stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlushPace {
    /// Release remaining buffered packets at their scheduled delayed release times.
    Realtime,
    /// Drain all remaining buffered packets immediately in synchronized order.
    Fast,
}

impl Default for FlushPace {
    fn default() -> Self {
        Self::Realtime
    }
}

impl FlushPace {
    pub fn id(self) -> &'static str {
        match self {
            Self::Realtime => "realtime",
            Self::Fast => "fast",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "realtime" => Ok(Self::Realtime),
            "fast" => Ok(Self::Fast),
            other => Err(format!(
                "Invalid stream_broadcast_delay flush_pace {other:?} (expected \"realtime\" or \"fast\")"
            )),
        }
    }
}

impl fmt::Display for FlushPace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// Default transport connection timeout in milliseconds (runtime-configurable).
pub const DEFAULT_CONNECT_TIMEOUT_MS: u64 = 15_000;

/// Default automatic pacing floor in milliseconds (`0` = follow true `1000/fps` cadence).
pub const DEFAULT_MIN_PACING_MS: u32 = 0;

/// Behavior when source audio ends before video frames finish streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioEndBehavior {
    /// Pad remaining frames with digital silence rather than repeating source audio.
    Pad,
    /// Stop emitting audio packets once source audio is exhausted.
    End,
    /// Explicitly wrap and repeat source audio from the beginning.
    Loop,
}

impl Default for AudioEndBehavior {
    fn default() -> Self {
        Self::Pad
    }
}

impl AudioEndBehavior {
    pub fn id(self) -> &'static str {
        match self {
            Self::Pad => "pad",
            Self::End => "end",
            Self::Loop => "loop",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pad" => Ok(Self::Pad),
            "end" => Ok(Self::End),
            "loop" => Ok(Self::Loop),
            other => Err(format!(
                "Invalid stream_broadcast_delay audio_end_behavior {other:?} (expected \"pad\", \"end\", or \"loop\")"
            )),
        }
    }
}

impl fmt::Display for AudioEndBehavior {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// Compute exact cumulative stereo sample range `[start, end)` for `frame_index`
/// at `fps` and `sample_rate` (e.g., 48 kHz @ 60 fps = exact 800 samples/frame,
/// with zero cumulative drift for non-divisor frame rates).
pub fn frame_audio_sample_range(frame_index: usize, fps: u32, sample_rate: u32) -> (usize, usize) {
    let denom = u128::from(fps.max(1));
    let sr = u128::from(sample_rate.max(1));
    let idx = frame_index as u128;
    let start = (idx.saturating_mul(sr) / denom) as usize;
    let end = (idx.saturating_add(1).saturating_mul(sr) / denom) as usize;
    (start, end)
}

/// Slice interleaved stereo `i16` PCM for `[sample_start, sample_end)` according
/// to the configured [`AudioEndBehavior`].
///
/// Never wraps source audio unless [`AudioEndBehavior::Loop`] is explicitly
/// selected. Returns `None` in [`AudioEndBehavior::End`] mode once source audio
/// has finished.
pub fn slice_audio_pcm_i16(
    source: &[i16],
    sample_start: usize,
    sample_end: usize,
    behavior: AudioEndBehavior,
) -> Option<Vec<i16>> {
    let frame_samples = sample_end.saturating_sub(sample_start);
    if frame_samples == 0 {
        return None;
    }
    let total_frames = source.len() / 2;
    match behavior {
        AudioEndBehavior::Pad => {
            let mut out = vec![0i16; frame_samples * 2];
            if sample_start < total_frames {
                let copy_frames = (total_frames - sample_start).min(frame_samples);
                let src_start = sample_start * 2;
                let src_end = (sample_start + copy_frames) * 2;
                out[..copy_frames * 2].copy_from_slice(&source[src_start..src_end]);
            }
            Some(out)
        }
        AudioEndBehavior::End => {
            if total_frames == 0 || sample_start >= total_frames {
                return None;
            }
            let copy_frames = (total_frames - sample_start).min(frame_samples);
            let src_start = sample_start * 2;
            let src_end = (sample_start + copy_frames) * 2;
            Some(source[src_start..src_end].to_vec())
        }
        AudioEndBehavior::Loop => {
            if total_frames == 0 {
                return Some(vec![0i16; frame_samples * 2]);
            }
            let start = sample_start % total_frames;
            let mut out = Vec::with_capacity(frame_samples * 2);
            for offset in 0..frame_samples {
                let idx = (start + offset) % total_frames;
                out.push(source[idx * 2]);
                out.push(source[idx * 2 + 1]);
            }
            Some(out)
        }
    }
}

/// Compute scheduled release offset in microseconds for `frame_index`.
///
/// - When `pacing_ms > 0`, uses the explicit user inter-frame interval.
/// - When `pacing_ms == 0`, derives the exact real-time interval from `fps`
///   without an artificial 10 ms cap, applying `min_pacing_ms` only when
///   configured by the user.
pub fn scheduled_frame_offset_us(
    frame_index: usize,
    fps: u32,
    pacing_ms: u32,
    min_pacing_ms: u32,
) -> u64 {
    let idx = frame_index as u64;
    if pacing_ms > 0 {
        return idx
            .saturating_mul(u64::from(pacing_ms))
            .saturating_mul(1_000);
    }
    let natural_us = idx.saturating_mul(1_000_000) / u64::from(fps.max(1));
    let floor_us = idx
        .saturating_mul(u64::from(min_pacing_ms))
        .saturating_mul(1_000);
    natural_us.max(floor_us)
}

/// Observable lifecycle state of the stream broadcast delay buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DelayState {
    Disabled,
    Idle,
    Buffering,
    StreamingDelayed,
    Flushing,
    Discarding,
    Stopped,
    Error,
}

impl Default for DelayState {
    fn default() -> Self {
        Self::Disabled
    }
}

impl DelayState {
    pub fn id(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Idle => "idle",
            Self::Buffering => "buffering",
            Self::StreamingDelayed => "streaming_delayed",
            Self::Flushing => "flushing",
            Self::Discarding => "discarding",
            Self::Stopped => "stopped",
            Self::Error => "error",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Disabled => "Disabled",
            Self::Idle => "Ready",
            Self::Buffering => "Buffering delay",
            Self::StreamingDelayed => "Streaming delayed",
            Self::Flushing => "Flushing buffer",
            Self::Discarding => "Discarding buffer",
            Self::Stopped => "Stopped",
            Self::Error => "Error",
        }
    }
}

/// Packet classification inside the encoded stream delay ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DelayedPacketKind {
    /// Codec configuration record (e.g. AVCC / HVCC / AudioSpecificConfig).
    Config,
    /// Video keyframe (random-access point starting a GOP).
    KeyFrame,
    /// Inter-predicted video delta frame dependent on the preceding keyframe.
    DeltaFrame,
    /// Primary program audio packet (Track 0).
    Audio,
    /// Auxiliary audio track packet (`track >= 1`).
    AudioAux(u32),
}

impl DelayedPacketKind {
    pub fn validate(self) -> Result<(), String> {
        if let Self::AudioAux(0) = self {
            return Err("Auxiliary audio track index must be >= 1".into());
        }
        Ok(())
    }

    pub fn is_video(self) -> bool {
        matches!(self, Self::KeyFrame | Self::DeltaFrame)
    }

    pub fn is_audio(self) -> bool {
        matches!(self, Self::Audio | Self::AudioAux(_))
    }
}

/// One encoded video, config, or audio packet held in the broadcast delay ring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedPacket {
    pub kind: DelayedPacketKind,
    pub pts_ms: u64,
    pub payload: Vec<u8>,
}

impl EncodedPacket {
    pub fn new(kind: DelayedPacketKind, pts_ms: u64, payload: Vec<u8>) -> Result<Self, String> {
        kind.validate()?;
        Ok(Self {
            kind,
            pts_ms,
            payload,
        })
    }

    /// Resident accounting size in bytes for this encoded packet.
    pub fn accounted_bytes(&self) -> u64 {
        self.payload.len() as u64
    }
}

/// Runtime-configurable broadcast delay policy.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BroadcastDelayConfig {
    /// Enable or disable broadcast delay on streaming outputs.
    pub enabled: bool,
    /// Target stream delay in milliseconds. No artificial upper cap.
    pub delay_ms: u64,
    /// Optional explicit resident memory cap in bytes for buffered encoded packets.
    /// `0` defers to the active resource mode policy (`memory_budget`).
    /// Ignored when `yolo` is true.
    pub memory_limit_bytes: u64,
    /// Whether remaining buffered packets are flushed or discarded on stop.
    pub stop_behavior: StopBehavior,
    /// Pacing used while flushing buffered packets on stop.
    pub flush_pace: FlushPace,
    /// Keep video and audio synchronized across buffering and memory-limit eviction.
    pub preserve_sync: bool,
    /// Lift software memory budget caps while retaining allocation-failure safety.
    pub yolo: bool,
}

impl Default for BroadcastDelayConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            delay_ms: 0,
            memory_limit_bytes: 0,
            stop_behavior: StopBehavior::Flush,
            flush_pace: FlushPace::Realtime,
            preserve_sync: true,
            yolo: false,
        }
    }
}

impl BroadcastDelayConfig {
    /// Effective active delay in milliseconds (0 when disabled).
    pub fn effective_delay_ms(&self) -> u64 {
        if self.enabled {
            self.delay_ms
        } else {
            0
        }
    }

    /// Whether YOLO mode is active either locally or globally.
    pub fn effective_yolo(&self) -> bool {
        self.yolo || shared_config().mode.is_yolo()
    }

    /// Effective software resident byte limit for buffered packets (`None` = uncapped in YOLO).
    pub fn effective_memory_limit_bytes(&self) -> Option<u64> {
        if self.effective_yolo() {
            return None;
        }
        if self.memory_limit_bytes > 0 {
            Some(self.memory_limit_bytes)
        } else {
            let ceiling = shared_system_policy().system_ceiling();
            (ceiling > 0).then_some(ceiling)
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "delay_ms": self.delay_ms,
            "effective_delay_ms": self.effective_delay_ms(),
            "memory_limit_bytes": self.memory_limit_bytes,
            "effective_memory_limit_bytes": self.effective_memory_limit_bytes().unwrap_or(0),
            "stop_behavior": self.stop_behavior.id(),
            "flush_pace": self.flush_pace.id(),
            "preserve_sync": self.preserve_sync,
            "yolo": self.effective_yolo(),
        })
    }
}

/// Live and final status snapshot of a broadcast delay buffer.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BroadcastDelayStatus {
    pub state: DelayState,
    pub enabled: bool,
    pub configured_delay_ms: u64,
    pub buffered_duration_ms: u64,
    pub buffered_packets: usize,
    pub buffered_video_packets: usize,
    pub buffered_audio_packets: usize,
    pub buffered_bytes: u64,
    pub peak_buffered_bytes: u64,
    pub peak_buffered_duration_ms: u64,
    pub memory_limit_bytes: u64,
    pub effective_memory_limit_bytes: u64,
    pub stop_behavior: StopBehavior,
    pub flush_pace: FlushPace,
    pub preserve_sync: bool,
    pub yolo: bool,
    pub packets_enqueued: u64,
    pub packets_sent: u64,
    pub video_packets_sent: u64,
    pub audio_packets_sent: u64,
    pub packets_flushed: u64,
    pub packets_discarded: u64,
    pub bytes_discarded: u64,
    pub packets_evicted: u64,
    pub bytes_evicted: u64,
    pub memory_limit_hits: u64,
    pub first_enqueued_ms: Option<u64>,
    pub first_released_ms: Option<u64>,
    pub first_video_released_ms: Option<u64>,
    pub first_audio_released_ms: Option<u64>,
    pub last_video_pts_ms: Option<u64>,
    pub last_audio_pts_ms: Option<u64>,
    pub max_av_sync_drift_ms: u64,
    pub last_error: Option<String>,
}

impl BroadcastDelayStatus {
    pub fn from_config(config: &BroadcastDelayConfig) -> Self {
        Self {
            state: if config.enabled {
                DelayState::Idle
            } else {
                DelayState::Disabled
            },
            enabled: config.enabled,
            configured_delay_ms: config.delay_ms,
            memory_limit_bytes: config.memory_limit_bytes,
            effective_memory_limit_bytes: config.effective_memory_limit_bytes().unwrap_or(0),
            stop_behavior: config.stop_behavior,
            flush_pace: config.flush_pace,
            preserve_sync: config.preserve_sync,
            yolo: config.effective_yolo(),
            ..Self::default()
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "state": self.state.id(),
            "state_label": self.state.label(),
            "enabled": self.enabled,
            "configured_delay_ms": self.configured_delay_ms,
            "buffered_duration_ms": self.buffered_duration_ms,
            "buffered_packets": self.buffered_packets,
            "buffered_video_packets": self.buffered_video_packets,
            "buffered_audio_packets": self.buffered_audio_packets,
            "buffered_bytes": self.buffered_bytes,
            "peak_buffered_bytes": self.peak_buffered_bytes,
            "peak_buffered_duration_ms": self.peak_buffered_duration_ms,
            "memory_limit_bytes": self.memory_limit_bytes,
            "effective_memory_limit_bytes": self.effective_memory_limit_bytes,
            "stop_behavior": self.stop_behavior.id(),
            "flush_pace": self.flush_pace.id(),
            "preserve_sync": self.preserve_sync,
            "yolo": self.yolo,
            "packets_enqueued": self.packets_enqueued,
            "packets_sent": self.packets_sent,
            "video_packets_sent": self.video_packets_sent,
            "audio_packets_sent": self.audio_packets_sent,
            "packets_flushed": self.packets_flushed,
            "packets_discarded": self.packets_discarded,
            "bytes_discarded": self.bytes_discarded,
            "packets_evicted": self.packets_evicted,
            "bytes_evicted": self.bytes_evicted,
            "memory_limit_hits": self.memory_limit_hits,
            "first_enqueued_ms": self.first_enqueued_ms,
            "first_released_ms": self.first_released_ms,
            "first_video_released_ms": self.first_video_released_ms,
            "first_audio_released_ms": self.first_audio_released_ms,
            "last_video_pts_ms": self.last_video_pts_ms,
            "last_audio_pts_ms": self.last_audio_pts_ms,
            "max_av_sync_drift_ms": self.max_av_sync_drift_ms,
            "last_error": self.last_error,
        })
    }
}

#[derive(Clone, Debug)]
struct QueuedPacket {
    seq: u64,
    enqueued_at_ms: u64,
    release_at_ms: u64,
    packet: EncodedPacket,
}

/// Pure-Rust, clock-parameterized encoded packet delay buffer.
pub struct BroadcastDelayBuffer {
    config: BroadcastDelayConfig,
    queue: VecDeque<QueuedPacket>,
    latest_config: Option<EncodedPacket>,
    config_emitted: bool,
    needs_config_reemit: bool,
    awaiting_keyframe_after_eviction: bool,
    next_seq: u64,
    buffered_bytes: u64,
    buffered_video_packets: usize,
    buffered_audio_packets: usize,
    lease: Option<BudgetLease>,
    last_video_delay_ms: Option<u64>,
    last_audio_delay_ms: Option<u64>,
    stopping: bool,
    status: BroadcastDelayStatus,
}

impl BroadcastDelayBuffer {
    /// Create a new broadcast delay buffer with the given runtime configuration.
    pub fn new(config: BroadcastDelayConfig) -> Self {
        let status = BroadcastDelayStatus::from_config(&config);
        Self {
            config,
            queue: VecDeque::new(),
            latest_config: None,
            config_emitted: false,
            needs_config_reemit: false,
            awaiting_keyframe_after_eviction: false,
            next_seq: 0,
            buffered_bytes: 0,
            buffered_video_packets: 0,
            buffered_audio_packets: 0,
            lease: None,
            last_video_delay_ms: None,
            last_audio_delay_ms: None,
            stopping: false,
            status,
        }
    }

    pub fn config(&self) -> &BroadcastDelayConfig {
        &self.config
    }

    /// Update runtime configuration (e.g., enabling/disabling or changing stop behavior).
    pub fn update_config(&mut self, config: BroadcastDelayConfig) {
        self.config = config;
        self.status.enabled = self.config.enabled;
        self.status.configured_delay_ms = self.config.delay_ms;
        self.status.memory_limit_bytes = self.config.memory_limit_bytes;
        self.status.effective_memory_limit_bytes =
            self.config.effective_memory_limit_bytes().unwrap_or(0);
        self.status.stop_behavior = self.config.stop_behavior;
        self.status.flush_pace = self.config.flush_pace;
        self.status.preserve_sync = self.config.preserve_sync;
        self.status.yolo = self.config.effective_yolo();
        if !self.config.enabled && self.queue.is_empty() && !self.stopping {
            self.status.state = DelayState::Disabled;
        }
    }

    /// Snapshot the current live status at wall-clock timestamp `now_ms`.
    pub fn status_at(&self, now_ms: u64) -> BroadcastDelayStatus {
        let mut snap = self.status.clone();
        snap.buffered_packets = self.queue.len();
        snap.buffered_video_packets = self.buffered_video_packets;
        snap.buffered_audio_packets = self.buffered_audio_packets;
        snap.buffered_bytes = self.buffered_bytes;
        snap.buffered_duration_ms = self.compute_buffered_duration_ms(now_ms);
        snap.peak_buffered_duration_ms = snap
            .peak_buffered_duration_ms
            .max(snap.buffered_duration_ms);
        snap.peak_buffered_bytes = snap.peak_buffered_bytes.max(snap.buffered_bytes);
        snap
    }

    /// Snapshot the last recorded status without advancing wall-clock estimation.
    pub fn status(&self) -> BroadcastDelayStatus {
        self.status.clone()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Next scheduled release timestamp in milliseconds, if any packet is buffered.
    pub fn next_release_ms(&self) -> Option<u64> {
        self.queue.front().map(|q| q.release_at_ms)
    }

    /// Record a scoped runtime error without panicking or mutating unrelated sources.
    pub fn record_error(&mut self, error: String) {
        self.status.state = DelayState::Error;
        self.status.last_error = Some(error);
    }

    /// Enqueue one encoded packet captured at monotonic clock `now_ms`.
    /// Never blocks the caller.
    pub fn enqueue(&mut self, packet: EncodedPacket, now_ms: u64) -> Result<(), String> {
        packet.kind.validate()?;

        if self.stopping {
            return Err("Stream broadcast delay buffer is stopping and no longer accepts packets".into());
        }

        if packet.kind == DelayedPacketKind::Config {
            self.latest_config = Some(packet.clone());
        }

        // After a non-GOP-aligned memory eviction, skip orphaned delta frames until
        // the next keyframe establishes a clean decode boundary.
        if self.awaiting_keyframe_after_eviction {
            match packet.kind {
                DelayedPacketKind::KeyFrame => {
                    self.awaiting_keyframe_after_eviction = false;
                }
                DelayedPacketKind::DeltaFrame => {
                    self.status.packets_evicted = self.status.packets_evicted.saturating_add(1);
                    self.status.bytes_evicted = self
                        .status
                        .bytes_evicted
                        .saturating_add(packet.accounted_bytes());
                    self.refresh_counters(now_ms);
                    return Ok(());
                }
                DelayedPacketKind::Config | DelayedPacketKind::Audio | DelayedPacketKind::AudioAux(_) => {}
            }
        }

        let packet_bytes = packet.accounted_bytes();
        let delay_ms = self.config.effective_delay_ms();
        let yolo = self.config.effective_yolo();
        let effective_limit = self.config.effective_memory_limit_bytes();

        if delay_ms > 0 {
            if let Some(limit) = effective_limit {
                if packet_bytes > limit {
                    let err = format!(
                        "Encoded packet ({packet_bytes} bytes) exceeds configured stream broadcast delay memory limit ({limit} bytes)"
                    );
                    self.status.last_error = Some(err.clone());
                    return Err(err);
                }
                while self.buffered_bytes.saturating_add(packet_bytes) > limit {
                    if !self.evict_oldest_unit(packet.pts_ms, packet.kind) {
                        let err = format!(
                            "Stream broadcast delay buffer could not fit {packet_bytes} bytes within {limit} byte limit"
                        );
                        self.status.last_error = Some(err.clone());
                        return Err(err);
                    }
                }
            }
        }

        let next_total_bytes = self.buffered_bytes.saturating_add(packet_bytes);
        if !yolo && next_total_bytes > 0 {
            if let Some(mut lease) = self.lease.take() {
                if let Err(err) = lease.resize(
                    "stream_broadcast_delay:packet_ring",
                    next_total_bytes,
                    false,
                ) {
                    // Evict oldest GOPs under global R16 memory pressure before refusing.
                    let mut fit = false;
                    while self.evict_oldest_unit(packet.pts_ms, packet.kind) {
                        let reduced = self.buffered_bytes.saturating_add(packet_bytes);
                        if lease
                            .resize("stream_broadcast_delay:packet_ring", reduced, false)
                            .is_ok()
                        {
                            fit = true;
                            break;
                        }
                    }
                    self.lease = Some(lease);
                    if !fit {
                        self.status.last_error = Some(err.clone());
                        return Err(err);
                    }
                } else {
                    self.lease = Some(lease);
                }
            } else {
                match BudgetLease::reserve(
                    "stream_broadcast_delay:packet_ring",
                    next_total_bytes,
                    false,
                ) {
                    Ok(lease) => self.lease = Some(lease),
                    Err(err) => {
                        self.status.last_error = Some(err.clone());
                        return Err(err);
                    }
                }
            }
        }

        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let release_at_ms = now_ms.saturating_add(delay_ms);

        match packet.kind {
            DelayedPacketKind::KeyFrame | DelayedPacketKind::DeltaFrame => {
                self.buffered_video_packets += 1;
            }
            DelayedPacketKind::Audio | DelayedPacketKind::AudioAux(_) => {
                self.buffered_audio_packets += 1;
            }
            DelayedPacketKind::Config => {}
        }

        self.buffered_bytes = self.buffered_bytes.saturating_add(packet_bytes);
        self.queue.push_back(QueuedPacket {
            seq,
            enqueued_at_ms: now_ms,
            release_at_ms,
            packet,
        });

        self.status.packets_enqueued = self.status.packets_enqueued.saturating_add(1);
        if self.status.first_enqueued_ms.is_none() {
            self.status.first_enqueued_ms = Some(now_ms);
        }
        if !self.config.enabled {
            self.status.state = DelayState::Disabled;
        } else if self.status.first_released_ms.is_none() && delay_ms > 0 {
            self.status.state = DelayState::Buffering;
        } else {
            self.status.state = DelayState::StreamingDelayed;
        }

        self.refresh_counters(now_ms);
        Ok(())
    }

    /// Drain all packets whose scheduled release time is `<= now_ms`.
    pub fn drain_ready(&mut self, now_ms: u64) -> Vec<EncodedPacket> {
        let mut ready = Vec::new();
        while let Some(front) = self.queue.front() {
            if front.release_at_ms > now_ms {
                break;
            }
            if let Some(item) = self.pop_front_accounting() {
                ready.push(item);
            }
        }
        let out = self.finalize_released_batch(ready, now_ms, false);
        self.sync_lease();
        self.refresh_counters(now_ms);
        out
    }

    /// Begin stopping the stream according to `config.stop_behavior`.
    pub fn begin_stop(&mut self) -> StopBehavior {
        self.stopping = true;
        match self.config.stop_behavior {
            StopBehavior::Flush => {
                if !self.queue.is_empty() {
                    self.status.state = DelayState::Flushing;
                } else {
                    self.status.state = DelayState::Stopped;
                }
            }
            StopBehavior::Discard => {
                self.status.state = DelayState::Discarding;
            }
        }
        self.config.stop_behavior
    }

    /// Drain all remaining packets immediately for `FlushPace::Fast`, or drain due
    /// packets during `FlushPace::Realtime` flush.
    pub fn drain_flush_step(&mut self, now_ms: u64) -> Vec<EncodedPacket> {
        if !self.stopping {
            self.begin_stop();
        }
        let mut batch = Vec::new();
        match self.config.flush_pace {
            FlushPace::Fast => {
                while let Some(item) = self.pop_front_accounting() {
                    batch.push(item);
                }
            }
            FlushPace::Realtime => {
                while let Some(front) = self.queue.front() {
                    if front.release_at_ms > now_ms {
                        break;
                    }
                    if let Some(item) = self.pop_front_accounting() {
                        batch.push(item);
                    }
                }
            }
        }
        let out = self.finalize_released_batch(batch, now_ms, true);
        if self.queue.is_empty() {
            self.status.state = DelayState::Stopped;
        }
        self.sync_lease();
        self.refresh_counters(now_ms);
        out
    }

    /// Discard all remaining buffered packets immediately (`StopBehavior::Discard`).
    pub fn discard_remaining(&mut self, now_ms: u64) -> (u64, u64) {
        self.stopping = true;
        self.status.state = DelayState::Discarding;
        let mut dropped_packets = 0u64;
        let mut dropped_bytes = 0u64;
        while let Some(item) = self.pop_front_accounting() {
            dropped_packets = dropped_packets.saturating_add(1);
            dropped_bytes = dropped_bytes.saturating_add(item.packet.accounted_bytes());
        }
        self.status.packets_discarded = self
            .status
            .packets_discarded
            .saturating_add(dropped_packets);
        self.status.bytes_discarded = self.status.bytes_discarded.saturating_add(dropped_bytes);
        self.status.state = DelayState::Stopped;
        self.sync_lease();
        self.refresh_counters(now_ms);
        (dropped_packets, dropped_bytes)
    }

    /// Mark the buffer completely stopped once drained.
    pub fn mark_stopped(&mut self, now_ms: u64) {
        self.stopping = true;
        self.status.state = DelayState::Stopped;
        self.sync_lease();
        self.refresh_counters(now_ms);
    }

    fn pop_front_accounting(&mut self) -> Option<QueuedPacket> {
        let item = self.queue.pop_front()?;
        self.buffered_bytes = self
            .buffered_bytes
            .saturating_sub(item.packet.accounted_bytes());
        match item.packet.kind {
            DelayedPacketKind::KeyFrame | DelayedPacketKind::DeltaFrame => {
                self.buffered_video_packets = self.buffered_video_packets.saturating_sub(1);
            }
            DelayedPacketKind::Audio | DelayedPacketKind::AudioAux(_) => {
                self.buffered_audio_packets = self.buffered_audio_packets.saturating_sub(1);
            }
            DelayedPacketKind::Config => {}
        }
        Some(item)
    }

    /// Evict the oldest GOP (and paired audio up to the next keyframe when
    /// `preserve_sync` is enabled) so memory limits never corrupt decode order
    /// or desynchronize audio and video.
    fn evict_oldest_unit(&mut self, incoming_pts_ms: u64, incoming_kind: DelayedPacketKind) -> bool {
        if self.queue.is_empty() {
            return false;
        }
        self.status.memory_limit_hits = self.status.memory_limit_hits.saturating_add(1);

        // Locate the next keyframe after index 0 (so we can drop an entire GOP cleanly).
        let mut seen_first_key = false;
        let mut next_key_idx: Option<usize> = None;
        for (idx, item) in self.queue.iter().enumerate() {
            if item.packet.kind == DelayedPacketKind::KeyFrame {
                if !seen_first_key {
                    seen_first_key = true;
                } else {
                    next_key_idx = Some(idx);
                    break;
                }
            }
        }

        if let Some(cut_idx) = next_key_idx {
            let cut_pts_ms = self.queue[cut_idx].packet.pts_ms;
            let mut evicted_any = false;
            // Remove everything strictly before `cut_idx`.
            for _ in 0..cut_idx {
                if let Some(item) = self.pop_front_accounting() {
                    if item.packet.kind == DelayedPacketKind::Config {
                        self.latest_config = Some(item.packet);
                    } else {
                        self.status.packets_evicted =
                            self.status.packets_evicted.saturating_add(1);
                        self.status.bytes_evicted = self
                            .status
                            .bytes_evicted
                            .saturating_add(item.packet.accounted_bytes());
                        evicted_any = true;
                    }
                }
            }
            // When preserving A/V sync, also trim any trailing audio packets
            // whose presentation timestamp precedes the new head keyframe.
            if self.config.preserve_sync {
                let mut kept = VecDeque::with_capacity(self.queue.len());
                while let Some(item) = self.pop_front_accounting() {
                    if item.packet.kind.is_audio() && item.packet.pts_ms < cut_pts_ms {
                        self.status.packets_evicted =
                            self.status.packets_evicted.saturating_add(1);
                        self.status.bytes_evicted = self
                            .status
                            .bytes_evicted
                            .saturating_add(item.packet.accounted_bytes());
                        evicted_any = true;
                    } else {
                        kept.push_back(item);
                    }
                }
                for item in kept {
                    let bytes = item.packet.accounted_bytes();
                    match item.packet.kind {
                        DelayedPacketKind::KeyFrame | DelayedPacketKind::DeltaFrame => {
                            self.buffered_video_packets += 1;
                        }
                        DelayedPacketKind::Audio | DelayedPacketKind::AudioAux(_) => {
                            self.buffered_audio_packets += 1;
                        }
                        DelayedPacketKind::Config => {}
                    }
                    self.buffered_bytes = self.buffered_bytes.saturating_add(bytes);
                    self.queue.push_back(item);
                }
            }
            if self.latest_config.is_some() {
                self.needs_config_reemit = true;
            }
            return evicted_any;
        }

        // Single-GOP overflow where the incoming packet starts a fresh GOP:
        // evict the entire prior GOP and its pre-boundary audio together so the
        // receiver resumes cleanly at Config + the incoming KeyFrame in sync.
        if incoming_kind == DelayedPacketKind::KeyFrame {
            let mut evicted_any = false;
            let mut kept = VecDeque::new();
            while let Some(item) = self.pop_front_accounting() {
                if item.packet.kind == DelayedPacketKind::Config {
                    self.latest_config = Some(item.packet);
                } else if item.packet.kind.is_video()
                    || (self.config.preserve_sync && item.packet.pts_ms < incoming_pts_ms)
                {
                    self.status.packets_evicted = self.status.packets_evicted.saturating_add(1);
                    self.status.bytes_evicted = self
                        .status
                        .bytes_evicted
                        .saturating_add(item.packet.accounted_bytes());
                    evicted_any = true;
                } else {
                    kept.push_back(item);
                }
            }
            for item in kept {
                let bytes = item.packet.accounted_bytes();
                match item.packet.kind {
                    DelayedPacketKind::KeyFrame | DelayedPacketKind::DeltaFrame => {
                        self.buffered_video_packets += 1;
                    }
                    DelayedPacketKind::Audio | DelayedPacketKind::AudioAux(_) => {
                        self.buffered_audio_packets += 1;
                    }
                    DelayedPacketKind::Config => {}
                }
                self.buffered_bytes = self.buffered_bytes.saturating_add(bytes);
                self.queue.push_back(item);
            }
            if self.latest_config.is_some() {
                self.needs_config_reemit = true;
            }
            if evicted_any {
                return true;
            }
        }

        // Single-GOP overflow for non-keyframe: evict the oldest non-config packet
        // and require a fresh keyframe before emitting further delta frames.
        let mut dropped = false;
        while let Some(item) = self.pop_front_accounting() {
            if item.packet.kind == DelayedPacketKind::Config {
                self.latest_config = Some(item.packet);
                continue;
            }
            if item.packet.kind.is_video() {
                self.awaiting_keyframe_after_eviction = true;
            }
            self.status.packets_evicted = self.status.packets_evicted.saturating_add(1);
            self.status.bytes_evicted = self
                .status
                .bytes_evicted
                .saturating_add(item.packet.accounted_bytes());
            dropped = true;
            break;
        }
        if self.latest_config.is_some() {
            self.needs_config_reemit = true;
        }
        dropped
    }

    fn finalize_released_batch(
        &mut self,
        mut batch: Vec<QueuedPacket>,
        now_ms: u64,
        is_flush: bool,
    ) -> Vec<EncodedPacket> {
        if batch.is_empty() {
            return Vec::new();
        }
        // Keep deterministic synchronized order across video & audio packets due together.
        if self.config.preserve_sync {
            batch.sort_by_key(|q| (q.release_at_ms, q.packet.pts_ms, q.seq));
        }

        let mut out = Vec::with_capacity(batch.len() + 1);
        for item in batch {
            // Re-emit codec config right before the first keyframe after start or eviction.
            if item.packet.kind == DelayedPacketKind::KeyFrame
                && (self.needs_config_reemit || !self.config_emitted)
            {
                if let Some(ref cfg) = self.latest_config {
                    let mut cfg_pkt = cfg.clone();
                    cfg_pkt.pts_ms = item.packet.pts_ms;
                    out.push(cfg_pkt);
                    self.config_emitted = true;
                    self.needs_config_reemit = false;
                }
            }

            if item.packet.kind == DelayedPacketKind::Config {
                if self.config_emitted && !self.needs_config_reemit {
                    // Already emitted this config segment cleanly; keep cached copy updated.
                    self.latest_config = Some(item.packet);
                    continue;
                }
                self.config_emitted = true;
                self.needs_config_reemit = false;
            }

            let actual_delay = now_ms.saturating_sub(item.enqueued_at_ms);
            if self.status.first_released_ms.is_none()
                && item.packet.kind != DelayedPacketKind::Config
            {
                self.status.first_released_ms = Some(now_ms);
            }

            match item.packet.kind {
                DelayedPacketKind::KeyFrame | DelayedPacketKind::DeltaFrame => {
                    self.status.video_packets_sent =
                        self.status.video_packets_sent.saturating_add(1);
                    if self.status.first_video_released_ms.is_none() {
                        self.status.first_video_released_ms = Some(now_ms);
                    }
                    self.status.last_video_pts_ms = Some(item.packet.pts_ms);
                    self.last_video_delay_ms = Some(actual_delay);
                    if let Some(audio_delay) = self.last_audio_delay_ms {
                        let drift = actual_delay.abs_diff(audio_delay);
                        self.status.max_av_sync_drift_ms =
                            self.status.max_av_sync_drift_ms.max(drift);
                    }
                }
                DelayedPacketKind::Audio | DelayedPacketKind::AudioAux(_) => {
                    self.status.audio_packets_sent =
                        self.status.audio_packets_sent.saturating_add(1);
                    if self.status.first_audio_released_ms.is_none() {
                        self.status.first_audio_released_ms = Some(now_ms);
                    }
                    self.status.last_audio_pts_ms = Some(item.packet.pts_ms);
                    self.last_audio_delay_ms = Some(actual_delay);
                    if let Some(video_delay) = self.last_video_delay_ms {
                        let drift = actual_delay.abs_diff(video_delay);
                        self.status.max_av_sync_drift_ms =
                            self.status.max_av_sync_drift_ms.max(drift);
                    }
                }
                DelayedPacketKind::Config => {}
            }

            self.status.packets_sent = self.status.packets_sent.saturating_add(1);
            if is_flush {
                self.status.packets_flushed = self.status.packets_flushed.saturating_add(1);
            }
            out.push(item.packet);
        }

        if !self.stopping && self.config.enabled && self.status.first_released_ms.is_some() {
            self.status.state = DelayState::StreamingDelayed;
        }
        out
    }

    fn compute_buffered_duration_ms(&self, now_ms: u64) -> u64 {
        let mut min_pts: Option<u64> = None;
        let mut max_pts: Option<u64> = None;
        let mut min_enq: Option<u64> = None;
        let mut max_enq: Option<u64> = None;
        for item in &self.queue {
            if item.packet.kind == DelayedPacketKind::Config {
                continue;
            }
            min_pts = Some(min_pts.map_or(item.packet.pts_ms, |v| v.min(item.packet.pts_ms)));
            max_pts = Some(max_pts.map_or(item.packet.pts_ms, |v| v.max(item.packet.pts_ms)));
            min_enq = Some(min_enq.map_or(item.enqueued_at_ms, |v| v.min(item.enqueued_at_ms)));
            max_enq = Some(max_enq.map_or(item.enqueued_at_ms, |v| v.max(item.enqueued_at_ms)));
        }
        let pts_span = match (min_pts, max_pts) {
            (Some(a), Some(b)) => b.saturating_sub(a),
            _ => 0,
        };
        let enq_span = match (min_enq, max_enq) {
            (Some(a), Some(b)) => b.saturating_sub(a),
            _ => 0,
        };
        let head_age = min_enq
            .map(|first| now_ms.saturating_sub(first))
            .unwrap_or(0);
        pts_span.max(enq_span).max(head_age)
    }

    fn refresh_counters(&mut self, now_ms: u64) {
        self.status.buffered_packets = self.queue.len();
        self.status.buffered_video_packets = self.buffered_video_packets;
        self.status.buffered_audio_packets = self.buffered_audio_packets;
        self.status.buffered_bytes = self.buffered_bytes;
        self.status.peak_buffered_bytes = self.status.peak_buffered_bytes.max(self.buffered_bytes);
        let dur = self.compute_buffered_duration_ms(now_ms);
        self.status.buffered_duration_ms = dur;
        self.status.peak_buffered_duration_ms = self.status.peak_buffered_duration_ms.max(dur);
    }

    fn sync_lease(&mut self) {
        if self.buffered_bytes == 0 || self.config.effective_yolo() {
            self.lease = None;
        } else if let Some(ref mut lease) = self.lease {
            let _ = lease.resize(
                "stream_broadcast_delay:packet_ring",
                self.buffered_bytes,
                false,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Global live broadcast delay status shared with UI, RPC, and CLI
// ---------------------------------------------------------------------------

fn live_status_cell() -> &'static Mutex<BroadcastDelayStatus> {
    static CELL: OnceLock<Mutex<BroadcastDelayStatus>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(BroadcastDelayStatus::default()))
}

/// Read the latest live stream broadcast delay status (buffered duration, bytes, state).
pub fn live_status_snapshot() -> BroadcastDelayStatus {
    live_status_cell()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Publish an updated live stream broadcast delay status snapshot for UI/RPC consumers.
pub fn update_live_status(status: BroadcastDelayStatus) {
    let mut guard = live_status_cell()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *guard = status;
}

/// Reset the live broadcast delay status back to its idle/disabled default.
pub fn reset_live_status(config: &BroadcastDelayConfig) {
    update_live_status(BroadcastDelayStatus::from_config(config));
}

// ---------------------------------------------------------------------------
// Strict operation field validation and secret redaction
// ---------------------------------------------------------------------------

const STREAM_FIELDS: &[&str] = &[
    "action",
    "source",
    "audio_source",
    "endpoint",
    "stream_key",
    "recording_output",
    "preview_output",
    "enabled",
    "delay_ms",
    "memory_limit_mb",
    "memory_limit_bytes",
    "stop_behavior",
    "flush_pace",
    "preserve_sync",
    "fps",
    "frame_count",
    "pacing_ms",
    "min_pacing_ms",
    "connect_timeout_ms",
    "audio_end_behavior",
    "video_bitrate_kbps",
    "audio_bitrate_kbps",
    "keyframe_interval_seconds",
    "workers",
    "yolo",
];

const CONFIGURE_FIELDS: &[&str] = &[
    "action",
    "enabled",
    "delay_ms",
    "memory_limit_mb",
    "memory_limit_bytes",
    "stop_behavior",
    "flush_pace",
    "preserve_sync",
    "fps",
    "frame_count",
    "pacing_ms",
    "min_pacing_ms",
    "connect_timeout_ms",
    "audio_end_behavior",
    "video_bitrate_kbps",
    "audio_bitrate_kbps",
    "keyframe_interval_seconds",
    "workers",
    "yolo",
];

const STATUS_FIELDS: &[&str] = &["action"];
const RESET_FIELDS: &[&str] = &["action"];

/// Allowed request fields for each `stream_broadcast_delay` action.
pub fn allowed_fields_for_action(action: &str) -> Result<&'static [&'static str], String> {
    match action.trim().to_ascii_lowercase().as_str() {
        "stream" => Ok(STREAM_FIELDS),
        "configure" => Ok(CONFIGURE_FIELDS),
        "status" => Ok(STATUS_FIELDS),
        "reset" => Ok(RESET_FIELDS),
        other => Err(format!(
            "Unknown stream_broadcast_delay action {other:?} (expected stream, configure, status, or reset)"
        )),
    }
}

/// Redact stream keys, passphrases, and query credentials from a stream endpoint URL.
pub fn redact_endpoint(url: &str) -> String {
    let trimmed = url.trim();
    let lower = trimmed.to_ascii_lowercase();
    let stripped_query = match trimmed.split_once('?') {
        Some((before, _)) => format!("{before}?[redacted]"),
        None => trimmed.to_owned(),
    };
    if lower.starts_with("rtmp://") || lower.starts_with("rtmps://") {
        if let Some(scheme_end) = stripped_query.find("://") {
            let after_scheme = &stripped_query[scheme_end + 3..];
            let mut parts = after_scheme.split('/');
            let host = parts.next().unwrap_or("");
            let app = parts.next().unwrap_or("");
            if parts.next().is_some() {
                return format!("{}://{host}/{app}/[redacted]", &stripped_query[..scheme_end]);
            }
        }
    }
    stripped_query
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_mode_releases_packets_immediately() {
        let mut buf = BroadcastDelayBuffer::new(BroadcastDelayConfig {
            enabled: false,
            delay_ms: 5_000,
            ..BroadcastDelayConfig::default()
        });
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::Config, 0, vec![1, 2, 3]).unwrap(),
            100,
        )
        .unwrap();
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::KeyFrame, 0, vec![4, 5, 6]).unwrap(),
            100,
        )
        .unwrap();
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::Audio, 0, vec![7, 8]).unwrap(),
            100,
        )
        .unwrap();
        let ready = buf.drain_ready(100);
        assert_eq!(ready.len(), 3);
        assert!(buf.is_empty());
        assert_eq!(buf.status().state, DelayState::Disabled);
    }

    #[test]
    fn enabled_delay_holds_video_and_audio_in_sync_until_deadline() {
        let mut buf = BroadcastDelayBuffer::new(BroadcastDelayConfig {
            enabled: true,
            delay_ms: 1_000,
            stop_behavior: StopBehavior::Flush,
            flush_pace: FlushPace::Realtime,
            preserve_sync: true,
            ..BroadcastDelayConfig::default()
        });
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::Config, 0, vec![0x17, 0x00]).unwrap(),
            100,
        )
        .unwrap();
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::KeyFrame, 0, vec![0x65; 128]).unwrap(),
            100,
        )
        .unwrap();
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::Audio, 0, vec![0xAA; 64]).unwrap(),
            100,
        )
        .unwrap();
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::DeltaFrame, 33, vec![0x41; 64]).unwrap(),
            133,
        )
        .unwrap();
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::Audio, 33, vec![0xBB; 64]).unwrap(),
            133,
        )
        .unwrap();

        // Nothing released before the configured 1000 ms delay elapses.
        assert!(buf.drain_ready(500).is_empty());
        assert!(buf.drain_ready(1_099).is_empty());
        let mid_status = buf.status_at(600);
        assert_eq!(mid_status.state, DelayState::Buffering);
        assert!(mid_status.buffered_duration_ms >= 500);
        assert_eq!(mid_status.buffered_video_packets, 2);
        assert_eq!(mid_status.buffered_audio_packets, 2);

        // At t = 1100 ms, config + frame 0 + audio 0 release together in sync.
        let batch0 = buf.drain_ready(1_100);
        assert_eq!(batch0.len(), 3);
        assert_eq!(batch0[0].kind, DelayedPacketKind::Config);
        assert_eq!(batch0[1].kind, DelayedPacketKind::KeyFrame);
        assert_eq!(batch0[2].kind, DelayedPacketKind::Audio);
        assert_eq!(batch0[1].pts_ms, 0);
        assert_eq!(batch0[2].pts_ms, 0);
        assert_eq!(buf.status().state, DelayState::StreamingDelayed);
        assert_eq!(buf.status().max_av_sync_drift_ms, 0);

        // At t = 1133 ms, delta frame + audio 1 release together in sync.
        let batch1 = buf.drain_ready(1_133);
        assert_eq!(batch1.len(), 2);
        assert_eq!(batch1[0].kind, DelayedPacketKind::DeltaFrame);
        assert_eq!(batch1[1].kind, DelayedPacketKind::Audio);
        assert_eq!(batch1[0].pts_ms, 33);
        assert_eq!(batch1[1].pts_ms, 33);
        assert_eq!(buf.status().max_av_sync_drift_ms, 0);
    }

    #[test]
    fn stop_behavior_flush_and_discard_work_as_configured() {
        // Flush (fast) delivers all buffered packets on stop.
        let mut flush_buf = BroadcastDelayBuffer::new(BroadcastDelayConfig {
            enabled: true,
            delay_ms: 2_000,
            stop_behavior: StopBehavior::Flush,
            flush_pace: FlushPace::Fast,
            ..BroadcastDelayConfig::default()
        });
        flush_buf
            .enqueue(
                EncodedPacket::new(DelayedPacketKind::KeyFrame, 0, vec![1; 32]).unwrap(),
                0,
            )
            .unwrap();
        flush_buf
            .enqueue(
                EncodedPacket::new(DelayedPacketKind::Audio, 0, vec![2; 32]).unwrap(),
                0,
            )
            .unwrap();
        assert_eq!(flush_buf.begin_stop(), StopBehavior::Flush);
        let flushed = flush_buf.drain_flush_step(100);
        assert_eq!(flushed.len(), 2);
        assert_eq!(flush_buf.status().packets_flushed, 2);
        assert_eq!(flush_buf.status().packets_discarded, 0);
        assert_eq!(flush_buf.status().state, DelayState::Stopped);

        // Discard drops all remaining buffered packets immediately.
        let mut discard_buf = BroadcastDelayBuffer::new(BroadcastDelayConfig {
            enabled: true,
            delay_ms: 2_000,
            stop_behavior: StopBehavior::Discard,
            ..BroadcastDelayConfig::default()
        });
        discard_buf
            .enqueue(
                EncodedPacket::new(DelayedPacketKind::KeyFrame, 0, vec![1; 40]).unwrap(),
                0,
            )
            .unwrap();
        discard_buf
            .enqueue(
                EncodedPacket::new(DelayedPacketKind::Audio, 0, vec![2; 24]).unwrap(),
                0,
            )
            .unwrap();
        assert_eq!(discard_buf.begin_stop(), StopBehavior::Discard);
        let (dropped_pkts, dropped_bytes) = discard_buf.discard_remaining(50);
        assert_eq!(dropped_pkts, 2);
        assert_eq!(dropped_bytes, 64);
        assert!(discard_buf.is_empty());
        assert_eq!(discard_buf.status().packets_discarded, 2);
        assert_eq!(discard_buf.status().bytes_discarded, 64);
        assert_eq!(discard_buf.status().state, DelayState::Stopped);
    }

    #[test]
    fn memory_limit_evicts_oldest_gop_with_paired_audio_and_preserves_config() {
        let mut buf = BroadcastDelayBuffer::new(BroadcastDelayConfig {
            enabled: true,
            delay_ms: 5_000,
            memory_limit_bytes: 220,
            preserve_sync: true,
            ..BroadcastDelayConfig::default()
        });
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::Config, 0, vec![0x01; 10]).unwrap(),
            0,
        )
        .unwrap();
        // GOP 1 (pts 0..33): 80 + 40 + 40 = 160 bytes (+10 config = 170 <= 220)
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::KeyFrame, 0, vec![0x11; 80]).unwrap(),
            0,
        )
        .unwrap();
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::Audio, 0, vec![0xA1; 40]).unwrap(),
            0,
        )
        .unwrap();
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::DeltaFrame, 33, vec![0x12; 40]).unwrap(),
            33,
        )
        .unwrap();

        // GOP 2 starts at pts 100 (80 bytes) -> exceeds 220, evicts GOP 1 + its audio!
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::KeyFrame, 100, vec![0x21; 80]).unwrap(),
            100,
        )
        .unwrap();
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::Audio, 100, vec![0xA2; 40]).unwrap(),
            100,
        )
        .unwrap();

        // Trigger a third GOP that forces eviction cleanly on GOP boundary.
        buf.enqueue(
            EncodedPacket::new(DelayedPacketKind::KeyFrame, 200, vec![0x31; 120]).unwrap(),
            200,
        )
        .unwrap();

        let status = buf.status();
        assert!(status.memory_limit_hits >= 1);
        assert!(status.packets_evicted >= 2);
        assert!(status.buffered_bytes <= 220);

        // Drain after delay: must start with re-emitted Config followed by a KeyFrame!
        let drained = buf.drain_ready(10_000);
        assert!(!drained.is_empty());
        assert_eq!(drained[0].kind, DelayedPacketKind::Config);
        assert_eq!(drained[1].kind, DelayedPacketKind::KeyFrame);
    }

    #[test]
    fn single_packet_over_explicit_memory_limit_fails_cleanly() {
        let mut buf = BroadcastDelayBuffer::new(BroadcastDelayConfig {
            enabled: true,
            delay_ms: 1_000,
            memory_limit_bytes: 64,
            ..BroadcastDelayConfig::default()
        });
        let err = buf
            .enqueue(
                EncodedPacket::new(DelayedPacketKind::KeyFrame, 0, vec![0u8; 128]).unwrap(),
                0,
            )
            .expect_err("oversized packet must be refused cleanly");
        assert!(err.contains("memory limit"));

        // YOLO lifts the software memory limit cap.
        let mut yolo_buf = BroadcastDelayBuffer::new(BroadcastDelayConfig {
            enabled: true,
            delay_ms: 1_000,
            memory_limit_bytes: 64,
            yolo: true,
            ..BroadcastDelayConfig::default()
        });
        yolo_buf
            .enqueue(
                EncodedPacket::new(DelayedPacketKind::KeyFrame, 0, vec![0u8; 128]).unwrap(),
                0,
            )
            .expect("YOLO lifts software memory limit");
    }

    #[test]
    fn redact_endpoint_never_leaks_stream_keys_or_query_secrets() {
        assert_eq!(
            redact_endpoint("rtmp://127.0.0.1:1935/live/super-secret-key"),
            "rtmp://127.0.0.1:1935/live/[redacted]"
        );
        assert_eq!(
            redact_endpoint("srt://127.0.0.1:9000?passphrase=topsecret&streamid=abc"),
            "srt://127.0.0.1:9000?[redacted]"
        );
    }

    #[test]
    fn audio_samples_per_frame_track_exact_interval_at_60_fps_and_non_divisors() {
        // 60 fps at 48 kHz -> exact 800 samples/frame (16.67 ms), NOT forced to 960 (20 ms).
        let mut total_60 = 0usize;
        for idx in 0..60 {
            let (s, e) = frame_audio_sample_range(idx, 60, 48_000);
            assert_eq!(e - s, 800, "60 fps frame {idx} must carry exact 800 samples");
            total_60 += e - s;
        }
        assert_eq!(total_60, 48_000);

        // Non-divisor frame rate (29 fps): exact 48,000 samples over 29 frames with zero drift.
        let mut total_29 = 0usize;
        let mut prev_end = 0usize;
        for idx in 0..29 {
            let (s, e) = frame_audio_sample_range(idx, 29, 48_000);
            assert_eq!(s, prev_end);
            prev_end = e;
            total_29 += e - s;
        }
        assert_eq!(total_29, 48_000);

        // 120 fps -> exact 400 samples/frame.
        let (s120, e120) = frame_audio_sample_range(0, 120, 48_000);
        assert_eq!(e120 - s120, 400);
    }

    #[test]
    fn audio_slicing_pads_or_ends_unless_loop_is_explicitly_selected() {
        // 5 stereo sample frames of distinct non-zero values.
        let src: Vec<i16> = vec![10, -10, 20, -20, 30, -30, 40, -40, 50, -50];

        // Default Pad: copies remaining samples then pads with digital silence (never wraps).
        let pad_partial = slice_audio_pcm_i16(&src, 3, 7, AudioEndBehavior::Pad).unwrap();
        assert_eq!(pad_partial, vec![40, -40, 50, -50, 0, 0, 0, 0]);
        let pad_after = slice_audio_pcm_i16(&src, 7, 10, AudioEndBehavior::Pad).unwrap();
        assert_eq!(pad_after, vec![0, 0, 0, 0, 0, 0]);

        // End: emits exact remaining real samples and returns None once exhausted.
        let end_partial = slice_audio_pcm_i16(&src, 3, 7, AudioEndBehavior::End).unwrap();
        assert_eq!(end_partial, vec![40, -40, 50, -50]);
        assert!(slice_audio_pcm_i16(&src, 5, 8, AudioEndBehavior::End).is_none());

        // Loop: wraps only when explicitly selected.
        let looped = slice_audio_pcm_i16(&src, 3, 7, AudioEndBehavior::Loop).unwrap();
        assert_eq!(looped, vec![40, -40, 50, -50, 10, -10, 20, -20]);
    }

    #[test]
    fn automatic_pacing_has_no_hardcoded_10ms_floor_and_honors_min_pacing_ms() {
        // At 120 fps with default min_pacing_ms=0, frame 120 is at exact 1_000_000 us (8.33 ms/frame).
        assert_eq!(scheduled_frame_offset_us(1, 120, 0, 0), 8_333);
        assert_eq!(scheduled_frame_offset_us(120, 120, 0, 0), 1_000_000);
        // At 200 fps with min_pacing_ms=0, frame 1 is at 5_000 us (5 ms, NOT floored to 10 ms).
        assert_eq!(scheduled_frame_offset_us(1, 200, 0, 0), 5_000);
        // When user configures min_pacing_ms=10, automatic cadence respects that floor.
        assert_eq!(scheduled_frame_offset_us(1, 200, 0, 10), 10_000);
        assert_eq!(scheduled_frame_offset_us(10, 200, 0, 10), 100_000);
        // Explicit pacing_ms overrides both.
        assert_eq!(scheduled_frame_offset_us(4, 60, 25, 10), 100_000);
    }
}
