//! Live streaming outputs, the recording that runs beside them, the camera
//! the program hands pictures to, the keys that drive them and the numbers
//! the program reports while they run.
//!
//! Six parts, each usable on its own:
//!
//! 1. *Destinations and connections* — the transports a program is published
//!    over (RTMP, RTMPS, SRT and WHIP), the picture and the sound each
//!    destination carries, and the lifecycle every destination walks through:
//!    Disconnected, Connecting, Live, Reconnecting, Stopping and Failed.
//! 2. *Fan-out* — the manager that holds every destination and hands each
//!    live destination the same picture. There is no limit on how many
//!    destinations run at once, and each one carries its own bitrate,
//!    resolution, key frame interval and audio track count.
//! 3. *Rate and recovery* — the ladder a congestion controller walks down and
//!    back up, and the backoff a dropped connection waits before it is tried
//!    again.
//! 4. *Recording* — the coupling between a recording and the streams that
//!    run beside it, the triggers that split a recording into files, and the
//!    template that names each file.
//! 5. *Camera* — the ring the program hands pictures to, the layout the two
//!    sides agree on, and the count of the pictures that were dropped.
//! 6. *Keys and numbers* — the key bindings that act only while a window is
//!    focused or only while it is not, the conflicts between them, and the
//!    rolling numbers the program reports.
//!
//! # Secrets
//!
//! A destination carries a stream key, and the key must never reach a log, a
//! report or a message. Every string this module hands back that can carry a
//! key passes through the redactor, and the redactor is fed every key the
//! manager holds.
//!
//! # Identity
//!
//! The name of a recording file is rendered from a template the caller
//! supplies. The template holds no token for the person using the machine or
//! for the machine itself, it refuses a token it does not know, and it
//! refuses a value that carries a path, so a recording can be handed to
//! someone else as it is.
//!
//! # Numbers
//!
//! Every bound this module applies is one the caller supplies: the ladder's
//! rungs, the congestion levels, the backoff, the split triggers, the ring's
//! depth, the window's length and the free space the recording keeps back.
//! The only numbers the module states itself are the facts of the
//! transports, the arithmetic of the percentiles and the layout of a
//! picture. Nothing here starts a program and nothing here holds unsafe
//! code.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use crate::simulcast_failover::{
    decide, plan_encoder_sharing, probe_order, EncoderSharePlan, EncoderSignature, FailbackPolicy,
    FailoverEndpoint, FailoverEvent, FailoverPolicy, FailoverRecord, ProbeOrder, FAILOVER_COMMANDS,
};

/// The result of an operation the module can refuse.
pub type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// The transports and the destinations
// ---------------------------------------------------------------------------

/// A transport a live program is published over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamProtocol {
    /// RTMP over a plain connection.
    Rtmp,
    /// RTMP over a protected connection.
    Rtmps,
    /// SRT over a datagram connection.
    Srt,
    /// WHIP over an HTTP connection.
    Whip,
    /// RIST (Reliable Internet Stream Transport) over UDP/RTP/RTCP/GRE.
    Rist,
}

impl StreamProtocol {
    /// Every transport, in the order the program offers them.
    pub const ALL: [StreamProtocol; 5] =
        [Self::Rtmp, Self::Rtmps, Self::Srt, Self::Whip, Self::Rist];

    /// The name the transport is stored under.
    pub fn id(self) -> &'static str {
        match self {
            Self::Rtmp => "rtmp",
            Self::Rtmps => "rtmps",
            Self::Srt => "srt",
            Self::Whip => "whip",
            Self::Rist => "rist",
        }
    }

    /// The name the transport is shown under.
    pub fn label(self) -> &'static str {
        match self {
            Self::Rtmp => "RTMP",
            Self::Rtmps => "RTMPS",
            Self::Srt => "SRT",
            Self::Whip => "WHIP",
            Self::Rist => "RIST",
        }
    }

    /// The port the transport listens on when the destination does not name
    /// one. This is a fact of the transport, not a setting of the program.
    pub fn default_port(self) -> u16 {
        match self {
            Self::Rtmp | Self::Rtmps => 1935,
            Self::Srt => 9000,
            Self::Whip => 443,
            Self::Rist => crate::transport_rist::DEFAULT_RIST_PORT,
        }
    }

    /// Whether the transport carries the stream key inside the session.
    pub fn carries_stream_key(self) -> bool {
        matches!(self, Self::Rtmp | Self::Rtmps)
    }

    /// Whether the transport is protected on the wire.
    pub fn is_protected(self) -> bool {
        matches!(self, Self::Rtmps | Self::Whip)
    }

    /// The transport a name stands for. A URL scheme is compared without
    /// regard to case, as RFC 3986 requires, so `RTMP://` names the same
    /// transport as `rtmp://`; any other spelling is refused.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "rtmp" => Some(Self::Rtmp),
            "rtmps" => Some(Self::Rtmps),
            "srt" => Some(Self::Srt),
            "whip" => Some(Self::Whip),
            "rist" => Some(Self::Rist),
            _ => None,
        }
    }
}

/// The picture and the sound one destination carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetSettings {
    /// The rate the destination is encoded at, in kbps.
    pub bitrate_kbps: u32,
    /// The width of the picture, in pixels.
    pub width: u32,
    /// The height of the picture, in pixels.
    pub height: u32,
    /// The seconds between two key frames.
    pub keyframe_interval_seconds: u32,
    /// How many audio tracks the destination carries.
    pub audio_tracks: u32,
}

impl TargetSettings {
    /// The settings a destination starts with, checked against the rules the
    /// picture and the transport set.
    pub fn new(
        bitrate_kbps: u32,
        width: u32,
        height: u32,
        keyframe_interval_seconds: u32,
        audio_tracks: u32,
    ) -> R<Self> {
        if bitrate_kbps == 0 {
            return Err("the bitrate must be larger than zero".into());
        }
        if width == 0 || height == 0 {
            return Err("the picture size must be larger than zero".into());
        }
        if width % 2 != 0 || height % 2 != 0 {
            return Err(
                "the picture size must be even because the frame is carried on a 4:2:0 grid".into(),
            );
        }
        if keyframe_interval_seconds == 0 {
            return Err("the key frame interval must be larger than zero".into());
        }
        Ok(Self {
            bitrate_kbps,
            width,
            height,
            keyframe_interval_seconds,
            audio_tracks,
        })
    }

    /// The rate the destination is encoded at, in kbps.
    pub fn bitrate_kbps(&self) -> u32 {
        self.bitrate_kbps
    }
}

/// One destination a live program is published to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamTarget {
    /// The name the destination is known by inside the program.
    pub id: String,
    /// The transport the destination speaks.
    pub protocol: StreamProtocol,
    /// The host the destination lives on.
    pub host: String,
    /// The port the destination listens on.
    pub port: u16,
    /// The application the destination publishes under.
    pub application: String,
    /// The key the destination is published with. It never reaches a log.
    pub stream_key: String,
    /// The picture and the sound the destination carries.
    pub settings: TargetSettings,
}

impl StreamTarget {
    /// A destination, checked against the rules the transport sets.
    pub fn new(
        id: &str,
        protocol: StreamProtocol,
        host: &str,
        port: u16,
        application: &str,
        stream_key: &str,
        settings: TargetSettings,
    ) -> R<Self> {
        let id = id.trim();
        if id.is_empty() {
            return Err("the destination must have a name".into());
        }
        if host.trim().is_empty() {
            return Err("the destination must have a host".into());
        }
        if port == 0 {
            return Err("the destination must have a port".into());
        }
        Ok(Self {
            id: id.to_string(),
            protocol,
            host: host.trim().to_string(),
            port,
            application: application.trim().to_string(),
            stream_key: stream_key.to_string(),
            settings,
        })
    }

    /// The endpoint of the destination, as a connection names it. The stream
    /// key is not part of it.
    pub fn endpoint(&self) -> String {
        format!(
            "{}://{}:{}/{}",
            self.protocol.id(),
            self.host,
            self.port,
            self.application
        )
    }

    /// The destination as a log line reads it: no key.
    pub fn describe(&self) -> String {
        format!(
            "{} to {} at {} kbps",
            self.protocol.label(),
            self.endpoint(),
            self.settings.bitrate_kbps
        )
    }
}

// ---------------------------------------------------------------------------
// The connection lifecycle
// ---------------------------------------------------------------------------

/// Where a destination stands in its connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnectionState {
    /// No connection is held.
    Disconnected,
    /// A connection is being opened.
    Connecting,
    /// The destination is taking pictures.
    Live,
    /// The connection was lost and is being opened again.
    Reconnecting,
    /// The connection is being closed.
    Stopping,
    /// The connection could not be opened.
    Failed,
}

impl ConnectionState {
    /// Every state, in the order the lifecycle walks through them.
    pub const ALL: [ConnectionState; 6] = [
        Self::Disconnected,
        Self::Connecting,
        Self::Live,
        Self::Reconnecting,
        Self::Stopping,
        Self::Failed,
    ];

    /// The name the state is stored under.
    pub fn id(self) -> &'static str {
        match self {
            Self::Disconnected => "disconnected",
            Self::Connecting => "connecting",
            Self::Live => "live",
            Self::Reconnecting => "reconnecting",
            Self::Stopping => "stopping",
            Self::Failed => "failed",
        }
    }

    /// The name the state is shown under.
    pub fn label(self) -> &'static str {
        match self {
            Self::Disconnected => "Disconnected",
            Self::Connecting => "Connecting",
            Self::Live => "Live",
            Self::Reconnecting => "Reconnecting",
            Self::Stopping => "Stopping",
            Self::Failed => "Failed",
        }
    }

    /// Whether the destination is taking pictures.
    pub fn is_live(self) -> bool {
        matches!(self, Self::Live)
    }

    /// The states this one may move to.
    pub fn next_states(self) -> &'static [ConnectionState] {
        match self {
            Self::Disconnected => &[Self::Connecting],
            Self::Connecting => &[
                Self::Live,
                Self::Failed,
                Self::Disconnected,
                Self::Reconnecting,
            ],
            Self::Live => &[Self::Reconnecting, Self::Stopping],
            Self::Reconnecting => &[Self::Live, Self::Failed, Self::Stopping],
            Self::Stopping => &[Self::Disconnected, Self::Failed],
            Self::Failed => &[Self::Connecting, Self::Disconnected],
        }
    }

    /// Whether the move from this state to that one is allowed.
    pub fn may_move_to(self, next: ConnectionState) -> bool {
        self.next_states().contains(&next)
    }
}

// ---------------------------------------------------------------------------
// The pictures
// ---------------------------------------------------------------------------

/// The layout a program and a consumer agree on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// Four bytes per pixel: red, green, blue and alpha.
    Rgba,
    /// A luma plane and an interleaved chroma plane.
    Nv12,
    /// Three planes: luma, then the two chroma planes.
    I420,
}

impl PixelFormat {
    /// Every layout, in the order the program offers them.
    pub const ALL: [PixelFormat; 3] = [Self::Rgba, Self::Nv12, Self::I420];

    /// The name the layout is stored under.
    pub fn id(self) -> &'static str {
        match self {
            Self::Rgba => "rgba",
            Self::Nv12 => "nv12",
            Self::I420 => "i420",
        }
    }

    /// The name the layout is shown under.
    pub fn label(self) -> &'static str {
        match self {
            Self::Rgba => "RGBA",
            Self::Nv12 => "NV12",
            Self::I420 => "I420",
        }
    }

    /// Whether the layout keeps its chroma in planes of its own.
    pub fn is_planar(self) -> bool {
        matches!(self, Self::I420)
    }

    /// The bytes one picture of this layout holds at this size, or None when
    /// the size cannot carry a picture of this layout.
    pub fn frame_size(self, width: u32, height: u32) -> Option<usize> {
        let luma = (width as usize).checked_mul(height as usize)?;
        match self {
            Self::Rgba => luma.checked_mul(4),
            Self::Nv12 | Self::I420 => luma.checked_mul(3)?.checked_div(2),
        }
    }

    /// The layout a name stands for.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "rgba" => Some(Self::Rgba),
            "nv12" => Some(Self::Nv12),
            "i420" => Some(Self::I420),
            _ => None,
        }
    }
}

/// The bytes of one picture, shared by every consumer without a copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PixelBuffer {
    bytes: Vec<u8>,
}

impl PixelBuffer {
    /// A buffer holding the given bytes.
    pub fn new(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    /// The bytes of the picture.
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    /// How many bytes the picture holds.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether the picture holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// One picture offered to the outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// The place of the picture in the stream.
    pub sequence: u64,
    /// The width of the picture, in pixels.
    pub width: u32,
    /// The height of the picture, in pixels.
    pub height: u32,
    /// The layout the picture is carried in.
    pub format: PixelFormat,
    /// The bytes of the picture, shared with every consumer.
    pub pixels: Arc<PixelBuffer>,
}

impl Frame {
    /// A picture that owns its bytes.
    pub fn new(
        sequence: u64,
        width: u32,
        height: u32,
        format: PixelFormat,
        pixels: Vec<u8>,
    ) -> Self {
        Self {
            sequence,
            width,
            height,
            format,
            pixels: Arc::new(PixelBuffer::new(pixels)),
        }
    }

    /// A picture that shares its bytes with another.
    pub fn shared(
        sequence: u64,
        width: u32,
        height: u32,
        format: PixelFormat,
        pixels: Arc<PixelBuffer>,
    ) -> Self {
        Self {
            sequence,
            width,
            height,
            format,
            pixels,
        }
    }

    /// The bytes of the picture.
    pub fn as_slice(&self) -> &[u8] {
        self.pixels.as_slice()
    }
}

/// Truthful runtime negotiation telemetry reported by a connected
/// [`FrameSink`] (actual video codec, encoder backend, rate-control and bitrate
/// configuration, hardware acceleration flag, audio source provenance, and
/// configured vs transmitted audio tracks).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SinkNegotiation {
    pub requested_codec: String,
    pub codec: String,
    pub encoder: String,
    pub rate_control: String,
    pub video_bitrate_kbps: u32,
    pub video_max_bitrate_kbps: Option<u32>,
    pub audio_bitrate_kbps: u32,
    pub keyframe_interval_seconds: u32,
    pub hardware_accelerated: bool,
    pub audio_source: String,
    pub audio_tracks_configured: u32,
    pub audio_tracks_transmitted: u32,
    pub encoder_instance_id: usize,
    pub shared_encoder: bool,
}

/// A destination's sink: what one output does with a picture.
pub trait FrameSink: Send {
    /// Take one picture. The picture is borrowed for the call, so a sink that
    /// keeps it copies the bytes it wants to keep.
    fn submit(&mut self, frame: &Frame) -> Result<(), String>;

    /// The wire bytes the most recent submitted picture placed on the
    /// transport. A sink that does not measure its wire answers `None`, and
    /// the picture it took is counted instead.
    fn wire_bytes(&self) -> Option<usize> {
        None
    }

    /// The picture bytes this destination took for the most recent submitted
    /// frame (allowing per-destination rescaled geometry to report its exact
    /// picture footprint).
    fn picture_bytes(&self, frame: &Frame) -> usize {
        frame.as_slice().len()
    }

    /// Truthful runtime codec/encoder/audio negotiation metadata.
    fn negotiation(&self) -> Option<SinkNegotiation> {
        None
    }

    /// The round-trip time the destination's transport last measured, in
    /// milliseconds. A transport that measures no round-trip time answers
    /// `None` and the destination reports none.
    fn network_rtt_ms(&self) -> Option<u64> {
        None
    }

    /// Live measured wire telemetry counters reported by the underlying
    /// transport after the most recent frame submission.
    fn telemetry_counters(&self) -> Option<crate::stream_health::ProtocolCounters> {
        None
    }

    /// Apply a live adaptive bitrate ladder change directly to this sink's
    /// encoder/transport.
    fn set_bitrate_kbps(&mut self, _bitrate_kbps: u32) -> Result<(), String> {
        Ok(())
    }

    /// Flush any encoder-buffered trailing frames to this sink's transport at
    /// normal end-of-stream (distinct from mid-stream failover drops).
    fn finish(&mut self) {}
}

// ---------------------------------------------------------------------------
// The secrets
// ---------------------------------------------------------------------------

/// The secrets that must not reach a log, a report or a message.
#[derive(Clone, Debug)]
pub struct SecretRedactor {
    secrets: Vec<String>,
    placeholder: String,
}

impl Default for SecretRedactor {
    fn default() -> Self {
        Self::new()
    }
}

impl SecretRedactor {
    /// A redactor that replaces every secret with a fixed mark.
    pub fn new() -> Self {
        Self {
            secrets: Vec::new(),
            placeholder: "[redacted]".to_string(),
        }
    }

    /// A redactor that replaces every secret with the given mark.
    pub fn with_placeholder(mark: &str) -> Self {
        Self {
            secrets: Vec::new(),
            placeholder: if mark.is_empty() {
                "[redacted]".to_string()
            } else {
                mark.to_string()
            },
        }
    }

    /// Take a secret into the redactor. An empty secret is ignored, because
    /// replacing an empty string would take the whole text with it.
    pub fn register(&mut self, secret: &str) {
        if secret.is_empty() || self.secrets.iter().any(|s| s == secret) {
            return;
        }
        self.secrets.push(secret.to_string());
    }

    /// Take the key of a destination into the redactor.
    pub fn register_target(&mut self, target: &StreamTarget) {
        self.register(&target.stream_key);
    }

    /// How many secrets the redactor holds.
    pub fn len(&self) -> usize {
        self.secrets.len()
    }

    /// Whether the redactor holds no secret.
    pub fn is_empty(&self) -> bool {
        self.secrets.is_empty()
    }

    /// The text with every secret taken out of it.
    pub fn redact(&self, text: &str) -> String {
        let mut out = text.to_string();
        for secret in &self.secrets {
            if secret.is_empty() {
                continue;
            }
            out = out.replace(secret.as_str(), self.placeholder.as_str());
        }
        out
    }
}

// ---------------------------------------------------------------------------
// The fan-out
// ---------------------------------------------------------------------------

/// Connector invoked by [`FanOutManager::publish`] when an established live
/// destination hits a mid-stream send error and must reconnect or fail over
/// onto its backup endpoint.
pub type FailoverConnector =
    Box<dyn FnMut(FailoverEndpoint) -> R<(StreamTarget, Box<dyn FrameSink>)> + Send>;

/// A destination and the state of its connection.
pub struct TargetSlot {
    /// The destination itself.
    pub target: StreamTarget,
    /// Where the destination stands.
    pub state: ConnectionState,
    /// How many tries the destination has had since it was last live.
    pub attempt: u32,
    /// The last refusal the destination gave, with every key taken out.
    pub last_error: Option<String>,
    /// How many pictures the destination has taken.
    pub frames_sent: u64,
    /// How many picture bytes the destination has taken.
    pub bytes_sent: u64,
    /// How many wire bytes the destination's transport has carried. A
    /// destination whose transport does not measure its wire carries none.
    pub wire_bytes: u64,
    /// Whether this destination carries a backup endpoint for mid-stream failover.
    pub has_backup: bool,
    /// How this destination fails over during streaming.
    pub failover_policy: FailoverPolicy,
    /// Where this destination stands in its failover.
    pub failover: FailoverRecord,
    /// The endpoint this slot is currently publishing through.
    pub active_endpoint: FailoverEndpoint,
    /// Failover transitions observed while publishing through this slot.
    pub failover_events: Vec<FailoverEvent>,
    /// Whether this slot reached `Live` at least once in this session (used to
    /// distinguish an established stream that dropped mid-stream from a slot
    /// that already failed during connection setup).
    was_live: bool,
    recovery_connector: Option<FailoverConnector>,
    sink: Box<dyn FrameSink>,
}

impl TargetSlot {
    /// Truthful runtime negotiation metadata from this destination's sink.
    pub fn negotiation(&self) -> Option<SinkNegotiation> {
        self.sink.negotiation()
    }

    /// The round-trip time this destination's transport last measured, in
    /// milliseconds; a transport that measures none answers `None`.
    pub fn network_rtt_ms(&self) -> Option<u64> {
        self.sink.network_rtt_ms()
    }

    /// Live measured wire telemetry counters from this destination's sink.
    pub fn telemetry_counters(&self) -> Option<crate::stream_health::ProtocolCounters> {
        self.sink.telemetry_counters()
    }

    /// Apply a live adaptive bitrate update to this destination and its sink.
    pub fn set_bitrate_kbps(&mut self, bitrate_kbps: u32) -> R<()> {
        if bitrate_kbps == 0 {
            return Err("the bitrate must be larger than zero".into());
        }
        self.sink.set_bitrate_kbps(bitrate_kbps)?;
        self.target.settings.bitrate_kbps = bitrate_kbps;
        Ok(())
    }

    /// Flush buffered trailing frames at normal end-of-stream.
    pub fn finish(&mut self) {
        self.sink.finish();
    }
}

/// What happened while the manager was told the time had passed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FanOutEvent {
    /// A connection attempt starts.
    ConnectAttempt {
        /// The destination the attempt is for.
        target: String,
        /// Which try this is.
        attempt: u32,
    },
    /// A destination could not be connected and will not be tried again.
    Failed {
        /// The destination that failed.
        target: String,
        /// The reason it gave, with every key taken out.
        error: String,
    },
    /// A destination stopped.
    Stopped {
        /// The destination that stopped.
        target: String,
    },
}

/// What a publish reached.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FanOutReport {
    /// The place of the picture that was published.
    pub sequence: u64,
    /// How many destinations took the picture.
    pub delivered: usize,
    /// The wire bytes the delivered pictures placed on the transports: the
    /// encoded bytes each transport actually wrote, not the raw frame size.
    pub wire_bytes: u64,
    /// The destinations that did not take it, and why.
    pub refused: Vec<(String, String)>,
}

/// The manager that holds every destination and hands each live destination
/// the same picture.
///
/// There is no limit on how many destinations the manager holds: the number
/// of destinations is the number the program was asked for.
pub struct FanOutManager {
    slots: Vec<TargetSlot>,
    reconnect: ReconnectController,
}

impl FanOutManager {
    /// A manager with no destination and the given recovery policy.
    pub fn new(reconnect: ReconnectController) -> Self {
        Self {
            slots: Vec::new(),
            reconnect,
        }
    }

    /// Add a destination and the sink its pictures go to. A name is used
    /// once.
    pub fn add_target(&mut self, target: StreamTarget, sink: Box<dyn FrameSink>) -> R<()> {
        if self.slots.iter().any(|s| s.target.id == target.id) {
            return Err(format!(
                "the destination {} is already held by the manager",
                target.id
            ));
        }
        self.slots.push(TargetSlot {
            target,
            state: ConnectionState::Disconnected,
            attempt: 0,
            last_error: None,
            frames_sent: 0,
            bytes_sent: 0,
            wire_bytes: 0,
            has_backup: false,
            failover_policy: FailoverPolicy::default(),
            failover: FailoverRecord::default(),
            active_endpoint: FailoverEndpoint::Primary,
            failover_events: Vec::new(),
            was_live: false,
            recovery_connector: None,
            sink,
        });
        Ok(())
    }

    /// Configure mid-stream failover policy and state for a held destination,
    /// optionally attaching an owned reconnect/failover connector invoked
    /// directly by [`FanOutManager::publish`] on send errors.
    pub fn set_failover(
        &mut self,
        id: &str,
        has_backup: bool,
        policy: FailoverPolicy,
        record: FailoverRecord,
        active: FailoverEndpoint,
        connector: Option<FailoverConnector>,
    ) -> R<()> {
        let slot = self
            .slots
            .iter_mut()
            .find(|s| s.target.id == id)
            .ok_or_else(|| format!("the destination {id} is not held"))?;
        slot.has_backup = has_backup;
        slot.failover_policy = policy;
        slot.failover = record;
        slot.active_endpoint = active;
        slot.recovery_connector = connector;
        Ok(())
    }

    /// Take a destination out of the manager.
    pub fn remove_target(&mut self, id: &str) -> Option<TargetSlot> {
        let index = self.slots.iter().position(|s| s.target.id == id)?;
        Some(self.slots.remove(index))
    }

    /// Every destination the manager holds.
    pub fn targets(&self) -> &[TargetSlot] {
        &self.slots
    }

    /// One destination the manager holds.
    pub fn target(&self, id: &str) -> Option<&TargetSlot> {
        self.slots.iter().find(|s| s.target.id == id)
    }

    /// One destination the manager holds, mutably.
    pub fn target_mut(&mut self, id: &str) -> Option<&mut TargetSlot> {
        self.slots.iter_mut().find(|s| s.target.id == id)
    }

    /// Apply a live adaptive bitrate ladder change to destination `id`.
    pub fn apply_bitrate(&mut self, id: &str, bitrate_kbps: u32) -> R<()> {
        let slot = self
            .target_mut(id)
            .ok_or_else(|| format!("the destination {id} is not held"))?;
        slot.set_bitrate_kbps(bitrate_kbps)
    }

    /// Flush every live destination's encoder/transport cleanly at end-of-stream.
    pub fn finish_all(&mut self) {
        for slot in &mut self.slots {
            if slot.state.is_live() {
                slot.finish();
            }
        }
    }

    /// How many destinations are taking pictures.
    pub fn live_count(&self) -> usize {
        self.slots.iter().filter(|s| s.state.is_live()).count()
    }

    /// The destination as a log line reads it: no key.
    pub fn describe(&self, id: &str) -> String {
        match self.target(id) {
            Some(slot) => self.redactor().redact(&slot.target.describe()),
            None => format!("the destination {id} is not held"),
        }
    }

    /// A redactor that holds every key the manager knows.
    pub fn redactor(&self) -> SecretRedactor {
        let mut redactor = SecretRedactor::new();
        for slot in &self.slots {
            redactor.register_target(&slot.target);
        }
        redactor
    }

    /// Open a connection to a destination.
    pub fn start(&mut self, id: &str) -> R<()> {
        let slot = self
            .slots
            .iter_mut()
            .find(|s| s.target.id == id)
            .ok_or_else(|| format!("the destination {id} is not held"))?;
        if !slot.state.may_move_to(ConnectionState::Connecting) {
            return Err(format!(
                "the destination {id} cannot be connected while it is {}",
                slot.state.label()
            ));
        }
        slot.state = ConnectionState::Connecting;
        slot.attempt = 0;
        slot.last_error = None;
        self.reconnect.reset(id);
        Ok(())
    }

    /// A destination took the connection and is taking pictures.
    pub fn connected(&mut self, id: &str) -> R<()> {
        let slot = self
            .slots
            .iter_mut()
            .find(|s| s.target.id == id)
            .ok_or_else(|| format!("the destination {id} is not held"))?;
        if !slot.state.may_move_to(ConnectionState::Live) {
            return Err(format!(
                "the destination {id} cannot go live while it is {}",
                slot.state.label()
            ));
        }
        slot.state = ConnectionState::Live;
        slot.was_live = true;
        slot.last_error = None;
        self.reconnect.reset(id);
        Ok(())
    }

    /// A destination refused the connection.
    pub fn connection_failed(&mut self, id: &str, reason: &str) -> R<()> {
        let reason = self.redactor().redact(reason);
        let exhausted = self.reconnect.is_exhausted(id);
        let slot = self
            .slots
            .iter_mut()
            .find(|s| s.target.id == id)
            .ok_or_else(|| format!("the destination {id} is not held"))?;
        let next = if exhausted {
            ConnectionState::Failed
        } else {
            ConnectionState::Reconnecting
        };
        if !slot.state.may_move_to(next) {
            return Err(format!(
                "the destination {id} cannot go {} while it is {}",
                next.label(),
                slot.state.label()
            ));
        }
        slot.state = next;
        slot.last_error = Some(reason);
        Ok(())
    }

    /// A destination lost its connection and is waiting to be tried again.
    pub fn connection_lost(&mut self, id: &str, now_ms: u64) -> R<()> {
        {
            let slot = self
                .slots
                .iter_mut()
                .find(|s| s.target.id == id)
                .ok_or_else(|| format!("the destination {id} is not held"))?;
            if !slot.state.may_move_to(ConnectionState::Reconnecting) {
                return Err(format!(
                    "the destination {id} cannot be retried while it is {}",
                    slot.state.label()
                ));
            }
            slot.state = ConnectionState::Reconnecting;
        }
        self.reconnect.begin(id, now_ms)?;
        Ok(())
    }

    /// Close the connection to a destination.
    pub fn stop(&mut self, id: &str) -> R<()> {
        let slot = self
            .slots
            .iter_mut()
            .find(|s| s.target.id == id)
            .ok_or_else(|| format!("the destination {id} is not held"))?;
        if !slot.state.may_move_to(ConnectionState::Stopping) {
            return Err(format!(
                "the destination {id} cannot be stopped while it is {}",
                slot.state.label()
            ));
        }
        slot.state = ConnectionState::Stopping;
        Ok(())
    }

    /// The time has passed: finish the stops and start the retries whose
    /// wait is over. What happened is returned.
    pub fn tick(&mut self, now_ms: u64) -> Vec<FanOutEvent> {
        let mut events = Vec::new();

        for slot in &mut self.slots {
            if slot.state == ConnectionState::Stopping {
                slot.state = ConnectionState::Disconnected;
                events.push(FanOutEvent::Stopped {
                    target: slot.target.id.clone(),
                });
            }
        }

        let waiting: Vec<String> = self
            .slots
            .iter()
            .filter(|s| s.state == ConnectionState::Reconnecting)
            .map(|s| s.target.id.clone())
            .collect();

        for id in waiting {
            // A destination that is waiting without a plan of its own gets
            // one now, so a connection that failed on its first try is tried
            // again like any other.
            if !self.reconnect.is_scheduled(&id) {
                if let Err(reason) = self.reconnect.begin(&id, now_ms) {
                    if let Some(slot) = self.slots.iter_mut().find(|s| s.target.id == id) {
                        slot.state = ConnectionState::Failed;
                        slot.last_error = Some(reason.clone());
                    }
                    events.push(FanOutEvent::Failed {
                        target: id,
                        error: reason,
                    });
                }
                continue;
            }
            match self.reconnect.poll(&id, now_ms) {
                Ok(ReconnectPoll::Waiting) => {}
                Ok(ReconnectPoll::Due(plan)) => {
                    if let Some(slot) = self.slots.iter_mut().find(|s| s.target.id == id) {
                        slot.state = ConnectionState::Connecting;
                        slot.attempt = plan.attempt;
                    }
                    events.push(FanOutEvent::ConnectAttempt {
                        target: id,
                        attempt: plan.attempt,
                    });
                }
                Ok(ReconnectPoll::GivenUp { attempts }) => {
                    let reason =
                        format!("the destination {id} was given up on after {attempts} tries");
                    if let Some(slot) = self.slots.iter_mut().find(|s| s.target.id == id) {
                        slot.state = ConnectionState::Failed;
                        slot.last_error = Some(reason.clone());
                    }
                    events.push(FanOutEvent::Failed {
                        target: id,
                        error: reason,
                    });
                }
                Err(reason) => {
                    if let Some(slot) = self.slots.iter_mut().find(|s| s.target.id == id) {
                        slot.state = ConnectionState::Failed;
                        slot.last_error = Some(reason.clone());
                    }
                    events.push(FanOutEvent::Failed {
                        target: id,
                        error: reason,
                    });
                }
            }
        }

        events
    }

    /// Hand a picture to every destination that is taking pictures.
    ///
    /// Independent live destinations are dispatched concurrently across a
    /// bounded multicore worker scope sized to the usable CPU core count so a
    /// congested or slow sink never stalls healthy outputs, while assembling
    /// the returned report in deterministic destination order. When a
    /// destination carries a failover/reconnect connector (installed via
    /// [`FanOutManager::set_failover`]), a mid-stream send error automatically
    /// runs [`crate::simulcast_failover::decide`], switches to backup or
    /// reconnects, and retries the picture without stopping other outputs.
    pub fn publish(&mut self, frame: &Frame) -> FanOutReport {
        self.publish_inner(
            frame,
            now_ms(),
            None::<&fn(&TargetSlot, FailoverEndpoint) -> R<(StreamTarget, Box<dyn FrameSink>)>>,
        )
    }

    /// Hand a picture to every live destination while using `recover` to
    /// reconnect or fail over any established destination that hits a send
    /// error mid-stream.
    pub fn publish_with_failover<F>(
        &mut self,
        frame: &Frame,
        at_ms: u64,
        recover: &F,
    ) -> FanOutReport
    where
        F: Fn(&TargetSlot, FailoverEndpoint) -> R<(StreamTarget, Box<dyn FrameSink>)> + Sync,
    {
        self.publish_inner(frame, at_ms, Some(recover))
    }

    fn publish_inner<F>(&mut self, frame: &Frame, at_ms: u64, recover: Option<&F>) -> FanOutReport
    where
        F: Fn(&TargetSlot, FailoverEndpoint) -> R<(StreamTarget, Box<dyn FrameSink>)> + Sync,
    {
        let mut report = FanOutReport {
            sequence: frame.sequence,
            delivered: 0,
            wire_bytes: 0,
            refused: Vec::new(),
        };
        let redactor = self.redactor();
        let active_count = self
            .slots
            .iter()
            .filter(|slot| {
                slot.state.is_live()
                    || (slot.state == ConnectionState::Reconnecting
                        && slot.was_live
                        && (slot.recovery_connector.is_some() || recover.is_some()))
            })
            .count();
        if active_count == 0 {
            return report;
        }
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        if active_count == 1 || cores <= 1 {
            for slot in &mut self.slots {
                let can_recover = slot.recovery_connector.is_some() || recover.is_some();
                let eligible = slot.state.is_live()
                    || (slot.state == ConnectionState::Reconnecting
                        && slot.was_live
                        && can_recover);
                if !eligible {
                    continue;
                }
                match publish_slot(slot, frame, at_ms, &redactor, recover) {
                    Ok(wire) => {
                        report.wire_bytes += wire;
                        report.delivered += 1;
                    }
                    Err(refusal) => report.refused.push(refusal),
                }
            }
            return report;
        }

        let worker_count = cores.min(active_count);
        let work_queue: std::sync::Mutex<VecDeque<(usize, &mut TargetSlot)>> =
            std::sync::Mutex::new(
                self.slots
                    .iter_mut()
                    .enumerate()
                    .filter(|(_, slot)| {
                        slot.state.is_live()
                            || (slot.state == ConnectionState::Reconnecting
                                && slot.was_live
                                && (slot.recovery_connector.is_some() || recover.is_some()))
                    })
                    .collect(),
            );
        let outcomes: std::sync::Mutex<Vec<(usize, Result<u64, (String, String)>)>> =
            std::sync::Mutex::new(Vec::with_capacity(active_count));

        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| loop {
                    let next = {
                        let mut guard = work_queue.lock().unwrap_or_else(|e| e.into_inner());
                        guard.pop_front()
                    };
                    let Some((idx, slot)) = next else {
                        break;
                    };
                    let outcome = publish_slot(slot, frame, at_ms, &redactor, recover);
                    let mut out = outcomes.lock().unwrap_or_else(|e| e.into_inner());
                    out.push((idx, outcome));
                });
            }
        });

        let mut ordered = outcomes.into_inner().unwrap_or_else(|e| e.into_inner());
        ordered.sort_by_key(|(idx, _)| *idx);
        for (_, outcome) in ordered {
            match outcome {
                Ok(wire) => {
                    report.delivered += 1;
                    report.wire_bytes += wire;
                }
                Err(refusal) => report.refused.push(refusal),
            }
        }
        report
    }
}

fn publish_slot<F>(
    slot: &mut TargetSlot,
    frame: &Frame,
    at_ms: u64,
    redactor: &SecretRedactor,
    external_recover: Option<&F>,
) -> Result<u64, (String, String)>
where
    F: Fn(&TargetSlot, FailoverEndpoint) -> R<(StreamTarget, Box<dyn FrameSink>)> + Sync,
{
    let has_recovery = slot.recovery_connector.is_some() || external_recover.is_some();

    // If this established destination was waiting in Reconnecting after an
    // earlier mid-stream send failure, attempt recovery/failover now.
    if slot.state == ConnectionState::Reconnecting && slot.was_live && has_recovery {
        return recover_and_submit_slot(
            slot,
            frame,
            at_ms,
            redactor,
            external_recover,
            "the destination lost its connection mid-stream",
        );
    }

    match slot.sink.submit(frame) {
        Ok(()) => {
            slot.frames_sent += 1;
            slot.bytes_sent += slot.sink.picture_bytes(frame) as u64;
            let wire = slot.sink.wire_bytes().unwrap_or(0) as u64;
            slot.wire_bytes += wire;
            Ok(wire)
        }
        Err(reason) => {
            let clean = redactor.redact(&reason);
            slot.last_error = Some(clean.clone());
            if has_recovery {
                recover_and_submit_slot(slot, frame, at_ms, redactor, external_recover, &clean)
            } else {
                Err((slot.target.id.clone(), clean))
            }
        }
    }
}

fn recover_and_submit_slot<F>(
    slot: &mut TargetSlot,
    frame: &Frame,
    at_ms: u64,
    redactor: &SecretRedactor,
    external_recover: Option<&F>,
    initial_reason: &str,
) -> Result<u64, (String, String)>
where
    F: Fn(&TargetSlot, FailoverEndpoint) -> R<(StreamTarget, Box<dyn FrameSink>)> + Sync,
{
    slot.state = ConnectionState::Reconnecting;
    slot.attempt = slot.attempt.saturating_add(1);

    let failed_endpoint = slot.active_endpoint;
    let decision = match failed_endpoint {
        FailoverEndpoint::Primary => decide(
            slot.has_backup,
            &mut slot.failover,
            &slot.failover_policy,
            Some(false),
            None,
            at_ms,
            None,
        ),
        FailoverEndpoint::Backup => decide(
            slot.has_backup,
            &mut slot.failover,
            &slot.failover_policy,
            None,
            Some(false),
            at_ms,
            None,
        ),
    };
    if let Some(event) = decision.event {
        slot.failover_events.push(event);
    }

    let next_endpoint = match failed_endpoint {
        FailoverEndpoint::Primary => decision.endpoint,
        FailoverEndpoint::Backup => FailoverEndpoint::Backup,
    };

    let try_connect =
        |slot: &mut TargetSlot, ep: FailoverEndpoint| -> R<(StreamTarget, Box<dyn FrameSink>)> {
            if let Some(mut connector) = slot.recovery_connector.take() {
                let res = connector(ep);
                slot.recovery_connector = Some(connector);
                res
            } else if let Some(recover) = external_recover {
                recover(slot, ep)
            } else {
                Err("no failover connector available".into())
            }
        };

    let mut chosen_endpoint = next_endpoint;
    let mut connected = try_connect(slot, chosen_endpoint);

    // If the backup itself broke mid-stream and refused reconnect, try the
    // primary endpoint as a last resort so the program stays on air.
    if connected.is_err() && failed_endpoint == FailoverEndpoint::Backup {
        if let Ok(primary_pair) = try_connect(slot, FailoverEndpoint::Primary) {
            let reason =
                "the backup endpoint broke mid-stream; the primary endpoint carried the stream"
                    .to_string();
            slot.failover.active = FailoverEndpoint::Primary;
            slot.failover.primary_failures = 0;
            slot.failover.failbacks = slot.failover.failbacks.saturating_add(1);
            slot.failover.last_reason = reason.clone();
            slot.failover.switched_at_ms = at_ms;
            slot.failover_events
                .push(FailoverEvent::FailedBack { reason });
            chosen_endpoint = FailoverEndpoint::Primary;
            connected = Ok(primary_pair);
        }
    }

    match connected {
        Ok((new_target, new_sink)) => {
            slot.target = new_target;
            slot.sink = new_sink;
            slot.active_endpoint = chosen_endpoint;
            slot.state = ConnectionState::Live;
            slot.was_live = true;
            slot.last_error = None;
            if chosen_endpoint == FailoverEndpoint::Primary {
                slot.failover.primary_failures = 0;
            }
            match slot.sink.submit(frame) {
                Ok(()) => {
                    slot.frames_sent += 1;
                    slot.bytes_sent += slot.sink.picture_bytes(frame) as u64;
                    let wire = slot.sink.wire_bytes().unwrap_or(0) as u64;
                    slot.wire_bytes += wire;
                    Ok(wire)
                }
                Err(retry_err) => {
                    let clean = redactor.redact(&retry_err);
                    slot.state = ConnectionState::Reconnecting;
                    slot.last_error = Some(clean.clone());
                    Err((slot.target.id.clone(), clean))
                }
            }
        }
        Err(conn_err) => {
            let clean_conn = redactor.redact(&conn_err);
            let combined = format!(
                "{initial_reason}; recovery to {} failed: {clean_conn}",
                chosen_endpoint.label()
            );
            slot.state = ConnectionState::Reconnecting;
            slot.last_error = Some(combined.clone());
            Err((slot.target.id.clone(), combined))
        }
    }
}

// ---------------------------------------------------------------------------
// The bitrate ladder and the congestion controller
// ---------------------------------------------------------------------------

/// The rungs of the bitrate ladder, from the lowest to the highest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitrateLadder {
    rungs: Vec<u32>,
}

impl BitrateLadder {
    /// A ladder of the given rungs. The rungs are put in order and no rate
    /// may be repeated.
    pub fn new(rungs: Vec<u32>) -> R<Self> {
        if rungs.is_empty() {
            return Err("the bitrate ladder needs at least one rung".into());
        }
        if rungs.contains(&0) {
            return Err("every rung of the bitrate ladder must be larger than zero".into());
        }
        let mut sorted = rungs.clone();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.len() != rungs.len() {
            return Err("the bitrate ladder must not repeat a rate".into());
        }
        Ok(Self { rungs: sorted })
    }

    /// How many rungs the ladder holds.
    pub fn len(&self) -> usize {
        self.rungs.len()
    }

    /// Whether the ladder holds no rung.
    pub fn is_empty(&self) -> bool {
        self.rungs.is_empty()
    }

    /// Every rung, from the lowest to the highest.
    pub fn rungs(&self) -> &[u32] {
        &self.rungs
    }

    /// The rate of a rung.
    pub fn rung(&self, index: usize) -> Option<u32> {
        self.rungs.get(index).copied()
    }

    /// The lowest rate of the ladder.
    pub fn lowest(&self) -> u32 {
        self.rungs[0]
    }

    /// The highest rate of the ladder.
    pub fn highest(&self) -> u32 {
        self.rungs[self.rungs.len() - 1]
    }

    /// The rung that carries a rate.
    pub fn index_of(&self, kbps: u32) -> Option<usize> {
        self.rungs.iter().position(|r| *r == kbps)
    }
}

/// What the network looks like at one moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NetworkSample {
    /// The round trip time, in milliseconds.
    pub rtt_ms: u32,
    /// The share of packets that were lost, as a percentage.
    pub packet_loss_percent: f64,
    /// The share of the send buffer that is held, as a percentage.
    pub send_buffer_percent: f64,
    /// The rate the link says it can carry, in kbps.
    pub available_bitrate_kbps: u32,
}

/// The levels at which the network is read as congested or as clear.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CongestionLevels {
    /// The round trip time, in milliseconds.
    pub rtt_ms: u32,
    /// The share of packets that are lost, as a percentage.
    pub packet_loss_percent: f64,
    /// The share of the send buffer that is held, as a percentage.
    pub send_buffer_percent: f64,
}

impl CongestionLevels {
    /// The levels themselves.
    pub fn new(rtt_ms: u32, packet_loss_percent: f64, send_buffer_percent: f64) -> Self {
        Self {
            rtt_ms,
            packet_loss_percent,
            send_buffer_percent,
        }
    }

    /// Whether the sample reads as at or above these levels.
    pub fn is_reached_by(&self, sample: &NetworkSample) -> bool {
        sample.rtt_ms >= self.rtt_ms
            || sample.packet_loss_percent >= self.packet_loss_percent
            || sample.send_buffer_percent >= self.send_buffer_percent
    }

    /// Whether the sample reads as below these levels.
    pub fn is_below(&self, sample: &NetworkSample) -> bool {
        sample.rtt_ms < self.rtt_ms
            && sample.packet_loss_percent < self.packet_loss_percent
            && sample.send_buffer_percent < self.send_buffer_percent
    }
}

/// The levels the controller reads the network by, and how it moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CongestionPolicy {
    /// The levels at which the network counts as congested.
    pub congested: CongestionLevels,
    /// The levels at which the network counts as clear.
    pub clear: CongestionLevels,
    /// How many rungs the rate moves in one step.
    pub rungs_per_step: u32,
    /// How many clear samples are needed before the rate steps back up.
    pub clear_samples_before_step_up: u32,
}

impl CongestionPolicy {
    /// The policy, checked against the order the levels must hold.
    pub fn new(
        congested: CongestionLevels,
        clear: CongestionLevels,
        rungs_per_step: u32,
        clear_samples_before_step_up: u32,
    ) -> R<Self> {
        if rungs_per_step == 0 {
            return Err("the controller must move at least one rung in a step".into());
        }
        if clear_samples_before_step_up == 0 {
            return Err(
                "the controller must read at least one clear sample before it steps back up".into(),
            );
        }
        for (label, value) in [
            ("congested packet loss", congested.packet_loss_percent),
            ("congested send buffer", congested.send_buffer_percent),
            ("clear packet loss", clear.packet_loss_percent),
            ("clear send buffer", clear.send_buffer_percent),
        ] {
            if !value.is_finite() || !(0.0..=100.0).contains(&value) {
                return Err(format!(
                    "the {label} percentage must be a finite number between 0 and 100"
                ));
            }
        }
        if clear.rtt_ms > congested.rtt_ms
            || clear.packet_loss_percent > congested.packet_loss_percent
            || clear.send_buffer_percent > congested.send_buffer_percent
        {
            return Err("the clear levels must not be above the congested levels".into());
        }
        Ok(Self {
            congested,
            clear,
            rungs_per_step,
            clear_samples_before_step_up,
        })
    }
}

/// What the controller did with a sample of the network.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateDecision {
    /// The rate did not move.
    Unchanged,
    /// The rate moved down the ladder.
    SteppedDown {
        /// The rate it left.
        from_kbps: u32,
        /// The rate it took.
        to_kbps: u32,
    },
    /// The rate moved up the ladder.
    SteppedUp {
        /// The rate it left.
        from_kbps: u32,
        /// The rate it took.
        to_kbps: u32,
    },
}

/// The controller that walks the ladder down when the network is congested
/// and back up when it clears.
#[derive(Clone, Debug)]
pub struct DynamicBitrateController {
    ladder: BitrateLadder,
    policy: CongestionPolicy,
    current: usize,
    clear_run: u32,
}

impl DynamicBitrateController {
    /// A controller that starts at the given rung.
    pub fn new(ladder: BitrateLadder, policy: CongestionPolicy, start_rung: usize) -> R<Self> {
        if start_rung >= ladder.len() {
            return Err("the controller must start at a rung the ladder holds".into());
        }
        Ok(Self {
            ladder,
            policy,
            current: start_rung,
            clear_run: 0,
        })
    }

    /// The ladder the controller walks.
    pub fn ladder(&self) -> &BitrateLadder {
        &self.ladder
    }

    /// The rung the controller holds.
    pub fn current_rung(&self) -> usize {
        self.current
    }

    /// The rate the controller holds, in kbps.
    pub fn current_kbps(&self) -> u32 {
        self.ladder.rung(self.current).unwrap_or(0)
    }

    /// Read one sample of the network and move the rate if it should move.
    pub fn on_sample(&mut self, sample: &NetworkSample) -> RateDecision {
        let step = self.policy.rungs_per_step.max(1) as usize;

        if self.policy.congested.is_reached_by(sample) {
            self.clear_run = 0;
            let next = self.current.saturating_sub(step);
            if next == self.current {
                return RateDecision::Unchanged;
            }
            let from_kbps = self.current_kbps();
            self.current = next;
            return RateDecision::SteppedDown {
                from_kbps,
                to_kbps: self.current_kbps(),
            };
        }

        if self.policy.clear.is_below(sample) {
            self.clear_run += 1;
            if self.clear_run < self.policy.clear_samples_before_step_up {
                return RateDecision::Unchanged;
            }
            let next = (self.current + step).min(self.ladder.len() - 1);
            if next == self.current {
                return RateDecision::Unchanged;
            }
            let from_kbps = self.current_kbps();
            self.current = next;
            self.clear_run = 0;
            return RateDecision::SteppedUp {
                from_kbps,
                to_kbps: self.current_kbps(),
            };
        }

        RateDecision::Unchanged
    }

    /// Write the rate the controller holds into a destination's settings.
    pub fn apply(&self, settings: &mut TargetSettings) {
        settings.bitrate_kbps = self.current_kbps();
    }
}

// ---------------------------------------------------------------------------
// The recovery
// ---------------------------------------------------------------------------

/// The wait before every try, and how many tries a destination gets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReconnectPolicy {
    /// How many tries a destination gets before it is given up on. None
    /// means the destination is never given up on.
    pub max_attempts: Option<u32>,
    /// The wait before the first try.
    pub initial_delay_ms: u64,
    /// The factor the wait grows by after every try.
    pub growth: f64,
    /// The longest the wait may become. None lets the wait grow without a
    /// cap.
    pub max_delay_ms: Option<u64>,
    /// How far the wait may be spread by the jitter, as a share of the wait.
    pub jitter_ratio: f64,
}

impl ReconnectPolicy {
    /// The policy, checked against the order its numbers must hold.
    pub fn new(
        max_attempts: Option<u32>,
        initial_delay_ms: u64,
        growth: f64,
        max_delay_ms: Option<u64>,
        jitter_ratio: f64,
    ) -> R<Self> {
        if initial_delay_ms == 0 {
            return Err("the wait before the first try must be larger than zero".into());
        }
        if !growth.is_finite() || growth <= 1.0 {
            return Err("the wait must grow by a finite factor larger than one".into());
        }
        if !jitter_ratio.is_finite() || !(0.0..=1.0).contains(&jitter_ratio) {
            return Err("the jitter must be a share of the wait between zero and one".into());
        }
        if let Some(max) = max_delay_ms {
            if max < initial_delay_ms {
                return Err("the longest wait must not be shorter than the first wait".into());
            }
        }
        if let Some(0) = max_attempts {
            return Err("the destination must be given at least one try".into());
        }
        Ok(Self {
            max_attempts,
            initial_delay_ms,
            growth,
            max_delay_ms,
            jitter_ratio,
        })
    }

    /// The wait before a try, after the given number of tries have already
    /// been made. The jitter spreads the wait inside the share the policy
    /// allows.
    pub fn delay_for(&self, attempts_made: u32, jitter_unit: f64) -> u64 {
        let raw = self.initial_delay_ms as f64 * self.growth.powi(attempts_made.min(1024) as i32);
        let finite = if raw.is_finite() {
            raw.min(u64::MAX as f64)
        } else {
            u64::MAX as f64
        };
        let base = match self.max_delay_ms {
            Some(max) => finite.min(max as f64),
            None => finite,
        };
        let unit = if jitter_unit.is_finite() {
            jitter_unit.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let spread = (base * self.jitter_ratio * unit).max(0.0);
        (base - spread).round().max(0.0) as u64
    }
}

/// A try that is scheduled, or that has come due.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReconnectPlan {
    /// Which try this is, counted from one.
    pub attempt: u32,
    /// The wait before the try.
    pub delay_ms: u64,
    /// The time the try happens.
    pub at_ms: u64,
}

/// What the recovery controller says about a destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReconnectPoll {
    /// The wait has not passed yet.
    Waiting,
    /// A try has come due.
    Due(ReconnectPlan),
    /// The destination has used up its tries.
    GivenUp {
        /// How many tries it made.
        attempts: u32,
    },
}

/// The controller that waits before a dropped connection is tried again.
///
/// The jitter is drawn from a generator the caller seeds, so the same seed
/// and the same sequence of calls always give the same waits.
#[derive(Clone, Debug)]
pub struct ReconnectController {
    policy: ReconnectPolicy,
    jitter: Jitter,
    states: BTreeMap<String, ReconnectState>,
}

#[derive(Clone, Copy, Debug)]
struct ReconnectState {
    attempt: u32,
    delay_ms: u64,
    at_ms: u64,
}

impl ReconnectController {
    /// A controller with the given policy and the given seed.
    pub fn new(policy: ReconnectPolicy, seed: u64) -> Self {
        Self {
            policy,
            jitter: Jitter::new(seed),
            states: BTreeMap::new(),
        }
    }

    /// The policy the controller works by.
    pub fn policy(&self) -> &ReconnectPolicy {
        &self.policy
    }

    /// How many tries a destination has made.
    pub fn attempts_made(&self, id: &str) -> u32 {
        self.states.get(id).map(|s| s.attempt).unwrap_or(0)
    }

    /// Whether a wait is already scheduled for a destination.
    pub fn is_scheduled(&self, id: &str) -> bool {
        self.states.contains_key(id)
    }

    /// Whether the destination has used up its tries.
    pub fn is_exhausted(&self, id: &str) -> bool {
        match self.policy.max_attempts {
            Some(max) => self.attempts_made(id) >= max,
            None => false,
        }
    }

    /// Forget everything about a destination, so a connection that came back
    /// starts its next loss from the first wait.
    pub fn reset(&mut self, id: &str) {
        self.states.remove(id);
    }

    /// Schedule the first try of a destination.
    pub fn begin(&mut self, id: &str, now_ms: u64) -> R<ReconnectPlan> {
        if self.states.contains_key(id) {
            return Err(format!(
                "the destination {id} is already waiting to be retried"
            ));
        }
        let unit = self.jitter.next_unit();
        let delay_ms = self.policy.delay_for(0, unit);
        let plan = ReconnectPlan {
            attempt: 1,
            delay_ms,
            at_ms: now_ms.saturating_add(delay_ms),
        };
        self.states.insert(
            id.to_string(),
            ReconnectState {
                attempt: 0,
                delay_ms,
                at_ms: plan.at_ms,
            },
        );
        Ok(plan)
    }

    /// Read the state of a destination at the given time.
    pub fn poll(&mut self, id: &str, now_ms: u64) -> R<ReconnectPoll> {
        let state = self
            .states
            .get(id)
            .copied()
            .ok_or_else(|| format!("the destination {id} is not waiting to be retried"))?;
        if now_ms < state.at_ms {
            return Ok(ReconnectPoll::Waiting);
        }

        // The destination has used up its tries and is not tried again. The
        // state is kept, so the tries it made are still counted.
        if let Some(max) = self.policy.max_attempts {
            if state.attempt >= max {
                return Ok(ReconnectPoll::GivenUp {
                    attempts: state.attempt,
                });
            }
        }

        let attempt = state.attempt + 1;
        let plan = ReconnectPlan {
            attempt,
            delay_ms: state.delay_ms,
            at_ms: state.at_ms,
        };

        let unit = self.jitter.next_unit();
        let delay_ms = self.policy.delay_for(attempt, unit);
        self.states.insert(
            id.to_string(),
            ReconnectState {
                attempt,
                delay_ms,
                at_ms: now_ms.saturating_add(delay_ms),
            },
        );

        Ok(ReconnectPoll::Due(plan))
    }
}

/// A small deterministic generator, so the spread of a wait does not depend
/// on the clock or on a system generator.
#[derive(Clone, Copy, Debug)]
struct Jitter {
    state: u64,
}

impl Jitter {
    fn new(seed: u64) -> Self {
        let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
        if state == 0 {
            state = 0x2545_f491_4f6c_dd1d;
        }
        Self { state }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// A number in the half-open range zero to one.
    fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

// ---------------------------------------------------------------------------
// The recording
// ---------------------------------------------------------------------------

/// When a recording is split and a new file is started.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitTrigger {
    /// The file is split when it has run for this many seconds.
    Duration {
        /// The length of a file.
        seconds: u64,
    },
    /// The file is split when it has grown to this many bytes.
    Size {
        /// The size of a file.
        bytes: u64,
    },
    /// The file is split when the operator asks for it.
    Manual,
}

impl SplitTrigger {
    /// The name the trigger is stored under.
    pub fn id(self) -> &'static str {
        match self {
            Self::Duration { .. } => "duration",
            Self::Size { .. } => "size",
            Self::Manual => "manual",
        }
    }

    /// The name the trigger is shown under.
    pub fn label(self) -> &'static str {
        match self {
            Self::Duration { .. } => "By duration",
            Self::Size { .. } => "By size",
            Self::Manual => "Manual",
        }
    }
}

/// The values a file name is rendered with.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TemplateContext {
    /// The day the file was started on.
    pub date: String,
    /// The time the file was started at.
    pub time: String,
    /// The scene that was live.
    pub scene: String,
    /// The profile the recording was made for.
    pub profile: String,
    /// The title of the program.
    pub title: String,
    /// The extension the file is written with.
    pub extension: String,
}

/// The name of a recording file, rendered from a template.
///
/// The template holds a token for the day, the time, the scene, the profile
/// and the title, and nothing else: there is no token for the person using
/// the machine or for the machine itself, so a name can never carry them. A
/// token the template does not know is refused, and so is a value that
/// carries a path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileNameTemplate {
    template: String,
}

/// The characters a value may not carry, because they would put a path, a
/// home directory or a shell expansion into the name.
fn carries_a_path(value: &str) -> bool {
    value.contains("..")
        || value.trim() == "."
        || value
            .chars()
            .any(|c| c == '/' || c == '\\' || c == '~' || c == '$' || c == ':' || c == '\u{0}')
}

/// The value with the control characters taken out and the ends trimmed.
fn clean_value(value: &str) -> String {
    value
        .chars()
        .filter(|c| !c.is_control())
        .collect::<String>()
        .trim()
        .to_string()
}

/// The value as it is written into a name: letters, digits and the marks a
/// file name may hold.
fn name_value(value: &str, fallback: &str) -> String {
    let cleaned = clean_value(value);
    let mut out = String::with_capacity(cleaned.len());
    for c in cleaned.chars() {
        if c.is_alphanumeric() || c == '-' || c == '_' || c == '.' {
            out.push(c);
        } else {
            out.push('-');
        }
    }
    let out = out.trim_matches('.').trim().to_string();
    if out.is_empty() {
        fallback.to_string()
    } else {
        out
    }
}

/// The value as it is written into a name, refused when it carries a path.
fn name_part(value: &str, fallback: &str) -> R<String> {
    if carries_a_path(value) {
        return Err("the file name template must not carry a path".into());
    }
    Ok(name_value(value, fallback))
}

impl FileNameTemplate {
    /// Read a template, refusing a token it does not know and a part that
    /// carries a path.
    pub fn parse(template: &str) -> R<Self> {
        if template.trim().is_empty() {
            return Err("the file name template must not be empty".into());
        }
        if carries_a_path(template) {
            return Err("the file name template must not carry a path".into());
        }
        let mut rest = template;
        while let Some(start) = rest.find('{') {
            let end = rest[start..]
                .find('}')
                .map(|offset| start + offset)
                .ok_or("the file name template has a token that is never closed")?;
            let token = &rest[start + 1..end];
            if !matches!(
                token,
                "date" | "time" | "scene" | "profile" | "title" | "ext"
            ) {
                return Err(format!(
                    "the file name template does not know the token {{{token}}}"
                ));
            }
            rest = &rest[end + 1..];
        }
        if rest.contains('}') {
            return Err("the file name template has a token that is never opened".into());
        }
        Ok(Self {
            template: template.to_string(),
        })
    }

    /// The template as it was written.
    pub fn as_str(&self) -> &str {
        &self.template
    }

    /// Render the name of a file.
    pub fn render(&self, ctx: &TemplateContext) -> R<String> {
        let mut out = String::new();
        let mut rest = self.template.as_str();
        while let Some(start) = rest.find('{') {
            let end = rest[start..]
                .find('}')
                .map(|offset| start + offset)
                .ok_or("the file name template has a token that is never closed")?;
            out.push_str(&rest[..start]);
            let token = &rest[start + 1..end];
            let value = match token {
                "date" => name_part(&ctx.date, "undated")?,
                "time" => name_part(&ctx.time, "untimed")?,
                "scene" => name_part(&ctx.scene, "scene")?,
                "profile" => name_part(&ctx.profile, "profile")?,
                "title" => name_part(&ctx.title, "untitled")?,
                "ext" => {
                    let extension = ctx.extension.trim().trim_start_matches('.');
                    let lowered = extension.to_ascii_lowercase();
                    if RECORDING_EXTENSIONS.contains(&lowered.as_str()) {
                        lowered
                    } else {
                        return Err(format!(
                            "the recording file name template extension '{lowered}' must be one of MP4, MKV, MOV, FLV, MPEG-TS, WAV, FLAC or M4A"
                        ));
                    }
                }
                other => {
                    return Err(format!(
                        "the file name template does not know the token {{{other}}}"
                    ))
                }
            };
            out.push_str(&value);
            rest = &rest[end + 1..];
        }
        out.push_str(rest);
        let out = out.trim().to_string();
        if out.is_empty() {
            return Err("the file name template renders an empty name".into());
        }
        if out == "." || out == ".." || out.contains("..") {
            return Err("the file name template must not carry a path".into());
        }
        Ok(out)
    }
}

/// A file that was closed and the file that took its place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Split {
    /// The file that was closed.
    pub completed: Segment,
    /// The file that was started.
    pub started: Segment,
    /// The trigger that closed the file.
    pub trigger: SplitTrigger,
}

/// One file of a recording.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    /// The name the file is written under.
    pub name: String,
    /// The time the file was started at, in milliseconds.
    pub started_at_ms: u64,
    /// How many bytes the file holds.
    pub bytes: u64,
}

/// A recording that is split into files.
#[derive(Clone, Debug)]
pub struct RecordingSplitter {
    template: FileNameTemplate,
    triggers: Vec<SplitTrigger>,
    current: Option<Segment>,
}

impl RecordingSplitter {
    /// A splitter that writes its files with the given template and splits
    /// them when one of the given triggers fires.
    pub fn new(template: FileNameTemplate, triggers: Vec<SplitTrigger>) -> R<Self> {
        for trigger in &triggers {
            match trigger {
                SplitTrigger::Duration { seconds } if *seconds == 0 => {
                    return Err("the length of a file must be larger than zero".into())
                }
                SplitTrigger::Size { bytes } if *bytes == 0 => {
                    return Err("the size of a file must be larger than zero".into())
                }
                _ => {}
            }
        }
        Ok(Self {
            template,
            triggers,
            current: None,
        })
    }

    /// The template the files are named with.
    pub fn template(&self) -> &FileNameTemplate {
        &self.template
    }

    /// The file that is being written.
    pub fn current(&self) -> Option<&Segment> {
        self.current.as_ref()
    }

    /// Open the first file.
    pub fn start(&mut self, ctx: &TemplateContext, now_ms: u64) -> R<Segment> {
        if self.current.is_some() {
            return Err("the recording is already writing a file".into());
        }
        let segment = Segment {
            name: self.template.render(ctx)?,
            started_at_ms: now_ms,
            bytes: 0,
        };
        self.current = Some(segment.clone());
        Ok(segment)
    }

    /// Record what was written and the time that passed, and split the file
    /// when one of the triggers fires.
    pub fn record(&mut self, bytes: u64, now_ms: u64, ctx: &TemplateContext) -> R<Option<Split>> {
        let current = self
            .current
            .as_mut()
            .ok_or("the recording is not writing a file")?;
        current.bytes = current.bytes.saturating_add(bytes);
        let mut fired = None;
        for trigger in &self.triggers {
            let fires = match trigger {
                SplitTrigger::Duration { seconds } => {
                    let length = now_ms.saturating_sub(current.started_at_ms);
                    length >= seconds.saturating_mul(1000)
                }
                SplitTrigger::Size { bytes: limit } => current.bytes >= *limit,
                SplitTrigger::Manual => false,
            };
            if fires {
                fired = Some(*trigger);
                break;
            }
        }
        match fired {
            Some(trigger) => Ok(Some(self.roll(ctx, now_ms, trigger)?)),
            None => Ok(None),
        }
    }

    /// Split the file now, because the operator asked for it.
    pub fn split(&mut self, ctx: &TemplateContext, now_ms: u64) -> R<Split> {
        self.roll(ctx, now_ms, SplitTrigger::Manual)
    }

    fn roll(&mut self, ctx: &TemplateContext, now_ms: u64, trigger: SplitTrigger) -> R<Split> {
        if self.current.is_none() {
            return Err("the recording is not writing a file".into());
        }
        let next_name = self.template.render(ctx)?;
        let completed = self
            .current
            .take()
            .ok_or("the recording is not writing a file")?;
        let started = Segment {
            name: next_name,
            started_at_ms: now_ms,
            bytes: 0,
        };
        self.current = Some(started.clone());
        Ok(Split {
            completed,
            started,
            trigger,
        })
    }
}

/// The recording that is running and the streams that run beside it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordingState {
    /// The name of the file that is being written.
    pub name: String,
    /// How many bytes the file holds.
    pub bytes: u64,
    /// Whether the recording can still be moved to a new file.
    pub can_roll: bool,
}

/// What the coupling says the program must do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CouplingAction {
    /// Everything keeps running.
    Continue,
    /// The recording must be moved to a new file before it grows further.
    RollSegment,
    /// The recording must stop: the disk cannot hold it and no new file can
    /// be started.
    StopRecording,
}

/// The coupling between a recording and the streams that run beside it.
///
/// The two are independent on purpose. A destination that drops does not stop
/// the recording, and a recording that runs out of disk does not stop the
/// streams: what the disk decides is only what the recording does.
#[derive(Clone, Debug)]
pub struct CoupledOutputs {
    reserve_bytes: u64,
    headroom_bytes: u64,
    recording: Option<RecordingState>,
    live_streams: usize,
}

impl CoupledOutputs {
    /// A coupling that keeps the given free space back for the machine.
    pub fn new(reserve_bytes: u64) -> Self {
        Self {
            reserve_bytes,
            headroom_bytes: u64::MAX,
            recording: None,
            live_streams: 0,
        }
    }

    /// The free space the machine keeps back.
    pub fn reserve_bytes(&self) -> u64 {
        self.reserve_bytes
    }

    /// Say how much free space the disk holds.
    pub fn set_disk_headroom(&mut self, bytes: u64) {
        self.headroom_bytes = bytes;
    }

    /// Say how many destinations are taking pictures.
    pub fn set_live_streams(&mut self, count: usize) {
        self.live_streams = count;
    }

    /// How many destinations are taking pictures.
    pub fn live_streams(&self) -> usize {
        self.live_streams
    }

    /// Say which file the recording is writing, or that none is.
    pub fn set_recording(&mut self, recording: Option<RecordingState>) {
        self.recording = recording;
    }

    /// The recording that is running.
    pub fn recording(&self) -> Option<&RecordingState> {
        self.recording.as_ref()
    }

    /// What the program must do.
    pub fn action(&self) -> CouplingAction {
        let Some(recording) = &self.recording else {
            return CouplingAction::Continue;
        };
        if self.headroom_bytes >= self.reserve_bytes {
            return CouplingAction::Continue;
        }
        if recording.can_roll {
            CouplingAction::RollSegment
        } else {
            CouplingAction::StopRecording
        }
    }
}

// ---------------------------------------------------------------------------
// The camera
// ---------------------------------------------------------------------------

/// The state of a camera.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraState {
    /// The camera takes no pictures.
    Stopped,
    /// The camera takes pictures.
    Running,
}

/// How a camera is set up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CameraConfig {
    /// The width of the pictures, in pixels.
    pub width: u32,
    /// The height of the pictures, in pixels.
    pub height: u32,
    /// The rate the camera takes pictures at.
    pub fps: u32,
    /// How many pictures the ring holds.
    pub buffer_frames: usize,
    /// The layout the camera would rather use.
    pub preferred_format: PixelFormat,
    /// Every layout the camera can take.
    pub supported_formats: Vec<PixelFormat>,
}

impl CameraConfig {
    /// The setup, checked against the rules a picture and a ring set.
    pub fn new(
        width: u32,
        height: u32,
        fps: u32,
        buffer_frames: usize,
        preferred_format: PixelFormat,
        supported_formats: Vec<PixelFormat>,
    ) -> R<Self> {
        let config = Self {
            width,
            height,
            fps,
            buffer_frames,
            preferred_format,
            supported_formats,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> R<()> {
        let (width, height) = (self.width, self.height);
        if width == 0 || height == 0 {
            return Err("the picture size must be larger than zero".into());
        }
        if width % 2 != 0 || height % 2 != 0 {
            return Err(
                "the picture size must be even because the frame is carried on a 4:2:0 grid".into(),
            );
        }
        if self.fps == 0 {
            return Err("the frame rate must be larger than zero".into());
        }
        if self.buffer_frames == 0 {
            return Err("the ring must hold at least one picture".into());
        }
        if self.supported_formats.is_empty() {
            return Err("the camera must be able to take at least one layout".into());
        }
        if !self.supported_formats.contains(&self.preferred_format) {
            return Err("the camera cannot take the layout it would rather use".into());
        }
        self.preferred_format
            .frame_size(width, height)
            .ok_or("Camera picture exceeds address space")?;
        Ok(())
    }

    /// The milliseconds between two pictures.
    pub fn frame_interval_ms(&self) -> u64 {
        1000 / u64::from(self.fps)
    }
}

/// What happened to a picture the camera was offered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublishOutcome {
    /// Whether the picture was taken into the ring.
    pub accepted: bool,
    /// Whether an older picture was pushed out to make room.
    pub overwrote: bool,
    /// How many pictures have been dropped since the camera started.
    pub dropped_frames: u64,
}

/// A camera the program hands pictures to.
///
/// The pictures are shared, not copied: the program hands the ring the same
/// bytes it encoded, and the consumer takes those bytes with them.
#[derive(Clone, Debug)]
pub struct VirtualCamera {
    config: CameraConfig,
    state: CameraState,
    ring: VecDeque<Arc<PixelBuffer>>,
    dropped: u64,
    published: u64,
    last_at_ms: Option<u64>,
}

impl VirtualCamera {
    /// A camera with the given setup.
    pub fn new(config: CameraConfig) -> R<Self> {
        // CameraConfig has public fields. Also check callers that constructed
        // or edited a config directly before entering the ring eviction loop.
        config.validate()?;
        Ok(Self {
            config,
            state: CameraState::Stopped,
            ring: VecDeque::new(),
            dropped: 0,
            published: 0,
            last_at_ms: None,
        })
    }

    /// The setup the camera runs with.
    pub fn config(&self) -> &CameraConfig {
        &self.config
    }

    /// Whether the camera is taking pictures.
    pub fn state(&self) -> CameraState {
        self.state
    }

    /// Start the camera.
    pub fn start(&mut self) -> R<()> {
        if self.state == CameraState::Running {
            return Err("the camera is already running".into());
        }
        self.state = CameraState::Running;
        Ok(())
    }

    /// Stop the camera. The pictures the ring holds are dropped with it.
    pub fn stop(&mut self) -> R<()> {
        if self.state == CameraState::Stopped {
            return Err("the camera is not running".into());
        }
        self.state = CameraState::Stopped;
        self.ring.clear();
        self.last_at_ms = None;
        Ok(())
    }

    /// The layout both sides can carry, or None when they share none.
    pub fn negotiate(&self, offered: &[PixelFormat]) -> Option<PixelFormat> {
        if offered.contains(&self.config.preferred_format) {
            return Some(self.config.preferred_format);
        }
        self.config
            .supported_formats
            .iter()
            .find(|layout| offered.contains(layout))
            .copied()
    }

    /// How many pictures have been dropped since the camera started.
    pub fn dropped_frames(&self) -> u64 {
        self.dropped
    }

    /// How many pictures the camera has taken.
    pub fn published_frames(&self) -> u64 {
        self.published
    }

    /// How many pictures the ring holds.
    pub fn queued_frames(&self) -> usize {
        self.ring.len()
    }

    /// Hand a picture to the camera.
    ///
    /// The bytes are shared with the caller: the camera keeps a handle on the
    /// same bytes, it does not take a copy of them.
    pub fn publish(&mut self, frame: &Frame, at_ms: u64) -> R<PublishOutcome> {
        if self.state != CameraState::Running {
            return Err("the camera is not running".into());
        }
        if !self.config.supported_formats.contains(&frame.format) {
            return Err(format!(
                "the camera cannot take a picture in the {} layout",
                frame.format.label()
            ));
        }
        if frame.width != self.config.width || frame.height != self.config.height {
            return Err("the picture does not have the size the camera takes".into());
        }
        let expected = PixelFormat::frame_size(frame.format, frame.width, frame.height)
            .ok_or("the picture size cannot carry a picture")?;
        if frame.as_slice().len() != expected {
            return Err("the picture does not carry the bytes the layout needs".into());
        }

        if let Some(last) = self.last_at_ms {
            if at_ms.saturating_sub(last) < self.config.frame_interval_ms() {
                self.dropped += 1;
                return Ok(PublishOutcome {
                    accepted: false,
                    overwrote: false,
                    dropped_frames: self.dropped,
                });
            }
        }
        if self.ring.len() < self.config.buffer_frames {
            self.ring
                .try_reserve(1)
                .map_err(|_| "Camera ring allocation failed")?;
        }
        self.last_at_ms = Some(at_ms);

        let mut overwrote = false;
        while self.ring.len() >= self.config.buffer_frames {
            self.ring.pop_front();
            self.dropped += 1;
            overwrote = true;
        }
        self.ring.push_back(Arc::clone(&frame.pixels));
        self.published += 1;
        Ok(PublishOutcome {
            accepted: true,
            overwrote,
            dropped_frames: self.dropped,
        })
    }

    /// Take the newest picture out of the ring. The bytes are the ones the
    /// program published.
    pub fn take_latest(&mut self) -> Option<Arc<PixelBuffer>> {
        self.ring.pop_back()
    }
}

/// Measured receipt returned by the shared production virtual camera ring
/// whenever a frame is published from the capture recorder or streaming surface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveVcamPublishReceipt {
    pub accepted: bool,
    pub overwrote: bool,
    pub dropped_frames: u64,
    pub frames_published: u64,
    pub ring_depth: usize,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub pts_ms: u64,
    pub sink_kind: String,
    pub os_device: Option<String>,
    pub os_sink_active: bool,
    pub sink_status: String,
}

struct SharedLiveVcamState {
    camera: VirtualCamera,
    config: CameraConfig,
    recorder_clock: bool,
    memory: crate::memory_budget::BudgetLease,
    #[cfg(windows)]
    win_vcam: Option<(
        disc_os_ffi::vcam_win::WindowsVirtualCamera,
        crate::memory_budget::BudgetLease,
    )>,
    last_receipt: Option<LiveVcamPublishReceipt>,
}

#[derive(Default)]
struct CameraSlot {
    ring: Option<SharedLiveVcamState>,
    program_owners: usize,
}

fn shared_live_vcam_slot() -> &'static std::sync::Mutex<CameraSlot> {
    static SLOT: std::sync::OnceLock<std::sync::Mutex<CameraSlot>> = std::sync::OnceLock::new();
    SLOT.get_or_init(Default::default)
}

/// A continuous Studio feed takes priority over one-shot publications.
/// Keep the queued pictures, but relinquish the named device before Studio
/// opens it. The next accepted picture can reopen it after Studio exits.
pub struct ProgramCameraLease(());

impl ProgramCameraLease {
    pub fn acquire() -> Self {
        let mut slot = shared_live_vcam_slot()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        slot.program_owners += 1;
        #[cfg(windows)]
        if let Some(ring) = &mut slot.ring {
            ring.win_vcam = None;
        }
        Self(())
    }
}

impl Drop for ProgramCameraLease {
    fn drop(&mut self) {
        let mut slot = shared_live_vcam_slot()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        slot.program_owners -= 1;
        if slot.program_owners == 0 && slot.ring.as_ref().is_some_and(|s| s.recorder_clock) {
            slot.ring = None;
        }
    }
}

#[cfg(not(windows))]
fn detect_v4l2_loopback_device() -> Option<std::path::PathBuf> {
    let entries = std::fs::read_dir("/sys/class/video4linux").ok()?;
    for entry in entries.flatten() {
        let name = std::fs::read_to_string(entry.path().join("name")).unwrap_or_default();
        let lower = name.to_ascii_lowercase();
        if lower.contains("v4l2loopback") || lower.contains("virtual") || lower.contains("dummy") {
            let dev = std::path::PathBuf::from("/dev").join(entry.file_name());
            if dev.exists() {
                return Some(dev);
            }
        }
    }
    None
}

/// Publish one frame into the shared process-wide production virtual camera
/// ring using an explicit [`CameraConfig`], returning a truthful receipt or an
/// error on invalid geometry/config/publish failure.
pub fn publish_live_vcam_frame_with_config(
    config: &CameraConfig,
    at_ms: u64,
    frame_pixels: Vec<u8>,
    bgra_bytes: &[u8],
) -> R<LiveVcamPublishReceipt> {
    publish_camera_frame(config, at_ms, frame_pixels, bgra_bytes, None)
}

fn publish_camera_frame(
    config: &CameraConfig,
    at_ms: u64,
    frame_pixels: Vec<u8>,
    bgra_bytes: &[u8],
    recorder_sequence: Option<u64>,
) -> R<LiveVcamPublishReceipt> {
    let expected_bgra = (config.width as usize)
        .checked_mul(config.height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| "virtual camera BGRA dimensions overflow".to_string())?;
    if bgra_bytes.len() != expected_bgra {
        return Err(format!(
            "virtual camera BGRA buffer length {} does not match {}x{}x4 ({expected_bgra})",
            bgra_bytes.len(),
            config.width,
            config.height
        ));
    }
    if config
        .preferred_format
        .frame_size(config.width, config.height)
        != Some(frame_pixels.len())
    {
        return Err("Camera picture length does not match its configured layout".into());
    }
    let mut slot = shared_live_vcam_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let studio_owns_device = slot.program_owners != 0;
    let guard = &mut slot.ring;
    let needs_reinit = guard.as_ref().is_none_or(|st| &st.config != config);
    if needs_reinit {
        let mut cam = VirtualCamera::new(config.clone())?;
        cam.start()?;
        // Release our old named device before opening the replacement.
        // Otherwise a resize competes with this very producer.
        drop(guard.take());
        *guard = Some(SharedLiveVcamState {
            camera: cam,
            config: config.clone(),
            recorder_clock: recorder_sequence.is_some(),
            memory: crate::memory_budget::BudgetLease::empty(),
            #[cfg(windows)]
            win_vcam: None,
            last_receipt: None,
        });
    }
    let st = guard
        .as_mut()
        .ok_or_else(|| "virtual camera ring failed to initialize".to_string())?;
    // A one-shot uses wall time. A new recording starts at its own PTS.
    // Don't compare these clocks or starve the next recording indefinitely.
    if st.recorder_clock != recorder_sequence.is_some() || recorder_sequence == Some(0) {
        st.camera.last_at_ms = None;
        st.recorder_clock = recorder_sequence.is_some();
    }
    let seq = recorder_sequence.unwrap_or_else(|| st.camera.published_frames());
    let due = st
        .camera
        .last_at_ms
        .is_none_or(|last| at_ms.saturating_sub(last) >= config.frame_interval_ms());
    let retained = frame_pixels
        .len()
        .checked_mul((st.camera.queued_frames() + usize::from(due)).min(config.buffer_frames))
        .ok_or("Camera ring size overflow")?;
    st.memory
        .resize("studio.recorder_camera", retained as u64, false)?;
    let frame = Frame::new(
        seq,
        config.width,
        config.height,
        config.preferred_format,
        frame_pixels,
    );
    let outcome = st.camera.publish(&frame, at_ms)?;
    let frames_published = st.camera.published_frames();
    let ring_depth = st.camera.queued_frames();

    let (sink_kind, os_device, os_sink_active, sink_status) =
        if !outcome.accepted || studio_owns_device {
            let message = if !outcome.accepted {
                "Picture dropped before device delivery"
            } else {
                "Picture queued internally. Studio owns the camera device."
            };
            ("studio_ring".to_string(), None, false, message.to_owned())
        } else {
            #[cfg(windows)]
            {
                let publish = (|| -> R<(bool, String)> {
                    if st.win_vcam.is_none() {
                        let bytes = u64::from(config.width.max(64))
                            .checked_mul(u64::from(config.height.max(64)))
                            .and_then(|n| n.checked_mul(8))
                            .and_then(|n| n.checked_add(64))
                            .ok_or("Camera mapping size overflow")?;
                        let memory = crate::memory_budget::BudgetLease::reserve(
                            "studio.camera_mapping",
                            bytes,
                            false,
                        )?;
                        let device = disc_os_ffi::vcam_win::WindowsVirtualCamera::open(
                            config.width,
                            config.height,
                        )?;
                        st.win_vcam = Some((device, memory));
                    }
                    let (wvc, _) = st.win_vcam.as_mut().unwrap();
                    wvc.publish_bgra(config.width, config.height, config.fps, at_ms, bgra_bytes)?;
                    Ok((wvc.device_active(), wvc.status_label()))
                })();
                match publish {
                    Ok((true, label)) => (
                        "windows_virtual_camera".to_string(),
                        Some("Windows Virtual Camera".to_string()),
                        true,
                        label,
                    ),
                    Ok((false, label)) => ("studio_ring".to_string(), None, false, label),
                    Err(err) => (
                        "studio_ring".to_string(),
                        None,
                        false,
                        format!("Internal virtual camera ring active (Windows IPC: {err})"),
                    ),
                }
            }

            #[cfg(not(windows))]
        match detect_v4l2_loopback_device() {
            Some(dev_path) => match write_loopback_picture(&dev_path, config, bgra_bytes) {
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
            },
            None => (
                "studio_ring".to_string(),
                None,
                false,
                "Internal virtual camera ring active (no OS v4l2loopback kernel device present)"
                    .to_string(),
            ),
        }
        };

    let receipt = LiveVcamPublishReceipt {
        accepted: outcome.accepted,
        overwrote: outcome.overwrote,
        dropped_frames: outcome.dropped_frames,
        frames_published,
        ring_depth,
        width: config.width,
        height: config.height,
        fps: config.fps,
        pts_ms: at_ms,
        sink_kind,
        os_device,
        os_sink_active,
        sink_status,
    };
    st.last_receipt = Some(receipt.clone());
    Ok(receipt)
}

#[cfg(target_os = "linux")]
fn write_loopback_picture(path: &std::path::Path, config: &CameraConfig, bytes: &[u8]) -> R<()> {
    use std::io::Write;
    let mut device = disc_os_ffi::camera_output::open(path, config.width, config.height)?;
    if device.write(bytes).map_err(|e| e.to_string())? != bytes.len() {
        return Err("Incomplete camera picture".into());
    }
    Ok(())
}

#[cfg(not(any(windows, target_os = "linux")))]
fn write_loopback_picture(_: &std::path::Path, _: &CameraConfig, _: &[u8]) -> R<()> {
    Err("No video output driver for this platform".into())
}

#[path = "recording_camera.rs"]
mod recording_camera;
pub use recording_camera::{publish_live_recorder_vcam_frame, publish_recorder_frame};

/// Inspect the last measured publish receipt from the shared production
/// virtual camera ring, if any frame has been published.
pub fn live_recorder_vcam_last_receipt() -> Option<LiveVcamPublishReceipt> {
    shared_live_vcam_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .ring
        .as_ref()
        .and_then(|st| st.last_receipt.clone())
}

/// Reset the shared production virtual camera ring (releases buffers on demand).
pub fn reset_live_vcam_ring() {
    let mut guard = shared_live_vcam_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.ring = None;
}

// ---------------------------------------------------------------------------
// The keys
// ---------------------------------------------------------------------------

/// When a key acts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocusPolicy {
    /// The key acts whatever has the focus.
    AlwaysActive,
    /// The key acts only while the window has the focus.
    OnlyWhenFocused,
    /// The key acts only while the window does not have the focus.
    OnlyWhenUnfocused,
}

impl FocusPolicy {
    /// Every policy, in the order the program offers them.
    pub const ALL: [FocusPolicy; 3] = [
        Self::AlwaysActive,
        Self::OnlyWhenFocused,
        Self::OnlyWhenUnfocused,
    ];

    /// The name the policy is stored under.
    pub fn id(self) -> &'static str {
        match self {
            Self::AlwaysActive => "always",
            Self::OnlyWhenFocused => "focused",
            Self::OnlyWhenUnfocused => "unfocused",
        }
    }

    /// The name the policy is shown under.
    pub fn label(self) -> &'static str {
        match self {
            Self::AlwaysActive => "Always",
            Self::OnlyWhenFocused => "While focused",
            Self::OnlyWhenUnfocused => "While not focused",
        }
    }

    /// Whether the policy lets the key act in the given focus.
    pub fn allows(self, focused: bool) -> bool {
        match self {
            Self::AlwaysActive => true,
            Self::OnlyWhenFocused => focused,
            Self::OnlyWhenUnfocused => !focused,
        }
    }

    /// Whether two policies can both act at the same moment.
    pub fn overlaps(self, other: FocusPolicy) -> bool {
        matches!(
            (self, other),
            (Self::AlwaysActive, _)
                | (_, Self::AlwaysActive)
                | (Self::OnlyWhenFocused, Self::OnlyWhenFocused)
                | (Self::OnlyWhenUnfocused, Self::OnlyWhenUnfocused)
        )
    }
}

/// What a key does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotkeyAction {
    /// The scene that is shown is changed.
    ToggleScene,
    /// The source that is shown is changed.
    ToggleSource,
    /// The replay is started or stopped.
    ToggleReplay,
    /// The streaming is started or stopped.
    ToggleStream,
    /// The recording is started or stopped.
    ToggleRecord,
    /// The talk is held open while the key is held.
    PushToTalk,
    /// The mute is held on while the key is held.
    PushToMute,
}

impl HotkeyAction {
    /// Every action, in the order the program offers them.
    pub const ALL: [HotkeyAction; 7] = [
        Self::ToggleScene,
        Self::ToggleSource,
        Self::ToggleReplay,
        Self::ToggleStream,
        Self::ToggleRecord,
        Self::PushToTalk,
        Self::PushToMute,
    ];

    /// The name the action is stored under.
    pub fn id(self) -> &'static str {
        match self {
            Self::ToggleScene => "toggle-scene",
            Self::ToggleSource => "toggle-source",
            Self::ToggleReplay => "toggle-replay",
            Self::ToggleStream => "toggle-stream",
            Self::ToggleRecord => "toggle-record",
            Self::PushToTalk => "push-to-talk",
            Self::PushToMute => "push-to-mute",
        }
    }

    /// The name the action is shown under.
    pub fn label(self) -> &'static str {
        match self {
            Self::ToggleScene => "Change scene",
            Self::ToggleSource => "Change source",
            Self::ToggleReplay => "Replay",
            Self::ToggleStream => "Streaming",
            Self::ToggleRecord => "Recording",
            Self::PushToTalk => "Push to talk",
            Self::PushToMute => "Push to mute",
        }
    }

    /// Whether the action lasts while the key is held.
    pub fn is_hold(self) -> bool {
        matches!(self, Self::PushToTalk | Self::PushToMute)
    }
}

/// The modifiers a chord can name, in the order they are written.
const CHORD_MODIFIERS: [&str; 4] = ["ctrl", "alt", "shift", "cmd"];

/// The chord as it is written down, with the modifiers in a fixed order and
/// the key last.
pub fn normalize_chord(chord: &str) -> R<String> {
    let parts: Vec<String> = chord
        .split('+')
        .map(|part| part.trim().to_ascii_lowercase())
        .filter(|part| !part.is_empty())
        .collect();
    if parts.is_empty() {
        return Err("the key binding must name a key".into());
    }
    let mut modifiers: Vec<&str> = Vec::new();
    let mut key: Option<String> = None;
    for part in &parts {
        let canonical = match part.as_str() {
            "control" => "ctrl",
            "cmd" | "command" | "super" | "win" | "windows" => "cmd",
            "option" => "alt",
            other => other,
        };
        if CHORD_MODIFIERS.contains(&canonical) {
            if !modifiers.contains(&canonical) {
                modifiers.push(canonical);
            }
        } else if key.is_none() {
            key = Some(canonical.to_string());
        } else {
            return Err("the key binding must name exactly one key".into());
        }
    }
    let Some(key) = key else {
        return Err("the key binding must name a key, not only modifiers".into());
    };
    let mut ordered: Vec<&str> = CHORD_MODIFIERS
        .iter()
        .copied()
        .filter(|modifier| modifiers.contains(modifier))
        .collect();
    ordered.push(key.as_str());
    Ok(ordered.join("+"))
}

/// A key bound to an action.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotkeyBinding {
    /// The chord the key is written as.
    pub chord: String,
    /// What the key does.
    pub action: HotkeyAction,
    /// When the key acts.
    pub focus_policy: FocusPolicy,
}

impl HotkeyBinding {
    /// A binding, with the chord written the way the program writes it.
    pub fn new(chord: &str, action: HotkeyAction, focus_policy: FocusPolicy) -> R<Self> {
        Ok(Self {
            chord: normalize_chord(chord)?,
            action,
            focus_policy,
        })
    }
}

/// Two bindings that cannot both act.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotkeyConflict {
    /// The chord both bindings name.
    pub chord: String,
    /// The action that was bound first.
    pub first: HotkeyAction,
    /// The action that clashes with it.
    pub second: HotkeyAction,
}

/// When a key acted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchPhase {
    /// The key went down.
    Pressed,
    /// The key came up.
    Released,
}

/// What a key did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dispatch {
    /// The chord the key was written as.
    pub chord: String,
    /// What the key does.
    pub action: HotkeyAction,
    /// Whether the key went down or came up.
    pub phase: DispatchPhase,
    /// Whether the window had the focus when the key acted.
    pub focused: bool,
}

/// What the talk and the mute are doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioState {
    /// Whether the talk key is held.
    pub talking: bool,
    /// Whether the mute key is held.
    pub muted: bool,
}

impl AudioState {
    /// Whether the sound is carried while both keys are held. The mute wins
    /// over the talk.
    pub fn can_talk(&self) -> bool {
        self.talking && !self.muted
    }
}

/// The engine that decides which key acts.
#[derive(Clone, Debug, Default)]
pub struct HotkeyEngine {
    bindings: Vec<HotkeyBinding>,
    focused: bool,
    held: BTreeMap<String, HotkeyAction>,
}

impl HotkeyEngine {
    /// An engine with no binding.
    pub fn new() -> Self {
        Self {
            bindings: Vec::new(),
            focused: false,
            held: BTreeMap::new(),
        }
    }

    /// Bind a key. The conflicts the binding has with the bindings already
    /// held are returned; an empty list means the key is free.
    pub fn bind(&mut self, binding: HotkeyBinding) -> Vec<HotkeyConflict> {
        let conflicts = self.conflicts_with(&binding);
        self.bindings.push(binding);
        conflicts
    }

    /// Every binding the engine holds.
    pub fn bindings(&self) -> &[HotkeyBinding] {
        &self.bindings
    }

    /// Every conflict among the bindings the engine holds.
    pub fn conflicts(&self) -> Vec<HotkeyConflict> {
        let mut out = Vec::new();
        for (index, binding) in self.bindings.iter().enumerate() {
            for other in &self.bindings[index + 1..] {
                if let Some(conflict) = conflict_between(binding, other) {
                    out.push(conflict);
                }
            }
        }
        out
    }

    fn conflicts_with(&self, binding: &HotkeyBinding) -> Vec<HotkeyConflict> {
        self.bindings
            .iter()
            .filter_map(|held| conflict_between(held, binding))
            .collect()
    }

    /// Say which window has the focus.
    pub fn set_focused(&mut self, focused: bool) {
        self.focused = focused;
    }

    /// Whether a window has the focus.
    pub fn is_focused(&self) -> bool {
        self.focused
    }

    /// Whether the chord is bound to more than one action that could act at
    /// the same moment.
    pub fn is_ambiguous(&self, chord: &str) -> bool {
        let Ok(chord) = normalize_chord(chord) else {
            return false;
        };
        let bound: Vec<&HotkeyBinding> =
            self.bindings.iter().filter(|b| b.chord == chord).collect();
        for (index, first) in bound.iter().enumerate() {
            for second in &bound[index + 1..] {
                if first.action != second.action && first.focus_policy.overlaps(second.focus_policy)
                {
                    return true;
                }
            }
        }
        false
    }

    /// A key went down. What it did is returned, or None when the key is not
    /// bound, when the focus does not let it act, or when the chord is
    /// ambiguous.
    pub fn press(&mut self, chord: &str) -> Option<Dispatch> {
        let chord = normalize_chord(chord).ok()?;
        if self.is_ambiguous(&chord) {
            return None;
        }
        let action = self.binding_for(&chord)?.action;
        if action.is_hold() {
            self.held.insert(chord.clone(), action);
        }
        Some(Dispatch {
            chord,
            action,
            phase: DispatchPhase::Pressed,
            focused: self.focused,
        })
    }

    /// A key came up. A held action is always let go, even when the focus
    /// has moved away, so a held key can never be left engaged.
    pub fn release(&mut self, chord: &str) -> Option<Dispatch> {
        let chord = normalize_chord(chord).ok()?;
        let held = self.held.remove(&chord)?;
        Some(Dispatch {
            chord,
            action: held,
            phase: DispatchPhase::Released,
            focused: self.focused,
        })
    }

    /// The binding that acts for a chord in the focus as it stands. A chord
    /// may be bound more than once when the bindings cannot act at the same
    /// moment; the one that fits the focus is the one that acts.
    fn binding_for(&self, chord: &str) -> Option<&HotkeyBinding> {
        self.bindings
            .iter()
            .find(|b| b.chord == chord && b.focus_policy.allows(self.focused))
    }

    /// The actions that are held down.
    pub fn held_actions(&self) -> Vec<HotkeyAction> {
        self.held.values().copied().collect()
    }

    /// Whether an action is held down.
    pub fn is_held(&self, action: HotkeyAction) -> bool {
        self.held.values().any(|held| *held == action)
    }

    /// What the talk and the mute are doing.
    pub fn audio_state(&self) -> AudioState {
        AudioState {
            talking: self.is_held(HotkeyAction::PushToTalk),
            muted: self.is_held(HotkeyAction::PushToMute),
        }
    }
}

/// The conflict two bindings have, if they have one.
fn conflict_between(first: &HotkeyBinding, second: &HotkeyBinding) -> Option<HotkeyConflict> {
    if first.chord != second.chord {
        return None;
    }
    if first.action == second.action {
        return None;
    }
    if !first.focus_policy.overlaps(second.focus_policy) {
        return None;
    }
    Some(HotkeyConflict {
        chord: first.chord.clone(),
        first: first.action,
        second: second.action,
    })
}

// ---------------------------------------------------------------------------
// The numbers
// ---------------------------------------------------------------------------

/// How the numbers are gathered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TelemetryConfig {
    /// How many frame measurements the window keeps.
    pub frame_window: usize,
    /// How far the bitrate window reaches back.
    pub bitrate_window_ms: u64,
    /// The free space the machine keeps back.
    pub disk_reserve_bytes: u64,
}

impl TelemetryConfig {
    /// The setup, checked against the rules the window sets.
    pub fn new(frame_window: usize, bitrate_window_ms: u64, disk_reserve_bytes: u64) -> R<Self> {
        if frame_window == 0 {
            return Err("the window must hold at least one frame".into());
        }
        if bitrate_window_ms == 0 {
            return Err("the bitrate window must reach back at least one millisecond".into());
        }
        Ok(Self {
            frame_window,
            bitrate_window_ms,
            disk_reserve_bytes,
        })
    }
}

/// The numbers the program reports while the outputs run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TelemetrySnapshot {
    /// The average time the renderer was behind, in milliseconds.
    pub render_lag_ms: u64,
    /// The average time the encoder was behind, in milliseconds.
    pub encode_lag_ms: u64,
    /// The average time a frame took, in milliseconds.
    pub frame_time_ms: u64,
    /// The frame time ninety five frames out of a hundred are below.
    pub frame_time_p95_ms: u64,
    /// The frame time ninety nine frames out of a hundred are below.
    pub frame_time_p99_ms: u64,
    /// How many frames the network dropped.
    pub network_dropped_frames: u64,
    /// The rate the outputs are carrying, in kbps.
    pub rolling_bitrate_kbps: u64,
    /// The free space the disk holds.
    pub disk_headroom_bytes: u64,
    /// Whether the free space has fallen to the reserve.
    pub disk_headroom_alert: bool,
    /// How many frame measurements the window holds.
    pub samples: usize,
}

/// The accumulator that gathers the numbers.
#[derive(Clone, Debug)]
pub struct TelemetryAccumulator {
    config: TelemetryConfig,
    frame_times: VecDeque<u64>,
    render_lags: VecDeque<u64>,
    encode_lags: VecDeque<u64>,
    bytes: VecDeque<(u64, u64)>,
    dropped_frames: u64,
    headroom_bytes: u64,
}

impl TelemetryAccumulator {
    /// An accumulator with the given setup.
    pub fn new(config: TelemetryConfig) -> R<Self> {
        Ok(Self {
            config,
            frame_times: VecDeque::new(),
            render_lags: VecDeque::new(),
            encode_lags: VecDeque::new(),
            bytes: VecDeque::new(),
            dropped_frames: 0,
            headroom_bytes: u64::MAX,
        })
    }

    /// The setup the accumulator works by.
    pub fn config(&self) -> &TelemetryConfig {
        &self.config
    }

    /// Record one frame and how far the renderer and the encoder were
    /// behind.
    pub fn record_frame(&mut self, render_lag_ms: u64, encode_lag_ms: u64, frame_time_ms: u64) {
        self.frame_times.push_back(frame_time_ms);
        self.render_lags.push_back(render_lag_ms);
        self.encode_lags.push_back(encode_lag_ms);
        while self.frame_times.len() > self.config.frame_window {
            self.frame_times.pop_front();
            self.render_lags.pop_front();
            self.encode_lags.pop_front();
        }
    }

    /// Record the bytes that were carried at the given time.
    pub fn record_encoded_bytes(&mut self, bytes: u64, at_ms: u64) {
        self.bytes.push_back((at_ms, bytes));
        while self
            .bytes
            .front()
            .is_some_and(|(at, _)| at_ms.saturating_sub(*at) > self.config.bitrate_window_ms)
        {
            self.bytes.pop_front();
        }
    }

    /// Record the frames the network dropped.
    pub fn record_dropped_frames(&mut self, count: u64) {
        self.dropped_frames = self.dropped_frames.saturating_add(count);
    }

    /// Say how much free space the disk holds.
    pub fn set_disk_headroom(&mut self, bytes: u64) {
        self.headroom_bytes = bytes;
    }

    /// The numbers as they stand.
    pub fn snapshot(&self) -> TelemetrySnapshot {
        let mut sorted: Vec<u64> = self.frame_times.iter().copied().collect();
        sorted.sort_unstable();
        TelemetrySnapshot {
            render_lag_ms: average(&self.render_lags),
            encode_lag_ms: average(&self.encode_lags),
            frame_time_ms: average(&self.frame_times),
            frame_time_p95_ms: percentile(&sorted, 95.0),
            frame_time_p99_ms: percentile(&sorted, 99.0),
            network_dropped_frames: self.dropped_frames,
            rolling_bitrate_kbps: self.rolling_bitrate_kbps(),
            disk_headroom_bytes: self.headroom_bytes,
            disk_headroom_alert: self.headroom_bytes < self.config.disk_reserve_bytes,
            samples: self.frame_times.len(),
        }
    }

    /// The rate the outputs are carrying, in kbps, read over the window.
    pub fn rolling_bitrate_kbps(&self) -> u64 {
        if self.bytes.len() < 2 {
            return 0;
        }
        let Some((first_at, _)) = self.bytes.front() else {
            return 0;
        };
        let Some((last_at, _)) = self.bytes.back() else {
            return 0;
        };
        let elapsed = last_at.saturating_sub(*first_at);
        if elapsed == 0 {
            return 0;
        }
        let total: u128 = self.bytes.iter().map(|(_, bytes)| u128::from(*bytes)).sum();
        ((total * 8) / u128::from(elapsed)) as u64
    }
}

/// The average of the numbers in a window.
fn average(values: &VecDeque<u64>) -> u64 {
    if values.is_empty() {
        return 0;
    }
    let total: u128 = values.iter().map(|v| u128::from(*v)).sum();
    (total / values.len() as u128) as u64
}

/// The number the given share of the window is below, read by the nearest
/// rank: the smallest number the share of the window reaches.
fn percentile(sorted: &[u64], percent: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = (percent / 100.0 * sorted.len() as f64).ceil() as usize;
    let index = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[index]
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

use serde_json::{json, Map, Value};

/// The actions the operation carries, in the order the panel offers them.
pub const ACTIONS: [&str; 11] = [
    "add",
    "remove",
    "list",
    "status",
    "fanout",
    "rate_step",
    "reconnect",
    "record_template",
    "vcam",
    "hotkey",
    "failover",
];

/// The fields one action reads. A field the action does not read is refused,
/// so a request can never carry a key the action would silently drop.
pub fn allowed_fields(action: &str) -> &'static [&'static str] {
    match action {
        "add" => &[
            "id",
            "name",
            "url",
            "protocol",
            "stream_key",
            "enabled",
            "bitrate_kbps",
            "width",
            "height",
            "frame_rate",
            "codec",
            "keyframe_interval_seconds",
            "audio_tracks",
            "backup_url",
            "backup_stream_key",
            "failback",
            "promote_after_failures",
            "hold_ms",
        ],
        "remove" => &["id", "name"],
        "list" => &[],
        "status" => &["id"],
        "fanout" => &[
            "targets",
            "frames",
            "max_frames",
            "yolo",
            "source",
            "test_pattern",
            "media_source",
        ],
        "failover" => &[
            "id",
            "command",
            "failback",
            "promote_after_failures",
            "hold_ms",
        ],
        "rate_step" => &[
            "direction",
            "rung",
            "rtt_ms",
            "packet_loss_percent",
            "send_buffer_percent",
        ],
        "reconnect" => &["id", "outcome", "now_ms"],
        "record_template" => &[
            "name",
            "pattern",
            "remove",
            "render",
            "date",
            "time",
            "scene_name",
            "profile",
            "title",
            "ext",
        ],
        "vcam" => &[
            "width",
            "height",
            "frame_rate",
            "buffer_frames",
            "preferred_format",
            "supported_formats",
            "publish",
            "source",
            "test_pattern",
            "media_source",
            "yolo",
        ],
        "hotkey" => &[
            "chord", "binding", "focus", "remove", "trigger", "focused", "pressed",
        ],
        _ => &[],
    }
}

/// Refuse a request that names a field its action does not read, and a
/// request that names no action at all. This is the one gate both the command
/// line and the served surface run a request through before the action runs.
pub fn validate_request(action: &str, fields: &Map<String, Value>) -> R<()> {
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "the streaming_outputs action '{action}' is not known"
        ));
    }
    let allowed = allowed_fields(action);
    let mut unknown: Vec<&str> = Vec::new();
    for key in fields.keys() {
        if key == "action" || allowed.contains(&key.as_str()) {
            continue;
        }
        unknown.push(key.as_str());
    }
    if !unknown.is_empty() {
        unknown.sort_unstable();
        return Err(format!(
            "the streaming_outputs action '{action}' does not read the field(s) {}",
            unknown
                .iter()
                .map(|field| format!("'{field}'"))
                .collect::<Vec<String>>()
                .join(", ")
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Production runtime bridge (RTMP/RTMPS, SRT, RFC 9725 WHIP, real encoders,
// persistent virtual camera sink, and live studio hotkey dispatch)
// ---------------------------------------------------------------------------

use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

// The encoder's picture dimensions are 16-bit and 4:2:0 uses even extents.
// The driver takes an unsigned 32-bit bit rate in bits per second.
pub const MAX_DIMENSION: u32 = u16::MAX as u32 - 1;
pub const MAX_BITRATE_KBPS: u32 = u32::MAX / 1_000;
// The streaming clock represents distinct presentation times in milliseconds.
pub const MAX_FRAME_RATE: u32 = 1_000;
pub const DEFAULT_MAX_BUFFER_FRAMES: u32 = 1_024;
pub const MAX_BUFFER_FRAMES: u32 = DEFAULT_MAX_BUFFER_FRAMES;
pub const DEFAULT_MAX_FANOUT_FRAMES: u32 = 10_000;
pub const MAX_KEYFRAME_INTERVAL_SECONDS: u32 = u32::MAX;

/// Runtime-configurable safety ceilings for connected streaming operations.
///
/// Defaults keep safe bounds (`DEFAULT_MAX_BUFFER_FRAMES = 1_024`,
/// `DEFAULT_MAX_FANOUT_FRAMES = 10_000`). Setting either ceiling to `0` or
/// enabling R16 YOLO resource mode removes the software ceiling (`None`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamingLimits {
    pub max_buffer_frames: u32,
    pub max_fanout_frames: u32,
    pub yolo: bool,
}

impl Default for StreamingLimits {
    fn default() -> Self {
        Self {
            max_buffer_frames: DEFAULT_MAX_BUFFER_FRAMES,
            max_fanout_frames: DEFAULT_MAX_FANOUT_FRAMES,
            yolo: false,
        }
    }
}

impl StreamingLimits {
    /// Uncapped runtime limits (used for YOLO mode or reading existing
    /// persisted state without locking out values saved under higher limits).
    pub const fn uncapped() -> Self {
        Self {
            max_buffer_frames: 0,
            max_fanout_frames: 0,
            yolo: true,
        }
    }

    /// Resolve active ceilings from the settings registry and live R16 memory
    /// budget mode.
    pub fn from_registry(registry: &crate::settings_registry::SettingsRegistry) -> Self {
        let max_buffer_frames = registry
            .get_int("stream.max_buffer_frames")
            .ok()
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(DEFAULT_MAX_BUFFER_FRAMES);
        let max_fanout_frames = registry
            .get_int("stream.max_fanout_frames")
            .ok()
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(DEFAULT_MAX_FANOUT_FRAMES);
        let registry_yolo = registry
            .get_text("memory_budget.mode")
            .ok()
            .is_some_and(|mode| mode.eq_ignore_ascii_case("yolo"));
        let yolo = registry_yolo || crate::memory_budget::shared_config().mode.is_yolo();
        Self {
            max_buffer_frames,
            max_fanout_frames,
            yolo,
        }
    }

    /// Effective virtual camera ring buffer ceiling (`None` when uncapped).
    pub fn effective_max_buffer_frames(&self) -> Option<u32> {
        if self.yolo || self.max_buffer_frames == 0 {
            None
        } else {
            Some(self.max_buffer_frames)
        }
    }

    /// Effective fan-out frames ceiling (`None` when uncapped).
    pub fn effective_max_fanout_frames(&self) -> Option<u32> {
        if self.yolo || self.max_fanout_frames == 0 {
            None
        } else {
            Some(self.max_fanout_frames)
        }
    }

    /// Public JSON summary of configured and effective ceilings.
    pub fn to_value(&self) -> Value {
        json!({
            "max_buffer_frames": self.max_buffer_frames,
            "effective_max_buffer_frames": self.effective_max_buffer_frames(),
            "max_fanout_frames": self.max_fanout_frames,
            "effective_max_fanout_frames": self.effective_max_fanout_frames(),
            "yolo": self.yolo,
        })
    }
}
/// RTMP carries a one-byte track ID. The live packet transport uses
/// the high bit to signal audio, leaving seven bits for its track ID.
pub const MAX_AUDIO_TRACKS: u32 = u8::MAX as u32 + 1;

/// Every recording container extension accepted by the unified recording
/// pipeline and advertised by the strict closed MCP schema: MP4, Matroska,
/// QuickTime, FLV and MPEG-TS for video, plus WAV, FLAC and M4A for audio.
pub const RECORDING_EXTENSIONS: &[&str] = &["mp4", "mkv", "mov", "flv", "ts", "wav", "flac", "m4a"];

/// Truthful result returned by the persistent virtual camera sink after a
/// publish call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VcamPublishReport {
    pub accepted: bool,
    pub overwrote: bool,
    pub dropped_frames: u64,
    pub frames_published: u64,
    pub ring_depth: usize,
    pub sink_kind: String,
    pub os_device: Option<String>,
    pub os_sink_active: bool,
    pub sink_status: String,
    pub source: String,
}

/// Truthful result returned after executing a bound hotkey action against the
/// live studio / persistent studio state.
#[derive(Clone, Debug, PartialEq)]
pub struct HotkeyDispatchReport {
    pub executed: bool,
    pub live_studio: bool,
    pub summary: String,
    pub details: Value,
}

/// Explicit media source choice for `fanout` and `vcam` operations.
///
/// Synthetic SMPTE test patterns are never substituted silently when no live
/// studio program frame exists; the caller must either have an active live
/// studio program, supply a real media `source` file, or explicitly select
/// `TestPattern`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum MediaSourceSelection {
    /// Capture live studio program frames; refuse truthfully if none is active.
    #[default]
    LiveStudio,
    /// Decode real video and audio from a media file path.
    MediaFile(String),
    /// Explicitly requested synthetic SMPTE color bars test pattern.
    TestPattern,
}

impl MediaSourceSelection {
    /// Canonical wire name of the requested media source mode.
    pub fn mode_id(&self) -> &'static str {
        match self {
            Self::LiveStudio => "live_studio",
            Self::MediaFile(_) => "media_file",
            Self::TestPattern => "test_pattern",
        }
    }
}

/// Product runtime implementation provided by the application crate so
/// `streaming_outputs` uses the real encoders (`RealH264Encoder` + hardware
/// encoders), real transports (`RtmpStreamSink`, `SrtStreamSink`, RFC 9725
/// `WhipStreamSink`), persistent virtual camera sink, and live studio hotkey
/// dispatcher with zero duplicate or synthetic transport paths.
pub trait StreamingRuntime: Sync {
    /// Connect a live destination sink with its encoder, per-destination
    /// geometry/scaler, codec, keyframe interval, bitrate, and audio tracks.
    fn connect_target(
        &self,
        target: &TargetRecord,
        bitrate_kbps: u32,
        fps: u32,
    ) -> R<Box<dyn FrameSink>>;

    /// Connect a live destination sink aware of the explicit media source
    /// selection (e.g., real media file audio tracks vs live studio audio vs
    /// explicit test pattern).
    fn connect_target_for_source(
        &self,
        target: &TargetRecord,
        bitrate_kbps: u32,
        fps: u32,
        _source: &MediaSourceSelection,
    ) -> R<Box<dyn FrameSink>> {
        self.connect_target(target, bitrate_kbps, fps)
    }

    /// Capture the master program I420 frame at `(width, height)`.
    fn capture_program_frame(&self, sequence: u64, width: u32, height: u32) -> R<Frame>;

    /// Capture the master program I420 frame using the caller's explicit media
    /// source choice, returning both the frame and the truthful source label
    /// (`"live_studio_program"`, `"media_file"`, or `"test_pattern"`).
    fn capture_program_frame_with_source(
        &self,
        sequence: u64,
        width: u32,
        height: u32,
        source: &MediaSourceSelection,
    ) -> R<(Frame, String)> {
        let frame = self.capture_program_frame(sequence, width, height)?;
        let label = match source {
            MediaSourceSelection::LiveStudio => "live_studio_program",
            MediaSourceSelection::MediaFile(_) => "media_file",
            MediaSourceSelection::TestPattern => "test_pattern",
        };
        Ok((frame, label.to_string()))
    }

    /// Publish one live program frame into the persistent virtual camera ring
    /// and any active OS virtual camera device (`v4l2loopback` / Windows IPC).
    /// Requires a live studio program frame, an explicit media `source`, or
    /// `allow_test_pattern == true`.
    fn publish_vcam(&self, config: &CameraConfig) -> R<VcamPublishReport>;

    /// Publish one frame into the persistent virtual camera ring using the
    /// caller's explicit media source choice.
    fn publish_vcam_with_source(
        &self,
        config: &CameraConfig,
        _source: &MediaSourceSelection,
    ) -> R<VcamPublishReport> {
        self.publish_vcam(config)
    }

    /// Execute one allowed hotkey action against the live studio session or
    /// persistent studio state.
    fn dispatch_hotkey(
        &self,
        dispatch: &Dispatch,
        state: &mut OperationState,
    ) -> R<HotkeyDispatchReport>;

    /// Default window focus state when the caller omits `focused`.
    fn default_focused(&self) -> bool {
        true
    }

    /// Runtime-configured default failover policy (read from settings registry).
    fn default_failover_policy(&self) -> FailoverPolicy {
        FailoverPolicy::default()
    }

    /// Truthful runtime encoder sharing telemetry: `(encoders_opened, encode_invocations)`.
    fn actual_encoder_stats(&self) -> Option<(usize, u64)> {
        None
    }
}

struct DisconnectedSink {
    reason: String,
}

impl FrameSink for DisconnectedSink {
    fn submit(&mut self, _frame: &Frame) -> Result<(), String> {
        Err(self.reason.clone())
    }
}

// ---------------------------------------------------------------------------
// Strict validation helpers
// ---------------------------------------------------------------------------

fn reject_unknown_keys(object: &Map<String, Value>, context: &str, known: &[&str]) -> R<()> {
    let mut unknown: Vec<&str> = object
        .keys()
        .map(String::as_str)
        .filter(|key| !known.contains(key))
        .collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        return Err(format!(
            "the {context} does not know the field(s) {}",
            unknown
                .iter()
                .map(|field| format!("'{field}'"))
                .collect::<Vec<String>>()
                .join(", ")
        ));
    }
    Ok(())
}

fn validate_identifier_token(value: &str, label: &str) -> R<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(format!("the {label} must not be empty"));
    }
    if carries_a_path(trimmed) || trimmed.chars().any(char::is_control) {
        return Err(format!(
            "the {label} must not carry path traversal, path separators or control characters"
        ));
    }
    Ok(trimmed.to_string())
}

fn validate_dimension(value: u32, key: &str) -> R<u32> {
    if value < 2 || value > MAX_DIMENSION {
        return Err(format!(
            "the streaming_outputs field '{key}' must be between 2 and {MAX_DIMENSION}"
        ));
    }
    if value % 2 != 0 {
        return Err(format!(
            "the streaming_outputs field '{key}' must be even because 4:2:0 chroma requires an even grid"
        ));
    }
    Ok(value)
}

fn validate_bitrate(value: u32) -> R<u32> {
    if value == 0 || value > MAX_BITRATE_KBPS {
        return Err(format!(
            "the streaming_outputs field 'bitrate_kbps' must be between 1 and {MAX_BITRATE_KBPS}"
        ));
    }
    Ok(value)
}

fn validate_frame_rate(value: u32) -> R<u32> {
    if value == 0 || value > MAX_FRAME_RATE {
        return Err(format!(
            "the streaming_outputs field 'frame_rate' must be between 1 and {MAX_FRAME_RATE}"
        ));
    }
    Ok(value)
}

fn validate_percentage(value: f64, key: &str) -> R<f64> {
    if !value.is_finite() || !(0.0..=100.0).contains(&value) {
        return Err(format!(
            "the streaming_outputs field '{key}' must be a finite percentage between 0 and 100"
        ));
    }
    Ok(value)
}

fn validate_codec(value: &str) -> R<String> {
    let lower = value.trim().to_ascii_lowercase();
    match lower.as_str() {
        "h264" | "hevc" | "av1" => Ok(lower),
        _ => Err(format!(
            "the streaming_outputs codec '{value}' is not known (expected h264, hevc or av1)"
        )),
    }
}

fn validate_keyframe_interval(value: u32) -> R<u32> {
    if value == 0 {
        return Err(
            "the streaming_outputs field 'keyframe_interval_seconds' must be positive".into(),
        );
    }
    Ok(value)
}

pub fn validate_audio_tracks(value: u32, protocol: StreamProtocol) -> R<u32> {
    let limit = if protocol == StreamProtocol::Srt {
        128
    } else {
        MAX_AUDIO_TRACKS
    };
    if value > limit {
        return Err(format!(
            "the streaming_outputs field 'audio_tracks' must be between 0 and {limit} for {}",
            protocol.id()
        ));
    }
    Ok(value)
}

fn default_port_for_url(url: &str, protocol: StreamProtocol) -> u16 {
    let lower = url.trim().to_ascii_lowercase();
    if lower.starts_with("whip://") {
        80
    } else if lower.starts_with("whips://") || lower.starts_with("https://") {
        443
    } else {
        protocol.default_port()
    }
}

// ---------------------------------------------------------------------------
// The persisted state
// ---------------------------------------------------------------------------

/// One destination as the operation holds it. The raw stream key is held only
/// in memory and in the owner-only secret store; `studio.json` persists only
/// `has_stream_key` and `stream_key_ref`.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetRecord {
    pub id: String,
    pub name: String,
    pub protocol: StreamProtocol,
    pub url: String,
    pub stream_key: String,
    pub has_stream_key: bool,
    pub enabled: bool,
    pub bitrate_kbps: u32,
    pub width: u32,
    pub height: u32,
    pub frame_rate: u32,
    pub codec: String,
    pub keyframe_interval_seconds: u32,
    pub audio_tracks: u32,
    pub state: ConnectionState,
    pub frames_sent: u64,
    pub bytes_sent: u64,
    pub wire_bytes: u64,
    pub reconnect_attempts: u32,
    pub reconnect_at_ms: u64,
    pub last_error: String,
    /// The backup endpoint this destination fails over to; empty when the
    /// destination carries none.
    pub backup_url: String,
    /// The backup endpoint's stream key, held in memory only.
    pub backup_stream_key: String,
    /// Whether the destination carries a backup stream key.
    pub has_backup_stream_key: bool,
    /// The persisted reference of the backup stream key.
    pub backup_stream_key_ref: String,
    /// How this destination fails over.
    pub failover_policy: FailoverPolicy,
    /// Where this destination stands in its failover.
    pub failover: FailoverRecord,
    /// How many pictures the destination refused across fan-outs.
    pub dropped_frames: u64,
    /// The last round-trip time the destination's transport measured, in
    /// milliseconds; zero when the transport measures none.
    pub rtt_ms: u64,
}

impl TargetRecord {
    /// Whether this destination has a configured stream key (either loaded in
    /// memory or recorded in the owner-only secret store).
    pub fn has_key(&self) -> bool {
        self.has_stream_key || !self.stream_key.is_empty()
    }

    /// Whether this destination carries a configured backup stream key.
    pub fn has_backup_key(&self) -> bool {
        self.has_backup_stream_key || !self.backup_stream_key.is_empty()
    }

    /// Whether this destination carries a backup endpoint to fail over to.
    pub fn has_backup(&self) -> bool {
        !self.backup_url.trim().is_empty()
    }

    /// The secret-store key the destination's backup stream key is held
    /// under.
    pub fn backup_secret_key(&self) -> String {
        format!("{}.backup", self.id)
    }

    /// The destination as it publishes through its backup endpoint: the
    /// backup url and key swapped in. A destination without its own backup
    /// key publishes with the primary's key, the same program on another
    /// server.
    pub fn backup_record(&self) -> TargetRecord {
        let mut record = self.clone();
        record.url = self.backup_url.trim().to_string();
        record.stream_key = if self.backup_stream_key.is_empty() {
            self.stream_key.clone()
        } else {
            self.backup_stream_key.clone()
        };
        record
    }

    /// The destination as it publishes through the endpoint the failover
    /// record names: the backup endpoint when the stream is on the backup,
    /// the destination's own url and key otherwise.
    pub fn active_record(&self) -> TargetRecord {
        if self.failover.active == FailoverEndpoint::Backup && self.has_backup() {
            self.backup_record()
        } else {
            self.clone()
        }
    }

    /// The encoder signature this destination asks of a shared encoder.
    pub fn encoder_signature(&self) -> EncoderSignature {
        EncoderSignature {
            width: self.width,
            height: self.height,
            frame_rate: self.frame_rate,
            codec: self.codec.clone(),
            bitrate_kbps: self.bitrate_kbps,
            keyframe_interval_seconds: self.keyframe_interval_seconds,
        }
    }

    /// Effective picture width for this destination.
    pub fn effective_width(&self) -> u32 {
        if self.width == 0 {
            1920
        } else {
            self.width
        }
    }

    /// Effective picture height for this destination.
    pub fn effective_height(&self) -> u32 {
        if self.height == 0 {
            1080
        } else {
            self.height
        }
    }

    /// Effective bitrate for this destination, falling back to `ladder_kbps`.
    pub fn effective_bitrate(&self, ladder_kbps: u32) -> u32 {
        if self.bitrate_kbps == 0 {
            ladder_kbps.max(1)
        } else {
            self.bitrate_kbps
        }
    }

    /// Effective frame rate for this destination, falling back to `fallback_fps`.
    pub fn effective_fps(&self, fallback_fps: u32) -> u32 {
        if self.frame_rate == 0 {
            fallback_fps.max(1)
        } else {
            self.frame_rate
        }
    }

    fn from_value(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("a destination must be given as an object")?;
        if object.contains_key("stream_key") {
            return Err(
                "the destination field 'stream_key' must not be stored in settings; use streaming_outputs action 'add' to store secrets in the owner-only secret store"
                    .into(),
            );
        }
        reject_unknown_keys(
            object,
            "destination",
            &[
                "id",
                "name",
                "protocol",
                "url",
                "has_stream_key",
                "stream_key_ref",
                "enabled",
                "bitrate_kbps",
                "width",
                "height",
                "frame_rate",
                "codec",
                "keyframe_interval_seconds",
                "audio_tracks",
                "state",
                "frames_sent",
                "bytes_sent",
                "wire_bytes",
                "reconnect_attempts",
                "reconnect_at_ms",
                "last_error",
                "backup_url",
                "has_backup_stream_key",
                "backup_stream_key_ref",
                "failover_policy",
                "failover",
                "dropped_frames",
                "rtt_ms",
            ],
        )?;
        if object.contains_key("backup_stream_key") {
            return Err(
                "the destination field 'backup_stream_key' must not be stored in settings; use streaming_outputs action 'add' to store secrets in the owner-only secret store"
                    .into(),
            );
        }
        let get_text = |key: &str| -> R<Option<String>> {
            match object.get(key) {
                None => Ok(None),
                Some(Value::String(text)) => {
                    if text.chars().any(char::is_control) {
                        return Err(format!(
                            "the destination field '{key}' must not carry control characters"
                        ));
                    }
                    Ok(Some(text.clone()))
                }
                Some(other) => Err(format!(
                    "the destination field '{key}' must be a string, not {}",
                    describe_value(other)
                )),
            }
        };
        let get_optional_u32 = |key: &str| -> R<Option<u32>> {
            match object.get(key) {
                None => Ok(None),
                Some(Value::Number(number)) => number
                    .as_u64()
                    .and_then(|value| u32::try_from(value).ok())
                    .map(Some)
                    .ok_or_else(|| {
                        format!("the destination field '{key}' must be a non-negative 32-bit whole number")
                    }),
                Some(other) => Err(format!(
                    "the destination field '{key}' must be a whole number, not {}",
                    describe_value(other)
                )),
            }
        };
        let id = validate_identifier_token(
            &get_text("id")?.ok_or("a destination must carry an id")?,
            "destination id",
        )?;
        let name = validate_identifier_token(
            &get_text("name")?.ok_or("a destination must carry a name")?,
            "destination name",
        )?;
        let url_raw = get_text("url")?.unwrap_or_default();
        if url_raw.trim().is_empty() {
            return Err(format!("the destination '{name}' must carry a url"));
        }
        let (url_protocol, _, _, _) = split_destination_url(&url_raw)?;
        let explicit_protocol =
            match get_text("protocol")? {
                None => None,
                Some(text) if text.trim().is_empty() => {
                    return Err(format!(
                        "the destination '{name}' carries an empty protocol"
                    ))
                }
                Some(text) => Some(StreamProtocol::parse(&text).ok_or_else(|| {
                    format!("the destination '{name}' carries an unknown protocol")
                })?),
            };
        if let (Some(explicit), Some(from_url)) = (explicit_protocol, url_protocol) {
            if explicit != from_url {
                return Err(format!(
                    "the destination '{name}' url transport '{}' does not match protocol '{}'",
                    from_url.id(),
                    explicit.id()
                ));
            }
        }
        let protocol = explicit_protocol
            .or(url_protocol)
            .unwrap_or(StreamProtocol::Rtmp);
        let has_stream_key = match object.get("has_stream_key") {
            None => false,
            Some(Value::Bool(flag)) => *flag,
            Some(other) => {
                return Err(format!(
                    "the destination field 'has_stream_key' must be true or false, not {}",
                    describe_value(other)
                ))
            }
        };
        if let Some(key_ref) = get_text("stream_key_ref")? {
            let expected = format!("secret:streaming_outputs/{id}");
            if !key_ref.is_empty() && key_ref != expected {
                return Err(format!(
                    "the destination field 'stream_key_ref' must be empty or '{expected}'"
                ));
            }
        }
        let enabled = match object.get("enabled") {
            None => true,
            Some(Value::Bool(flag)) => *flag,
            Some(other) => {
                return Err(format!(
                    "the destination field 'enabled' must be true or false, not {}",
                    describe_value(other)
                ))
            }
        };
        let state = match object.get("state") {
            None => ConnectionState::Disconnected,
            Some(Value::String(text)) => ConnectionState::ALL
                .iter()
                .copied()
                .find(|candidate| candidate.id() == text)
                .ok_or_else(|| {
                    format!("the destination '{name}' stands in an unknown state '{text}'")
                })?,
            Some(other) => {
                return Err(format!(
                    "the destination field 'state' must be a string, not {}",
                    describe_value(other)
                ))
            }
        };
        let get_u64 = |key: &str| -> R<u64> {
            match object.get(key) {
                None => Ok(0),
                Some(Value::Number(number)) => number.as_u64().ok_or_else(|| {
                    format!("the destination field '{key}' must be a non-negative whole number")
                }),
                Some(other) => Err(format!(
                    "the destination field '{key}' must be a whole number, not {}",
                    describe_value(other)
                )),
            }
        };
        let bitrate_kbps = match get_optional_u32("bitrate_kbps")? {
            None | Some(0) => 0,
            Some(v) => validate_bitrate(v)?,
        };
        let width = match get_optional_u32("width")? {
            None | Some(0) => 0,
            Some(v) => validate_dimension(v, "width")?,
        };
        let height = match get_optional_u32("height")? {
            None | Some(0) => 0,
            Some(v) => validate_dimension(v, "height")?,
        };
        if (width == 0) != (height == 0) {
            return Err("the destination width and height must be set together".into());
        }
        let frame_rate = match get_optional_u32("frame_rate")? {
            None | Some(0) => 0,
            Some(v) => validate_frame_rate(v)?,
        };
        let codec = match get_text("codec")? {
            None => "h264".to_string(),
            Some(text) => validate_codec(&text)?,
        };
        let keyframe_interval_seconds = match get_optional_u32("keyframe_interval_seconds")? {
            None => 2,
            Some(v) => validate_keyframe_interval(v)?,
        };
        let audio_tracks = match get_optional_u32("audio_tracks")? {
            None => 2,
            Some(v) => validate_audio_tracks(v, protocol)?,
        };
        let backup_url = get_text("backup_url")?.unwrap_or_default();
        let backup_url = backup_url.trim().to_string();
        if !backup_url.is_empty() {
            let (backup_protocol, _, _, _) = split_destination_url(&backup_url)?;
            if let Some(from_url) = backup_protocol {
                if from_url != protocol {
                    return Err(format!(
                        "the destination '{name}' backup url transport '{}' does not match protocol '{}'",
                        from_url.id(),
                        protocol.id()
                    ));
                }
            }
        }
        let has_backup_stream_key = match object.get("has_backup_stream_key") {
            None => false,
            Some(Value::Bool(flag)) => *flag,
            Some(other) => {
                return Err(format!(
                    "the destination field 'has_backup_stream_key' must be true or false, not {}",
                    describe_value(other)
                ))
            }
        };
        if let Some(key_ref) = get_text("backup_stream_key_ref")? {
            let expected = format!("secret:streaming_outputs/{}.backup", id);
            if !key_ref.is_empty() && key_ref != expected {
                return Err(format!(
                    "the destination field 'backup_stream_key_ref' must be empty or '{expected}'"
                ));
            }
        }
        let failover_policy = match object.get("failover_policy") {
            None => FailoverPolicy::default(),
            Some(value) => FailoverPolicy::from_value(value)?,
        };
        let failover = match object.get("failover") {
            None => FailoverRecord::default(),
            Some(value) => FailoverRecord::from_value(value)?,
        };
        let record = Self {
            id,
            name,
            protocol,
            url: url_raw.trim().to_string(),
            stream_key: String::new(),
            has_stream_key,
            enabled,
            bitrate_kbps,
            width,
            height,
            frame_rate,
            codec,
            keyframe_interval_seconds,
            audio_tracks,
            state,
            frames_sent: get_u64("frames_sent")?,
            bytes_sent: get_u64("bytes_sent")?,
            wire_bytes: get_u64("wire_bytes")?,
            reconnect_attempts: get_optional_u32("reconnect_attempts")?.unwrap_or(0),
            reconnect_at_ms: get_u64("reconnect_at_ms")?,
            last_error: get_text("last_error")?.unwrap_or_default(),
            backup_url,
            backup_stream_key: String::new(),
            has_backup_stream_key,
            backup_stream_key_ref: get_text("backup_stream_key_ref")?.unwrap_or_default(),
            failover_policy,
            failover,
            dropped_frames: get_u64("dropped_frames")?,
            rtt_ms: get_u64("rtt_ms")?,
        };
        let _ = record.to_stream_target(2_000)?;
        Ok(record)
    }

    fn to_state_value(&self) -> Value {
        let has_key = self.has_key();
        let key_ref = if has_key {
            format!("secret:streaming_outputs/{}", self.id)
        } else {
            String::new()
        };
        let has_backup_key = self.has_backup_key();
        let backup_key_ref = if has_backup_key {
            format!("secret:streaming_outputs/{}.backup", self.id)
        } else {
            String::new()
        };
        json!({
            "id": self.id,
            "name": self.name,
            "protocol": self.protocol.id(),
            "url": self.url,
            "has_stream_key": has_key,
            "stream_key_ref": key_ref,
            "enabled": self.enabled,
            "bitrate_kbps": self.bitrate_kbps,
            "width": self.width,
            "height": self.height,
            "frame_rate": self.frame_rate,
            "codec": self.codec,
            "keyframe_interval_seconds": self.keyframe_interval_seconds,
            "audio_tracks": self.audio_tracks,
            "state": self.state.id(),
            "frames_sent": self.frames_sent,
            "bytes_sent": self.bytes_sent,
            "wire_bytes": self.wire_bytes,
            "reconnect_attempts": self.reconnect_attempts,
            "reconnect_at_ms": self.reconnect_at_ms,
            "last_error": self.last_error,
            "backup_url": self.backup_url,
            "has_backup_stream_key": has_backup_key,
            "backup_stream_key_ref": backup_key_ref,
            "failover_policy": self.failover_policy.to_value(),
            "failover": self.failover.to_value(),
            "dropped_frames": self.dropped_frames,
            "rtt_ms": self.rtt_ms,
        })
    }

    /// The destination as the program hands it to a manager.
    pub fn to_stream_target(&self, bitrate_kbps: u32) -> R<StreamTarget> {
        let (_, host, port, application) = split_destination_url(&self.url)?;
        let port = port.unwrap_or_else(|| default_port_for_url(&self.url, self.protocol));
        let width = self.effective_width();
        let height = self.effective_height();
        let settings = TargetSettings::new(
            self.effective_bitrate(bitrate_kbps),
            width,
            height,
            self.keyframe_interval_seconds.max(1),
            self.audio_tracks,
        )?;
        StreamTarget::new(
            &self.id,
            self.protocol,
            &host,
            port,
            &application,
            &self.stream_key,
            settings,
        )
    }
}

/// One recording filename template.
#[derive(Clone, Debug, PartialEq)]
pub struct TemplateRecord {
    pub name: String,
    pub pattern: String,
}

impl TemplateRecord {
    fn from_value(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("a recording template must be given as an object")?;
        reject_unknown_keys(object, "recording template", &["name", "pattern"])?;
        let name_raw = match object.get("name") {
            Some(Value::String(text)) => text,
            Some(other) => {
                return Err(format!(
                    "the recording template field 'name' must be a string, not {}",
                    describe_value(other)
                ))
            }
            None => return Err("a recording template must carry a name".into()),
        };
        let name = validate_identifier_token(name_raw, "recording template name")?;
        let pattern_raw = match object.get("pattern") {
            Some(Value::String(text)) => text.trim(),
            Some(other) => {
                return Err(format!(
                    "the recording template field 'pattern' must be a string, not {}",
                    describe_value(other)
                ))
            }
            None => {
                return Err(format!(
                    "the recording template '{name}' must carry a pattern"
                ))
            }
        };
        if pattern_raw.is_empty() {
            return Err(format!(
                "the recording template '{name}' must carry a pattern"
            ));
        }
        FileNameTemplate::parse(pattern_raw)?;
        Ok(Self {
            name,
            pattern: pattern_raw.to_string(),
        })
    }

    fn to_value(&self) -> Value {
        json!({"name": self.name, "pattern": self.pattern})
    }
}

/// The virtual camera as the operation holds it.
#[derive(Clone, Debug, PartialEq)]
pub struct VcamRecord {
    pub width: u32,
    pub height: u32,
    pub frame_rate: u32,
    pub buffer_frames: usize,
    pub preferred_format: PixelFormat,
    pub supported_formats: Vec<PixelFormat>,
    pub published: bool,
}

impl Default for VcamRecord {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            frame_rate: 30,
            buffer_frames: 8,
            preferred_format: PixelFormat::I420,
            supported_formats: vec![PixelFormat::I420, PixelFormat::Nv12],
            published: false,
        }
    }
}

impl VcamRecord {
    fn from_value_with_limits(value: &Value, limits: StreamingLimits) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("the virtual camera must be given as an object")?;
        reject_unknown_keys(
            object,
            "virtual camera",
            &[
                "width",
                "height",
                "frame_rate",
                "buffer_frames",
                "preferred_format",
                "supported_formats",
                "published",
            ],
        )?;
        let defaults = Self::default();
        let get_u32 = |key: &str, fallback: u32| -> R<u32> {
            match object.get(key) {
                None => Ok(fallback),
                Some(Value::Number(number)) => number
                    .as_u64()
                    .and_then(|value| u32::try_from(value).ok())
                    .ok_or_else(|| {
                        format!("the virtual camera field '{key}' must be a non-negative 32-bit whole number")
                    }),
                Some(other) => Err(format!(
                    "the virtual camera field '{key}' must be a whole number, not {}",
                    describe_value(other)
                )),
            }
        };
        let preferred_format = match object.get("preferred_format") {
            None => defaults.preferred_format,
            Some(Value::String(text)) => PixelFormat::parse(text).ok_or_else(|| {
                format!("the virtual camera would rather use an unknown layout '{text}'")
            })?,
            Some(other) => {
                return Err(format!(
                    "the virtual camera field 'preferred_format' must be a string, not {}",
                    describe_value(other)
                ))
            }
        };
        let supported_formats = match object.get("supported_formats") {
            None => defaults.supported_formats.clone(),
            Some(Value::Array(items)) => {
                let mut formats = Vec::new();
                for item in items {
                    let text = item.as_str().ok_or_else(|| {
                        "the virtual camera layouts must be given as names".to_string()
                    })?;
                    let format = PixelFormat::parse(text).ok_or_else(|| {
                        format!("the virtual camera carries an unknown layout '{text}'")
                    })?;
                    if !formats.contains(&format) {
                        formats.push(format);
                    }
                }
                if formats.is_empty() {
                    return Err(
                        "the virtual camera must be able to take at least one layout".into(),
                    );
                }
                formats
            }
            Some(other) => {
                return Err(format!(
                    "the virtual camera field 'supported_formats' must be a list, not {}",
                    describe_value(other)
                ))
            }
        };
        let width = validate_dimension(get_u32("width", defaults.width)?, "width")?;
        let height = validate_dimension(get_u32("height", defaults.height)?, "height")?;
        let frame_rate = validate_frame_rate(get_u32("frame_rate", defaults.frame_rate)?)?;
        let buffer_raw = get_u32("buffer_frames", defaults.buffer_frames as u32)?;
        if buffer_raw == 0 {
            return Err("the virtual camera field 'buffer_frames' must be at least 1".into());
        }
        if let Some(limit) = limits.effective_max_buffer_frames() {
            if buffer_raw > limit {
                return Err(format!(
                    "the virtual camera field 'buffer_frames' must be between 1 and {limit}"
                ));
            }
        }
        let published = match object.get("published") {
            None => defaults.published,
            Some(Value::Bool(flag)) => *flag,
            Some(other) => {
                return Err(format!(
                    "the virtual camera field 'published' must be true or false, not {}",
                    describe_value(other)
                ))
            }
        };
        let record = Self {
            width,
            height,
            frame_rate,
            buffer_frames: buffer_raw as usize,
            preferred_format,
            supported_formats,
            published,
        };
        record.to_camera_config()?;
        Ok(record)
    }

    fn to_value(&self) -> Value {
        json!({
            "width": self.width,
            "height": self.height,
            "frame_rate": self.frame_rate,
            "buffer_frames": self.buffer_frames,
            "preferred_format": self.preferred_format.id(),
            "supported_formats": self
                .supported_formats
                .iter()
                .map(|format| format.id())
                .collect::<Vec<&str>>(),
            "published": self.published,
        })
    }

    fn to_camera_config(&self) -> R<CameraConfig> {
        CameraConfig::new(
            self.width,
            self.height,
            self.frame_rate,
            self.buffer_frames,
            self.preferred_format,
            self.supported_formats.clone(),
        )
    }
}

/// One key bound to an action.
#[derive(Clone, Debug, PartialEq)]
pub struct HotkeyRecord {
    pub chord: String,
    pub binding: String,
    pub focus: FocusPolicy,
}

impl HotkeyRecord {
    fn from_value(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("a key binding must be given as an object")?;
        reject_unknown_keys(object, "key binding", &["chord", "binding", "focus"])?;
        let chord_raw = match object.get("chord") {
            Some(Value::String(text)) => text.trim(),
            Some(other) => {
                return Err(format!(
                    "the key binding field 'chord' must be a string, not {}",
                    describe_value(other)
                ))
            }
            None => return Err("a key binding must name a key".into()),
        };
        if chord_raw.is_empty() {
            return Err("a key binding must name a key".into());
        }
        let chord = normalize_chord(chord_raw)?;
        let binding_raw = match object.get("binding") {
            Some(Value::String(text)) => text.trim(),
            Some(other) => {
                return Err(format!(
                    "the key binding field 'binding' must be a string, not {}",
                    describe_value(other)
                ))
            }
            None => return Err(format!("the key binding '{chord}' must name an action")),
        };
        if binding_raw.is_empty() {
            return Err(format!("the key binding '{chord}' must name an action"));
        }
        let action = parse_hotkey_action(binding_raw)?;
        let focus = match object.get("focus") {
            None => FocusPolicy::AlwaysActive,
            Some(Value::String(text)) => FocusPolicy::ALL
                .iter()
                .copied()
                .find(|candidate| candidate.id() == text)
                .ok_or_else(|| {
                    format!("the key binding '{chord}' waits in an unknown focus '{text}'")
                })?,
            Some(other) => {
                return Err(format!(
                    "the key binding field 'focus' must be a string, not {}",
                    describe_value(other)
                ))
            }
        };
        Ok(Self {
            chord,
            binding: action.id().to_string(),
            focus,
        })
    }

    fn to_state_value(&self) -> Value {
        json!({
            "chord": self.chord,
            "binding": self.binding,
            "focus": self.focus.id(),
        })
    }

    fn to_public_value(&self) -> Value {
        let label = parse_hotkey_action(&self.binding)
            .map(HotkeyAction::label)
            .unwrap_or(&self.binding);
        json!({
            "chord": self.chord,
            "binding": self.binding,
            "binding_label": label,
            "focus": self.focus.id(),
            "focus_label": self.focus.label(),
        })
    }
}

/// The bitrate ladder as the operation holds it.
#[derive(Clone, Debug, PartialEq)]
pub struct LadderRecord {
    pub rungs: Vec<u32>,
    pub rung: usize,
    pub congested_rtt_ms: u32,
    pub congested_loss_percent: f64,
    pub congested_buffer_percent: f64,
    pub clear_rtt_ms: u32,
    pub clear_loss_percent: f64,
    pub clear_buffer_percent: f64,
    pub rungs_per_step: u32,
    pub clear_samples_before_step_up: u32,
}

impl Default for LadderRecord {
    fn default() -> Self {
        Self {
            rungs: vec![1000, 2000, 4000, 8000],
            rung: 1,
            congested_rtt_ms: 300,
            congested_loss_percent: 5.0,
            congested_buffer_percent: 80.0,
            clear_rtt_ms: 150,
            clear_loss_percent: 1.0,
            clear_buffer_percent: 40.0,
            rungs_per_step: 1,
            clear_samples_before_step_up: 2,
        }
    }
}

impl LadderRecord {
    fn from_value(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("the bitrate ladder must be given as an object")?;
        reject_unknown_keys(
            object,
            "bitrate ladder",
            &[
                "rungs",
                "rung",
                "congested_rtt_ms",
                "congested_loss_percent",
                "congested_buffer_percent",
                "clear_rtt_ms",
                "clear_loss_percent",
                "clear_buffer_percent",
                "rungs_per_step",
                "clear_samples_before_step_up",
            ],
        )?;
        let defaults = Self::default();
        let rungs = match object.get("rungs") {
            None => defaults.rungs.clone(),
            Some(Value::Array(items)) => {
                let mut rungs = Vec::new();
                for item in items {
                    let number = item.as_u64().ok_or_else(|| {
                        "the ladder rungs must be given as positive whole numbers".to_string()
                    })?;
                    let kbps = u32::try_from(number).map_err(|_| {
                        "the ladder rungs must fit in a 32-bit whole number".to_string()
                    })?;
                    validate_bitrate(kbps)?;
                    rungs.push(kbps);
                }
                if rungs.is_empty() {
                    return Err("the ladder must hold at least one rung".into());
                }
                rungs
            }
            Some(other) => {
                return Err(format!(
                    "the ladder field 'rungs' must be a list, not {}",
                    describe_value(other)
                ))
            }
        };
        let rung = match object.get("rung") {
            None => defaults.rung,
            Some(Value::Number(number)) => number
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| "the ladder rung must be a non-negative whole number".to_string())?,
            Some(other) => {
                return Err(format!(
                    "the ladder field 'rung' must be a whole number, not {}",
                    describe_value(other)
                ))
            }
        };
        let get_u32 = |key: &str, fallback: u32| -> R<u32> {
            match object.get(key) {
                None => Ok(fallback),
                Some(Value::Number(number)) => number
                    .as_u64()
                    .and_then(|value| u32::try_from(value).ok())
                    .ok_or_else(|| {
                        format!(
                            "the ladder field '{key}' must be a non-negative 32-bit whole number"
                        )
                    }),
                Some(other) => Err(format!(
                    "the ladder field '{key}' must be a whole number, not {}",
                    describe_value(other)
                )),
            }
        };
        let get_percent = |key: &str, fallback: f64| -> R<f64> {
            match object.get(key) {
                None => Ok(fallback),
                Some(Value::Number(number)) => {
                    let v = number.as_f64().ok_or_else(|| {
                        format!("the ladder field '{key}' must be a finite number")
                    })?;
                    validate_percentage(v, key)
                }
                Some(other) => Err(format!(
                    "the ladder field '{key}' must be a number, not {}",
                    describe_value(other)
                )),
            }
        };
        let record = Self {
            rungs,
            rung,
            congested_rtt_ms: get_u32("congested_rtt_ms", defaults.congested_rtt_ms)?,
            congested_loss_percent: get_percent(
                "congested_loss_percent",
                defaults.congested_loss_percent,
            )?,
            congested_buffer_percent: get_percent(
                "congested_buffer_percent",
                defaults.congested_buffer_percent,
            )?,
            clear_rtt_ms: get_u32("clear_rtt_ms", defaults.clear_rtt_ms)?,
            clear_loss_percent: get_percent("clear_loss_percent", defaults.clear_loss_percent)?,
            clear_buffer_percent: get_percent(
                "clear_buffer_percent",
                defaults.clear_buffer_percent,
            )?,
            rungs_per_step: get_u32("rungs_per_step", defaults.rungs_per_step)?,
            clear_samples_before_step_up: get_u32(
                "clear_samples_before_step_up",
                defaults.clear_samples_before_step_up,
            )?,
        };
        let _ = record.to_controller(record.rung)?;
        Ok(record)
    }

    fn to_state_value(&self) -> Value {
        json!({
            "rungs": self.rungs,
            "rung": self.rung,
            "congested_rtt_ms": self.congested_rtt_ms,
            "congested_loss_percent": self.congested_loss_percent,
            "congested_buffer_percent": self.congested_buffer_percent,
            "clear_rtt_ms": self.clear_rtt_ms,
            "clear_loss_percent": self.clear_loss_percent,
            "clear_buffer_percent": self.clear_buffer_percent,
            "rungs_per_step": self.rungs_per_step,
            "clear_samples_before_step_up": self.clear_samples_before_step_up,
        })
    }

    fn to_public_value(&self) -> Value {
        json!({
            "rungs": self.rungs,
            "rung": self.rung,
            "bitrate_kbps": self.rungs.get(self.rung).copied().unwrap_or(0),
            "congested_rtt_ms": self.congested_rtt_ms,
            "congested_loss_percent": self.congested_loss_percent,
            "congested_buffer_percent": self.congested_buffer_percent,
            "clear_rtt_ms": self.clear_rtt_ms,
            "clear_loss_percent": self.clear_loss_percent,
            "clear_buffer_percent": self.clear_buffer_percent,
            "rungs_per_step": self.rungs_per_step,
            "clear_samples_before_step_up": self.clear_samples_before_step_up,
        })
    }

    fn to_controller(&self, start_rung: usize) -> R<DynamicBitrateController> {
        let ladder = BitrateLadder::new(self.rungs.clone())?;
        let congested = CongestionLevels::new(
            self.congested_rtt_ms,
            self.congested_loss_percent,
            self.congested_buffer_percent,
        );
        let clear = CongestionLevels::new(
            self.clear_rtt_ms,
            self.clear_loss_percent,
            self.clear_buffer_percent,
        );
        let policy = CongestionPolicy::new(
            congested,
            clear,
            self.rungs_per_step,
            self.clear_samples_before_step_up,
        )?;
        DynamicBitrateController::new(ladder, policy, start_rung)
    }
}

/// The backoff as the operation holds it.
#[derive(Clone, Debug, PartialEq)]
pub struct ReconnectRecord {
    pub max_attempts: Option<u32>,
    pub initial_delay_ms: u64,
    pub growth: f64,
    pub max_delay_ms: Option<u64>,
    pub jitter_ratio: f64,
    pub seed: u64,
}

impl Default for ReconnectRecord {
    fn default() -> Self {
        Self {
            max_attempts: None,
            initial_delay_ms: 1000,
            growth: 2.0,
            max_delay_ms: None,
            jitter_ratio: 0.2,
            seed: 0,
        }
    }
}

impl ReconnectRecord {
    fn from_value(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("the backoff must be given as an object")?;
        reject_unknown_keys(
            object,
            "backoff",
            &[
                "max_attempts",
                "initial_delay_ms",
                "growth",
                "max_delay_ms",
                "jitter_ratio",
                "seed",
            ],
        )?;
        let defaults = Self::default();
        let get_u64 = |key: &str, fallback: u64| -> R<u64> {
            match object.get(key) {
                None => Ok(fallback),
                Some(Value::Number(number)) => number.as_u64().ok_or_else(|| {
                    format!("the backoff field '{key}' must be a non-negative whole number")
                }),
                Some(other) => Err(format!(
                    "the backoff field '{key}' must be a whole number, not {}",
                    describe_value(other)
                )),
            }
        };
        let get_u64_or_null = |key: &str, fallback: Option<u64>| -> R<Option<u64>> {
            match object.get(key) {
                None => Ok(fallback),
                Some(Value::Null) => Ok(None),
                Some(Value::Number(number)) => number.as_u64().map(Some).ok_or_else(|| {
                    format!("the backoff field '{key}' must be a non-negative whole number")
                }),
                Some(other) => Err(format!(
                    "the backoff field '{key}' must be a whole number or null, not {}",
                    describe_value(other)
                )),
            }
        };
        let get_f64 = |key: &str, fallback: f64| -> R<f64> {
            match object.get(key) {
                None => Ok(fallback),
                Some(Value::Number(number)) => number
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| format!("the backoff field '{key}' must be a finite number")),
                Some(other) => Err(format!(
                    "the backoff field '{key}' must be a number, not {}",
                    describe_value(other)
                )),
            }
        };
        let max_attempts =
            match get_u64_or_null("max_attempts", defaults.max_attempts.map(u64::from))? {
                None => None,
                Some(v) => Some(u32::try_from(v).map_err(|_| {
                    "the backoff field 'max_attempts' exceeds 32-bit range".to_string()
                })?),
            };
        let record = Self {
            max_attempts,
            initial_delay_ms: get_u64("initial_delay_ms", defaults.initial_delay_ms)?,
            growth: get_f64("growth", defaults.growth)?,
            max_delay_ms: get_u64_or_null("max_delay_ms", defaults.max_delay_ms)?,
            jitter_ratio: get_f64("jitter_ratio", defaults.jitter_ratio)?,
            seed: get_u64("seed", defaults.seed)?,
        };
        let _ = record.to_policy()?;
        Ok(record)
    }

    fn to_state_value(&self) -> Value {
        json!({
            "max_attempts": self.max_attempts,
            "initial_delay_ms": self.initial_delay_ms,
            "growth": self.growth,
            "max_delay_ms": self.max_delay_ms,
            "jitter_ratio": self.jitter_ratio,
            "seed": self.seed,
        })
    }

    fn to_public_value(&self) -> Value {
        json!({
            "max_attempts": self.max_attempts,
            "initial_delay_ms": self.initial_delay_ms,
            "growth": self.growth,
            "max_delay_ms": self.max_delay_ms,
            "jitter_ratio": self.jitter_ratio,
        })
    }

    fn to_policy(&self) -> R<ReconnectPolicy> {
        ReconnectPolicy::new(
            self.max_attempts,
            self.initial_delay_ms,
            self.growth,
            self.max_delay_ms,
            self.jitter_ratio,
        )
    }
}

/// The fan-out totals as the operation holds them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FanoutCounters {
    pub frames_published: u64,
    pub bytes_published: u64,
    pub wire_bytes_published: u64,
    /// How many fan-outs in a row reached every destination without a
    /// refusal; the automatic adaptation steps the ladder up on this count.
    pub clean_fanouts: u32,
    /// How many fan-outs in a row met a refusal; the automatic adaptation
    /// steps the ladder down when this climbs.
    pub congested_fanouts: u32,
}

impl FanoutCounters {
    fn from_value(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("the fan-out totals must be given as an object")?;
        reject_unknown_keys(
            object,
            "fan-out totals",
            &[
                "frames_published",
                "bytes_published",
                "wire_bytes_published",
                "clean_fanouts",
                "congested_fanouts",
            ],
        )?;
        let get_u64 = |key: &str| -> R<u64> {
            match object.get(key) {
                None => Ok(0),
                Some(Value::Number(number)) => number.as_u64().ok_or_else(|| {
                    format!("the fan-out field '{key}' must be a non-negative whole number")
                }),
                Some(other) => Err(format!(
                    "the fan-out field '{key}' must be a whole number, not {}",
                    describe_value(other)
                )),
            }
        };
        let get_u32 = |key: &str| -> R<u32> {
            get_u64(key)?
                .try_into()
                .map_err(|_| format!("the fan-out field '{key}' is too large"))
        };
        Ok(Self {
            frames_published: get_u64("frames_published")?,
            bytes_published: get_u64("bytes_published")?,
            wire_bytes_published: get_u64("wire_bytes_published")?,
            clean_fanouts: get_u32("clean_fanouts")?,
            congested_fanouts: get_u32("congested_fanouts")?,
        })
    }

    fn to_value(&self) -> Value {
        json!({
            "frames_published": self.frames_published,
            "bytes_published": self.bytes_published,
            "wire_bytes_published": self.wire_bytes_published,
            "clean_fanouts": self.clean_fanouts,
            "congested_fanouts": self.congested_fanouts,
        })
    }
}

/// Persisted runtime control state driven by live hotkey dispatches.
#[derive(Clone, Debug, PartialEq)]
pub struct HotkeyRuntimeState {
    pub focused: bool,
    pub recording_active: bool,
    pub streaming_active: bool,
    pub replay_active: bool,
    pub source_muted: bool,
    pub talking: bool,
    pub muted: bool,
    pub held: Vec<String>,
    pub dispatches: u64,
    pub last_action: String,
}

impl Default for HotkeyRuntimeState {
    fn default() -> Self {
        Self {
            focused: true,
            recording_active: false,
            streaming_active: false,
            replay_active: false,
            source_muted: false,
            talking: false,
            muted: false,
            held: Vec::new(),
            dispatches: 0,
            last_action: String::new(),
        }
    }
}

impl HotkeyRuntimeState {
    fn from_value(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("the hotkey runtime state must be given as an object")?;
        reject_unknown_keys(
            object,
            "hotkey runtime state",
            &[
                "focused",
                "recording_active",
                "streaming_active",
                "replay_active",
                "source_muted",
                "talking",
                "muted",
                "held",
                "dispatches",
                "last_action",
            ],
        )?;
        let defaults = Self::default();
        let get_bool = |key: &str, fallback: bool| -> R<bool> {
            match object.get(key) {
                None => Ok(fallback),
                Some(Value::Bool(flag)) => Ok(*flag),
                Some(other) => Err(format!(
                    "the hotkey state field '{key}' must be true or false, not {}",
                    describe_value(other)
                )),
            }
        };
        let held = match object.get("held") {
            None => Vec::new(),
            Some(Value::Array(items)) => {
                let mut out = Vec::new();
                for item in items {
                    let chord = item
                        .as_str()
                        .ok_or("the hotkey state field 'held' must contain chord names")?;
                    out.push(normalize_chord(chord)?);
                }
                out
            }
            Some(other) => {
                return Err(format!(
                    "the hotkey state field 'held' must be a list, not {}",
                    describe_value(other)
                ))
            }
        };
        let dispatches = match object.get("dispatches") {
            None => 0,
            Some(Value::Number(number)) => number.as_u64().ok_or_else(|| {
                "the hotkey state field 'dispatches' must be a non-negative whole number"
                    .to_string()
            })?,
            Some(other) => {
                return Err(format!(
                    "the hotkey state field 'dispatches' must be a whole number, not {}",
                    describe_value(other)
                ))
            }
        };
        let last_action = match object.get("last_action") {
            None => String::new(),
            Some(Value::String(text)) => {
                if text.chars().any(char::is_control) {
                    return Err(
                        "the hotkey state field 'last_action' must not carry control characters"
                            .into(),
                    );
                }
                text.clone()
            }
            Some(other) => {
                return Err(format!(
                    "the hotkey state field 'last_action' must be a string, not {}",
                    describe_value(other)
                ))
            }
        };
        Ok(Self {
            focused: get_bool("focused", defaults.focused)?,
            recording_active: get_bool("recording_active", defaults.recording_active)?,
            streaming_active: get_bool("streaming_active", defaults.streaming_active)?,
            replay_active: get_bool("replay_active", defaults.replay_active)?,
            source_muted: get_bool("source_muted", defaults.source_muted)?,
            talking: get_bool("talking", defaults.talking)?,
            muted: get_bool("muted", defaults.muted)?,
            held,
            dispatches,
            last_action,
        })
    }

    fn to_value(&self) -> Value {
        json!({
            "focused": self.focused,
            "recording_active": self.recording_active,
            "streaming_active": self.streaming_active,
            "replay_active": self.replay_active,
            "source_muted": self.source_muted,
            "talking": self.talking,
            "muted": self.muted,
            "held": self.held,
            "dispatches": self.dispatches,
            "last_action": self.last_action,
        })
    }
}

/// The persisted state of the operation.
#[derive(Clone, Debug, PartialEq)]
pub struct OperationState {
    pub version: u32,
    pub next_id: u32,
    pub targets: Vec<TargetRecord>,
    pub templates: Vec<TemplateRecord>,
    pub vcam: VcamRecord,
    pub hotkeys: Vec<HotkeyRecord>,
    pub hotkey_state: HotkeyRuntimeState,
    pub ladder: LadderRecord,
    pub reconnect: ReconnectRecord,
    pub fanout: FanoutCounters,
}

impl Default for OperationState {
    fn default() -> Self {
        Self {
            version: 1,
            next_id: 1,
            targets: Vec::new(),
            templates: Vec::new(),
            vcam: VcamRecord::default(),
            hotkeys: Vec::new(),
            hotkey_state: HotkeyRuntimeState::default(),
            ladder: LadderRecord::default(),
            reconnect: ReconnectRecord::default(),
            fanout: FanoutCounters::default(),
        }
    }
}

impl OperationState {
    /// Read the persisted state using default safety ceilings.
    pub fn from_value(value: &Value) -> R<Self> {
        Self::from_value_with_limits(value, StreamingLimits::default())
    }

    /// Read the persisted state using the supplied runtime limits. Every
    /// section is optional and a missing section falls back to its default;
    /// a section the program does not know is refused.
    pub fn from_value_with_limits(value: &Value, limits: StreamingLimits) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("the streaming_outputs state must be an object")?;
        reject_unknown_keys(
            object,
            "streaming_outputs state",
            &[
                "version",
                "next_id",
                "targets",
                "templates",
                "vcam",
                "hotkeys",
                "hotkey_state",
                "ladder",
                "reconnect",
                "fanout",
            ],
        )?;
        let version = match object.get("version") {
            None => 1,
            Some(Value::Number(number)) => number
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or("the streaming_outputs state version must be a whole number")?,
            Some(other) => {
                return Err(format!(
                    "the streaming_outputs state version must be a whole number, not {}",
                    describe_value(other)
                ))
            }
        };
        if version != 1 {
            return Err(format!(
                "the streaming_outputs state was written by version {version}, which this program does not read"
            ));
        }
        let next_id = match object.get("next_id") {
            None => 1,
            Some(Value::Number(number)) => number
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or("the streaming_outputs state next id must be a whole number")?,
            Some(other) => {
                return Err(format!(
                    "the streaming_outputs state next id must be a whole number, not {}",
                    describe_value(other)
                ))
            }
        };
        if next_id == 0 {
            return Err("the streaming_outputs state next_id must be at least 1".into());
        }
        let read_list = |key: &str| -> R<Vec<Value>> {
            match object.get(key) {
                None => Ok(Vec::new()),
                Some(Value::Array(items)) => Ok(items.clone()),
                Some(other) => Err(format!(
                    "the streaming_outputs state field '{key}' must be a list, not {}",
                    describe_value(other)
                )),
            }
        };
        let mut targets = Vec::new();
        for item in read_list("targets")? {
            let record = TargetRecord::from_value(&item)?;
            if targets.iter().any(|existing: &TargetRecord| {
                existing.id == record.id || existing.name.eq_ignore_ascii_case(&record.name)
            }) {
                return Err(format!(
                    "the streaming_outputs state holds the destination '{}' twice",
                    record.id
                ));
            }
            targets.push(record);
        }
        let mut templates = Vec::new();
        for item in read_list("templates")? {
            let record = TemplateRecord::from_value(&item)?;
            if templates
                .iter()
                .any(|existing: &TemplateRecord| existing.name == record.name)
            {
                return Err(format!(
                    "the streaming_outputs state holds the recording template '{}' twice",
                    record.name
                ));
            }
            templates.push(record);
        }
        let mut hotkeys = Vec::new();
        for item in read_list("hotkeys")? {
            let record = HotkeyRecord::from_value(&item)?;
            if hotkeys
                .iter()
                .any(|existing: &HotkeyRecord| existing.chord == record.chord)
            {
                return Err(format!(
                    "the streaming_outputs state holds the key '{}' twice",
                    record.chord
                ));
            }
            hotkeys.push(record);
        }
        let hotkey_state = match object.get("hotkey_state") {
            None => HotkeyRuntimeState::default(),
            Some(value) => HotkeyRuntimeState::from_value(value)?,
        };
        let vcam = match object.get("vcam") {
            None => VcamRecord::default(),
            Some(value) => VcamRecord::from_value_with_limits(value, limits)?,
        };
        let ladder = match object.get("ladder") {
            None => LadderRecord::default(),
            Some(value) => LadderRecord::from_value(value)?,
        };
        let reconnect = match object.get("reconnect") {
            None => ReconnectRecord::default(),
            Some(value) => ReconnectRecord::from_value(value)?,
        };
        let fanout = match object.get("fanout") {
            None => FanoutCounters::default(),
            Some(value) => FanoutCounters::from_value(value)?,
        };
        if ladder.rung >= ladder.rungs.len() {
            return Err("the streaming_outputs state ladder points past its last rung".into());
        }
        Ok(Self {
            version,
            next_id,
            targets,
            templates,
            vcam,
            hotkeys,
            hotkey_state,
            ladder,
            reconnect,
            fanout,
        })
    }

    /// Read the persisted state from its stored JSON text using default limits.
    pub fn from_text(text: &str) -> R<Self> {
        Self::from_text_with_limits(text, StreamingLimits::default())
    }

    /// Read the persisted state from its stored JSON text using the supplied
    /// runtime limits.
    pub fn from_text_with_limits(text: &str, limits: StreamingLimits) -> R<Self> {
        let trimmed = text.trim();
        let value: Value = serde_json::from_str(trimmed)
            .map_err(|reason| format!("the streaming_outputs state cannot be read: {reason}"))?;
        Self::from_value_with_limits(&value, limits)
    }

    /// The state as it is stored in `studio.json` — strictly free of plaintext
    /// stream keys.
    pub fn to_value(&self) -> Value {
        json!({
            "version": self.version,
            "next_id": self.next_id,
            "targets": self.targets.iter().map(TargetRecord::to_state_value).collect::<Vec<Value>>(),
            "templates": self.templates.iter().map(TemplateRecord::to_value).collect::<Vec<Value>>(),
            "vcam": self.vcam.to_value(),
            "hotkeys": self.hotkeys.iter().map(HotkeyRecord::to_state_value).collect::<Vec<Value>>(),
            "hotkey_state": self.hotkey_state.to_value(),
            "ladder": self.ladder.to_state_value(),
            "reconnect": self.reconnect.to_state_value(),
            "fanout": self.fanout.to_value(),
        })
    }

    /// The state as it is stored, as text.
    pub fn to_text(&self) -> String {
        self.to_value().to_string()
    }

    /// Extract every non-empty destination secret keyed by destination `id`
    /// for storage in the owner-only secret store.
    pub fn extract_secrets(&self) -> BTreeMap<String, String> {
        let mut secrets = BTreeMap::new();
        for target in &self.targets {
            if !target.stream_key.is_empty() {
                secrets.insert(target.id.clone(), target.stream_key.clone());
            }
            if !target.backup_stream_key.is_empty() {
                secrets.insert(target.backup_secret_key(), target.backup_stream_key.clone());
            }
        }
        secrets
    }

    /// Populate in-memory destination stream keys from the owner-only secret
    /// store without altering persisted metadata.
    pub fn hydrate_secrets(&mut self, secrets: &BTreeMap<String, String>) {
        for target in &mut self.targets {
            if let Some(secret) = secrets.get(&target.id) {
                if !secret.is_empty() {
                    target.stream_key = secret.clone();
                    target.has_stream_key = true;
                }
            }
            if let Some(secret) = secrets.get(&target.backup_secret_key()) {
                if !secret.is_empty() {
                    target.backup_stream_key = secret.clone();
                    target.has_backup_stream_key = true;
                }
            }
        }
    }

    /// A redactor that holds every key the state knows.
    pub fn redactor(&self) -> SecretRedactor {
        let mut redactor = SecretRedactor::new();
        for target in &self.targets {
            redactor.register(&target.stream_key);
            redactor.register(&target.backup_stream_key);
        }
        redactor
    }

    fn find_target(&self, id: &str) -> Option<&TargetRecord> {
        self.targets.iter().find(|target| target.id == id)
    }

    fn find_target_mut(&mut self, id: &str) -> Option<&mut TargetRecord> {
        self.targets.iter_mut().find(|target| target.id == id)
    }
}

/// Defense-in-depth redactor for any serialized `streaming_outputs` setting
/// text before returning it over CLI `--settings-get`, `--settings-describe`,
/// MCP `settings_get`, or JSON-RPC `settings.get` / `settings.describe`.
pub fn sanitize_state_text(raw: &str) -> String {
    let Ok(mut doc) = serde_json::from_str::<Value>(raw) else {
        return raw.to_string();
    };
    let mut changed = false;
    if let Some(targets) = doc.get_mut("targets").and_then(Value::as_array_mut) {
        for item in targets {
            if let Some(obj) = item.as_object_mut() {
                if let Some(removed) = obj.remove("stream_key") {
                    changed = true;
                    let non_empty = removed.as_str().is_some_and(|s| !s.is_empty());
                    if non_empty {
                        obj.insert("has_stream_key".into(), Value::Bool(true));
                    }
                }
                if let Some(removed) = obj.remove("backup_stream_key") {
                    changed = true;
                    let non_empty = removed.as_str().is_some_and(|s| !s.is_empty());
                    if non_empty {
                        obj.insert("has_backup_stream_key".into(), Value::Bool(true));
                    }
                }
            }
        }
    }
    if changed {
        doc.to_string()
    } else {
        raw.to_string()
    }
}

/// The result of one operation call: the response and the state to persist.
pub struct OperationOutput {
    pub response: Value,
    pub state: OperationState,
}

/// Prepared fan-out snapshot created under `studio.lock` before network I/O
/// begins, so long network sends never hold the settings lock or clobber
/// concurrent destination additions/removals.
#[derive(Clone, Debug)]
pub struct FanoutPlan {
    pub frames: u32,
    pub max_frames_limit: Option<u32>,
    pub yolo: bool,
    pub bitrate_kbps: u32,
    pub default_fps: u32,
    pub reconnect: ReconnectRecord,
    pub targets: Vec<TargetRecord>,
    pub stream_health: crate::stream_health::StreamHealthState,
    pub media_source: MediaSourceSelection,
}

/// Per-target delta recorded by [`execute_fanout`] and merged back under
/// `studio.lock` by [`commit_fanout`].
#[derive(Clone, Debug)]
pub struct TargetFanoutResult {
    pub id: String,
    pub name: String,
    pub state: ConnectionState,
    pub frames_sent: u64,
    pub bytes_sent: u64,
    pub wire_bytes: u64,
    pub applied_bitrate_kbps: u32,
    pub bitrate_adapted: bool,
    pub reconnect_attempts: u32,
    pub last_error: String,
    pub negotiation: Option<SinkNegotiation>,
    /// The endpoint the destination published through: "primary" or "backup".
    pub endpoint: String,
    /// The failover move the fan-out made, when it made one.
    pub failover_event: Option<String>,
    /// The failover record the fan-out leaves the destination holding.
    pub failover: FailoverRecord,
    /// How many pictures this fan-out's destination refused.
    pub dropped_frames: u64,
    /// The round-trip time the destination's transport measured, in
    /// milliseconds; zero when the transport measures none.
    pub rtt_ms: u64,
    pub health: Option<crate::stream_health::DestinationHealth>,
}

/// Completed network fan-out execution result ready to be merged atomically
/// into the latest persisted [`OperationState`].
#[derive(Clone, Debug)]
pub struct FanoutExecution {
    pub frames: u32,
    pub selected_count: usize,
    pub published: u64,
    pub bytes: u64,
    pub wire_bytes: u64,
    pub video_source: String,
    pub per_target: Vec<TargetFanoutResult>,
    pub refused: Vec<(String, String)>,
    pub telemetry: TelemetrySnapshot,
    /// Non-empty when 0 frames were delivered; callers persist failure state
    /// first and then surface this error truthfully.
    pub delivery_error: Option<String>,
    /// Actual encoder instances opened during this fan-out (when reported by
    /// the runtime).
    pub actual_encoders_opened: Option<usize>,
    /// Actual video frame encode invocations executed during this fan-out.
    pub actual_encode_calls: Option<u64>,
}

/// Run one action of the operation over the persisted state using the supplied
/// product runtime and default safety limits. Every secret known to the state
/// is redacted from the response.
pub fn operation_with_runtime(
    input: &Value,
    state: &OperationState,
    runtime: &dyn StreamingRuntime,
) -> R<OperationOutput> {
    operation_with_runtime_and_limits(input, state, runtime, StreamingLimits::default())
}

/// Run one action of the operation over the persisted state using the supplied
/// product runtime and runtime-configurable limits. Every secret known to the
/// state is redacted from the response.
pub fn operation_with_runtime_and_limits(
    input: &Value,
    state: &OperationState,
    runtime: &dyn StreamingRuntime,
    limits: StreamingLimits,
) -> R<OperationOutput> {
    let mut next_state = state.clone();
    let response = operation_with_runtime_mut_and_limits(input, &mut next_state, runtime, limits)?;
    Ok(OperationOutput {
        response,
        state: next_state,
    })
}

/// Run one action of the operation in place on `state` so failure state (such
/// as consecutive primary failover refusals when 0 frames publish) is always
/// retained on `state` even when the action returns `Err`.
pub fn operation_with_runtime_mut(
    input: &Value,
    state: &mut OperationState,
    runtime: &dyn StreamingRuntime,
) -> R<Value> {
    operation_with_runtime_mut_and_limits(input, state, runtime, StreamingLimits::default())
}

/// Run one action of the operation in place on `state` with explicit
/// runtime-configurable limits.
pub fn operation_with_runtime_mut_and_limits(
    input: &Value,
    state: &mut OperationState,
    runtime: &dyn StreamingRuntime,
    limits: StreamingLimits,
) -> R<Value> {
    let object = input
        .as_object()
        .ok_or("the streaming_outputs request must be an object")?;
    let action = match object.get("action") {
        Some(Value::String(text)) => text.as_str(),
        Some(other) => {
            return Err(format!(
                "the streaming_outputs action must be a string, not {}",
                describe_value(other)
            ))
        }
        None => return Err("the streaming_outputs action is required".into()),
    };
    validate_request(action, object)?;
    let response = match action {
        "add" => action_add(object, state, runtime.default_failover_policy())?,
        "remove" => action_remove(object, state)?,
        "list" => action_list(state),
        "status" => action_status(object, state, limits)?,
        "fanout" => {
            let plan = prepare_fanout_with_health_and_limits(
                input,
                state,
                &crate::stream_health::StreamHealthState::default(),
                limits,
            )?;
            let execution = execute_fanout_all(&plan, runtime)?;
            let response = commit_fanout(state, &execution);
            if let Some(err) = execution.delivery_error {
                return Err(err);
            }
            response
        }
        "rate_step" => action_rate_step(object, state)?,
        "reconnect" => action_reconnect(object, state)?,
        "record_template" => action_record_template(object, state)?,
        "vcam" => action_vcam(object, state, runtime, limits)?,
        "hotkey" => action_hotkey(object, state, runtime)?,
        "failover" => action_failover(object, state)?,
        _ => {
            return Err(format!(
                "the streaming_outputs action '{action}' is not known"
            ))
        }
    };
    let redactor = state.redactor();
    Ok(redact_value(&response, &redactor))
}

/// Take every secret the redactor holds out of a response, in every string it
/// carries.
fn redact_value(value: &Value, redactor: &SecretRedactor) -> Value {
    match value {
        Value::String(text) => Value::String(redactor.redact(text)),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| redact_value(item, redactor))
                .collect(),
        ),
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, item)| (key.clone(), redact_value(item, redactor)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// One destination as the panel shows it: every key taken out.
fn public_target(target: &TargetRecord, redactor: &SecretRedactor) -> Value {
    let mut value = target.to_state_value();
    let has_key = target.has_key();
    let masked = if has_key {
        if target.stream_key.is_empty() {
            "[redacted]".to_string()
        } else {
            redactor.redact(&target.stream_key)
        }
    } else {
        String::new()
    };
    if let Some(object) = value.as_object_mut() {
        object.insert(
            "state_label".to_string(),
            Value::String(target.state.label().to_string()),
        );
        object.insert("stream_key".to_string(), Value::String(masked));
        object.insert("has_stream_key".to_string(), Value::Bool(has_key));
    }
    value
}

fn describe_value(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(_) => "a boolean".to_string(),
        Value::Number(_) => "a number".to_string(),
        Value::String(_) => "a string".to_string(),
        Value::Array(_) => "a list".to_string(),
        Value::Object(_) => "an object".to_string(),
    }
}

/// Split a destination url into the transport, the host, the port and the
/// application it publishes under. The transport is None when the url names
/// none and the port is None when the url names none.
fn split_destination_url(url: &str) -> R<(Option<StreamProtocol>, String, Option<u16>, String)> {
    let url = url.trim();
    if url.is_empty() {
        return Err("the destination url must not be empty".into());
    }
    if url
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
    {
        return Err(format!(
            "the destination '{url}' must not carry whitespace, backslashes or control characters"
        ));
    }
    let (scheme, rest) = match url.find("://") {
        Some(index) => (Some(&url[..index]), &url[index + 3..]),
        None => (None, url),
    };
    let protocol =
        match scheme {
            Some(text) => {
                let lower = text.trim().to_ascii_lowercase();
                let parsed = match lower.as_str() {
                    "whips" | "https" => Some(StreamProtocol::Whip),
                    _ => StreamProtocol::parse(&lower),
                };
                Some(parsed.ok_or_else(|| {
                    format!("the destination '{url}' carries an unknown transport")
                })?)
            }
            None => None,
        };
    let (authority, remainder) = match rest.find(|c| c == '/' || c == '?') {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, ""),
    };
    let application = remainder.trim_start_matches('/').to_string();
    let path_only = application.split('?').next().unwrap_or("");
    if path_only.split('/').any(|seg| seg == ".." || seg == ".") || application.contains("..") {
        return Err(format!(
            "the destination '{url}' must not carry '..' path traversal"
        ));
    }
    let (host, port_text) = if let Some(after_open) = authority.strip_prefix('[') {
        let close = after_open
            .find(']')
            .ok_or_else(|| format!("the destination '{url}' carries an unterminated IPv6 host"))?;
        let host = &authority[..=close + 1];
        let tail = &after_open[close + 1..];
        if tail.is_empty() {
            (host, None)
        } else if let Some(p) = tail.strip_prefix(':') {
            (host, Some(p))
        } else {
            return Err(format!(
                "the destination '{url}' carries an unreadable authority"
            ));
        }
    } else {
        match authority.split_once(':') {
            Some((h, p)) if !p.contains(':') => (h, Some(p)),
            Some(_) => {
                return Err(format!(
                    "the destination '{url}' must wrap an IPv6 address in brackets"
                ))
            }
            None => (authority, None),
        }
    };
    let port = match port_text {
        None => None,
        Some(text) => {
            let parsed: u16 = text
                .parse()
                .map_err(|_| format!("the destination '{url}' carries an unreadable port"))?;
            if parsed == 0 {
                return Err(format!(
                    "the destination '{url}' port must be between 1 and 65535"
                ));
            }
            Some(parsed)
        }
    };
    let clean_host = host.trim();
    if clean_host.is_empty()
        || clean_host == "[]"
        || clean_host.contains("..")
        || clean_host.chars().any(|c| c == '~' || c == '$' || c == '@')
    {
        return Err(format!("the destination '{url}' must name a valid host"));
    }
    Ok((protocol, clean_host.to_string(), port, application))
}

fn require_text(object: &Map<String, Value>, key: &str, action: &str) -> R<String> {
    match object.get(key) {
        Some(Value::String(text)) if !text.trim().is_empty() => {
            if text.chars().any(char::is_control) {
                return Err(format!(
                    "the streaming_outputs field '{key}' must not carry control characters"
                ));
            }
            Ok(text.trim().to_string())
        }
        Some(Value::String(_)) => Err(format!(
            "the streaming_outputs action '{action}' needs a '{key}' that is not empty"
        )),
        Some(other) => Err(format!(
            "the streaming_outputs action '{action}' needs a '{key}' string, not {}",
            describe_value(other)
        )),
        None => Err(format!(
            "the streaming_outputs action '{action}' needs a '{key}'"
        )),
    }
}

fn optional_text(object: &Map<String, Value>, key: &str) -> R<Option<String>> {
    match object.get(key) {
        None => Ok(None),
        Some(Value::String(text)) => {
            if text.chars().any(char::is_control) {
                return Err(format!(
                    "the streaming_outputs field '{key}' must not carry control characters"
                ));
            }
            Ok(Some(text.clone()))
        }
        Some(other) => Err(format!(
            "the streaming_outputs field '{key}' must be a string, not {}",
            describe_value(other)
        )),
    }
}

fn optional_nonempty_text(object: &Map<String, Value>, key: &str) -> R<Option<String>> {
    match optional_text(object, key)? {
        None => Ok(None),
        Some(text) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Err(format!(
                    "the streaming_outputs field '{key}' must not be empty"
                ));
            }
            Ok(Some(trimmed.to_string()))
        }
    }
}

fn optional_bool(object: &Map<String, Value>, key: &str) -> R<Option<bool>> {
    match object.get(key) {
        None => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(other) => Err(format!(
            "the streaming_outputs field '{key}' must be true or false, not {}",
            describe_value(other)
        )),
    }
}

fn optional_u32(object: &Map<String, Value>, key: &str) -> R<Option<u32>> {
    match object.get(key) {
        None => Ok(None),
        Some(Value::Number(number)) => number
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .map(Some)
            .ok_or_else(|| {
                format!("the streaming_outputs field '{key}' must be a non-negative 32-bit whole number")
            }),
        Some(other) => Err(format!(
            "the streaming_outputs field '{key}' must be a whole number, not {}",
            describe_value(other)
        )),
    }
}

fn optional_f64(object: &Map<String, Value>, key: &str) -> R<Option<f64>> {
    match object.get(key) {
        None => Ok(None),
        Some(Value::Number(number)) => number
            .as_f64()
            .filter(|v| v.is_finite())
            .map(Some)
            .ok_or_else(|| format!("the streaming_outputs field '{key}' must be a finite number")),
        Some(other) => Err(format!(
            "the streaming_outputs field '{key}' must be a number, not {}",
            describe_value(other)
        )),
    }
}

fn optional_u64(object: &Map<String, Value>, key: &str) -> R<Option<u64>> {
    match object.get(key) {
        None => Ok(None),
        Some(Value::Number(number)) => number.as_u64().map(Some).ok_or_else(|| {
            format!("the streaming_outputs field '{key}' must be a non-negative whole number")
        }),
        Some(other) => Err(format!(
            "the streaming_outputs field '{key}' must be a whole number, not {}",
            describe_value(other)
        )),
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_millis() as u64)
        .unwrap_or(0)
}

fn parse_media_source(object: &Map<String, Value>) -> R<MediaSourceSelection> {
    let source_path = optional_nonempty_text(object, "source")?;
    let test_pattern = optional_bool(object, "test_pattern")?;
    let media_source =
        optional_nonempty_text(object, "media_source")?.map(|s| s.to_ascii_lowercase());
    if let Some(ref mode) = media_source {
        if !matches!(mode.as_str(), "live_studio" | "media_file" | "test_pattern") {
            return Err(format!(
                "the streaming_outputs media_source '{mode}' is not known; use 'live_studio', 'media_file' or 'test_pattern'"
            ));
        }
    }
    if test_pattern == Some(true) && source_path.is_some() {
        return Err(
            "the streaming_outputs request cannot combine 'source' with 'test_pattern': true"
                .into(),
        );
    }
    match media_source.as_deref() {
        Some("test_pattern") => {
            if test_pattern == Some(false) {
                return Err(
                    "the streaming_outputs request contradicts 'media_source': 'test_pattern' with 'test_pattern': false"
                        .into(),
                );
            }
            if source_path.is_some() {
                return Err(
                    "the streaming_outputs request cannot combine 'source' with 'media_source': 'test_pattern'"
                        .into(),
                );
            }
            Ok(MediaSourceSelection::TestPattern)
        }
        Some("media_file") => {
            if test_pattern == Some(true) {
                return Err(
                    "the streaming_outputs request contradicts 'media_source': 'media_file' with 'test_pattern': true"
                        .into(),
                );
            }
            let path = source_path.ok_or(
                "the streaming_outputs media_source 'media_file' requires a 'source' path",
            )?;
            Ok(MediaSourceSelection::MediaFile(path))
        }
        Some("live_studio") => {
            if test_pattern == Some(true) {
                return Err(
                    "the streaming_outputs request contradicts 'media_source': 'live_studio' with 'test_pattern': true"
                        .into(),
                );
            }
            if source_path.is_some() {
                return Err(
                    "the streaming_outputs request cannot combine 'source' with 'media_source': 'live_studio'"
                        .into(),
                );
            }
            Ok(MediaSourceSelection::LiveStudio)
        }
        _ => {
            if test_pattern == Some(true) {
                Ok(MediaSourceSelection::TestPattern)
            } else if let Some(path) = source_path {
                Ok(MediaSourceSelection::MediaFile(path))
            } else {
                Ok(MediaSourceSelection::LiveStudio)
            }
        }
    }
}

/// Add a destination.
fn action_add(
    object: &Map<String, Value>,
    state: &mut OperationState,
    default_failover: FailoverPolicy,
) -> R<Value> {
    let name =
        validate_identifier_token(&require_text(object, "name", "add")?, "destination name")?;
    let url = require_text(object, "url", "add")?;
    let explicit_protocol = match optional_nonempty_text(object, "protocol")? {
        None => None,
        Some(text) => Some(
            StreamProtocol::parse(&text)
                .ok_or_else(|| format!("the streaming_outputs protocol '{text}' is not known"))?,
        ),
    };
    let stream_key = optional_text(object, "stream_key")?.unwrap_or_default();
    let enabled = optional_bool(object, "enabled")?.unwrap_or(true);
    let id = match optional_nonempty_text(object, "id")? {
        None => {
            let id = format!("d{}", state.next_id);
            state.next_id = state
                .next_id
                .checked_add(1)
                .ok_or("destination id counter overflowed")?;
            id
        }
        Some(text) => validate_identifier_token(&text, "destination id")?,
    };
    if state.targets.iter().any(|target| target.id == id) {
        return Err(format!("a destination with the id '{id}' is already held"));
    }
    if state
        .targets
        .iter()
        .any(|target| target.name.eq_ignore_ascii_case(&name))
    {
        return Err(format!("a destination named '{name}' is already held"));
    }
    let (url_protocol, _, _, _) = split_destination_url(&url)?;
    if let (Some(explicit), Some(from_url)) = (explicit_protocol, url_protocol) {
        if explicit != from_url {
            return Err(format!(
                "the destination url transport '{}' does not match protocol '{}'",
                from_url.id(),
                explicit.id()
            ));
        }
    }
    let protocol = explicit_protocol
        .or(url_protocol)
        .unwrap_or(StreamProtocol::Rtmp);
    let bitrate_kbps = match optional_u32(object, "bitrate_kbps")? {
        None => 0,
        Some(v) => validate_bitrate(v)?,
    };
    let width = match optional_u32(object, "width")? {
        None => 0,
        Some(v) => validate_dimension(v, "width")?,
    };
    let height = match optional_u32(object, "height")? {
        None => 0,
        Some(v) => validate_dimension(v, "height")?,
    };
    if (width == 0) != (height == 0) {
        return Err("the destination width and height must be supplied together".into());
    }
    let frame_rate = match optional_u32(object, "frame_rate")? {
        None => 0,
        Some(v) => validate_frame_rate(v)?,
    };
    let codec = match optional_nonempty_text(object, "codec")? {
        None => "h264".to_string(),
        Some(text) => validate_codec(&text)?,
    };
    let keyframe_interval_seconds = match optional_u32(object, "keyframe_interval_seconds")? {
        None => 2,
        Some(v) => validate_keyframe_interval(v)?,
    };
    let audio_tracks = match optional_u32(object, "audio_tracks")? {
        None => 2,
        Some(v) => validate_audio_tracks(v, protocol)?,
    };
    let backup_url = optional_text(object, "backup_url")?.unwrap_or_default();
    let backup_url = backup_url.trim().to_string();
    if !backup_url.is_empty() {
        let (backup_protocol, _, _, _) = split_destination_url(&backup_url)?;
        if let Some(from_url) = backup_protocol {
            if from_url != protocol {
                return Err(format!(
                    "the destination backup url transport '{}' does not match protocol '{}'",
                    from_url.id(),
                    protocol.id()
                ));
            }
        }
    }
    let backup_stream_key = optional_text(object, "backup_stream_key")?.unwrap_or_default();
    let mut failover_policy = default_failover;
    if let Some(failback) = optional_nonempty_text(object, "failback")? {
        failover_policy.failback = FailbackPolicy::parse(&failback.to_ascii_lowercase())
            .ok_or_else(|| {
                format!(
                    "the streaming_outputs failback policy '{failback}' is not known; use 'auto' or 'manual'"
                )
            })?;
    }
    if let Some(promote) = optional_u32(object, "promote_after_failures")? {
        if promote == 0 {
            return Err(
                "the streaming_outputs field 'promote_after_failures' must be at least 1".into(),
            );
        }
        failover_policy.promote_after_failures = promote;
    }
    if let Some(hold) = optional_u64(object, "hold_ms")? {
        failover_policy.hold_ms = hold;
    }
    failover_policy.validate()?;
    let has_stream_key = !stream_key.is_empty();
    let has_backup_stream_key = !backup_stream_key.is_empty();
    let backup_stream_key_ref = if has_backup_stream_key {
        format!("secret:streaming_outputs/{id}.backup")
    } else {
        String::new()
    };
    let record = TargetRecord {
        id,
        name,
        protocol,
        url,
        stream_key,
        has_stream_key,
        enabled,
        bitrate_kbps,
        width,
        height,
        frame_rate,
        codec,
        keyframe_interval_seconds,
        audio_tracks,
        state: ConnectionState::Disconnected,
        frames_sent: 0,
        bytes_sent: 0,
        wire_bytes: 0,
        reconnect_attempts: 0,
        reconnect_at_ms: 0,
        last_error: String::new(),
        backup_url,
        backup_stream_key,
        has_backup_stream_key,
        backup_stream_key_ref,
        failover_policy,
        failover: FailoverRecord::default(),
        dropped_frames: 0,
        rtt_ms: 0,
    };
    let _ = record.to_stream_target(state.ladder.rungs[state.ladder.rung])?;
    if record.has_backup() {
        let _ = record
            .active_record()
            .to_stream_target(state.ladder.rungs[state.ladder.rung])?;
    }
    let mut redactor = state.redactor();
    redactor.register(&record.stream_key);
    redactor.register(&record.backup_stream_key);
    let value = public_target(&record, &redactor);
    state.targets.push(record);
    Ok(json!({
        "action": "add",
        "target": value,
        "count": state.targets.len(),
    }))
}

/// Promote, fail back, or report where a destination stands in its failover.
fn action_failover(object: &Map<String, Value>, state: &mut OperationState) -> R<Value> {
    let id = validate_identifier_token(&require_text(object, "id", "failover")?, "destination id")?;
    let command = match optional_nonempty_text(object, "command")? {
        None => "status".to_string(),
        Some(text) => {
            let lower = text.to_ascii_lowercase();
            if !FAILOVER_COMMANDS.contains(&lower.as_str()) {
                return Err(format!(
                    "the streaming_outputs failover command '{text}' is not known; use 'promote', 'failback' or 'status'"
                ));
            }
            lower
        }
    };
    let index = state
        .targets
        .iter()
        .position(|target| target.id == id)
        .ok_or_else(|| format!("no destination named '{id}' is held"))?;
    if let Some(failback) = optional_nonempty_text(object, "failback")? {
        state.targets[index].failover_policy.failback =
            FailbackPolicy::parse(&failback.to_ascii_lowercase()).ok_or_else(|| {
                format!(
                    "the streaming_outputs failback policy '{failback}' is not known; use 'auto' or 'manual'"
                )
            })?;
    }
    if let Some(promote) = optional_u32(object, "promote_after_failures")? {
        if promote == 0 {
            return Err(
                "the streaming_outputs field 'promote_after_failures' must be at least 1".into(),
            );
        }
        state.targets[index].failover_policy.promote_after_failures = promote;
    }
    if let Some(hold) = optional_u64(object, "hold_ms")? {
        state.targets[index].failover_policy.hold_ms = hold;
    }
    state.targets[index].failover_policy.validate()?;
    let has_backup = state.targets[index].has_backup();
    if command == "promote" && !has_backup {
        return Err(format!(
            "the destination '{id}' carries no backup endpoint to promote"
        ));
    }
    if command == "failback" && state.targets[index].failover.active != FailoverEndpoint::Backup {
        return Err(format!(
            "the destination '{id}' already publishes through its primary endpoint"
        ));
    }
    let mut record = state.targets[index].failover.clone();
    let decision = decide(
        has_backup,
        &mut record,
        &state.targets[index].failover_policy,
        None,
        None,
        now_ms(),
        Some(command.as_str()),
    );
    if command != "status" {
        state.targets[index].failover = record.clone();
    }
    let share = encoder_share_plan(&state.targets);
    Ok(json!({
        "action": "failover",
        "id": id,
        "command": command,
        "endpoint": record.active.id(),
        "endpoint_label": record.active.label(),
        "has_backup": has_backup,
        "changed": decision.changed,
        "event": decision.event.as_ref().map(FailoverEvent::describe),
        "failovers": record.failovers,
        "failbacks": record.failbacks,
        "primary_failures": record.primary_failures,
        "last_reason": record.last_reason,
        "policy": state.targets[index].failover_policy.to_value(),
        "encoder_sharing": share.to_value(),
    }))
}

/// The encoder-sharing plan over every held destination.
fn encoder_share_plan(targets: &[TargetRecord]) -> EncoderSharePlan {
    let members: Vec<(String, EncoderSignature)> = targets
        .iter()
        .map(|target| (target.id.clone(), target.encoder_signature()))
        .collect();
    plan_encoder_sharing(&members)
}

/// Take a destination out.
fn action_remove(object: &Map<String, Value>, state: &mut OperationState) -> R<Value> {
    let id = match optional_nonempty_text(object, "id")? {
        None => None,
        Some(text) => Some(validate_identifier_token(&text, "destination id")?),
    };
    let name = match optional_nonempty_text(object, "name")? {
        None => None,
        Some(text) => Some(validate_identifier_token(&text, "destination name")?),
    };
    let index = if let Some(ref id_val) = id {
        state.targets.iter().position(|target| &target.id == id_val)
    } else if let Some(ref name_val) = name {
        state
            .targets
            .iter()
            .position(|target| target.name.eq_ignore_ascii_case(name_val))
    } else {
        return Err("the streaming_outputs action 'remove' needs an id or a name".into());
    };
    let Some(index) = index else {
        let wanted = id.as_deref().or(name.as_deref()).unwrap_or("");
        return Err(format!("no destination named '{wanted}' is held"));
    };
    let removed = state.targets.remove(index);
    let mut redactor = state.redactor();
    redactor.register(&removed.stream_key);
    Ok(json!({
        "action": "remove",
        "removed": public_target(&removed, &redactor),
        "count": state.targets.len(),
    }))
}

/// List every destination.
fn action_list(state: &OperationState) -> Value {
    let redactor = state.redactor();
    json!({
        "action": "list",
        "targets": state
            .targets
            .iter()
            .map(|target| public_target(target, &redactor))
            .collect::<Vec<Value>>(),
        "count": state.targets.len(),
    })
}

/// Report where the destinations stand.
fn action_status(
    object: &Map<String, Value>,
    state: &OperationState,
    limits: StreamingLimits,
) -> R<Value> {
    let id = match optional_nonempty_text(object, "id")? {
        None => None,
        Some(text) => Some(validate_identifier_token(&text, "destination id")?),
    };
    let redactor = state.redactor();
    if let Some(id) = id {
        let target = state
            .find_target(&id)
            .ok_or_else(|| format!("no destination named '{id}' is held"))?;
        return Ok(json!({
            "action": "status",
            "target": public_target(target, &redactor),
            "count": state.targets.len(),
            "limits": limits.to_value(),
        }));
    }
    Ok(json!({
        "action": "status",
        "targets": state
            .targets
            .iter()
            .map(|target| public_target(target, &redactor))
            .collect::<Vec<Value>>(),
        "count": state.targets.len(),
        "live_count": state.targets.iter().filter(|target| target.state.is_live()).count(),
        "vcam": state.vcam.to_value(),
        "ladder": state.ladder.to_public_value(),
        "reconnect": state.reconnect.to_public_value(),
        "fanout": state.fanout.to_value(),
        "limits": limits.to_value(),
        "encoder_sharing": encoder_share_plan(&state.targets).to_value(),
    }))
}

/// Validate a `fanout` request and snapshot the selected targets with their
/// hydrated secrets so network I/O runs cleanly outside `studio.lock`.
pub fn prepare_fanout(input: &Value, state: &OperationState) -> R<FanoutPlan> {
    prepare_fanout_with_health_and_limits(
        input,
        state,
        &crate::stream_health::StreamHealthState::default(),
        StreamingLimits::default(),
    )
}

/// Validate a `fanout` request and snapshot the selected targets alongside the
/// active `stream_health` monitors using default limits.
pub fn prepare_fanout_with_health(
    input: &Value,
    state: &OperationState,
    health: &crate::stream_health::StreamHealthState,
) -> R<FanoutPlan> {
    let global_yolo = crate::memory_budget::shared_config().mode.is_yolo();
    prepare_fanout_with_policy(input, state, health, None, global_yolo)
}

/// Validate a `fanout` request and snapshot the selected targets alongside the
/// active `stream_health` monitors and runtime-configurable limits so live
/// transport telemetry drives real ABR bitrate adaptation during the publish run.
pub fn prepare_fanout_with_health_and_limits(
    input: &Value,
    state: &OperationState,
    health: &crate::stream_health::StreamHealthState,
    limits: StreamingLimits,
) -> R<FanoutPlan> {
    prepare_fanout_with_policy(
        input,
        state,
        health,
        limits.effective_max_fanout_frames(),
        limits.yolo,
    )
}

/// Validate a `fanout` request with explicit runtime frame-limit and YOLO
/// policy. A configured positive limit (`stream.fanout_max_frames`,
/// `stream.max_fanout_frames`, or per-request `max_frames`) bounds `frames`
/// outside YOLO mode; setting it to `0` or enabling YOLO (`yolo: true` or
/// `memory_budget.mode=yolo`) lifts the frame ceiling completely.
pub fn prepare_fanout_with_policy(
    input: &Value,
    state: &OperationState,
    health: &crate::stream_health::StreamHealthState,
    configured_max_frames: Option<u32>,
    global_yolo: bool,
) -> R<FanoutPlan> {
    let object = input
        .as_object()
        .ok_or("the streaming_outputs request must be an object")?;
    validate_request("fanout", object)?;
    let wanted: Option<Vec<String>> = match object.get("targets") {
        None => None,
        Some(Value::Array(items)) => {
            if items.is_empty() {
                return Err(
                    "the streaming_outputs field 'targets' must name at least one destination"
                        .into(),
                );
            }
            let mut ids = Vec::new();
            for item in items {
                let id = match item {
                    Value::String(text) => validate_identifier_token(text, "destination id")?,
                    Value::Object(row) => {
                        reject_unknown_keys(row, "fan-out target row", &["id"])?;
                        let text = match row.get("id") {
                            Some(Value::String(s)) => s,
                            Some(other) => {
                                return Err(format!(
                                    "the streaming_outputs fan-out target 'id' must be a string, not {}",
                                    describe_value(other)
                                ))
                            }
                            None => {
                                return Err(
                                    "the streaming_outputs fan-out targets must carry a destination id"
                                        .into(),
                                )
                            }
                        };
                        validate_identifier_token(text, "destination id")?
                    }
                    other => {
                        return Err(format!(
                            "the streaming_outputs fan-out targets must be given as names, not {}",
                            describe_value(other)
                        ))
                    }
                };
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            Some(ids)
        }
        Some(other) => {
            return Err(format!(
                "the streaming_outputs field 'targets' must be a list, not {}",
                describe_value(other)
            ))
        }
    };
    let frames = optional_u32(object, "frames")?.unwrap_or(1);
    if frames == 0 {
        return Err("the streaming_outputs fan-out 'frames' must be at least 1".into());
    }
    let request_yolo = optional_bool(object, "yolo")?.unwrap_or(false);
    let effective_yolo =
        request_yolo || global_yolo || crate::memory_budget::shared_config().mode.is_yolo();
    let request_max_frames = optional_u32(object, "max_frames")?;
    let effective_max_frames = if effective_yolo {
        None
    } else {
        match request_max_frames {
            Some(0) => None,
            Some(limit) => Some(limit),
            None => configured_max_frames.filter(|&limit| limit > 0),
        }
    };
    if let Some(limit) = effective_max_frames {
        if frames > limit {
            return Err(format!(
                "the streaming_outputs fan-out 'frames' ({frames}) exceeds the configured frame limit ({limit}); must be between 1 and {limit}; raise stream.fanout_max_frames or stream.max_fanout_frames, pass max_frames: 0, or enable YOLO mode"
            ));
        }
    }
    let targets: Vec<TargetRecord> = match &wanted {
        None => state
            .targets
            .iter()
            .filter(|target| target.enabled)
            .cloned()
            .collect(),
        Some(ids) => {
            let mut list = Vec::with_capacity(ids.len());
            for id in ids {
                let target = state
                    .targets
                    .iter()
                    .find(|target| &target.id == id)
                    .ok_or_else(|| format!("no destination named '{id}' is held"))?;
                list.push(target.clone());
            }
            list
        }
    };
    if targets.is_empty() {
        return Err("the streaming_outputs fan-out has no destination to publish to".into());
    }
    let bitrate_kbps = state.ladder.rungs[state.ladder.rung];
    for target in &targets {
        let _ = target.to_stream_target(bitrate_kbps)?;
    }
    let allow_test_pattern = optional_bool(object, "test_pattern")?.unwrap_or(false);
    let media_source = optional_nonempty_text(object, "source")?.map(std::path::PathBuf::from);
    if let Some(ref src) = media_source {
        if !src.is_file() {
            return Err(format!(
                "the streaming_outputs fan-out source '{}' does not exist or is not a file",
                src.display()
            ));
        }
    }
    let _ = state.reconnect.to_policy()?;
    let media_source = parse_media_source(object)?;
    Ok(FanoutPlan {
        frames,
        max_frames_limit: effective_max_frames,
        yolo: effective_yolo,
        bitrate_kbps,
        default_fps: state.vcam.frame_rate.max(1),
        reconnect: state.reconnect.clone(),
        targets,
        stream_health: health.clone(),
        media_source,
    })
}

/// Where one destination stands after the connection phase of a fan-out.
struct FanoutOutcome {
    /// The sink the destination publishes through, when one connected.
    sink: Option<Box<dyn FrameSink>>,
    /// The record whose endpoint connected.
    connected_record: Option<TargetRecord>,
    /// The failover record the destination now holds.
    record: FailoverRecord,
    /// The endpoint the destination publishes through, when one connected.
    endpoint: Option<FailoverEndpoint>,
    /// The failover move the fan-out made, when it made one.
    event: Option<FailoverEvent>,
    /// Why the destination refused, when none connected.
    error: Option<String>,
}

/// Execute a prepared fan-out over real parallel destination connections and
/// parallel multicore encoding/transmission without holding `studio.lock`.
///
/// Returns `Err` if 0 frames were published. Callers that must persist
/// per-target failover refusal counts even when 0 frames publish should call
/// [`execute_fanout_all`], commit the returned [`FanoutExecution`], and then
/// check `execution.delivery_error`.
pub fn execute_fanout(plan: &FanoutPlan, runtime: &dyn StreamingRuntime) -> R<FanoutExecution> {
    let execution = execute_fanout_all(plan, runtime)?;
    if let Some(err) = execution.delivery_error {
        return Err(err);
    }
    Ok(execution)
}

/// Execute a prepared fan-out and always return the [`FanoutExecution`] (with
/// `delivery_error: Some(...)` when 0 frames published) so every caller can
/// persist updated failover refusal counts and connection states on every path.
///
/// A destination that carries a backup endpoint and whose active endpoint
/// refuses the connection fails over to that backup inside this same
/// fan-out, and an established destination whose transport breaks mid-stream
/// fails over automatically inside [`FanOutManager::publish_with_failover`]:
/// the program keeps moving and only the refused destination moves.
pub fn execute_fanout_all(plan: &FanoutPlan, runtime: &dyn StreamingRuntime) -> R<FanoutExecution> {
    let mut manager = FanOutManager::new(ReconnectController::new(
        plan.reconnect.to_policy()?,
        plan.reconnect.seed,
    ));
    let mut redactor = SecretRedactor::new();
    for target in &plan.targets {
        redactor.register(&target.stream_key);
        redactor.register(&target.backup_stream_key);
    }

    let mut master_width = 0u32;
    let mut master_height = 0u32;
    for target in &plan.targets {
        master_width = master_width.max(target.effective_width());
        master_height = master_height.max(target.effective_height());
    }
    let master_width = master_width.max(16);
    let master_height = master_height.max(16);

    // Validate and capture the first program frame BEFORE opening network
    // sockets so missing live studio video refuses truthfully instead of
    // silently substituting a synthetic test pattern.
    let (first_frame, video_source) = runtime.capture_program_frame_with_source(
        0,
        master_width,
        master_height,
        &plan.media_source,
    )?;

    let mut health_state = plan.stream_health.clone();
    let mut initial_bitrates: BTreeMap<String, u32> = BTreeMap::new();
    let mut explicitly_watched: BTreeMap<String, bool> = BTreeMap::new();

    for target in &plan.targets {
        let base_bitrate = target.effective_bitrate(plan.bitrate_kbps);
        if let Some(existing) = health_state.destination(&target.id) {
            if existing.protocol == target.protocol {
                explicitly_watched.insert(target.id.clone(), true);
                initial_bitrates.insert(target.id.clone(), existing.monitor.kbps().max(1));
                continue;
            }
        }
        explicitly_watched.insert(target.id.clone(), false);
        initial_bitrates.insert(target.id.clone(), base_bitrate);
        let mut rungs = health_state.default_rungs.clone();
        if !rungs.contains(&base_bitrate) {
            rungs.push(base_bitrate);
        }
        rungs.sort_unstable();
        rungs.dedup();
        let _ = health_state.watch_with_step(
            &target.id,
            target.protocol,
            &target.url,
            Some(rungs.clone()),
            None,
            None,
        );
        if let Some(dest) = health_state.destination_mut(&target.id) {
            if let Some(idx) = dest.monitor.ladder().index_of(base_bitrate) {
                let _ = dest.monitor.set_current_rung(idx);
            }
        }
    }

    // The failover decision for every destination is taken before any socket
    // is opened: the record says which endpoint the destination tries first.
    let now = now_ms();
    let mut records: Vec<FailoverRecord> = plan
        .targets
        .iter()
        .map(|target| target.failover.clone())
        .collect();
    let first_attempts: Vec<ProbeOrder> = plan
        .targets
        .iter()
        .zip(&records)
        .map(|(target, record)| {
            probe_order(target.has_backup(), record, &target.failover_policy, now)
        })
        .collect();
    let attempt_records: Vec<TargetRecord> = plan
        .targets
        .iter()
        .zip(&first_attempts)
        .map(|(target, order)| match order {
            ProbeOrder::PrimaryFirst => target.clone(),
            ProbeOrder::BackupFirst => target.backup_record(),
        })
        .collect();

    // Connect all destinations concurrently over a bounded multicore worker
    // scope so one unreachable/slow peer cannot stall healthy peers.
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let connect_results: Vec<(usize, R<Box<dyn FrameSink>>)> = if plan.targets.len() <= 1
        || cores <= 1
    {
        attempt_records
            .iter()
            .enumerate()
            .map(|(idx, target)| {
                let bitrate = *initial_bitrates
                    .get(&target.id)
                    .unwrap_or(&target.effective_bitrate(plan.bitrate_kbps));
                let fps = target.effective_fps(plan.default_fps);
                (
                    idx,
                    runtime.connect_target_for_source(target, bitrate, fps, &plan.media_source),
                )
            })
            .collect()
    } else {
        let worker_count = cores.min(plan.targets.len());
        let queue: std::sync::Mutex<VecDeque<(usize, &TargetRecord)>> =
            std::sync::Mutex::new(attempt_records.iter().enumerate().collect());
        let out: std::sync::Mutex<Vec<(usize, R<Box<dyn FrameSink>>)>> =
            std::sync::Mutex::new(Vec::with_capacity(plan.targets.len()));
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| loop {
                    let next = {
                        let mut guard = queue.lock().unwrap_or_else(|e| e.into_inner());
                        guard.pop_front()
                    };
                    let Some((idx, target)) = next else {
                        break;
                    };
                    let bitrate = *initial_bitrates
                        .get(&target.id)
                        .unwrap_or(&target.effective_bitrate(plan.bitrate_kbps));
                    let fps = target.effective_fps(plan.default_fps);
                    let res =
                        runtime.connect_target_for_source(target, bitrate, fps, &plan.media_source);
                    let mut guard = out.lock().unwrap_or_else(|e| e.into_inner());
                    guard.push((idx, res));
                });
            }
        });
        let mut results = out.into_inner().unwrap_or_else(|e| e.into_inner());
        results.sort_by_key(|(idx, _)| *idx);
        results
    };
    let mut attempts: Vec<Option<R<Box<dyn FrameSink>>>> =
        (0..plan.targets.len()).map(|_| None).collect();
    for (idx, outcome) in connect_results {
        attempts[idx] = Some(outcome);
    }

    // Failover: a destination whose first endpoint refused is moved to the
    // other endpoint when it carries one, and the move is recorded.
    let mut outcomes: Vec<FanoutOutcome> = Vec::with_capacity(plan.targets.len());
    for idx in 0..plan.targets.len() {
        let target = &plan.targets[idx];
        let has_backup = target.has_backup();
        let policy = &target.failover_policy;
        let attempted_backup = first_attempts[idx] == ProbeOrder::BackupFirst;
        let attempt = attempts[idx]
            .take()
            .expect("every destination has a connection attempt");
        let bitrate = *initial_bitrates
            .get(&target.id)
            .unwrap_or(&target.effective_bitrate(plan.bitrate_kbps));
        let fps = target.effective_fps(plan.default_fps);
        match attempt {
            Ok(sink) => {
                // The endpoint took the stream: record its health and any
                // automatic failback the record was waiting for.
                let primary_observed = if attempted_backup { None } else { Some(true) };
                let decision = decide(
                    has_backup,
                    &mut records[idx],
                    policy,
                    primary_observed,
                    None,
                    now,
                    None,
                );
                let connected = if attempted_backup {
                    target.backup_record()
                } else {
                    target.clone()
                };
                outcomes.push(FanoutOutcome {
                    sink: Some(sink),
                    connected_record: Some(connected),
                    record: records[idx].clone(),
                    endpoint: Some(decision.endpoint),
                    event: decision.event,
                    error: None,
                });
            }
            Err(first_reason) => {
                let mut event = None;
                let mut sink = None;
                let mut connected_record = None;
                let mut error = Some(first_reason.clone());
                if attempted_backup {
                    // The backup refused on its probe: the primary is the
                    // last resort even though the record still names the
                    // backup.
                    if let Ok(primary_sink) =
                        runtime.connect_target_for_source(target, bitrate, fps, &plan.media_source)
                    {
                        let reason = "the backup endpoint refused the connection; the primary endpoint carried the stream".to_string();
                        records[idx].active = FailoverEndpoint::Primary;
                        records[idx].primary_failures = 0;
                        records[idx].failbacks = records[idx].failbacks.saturating_add(1);
                        records[idx].last_reason = reason.clone();
                        records[idx].switched_at_ms = now;
                        event = Some(FailoverEvent::FailedBack { reason });
                        sink = Some(primary_sink);
                        connected_record = Some(target.clone());
                        error = None;
                    } else {
                        error = Some(format!(
                            "{first_reason}; the primary endpoint also refused the connection"
                        ));
                    }
                } else {
                    let decision = decide(
                        has_backup,
                        &mut records[idx],
                        policy,
                        Some(false),
                        None,
                        now,
                        None,
                    );
                    event = decision.event.clone();
                    if has_backup && decision.endpoint == FailoverEndpoint::Backup {
                        let backup = target.backup_record();
                        match runtime.connect_target_for_source(
                            &backup,
                            bitrate,
                            fps,
                            &plan.media_source,
                        ) {
                            Ok(backup_sink) => {
                                sink = Some(backup_sink);
                                connected_record = Some(backup);
                                error = None;
                            }
                            Err(backup_reason) => {
                                error = Some(format!(
                                    "{first_reason}; the backup endpoint also refused the connection: {backup_reason}"
                                ));
                            }
                        }
                    }
                }
                let endpoint = if sink.is_some() {
                    Some(records[idx].active)
                } else {
                    None
                };
                outcomes.push(FanoutOutcome {
                    sink,
                    connected_record,
                    record: records[idx].clone(),
                    endpoint,
                    event,
                    error,
                });
            }
        }
    }

    let mut refused: Vec<(String, String)> = Vec::new();
    let mut target_by_id: BTreeMap<String, &TargetRecord> = BTreeMap::new();

    for (idx, outcome) in outcomes.iter_mut().enumerate() {
        let target = &plan.targets[idx];
        target_by_id.insert(target.id.clone(), target);
        let bitrate = *initial_bitrates
            .get(&target.id)
            .unwrap_or(&target.effective_bitrate(plan.bitrate_kbps));
        let stream_target = target.to_stream_target(bitrate)?;
        let active_ep = outcome.endpoint.unwrap_or(outcome.record.active);
        match (outcome.sink.take(), outcome.connected_record.take()) {
            (Some(sink), Some(record)) => {
                let live_target = record.to_stream_target(bitrate)?;
                manager.add_target(live_target, sink)?;
                manager.set_failover(
                    &target.id,
                    target.has_backup(),
                    target.failover_policy.clone(),
                    outcome.record.clone(),
                    active_ep,
                    None,
                )?;
                manager.start(&target.id)?;
                manager.connected(&target.id)?;
            }
            _ => {
                let reason = outcome
                    .error
                    .take()
                    .unwrap_or_else(|| "the destination refused the connection".to_string());
                let clean = redactor.redact(&reason);
                manager.add_target(
                    stream_target,
                    Box::new(DisconnectedSink {
                        reason: clean.clone(),
                    }),
                )?;
                manager.set_failover(
                    &target.id,
                    target.has_backup(),
                    target.failover_policy.clone(),
                    outcome.record.clone(),
                    active_ep,
                    None,
                )?;
                manager.start(&target.id)?;
                manager.connection_failed(&target.id, &clean)?;
                refused.push((target.id.clone(), clean));
            }
        }
    }

    let mut telemetry =
        TelemetryAccumulator::new(TelemetryConfig::new(plan.frames as usize, 5_000, 0)?)?;
    let started = Instant::now();
    let mut published = 0u64;
    let mut bytes = 0u64;
    let mut wire_bytes = 0u64;
    let mut adapted_targets: BTreeMap<String, bool> = BTreeMap::new();

    let recover_mid_stream =
        |slot: &TargetSlot, endpoint: FailoverEndpoint| -> R<(StreamTarget, Box<dyn FrameSink>)> {
            let record = target_by_id
                .get(&slot.target.id)
                .copied()
                .ok_or_else(|| format!("unknown destination '{}'", slot.target.id))?;
            let chosen = match endpoint {
                FailoverEndpoint::Primary => record.clone(),
                FailoverEndpoint::Backup => {
                    if !record.has_backup() {
                        return Err(format!(
                            "destination '{}' carries no backup endpoint",
                            record.id
                        ));
                    }
                    record.backup_record()
                }
            };
            let bitrate = slot.target.settings.bitrate_kbps.max(1);
            let fps = chosen.effective_fps(plan.default_fps);
            let new_target = chosen.to_stream_target(bitrate)?;
            let new_sink =
                runtime.connect_target_for_source(&chosen, bitrate, fps, &plan.media_source)?;
            Ok((new_target, new_sink))
        };

    let mut first_frame_opt = Some(first_frame);
    if manager.live_count() > 0 {
        for sequence in 0..u64::from(plan.frames) {
            let frame_start = Instant::now();
            let frame = if let Some(f0) = first_frame_opt.take() {
                f0
            } else {
                runtime
                    .capture_program_frame_with_source(
                        sequence,
                        master_width,
                        master_height,
                        &plan.media_source,
                    )?
                    .0
            };
            let bytes_before: u64 = manager.targets().iter().map(|slot| slot.bytes_sent).sum();
            let report = manager.publish_with_failover(&frame, now_ms(), &recover_mid_stream);
            let bytes_after: u64 = manager.targets().iter().map(|slot| slot.bytes_sent).sum();
            let step_bytes = bytes_after.saturating_sub(bytes_before);
            let elapsed_ms = frame_start.elapsed().as_millis() as u64;
            published += report.delivered as u64;
            bytes += step_bytes;
            wire_bytes += report.wire_bytes;
            telemetry.record_frame(0, elapsed_ms, elapsed_ms);
            telemetry.record_encoded_bytes(step_bytes, started.elapsed().as_millis() as u64);
            if !report.refused.is_empty() {
                telemetry.record_dropped_frames(report.refused.len() as u64);
            }
            refused.extend(report.refused);

            // Live stream health telemetry -> ABR ladder -> live encoder bitrate update.
            let recorded_at_ms = now_ms();
            let mut bitrate_updates: Vec<(String, u32)> = Vec::new();
            for slot in manager.targets() {
                if !slot.state.is_live() {
                    continue;
                }
                let Some(counters) = slot.telemetry_counters() else {
                    continue;
                };
                if let Some(dest_health) = health_state.destination_mut(&slot.target.id) {
                    if let Ok((_, decision)) = dest_health.observe_counters(
                        &counters,
                        slot.frames_sent,
                        slot.wire_bytes,
                        recorded_at_ms,
                    ) {
                        if decision.kbps_after != slot.target.settings.bitrate_kbps {
                            bitrate_updates.push((slot.target.id.clone(), decision.kbps_after));
                        }
                    }
                }
            }
            for (target_id, next_kbps) in bitrate_updates {
                if manager.apply_bitrate(&target_id, next_kbps).is_ok() {
                    adapted_targets.insert(target_id, true);
                }
            }
        }
    }

    let delivery_error = if published == 0 {
        let detail = if refused.is_empty() {
            "no live destination accepted the stream".to_string()
        } else {
            refused
                .iter()
                .map(|(id, reason)| format!("{id}: {}", redactor.redact(reason)))
                .collect::<Vec<String>>()
                .join("; ")
        };
        Some(format!(
            "the streaming_outputs fan-out delivered 0 frames ({detail})"
        ))
    } else {
        None
    };

    let per_target: Vec<TargetFanoutResult> = plan
        .targets
        .iter()
        .enumerate()
        .filter_map(|(idx, target)| {
            let slot = manager.target(&target.id)?;
            let outcome = &outcomes[idx];
            // Mid-stream failover updates live directly on `slot`; take the
            // latest failover state, active endpoint, and event from `slot`
            // (falling back to the connection-setup outcome when no mid-stream
            // transition occurred).
            let final_failover = slot.failover.clone();
            let endpoint = slot.active_endpoint;
            let failover_event = slot
                .failover_events
                .last()
                .or(outcome.event.as_ref())
                .map(FailoverEvent::describe);
            let was_watched = explicitly_watched.get(&target.id).copied().unwrap_or(false);
            let adapted = adapted_targets.get(&target.id).copied().unwrap_or(false)
                || (was_watched
                    && slot.target.settings.bitrate_kbps
                        != target.effective_bitrate(plan.bitrate_kbps));
            let health = health_state
                .destination(&target.id)
                .filter(|d| d.samples_recorded > 0)
                .cloned();
            Some(TargetFanoutResult {
                id: target.id.clone(),
                name: target.name.clone(),
                state: slot.state,
                frames_sent: slot.frames_sent,
                bytes_sent: slot.bytes_sent,
                wire_bytes: slot.wire_bytes,
                applied_bitrate_kbps: slot.target.settings.bitrate_kbps,
                bitrate_adapted: adapted,
                reconnect_attempts: slot.attempt,
                last_error: slot.last_error.clone().unwrap_or_default(),
                negotiation: slot.negotiation(),
                endpoint: endpoint.id().to_string(),
                failover_event,
                failover: final_failover,
                dropped_frames: refused.iter().filter(|(id, _)| id == &target.id).count() as u64,
                rtt_ms: slot.network_rtt_ms().unwrap_or(0),
                health,
            })
        })
        .collect();

    // Flush all live sinks cleanly at end-of-stream so shared hardware
    // encoders emit trailing buffered frames to every destination before
    // transports close.
    manager.finish_all();

    let (actual_encoders_opened, actual_encode_calls) = match runtime.actual_encoder_stats() {
        Some((opened, calls)) => (Some(opened), Some(calls)),
        None => (None, None),
    };

    // Drop the manager before returning so every sink flushes and runs clean
    // session teardown (e.g., RFC 9725 DELETE on WHIP, AAC flush on RTMP).
    drop(manager);

    Ok(FanoutExecution {
        frames: plan.frames,
        selected_count: plan.targets.len(),
        published,
        bytes,
        wire_bytes,
        video_source,
        per_target,
        refused,
        telemetry: telemetry.snapshot(),
        delivery_error,
        actual_encoders_opened,
        actual_encode_calls,
    })
}

/// Merge live per-target health samples, ABR decisions, and adapted rungs
/// collected during [`execute_fanout`] into the persisted `StreamHealthState`.
pub fn merge_fanout_health(
    health_state: &mut crate::stream_health::StreamHealthState,
    execution: &FanoutExecution,
) {
    for result in &execution.per_target {
        if let Some(ref updated) = result.health {
            health_state
                .destinations
                .insert(updated.name.clone(), updated.clone());
        }
    }
}

/// Merge a completed [`FanoutExecution`] onto the latest locked
/// [`OperationState`] without clobbering concurrent target additions/removals,
/// and return the redacted response JSON.
pub fn commit_fanout(state: &mut OperationState, execution: &FanoutExecution) -> Value {
    let mut per_target_json = Vec::with_capacity(execution.per_target.len());
    let mut top_audio_source: Option<&str> = None;
    for result in &execution.per_target {
        if let Some(ref neg) = result.negotiation {
            if top_audio_source.is_none()
                || (top_audio_source == Some("disabled") && neg.audio_source != "disabled")
                || (top_audio_source == Some("digital_silence")
                    && matches!(
                        neg.audio_source.as_str(),
                        "live_studio_mixer" | "studio_replay_buffer" | "media_file"
                    ))
            {
                top_audio_source = Some(neg.audio_source.as_str());
            }
        }
        let mut entry = if let Some(target) = state.find_target_mut(&result.id) {
            target.frames_sent = target.frames_sent.saturating_add(result.frames_sent);
            target.bytes_sent = target.bytes_sent.saturating_add(result.bytes_sent);
            target.wire_bytes = target.wire_bytes.saturating_add(result.wire_bytes);
            target.state = result.state;
            target.last_error = result.last_error.clone();
            target.reconnect_attempts = result.reconnect_attempts;
            target.failover = result.failover.clone();
            target.dropped_frames = target.dropped_frames.saturating_add(result.dropped_frames);
            if result.rtt_ms > 0 {
                target.rtt_ms = result.rtt_ms;
            }
            if result.bitrate_adapted && result.applied_bitrate_kbps > 0 {
                target.bitrate_kbps = result.applied_bitrate_kbps;
            }
            json!({
                "id": target.id,
                "name": target.name,
                "state": target.state.id(),
                "state_label": target.state.label(),
                "frames_sent": target.frames_sent,
                "bytes_sent": target.bytes_sent,
                "wire_bytes": target.wire_bytes,
                "endpoint": result.endpoint,
                "failover": target.failover.to_value(),
                "dropped_frames": target.dropped_frames,
                "rtt_ms": target.rtt_ms,
                "applied_bitrate_kbps": result.applied_bitrate_kbps,
                "bitrate_adapted": result.bitrate_adapted,
            })
        } else {
            json!({
                "id": result.id,
                "name": result.name,
                "state": result.state.id(),
                "state_label": result.state.label(),
                "frames_sent": result.frames_sent,
                "bytes_sent": result.bytes_sent,
                "wire_bytes": result.wire_bytes,
                "endpoint": result.endpoint,
                "failover": result.failover.to_value(),
                "dropped_frames": result.dropped_frames,
                "rtt_ms": result.rtt_ms,
                "applied_bitrate_kbps": result.applied_bitrate_kbps,
                "bitrate_adapted": result.bitrate_adapted,
            })
        };
        if let (Some(obj), Some(event)) = (entry.as_object_mut(), result.failover_event.as_deref())
        {
            obj.insert("failover_event".into(), json!(event));
        }
        if let (Some(obj), Some(neg)) = (entry.as_object_mut(), result.negotiation.as_ref()) {
            obj.insert("codec".into(), json!(neg.codec));
            obj.insert("encoder".into(), json!(neg.encoder));
            obj.insert("rate_control".into(), json!(neg.rate_control));
            obj.insert("video_bitrate_kbps".into(), json!(neg.video_bitrate_kbps));
            obj.insert(
                "video_max_bitrate_kbps".into(),
                json!(neg.video_max_bitrate_kbps),
            );
            obj.insert("audio_bitrate_kbps".into(), json!(neg.audio_bitrate_kbps));
            obj.insert(
                "keyframe_interval_seconds".into(),
                json!(neg.keyframe_interval_seconds),
            );
            obj.insert(
                "hardware_accelerated".into(),
                json!(neg.hardware_accelerated),
            );
            obj.insert("audio_source".into(), json!(neg.audio_source));
            obj.insert(
                "audio_tracks_configured".into(),
                json!(neg.audio_tracks_configured),
            );
            obj.insert(
                "audio_tracks_transmitted".into(),
                json!(neg.audio_tracks_transmitted),
            );
            if neg.encoder_instance_id > 0 {
                obj.insert("encoder_instance_id".into(), json!(neg.encoder_instance_id));
                obj.insert("shared_encoder".into(), json!(neg.shared_encoder));
            }
        }
        if let (Some(obj), Some(health)) = (entry.as_object_mut(), result.health.as_ref()) {
            obj.insert(
                "stream_health".into(),
                json!({
                    "samples_recorded": health.samples_recorded,
                    "rung": health.monitor.rung(),
                    "rungs": health.monitor.ladder().rungs(),
                    "rungs_per_step": health.monitor.rungs_per_step(),
                    "kbps": health.monitor.kbps(),
                    "step_downs": health.monitor.step_downs(),
                    "step_ups": health.monitor.step_ups(),
                    "latest": health.ring.latest().map(crate::stream_health::HealthSample::to_json),
                }),
            );
        }
        per_target_json.push(entry);
    }
    state.fanout.frames_published = state
        .fanout
        .frames_published
        .saturating_add(execution.published);
    state.fanout.bytes_published = state.fanout.bytes_published.saturating_add(execution.bytes);
    state.fanout.wire_bytes_published = state
        .fanout
        .wire_bytes_published
        .saturating_add(execution.wire_bytes);

    // Automatic bitrate adaptation on network congestion: a fan-out in which
    // a destination refused a picture or a connection is congestion, and the
    // ladder steps down; fan-outs that reach every destination step it back
    // up once the clear count reaches the ladder's own threshold.
    let mut rate_adaptation: Option<Value> = None;
    if execution.refused.is_empty() && !execution.per_target.is_empty() {
        state.fanout.congested_fanouts = 0;
        state.fanout.clean_fanouts = state.fanout.clean_fanouts.saturating_add(1);
        let threshold = state.ladder.clear_samples_before_step_up.max(1);
        if state.fanout.clean_fanouts >= threshold
            && state.ladder.rung + 1 < state.ladder.rungs.len()
        {
            let step = state.ladder.rungs_per_step.max(1) as usize;
            state.ladder.rung = (state.ladder.rung + step).min(state.ladder.rungs.len() - 1);
            state.fanout.clean_fanouts = 0;
            rate_adaptation = Some(json!({
                "direction": "up",
                "rung": state.ladder.rung,
                "bitrate_kbps": state.ladder.rungs[state.ladder.rung],
            }));
        }
    } else {
        state.fanout.clean_fanouts = 0;
        state.fanout.congested_fanouts = state.fanout.congested_fanouts.saturating_add(1);
        if state.ladder.rung > 0 {
            let step = state.ladder.rungs_per_step.max(1) as usize;
            state.ladder.rung = state.ladder.rung.saturating_sub(step);
            rate_adaptation = Some(json!({
                "direction": "down",
                "rung": state.ladder.rung,
                "bitrate_kbps": state.ladder.rungs[state.ladder.rung],
            }));
        }
    }

    let coverage = execution.published as f64
        / (execution.selected_count.max(1) as f64 * f64::from(execution.frames.max(1)))
        * 100.0;
    let snap = &execution.telemetry;
    let redactor = state.redactor();
    let selected_targets: Vec<TargetRecord> = execution
        .per_target
        .iter()
        .filter_map(|r| state.find_target(&r.id).cloned())
        .collect();
    let mut share_value = encoder_share_plan(&selected_targets).to_value();
    if let Some(share_obj) = share_value.as_object_mut() {
        if let Some(opened) = execution.actual_encoders_opened {
            share_obj.insert("actual_encoders_opened".into(), json!(opened));
            share_obj.insert(
                "actual_saved_encoders".into(),
                json!(selected_targets.len().saturating_sub(opened)),
            );
        }
        if let Some(calls) = execution.actual_encode_calls {
            share_obj.insert("actual_encode_calls".into(), json!(calls));
        }
    }

    let mut response = json!({
        "action": "fanout",
        "frames": execution.frames,
        "published": execution.published,
        "bytes": execution.bytes,
        "wire_bytes": execution.wire_bytes,
        "video_source": execution.video_source,
        "diagnostic_test_pattern": execution.video_source == "test_pattern",
        "coverage_percent": (coverage * 10.0).round() / 10.0,
        "video_source": execution.video_source,
        "targets": per_target_json,
        "refused": execution
            .refused
            .iter()
            .map(|(id, reason)| json!({"id": id, "reason": reason}))
            .collect::<Vec<Value>>(),
        "frames_published": state.fanout.frames_published,
        "bytes_published": state.fanout.bytes_published,
        "wire_bytes_published": state.fanout.wire_bytes_published,
        "rate_adaptation": rate_adaptation,
        "encoder_sharing": share_value,
        "telemetry": {
            "frame_time_ms": snap.frame_time_ms,
            "frame_time_p95_ms": snap.frame_time_p95_ms,
            "frame_time_p99_ms": snap.frame_time_p99_ms,
            "network_dropped_frames": snap.network_dropped_frames,
            "rolling_bitrate_kbps": snap.rolling_bitrate_kbps,
            "samples": snap.samples,
        },
    });
    if let (Some(obj), Some(src)) = (response.as_object_mut(), top_audio_source) {
        obj.insert("audio_source".into(), json!(src));
    }
    redact_value(&response, &redactor)
}

/// Walk the bitrate ladder one step.
fn action_rate_step(object: &Map<String, Value>, state: &mut OperationState) -> R<Value> {
    let direction = match optional_nonempty_text(object, "direction")? {
        None => None,
        Some(text) => {
            let lower = text.to_ascii_lowercase();
            match lower.as_str() {
                "up" | "down" => Some(lower),
                other => {
                    return Err(format!(
                        "the streaming_outputs rate direction '{other}' is not known"
                    ))
                }
            }
        }
    };
    let rung = optional_u32(object, "rung")?;
    let rtt_ms = optional_u32(object, "rtt_ms")?;
    let packet_loss = match optional_f64(object, "packet_loss_percent")? {
        None => None,
        Some(v) => Some(validate_percentage(v, "packet_loss_percent")?),
    };
    let send_buffer = match optional_f64(object, "send_buffer_percent")? {
        None => None,
        Some(v) => Some(validate_percentage(v, "send_buffer_percent")?),
    };
    if direction.is_none()
        && rung.is_none()
        && rtt_ms.is_none()
        && packet_loss.is_none()
        && send_buffer.is_none()
    {
        return Err(
            "the streaming_outputs action 'rate_step' needs a direction, a rung or a sample".into(),
        );
    }
    let sample_fields = usize::from(rtt_ms.is_some())
        + usize::from(packet_loss.is_some())
        + usize::from(send_buffer.is_some());
    if sample_fields != 0 && sample_fields != 3 {
        return Err(
            "the streaming_outputs rate sample must carry the round trip time, the packet loss and the send buffer together".into(),
        );
    }
    let previous_rung = state.ladder.rung;
    let previous_bitrate = state.ladder.rungs[previous_rung];
    let start_rung = rung
        .map(|value| {
            if value as usize >= state.ladder.rungs.len() {
                Err(format!(
                    "the streaming_outputs ladder rung '{value}' is past the last rung"
                ))
            } else {
                Ok(value as usize)
            }
        })
        .transpose()?
        .unwrap_or(previous_rung);
    let mut controller = state.ladder.to_controller(start_rung)?;
    let mut decision = RateDecision::Unchanged;
    if let (Some(rtt), Some(loss), Some(buffer)) = (rtt_ms, packet_loss, send_buffer) {
        let sample = NetworkSample {
            rtt_ms: rtt,
            packet_loss_percent: loss,
            send_buffer_percent: buffer,
            available_bitrate_kbps: state.ladder.rungs[start_rung],
        };
        decision = controller.on_sample(&sample);
    } else if let Some(direction) = direction {
        match direction.as_str() {
            "down" => {
                let sample = NetworkSample {
                    rtt_ms: state.ladder.congested_rtt_ms,
                    packet_loss_percent: state.ladder.congested_loss_percent,
                    send_buffer_percent: state.ladder.congested_buffer_percent,
                    available_bitrate_kbps: previous_bitrate,
                };
                decision = controller.on_sample(&sample);
            }
            _ => {
                for _ in 0..state.ladder.clear_samples_before_step_up.max(1) {
                    let sample = NetworkSample {
                        rtt_ms: 0,
                        packet_loss_percent: 0.0,
                        send_buffer_percent: 0.0,
                        available_bitrate_kbps: previous_bitrate,
                    };
                    decision = controller.on_sample(&sample);
                }
            }
        }
    }
    let new_rung = controller.current_rung();
    let new_bitrate = state.ladder.rungs[new_rung];
    state.ladder.rung = new_rung;
    let mut response = json!({
        "action": "rate_step",
        "previous_rung": previous_rung,
        "previous_bitrate_kbps": previous_bitrate,
        "rung": new_rung,
        "bitrate_kbps": new_bitrate,
    });
    if let Some(object) = response.as_object_mut() {
        object.insert("decision".to_string(), decision_value(decision));
    }
    Ok(response)
}

/// What the controller did with a sample, as it is reported.
fn decision_value(decision: RateDecision) -> Value {
    match decision {
        RateDecision::Unchanged => json!({"decision": "unchanged"}),
        RateDecision::SteppedDown { from_kbps, to_kbps } => json!({
            "decision": "stepped_down",
            "from_kbps": from_kbps,
            "to_kbps": to_kbps,
        }),
        RateDecision::SteppedUp { from_kbps, to_kbps } => json!({
            "decision": "stepped_up",
            "from_kbps": from_kbps,
            "to_kbps": to_kbps,
        }),
    }
}

/// The wait a dropped connection makes before it is tried again, driven
/// directly through `ReconnectController`.
fn action_reconnect(object: &Map<String, Value>, state: &mut OperationState) -> R<Value> {
    let id =
        validate_identifier_token(&require_text(object, "id", "reconnect")?, "destination id")?;
    let outcome = match optional_nonempty_text(object, "outcome")? {
        None => "failure".to_string(),
        Some(text) => match text.to_ascii_lowercase().as_str() {
            "failure" => "failure".to_string(),
            "success" => "success".to_string(),
            other => {
                return Err(format!(
                    "the streaming_outputs reconnect outcome '{other}' is not known"
                ))
            }
        },
    };
    let at_ms = optional_u64(object, "now_ms")?.unwrap_or_else(now_ms);
    let index = state
        .targets
        .iter()
        .position(|target| target.id == id)
        .ok_or_else(|| format!("no destination named '{id}' is held"))?;
    let policy = state.reconnect.to_policy()?;
    if outcome == "success" {
        let target = &mut state.targets[index];
        target.state = ConnectionState::Live;
        target.reconnect_attempts = 0;
        target.reconnect_at_ms = 0;
        target.last_error = String::new();
        return Ok(json!({
            "action": "reconnect",
            "id": id,
            "outcome": "success",
            "state": ConnectionState::Live.id(),
            "state_label": ConnectionState::Live.label(),
            "attempts": 0,
        }));
    }
    let prior_attempts = state.targets[index].reconnect_attempts;
    let attempts = prior_attempts
        .checked_add(1)
        .ok_or("reconnect attempt counter overflowed")?;
    if let Some(max) = policy.max_attempts {
        if attempts >= max {
            let target = &mut state.targets[index];
            target.state = ConnectionState::Failed;
            target.reconnect_attempts = attempts;
            target.reconnect_at_ms = 0;
            target.last_error = format!("the destination was given up on after {attempts} tries");
            return Ok(json!({
                "action": "reconnect",
                "id": id,
                "outcome": "failure",
                "state": ConnectionState::Failed.id(),
                "state_label": ConnectionState::Failed.label(),
                "attempts": attempts,
                "given_up": true,
            }));
        }
    }
    let mut controller = ReconnectController::new(policy, state.reconnect.seed);
    let mut plan = controller.begin(&id, 0)?;
    let mut clock_ms = plan.at_ms;
    for _ in 0..prior_attempts {
        match controller.poll(&id, clock_ms)? {
            ReconnectPoll::Due(due) => {
                let next_wait = controller
                    .states
                    .get(&id)
                    .map(|s| s.delay_ms)
                    .unwrap_or(due.delay_ms);
                plan = ReconnectPlan {
                    attempt: due.attempt + 1,
                    delay_ms: next_wait,
                    at_ms: clock_ms.saturating_add(next_wait),
                };
                clock_ms = plan.at_ms;
            }
            ReconnectPoll::GivenUp {
                attempts: exhausted,
            } => {
                let target = &mut state.targets[index];
                target.state = ConnectionState::Failed;
                target.reconnect_attempts = exhausted;
                target.reconnect_at_ms = 0;
                target.last_error =
                    format!("the destination was given up on after {exhausted} tries");
                return Ok(json!({
                    "action": "reconnect",
                    "id": id,
                    "outcome": "failure",
                    "state": ConnectionState::Failed.id(),
                    "state_label": ConnectionState::Failed.label(),
                    "attempts": exhausted,
                    "given_up": true,
                }));
            }
            ReconnectPoll::Waiting => {}
        }
    }
    let delay_ms = plan.delay_ms;
    let at = at_ms.saturating_add(delay_ms);
    let target = &mut state.targets[index];
    target.state = ConnectionState::Reconnecting;
    target.reconnect_attempts = attempts;
    target.reconnect_at_ms = at;
    target.last_error = format!("the connection was lost, the next try is in {delay_ms} ms");
    Ok(json!({
        "action": "reconnect",
        "id": id,
        "outcome": "failure",
        "state": ConnectionState::Reconnecting.id(),
        "state_label": ConnectionState::Reconnecting.label(),
        "attempts": attempts,
        "delay_ms": delay_ms,
        "at_ms": at,
        "given_up": false,
    }))
}

fn ensure_recording_target_available(file_name: &str) -> R<()> {
    let local = Path::new(file_name);
    if std::fs::symlink_metadata(local).is_ok() {
        return Err(format!(
            "recording output '{file_name}' already exists or is a symbolic link"
        ));
    }
    if let Some(dir) = std::env::var_os("DISC_LIBRARY_DATA") {
        let in_data = Path::new(&dir).join(file_name);
        if std::fs::symlink_metadata(&in_data).is_ok() {
            return Err(format!(
                "recording output '{file_name}' already exists or is a symbolic link"
            ));
        }
    }
    Ok(())
}

/// Name, check or render a recording file template.
fn action_record_template(object: &Map<String, Value>, state: &mut OperationState) -> R<Value> {
    let remove = optional_bool(object, "remove")?.unwrap_or(false);
    let render = optional_bool(object, "render")?.unwrap_or(false);
    if remove && render {
        return Err(
            "the streaming_outputs action 'record_template' cannot remove and render at once"
                .into(),
        );
    }
    let name = match optional_nonempty_text(object, "name")? {
        None => "default".to_string(),
        Some(text) => validate_identifier_token(&text, "recording template name")?,
    };
    if remove {
        let index = state
            .templates
            .iter()
            .position(|template| template.name == name)
            .ok_or_else(|| format!("no recording template named '{name}' is held"))?;
        let removed = state.templates.remove(index);
        return Ok(json!({
            "action": "record_template",
            "removed": removed.to_value(),
            "count": state.templates.len(),
        }));
    }
    if render {
        let template = state
            .templates
            .iter()
            .find(|template| template.name == name)
            .ok_or_else(|| format!("no recording template named '{name}' is held"))?;
        let parsed = FileNameTemplate::parse(&template.pattern)?;
        let context = TemplateContext {
            date: optional_text(object, "date")?.unwrap_or_default(),
            time: optional_text(object, "time")?.unwrap_or_default(),
            scene: optional_text(object, "scene_name")?.unwrap_or_default(),
            profile: optional_text(object, "profile")?.unwrap_or_default(),
            title: optional_text(object, "title")?.unwrap_or_default(),
            extension: optional_text(object, "ext")?.unwrap_or_else(|| "mp4".to_string()),
        };
        let file_name = parsed.render(&context)?;
        ensure_recording_target_available(&file_name)?;
        return Ok(json!({
            "action": "record_template",
            "rendered": file_name,
            "template": template.to_value(),
        }));
    }
    match object.get("pattern") {
        Some(Value::String(pattern)) if !pattern.trim().is_empty() => {
            if pattern.chars().any(char::is_control) {
                return Err(
                    "the streaming_outputs field 'pattern' must not carry control characters"
                        .into(),
                );
            }
            FileNameTemplate::parse(pattern.trim())?;
            let record = TemplateRecord {
                name: name.clone(),
                pattern: pattern.trim().to_string(),
            };
            match state.templates.iter().position(|held| held.name == name) {
                Some(index) => state.templates[index] = record.clone(),
                None => state.templates.push(record.clone()),
            }
            Ok(json!({
                "action": "record_template",
                "template": record.to_value(),
                "tokens": ["date", "time", "scene", "profile", "title", "ext"],
                "count": state.templates.len(),
            }))
        }
        Some(Value::String(_)) => {
            Err("the streaming_outputs field 'pattern' must not be empty".into())
        }
        Some(other) => Err(format!(
            "the streaming_outputs field 'pattern' must be a string, not {}",
            describe_value(other)
        )),
        None => Ok(json!({
            "action": "record_template",
            "templates": state
                .templates
                .iter()
                .map(TemplateRecord::to_value)
                .collect::<Vec<Value>>(),
            "count": state.templates.len(),
        })),
    }
}

/// Set up the camera the program hands pictures to, or hand it a picture.
fn action_vcam(
    object: &Map<String, Value>,
    state: &mut OperationState,
    runtime: &dyn StreamingRuntime,
    limits: StreamingLimits,
) -> R<Value> {
    let publish = optional_bool(object, "publish")?.unwrap_or(false);
    let allow_test_pattern = optional_bool(object, "test_pattern")?.unwrap_or(false);
    let media_source = optional_nonempty_text(object, "source")?.map(std::path::PathBuf::from);
    if let Some(ref src) = media_source {
        if !src.is_file() {
            return Err(format!(
                "the streaming_outputs virtual camera source '{}' does not exist or is not a file",
                src.display()
            ));
        }
    }
    let width = match optional_u32(object, "width")? {
        None => None,
        Some(v) => Some(validate_dimension(v, "width")?),
    };
    let height = match optional_u32(object, "height")? {
        None => None,
        Some(v) => Some(validate_dimension(v, "height")?),
    };
    let frame_rate = match optional_u32(object, "frame_rate")? {
        None => None,
        Some(v) => Some(validate_frame_rate(v)?),
    };
    let buffer_frames = match optional_u32(object, "buffer_frames")? {
        None => None,
        Some(v) => {
            if v == 0 {
                return Err(
                    "the streaming_outputs field 'buffer_frames' must be at least 1".into(),
                );
            }
            if let Some(limit) = limits.effective_max_buffer_frames() {
                if v > limit {
                    return Err(format!(
                        "the streaming_outputs field 'buffer_frames' must be between 1 and {limit}"
                    ));
                }
            }
            Some(v)
        }
    };
    let preferred_format = match optional_nonempty_text(object, "preferred_format")? {
        None => None,
        Some(text) => Some(
            PixelFormat::parse(&text)
                .ok_or_else(|| format!("the streaming_outputs layout '{text}' is not known"))?,
        ),
    };
    let supported_formats: Option<Vec<PixelFormat>> = match object.get("supported_formats") {
        None => None,
        Some(Value::Array(items)) => {
            if items.is_empty() {
                return Err("the camera must be able to take at least one layout".into());
            }
            let mut formats = Vec::new();
            for item in items {
                let text = match item {
                    Value::String(text) => text.trim().to_string(),
                    Value::Object(row) => {
                        reject_unknown_keys(row, "camera layout row", &["format"])?;
                        match row.get("format") {
                            Some(Value::String(s)) => s.trim().to_string(),
                            Some(other) => {
                                return Err(format!(
                                    "the streaming_outputs camera layout 'format' must be a string, not {}",
                                    describe_value(other)
                                ))
                            }
                            None => {
                                return Err(
                                    "the streaming_outputs camera layouts must carry a layout name"
                                        .into(),
                                )
                            }
                        }
                    }
                    other => {
                        return Err(format!(
                            "the streaming_outputs layouts must be given as names, not {}",
                            describe_value(other)
                        ))
                    }
                };
                if text.is_empty() {
                    return Err(
                        "the streaming_outputs camera layouts must carry a layout name".into(),
                    );
                }
                let format = PixelFormat::parse(&text)
                    .ok_or_else(|| format!("the streaming_outputs layout '{text}' is not known"))?;
                if !formats.contains(&format) {
                    formats.push(format);
                }
            }
            Some(formats)
        }
        Some(other) => {
            return Err(format!(
                "the streaming_outputs field 'supported_formats' must be a list, not {}",
                describe_value(other)
            ))
        }
    };
    if let Some(value) = width {
        state.vcam.width = value;
    }
    if let Some(value) = height {
        state.vcam.height = value;
    }
    if let Some(value) = frame_rate {
        state.vcam.frame_rate = value;
    }
    if let Some(value) = buffer_frames {
        state.vcam.buffer_frames = value as usize;
    }
    let explicit_supported = supported_formats.is_some();
    if let Some(formats) = supported_formats {
        if preferred_format.is_none() && !formats.contains(&state.vcam.preferred_format) {
            state.vcam.preferred_format = formats[0];
        }
        state.vcam.supported_formats = formats;
    }
    if let Some(format) = preferred_format {
        if !explicit_supported && !state.vcam.supported_formats.contains(&format) {
            state.vcam.supported_formats.push(format);
        }
        state.vcam.preferred_format = format;
    }
    let request_yolo = optional_bool(object, "yolo")?.unwrap_or(false);
    let media_source = parse_media_source(object)?;
    let config = state.vcam.to_camera_config()?;
    if publish {
        if !request_yolo {
            if let Some(limit) = limits.effective_max_buffer_frames() {
                if config.buffer_frames > limit as usize {
                    return Err(format!(
                        "Camera buffer_frames exceeds the configured maximum of {limit}"
                    ));
                }
            }
        }
        let report = runtime.publish_vcam_with_source(&config, &media_source)?;
        state.vcam.published = report.accepted;
        Ok(json!({
            "action": "vcam",
            "published": report.accepted,
            "accepted": report.accepted,
            "overwrote": report.overwrote,
            "dropped_frames": report.dropped_frames,
            "frames_published": report.frames_published,
            "ring_depth": report.ring_depth,
            "sink_kind": report.sink_kind,
            "os_device": report.os_device,
            "os_sink_active": report.os_sink_active,
            "sink_status": report.sink_status,
            "source": report.source,
            "diagnostic_test_pattern": report.source == "test_pattern",
            "vcam": state.vcam.to_value(),
        }))
    } else {
        Ok(json!({
            "action": "vcam",
            "vcam": state.vcam.to_value(),
        }))
    }
}

/// Bind, unbind, trigger or list the keys that drive the program.
fn action_hotkey(
    object: &Map<String, Value>,
    state: &mut OperationState,
    runtime: &dyn StreamingRuntime,
) -> R<Value> {
    let chord = optional_nonempty_text(object, "chord")?;
    let remove = optional_bool(object, "remove")?.unwrap_or(false);
    let trigger = optional_bool(object, "trigger")?.unwrap_or(false);
    let explicit_focused = optional_bool(object, "focused")?;
    let pressed = optional_bool(object, "pressed")?.unwrap_or(true);
    if remove && trigger {
        return Err(
            "the streaming_outputs action 'hotkey' cannot remove and trigger at once".into(),
        );
    }
    let binding = optional_nonempty_text(object, "binding")?;
    let focus = match optional_nonempty_text(object, "focus")? {
        None => FocusPolicy::AlwaysActive,
        Some(text) => FocusPolicy::ALL
            .iter()
            .copied()
            .find(|candidate| candidate.id() == text)
            .ok_or_else(|| format!("the streaming_outputs focus '{text}' is not known"))?,
    };
    if let Some(f) = explicit_focused {
        state.hotkey_state.focused = f;
    }
    let Some(chord) = chord else {
        if remove || trigger || binding.is_some() {
            return Err("the streaming_outputs action 'hotkey' needs a 'chord'".into());
        }
        let mut engine = HotkeyEngine::new();
        engine.set_focused(state.hotkey_state.focused);
        for held in &state.hotkeys {
            if let Ok(action) = parse_hotkey_action(&held.binding) {
                if let Ok(bound) = HotkeyBinding::new(&held.chord, action, held.focus) {
                    let _ = engine.bind(bound);
                }
            }
        }
        let conflicts = engine.conflicts();
        return Ok(json!({
            "action": "hotkey",
            "bindings": state
                .hotkeys
                .iter()
                .map(HotkeyRecord::to_public_value)
                .collect::<Vec<Value>>(),
            "conflicts": conflicts
                .iter()
                .map(|conflict| json!({
                    "chord": conflict.chord,
                    "first": conflict.first.id(),
                    "second": conflict.second.id(),
                }))
                .collect::<Vec<Value>>(),
            "focused": state.hotkey_state.focused,
            "state": state.hotkey_state.to_value(),
            "count": state.hotkeys.len(),
        }));
    };
    let chord = normalize_chord(&chord)?;
    if remove {
        let index = state
            .hotkeys
            .iter()
            .position(|held| held.chord == chord)
            .ok_or_else(|| format!("no key bound to '{chord}' is held"))?;
        let removed = state.hotkeys.remove(index);
        state
            .hotkey_state
            .held
            .retain(|held_chord| held_chord != &chord);
        return Ok(json!({
            "action": "hotkey",
            "removed": removed.to_public_value(),
            "count": state.hotkeys.len(),
        }));
    }
    if trigger {
        let held = state
            .hotkeys
            .iter()
            .find(|held| held.chord == chord)
            .cloned()
            .ok_or_else(|| format!("no key bound to '{chord}' is held"))?;
        let action = parse_hotkey_action(&held.binding)
            .map_err(|reason| format!("the key '{chord}' cannot be triggered: {reason}"))?;
        let focused = explicit_focused.unwrap_or_else(|| {
            if state.hotkey_state.focused {
                runtime.default_focused()
            } else {
                false
            }
        });
        state.hotkey_state.focused = focused;

        let mut engine = HotkeyEngine::new();
        for other in &state.hotkeys {
            if let Ok(parsed) = parse_hotkey_action(&other.binding) {
                if let Ok(bound) = HotkeyBinding::new(&other.chord, parsed, other.focus) {
                    let _ = engine.bind(bound);
                }
            }
        }
        // Rehydrate currently held hold-actions before processing press/release.
        for previously_held in &state.hotkey_state.held {
            if let Some(rec) = state.hotkeys.iter().find(|h| &h.chord == previously_held) {
                if let Ok(act) = parse_hotkey_action(&rec.binding) {
                    if act.is_hold() {
                        engine.set_focused(match rec.focus {
                            FocusPolicy::OnlyWhenUnfocused => false,
                            FocusPolicy::AlwaysActive | FocusPolicy::OnlyWhenFocused => true,
                        });
                        let _ = engine.press(&rec.chord);
                    }
                }
            }
        }
        engine.set_focused(focused);
        let ambiguous = engine.is_ambiguous(&chord);
        let dispatch = if pressed {
            engine.press(&chord)
        } else {
            engine.release(&chord)
        };
        let Some(dispatch) = dispatch else {
            let audio = engine.audio_state();
            return Ok(json!({
                "action": "hotkey",
                "triggered": true,
                "pressed": pressed,
                "chord": chord,
                "binding": held.binding,
                "binding_label": action.label(),
                "focused": focused,
                "acted": false,
                "blocked_by_conflict": ambiguous,
                "blocked_by_focus": !ambiguous && pressed,
                "audio_state": {
                    "talking": audio.talking,
                    "muted": audio.muted,
                    "can_talk": audio.can_talk(),
                },
            }));
        };
        // Persist updated held chords and audio hold state.
        if action.is_hold() {
            if pressed {
                if !state.hotkey_state.held.contains(&chord) {
                    state.hotkey_state.held.push(chord.clone());
                }
            } else {
                state.hotkey_state.held.retain(|c| c != &chord);
            }
        }
        let audio = engine.audio_state();
        state.hotkey_state.talking = audio.talking;
        state.hotkey_state.muted = audio.muted;
        let report = runtime.dispatch_hotkey(&dispatch, state)?;
        if report.executed {
            state.hotkey_state.dispatches = state.hotkey_state.dispatches.saturating_add(1);
            state.hotkey_state.last_action = action.id().to_string();
        }
        return Ok(json!({
            "action": "hotkey",
            "triggered": true,
            "pressed": pressed,
            "chord": chord,
            "binding": held.binding,
            "binding_label": action.label(),
            "focused": focused,
            "acted": report.executed,
            "live_studio": report.live_studio,
            "summary": report.summary,
            "dispatched": report.details,
            "dispatches": state.hotkey_state.dispatches,
            "audio_state": {
                "talking": state.hotkey_state.talking,
                "muted": state.hotkey_state.muted,
                "can_talk": state.hotkey_state.talking && !state.hotkey_state.muted,
            },
        }));
    }
    let Some(binding) = binding else {
        return Err(
            "the streaming_outputs action 'hotkey' needs a binding, remove or trigger".into(),
        );
    };
    let action = parse_hotkey_action(&binding)?;
    if let Some(index) = state.hotkeys.iter().position(|held| held.chord == chord) {
        state.hotkeys[index] = HotkeyRecord {
            chord: chord.clone(),
            binding: action.id().to_string(),
            focus,
        };
    } else {
        state.hotkeys.push(HotkeyRecord {
            chord: chord.clone(),
            binding: action.id().to_string(),
            focus,
        });
    }
    let mut engine = HotkeyEngine::new();
    for held in &state.hotkeys {
        if let Ok(parsed) = parse_hotkey_action(&held.binding) {
            if let Ok(bound) = HotkeyBinding::new(&held.chord, parsed, held.focus) {
                let _ = engine.bind(bound);
            }
        }
    }
    let conflicts = engine.conflicts();
    Ok(json!({
        "action": "hotkey",
        "bound": {
            "chord": chord,
            "binding": action.id(),
            "binding_label": action.label(),
            "focus": focus.id(),
            "focus_label": focus.label(),
        },
        "conflicts": conflicts
            .iter()
            .map(|conflict| json!({
                "chord": conflict.chord,
                "first": conflict.first.id(),
                "second": conflict.second.id(),
            }))
            .collect::<Vec<Value>>(),
        "count": state.hotkeys.len(),
    }))
}

/// The action a binding name stands for. A binding is named by the action it
/// carries, written the way the program stores it or the way it is shown.
fn parse_hotkey_action(text: &str) -> R<HotkeyAction> {
    let text = text.trim();
    HotkeyAction::ALL
        .iter()
        .copied()
        .find(|action| {
            action.id().eq_ignore_ascii_case(text) || action.label().eq_ignore_ascii_case(text)
        })
        .ok_or_else(|| format!("the streaming_outputs action '{text}' is not known"))
}

#[cfg(test)]
mod streaming_limits_tests {
    use super::*;
    use crate::settings_registry::{SettingValue, SettingsRegistry};

    struct NoopRuntime;
    impl StreamingRuntime for NoopRuntime {
        fn connect_target(
            &self,
            _target: &TargetRecord,
            _bitrate_kbps: u32,
            _fps: u32,
        ) -> R<Box<dyn FrameSink>> {
            Err("noop runtime".into())
        }

        fn capture_program_frame(&self, sequence: u64, width: u32, height: u32) -> R<Frame> {
            let len = PixelFormat::frame_size(PixelFormat::I420, width, height)
                .ok_or("frame size overflow")?;
            Ok(Frame::new(
                sequence,
                width,
                height,
                PixelFormat::I420,
                vec![0u8; len],
            ))
        }

        fn publish_vcam(&self, config: &CameraConfig) -> R<VcamPublishReport> {
            Ok(VcamPublishReport {
                accepted: true,
                overwrote: false,
                dropped_frames: 0,
                frames_published: 1,
                ring_depth: 1.min(config.buffer_frames),
                sink_kind: "studio_ring".into(),
                os_device: None,
                os_sink_active: false,
                sink_status: "ok".into(),
                source: "test_pattern".into(),
            })
        }

        fn dispatch_hotkey(
            &self,
            _dispatch: &Dispatch,
            _state: &mut OperationState,
        ) -> R<HotkeyDispatchReport> {
            Err("noop runtime".into())
        }
    }

    fn state_with_target() -> OperationState {
        let state = OperationState::default();
        let out = operation_with_runtime(
            &json!({
                "action": "add",
                "id": "main",
                "name": "Main",
                "url": "rtmp://127.0.0.1:1935/live"
            }),
            &state,
            &NoopRuntime,
        )
        .expect("add target");
        out.state
    }

    #[test]
    fn camera_configuration_and_dropped_pictures_preserve_the_last_valid_ring() {
        let _owner = ProgramCameraLease::acquire();
        reset_live_vcam_ring();
        let config =
            CameraConfig::new(4, 2, 25, 2, PixelFormat::Rgba, vec![PixelFormat::Rgba]).unwrap();
        let publish = |config: &CameraConfig, at| {
            publish_live_vcam_frame_with_config(config, at, vec![128; 32], &[128; 32])
        };
        let first = publish(&config, 20).unwrap();
        assert!(first.accepted && !first.os_sink_active);
        assert_eq!(first.ring_depth, 1);
        for invalid in [
            CameraConfig {
                buffer_frames: 0,
                ..config.clone()
            },
            CameraConfig {
                fps: 0,
                ..config.clone()
            },
            CameraConfig {
                supported_formats: vec![PixelFormat::Nv12],
                ..config.clone()
            },
        ] {
            assert!(publish(&invalid, 60).is_err());
            assert_eq!(live_recorder_vcam_last_receipt().unwrap().pts_ms, 20);
        }
        let dropped = publish(&config, 22).unwrap();
        assert!(!dropped.accepted && !dropped.os_sink_active);
        assert_eq!((dropped.ring_depth, dropped.dropped_frames), (1, 1));
        let resumed = publish(&config, 60).unwrap();
        assert_eq!((resumed.ring_depth, resumed.frames_published), (2, 2));
        let bgra = [3, 14, 92, 255].repeat(8);
        let live = publish_recorder_frame(0, 4, 2, 25, 0, &bgra, 2).unwrap();
        assert!(live.accepted && !live.os_sink_active);
        let config = {
            let slot = shared_live_vcam_slot().lock().unwrap();
            let ring = slot.ring.as_ref().unwrap();
            assert_eq!(
                ring.camera.ring.back().unwrap().as_slice(),
                [92, 14, 3, 255].repeat(8)
            );
            ring.config.clone()
        };
        assert!(publish(&config, 1_000_000).unwrap().accepted);
        assert!(
            publish_recorder_frame(1, 4, 2, 25, 40, &bgra, 2)
                .unwrap()
                .accepted
        );
        drop(_owner);
        assert!(live_recorder_vcam_last_receipt().is_none());
    }

    #[test]
    fn limits_default_safe_and_configurable_and_uncapped_in_yolo() {
        let mut reg = SettingsRegistry::new();
        let def = StreamingLimits::from_registry(&reg);
        assert_eq!(def.max_buffer_frames, DEFAULT_MAX_BUFFER_FRAMES);
        assert_eq!(def.max_fanout_frames, DEFAULT_MAX_FANOUT_FRAMES);
        assert_eq!(def.effective_max_buffer_frames(), Some(1_024));
        assert_eq!(def.effective_max_fanout_frames(), Some(10_000));

        reg.set_user("stream.max_buffer_frames", SettingValue::Int(4_096))
            .unwrap();
        reg.set_user("stream.max_fanout_frames", SettingValue::Int(25_000))
            .unwrap();
        let raised = StreamingLimits::from_registry(&reg);
        assert_eq!(raised.effective_max_buffer_frames(), Some(4_096));
        assert_eq!(raised.effective_max_fanout_frames(), Some(25_000));

        reg.set_user("stream.max_buffer_frames", SettingValue::Int(0))
            .unwrap();
        reg.set_user("stream.max_fanout_frames", SettingValue::Int(0))
            .unwrap();
        let zero_uncapped = StreamingLimits::from_registry(&reg);
        assert_eq!(zero_uncapped.effective_max_buffer_frames(), None);
        assert_eq!(zero_uncapped.effective_max_fanout_frames(), None);

        reg.set_user("stream.max_buffer_frames", SettingValue::Int(16))
            .unwrap();
        reg.set_user("stream.max_fanout_frames", SettingValue::Int(2))
            .unwrap();
        reg.set_user("memory_budget.mode", SettingValue::Text("yolo".into()))
            .unwrap();
        let yolo = StreamingLimits::from_registry(&reg);
        assert!(yolo.yolo);
        assert_eq!(yolo.effective_max_buffer_frames(), None);
        assert_eq!(yolo.effective_max_fanout_frames(), None);
    }

    #[test]
    fn fanout_and_vcam_validation_follow_runtime_limits_and_yolo() {
        let state = state_with_target();
        let health = crate::stream_health::StreamHealthState::default();

        // Default rejects above 10,000 frames and above 1,024 buffer_frames.
        assert!(prepare_fanout_with_health_and_limits(
            &json!({"action": "fanout", "targets": ["main"], "frames": 15_000}),
            &state,
            &health,
            StreamingLimits::default(),
        )
        .is_err());
        assert!(operation_with_runtime_and_limits(
            &json!({"action": "vcam", "buffer_frames": 2_048}),
            &state,
            &NoopRuntime,
            StreamingLimits::default(),
        )
        .is_err());

        // Raised limits accept values up to the configured cap.
        let raised = StreamingLimits {
            max_buffer_frames: 4_096,
            max_fanout_frames: 25_000,
            yolo: false,
        };
        let plan = prepare_fanout_with_health_and_limits(
            &json!({"action": "fanout", "targets": ["main"], "frames": 15_000}),
            &state,
            &health,
            raised,
        )
        .expect("raised fanout limit accepts 15,000");
        assert_eq!(plan.frames, 15_000);
        let vcam_out = operation_with_runtime_and_limits(
            &json!({"action": "vcam", "buffer_frames": 2_048, "publish": true}),
            &state,
            &NoopRuntime,
            raised,
        )
        .expect("raised buffer limit accepts 2,048");
        assert_eq!(vcam_out.state.vcam.buffer_frames, 2_048);

        // YOLO lifts caps even when small numeric limits are configured.
        let yolo = StreamingLimits {
            max_buffer_frames: 4,
            max_fanout_frames: 2,
            yolo: true,
        };
        let yolo_plan = prepare_fanout_with_health_and_limits(
            &json!({"action": "fanout", "targets": ["main"], "frames": 100_000}),
            &state,
            &health,
            yolo,
        )
        .expect("YOLO lifts fanout ceiling");
        assert_eq!(yolo_plan.frames, 100_000);
        let yolo_vcam = operation_with_runtime_and_limits(
            &json!({"action": "vcam", "buffer_frames": 50_000}),
            &state,
            &NoopRuntime,
            yolo,
        )
        .expect("YOLO lifts buffer_frames ceiling");
        assert_eq!(yolo_vcam.state.vcam.buffer_frames, 50_000);

        // Zero is still refused even in YOLO mode.
        assert!(prepare_fanout_with_health_and_limits(
            &json!({"action": "fanout", "targets": ["main"], "frames": 0}),
            &state,
            &health,
            yolo,
        )
        .is_err());
        assert!(operation_with_runtime_and_limits(
            &json!({"action": "vcam", "buffer_frames": 0}),
            &state,
            &NoopRuntime,
            yolo,
        )
        .is_err());

        // OperationState::from_text_with_limits enforces active ceilings and allows YOLO.
        let doc = r#"{"vcam":{"buffer_frames":2048}}"#;
        assert!(OperationState::from_text_with_limits(doc, StreamingLimits::default()).is_err());
        assert_eq!(
            OperationState::from_text_with_limits(doc, raised)
                .unwrap()
                .vcam
                .buffer_frames,
            2_048
        );
        assert_eq!(
            OperationState::from_text_with_limits(doc, yolo)
                .unwrap()
                .vcam
                .buffer_frames,
            2_048
        );
    }
}
