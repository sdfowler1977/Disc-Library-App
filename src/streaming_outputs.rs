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
use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::transport_srt::{
    BeaconAnnouncement, FecMatrix, FrameCodec, FrameHeader, FrameKind, FramePacket, PeerRole,
    TransportConfig, TransportRunner, TransportRunnerConfig, TransportStatus,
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
}

impl StreamProtocol {
    /// Every transport, in the order the program offers them.
    pub const ALL: [StreamProtocol; 4] = [Self::Rtmp, Self::Rtmps, Self::Srt, Self::Whip];

    /// The name the transport is stored under.
    pub fn id(self) -> &'static str {
        match self {
            Self::Rtmp => "rtmp",
            Self::Rtmps => "rtmps",
            Self::Srt => "srt",
            Self::Whip => "whip",
        }
    }

    /// The name the transport is shown under.
    pub fn label(self) -> &'static str {
        match self {
            Self::Rtmp => "RTMP",
            Self::Rtmps => "RTMPS",
            Self::Srt => "SRT",
            Self::Whip => "WHIP",
        }
    }

    /// The port the transport listens on when the destination does not name
    /// one. This is a fact of the transport, not a setting of the program.
    pub fn default_port(self) -> u16 {
        match self {
            Self::Rtmp | Self::Rtmps => 1935,
            Self::Srt => 9000,
            Self::Whip => 443,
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

    /// The transport a name stands for.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "rtmp" => Some(Self::Rtmp),
            "rtmps" => Some(Self::Rtmps),
            "srt" => Some(Self::Srt),
            "whip" => Some(Self::Whip),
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
            return Err("the picture size must be even because the frame is carried on a 4:2:0 grid".into());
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
            Self::Connecting => &[Self::Live, Self::Failed, Self::Disconnected, Self::Reconnecting],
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

/// A destination's sink: what one output does with a picture.
pub trait FrameSink {
    /// Take one picture. The picture is borrowed for the call, so a sink that
    /// keeps it copies the bytes it wants to keep.
    fn submit(&mut self, frame: &Frame) -> Result<(), String>;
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
    /// How many bytes the destination has taken.
    pub bytes_sent: u64,
    sink: Box<dyn FrameSink>,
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
            sink,
        });
        Ok(())
    }

    /// Add an SRT destination backed by a real owned UDP [`TransportRunner`]
    /// driving `transport_srt::Link`. Returns the bound local socket address.
    pub fn add_srt_target(
        &mut self,
        mut target: StreamTarget,
        options: SrtTransportOptions,
    ) -> R<SocketAddr> {
        if target.protocol != StreamProtocol::Srt {
            return Err(format!(
                "the destination {} uses {}, not SRT",
                target.id,
                target.protocol.label()
            ));
        }
        if target.stream_key.is_empty() {
            if let Some(secret) = &options.passphrase {
                target.stream_key = secret.clone();
            }
        }
        let sink = SrtFrameSink::from_target(&target, options)?;
        let local_addr = sink.local_addr();
        self.add_target(target, Box::new(sink))?;
        Ok(local_addr)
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
                    let reason = format!("the destination {id} was given up on after {attempts} tries");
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
    pub fn publish(&mut self, frame: &Frame) -> FanOutReport {
        let mut report = FanOutReport {
            sequence: frame.sequence,
            delivered: 0,
            refused: Vec::new(),
        };
        let redactor = self.redactor();
        for slot in &mut self.slots {
            if !slot.state.is_live() {
                continue;
            }
            let bytes = frame.as_slice().len() as u64;
            let outcome = slot.sink.submit(frame);
            match outcome {
                Ok(()) => {
                    slot.frames_sent += 1;
                    slot.bytes_sent += bytes;
                    report.delivered += 1;
                }
                Err(reason) => {
                    let reason = redactor.redact(&reason);
                    slot.last_error = Some(reason.clone());
                    report.refused.push((slot.target.id.clone(), reason));
                }
            }
        }
        report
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
            return Err("the controller must read at least one clear sample before it steps back up".into());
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
        if growth <= 1.0 || growth.is_nan() {
            return Err("the wait must grow by a factor larger than one".into());
        }
        if !(0.0..=1.0).contains(&jitter_ratio) {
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
        let base = self.initial_delay_ms as f64 * self.growth.powi(attempts_made as i32);
        let base = match self.max_delay_ms {
            Some(max) => base.min(max as f64),
            None => base,
        };
        let spread = (base * self.jitter_ratio * jitter_unit.clamp(0.0, 1.0)).max(0.0);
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
            return Err(format!("the destination {id} is already waiting to be retried"));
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
    value
        .chars()
        .any(|c| c == '/' || c == '\\' || c == '~' || c == '$' || c == '\u{0}')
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
                    if extension.eq_ignore_ascii_case("mp4") {
                        "mp4".to_string()
                    } else if extension.eq_ignore_ascii_case("wav") {
                        "wav".to_string()
                    } else {
                        return Err("recording output must be MP4 video or WAV audio-only".into());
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
    pub fn record(
        &mut self,
        bytes: u64,
        now_ms: u64,
        ctx: &TemplateContext,
    ) -> R<Option<Split>> {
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
        if width == 0 || height == 0 {
            return Err("the picture size must be larger than zero".into());
        }
        if width % 2 != 0 || height % 2 != 0 {
            return Err("the picture size must be even because the frame is carried on a 4:2:0 grid".into());
        }
        if fps == 0 {
            return Err("the frame rate must be larger than zero".into());
        }
        if buffer_frames == 0 {
            return Err("the ring must hold at least one picture".into());
        }
        if supported_formats.is_empty() {
            return Err("the camera must be able to take at least one layout".into());
        }
        if !supported_formats.contains(&preferred_format) {
            return Err("the camera cannot take the layout it would rather use".into());
        }
        Ok(Self {
            width,
            height,
            fps,
            buffer_frames,
            preferred_format,
            supported_formats,
        })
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
        let bound: Vec<&HotkeyBinding> = self
            .bindings
            .iter()
            .filter(|b| b.chord == chord)
            .collect();
        for (index, first) in bound.iter().enumerate() {
            for second in &bound[index + 1..] {
                if first.action != second.action
                    && first.focus_policy.overlaps(second.focus_policy)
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
// Real SRT UDP transport sink for streaming outputs
// ---------------------------------------------------------------------------

/// Full transport configuration for an SRT [`StreamTarget`] — exposes every
/// [`TransportConfig`] setting (latency, MTU, FEC matrix, overhead, send
/// window, late drop, timeouts), role, bind/peer addresses, optional
/// passphrase, and optional LAN discovery beacon with zero hardcoded ceilings.
#[derive(Clone, Debug)]
pub struct SrtTransportOptions {
    pub role: PeerRole,
    pub bind: SocketAddr,
    pub peer: Option<SocketAddr>,
    pub transport: TransportConfig,
    pub passphrase: Option<String>,
    pub handshake_timeout: Duration,
    pub send_timeout: Duration,
    pub beacon: Option<BeaconAnnouncement>,
}

impl SrtTransportOptions {
    /// Construct SRT transport options with explicit caller-supplied parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        role: PeerRole,
        bind: SocketAddr,
        peer: Option<SocketAddr>,
        latency_ms: u32,
        peer_idle_timeout_ms: u64,
        mtu: usize,
        bandwidth_overhead_percent: u32,
        fec: FecMatrix,
        send_window_packets: usize,
    ) -> R<Self> {
        let transport = TransportConfig::new(
            latency_ms,
            peer_idle_timeout_ms,
            mtu,
            bandwidth_overhead_percent,
            fec,
            send_window_packets,
        )?;
        Ok(Self::from_config(role, bind, peer, transport))
    }

    /// Construct SRT transport options around an existing [`TransportConfig`].
    pub fn from_config(
        role: PeerRole,
        bind: SocketAddr,
        peer: Option<SocketAddr>,
        transport: TransportConfig,
    ) -> Self {
        let handshake_timeout = Duration::from_millis(transport.handshake_timeout_ms.max(1));
        let send_timeout = Duration::from_millis(transport.peer_idle_timeout_ms.max(1));
        Self {
            role,
            bind,
            peer,
            transport,
            passphrase: None,
            handshake_timeout,
            send_timeout,
            beacon: None,
        }
    }

    /// Configure an authenticated passphrase for the link.
    pub fn with_passphrase(mut self, passphrase: impl Into<String>) -> Self {
        let value = passphrase.into();
        self.passphrase = (!value.is_empty()).then_some(value);
        self
    }

    /// Configure whether late packets are dropped after the latency window.
    pub fn with_late_drop(mut self, late_drop: bool) -> Self {
        self.transport.late_drop = late_drop;
        self
    }

    /// Configure a periodic LAN discovery beacon for this output.
    pub fn with_beacon(mut self, announcement: BeaconAnnouncement) -> Self {
        self.beacon = Some(announcement);
        self
    }
}

/// A [`FrameSink`] backed by an owned UDP [`TransportRunner`] driving
/// `transport_srt::Link`. Each submitted [`Frame`] is framed as a
/// `transport_srt::FramePacket` and sent across the real UDP socket.
pub struct SrtFrameSink {
    runner: TransportRunner,
    handshake_timeout: Duration,
    send_timeout: Duration,
    connected: bool,
}

impl SrtFrameSink {
    /// Bind and start the real UDP transport runner for the given SRT options.
    pub fn open(options: SrtTransportOptions) -> R<Self> {
        let mut runner_cfg =
            TransportRunnerConfig::new(options.role, options.bind, options.transport)
                .with_handshake_timeout(options.handshake_timeout);
        if let Some(peer) = options.peer {
            runner_cfg = runner_cfg.with_peer(peer);
        }
        if let Some(secret) = options.passphrase {
            runner_cfg = runner_cfg.with_passphrase(secret);
        }
        if let Some(beacon) = options.beacon {
            runner_cfg = runner_cfg.with_beacon(beacon);
        }
        let runner = TransportRunner::start(runner_cfg)?;
        Ok(Self {
            runner,
            handshake_timeout: options.handshake_timeout,
            send_timeout: options.send_timeout,
            connected: false,
        })
    }

    /// Open an [`SrtFrameSink`] resolving its peer address from `target` when
    /// `options.peer` is unset and the role requires a peer.
    pub fn from_target(target: &StreamTarget, mut options: SrtTransportOptions) -> R<Self> {
        if options.peer.is_none() && options.role != PeerRole::Listener {
            let resolved = (target.host.as_str(), target.port)
                .to_socket_addrs()
                .map_err(|error| format!("resolve SRT target {}:{}: {error}", target.host, target.port))?
                .next()
                .ok_or_else(|| format!("SRT target {}:{} resolved to no address", target.host, target.port))?;
            options.peer = Some(resolved);
        }
        if options.passphrase.is_none() && !target.stream_key.is_empty() {
            options.passphrase = Some(target.stream_key.clone());
        }
        Self::open(options)
    }

    /// The bound local UDP address of this sink.
    pub fn local_addr(&self) -> SocketAddr {
        self.runner.local_addr()
    }

    /// Wait until the UDP handshake (and passphrase proof, if set) finishes.
    pub fn wait_connected(&mut self, timeout: Duration) -> R<TransportStatus> {
        let status = self.runner.wait_connected(timeout)?;
        self.connected = true;
        Ok(status)
    }

    /// Live status and counters from the underlying UDP runner.
    pub fn status(&self) -> TransportStatus {
        self.runner.status()
    }

    /// Cleanly stop the UDP runner and return its final status snapshot.
    pub fn stop(&mut self) -> TransportStatus {
        self.connected = false;
        self.runner.stop()
    }
}

impl FrameSink for SrtFrameSink {
    fn submit(&mut self, frame: &Frame) -> Result<(), String> {
        if !self.connected {
            self.runner.wait_connected(self.handshake_timeout)?;
            self.connected = true;
        }
        let format_flag = match frame.format {
            PixelFormat::Rgba => 0u16,
            PixelFormat::Nv12 => 1u16,
            PixelFormat::I420 => 2u16,
        };
        let timestamp_us = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        let packet = FramePacket::new(
            FrameHeader {
                kind: FrameKind::Raw,
                codec: FrameCodec::Raw,
                flags: format_flag,
                width: frame.width,
                height: frame.height,
                frame_index: frame.sequence,
                timestamp_us,
            },
            frame.as_slice().to_vec(),
        );
        self.runner
            .send_sync(packet.encode(), self.send_timeout)
            .map(|_| ())
    }
}

/// Decode a `transport_srt::FramePacket` payload back into a streaming [`Frame`].
pub fn decode_srt_frame(bytes: &[u8]) -> R<Frame> {
    let packet = FramePacket::decode(bytes)?;
    let format = match packet.header.flags {
        0 => PixelFormat::Rgba,
        1 => PixelFormat::Nv12,
        2 => PixelFormat::I420,
        other => return Err(format!("unknown frame pixel format flag {other}")),
    };
    Ok(Frame::new(
        packet.header.frame_index,
        packet.header.width,
        packet.header.height,
        format,
        packet.payload,
    ))
}
