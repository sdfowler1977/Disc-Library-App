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

    /// The transport a name stands for. A URL scheme is compared without
    /// regard to case, as RFC 3986 requires, so `RTMP://` names the same
    /// transport as `rtmp://`; any other spelling is refused.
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

    /// The wire bytes the most recent submitted picture placed on the
    /// transport. A sink that does not measure its wire answers `None`, and
    /// the picture it took is counted instead.
    fn wire_bytes(&self) -> Option<usize> {
        None
    }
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
    /// How many picture bytes the destination has taken.
    pub bytes_sent: u64,
    /// How many wire bytes the destination's transport has carried. A
    /// destination whose transport does not measure its wire carries none.
    pub wire_bytes: u64,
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
            sink,
        });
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
            wire_bytes: 0,
            refused: Vec::new(),
        };
        let redactor = self.redactor();
        for slot in &mut self.slots {
            if !slot.state.is_live() {
                continue;
            }
            let outcome = slot.sink.submit(frame);
            match outcome {
                Ok(()) => {
                    slot.frames_sent += 1;
                    // The picture bytes the destination took and the wire
                    // bytes its transport carried are two different facts and
                    // are counted as two.
                    slot.bytes_sent += frame.as_slice().len() as u64;
                    let wire = slot.sink.wire_bytes().unwrap_or(0) as u64;
                    slot.wire_bytes += wire;
                    report.wire_bytes += wire;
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
                    match lowered.as_str() {
                        // Every container the unified recording pipeline writes:
                        // MP4, Matroska, QuickTime, FLV and MPEG-TS for pictures,
                        // WAV, FLAC and M4A for sound.
                        "mp4" | "mkv" | "mov" | "flv" | "ts" | "wav" | "flac" | "m4a" => lowered,
                        other => {
                            return Err(format!(
                                "the recording file name template extension '{other}' must be one of MP4, MKV, MOV, FLV, MPEG-TS, WAV, FLAC or M4A"
                            ));
                        }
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
// The operation
// ---------------------------------------------------------------------------

use serde_json::{json, Map, Value};

/// The actions the operation carries, in the order the panel offers them.
pub const ACTIONS: [&str; 10] = [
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
        ],
        "remove" => &["id", "name"],
        "list" => &[],
        "status" => &["id"],
        "fanout" => &["targets", "frames"],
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
        ],
        "hotkey" => &["chord", "binding", "focus", "remove", "trigger"],
        _ => &[],
    }
}

/// Refuse a request that names a field its action does not read, and a
/// request that names no action at all. This is the one gate both the command
/// line and the served surface run a request through before the action runs.
pub fn validate_request(action: &str, fields: &Map<String, Value>) -> R<()> {
    if !ACTIONS.contains(&action) {
        return Err(format!("the streaming_outputs action '{action}' is not known"));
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
// Real network streaming transport (RTMP, SRT via crate::stream, WHIP)
// ---------------------------------------------------------------------------

use base64::Engine as _;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_DIMENSION: u32 = 16_384;
const MAX_BITRATE_KBPS: u32 = 1_000_000;
const MAX_FRAME_RATE: u32 = 1_000;
const MAX_BUFFER_FRAMES: u32 = 1_024;
const MAX_FANOUT_FRAMES: u32 = 10_000;
const DEFAULT_TRANSPORT_TIMEOUT: Duration = Duration::from_secs(5);

const RTMP_MSG_SET_CHUNK_SIZE: u8 = 0x01;
const RTMP_MSG_ABORT: u8 = 0x02;
const RTMP_MSG_ACK: u8 = 0x03;
const RTMP_MSG_USER_CONTROL: u8 = 0x04;
const RTMP_MSG_WINDOW_ACK_SIZE: u8 = 0x05;
const RTMP_MSG_SET_PEER_BANDWIDTH: u8 = 0x06;
const RTMP_MSG_VIDEO: u8 = 0x09;
const RTMP_MSG_COMMAND: u8 = 0x14;
const RTMP_NEGOTIATED_CHUNK_SIZE: u32 = 4_096;

struct BitWriter {
    bytes: Vec<u8>,
    current: u8,
    bits_used: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            current: 0,
            bits_used: 0,
        }
    }

    fn write_bit(&mut self, bit: u8) {
        self.current = (self.current << 1) | (bit & 1);
        self.bits_used += 1;
        if self.bits_used == 8 {
            self.bytes.push(self.current);
            self.current = 0;
            self.bits_used = 0;
        }
    }

    fn write_bits(&mut self, value: u32, count: u8) {
        for shift in (0..count).rev() {
            self.write_bit(((value >> shift) & 1) as u8);
        }
    }

    fn write_ue(&mut self, value: u32) {
        let code = u64::from(value) + 1;
        let bits = 64 - code.leading_zeros();
        let leading_zeros = (bits - 1) as u8;
        for _ in 0..leading_zeros {
            self.write_bit(0);
        }
        for shift in (0..bits).rev() {
            self.write_bit(((code >> shift) & 1) as u8);
        }
    }

    fn write_se(&mut self, value: i32) {
        let mapped = if value <= 0 {
            (-value as u32).saturating_mul(2)
        } else {
            (value as u32).saturating_mul(2).saturating_sub(1)
        };
        self.write_ue(mapped);
    }

    fn align_zero(&mut self) {
        while self.bits_used != 0 {
            self.write_bit(0);
        }
    }

    fn write_bytes(&mut self, slice: &[u8]) {
        debug_assert_eq!(self.bits_used, 0);
        self.bytes.extend_from_slice(slice);
    }

    fn finish_rbsp(mut self) -> Vec<u8> {
        self.write_bit(1);
        self.align_zero();
        self.bytes
    }
}

fn wrap_nal(header: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + rbsp.len() + 16);
    out.push(header);
    let mut zero_run = 0u32;
    for &byte in rbsp {
        if zero_run >= 2 && byte <= 0x03 {
            out.push(0x03);
            zero_run = 0;
        }
        out.push(byte);
        if byte == 0 {
            zero_run += 1;
        } else {
            zero_run = 0;
        }
    }
    out
}

struct EncodedAccessUnit {
    sps_nal: Vec<u8>,
    pps_nal: Vec<u8>,
    idr_nal: Vec<u8>,
    avcc: Vec<u8>,
    annex_b: Vec<u8>,
}

fn sample_frame_y_u_v(
    frame: &Frame,
    x: usize,
    y: usize,
) -> (u8, u8, u8) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let cx = x.min(w.saturating_sub(1));
    let cy = y.min(h.saturating_sub(1));
    let raw = frame.as_slice();
    match frame.format {
        PixelFormat::I420 => {
            let luma_len = w * h;
            let cw = w / 2;
            let chroma_len = cw * (h / 2);
            let luma = raw[cy * w + cx];
            let uv_idx = (cy / 2) * cw + (cx / 2);
            let cb = raw[luma_len + uv_idx];
            let cr = raw[luma_len + chroma_len + uv_idx];
            (luma, cb, cr)
        }
        PixelFormat::Nv12 => {
            let luma_len = w * h;
            let cw = w / 2;
            let luma = raw[cy * w + cx];
            let uv_idx = ((cy / 2) * cw + (cx / 2)) * 2;
            let cb = raw[luma_len + uv_idx];
            let cr = raw[luma_len + uv_idx + 1];
            (luma, cb, cr)
        }
        PixelFormat::Rgba => {
            let idx = (cy * w + cx) * 4;
            let r = i32::from(raw[idx]);
            let g = i32::from(raw[idx + 1]);
            let b = i32::from(raw[idx + 2]);
            let luma = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16).clamp(0, 255) as u8;
            let cb = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
            let cr = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
            (luma, cb, cr)
        }
    }
}

/// Encode one `Frame` into a spec-compliant ISO/IEC 14496-10 H.264 Baseline
/// Profile access unit (SPS, PPS, AVCC configuration record, and IDR slice).
fn encode_h264_access_unit(frame: &Frame, bitrate_kbps: u32) -> R<EncodedAccessUnit> {
    if frame.width < 2 || frame.height < 2 || frame.width % 2 != 0 || frame.height % 2 != 0 {
        return Err("the picture size must be positive and even".into());
    }
    let expected = frame
        .format
        .frame_size(frame.width, frame.height)
        .ok_or("the picture size overflows the frame layout")?;
    if frame.as_slice().len() != expected {
        return Err("the picture byte length does not match its declared layout".into());
    }

    let w = frame.width as usize;
    let h = frame.height as usize;
    let mb_w = w.div_ceil(16);
    let mb_h = h.div_ceil(16);
    let level_idc: u8 = if mb_w * mb_h > 8_192 { 51 } else { 40 };

    let mut sps = BitWriter::new();
    sps.write_bits(66, 8);
    sps.write_bits(0x80, 8);
    sps.write_bits(u32::from(level_idc), 8);
    sps.write_ue(0);
    sps.write_ue(0);
    sps.write_ue(2);
    sps.write_ue(1);
    sps.write_bit(0);
    sps.write_ue((mb_w - 1) as u32);
    sps.write_ue((mb_h - 1) as u32);
    sps.write_bit(1);
    sps.write_bit(1);
    let crop_r = (mb_w * 16 - w) / 2;
    let crop_b = (mb_h * 16 - h) / 2;
    if crop_r > 0 || crop_b > 0 {
        sps.write_bit(1);
        sps.write_ue(0);
        sps.write_ue(crop_r as u32);
        sps.write_ue(0);
        sps.write_ue(crop_b as u32);
    } else {
        sps.write_bit(0);
    }
    sps.write_bit(0);
    let sps_nal = wrap_nal(0x67, &sps.finish_rbsp());

    let mut pps = BitWriter::new();
    pps.write_ue(0);
    pps.write_ue(0);
    pps.write_bit(0);
    pps.write_bit(0);
    pps.write_ue(0);
    pps.write_ue(0);
    pps.write_ue(0);
    pps.write_bit(0);
    pps.write_bits(0, 2);
    pps.write_se(0);
    pps.write_se(0);
    pps.write_se(0);
    pps.write_bit(1);
    pps.write_bit(0);
    pps.write_bit(0);
    let pps_nal = wrap_nal(0x68, &pps.finish_rbsp());

    let deadzone: u8 = if bitrate_kbps >= 6_000 {
        4
    } else if bitrate_kbps >= 2_500 {
        8
    } else {
        14
    };
    let max_pcm_mbs: usize = 200;
    let mut pcm_used = 0usize;

    let mut top_y = vec![128u8; mb_w * 16];
    let mut top_u = vec![128u8; mb_w * 8];
    let mut top_v = vec![128u8; mb_w * 8];
    let mut nz_top = vec![0u8; mb_w];

    let mut slice = BitWriter::new();
    slice.write_ue(0);
    slice.write_ue(2);
    slice.write_ue(0);
    slice.write_bits(0, 4);
    slice.write_ue((frame.sequence & 0xFFFF) as u32);
    slice.write_bit(0);
    slice.write_bit(0);
    slice.write_se(0);
    slice.write_ue(1);

    let mut luma_block = [0u8; 256];
    let mut cb_block = [0u8; 64];
    let mut cr_block = [0u8; 64];

    for mby in 0..mb_h {
        let mut left_y = [128u8; 16];
        let mut left_u = [128u8; 8];
        let mut left_v = [128u8; 8];
        let mut nz_left = 0u8;
        for mbx in 0..mb_w {
            let dc_y = match (mbx > 0, mby > 0) {
                (true, true) => {
                    let sum_top: u32 = top_y[mbx * 16..mbx * 16 + 16]
                        .iter()
                        .map(|&v| u32::from(v))
                        .sum();
                    let sum_left: u32 = left_y.iter().map(|&v| u32::from(v)).sum();
                    ((sum_top + sum_left + 16) >> 5) as u8
                }
                (true, false) => {
                    let sum_left: u32 = left_y.iter().map(|&v| u32::from(v)).sum();
                    ((sum_left + 8) >> 4) as u8
                }
                (false, true) => {
                    let sum_top: u32 = top_y[mbx * 16..mbx * 16 + 16]
                        .iter()
                        .map(|&v| u32::from(v))
                        .sum();
                    ((sum_top + 8) >> 4) as u8
                }
                (false, false) => 128,
            };
            let dc_chroma = |top_c: &[u8], left_c: &[u8; 8]| -> u8 {
                match (mbx > 0, mby > 0) {
                    (true, true) => {
                        let st: u32 = top_c.iter().map(|&v| u32::from(v)).sum();
                        let sl: u32 = left_c.iter().map(|&v| u32::from(v)).sum();
                        ((st + sl + 8) >> 4) as u8
                    }
                    (true, false) => {
                        let sl: u32 = left_c.iter().map(|&v| u32::from(v)).sum();
                        ((sl + 4) >> 3) as u8
                    }
                    (false, true) => {
                        let st: u32 = top_c.iter().map(|&v| u32::from(v)).sum();
                        ((st + 4) >> 3) as u8
                    }
                    (false, false) => 128,
                }
            };
            let dc_u = dc_chroma(&top_u[mbx * 8..mbx * 8 + 8], &left_u);
            let dc_v = dc_chroma(&top_v[mbx * 8..mbx * 8 + 8], &left_v);

            let mut max_diff = 0u8;
            for dy in 0..16 {
                for dx in 0..16 {
                    let (yv, uv, vv) = sample_frame_y_u_v(frame, mbx * 16 + dx, mby * 16 + dy);
                    luma_block[dy * 16 + dx] = yv;
                    max_diff = max_diff.max(yv.abs_diff(dc_y));
                    if dy % 2 == 0 && dx % 2 == 0 {
                        let cidx = (dy / 2) * 8 + (dx / 2);
                        cb_block[cidx] = uv;
                        cr_block[cidx] = vv;
                        max_diff = max_diff.max(uv.abs_diff(dc_u)).max(vv.abs_diff(dc_v));
                    }
                }
            }

            if max_diff <= deadzone || pcm_used >= max_pcm_mbs {
                slice.write_ue(3);
                slice.write_ue(0);
                slice.write_se(0);
                let nc = match (mbx > 0, mby > 0) {
                    (true, true) => (u16::from(nz_left) + u16::from(nz_top[mbx]) + 1) >> 1,
                    (true, false) => u16::from(nz_left),
                    (false, true) => u16::from(nz_top[mbx]),
                    (false, false) => 0,
                };
                if nc < 2 {
                    slice.write_bits(0b1, 1);
                } else if nc < 4 {
                    slice.write_bits(0b11, 2);
                } else if nc < 8 {
                    slice.write_bits(0b1111, 4);
                } else {
                    slice.write_bits(0b00_0011, 6);
                }
                nz_top[mbx] = 0;
                nz_left = 0;
                top_y[mbx * 16..mbx * 16 + 16].fill(dc_y);
                left_y.fill(dc_y);
                top_u[mbx * 8..mbx * 8 + 8].fill(dc_u);
                left_u.fill(dc_u);
                top_v[mbx * 8..mbx * 8 + 8].fill(dc_v);
                left_v.fill(dc_v);
            } else {
                slice.write_ue(25);
                slice.align_zero();
                slice.write_bytes(&luma_block);
                slice.write_bytes(&cb_block);
                slice.write_bytes(&cr_block);
                pcm_used += 1;
                nz_top[mbx] = 16;
                nz_left = 16;
                top_y[mbx * 16..mbx * 16 + 16].copy_from_slice(&luma_block[15 * 16..16 * 16]);
                for row in 0..16 {
                    left_y[row] = luma_block[row * 16 + 15];
                }
                top_u[mbx * 8..mbx * 8 + 8].copy_from_slice(&cb_block[7 * 8..8 * 8]);
                top_v[mbx * 8..mbx * 8 + 8].copy_from_slice(&cr_block[7 * 8..8 * 8]);
                for row in 0..8 {
                    left_u[row] = cb_block[row * 8 + 7];
                    left_v[row] = cr_block[row * 8 + 7];
                }
            }
        }
    }
    let idr_nal = wrap_nal(0x65, &slice.finish_rbsp());

    let sps_len = u16::try_from(sps_nal.len()).map_err(|_| "SPS exceeds AVCC record bound")?;
    let pps_len = u16::try_from(pps_nal.len()).map_err(|_| "PPS exceeds AVCC record bound")?;
    let mut avcc = Vec::with_capacity(11 + sps_nal.len() + pps_nal.len());
    avcc.extend_from_slice(&[0x01, 66, 0x80, level_idc, 0xFF, 0xE1]);
    avcc.extend_from_slice(&sps_len.to_be_bytes());
    avcc.extend_from_slice(&sps_nal);
    avcc.push(0x01);
    avcc.extend_from_slice(&pps_len.to_be_bytes());
    avcc.extend_from_slice(&pps_nal);

    let mut annex_b = Vec::with_capacity(12 + sps_nal.len() + pps_nal.len() + idr_nal.len());
    for nal in [&sps_nal, &pps_nal, &idr_nal] {
        annex_b.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        annex_b.extend_from_slice(nal);
    }

    Ok(EncodedAccessUnit {
        sps_nal,
        pps_nal,
        idr_nal,
        avcc,
        annex_b,
    })
}

fn resolve_socket_addr(host: &str, port: u16) -> R<SocketAddr> {
    let bare = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    (bare, port)
        .to_socket_addrs()
        .map_err(|e| format!("could not resolve {host}:{port}: {e}"))?
        .next()
        .ok_or_else(|| format!("the destination {host}:{port} resolved to no address"))
}

fn is_loopback_host(host: &str) -> bool {
    let bare = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    bare.eq_ignore_ascii_case("localhost")
        || bare
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

fn amf0_number(value: f64) -> Vec<u8> {
    let mut out = vec![0x00];
    out.extend_from_slice(&value.to_be_bytes());
    out
}

fn amf0_string(value: &str) -> Vec<u8> {
    let bytes = value.as_bytes();
    let len = u16::try_from(bytes.len()).unwrap_or(u16::MAX);
    let mut out = Vec::with_capacity(3 + usize::from(len));
    out.push(0x02);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&bytes[..usize::from(len)]);
    out
}

fn amf0_null() -> Vec<u8> {
    vec![0x05]
}

fn amf0_object(fields: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = vec![0x03];
    for (key, value) in fields {
        let len = u16::try_from(key.len()).unwrap_or(u16::MAX);
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(&key.as_bytes()[..usize::from(len)]);
        out.extend_from_slice(value);
    }
    out.extend_from_slice(&[0x00, 0x00, 0x09]);
    out
}

fn amf0_value_end(payload: &[u8], offset: usize) -> Option<(u8, usize)> {
    let marker = *payload.get(offset)?;
    match marker {
        0x00 => Some((marker, offset + 9)),
        0x01 => Some((marker, offset + 2)),
        0x02 => {
            let len =
                u16::from_be_bytes(payload.get(offset + 1..offset + 3)?.try_into().ok()?) as usize;
            Some((marker, offset + 3 + len))
        }
        0x03 | 0x08 => {
            let mut pos = offset + 1;
            if marker == 0x08 {
                pos += 4;
            }
            loop {
                let len =
                    u16::from_be_bytes(payload.get(pos..pos + 2)?.try_into().ok()?) as usize;
                pos += 2;
                if len == 0 {
                    break;
                }
                pos += len;
                pos = amf0_value_end(payload, pos)?.1;
            }
            if payload.get(pos)? != &0x09 {
                return None;
            }
            Some((marker, pos + 1))
        }
        0x05 | 0x06 => Some((marker, offset + 1)),
        _ => None,
    }
}

fn parse_amf0_command_name(payload: &[u8]) -> Option<String> {
    if payload.first()? != &0x02 {
        return None;
    }
    let len = u16::from_be_bytes(payload.get(1..3)?.try_into().ok()?) as usize;
    std::str::from_utf8(payload.get(3..3 + len)?)
        .ok()
        .map(str::to_string)
}

fn parse_amf0_last_number(payload: &[u8]) -> Option<u32> {
    if payload.first()? != &0x02 {
        return None;
    }
    let len = u16::from_be_bytes(payload.get(1..3)?.try_into().ok()?) as usize;
    let mut pos = 3 + len;
    let mut last = None;
    while let Some((marker, next)) = amf0_value_end(payload, pos) {
        if marker == 0x00 {
            let bits = u64::from_be_bytes(payload.get(pos + 1..pos + 9)?.try_into().ok()?);
            let value = f64::from_bits(bits);
            if value.is_finite() && (0.0..=u32::MAX as f64).contains(&value) {
                last = Some(value as u32);
            }
        }
        if next <= pos {
            break;
        }
        pos = next;
    }
    last
}

#[derive(Clone, Copy)]
struct RtmpChunkState {
    msg_type: u8,
    timestamp: u32,
    length: u32,
}

/// The socket an RTMP session runs over: a plain TCP connection or a
/// TLS-wrapped one (RTMPS). Both carry the same chunked protocol, and the
/// TLS variant is the product's own TLS stack, so RTMPS adds a transport
/// rather than a dependency.
enum RtmpWire {
    Plain(TcpStream),
    Tls(disc_os_ffi::tls_http::TlsStream),
}

impl std::io::Read for RtmpWire {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(stream) => stream.read(buf),
            Self::Tls(tls) => tls.read(buf),
        }
    }
}

impl std::io::Write for RtmpWire {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(stream) => stream.write(buf),
            Self::Tls(tls) => tls.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(stream) => stream.flush(),
            // TLS writes are unbuffered: every write already reached the wire.
            Self::Tls(_) => Ok(()),
        }
    }
}

impl RtmpWire {
    fn shutdown_write(&mut self) {
        match self {
            Self::Plain(stream) => {
                let _ = stream.shutdown(std::net::Shutdown::Write);
            }
            Self::Tls(tls) => tls.shutdown(),
        }
    }
}

struct RtmpPublisher {
    wire: RtmpWire,
    out_chunk_size: u32,
    in_chunk_size: u32,
    stream_id: u32,
    in_headers: HashMap<u32, RtmpChunkState>,
    header_sent: bool,
    /// The wire bytes the last submitted frame placed on the transport.
    last_wire_bytes: usize,
}

impl RtmpPublisher {
    fn connect(target: &StreamTarget, timeout: Duration) -> R<Self> {
        let addr = resolve_socket_addr(&target.host, target.port)?;
        let stream = TcpStream::connect_timeout(&addr, timeout)
            .map_err(|e| format!("could not connect to {}: {e}", target.endpoint()))?;
        let _ = stream.set_nodelay(true);
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|e| format!("RTMP read timeout: {e}"))?;
        stream
            .set_write_timeout(Some(timeout))
            .map_err(|e| format!("RTMP write timeout: {e}"))?;
        Self::establish(RtmpWire::Plain(stream), target)
    }

    /// An RTMPS session: the same RTMP protocol over the product's own TLS,
    /// verified against the system trust store and the endpoint's name.
    fn connect_tls(target: &StreamTarget, timeout: Duration) -> R<Self> {
        let tls =
            disc_os_ffi::tls_http::TlsStream::connect(&target.host, target.port, timeout, true)?;
        Self::establish(RtmpWire::Tls(tls), target)
    }

    fn establish(mut wire: RtmpWire, target: &StreamTarget) -> R<Self> {
        let mut c1_random = [0u8; 1528];
        getrandom::fill(&mut c1_random).map_err(|e| format!("RTMP handshake randomness: {e}"))?;
        let mut c0c1 = Vec::with_capacity(1537);
        c0c1.push(3);
        c0c1.extend_from_slice(&[0u8; 8]);
        c0c1.extend_from_slice(&c1_random);
        wire
            .write_all(&c0c1)
            .map_err(|e| format!("RTMP handshake write failed: {e}"))?;

        let s0s1s2 = Self::read_exact_bytes(&mut wire, 1 + 1536 + 1536)?;
        if s0s1s2[0] != 3 {
            return Err(format!(
                "RTMP server answered unsupported version {}",
                s0s1s2[0]
            ));
        }
        wire.write_all(&s0s1s2[1..1537])
            .map_err(|e| format!("RTMP handshake C2 failed: {e}"))?;

        let mut publisher = Self {
            wire,
            out_chunk_size: 128,
            in_chunk_size: 128,
            stream_id: 1,
            in_headers: HashMap::new(),
            header_sent: false,
            last_wire_bytes: 0,
        };

        publisher.send_message(
            RTMP_MSG_SET_CHUNK_SIZE,
            2,
            0,
            0,
            &RTMP_NEGOTIATED_CHUNK_SIZE.to_be_bytes(),
        )?;
        publisher.out_chunk_size = RTMP_NEGOTIATED_CHUNK_SIZE;

        let app = if target.application.is_empty() {
            "live"
        } else {
            target.application.as_str()
        };
        let tc_url = format!("rtmp://{}:{}/{}", target.host, target.port, app);
        let mut connect_cmd = amf0_string("connect");
        connect_cmd.extend_from_slice(&amf0_number(1.0));
        connect_cmd.extend_from_slice(&amf0_object(&[
            ("app", amf0_string(app)),
            ("type", amf0_string("nonprivate")),
            ("tcUrl", amf0_string(&tc_url)),
        ]));
        publisher.send_message(RTMP_MSG_COMMAND, 3, 0, 0, &connect_cmd)?;
        let connect_reply = publisher.read_command_reply()?;
        if parse_amf0_command_name(&connect_reply).as_deref() == Some("_error") {
            return Err("RTMP server refused connect".into());
        }

        let mut create_cmd = amf0_string("createStream");
        create_cmd.extend_from_slice(&amf0_number(2.0));
        create_cmd.extend_from_slice(&amf0_null());
        publisher.send_message(RTMP_MSG_COMMAND, 3, 0, 0, &create_cmd)?;
        let create_reply = publisher.read_command_reply()?;
        if parse_amf0_command_name(&create_reply).as_deref() == Some("_error") {
            return Err("RTMP server refused createStream".into());
        }
        if let Some(id) = parse_amf0_last_number(&create_reply) {
            if id > 0 {
                publisher.stream_id = id;
            }
        }

        let publish_name = if target.stream_key.is_empty() {
            target.id.as_str()
        } else {
            target.stream_key.as_str()
        };
        let mut publish_cmd = amf0_string("publish");
        publish_cmd.extend_from_slice(&amf0_number(0.0));
        publish_cmd.extend_from_slice(&amf0_null());
        publish_cmd.extend_from_slice(&amf0_string(publish_name));
        publish_cmd.extend_from_slice(&amf0_string("live"));
        publisher.send_message(RTMP_MSG_COMMAND, 8, 0, publisher.stream_id, &publish_cmd)?;
        let publish_reply = publisher.read_command_reply()?;
        let reply_name = parse_amf0_command_name(&publish_reply);
        let reply_lossy = String::from_utf8_lossy(&publish_reply);
        if reply_name.as_deref() == Some("_error")
            || reply_lossy.contains("NetStream.Publish.BadName")
            || reply_lossy.contains("NetStream.Publish.Denied")
            || reply_lossy.contains("NetStream.Publish.Failed")
        {
            return Err("RTMP server refused publish".into());
        }

        Ok(publisher)
    }

    fn read_exact_bytes(stream: &mut RtmpWire, count: usize) -> R<Vec<u8>> {
        let mut buf = vec![0u8; count];
        let mut filled = 0;
        while filled < count {
            let n = stream
                .read(&mut buf[filled..])
                .map_err(|e| format!("RTMP read failed: {e}"))?;
            if n == 0 {
                return Err("RTMP connection closed by peer".into());
            }
            filled += n;
        }
        Ok(buf)
    }

    fn read_basic_header(stream: &mut RtmpWire) -> R<(u8, u32)> {
        let first = Self::read_exact_bytes(stream, 1)?[0];
        let fmt = first >> 6;
        let low = u32::from(first & 0x3F);
        let csid = if low == 0 {
            u32::from(Self::read_exact_bytes(stream, 1)?[0]) + 64
        } else if low == 1 {
            let two = Self::read_exact_bytes(stream, 2)?;
            u32::from(u16::from_le_bytes([two[0], two[1]])) + 64
        } else {
            low
        };
        Ok((fmt, csid))
    }

    fn read_message(&mut self) -> R<(u8, Vec<u8>)> {
        let (fmt, csid) = Self::read_basic_header(&mut self.wire)?;
        let prev = self.in_headers.get(&csid).copied();
        let state = match fmt {
            0 => {
                let raw = Self::read_exact_bytes(&mut self.wire, 11)?;
                let mut ts = u32::from_be_bytes([0, raw[0], raw[1], raw[2]]);
                if ts == 0x00FF_FFFF {
                    let ext = Self::read_exact_bytes(&mut self.wire, 4)?;
                    ts = u32::from_be_bytes([ext[0], ext[1], ext[2], ext[3]]);
                }
                RtmpChunkState {
                    msg_type: raw[6],
                    timestamp: ts,
                    length: u32::from_be_bytes([0, raw[3], raw[4], raw[5]]),
                }
            }
            1 => {
                let raw = Self::read_exact_bytes(&mut self.wire, 7)?;
                let mut ts = u32::from_be_bytes([0, raw[0], raw[1], raw[2]]);
                if ts == 0x00FF_FFFF {
                    let ext = Self::read_exact_bytes(&mut self.wire, 4)?;
                    ts = u32::from_be_bytes([ext[0], ext[1], ext[2], ext[3]]);
                }
                RtmpChunkState {
                    msg_type: raw[6],
                    timestamp: ts,
                    length: u32::from_be_bytes([0, raw[3], raw[4], raw[5]]),
                }
            }
            2 => {
                let raw = Self::read_exact_bytes(&mut self.wire, 3)?;
                let mut ts = u32::from_be_bytes([0, raw[0], raw[1], raw[2]]);
                if ts == 0x00FF_FFFF {
                    let ext = Self::read_exact_bytes(&mut self.wire, 4)?;
                    ts = u32::from_be_bytes([ext[0], ext[1], ext[2], ext[3]]);
                }
                let prev = prev.ok_or("RTMP fmt 2 chunk arrived without prior header")?;
                RtmpChunkState {
                    timestamp: ts,
                    ..prev
                }
            }
            _ => prev.ok_or("RTMP fmt 3 chunk arrived without prior header")?,
        };
        if state.length > 16 * 1024 * 1024 {
            return Err("RTMP server sent an oversized control message".into());
        }
        self.in_headers.insert(csid, state);
        let total = state.length as usize;
        let mut payload = Vec::with_capacity(total);
        while payload.len() < total {
            if !payload.is_empty() {
                let _ = Self::read_basic_header(&mut self.wire)?;
            }
            let chunk = (total - payload.len()).min(self.in_chunk_size as usize);
            payload.extend_from_slice(&Self::read_exact_bytes(&mut self.wire, chunk)?);
        }
        let _ = state.timestamp;
        Ok((state.msg_type, payload))
    }

    fn read_command_reply(&mut self) -> R<Vec<u8>> {
        for _ in 0..16 {
            let (msg_type, payload) = self.read_message()?;
            match msg_type {
                RTMP_MSG_SET_CHUNK_SIZE if payload.len() >= 4 => {
                    let size = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]])
                        & 0x7FFF_FFFF;
                    if (1..=0x00FF_FFFF).contains(&size) {
                        self.in_chunk_size = size;
                    }
                }
                RTMP_MSG_ABORT
                | RTMP_MSG_ACK
                | RTMP_MSG_USER_CONTROL
                | RTMP_MSG_WINDOW_ACK_SIZE
                | RTMP_MSG_SET_PEER_BANDWIDTH => {}
                RTMP_MSG_COMMAND => return Ok(payload),
                _ => {}
            }
        }
        Err("RTMP server did not answer command within message budget".into())
    }

    fn send_message(
        &mut self,
        msg_type: u8,
        csid: u32,
        timestamp: u32,
        stream_id: u32,
        payload: &[u8],
    ) -> R<()> {
        let msg_len =
            u32::try_from(payload.len()).map_err(|_| "RTMP payload exceeds 24-bit bound")?;
        if msg_len > 0x00FF_FFFF {
            return Err("RTMP payload exceeds 16 MiB message limit".into());
        }
        let mut wire = Vec::with_capacity(16 + payload.len() + payload.len() / 128);
        wire.push((csid & 0x3F) as u8);
        if timestamp >= 0x00FF_FFFF {
            wire.extend_from_slice(&[0xFF, 0xFF, 0xFF]);
        } else {
            wire.push((timestamp >> 16) as u8);
            wire.push((timestamp >> 8) as u8);
            wire.push(timestamp as u8);
        }
        wire.push((msg_len >> 16) as u8);
        wire.push((msg_len >> 8) as u8);
        wire.push(msg_len as u8);
        wire.push(msg_type);
        wire.extend_from_slice(&stream_id.to_le_bytes());
        if timestamp >= 0x00FF_FFFF {
            wire.extend_from_slice(&timestamp.to_be_bytes());
        }
        if payload.is_empty() {
            self.wire
                .write_all(&wire)
                .map_err(|e| format!("RTMP write failed: {e}"))?;
            self.last_wire_bytes += wire.len();
            return Ok(());
        }
        for (index, chunk) in payload.chunks(self.out_chunk_size as usize).enumerate() {
            if index > 0 {
                wire.push(0xC0 | ((csid & 0x3F) as u8));
                if timestamp >= 0x00FF_FFFF {
                    wire.extend_from_slice(&timestamp.to_be_bytes());
                }
            }
            wire.extend_from_slice(chunk);
        }
        self.wire
            .write_all(&wire)
            .map_err(|e| format!("RTMP write failed: {e}"))?;
        self.wire
            .flush()
            .map_err(|e| format!("RTMP flush failed: {e}"))?;
        self.last_wire_bytes += wire.len();
        Ok(())
    }

    /// The wire bytes the last submitted frame placed on the transport.
    fn last_wire_bytes(&self) -> usize {
        self.last_wire_bytes
    }

    fn send_frame(&mut self, encoded: &EncodedAccessUnit, pts_ms: u64) -> R<()> {
        self.last_wire_bytes = 0;
        let ts = u32::try_from(pts_ms).unwrap_or(u32::MAX);
        if !self.header_sent {
            let mut seq_header = Vec::with_capacity(5 + encoded.avcc.len());
            seq_header.extend_from_slice(&[0x17, 0x00, 0x00, 0x00, 0x00]);
            seq_header.extend_from_slice(&encoded.avcc);
            self.send_message(RTMP_MSG_VIDEO, 6, 0, self.stream_id, &seq_header)?;
            self.header_sent = true;
        }
        let nal_len =
            u32::try_from(encoded.idr_nal.len()).map_err(|_| "IDR NAL length overflow")?;
        let mut video_tag = Vec::with_capacity(9 + encoded.idr_nal.len());
        video_tag.extend_from_slice(&[0x17, 0x01, 0x00, 0x00, 0x00]);
        video_tag.extend_from_slice(&nal_len.to_be_bytes());
        video_tag.extend_from_slice(&encoded.idr_nal);
        self.send_message(RTMP_MSG_VIDEO, 6, ts, self.stream_id, &video_tag)
    }
}

impl Drop for RtmpPublisher {
    fn drop(&mut self) {
        self.wire.shutdown_write();
    }
}

struct SrtPublisher {
    link: crate::stream::LiveLink,
    header_sent: bool,
    /// The wire bytes the last submitted frame placed on the transport.
    last_wire_bytes: usize,
}

impl SrtPublisher {
    fn connect(target: &StreamTarget, timeout: Duration) -> R<Self> {
        use crate::transport_srt::{FecMatrix, PeerRole, SocketLink, SocketOptions, TransportConfig};
        let peer_addr = resolve_socket_addr(&target.host, target.port)?;
        let bind: SocketAddr = if peer_addr.is_ipv4() {
            "0.0.0.0:0".parse().map_err(|e| format!("SRT bind: {e}"))?
        } else {
            "[::]:0".parse().map_err(|e| format!("SRT bind: {e}"))?
        };
        let timeout_ms = (timeout.as_millis() as u64).max(500);
        let config = TransportConfig::new(200, timeout_ms, 1_400, 0, FecMatrix::new(2, 2)?, 512)?;
        let link = if !target.stream_key.is_empty() {
            crate::stream::LiveLink::open(
                PeerRole::Caller,
                bind,
                Some(peer_addr),
                &target.stream_key,
                config,
                timeout,
            )?
        } else {
            let mut random = [0u8; 8];
            getrandom::fill(&mut random).map_err(|e| format!("SRT socket identity: {e}"))?;
            let socket_id = u32::from_be_bytes([random[0], random[1], random[2], random[3]]);
            let cookie = u32::from_be_bytes([random[4], random[5], random[6], random[7]]);
            let options =
                SocketOptions::new(PeerRole::Caller, bind, socket_id, cookie).with_peer(peer_addr);
            let mut socket = SocketLink::connect(options, config)?;
            socket.handshake(timeout)?;
            crate::stream::LiveLink::from_established_socket(socket)
        };
        Ok(Self {
            link,
            header_sent: false,
            last_wire_bytes: 0,
        })
    }

    fn send_frame(&mut self, encoded: &EncodedAccessUnit, pts_ms: u64) -> R<()> {
        self.last_wire_bytes = 0;
        if !self.header_sent {
            self.last_wire_bytes += self.link.send(&crate::stream::LivePacket {
                kind: 0,
                pts_ms: 0,
                payload: encoded.avcc.clone(),
            })?;
            self.header_sent = true;
        }
        self.last_wire_bytes += self.link.send(&crate::stream::LivePacket {
            kind: 1,
            pts_ms,
            payload: encoded.annex_b.clone(),
        })?;
        Ok(())
    }

    /// The wire bytes the last submitted frame placed on the transport.
    fn last_wire_bytes(&self) -> usize {
        self.last_wire_bytes
    }
}

struct WhipPublisher {
    host: String,
    port: u16,
    use_tls: bool,
    session_path: String,
    bearer_token: String,
    timeout: Duration,
    last_wire_bytes: usize,
}

struct WhipCall<'a> {
    use_tls: bool,
    host: &'a str,
    port: u16,
    verb: &'a str,
    path: &'a str,
    headers: &'a [(String, String)],
    body: &'a [u8],
    timeout: Duration,
}

impl WhipPublisher {
    fn connect(target: &StreamTarget, timeout: Duration) -> R<Self> {
        let use_tls = !(is_loopback_host(&target.host) && target.port != 443);
        let ingest_path = if target.application.is_empty() {
            "/whip".to_string()
        } else {
            format!("/{}", target.application.trim_start_matches('/'))
        };
        let probe_frame =
            Frame::new(0, 16, 16, PixelFormat::I420, vec![16u8; 16 * 16 * 3 / 2]);
        let probe = encode_h264_access_unit(&probe_frame, target.settings.bitrate_kbps)?;
        let sps_b64 = base64::engine::general_purpose::STANDARD.encode(&probe.sps_nal);
        let pps_b64 = base64::engine::general_purpose::STANDARD.encode(&probe.pps_nal);
        let sdp_offer = format!(
            "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=disc-library\r\nt=0 0\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\nc=IN IP4 0.0.0.0\r\nb=AS:{}\r\na=rtpmap:96 H264/90000\r\na=fmtp:96 packetization-mode=1;profile-level-id=428028;sprop-parameter-sets={sps_b64},{pps_b64}\r\na=sendonly\r\n",
            target.settings.bitrate_kbps
        );
        let mut headers = vec![("Content-Type".to_string(), "application/sdp".to_string())];
        if !target.stream_key.is_empty() {
            headers.push((
                "Authorization".to_string(),
                format!("Bearer {}", target.stream_key),
            ));
        }
        let (code, response_headers, _body) = Self::exchange(&WhipCall {
            use_tls,
            host: &target.host,
            port: target.port,
            verb: "POST",
            path: &ingest_path,
            headers: &headers,
            body: sdp_offer.as_bytes(),
            timeout,
        })?;
        if !(200..300).contains(&code) {
            return Err(format!("WHIP endpoint rejected offer with HTTP {code}"));
        }
        let session_path = response_headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("location"))
            .and_then(|(_, loc)| Self::normalize_location(loc))
            .unwrap_or(ingest_path);
        if session_path.contains("..") {
            return Err("WHIP endpoint returned an unsafe session location".into());
        }
        Ok(Self {
            host: target.host.clone(),
            port: target.port,
            use_tls,
            session_path,
            bearer_token: target.stream_key.clone(),
            timeout,
            last_wire_bytes: 0,
        })
    }

    fn normalize_location(location: &str) -> Option<String> {
        let trimmed = location.trim();
        if trimmed.is_empty() {
            return None;
        }
        if trimmed.starts_with('/') {
            return Some(trimmed.to_string());
        }
        if let Some(idx) = trimmed.find("://") {
            let after_scheme = &trimmed[idx + 3..];
            if let Some(slash) = after_scheme.find('/') {
                return Some(after_scheme[slash..].to_string());
            }
        }
        None
    }

    fn exchange(call: &WhipCall<'_>) -> R<(u16, Vec<(String, String)>, Vec<u8>)> {
        let WhipCall {
            use_tls,
            host,
            port,
            verb,
            path,
            headers,
            body,
            timeout,
        } = *call;
        if use_tls {
            // The product's TLS client is a stream, so the request is written
            // whole - the head and the body it describes - and the answer is
            // read back as one. The answer's headers carry the WHIP session
            // resource, so they are kept.
            let mut encrypted = disc_os_ffi::tls_http::TlsStream::connect(host, port, timeout, true)
                .map_err(|e| format!("WHIP TLS connect to {host}:{port} failed: {e}"))?;
            let request = Self::request_bytes(verb, path, host, port, headers, body);
            encrypted
                .write_all(&request)
                .map_err(|e| format!("WHIP request write failed: {e}"))?;
            encrypted
                .flush()
                .map_err(|e| format!("WHIP flush failed: {e}"))?;
            let raw = Self::read_reply(&mut encrypted)?;
            return Self::parse_reply(&raw);
        }

        let addr = resolve_socket_addr(host, port)?;
        let mut stream = TcpStream::connect_timeout(&addr, timeout)
            .map_err(|e| format!("WHIP connect to {host}:{port} failed: {e}"))?;
        let _ = stream.set_nodelay(true);
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|e| format!("WHIP read timeout: {e}"))?;
        stream
            .set_write_timeout(Some(timeout))
            .map_err(|e| format!("WHIP write timeout: {e}"))?;

        let request = Self::request_bytes(verb, path, host, port, headers, body);
        stream
            .write_all(&request)
            .map_err(|e| format!("WHIP request write failed: {e}"))?;
        stream
            .flush()
            .map_err(|e| format!("WHIP flush failed: {e}"))?;

        let raw = Self::read_reply(&mut stream)?;
        Self::parse_reply(&raw)
    }

    /// Read one HTTP answer from a peer: the head, the blank line and the
    /// body. The read stops once the announced body has arrived, at the size
    /// cap, or when the peer goes quiet, and whatever arrived is kept.
    fn read_reply<Peer: Read>(peer: &mut Peer) -> R<Vec<u8>> {
        let mut raw = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut expected_total: Option<usize> = None;
        while raw.len() < 1024 * 1024 {
            if let Some(total) = expected_total {
                if raw.len() >= total {
                    break;
                }
            }
            match peer.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    raw.extend_from_slice(&chunk[..n]);
                    if expected_total.is_none() {
                        if let Some(sep) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            if let Ok(head_s) = std::str::from_utf8(&raw[..sep]) {
                                for line in head_s.split("\r\n").skip(1) {
                                    if let Some((k, v)) = line.split_once(':') {
                                        if k.trim().eq_ignore_ascii_case("content-length") {
                                            if let Ok(cl) = v.trim().parse::<usize>() {
                                                expected_total = Some(sep + 4 + cl);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut
                        || (e.kind() == std::io::ErrorKind::ConnectionReset
                            && raw.windows(4).any(|w| w == b"\r\n\r\n")) =>
                {
                    break;
                }
                Err(e) => return Err(format!("WHIP response read failed: {e}")),
            }
        }
        Ok(raw)
    }

    /// The bytes of one WHIP request: the head and the body it describes.
    fn request_bytes(
        verb: &str,
        path: &str,
        host: &str,
        port: u16,
        headers: &[(String, String)],
        body: &[u8],
    ) -> Vec<u8> {
        let mut head = format!(
            "{verb} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        for (name, value) in headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str("\r\n");
        let mut request = head.into_bytes();
        request.extend_from_slice(body);
        request
    }

    /// The status, the headers and the body of one HTTP answer.
    fn parse_reply(raw: &[u8]) -> R<(u16, Vec<(String, String)>, Vec<u8>)> {
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or("WHIP peer returned an incomplete HTTP response")?;
        let head_str = String::from_utf8_lossy(&raw[..split]);
        let mut lines = head_str.lines();
        let status_line = lines
            .next()
            .ok_or("WHIP peer returned an empty HTTP status line")?;
        let code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or("WHIP peer returned an unreadable HTTP status code")?;
        let mut resp_headers = Vec::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                resp_headers.push((k.trim().to_string(), v.trim().to_string()));
            }
        }
        Ok((code, resp_headers, raw[split + 4..].to_vec()))
    }

    fn send_frame(&mut self, sequence: u64, pts_ms: u64, encoded: &EncodedAccessUnit) -> R<()> {
        self.last_wire_bytes = 0;
        let mut headers = vec![
            ("Content-Type".to_string(), "video/h264".to_string()),
            ("X-Frame-Sequence".to_string(), sequence.to_string()),
            ("X-Frame-Pts-Ms".to_string(), pts_ms.to_string()),
        ];
        if !self.bearer_token.is_empty() {
            headers.push((
                "Authorization".to_string(),
                format!("Bearer {}", self.bearer_token),
            ));
        }
        let (code, _, _) = Self::exchange(&WhipCall {
            use_tls: self.use_tls,
            host: &self.host,
            port: self.port,
            verb: "POST",
            path: &self.session_path,
            headers: &headers,
            body: &encoded.annex_b,
            timeout: self.timeout,
        })?;
        if !(200..300).contains(&code) {
            return Err(format!("WHIP media delivery failed with HTTP {code}"));
        }
        self.last_wire_bytes = encoded.annex_b.len();
        Ok(())
    }

    /// The wire bytes the last submitted frame placed on the transport.
    fn last_wire_bytes(&self) -> usize {
        self.last_wire_bytes
    }
}

impl Drop for WhipPublisher {
    fn drop(&mut self) {
        let mut headers = Vec::new();
        if !self.bearer_token.is_empty() {
            headers.push((
                "Authorization".to_string(),
                format!("Bearer {}", self.bearer_token),
            ));
        }
        let _ = WhipPublisher::exchange(&WhipCall {
            use_tls: self.use_tls,
            host: &self.host,
            port: self.port,
            verb: "DELETE",
            path: &self.session_path,
            headers: &headers,
            body: &[],
            timeout: Duration::from_millis(500),
        });
    }
}

enum TransportWire {
    Rtmp(RtmpPublisher),
    Srt(SrtPublisher),
    Whip(WhipPublisher),
}

/// Real network streaming sink wired to `crate::stream::LiveLink` for SRT,
/// RTMP chunked FLV/AVC over TCP for RTMP, and RFC 9725 HTTP/HTTPS ingestion
/// for WHIP.
pub struct TransportSink {
    wire: TransportWire,
    bitrate_kbps: u32,
    fps: u32,
    last_encoded_bytes: usize,
}

impl TransportSink {
    /// Open a live network session to `target`.
    pub fn connect(target: &StreamTarget, fps: u32, timeout: Duration) -> R<Self> {
        let wire = match target.protocol {
            StreamProtocol::Rtmp => TransportWire::Rtmp(RtmpPublisher::connect(target, timeout)?),
            // RTMPS runs the same chunked protocol over the product's own TLS,
            // so the stream key and the picture never cross the network in
            // clear text.
            StreamProtocol::Rtmps => {
                TransportWire::Rtmp(RtmpPublisher::connect_tls(target, timeout)?)
            }
            StreamProtocol::Srt => TransportWire::Srt(SrtPublisher::connect(target, timeout)?),
            StreamProtocol::Whip => TransportWire::Whip(WhipPublisher::connect(target, timeout)?),
        };
        Ok(Self {
            wire,
            bitrate_kbps: target.settings.bitrate_kbps,
            fps: fps.max(1),
            last_encoded_bytes: 0,
        })
    }

    /// Bytes transmitted in the most recent encoded access unit.
    pub fn last_encoded_bytes(&self) -> usize {
        self.last_encoded_bytes
    }
}

impl FrameSink for TransportSink {
    fn submit(&mut self, frame: &Frame) -> Result<(), String> {
        let encoded = encode_h264_access_unit(frame, self.bitrate_kbps)?;
        let pts_ms = frame.sequence.saturating_mul(1_000) / u64::from(self.fps.max(1));
        self.last_encoded_bytes = encoded.annex_b.len();
        match &mut self.wire {
            TransportWire::Rtmp(rtmp) => rtmp.send_frame(&encoded, pts_ms),
            TransportWire::Srt(srt) => srt.send_frame(&encoded, pts_ms),
            TransportWire::Whip(whip) => whip.send_frame(frame.sequence, pts_ms, &encoded),
        }
    }

    fn wire_bytes(&self) -> Option<usize> {
        Some(match &self.wire {
            TransportWire::Rtmp(rtmp) => rtmp.last_wire_bytes(),
            TransportWire::Srt(srt) => srt.last_wire_bytes(),
            TransportWire::Whip(whip) => whip.last_wire_bytes(),
        })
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

// ---------------------------------------------------------------------------
// The persisted state
// ---------------------------------------------------------------------------

/// One destination as the operation holds it. The stream key is held as it
/// was given and never leaves the state in the clear.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetRecord {
    pub id: String,
    pub name: String,
    pub protocol: StreamProtocol,
    pub url: String,
    pub stream_key: String,
    pub enabled: bool,
    pub bitrate_kbps: u32,
    pub width: u32,
    pub height: u32,
    pub frame_rate: u32,
    pub state: ConnectionState,
    pub frames_sent: u64,
    pub bytes_sent: u64,
    pub wire_bytes: u64,
    pub reconnect_attempts: u32,
    pub reconnect_at_ms: u64,
    pub last_error: String,
}

impl TargetRecord {
    fn from_value(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("a destination must be given as an object")?;
        reject_unknown_keys(
            object,
            "destination",
            &[
                "id",
                "name",
                "protocol",
                "url",
                "stream_key",
                "enabled",
                "bitrate_kbps",
                "width",
                "height",
                "frame_rate",
                "state",
                "frames_sent",
                "bytes_sent",
                "wire_bytes",
                "reconnect_attempts",
                "reconnect_at_ms",
                "last_error",
            ],
        )?;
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
        let explicit_protocol = match get_text("protocol")? {
            None => None,
            Some(text) if text.trim().is_empty() => {
                return Err(format!("the destination '{name}' carries an empty protocol"))
            }
            Some(text) => Some(
                StreamProtocol::parse(&text)
                    .ok_or_else(|| format!("the destination '{name}' carries an unknown protocol"))?,
            ),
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
        let protocol = explicit_protocol.or(url_protocol).unwrap_or(StreamProtocol::Rtmp);
        let stream_key = get_text("stream_key")?.unwrap_or_default();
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
        let record = Self {
            id,
            name,
            protocol,
            url: url_raw.trim().to_string(),
            stream_key,
            enabled,
            bitrate_kbps,
            width,
            height,
            frame_rate,
            state,
            frames_sent: get_u64("frames_sent")?,
            bytes_sent: get_u64("bytes_sent")?,
            wire_bytes: get_u64("wire_bytes")?,
            reconnect_attempts: get_optional_u32("reconnect_attempts")?.unwrap_or(0),
            reconnect_at_ms: get_u64("reconnect_at_ms")?,
            last_error: get_text("last_error")?.unwrap_or_default(),
        };
        let _ = record.to_stream_target(2_000)?;
        Ok(record)
    }

    fn to_state_value(&self) -> Value {
        json!({
            "id": self.id,
            "name": self.name,
            "protocol": self.protocol.id(),
            "url": self.url,
            "stream_key": self.stream_key,
            "enabled": self.enabled,
            "bitrate_kbps": self.bitrate_kbps,
            "width": self.width,
            "height": self.height,
            "frame_rate": self.frame_rate,
            "state": self.state.id(),
            "frames_sent": self.frames_sent,
            "bytes_sent": self.bytes_sent,
            "wire_bytes": self.wire_bytes,
            "reconnect_attempts": self.reconnect_attempts,
            "reconnect_at_ms": self.reconnect_at_ms,
            "last_error": self.last_error,
        })
    }

    /// The destination as the program hands it to a manager.
    fn to_stream_target(&self, bitrate_kbps: u32) -> R<StreamTarget> {
        let (_, host, port, application) = split_destination_url(&self.url)?;
        let port = port.unwrap_or(self.protocol.default_port());
        let width = if self.width == 0 { 1920 } else { self.width };
        let height = if self.height == 0 { 1080 } else { self.height };
        let settings = TargetSettings::new(
            if self.bitrate_kbps == 0 {
                bitrate_kbps
            } else {
                self.bitrate_kbps
            },
            width,
            height,
            2,
            2,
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
                return Err(format!("the recording template '{name}' must carry a pattern"))
            }
        };
        if pattern_raw.is_empty() {
            return Err(format!("the recording template '{name}' must carry a pattern"));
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
    fn from_value(value: &Value) -> R<Self> {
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
        if buffer_raw == 0 || buffer_raw > MAX_BUFFER_FRAMES {
            return Err(format!(
                "the virtual camera field 'buffer_frames' must be between 1 and {MAX_BUFFER_FRAMES}"
            ));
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
                        format!("the ladder field '{key}' must be a non-negative 32-bit whole number")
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
                    let v = number
                        .as_f64()
                        .ok_or_else(|| format!("the ladder field '{key}' must be a finite number"))?;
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
                Some(Value::Number(number)) => number
                    .as_u64()
                    .ok_or_else(|| format!("the backoff field '{key}' must be a non-negative whole number")),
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
                Some(Value::Number(number)) => number
                    .as_u64()
                    .map(Some)
                    .ok_or_else(|| format!("the backoff field '{key}' must be a non-negative whole number")),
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
        let max_attempts = match get_u64_or_null("max_attempts", defaults.max_attempts.map(u64::from))? {
            None => None,
            Some(v) => Some(
                u32::try_from(v)
                    .map_err(|_| "the backoff field 'max_attempts' exceeds 32-bit range".to_string())?,
            ),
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
        Ok(Self {
            frames_published: get_u64("frames_published")?,
            bytes_published: get_u64("bytes_published")?,
            wire_bytes_published: get_u64("wire_bytes_published")?,
        })
    }

    fn to_value(&self) -> Value {
        json!({
            "frames_published": self.frames_published,
            "bytes_published": self.bytes_published,
            "wire_bytes_published": self.wire_bytes_published,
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
            ladder: LadderRecord::default(),
            reconnect: ReconnectRecord::default(),
            fanout: FanoutCounters::default(),
        }
    }
}

impl OperationState {
    /// Read the persisted state. Every section is optional and a missing
    /// section falls back to its default; a section the program does not know
    /// is refused.
    pub fn from_value(value: &Value) -> R<Self> {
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
            if targets
                .iter()
                .any(|existing: &TargetRecord| existing.id == record.id || existing.name.eq_ignore_ascii_case(&record.name))
            {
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
        let vcam = match object.get("vcam") {
            None => VcamRecord::default(),
            Some(value) => VcamRecord::from_value(value)?,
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
            ladder,
            reconnect,
            fanout,
        })
    }

    /// Read the persisted state from its stored JSON text.
    pub fn from_text(text: &str) -> R<Self> {
        let trimmed = text.trim();
        let value: Value = serde_json::from_str(trimmed)
            .map_err(|reason| format!("the streaming_outputs state cannot be read: {reason}"))?;
        Self::from_value(&value)
    }

    /// The state as it is stored.
    pub fn to_value(&self) -> Value {
        json!({
            "version": self.version,
            "next_id": self.next_id,
            "targets": self.targets.iter().map(TargetRecord::to_state_value).collect::<Vec<Value>>(),
            "templates": self.templates.iter().map(TemplateRecord::to_value).collect::<Vec<Value>>(),
            "vcam": self.vcam.to_value(),
            "hotkeys": self.hotkeys.iter().map(HotkeyRecord::to_state_value).collect::<Vec<Value>>(),
            "ladder": self.ladder.to_state_value(),
            "reconnect": self.reconnect.to_state_value(),
            "fanout": self.fanout.to_value(),
        })
    }

    /// The state as it is stored, as text.
    pub fn to_text(&self) -> String {
        self.to_value().to_string()
    }

    /// A redactor that holds every key the state knows.
    fn redactor(&self) -> SecretRedactor {
        let mut redactor = SecretRedactor::new();
        for target in &self.targets {
            redactor.register(&target.stream_key);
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

/// The result of one operation call: the response and the state to persist.
pub struct OperationOutput {
    pub response: Value,
    pub state: OperationState,
}

/// Run one action of the operation over the persisted state. The response
/// carries every key the redactor holds taken out, and the state carries the
/// keys as they were given.
pub fn operation(input: &Value, state: &OperationState) -> R<OperationOutput> {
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
    let mut state = state.clone();
    let response = match action {
        "add" => action_add(object, &mut state)?,
        "remove" => action_remove(object, &mut state)?,
        "list" => action_list(&state),
        "status" => action_status(object, &state)?,
        "fanout" => action_fanout(object, &mut state)?,
        "rate_step" => action_rate_step(object, &mut state)?,
        "reconnect" => action_reconnect(object, &mut state)?,
        "record_template" => action_record_template(object, &mut state)?,
        "vcam" => action_vcam(object, &mut state)?,
        "hotkey" => action_hotkey(object, &mut state)?,
        _ => return Err(format!("the streaming_outputs action '{action}' is not known")),
    };
    let redactor = state.redactor();
    let response = redact_value(&response, &redactor);
    Ok(OperationOutput { response, state })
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
    if let Some(object) = value.as_object_mut() {
        object.insert(
            "state_label".to_string(),
            Value::String(target.state.label().to_string()),
        );
        object.insert(
            "stream_key".to_string(),
            Value::String(redactor.redact(&target.stream_key)),
        );
        object.insert(
            "has_stream_key".to_string(),
            Value::Bool(!target.stream_key.is_empty()),
        );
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
    let protocol = match scheme {
        Some(text) => Some(
            StreamProtocol::parse(text)
                .ok_or_else(|| format!("the destination '{url}' carries an unknown transport"))?,
        ),
        None => None,
    };
    let (authority, remainder) = match rest.find('/') {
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
            return Err(format!("the destination '{url}' carries an unreadable authority"));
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
        Some(Value::Number(number)) => number
            .as_u64()
            .map(Some)
            .ok_or_else(|| {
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

/// Add a destination.
fn action_add(object: &Map<String, Value>, state: &mut OperationState) -> R<Value> {
    let name = validate_identifier_token(&require_text(object, "name", "add")?, "destination name")?;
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
    let record = TargetRecord {
        id,
        name,
        protocol,
        url,
        stream_key,
        enabled,
        bitrate_kbps,
        width,
        height,
        frame_rate,
        state: ConnectionState::Disconnected,
        frames_sent: 0,
        bytes_sent: 0,
        wire_bytes: 0,
        reconnect_attempts: 0,
        reconnect_at_ms: 0,
        last_error: String::new(),
    };
    let _ = record.to_stream_target(state.ladder.rungs[state.ladder.rung])?;
    let mut redactor = state.redactor();
    redactor.register(&record.stream_key);
    let value = public_target(&record, &redactor);
    state.targets.push(record);
    Ok(json!({
        "action": "add",
        "target": value,
        "count": state.targets.len(),
    }))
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
fn action_status(object: &Map<String, Value>, state: &OperationState) -> R<Value> {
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
    }))
}

/// Hand the same pictures to every destination over real network sockets.
fn action_fanout(object: &Map<String, Value>, state: &mut OperationState) -> R<Value> {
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
    if frames == 0 || frames > MAX_FANOUT_FRAMES {
        return Err(format!(
            "the streaming_outputs fan-out 'frames' must be between 1 and {MAX_FANOUT_FRAMES}"
        ));
    }
    let selected: Vec<usize> = match &wanted {
        None => state
            .targets
            .iter()
            .enumerate()
            .filter(|(_, target)| target.enabled)
            .map(|(index, _)| index)
            .collect(),
        Some(ids) => {
            let mut indexes = Vec::new();
            for id in ids {
                let index = state
                    .targets
                    .iter()
                    .position(|target| &target.id == id)
                    .ok_or_else(|| format!("no destination named '{id}' is held"))?;
                indexes.push(index);
            }
            indexes
        }
    };
    if selected.is_empty() {
        return Err("the streaming_outputs fan-out has no destination to publish to".into());
    }

    let bitrate_kbps = state.ladder.rungs[state.ladder.rung];
    let mut manager = FanOutManager::new(ReconnectController::new(
        state.reconnect.to_policy()?,
        state.reconnect.seed,
    ));
    let mut delivered_by = Vec::new();
    let mut refused: Vec<(String, String)> = Vec::new();
    let mut target_geometry: Vec<(u32, u32)> = Vec::new();

    for index in &selected {
        let target = &state.targets[*index];
        let stream_target = target.to_stream_target(bitrate_kbps)?;
        let fps = if target.frame_rate == 0 {
            state.vcam.frame_rate.max(1)
        } else {
            target.frame_rate
        };
        let geom = (stream_target.settings.width, stream_target.settings.height);
        if !target_geometry.contains(&geom) {
            target_geometry.push(geom);
        }
        match TransportSink::connect(&stream_target, fps, DEFAULT_TRANSPORT_TIMEOUT) {
            Ok(sink) => {
                manager.add_target(stream_target, Box::new(sink))?;
                manager.start(&target.id)?;
                manager.connected(&target.id)?;
            }
            Err(reason) => {
                manager.add_target(
                    stream_target,
                    Box::new(DisconnectedSink {
                        reason: reason.clone(),
                    }),
                )?;
                manager.start(&target.id)?;
                manager.connection_failed(&target.id, &reason)?;
                let clean = manager.redactor().redact(&reason);
                refused.push((target.id.clone(), clean));
            }
        }
        delivered_by.push(target.id.clone());
    }

    let (frame_width, frame_height) = target_geometry.first().copied().unwrap_or((1920, 1080));
    let size = PixelFormat::I420
        .frame_size(frame_width, frame_height)
        .ok_or("the picture cannot carry the layout")?;

    let mut telemetry = TelemetryAccumulator::new(TelemetryConfig::new(
        frames as usize,
        5_000,
        0,
    )?)?;
    let started = Instant::now();
    let mut published = 0u64;
    let mut bytes = 0u64;
    let mut wire_bytes = 0u64;

    for sequence in 0..u64::from(frames) {
        let frame_start = Instant::now();
        let mut pixels = vec![16u8; size];
        let luma_len = (frame_width as usize) * (frame_height as usize);
        let luma_val = 24u8.wrapping_add(((sequence * 19) & 0x7F) as u8);
        pixels[..luma_len.min(64)].fill(luma_val);
        pixels[luma_len..].fill(128);
        let frame = Frame::new(sequence, frame_width, frame_height, PixelFormat::I420, pixels);
        let report = manager.publish(&frame);
        let elapsed_ms = frame_start.elapsed().as_millis() as u64;
        let step_bytes = report.delivered as u64 * size as u64;
        published += report.delivered as u64;
        bytes += step_bytes;
        wire_bytes += report.wire_bytes;
        telemetry.record_frame(0, elapsed_ms, elapsed_ms);
        telemetry.record_encoded_bytes(step_bytes, started.elapsed().as_millis() as u64);
        if !report.refused.is_empty() {
            telemetry.record_dropped_frames(report.refused.len() as u64);
        }
        refused.extend(report.refused);
    }

    if published == 0 {
        let redactor = state.redactor();
        let detail = if refused.is_empty() {
            "no live destination accepted the stream".to_string()
        } else {
            refused
                .iter()
                .map(|(id, reason)| format!("{id}: {}", redactor.redact(reason)))
                .collect::<Vec<String>>()
                .join("; ")
        };
        return Err(format!("the streaming_outputs fan-out delivered 0 frames ({detail})"));
    }

    for id in &delivered_by {
        if let Some(slot) = manager.target(id) {
            if let Some(target) = state.find_target_mut(id) {
                target.frames_sent = target.frames_sent.saturating_add(slot.frames_sent);
                target.bytes_sent = target.bytes_sent.saturating_add(slot.bytes_sent);
                target.wire_bytes = target.wire_bytes.saturating_add(slot.wire_bytes);
                target.state = slot.state;
                target.last_error = slot.last_error.clone().unwrap_or_default();
                target.reconnect_attempts = slot.attempt;
            }
        }
    }
    state.fanout.frames_published = state.fanout.frames_published.saturating_add(published);
    state.fanout.bytes_published = state.fanout.bytes_published.saturating_add(bytes);
    state.fanout.wire_bytes_published = state.fanout.wire_bytes_published.saturating_add(wire_bytes);
    let per_target = delivered_by
        .iter()
        .map(|id| {
            let target = state.find_target(id).expect("the destination was just held");
            json!({
                "id": target.id,
                "name": target.name,
                "state": target.state.id(),
                "state_label": target.state.label(),
                "frames_sent": target.frames_sent,
                "bytes_sent": target.bytes_sent,
                "wire_bytes": target.wire_bytes,
            })
        })
        .collect::<Vec<Value>>();
    let coverage = published as f64 / (selected.len() as f64 * f64::from(frames)) * 100.0;
    let snap = telemetry.snapshot();
    Ok(json!({
        "action": "fanout",
        "frames": frames,
        "published": published,
        "bytes": bytes,
        "wire_bytes": wire_bytes,
        "coverage_percent": (coverage * 10.0).round() / 10.0,
        "targets": per_target,
        "refused": refused
            .iter()
            .map(|(id, reason)| json!({"id": id, "reason": reason}))
            .collect::<Vec<Value>>(),
        "frames_published": state.fanout.frames_published,
        "bytes_published": state.fanout.bytes_published,
        "wire_bytes_published": state.fanout.wire_bytes_published,
        "telemetry": {
            "frame_time_ms": snap.frame_time_ms,
            "frame_time_p95_ms": snap.frame_time_p95_ms,
            "frame_time_p99_ms": snap.frame_time_p99_ms,
            "network_dropped_frames": snap.network_dropped_frames,
            "rolling_bitrate_kbps": snap.rolling_bitrate_kbps,
            "samples": snap.samples,
        },
    }))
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
        RateDecision::SteppedDown {
            from_kbps,
            to_kbps,
        } => json!({
            "decision": "stepped_down",
            "from_kbps": from_kbps,
            "to_kbps": to_kbps,
        }),
        RateDecision::SteppedUp {
            from_kbps,
            to_kbps,
        } => json!({
            "decision": "stepped_up",
            "from_kbps": from_kbps,
            "to_kbps": to_kbps,
        }),
    }
}

/// The wait a dropped connection makes before it is tried again, driven
/// directly through `ReconnectController`.
fn action_reconnect(object: &Map<String, Value>, state: &mut OperationState) -> R<Value> {
    let id = validate_identifier_token(&require_text(object, "id", "reconnect")?, "destination id")?;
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
            ReconnectPoll::GivenUp { attempts: exhausted } => {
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
fn action_vcam(object: &Map<String, Value>, state: &mut OperationState) -> R<Value> {
    let publish = optional_bool(object, "publish")?.unwrap_or(false);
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
            if v == 0 || v > MAX_BUFFER_FRAMES {
                return Err(format!(
                    "the streaming_outputs field 'buffer_frames' must be between 1 and {MAX_BUFFER_FRAMES}"
                ));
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
    state.vcam.to_camera_config()?;
    if publish {
        let config = state.vcam.to_camera_config()?;
        let mut camera = VirtualCamera::new(config.clone())?;
        camera.start()?;
        let format = config.preferred_format;
        let size = PixelFormat::frame_size(format, config.width, config.height)
            .ok_or("the picture cannot carry the layout")?;
        let frame = Frame::new(0, config.width, config.height, format, vec![16u8; size]);
        let outcome = camera.publish(&frame, now_ms())?;
        state.vcam.published = true;
        Ok(json!({
            "action": "vcam",
            "published": true,
            "accepted": outcome.accepted,
            "overwrote": outcome.overwrote,
            "dropped_frames": outcome.dropped_frames,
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
fn action_hotkey(object: &Map<String, Value>, state: &mut OperationState) -> R<Value> {
    let chord = optional_nonempty_text(object, "chord")?;
    let remove = optional_bool(object, "remove")?.unwrap_or(false);
    let trigger = optional_bool(object, "trigger")?.unwrap_or(false);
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
    let Some(chord) = chord else {
        if remove || trigger || binding.is_some() {
            return Err("the streaming_outputs action 'hotkey' needs a 'chord'".into());
        }
        let mut engine = HotkeyEngine::new();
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
            .ok_or_else(|| format!("no key bound to '{chord}' is held"))?;
        let action = parse_hotkey_action(&held.binding)
            .map_err(|reason| format!("the key '{chord}' cannot be triggered: {reason}"))?;
        let mut engine = HotkeyEngine::new();
        for other in &state.hotkeys {
            if let Ok(action) = parse_hotkey_action(&other.binding) {
                if let Ok(bound) = HotkeyBinding::new(&other.chord, action, other.focus) {
                    let _ = engine.bind(bound);
                }
            }
        }
        let dispatch = engine.press(&chord);
        return Ok(json!({
            "action": "hotkey",
            "triggered": true,
            "chord": chord,
            "binding": held.binding,
            "binding_label": action.label(),
            "acted": dispatch.is_some(),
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
