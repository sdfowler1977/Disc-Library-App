//! Live network stream health, protocol telemetry and the adaptive bitrate
//! ladder.
//!
//! A live program is published to several destinations at once, and every
//! destination speaks a different transport: SRT over UDP with its own
//! retransmission, RTMP and RTMPS over TCP, and WHIP over HTTP with a WebRTC
//! session underneath. Each transport reports its health in its own
//! counters, and an operator watching a live program needs one readable
//! picture of all of them at the same instant.
//!
//! This module keeps that picture. Every destination owns a
//! [`TelemetryRing`] that retains the newest [`HealthSample`] readings -
//! round-trip time, jitter, packet loss, delivered bitrate, dropped frames
//! and send-buffer depth - and an [`AbrLadderMonitor`] that turns those
//! readings into bitrate ladder decisions against operator-set step-down and
//! step-up thresholds.
//!
//! The ladder rungs and every threshold are configured at run time: nothing
//! here carries a hard ceiling. A ring capacity of zero keeps every sample
//! the program records, which is the uncapped reading an operator asks for
//! when debugging a delivery.
//!
//! # The shape of a sample
//!
//! A [`HealthSample`] is one observation of one destination. It carries the
//! wire counters the transport reported, normalised onto one scale, plus the
//! protocol that produced them. Samples are append-only: a ring evicts the
//! oldest reading when it is full, and never rewrites one it holds.
//!
//! # The shape of a decision
//!
//! An [`AbrDecision`] names the rung the ladder held before the decision, the
//! rung it holds after, the direction it moved, and every threshold the
//! sample breached. A step-down happens on the first breached sample; a
//! step-up waits for [`AbrThresholds::stable_samples_before_step_up`]
//! consecutive clean samples, so a ladder does not oscillate on a single
//! good reading.
//!
//! # Secrets
//!
//! A destination is named by an ingest URL that carries a stream key. The
//! [`SecretRedactor`] from the streaming outputs strips the key from every
//! string this module returns, so a status report, an error message and a
//! persisted document carry the host and the path but never the key.

use crate::streaming_outputs::{BitrateLadder, StreamProtocol};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fmt;

/// The error type every entry point of this module returns.
pub type R<T> = Result<T, String>;

/// The transports this module reads health from, in the order a status
/// report lists them.
pub const PROTOCOLS: [&str; 4] = ["srt", "rtmp", "rtmps", "whip"];

/// The actions the operation accepts.
pub const ACTIONS: &[&str] = &[
    "status",
    "watch",
    "unwatch",
    "sample",
    "ladder",
    "thresholds",
    "evaluate",
    "window",
    "protocol",
    "clear",
    "reset",
];

/// The ring capacity a destination starts with: the newest 240 readings,
/// which at one sample per second covers four minutes of delivery.
pub const DEFAULT_RING_CAPACITY: usize = 240;

/// The decision history capacity a destination starts with: the newest 240
/// ladder decisions. Zero keeps every decision (uncapped / YOLO).
pub const DEFAULT_DECISION_CAPACITY: usize = 240;

/// The ladder rungs a destination starts with, in kilobits per second.
pub const DEFAULT_LADDER_RUNGS: [u32; 5] = [400, 800, 1500, 3000, 6000];

/// The number of rungs the rate moves in one step.
pub const DEFAULT_RUNGS_PER_STEP: u32 = 1;

/// How many consecutive clean samples a ladder waits before it steps up.
pub const DEFAULT_STABLE_SAMPLES_BEFORE_STEP_UP: u32 = 5;

/// The round-trip time, in milliseconds, above which a ladder steps down.
pub const DEFAULT_RTT_STEP_DOWN_MS: f64 = 250.0;

/// The round-trip time, in milliseconds, at or below which a ladder may step
/// up.
pub const DEFAULT_RTT_STEP_UP_MS: f64 = 120.0;

/// The interarrival jitter, in milliseconds, above which a ladder steps down.
pub const DEFAULT_JITTER_STEP_DOWN_MS: f64 = 60.0;

/// The interarrival jitter, in milliseconds, at or below which a ladder may
/// step up.
pub const DEFAULT_JITTER_STEP_UP_MS: f64 = 25.0;

/// The packet loss, in percent, above which a ladder steps down.
pub const DEFAULT_PACKET_LOSS_STEP_DOWN_PERCENT: f64 = 3.0;

/// The packet loss, in percent, at or below which a ladder may step up.
pub const DEFAULT_PACKET_LOSS_STEP_UP_PERCENT: f64 = 1.0;

/// The dropped frames above which a ladder steps down.
pub const DEFAULT_DROPPED_FRAMES_STEP_DOWN: u64 = 30;

/// The dropped frames at or below which a ladder may step up.
pub const DEFAULT_DROPPED_FRAMES_STEP_UP: u64 = 5;

/// The send-buffer depth, in percent, above which a ladder steps down.
pub const DEFAULT_SEND_BUFFER_STEP_DOWN_PERCENT: f64 = 80.0;

/// The send-buffer depth, in percent, at or below which a ladder may step
/// up.
pub const DEFAULT_SEND_BUFFER_STEP_UP_PERCENT: f64 = 40.0;

// ---------------------------------------------------------------------------
// Measurement provenance
// ---------------------------------------------------------------------------

/// How a telemetry measurement was obtained.
///
/// Distinguishes measurements backed by receiver feedback or a peer
/// round-trip exchange from local sender-side estimates or counters so
/// operators and ABR logic never mistake a local send proxy for confirmed
/// destination delivery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetricOrigin {
    /// Confirmed by receiver feedback or a peer round-trip exchange
    /// (e.g. SRT ACK/NAK/handshake, RTMP handshake/command/ping RTT,
    /// WHIP ICE/STUN/RTCP RR/TWCC).
    ReceiverMeasured,
    /// Measured locally on the sender side without receiver confirmation
    /// (e.g. local wire transmit rate, SRT send-window occupancy, locally
    /// dropped frames, locally accepted frame/byte counts).
    LocalEstimate,
}

impl MetricOrigin {
    /// The origin by its wire name.
    pub fn wire_name(self) -> &'static str {
        match self {
            Self::ReceiverMeasured => "receiver_measured",
            Self::LocalEstimate => "local_estimate",
        }
    }

    /// Parse an origin by its wire name.
    pub fn parse(name: &str) -> R<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "receiver_measured" => Ok(Self::ReceiverMeasured),
            "local_estimate" => Ok(Self::LocalEstimate),
            other => Err(format!(
                "unknown metric origin '{other}', expected receiver_measured or local_estimate"
            )),
        }
    }
}

impl fmt::Display for MetricOrigin {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.wire_name())
    }
}

/// Per-metric provenance carried alongside a [`HealthSample`] or
/// [`ProtocolCounters`] snapshot.
///
/// An absent metric always carries `None` provenance. `delivery` indicates
/// whether `frames_sent` and `bytes_sent` reflect receiver-acknowledged
/// totals or locally accepted sender counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct MetricSources {
    pub rtt_ms: Option<MetricOrigin>,
    pub jitter_ms: Option<MetricOrigin>,
    pub packet_loss_percent: Option<MetricOrigin>,
    pub bitrate_kbps: Option<MetricOrigin>,
    pub dropped_frames: Option<MetricOrigin>,
    pub send_buffer_percent: Option<MetricOrigin>,
    pub delivery: Option<MetricOrigin>,
}

impl MetricSources {
    /// Whether no provenance field is populated.
    pub fn is_empty(&self) -> bool {
        self.rtt_ms.is_none()
            && self.jitter_ms.is_none()
            && self.packet_loss_percent.is_none()
            && self.bitrate_kbps.is_none()
            && self.dropped_frames.is_none()
            && self.send_buffer_percent.is_none()
            && self.delivery.is_none()
    }

    /// Clear provenance entries for any metric that is absent (`None`).
    fn sanitize(
        self,
        rtt_ms: Option<f64>,
        jitter_ms: Option<f64>,
        packet_loss_percent: Option<f64>,
        bitrate_kbps: Option<f64>,
        dropped_frames: Option<u64>,
        send_buffer_percent: Option<f64>,
    ) -> Self {
        Self {
            rtt_ms: rtt_ms.and(self.rtt_ms),
            jitter_ms: jitter_ms.and(self.jitter_ms),
            packet_loss_percent: packet_loss_percent.and(self.packet_loss_percent),
            bitrate_kbps: bitrate_kbps.and(self.bitrate_kbps),
            dropped_frames: dropped_frames.and(self.dropped_frames),
            send_buffer_percent: send_buffer_percent.and(self.send_buffer_percent),
            delivery: self.delivery,
        }
    }

    /// The provenance map as a JSON object.
    pub fn to_json(&self) -> Value {
        json!({
            "rtt_ms": self.rtt_ms.map(MetricOrigin::wire_name),
            "jitter_ms": self.jitter_ms.map(MetricOrigin::wire_name),
            "packet_loss_percent": self.packet_loss_percent.map(MetricOrigin::wire_name),
            "bitrate_kbps": self.bitrate_kbps.map(MetricOrigin::wire_name),
            "dropped_frames": self.dropped_frames.map(MetricOrigin::wire_name),
            "send_buffer_percent": self.send_buffer_percent.map(MetricOrigin::wire_name),
            "delivery": self.delivery.map(MetricOrigin::wire_name),
        })
    }

    /// Read provenance back from a JSON object.
    pub fn from_json(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| "measurement_sources must be a JSON object".to_owned())?;
        reject_unknown_keys(
            object,
            "measurement_sources",
            &[
                "rtt_ms",
                "jitter_ms",
                "packet_loss_percent",
                "bitrate_kbps",
                "dropped_frames",
                "send_buffer_percent",
                "delivery",
            ],
        )?;
        let read_origin = |key: &str| -> R<Option<MetricOrigin>> {
            match object.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::String(s)) => MetricOrigin::parse(s).map(Some),
                Some(_) => Err(format!(
                    "measurement_sources.{key} must be 'receiver_measured' or 'local_estimate'"
                )),
            }
        };
        Ok(Self {
            rtt_ms: read_origin("rtt_ms")?,
            jitter_ms: read_origin("jitter_ms")?,
            packet_loss_percent: read_origin("packet_loss_percent")?,
            bitrate_kbps: read_origin("bitrate_kbps")?,
            dropped_frames: read_origin("dropped_frames")?,
            send_buffer_percent: read_origin("send_buffer_percent")?,
            delivery: read_origin("delivery")?,
        })
    }
}

// ---------------------------------------------------------------------------
// The sample
// ---------------------------------------------------------------------------

/// One telemetry observation of one destination.
///
/// Every metric field is a reading the transport actually measured,
/// normalised onto one scale so a status report can compare an SRT leg with
/// an RTMP leg. A metric that was not measured is carried as `None` — never
/// fabricated as zero — so missing telemetry cannot masquerade as a clean
/// reading or trigger a false bitrate step-up. [`MetricSources`] records
/// whether each reading came from receiver feedback / peer round-trip
/// measurement or from a local sender-side measurement/estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HealthSample {
    /// The position of this sample inside its destination's ring, counting
    /// from one. It never repeats inside one destination.
    pub sequence: u64,
    /// The transport that produced the reading.
    pub protocol: StreamProtocol,
    /// The round-trip time to the destination, in milliseconds.
    pub rtt_ms: Option<f64>,
    /// The interarrival / receiver jitter, in milliseconds.
    pub jitter_ms: Option<f64>,
    /// The share of packets that did not arrive, in percent (`0.0..=100.0`).
    pub packet_loss_percent: Option<f64>,
    /// Measured stream bitrate in kilobits per second. Check
    /// `measurement_sources.bitrate_kbps` for whether this is receiver-confirmed
    /// throughput or a local wire transmit-rate estimate.
    pub bitrate_kbps: Option<f64>,
    /// Frames or packets dropped during transmission.
    pub dropped_frames: Option<u64>,
    /// Measured transport send-buffer occupancy in percent (`0.0..=100.0`),
    /// `None` when the transport does not expose true buffer occupancy.
    pub send_buffer_percent: Option<f64>,
    /// Frames transmitted to or acknowledged by the destination. Check
    /// `measurement_sources.delivery` for receiver-acknowledged vs locally
    /// accepted counts.
    pub frames_sent: u64,
    /// Wire bytes transmitted to or acknowledged by the destination. Check
    /// `measurement_sources.delivery` for receiver-acknowledged vs locally
    /// accepted counts.
    pub bytes_sent: u64,
    /// Provenance distinguishing receiver-measured telemetry from local
    /// sender-side estimates and counters.
    pub measurement_sources: MetricSources,
    /// When the transport took the reading, in milliseconds since the Unix
    /// epoch. The caller supplies it, so a report is reproducible.
    pub recorded_at_ms: u64,
}

impl HealthSample {
    /// A sample carrying the readings a transport actually measured.
    ///
    /// At least one telemetry metric must be present; percentages must lie in
    /// the physical range `0.0..=100.0`, and all numeric readings must be
    /// finite and non-negative.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sequence: u64,
        protocol: StreamProtocol,
        rtt_ms: Option<f64>,
        jitter_ms: Option<f64>,
        packet_loss_percent: Option<f64>,
        bitrate_kbps: Option<f64>,
        dropped_frames: Option<u64>,
        send_buffer_percent: Option<f64>,
        frames_sent: u64,
        bytes_sent: u64,
        recorded_at_ms: u64,
    ) -> R<Self> {
        Self::with_sources(
            sequence,
            protocol,
            rtt_ms,
            jitter_ms,
            packet_loss_percent,
            bitrate_kbps,
            dropped_frames,
            send_buffer_percent,
            frames_sent,
            bytes_sent,
            MetricSources::default(),
            recorded_at_ms,
        )
    }

    /// A sample carrying explicit per-metric provenance distinguishing
    /// receiver-confirmed measurements from local sender estimates.
    #[allow(clippy::too_many_arguments)]
    pub fn with_sources(
        sequence: u64,
        protocol: StreamProtocol,
        rtt_ms: Option<f64>,
        jitter_ms: Option<f64>,
        packet_loss_percent: Option<f64>,
        bitrate_kbps: Option<f64>,
        dropped_frames: Option<u64>,
        send_buffer_percent: Option<f64>,
        frames_sent: u64,
        bytes_sent: u64,
        measurement_sources: MetricSources,
        recorded_at_ms: u64,
    ) -> R<Self> {
        if rtt_ms.is_none()
            && jitter_ms.is_none()
            && packet_loss_percent.is_none()
            && bitrate_kbps.is_none()
            && dropped_frames.is_none()
            && send_buffer_percent.is_none()
        {
            return Err("a health sample must carry at least one measured metric".into());
        }
        for (label, value, max_percent) in [
            ("the round-trip time", rtt_ms, false),
            ("the jitter", jitter_ms, false),
            ("the packet loss", packet_loss_percent, true),
            ("the bitrate", bitrate_kbps, false),
            ("the send-buffer depth", send_buffer_percent, true),
        ] {
            if let Some(value) = value {
                if !value.is_finite() {
                    return Err(format!("{label} must be a finite number"));
                }
                if value < 0.0 {
                    return Err(format!("{label} must not be negative"));
                }
                if max_percent && value > 100.0 {
                    return Err(format!("{label} must be between 0 and 100 percent"));
                }
            }
        }
        let measurement_sources = measurement_sources.sanitize(
            rtt_ms,
            jitter_ms,
            packet_loss_percent,
            bitrate_kbps,
            dropped_frames,
            send_buffer_percent,
        );
        Ok(Self {
            sequence,
            protocol,
            rtt_ms,
            jitter_ms,
            packet_loss_percent,
            bitrate_kbps,
            dropped_frames,
            send_buffer_percent,
            frames_sent,
            bytes_sent,
            measurement_sources,
            recorded_at_ms,
        })
    }

    /// A complete sample where every wire metric was measured by a live
    /// transport.
    #[allow(clippy::too_many_arguments)]
    pub fn measured(
        sequence: u64,
        protocol: StreamProtocol,
        rtt_ms: f64,
        jitter_ms: f64,
        packet_loss_percent: f64,
        bitrate_kbps: f64,
        dropped_frames: u64,
        send_buffer_percent: f64,
        frames_sent: u64,
        bytes_sent: u64,
        recorded_at_ms: u64,
    ) -> R<Self> {
        Self::new(
            sequence,
            protocol,
            Some(rtt_ms),
            Some(jitter_ms),
            Some(packet_loss_percent),
            Some(bitrate_kbps),
            Some(dropped_frames),
            Some(send_buffer_percent),
            frames_sent,
            bytes_sent,
            recorded_at_ms,
        )
    }

    /// The sample as a JSON object, carrying the protocol by its wire name.
    pub fn to_json(&self) -> Value {
        json!({
            "sequence": self.sequence,
            "protocol": self.protocol.id(),
            "rtt_ms": self.rtt_ms,
            "jitter_ms": self.jitter_ms,
            "packet_loss_percent": self.packet_loss_percent,
            "bitrate_kbps": self.bitrate_kbps,
            "dropped_frames": self.dropped_frames,
            "send_buffer_percent": self.send_buffer_percent,
            "frames_sent": self.frames_sent,
            "bytes_sent": self.bytes_sent,
            "measurement_sources": self.measurement_sources.to_json(),
            "recorded_at_ms": self.recorded_at_ms,
        })
    }

    /// Read a sample back from its JSON object.
    pub fn from_json(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| "a health sample must be a JSON object".to_owned())?;
        reject_unknown_keys(
            object,
            "health sample",
            &[
                "sequence",
                "protocol",
                "rtt_ms",
                "jitter_ms",
                "packet_loss_percent",
                "bitrate_kbps",
                "dropped_frames",
                "send_buffer_percent",
                "frames_sent",
                "bytes_sent",
                "measurement_sources",
                "recorded_at_ms",
            ],
        )?;
        let sequence = read_u64(object, "sequence")?;
        let protocol = object
            .get("protocol")
            .and_then(Value::as_str)
            .ok_or_else(|| "a health sample must name its protocol".to_owned())?;
        let protocol = StreamProtocol::parse(protocol)
            .ok_or_else(|| format!("the sample protocol '{protocol}' is unknown"))?;
        let measurement_sources = match object.get("measurement_sources") {
            None | Some(Value::Null) => MetricSources::default(),
            Some(v) => MetricSources::from_json(v)?,
        };
        Self::with_sources(
            sequence,
            protocol,
            read_opt_f64(object, "rtt_ms")?,
            read_opt_f64(object, "jitter_ms")?,
            read_opt_f64(object, "packet_loss_percent")?,
            read_opt_f64(object, "bitrate_kbps")?,
            read_opt_u64(object, "dropped_frames")?,
            read_opt_f64(object, "send_buffer_percent")?,
            read_u64(object, "frames_sent")?,
            read_u64(object, "bytes_sent")?,
            measurement_sources,
            read_u64(object, "recorded_at_ms")?,
        )
    }
}

// ---------------------------------------------------------------------------
// The ring
// ---------------------------------------------------------------------------

/// A bounded record of the newest health samples of one destination.
///
/// A ring keeps the samples in the order they arrived and evicts the oldest
/// one when it is full, so the newest reading is always the last entry. A
/// capacity of zero keeps every sample the program records: that is the
/// uncapped reading, and it is the operator's choice, not a ceiling this
/// module puts in place.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct TelemetryRing {
    capacity: usize,
    samples: Vec<HealthSample>,
}

impl TelemetryRing {
    /// A ring that keeps at most `capacity` newest samples. Zero keeps
    /// every sample.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            samples: Vec::new(),
        }
    }

    /// How many samples the ring keeps. Zero means every sample is kept.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Whether the ring keeps every sample it is given.
    pub fn is_uncapped(&self) -> bool {
        self.capacity == 0
    }

    /// How many samples the ring holds.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Whether the ring holds no sample.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Record one sample, evicting the oldest reading when the ring is full.
    pub fn push(&mut self, sample: HealthSample) {
        if self.capacity > 0 && self.samples.len() == self.capacity {
            self.samples.remove(0);
        }
        self.samples.push(sample);
    }

    /// Every sample the ring holds, oldest first.
    pub fn samples(&self) -> &[HealthSample] {
        &self.samples
    }

    /// The newest sample the ring holds.
    pub fn latest(&self) -> Option<&HealthSample> {
        self.samples.last()
    }

    /// The newest `count` samples, oldest first. A count larger than the
    /// ring holds returns all of them.
    pub fn window(&self, count: usize) -> Vec<&HealthSample> {
        let start = self.samples.len().saturating_sub(count);
        self.samples[start..].iter().collect()
    }

    /// Drop every sample the ring holds, keeping its capacity.
    pub fn clear(&mut self) {
        self.samples.clear();
    }

    /// Change how many samples the ring keeps, evicting the oldest readings
    /// when the new capacity is smaller than what the ring holds.
    pub fn set_capacity(&mut self, capacity: usize) {
        self.capacity = capacity;
        while self.capacity > 0 && self.samples.len() > self.capacity {
            self.samples.remove(0);
        }
    }
}

// ---------------------------------------------------------------------------
// Protocol telemetry
// ---------------------------------------------------------------------------

/// The wire counters one transport reported, before normalisation.
///
/// Every metric is optional so a transport that has not yet received peer
/// feedback or does not expose a given measurement preserves it as `None`
/// rather than fabricating zero. [`MetricSources`] records whether each
/// supplied value came from receiver feedback / peer round-trip measurement
/// or from a local sender-side estimate/counter.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct ProtocolCounters {
    /// Round-trip time to the destination, in milliseconds (`None` if unmeasured).
    pub rtt_ms: Option<f64>,
    /// Interarrival / receiver jitter, in milliseconds (`None` if unmeasured).
    pub jitter_ms: Option<f64>,
    /// Share of packets lost in transit, in percent (`None` if unmeasured).
    pub packet_loss_percent: Option<f64>,
    /// Measured stream bitrate, in kilobits per second (`None` if unmeasured).
    pub bitrate_kbps: Option<f64>,
    /// Dropped frames or packets (`None` if not tracked).
    pub dropped_frames: Option<u64>,
    /// Measured send-buffer occupancy, in percent (`None` if not exposed by the transport).
    pub send_buffer_percent: Option<f64>,
    /// Provenance of each supplied measurement and of delivery counts.
    pub measurement_sources: MetricSources,
}

impl ProtocolCounters {
    /// The counters as one sample of `sequence` taken at `recorded_at_ms`.
    pub fn to_sample(
        &self,
        sequence: u64,
        protocol: StreamProtocol,
        recorded_at_ms: u64,
    ) -> R<HealthSample> {
        self.to_sample_with_delivery(sequence, protocol, 0, 0, recorded_at_ms)
    }

    /// The counters plus live transport delivery counts as one sample of
    /// `sequence` taken at `recorded_at_ms`, preserving every unavailable
    /// metric as `None` and retaining measurement provenance.
    pub fn to_sample_with_delivery(
        &self,
        sequence: u64,
        protocol: StreamProtocol,
        frames_sent: u64,
        bytes_sent: u64,
        recorded_at_ms: u64,
    ) -> R<HealthSample> {
        HealthSample::with_sources(
            sequence,
            protocol,
            self.rtt_ms,
            self.jitter_ms,
            self.packet_loss_percent,
            self.bitrate_kbps,
            self.dropped_frames,
            self.send_buffer_percent,
            frames_sent,
            bytes_sent,
            self.measurement_sources,
            recorded_at_ms,
        )
    }
}

/// What one transport's readings say about the health of a leg.
#[derive(Clone, Debug, PartialEq)]
pub struct ProtocolVerdict {
    /// The transport the reading came from.
    pub protocol: StreamProtocol,
    /// Whether every reading sits inside the limits the transport's own
    /// recovery can absorb.
    pub healthy: bool,
    /// The findings an operator acts on, in the order they matter.
    pub advisories: Vec<String>,
}

impl ProtocolVerdict {
    /// Read one sample against the limits the transport itself sets, and
    /// say what an operator should do about it.
    ///
    /// The limits differ per transport because the recoveries differ. SRT
    /// retransmits what the network loses, so loss and jitter are survivable
    /// up to the retransmission budget and the finding is about the budget.
    /// RTMP and RTMPS run over TCP, which already retransmits, so a loss
    /// reading there is not a network fault: it is the encoder or the
    /// destination falling behind. WHIP carries a WebRTC session, so its
    /// readings come from the ICE checks and the RTCP receiver reports and
    /// its finding is about session connectivity.
    pub fn read(protocol: StreamProtocol, sample: &HealthSample) -> Self {
        let mut advisories = Vec::new();
        let mut healthy = true;

        let note = |advisories: &mut Vec<String>, healthy: &mut bool, text: String| {
            advisories.push(text);
            *healthy = false;
        };

        let is_local_only =
            |origin: Option<MetricOrigin>| origin == Some(MetricOrigin::LocalEstimate);

        match protocol {
            StreamProtocol::Srt => {
                match sample.rtt_ms {
                    Some(_) if is_local_only(sample.measurement_sources.rtt_ms) => note(
                        &mut advisories,
                        &mut healthy,
                        "SRT round-trip time is a local estimate, not a receiver measurement; health cannot be confirmed".into(),
                    ),
                    Some(rtt_ms) if rtt_ms >= DEFAULT_RTT_STEP_DOWN_MS => note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "SRT round-trip time is {rtt_ms:.1} ms, at or above the {:.1} ms the \
                             retransmission budget is sized for; raise the latency target or \
                             lower the ladder",
                            DEFAULT_RTT_STEP_DOWN_MS
                        ),
                    ),
                    None => note(
                        &mut advisories,
                        &mut healthy,
                        "SRT round-trip time was not measured; health cannot be confirmed".into(),
                    ),
                    _ => {}
                }
                match sample.jitter_ms {
                    Some(_) if is_local_only(sample.measurement_sources.jitter_ms) => note(
                        &mut advisories,
                        &mut healthy,
                        "SRT jitter is a local estimate, not a receiver measurement; health cannot be confirmed".into(),
                    ),
                    Some(jitter_ms) if jitter_ms >= DEFAULT_JITTER_STEP_DOWN_MS => note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "SRT jitter is {jitter_ms:.1} ms, at or above the {:.1} ms the receiver \
                             buffer absorbs; raise the receive buffer before raising the ladder",
                            DEFAULT_JITTER_STEP_DOWN_MS
                        ),
                    ),
                    None => note(
                        &mut advisories,
                        &mut healthy,
                        "SRT jitter was not measured; health cannot be confirmed".into(),
                    ),
                    _ => {}
                }
                match sample.packet_loss_percent {
                    Some(_) if is_local_only(sample.measurement_sources.packet_loss_percent) => note(
                        &mut advisories,
                        &mut healthy,
                        "SRT packet loss is a local estimate, not a receiver measurement; health cannot be confirmed".into(),
                    ),
                    Some(packet_loss_percent)
                        if packet_loss_percent >= DEFAULT_PACKET_LOSS_STEP_DOWN_PERCENT =>
                    {
                        note(
                            &mut advisories,
                            &mut healthy,
                            format!(
                                "SRT lost {packet_loss_percent:.2}% of packets, at or above the {:.2}% the \
                                 retransmission carries; the loss is now arriving late, not lost",
                                DEFAULT_PACKET_LOSS_STEP_DOWN_PERCENT
                            ),
                        );
                    }
                    None => note(
                        &mut advisories,
                        &mut healthy,
                        "SRT packet loss was not measured; health cannot be confirmed".into(),
                    ),
                    _ => {}
                }
                match sample.send_buffer_percent {
                    Some(send_buffer_percent)
                        if send_buffer_percent >= DEFAULT_SEND_BUFFER_STEP_DOWN_PERCENT =>
                    {
                        note(
                            &mut advisories,
                            &mut healthy,
                            format!(
                                "the SRT send buffer is {send_buffer_percent:.1}% full, at or above the {:.1}% it \
                                 drains at; the sender is outrunning the path",
                                DEFAULT_SEND_BUFFER_STEP_DOWN_PERCENT
                            ),
                        );
                    }
                    None => note(
                        &mut advisories,
                        &mut healthy,
                        "SRT send-buffer depth was not measured; health cannot be confirmed".into(),
                    ),
                    _ => {}
                }
            }
            StreamProtocol::Rist => {
                match sample.rtt_ms {
                    Some(_) if is_local_only(sample.measurement_sources.rtt_ms) => note(
                        &mut advisories,
                        &mut healthy,
                        "RIST round-trip time is a local estimate, not a receiver measurement; health cannot be confirmed".into(),
                    ),
                    Some(rtt_ms) if rtt_ms >= DEFAULT_RTT_STEP_DOWN_MS => note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "RIST round-trip time is {rtt_ms:.1} ms, at or above the {:.1} ms the \
                             retransmission budget is sized for; raise the buffer duration or \
                             lower the ladder",
                            DEFAULT_RTT_STEP_DOWN_MS
                        ),
                    ),
                    None => note(
                        &mut advisories,
                        &mut healthy,
                        "RIST round-trip time was not measured; health cannot be confirmed".into(),
                    ),
                    _ => {}
                }
                match sample.jitter_ms {
                    Some(_) if is_local_only(sample.measurement_sources.jitter_ms) => note(
                        &mut advisories,
                        &mut healthy,
                        "RIST jitter is a local estimate, not a receiver measurement; health cannot be confirmed".into(),
                    ),
                    Some(jitter_ms) if jitter_ms >= DEFAULT_JITTER_STEP_DOWN_MS => note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "RIST jitter is {jitter_ms:.1} ms, at or above the {:.1} ms the receiver \
                             buffer absorbs; raise the receive buffer before raising the ladder",
                            DEFAULT_JITTER_STEP_DOWN_MS
                        ),
                    ),
                    None => note(
                        &mut advisories,
                        &mut healthy,
                        "RIST jitter was not measured; health cannot be confirmed".into(),
                    ),
                    _ => {}
                }
                match sample.packet_loss_percent {
                    Some(_) if is_local_only(sample.measurement_sources.packet_loss_percent) => note(
                        &mut advisories,
                        &mut healthy,
                        "RIST packet loss is a local estimate, not a receiver measurement; health cannot be confirmed".into(),
                    ),
                    Some(packet_loss_percent)
                        if packet_loss_percent >= DEFAULT_PACKET_LOSS_STEP_DOWN_PERCENT =>
                    {
                        note(
                            &mut advisories,
                            &mut healthy,
                            format!(
                                "RIST lost {packet_loss_percent:.2}% of packets, at or above the {:.2}% the \
                                 ARQ window carries; raise the buffer or lower the bitrate",
                                DEFAULT_PACKET_LOSS_STEP_DOWN_PERCENT
                            ),
                        );
                    }
                    None => note(
                        &mut advisories,
                        &mut healthy,
                        "RIST packet loss was not measured; health cannot be confirmed".into(),
                    ),
                    _ => {}
                }
                match sample.send_buffer_percent {
                    Some(send_buffer_percent)
                        if send_buffer_percent >= DEFAULT_SEND_BUFFER_STEP_DOWN_PERCENT =>
                    {
                        note(
                            &mut advisories,
                            &mut healthy,
                            format!(
                                "the RIST retransmission buffer is {send_buffer_percent:.1}% full, at or above the {:.1}% it \
                                 drains at; the sender is outrunning the path",
                                DEFAULT_SEND_BUFFER_STEP_DOWN_PERCENT
                            ),
                        );
                    }
                    None => note(
                        &mut advisories,
                        &mut healthy,
                        "RIST send-buffer depth was not measured; health cannot be confirmed"
                            .into(),
                    ),
                    _ => {}
                }
            }
            StreamProtocol::Rtmp | StreamProtocol::Rtmps => {
                if let Some(rtt_ms) = sample.rtt_ms {
                    if !is_local_only(sample.measurement_sources.rtt_ms)
                        && rtt_ms >= DEFAULT_RTT_STEP_DOWN_MS
                    {
                        note(
                            &mut advisories,
                            &mut healthy,
                            format!(
                                "{} round-trip time is {rtt_ms:.1} ms, at or above the {:.1} ms ceiling; \
                                 the TCP ingest path is congested",
                                protocol.label(),
                                DEFAULT_RTT_STEP_DOWN_MS
                            ),
                        );
                    }
                }
                match sample.dropped_frames {
                    Some(dropped_frames) if dropped_frames >= DEFAULT_DROPPED_FRAMES_STEP_DOWN => {
                        note(
                            &mut advisories,
                            &mut healthy,
                            format!(
                                "{} dropped {dropped_frames} pictures, at or above the {} the destination takes; \
                                 TCP already retransmits, so this is the encoder or the ingest \
                                 falling behind, not the network",
                                protocol.label(),
                                DEFAULT_DROPPED_FRAMES_STEP_DOWN
                            ),
                        );
                    }
                    None => note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "{} dropped frames were not measured; health cannot be confirmed",
                            protocol.label()
                        ),
                    ),
                    _ => {}
                }
                match sample.bitrate_kbps {
                    Some(bitrate_kbps)
                        if bitrate_kbps > 0.0 && bitrate_kbps < DEFAULT_LADDER_RUNGS[0] as f64 =>
                    {
                        let rate_kind = if is_local_only(sample.measurement_sources.bitrate_kbps) {
                            "local transmit rate"
                        } else {
                            "delivered rate"
                        };
                        note(
                            &mut advisories,
                            &mut healthy,
                            format!(
                                "{} {rate_kind} is {bitrate_kbps:.1} kbps, below the lowest rung of the ladder; \
                                 the stream is running below every configured rung",
                                protocol.label(),
                            ),
                        );
                    }
                    None => note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "{} bitrate was not measured; health cannot be confirmed",
                            protocol.label()
                        ),
                    ),
                    _ => {}
                }
                match sample.send_buffer_percent {
                    Some(send_buffer_percent)
                        if send_buffer_percent >= DEFAULT_SEND_BUFFER_STEP_DOWN_PERCENT =>
                    {
                        note(
                            &mut advisories,
                            &mut healthy,
                            format!(
                                "the {} send buffer is {send_buffer_percent:.1}% full, at or above the {:.1}% it \
                                 drains at; the chunk stream is backed up",
                                protocol.label(),
                                DEFAULT_SEND_BUFFER_STEP_DOWN_PERCENT
                            ),
                        );
                    }
                    None => note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "{} send-buffer depth was not measured; health cannot be confirmed",
                            protocol.label()
                        ),
                    ),
                    _ => {}
                }
            }
            StreamProtocol::Whip => {
                match sample.rtt_ms {
                    Some(_) if is_local_only(sample.measurement_sources.rtt_ms) => note(
                        &mut advisories,
                        &mut healthy,
                        "WHIP round-trip time is a local estimate, not a receiver measurement; health cannot be confirmed".into(),
                    ),
                    Some(rtt_ms) if rtt_ms >= DEFAULT_RTT_STEP_DOWN_MS => note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "WHIP round-trip time is {rtt_ms:.1} ms, at or above the {:.1} ms the \
                             ICE checks are sized for; the session path is slow",
                            DEFAULT_RTT_STEP_DOWN_MS
                        ),
                    ),
                    None => note(
                        &mut advisories,
                        &mut healthy,
                        "WHIP round-trip time was not measured; health cannot be confirmed".into(),
                    ),
                    _ => {}
                }
                match sample.jitter_ms {
                    Some(_) if is_local_only(sample.measurement_sources.jitter_ms) => note(
                        &mut advisories,
                        &mut healthy,
                        "WHIP jitter is a local estimate, not a receiver measurement; health cannot be confirmed".into(),
                    ),
                    Some(jitter_ms) if jitter_ms >= DEFAULT_JITTER_STEP_DOWN_MS => note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "WHIP jitter is {jitter_ms:.1} ms, at or above the {:.1} ms the de-jitter \
                             buffer absorbs; the receiver reports are arriving unevenly",
                            DEFAULT_JITTER_STEP_DOWN_MS
                        ),
                    ),
                    None => note(
                        &mut advisories,
                        &mut healthy,
                        "WHIP jitter was not measured; health cannot be confirmed".into(),
                    ),
                    _ => {}
                }
                match sample.packet_loss_percent {
                    Some(_) if is_local_only(sample.measurement_sources.packet_loss_percent) => note(
                        &mut advisories,
                        &mut healthy,
                        "WHIP packet loss is a local estimate, not a receiver measurement; health cannot be confirmed".into(),
                    ),
                    Some(packet_loss_percent)
                        if packet_loss_percent >= DEFAULT_PACKET_LOSS_STEP_DOWN_PERCENT =>
                    {
                        note(
                            &mut advisories,
                            &mut healthy,
                            format!(
                                "WHIP lost {packet_loss_percent:.2}% of packets per the receiver reports, at or above \
                                 the {:.2}% the session recovers; check the DTLS path and the \
                                 media route",
                                DEFAULT_PACKET_LOSS_STEP_DOWN_PERCENT
                            ),
                        );
                    }
                    None => note(
                        &mut advisories,
                        &mut healthy,
                        "WHIP packet loss was not measured; health cannot be confirmed".into(),
                    ),
                    _ => {}
                }
            }
        }

        Self {
            protocol,
            healthy,
            advisories,
        }
    }

    /// The verdict as a JSON object.
    pub fn to_json(&self) -> Value {
        json!({
            "protocol": self.protocol.id(),
            "healthy": self.healthy,
            "advisories": self.advisories,
        })
    }
}

// ---------------------------------------------------------------------------
// The thresholds
// ---------------------------------------------------------------------------

/// The levels at which a ladder steps the rate down, and the levels at which
/// it may step it back up.
///
/// Every level is an operator setting. A level of zero means the quantity is
/// not watched: a zero step-down level never forces a step, and a zero
/// step-up level never holds one back. A ladder therefore watches exactly
/// the quantities an operator asks it to, and nothing else.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AbrThresholds {
    /// The round-trip time, in milliseconds, at or above which a ladder
    /// steps down. Zero does not watch the round-trip time.
    pub rtt_step_down_ms: f64,
    /// The round-trip time, in milliseconds, at or below which a ladder may
    /// step up. Zero does not hold a step up.
    pub rtt_step_up_ms: f64,
    /// The jitter, in milliseconds, at or above which a ladder steps down.
    pub jitter_step_down_ms: f64,
    /// The jitter, in milliseconds, at or below which a ladder may step up.
    pub jitter_step_up_ms: f64,
    /// The packet loss, in percent, at or above which a ladder steps down.
    pub packet_loss_step_down_percent: f64,
    /// The packet loss, in percent, at or below which a ladder may step up.
    pub packet_loss_step_up_percent: f64,
    /// The dropped frames at or above which a ladder steps down.
    pub dropped_frames_step_down: u64,
    /// The dropped frames at or below which a ladder may step up.
    pub dropped_frames_step_up: u64,
    /// The send-buffer depth, in percent, at or above which a ladder steps
    /// down.
    pub send_buffer_step_down_percent: f64,
    /// The send-buffer depth, in percent, at or below which a ladder may
    /// step up.
    pub send_buffer_step_up_percent: f64,
    /// How many consecutive clean samples a ladder waits before it steps
    /// back up.
    pub stable_samples_before_step_up: u32,
}

impl Default for AbrThresholds {
    fn default() -> Self {
        Self {
            rtt_step_down_ms: DEFAULT_RTT_STEP_DOWN_MS,
            rtt_step_up_ms: DEFAULT_RTT_STEP_UP_MS,
            jitter_step_down_ms: DEFAULT_JITTER_STEP_DOWN_MS,
            jitter_step_up_ms: DEFAULT_JITTER_STEP_UP_MS,
            packet_loss_step_down_percent: DEFAULT_PACKET_LOSS_STEP_DOWN_PERCENT,
            packet_loss_step_up_percent: DEFAULT_PACKET_LOSS_STEP_UP_PERCENT,
            dropped_frames_step_down: DEFAULT_DROPPED_FRAMES_STEP_DOWN,
            dropped_frames_step_up: DEFAULT_DROPPED_FRAMES_STEP_UP,
            send_buffer_step_down_percent: DEFAULT_SEND_BUFFER_STEP_DOWN_PERCENT,
            send_buffer_step_up_percent: DEFAULT_SEND_BUFFER_STEP_UP_PERCENT,
            stable_samples_before_step_up: DEFAULT_STABLE_SAMPLES_BEFORE_STEP_UP,
        }
    }
}

impl AbrThresholds {
    /// The thresholds an operator set, checked so a ladder cannot oscillate.
    ///
    /// A step-up level at or above its step-down level would let a ladder
    /// step up into a reading that immediately steps it back down, so every
    /// step-up level must sit at or below its step-down level.
    pub fn new(
        rtt_step_down_ms: f64,
        rtt_step_up_ms: f64,
        jitter_step_down_ms: f64,
        jitter_step_up_ms: f64,
        packet_loss_step_down_percent: f64,
        packet_loss_step_up_percent: f64,
        dropped_frames_step_down: u64,
        dropped_frames_step_up: u64,
        send_buffer_step_down_percent: f64,
        send_buffer_step_up_percent: f64,
        stable_samples_before_step_up: u32,
    ) -> R<Self> {
        let thresholds = Self {
            rtt_step_down_ms,
            rtt_step_up_ms,
            jitter_step_down_ms,
            jitter_step_up_ms,
            packet_loss_step_down_percent,
            packet_loss_step_up_percent,
            dropped_frames_step_down,
            dropped_frames_step_up,
            send_buffer_step_down_percent,
            send_buffer_step_up_percent,
            stable_samples_before_step_up,
        };
        thresholds.validate()?;
        Ok(thresholds)
    }

    /// Refuse a set of levels a ladder could not follow.
    pub fn validate(&self) -> R<()> {
        for (label, step_down, step_up, is_percent) in [
            (
                "the round-trip time",
                self.rtt_step_down_ms,
                self.rtt_step_up_ms,
                false,
            ),
            (
                "the jitter",
                self.jitter_step_down_ms,
                self.jitter_step_up_ms,
                false,
            ),
            (
                "the packet loss",
                self.packet_loss_step_down_percent,
                self.packet_loss_step_up_percent,
                true,
            ),
            (
                "the send-buffer depth",
                self.send_buffer_step_down_percent,
                self.send_buffer_step_up_percent,
                true,
            ),
        ] {
            if !step_down.is_finite() || !step_up.is_finite() {
                return Err(format!("{label} levels must be finite numbers"));
            }
            if step_down < 0.0 || step_up < 0.0 {
                return Err(format!("{label} levels must not be negative"));
            }
            if is_percent && (step_down > 100.0 || step_up > 100.0) {
                return Err(format!("{label} levels must be between 0 and 100 percent"));
            }
            if step_up > step_down {
                return Err(format!(
                    "the {label} step-up level must sit at or below its step-down level"
                ));
            }
        }
        if self.dropped_frames_step_up > self.dropped_frames_step_down {
            return Err(
                "the dropped-frame step-up level must sit at or below its step-down level".into(),
            );
        }
        Ok(())
    }

    /// Every quantity this set of levels watches, in the order a report
    /// lists them.
    pub fn watched_metrics(&self) -> Vec<&'static str> {
        let mut watched = Vec::new();
        if self.rtt_step_down_ms > 0.0 || self.rtt_step_up_ms > 0.0 {
            watched.push("rtt_ms");
        }
        if self.jitter_step_down_ms > 0.0 || self.jitter_step_up_ms > 0.0 {
            watched.push("jitter_ms");
        }
        if self.packet_loss_step_down_percent > 0.0 || self.packet_loss_step_up_percent > 0.0 {
            watched.push("packet_loss_percent");
        }
        if self.dropped_frames_step_down > 0 || self.dropped_frames_step_up > 0 {
            watched.push("dropped_frames");
        }
        if self.send_buffer_step_down_percent > 0.0 || self.send_buffer_step_up_percent > 0.0 {
            watched.push("send_buffer_percent");
        }
        watched
    }

    /// The quantities this sample breaches its step-down levels on.
    ///
    /// Receiver/network metrics (`rtt_ms`, `jitter_ms`, `packet_loss_percent`)
    /// only drive step-down when they are receiver-measured (or operator
    /// supplied), never when tagged as local-only estimates/proxies.
    pub fn breached_step_down(&self, sample: &HealthSample) -> Vec<String> {
        let is_local_only =
            |origin: Option<MetricOrigin>| origin == Some(MetricOrigin::LocalEstimate);
        let mut breached = Vec::new();
        if self.rtt_step_down_ms > 0.0 && !is_local_only(sample.measurement_sources.rtt_ms) {
            if let Some(rtt_ms) = sample.rtt_ms {
                if rtt_ms >= self.rtt_step_down_ms {
                    breached.push(format!(
                        "round-trip time {rtt_ms:.1} ms is at or above {:.1} ms",
                        self.rtt_step_down_ms
                    ));
                }
            }
        }
        if self.jitter_step_down_ms > 0.0 && !is_local_only(sample.measurement_sources.jitter_ms) {
            if let Some(jitter_ms) = sample.jitter_ms {
                if jitter_ms >= self.jitter_step_down_ms {
                    breached.push(format!(
                        "jitter {jitter_ms:.1} ms is at or above {:.1} ms",
                        self.jitter_step_down_ms
                    ));
                }
            }
        }
        if self.packet_loss_step_down_percent > 0.0
            && !is_local_only(sample.measurement_sources.packet_loss_percent)
        {
            if let Some(packet_loss_percent) = sample.packet_loss_percent {
                if packet_loss_percent >= self.packet_loss_step_down_percent {
                    breached.push(format!(
                        "packet loss {packet_loss_percent:.2}% is at or above {:.2}%",
                        self.packet_loss_step_down_percent
                    ));
                }
            }
        }
        if self.dropped_frames_step_down > 0 {
            if let Some(dropped_frames) = sample.dropped_frames {
                if dropped_frames >= self.dropped_frames_step_down {
                    breached.push(format!(
                        "dropped frames {dropped_frames} is at or above {}",
                        self.dropped_frames_step_down
                    ));
                }
            }
        }
        if self.send_buffer_step_down_percent > 0.0 {
            if let Some(send_buffer_percent) = sample.send_buffer_percent {
                if send_buffer_percent >= self.send_buffer_step_down_percent {
                    breached.push(format!(
                        "send buffer {send_buffer_percent:.1}% is at or above {:.1}%",
                        self.send_buffer_step_down_percent
                    ));
                }
            }
        }
        breached
    }

    /// Whether a step up is held back by any step-up level, by an unmeasured
    /// watched metric, or by a local-only estimate standing in for a watched
    /// receiver measurement.
    pub fn holds_step_up(&self, sample: &HealthSample) -> Option<String> {
        let is_local_only =
            |origin: Option<MetricOrigin>| origin == Some(MetricOrigin::LocalEstimate);
        if self.rtt_step_down_ms > 0.0 || self.rtt_step_up_ms > 0.0 {
            match sample.rtt_ms {
                None => {
                    return Some(
                        "round-trip time was not measured; cannot step up without a reading".into(),
                    );
                }
                Some(_) if is_local_only(sample.measurement_sources.rtt_ms) => {
                    return Some(
                        "round-trip time is a local estimate, not a receiver measurement; cannot confirm step up".into(),
                    );
                }
                Some(rtt_ms) if self.rtt_step_up_ms > 0.0 && rtt_ms > self.rtt_step_up_ms => {
                    return Some(format!(
                        "round-trip time {rtt_ms:.1} ms is above the {:.1} ms a step up needs",
                        self.rtt_step_up_ms
                    ));
                }
                _ => {}
            }
        }
        if self.jitter_step_down_ms > 0.0 || self.jitter_step_up_ms > 0.0 {
            match sample.jitter_ms {
                None => {
                    return Some(
                        "jitter was not measured; cannot step up without a reading".into(),
                    );
                }
                Some(_) if is_local_only(sample.measurement_sources.jitter_ms) => {
                    return Some(
                        "jitter is a local estimate, not a receiver measurement; cannot confirm step up".into(),
                    );
                }
                Some(jitter_ms)
                    if self.jitter_step_up_ms > 0.0 && jitter_ms > self.jitter_step_up_ms =>
                {
                    return Some(format!(
                        "jitter {jitter_ms:.1} ms is above the {:.1} ms a step up needs",
                        self.jitter_step_up_ms
                    ));
                }
                _ => {}
            }
        }
        if self.packet_loss_step_down_percent > 0.0 || self.packet_loss_step_up_percent > 0.0 {
            match sample.packet_loss_percent {
                None => {
                    return Some(
                        "packet loss was not measured; cannot step up without a reading".into(),
                    );
                }
                Some(_) if is_local_only(sample.measurement_sources.packet_loss_percent) => {
                    return Some(
                        "packet loss is a local estimate, not a receiver measurement; cannot confirm step up".into(),
                    );
                }
                Some(packet_loss_percent)
                    if self.packet_loss_step_up_percent > 0.0
                        && packet_loss_percent > self.packet_loss_step_up_percent =>
                {
                    return Some(format!(
                        "packet loss {packet_loss_percent:.2}% is above the {:.2}% a step up needs",
                        self.packet_loss_step_up_percent
                    ));
                }
                _ => {}
            }
        }
        if self.dropped_frames_step_down > 0 || self.dropped_frames_step_up > 0 {
            match sample.dropped_frames {
                None => {
                    return Some(
                        "dropped frames were not measured; cannot step up without a reading".into(),
                    );
                }
                Some(dropped_frames)
                    if self.dropped_frames_step_up > 0
                        && dropped_frames > self.dropped_frames_step_up =>
                {
                    return Some(format!(
                        "dropped frames {dropped_frames} is above the {} a step up needs",
                        self.dropped_frames_step_up
                    ));
                }
                _ => {}
            }
        }
        if self.send_buffer_step_down_percent > 0.0 || self.send_buffer_step_up_percent > 0.0 {
            match sample.send_buffer_percent {
                None => {
                    return Some(
                        "send buffer was not measured; cannot step up without a reading".into(),
                    );
                }
                Some(send_buffer_percent)
                    if self.send_buffer_step_up_percent > 0.0
                        && send_buffer_percent > self.send_buffer_step_up_percent =>
                {
                    return Some(format!(
                        "send buffer {send_buffer_percent:.1}% is above the {:.1}% a step up needs",
                        self.send_buffer_step_up_percent
                    ));
                }
                _ => {}
            }
        }
        None
    }

    /// The levels as a JSON object.
    pub fn to_json(&self) -> Value {
        json!({
            "rtt_step_down_ms": self.rtt_step_down_ms,
            "rtt_step_up_ms": self.rtt_step_up_ms,
            "jitter_step_down_ms": self.jitter_step_down_ms,
            "jitter_step_up_ms": self.jitter_step_up_ms,
            "packet_loss_step_down_percent": self.packet_loss_step_down_percent,
            "packet_loss_step_up_percent": self.packet_loss_step_up_percent,
            "dropped_frames_step_down": self.dropped_frames_step_down,
            "dropped_frames_step_up": self.dropped_frames_step_up,
            "send_buffer_step_down_percent": self.send_buffer_step_down_percent,
            "send_buffer_step_up_percent": self.send_buffer_step_up_percent,
            "stable_samples_before_step_up": self.stable_samples_before_step_up,
        })
    }

    /// Read a set of levels back from its JSON object.
    pub fn from_json(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| "the thresholds must be a JSON object".to_owned())?;
        reject_unknown_keys(
            object,
            "thresholds",
            &[
                "rtt_step_down_ms",
                "rtt_step_up_ms",
                "jitter_step_down_ms",
                "jitter_step_up_ms",
                "packet_loss_step_down_percent",
                "packet_loss_step_up_percent",
                "dropped_frames_step_down",
                "dropped_frames_step_up",
                "send_buffer_step_down_percent",
                "send_buffer_step_up_percent",
                "stable_samples_before_step_up",
            ],
        )?;
        let thresholds = Self::new(
            read_f64(object, "rtt_step_down_ms")?,
            read_f64(object, "rtt_step_up_ms")?,
            read_f64(object, "jitter_step_down_ms")?,
            read_f64(object, "jitter_step_up_ms")?,
            read_f64(object, "packet_loss_step_down_percent")?,
            read_f64(object, "packet_loss_step_up_percent")?,
            read_u64(object, "dropped_frames_step_down")?,
            read_u64(object, "dropped_frames_step_up")?,
            read_f64(object, "send_buffer_step_down_percent")?,
            read_f64(object, "send_buffer_step_up_percent")?,
            read_u32(object, "stable_samples_before_step_up")?,
        )?;
        Ok(thresholds)
    }
}

// ---------------------------------------------------------------------------
// The decision
// ---------------------------------------------------------------------------

/// Which way the ladder moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LadderAction {
    /// The rate stepped down one rung.
    SteppedDown,
    /// The rate stepped up one rung.
    SteppedUp,
    /// The rate held.
    Unchanged,
}

impl LadderAction {
    /// The action by its wire name.
    pub fn wire_name(self) -> &'static str {
        match self {
            Self::SteppedDown => "stepped_down",
            Self::SteppedUp => "stepped_up",
            Self::Unchanged => "unchanged",
        }
    }

    /// Parse an action by its wire name.
    pub fn parse(name: &str) -> R<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "stepped_down" => Ok(Self::SteppedDown),
            "stepped_up" => Ok(Self::SteppedUp),
            "unchanged" => Ok(Self::Unchanged),
            other => Err(format!(
                "unknown ladder action '{other}', expected stepped_down, stepped_up or \
                 unchanged"
            )),
        }
    }
}

impl fmt::Display for LadderAction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.wire_name())
    }
}

/// One decision the ladder took on one sample.
#[derive(Clone, Debug, PartialEq)]
pub struct AbrDecision {
    /// The sequence of the sample the decision was taken on.
    pub sequence: u64,
    /// Which way the ladder moved.
    pub action: LadderAction,
    /// The rung the ladder held before the decision.
    pub rung_before: usize,
    /// The rung the ladder holds after the decision.
    pub rung_after: usize,
    /// The rate the ladder held before the decision, in kilobits per second.
    pub kbps_before: u32,
    /// The rate the ladder holds after the decision, in kilobits per second.
    pub kbps_after: u32,
    /// Every level the sample breached, in the order they were found.
    pub reasons: Vec<String>,
}

impl AbrDecision {
    /// The decision as a JSON object.
    pub fn to_json(&self) -> Value {
        json!({
            "sequence": self.sequence,
            "action": self.action.wire_name(),
            "rung_before": self.rung_before,
            "rung_after": self.rung_after,
            "kbps_before": self.kbps_before,
            "kbps_after": self.kbps_after,
            "reasons": self.reasons,
        })
    }
}

// ---------------------------------------------------------------------------
// The monitor
// ---------------------------------------------------------------------------

/// Side-effect-free result of evaluating a window of samples against a
/// ladder's current rungs, `rungs_per_step`, and thresholds.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowEvaluation {
    /// Decisions produced by replaying the window from the ladder's top rung.
    pub decisions: Vec<AbrDecision>,
    /// Simulated final rung after the window.
    pub rung: usize,
    /// Simulated final bitrate in kbps after the window.
    pub kbps: u32,
    /// Step-down transitions observed across the evaluated window.
    pub step_downs: u64,
    /// Step-up transitions observed across the evaluated window.
    pub step_ups: u64,
}

/// The adaptive bitrate ladder of one destination.
///
/// The monitor owns the ladder and the levels the ladder moves against. It
/// reads one sample at a time: a breached step-down level moves the rate down
/// at once by `rungs_per_step`, because a live program cannot wait for a
/// second bad reading, and a clean reading only moves the rate up by
/// `rungs_per_step` once [`AbrThresholds::stable_samples_before_step_up`] of
/// them have arrived in a row.
///
/// Decision retention is controlled by `decision_capacity`: a positive value
/// keeps only the newest `decision_capacity` decisions (Standard bounded
/// memory); zero keeps every decision (uncapped / YOLO).
#[derive(Clone, Debug)]
pub struct AbrLadderMonitor {
    ladder: BitrateLadder,
    rungs_per_step: u32,
    thresholds: AbrThresholds,
    current: usize,
    stable_samples: u32,
    decision_capacity: usize,
    decisions: Vec<AbrDecision>,
    decisions_recorded: u64,
    step_downs: u64,
    step_ups: u64,
}

impl AbrLadderMonitor {
    /// A monitor over `rungs`, starting at the top rung with default step size
    /// and bounded decision retention.
    pub fn new(rungs: Vec<u32>, thresholds: AbrThresholds) -> R<Self> {
        Self::with_config(
            rungs,
            DEFAULT_RUNGS_PER_STEP,
            thresholds,
            DEFAULT_DECISION_CAPACITY,
        )
    }

    /// A monitor with explicit rungs, step size, thresholds, and decision
    /// retention capacity (`0` = uncapped / YOLO).
    pub fn with_config(
        rungs: Vec<u32>,
        rungs_per_step: u32,
        thresholds: AbrThresholds,
        decision_capacity: usize,
    ) -> R<Self> {
        if rungs_per_step == 0 {
            return Err("rungs_per_step must be at least 1".into());
        }
        thresholds.validate()?;
        let ladder = BitrateLadder::new(rungs)?;
        let current = ladder.len() - 1;
        Ok(Self {
            ladder,
            rungs_per_step,
            thresholds,
            current,
            stable_samples: 0,
            decision_capacity,
            decisions: Vec::new(),
            decisions_recorded: 0,
            step_downs: 0,
            step_ups: 0,
        })
    }

    /// The ladder the monitor moves.
    pub fn ladder(&self) -> &BitrateLadder {
        &self.ladder
    }

    /// How many rungs the ladder moves in one step.
    pub fn rungs_per_step(&self) -> u32 {
        self.rungs_per_step
    }

    /// The levels the ladder moves against.
    pub fn thresholds(&self) -> &AbrThresholds {
        &self.thresholds
    }

    /// The rung the ladder holds.
    pub fn rung(&self) -> usize {
        self.current
    }

    /// Move the active rung directly (for synchronizing with a live output's
    /// configured initial bitrate).
    pub fn set_current_rung(&mut self, rung: usize) -> R<()> {
        if rung >= self.ladder.len() {
            return Err(format!(
                "rung {rung} is out of bounds for a ladder of {} rung(s)",
                self.ladder.len()
            ));
        }
        self.current = rung;
        Ok(())
    }

    /// The rate the ladder holds, in kilobits per second.
    pub fn kbps(&self) -> u32 {
        self.ladder.rung(self.current).unwrap_or(0)
    }

    /// How many consecutive clean samples the ladder has seen.
    pub fn stable_samples(&self) -> u32 {
        self.stable_samples
    }

    /// How many times the ladder stepped down.
    pub fn step_downs(&self) -> u64 {
        self.step_downs
    }

    /// How many times the ladder stepped up.
    pub fn step_ups(&self) -> u64 {
        self.step_ups
    }

    /// How many decisions the monitor retains (`0` = uncapped / YOLO).
    pub fn decision_capacity(&self) -> usize {
        self.decision_capacity
    }

    /// Whether the monitor keeps every decision without eviction.
    pub fn is_decisions_uncapped(&self) -> bool {
        self.decision_capacity == 0
    }

    /// Total decisions recorded across the lifetime of this monitor, including
    /// evicted ones.
    pub fn decisions_recorded(&self) -> u64 {
        self.decisions_recorded
    }

    /// Every decision the monitor currently retains, oldest first.
    pub fn decisions(&self) -> &[AbrDecision] {
        &self.decisions
    }

    /// Replace the rungs the ladder moves over, keeping the rate the ladder
    /// holds as close to the rate it held as the new rungs allow.
    pub fn set_rungs(&mut self, rungs: Vec<u32>) -> R<()> {
        let ladder = BitrateLadder::new(rungs)?;
        let held = self.kbps();
        let index = ladder
            .rungs()
            .iter()
            .enumerate()
            .min_by_key(|(_, rate)| (**rate as i64 - held as i64).abs())
            .map(|(index, _)| index)
            .unwrap_or(0);
        self.ladder = ladder;
        self.current = index;
        self.stable_samples = 0;
        Ok(())
    }

    /// Change how many rungs the ladder moves in one step.
    pub fn set_rungs_per_step(&mut self, rungs_per_step: u32) -> R<()> {
        if rungs_per_step == 0 {
            return Err("rungs_per_step must be at least 1".into());
        }
        self.rungs_per_step = rungs_per_step;
        Ok(())
    }

    /// Change how many decisions are retained (`0` keeps every decision),
    /// evicting the oldest entries when shrinking to a positive bound.
    pub fn set_decision_capacity(&mut self, capacity: usize) {
        self.decision_capacity = capacity;
        if self.decision_capacity > 0 && self.decisions.len() > self.decision_capacity {
            let excess = self.decisions.len() - self.decision_capacity;
            self.decisions.drain(..excess);
        }
    }

    /// Replace the levels the ladder moves against.
    pub fn set_thresholds(&mut self, thresholds: AbrThresholds) -> R<()> {
        thresholds.validate()?;
        self.thresholds = thresholds;
        self.stable_samples = 0;
        Ok(())
    }

    /// Read one sample and move the rate if it should move.
    pub fn on_sample(&mut self, sample: &HealthSample) -> AbrDecision {
        let rung_before = self.current;
        let kbps_before = self.kbps();
        let mut reasons = self.thresholds.breached_step_down(sample);
        let step = self.rungs_per_step.max(1) as usize;

        let mut action = LadderAction::Unchanged;
        if !reasons.is_empty() {
            self.stable_samples = 0;
            let next = self.current.saturating_sub(step);
            if next != self.current {
                self.current = next;
                action = LadderAction::SteppedDown;
                self.step_downs += 1;
            }
        } else if let Some(held) = self.thresholds.holds_step_up(sample) {
            // The reading is clean enough not to step down but either not clean
            // enough to step up or missing a watched metric: hold and reset run.
            self.stable_samples = 0;
            reasons.push(held);
        } else {
            self.stable_samples += 1;
            if self.stable_samples >= self.thresholds.stable_samples_before_step_up.max(1) {
                let next = (self.current + step).min(self.ladder.len() - 1);
                if next != self.current {
                    self.current = next;
                    action = LadderAction::SteppedUp;
                    self.step_ups += 1;
                    self.stable_samples = 0;
                }
            }
        }

        let decision = AbrDecision {
            sequence: sample.sequence,
            action,
            rung_before,
            rung_after: self.current,
            kbps_before,
            kbps_after: self.kbps(),
            reasons,
        };
        if self.decision_capacity > 0 && self.decisions.len() >= self.decision_capacity {
            let excess = self.decisions.len() + 1 - self.decision_capacity;
            self.decisions.drain(..excess);
        }
        self.decisions.push(decision.clone());
        self.decisions_recorded += 1;
        decision
    }

    /// Replay `samples` oldest first on an isolated scratch copy of this
    /// ladder and report the resulting decisions without mutating live state.
    pub fn evaluate_window(&self, samples: &[&HealthSample]) -> WindowEvaluation {
        let mut scratch = Self::with_config(
            self.ladder.rungs().to_vec(),
            self.rungs_per_step,
            self.thresholds,
            0,
        )
        .expect("a valid monitor clones cleanly");
        let mut decisions = Vec::with_capacity(samples.len());
        for sample in samples {
            decisions.push(scratch.on_sample(sample));
        }
        WindowEvaluation {
            decisions,
            rung: scratch.rung(),
            kbps: scratch.kbps(),
            step_downs: scratch.step_downs(),
            step_ups: scratch.step_ups(),
        }
    }

    /// Drop every decision the monitor recorded and reset the run counters.
    /// The rung the ladder holds is kept, because an operator who clears a
    /// report still wants the rate the program is delivering at.
    pub fn reset(&mut self) {
        self.decisions.clear();
        self.decisions_recorded = 0;
        self.stable_samples = 0;
        self.step_downs = 0;
        self.step_ups = 0;
    }
}

// ---------------------------------------------------------------------------
// The destination
// ---------------------------------------------------------------------------

/// The health record of one destination.
#[derive(Clone, Debug)]
pub struct DestinationHealth {
    /// The name the destination is known by.
    pub name: String,
    /// The transport the destination speaks.
    pub protocol: StreamProtocol,
    /// The ingest URL the destination publishes to. Its stream key never
    /// reaches a report.
    pub url: String,
    /// The readings the destination has produced.
    pub ring: TelemetryRing,
    /// The ladder the destination's rate moves over.
    pub monitor: AbrLadderMonitor,
    /// The thresholds the destination's ladder moves against.
    pub thresholds: AbrThresholds,
    /// How many samples the destination has produced in total, including the
    /// ones its ring has already evicted.
    pub samples_recorded: u64,
    /// The next sequence number this destination will hand out.
    next_sequence: u64,
}

impl DestinationHealth {
    /// A destination that has not produced a reading yet.
    pub fn new(
        name: &str,
        protocol: StreamProtocol,
        url: &str,
        ring_capacity: usize,
        rungs: Vec<u32>,
        thresholds: AbrThresholds,
    ) -> R<Self> {
        Self::with_config(
            name,
            protocol,
            url,
            ring_capacity,
            DEFAULT_DECISION_CAPACITY,
            rungs,
            DEFAULT_RUNGS_PER_STEP,
            thresholds,
        )
    }

    /// A destination with explicit ring capacity, decision history capacity,
    /// ladder rungs, `rungs_per_step`, and thresholds.
    #[allow(clippy::too_many_arguments)]
    pub fn with_config(
        name: &str,
        protocol: StreamProtocol,
        url: &str,
        ring_capacity: usize,
        decision_capacity: usize,
        rungs: Vec<u32>,
        rungs_per_step: u32,
        thresholds: AbrThresholds,
    ) -> R<Self> {
        let name = name.trim();
        if name.is_empty() {
            return Err("the destination must have a name".into());
        }
        if name.chars().any(char::is_control) {
            return Err("the destination name must not carry control characters".into());
        }
        let monitor =
            AbrLadderMonitor::with_config(rungs, rungs_per_step, thresholds, decision_capacity)?;
        Ok(Self {
            name: name.to_owned(),
            protocol,
            url: redact_url(url.trim()),
            ring: TelemetryRing::new(ring_capacity),
            monitor,
            thresholds,
            samples_recorded: 0,
            next_sequence: 1,
        })
    }

    /// Record one complete reading for this destination and move its ladder.
    #[allow(clippy::too_many_arguments)]
    pub fn observe(
        &mut self,
        rtt_ms: f64,
        jitter_ms: f64,
        packet_loss_percent: f64,
        bitrate_kbps: f64,
        dropped_frames: u64,
        send_buffer_percent: f64,
        recorded_at_ms: u64,
    ) -> R<(HealthSample, AbrDecision)> {
        let sequence = self.next_sequence;
        let sample = HealthSample::measured(
            sequence,
            self.protocol,
            rtt_ms,
            jitter_ms,
            packet_loss_percent,
            bitrate_kbps,
            dropped_frames,
            send_buffer_percent,
            0,
            0,
            recorded_at_ms,
        )?;
        self.next_sequence += 1;
        let decision = self.monitor.on_sample(&sample);
        self.ring.push(sample);
        self.samples_recorded += 1;
        Ok((sample, decision))
    }

    /// Record one live transport counter snapshot and move the ABR ladder.
    pub fn observe_counters(
        &mut self,
        counters: &ProtocolCounters,
        frames_sent: u64,
        bytes_sent: u64,
        recorded_at_ms: u64,
    ) -> R<(HealthSample, AbrDecision)> {
        let sequence = self.next_sequence;
        let sample = counters.to_sample_with_delivery(
            sequence,
            self.protocol,
            frames_sent,
            bytes_sent,
            recorded_at_ms,
        )?;
        self.next_sequence += 1;
        let decision = self.monitor.on_sample(&sample);
        self.ring.push(sample);
        self.samples_recorded += 1;
        Ok((sample, decision))
    }

    /// The verdict the destination's newest reading carries.
    pub fn verdict(&self) -> Option<ProtocolVerdict> {
        self.ring
            .latest()
            .map(|sample| ProtocolVerdict::read(self.protocol, sample))
    }
}

// ---------------------------------------------------------------------------
// The persisted state
// ---------------------------------------------------------------------------

/// The health record of every destination, as it is persisted.
///
/// The document carries no stream key: a destination keeps its redacted ingest
/// URL, and the key is read from the secrets the streaming outputs own.
#[derive(Clone, Debug)]
pub struct StreamHealthState {
    /// The version of the document format.
    pub version: u32,
    /// The ring capacity every new destination starts with (`0` = uncapped).
    pub ring_capacity: usize,
    /// The decision history capacity every new destination starts with
    /// (`0` = uncapped / YOLO).
    pub decision_capacity: usize,
    /// How many rungs a new destination's ladder moves in one step.
    pub rungs_per_step: u32,
    /// Default ladder rungs for newly watched destinations.
    pub default_rungs: Vec<u32>,
    /// The levels a new destination's ladder moves against.
    pub thresholds: AbrThresholds,
    /// Every destination this program is watching, by name.
    pub destinations: BTreeMap<String, DestinationHealth>,
}

impl Default for StreamHealthState {
    fn default() -> Self {
        Self {
            version: 1,
            ring_capacity: DEFAULT_RING_CAPACITY,
            decision_capacity: DEFAULT_DECISION_CAPACITY,
            rungs_per_step: DEFAULT_RUNGS_PER_STEP,
            default_rungs: DEFAULT_LADDER_RUNGS.to_vec(),
            thresholds: AbrThresholds::default(),
            destinations: BTreeMap::new(),
        }
    }
}

impl StreamHealthState {
    /// The document as JSON.
    pub fn to_json(&self) -> Value {
        let destinations: BTreeMap<String, Value> = self
            .destinations
            .iter()
            .map(|(name, destination)| {
                let samples: Vec<Value> = destination
                    .ring
                    .samples()
                    .iter()
                    .map(HealthSample::to_json)
                    .collect();
                let decisions: Vec<Value> = destination
                    .monitor
                    .decisions()
                    .iter()
                    .map(AbrDecision::to_json)
                    .collect();
                (
                    name.clone(),
                    json!({
                        "protocol": destination.protocol.id(),
                        "url": redact_url(&destination.url),
                        "ring_capacity": destination.ring.capacity(),
                        "decision_capacity": destination.monitor.decision_capacity(),
                        "decisions_recorded": destination.monitor.decisions_recorded(),
                        "samples_recorded": destination.samples_recorded,
                        "next_sequence": destination.next_sequence,
                        "rung": destination.monitor.rung(),
                        "rungs": destination.monitor.ladder().rungs(),
                        "rungs_per_step": destination.monitor.rungs_per_step(),
                        "thresholds": destination.thresholds.to_json(),
                        "stable_samples": destination.monitor.stable_samples(),
                        "step_downs": destination.monitor.step_downs(),
                        "step_ups": destination.monitor.step_ups(),
                        "samples": samples,
                        "decisions": decisions,
                    }),
                )
            })
            .collect();
        json!({
            "version": self.version,
            "ring_capacity": self.ring_capacity,
            "decision_capacity": self.decision_capacity,
            "rungs_per_step": self.rungs_per_step,
            "default_rungs": self.default_rungs,
            "thresholds": self.thresholds.to_json(),
            "destinations": destinations,
        })
    }

    /// Read a document back from JSON.
    pub fn from_json(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| "the stream health state must be a JSON object".to_owned())?;
        reject_unknown_keys(
            object,
            "stream health state",
            &[
                "version",
                "ring_capacity",
                "decision_capacity",
                "rungs_per_step",
                "default_rungs",
                "thresholds",
                "destinations",
            ],
        )?;
        let version = read_u32(object, "version")?;
        if version != 1 {
            return Err(format!(
                "the stream health state carries version {version}, expected 1"
            ));
        }
        let ring_capacity = read_usize(object, "ring_capacity")?;
        let decision_capacity =
            read_usize_or(object, "decision_capacity", DEFAULT_DECISION_CAPACITY)?;
        let rungs_per_step = read_u32_or(object, "rungs_per_step", DEFAULT_RUNGS_PER_STEP)?;
        if rungs_per_step == 0 {
            return Err("rungs_per_step must be at least 1".into());
        }
        let default_rungs = if object.contains_key("default_rungs") {
            read_rungs_key(object, "default_rungs")?
        } else {
            DEFAULT_LADDER_RUNGS.to_vec()
        };
        let _ = BitrateLadder::new(default_rungs.clone())?;
        let thresholds = AbrThresholds::from_json(
            object
                .get("thresholds")
                .ok_or_else(|| "the stream health state must carry its thresholds".to_owned())?,
        )?;
        let destinations_value = object
            .get("destinations")
            .and_then(Value::as_object)
            .ok_or_else(|| "the stream health state must carry its destinations".to_owned())?;
        let mut destinations = BTreeMap::new();
        for (name, entry) in destinations_value {
            let entry = entry
                .as_object()
                .ok_or_else(|| format!("the destination '{name}' must be a JSON object"))?;
            reject_unknown_keys(
                entry,
                &format!("destination '{name}'"),
                &[
                    "protocol",
                    "url",
                    "ring_capacity",
                    "decision_capacity",
                    "decisions_recorded",
                    "samples_recorded",
                    "next_sequence",
                    "rung",
                    "rungs",
                    "rungs_per_step",
                    "thresholds",
                    "stable_samples",
                    "step_downs",
                    "step_ups",
                    "samples",
                    "decisions",
                ],
            )?;
            destinations.insert(name.clone(), read_destination(name, entry)?);
        }
        Ok(Self {
            version,
            ring_capacity,
            decision_capacity,
            rungs_per_step,
            default_rungs,
            thresholds,
            destinations,
        })
    }

    /// The document as one line of JSON, which is what the settings store
    /// keeps.
    pub fn to_text(&self) -> String {
        serde_json::to_string(&self.to_json()).unwrap_or_default()
    }

    /// Read a document back from one line of JSON.
    pub fn from_text(text: &str) -> R<Self> {
        let value: Value = serde_json::from_str(text)
            .map_err(|error| format!("the state is not valid JSON: {error}"))?;
        Self::from_json(&value)
    }

    /// The destination `name`, if this program watches it.
    pub fn destination(&self, name: &str) -> Option<&DestinationHealth> {
        self.destinations.get(name)
    }

    /// The destination `name` mutably, if this program watches it.
    pub fn destination_mut(&mut self, name: &str) -> Option<&mut DestinationHealth> {
        self.destinations.get_mut(name)
    }

    /// Watch `name` over `protocol` at `url`, refusing a name already watched
    /// by a different protocol.
    pub fn watch(
        &mut self,
        name: &str,
        protocol: StreamProtocol,
        url: &str,
        rungs: Option<Vec<u32>>,
        thresholds: Option<AbrThresholds>,
    ) -> R<()> {
        self.watch_with_step(name, protocol, url, rungs, None, thresholds)
    }

    /// Watch `name` over `protocol` at `url` with an optional per-destination
    /// `rungs_per_step`.
    pub fn watch_with_step(
        &mut self,
        name: &str,
        protocol: StreamProtocol,
        url: &str,
        rungs: Option<Vec<u32>>,
        rungs_per_step: Option<u32>,
        thresholds: Option<AbrThresholds>,
    ) -> R<()> {
        let trimmed = name.trim();
        let rungs = rungs.unwrap_or_else(|| self.default_rungs.clone());
        let step = rungs_per_step.unwrap_or(self.rungs_per_step);
        let thresholds = thresholds.unwrap_or_else(|| self.thresholds);
        if let Some(existing) = self.destinations.get_mut(trimmed) {
            if existing.protocol != protocol {
                return Err(format!(
                    "the destination '{trimmed}' is already watched over {}, not {}",
                    existing.protocol.id(),
                    protocol.id()
                ));
            }
            if !url.trim().is_empty() {
                existing.url = redact_url(url.trim());
            }
            return Ok(());
        }
        let destination = DestinationHealth::with_config(
            trimmed,
            protocol,
            url,
            self.ring_capacity,
            self.decision_capacity,
            rungs,
            step,
            thresholds,
        )?;
        self.destinations.insert(trimmed.to_owned(), destination);
        Ok(())
    }

    /// Stop watching `name`.
    pub fn unwatch(&mut self, name: &str) -> R<()> {
        if self.destinations.remove(name).is_none() {
            return Err(format!("the destination '{name}' is not watched"));
        }
        Ok(())
    }
}

/// Read one persisted destination back from its JSON object.
fn read_destination(name: &str, entry: &serde_json::Map<String, Value>) -> R<DestinationHealth> {
    let protocol_name = entry
        .get("protocol")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("the destination '{name}' must name its protocol"))?;
    let protocol = StreamProtocol::parse(protocol_name)
        .ok_or_else(|| format!("the destination '{name}' protocol '{protocol_name}' is unknown"))?;
    let url = entry
        .get("url")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let capacity = read_usize(entry, "ring_capacity")?;
    let decision_capacity = read_usize_or(entry, "decision_capacity", DEFAULT_DECISION_CAPACITY)?;
    let rungs_per_step = read_u32_or(entry, "rungs_per_step", DEFAULT_RUNGS_PER_STEP)?;
    let rungs: R<Vec<u32>> = entry
        .get("rungs")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("the destination '{name}' must carry its rungs"))?
        .iter()
        .map(|rung| {
            let number = rung.as_u64().ok_or_else(|| {
                format!("the destination '{name}' carries a rung that is not a whole number")
            })?;
            u32::try_from(number)
                .map_err(|_| format!("the destination '{name}' carries a rung that does not fit"))
        })
        .collect();
    let rungs = rungs?;
    let thresholds = AbrThresholds::from_json(
        entry
            .get("thresholds")
            .ok_or_else(|| format!("the destination '{name}' must carry its thresholds"))?,
    )?;
    let mut destination = DestinationHealth::with_config(
        name,
        protocol,
        &url,
        capacity,
        decision_capacity,
        rungs,
        rungs_per_step,
        thresholds,
    )?;
    destination.samples_recorded = read_u64(entry, "samples_recorded")?;
    destination.next_sequence = read_u64(entry, "next_sequence")?;
    let samples: R<Vec<HealthSample>> = entry
        .get("samples")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("the destination '{name}' must carry its samples"))?
        .iter()
        .map(HealthSample::from_json)
        .collect();
    let samples = samples?;
    for sample in &samples {
        destination.ring.push(*sample);
    }
    let rung = read_usize(entry, "rung")?;
    if rung >= destination.monitor.ladder().len() {
        return Err(format!(
            "the destination '{name}' holds rung {rung}, which its rungs do not carry"
        ));
    }
    destination.monitor.current = rung;
    // The clean run and the move counters belong to the record: a fresh
    // process must not restart the run that earned a step up.
    destination.monitor.stable_samples = read_u64(entry, "stable_samples")? as u32;
    destination.monitor.step_downs = read_u64(entry, "step_downs")?;
    destination.monitor.step_ups = read_u64(entry, "step_ups")?;
    for decision_value in entry
        .get("decisions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let decision_obj = decision_value
            .as_object()
            .ok_or_else(|| format!("the destination '{name}' carries a non-object decision"))?;
        let action = decision_obj
            .get("action")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                format!("the destination '{name}' carries a decision without an action")
            })?;
        destination.monitor.decisions.push(AbrDecision {
            sequence: read_u64(decision_obj, "sequence")?,
            action: LadderAction::parse(action)?,
            rung_before: read_usize(decision_obj, "rung_before")?,
            rung_after: read_usize(decision_obj, "rung_after")?,
            kbps_before: read_u32(decision_obj, "kbps_before")?,
            kbps_after: read_u32(decision_obj, "kbps_after")?,
            reasons: decision_obj
                .get("reasons")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default(),
        });
    }
    destination.monitor.set_decision_capacity(decision_capacity);
    destination.monitor.decisions_recorded = read_u64_or(
        entry,
        "decisions_recorded",
        destination.monitor.decisions.len() as u64,
    )?;
    Ok(destination)
}

/// Whether a URL query parameter name carries a credential, token, stream key,
/// signature, or passphrase.
fn is_secret_query_param(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    // Non-secret transport configuration parameters whose spelling happens to
    // contain "key" (e.g., SRT encryption key length or keyframe interval).
    if matches!(
        lower.as_str(),
        "pbkeylen" | "keyframe" | "keyint" | "keylen"
    ) {
        return false;
    }
    const SECRET_TOKENS: [&str; 24] = [
        "key",
        "streamkey",
        "apikey",
        "livekey",
        "publishkey",
        "authkey",
        "token",
        "accesstoken",
        "authtoken",
        "bearertoken",
        "bearer",
        "secret",
        "pass",
        "passwd",
        "password",
        "passphrase",
        "pwd",
        "sig",
        "signature",
        "auth",
        "authorization",
        "cred",
        "credential",
        "credentials",
    ];
    if SECRET_TOKENS.contains(&lower.as_str()) {
        return true;
    }
    if lower
        .split(|c: char| matches!(c, '_' | '-' | '.' | ':'))
        .any(|part| SECRET_TOKENS.contains(&part))
    {
        return true;
    }
    const SECRET_SUFFIXES: [&str; 12] = [
        "key",
        "token",
        "secret",
        "pass",
        "passwd",
        "password",
        "passphrase",
        "pwd",
        "sig",
        "signature",
        "auth",
        "bearer",
    ];
    SECRET_SUFFIXES.iter().any(|suffix| lower.ends_with(suffix))
}

/// Redact secret key-value fields inside an SRT `streamid` (e.g. `#!::r=...,p=secret`).
fn redact_srt_streamid(value: &str) -> String {
    let (prefix, body) = match value.strip_prefix("#!::") {
        Some(rest) => ("#!::", rest),
        None => ("", value),
    };
    if !body.contains('=') {
        return "[redacted]".to_owned();
    }
    let parts: Vec<String> = body
        .split(',')
        .map(|entry| match entry.split_once('=') {
            Some((k, _))
                if matches!(k.trim().to_ascii_lowercase().as_str(), "p" | "u")
                    || is_secret_query_param(k) =>
            {
                format!("{k}=[redacted]")
            }
            _ => entry.to_owned(),
        })
        .collect();
    format!("{prefix}{}", parts.join(","))
}

/// Strip the credential an ingest URL carries, so a report keeps the host
/// and the path an operator reads but never the key.
///
/// An ingest URL hides its secret in four places: the userinfo before the
/// host, a query parameter carrying a stream key / token / passphrase /
/// signature / secret (whether on a path URL or directly after host:port such
/// as `srt://host:9000?passphrase=...`), a fragment carrying secret pairs, and
/// the trailing stream-key segment of the path. A plain endpoint word is kept
/// so operators still see which endpoint a destination publishes to.
pub fn redact_url(url: &str) -> String {
    const ENDPOINT_WORDS: [&str; 10] = [
        "whip", "whep", "ingest", "live", "stream", "publish", "play", "srt", "app", "rtmp",
    ];
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let (scheme, rest) = match trimmed.split_once("://") {
        Some((scheme, rest)) => (Some(scheme), rest),
        None => (None, trimmed),
    };
    // Strip fragment first so it never leaks or contaminates query/path parsing.
    let (without_fragment, _fragment) = match rest.split_once('#') {
        Some((before, frag)) => (before, Some(frag)),
        None => (rest, None),
    };
    // Split query BEFORE splitting authority/path so `srt://host:9000?passphrase=...`
    // (which has no `/`) still has its query redacted.
    let (authority_and_path, query) = match without_fragment.split_once('?') {
        Some((before, query)) => (before, Some(query)),
        None => (without_fragment, None),
    };
    let (authority, path) = match authority_and_path.split_once('/') {
        Some((authority, path)) => (authority, Some(path)),
        None => (authority_and_path, None),
    };
    // The userinfo, if the URL carries one.
    let authority = match authority.rsplit_once('@') {
        Some((_, host)) => format!("[redacted]@{host}"),
        None => authority.to_owned(),
    };
    let mut out = String::new();
    if let Some(scheme) = scheme {
        out.push_str(scheme);
        out.push_str("://");
    }
    out.push_str(&authority);

    if let Some(path) = path {
        let segments: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
        let mut kept: Vec<&str> = segments.to_vec();
        if let Some(last) = segments.last() {
            let last_lower = last.to_ascii_lowercase();
            let is_endpoint_word = ENDPOINT_WORDS.contains(&last_lower.as_str());
            let follows_endpoint = segments.len() >= 2
                && ENDPOINT_WORDS
                    .contains(&segments[segments.len() - 2].to_ascii_lowercase().as_str());
            let looks_like_a_key = !is_endpoint_word
                && (follows_endpoint
                    || (last.len() >= 6 && last.chars().any(|c| c.is_ascii_digit())));
            if looks_like_a_key {
                kept.pop();
            }
        }
        out.push('/');
        out.push_str(&kept.join("/"));
    }
    if let Some(query) = query {
        let mut parts = Vec::new();
        for pair in query.split('&') {
            match pair.split_once('=') {
                Some((name, value)) if name.eq_ignore_ascii_case("streamid") => {
                    parts.push(format!("{name}={}", redact_srt_streamid(value)));
                }
                Some((name, _)) if is_secret_query_param(name) => {
                    parts.push(format!("{name}=[redacted]"));
                }
                _ => parts.push(pair.to_owned()),
            }
        }
        out.push('?');
        out.push_str(&parts.join("&"));
    }
    out
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// The outcome of one operation call: the reply and the state that produced
/// it.
#[derive(Clone, Debug)]
pub struct OperationOutput {
    /// The reply the caller receives.
    pub response: Value,
    /// The state the reply was produced from.
    pub state: StreamHealthState,
}

/// Run one stream health operation.
pub fn operation(request: &Value) -> R<OperationOutput> {
    let mut state = StreamHealthState::default();
    operation_with_state(request, &mut state)
}

/// Refuse a request this operation cannot carry, before it reaches the state.
///
/// The check is per action: each action names the fields it reads, and a
/// field belonging to another action is a mistake the operator should hear
/// about rather than have silently ignored.
pub fn validate_request(action: &str, fields: &Map<String, Value>) -> R<()> {
    let allowed: &[&str] = match action {
        "status" => &["action", "destination"],
        "watch" => &[
            "action",
            "destination",
            "protocol",
            "url",
            "rungs",
            "rungs_per_step",
            "ring_capacity",
            "decision_capacity",
            "yolo",
        ],
        "unwatch" => &["action", "destination"],
        "sample" => &[
            "action",
            "destination",
            "rtt_ms",
            "jitter_ms",
            "packet_loss_percent",
            "bitrate_kbps",
            "dropped_frames",
            "send_buffer_percent",
            "frames_sent",
            "bytes_sent",
            "measurement_sources",
            "recorded_at_ms",
        ],
        "ladder" => &[
            "action",
            "destination",
            "rungs",
            "rungs_per_step",
            "decision_capacity",
            "yolo",
        ],
        "thresholds" => &[
            "action",
            "destination",
            "thresholds",
            "rtt_step_down_ms",
            "rtt_step_up_ms",
            "jitter_step_down_ms",
            "jitter_step_up_ms",
            "packet_loss_step_down_percent",
            "packet_loss_step_up_percent",
            "dropped_frames_step_down",
            "dropped_frames_step_up",
            "send_buffer_step_down_percent",
            "send_buffer_step_up_percent",
            "stable_samples_before_step_up",
        ],
        "evaluate" | "window" => &["action", "destination", "window"],
        "protocol" => &["action", "destination"],
        "clear" | "reset" => &["action", "destination"],
        other => {
            return Err(format!(
                "the stream health operation has no {other} action: {}",
                ACTIONS.join(", ")
            ))
        }
    };
    reject_unknown_keys(fields, "stream health request", allowed)?;
    if let Some(name) = fields.get("destination") {
        let text = name
            .as_str()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .ok_or_else(|| "the destination must be non-empty text".to_owned())?;
        if text.chars().any(char::is_control) {
            return Err("the destination must not carry control characters".into());
        }
    }
    if let Some(rungs) = fields.get("rungs") {
        match rungs {
            Value::Array(items) => {
                if items.is_empty() {
                    return Err("the bitrate ladder needs at least one rung".into());
                }
                for item in items {
                    item.as_u64().ok_or_else(|| {
                        "every rung of the bitrate ladder must be a whole number".to_owned()
                    })?;
                }
            }
            Value::String(text) => {
                if text.trim().is_empty() {
                    return Err("the bitrate ladder needs at least one rung".into());
                }
            }
            other => {
                return Err(format!(
                "the rungs must be a list of whole numbers or a comma-separated text, got {other}"
            ))
            }
        }
    }
    if let Some(step) = fields.get("rungs_per_step") {
        let n = step
            .as_u64()
            .ok_or_else(|| "'rungs_per_step' must be a whole number of at least 1".to_owned())?;
        if n == 0 || u32::try_from(n).is_err() {
            return Err("'rungs_per_step' must be at least 1".into());
        }
    }
    if let Some(cap) = fields.get("decision_capacity") {
        let _ = read_usize_value(cap, "decision_capacity")?;
    }
    Ok(())
}

/// Run one stream health operation against `state`.
pub fn operation_with_state(request: &Value, state: &mut StreamHealthState) -> R<OperationOutput> {
    let object = request
        .as_object()
        .ok_or_else(|| "the stream health request must be a JSON object".to_owned())?;
    let action = object
        .get("action")
        .and_then(Value::as_str)
        .ok_or_else(|| "the stream health request must name an action".to_owned())?;
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "unknown stream health action '{action}', expected one of {}",
            ACTIONS.join(", ")
        ));
    }
    validate_request(action, object)?;

    // The uncapped reading (YOLO) is an operator choice, never a ceiling:
    // YOLO lifts both sample ring and decision history retention bounds.
    let yolo = object.get("yolo").and_then(Value::as_bool).unwrap_or(false);
    let requested_ring_capacity = if let Some(capacity) = object.get("ring_capacity") {
        let requested = read_usize_value(capacity, "ring_capacity")?;
        let effective = if yolo { 0 } else { requested };
        state.ring_capacity = effective;
        Some(effective)
    } else if yolo {
        state.ring_capacity = 0;
        Some(0)
    } else {
        None
    };
    let requested_decision_capacity = if let Some(capacity) = object.get("decision_capacity") {
        let requested = read_usize_value(capacity, "decision_capacity")?;
        let effective = if yolo { 0 } else { requested };
        state.decision_capacity = effective;
        Some(effective)
    } else if yolo {
        state.decision_capacity = 0;
        Some(0)
    } else {
        None
    };

    let destination_name = match object.get("destination").and_then(Value::as_str) {
        Some(name) => name.trim().to_owned(),
        None => String::new(),
    };

    match action {
        "status" => {
            if !destination_name.is_empty() {
                require_destination(state, &destination_name)?;
            }
            let response = status_response(state, &destination_name);
            Ok(OperationOutput {
                response,
                state: state.clone(),
            })
        }
        "watch" => {
            let protocol_name = object
                .get("protocol")
                .and_then(Value::as_str)
                .ok_or_else(|| "the watch request must name the protocol".to_owned())?;
            let protocol = StreamProtocol::parse(protocol_name)
                .ok_or_else(|| format!("the protocol '{protocol_name}' is unknown"))?;
            let url = object
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let rungs = if object.contains_key("rungs") {
                Some(read_rungs(object)?)
            } else {
                None
            };
            let rungs_per_step = if object.contains_key("rungs_per_step") {
                let step = read_u32(object, "rungs_per_step")?;
                if step == 0 {
                    return Err("'rungs_per_step' must be at least 1".into());
                }
                Some(step)
            } else {
                None
            };
            state.watch_with_step(
                &destination_name,
                protocol,
                &url,
                rungs,
                rungs_per_step,
                None,
            )?;
            let destination = require_destination_mut(state, &destination_name)?;
            if let Some(cap) = requested_ring_capacity {
                destination.ring.set_capacity(cap);
            }
            if let Some(cap) = requested_decision_capacity {
                destination.monitor.set_decision_capacity(cap);
            }
            if let Some(step) = rungs_per_step {
                destination.monitor.set_rungs_per_step(step)?;
            }
            let response = json!({
                "action": "watch",
                "destination": destination.name,
                "protocol": protocol.id(),
                "url": redact_url(&destination.url),
                "rungs": destination.monitor.ladder().rungs(),
                "rungs_per_step": destination.monitor.rungs_per_step(),
                "ring_capacity": destination.ring.capacity(),
                "decision_capacity": destination.monitor.decision_capacity(),
                "decisions_uncapped": destination.monitor.is_decisions_uncapped(),
            });
            Ok(OperationOutput {
                response,
                state: state.clone(),
            })
        }
        "unwatch" => {
            state.unwatch(&destination_name)?;
            let response = json!({
                "action": "unwatch",
                "destination": destination_name,
                "destination_count": state.destinations.len(),
            });
            Ok(OperationOutput {
                response,
                state: state.clone(),
            })
        }
        "sample" => {
            let destination = require_destination_mut(state, &destination_name)?;
            let protocol = destination.protocol;
            let measurement_sources = match object.get("measurement_sources") {
                None | Some(Value::Null) => MetricSources::default(),
                Some(v) => MetricSources::from_json(v)?,
            };
            let sample = HealthSample::with_sources(
                destination.next_sequence,
                protocol,
                read_opt_f64(object, "rtt_ms")?,
                read_opt_f64(object, "jitter_ms")?,
                read_opt_f64(object, "packet_loss_percent")?,
                read_opt_f64(object, "bitrate_kbps")?,
                read_opt_u64(object, "dropped_frames")?,
                read_opt_f64(object, "send_buffer_percent")?,
                read_u64_or(object, "frames_sent", 0)?,
                read_u64_or(object, "bytes_sent", 0)?,
                measurement_sources,
                read_u64_or(object, "recorded_at_ms", 0)?,
            )?;
            destination.next_sequence += 1;
            let decision = destination.monitor.on_sample(&sample);
            destination.ring.push(sample);
            destination.samples_recorded += 1;
            let response = json!({
                "action": "sample",
                "destination": destination.name,
                "protocol": protocol.id(),
                "sample": sample.to_json(),
                "decision": decision.to_json(),
                "rung": destination.monitor.rung(),
                "kbps": destination.monitor.kbps(),
                "rungs_per_step": destination.monitor.rungs_per_step(),
                "decisions_held": destination.monitor.decisions().len(),
                "decisions_recorded": destination.monitor.decisions_recorded(),
                "decision_capacity": destination.monitor.decision_capacity(),
            });
            Ok(OperationOutput {
                response,
                state: state.clone(),
            })
        }
        "ladder" => {
            let has_rungs = object.contains_key("rungs");
            let has_step = object.contains_key("rungs_per_step");
            let has_decision_cap = requested_decision_capacity.is_some();
            if !has_rungs && !has_step && !has_decision_cap {
                return Err(
                    "the ladder request must carry rungs, rungs_per_step, or decision_capacity"
                        .into(),
                );
            }
            let rungs = if has_rungs {
                Some(read_rungs(object)?)
            } else {
                None
            };
            let step = if has_step {
                let s = read_u32(object, "rungs_per_step")?;
                if s == 0 {
                    return Err("'rungs_per_step' must be at least 1".into());
                }
                Some(s)
            } else {
                None
            };
            let destination = require_destination_mut(state, &destination_name)?;
            if let Some(rungs) = rungs {
                destination.monitor.set_rungs(rungs)?;
            }
            if let Some(step) = step {
                destination.monitor.set_rungs_per_step(step)?;
            }
            if let Some(cap) = requested_decision_capacity {
                destination.monitor.set_decision_capacity(cap);
            }
            let response = json!({
                "action": "ladder",
                "destination": destination.name,
                "rungs": destination.monitor.ladder().rungs(),
                "rungs_per_step": destination.monitor.rungs_per_step(),
                "rung": destination.monitor.rung(),
                "kbps": destination.monitor.kbps(),
                "decision_capacity": destination.monitor.decision_capacity(),
                "decisions_uncapped": destination.monitor.is_decisions_uncapped(),
            });
            Ok(OperationOutput {
                response,
                state: state.clone(),
            })
        }
        "thresholds" => {
            let destination = require_destination_mut(state, &destination_name)?;
            let thresholds = if let Some(value) = object.get("thresholds") {
                AbrThresholds::from_json(value)?
            } else {
                let mut updated = destination.thresholds;
                if let Some(v) = read_opt_f64(object, "rtt_step_down_ms")? {
                    updated.rtt_step_down_ms = v;
                }
                if let Some(v) = read_opt_f64(object, "rtt_step_up_ms")? {
                    updated.rtt_step_up_ms = v;
                }
                if let Some(v) = read_opt_f64(object, "jitter_step_down_ms")? {
                    updated.jitter_step_down_ms = v;
                }
                if let Some(v) = read_opt_f64(object, "jitter_step_up_ms")? {
                    updated.jitter_step_up_ms = v;
                }
                if let Some(v) = read_opt_f64(object, "packet_loss_step_down_percent")? {
                    updated.packet_loss_step_down_percent = v;
                }
                if let Some(v) = read_opt_f64(object, "packet_loss_step_up_percent")? {
                    updated.packet_loss_step_up_percent = v;
                }
                if let Some(v) = read_opt_u64(object, "dropped_frames_step_down")? {
                    updated.dropped_frames_step_down = v;
                }
                if let Some(v) = read_opt_u64(object, "dropped_frames_step_up")? {
                    updated.dropped_frames_step_up = v;
                }
                if let Some(v) = read_opt_f64(object, "send_buffer_step_down_percent")? {
                    updated.send_buffer_step_down_percent = v;
                }
                if let Some(v) = read_opt_f64(object, "send_buffer_step_up_percent")? {
                    updated.send_buffer_step_up_percent = v;
                }
                if let Some(v) = read_opt_u64(object, "stable_samples_before_step_up")? {
                    updated.stable_samples_before_step_up = u32::try_from(v)
                        .map_err(|_| "'stable_samples_before_step_up' does not fit".to_owned())?;
                }
                updated.validate()?;
                updated
            };
            destination.monitor.set_thresholds(thresholds)?;
            destination.thresholds = thresholds;
            let response = json!({
                "action": "thresholds",
                "destination": destination.name,
                "thresholds": thresholds.to_json(),
                "watched_metrics": thresholds.watched_metrics(),
            });
            Ok(OperationOutput {
                response,
                state: state.clone(),
            })
        }
        "evaluate" => {
            // Side-effect-free evaluation: borrows destination immutably so
            // repeated calls never alter live rung, counters, or decision history.
            let destination = require_destination(state, &destination_name)?;
            let count = read_usize_or(object, "window", destination.ring.len())?;
            let samples = destination
                .ring
                .window(read_window(count, destination.ring.len()));
            let evaluation = destination.monitor.evaluate_window(&samples);
            let decision_values: Vec<Value> = evaluation
                .decisions
                .iter()
                .map(AbrDecision::to_json)
                .collect();
            let response = json!({
                "action": "evaluate",
                "destination": destination.name,
                "samples_read": samples.len(),
                "decisions": decision_values,
                "rung": evaluation.rung,
                "rungs": destination.monitor.ladder().rungs(),
                "rungs_per_step": destination.monitor.rungs_per_step(),
                "kbps": evaluation.kbps,
                "step_downs": evaluation.step_downs,
                "step_ups": evaluation.step_ups,
                "live_rung": destination.monitor.rung(),
                "live_kbps": destination.monitor.kbps(),
            });
            Ok(OperationOutput {
                response,
                state: state.clone(),
            })
        }
        "window" => {
            let destination = require_destination(state, &destination_name)?;
            let count = read_usize_or(object, "window", destination.ring.len())?;
            let samples = destination
                .ring
                .window(read_window(count, destination.ring.len()));
            let sample_values: Vec<Value> = samples.iter().map(|sample| sample.to_json()).collect();
            let response = json!({
                "action": "window",
                "destination": destination.name,
                "protocol": destination.protocol.id(),
                "ring_capacity": destination.ring.capacity(),
                "uncapped": destination.ring.is_uncapped(),
                "samples": sample_values,
            });
            Ok(OperationOutput {
                response,
                state: state.clone(),
            })
        }
        "protocol" => {
            if !destination_name.is_empty() {
                require_destination(state, &destination_name)?;
            }
            let response = protocol_response(state, &destination_name)?;
            Ok(OperationOutput {
                response,
                state: state.clone(),
            })
        }
        "clear" => {
            let destination = require_destination_mut(state, &destination_name)?;
            destination.ring.clear();
            let response = json!({
                "action": "clear",
                "destination": destination.name,
                "samples": 0,
            });
            Ok(OperationOutput {
                response,
                state: state.clone(),
            })
        }
        "reset" => {
            let destination = require_destination_mut(state, &destination_name)?;
            destination.ring.clear();
            destination.monitor.reset();
            destination.samples_recorded = 0;
            destination.next_sequence = 1;
            let response = json!({
                "action": "reset",
                "destination": destination.name,
                "rung": destination.monitor.rung(),
                "kbps": destination.monitor.kbps(),
            });
            Ok(OperationOutput {
                response,
                state: state.clone(),
            })
        }
        other => Err(format!("unknown stream health action '{other}'")),
    }
}

/// The live status of every watched destination, or of one.
fn status_response(state: &StreamHealthState, destination_name: &str) -> Value {
    let destinations: Vec<Value> = state
        .destinations
        .iter()
        .filter(|(name, _)| destination_name.is_empty() || name.as_str() == destination_name)
        .map(|(name, destination)| {
            let verdict = destination.verdict();
            json!({
                "name": name,
                "protocol": destination.protocol.id(),
                "url": redact_url(&destination.url),
                "samples": destination.ring.len(),
                "samples_recorded": destination.samples_recorded,
                "ring_capacity": destination.ring.capacity(),
                "uncapped": destination.ring.is_uncapped(),
                "decision_capacity": destination.monitor.decision_capacity(),
                "decisions_held": destination.monitor.decisions().len(),
                "decisions_recorded": destination.monitor.decisions_recorded(),
                "decisions_uncapped": destination.monitor.is_decisions_uncapped(),
                "rung": destination.monitor.rung(),
                "rungs": destination.monitor.ladder().rungs(),
                "rungs_per_step": destination.monitor.rungs_per_step(),
                "kbps": destination.monitor.kbps(),
                "step_downs": destination.monitor.step_downs(),
                "step_ups": destination.monitor.step_ups(),
                "stable_samples": destination.monitor.stable_samples(),
                "latest": destination.ring.latest().map(HealthSample::to_json),
                "healthy": verdict.as_ref().map(|verdict| verdict.healthy),
                "advisories": verdict.map(|verdict| verdict.advisories).unwrap_or_default(),
                "thresholds": destination.thresholds.to_json(),
            })
        })
        .collect();
    json!({
        "action": "status",
        "destinations": destinations,
        "destination_count": destinations.len(),
        "ring_capacity": state.ring_capacity,
        "uncapped": state.ring_capacity == 0,
        "decision_capacity": state.decision_capacity,
        "decisions_uncapped": state.decision_capacity == 0,
        "rungs_per_step": state.rungs_per_step,
        "thresholds": state.thresholds.to_json(),
    })
}

/// The per-protocol telemetry report of every watched destination, or of one.
fn protocol_response(state: &StreamHealthState, destination_name: &str) -> R<Value> {
    let mut protocols: BTreeMap<&'static str, Vec<Value>> = BTreeMap::new();
    for (name, destination) in &state.destinations {
        if !destination_name.is_empty() && name != destination_name {
            continue;
        }
        let Some(sample) = destination.ring.latest() else {
            continue;
        };
        let verdict = ProtocolVerdict::read(destination.protocol, sample);
        let wire = match destination.protocol {
            StreamProtocol::Srt => "srt",
            StreamProtocol::Rtmp => "rtmp",
            StreamProtocol::Rtmps => "rtmps",
            StreamProtocol::Whip => "whip",
            StreamProtocol::Rist => "rist",
        };
        protocols.entry(wire).or_default().push(json!({
            "destination": name,
            "verdict": verdict.to_json(),
            "sample": sample.to_json(),
        }));
    }
    let report: Vec<Value> = protocols
        .into_iter()
        .map(|(wire, legs)| {
            json!({
                "protocol": wire,
                "legs": legs.len(),
                "healthy": legs.iter().all(|leg| leg["verdict"]["healthy"].as_bool().unwrap_or(false)),
                "destinations": legs,
            })
        })
        .collect();
    Ok(json!({
        "action": "protocol",
        "protocols": report,
    }))
}

fn require_destination<'a>(state: &'a StreamHealthState, name: &str) -> R<&'a DestinationHealth> {
    state
        .destinations
        .get(name)
        .ok_or_else(|| format!("the destination '{name}' is not watched"))
}

fn require_destination_mut<'a>(
    state: &'a mut StreamHealthState,
    name: &str,
) -> R<&'a mut DestinationHealth> {
    state
        .destinations
        .get_mut(name)
        .ok_or_else(|| format!("the destination '{name}' is not watched"))
}

/// Read the ladder rungs a request carries.
fn read_rungs(object: &Map<String, Value>) -> R<Vec<u32>> {
    read_rungs_key(object, "rungs")
}

fn read_rungs_key(object: &Map<String, Value>, key: &str) -> R<Vec<u32>> {
    let Some(value) = object.get(key) else {
        return Err(format!("the request must carry '{key}'"));
    };
    let items = match value {
        Value::Array(items) => items.clone(),
        Value::String(text) => text
            .split([',', ';', ' '])
            .filter(|part| !part.trim().is_empty())
            .map(|part| {
                part.trim()
                    .parse::<u64>()
                    .map(Value::from)
                    .map_err(|_| format!("the rung '{part}' is not a whole number"))
            })
            .collect::<R<Vec<_>>>()?,
        other => {
            return Err(format!(
                "the rungs must be a list of whole numbers, got {}",
                other
            ))
        }
    };
    let mut rungs = Vec::with_capacity(items.len());
    for item in &items {
        let number = item
            .as_u64()
            .ok_or_else(|| "every rung of the bitrate ladder must be a whole number".to_owned())?;
        rungs.push(
            u32::try_from(number)
                .map_err(|_| "a rung of the bitrate ladder does not fit".to_owned())?,
        );
    }
    if rungs.is_empty() {
        return Err("the bitrate ladder needs at least one rung".into());
    }
    Ok(rungs)
}

// ---------------------------------------------------------------------------
// The readers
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

fn read_u64(object: &Map<String, Value>, key: &str) -> R<u64> {
    let value = object
        .get(key)
        .ok_or_else(|| format!("the request must carry '{key}'"))?;
    value
        .as_u64()
        .ok_or_else(|| format!("'{key}' must be a whole number of zero or more"))
}

fn read_u32(object: &Map<String, Value>, key: &str) -> R<u32> {
    let value = read_u64(object, key)?;
    u32::try_from(value).map_err(|_| format!("'{key}' does not fit"))
}

fn read_usize(object: &Map<String, Value>, key: &str) -> R<usize> {
    let value = read_u64(object, key)?;
    usize::try_from(value).map_err(|_| format!("'{key}' does not fit"))
}

fn read_f64(object: &Map<String, Value>, key: &str) -> R<f64> {
    let value = object
        .get(key)
        .ok_or_else(|| format!("the request must carry '{key}'"))?;
    let number = match value {
        Value::Number(number) => number
            .as_f64()
            .ok_or_else(|| format!("'{key}' must be a finite number"))?,
        other => return Err(format!("'{key}' must be a number, got {}", other)),
    };
    if !number.is_finite() {
        return Err(format!("'{key}' must be a finite number"));
    }
    Ok(number)
}

fn read_u64_or(object: &Map<String, Value>, key: &str, fallback: u64) -> R<u64> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(value) => value
            .as_u64()
            .ok_or_else(|| format!("'{key}' must be a whole number of zero or more")),
    }
}

fn read_u32_or(object: &Map<String, Value>, key: &str, fallback: u32) -> R<u32> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(value) => {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("'{key}' must be a whole number of zero or more"))?;
            u32::try_from(number).map_err(|_| format!("'{key}' does not fit"))
        }
    }
}

fn read_opt_u64(object: &Map<String, Value>, key: &str) -> R<Option<u64>> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("'{key}' must be a whole number of zero or more")),
    }
}

fn read_opt_f64(object: &Map<String, Value>, key: &str) -> R<Option<f64>> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let number = match value {
                Value::Number(number) => number.as_f64().unwrap_or(f64::NAN),
                _ => f64::NAN,
            };
            if !number.is_finite() {
                return Err(format!("'{key}' must be a finite number"));
            }
            Ok(Some(number))
        }
    }
}

fn read_usize_or(object: &Map<String, Value>, key: &str, fallback: usize) -> R<usize> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(value) => {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("'{key}' must be a whole number"))?;
            usize::try_from(number).map_err(|_| format!("'{key}' does not fit"))
        }
    }
}

/// A window of zero reads the whole ring rather than nothing at all.
fn read_window(count: usize, held: usize) -> usize {
    if count == 0 {
        held
    } else {
        count
    }
}

fn read_usize_value(value: &Value, key: &str) -> R<usize> {
    let number = value
        .as_u64()
        .ok_or_else(|| format!("'{key}' must be a whole number"))?;
    usize::try_from(number).map_err(|_| format!("'{key}' does not fit"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ring_evicts_the_oldest_reading_and_keeps_every_sample_when_uncapped() {
        let mut ring = TelemetryRing::new(2);
        for sequence in 1..=5 {
            ring.push(
                HealthSample::measured(
                    sequence,
                    StreamProtocol::Srt,
                    10.0,
                    1.0,
                    0.0,
                    1000.0,
                    0,
                    0.0,
                    0,
                    0,
                    sequence,
                )
                .unwrap(),
            );
        }
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.latest().unwrap().sequence, 5);
        let held: Vec<u64> = ring
            .samples()
            .iter()
            .map(|sample| sample.sequence)
            .collect();
        assert_eq!(held, vec![4, 5]);

        let mut uncapped = TelemetryRing::new(0);
        for sequence in 1..=5 {
            uncapped.push(
                HealthSample::measured(
                    sequence,
                    StreamProtocol::Srt,
                    10.0,
                    1.0,
                    0.0,
                    1000.0,
                    0,
                    0.0,
                    0,
                    0,
                    sequence,
                )
                .unwrap(),
            );
        }
        assert!(uncapped.is_uncapped());
        assert_eq!(uncapped.len(), 5);
    }

    #[test]
    fn a_ladder_steps_down_at_once_and_steps_up_only_after_a_clean_run() {
        let thresholds =
            AbrThresholds::new(100.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 3).unwrap();
        let mut monitor = AbrLadderMonitor::new(vec![1000, 2000, 3000], thresholds).unwrap();
        assert_eq!(monitor.rung(), 2);
        assert_eq!(monitor.kbps(), 3000);

        let bad = HealthSample::measured(
            1,
            StreamProtocol::Srt,
            150.0,
            0.0,
            0.0,
            1000.0,
            0,
            0.0,
            0,
            0,
            1,
        )
        .unwrap();
        let decision = monitor.on_sample(&bad);
        assert_eq!(decision.action, LadderAction::SteppedDown);
        assert_eq!(monitor.rung(), 1);
        assert_eq!(decision.reasons.len(), 1);

        let clean = HealthSample::measured(
            2,
            StreamProtocol::Srt,
            10.0,
            0.0,
            0.0,
            1000.0,
            0,
            0.0,
            0,
            0,
            2,
        )
        .unwrap();
        assert_eq!(monitor.on_sample(&clean).action, LadderAction::Unchanged);
        assert_eq!(monitor.on_sample(&clean).action, LadderAction::Unchanged);
        assert_eq!(monitor.rung(), 1);
        let decision = monitor.on_sample(&clean);
        assert_eq!(decision.action, LadderAction::SteppedUp);
        assert_eq!(monitor.rung(), 2);
    }

    #[test]
    fn rungs_per_step_moves_multiple_rungs_and_decision_history_respects_capacity_and_yolo() {
        let thresholds =
            AbrThresholds::new(100.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 2).unwrap();
        let mut monitor =
            AbrLadderMonitor::with_config(vec![400, 800, 1500, 3000, 6000], 2, thresholds, 3)
                .unwrap();
        assert_eq!(monitor.rung(), 4);
        assert_eq!(monitor.rungs_per_step(), 2);

        let bad = HealthSample::measured(
            1,
            StreamProtocol::Srt,
            200.0,
            0.0,
            0.0,
            1000.0,
            0,
            0.0,
            0,
            0,
            1,
        )
        .unwrap();
        let d1 = monitor.on_sample(&bad);
        assert_eq!(d1.action, LadderAction::SteppedDown);
        assert_eq!(monitor.rung(), 2, "steps down by 2 rungs (4 -> 2)");
        assert_eq!(monitor.kbps(), 1500);

        let clean = HealthSample::measured(
            2,
            StreamProtocol::Srt,
            20.0,
            0.0,
            0.0,
            1000.0,
            0,
            0.0,
            0,
            0,
            2,
        )
        .unwrap();
        assert_eq!(monitor.on_sample(&clean).action, LadderAction::Unchanged);
        let d3 = monitor.on_sample(&clean);
        assert_eq!(d3.action, LadderAction::SteppedUp);
        assert_eq!(monitor.rung(), 4, "steps up by 2 rungs (2 -> 4)");

        // Push more samples; bounded decision_capacity=3 keeps only the newest 3.
        for seq in 4..=8 {
            let s = HealthSample::measured(
                seq,
                StreamProtocol::Srt,
                20.0,
                0.0,
                0.0,
                1000.0,
                0,
                0.0,
                0,
                0,
                seq,
            )
            .unwrap();
            monitor.on_sample(&s);
        }
        assert_eq!(monitor.decisions().len(), 3);
        assert_eq!(monitor.decisions_recorded(), 8);

        // Uncapped (decision_capacity=0 / YOLO) keeps every decision.
        let mut yolo =
            AbrLadderMonitor::with_config(vec![400, 800, 1500], 1, thresholds, 0).unwrap();
        assert!(yolo.is_decisions_uncapped());
        for seq in 1..=10 {
            let s = HealthSample::measured(
                seq,
                StreamProtocol::Srt,
                20.0,
                0.0,
                0.0,
                1000.0,
                0,
                0.0,
                0,
                0,
                seq,
            )
            .unwrap();
            yolo.on_sample(&s);
        }
        assert_eq!(yolo.decisions().len(), 10);
    }

    #[test]
    fn evaluate_window_is_side_effect_free_and_repeatable() {
        let thresholds =
            AbrThresholds::new(100.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 2).unwrap();
        let mut monitor =
            AbrLadderMonitor::with_config(vec![400, 800, 1500, 3000], 1, thresholds, 10).unwrap();
        let bad = HealthSample::measured(
            1,
            StreamProtocol::Srt,
            200.0,
            0.0,
            0.0,
            1000.0,
            0,
            0.0,
            0,
            0,
            1,
        )
        .unwrap();
        monitor.on_sample(&bad);
        assert_eq!(monitor.rung(), 2);
        assert_eq!(monitor.step_downs(), 1);
        assert_eq!(monitor.decisions().len(), 1);

        let eval1 = monitor.evaluate_window(&[&bad]);
        let eval2 = monitor.evaluate_window(&[&bad]);
        assert_eq!(eval1, eval2);
        assert_eq!(monitor.rung(), 2, "live rung must not change");
        assert_eq!(monitor.step_downs(), 1, "live step_downs must not change");
        assert_eq!(monitor.decisions().len(), 1, "live decisions must not grow");
    }

    #[test]
    fn missing_metrics_are_not_fabricated_as_zero_and_cannot_step_up_or_report_healthy() {
        let mut monitor =
            AbrLadderMonitor::new(vec![400, 800, 1500], AbrThresholds::default()).unwrap();
        let bad = HealthSample::measured(
            1,
            StreamProtocol::Srt,
            300.0,
            5.0,
            0.0,
            1500.0,
            0,
            10.0,
            0,
            0,
            1,
        )
        .unwrap();
        assert_eq!(monitor.on_sample(&bad).action, LadderAction::SteppedDown);
        assert_eq!(monitor.rung(), 1);

        // Partial sample carrying only rtt_ms must NOT fabricate 0.0 for jitter/loss/dropped/buffer.
        let partial = HealthSample::new(
            2,
            StreamProtocol::Srt,
            Some(10.0),
            None,
            None,
            None,
            None,
            None,
            0,
            0,
            2,
        )
        .unwrap();
        for _ in 0..10 {
            let decision = monitor.on_sample(&partial);
            assert_eq!(decision.action, LadderAction::Unchanged);
            assert!(
                decision
                    .reasons
                    .iter()
                    .any(|r| r.contains("was not measured")),
                "missing metric must explain why step-up was held: {:?}",
                decision.reasons
            );
        }
        assert_eq!(monitor.rung(), 1, "partial sample must never step up");

        let verdict = ProtocolVerdict::read(StreamProtocol::Srt, &partial);
        assert!(
            !verdict.healthy,
            "missing SRT metrics must never report healthy"
        );
        assert!(verdict
            .advisories
            .iter()
            .any(|a| a.contains("was not measured")));

        // Completely empty sample must be refused.
        let err = HealthSample::new(
            3,
            StreamProtocol::Srt,
            None,
            None,
            None,
            None,
            None,
            None,
            0,
            0,
            3,
        )
        .unwrap_err();
        assert!(err.contains("at least one measured metric"), "{err}");
    }

    #[test]
    fn percentage_fields_reject_values_above_100_and_query_secrets_are_redacted() {
        assert!(HealthSample::measured(
            1,
            StreamProtocol::Srt,
            10.0,
            1.0,
            100.1,
            1000.0,
            0,
            10.0,
            0,
            0,
            1
        )
        .is_err());
        assert!(HealthSample::measured(
            1,
            StreamProtocol::Srt,
            10.0,
            1.0,
            0.0,
            1000.0,
            0,
            101.0,
            0,
            0,
            1
        )
        .is_err());
        assert!(AbrThresholds::new(100.0, 50.0, 0.0, 0.0, 105.0, 1.0, 0, 0, 0.0, 0.0, 1).is_err());
        assert!(AbrThresholds::new(100.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 120.0, 10.0, 1).is_err());

        for (raw, secret) in [
            (
                "https://ingest.example/whip?stream_key=sk_live_999&mode=low",
                "sk_live_999",
            ),
            (
                "https://ingest.example/whip?access_token=at_topsecret_888",
                "at_topsecret_888",
            ),
            (
                "srt://ingest.example:9000?passphrase=srt_pass_777&latency=120",
                "srt_pass_777",
            ),
            (
                "srt://ingest.example:9000?streamid=#!::r=live/main,p=hidden_pw_555",
                "hidden_pw_555",
            ),
            (
                "rtmp://user:rawpass@ingest.example/live/secretstreamkey",
                "rawpass",
            ),
            (
                "rtmp://user:rawpass@ingest.example/live/secretstreamkey",
                "secretstreamkey",
            ),
        ] {
            let clean = redact_url(raw);
            assert!(
                !clean.contains(secret),
                "secret '{secret}' leaked from '{raw}' -> '{clean}'"
            );
            assert_eq!(redact_url(&clean), clean, "redact_url must be idempotent");
        }
        // Non-secret SRT query parameters are preserved.
        let srt_clean = redact_url(
            "srt://ingest.example:9000?mode=caller&latency=120&pbkeylen=16&passphrase=sec",
        );
        assert!(srt_clean.contains("mode=caller"));
        assert!(srt_clean.contains("latency=120"));
        assert!(srt_clean.contains("pbkeylen=16"));
        assert!(srt_clean.contains("passphrase=[redacted]"));
    }

    #[test]
    fn thresholds_refuse_a_step_up_level_above_its_step_down_level() {
        let error =
            AbrThresholds::new(100.0, 150.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 1).unwrap_err();
        assert!(error.contains("step-up level"), "{error}");
    }

    #[test]
    fn a_state_survives_a_write_and_read_back() {
        let mut state = StreamHealthState::default();
        state
            .watch(
                "primary",
                StreamProtocol::Rtmp,
                "rtmp://ingest.example/live/key",
                Some(vec![500, 1000]),
                None,
            )
            .unwrap();
        state
            .destination_mut("primary")
            .unwrap()
            .observe(10.0, 1.0, 0.0, 1000.0, 0, 0.0, 7)
            .unwrap();
        let text = state.to_text();
        let read = StreamHealthState::from_text(&text).unwrap();
        assert_eq!(read.destinations.len(), 1);
        let destination = read.destination("primary").unwrap();
        assert_eq!(destination.protocol, StreamProtocol::Rtmp);
        assert_eq!(destination.ring.len(), 1);
        assert_eq!(destination.samples_recorded, 1);
    }

    #[test]
    fn protocol_counters_preserve_none_and_local_estimates_never_drive_abr() {
        // 1. All-unavailable ProtocolCounters must be rejected rather than fabricating zeros.
        let empty = ProtocolCounters::default();
        assert!(empty
            .to_sample_with_delivery(1, StreamProtocol::Whip, 1, 512, 100)
            .is_err());

        // 2. Partial counters preserve unavailable metrics as None and carry provenance.
        let partial_counters = ProtocolCounters {
            rtt_ms: Some(12.5),
            jitter_ms: None,
            packet_loss_percent: None,
            bitrate_kbps: Some(2500.0),
            dropped_frames: Some(0),
            send_buffer_percent: None,
            measurement_sources: MetricSources {
                rtt_ms: Some(MetricOrigin::ReceiverMeasured),
                jitter_ms: Some(MetricOrigin::ReceiverMeasured), // must be sanitized to None!
                packet_loss_percent: None,
                bitrate_kbps: Some(MetricOrigin::LocalEstimate),
                dropped_frames: Some(MetricOrigin::LocalEstimate),
                send_buffer_percent: None,
                delivery: Some(MetricOrigin::LocalEstimate),
            },
        };
        let sample = partial_counters
            .to_sample_with_delivery(1, StreamProtocol::Whip, 3, 4096, 100)
            .unwrap();
        assert_eq!(sample.rtt_ms, Some(12.5));
        assert_eq!(sample.jitter_ms, None);
        assert_eq!(sample.packet_loss_percent, None);
        assert_eq!(sample.send_buffer_percent, None);
        assert_eq!(sample.bitrate_kbps, Some(2500.0));
        assert_eq!(
            sample.measurement_sources.rtt_ms,
            Some(MetricOrigin::ReceiverMeasured)
        );
        assert_eq!(
            sample.measurement_sources.jitter_ms, None,
            "provenance for an absent metric must be cleared to None"
        );
        assert_eq!(
            sample.measurement_sources.bitrate_kbps,
            Some(MetricOrigin::LocalEstimate)
        );
        assert_eq!(
            sample.measurement_sources.delivery,
            Some(MetricOrigin::LocalEstimate)
        );

        // JSON round-trip preserves measurement_sources; legacy JSON without it still parses.
        let reparsed = HealthSample::from_json(&sample.to_json()).unwrap();
        assert_eq!(reparsed, sample);
        let mut legacy_json = sample.to_json();
        legacy_json
            .as_object_mut()
            .unwrap()
            .remove("measurement_sources");
        let legacy = HealthSample::from_json(&legacy_json).unwrap();
        assert!(legacy.measurement_sources.is_empty());
        assert_eq!(legacy.rtt_ms, Some(12.5));
        assert_eq!(legacy.jitter_ms, None);

        // 3. Local-estimate proxies for network metrics (RTT, jitter, loss) must NOT
        //    drive ABR step-downs OR confirm step-ups, and must NOT report healthy.
        let thresholds =
            AbrThresholds::new(200.0, 100.0, 50.0, 20.0, 3.0, 1.0, 30, 5, 80.0, 40.0, 2).unwrap();
        let mut monitor = AbrLadderMonitor::new(vec![400, 800, 1500, 3000], thresholds).unwrap();
        let local_proxy_high = HealthSample::with_sources(
            1,
            StreamProtocol::Rtmp,
            Some(500.0),
            Some(120.0),
            Some(25.0),
            Some(3000.0),
            Some(0),
            Some(10.0),
            10,
            10_000,
            MetricSources {
                rtt_ms: Some(MetricOrigin::LocalEstimate),
                jitter_ms: Some(MetricOrigin::LocalEstimate),
                packet_loss_percent: Some(MetricOrigin::LocalEstimate),
                bitrate_kbps: Some(MetricOrigin::LocalEstimate),
                dropped_frames: Some(MetricOrigin::LocalEstimate),
                send_buffer_percent: Some(MetricOrigin::LocalEstimate),
                delivery: Some(MetricOrigin::LocalEstimate),
            },
            10,
        )
        .unwrap();
        let d_proxy = monitor.on_sample(&local_proxy_high);
        assert_eq!(
            d_proxy.action,
            LadderAction::Unchanged,
            "local-proxy network metrics must not trigger ABR step-down: {d_proxy:?}"
        );
        assert_eq!(monitor.rung(), 3);
        let v_proxy = ProtocolVerdict::read(StreamProtocol::Srt, &local_proxy_high);
        assert!(!v_proxy.healthy);
        assert!(v_proxy
            .advisories
            .iter()
            .any(|a| a.contains("local estimate")));

        // 4. Genuine receiver-measured high RTT DOES step down; local-estimate clean RTT
        //    cannot confirm step-up; genuine receiver-measured clean metrics + local
        //    send-window/drop metrics DO step back up.
        let rx_bad = HealthSample::with_sources(
            2,
            StreamProtocol::Srt,
            Some(350.0),
            Some(5.0),
            Some(0.0),
            Some(1500.0),
            Some(0),
            Some(15.0),
            20,
            20_000,
            MetricSources {
                rtt_ms: Some(MetricOrigin::ReceiverMeasured),
                jitter_ms: Some(MetricOrigin::ReceiverMeasured),
                packet_loss_percent: Some(MetricOrigin::ReceiverMeasured),
                bitrate_kbps: Some(MetricOrigin::LocalEstimate),
                dropped_frames: Some(MetricOrigin::LocalEstimate),
                send_buffer_percent: Some(MetricOrigin::LocalEstimate),
                delivery: Some(MetricOrigin::LocalEstimate),
            },
            20,
        )
        .unwrap();
        assert_eq!(monitor.on_sample(&rx_bad).action, LadderAction::SteppedDown);
        assert_eq!(monitor.rung(), 2);

        let local_clean = HealthSample::with_sources(
            3,
            StreamProtocol::Srt,
            Some(10.0),
            Some(1.0),
            Some(0.0),
            Some(1500.0),
            Some(0),
            Some(10.0),
            30,
            30_000,
            MetricSources {
                rtt_ms: Some(MetricOrigin::LocalEstimate),
                jitter_ms: Some(MetricOrigin::ReceiverMeasured),
                packet_loss_percent: Some(MetricOrigin::ReceiverMeasured),
                bitrate_kbps: Some(MetricOrigin::LocalEstimate),
                dropped_frames: Some(MetricOrigin::LocalEstimate),
                send_buffer_percent: Some(MetricOrigin::LocalEstimate),
                delivery: Some(MetricOrigin::LocalEstimate),
            },
            30,
        )
        .unwrap();
        for _ in 0..4 {
            let held = monitor.on_sample(&local_clean);
            assert_eq!(held.action, LadderAction::Unchanged);
            assert!(held.reasons.iter().any(|r| r.contains("local estimate")));
        }
        assert_eq!(monitor.rung(), 2);

        let rx_clean = HealthSample::with_sources(
            4,
            StreamProtocol::Srt,
            Some(10.0),
            Some(1.0),
            Some(0.0),
            Some(1500.0),
            Some(0),
            Some(10.0),
            40,
            40_000,
            MetricSources {
                rtt_ms: Some(MetricOrigin::ReceiverMeasured),
                jitter_ms: Some(MetricOrigin::ReceiverMeasured),
                packet_loss_percent: Some(MetricOrigin::ReceiverMeasured),
                bitrate_kbps: Some(MetricOrigin::LocalEstimate),
                dropped_frames: Some(MetricOrigin::LocalEstimate),
                send_buffer_percent: Some(MetricOrigin::LocalEstimate),
                delivery: Some(MetricOrigin::LocalEstimate),
            },
            40,
        )
        .unwrap();
        assert_eq!(monitor.on_sample(&rx_clean).action, LadderAction::Unchanged);
        assert_eq!(monitor.on_sample(&rx_clean).action, LadderAction::SteppedUp);
        assert_eq!(monitor.rung(), 3);
    }
}
