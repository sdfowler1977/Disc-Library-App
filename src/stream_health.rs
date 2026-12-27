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
// The sample
// ---------------------------------------------------------------------------

/// One telemetry observation of one destination.
///
/// Every field is a wire reading the transport reported, normalised onto one
/// scale so a status report can compare an SRT leg with an RTMP leg. A
/// counter the transport does not report is carried as zero, and a
/// percentage is always whole-percent-free: it is the fraction of packets or
/// frames lost, times one hundred.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HealthSample {
    /// The position of this sample inside its destination's ring, counting
    /// from one. It never repeats inside one destination.
    pub sequence: u64,
    /// The transport that produced the reading.
    pub protocol: StreamProtocol,
    /// The round-trip time to the destination, in milliseconds.
    pub rtt_ms: f64,
    /// The interarrival jitter of the received stream, in milliseconds.
    pub jitter_ms: f64,
    /// The share of packets that did not arrive, in percent.
    pub packet_loss_percent: f64,
    /// The rate the destination is receiving, in kilobits per second.
    pub bitrate_kbps: f64,
    /// The pictures the encoder handed over and the destination did not take.
    pub dropped_frames: u64,
    /// How full the destination's send buffer is, in percent.
    pub send_buffer_percent: f64,
    /// The pictures the destination acknowledged.
    pub frames_sent: u64,
    /// The bytes the destination acknowledged.
    pub bytes_sent: u64,
    /// When the transport took the reading, in milliseconds since the Unix
    /// epoch. The caller supplies it, so a report is reproducible.
    pub recorded_at_ms: u64,
}

impl HealthSample {
    /// A sample carrying the readings a transport reported.
    pub fn new(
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
        for (label, value) in [
            ("the round-trip time", rtt_ms),
            ("the jitter", jitter_ms),
            ("the packet loss", packet_loss_percent),
            ("the delivered bitrate", bitrate_kbps),
            ("the send-buffer depth", send_buffer_percent),
        ] {
            if !value.is_finite() {
                return Err(format!("{label} must be a finite number"));
            }
            if value < 0.0 {
                return Err(format!("{label} must not be negative"));
            }
        }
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
            recorded_at_ms,
        })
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
        Ok(Self {
            sequence,
            protocol,
            rtt_ms: read_f64(object, "rtt_ms")?,
            jitter_ms: read_f64(object, "jitter_ms")?,
            packet_loss_percent: read_f64(object, "packet_loss_percent")?,
            bitrate_kbps: read_f64(object, "bitrate_kbps")?,
            dropped_frames: read_u64(object, "dropped_frames")?,
            send_buffer_percent: read_f64(object, "send_buffer_percent")?,
            frames_sent: read_u64(object, "frames_sent")?,
            bytes_sent: read_u64(object, "bytes_sent")?,
            recorded_at_ms: read_u64(object, "recorded_at_ms")?,
        })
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
/// Every transport reports the same five quantities under its own name: SRT
/// calls the round-trip time `pktRecvAge`, RTMP carries it in the handshake
/// and ping round trip, and WHIP reads it from the ICE checks and the RTCP
/// receiver reports. This type is the normalised form; the protocol
/// specific names stay on the wire.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct ProtocolCounters {
    /// The round-trip time to the destination, in milliseconds.
    pub rtt_ms: f64,
    /// The interarrival jitter, in milliseconds.
    pub jitter_ms: f64,
    /// The share of packets that did not arrive, in percent.
    pub packet_loss_percent: f64,
    /// The rate the destination is receiving, in kilobits per second.
    pub bitrate_kbps: f64,
    /// The pictures the destination did not take.
    pub dropped_frames: u64,
    /// How full the send buffer is, in percent.
    pub send_buffer_percent: f64,
}

impl ProtocolCounters {
    /// The counters as one sample of `sequence` taken at `recorded_at_ms`.
    pub fn to_sample(&self, sequence: u64, protocol: StreamProtocol, recorded_at_ms: u64) -> R<HealthSample> {
        HealthSample::new(
            sequence,
            protocol,
            self.rtt_ms,
            self.jitter_ms,
            self.packet_loss_percent,
            self.bitrate_kbps,
            self.dropped_frames,
            self.send_buffer_percent,
            0,
            0,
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

        match protocol {
            StreamProtocol::Srt => {
                if sample.rtt_ms >= DEFAULT_RTT_STEP_DOWN_MS {
                    note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "SRT round-trip time is {:.1} ms, at or above the {:.1} ms the \
                             retransmission budget is sized for; raise the latency target or \
                             lower the ladder",
                            sample.rtt_ms, DEFAULT_RTT_STEP_DOWN_MS
                        ),
                    );
                }
                if sample.jitter_ms >= DEFAULT_JITTER_STEP_DOWN_MS {
                    note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "SRT jitter is {:.1} ms, at or above the {:.1} ms the receiver \
                             buffer absorbs; raise the receive buffer before raising the ladder",
                            sample.jitter_ms, DEFAULT_JITTER_STEP_DOWN_MS
                        ),
                    );
                }
                if sample.packet_loss_percent >= DEFAULT_PACKET_LOSS_STEP_DOWN_PERCENT {
                    note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "SRT lost {:.2}% of packets, at or above the {:.2}% the \
                             retransmission carries; the loss is now arriving late, not lost",
                            sample.packet_loss_percent, DEFAULT_PACKET_LOSS_STEP_DOWN_PERCENT
                        ),
                    );
                }
                if sample.send_buffer_percent >= DEFAULT_SEND_BUFFER_STEP_DOWN_PERCENT {
                    note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "the SRT send buffer is {:.1}% full, at or above the {:.1}% it \
                             drains at; the sender is outrunning the path",
                            sample.send_buffer_percent, DEFAULT_SEND_BUFFER_STEP_DOWN_PERCENT
                        ),
                    );
                }
            }
            StreamProtocol::Rtmp | StreamProtocol::Rtmps => {
                if sample.dropped_frames >= DEFAULT_DROPPED_FRAMES_STEP_DOWN {
                    note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "{} dropped {} pictures, at or above the {} the destination takes; \
                             TCP already retransmits, so this is the encoder or the ingest \
                             falling behind, not the network",
                            protocol.label(),
                            sample.dropped_frames,
                            DEFAULT_DROPPED_FRAMES_STEP_DOWN
                        ),
                    );
                }
                if sample.bitrate_kbps > 0.0
                    && sample.bitrate_kbps < DEFAULT_LADDER_RUNGS[0] as f64
                {
                    note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "{} is receiving {:.1} kbps, below the lowest rung of the ladder; \
                             the destination is not taking the program at any configured rate",
                            protocol.label(),
                            sample.bitrate_kbps
                        ),
                    );
                }
                if sample.send_buffer_percent >= DEFAULT_SEND_BUFFER_STEP_DOWN_PERCENT {
                    note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "the {} send buffer is {:.1}% full, at or above the {:.1}% it \
                             drains at; the chunk stream is backed up",
                            protocol.label(),
                            sample.send_buffer_percent,
                            DEFAULT_SEND_BUFFER_STEP_DOWN_PERCENT
                        ),
                    );
                }
            }
            StreamProtocol::Whip => {
                if sample.rtt_ms >= DEFAULT_RTT_STEP_DOWN_MS {
                    note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "WHIP round-trip time is {:.1} ms, at or above the {:.1} ms the \
                             ICE checks are sized for; the session path is slow",
                            sample.rtt_ms, DEFAULT_RTT_STEP_DOWN_MS
                        ),
                    );
                }
                if sample.jitter_ms >= DEFAULT_JITTER_STEP_DOWN_MS {
                    note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "WHIP jitter is {:.1} ms, at or above the {:.1} ms the de-jitter \
                             buffer absorbs; the receiver reports are arriving unevenly",
                            sample.jitter_ms, DEFAULT_JITTER_STEP_DOWN_MS
                        ),
                    );
                }
                if sample.packet_loss_percent >= DEFAULT_PACKET_LOSS_STEP_DOWN_PERCENT {
                    note(
                        &mut advisories,
                        &mut healthy,
                        format!(
                            "WHIP lost {:.2}% of packets per the receiver reports, at or above \
                             the {:.2}% the session recovers; check the DTLS path and the \
                             media route",
                            sample.packet_loss_percent, DEFAULT_PACKET_LOSS_STEP_DOWN_PERCENT
                        ),
                    );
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
        for (label, step_down, step_up) in [
            (
                "the round-trip time",
                self.rtt_step_down_ms,
                self.rtt_step_up_ms,
            ),
            ("the jitter", self.jitter_step_down_ms, self.jitter_step_up_ms),
            (
                "the packet loss",
                self.packet_loss_step_down_percent,
                self.packet_loss_step_up_percent,
            ),
            (
                "the send-buffer depth",
                self.send_buffer_step_down_percent,
                self.send_buffer_step_up_percent,
            ),
        ] {
            if !step_down.is_finite() || !step_up.is_finite() {
                return Err(format!("{label} levels must be finite numbers"));
            }
            if step_down < 0.0 || step_up < 0.0 {
                return Err(format!("{label} levels must not be negative"));
            }
            if step_up > step_down {
                return Err(format!(
                    "the {label} step-up level must sit at or below its step-down level"
                ));
            }
        }
        if self.dropped_frames_step_up > self.dropped_frames_step_down {
            return Err(
                "the dropped-frame step-up level must sit at or below its step-down level"
                    .into(),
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
    pub fn breached_step_down(&self, sample: &HealthSample) -> Vec<String> {
        let mut breached = Vec::new();
        if self.rtt_step_down_ms > 0.0 && sample.rtt_ms >= self.rtt_step_down_ms {
            breached.push(format!(
                "round-trip time {:.1} ms is at or above {:.1} ms",
                sample.rtt_ms, self.rtt_step_down_ms
            ));
        }
        if self.jitter_step_down_ms > 0.0 && sample.jitter_ms >= self.jitter_step_down_ms {
            breached.push(format!(
                "jitter {:.1} ms is at or above {:.1} ms",
                sample.jitter_ms, self.jitter_step_down_ms
            ));
        }
        if self.packet_loss_step_down_percent > 0.0
            && sample.packet_loss_percent >= self.packet_loss_step_down_percent
        {
            breached.push(format!(
                "packet loss {:.2}% is at or above {:.2}%",
                sample.packet_loss_percent, self.packet_loss_step_down_percent
            ));
        }
        if self.dropped_frames_step_down > 0
            && sample.dropped_frames >= self.dropped_frames_step_down
        {
            breached.push(format!(
                "dropped frames {} is at or above {}",
                sample.dropped_frames, self.dropped_frames_step_down
            ));
        }
        if self.send_buffer_step_down_percent > 0.0
            && sample.send_buffer_percent >= self.send_buffer_step_down_percent
        {
            breached.push(format!(
                "send buffer {:.1}% is at or above {:.1}%",
                sample.send_buffer_percent, self.send_buffer_step_down_percent
            ));
        }
        breached
    }

    /// Whether a step up is held back by any step-up level.
    pub fn holds_step_up(&self, sample: &HealthSample) -> Option<String> {
        if self.rtt_step_up_ms > 0.0 && sample.rtt_ms > self.rtt_step_up_ms {
            return Some(format!(
                "round-trip time {:.1} ms is above the {:.1} ms a step up needs",
                sample.rtt_ms, self.rtt_step_up_ms
            ));
        }
        if self.jitter_step_up_ms > 0.0 && sample.jitter_ms > self.jitter_step_up_ms {
            return Some(format!(
                "jitter {:.1} ms is above the {:.1} ms a step up needs",
                sample.jitter_ms, self.jitter_step_up_ms
            ));
        }
        if self.packet_loss_step_up_percent > 0.0
            && sample.packet_loss_percent > self.packet_loss_step_up_percent
        {
            return Some(format!(
                "packet loss {:.2}% is above the {:.2}% a step up needs",
                sample.packet_loss_percent, self.packet_loss_step_up_percent
            ));
        }
        if self.dropped_frames_step_up > 0
            && sample.dropped_frames > self.dropped_frames_step_up
        {
            return Some(format!(
                "dropped frames {} is above the {} a step up needs",
                sample.dropped_frames, self.dropped_frames_step_up
            ));
        }
        if self.send_buffer_step_up_percent > 0.0
            && sample.send_buffer_percent > self.send_buffer_step_up_percent
        {
            return Some(format!(
                "send buffer {:.1}% is above the {:.1}% a step up needs",
                sample.send_buffer_percent, self.send_buffer_step_up_percent
            ));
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

/// The adaptive bitrate ladder of one destination.
///
/// The monitor owns the ladder and the levels the ladder moves against. It
/// reads one sample at a time: a breached step-down level moves the rate down
/// at once, because a live program cannot wait for a second bad reading, and
/// a clean reading only moves the rate up once
/// [`AbrThresholds::stable_samples_before_step_up`] of them have arrived in
/// a row.
#[derive(Clone, Debug)]
pub struct AbrLadderMonitor {
    ladder: BitrateLadder,
    thresholds: AbrThresholds,
    current: usize,
    stable_samples: u32,
    decisions: Vec<AbrDecision>,
    step_downs: u64,
    step_ups: u64,
}

impl AbrLadderMonitor {
    /// A monitor over `rungs`, starting at the top rung.
    pub fn new(rungs: Vec<u32>, thresholds: AbrThresholds) -> R<Self> {
        let ladder = BitrateLadder::new(rungs)?;
        let current = ladder.len() - 1;
        Ok(Self {
            ladder,
            thresholds,
            current,
            stable_samples: 0,
            decisions: Vec::new(),
            step_downs: 0,
            step_ups: 0,
        })
    }

    /// The ladder the monitor moves.
    pub fn ladder(&self) -> &BitrateLadder {
        &self.ladder
    }

    /// The levels the ladder moves against.
    pub fn thresholds(&self) -> &AbrThresholds {
        &self.thresholds
    }

    /// The rung the ladder holds.
    pub fn rung(&self) -> usize {
        self.current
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

    /// Every decision the monitor recorded, oldest first.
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

        let mut action = LadderAction::Unchanged;
        if !reasons.is_empty() {
            self.stable_samples = 0;
            let step = self.thresholds.stable_samples_before_step_up.max(1);
            let _ = step;
            let next = self.current.saturating_sub(1);
            if next != self.current {
                self.current = next;
                action = LadderAction::SteppedDown;
                self.step_downs += 1;
            }
        } else if let Some(held) = self.thresholds.holds_step_up(sample) {
            // The reading is clean enough not to step down but not clean
            // enough to step up: the ladder holds and the run starts over.
            self.stable_samples = 0;
            reasons.push(held);
        } else {
            self.stable_samples += 1;
            if self.stable_samples
                >= self.thresholds.stable_samples_before_step_up.max(1)
            {
                let next = (self.current + 1).min(self.ladder.len() - 1);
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
        self.decisions.push(decision.clone());
        decision
    }

    /// Replay every sample the ring holds, oldest first, and report the
    /// decisions the ladder took. This is the reading an operator gets from
    /// the `evaluate` action: it does not change what the ladder holds
    /// beyond the replay itself, and the replay is what the ladder does.
    pub fn evaluate_window(&mut self, samples: &[&HealthSample]) -> Vec<AbrDecision> {
        let mut decisions = Vec::new();
        for sample in samples {
            decisions.push(self.on_sample(sample));
        }
        decisions
    }

    /// Drop every decision the monitor recorded and reset the run counters.
    /// The rung the ladder holds is kept, because an operator who clears a
    /// report still wants the rate the program is delivering at.
    pub fn reset(&mut self) {
        self.decisions.clear();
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
        let name = name.trim();
        if name.is_empty() {
            return Err("the destination must have a name".into());
        }
        if name.chars().any(char::is_control) {
            return Err("the destination name must not carry control characters".into());
        }
        let monitor = AbrLadderMonitor::new(rungs, thresholds)?;
        Ok(Self {
            name: name.to_owned(),
            protocol,
            url: url.trim().to_owned(),
            ring: TelemetryRing::new(ring_capacity),
            monitor,
            thresholds,
            samples_recorded: 0,
            next_sequence: 1,
        })
    }

    /// Record one reading for this destination and move its ladder.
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
        self.next_sequence += 1;
        let sample = HealthSample::new(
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
        let decision = self.monitor.on_sample(&sample);
        self.ring.push(sample);
        self.samples_recorded += 1;
        Ok((sample, decision))
    }

    /// The verdict the destination's newest reading carries.
    pub fn verdict(&self) -> Option<ProtocolVerdict> {
        self.ring.latest().map(|sample| {
            ProtocolVerdict::read(
                self.protocol,
                sample,
            )
        })
    }
}

// ---------------------------------------------------------------------------
// The persisted state
// ---------------------------------------------------------------------------

/// The health record of every destination, as it is persisted.
///
/// The document carries no stream key: a destination keeps its ingest URL,
/// and the key is read from the secrets the streaming outputs own.
#[derive(Clone, Debug)]
pub struct StreamHealthState {
    /// The version of the document format.
    pub version: u32,
    /// The ring capacity every new destination starts with.
    pub ring_capacity: usize,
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
                        "samples_recorded": destination.samples_recorded,
                        "next_sequence": destination.next_sequence,
                        "rung": destination.monitor.rung(),
                        "rungs": destination.monitor.ladder().rungs(),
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
            &["version", "ring_capacity", "thresholds", "destinations"],
        )?;
        let version = read_u32(object, "version")?;
        if version != 1 {
            return Err(format!("the stream health state carries version {version}, expected 1"));
        }
        let ring_capacity = read_usize(object, "ring_capacity")?;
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
                    "samples_recorded",
                    "next_sequence",
                    "rung",
                    "rungs",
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
        let value: Value =
            serde_json::from_str(text).map_err(|error| format!("the state is not valid JSON: {error}"))?;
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
        let rungs = rungs.unwrap_or_else(|| DEFAULT_LADDER_RUNGS.to_vec());
        let thresholds = thresholds.unwrap_or_else(|| self.thresholds);
        if let Some(existing) = self.destinations.get(name) {
            if existing.protocol != protocol {
                return Err(format!(
                    "the destination '{name}' is already watched over {}, not {}",
                    existing.protocol.id(),
                    protocol.id()
                ));
            }
            return Ok(());
        }
        let destination = DestinationHealth::new(
            name,
            protocol,
            url,
            self.ring_capacity,
            rungs,
            thresholds,
        )?;
        self.destinations.insert(name.trim().to_owned(), destination);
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
    let rungs: R<Vec<u32>> = entry
        .get("rungs")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("the destination '{name}' must carry its rungs"))?
        .iter()
        .map(|rung| {
            let number = rung.as_u64().ok_or_else(|| {
                format!("the destination '{name}' carries a rung that is not a whole number")
            })?;
            u32::try_from(number).map_err(|_| {
                format!("the destination '{name}' carries a rung that does not fit")
            })
        })
        .collect();
    let rungs = rungs?;
    let thresholds = AbrThresholds::from_json(
        entry
            .get("thresholds")
            .ok_or_else(|| format!("the destination '{name}' must carry its thresholds"))?,
    )?;
    let mut destination = DestinationHealth::new(name, protocol, &url, capacity, rungs, thresholds)?;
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
        let action = decision_value
            .get("action")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("the destination '{name}' carries a decision without an action"))?;
        destination.monitor.decisions.push(AbrDecision {
            sequence: read_u64(decision_value.as_object().unwrap(), "sequence")?,
            action: LadderAction::parse(action)?,
            rung_before: read_usize(decision_value.as_object().unwrap(), "rung_before")?,
            rung_after: read_usize(decision_value.as_object().unwrap(), "rung_after")?,
            kbps_before: read_u32(decision_value.as_object().unwrap(), "kbps_before")?,
            kbps_after: read_u32(decision_value.as_object().unwrap(), "kbps_after")?,
            reasons: decision_value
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
    Ok(destination)
}

/// Strip the credential an ingest URL carries, so a report keeps the host
/// and the path an operator reads but never the key.
///
/// An ingest URL hides its secret in three places: the userinfo before the
/// host, a query parameter named for the key, and the last segment of the
/// path, which is where an RTMP or SRT ingest keeps its stream key and where
/// a WHIP endpoint keeps its token. A segment that reads as a plain endpoint
/// name is kept, because an operator needs to see which endpoint a
/// destination publishes to.
fn redact_url(url: &str) -> String {
    const ENDPOINT_WORDS: [&str; 8] = [
        "whip", "whep", "ingest", "live", "stream", "publish", "play", "srt",
    ];
    let (scheme, rest) = match url.split_once("://") {
        Some((scheme, rest)) => (Some(scheme), rest),
        None => (None, url),
    };
    let (authority, path) = match rest.split_once('/') {
        Some((authority, path)) => (authority, Some(path)),
        None => (rest, None),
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

    // The query, keeping the names an operator reads and replacing the
    // values that carry a secret.
    let (path, query) = match path {
        Some(path) => match path.split_once('?') {
            Some((path, query)) => (Some(path.to_owned()), Some(query.to_owned())),
            None => (Some(path.to_owned()), None),
        },
        None => (None, None),
    };
    if let Some(path) = &path {
        let segments: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
        let mut kept: Vec<&str> = segments.to_vec();
        if let Some(last) = segments.last() {
            let looks_like_a_key = last.len() >= 6
                && last.chars().any(|c| c.is_ascii_digit())
                && !ENDPOINT_WORDS.contains(&last.to_ascii_lowercase().as_str());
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
                Some((name, _))
                    if ["key", "token", "sig", "password", "passwd", "secret"]
                        .contains(&name.to_ascii_lowercase().as_str()) =>
                {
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
            "ring_capacity",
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
            "recorded_at_ms",
        ],
        "ladder" => &["action", "destination", "rungs", "rungs_per_step"],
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
            .ok_or_else(|| {
                "the destination must be non-empty text".to_owned()
            })?;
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
    Ok(())
}

/// Run one stream health operation against `state`.
pub fn operation_with_state(request: &Value, state: &mut StreamHealthState) -> R<OperationOutput> {
    let object = request
        .as_object()
        .ok_or_else(|| "the stream health request must be a JSON object".to_owned())?;
    reject_unknown_keys(
        object,
        "stream health request",
        &[
            "action",
            "destination",
            "protocol",
            "url",
            "rungs",
            "rungs_per_step",
            "ring_capacity",
            "yolo",
            "window",
            "thresholds",
            "rtt_ms",
            "jitter_ms",
            "packet_loss_percent",
            "bitrate_kbps",
            "dropped_frames",
            "send_buffer_percent",
            "frames_sent",
            "bytes_sent",
            "recorded_at_ms",
        ],
    )?;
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

    // The uncapped reading is an operator choice, never a ceiling.
    let yolo = object.get("yolo").and_then(Value::as_bool).unwrap_or(false);
    if let Some(capacity) = object.get("ring_capacity") {
        let requested = read_usize_value(capacity, "ring_capacity")?;
        state.ring_capacity = if yolo { 0 } else { requested };
    } else if yolo {
        state.ring_capacity = 0;
    }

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
            state.watch(&destination_name, protocol, &url, rungs, None)?;
            let destination = require_destination(state, &destination_name)?;
            let response = json!({
                "action": "watch",
                "destination": destination.name,
                "protocol": protocol.id(),
                "url": redact_url(&destination.url),
                "rungs": destination.monitor.ladder().rungs(),
                "ring_capacity": destination.ring.capacity(),
            });
            return Ok(OperationOutput {
                response,
                state: state.clone(),
            });
        }
        "unwatch" => {
            state.unwatch(&destination_name)?;
            let response = json!({
                "action": "unwatch",
                "destination": destination_name,
                "destination_count": state.destinations.len(),
            });
            return Ok(OperationOutput {
                response,
                state: state.clone(),
            });
        }
        "sample" => {
            let destination = require_destination_mut(state, &destination_name)?;
            let protocol = destination.protocol;
            let sample = HealthSample::new(
                destination.next_sequence,
                protocol,
                read_f64_or(object, "rtt_ms", 0.0)?,
                read_f64_or(object, "jitter_ms", 0.0)?,
                read_f64_or(object, "packet_loss_percent", 0.0)?,
                read_f64_or(object, "bitrate_kbps", 0.0)?,
                read_u64_or(object, "dropped_frames", 0)?,
                read_f64_or(object, "send_buffer_percent", 0.0)?,
                read_u64_or(object, "frames_sent", 0)?,
                read_u64_or(object, "bytes_sent", 0)?,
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
            });
            Ok(OperationOutput {
                response,
                state: state.clone(),
            })
        }
        "ladder" => {
            let rungs = read_rungs(object)?;
            let destination = require_destination_mut(state, &destination_name)?;
            destination.monitor.set_rungs(rungs)?;
            let response = json!({
                "action": "ladder",
                "destination": destination.name,
                "rungs": destination.monitor.ladder().rungs(),
                "rung": destination.monitor.rung(),
                "kbps": destination.monitor.kbps(),
            });
            Ok(OperationOutput {
                response,
                state: state.clone(),
            })
        }
        "thresholds" => {
            let thresholds = match object.get("thresholds") {
                Some(value) => AbrThresholds::from_json(value)?,
                None => AbrThresholds::default(),
            };
            let destination = require_destination_mut(state, &destination_name)?;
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
            let destination = require_destination_mut(state, &destination_name)?;
            let count = read_usize_or(object, "window", destination.ring.len())?;
            let samples = destination.ring.window(read_window(count, destination.ring.len()));
            let decisions = destination.monitor.evaluate_window(&samples);
            let decision_values: Vec<Value> = decisions.iter().map(AbrDecision::to_json).collect();
            let response = json!({
                "action": "evaluate",
                "destination": destination.name,
                "samples_read": samples.len(),
                "decisions": decision_values,
                "rung": destination.monitor.rung(),
                "rungs": destination.monitor.ladder().rungs(),
                "kbps": destination.monitor.kbps(),
                "step_downs": destination.monitor.step_downs(),
                "step_ups": destination.monitor.step_ups(),
            });
            Ok(OperationOutput {
                response,
                state: state.clone(),
            })
        }
        "window" => {
            let destination = require_destination(state, &destination_name)?;
            let count = read_usize_or(object, "window", destination.ring.len())?;
            let samples = destination.ring.window(read_window(count, destination.ring.len()));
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
                "rung": destination.monitor.rung(),
                "rungs": destination.monitor.ladder().rungs(),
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
        };
        protocols
            .entry(wire)
            .or_default()
            .push(json!({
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

fn require_destination<'a>(
    state: &'a StreamHealthState,
    name: &str,
) -> R<&'a DestinationHealth> {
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

/// Read the ladder rungs a request carries. A request without them keeps the
/// rungs the destination already holds.
fn read_rungs(object: &Map<String, Value>) -> R<Vec<u32>> {
    let Some(value) = object.get("rungs") else {
        return Err("the ladder request must carry its rungs".into());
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
        other => {
            return Err(format!(
                "'{key}' must be a number, got {}",
                other
            ))
        }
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

fn read_f64_or(object: &Map<String, Value>, key: &str, fallback: f64) -> R<f64> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(value) => {
            let number = match value {
                Value::Number(number) => number.as_f64().unwrap_or(f64::NAN),
                _ => f64::NAN,
            };
            if !number.is_finite() {
                return Err(format!("'{key}' must be a finite number"));
            }
            Ok(number)
        }
    }
}

fn read_usize_or(object: &Map<String, Value>, key: &str, fallback: usize) -> R<usize> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(value) => {
            let number = value.as_u64().ok_or_else(|| format!("'{key}' must be a whole number"))?;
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
                HealthSample::new(sequence, StreamProtocol::Srt, 10.0, 1.0, 0.0, 1000.0, 0, 0.0, 0, 0, sequence)
                    .unwrap(),
            );
        }
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.latest().unwrap().sequence, 5);
        let held: Vec<u64> = ring.samples().iter().map(|sample| sample.sequence).collect();
        assert_eq!(held, vec![4, 5]);

        let mut uncapped = TelemetryRing::new(0);
        for sequence in 1..=5 {
            uncapped.push(
                HealthSample::new(sequence, StreamProtocol::Srt, 10.0, 1.0, 0.0, 1000.0, 0, 0.0, 0, 0, sequence)
                    .unwrap(),
            );
        }
        assert!(uncapped.is_uncapped());
        assert_eq!(uncapped.len(), 5);
    }

    #[test]
    fn a_ladder_steps_down_at_once_and_steps_up_only_after_a_clean_run() {
        let thresholds = AbrThresholds::new(
            100.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 3,
        )
        .unwrap();
        let mut monitor = AbrLadderMonitor::new(vec![1000, 2000, 3000], thresholds).unwrap();
        assert_eq!(monitor.rung(), 2);
        assert_eq!(monitor.kbps(), 3000);

        let bad = HealthSample::new(1, StreamProtocol::Srt, 150.0, 0.0, 0.0, 1000.0, 0, 0.0, 0, 0, 1).unwrap();
        let decision = monitor.on_sample(&bad);
        assert_eq!(decision.action, LadderAction::SteppedDown);
        assert_eq!(monitor.rung(), 1);
        assert_eq!(decision.reasons.len(), 1);

        let clean = HealthSample::new(2, StreamProtocol::Srt, 10.0, 0.0, 0.0, 1000.0, 0, 0.0, 0, 0, 2).unwrap();
        assert_eq!(monitor.on_sample(&clean).action, LadderAction::Unchanged);
        assert_eq!(monitor.on_sample(&clean).action, LadderAction::Unchanged);
        assert_eq!(monitor.rung(), 1);
        let decision = monitor.on_sample(&clean);
        assert_eq!(decision.action, LadderAction::SteppedUp);
        assert_eq!(monitor.rung(), 2);
    }

    #[test]
    fn thresholds_refuse_a_step_up_level_above_its_step_down_level() {
        let error = AbrThresholds::new(100.0, 150.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 1)
            .unwrap_err();
        assert!(error.contains("step-up level"), "{error}");
    }

    #[test]
    fn a_state_survives_a_write_and_read_back() {
        let mut state = StreamHealthState::default();
        state.watch(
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
}