//! The simulcast failover engine for the streaming outputs.
//!
//! One program fans out to several destinations at once. A destination may
//! carry a **backup endpoint** — another server for the same program — and
//! this engine decides when the stream moves onto that backup and when it
//! returns to the primary. Every decision is pure: the fan-out hands the
//! engine what it observed (the primary endpoint accepted the connection or
//! it refused it) and the engine hands back the endpoint to publish through,
//! the updated record, and an event when the stream moved. The local
//! recording and every other destination keep running while one destination
//! fails over; nothing here stops the program.
//!
//! The engine also plans **encoder sharing**: destinations that ask for the
//! same picture — same size, frame rate, codec, bitrate and keyframe spacing
//! — can share one encoder instance, so a fan-out to several destinations
//! costs one encode per distinct picture rather than one per destination.
//! That keeps the CPU lean in Standard mode, where the ceiling is a
//! behaviour profile and never a quality change.
//!
//! Nothing here performs I/O: the transport lives in the runtime that calls
//! these functions, exactly as [`crate::streaming_outputs`] separates the
//! fan-out policy from the network.

use serde_json::{json, Value};

/// The error shape every function in this module returns.
pub type R<T> = Result<T, String>;

/// The endpoints a destination can publish through.
pub const FAILOVER_ENDPOINTS: [&str; 2] = ["primary", "backup"];

/// The commands the failover action understands.
pub const FAILOVER_COMMANDS: [&str; 3] = ["promote", "failback", "status"];

/// The failback policies a destination can hold.
pub const FAILBACK_POLICIES: [&str; 2] = ["auto", "manual"];

/// How many consecutive primary refusals promote the backup by default.
pub const DEFAULT_PROMOTE_AFTER_FAILURES: u32 = 1;

/// How long a destination must hold the backup before an automatic failback
/// is allowed, in milliseconds.
pub const DEFAULT_FAILOVER_HOLD_MS: u64 = 5_000;

/// The largest consecutive-failure count a policy may ask for.
pub const MAX_PROMOTE_AFTER_FAILURES: u32 = 64;

/// The largest hold an automatic failback may wait out, in milliseconds.
pub const MAX_FAILOVER_HOLD_MS: u64 = 3_600_000;

/// The endpoint a destination publishes through right now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailoverEndpoint {
    /// The destination's own url and key.
    Primary,
    /// The backup url and key the destination carries.
    Backup,
}

impl FailoverEndpoint {
    /// The wire name of the endpoint.
    pub fn id(self) -> &'static str {
        match self {
            FailoverEndpoint::Primary => "primary",
            FailoverEndpoint::Backup => "backup",
        }
    }

    /// The endpoint as a sentence reads it.
    pub fn label(self) -> &'static str {
        match self {
            FailoverEndpoint::Primary => "primary endpoint",
            FailoverEndpoint::Backup => "backup endpoint",
        }
    }

    /// Parse a wire name.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "primary" => Some(FailoverEndpoint::Primary),
            "backup" => Some(FailoverEndpoint::Backup),
            _ => None,
        }
    }
}

/// Whether a destination returns to its primary endpoint on its own once the
/// primary is healthy again, or only when the operator asks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FailbackPolicy {
    /// Return to the primary as soon as it is healthy and the hold has
    /// elapsed.
    #[default]
    Auto,
    /// Stay on the backup until the operator commands the failback.
    Manual,
}

impl FailbackPolicy {
    /// The wire name of the policy.
    pub fn id(self) -> &'static str {
        match self {
            FailbackPolicy::Auto => "auto",
            FailbackPolicy::Manual => "manual",
        }
    }

    /// Parse a wire name.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "auto" => Some(FailbackPolicy::Auto),
            "manual" => Some(FailbackPolicy::Manual),
            _ => None,
        }
    }
}

/// How a destination fails over. Held per destination and persisted with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailoverPolicy {
    /// How many consecutive primary refusals promote the backup.
    pub promote_after_failures: u32,
    /// Whether the destination returns to the primary on its own.
    pub failback: FailbackPolicy,
    /// How long the backup must hold before an automatic failback is allowed.
    pub hold_ms: u64,
}

impl Default for FailoverPolicy {
    fn default() -> Self {
        Self {
            promote_after_failures: DEFAULT_PROMOTE_AFTER_FAILURES,
            failback: FailbackPolicy::Auto,
            hold_ms: DEFAULT_FAILOVER_HOLD_MS,
        }
    }
}

impl FailoverPolicy {
    /// Refuse a policy the engine cannot hold.
    pub fn validate(&self) -> R<()> {
        if self.promote_after_failures == 0 || self.promote_after_failures > MAX_PROMOTE_AFTER_FAILURES
        {
            return Err(format!(
                "the failover policy needs promote_after_failures between 1 and {MAX_PROMOTE_AFTER_FAILURES}"
            ));
        }
        if self.hold_ms > MAX_FAILOVER_HOLD_MS {
            return Err(format!(
                "the failover policy hold_ms must not exceed {MAX_FAILOVER_HOLD_MS}"
            ));
        }
        Ok(())
    }

    /// Read a policy from a request or persisted document. Every key is
    /// optional; a missing key keeps the default.
    pub fn from_value(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("the failover policy must be given as an object")?;
        let mut unknown: Vec<&str> = object
            .keys()
            .map(String::as_str)
            .filter(|key| {
                !["promote_after_failures", "failback", "hold_ms"].contains(key)
            })
            .collect();
        if !unknown.is_empty() {
            unknown.sort_unstable();
            return Err(format!(
                "the failover policy does not know the field(s) {}",
                unknown
                    .iter()
                    .map(|field| format!("'{field}'"))
                    .collect::<Vec<String>>()
                    .join(", ")
            ));
        }
        let mut policy = FailoverPolicy::default();
        if let Some(promote) = object.get("promote_after_failures") {
            let number = promote
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or("promote_after_failures must be a non-negative 32-bit whole number")?;
            if number == 0 || number > MAX_PROMOTE_AFTER_FAILURES {
                return Err(format!(
                    "promote_after_failures must be between 1 and {MAX_PROMOTE_AFTER_FAILURES}"
                ));
            }
            policy.promote_after_failures = number;
        }
        if let Some(failback) = object.get("failback") {
            let text = failback
                .as_str()
                .ok_or("the failback policy must be 'auto' or 'manual'")?;
            policy.failback = FailbackPolicy::parse(text)
                .ok_or_else(|| format!("the failback policy '{text}' is not known"))?;
        }
        if let Some(hold) = object.get("hold_ms") {
            let number = hold
                .as_u64()
                .ok_or("hold_ms must be a non-negative whole number")?;
            if number > MAX_FAILOVER_HOLD_MS {
                return Err(format!("hold_ms must not exceed {MAX_FAILOVER_HOLD_MS}"));
            }
            policy.hold_ms = number;
        }
        policy.validate()?;
        Ok(policy)
    }

    /// The policy as a persisted or response value.
    pub fn to_value(&self) -> Value {
        json!({
            "promote_after_failures": self.promote_after_failures,
            "failback": self.failback.id(),
            "hold_ms": self.hold_ms,
        })
    }
}

/// Where a destination stands in its failover, persisted with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailoverRecord {
    /// The endpoint the destination publishes through.
    pub active: FailoverEndpoint,
    /// How many primary refusals have come in a row.
    pub primary_failures: u32,
    /// How many times the stream moved onto the backup.
    pub failovers: u64,
    /// How many times the stream returned to the primary.
    pub failbacks: u64,
    /// The last reason the engine gave for where it stands.
    pub last_reason: String,
    /// When the destination last moved, in Unix milliseconds.
    pub switched_at_ms: u64,
}

impl Default for FailoverRecord {
    fn default() -> Self {
        Self {
            active: FailoverEndpoint::Primary,
            primary_failures: 0,
            failovers: 0,
            failbacks: 0,
            last_reason: String::new(),
            switched_at_ms: 0,
        }
    }
}

impl FailoverRecord {
    /// Read a record from a persisted document. Every key is optional; a
    /// missing key keeps the default, so a document saved before failover
    /// existed still loads.
    pub fn from_value(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("the failover record must be given as an object")?;
        let mut unknown: Vec<&str> = object
            .keys()
            .map(String::as_str)
            .filter(|key| {
                ![
                    "active",
                    "primary_failures",
                    "failovers",
                    "failbacks",
                    "last_reason",
                    "switched_at_ms",
                ]
                .contains(key)
            })
            .collect();
        if !unknown.is_empty() {
            unknown.sort_unstable();
            return Err(format!(
                "the failover record does not know the field(s) {}",
                unknown
                    .iter()
                    .map(|field| format!("'{field}'"))
                    .collect::<Vec<String>>()
                    .join(", ")
            ));
        }
        let mut record = FailoverRecord::default();
        if let Some(active) = object.get("active") {
            let text = active
                .as_str()
                .ok_or("the failover endpoint must be 'primary' or 'backup'")?;
            record.active = FailoverEndpoint::parse(text)
                .ok_or_else(|| format!("the failover endpoint '{text}' is not known"))?;
        }
        if let Some(failures) = object.get("primary_failures") {
            record.primary_failures = failures
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or("primary_failures must be a non-negative 32-bit whole number")?;
        }
        if let Some(failovers) = object.get("failovers") {
            record.failovers = failovers
                .as_u64()
                .ok_or("the failover count must be a non-negative whole number")?;
        }
        if let Some(failbacks) = object.get("failbacks") {
            record.failbacks = failbacks
                .as_u64()
                .ok_or("the failback count must be a non-negative whole number")?;
        }
        if let Some(reason) = object.get("last_reason") {
            record.last_reason = reason
                .as_str()
                .ok_or("the failover reason must be a string")?
                .to_string();
        }
        if let Some(switched) = object.get("switched_at_ms") {
            record.switched_at_ms = switched
                .as_u64()
                .ok_or("switched_at_ms must be a non-negative whole number")?;
        }
        Ok(record)
    }

    /// The record as a persisted or response value.
    pub fn to_value(&self) -> Value {
        json!({
            "active": self.active.id(),
            "primary_failures": self.primary_failures,
            "failovers": self.failovers,
            "failbacks": self.failbacks,
            "last_reason": self.last_reason,
            "switched_at_ms": self.switched_at_ms,
        })
    }
}

/// The moment a destination moved between endpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FailoverEvent {
    /// The stream moved onto the backup endpoint.
    FailedOver {
        /// Why it moved.
        reason: String,
    },
    /// The stream returned to the primary endpoint.
    FailedBack {
        /// Why it returned.
        reason: String,
    },
}

impl FailoverEvent {
    /// The event as a sentence reads it.
    pub fn describe(&self) -> String {
        match self {
            FailoverEvent::FailedOver { reason } => format!("failed over: {reason}"),
            FailoverEvent::FailedBack { reason } => format!("failed back: {reason}"),
        }
    }
}

/// Which endpoint a fan-out attempts first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeOrder {
    /// Try the primary; the backup is the fallback when it refuses.
    PrimaryFirst,
    /// Try the backup; the primary is the fallback when it refuses.
    BackupFirst,
}

/// Decide which endpoint a fan-out attempts first.
///
/// A destination with no backup, a destination on its primary, and a
/// destination whose automatic failback hold has elapsed all try the primary
/// first. A destination holding the backup under a manual failback policy, or
/// inside its hold, goes straight to the backup.
pub fn probe_order(
    has_backup: bool,
    record: &FailoverRecord,
    policy: &FailoverPolicy,
    now_ms: u64,
) -> ProbeOrder {
    if !has_backup || record.active == FailoverEndpoint::Primary {
        return ProbeOrder::PrimaryFirst;
    }
    if policy.failback == FailbackPolicy::Auto
        && now_ms >= record.switched_at_ms.saturating_add(policy.hold_ms)
    {
        return ProbeOrder::PrimaryFirst;
    }
    ProbeOrder::BackupFirst
}

/// What the engine decided about one destination.
#[derive(Clone, Debug)]
pub struct FailoverDecision {
    /// The endpoint the destination publishes through.
    pub endpoint: FailoverEndpoint,
    /// Whether the destination moved.
    pub changed: bool,
    /// The move, when it moved.
    pub event: Option<FailoverEvent>,
}

fn unchanged(record: &FailoverRecord) -> FailoverDecision {
    FailoverDecision {
        endpoint: record.active,
        changed: false,
        event: None,
    }
}

/// The pure failover decision for one destination.
///
/// `primary_connected` and `backup_connected` carry what the fan-out observed
/// this round; `None` means the endpoint was not tried. `command` is the
/// operator's `promote` or `failback`, when one was given. The record is
/// updated in place and the decision says where the destination stands and
/// whether it moved.
///
/// The rules:
/// - a promote command moves the destination onto its backup, when it
///   carries one;
/// - a failback command returns it to the primary and restarts the failure
///   count, when it holds the backup;
/// - a healthy primary resets the failure count and, under an automatic
///   failback policy whose hold has elapsed, returns the stream home;
/// - a refused primary counts one failure and, once the policy's count is
///   reached, moves the stream onto the backup;
/// - a refused backup leaves the destination on the backup for the caller to
///   fall back to the primary.
pub fn decide(
    has_backup: bool,
    record: &mut FailoverRecord,
    policy: &FailoverPolicy,
    primary_connected: Option<bool>,
    backup_connected: Option<bool>,
    now_ms: u64,
    command: Option<&str>,
) -> FailoverDecision {
    match command {
        Some("promote") => {
            if has_backup && record.active != FailoverEndpoint::Backup {
                record.active = FailoverEndpoint::Backup;
                record.failovers = record.failovers.saturating_add(1);
                record.last_reason = "the operator promoted the backup endpoint".to_string();
                record.switched_at_ms = now_ms;
                return FailoverDecision {
                    endpoint: record.active,
                    changed: true,
                    event: Some(FailoverEvent::FailedOver {
                        reason: "the operator promoted the backup endpoint".to_string(),
                    }),
                };
            }
            return unchanged(record);
        }
        Some("failback") => {
            if record.active == FailoverEndpoint::Backup {
                record.active = FailoverEndpoint::Primary;
                record.failbacks = record.failbacks.saturating_add(1);
                // The operator's failback restarts the primary attempt: the
                // consecutive-refusal count begins fresh so a still-dead
                // primary earns one measured refusal per fan-out again.
                record.primary_failures = 0;
                record.last_reason = "the operator returned the stream to the primary endpoint"
                    .to_string();
                record.switched_at_ms = now_ms;
                return FailoverDecision {
                    endpoint: record.active,
                    changed: true,
                    event: Some(FailoverEvent::FailedBack {
                        reason: "the operator returned the stream to the primary endpoint"
                            .to_string(),
                    }),
                };
            }
            return unchanged(record);
        }
        _ => {}
    }
    if primary_connected == Some(true) {
        record.primary_failures = 0;
        if record.active == FailoverEndpoint::Backup
            && has_backup
            && policy.failback == FailbackPolicy::Auto
            && now_ms >= record.switched_at_ms.saturating_add(policy.hold_ms)
        {
            let reason = "the primary endpoint accepted the connection again".to_string();
            record.active = FailoverEndpoint::Primary;
            record.failbacks = record.failbacks.saturating_add(1);
            record.last_reason = reason.clone();
            record.switched_at_ms = now_ms;
            return FailoverDecision {
                endpoint: record.active,
                changed: true,
                event: Some(FailoverEvent::FailedBack { reason }),
            };
        }
        return unchanged(record);
    }
    if primary_connected == Some(false) {
        record.primary_failures = record.primary_failures.saturating_add(1);
        if record.active == FailoverEndpoint::Primary
            && has_backup
            && record.primary_failures >= policy.promote_after_failures.max(1)
        {
            let reason = format!(
                "the primary endpoint refused {} consecutive connection(s)",
                record.primary_failures
            );
            record.active = FailoverEndpoint::Backup;
            record.failovers = record.failovers.saturating_add(1);
            record.last_reason = reason.clone();
            record.switched_at_ms = now_ms;
            return FailoverDecision {
                endpoint: record.active,
                changed: true,
                event: Some(FailoverEvent::FailedOver { reason }),
            };
        }
        record.last_reason = format!(
            "the primary endpoint refused {} consecutive connection(s)",
            record.primary_failures
        );
        return unchanged(record);
    }
    if backup_connected == Some(false) {
        record.last_reason = "the backup endpoint refused the connection".to_string();
    }
    unchanged(record)
}

// ---------------------------------------------------------------------------
// Encoder sharing
// ---------------------------------------------------------------------------

/// The picture a destination asks an encoder to produce. Two destinations
/// with equal signatures share one encoder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncoderSignature {
    /// The picture width; zero derives the width from the program.
    pub width: u32,
    /// The picture height; zero derives the height from the program.
    pub height: u32,
    /// The picture rate; zero derives the rate from the program.
    pub frame_rate: u32,
    /// The codec name.
    pub codec: String,
    /// The bitrate; zero takes the ladder's current rung.
    pub bitrate_kbps: u32,
    /// The keyframe spacing in seconds.
    pub keyframe_interval_seconds: u32,
}

impl EncoderSignature {
    /// The canonical text of the signature. Equal keys mean one shared
    /// encoder; different keys mean one encoder each.
    pub fn key(&self) -> String {
        format!(
            "{}x{}@{} {} {}k gop{}",
            self.width,
            self.height,
            self.frame_rate,
            self.codec.trim().to_ascii_lowercase(),
            self.bitrate_kbps,
            self.keyframe_interval_seconds,
        )
    }

    /// Read a signature from a request or persisted value.
    pub fn from_value(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("the encoder signature must be given as an object")?;
        let mut unknown: Vec<&str> = object
            .keys()
            .map(String::as_str)
            .filter(|key| {
                ![
                    "width",
                    "height",
                    "frame_rate",
                    "codec",
                    "bitrate_kbps",
                    "keyframe_interval_seconds",
                ]
                .contains(key)
            })
            .collect();
        if !unknown.is_empty() {
            unknown.sort_unstable();
            return Err(format!(
                "the encoder signature does not know the field(s) {}",
                unknown
                    .iter()
                    .map(|field| format!("'{field}'"))
                    .collect::<Vec<String>>()
                    .join(", ")
            ));
        }
        let read_u32 = |key: &str| -> R<u32> {
            match object.get(key) {
                None => Ok(0),
                Some(number) => number
                    .as_u64()
                    .and_then(|value| u32::try_from(value).ok())
                    .ok_or_else(|| {
                        format!("the encoder signature '{key}' must be a non-negative 32-bit whole number")
                    }),
            }
        };
        Ok(EncoderSignature {
            width: read_u32("width")?,
            height: read_u32("height")?,
            frame_rate: read_u32("frame_rate")?,
            codec: match object.get("codec") {
                None => "h264".to_string(),
                Some(Value::String(text)) => text.trim().to_ascii_lowercase(),
                Some(other) => {
                    return Err(format!(
                        "the encoder signature codec must be a string, not {}",
                        serde_json::to_string(other).unwrap_or_else(|_| "a value".to_string())
                    ))
                }
            },
            bitrate_kbps: read_u32("bitrate_kbps")?,
            keyframe_interval_seconds: read_u32("keyframe_interval_seconds")?,
        })
    }

    /// The signature as a persisted or response value.
    pub fn to_value(&self) -> Value {
        json!({
            "width": self.width,
            "height": self.height,
            "frame_rate": self.frame_rate,
            "codec": self.codec,
            "bitrate_kbps": self.bitrate_kbps,
            "keyframe_interval_seconds": self.keyframe_interval_seconds,
        })
    }
}

/// One group of destinations that share a single encoder.
#[derive(Clone, Debug)]
pub struct ShareGroup {
    /// The picture the group shares.
    pub signature: EncoderSignature,
    /// The destination ids in the group, in the order they were given.
    pub members: Vec<String>,
}

/// The encoder-sharing plan for a set of destinations.
#[derive(Clone, Debug)]
pub struct EncoderSharePlan {
    /// How many destinations were planned.
    pub destinations: usize,
    /// How many encoders the plan needs.
    pub encoders: usize,
    /// How many encoders sharing saves against one per destination.
    pub saved_encoders: usize,
    /// The groups, one per distinct picture.
    pub groups: Vec<ShareGroup>,
}

impl EncoderSharePlan {
    /// The plan as a response value.
    pub fn to_value(&self) -> Value {
        json!({
            "destinations": self.destinations,
            "encoders": self.encoders,
            "saved_encoders": self.saved_encoders,
            "groups": self
                .groups
                .iter()
                .map(|group| json!({
                    "signature": group.signature.to_value(),
                    "members": group.members,
                }))
                .collect::<Vec<Value>>(),
        })
    }
}

/// Plan encoder sharing over the given destinations.
///
/// Destinations are grouped by their encoder signature: every destination in
/// a group shares one encoder, so the plan needs one encoder per distinct
/// picture. A destination whose picture differs from every other gets an
/// encoder of its own.
pub fn plan_encoder_sharing(members: &[(String, EncoderSignature)]) -> EncoderSharePlan {
    let mut groups: Vec<ShareGroup> = Vec::new();
    for (id, signature) in members {
        if let Some(group) = groups
            .iter_mut()
            .find(|group| group.signature.key() == signature.key())
        {
            group.members.push(id.clone());
        } else {
            groups.push(ShareGroup {
                signature: signature.clone(),
                members: vec![id.clone()],
            });
        }
    }
    let destinations = members.len();
    let encoders = groups.len();
    EncoderSharePlan {
        destinations,
        encoders,
        saved_encoders: destinations.saturating_sub(encoders),
        groups,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Map;

    fn policy() -> FailoverPolicy {
        FailoverPolicy::default()
    }

    #[test]
    fn a_refused_primary_promotes_the_backup_on_the_first_refusal() {
        let mut record = FailoverRecord::default();
        let decision = decide(true, &mut record, &policy(), Some(false), None, 1_000, None);
        assert_eq!(decision.endpoint, FailoverEndpoint::Backup);
        assert!(decision.changed);
        assert_eq!(record.failovers, 1);
        assert_eq!(record.primary_failures, 1);
        assert!(matches!(
            decision.event,
            Some(FailoverEvent::FailedOver { .. })
        ));
    }

    #[test]
    fn a_policy_holding_two_failures_waits_for_two_refusals() {
        let strict = FailoverPolicy {
            promote_after_failures: 2,
            ..FailoverPolicy::default()
        };
        let mut record = FailoverRecord::default();
        let first = decide(true, &mut record, &strict, Some(false), None, 1_000, None);
        assert!(!first.changed);
        assert_eq!(record.primary_failures, 1);
        let second = decide(true, &mut record, &strict, Some(false), None, 2_000, None);
        assert!(second.changed);
        assert_eq!(second.endpoint, FailoverEndpoint::Backup);
        assert_eq!(record.failovers, 1);
    }

    #[test]
    fn a_healthy_primary_resets_the_failure_count() {
        let strict = FailoverPolicy {
            promote_after_failures: 3,
            ..FailoverPolicy::default()
        };
        let mut record = FailoverRecord::default();
        decide(true, &mut record, &strict, Some(false), None, 1_000, None);
        decide(true, &mut record, &strict, Some(false), None, 2_000, None);
        assert_eq!(record.primary_failures, 2);
        let healthy = decide(true, &mut record, &strict, Some(true), None, 3_000, None);
        assert!(!healthy.changed);
        assert_eq!(record.primary_failures, 0);
    }

    #[test]
    fn an_automatic_failback_returns_home_once_the_hold_elapses() {
        let mut record = FailoverRecord {
            active: FailoverEndpoint::Backup,
            switched_at_ms: 1_000,
            ..FailoverRecord::default()
        };
        let held = decide(
            true,
            &mut record,
            &policy(),
            Some(true),
            None,
            1_000 + DEFAULT_FAILOVER_HOLD_MS - 1,
            None,
        );
        assert!(!held.changed);
        assert_eq!(record.active, FailoverEndpoint::Backup);
        let home = decide(
            true,
            &mut record,
            &policy(),
            Some(true),
            None,
            1_000 + DEFAULT_FAILOVER_HOLD_MS,
            None,
        );
        assert!(home.changed);
        assert_eq!(home.endpoint, FailoverEndpoint::Primary);
        assert_eq!(record.failbacks, 1);
        assert!(matches!(home.event, Some(FailoverEvent::FailedBack { .. })));
    }

    #[test]
    fn a_manual_failback_stays_on_the_backup_until_ordered() {
        let manual = FailoverPolicy {
            failback: FailbackPolicy::Manual,
            ..FailoverPolicy::default()
        };
        let mut record = FailoverRecord {
            active: FailoverEndpoint::Backup,
            switched_at_ms: 0,
            ..FailoverRecord::default()
        };
        let held = decide(true, &mut record, &manual, Some(true), None, 999_999, None);
        assert!(!held.changed);
        assert_eq!(record.active, FailoverEndpoint::Backup);
        let ordered = decide(
            true,
            &mut record,
            &manual,
            None,
            None,
            1_000_000,
            Some("failback"),
        );
        assert!(ordered.changed);
        assert_eq!(ordered.endpoint, FailoverEndpoint::Primary);
        assert_eq!(record.failbacks, 1);
    }

    #[test]
    fn a_promote_command_moves_a_destination_onto_its_backup() {
        let mut record = FailoverRecord::default();
        let decision = decide(
            true,
            &mut record,
            &policy(),
            None,
            None,
            5_000,
            Some("promote"),
        );
        assert!(decision.changed);
        assert_eq!(decision.endpoint, FailoverEndpoint::Backup);
        assert_eq!(record.failovers, 1);
        let again = decide(
            true,
            &mut record,
            &policy(),
            None,
            None,
            6_000,
            Some("promote"),
        );
        assert!(!again.changed);
        assert_eq!(record.failovers, 1);
    }

    #[test]
    fn a_promote_without_a_backup_changes_nothing() {
        let mut record = FailoverRecord::default();
        let decision = decide(
            false,
            &mut record,
            &policy(),
            None,
            None,
            5_000,
            Some("promote"),
        );
        assert!(!decision.changed);
        assert_eq!(record.active, FailoverEndpoint::Primary);
    }

    #[test]
    fn a_refused_backup_leaves_the_destination_on_the_backup() {
        let mut record = FailoverRecord {
            active: FailoverEndpoint::Backup,
            switched_at_ms: 0,
            ..FailoverRecord::default()
        };
        let decision = decide(
            true,
            &mut record,
            &policy(),
            None,
            Some(false),
            5_000,
            None,
        );
        assert!(!decision.changed);
        assert_eq!(record.active, FailoverEndpoint::Backup);
        assert!(record.last_reason.contains("backup"));
    }

    #[test]
    fn a_destination_without_a_backup_never_leaves_its_primary() {
        let mut record = FailoverRecord::default();
        for round in 0..5 {
            let decision = decide(
                false,
                &mut record,
                &policy(),
                Some(false),
                None,
                1_000 * (round + 1),
                None,
            );
            assert!(!decision.changed);
            assert_eq!(record.active, FailoverEndpoint::Primary);
        }
        assert_eq!(record.primary_failures, 5);
    }

    #[test]
    fn the_probe_order_follows_the_record_and_the_hold() {
        let holding = FailoverRecord {
            active: FailoverEndpoint::Backup,
            switched_at_ms: 1_000,
            ..FailoverRecord::default()
        };
        assert_eq!(
            probe_order(false, &holding, &policy(), 9_999),
            ProbeOrder::PrimaryFirst
        );
        assert_eq!(
            probe_order(true, &holding, &policy(), 5_999),
            ProbeOrder::BackupFirst
        );
        assert_eq!(
            probe_order(true, &holding, &policy(), 6_000),
            ProbeOrder::PrimaryFirst
        );
        let manual = FailoverPolicy {
            failback: FailbackPolicy::Manual,
            ..FailoverPolicy::default()
        };
        assert_eq!(
            probe_order(true, &holding, &manual, 999_999),
            ProbeOrder::BackupFirst
        );
        let on_primary = FailoverRecord::default();
        assert_eq!(
            probe_order(true, &on_primary, &policy(), 0),
            ProbeOrder::PrimaryFirst
        );
    }

    #[test]
    fn identical_pictures_share_one_encoder_and_differing_ones_do_not() {
        let signature = EncoderSignature {
            width: 1920,
            height: 1080,
            frame_rate: 30,
            codec: "h264".to_string(),
            bitrate_kbps: 6_000,
            keyframe_interval_seconds: 2,
        };
        let other = EncoderSignature {
            bitrate_kbps: 3_000,
            ..signature.clone()
        };
        let members = vec![
            ("a".to_string(), signature.clone()),
            ("b".to_string(), signature.clone()),
            ("c".to_string(), other.clone()),
        ];
        let plan = plan_encoder_sharing(&members);
        assert_eq!(plan.destinations, 3);
        assert_eq!(plan.encoders, 2);
        assert_eq!(plan.saved_encoders, 1);
        assert_eq!(plan.groups.len(), 2);
        assert_eq!(plan.groups[0].members, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(plan.groups[1].members, vec!["c".to_string()]);
    }

    #[test]
    fn derived_pictures_share_and_zero_fields_round_trip() {
        // The product normalizes the codec at the parse boundary, so the
        // persisted form is lowercase and the round trip is lossless.
        let derived = EncoderSignature {
            width: 0,
            height: 0,
            frame_rate: 0,
            codec: "h264".to_string(),
            bitrate_kbps: 0,
            keyframe_interval_seconds: 2,
        };
        let members = vec![
            ("x".to_string(), derived.clone()),
            ("y".to_string(), derived.clone()),
        ];
        let plan = plan_encoder_sharing(&members);
        assert_eq!(plan.encoders, 1);
        assert_eq!(plan.saved_encoders, 1);
        let round = EncoderSignature::from_value(&derived.to_value()).unwrap();
        assert_eq!(round, derived);
        assert_eq!(round.key(), derived.key());
    }

    #[test]
    fn a_policy_and_record_round_trip_through_values() {
        let policy_value = policy().to_value();
        assert_eq!(FailoverPolicy::from_value(&policy_value).unwrap(), policy());
        let custom = FailoverPolicy {
            promote_after_failures: 4,
            failback: FailbackPolicy::Manual,
            hold_ms: 30_000,
        };
        assert_eq!(
            FailoverPolicy::from_value(&custom.to_value()).unwrap(),
            custom
        );
        let record = FailoverRecord {
            active: FailoverEndpoint::Backup,
            primary_failures: 2,
            failovers: 3,
            failbacks: 1,
            last_reason: "kept".to_string(),
            switched_at_ms: 7,
        };
        assert_eq!(FailoverRecord::from_value(&record.to_value()).unwrap(), record);
        let missing = FailoverRecord::from_value(&serde_json::json!({})).unwrap();
        assert_eq!(missing, FailoverRecord::default());
    }

    #[test]
    fn an_unknown_policy_field_is_refused() {
        let error = FailoverPolicy::from_value(&serde_json::json!({"hold_ms": 1, "nope": 2}))
            .expect_err("an unknown field must be refused");
        assert!(error.contains("nope"), "{error}");
        let record_error =
            FailoverRecord::from_value(&serde_json::json!({"active": "sideways"}))
                .expect_err("an unknown endpoint must be refused");
        assert!(record_error.contains("sideways"), "{record_error}");
    }

    #[test]
    fn a_policy_out_of_bounds_is_refused() {
        let zero = FailoverPolicy {
            promote_after_failures: 0,
            ..FailoverPolicy::default()
        };
        assert!(zero.validate().is_err());
        let huge = FailoverPolicy {
            hold_ms: MAX_FAILOVER_HOLD_MS + 1,
            ..FailoverPolicy::default()
        };
        assert!(huge.validate().is_err());
        assert!(
            FailoverPolicy::from_value(&serde_json::json!({"promote_after_failures": 0}))
                .is_err()
        );
        let mut object = Map::new();
        object.insert("promote_after_failures".into(), serde_json::json!("many"));
        assert!(FailoverPolicy::from_value(&Value::Object(object)).is_err());
    }

    #[test]
    fn an_empty_plan_shares_nothing() {
        let plan = plan_encoder_sharing(&[]);
        assert_eq!(plan.destinations, 0);
        assert_eq!(plan.encoders, 0);
        assert_eq!(plan.saved_encoders, 0);
        assert!(plan.groups.is_empty());
    }
}