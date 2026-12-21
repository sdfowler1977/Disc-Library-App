//! File transfer, encoded live packets, LAN beacon discovery, and managed
//! background sessions over the owned reliable UDP link.

use crate::transport_srt::{
    BeaconAdvertiser, BeaconAnnouncement, BeaconCapabilities, BeaconRole, BeaconSocket,
    BeaconTransport, DiscoveryBeacon, FecMatrix, PeerRole, SocketLink, SocketOptions,
    TransportConfig, TransportRunner, TransportRunnerConfig, TransportState, TransportStatus,
};
use base64::Engine as _;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// One encoded access unit of a live program. Payload bytes are already
/// encoded by the capture pipeline; the transport never substitutes a frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LivePacket {
    pub kind: u8,
    pub pts_ms: u64,
    pub payload: Vec<u8>,
}

/// A live program link driven by the real-timer UDP [`TransportRunner`].
/// The caller decides when to reconnect by opening a new link; no old sequence
/// or cipher state survives that operation.
pub struct LiveLink {
    runner: TransportRunner,
    timeout: Duration,
}

impl LiveLink {
    pub fn open(
        role: PeerRole,
        bind: SocketAddr,
        peer: Option<SocketAddr>,
        passphrase: &str,
        config: TransportConfig,
        timeout: Duration,
    ) -> Result<Self, String> {
        if passphrase.is_empty() {
            return Err("live link requires a passphrase".into());
        }
        if matches!(role, PeerRole::Caller | PeerRole::Rendezvous) && peer.is_none() {
            return Err("peer address required for this role".into());
        }
        let mut runner_cfg = TransportRunnerConfig::new(role, bind, config)
            .with_passphrase(passphrase)
            .with_handshake_timeout(timeout);
        if let Some(peer) = peer {
            runner_cfg = runner_cfg.with_peer(peer);
        }
        let mut runner = TransportRunner::start(runner_cfg)?;
        if let Err(error) = runner.wait_connected(timeout) {
            let _ = runner.stop();
            return Err(error);
        }
        Ok(Self { runner, timeout })
    }

    pub fn send(&mut self, packet: &LivePacket) -> Result<usize, String> {
        let mut bytes = Vec::with_capacity(9 + packet.payload.len());
        bytes.push(packet.kind);
        bytes.extend_from_slice(&packet.pts_ms.to_be_bytes());
        bytes.extend_from_slice(&packet.payload);
        self.runner.send_sync(bytes, self.timeout)
    }

    pub fn receive(&mut self, timeout: Duration) -> Result<Vec<LivePacket>, String> {
        let mut raw = Vec::new();
        if let Some(first) = self.runner.recv_timeout(timeout) {
            raw.push(first);
            while let Some(more) = self.runner.try_recv() {
                raw.push(more);
            }
        }
        if raw.is_empty() {
            let status = self.runner.status();
            if let TransportState::Failed(reason) = status.state {
                return Err(reason);
            }
        }
        raw.into_iter()
            .map(|message| {
                if message.payload.len() < 9 {
                    return Err("short live packet".into());
                }
                Ok(LivePacket {
                    kind: message.payload[0],
                    pts_ms: u64::from_be_bytes(
                        message.payload[1..9].try_into().map_err(|_| "timestamp")?,
                    ),
                    payload: message.payload[9..].to_vec(),
                })
            })
            .collect()
    }

    pub fn local_addr(&self) -> Result<SocketAddr, String> {
        Ok(self.runner.local_addr())
    }
    pub fn peer_is_idle(&self) -> bool {
        self.runner.status().peer_idle
    }
}

fn parse_transport_config(x: &Value) -> Result<(TransportConfig, u64), String> {
    let number = |name: &str, default: u64| -> Result<u64, String> {
        match x.get(name) {
            None | Some(Value::Null) => Ok(default),
            Some(v) => v.as_u64().ok_or_else(|| format!("invalid {name}")),
        }
    };
    let timeout_ms = number("timeout_ms", 30_000)?;
    let latency = u32::try_from(number("latency_ms", 200)?).map_err(|_| "invalid latency_ms")?;
    let mtu = usize::try_from(number("mtu", 1400)?).map_err(|_| "invalid mtu")?;
    let window =
        usize::try_from(number("window_packets", 256)?).map_err(|_| "invalid window_packets")?;
    let fec_rows = usize::try_from(number("fec_rows", 2)?).map_err(|_| "invalid fec_rows")?;
    let fec_cols = usize::try_from(number("fec_cols", 2)?).map_err(|_| "invalid fec_cols")?;
    let overhead = u32::try_from(number("overhead_percent", 0)?)
        .map_err(|_| "invalid overhead_percent")?;
    let mut config = TransportConfig::new(
        latency,
        timeout_ms,
        mtu,
        overhead,
        FecMatrix::new(fec_rows, fec_cols)?,
        window,
    )?;
    if let Some(late_drop) = x.get("late_drop") {
        config.late_drop = late_drop.as_bool().ok_or("invalid late_drop")?;
    }
    if let Some(retransmit_ms) = x.get("retransmit_after_ms") {
        config.retransmit_after_ms = retransmit_ms
            .as_u64()
            .filter(|v| *v > 0)
            .ok_or("invalid retransmit_after_ms")?;
    }
    if let Some(hs_ms) = x.get("handshake_timeout_ms") {
        config.handshake_timeout_ms = hs_ms
            .as_u64()
            .filter(|v| *v > 0)
            .ok_or("invalid handshake_timeout_ms")?;
    }
    Ok((config, timeout_ms))
}

fn status_json(
    session_id: &str,
    status: &TransportStatus,
    output: Option<&PathBuf>,
    received: &[Value],
) -> Value {
    let running = matches!(
        status.state,
        TransportState::Starting | TransportState::Handshaking | TransportState::Connected
    );
    json!({
        "session_id": session_id,
        "running": running,
        "state": status.state.label(),
        "error": status.state.error(),
        "role": status.role.label(),
        "local_addr": status.local_addr.to_string(),
        "peer_addr": status.peer_addr.map(|a| a.to_string()),
        "encrypted": status.encrypted,
        "output": output.map(|p| p.to_string_lossy().into_owned()),
        "config": {
            "latency_ms": status.latency_ms,
            "peer_idle_timeout_ms": status.peer_idle_timeout_ms,
            "mtu": status.mtu,
            "bandwidth_overhead_percent": status.bandwidth_overhead_percent,
            "fec_rows": status.fec_rows,
            "fec_cols": status.fec_cols,
            "late_drop": status.late_drop,
            "retransmit_after_ms": status.retransmit_after_ms,
            "handshake_timeout_ms": status.handshake_timeout_ms,
            "send_window_packets": status.send_window_packets,
        },
        "metrics": {
            "datagrams_sent": status.datagrams_sent,
            "datagrams_received": status.datagrams_received,
            "bytes_sent": status.bytes_sent,
            "bytes_received": status.bytes_received,
            "discarded_datagrams": status.discarded_datagrams,
            "messages_sent": status.messages_sent,
            "messages_received": status.messages_received,
            "retransmissions": status.retransmissions,
            "loss_reports": status.loss_reports,
            "loss_repairs": status.loss_repairs,
            "acknowledgements": status.acknowledgements,
            "expired_ranges": status.expired_ranges,
            "beacons_sent": status.beacons_sent,
            "peer_idle": status.peer_idle,
            "uptime_ms": status.uptime_ms,
        },
        "received_count": received.len(),
        "received": received,
    })
}

struct ManagedSession {
    runner: TransportRunner,
    output_path: Option<PathBuf>,
    output_file: Option<File>,
    received: Vec<Value>,
}

impl ManagedSession {
    fn drain_incoming(&mut self) -> Result<(), String> {
        while let Some(message) = self.runner.try_recv() {
            if let Some(file) = self.output_file.as_mut() {
                file.write_all(&message.payload)
                    .map_err(|e| format!("write transport output: {e}"))?;
                file.flush()
                    .map_err(|e| format!("flush transport output: {e}"))?;
            }
            self.received.push(json!({
                "message_number": message.message_number,
                "timestamp_us": message.timestamp_us,
                "bytes": message.payload.len(),
                "payload_base64": base64::engine::general_purpose::STANDARD.encode(&message.payload),
            }));
        }
        Ok(())
    }
}

static SESSIONS: OnceLock<Mutex<BTreeMap<String, ManagedSession>>> = OnceLock::new();

fn sessions() -> &'static Mutex<BTreeMap<String, ManagedSession>> {
    SESSIONS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn parse_role(x: &Value, default_role: &str) -> Result<PeerRole, String> {
    let raw = x
        .get("role")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_role);
    PeerRole::parse(raw).ok_or_else(|| "invalid role".into())
}

fn build_beacon_announcement(x: &Value, role: PeerRole) -> Result<Option<BeaconAnnouncement>, String> {
    let target_text = x
        .get("beacon_addr")
        .or_else(|| x.get("beacon_target"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty());
    let Some(target_text) = target_text else {
        return Ok(None);
    };
    let target: SocketAddr = target_text
        .parse()
        .map_err(|e| format!("invalid beacon_addr: {e}"))?;
    let bind: SocketAddr = if target.is_ipv4() {
        "0.0.0.0:0"
    } else {
        "[::]:0"
    }
    .parse()
    .map_err(|e| format!("invalid beacon bind: {e}"))?;
    let interval_ms = x
        .get("beacon_interval_ms")
        .and_then(Value::as_u64)
        .unwrap_or(250)
        .max(10);
    let device_id = x
        .get("beacon_device_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("transport-node")
        .to_owned();
    let name = x
        .get("beacon_name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("SRT Transport")
        .to_owned();
    let beacon = DiscoveryBeacon {
        device_id,
        name,
        role: match role {
            PeerRole::Listener => BeaconRole::Receiver,
            PeerRole::Caller | PeerRole::Rendezvous => BeaconRole::Source,
        },
        transport: BeaconTransport::LowLatency,
        port: 0,
        capabilities: BeaconCapabilities {
            raw: true,
            compressed: true,
            discovery: true,
            bidirectional: role == PeerRole::Rendezvous,
        },
        frame_width: x.get("frame_width").and_then(Value::as_u64).unwrap_or(0) as u32,
        frame_height: x.get("frame_height").and_then(Value::as_u64).unwrap_or(0) as u32,
        frame_rate_milli: x
            .get("frame_rate_milli")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
        payload_limit: x
            .get("payload_limit")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
    };
    Ok(Some(BeaconAnnouncement {
        bind,
        target,
        beacon,
        interval: Duration::from_millis(interval_ms),
    }))
}

/// Start a managed background UDP transport session driven by [`TransportRunner`].
pub fn start_session(x: &Value) -> Result<Value, String> {
    let default_role = if x.get("peer").and_then(Value::as_str).is_some_and(|s| !s.is_empty()) {
        "caller"
    } else {
        "listener"
    };
    let role = parse_role(x, default_role)?;
    let bind = address(x, "bind")?.unwrap_or_else(|| {
        "127.0.0.1:0".parse().expect("static loopback address")
    });
    let peer = address(x, "peer")?;
    if matches!(role, PeerRole::Caller | PeerRole::Rendezvous) && peer.is_none() {
        return Err("peer is required for caller and rendezvous roles".into());
    }
    let (config, timeout_ms) = parse_transport_config(x)?;
    let session_id = x
        .get("session_id")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("default")
        .to_owned();
    let output_path = x
        .get("output")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let output_file = if let Some(path) = &output_path {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("create output dir: {e}"))?;
        }
        Some(
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .map_err(|e| format!("create transport output {}: {e}", path.display()))?,
        )
    } else {
        None
    };

    let mut runner_cfg = TransportRunnerConfig::new(role, bind, config)
        .with_handshake_timeout(Duration::from_millis(timeout_ms));
    if let Some(peer) = peer {
        runner_cfg = runner_cfg.with_peer(peer);
    }
    if let Some(passphrase) = x
        .get("passphrase")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        runner_cfg = runner_cfg.with_passphrase(passphrase);
    }
    if let Some(announcement) = build_beacon_announcement(x, role)? {
        runner_cfg = runner_cfg.with_beacon(announcement);
    }

    let mut guard = sessions().lock().unwrap_or_else(|e| e.into_inner());
    if guard
        .get(&session_id)
        .is_some_and(|session| session.runner.is_running())
    {
        return Err(format!("transport session '{session_id}' is already running"));
    }

    let runner = TransportRunner::start(runner_cfg)?;

    // Optional immediate payloads / source file queued onto the runner.
    if let Some(text) = x.get("payload").and_then(Value::as_str) {
        runner.send(text.as_bytes().to_vec())?;
    }
    if let Some(encoded) = x.get("payload_base64").and_then(Value::as_str) {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map_err(|e| format!("invalid payload_base64: {e}"))?;
        runner.send(bytes)?;
    }
    if let Some(items) = x.get("messages").and_then(Value::as_array) {
        for item in items {
            let bytes = if let Some(encoded) = item.as_str() {
                base64::engine::general_purpose::STANDARD
                    .decode(encoded)
                    .map_err(|e| format!("invalid message payload_base64: {e}"))?
            } else if let Some(encoded) = item.get("payload_base64").and_then(Value::as_str) {
                base64::engine::general_purpose::STANDARD
                    .decode(encoded)
                    .map_err(|e| format!("invalid message payload_base64: {e}"))?
            } else if let Some(text) = item.get("payload").and_then(Value::as_str) {
                text.as_bytes().to_vec()
            } else {
                return Err("each message must carry payload or payload_base64".into());
            };
            runner.send(bytes)?;
        }
    }
    if let Some(source) = x
        .get("source")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        let bytes = std::fs::read(source).map_err(|e| format!("read transport source {source}: {e}"))?;
        if bytes.is_empty() {
            return Err("source must be a nonempty file".into());
        }
        runner.send(bytes)?;
    }

    if x.get("wait_connected").and_then(Value::as_bool) == Some(true) {
        runner.wait_connected(Duration::from_millis(timeout_ms))?;
    }

    let status = runner.status();
    let response = status_json(&session_id, &status, output_path.as_ref(), &[]);
    guard.insert(
        session_id,
        ManagedSession {
            runner,
            output_path,
            output_file,
            received: Vec::new(),
        },
    );
    Ok(response)
}

/// Inspect live or completed managed UDP transport session status.
pub fn status_session(x: &Value) -> Result<Value, String> {
    let mut guard = sessions().lock().unwrap_or_else(|e| e.into_inner());
    let requested = x
        .get("session_id")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty());
    let active_ids: Vec<String> = guard.keys().cloned().collect();
    if guard.is_empty() {
        return Ok(json!({
            "running": false,
            "state": "stopped",
            "sessions": [],
            "received_count": 0,
            "received": [],
        }));
    }
    let key = match requested {
        Some(id) => id.to_owned(),
        None if guard.contains_key("default") => "default".to_owned(),
        None => active_ids[0].clone(),
    };
    let Some(session) = guard.get_mut(&key) else {
        return Err(format!("transport session '{key}' was not found"));
    };
    session.drain_incoming()?;
    let status = session.runner.status();
    let mut value = status_json(&key, &status, session.output_path.as_ref(), &session.received);
    value["sessions"] = json!(active_ids);
    Ok(value)
}

/// Stop one (or all) managed UDP transport sessions cleanly and return final metrics.
pub fn stop_session(x: &Value) -> Result<Value, String> {
    let mut guard = sessions().lock().unwrap_or_else(|e| e.into_inner());
    let stop_all = x.get("all").and_then(Value::as_bool) == Some(true);
    if stop_all {
        let mut stopped = Vec::new();
        let keys: Vec<String> = guard.keys().cloned().collect();
        for key in keys {
            if let Some(mut session) = guard.remove(&key) {
                let _ = session.drain_incoming();
                let final_status = session.runner.stop();
                let _ = session.drain_incoming();
                if let Some(file) = session.output_file.as_mut() {
                    let _ = file.sync_all();
                }
                let mut report =
                    status_json(&key, &final_status, session.output_path.as_ref(), &session.received);
                report["stopped"] = json!(true);
                stopped.push(report);
            }
        }
        return Ok(json!({"stopped": true, "running": false, "sessions": stopped}));
    }
    let requested = x
        .get("session_id")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty());
    let key = match requested {
        Some(id) => id.to_owned(),
        None if guard.contains_key("default") => "default".to_owned(),
        None => match guard.keys().next().cloned() {
            Some(first) => first,
            None => {
                return Ok(json!({
                    "stopped": true,
                    "running": false,
                    "state": "stopped",
                }))
            }
        },
    };
    let Some(mut session) = guard.remove(&key) else {
        return Err(format!("transport session '{key}' was not found"));
    };
    session.drain_incoming()?;
    let final_status = session.runner.stop();
    session.drain_incoming()?;
    if let Some(file) = session.output_file.as_mut() {
        file.sync_all()
            .map_err(|e| format!("sync transport output: {e}"))?;
    }
    let mut report = status_json(&key, &final_status, session.output_path.as_ref(), &session.received);
    report["stopped"] = json!(true);
    Ok(report)
}

/// Listen for LAN [`DiscoveryBeacon`] announcements on a UDP socket.
pub fn discover_peers(x: &Value) -> Result<Value, String> {
    let bind = address(x, "bind")?.unwrap_or_else(|| "0.0.0.0:0".parse().expect("static address"));
    let timeout_ms = x
        .get("timeout_ms")
        .and_then(Value::as_u64)
        .unwrap_or(1_500)
        .max(1);
    let socket = BeaconSocket::bind(bind)?;
    let local = socket.local_addr()?.to_string();
    let peers = socket.discover(Duration::from_millis(timeout_ms))?;
    let rows: Vec<Value> = peers
        .into_iter()
        .map(|peer| {
            json!({
                "from": peer.from.to_string(),
                "observed_at_us": peer.observed_at_us,
                "device_id": peer.beacon.device_id,
                "name": peer.beacon.name,
                "role": match peer.beacon.role {
                    BeaconRole::Source => "source",
                    BeaconRole::Receiver => "receiver",
                },
                "transport": match peer.beacon.transport {
                    BeaconTransport::LanFrame => "lan_frame",
                    BeaconTransport::LowLatency => "low_latency",
                },
                "port": peer.beacon.port,
                "frame_width": peer.beacon.frame_width,
                "frame_height": peer.beacon.frame_height,
                "frame_rate_milli": peer.beacon.frame_rate_milli,
                "payload_limit": peer.beacon.payload_limit,
            })
        })
        .collect();
    Ok(json!({
        "local_addr": local,
        "timeout_ms": timeout_ms,
        "peers": rows,
    }))
}

fn field<'a>(x: &'a Value, name: &str) -> Result<&'a str, String> {
    x.get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing {name}"))
}

fn address(x: &Value, name: &str) -> Result<Option<SocketAddr>, String> {
    x.get(name)
        .and_then(Value::as_str)
        .map(|s| s.parse().map_err(|e| format!("invalid {name}: {e}")))
        .transpose()
}

fn remaining(deadline: Instant) -> Result<Duration, String> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        Err("stream transfer timed out".into())
    } else {
        Ok(left)
    }
}

fn next(
    link: &mut SocketLink,
    deadline: &mut Instant,
    timeout: Duration,
) -> Result<Vec<Vec<u8>>, String> {
    loop {
        let wait = remaining(*deadline)?.min(Duration::from_millis(20));
        let messages = link.receive(wait)?;
        if !messages.is_empty() {
            *deadline = Instant::now()
                .checked_add(timeout)
                .ok_or("timeout is too large")?;
            return Ok(messages.into_iter().map(|m| m.payload).collect());
        }
    }
}

fn acknowledgement(link: &mut SocketLink, sequence: u64) -> Result<(), String> {
    let mut packet = vec![b'A'];
    packet.extend_from_slice(&sequence.to_be_bytes());
    link.send_message(&packet)?;
    Ok(())
}

fn await_ack(
    link: &mut SocketLink,
    sequence: u64,
    deadline: &mut Instant,
    timeout: Duration,
) -> Result<(), String> {
    loop {
        for packet in next(link, deadline, timeout)? {
            if packet.len() == 9 && packet[0] == b'A' && packet[1..] == sequence.to_be_bytes() {
                return Ok(());
            }
        }
    }
}

fn send_bytes(
    link: &mut SocketLink,
    data: &[u8],
    deadline: &mut Instant,
    timeout: Duration,
    chunk_size: usize,
) -> Result<(u64, u64), String> {
    let length = data.len() as u64;
    let mut start = vec![b'S'];
    start.extend_from_slice(&length.to_be_bytes());
    link.send_message(&start)?;
    await_ack(link, 0, deadline, timeout)?;
    let mut sequence = 1u64;
    let mut bytes = 0u64;
    for chunk in data.chunks(chunk_size) {
        remaining(*deadline)?;
        let mut packet = Vec::with_capacity(9 + chunk.len());
        packet.push(b'D');
        packet.extend_from_slice(&sequence.to_be_bytes());
        packet.extend_from_slice(chunk);
        link.send_message(&packet)?;
        await_ack(link, sequence, deadline, timeout)?;
        bytes = bytes
            .checked_add(chunk.len() as u64)
            .ok_or("payload is too large")?;
        sequence = sequence.checked_add(1).ok_or("too many packets")?;
    }
    let mut end = vec![b'E'];
    end.extend_from_slice(&sequence.to_be_bytes());
    link.send_message(&end)?;
    await_ack(link, sequence, deadline, timeout)?;
    let mut confirmation = vec![b'F'];
    confirmation.extend_from_slice(&sequence.to_be_bytes());
    link.send_message(&confirmation)?;
    Ok((bytes, sequence + 1))
}

fn send(
    link: &mut SocketLink,
    path: &str,
    deadline: &mut Instant,
    timeout: Duration,
    chunk_size: usize,
) -> Result<(u64, u64), String> {
    let mut file = File::open(path).map_err(|e| format!("open source: {e}"))?;
    let length = file
        .metadata()
        .map_err(|e| format!("source size: {e}"))?
        .len();
    let mut start = vec![b'S'];
    start.extend_from_slice(&length.to_be_bytes());
    link.send_message(&start)?;
    await_ack(link, 0, deadline, timeout)?;
    let mut sequence = 1u64;
    let mut bytes = 0u64;
    let mut buffer = vec![0; chunk_size];
    loop {
        remaining(*deadline)?;
        let count = file
            .read(&mut buffer)
            .map_err(|e| format!("read source: {e}"))?;
        if count == 0 {
            break;
        }
        let mut packet = Vec::with_capacity(9 + count);
        packet.push(b'D');
        packet.extend_from_slice(&sequence.to_be_bytes());
        packet.extend_from_slice(&buffer[..count]);
        link.send_message(&packet)?;
        await_ack(link, sequence, deadline, timeout)?;
        bytes = bytes
            .checked_add(count as u64)
            .ok_or("source is too large")?;
        sequence = sequence.checked_add(1).ok_or("too many packets")?;
    }
    if bytes != length {
        return Err("source changed during transfer".into());
    }
    let mut end = vec![b'E'];
    end.extend_from_slice(&sequence.to_be_bytes());
    link.send_message(&end)?;
    await_ack(link, sequence, deadline, timeout)?;
    let mut confirmation = vec![b'F'];
    confirmation.extend_from_slice(&sequence.to_be_bytes());
    link.send_message(&confirmation)?;
    Ok((bytes, sequence + 1))
}

fn receive(
    link: &mut SocketLink,
    path: &str,
    deadline: &mut Instant,
    timeout: Duration,
) -> Result<(u64, u64), String> {
    let length = loop {
        let mut found = None;
        for packet in next(link, deadline, timeout)? {
            if packet.len() == 9 && packet[0] == b'S' {
                found = Some(u64::from_be_bytes(
                    packet[1..9].try_into().map_err(|_| "invalid start")?,
                ));
            }
        }
        if let Some(length) = found {
            break length;
        }
    };
    let mut file = File::create_new(path).map_err(|e| format!("create output: {e}"))?;
    acknowledgement(link, 0)?;
    let mut expected = 1u64;
    let mut bytes = 0u64;
    loop {
        for packet in next(link, deadline, timeout)? {
            if packet.len() < 9 {
                continue;
            }
            let sequence =
                u64::from_be_bytes(packet[1..9].try_into().map_err(|_| "invalid sequence")?);
            match packet[0] {
                b'D' if sequence == expected => {
                    let next_bytes = bytes
                        .checked_add((packet.len() - 9) as u64)
                        .ok_or("output too large")?;
                    if next_bytes > length {
                        return Err("received more than declared length".into());
                    }
                    file.write_all(&packet[9..])
                        .map_err(|e| format!("write output: {e}"))?;
                    bytes = next_bytes;
                    acknowledgement(link, sequence)?;
                    expected = expected.checked_add(1).ok_or("too many packets")?;
                }
                b'E' if sequence == expected => {
                    if bytes != length {
                        return Err("incomplete transfer".into());
                    }
                    file.sync_all().map_err(|e| format!("sync output: {e}"))?;
                    acknowledgement(link, sequence)?;
                    let linger = Instant::now()
                        .checked_add(Duration::from_millis(500))
                        .ok_or("clock overflow")?;
                    while Instant::now() < linger {
                        let wait = linger
                            .saturating_duration_since(Instant::now())
                            .min(Duration::from_millis(20));
                        for followup in link.receive(wait)? {
                            let payload = followup.payload;
                            if payload.len() == 9 && payload[1..] == sequence.to_be_bytes() {
                                if payload[0] == b'F' {
                                    return Ok((bytes, sequence + 1));
                                }
                                if payload[0] == b'E' {
                                    acknowledgement(link, sequence)?;
                                }
                            }
                        }
                    }
                    return Ok((bytes, sequence + 1));
                }
                b'S' => acknowledgement(link, 0)?,
                b'D' if sequence < expected => acknowledgement(link, sequence)?,
                _ => return Err("stream packet out of order".into()),
            }
        }
    }
}

/// Transfer one file across a caller, listener, or rendezvous link, or control
/// a live UDP transport session / LAN beacon discovery.
pub fn operation(x: &Value) -> Result<Value, String> {
    let action = field(x, "action")?;
    match action {
        "live-send" | "live-receive" => return live_operation(x, action),
        "start" => return start_session(x),
        "stop" => return stop_session(x),
        "status" => return status_session(x),
        "discover" => return discover_peers(x),
        _ => {}
    }
    let role = parse_role(x, if action == "send" { "caller" } else { "listener" })?;
    if !matches!(action, "send" | "receive" | "listen") {
        return Err("invalid action".into());
    }
    let bind = address(x, "bind")?.unwrap_or_else(|| "0.0.0.0:0".parse().expect("static address"));
    let peer = address(x, "peer")?;
    if matches!(role, PeerRole::Caller | PeerRole::Rendezvous) && peer.is_none() {
        return Err("peer is required".into());
    }
    let (config, timeout_ms) = parse_transport_config(x)?;
    let _ = u16::try_from(config.mtu).map_err(|_| "MTU exceeds handshake field")?;
    let _ = u32::try_from(config.send_window_packets)
        .map_err(|_| "window_packets exceeds handshake field")?;
    let authentication_bytes = if x.get("passphrase").and_then(Value::as_str).is_some() {
        16
    } else {
        0
    };
    let chunk_size = config
        .max_payload_size()
        .checked_sub(authentication_bytes)
        .ok_or("datagram too small for protected transfer")?
        .checked_sub(9)
        .filter(|s| *s > 0)
        .ok_or("datagram too small")?;
    let inline_payload = if action == "send" {
        if let Some(encoded) = x.get("payload_base64").and_then(Value::as_str) {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .map_err(|e| format!("invalid payload_base64: {e}"))?;
            if bytes.is_empty() {
                return Err("payload_base64 must decode to nonempty bytes".into());
            }
            Some(bytes)
        } else if let Some(text) = x.get("payload").and_then(Value::as_str) {
            if text.is_empty() {
                return Err("payload must be nonempty".into());
            }
            Some(text.as_bytes().to_vec())
        } else {
            let path = field(x, "source")?;
            let media = std::fs::metadata(path).map_err(|e| format!("{path}: {e}"))?;
            if !media.is_file() || media.len() == 0 {
                return Err("source must be a nonempty file".into());
            }
            None
        }
    } else {
        let path = field(x, "output")?;
        if std::path::Path::new(path).exists() {
            return Err("output already exists".into());
        }
        if bind.port() == 0 && role != PeerRole::Caller {
            return Err("receive requires a reachable bind port".into());
        }
        None
    };
    let socket_id = std::process::id();
    let cookie = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos() as u32;
    let mut options = SocketOptions::new(role, bind, socket_id, cookie);
    if let Some(peer) = peer {
        options = options.with_peer(peer);
    }
    let mut link = if role == PeerRole::Caller {
        SocketLink::connect(options, config.clone())?
    } else {
        SocketLink::bind(options, config.clone())?
    };
    let local_socket = link.local_addr()?;
    let local = local_socket.to_string();
    let _advertiser = if let Some(mut announcement) = build_beacon_announcement(x, role)? {
        announcement.beacon.port = local_socket.port();
        Some(BeaconAdvertiser::start(announcement)?)
    } else {
        None
    };
    let timeout = Duration::from_millis(timeout_ms);
    let mut deadline = Instant::now()
        .checked_add(timeout)
        .ok_or("timeout_ms is too large")?;
    link.handshake(remaining(deadline)?)?;
    if let Some(passphrase) = x.get("passphrase").and_then(Value::as_str) {
        link.negotiate_passphrase(passphrase, remaining(deadline)?)?;
    }
    deadline = Instant::now()
        .checked_add(timeout)
        .ok_or("timeout_ms is too large")?;
    let (bytes, packet_count) = if action == "send" {
        if let Some(ref data) = inline_payload {
            send_bytes(&mut link, data, &mut deadline, timeout, chunk_size)?
        } else {
            send(
                &mut link,
                field(x, "source")?,
                &mut deadline,
                timeout,
                chunk_size,
            )?
        }
    } else {
        receive(&mut link, field(x, "output")?, &mut deadline, timeout)?
    };
    let _ = link.send_shutdown();
    Ok(json!({
        "bytes": bytes,
        "packet_count": packet_count,
        "timeout_ms": timeout_ms,
        "latency_ms": config.latency_ms,
        "mtu": config.mtu,
        "fec_rows": config.fec.rows,
        "fec_cols": config.fec.cols,
        "overhead_percent": config.bandwidth_overhead_percent,
        "window_packets": config.send_window_packets,
        "late_drop": config.late_drop,
        "local_addr": local,
        "peer_addr": link.peer_addr().map(|a| a.to_string()),
        "datagrams_sent": link.datagrams_sent(),
        "datagrams_received": link.datagrams_received(),
    }))
}

/// CLI/RPC surface for encoded live packets. A capture packet sink and a
/// listener source use the same LiveLink wire path as this operation.
fn live_operation(x: &Value, action: &str) -> Result<Value, String> {
    let role = parse_role(x, if action == "live-send" { "caller" } else { "listener" })?;
    let bind =
        address(x, "bind")?.unwrap_or("0.0.0.0:0".parse().map_err(|e| format!("bind: {e}"))?);
    let peer = address(x, "peer")?;
    let passphrase = field(x, "passphrase")?;
    if passphrase.is_empty() {
        return Err("SRT passphrase is not configured".into());
    }
    let (config, timeout_ms) = parse_transport_config(x)?;
    let timeout = Duration::from_millis(timeout_ms);
    let mut link = LiveLink::open(role, bind, peer, passphrase, config, timeout)?;
    if action == "live-send" {
        let packets = x
            .get("packets")
            .and_then(Value::as_array)
            .ok_or("packets array required")?;
        let mut datagrams = 0usize;
        for packet in packets {
            let kind = packet
                .get("kind")
                .and_then(Value::as_u64)
                .and_then(|n| u8::try_from(n).ok())
                .ok_or("invalid packet kind")?;
            let pts_ms = packet
                .get("pts_ms")
                .and_then(Value::as_u64)
                .ok_or("missing pts_ms")?;
            let payload = base64::engine::general_purpose::STANDARD
                .decode(
                    packet
                        .get("payload_base64")
                        .and_then(Value::as_str)
                        .ok_or("missing payload_base64")?,
                )
                .map_err(|e| format!("invalid payload encoding: {e}"))?;
            datagrams += link.send(&LivePacket {
                kind,
                pts_ms,
                payload,
            })?;
        }
        Ok(json!({"packets": packets.len(), "datagrams": datagrams,
            "local_addr": link.local_addr()?.to_string()}))
    } else {
        let count = x
            .get("count")
            .and_then(Value::as_u64)
            .ok_or("count required")?;
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or("timeout is too large")?;
        let mut packets = Vec::new();
        let count = usize::try_from(count).map_err(|_| "count exceeds host address space")?;
        while packets.len() < count {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err("live receive timed out".into());
            }
            for packet in link.receive(left.min(Duration::from_millis(20)))? {
                packets.push(json!({"kind": packet.kind, "pts_ms": packet.pts_ms,
                    "payload_base64": base64::engine::general_purpose::STANDARD.encode(packet.payload)}));
            }
        }
        Ok(json!({"packets": packets, "local_addr": link.local_addr()?.to_string()}))
    }
}
