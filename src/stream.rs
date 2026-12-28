//! File transfer and encoded live packets over the owned reliable UDP link.

use crate::transport_srt::{FecMatrix, PeerRole, SocketLink, SocketOptions, TransportConfig};
use base64::Engine as _;
use serde_json::{json, Value};
use std::fs::File;
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// One encoded access unit of a live program. Payload bytes are already
/// encoded by the capture pipeline; the transport never substitutes a frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LivePacket {
    pub kind: u8,
    pub pts_ms: u64,
    pub payload: Vec<u8>,
}

/// A live program link. The caller decides when to reconnect by opening a
/// new link; no old sequence or cipher state survives that operation.
pub struct LiveLink {
    socket: SocketLink,
}

impl LiveLink {
    pub fn bind_socket(
        role: PeerRole,
        bind: SocketAddr,
        peer: Option<SocketAddr>,
        passphrase: &str,
        config: TransportConfig,
    ) -> Result<SocketLink, String> {
        if passphrase.is_empty() {
            return Err("live link requires a passphrase".into());
        }
        if matches!(role, PeerRole::Caller | PeerRole::Rendezvous) && peer.is_none() {
            return Err("peer address required for this role".into());
        }
        let mut random = [0u8; 8];
        getrandom::fill(&mut random).map_err(|e| format!("random link identity: {e}"))?;
        let mut options = SocketOptions::new(
            role,
            bind,
            u32::from_be_bytes(random[..4].try_into().map_err(|_| "identity")?),
            u32::from_be_bytes(random[4..].try_into().map_err(|_| "identity")?),
        );
        if let Some(peer) = peer {
            options = options.with_peer(peer);
        }
        if role == PeerRole::Caller {
            SocketLink::connect(options, config)
        } else {
            SocketLink::bind(options, config)
        }
    }

    pub fn from_established_socket(socket: SocketLink) -> Self {
        Self { socket }
    }

    pub fn from_bound_socket(
        mut socket: SocketLink,
        passphrase: &str,
        handshake_timeout: Duration,
        proof_timeout: Duration,
    ) -> Result<Self, String> {
        socket.handshake(handshake_timeout)?;
        socket.negotiate_passphrase(passphrase, proof_timeout)?;
        Ok(Self { socket })
    }

    pub fn open(
        role: PeerRole,
        bind: SocketAddr,
        peer: Option<SocketAddr>,
        passphrase: &str,
        config: TransportConfig,
        timeout: Duration,
    ) -> Result<Self, String> {
        let socket = Self::bind_socket(role, bind, peer, passphrase, config)?;
        Self::from_bound_socket(socket, passphrase, timeout, timeout)
    }

    pub fn send(&mut self, packet: &LivePacket) -> Result<usize, String> {
        // Pump acknowledgements and loss requests even on a one-way output
        // without blocking or starving behind heavy retransmission flushes.
        // Surface ICMP peer-unreachable resets before sending the next packet
        // so established live streams fail over immediately when the peer closes.
        self.socket.pump_live()?;
        let mut bytes = Vec::with_capacity(9 + packet.payload.len());
        bytes.push(packet.kind);
        bytes.extend_from_slice(&packet.pts_ms.to_be_bytes());
        bytes.extend_from_slice(&packet.payload);
        let needed = self.socket.link().packets_needed(bytes.len())?;
        let config = self.socket.link().config();
        let wait = Duration::from_millis(
            (config.latency_ms as u64)
                .saturating_mul(4)
                .max(1_000)
                .min(config.peer_idle_timeout_ms),
        );
        self.socket.wait_for_send_room(needed, wait)?;
        let sent = self.socket.send_message(&bytes)?;
        self.socket.pump_live()?;
        Ok(sent)
    }

    pub fn receive(&mut self, timeout: Duration) -> Result<Vec<LivePacket>, String> {
        self.socket
            .receive_live(timeout)?
            .into_iter()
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
        self.socket.local_addr()
    }
    pub fn drain(&mut self, timeout: Duration) -> Result<(), String> {
        self.socket.drain_unacknowledged(timeout)
    }
    pub fn peer_is_idle(&self) -> bool {
        self.socket.peer_is_idle()
    }

    /// Drain immediately available control/data datagrams without blocking,
    /// updating peer activity timestamps and surfacing ICMP peer-unreachable
    /// resets promptly.
    pub fn pump_live(&mut self) -> Result<(), String> {
        self.socket.pump_live()
    }

    /// The round-trip time the last acknowledgement on this link measured,
    /// in milliseconds. `None` until an acknowledgement has arrived.
    pub fn network_rtt_ms(&self) -> Option<u64> {
        self.socket.network_rtt_ms()
    }

    pub fn wire_telemetry(&self) -> (Option<f64>, Option<f64>, Option<f64>, f64) {
        self.socket.wire_telemetry()
    }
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
                        for followup in link.receive_after_file_ack(wait)? {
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

/// Transfer one file across a caller, listener, or rendezvous link.
pub fn operation(x: &Value) -> Result<Value, String> {
    let action = field(x, "action")?;
    if matches!(action, "live-send" | "live-receive") {
        return live_operation(x, action);
    }
    let role = match x
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or(if action == "send" {
            "caller"
        } else {
            "listener"
        }) {
        "caller" => PeerRole::Caller,
        "listener" => PeerRole::Listener,
        "rendezvous" => PeerRole::Rendezvous,
        _ => return Err("invalid role".into()),
    };
    if !matches!(action, "send" | "receive" | "listen") {
        return Err("invalid action".into());
    }
    let bind = address(x, "bind")?.unwrap_or_else(|| "0.0.0.0:0".parse().expect("static address"));
    let peer = address(x, "peer")?;
    if matches!(role, PeerRole::Caller | PeerRole::Rendezvous) && peer.is_none() {
        return Err("peer is required".into());
    }
    let number = |name: &str, default: u64| -> Result<u64, String> {
        match x.get(name) {
            None => Ok(default),
            Some(v) => v.as_u64().ok_or_else(|| format!("invalid {name}")),
        }
    };
    let timeout_ms = number("timeout_ms", 30_000)?;
    let latency = u32::try_from(number("latency_ms", 200)?).map_err(|_| "invalid latency_ms")?;
    let mtu = u16::try_from(number("mtu", 1400)?).map_err(|_| "MTU exceeds handshake field")?;
    let window = u32::try_from(number("window_packets", 256)?)
        .map_err(|_| "window_packets exceeds handshake field")?;
    let config = TransportConfig::new(
        latency,
        timeout_ms,
        usize::from(mtu),
        0,
        FecMatrix::new(2, 2)?,
        window as usize,
    )?;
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
    if action == "send" {
        let path = field(x, "source")?;
        if std::path::Path::new(path)
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err("source path must not traverse '..'".into());
        }
        let media = std::fs::metadata(path).map_err(|e| format!("{path}: {e}"))?;
        if !media.is_file() || media.len() == 0 {
            return Err("source must be a nonempty file".into());
        }
    } else {
        let path = field(x, "output")?;
        if std::path::Path::new(path)
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err("output path must not traverse '..'".into());
        }
        if std::fs::symlink_metadata(path).is_ok() {
            return Err("output already exists".into());
        }
        if bind.port() == 0 && role != PeerRole::Caller {
            return Err("receive requires a reachable bind port".into());
        }
    }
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
        SocketLink::connect(options, config)?
    } else {
        SocketLink::bind(options, config)?
    };
    let local = link.local_addr()?.to_string();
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
        send(
            &mut link,
            field(x, "source")?,
            &mut deadline,
            timeout,
            chunk_size,
        )?
    } else {
        receive(&mut link, field(x, "output")?, &mut deadline, timeout)?
    };
    Ok(
        json!({"bytes": bytes, "packet_count": packet_count, "timeout_ms": timeout_ms, "local_addr": local,
        "peer_addr": link.peer_addr().map(|a| a.to_string()), "datagrams_sent": link.datagrams_sent(),
        "datagrams_received": link.datagrams_received()}),
    )
}

/// CLI/RPC surface for encoded live packets. A capture packet sink and a
/// listener source use the same LiveLink wire path as this operation.
fn live_operation(x: &Value, action: &str) -> Result<Value, String> {
    let role = match x
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or(if action == "live-send" {
            "caller"
        } else {
            "listener"
        }) {
        "caller" => PeerRole::Caller,
        "listener" => PeerRole::Listener,
        "rendezvous" => PeerRole::Rendezvous,
        _ => return Err("invalid role".into()),
    };
    let bind =
        address(x, "bind")?.unwrap_or("0.0.0.0:0".parse().map_err(|e| format!("bind: {e}"))?);
    let peer = address(x, "peer")?;
    let passphrase = field(x, "passphrase")?;
    if passphrase.is_empty() {
        return Err("SRT passphrase is not configured".into());
    }
    let number = |name: &str, default: u64| -> Result<u64, String> {
        match x.get(name) {
            None => Ok(default),
            Some(v) => v.as_u64().ok_or_else(|| format!("invalid {name}")),
        }
    };
    let timeout_ms = number("timeout_ms", 30_000)?;
    let timeout = Duration::from_millis(timeout_ms);
    let latency = u32::try_from(number("latency_ms", 200)?).map_err(|_| "invalid latency_ms")?;
    let mtu = usize::try_from(number("mtu", 1400)?).map_err(|_| "invalid mtu")?;
    let window =
        usize::try_from(number("window_packets", 256)?).map_err(|_| "invalid window_packets")?;
    let config = TransportConfig::new(latency, timeout_ms, mtu, 0, FecMatrix::new(2, 2)?, window)?;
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
                return Err(format!(
                    "live receive timed out (got={}/{count}, rx_dgrams={}, tx_dgrams={}, discarded={}, base_seq={}, highest_seq={}, buf_len={}, missing={:?}, peer={:?})",
                    packets.len(),
                    link.socket.datagrams_received(),
                    link.socket.datagrams_sent(),
                    link.socket.discarded_datagrams(),
                    link.socket.link().receiver().base_sequence(),
                    link.socket.link().receiver().highest_sequence(),
                    link.socket.link().receiver().len(),
                    link.socket.link().receiver().missing_ranges(),
                    link.socket.peer_addr(),
                ));
            }
            for packet in link.receive(left.min(Duration::from_millis(20)))? {
                packets.push(json!({"kind": packet.kind, "pts_ms": packet.pts_ms,
                    "payload_base64": base64::engine::general_purpose::STANDARD.encode(packet.payload)}));
            }
        }
        Ok(json!({"packets": packets, "local_addr": link.local_addr()?.to_string()}))
    }
}
