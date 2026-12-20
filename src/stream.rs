//! File transfer over the owned reliable UDP link.

use crate::transport_srt::{FecMatrix, PeerRole, SocketLink, SocketOptions, TransportConfig};
use serde_json::{json, Value};
use std::fs::File;
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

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

/// Transfer one file across a caller, listener, or rendezvous link.
pub fn operation(x: &Value) -> Result<Value, String> {
    let action = field(x, "action")?;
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
    let chunk_size = config
        .max_payload_size()
        .checked_sub(9)
        .filter(|s| *s > 0)
        .ok_or("datagram too small")?;
    if action == "send" {
        let path = field(x, "source")?;
        let media = std::fs::metadata(path).map_err(|e| format!("{path}: {e}"))?;
        if !media.is_file() || media.len() == 0 {
            return Err("source must be a nonempty file".into());
        }
    } else {
        let path = field(x, "output")?;
        if std::path::Path::new(path).exists() {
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
