//! Authenticated loopback control. HTTP authentication and listener lifetime
//! belong to net; this endpoint exposes only the live Studio commands.
use crate::net::{self, App, Io, R};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Default WebSocket command payload bound in Standard/Performance modes.
/// Runtime-configurable via `studio.remote_max_command_bytes` (CLI & UI);
/// `0` or YOLO resource mode disables the cap.
pub const DEFAULT_MAX_COMMAND_BYTES: usize = 64 * 1024;

/// Resolve the active WebSocket command byte ceiling.
/// Returns `None` (uncapped) in YOLO resource mode or when `configured_bytes == 0`.
pub fn effective_max_command_bytes(configured_bytes: u64, yolo: bool) -> Option<usize> {
    if yolo || configured_bytes == 0 {
        None
    } else {
        usize::try_from(configured_bytes).ok()
    }
}

fn response(app: &dyn App, bytes: &[u8]) -> Value {
    let mut id = Value::Null;
    let result = (|| -> Result<Value, (i32, String)> {
        net::check_no_duplicate_keys(bytes).map_err(|e| (-32600, e))?;
        let request: Value = serde_json::from_slice(bytes).map_err(|e| (-32700, e.to_string()))?;
        if request["jsonrpc"] != "2.0" || !(request["id"].is_string() || request["id"].is_number())
        {
            return Err((-32600, "Expected a JSON-RPC request with an id".into()));
        }
        id = request["id"].clone();
        let params = request.get("params").cloned().unwrap_or_else(|| json!({}));
        let method = request["method"].as_str().unwrap_or("");
        match method {
            "studio_status" | "studio_events" | "studio_hotkey" | "studio_camera"
            | "capture_start" | "capture_stop" | "capture_pause" | "capture_resume"
            | "stream_start" | "stream_stop" | "scene_switch" | "studio_transition"
            | "audio_mute" | "audio_solo" | "audio_gain"
            | "audio_balance" | "audio_mono_downmix" | "audio_sync_offset"
            | "audio_source_mix" => {}
            "scene_collections"
                if matches!(
                    params["action"].as_str(),
                    Some(
                        "list" | "profiles_list" | "switch" | "profiles_apply" | "profiles_switch"
                    )
                ) && params.get("directory").is_none()
                    && params.get("input").is_none() => {}
            _ => return Err((-32601, "Unknown Studio command".into())),
        }
        net::command_checked(app, method, &params).map_err(|(code, error)| (code as i32, error))
    })();
    match result {
        Ok(value) => json!({"jsonrpc":"2.0","id":id,"result":value}),
        Err((code, message)) => {
            json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
        }
    }
}

fn send(socket: &mut TcpStream, opcode: u8, payload: &[u8]) -> R<()> {
    let mut header = vec![0x80 | opcode];
    match payload.len() {
        n @ 0..=125 => header.push(n as u8),
        n @ 126..=65535 => {
            header.push(126);
            header.extend_from_slice(&(n as u16).to_be_bytes());
        }
        n => {
            header.push(127);
            header.extend_from_slice(&(n as u64).to_be_bytes());
        }
    }
    socket.write_all(&header).s()?;
    socket.write_all(payload).s()
}

fn close(socket: &mut TcpStream, payload: &[u8]) -> R<()> {
    // Reject oversized commands as soon as their length is known. Closing
    // with unread data can reset TCP on Windows between the header and the
    // status code. Send the entire control frame, half-close, then discard
    // in-flight bytes without allocating for the peer's declared length.
    debug_assert!(payload.len() <= 125);
    let mut frame = [0u8; 127];
    frame[0] = 0x88;
    frame[1] = payload.len() as u8;
    frame[2..2 + payload.len()].copy_from_slice(payload);
    socket.write_all(&frame[..2 + payload.len()]).s()?;
    socket.shutdown(std::net::Shutdown::Write).s()?;
    let deadline = Instant::now() + Duration::from_secs(1);
    let mut discard = [0u8; 8192];
    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        if remaining.is_zero() || socket.set_read_timeout(Some(remaining)).is_err() {
            break;
        }
        match socket.read(&mut discard) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
    }
    Ok(())
}

struct Input<'a> {
    socket: TcpStream,
    pending: &'a [u8],
    live: &'a AtomicBool,
    deadline: Option<Instant>,
}

impl Read for Input<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        while self.live.load(Ordering::Acquire) {
            if self.deadline.is_some_and(|end| Instant::now() >= end) {
                return Err(io::ErrorKind::TimedOut.into());
            }
            if !self.pending.is_empty() {
                return self.pending.read(bytes);
            }
            match self.socket.read(bytes) {
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
                {
                    continue
                }
                result => return result,
            }
        }
        Ok(0)
    }
}

pub fn serve(
    app: &dyn App,
    mut socket: TcpStream,
    nonce: &str,
    pending: &[u8],
    live: &AtomicBool,
) -> R<()> {
    let challenge = format!("{nonce}258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
    let accept = STANDARD.encode(crate::aacs::sha1(challenge.as_bytes()));
    write!(socket, "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n").s()?;
    socket.set_read_timeout(Some(Duration::from_secs(1))).s()?;
    socket.set_nodelay(true).s()?;
    let mut input = Input {
        socket,
        pending,
        live,
        deadline: None,
    };
    let mut message = Vec::new();
    let mut fragmented = false;
    let code: u16 = loop {
        let mut header = [0u8; 2];
        if input.read(&mut header[..1]).s()? == 0 {
            return Ok(());
        }
        input
            .deadline
            .get_or_insert_with(|| Instant::now() + Duration::from_secs(30));
        input.read_exact(&mut header[1..]).s()?;
        let fin = header[0] & 128 != 0;
        let op = header[0] & 15;
        let short = header[1] & 127;
        if header[0] & 0x70 != 0 || header[1] & 128 == 0 || (op >= 8 && (!fin || short > 125)) {
            break 1002;
        }
        let size = match short {
            126 => {
                let mut bytes = [0; 2];
                input.read_exact(&mut bytes).s()?;
                let n = u16::from_be_bytes(bytes);
                if n < 126 {
                    break 1002;
                }
                u64::from(n)
            }
            127 => {
                let mut bytes = [0; 8];
                input.read_exact(&mut bytes).s()?;
                let n = u64::from_be_bytes(bytes);
                if n <= 65535 || n >> 63 != 0 {
                    break 1002;
                }
                n
            }
            n => u64::from(n),
        };
        let limit = effective_max_command_bytes(
            app.remote_max_command_bytes(),
            crate::memory_budget::shared_config().mode.is_yolo(),
        );
        let Ok(size_usize) = usize::try_from(size) else {
            break 1009;
        };
        if !matches!(op, 0 | 1 | 2 | 8 | 9 | 10) || (op < 8 && (op == 0) != fragmented) {
            break 1002;
        }
        if op == 2 {
            break 1003;
        }
        // Control frames are independent of the JSON command budget.
        if op < 8 && limit.is_some_and(|max| message.len().saturating_add(size_usize) > max) {
            break 1009;
        }
        let mut mask = [0u8; 4];
        input.read_exact(&mut mask).s()?;
        // Grow only for bytes actually received, even in uncapped mode.
        let mut control = Vec::new();
        let body = if op < 8 { &mut message } else { &mut control };
        let mut chunk = [0u8; 8192];
        let mut offset = 0;
        while offset < size_usize {
            let len = chunk.len().min(size_usize - offset);
            input.read_exact(&mut chunk[..len]).s()?;
            if body.try_reserve(len).is_err() {
                return close(&mut input.socket, &1009u16.to_be_bytes());
            }
            body.extend(chunk[..len].iter().enumerate().map(|(i, b)| b ^ mask[(i + offset) % 4]));
            offset += len;
        }
        if !live.load(Ordering::Acquire) {
            break 1001;
        }
        match op {
            8 => {
                if body.len() == 1 {
                    break 1002;
                }
                if body.len() >= 2 {
                    let code = u16::from_be_bytes([body[0], body[1]]);
                    if !matches!(code, 1000..=1003 | 1007..=1014 | 3000..=4999) {
                        break 1002;
                    }
                    if std::str::from_utf8(&body[2..]).is_err() {
                        break 1007;
                    }
                }
                return close(&mut input.socket, body);
            }
            9 => send(&mut input.socket, 10, body)?,
            10 => {}
            0 | 1 => {
                fragmented = !fin;
                if fin {
                    if std::str::from_utf8(&message).is_err() {
                        break 1007;
                    }
                    let reply = response(app, &message);
                    send(&mut input.socket, 1, reply.to_string().as_bytes())?;
                    message = Vec::new();
                }
            }
            _ => break 1002,
        }
        if !fragmented {
            input.deadline = None;
        }
    };
    close(&mut input.socket, &code.to_be_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_limit_is_configurable_and_uncapped_in_yolo_or_zero() {
        assert_eq!(
            effective_max_command_bytes(DEFAULT_MAX_COMMAND_BYTES as u64, false),
            Some(64 * 1024)
        );
        assert_eq!(effective_max_command_bytes(512 * 1024, false), Some(512 * 1024));
        assert_eq!(effective_max_command_bytes(0, false), None);
        assert_eq!(
            effective_max_command_bytes(DEFAULT_MAX_COMMAND_BYTES as u64, true),
            None
        );
        assert_eq!(effective_max_command_bytes(1024, true), None);
    }
}
