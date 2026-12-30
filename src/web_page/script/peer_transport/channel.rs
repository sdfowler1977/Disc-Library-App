//! In-house framing for the peer data channel.
//!
//! Data channel messages travel inside an SCTP-style packet: a common header
//! with a CRC-32c checksum followed by DATA chunks. The channel is opened with
//! a data channel establishment message and then carries the application
//! payload.

/// The payload protocol identifier of a data channel establishment message.
const PPID_ESTABLISHMENT: u32 = 51;
/// The payload protocol identifier of a UTF-8 text message.
const PPID_TEXT: u32 = 53;
/// The payload protocol identifier of a binary message.
const PPID_BINARY: u32 = 54;
/// The payload protocol identifier of a structured message.
const PPID_JSON: u32 = 55;

const SCTP_SOURCE_PORT: u16 = 5000;
const SCTP_DESTINATION_PORT: u16 = 5000;

/// The kind of payload a data channel message carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PayloadKind {
    /// UTF-8 text.
    Text,
    /// An opaque byte string.
    Binary,
    /// A structured value carried as JSON text.
    Json,
}

/// The description of a data channel carried by an establishment message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ChannelDescription {
    pub(crate) id: u16,
    pub(crate) label: String,
    pub(crate) protocol: String,
    pub(crate) ordered: bool,
}

/// A message read out of a data channel packet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChannelMessage {
    /// The peer opened a data channel.
    Open(ChannelDescription),
    /// The peer acknowledged the establishment of a data channel.
    Ack { id: u16 },
    /// The peer closed a data channel.
    Close { id: u16 },
    /// The peer sent data on an open data channel.
    Data {
        id: u16,
        payload: Vec<u8>,
        kind: PayloadKind,
    },
}

/// The four-byte verification tag that binds a packet to an authenticated
/// session.
pub(crate) type VerificationTag = [u8; 4];

/// CRC-32c (Castagnoli), the checksum an SCTP common header carries.
fn crc32c(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
        }
    }
    !crc
}

/// Build an SCTP packet carrying one DATA chunk.
fn build_packet(tag: &VerificationTag, stream: u16, sequence: u16, ppid: u32, payload: &[u8]) -> Vec<u8> {
    let chunk_len = 16 + payload.len();
    let mut packet = Vec::with_capacity(12 + chunk_len);
    packet.extend_from_slice(&SCTP_SOURCE_PORT.to_be_bytes());
    packet.extend_from_slice(&SCTP_DESTINATION_PORT.to_be_bytes());
    packet.extend_from_slice(tag);
    packet.extend_from_slice(&[0, 0, 0, 0]); // checksum placeholder
    packet.push(0); // DATA chunk
    packet.push(0); // chunk flags
    packet.extend_from_slice(&(chunk_len as u16).to_be_bytes());
    packet.extend_from_slice(&(sequence as u32).to_be_bytes()); // transmission sequence number
    packet.extend_from_slice(&stream.to_be_bytes()); // stream identifier
    packet.extend_from_slice(&sequence.to_be_bytes()); // stream sequence number
    packet.extend_from_slice(&ppid.to_be_bytes());
    packet.extend_from_slice(payload);
    let checksum = crc32c(&packet);
    packet[8..12].copy_from_slice(&checksum.to_be_bytes());
    packet
}

/// Frame an establishment message that opens a data channel.
pub(crate) fn frame_open(tag: &VerificationTag, channel: &ChannelDescription) -> Vec<u8> {
    let payload = format!(
        "{{\"type\":\"open\",\"label\":{},\"id\":{},\"protocol\":{},\"ordered\":{}}}",
        json_string(&channel.label),
        channel.id,
        json_string(&channel.protocol),
        if channel.ordered { "true" } else { "false" }
    );
    build_packet(tag, channel.id, 0, PPID_ESTABLISHMENT, payload.as_bytes())
}

/// Frame the acknowledgement of a data channel establishment.
pub(crate) fn frame_ack(tag: &VerificationTag, id: u16) -> Vec<u8> {
    let payload = format!("{{\"type\":\"ack\",\"id\":{id}}}");
    build_packet(tag, id, 0, PPID_ESTABLISHMENT, payload.as_bytes())
}

/// Frame the notice that a data channel is gone.
pub(crate) fn frame_close(tag: &VerificationTag, id: u16) -> Vec<u8> {
    let payload = format!("{{\"type\":\"close\",\"id\":{id}}}");
    build_packet(tag, id, 0, PPID_ESTABLISHMENT, payload.as_bytes())
}

/// Frame an application payload sent on an open data channel.
pub(crate) fn frame_data(
    tag: &VerificationTag,
    channel: &ChannelDescription,
    sequence: u16,
    payload: &[u8],
    kind: PayloadKind,
) -> Vec<u8> {
    let ppid = match kind {
        PayloadKind::Text => PPID_TEXT,
        PayloadKind::Binary => PPID_BINARY,
        PayloadKind::Json => PPID_JSON,
    };
    build_packet(tag, channel.id, sequence, ppid, payload)
}

/// Parse an SCTP packet into the messages it carries.
pub(crate) fn parse_packet(packet: &[u8]) -> Result<Vec<ChannelMessage>, String> {
    if packet.len() < 12 {
        return Err("A data channel packet is shorter than its header".into());
    }
    let mut expected = [0u8; 4];
    expected.copy_from_slice(&packet[8..12]);
    let mut checked = packet.to_vec();
    checked[8..12].copy_from_slice(&[0, 0, 0, 0]);
    if crc32c(&checked) != u32::from_be_bytes(expected) {
        return Err("A data channel packet failed its checksum".into());
    }
    let mut messages = Vec::new();
    let mut offset = 12usize;
    while offset + 4 <= packet.len() {
        let chunk_type = packet[offset];
        let chunk_len =
            u16::from_be_bytes(packet[offset + 2..offset + 4].try_into().unwrap()) as usize;
        if chunk_len < 4 || offset + chunk_len > packet.len() {
            return Err("A data channel chunk is truncated".into());
        }
        if chunk_type == 0 && chunk_len >= 16 {
            let stream = u16::from_be_bytes(packet[offset + 8..offset + 10].try_into().unwrap());
            let ppid = u32::from_be_bytes(packet[offset + 12..offset + 16].try_into().unwrap());
            let payload = &packet[offset + 16..offset + chunk_len];
            match ppid {
                PPID_ESTABLISHMENT => {
                    let text = std::str::from_utf8(payload)
                        .map_err(|_| "A channel establishment message is not UTF-8".to_string())?;
                    messages.push(parse_establishment(text)?);
                }
                PPID_TEXT => {
                    messages.push(ChannelMessage::Data {
                        id: stream,
                        payload: payload.to_vec(),
                        kind: PayloadKind::Text,
                    });
                }
                PPID_BINARY => {
                    messages.push(ChannelMessage::Data {
                        id: stream,
                        payload: payload.to_vec(),
                        kind: PayloadKind::Binary,
                    });
                }
                PPID_JSON => {
                    messages.push(ChannelMessage::Data {
                        id: stream,
                        payload: payload.to_vec(),
                        kind: PayloadKind::Json,
                    });
                }
                other => {
                    return Err(format!("A data channel message used unknown payload type {other}"));
                }
            }
        }
        offset += chunk_len;
    }
    Ok(messages)
}

/// Parse a channel establishment message.
fn parse_establishment(text: &str) -> Result<ChannelMessage, String> {
    let object = parse_json(text)
        .ok_or_else(|| "A channel establishment message is not valid JSON".to_string())?;
    let fields = match object {
        JsonValue::Object(fields) => fields,
        _ => return Err("A channel establishment message is not an object".into()),
    };
    let mut label = String::new();
    let mut protocol = String::new();
    let mut id = 0u64;
    let mut ordered = true;
    let mut kind = String::new();
    for (key, value) in fields {
        match (key.as_str(), value) {
            ("type", JsonValue::Str(v)) => kind = v,
            ("label", JsonValue::Str(v)) => label = v,
            ("protocol", JsonValue::Str(v)) => protocol = v,
            ("id", JsonValue::Number(v)) => id = v.max(0.0) as u64,
            ("ordered", JsonValue::Bool(v)) => ordered = v,
            _ => {}
        }
    }
    if id > u16::MAX as u64 {
        return Err("A channel establishment message carries an out of range channel id".into());
    }
    match kind.as_str() {
        "open" => Ok(ChannelMessage::Open(ChannelDescription {
            id: id as u16,
            label,
            protocol,
            ordered,
        })),
        "ack" => Ok(ChannelMessage::Ack { id: id as u16 }),
        "close" => Ok(ChannelMessage::Close { id: id as u16 }),
        other => Err(format!(
            "A channel establishment message used unknown type {other}"
        )),
    }
}

/// Quote a string as a JSON literal.
fn json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A parsed JSON value, enough for a flat channel establishment message.
#[derive(Debug)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

/// Parse one JSON value from `text`.
fn parse_json(text: &str) -> Option<JsonValue> {
    let bytes: Vec<char> = text.chars().collect();
    let mut pos = 0usize;
    let value = parse_json_value(&bytes, &mut pos)?;
    skip_json_space(&bytes, &mut pos);
    if pos != bytes.len() {
        return None;
    }
    Some(value)
}

fn skip_json_space(bytes: &[char], pos: &mut usize) {
    while *pos < bytes.len() && bytes[*pos].is_whitespace() {
        *pos += 1;
    }
}

fn parse_json_value(bytes: &[char], pos: &mut usize) -> Option<JsonValue> {
    skip_json_space(bytes, pos);
    let ch = *bytes.get(*pos)?;
    match ch {
        'n' => {
            expect(bytes, pos, "null")?;
            Some(JsonValue::Null)
        }
        't' => {
            expect(bytes, pos, "true")?;
            Some(JsonValue::Bool(true))
        }
        'f' => {
            expect(bytes, pos, "false")?;
            Some(JsonValue::Bool(false))
        }
        '"' => parse_json_string(bytes, pos).map(JsonValue::Str),
        '[' => {
            *pos += 1;
            let mut items = Vec::new();
            skip_json_space(bytes, pos);
            if bytes.get(*pos) == Some(&']') {
                *pos += 1;
                return Some(JsonValue::Array(items));
            }
            loop {
                items.push(parse_json_value(bytes, pos)?);
                skip_json_space(bytes, pos);
                match bytes.get(*pos)? {
                    ',' => {
                        *pos += 1;
                    }
                    ']' => {
                        *pos += 1;
                        break;
                    }
                    _ => return None,
                }
            }
            Some(JsonValue::Array(items))
        }
        '{' => {
            *pos += 1;
            let mut fields = Vec::new();
            skip_json_space(bytes, pos);
            if bytes.get(*pos) == Some(&'}') {
                *pos += 1;
                return Some(JsonValue::Object(fields));
            }
            loop {
                skip_json_space(bytes, pos);
                let key = parse_json_string(bytes, pos)?;
                skip_json_space(bytes, pos);
                if bytes.get(*pos) != Some(&':') {
                    return None;
                }
                *pos += 1;
                let value = parse_json_value(bytes, pos)?;
                fields.push((key, value));
                skip_json_space(bytes, pos);
                match bytes.get(*pos)? {
                    ',' => {
                        *pos += 1;
                    }
                    '}' => {
                        *pos += 1;
                        break;
                    }
                    _ => return None,
                }
            }
            Some(JsonValue::Object(fields))
        }
        _ => {
            let start = *pos;
            while *pos < bytes.len()
                && (bytes[*pos].is_ascii_digit()
                    || matches!(bytes[*pos], '-' | '+' | '.' | 'e' | 'E'))
            {
                *pos += 1;
            }
            if start == *pos {
                return None;
            }
            let text: String = bytes[start..*pos].iter().collect();
            text.parse::<f64>().ok().map(JsonValue::Number)
        }
    }
}

fn expect(bytes: &[char], pos: &mut usize, word: &str) -> Option<()> {
    for expected in word.chars() {
        if bytes.get(*pos) != Some(&expected) {
            return None;
        }
        *pos += 1;
    }
    Some(())
}

fn parse_json_string(bytes: &[char], pos: &mut usize) -> Option<String> {
    if bytes.get(*pos) != Some(&'"') {
        return None;
    }
    *pos += 1;
    let mut out = String::new();
    loop {
        let ch = *bytes.get(*pos)?;
        *pos += 1;
        match ch {
            '"' => break,
            '\\' => {
                let escaped = *bytes.get(*pos)?;
                *pos += 1;
                match escaped {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'b' => out.push('\u{8}'),
                    'f' => out.push('\u{c}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let mut code = 0u32;
                        for _ in 0..4 {
                            let digit = *bytes.get(*pos)?;
                            *pos += 1;
                            code = code * 16 + digit.to_digit(16)?;
                        }
                        out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                    }
                    _ => return None,
                }
            }
            other => out.push(other),
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32c_matches_known_vectors() {
        assert_eq!(crc32c(b""), 0x0000_0000);
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    }

    #[test]
    fn establishment_messages_round_trip() {
        let tag = [1u8, 2, 3, 4];
        let channel = ChannelDescription {
            id: 7,
            label: "captions \"quoted\"".into(),
            protocol: "json".into(),
            ordered: true,
        };
        let packet = frame_open(&tag, &channel);
        let messages = parse_packet(&packet).unwrap();
        assert_eq!(
            messages,
            vec![ChannelMessage::Open(ChannelDescription {
                id: 7,
                label: "captions \"quoted\"".into(),
                protocol: "json".into(),
                ordered: true,
            })]
        );
    }

    #[test]
    fn acknowledgement_and_close_round_trip() {
        let tag = [4u8, 3, 2, 1];
        let messages = parse_packet(&frame_ack(&tag, 5)).unwrap();
        assert_eq!(messages, vec![ChannelMessage::Ack { id: 5 }]);
        let messages = parse_packet(&frame_close(&tag, 6)).unwrap();
        assert_eq!(messages, vec![ChannelMessage::Close { id: 6 }]);
    }

    #[test]
    fn data_messages_round_trip() {
        let tag = [9u8, 8, 7, 6];
        let channel = ChannelDescription {
            id: 2,
            label: "telemetry".into(),
            protocol: String::new(),
            ordered: true,
        };
        let packet = frame_data(&tag, &channel, 3, b"hello-rtc", PayloadKind::Text);
        let messages = parse_packet(&packet).unwrap();
        assert_eq!(
            messages,
            vec![ChannelMessage::Data {
                id: 2,
                payload: b"hello-rtc".to_vec(),
                kind: PayloadKind::Text,
            }]
        );
    }

    #[test]
    fn a_corrupted_packet_is_rejected() {
        let tag = [1u8, 2, 3, 4];
        let channel = ChannelDescription {
            id: 1,
            label: "x".into(),
            protocol: String::new(),
            ordered: true,
        };
        let mut packet = frame_data(&tag, &channel, 0, b"payload", PayloadKind::Binary);
        let last = packet.len() - 1;
        packet[last] ^= 0x01;
        assert!(parse_packet(&packet).is_err());
    }
}
