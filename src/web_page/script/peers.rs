//! Full WebRTC `RTCPeerConnection` with pure-Rust RFC 4566/8866 SDP,
//! RFC 5389/8445 STUN/ICE connectivity checks (HMAC-SHA1 MESSAGE-INTEGRITY +
//! CRC-32 FINGERPRINT) and the DTLS 1.2 secure transport the peer connection
//! runs over.
use super::*;
use crate::web_page::script::peer_transport::{self, channel, handshake};
use std::net::{IpAddr, SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

/// The wait an uncapped runtime allows a connectivity probe before it gives
/// up.
///
/// A runtime without a configured budget is not limited by an operational
/// cap, but a probe against a peer that never answers still has to end, so
/// the wait falls back to this bound instead of a configured limit.
const UNCAPPED_PROBE_BOUND: Duration = Duration::from_secs(300);

mod rtc {
    use super::*;

    const STUN_MAGIC_COOKIE: u32 = 0x2112_A442;
    const STUN_BINDING_REQUEST: u16 = 0x0001;
    const STUN_BINDING_RESPONSE: u16 = 0x0101;
    const STUN_ATTR_USERNAME: u16 = 0x0006;
    const STUN_ATTR_MESSAGE_INTEGRITY: u16 = 0x0008;
    const STUN_ATTR_XOR_MAPPED_ADDRESS: u16 = 0x0020;
    const STUN_ATTR_PRIORITY: u16 = 0x0024;
    const STUN_ATTR_USE_CANDIDATE: u16 = 0x0025;
    const STUN_ATTR_FINGERPRINT: u16 = 0x8028;

    pub(super) fn random_bytes<const N: usize>() -> Result<[u8; N], String> {
        let mut buf = [0u8; N];
        getrandom::fill(&mut buf).map_err(|e| format!("CSPRNG failed: {e}"))?;
        Ok(buf)
    }

    pub(super) fn random_alnum(len: usize) -> Result<String, String> {
        const ALPHABET: &[u8] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        let mut raw = vec![0u8; len];
        getrandom::fill(&mut raw).map_err(|e| format!("CSPRNG failed: {e}"))?;
        Ok(raw
            .into_iter()
            .map(|b| ALPHABET[(b as usize) % ALPHABET.len()] as char)
            .collect())
    }

    fn sha1(data: &[u8]) -> [u8; 20] {
        let mut h: [u32; 5] = [
            0x6745_2301,
            0xEFCD_AB89,
            0x98BA_DCFE,
            0x1032_5476,
            0xC3D2_E1F0,
        ];
        let mut msg = data.to_vec();
        let bit_len = (data.len() as u64) * 8;
        msg.push(0x80);
        while (msg.len() % 64) != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in msg.chunks_exact(64) {
            let mut w = [0u32; 80];
            for i in 0..16 {
                w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
            }
            for i in 16..80 {
                w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
            }
            let [mut a, mut b, mut c, mut d, mut e] = h;
            for (i, &wi) in w.iter().enumerate() {
                let (f, k) = match i {
                    0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                    20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                    40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                    _ => (b ^ c ^ d, 0xCA62_C1D6),
                };
                let temp = a
                    .rotate_left(5)
                    .wrapping_add(f)
                    .wrapping_add(e)
                    .wrapping_add(k)
                    .wrapping_add(wi);
                e = d;
                d = c;
                c = b.rotate_left(30);
                b = a;
                a = temp;
            }
            h[0] = h[0].wrapping_add(a);
            h[1] = h[1].wrapping_add(b);
            h[2] = h[2].wrapping_add(c);
            h[3] = h[3].wrapping_add(d);
            h[4] = h[4].wrapping_add(e);
        }
        let mut out = [0u8; 20];
        for (i, word) in h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn hmac_sha1(key: &[u8], data: &[u8]) -> [u8; 20] {
        let mut k = [0u8; 64];
        if key.len() > 64 {
            k[..20].copy_from_slice(&sha1(key));
        } else {
            k[..key.len()].copy_from_slice(key);
        }
        let mut ipad = [0x36u8; 64];
        let mut opad = [0x5cu8; 64];
        for i in 0..64 {
            ipad[i] ^= k[i];
            opad[i] ^= k[i];
        }
        let mut inner = Vec::with_capacity(64 + data.len());
        inner.extend_from_slice(&ipad);
        inner.extend_from_slice(data);
        let h1 = sha1(&inner);
        let mut outer = [0u8; 84];
        outer[..64].copy_from_slice(&opad);
        outer[64..].copy_from_slice(&h1);
        sha1(&outer)
    }

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn stun_push_attr(buf: &mut Vec<u8>, kind: u16, val: &[u8]) {
        buf.extend_from_slice(&kind.to_be_bytes());
        buf.extend_from_slice(&(val.len() as u16).to_be_bytes());
        buf.extend_from_slice(val);
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    }

    fn stun_finalize(pkt: &mut Vec<u8>, key: &[u8]) {
        let body_with_mi = (pkt.len() - 20 + 24) as u16;
        pkt[2..4].copy_from_slice(&body_with_mi.to_be_bytes());
        let mac = hmac_sha1(key, pkt);
        stun_push_attr(pkt, STUN_ATTR_MESSAGE_INTEGRITY, &mac);
        let body_with_fp = (pkt.len() - 20 + 8) as u16;
        pkt[2..4].copy_from_slice(&body_with_fp.to_be_bytes());
        let fp = crc32_ieee(pkt) ^ 0x5354_554E;
        stun_push_attr(pkt, STUN_ATTR_FINGERPRINT, &fp.to_be_bytes());
    }

    pub(super) fn build_stun_binding_request(
        tx_id: &[u8; 12],
        username: &str,
        password: &str,
        priority: u32,
        use_candidate: bool,
    ) -> Vec<u8> {
        let mut pkt = Vec::with_capacity(96);
        pkt.extend_from_slice(&STUN_BINDING_REQUEST.to_be_bytes());
        pkt.extend_from_slice(&0u16.to_be_bytes());
        pkt.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
        pkt.extend_from_slice(tx_id);
        stun_push_attr(&mut pkt, STUN_ATTR_USERNAME, username.as_bytes());
        stun_push_attr(&mut pkt, STUN_ATTR_PRIORITY, &priority.to_be_bytes());
        if use_candidate {
            stun_push_attr(&mut pkt, STUN_ATTR_USE_CANDIDATE, &[]);
        }
        stun_finalize(&mut pkt, password.as_bytes());
        pkt
    }

    pub(super) fn build_stun_binding_response(
        tx_id: &[u8; 12],
        peer: SocketAddr,
        password: &str,
    ) -> Vec<u8> {
        let mut pkt = Vec::with_capacity(96);
        pkt.extend_from_slice(&STUN_BINDING_RESPONSE.to_be_bytes());
        pkt.extend_from_slice(&0u16.to_be_bytes());
        pkt.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
        pkt.extend_from_slice(tx_id);
        let mut xaddr = Vec::with_capacity(20);
        let xport = peer.port() ^ ((STUN_MAGIC_COOKIE >> 16) as u16);
        match peer.ip() {
            IpAddr::V4(ip) => {
                xaddr.extend_from_slice(&[0x00, 0x01]);
                xaddr.extend_from_slice(&xport.to_be_bytes());
                let xip = u32::from(ip) ^ STUN_MAGIC_COOKIE;
                xaddr.extend_from_slice(&xip.to_be_bytes());
            }
            IpAddr::V6(ip) => {
                xaddr.extend_from_slice(&[0x00, 0x02]);
                xaddr.extend_from_slice(&xport.to_be_bytes());
                let mut mask = [0u8; 16];
                mask[..4].copy_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
                mask[4..16].copy_from_slice(tx_id);
                let oct = ip.octets();
                for i in 0..16 {
                    xaddr.push(oct[i] ^ mask[i]);
                }
            }
        }
        stun_push_attr(&mut pkt, STUN_ATTR_XOR_MAPPED_ADDRESS, &xaddr);
        stun_finalize(&mut pkt, password.as_bytes());
        pkt
    }

    pub(super) fn is_stun_packet(pkt: &[u8]) -> bool {
        pkt.len() >= 20
            && (pkt[0] & 0xC0) == 0
            && u32::from_be_bytes(pkt[4..8].try_into().unwrap()) == STUN_MAGIC_COOKIE
    }

    pub(super) fn verify_stun_binding_request(
        pkt: &[u8],
        local_pwd: &str,
    ) -> Result<[u8; 12], String> {
        if !is_stun_packet(pkt) {
            return Err("Not a valid STUN packet".into());
        }
        let msg_len = u16::from_be_bytes(pkt[2..4].try_into().unwrap()) as usize;
        if pkt.len() < 20 + msg_len {
            return Err("Truncated STUN packet".into());
        }
        let mut pos = 20usize;
        let end = 20 + msg_len;
        let mut verified_mi = false;
        while pos + 4 <= end {
            let kind = u16::from_be_bytes(pkt[pos..pos + 2].try_into().unwrap());
            let alen = u16::from_be_bytes(pkt[pos + 2..pos + 4].try_into().unwrap()) as usize;
            let val_start = pos + 4;
            let val_end = val_start + alen;
            if val_end > end {
                return Err("Truncated STUN attribute".into());
            }
            if kind == STUN_ATTR_MESSAGE_INTEGRITY && alen == 20 {
                let mut prefix = pkt[..pos].to_vec();
                let adj_len = (pos - 20 + 24) as u16;
                prefix[2..4].copy_from_slice(&adj_len.to_be_bytes());
                let expected = hmac_sha1(local_pwd.as_bytes(), &prefix);
                if pkt[val_start..val_end] != expected {
                    return Err("STUN MESSAGE-INTEGRITY mismatch".into());
                }
                verified_mi = true;
            }
            pos = val_end + ((4 - (alen % 4)) % 4);
        }
        if !verified_mi {
            return Err("STUN packet missing MESSAGE-INTEGRITY".into());
        }
        Ok(pkt[8..20].try_into().unwrap())
    }
}

#[derive(Clone, Debug)]
struct ParsedSdp {
    ice_ufrag: String,
    ice_pwd: String,
    fingerprint: String,
    candidates: Vec<SocketAddr>,
}

fn parse_candidate_addr(line: &str) -> Option<SocketAddr> {
    let body = line
        .strip_prefix("a=candidate:")
        .or_else(|| line.strip_prefix("candidate:"))
        .unwrap_or(line);
    let parts: Vec<&str> = body.split_whitespace().collect();
    if parts.len() < 8 {
        return None;
    }
    if !parts[2].eq_ignore_ascii_case("udp") {
        return None;
    }
    let ip: IpAddr = parts[4].parse().ok()?;
    let port: u16 = parts[5].parse().ok()?;
    if port == 0 {
        return None;
    }
    Some(SocketAddr::new(ip, port))
}

fn parse_sdp(sdp: &str) -> Result<ParsedSdp, String> {
    let mut has_v0 = false;
    let mut ice_ufrag = None;
    let mut ice_pwd = None;
    let mut fingerprint = None;
    let mut candidates = Vec::new();
    let mut has_media = false;

    for raw in sdp.lines() {
        let line = raw.trim();
        if line == "v=0" {
            has_v0 = true;
        } else if let Some(rest) = line.strip_prefix("m=") {
            if rest.split_whitespace().next().is_some() {
                has_media = true;
            }
        } else if let Some(v) = line.strip_prefix("a=ice-ufrag:") {
            let v = v.trim();
            if !v.is_empty() {
                ice_ufrag = Some(v.to_string());
            }
        } else if let Some(v) = line.strip_prefix("a=ice-pwd:") {
            let v = v.trim();
            if !v.is_empty() {
                ice_pwd = Some(v.to_string());
            }
        } else if let Some(v) = line.strip_prefix("a=fingerprint:sha-256 ") {
            let v = v.trim().to_ascii_uppercase();
            if !v.is_empty() {
                fingerprint = Some(v);
            }
        } else if line.starts_with("a=candidate:") {
            if let Some(addr) = parse_candidate_addr(line) {
                candidates.push(addr);
            }
        }
    }

    if !has_v0 {
        return Err("Invalid SDP: missing v=0".into());
    }
    if !has_media {
        return Err("Invalid SDP: missing media section (m=)".into());
    }
    let ice_ufrag = ice_ufrag.ok_or("Invalid SDP: missing a=ice-ufrag")?;
    let ice_pwd = ice_pwd.ok_or("Invalid SDP: missing a=ice-pwd")?;
    let fingerprint = fingerprint.ok_or("Invalid SDP: missing a=fingerprint:sha-256")?;
    Ok(ParsedSdp {
        ice_ufrag,
        ice_pwd,
        fingerprint,
        candidates,
    })
}

#[derive(Clone)]
struct ChannelMeta {
    handle: V,
    label: String,
    ordered: bool,
    protocol: String,
    id: u16,
    sequence: u16,
    messages_sent: u64,
    bytes_sent: u64,
    messages_received: u64,
    bytes_received: u64,
}

#[derive(Clone)]
struct TrackMeta {
    kind: String,
    id: String,
    stream_ids: Vec<String>,
    sender: V,
}

pub(super) struct Peer {
    handle: V,
    cert_der: Vec<u8>,
    fingerprint: String,
    identity: handshake::Identity,
    ice_ufrag: String,
    ice_pwd: String,
    socket: Option<UdpSocket>,
    local_addr: SocketAddr,
    transport: Option<handshake::Endpoint>,
    channels: Vec<ChannelMeta>,
    tracks: Vec<TrackMeta>,
    receivers: Vec<V>,
    transceivers: Vec<V>,
    remote: Option<usize>,
    remote_sdp: Option<ParsedSdp>,
    remote_candidates: Vec<SocketAddr>,
    stun_verified: bool,
    closed: bool,
}

impl Peer {
    /// Whether the secure transport completed its handshake. Only the
    /// transport itself can answer this, so the reported state can never
    /// drift from what actually happened on the wire.
    fn dtls_established(&self) -> bool {
        self.transport
            .as_ref()
            .is_some_and(|endpoint| endpoint.is_finished())
    }

    /// The fingerprint of the certificate the peer actually presented, once
    /// the handshake authenticated it.
    fn verified_remote_fingerprint(&self) -> Option<String> {
        self.transport
            .as_ref()
            .and_then(|endpoint| endpoint.verified_peer())
            .map(|peer| peer.peer_fingerprint().to_string())
    }

    fn build_sdp(&self, kind: &str) -> String {
        let port = self.local_addr.port().max(9);
        let setup = if kind == "offer" { "actpass" } else { "active" };
        let mut mids = vec!["0".to_string()];
        for idx in 0..self.tracks.len() {
            mids.push((idx + 1).to_string());
        }
        let mut sdp = format!(
            "v=0\r\n\
             o=- 1 2 IN IP4 127.0.0.1\r\n\
             s=-\r\n\
             t=0 0\r\n\
             a=group:BUNDLE {}\r\n\
             a=msid-semantic: WMS\r\n\
             m=application {port} UDP/DTLS/SCTP webrtc-datachannel\r\n\
             c=IN IP4 127.0.0.1\r\n\
             a=ice-ufrag:{}\r\n\
             a=ice-pwd:{}\r\n\
             a=fingerprint:sha-256 {}\r\n\
             a=setup:{setup}\r\n\
             a=mid:0\r\n\
             a=sctp-port:5000\r\n\
             a=candidate:1 1 udp 2122260223 127.0.0.1 {port} typ host\r\n",
            mids.join(" "),
            self.ice_ufrag,
            self.ice_pwd,
            self.fingerprint,
        );
        for (i, t) in self.tracks.iter().enumerate() {
            let mid = i + 1;
            let media = if t.kind == "audio" { "audio" } else { "video" };
            let payload = if media == "audio" { "111" } else { "96" };
            let codec = if media == "audio" {
                "opus/48000/2"
            } else {
                "H264/90000"
            };
            let stream_id = t
                .stream_ids
                .first()
                .map(String::as_str)
                .unwrap_or("stream0");
            sdp.push_str(&format!(
                "m={media} {port} UDP/TLS/RTP/SAVPF {payload}\r\n\
                 c=IN IP4 127.0.0.1\r\n\
                 a=ice-ufrag:{}\r\n\
                 a=ice-pwd:{}\r\n\
                 a=fingerprint:sha-256 {}\r\n\
                 a=setup:{setup}\r\n\
                 a=mid:{mid}\r\n\
                 a=sendrecv\r\n\
                 a=rtcp-mux\r\n\
                 a=rtpmap:{payload} {codec}\r\n\
                 a=msid:{stream_id} {}\r\n",
                self.ice_ufrag, self.ice_pwd, self.fingerprint, t.id
            ));
        }
        sdp
    }
}

/// Verify the loopback ICE connectivity check between two local peers.
///
/// The read window follows the configured ICE probe budget, so a runtime that
/// lowers the budget fails the check sooner and a runtime without a budget
/// waits for the peer instead of cutting the exchange short.
fn verify_loopback_stun(
    client_sock: &UdpSocket,
    server_sock: &UdpSocket,
    remote_ufrag: &str,
    local_ufrag: &str,
    remote_pwd: &str,
    timeout: Option<Duration>,
) -> Result<(), String> {
    let server_addr = server_sock.local_addr().map_err(|e| e.to_string())?;
    let tx_id: [u8; 12] = rtc::random_bytes()?;
    let req = rtc::build_stun_binding_request(
        &tx_id,
        &format!("{remote_ufrag}:{local_ufrag}"),
        remote_pwd,
        0x7fff_ffff,
        true,
    );
    let read_timeout = timeout.unwrap_or(UNCAPPED_PROBE_BOUND);
    client_sock
        .set_read_timeout(Some(read_timeout))
        .map_err(|e| e.to_string())?;
    server_sock
        .set_read_timeout(Some(read_timeout))
        .map_err(|e| e.to_string())?;
    client_sock
        .send_to(&req, server_addr)
        .map_err(|e| format!("STUN send failed: {e}"))?;
    let mut buf = [0u8; 2048];
    let (n, from) = server_sock
        .recv_from(&mut buf)
        .map_err(|e| format!("STUN recv failed: {e}"))?;
    let rx_tx = rtc::verify_stun_binding_request(&buf[..n], remote_pwd)?;
    if rx_tx != tx_id {
        return Err("STUN transaction ID mismatch".into());
    }
    let resp = rtc::build_stun_binding_response(&rx_tx, from, remote_pwd);
    server_sock
        .send_to(&resp, from)
        .map_err(|e| format!("STUN response send failed: {e}"))?;
    let (rn, _) = client_sock
        .recv_from(&mut buf)
        .map_err(|e| format!("STUN response recv failed: {e}"))?;
    if !rtc::is_stun_packet(&buf[..rn]) || rn < 20 || &buf[8..20] != tx_id.as_slice() {
        return Err("Invalid STUN binding response".into());
    }
    Ok(())
}

/// Run the ICE connectivity check and the DTLS handshake against a remote
/// peer. The handshake is real: the remote certificate must match the
/// fingerprint the session description advertised, and the session is only
/// reported as established once both sides finished it.
///
/// The ICE budget is the configured one. A runtime without a budget waits for
/// the answer instead of cutting the probe short.
fn try_remote_ice_dtls(
    peer: &Peer,
    remote: &ParsedSdp,
    ice_timeout: Option<Duration>,
    dtls_timeout: Option<Duration>,
) -> Result<handshake::Endpoint, String> {
    let mut targets = remote.candidates.clone();
    for c in &peer.remote_candidates {
        if !targets.contains(c) {
            targets.push(*c);
        }
    }
    let Some(&target_addr) = targets.first() else {
        return Err("Remote peer description has no reachable ICE candidate".into());
    };
    let sock = UdpSocket::bind("127.0.0.1:0").map_err(|e| format!("ICE socket failed: {e}"))?;
    let deadline = Instant::now() + ice_timeout.unwrap_or(UNCAPPED_PROBE_BOUND);
    let tx_id: [u8; 12] = rtc::random_bytes()?;
    let req = rtc::build_stun_binding_request(
        &tx_id,
        &format!("{}:{}", remote.ice_ufrag, peer.ice_ufrag),
        &remote.ice_pwd,
        0x7fff_ffff,
        true,
    );
    sock.send_to(&req, target_addr)
        .map_err(|e| format!("ICE STUN probe failed: {e}"))?;
    let mut buf = [0u8; 2048];
    let mut stunned = false;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        // The socket is read in short steps so the probe can keep waiting for
        // a late answer while the overall budget still governs the wait.
        sock.set_read_timeout(Some(remaining.min(Duration::from_millis(50))))
            .map_err(|e| e.to_string())?;
        match sock.recv_from(&mut buf) {
            Ok((n, _)) if rtc::is_stun_packet(&buf[..n]) && n >= 20 && &buf[8..20] == tx_id.as_slice() => {
                stunned = true;
                break;
            }
            Ok(_) => continue,
            Err(_) => continue,
        }
    }
    if !stunned {
        return Err(format!("ICE connectivity check timed out for {target_addr}"));
    }
    // The remote peer is the DTLS server: the handshake runs as the client and
    // the remote certificate is checked against the advertised fingerprint.
    let endpoint = handshake::Endpoint::new(
        handshake::Role::Client,
        sock,
        target_addr,
        peer.identity.clone(),
        &remote.fingerprint,
    )?;
    drive_client_handshake(endpoint, dtls_timeout)
}

/// Drive a client side handshake until the session is established.
fn drive_client_handshake(
    mut endpoint: handshake::Endpoint,
    timeout: Option<Duration>,
) -> Result<handshake::Endpoint, String> {
    let deadline = timeout.map(|limit| Instant::now() + limit);
    while !endpoint.is_finished() {
        if let Some(deadline) = deadline {
            if Instant::now() >= deadline {
                return Err(
                    "The DTLS handshake did not complete before the configured timeout".into(),
                );
            }
        }
        if !endpoint.pump()? {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    Ok(endpoint)
}

fn make_session_description(kind: &str, sdp: String) -> V {
    let d = tagged_object("RTCSessionDescription");
    set(&d, "type", string(kind));
    set(&d, "sdp", string(&sdp));
    let k = kind.to_string();
    method(&d, "toJSON", move |_, _, _| {
        let j = object();
        set(&j, "type", string(&k));
        set(&j, "sdp", string(&sdp));
        Ok(j)
    });
    d
}

fn make_ice_candidate(candidate: String, sdp_mid: String, mline: u32) -> V {
    let c = tagged_object("RTCIceCandidate");
    set(&c, "candidate", string(&candidate));
    set(&c, "sdpMid", string(&sdp_mid));
    set(&c, "sdpMLineIndex", V::Number(mline as f64));
    c
}

fn make_channel(
    peer_id: usize,
    index: usize,
    label: String,
    ordered: bool,
    protocol: String,
    ch_id: u16,
) -> V {
    let ch = tagged_object("RTCDataChannel");
    attach_event_target(&ch);
    set(&ch, "label", string(&label));
    set(&ch, "readyState", string("connecting"));
    set(&ch, "ordered", V::Bool(ordered));
    set(&ch, "protocol", string(&protocol));
    set(&ch, "id", V::Number(ch_id as f64));
    set(&ch, "binaryType", string("arraybuffer"));
    set(&ch, "bufferedAmount", V::Number(0.0));
    set(&ch, "bufferedAmountLowThreshold", V::Number(0.0));

    method(&ch, "send", move |rt, this, a| {
        if !matches!(get(this, "readyState"), V::String(s) if s == "open") {
            return Err(err("InvalidStateError: Data channel is not open"));
        }
        let remote = rt.browser.peers[peer_id]
            .remote
            .ok_or_else(|| err("No remote peer"))?;

        let (bytes, byte_len, kind) = match arg(a, 0) {
            V::ArrayBuffer(buf) => {
                let bytes = buf.borrow().clone();
                let len = bytes.len() as u64;
                (bytes, len, channel::PayloadKind::Binary)
            }
            V::TypedArray {
                kind,
                buffer,
                byte_offset,
                length,
            } => {
                let bytes = buffer.borrow();
                let end = byte_offset.saturating_add(length.saturating_mul(kind.byte_size()));
                let slice = bytes.get(byte_offset..end).unwrap_or(&[]).to_vec();
                let len = slice.len() as u64;
                (slice, len, channel::PayloadKind::Binary)
            }
            V::Array(v) => {
                let items = v.borrow().clone();
                let len = items.len() as u64;
                let value = array(items);
                let json = rt.js_to_json(&value);
                let text = serde_json::to_string(&json)
                    .map_err(|e| err(&format!("TypeError: Cannot encode the payload: {e}")))?;
                (text.into_bytes(), len, channel::PayloadKind::Json)
            }
            v => {
                let text = rt.to_string_val(&v);
                let len = text.len() as u64;
                (text.into_bytes(), len, channel::PayloadKind::Text)
            }
        };

        // The payload travels inside the data channel packet, which travels
        // inside an encrypted DTLS record.
        let tag = transport_tag(rt, peer_id)?;
        let description = channel_description(rt, peer_id, index)?;
        let sequence = rt.browser.peers[peer_id]
            .channels
            .get(index)
            .map(|c| c.sequence)
            .unwrap_or(0);
        let packet = channel::frame_data(&tag, &description, sequence, &bytes, kind);
        let deadline = transport_deadline(rt);
        send_packet(rt, peer_id, &packet)?;
        exchange(
            rt,
            peer_id,
            remote,
            deadline,
            |received, _| received.delivered.iter().any(|(id, _, _)| *id == description.id),
        )?;

        if let Some(meta) = rt.browser.peers[peer_id].channels.get_mut(index) {
            meta.messages_sent += 1;
            meta.bytes_sent += byte_len;
            meta.sequence = meta.sequence.wrapping_add(1);
        }
        Ok(V::Undefined)
    });

    method(&ch, "close", move |rt, this, _| {
        if matches!(get(this, "readyState"), V::String(s) if s == "closed") {
            return Ok(V::Undefined);
        }
        set(this, "readyState", string("closed"));
        // Tell the peer over the secure transport that the channel is gone.
        if let Some(remote) = rt.browser.peers[peer_id].remote {
            if rt.browser.peers[peer_id].transport.is_some() {
                if let Ok(tag) = transport_tag(rt, peer_id) {
                    if let Ok(description) = channel_description(rt, peer_id, index) {
                        let packet = channel::frame_close(&tag, description.id);
                        let _ = send_packet(rt, peer_id, &packet);
                        let deadline = transport_deadline(rt);
                        let _ = exchange(rt, peer_id, remote, deadline, |_, _| false);
                    }
                }
            }
        }
        event(rt, this, "close", object())
    });

    ch
}

/// The data channel messages one side of the transport dispatched.
#[derive(Default)]
struct ChannelDispatch {
    opened: Vec<channel::ChannelDescription>,
    acknowledged: Vec<u16>,
    closed: Vec<u16>,
    delivered: Vec<(u16, Vec<u8>, channel::PayloadKind)>,
}

impl ChannelDispatch {
    fn is_empty(&self) -> bool {
        self.opened.is_empty()
            && self.acknowledged.is_empty()
            && self.closed.is_empty()
            && self.delivered.is_empty()
    }
}

/// The tag that binds a data channel packet to the peer's session.
fn transport_tag(rt: &Runtime, index: usize) -> Result<channel::VerificationTag, EvalSignal> {
    rt.browser.peers[index]
        .transport
        .as_ref()
        .map(|endpoint| endpoint.verification_tag())
        .ok_or_else(|| err("The peer connection has no secure transport"))
}

/// The description of a local data channel.
fn channel_description(
    rt: &Runtime,
    index: usize,
    channel_index: usize,
) -> Result<channel::ChannelDescription, EvalSignal> {
    let meta = rt.browser.peers[index]
        .channels
        .get(channel_index)
        .ok_or_else(|| err("The peer connection has no such data channel"))?;
    Ok(channel::ChannelDescription {
        id: meta.id,
        label: meta.label.clone(),
        protocol: meta.protocol.clone(),
        ordered: meta.ordered,
    })
}

/// The deadline a transport exchange runs under.
fn transport_deadline(rt: &Runtime) -> Instant {
    match rt.limits.dtls_probe_timeout {
        Some(limit) => Instant::now() + limit,
        None => Instant::now() + UNCAPPED_PROBE_BOUND,
    }
}

/// Queue a data channel packet on the peer's secure transport.
fn send_packet(rt: &mut Runtime, sender: usize, packet: &[u8]) -> Result<(), EvalSignal> {
    let endpoint = rt.browser.peers[sender]
        .transport
        .as_mut()
        .ok_or_else(|| err("The peer connection has no secure transport"))?;
    endpoint.send_application(packet).map_err(err)
}

/// Move one datagram of one endpoint.
fn pump_endpoint(rt: &mut Runtime, index: usize) -> Result<bool, EvalSignal> {
    match rt.browser.peers[index].transport.as_mut() {
        Some(endpoint) => endpoint.pump().map_err(err),
        None => Ok(false),
    }
}

/// Read the decrypted application payloads the peer received and dispatch the
/// data channel messages they carry.
fn drain_channel_messages(
    rt: &mut Runtime,
    receiver: usize,
) -> Result<ChannelDispatch, EvalSignal> {
    let mut dispatch = ChannelDispatch::default();
    let payloads = match rt.browser.peers[receiver].transport.as_mut() {
        Some(endpoint) => endpoint.take_plaintexts(),
        None => return Ok(dispatch),
    };
    for payload in payloads {
        for message in channel::parse_packet(&payload).map_err(err)? {
            match message {
                channel::ChannelMessage::Open(description) => {
                    open_remote_channel(rt, receiver, &description)?;
                    dispatch.opened.push(description);
                }
                channel::ChannelMessage::Ack { id } => {
                    acknowledge_remote_channel(rt, receiver, id)?;
                    dispatch.acknowledged.push(id);
                }
                channel::ChannelMessage::Close { id } => {
                    close_remote_channel(rt, receiver, id)?;
                    dispatch.closed.push(id);
                }
                channel::ChannelMessage::Data { id, payload, kind } => {
                    deliver_remote_message(rt, receiver, id, payload.clone(), kind)?;
                    dispatch.delivered.push((id, payload, kind));
                }
            }
        }
    }
    Ok(dispatch)
}

/// Exchange traffic between two connected peers until the caller is satisfied
/// or the deadline passes.
fn exchange(
    rt: &mut Runtime,
    sender: usize,
    receiver: usize,
    deadline: Instant,
    mut satisfied: impl FnMut(&ChannelDispatch, &ChannelDispatch) -> bool,
) -> Result<(), EvalSignal> {
    loop {
        pump_endpoint(rt, sender)?;
        pump_endpoint(rt, receiver)?;
        let from_receiver = drain_channel_messages(rt, receiver)?;
        let from_sender = drain_channel_messages(rt, sender)?;
        if satisfied(&from_receiver, &from_sender) {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(err(
                "The peer did not answer over the secure transport in time",
            ));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Create the data channel the peer opened and acknowledge the establishment.
fn open_remote_channel(
    rt: &mut Runtime,
    receiver: usize,
    description: &channel::ChannelDescription,
) -> EvalResult {
    if rt.browser.peers[receiver]
        .channels
        .iter()
        .any(|c| c.id == description.id)
    {
        return Ok(V::Undefined);
    }
    let handle = make_channel(
        receiver,
        rt.browser.peers[receiver].channels.len(),
        description.label.clone(),
        description.ordered,
        description.protocol.clone(),
        description.id,
    );
    rt.browser.peers[receiver].channels.push(ChannelMeta {
        handle: handle.clone(),
        label: description.label.clone(),
        ordered: description.ordered,
        protocol: description.protocol.clone(),
        id: description.id,
        sequence: 0,
        messages_sent: 0,
        bytes_sent: 0,
        messages_received: 0,
        bytes_received: 0,
    });
    set(&handle, "readyState", string("open"));
    let remote_handle = rt.browser.peers[receiver].handle.clone();
    let ev = object();
    set(&ev, "channel", handle.clone());
    event(rt, &remote_handle, "datachannel", ev)?;
    // Acknowledge the establishment over the secure transport.
    let tag = transport_tag(rt, receiver)?;
    let ack = channel::frame_ack(&tag, description.id);
    send_packet(rt, receiver, &ack)?;
    let opened = handle.clone();
    defer(rt, move |rt| {
        event(rt, &opened, "open", object())?;
        Ok(V::Undefined)
    });
    Ok(V::Undefined)
}

/// Mark the local data channel open once the peer acknowledged it.
fn acknowledge_remote_channel(rt: &mut Runtime, peer: usize, id: u16) -> EvalResult {
    let handle = rt.browser.peers[peer]
        .channels
        .iter()
        .find(|c| c.id == id)
        .map(|c| c.handle.clone());
    let Some(handle) = handle else {
        return Ok(V::Undefined);
    };
    set(&handle, "readyState", string("open"));
    defer(rt, move |rt| {
        event(rt, &handle, "open", object())?;
        Ok(V::Undefined)
    });
    Ok(V::Undefined)
}

/// Close the data channel the peer closed.
fn close_remote_channel(rt: &mut Runtime, peer: usize, id: u16) -> EvalResult {
    let handle = rt.browser.peers[peer]
        .channels
        .iter()
        .find(|c| c.id == id)
        .map(|c| c.handle.clone());
    let Some(handle) = handle else {
        return Ok(V::Undefined);
    };
    if matches!(get(&handle, "readyState"), V::String(s) if s == "closed") {
        return Ok(V::Undefined);
    }
    set(&handle, "readyState", string("closed"));
    event(rt, &handle, "close", object())?;
    Ok(V::Undefined)
}

/// Hand a data channel payload the peer sent to the script.
fn deliver_remote_message(
    rt: &mut Runtime,
    peer: usize,
    id: u16,
    payload: Vec<u8>,
    kind: channel::PayloadKind,
) -> EvalResult {
    let handle = rt.browser.peers[peer]
        .channels
        .iter()
        .find(|c| c.id == id)
        .map(|c| c.handle.clone());
    let Some(handle) = handle else {
        return Ok(V::Undefined);
    };
    if matches!(get(&handle, "readyState"), V::String(s) if s == "closed") {
        return Ok(V::Undefined);
    }
    let byte_len = payload.len() as u64;
    if let Some(meta) = rt.browser.peers[peer].channels.iter_mut().find(|c| c.id == id) {
        meta.messages_received += 1;
        meta.bytes_received += byte_len;
    }
    let data = match kind {
        channel::PayloadKind::Binary => V::ArrayBuffer(Rc::new(RefCell::new(payload))),
        channel::PayloadKind::Text => {
            string(String::from_utf8_lossy(&payload).into_owned())
        }
        channel::PayloadKind::Json => {
            let text = String::from_utf8_lossy(&payload).into_owned();
            match serde_json::from_str::<serde_json::Value>(&text) {
                Ok(value) => super::super::json_to_js(&value),
                Err(_) => string(text),
            }
        }
    };
    defer(rt, move |rt| {
        let ev = object();
        set(&ev, "data", data.clone());
        event(rt, &handle, "message", ev)?;
        Ok(V::Undefined)
    });
    Ok(V::Undefined)
}

/// Open a data channel across the secure transport: the owner sends the
/// establishment message, the peer creates the channel and acknowledges it.
fn open_channel_pair(rt: &mut Runtime, owner: usize, remote_id: usize, index: usize) -> EvalResult {
    let local_meta = rt.browser.peers[owner].channels[index].clone();
    let description = channel::ChannelDescription {
        id: local_meta.id,
        label: local_meta.label.clone(),
        protocol: local_meta.protocol.clone(),
        ordered: local_meta.ordered,
    };
    let tag = transport_tag(rt, owner)?;
    let packet = channel::frame_open(&tag, &description);
    send_packet(rt, owner, &packet)?;
    let deadline = transport_deadline(rt);
    exchange(rt, owner, remote_id, deadline, |_, sent| {
        sent.acknowledged.contains(&description.id)
    })?;
    Ok(V::Undefined)
}

fn deliver_remote_tracks(rt: &mut Runtime, sender_id: usize, receiver_id: usize) -> EvalResult {
    let tracks = rt.browser.peers[sender_id].tracks.clone();
    let receiver_handle = rt.browser.peers[receiver_id].handle.clone();
    for t in tracks {
        let rx_track = tagged_object("MediaStreamTrack");
        set(&rx_track, "kind", string(&t.kind));
        set(&rx_track, "id", string(&t.id));
        set(&rx_track, "readyState", string("live"));
        set(&rx_track, "enabled", V::Bool(true));
        let receiver = tagged_object("RTCRtpReceiver");
        set(&receiver, "track", rx_track.clone());
        let transceiver = tagged_object("RTCRtpTransceiver");
        set(&transceiver, "direction", string("recvonly"));
        set(&transceiver, "receiver", receiver.clone());
        rt.browser.peers[receiver_id].receivers.push(receiver.clone());
        rt.browser.peers[receiver_id]
            .transceivers
            .push(transceiver.clone());
        let streams: Vec<V> = t
            .stream_ids
            .iter()
            .map(|sid| {
                let st = tagged_object("MediaStream");
                set(&st, "id", string(sid));
                let tr = rx_track.clone();
                method(&st, "getTracks", move |_, _, _| Ok(array(vec![tr.clone()])));
                st
            })
            .collect();
        let ev = object();
        set(&ev, "track", rx_track);
        set(&ev, "receiver", receiver);
        set(&ev, "transceiver", transceiver);
        set(&ev, "streams", array(streams));
        event(rt, &receiver_handle, "track", ev)?;
    }
    Ok(V::Undefined)
}

fn pair_local_peers(rt: &mut Runtime, offer_id: usize, answer_id: usize) -> EvalResult {
    let left = rt.browser.peers[offer_id].handle.clone();
    let right = rt.browser.peers[answer_id].handle.clone();
    if rt.browser.peers[answer_id].remote != Some(offer_id)
        || !matches!(get(&get(&right, "localDescription"), "type"), V::String(s) if s == "answer")
        || !matches!(get(&get(&left, "localDescription"), "type"), V::String(s) if s == "offer")
    {
        return Ok(rejected("Incomplete peer negotiation"));
    }

    // Perform a real loopback STUN ICE connectivity check between both peers'
    // sockets.
    let ice_timeout = rt.limits.ice_probe_timeout;
    if let (Some(sock_a), Some(sock_b)) = (
        rt.browser.peers[offer_id].socket.as_ref(),
        rt.browser.peers[answer_id].socket.as_ref(),
    ) {
        let ufrag_a = rt.browser.peers[offer_id].ice_ufrag.clone();
        let ufrag_b = rt.browser.peers[answer_id].ice_ufrag.clone();
        let pwd_b = rt.browser.peers[answer_id].ice_pwd.clone();
        if let Err(e) = verify_loopback_stun(sock_a, sock_b, &ufrag_b, &ufrag_a, &pwd_b, ice_timeout) {
            return Ok(rejected(format!("ICE connectivity check failed: {e}")));
        }
        rt.browser.peers[offer_id].stun_verified = true;
        rt.browser.peers[answer_id].stun_verified = true;
    }

    // Run the DTLS handshake over the very sockets the ICE check used. The
    // answerer offered `a=setup:active`, so it runs the client half and the
    // offerer runs the server half. Each side only accepts a peer certificate
    // whose fingerprint is the one its session description advertised, so the
    // handshake fails unless both peers really hold the advertised identity.
    let offer_socket = rt.browser.peers[offer_id].socket.take();
    let answer_socket = rt.browser.peers[answer_id].socket.take();
    let (Some(offer_socket), Some(answer_socket)) = (offer_socket, answer_socket) else {
        return Ok(rejected("The peers have no transport socket"));
    };
    let offer_addr = rt.browser.peers[offer_id].local_addr;
    let answer_addr = rt.browser.peers[answer_id].local_addr;
    let offer_fingerprint = rt.browser.peers[offer_id].fingerprint.clone();
    let answer_fingerprint = rt.browser.peers[answer_id].fingerprint.clone();
    let mut client = match handshake::Endpoint::new(
        handshake::Role::Client,
        answer_socket,
        offer_addr,
        rt.browser.peers[answer_id].identity.clone(),
        &offer_fingerprint,
    ) {
        Ok(endpoint) => endpoint,
        Err(e) => return Ok(rejected(format!("DTLS handshake failed: {e}"))),
    };
    let mut server = match handshake::Endpoint::new(
        handshake::Role::Server,
        offer_socket,
        answer_addr,
        rt.browser.peers[offer_id].identity.clone(),
        &answer_fingerprint,
    ) {
        Ok(endpoint) => endpoint,
        Err(e) => return Ok(rejected(format!("DTLS handshake failed: {e}"))),
    };
    let deadline = match rt.limits.dtls_probe_timeout {
        Some(limit) => Instant::now() + limit,
        None => Instant::now() + UNCAPPED_PROBE_BOUND,
    };
    if let Err(e) = handshake::negotiate(&mut client, &mut server, deadline) {
        return Ok(rejected(format!("DTLS handshake failed: {e}")));
    }
    rt.browser.peers[offer_id].transport = Some(server);
    rt.browser.peers[answer_id].transport = Some(client);
    rt.browser.peers[offer_id].remote = Some(answer_id);

    for handle in [&left, &right] {
        set(handle, "iceConnectionState", string("connected"));
        set(handle, "connectionState", string("connected"));
        set(handle, "signalingState", string("stable"));
        event(rt, handle, "iceconnectionstatechange", object())?;
        event(rt, handle, "connectionstatechange", object())?;
        event(rt, handle, "signalingstatechange", object())?;
    }

    let count = rt.browser.peers[offer_id].channels.len();
    for index in 0..count {
        open_channel_pair(rt, offer_id, answer_id, index)?;
    }
    deliver_remote_tracks(rt, offer_id, answer_id)?;
    deliver_remote_tracks(rt, answer_id, offer_id)?;
    Ok(promise(V::Undefined))
}

pub(super) fn install_globals(rt: &mut Runtime) {
    global(
        rt,
        "RTCPeerConnection",
        host("RTCPeerConnection", connection),
    );
    global(
        rt,
        "RTCSessionDescription",
        host("RTCSessionDescription", |rt, _, a| {
            let init = arg(a, 0);
            let kind = rt.to_string_val(&get(&init, "type"));
            let sdp = rt.to_string_val(&get(&init, "sdp"));
            Ok(make_session_description(&kind, sdp))
        }),
    );
    global(
        rt,
        "RTCIceCandidate",
        host("RTCIceCandidate", |rt, _, a| {
            let init = arg(a, 0);
            let cand = rt.to_string_val(&get(&init, "candidate"));
            let mid = match get(&init, "sdpMid") {
                V::String(s) => s,
                _ => "0".into(),
            };
            let mline = to_number(&get(&init, "sdpMLineIndex")).max(0.0) as u32;
            Ok(make_ice_candidate(cand, mid, mline))
        }),
    );
    global(
        rt,
        "MediaStreamTrack",
        host("MediaStreamTrack", |rt, _, a| {
            let init = arg(a, 0);
            let kind = match get(&init, "kind") {
                V::String(s) => s,
                _ => match a.first() {
                    Some(V::String(s)) => s.clone(),
                    _ => "video".into(),
                },
            };
            let id = match get(&init, "id") {
                V::String(s) if !s.is_empty() => s,
                _ => format!("track-{}", rtc::random_alnum(8).unwrap_or_else(|_| "0".into())),
            };
            let _ = rt;
            let track = tagged_object("MediaStreamTrack");
            set(&track, "kind", string(kind));
            set(&track, "id", string(id));
            set(&track, "readyState", string("live"));
            set(&track, "enabled", V::Bool(true));
            method(&track, "stop", |_, this, _| {
                set(this, "readyState", string("ended"));
                Ok(V::Undefined)
            });
            Ok(track)
        }),
    );
    global(
        rt,
        "MediaStream",
        host("MediaStream", |rt, _, a| {
            let tracks_vec: Rc<RefCell<Vec<V>>> = Rc::new(RefCell::new(match a.first() {
                Some(V::Array(arr)) => arr.borrow().clone(),
                _ => Vec::new(),
            }));
            let stream = tagged_object("MediaStream");
            set(
                &stream,
                "id",
                string(format!(
                    "stream-{}",
                    rtc::random_alnum(8).unwrap_or_else(|_| "0".into())
                )),
            );
            let tv = tracks_vec.clone();
            method(&stream, "getTracks", move |_, _, _| {
                Ok(array(tv.borrow().clone()))
            });
            let tv = tracks_vec.clone();
            method(&stream, "addTrack", move |_, _, a| {
                tv.borrow_mut().push(arg(a, 0));
                Ok(V::Undefined)
            });
            let tv = tracks_vec;
            method(&stream, "removeTrack", move |_, _, a| {
                let target = arg(a, 0);
                tv.borrow_mut().retain(|t| !strict_eq(t, &target));
                Ok(V::Undefined)
            });
            let _ = rt;
            Ok(stream)
        }),
    );
}

pub(super) fn connection(rt: &mut Runtime, _: &V, _: &[V]) -> EvalResult {
    // The peer owns a real P-256 key pair and the self-signed certificate
    // that carries it. The fingerprint the session description advertises is
    // the SHA-256 digest of that certificate, so a peer that presents a
    // different certificate cannot complete the handshake.
    let identity = peer_transport::generate_identity().map_err(err)?;
    let cert_der = identity.certificate().der().to_vec();
    let fingerprint = identity.certificate().fingerprint().to_string();
    let ice_ufrag = rtc::random_alnum(8).map_err(err)?;
    let ice_pwd = rtc::random_alnum(24).map_err(err)?;
    let (socket, local_addr) = match UdpSocket::bind("127.0.0.1:0") {
        Ok(sock) => {
            let addr = sock
                .local_addr()
                .unwrap_or_else(|_| SocketAddr::from(([127, 0, 0, 1], 9)));
            (Some(sock), addr)
        }
        Err(_) => (None, SocketAddr::from(([127, 0, 0, 1], 9))),
    };

    let id = rt.browser.peers.len();
    let o = tagged_object("RTCPeerConnection");
    attach_event_target(&o);
    set(&o, "signalingState", string("stable"));
    set(&o, "connectionState", string("new"));
    set(&o, "iceConnectionState", string("new"));
    set(&o, "iceGatheringState", string("new"));
    set(&o, "localDescription", V::Null);
    set(&o, "remoteDescription", V::Null);

    rt.browser.peers.push(Peer {
        handle: o.clone(),
        cert_der,
        fingerprint,
        identity,
        ice_ufrag,
        ice_pwd,
        socket,
        local_addr,
        transport: None,
        channels: Vec::new(),
        tracks: Vec::new(),
        receivers: Vec::new(),
        transceivers: Vec::new(),
        remote: None,
        remote_sdp: None,
        remote_candidates: Vec::new(),
        stun_verified: false,
        closed: false,
    });

    method(&o, "createDataChannel", move |rt, _, a| {
        let label = rt.to_string_val(&arg(a, 0));
        let opts = arg(a, 1);
        let ordered = match get(&opts, "ordered") {
            V::Undefined => true,
            v => is_truthy(&v),
        };
        let protocol = match get(&opts, "protocol") {
            V::String(s) => s,
            _ => String::new(),
        };
        if rt.browser.peers[id].closed {
            return Err(err("InvalidStateError: RTCPeerConnection is closed"));
        }
        let idx = rt.browser.peers[id].channels.len();
        let ch_id = match get(&opts, "id") {
            V::Number(n) if n >= 0.0 => n as u16,
            _ => idx as u16,
        };
        let ch = make_channel(id, idx, label.clone(), ordered, protocol.clone(), ch_id);
        rt.browser.peers[id].channels.push(ChannelMeta {
            handle: ch.clone(),
            label,
            ordered,
            protocol,
            id: ch_id,
            sequence: 0,
            messages_sent: 0,
            bytes_sent: 0,
            messages_received: 0,
            bytes_received: 0,
        });
        // If already paired with a local peer, open the new channel dynamically.
        if let Some(remote_id) = rt.browser.peers[id].remote {
            if matches!(get(&rt.browser.peers[id].handle, "connectionState"), V::String(s) if s == "connected")
            {
                open_channel_pair(rt, id, remote_id, idx)?;
            }
        }
        Ok(ch)
    });

    method(&o, "addTrack", move |rt, _, a| {
        if rt.browser.peers[id].closed {
            return Err(err("InvalidStateError: RTCPeerConnection is closed"));
        }
        let track = arg(a, 0);
        let kind = match get(&track, "kind") {
            V::String(s) if !s.is_empty() => s,
            _ => "video".into(),
        };
        let tid = match get(&track, "id") {
            V::String(s) if !s.is_empty() => s,
            _ => format!("track-{}", rt.browser.peers[id].tracks.len()),
        };
        let stream_ids: Vec<String> = a
            .iter()
            .skip(1)
            .filter_map(|s| match get(s, "id") {
                V::String(id) if !id.is_empty() => Some(id),
                _ => None,
            })
            .collect();
        let sender = tagged_object("RTCRtpSender");
        set(&sender, "track", track.clone());
        let transceiver = tagged_object("RTCRtpTransceiver");
        set(&transceiver, "direction", string("sendrecv"));
        set(&transceiver, "sender", sender.clone());
        rt.browser.peers[id].tracks.push(TrackMeta {
            kind,
            id: tid,
            stream_ids,
            sender: sender.clone(),
        });
        rt.browser.peers[id].transceivers.push(transceiver);
        Ok(sender)
    });

    method(&o, "removeTrack", move |rt, _, a| {
        let target = arg(a, 0);
        rt.browser.peers[id]
            .tracks
            .retain(|t| !strict_eq(&t.sender, &target));
        set(&target, "track", V::Null);
        Ok(V::Undefined)
    });

    method(&o, "addTransceiver", move |rt, _, a| {
        let kind = match arg(a, 0) {
            V::String(s) => s,
            obj => match get(&obj, "kind") {
                V::String(s) => s,
                _ => "video".into(),
            },
        };
        let dir = match get(&arg(a, 1), "direction") {
            V::String(s) => s,
            _ => "sendrecv".into(),
        };
        let tc = tagged_object("RTCRtpTransceiver");
        set(&tc, "direction", string(dir));
        set(&tc, "kind", string(kind));
        rt.browser.peers[id].transceivers.push(tc.clone());
        Ok(tc)
    });

    method(&o, "getSenders", move |rt, _, _| {
        Ok(array(
            rt.browser.peers[id]
                .tracks
                .iter()
                .map(|t| t.sender.clone())
                .collect(),
        ))
    });

    method(&o, "getReceivers", move |rt, _, _| {
        Ok(array(rt.browser.peers[id].receivers.clone()))
    });

    method(&o, "getTransceivers", move |rt, _, _| {
        Ok(array(rt.browser.peers[id].transceivers.clone()))
    });

    for (name, kind) in [("createOffer", "offer"), ("createAnswer", "answer")] {
        method(&o, name, move |rt, _, _| {
            let p = &rt.browser.peers[id];
            if p.closed || (kind == "answer" && p.remote_sdp.is_none()) {
                return Ok(rejected("InvalidStateError: Invalid signaling state"));
            }
            let sdp = p.build_sdp(kind);
            Ok(promise(make_session_description(kind, sdp)))
        });
    }

    method(&o, "setLocalDescription", move |rt, this, a| {
        if rt.browser.peers[id].closed {
            return Ok(rejected("InvalidStateError: Connection closed"));
        }
        let d = if a.is_empty() || matches!(arg(a, 0), V::Undefined) {
            let kind = if rt.browser.peers[id].remote_sdp.is_some() {
                "answer"
            } else {
                "offer"
            };
            let sdp = rt.browser.peers[id].build_sdp(kind);
            make_session_description(kind, sdp)
        } else {
            arg(a, 0)
        };
        let kind = rt.to_string_val(&get(&d, "type"));
        let sdp = rt.to_string_val(&get(&d, "sdp"));
        if !matches!(kind.as_str(), "offer" | "answer") {
            return Ok(rejected("TypeError: Unsupported session description type"));
        }
        let parsed = match parse_sdp(&sdp) {
            Ok(p) => p,
            Err(e) => return Ok(rejected(e)),
        };
        if parsed.ice_ufrag != rt.browser.peers[id].ice_ufrag
            || parsed.fingerprint != rt.browser.peers[id].fingerprint
        {
            return Ok(rejected(
                "InvalidModificationError: Local SDP does not match peer identity",
            ));
        }
        set(this, "localDescription", d);
        set(
            this,
            "signalingState",
            string(if kind == "offer" {
                "have-local-offer"
            } else {
                "stable"
            }),
        );
        set(this, "iceGatheringState", string("gathering"));
        let port = rt.browser.peers[id].local_addr.port().max(9);
        let cand_str = format!("candidate:1 1 udp 2122260223 127.0.0.1 {port} typ host");
        let this_c = this.clone();
        defer(rt, move |rt| {
            let ev = object();
            set(&ev, "candidate", make_ice_candidate(cand_str.clone(), "0".into(), 0));
            event(rt, &this_c, "icecandidate", ev)?;
            set(&this_c, "iceGatheringState", string("complete"));
            let end_ev = object();
            set(&end_ev, "candidate", V::Null);
            event(rt, &this_c, "icecandidate", end_ev)?;
            event(rt, &this_c, "icegatheringstatechange", object())
        });
        Ok(promise(V::Undefined))
    });

    method(&o, "setRemoteDescription", move |rt, this, a| {
        if rt.browser.peers[id].closed {
            return Ok(rejected("InvalidStateError: Connection closed"));
        }
        let d = arg(a, 0);
        let kind = rt.to_string_val(&get(&d, "type"));
        let sdp = rt.to_string_val(&get(&d, "sdp"));
        if !matches!(kind.as_str(), "offer" | "answer") {
            return Ok(rejected("TypeError: Unsupported remote description type"));
        }
        let parsed = match parse_sdp(&sdp) {
            Ok(p) => p,
            Err(e) => return Ok(rejected(e)),
        };

        // Check if this SDP belongs to another peer inside this document (matched by
        // cryptographic DTLS fingerprint and ICE ufrag).
        let local_match = rt.browser.peers.iter().enumerate().find_map(|(idx, peer)| {
            (idx != id
                && !peer.closed
                && peer.ice_ufrag == parsed.ice_ufrag
                && peer.fingerprint == parsed.fingerprint)
                .then_some(idx)
        });

        set(this, "remoteDescription", d);
        rt.browser.peers[id].remote_sdp = Some(parsed.clone());

        if let Some(other) = local_match {
            if kind == "answer" {
                return pair_local_peers(rt, id, other);
            }
            rt.browser.peers[id].remote = Some(other);
            set(this, "signalingState", string("have-remote-offer"));
            return Ok(promise(V::Undefined));
        }

        // External/remote peer: verify real ICE + DTLS connectivity when answering/connecting.
        if kind == "offer" {
            set(this, "signalingState", string("have-remote-offer"));
            set(this, "iceConnectionState", string("checking"));
            // If candidates are already present in the offer and the peer is unreachable,
            // verify ICE connectivity on answer or if no answer is needed.
            let ice_timeout = rt.limits.ice_probe_timeout;
            let dtls_timeout = rt.limits.dtls_probe_timeout;
            let outcome = try_remote_ice_dtls(
                &rt.browser.peers[id],
                &parsed,
                ice_timeout,
                dtls_timeout,
            );
            match outcome {
                Ok(endpoint) => {
                    rt.browser.peers[id].transport = Some(endpoint);
                }
                Err(e) => {
                    set(this, "iceConnectionState", string("failed"));
                    set(this, "connectionState", string("failed"));
                    return Ok(rejected(e));
                }
            }
            rt.browser.peers[id].stun_verified = true;
            set(this, "iceConnectionState", string("connected"));
            set(this, "connectionState", string("connected"));
            return Ok(promise(V::Undefined));
        }

        let ice_timeout = rt.limits.ice_probe_timeout;
        let dtls_timeout = rt.limits.dtls_probe_timeout;
        let outcome = try_remote_ice_dtls(&rt.browser.peers[id], &parsed, ice_timeout, dtls_timeout);
        match outcome {
            Ok(endpoint) => {
                rt.browser.peers[id].transport = Some(endpoint);
            }
            Err(e) => {
                set(this, "iceConnectionState", string("failed"));
                set(this, "connectionState", string("failed"));
                return Ok(rejected(e));
            }
        }
        rt.browser.peers[id].stun_verified = true;
        set(this, "iceConnectionState", string("connected"));
        set(this, "connectionState", string("connected"));
        set(this, "signalingState", string("stable"));
        Ok(promise(V::Undefined))
    });

    method(&o, "addIceCandidate", move |rt, _, a| {
        if rt.browser.peers[id].closed {
            return Ok(rejected("InvalidStateError: Connection closed"));
        }
        let cand_val = arg(a, 0);
        if matches!(cand_val, V::Null | V::Undefined) {
            return Ok(promise(V::Undefined));
        }
        let cand_str = match cand_val {
            V::String(s) => s,
            other => rt.to_string_val(&get(&other, "candidate")),
        };
        if cand_str.trim().is_empty() {
            return Ok(promise(V::Undefined));
        }
        let Some(addr) = parse_candidate_addr(&cand_str) else {
            return Ok(rejected("OperationError: Invalid ICE candidate"));
        };
        rt.browser.peers[id].remote_candidates.push(addr);
        Ok(promise(V::Undefined))
    });

    method(&o, "getStats", move |rt, _, _| {
        let p = &rt.browser.peers[id];
        let mut entries: Vec<(V, V)> = Vec::new();
        let transport = object();
        set(&transport, "id", string("transport-0"));
        set(&transport, "type", string("transport"));
        set(
            &transport,
            "dtlsState",
            string(if p.dtls_established() { "connected" } else { "new" }),
        );
        set(
            &transport,
            "dtlsCipher",
            string("TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256"),
        );
        set(&transport, "localCertificateId", string(&p.fingerprint));
        // The fingerprint of the certificate the peer really presented. It is
        // only known once the handshake authenticated it, and it is the value
        // the peer's session description advertised.
        match p.verified_remote_fingerprint() {
            Some(fingerprint) => set(&transport, "remoteCertificateId", string(fingerprint)),
            None => set(&transport, "remoteCertificateId", V::Undefined),
        }
        let total_sent: u64 = p.channels.iter().map(|c| c.bytes_sent).sum();
        let total_recv: u64 = p.channels.iter().map(|c| c.bytes_received).sum();
        set(&transport, "bytesSent", V::Number(total_sent as f64));
        set(&transport, "bytesReceived", V::Number(total_recv as f64));
        entries.push((string("transport-0"), transport));

        let pair = object();
        set(&pair, "id", string("candidate-pair-0"));
        set(&pair, "type", string("candidate-pair"));
        set(
            &pair,
            "state",
            string(if p.stun_verified { "succeeded" } else { "waiting" }),
        );
        set(&pair, "nominated", V::Bool(p.stun_verified));
        set(&pair, "bytesSent", V::Number(total_sent as f64));
        set(&pair, "bytesReceived", V::Number(total_recv as f64));
        entries.push((string("candidate-pair-0"), pair));

        for (i, ch) in p.channels.iter().enumerate() {
            let cid = format!("data-channel-{i}");
            let stat = object();
            set(&stat, "id", string(&cid));
            set(&stat, "type", string("data-channel"));
            set(&stat, "label", string(&ch.label));
            set(&stat, "protocol", string(&ch.protocol));
            set(&stat, "dataChannelIdentifier", V::Number(ch.id as f64));
            set(&stat, "messagesSent", V::Number(ch.messages_sent as f64));
            set(&stat, "bytesSent", V::Number(ch.bytes_sent as f64));
            set(&stat, "messagesReceived", V::Number(ch.messages_received as f64));
            set(&stat, "bytesReceived", V::Number(ch.bytes_received as f64));
            set(&stat, "state", get(&ch.handle, "readyState"));
            entries.push((string(cid), stat));
        }

        Ok(promise(V::Map(Rc::new(RefCell::new(entries)))))
    });

    method(&o, "close", move |rt, this, _| {
        rt.browser.peers[id].closed = true;
        set(this, "connectionState", string("closed"));
        set(this, "iceConnectionState", string("closed"));
        set(this, "signalingState", string("closed"));
        let handles: Vec<V> = rt.browser.peers[id]
            .channels
            .iter()
            .map(|c| c.handle.clone())
            .collect();
        for c in handles {
            rt.call_value(&get(&c, "close"), &c, &[])?;
        }
        Ok(V::Undefined)
    });

    Ok(o)
}
