//! In-house DTLS 1.2 handshake and record layer for the peer secure transport.
//!
//! The transport negotiates `TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256` with
//! `secp256r1` key agreement and P-256 certificates. Every flight is a real
//! handshake message: the client verifies the server's certificate against the
//! fingerprint the SDP advertised and verifies the server's signature over the
//! key-exchange parameters, and the server verifies the client's
//! `CertificateVerify` signature over the transcript. Records after the
//! `ChangeCipherSpec` are sealed with AES-128-GCM under keys derived from the
//! ECDHE shared secret.

use std::collections::VecDeque;
use std::net::{SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

use super::crypto::{gcm_decrypt, gcm_encrypt, prf_sha256, sha256, AES128_KEY, GCM_NONCE};
use super::p256::{self, KeyPair};
use super::x509::{self, Certificate, PublicKeyBytes};

/// The DTLS 1.2 version marker carried in every record header.
pub(crate) const DTLS_VERSION: [u8; 2] = [0xFE, 0xFD];

/// The negotiated cipher suite: ECDHE with ECDSA authentication and AES-128-GCM.
pub(crate) const CIPHER_SUITE: u16 = 0xC0_2B;

/// The named curve used for key agreement.
pub(crate) const NAMED_CURVE_SECP256R1: u16 = 0x00_17;

/// The signature algorithm used for `ServerKeyExchange` and `CertificateVerify`.
pub(crate) const SIGNATURE_ALGORITHM: [u8; 2] = [0x08, 0x04];

const CONTENT_CHANGE_CIPHER_SPEC: u8 = 20;
const CONTENT_ALERT: u8 = 21;
const CONTENT_HANDSHAKE: u8 = 22;
const CONTENT_APPLICATION_DATA: u8 = 23;

const HS_CLIENT_HELLO: u8 = 1;
const HS_SERVER_HELLO: u8 = 2;
const HS_HELLO_VERIFY_REQUEST: u8 = 3;
const HS_CERTIFICATE: u8 = 11;
const HS_SERVER_KEY_EXCHANGE: u8 = 12;
const HS_CERTIFICATE_REQUEST: u8 = 13;
const HS_SERVER_HELLO_DONE: u8 = 14;
const HS_CERTIFICATE_VERIFY: u8 = 15;
const HS_CLIENT_KEY_EXCHANGE: u8 = 16;
const HS_FINISHED: u8 = 20;

const EXTENSION_SUPPORTED_GROUPS: u16 = 10;
const EXTENSION_SIGNATURE_ALGORITHMS: u16 = 13;

const ALERT_HANDSHAKE_FAILURE: u8 = 40;
const ALERT_BAD_CERTIFICATE: u8 = 42;
const ALERT_DECRYPT_ERROR: u8 = 51;

/// The role a peer takes in the handshake.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// The peer that opens the connection.
    Client,
    /// The peer that answers.
    Server,
}

/// The key material of one direction of a secured session.
#[derive(Clone, Copy)]
struct Keys {
    key: [u8; AES128_KEY],
    iv: [u8; 4],
}

/// A peer's identity: the key pair and the self-signed certificate that
/// carries the matching public key.
#[derive(Clone)]
pub(crate) struct Identity {
    key_pair: KeyPair,
    certificate: Certificate,
}

impl Identity {
    /// Mint a fresh identity for a peer.
    pub(crate) fn new(
        key_pair: KeyPair,
        certificate: Certificate,
    ) -> Self {
        Self {
            key_pair,
            certificate,
        }
    }

    /// The certificate this peer presents.
    pub(crate) fn certificate(&self) -> &Certificate {
        &self.certificate
    }
}

/// The peer a completed handshake authenticated.
pub(crate) struct VerifiedPeer {
    peer_fingerprint: String,
    peer_public_key: PublicKeyBytes,
}

impl VerifiedPeer {
    /// The fingerprint of the certificate the peer presented.
    pub(crate) fn peer_fingerprint(&self) -> &str {
        &self.peer_fingerprint
    }

    /// The public key the peer's certificate carries.
    pub(crate) fn peer_public_key(&self) -> &PublicKeyBytes {
        &self.peer_public_key
    }
}

/// The record header of a DTLS datagram.
fn parse_record(record: &[u8]) -> Result<(u8, u16, u64, &[u8]), String> {
    if record.len() < 13 {
        return Err("A DTLS record is shorter than its header".into());
    }
    let content_type = record[0];
    if record[1..3] != DTLS_VERSION {
        return Err("A DTLS record carries an unexpected version".into());
    }
    let epoch = u16::from_be_bytes(record[3..5].try_into().unwrap());
    let mut seq_bytes = [0u8; 8];
    seq_bytes[2..8].copy_from_slice(&record[5..11]);
    let seq = u64::from_be_bytes(seq_bytes);
    let length = u16::from_be_bytes(record[11..13].try_into().unwrap()) as usize;
    if record.len() < 13 + length {
        return Err("A DTLS record is truncated".into());
    }
    Ok((content_type, epoch, seq, &record[13..13 + length]))
}

/// Build a plaintext DTLS record.
fn build_record(content_type: u8, epoch: u16, seq: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(13 + payload.len());
    out.push(content_type);
    out.extend_from_slice(&DTLS_VERSION);
    out.extend_from_slice(&epoch.to_be_bytes());
    let mut seq_bytes = [0u8; 8];
    seq_bytes[2..8].copy_from_slice(&seq.to_be_bytes()[2..8]);
    out.extend_from_slice(&seq_bytes[2..8]);
    out.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

/// Seal a DTLS record with AES-128-GCM.
fn seal_record(
    keys: &Keys,
    epoch: u16,
    seq: u64,
    content_type: u8,
    plaintext: &[u8],
) -> Vec<u8> {
    let mut explicit = [0u8; 8];
    explicit[..2].copy_from_slice(&epoch.to_be_bytes());
    explicit[2..].copy_from_slice(&seq.to_be_bytes()[2..8]);
    let mut nonce = [0u8; GCM_NONCE];
    nonce[..4].copy_from_slice(&keys.iv);
    nonce[4..].copy_from_slice(&explicit);
    let mut aad = Vec::with_capacity(13);
    aad.extend_from_slice(&explicit);
    aad.push(content_type);
    aad.extend_from_slice(&DTLS_VERSION);
    aad.extend_from_slice(&(plaintext.len() as u16).to_be_bytes());
    let sealed = gcm_encrypt(&keys.key, &nonce, &aad, plaintext);
    let mut fragment = Vec::with_capacity(8 + sealed.len());
    fragment.extend_from_slice(&explicit);
    fragment.extend_from_slice(&sealed);
    build_record(content_type, epoch, seq, &fragment)
}

/// Open a sealed DTLS record with AES-128-GCM.
fn open_record(
    keys: &Keys,
    content_type: u8,
    epoch: u16,
    seq: u64,
    fragment: &[u8],
) -> Result<Vec<u8>, String> {
    if fragment.len() < 8 + 16 {
        return Err("An encrypted DTLS record is too short".into());
    }
    let (explicit, ciphertext) = fragment.split_at(8);
    let mut nonce = [0u8; GCM_NONCE];
    nonce[..4].copy_from_slice(&keys.iv);
    nonce[4..].copy_from_slice(explicit);
    let plaintext_len = ciphertext.len() - 16;
    let mut aad = Vec::with_capacity(13);
    aad.extend_from_slice(explicit);
    aad.push(content_type);
    aad.extend_from_slice(&DTLS_VERSION);
    aad.extend_from_slice(&(plaintext_len as u16).to_be_bytes());
    let plaintext = gcm_decrypt(&keys.key, &nonce, &aad, ciphertext)?;
    let mut expected = [0u8; 8];
    expected[..2].copy_from_slice(&epoch.to_be_bytes());
    expected[2..].copy_from_slice(&seq.to_be_bytes()[2..8]);
    if explicit != expected {
        return Err("An encrypted DTLS record carries the wrong sequence number".into());
    }
    Ok(plaintext)
}

/// The state the handshake state machine is in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    /// The client is about to send its `ClientHello`.
    SendClientHello,
    /// The client waits for the server flight.
    WaitServerFlight,
    /// The client waits for the server's `ChangeCipherSpec` and `Finished`.
    WaitServerFinished,
    /// The server waits for a `ClientHello`.
    WaitClientHello,
    /// The server waits for the client flight.
    WaitClientFlight,
    /// The handshake is complete.
    Complete,
}

/// One side of a DTLS handshake.
pub(crate) struct Endpoint {
    role: Role,
    socket: UdpSocket,
    remote: SocketAddr,
    identity: Identity,
    expected_peer_fingerprint: String,
    state: State,
    transcript: Vec<u8>,
    client_random: [u8; 32],
    server_random: [u8; 32],
    cookie: Vec<u8>,
    peer_certificate: Option<Vec<u8>>,
    peer_public_key: Option<PublicKeyBytes>,
    peer_ecdhe_public: Option<Vec<u8>>,
    ephemeral: Option<KeyPair>,
    master_secret: Option<Vec<u8>>,
    write_keys: Option<Keys>,
    read_keys: Option<Keys>,
    write_epoch: u16,
    write_seq: u64,
    read_epoch: u16,
    read_seq: u64,
    message_seq: u16,
    outbox: VecDeque<Vec<u8>>,
    plaintexts: VecDeque<Vec<u8>>,
}

impl Endpoint {
    /// Create one side of a handshake bound to a socket and a remote address.
    pub(crate) fn new(
        role: Role,
        socket: UdpSocket,
        remote: SocketAddr,
        identity: Identity,
        expected_peer_fingerprint: &str,
    ) -> Result<Self, String> {
        let mut client_random = [0u8; 32];
        let mut server_random = [0u8; 32];
        super::random_bytes(&mut client_random)?;
        super::random_bytes(&mut server_random)?;
        let state = match role {
            Role::Client => State::SendClientHello,
            Role::Server => State::WaitClientHello,
        };
        Ok(Self {
            role,
            socket,
            remote,
            identity,
            expected_peer_fingerprint: normalize_fingerprint(expected_peer_fingerprint),
            state,
            transcript: Vec::new(),
            client_random,
            server_random,
            cookie: Vec::new(),
            peer_certificate: None,
            peer_public_key: None,
            peer_ecdhe_public: None,
            ephemeral: None,
            master_secret: None,
            write_keys: None,
            read_keys: None,
            write_epoch: 0,
            write_seq: 0,
            read_epoch: 0,
            read_seq: 0,
            message_seq: 0,
            outbox: VecDeque::new(),
            plaintexts: VecDeque::new(),
        })
    }

    /// Whether the handshake has completed.
    pub(crate) fn is_finished(&self) -> bool {
        self.state == State::Complete
    }

    /// The peer this handshake authenticated, if it completed.
    pub(crate) fn verified_peer(&self) -> Option<VerifiedPeer> {
        let peer_fingerprint = self.peer_certificate.as_ref()?;
        let peer_public_key = self.peer_public_key?;
        Some(VerifiedPeer {
            peer_fingerprint: x509::fingerprint_of(peer_fingerprint),
            peer_public_key,
        })
    }

    /// The tag that binds a data channel packet to this session. Both sides
    /// derive it from the handshake randoms, so a packet only reads as part of
    /// this session.
    pub(crate) fn verification_tag(&self) -> [u8; 4] {
        let mut input = Vec::with_capacity(64);
        input.extend_from_slice(&self.client_random);
        input.extend_from_slice(&self.server_random);
        let digest = sha256(&input);
        [digest[0], digest[1], digest[2], digest[3]]
    }

    /// The application payloads decrypted since the last call.
    pub(crate) fn take_plaintexts(&mut self) -> Vec<Vec<u8>> {
        self.plaintexts.drain(..).collect()
    }

    /// Make progress: send a queued datagram or read one from the socket.
    pub(crate) fn pump(&mut self) -> Result<bool, String> {
        if self.state == State::SendClientHello {
            self.send_client_hello()?;
            return Ok(true);
        }
        if let Some(datagram) = self.outbox.pop_front() {
            self.socket
                .send_to(&datagram, self.remote)
                .map_err(|e| format!("DTLS datagram send failed: {e}"))?;
            return Ok(true);
        }
        self.socket
            .set_read_timeout(Some(Duration::from_millis(1)))
            .map_err(|e| e.to_string())?;
        let mut buf = [0u8; 4096];
        match self.socket.recv_from(&mut buf) {
            Ok((n, from)) => {
                if from != self.remote {
                    return Ok(true);
                }
                self.handle_datagram(&buf[..n])?;
                Ok(true)
            }
            Err(_) => Ok(false),
        }
    }

    /// Encrypt and queue an application payload for the peer.
    pub(crate) fn send_application(&mut self, payload: &[u8]) -> Result<(), String> {
        let keys = self
            .write_keys
            .ok_or("The secure channel is not established yet")?;
        let record = seal_record(
            &keys,
            self.write_epoch,
            self.write_seq,
            CONTENT_APPLICATION_DATA,
            payload,
        );
        self.write_seq = self.write_seq.wrapping_add(1);
        self.outbox.push_back(record);
        Ok(())
    }

    fn handle_datagram(&mut self, datagram: &[u8]) -> Result<(), String> {
        let (content_type, epoch, seq, payload) = parse_record(datagram)?;
        let plain = if epoch == 0 {
            payload.to_vec()
        } else {
            let keys = self
                .read_keys
                .ok_or("An encrypted record arrived before the change cipher spec")?;
            open_record(&keys, content_type, epoch, seq, payload)?
        };
        self.read_seq = self.read_seq.wrapping_add(1);
        match content_type {
            CONTENT_HANDSHAKE => {
                for message in split_handshake_messages(&plain)? {
                    self.handle_handshake(message)?;
                }
            }
            CONTENT_CHANGE_CIPHER_SPEC => {
                self.handle_change_cipher_spec()?;
            }
            CONTENT_ALERT => {
                let description = if plain.len() >= 2 { plain[1] } else { 0 };
                return Err(format!(
                    "The peer closed the DTLS session with alert {description}"
                ));
            }
            CONTENT_APPLICATION_DATA => {
                self.plaintexts.push_back(plain);
            }
            other => {
                return Err(format!("Unexpected DTLS content type {other}"));
            }
        }
        Ok(())
    }

    fn handle_change_cipher_spec(&mut self) -> Result<(), String> {
        let master = self
            .master_secret
            .clone()
            .ok_or("A change cipher spec arrived before the key exchange")?;
        let (client_keys, server_keys) = derive_keys(&master, &self.client_random, &self.server_random);
        let (write_keys, read_keys) = match self.role {
            Role::Client => (client_keys, server_keys),
            Role::Server => (server_keys, client_keys),
        };
        self.read_keys = Some(read_keys);
        self.write_keys = Some(write_keys);
        // The change cipher spec itself travels in the unprotected epoch, so
        // the protected epoch starts at one whichever side sends the spec
        // first.
        if self.write_epoch == 0 {
            self.write_epoch = 1;
        }
        if self.read_epoch == 0 {
            self.read_epoch = 1;
        }
        Ok(())
    }

    fn handle_handshake(&mut self, message: HandshakeMessage) -> Result<(), String> {
        match self.role {
            Role::Client => self.handle_client_message(message),
            Role::Server => self.handle_server_message(message),
        }
    }

    fn handle_client_message(&mut self, message: HandshakeMessage) -> Result<(), String> {
        match message.msg_type {
            HS_HELLO_VERIFY_REQUEST if self.state == State::WaitServerFlight => {
                let cookie = parse_cookie(&message.body)?;
                self.cookie = cookie;
                self.transcript.clear();
                self.message_seq = 0;
                self.state = State::SendClientHello;
                Ok(())
            }
            HS_SERVER_HELLO if self.state == State::WaitServerFlight => {
                self.transcript.extend_from_slice(&message.raw);
                let (server_random, cipher_suite) = parse_server_hello(&message.body)?;
                if cipher_suite != CIPHER_SUITE {
                    return Err(format!(
                        "The peer selected cipher suite {cipher_suite:#06x}, which this transport does not offer"
                    ));
                }
                self.server_random = server_random;
                Ok(())
            }
            HS_CERTIFICATE if self.state == State::WaitServerFlight => {
                let certificate = parse_certificate_list(&message.body)?;
                let key = x509::verify_self_signed(&certificate)?;
                let fingerprint = normalize_fingerprint(&x509::fingerprint_of(&certificate));
                if fingerprint != self.expected_peer_fingerprint {
                    return Err(
                        "The peer certificate fingerprint does not match the fingerprint the session description advertised"
                            .into(),
                    );
                }
                self.peer_certificate = Some(certificate);
                self.peer_public_key = Some(key);
                self.transcript.extend_from_slice(&message.raw);
                Ok(())
            }
            HS_SERVER_KEY_EXCHANGE if self.state == State::WaitServerFlight => {
                self.transcript.extend_from_slice(&message.raw);
                let exchange = parse_server_key_exchange(&message.body)?;
                if exchange.algorithm != SIGNATURE_ALGORITHM {
                    return Err(
                        "The peer signed the key exchange with an unsupported algorithm".into(),
                    );
                }
                let mut signed = Vec::with_capacity(64 + exchange.params.len());
                signed.extend_from_slice(&self.client_random);
                signed.extend_from_slice(&self.server_random);
                signed.extend_from_slice(&exchange.params);
                let digest = sha256(&signed);
                let parsed = p256::signature_from_der(&exchange.signature)?;
                let key = self
                    .peer_public_key
                    .ok_or("The peer sent a key exchange before its certificate")?;
                if !p256::ecdsa_verify(&key, &digest, &parsed) {
                    return Err(
                        "The server key exchange signature does not verify against the peer certificate"
                            .into(),
                    );
                }
                self.peer_ecdhe_public = Some(exchange.public);
                Ok(())
            }
            HS_CERTIFICATE_REQUEST if self.state == State::WaitServerFlight => {
                self.transcript.extend_from_slice(&message.raw);
                Ok(())
            }
            HS_SERVER_HELLO_DONE if self.state == State::WaitServerFlight => {
                self.transcript.extend_from_slice(&message.raw);
                self.send_client_flight()
            }
            HS_FINISHED if self.state == State::WaitServerFinished => {
                self.read_keys
                    .as_ref()
                    .ok_or("The peer finished before the change cipher spec")?;
                let master = self
                    .master_secret
                    .clone()
                    .ok_or("The peer finished before the key exchange")?;
                let expected = prf_sha256(
                    &master,
                    b"server finished",
                    &sha256(&self.transcript),
                    12,
                );
                if message.body != expected {
                    return Err("The peer finished message does not carry the expected verify data".into());
                }
                self.transcript.extend_from_slice(&message.raw);
                self.state = State::Complete;
                Ok(())
            }
            other => Err(format!(
                "Unexpected DTLS handshake message {other} from the server"
            )),
        }
    }

    fn handle_server_message(&mut self, message: HandshakeMessage) -> Result<(), String> {
        match message.msg_type {
            HS_CLIENT_HELLO if self.state == State::WaitClientHello => {
                let (cookie_offered, client_random) = parse_client_hello(&message.body)?;
                if cookie_offered != self.cookie || self.cookie.is_empty() {
                    let mut cookie = [0u8; 32];
                    super::random_bytes(&mut cookie)?;
                    self.cookie = cookie.to_vec();
                    let body = cookie_length_prefixed(&self.cookie);
                    let raw = handshake_message(HS_HELLO_VERIFY_REQUEST, 0, &body);
                    self.outbox.push_back(build_record(
                        CONTENT_HANDSHAKE,
                        self.write_epoch,
                        self.write_seq,
                        &raw,
                    ));
                    self.write_seq = self.write_seq.wrapping_add(1);
                    return Ok(());
                }
                // The key schedule, the master secret and the signatures all
                // cover the client random, so the server has to use the one
                // the client sent instead of a random of its own.
                self.client_random = client_random;
                self.transcript.clear();
                self.transcript.extend_from_slice(&message.raw);
                // The server flight is answered by the client flight, so the
                // server has to wait for that one from here on.
                self.state = State::WaitClientFlight;
                self.send_server_flight()
            }
            HS_CERTIFICATE if self.state == State::WaitClientFlight => {
                let certificate = parse_certificate_list(&message.body)?;
                let key = x509::verify_self_signed(&certificate)?;
                let fingerprint = normalize_fingerprint(&x509::fingerprint_of(&certificate));
                if fingerprint != self.expected_peer_fingerprint {
                    return Err(
                        "The peer certificate fingerprint does not match the fingerprint the session description advertised"
                            .into(),
                    );
                }
                self.peer_certificate = Some(certificate);
                self.peer_public_key = Some(key);
                self.transcript.extend_from_slice(&message.raw);
                Ok(())
            }
            HS_CLIENT_KEY_EXCHANGE if self.state == State::WaitClientFlight => {
                self.transcript.extend_from_slice(&message.raw);
                let public = parse_client_key_exchange(&message.body)?;
                let secret = self
                    .ephemeral
                    .as_ref()
                    .ok_or("The client sent a key exchange before the server did")?;
                let premaster = p256::ecdh(&secret.secret_bytes(), &public)?;
                self.master_secret = Some(prf_sha256(
                    &premaster,
                    b"master secret",
                    &[&self.client_random[..], &self.server_random[..]].concat(),
                    48,
                ));
                Ok(())
            }
            HS_CERTIFICATE_VERIFY if self.state == State::WaitClientFlight => {
                let (algorithm, signature) = parse_certificate_verify(&message.body)?;
                if algorithm != SIGNATURE_ALGORITHM {
                    return Err("The peer used an unsupported certificate signature algorithm".into());
                }
                let digest = sha256(&self.transcript);
                let parsed = p256::signature_from_der(&signature)?;
                let key = self
                    .peer_public_key
                    .ok_or("The peer verified a certificate it never sent")?;
                if !p256::ecdsa_verify(&key, &digest, &parsed) {
                    return Err(
                        "The peer certificate verify signature does not match the handshake transcript"
                            .into(),
                    );
                }
                self.transcript.extend_from_slice(&message.raw);
                Ok(())
            }
            HS_FINISHED if self.state == State::WaitClientFlight => {
                self.read_keys
                    .as_ref()
                    .ok_or("The peer finished before the change cipher spec")?;
                let master = self
                    .master_secret
                    .clone()
                    .ok_or("The peer finished before the key exchange")?;
                let expected = prf_sha256(
                    &master,
                    b"client finished",
                    &sha256(&self.transcript),
                    12,
                );
                if message.body != expected {
                    return Err("The peer finished message does not carry the expected verify data".into());
                }
                self.transcript.extend_from_slice(&message.raw);
                self.send_server_finished()
            }
            other => Err(format!(
                "Unexpected DTLS handshake message {other} from the client"
            )),
        }
    }

    fn send_client_hello(&mut self) -> Result<(), String> {
        let body = self.build_client_hello();
        let raw = handshake_message(HS_CLIENT_HELLO, self.message_seq, &body);
        self.message_seq += 1;
        if self.cookie.is_empty() {
            // The first ClientHello is a cookie probe and is not part of the
            // transcript the signatures cover.
            self.outbox.push_back(build_record(
                CONTENT_HANDSHAKE,
                self.write_epoch,
                self.write_seq,
                &raw,
            ));
            self.write_seq = self.write_seq.wrapping_add(1);
        } else {
            self.transcript.clear();
            self.transcript.extend_from_slice(&raw);
            self.outbox.push_back(build_record(
                CONTENT_HANDSHAKE,
                self.write_epoch,
                self.write_seq,
                &raw,
            ));
            self.write_seq = self.write_seq.wrapping_add(1);
        }
        self.state = State::WaitServerFlight;
        Ok(())
    }

    fn build_client_hello(&self) -> Vec<u8> {
        let mut body = Vec::with_capacity(128);
        body.extend_from_slice(&DTLS_VERSION);
        body.extend_from_slice(&self.client_random);
        body.push(0); // empty session id
        body.push(self.cookie.len() as u8);
        body.extend_from_slice(&self.cookie);
        body.extend_from_slice(&2u16.to_be_bytes());
        body.extend_from_slice(&CIPHER_SUITE.to_be_bytes());
        body.push(1); // one compression method
        body.push(0); // null compression

        let mut extensions = Vec::new();
        let mut groups = Vec::new();
        groups.extend_from_slice(&2u16.to_be_bytes());
        groups.extend_from_slice(&NAMED_CURVE_SECP256R1.to_be_bytes());
        extensions.extend_from_slice(&EXTENSION_SUPPORTED_GROUPS.to_be_bytes());
        extensions.extend_from_slice(&(groups.len() as u16).to_be_bytes());
        extensions.extend_from_slice(&groups);
        let mut algorithms = Vec::new();
        algorithms.extend_from_slice(&2u16.to_be_bytes());
        algorithms.extend_from_slice(&SIGNATURE_ALGORITHM);
        extensions.extend_from_slice(&EXTENSION_SIGNATURE_ALGORITHMS.to_be_bytes());
        extensions.extend_from_slice(&(algorithms.len() as u16).to_be_bytes());
        extensions.extend_from_slice(&algorithms);

        body.extend_from_slice(&(extensions.len() as u16).to_be_bytes());
        body.extend_from_slice(&extensions);
        body
    }

    fn send_client_flight(&mut self) -> Result<(), String> {
        let certificate_body = certificate_list_body(&self.identity.certificate);
        let certificate_raw = handshake_message(HS_CERTIFICATE, self.message_seq, &certificate_body);
        self.message_seq += 1;
        self.transcript.extend_from_slice(&certificate_raw);
        self.outbox.push_back(build_record(
            CONTENT_HANDSHAKE,
            self.write_epoch,
            self.write_seq,
            &certificate_raw,
        ));
        self.write_seq = self.write_seq.wrapping_add(1);

        let ephemeral = KeyPair::generate(&random_64()?)?;
        let public = ephemeral.public_bytes();
        let mut key_exchange_body = Vec::with_capacity(67);
        key_exchange_body.push(public.len() as u8);
        key_exchange_body.extend_from_slice(&public);
        let key_exchange_raw =
            handshake_message(HS_CLIENT_KEY_EXCHANGE, self.message_seq, &key_exchange_body);
        self.message_seq += 1;
        self.transcript.extend_from_slice(&key_exchange_raw);
        self.outbox.push_back(build_record(
            CONTENT_HANDSHAKE,
            self.write_epoch,
            self.write_seq,
            &key_exchange_raw,
        ));
        self.write_seq = self.write_seq.wrapping_add(1);

        let peer_public = self
            .peer_ecdhe_public
            .clone()
            .ok_or("The server never sent its key exchange parameters")?;
        let premaster = p256::ecdh(&ephemeral.secret_bytes(), &peer_public)?;
        self.ephemeral = Some(ephemeral);
        self.master_secret = Some(prf_sha256(
            &premaster,
            b"master secret",
            &[&self.client_random[..], &self.server_random[..]].concat(),
            48,
        ));

        let digest = sha256(&self.transcript);
        let mut nonce = [0u8; 32];
        super::random_bytes(&mut nonce)?;
        let signature = p256::ecdsa_sign(&self.identity.key_pair, &digest, &nonce)?;
        let mut verify_body = Vec::with_capacity(80);
        verify_body.extend_from_slice(&SIGNATURE_ALGORITHM);
        let der = p256::signature_to_der(&signature);
        verify_body.extend_from_slice(&(der.len() as u16).to_be_bytes());
        verify_body.extend_from_slice(&der);
        let verify_raw = handshake_message(HS_CERTIFICATE_VERIFY, self.message_seq, &verify_body);
        self.message_seq += 1;
        self.transcript.extend_from_slice(&verify_raw);
        self.outbox.push_back(build_record(
            CONTENT_HANDSHAKE,
            self.write_epoch,
            self.write_seq,
            &verify_raw,
        ));
        self.write_seq = self.write_seq.wrapping_add(1);

        self.outbox.push_back(build_record(
            CONTENT_CHANGE_CIPHER_SPEC,
            0,
            self.write_seq,
            &[1],
        ));
        self.write_seq = self.write_seq.wrapping_add(1);
        self.handle_change_cipher_spec()?;

        let master = self.master_secret.clone().unwrap_or_default();
        let verify_data = prf_sha256(
            &master,
            b"client finished",
            &sha256(&self.transcript),
            12,
        );
        let finished_raw = handshake_message(HS_FINISHED, self.message_seq, &verify_data);
        self.message_seq += 1;
        self.transcript.extend_from_slice(&finished_raw);
        // The finished message is the first record of the protected epoch, so
        // it travels sealed under the negotiated keys.
        let keys = self
            .write_keys
            .ok_or("The secure channel is not established yet")?;
        self.outbox.push_back(seal_record(
            &keys,
            self.write_epoch,
            self.write_seq,
            CONTENT_HANDSHAKE,
            &finished_raw,
        ));
        self.write_seq = self.write_seq.wrapping_add(1);
        self.state = State::WaitServerFinished;
        Ok(())
    }

    fn send_server_flight(&mut self) -> Result<(), String> {
        let mut server_hello = Vec::with_capacity(64);
        server_hello.extend_from_slice(&DTLS_VERSION);
        server_hello.extend_from_slice(&self.server_random);
        server_hello.push(0); // empty session id
        server_hello.extend_from_slice(&CIPHER_SUITE.to_be_bytes());
        server_hello.push(0); // null compression
        server_hello.extend_from_slice(&0u16.to_be_bytes()); // no extensions
        let raw = handshake_message(HS_SERVER_HELLO, self.message_seq, &server_hello);
        self.message_seq += 1;
        self.transcript.extend_from_slice(&raw);
        self.outbox.push_back(build_record(
            CONTENT_HANDSHAKE,
            self.write_epoch,
            self.write_seq,
            &raw,
        ));
        self.write_seq = self.write_seq.wrapping_add(1);

        let certificate_body = certificate_list_body(&self.identity.certificate);
        let certificate_raw = handshake_message(HS_CERTIFICATE, self.message_seq, &certificate_body);
        self.message_seq += 1;
        self.transcript.extend_from_slice(&certificate_raw);
        self.outbox.push_back(build_record(
            CONTENT_HANDSHAKE,
            self.write_epoch,
            self.write_seq,
            &certificate_raw,
        ));
        self.write_seq = self.write_seq.wrapping_add(1);

        let ephemeral = KeyPair::generate(&random_64()?)?;
        let public = ephemeral.public_bytes();
        // The secret half answers the client's key exchange, so the server has
        // to keep it until that message arrives.
        self.ephemeral = Some(ephemeral);
        let mut parameters = Vec::with_capacity(70);
        parameters.push(3); // named_curve
        parameters.extend_from_slice(&NAMED_CURVE_SECP256R1.to_be_bytes());
        parameters.push(public.len() as u8);
        parameters.extend_from_slice(&public);
        let mut signed = Vec::with_capacity(64 + parameters.len());
        signed.extend_from_slice(&self.client_random);
        signed.extend_from_slice(&self.server_random);
        signed.extend_from_slice(&parameters);
        let digest = sha256(&signed);
        let mut nonce = [0u8; 32];
        super::random_bytes(&mut nonce)?;
        let signature = p256::ecdsa_sign(&self.identity.key_pair, &digest, &nonce)?;
        let der = p256::signature_to_der(&signature);
        let mut body = parameters;
        body.extend_from_slice(&2u16.to_be_bytes());
        body.extend_from_slice(&SIGNATURE_ALGORITHM);
        body.extend_from_slice(&(der.len() as u16).to_be_bytes());
        body.extend_from_slice(&der);
        let key_exchange_raw = handshake_message(HS_SERVER_KEY_EXCHANGE, self.message_seq, &body);
        self.message_seq += 1;
        self.transcript.extend_from_slice(&key_exchange_raw);
        self.outbox.push_back(build_record(
            CONTENT_HANDSHAKE,
            self.write_epoch,
            self.write_seq,
            &key_exchange_raw,
        ));
        self.write_seq = self.write_seq.wrapping_add(1);

        let mut request_body = Vec::with_capacity(16);
        request_body.push(1); // one certificate type
        request_body.push(64); // ecdsa_sign
        request_body.extend_from_slice(&2u16.to_be_bytes());
        request_body.extend_from_slice(&SIGNATURE_ALGORITHM);
        request_body.extend_from_slice(&0u16.to_be_bytes());
        let request_raw =
            handshake_message(HS_CERTIFICATE_REQUEST, self.message_seq, &request_body);
        self.message_seq += 1;
        self.transcript.extend_from_slice(&request_raw);
        self.outbox.push_back(build_record(
            CONTENT_HANDSHAKE,
            self.write_epoch,
            self.write_seq,
            &request_raw,
        ));
        self.write_seq = self.write_seq.wrapping_add(1);

        let done_raw = handshake_message(HS_SERVER_HELLO_DONE, self.message_seq, &[]);
        self.message_seq += 1;
        self.transcript.extend_from_slice(&done_raw);
        self.outbox.push_back(build_record(
            CONTENT_HANDSHAKE,
            self.write_epoch,
            self.write_seq,
            &done_raw,
        ));
        self.write_seq = self.write_seq.wrapping_add(1);
        Ok(())
    }

    fn send_server_finished(&mut self) -> Result<(), String> {
        self.outbox.push_back(build_record(
            CONTENT_CHANGE_CIPHER_SPEC,
            0,
            self.write_seq,
            &[1],
        ));
        self.write_seq = self.write_seq.wrapping_add(1);
        self.handle_change_cipher_spec()?;
        let master = self.master_secret.clone().unwrap_or_default();
        let verify_data = prf_sha256(
            &master,
            b"server finished",
            &sha256(&self.transcript),
            12,
        );
        let finished_raw = handshake_message(HS_FINISHED, self.message_seq, &verify_data);
        self.message_seq += 1;
        self.transcript.extend_from_slice(&finished_raw);
        // The finished message is the first record of the protected epoch, so
        // it travels sealed under the negotiated keys.
        let keys = self
            .write_keys
            .ok_or("The secure channel is not established yet")?;
        self.outbox.push_back(seal_record(
            &keys,
            self.write_epoch,
            self.write_seq,
            CONTENT_HANDSHAKE,
            &finished_raw,
        ));
        self.write_seq = self.write_seq.wrapping_add(1);
        self.state = State::Complete;
        Ok(())
    }
}

/// Drive both sides of a handshake until it completes or the deadline passes.
pub(crate) fn negotiate(
    client: &mut Endpoint,
    server: &mut Endpoint,
    deadline: Instant,
) -> Result<(), String> {
    loop {
        let mut progressed = false;
        progressed |= client.pump()?;
        progressed |= server.pump()?;
        if client.is_finished() && server.is_finished() {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err("The DTLS handshake did not complete before the deadline".into());
        }
        if !progressed {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// Derive the master secret and the per-direction record keys.
fn derive_keys(
    master_secret: &[u8],
    client_random: &[u8; 32],
    server_random: &[u8; 32],
) -> (Keys, Keys) {
    let block = prf_sha256(
        master_secret,
        b"key expansion",
        &[&server_random[..], &client_random[..]].concat(),
        40,
    );
    let mut client_key = [0u8; AES128_KEY];
    client_key.copy_from_slice(&block[0..16]);
    let mut server_key = [0u8; AES128_KEY];
    server_key.copy_from_slice(&block[16..32]);
    let mut client_iv = [0u8; 4];
    client_iv.copy_from_slice(&block[32..36]);
    let mut server_iv = [0u8; 4];
    server_iv.copy_from_slice(&block[36..40]);
    (
        Keys {
            key: client_key,
            iv: client_iv,
        },
        Keys {
            key: server_key,
            iv: server_iv,
        },
    )
}

/// One handshake message with its raw bytes.
struct HandshakeMessage {
    msg_type: u8,
    body: Vec<u8>,
    raw: Vec<u8>,
}

/// Frame a handshake message with the DTLS header.
fn handshake_message(msg_type: u8, message_seq: u16, body: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(12 + body.len());
    raw.push(msg_type);
    raw.push((body.len() >> 16) as u8);
    raw.push((body.len() >> 8) as u8);
    raw.push(body.len() as u8);
    raw.extend_from_slice(&message_seq.to_be_bytes());
    raw.extend_from_slice(&[0, 0, 0]);
    raw.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
    raw.extend_from_slice(body);
    raw
}

/// Split a handshake record into the messages it carries.
fn split_handshake_messages(payload: &[u8]) -> Result<Vec<HandshakeMessage>, String> {
    let mut messages = Vec::new();
    let mut offset = 0usize;
    while offset + 12 <= payload.len() {
        let msg_type = payload[offset];
        let length = ((payload[offset + 1] as usize) << 16)
            | ((payload[offset + 2] as usize) << 8)
            | payload[offset + 3] as usize;
        let fragment_offset = ((payload[offset + 6] as usize) << 16)
            | ((payload[offset + 7] as usize) << 8)
            | payload[offset + 8] as usize;
        let fragment_length = ((payload[offset + 9] as usize) << 16)
            | ((payload[offset + 10] as usize) << 8)
            | payload[offset + 11] as usize;
        if offset + 12 + length > payload.len() {
            return Err("A DTLS handshake message is truncated".into());
        }
        if fragment_offset != 0 || fragment_length != length {
            return Err("A fragmented DTLS handshake message is not supported".into());
        }
        let body = payload[offset + 12..offset + 12 + length].to_vec();
        messages.push(HandshakeMessage {
            msg_type,
            raw: payload[offset..offset + 12 + length].to_vec(),
            body,
        });
        offset += 12 + length;
    }
    Ok(messages)
}

fn parse_server_hello(body: &[u8]) -> Result<([u8; 32], u16), String> {
    if body.len() < 39 {
        return Err("The server hello message is truncated".into());
    }
    let mut random = [0u8; 32];
    random.copy_from_slice(&body[2..34]);
    let session_id_len = body[34] as usize;
    if body.len() < 35 + session_id_len + 3 {
        return Err("The server hello message is truncated".into());
    }
    let cipher_suite = u16::from_be_bytes(
        body[35 + session_id_len..37 + session_id_len]
            .try_into()
            .unwrap(),
    );
    Ok((random, cipher_suite))
}

fn parse_client_hello(body: &[u8]) -> Result<(Vec<u8>, [u8; 32]), String> {
    if body.len() < 34 {
        return Err("The client hello message is truncated".into());
    }
    let mut client_random = [0u8; 32];
    client_random.copy_from_slice(&body[2..34]);
    let session_id_len = body[34] as usize;
    if body.len() < 35 + session_id_len {
        return Err("The client hello message is truncated".into());
    }
    let cookie_len = body[35 + session_id_len] as usize;
    if body.len() < 36 + session_id_len + cookie_len {
        return Err("The client hello message is truncated".into());
    }
    let cookie = body[36 + session_id_len..36 + session_id_len + cookie_len].to_vec();
    Ok((cookie, client_random))
}

fn parse_cookie(body: &[u8]) -> Result<Vec<u8>, String> {
    if body.len() < 2 {
        return Err("The hello verify request is truncated".into());
    }
    let len = u16::from_be_bytes(body[0..2].try_into().unwrap()) as usize;
    if body.len() < 2 + len {
        return Err("The hello verify request is truncated".into());
    }
    Ok(body[2..2 + len].to_vec())
}

fn cookie_length_prefixed(cookie: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(cookie.len() + 2);
    body.extend_from_slice(&(cookie.len() as u16).to_be_bytes());
    body.extend_from_slice(cookie);
    body
}

fn parse_certificate_list(body: &[u8]) -> Result<Vec<u8>, String> {
    if body.len() < 3 {
        return Err("The certificate message is truncated".into());
    }
    let list_len = ((body[0] as usize) << 16) | ((body[1] as usize) << 8) | body[2] as usize;
    if body.len() < 3 + list_len {
        return Err("The certificate message is truncated".into());
    }
    let mut cursor = &body[3..3 + list_len];
    let mut certificates = Vec::new();
    while !cursor.is_empty() {
        if cursor.len() < 3 {
            return Err("The certificate list is truncated".into());
        }
        let len = ((cursor[0] as usize) << 16) | ((cursor[1] as usize) << 8) | cursor[2] as usize;
        if cursor.len() < 3 + len {
            return Err("The certificate list is truncated".into());
        }
        certificates.push(cursor[3..3 + len].to_vec());
        cursor = &cursor[3 + len..];
    }
    certificates
        .into_iter()
        .next()
        .ok_or_else(|| "The certificate message carries no certificate".to_string())
}

fn certificate_list_body(certificate: &Certificate) -> Vec<u8> {
    let der = certificate.der();
    let mut body = Vec::with_capacity(der.len() + 6);
    body.push((der.len() >> 16) as u8);
    body.push((der.len() >> 8) as u8);
    body.push(der.len() as u8);
    body.extend_from_slice(der);
    let mut out = Vec::with_capacity(body.len() + 3);
    out.push((body.len() >> 16) as u8);
    out.push((body.len() >> 8) as u8);
    out.push(body.len() as u8);
    out.extend_from_slice(&body);
    out
}

/// The contents of a server key exchange message.
struct ServerKeyExchange {
    /// The ephemeral public key the server offers.
    public: Vec<u8>,
    /// The bytes the server signed: the curve and the public key.
    params: Vec<u8>,
    /// The signature algorithm the server chose.
    algorithm: [u8; 2],
    /// The signature over the parameters.
    signature: Vec<u8>,
}

/// Read the server key exchange message.
fn parse_server_key_exchange(body: &[u8]) -> Result<ServerKeyExchange, String> {
    if body.len() < 4 {
        return Err("The server key exchange message is truncated".into());
    }
    if body[0] != 3 {
        return Err("The server key exchange does not use a named curve".into());
    }
    let curve = u16::from_be_bytes(body[1..3].try_into().unwrap());
    if curve != NAMED_CURVE_SECP256R1 {
        return Err(format!("The server key exchange uses curve {curve:#06x}"));
    }
    let point_len = body[3] as usize;
    if body.len() < 4 + point_len + 6 {
        return Err("The server key exchange message is truncated".into());
    }
    let public = body[4..4 + point_len].to_vec();
    let params = body[..4 + point_len].to_vec();
    let mut cursor = 4 + point_len;
    let algorithm_len =
        u16::from_be_bytes(body[cursor..cursor + 2].try_into().unwrap()) as usize;
    cursor += 2;
    if algorithm_len != 2 || body.len() < cursor + 2 {
        return Err("The server key exchange carries an unusable signature algorithm".into());
    }
    let algorithm = [body[cursor], body[cursor + 1]];
    cursor += 2;
    let signature_len =
        u16::from_be_bytes(body[cursor..cursor + 2].try_into().unwrap()) as usize;
    cursor += 2;
    if body.len() < cursor + signature_len {
        return Err("The server key exchange message is truncated".into());
    }
    let signature = body[cursor..cursor + signature_len].to_vec();
    Ok(ServerKeyExchange {
        public,
        params,
        algorithm,
        signature,
    })
}

fn parse_client_key_exchange(body: &[u8]) -> Result<Vec<u8>, String> {
    if body.is_empty() {
        return Err("The client key exchange message is truncated".into());
    }
    let len = body[0] as usize;
    if body.len() < 1 + len {
        return Err("The client key exchange message is truncated".into());
    }
    Ok(body[1..1 + len].to_vec())
}

fn parse_certificate_verify(body: &[u8]) -> Result<([u8; 2], Vec<u8>), String> {
    if body.len() < 4 {
        return Err("The certificate verify message is truncated".into());
    }
    let algorithm = [body[0], body[1]];
    let len = u16::from_be_bytes(body[2..4].try_into().unwrap()) as usize;
    if body.len() < 4 + len {
        return Err("The certificate verify message is truncated".into());
    }
    Ok((algorithm, body[4..4 + len].to_vec()))
}

/// Compare fingerprints without caring about case or separators.
fn normalize_fingerprint(value: &str) -> String {
    value
        .chars()
        .filter(|c| c.is_ascii_hexdigit())
        .map(|c| c.to_ascii_uppercase())
        .collect()
}

/// Draw 32 random bytes.
fn random_32() -> Result<[u8; 32], String> {
    let mut out = [0u8; 32];
    super::random_bytes(&mut out)?;
    Ok(out)
}

/// Draw 64 random bytes.
fn random_64() -> Result<[u8; 64], String> {
    let mut out = [0u8; 64];
    super::random_bytes(&mut out)?;
    Ok(out)
}

/// The alert description sent when a handshake fails.
pub(crate) const ALERT_HANDSHAKE_FAILURE_CODE: u8 = ALERT_HANDSHAKE_FAILURE;
/// The alert description sent when a peer certificate is rejected.
pub(crate) const ALERT_BAD_CERTIFICATE_CODE: u8 = ALERT_BAD_CERTIFICATE;
/// The alert description sent when a record fails authentication.
pub(crate) const ALERT_DECRYPT_ERROR_CODE: u8 = ALERT_DECRYPT_ERROR;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::web_page::script::peer_transport::generate_identity;

    /// A client and a server bound to the loopback interface, each expecting
    /// the other's certificate fingerprint.
    fn loopback_pair() -> Result<(Endpoint, Endpoint, String, String), String> {
        let client_socket = UdpSocket::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        let server_socket = UdpSocket::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        let client_addr = client_socket.local_addr().map_err(|e| e.to_string())?;
        let server_addr = server_socket.local_addr().map_err(|e| e.to_string())?;
        let client_identity = generate_identity()?;
        let server_identity = generate_identity()?;
        let client_fingerprint = client_identity.certificate().fingerprint().to_string();
        let server_fingerprint = server_identity.certificate().fingerprint().to_string();
        let client = Endpoint::new(
            Role::Client,
            client_socket,
            server_addr,
            client_identity,
            &server_fingerprint,
        )?;
        let server = Endpoint::new(
            Role::Server,
            server_socket,
            client_addr,
            server_identity,
            &client_fingerprint,
        )?;
        Ok((client, server, client_fingerprint, server_fingerprint))
    }

    #[test]
    fn a_handshake_completes_and_authenticates_the_peer() {
        let (mut client, mut server, client_fingerprint, server_fingerprint) =
            loopback_pair().unwrap();
        negotiate(
            &mut client,
            &mut server,
            Instant::now() + Duration::from_secs(20),
        )
        .unwrap();
        assert!(client.is_finished());
        assert!(server.is_finished());
        let client_peer = client.verified_peer().unwrap();
        let server_peer = server.verified_peer().unwrap();
        assert_eq!(client_peer.peer_fingerprint(), server_fingerprint);
        assert_eq!(server_peer.peer_fingerprint(), client_fingerprint);
    }

    #[test]
    fn application_data_crosses_the_transport() {
        let (mut client, mut server, _, _) = loopback_pair().unwrap();
        negotiate(
            &mut client,
            &mut server,
            Instant::now() + Duration::from_secs(20),
        )
        .unwrap();
        client.send_application(b"hello-rtc").unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut received = Vec::new();
        while received.is_empty() && Instant::now() < deadline {
            client.pump().unwrap();
            server.pump().unwrap();
            received = server.take_plaintexts();
        }
        assert_eq!(received, vec![b"hello-rtc".to_vec()]);
    }

    #[test]
    fn a_mismatched_fingerprint_is_rejected() {
        let client_socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        let server_socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        let client_addr = client_socket.local_addr().unwrap();
        let server_addr = server_socket.local_addr().unwrap();
        let client_identity = generate_identity().unwrap();
        let server_identity = generate_identity().unwrap();
        let client_fingerprint = client_identity.certificate().fingerprint().to_string();
        // The client expects a fingerprint the server does not have.
        let mut client = Endpoint::new(
            Role::Client,
            client_socket,
            server_addr,
            client_identity,
            &client_fingerprint,
        )
        .unwrap();
        let mut server = Endpoint::new(
            Role::Server,
            server_socket,
            client_addr,
            server_identity,
            &client_fingerprint,
        )
        .unwrap();
        let outcome = negotiate(
            &mut client,
            &mut server,
            Instant::now() + Duration::from_secs(20),
        );
        assert!(outcome.is_err());
        assert!(outcome
            .unwrap_err()
            .contains("fingerprint does not match"));
    }
}
