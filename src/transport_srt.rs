//! Low-latency transport: the packet framing a studio feed runs over, the
//! machinery that keeps the feed whole, the forward error correction that
//! repairs what the network loses, the key handling that keeps the feed
//! private, and the frame path that carries pictures between machines on a
//! local network.
//!
//! Eight parts, each usable on its own:
//!
//! 1. *Framing* — the data packet and the control packet, the sixteen-byte
//!    header they share, and the bytes each control message carries.
//! 2. *The handshake* — the induction and conclusion messages two machines
//!    exchange before the feed starts, and the state machine that drives the
//!    caller, the listener and the rendezvous role.
//! 3. *Settings* — the latency, the idle timeout, the datagram size, the
//!    bandwidth overhead and the correction matrix a link runs with.
//! 4. *Reliability* — the send window that holds the packets the peer has not
//!    acknowledged, the receive buffer that takes the packets out of order,
//!    the loss report that asks for the missing ones again, and the late drop
//!    that stops a missing packet from holding the feed back.
//! 5. *Correction* — the two-dimensional parity that repairs a lost packet
//!    from the row or from the column it belongs to.
//! 6. *Keys* — the passphrase, the derivation of the session key, the block
//!    cipher that wraps it and the counter mode that carries the payload.
//! 7. *The frame path* — the frame packet a studio sends over a local
//!    network, and the beacon that tells the other machines what it carries.
//! 8. *The socket path* — the UDP socket that carries the handshake, the
//!    packets, the acknowledgements and the loss reports between two
//!    machines, and the end of a link that binds, connects and reads.
//!
//! # The header
//!
//! Every packet starts with a sixteen-byte header of four big-endian words.
//! The first word carries the packet sequence number of a data packet, and
//! the top bit of that word tells a data packet from a control packet: the
//! bit is clear on a data packet, whose sequence number therefore uses
//! thirty-one bits, and set on a control packet, whose lower half carries
//! the control type and whose upper half carries the control information.
//!
//! The second word of a data packet carries the position of the packet inside
//! the message it belongs to, the order flag, the flag that says the payload
//! is encrypted, the count of how often the packet has been sent again, and
//! the number of the message the packet belongs to. The third word is the
//! timestamp of the packet in microseconds and the fourth is the socket the
//! packet is addressed to.
//!
//! A control packet uses the same four words: the type and the information in
//! the first, the timestamp in the second, the addressed socket in the third
//! and a type-specific number in the fourth. The bytes that follow carry the
//! message itself — the handshake fields, the acknowledgement numbers, the
//! ranges of the lost packets, the message numbers to drop.
//!
//! # Bounds
//!
//! Every bound this module applies is one the caller supplies: the latency,
//! the idle timeout, the datagram size, the bandwidth overhead, the shape of
//! the correction matrix and the size of the send window. The module states
//! no ceiling of its own, holds no unsafe code and starts no program.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::ErrorKind;
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

/// The result of an operation the module can refuse.
pub type R<T> = Result<T, String>;

/// The length of the header every packet carries.
pub const HEADER_LEN: usize = 16;

/// The length of the handshake message that follows a handshake control
/// packet: the protocol revision, the encryption field, the extension field,
/// the first sequence number, the datagram size, the flow window, the
/// handshake phase, the socket number, the cookie and the peer address.
pub const HANDSHAKE_BODY_LEN: usize = 48;

/// The protocol revision this module speaks in the handshake.
pub const HANDSHAKE_REVISION: u32 = 5;

// ---------------------------------------------------------------------------
// Reading and writing numbers
// ---------------------------------------------------------------------------

/// Read a big-endian number of four bytes.
fn be_u32(bytes: &[u8]) -> u32 {
    ((bytes[0] as u32) << 24)
        | ((bytes[1] as u32) << 16)
        | ((bytes[2] as u32) << 8)
        | (bytes[3] as u32)
}

/// Read a big-endian number of two bytes.
fn be_u16(bytes: &[u8]) -> u16 {
    ((bytes[0] as u16) << 8) | (bytes[1] as u16)
}

/// Write a big-endian number of four bytes.
fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

/// Write a big-endian number of two bytes.
fn put_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_be_bytes());
}

// ---------------------------------------------------------------------------
// Framing
// ---------------------------------------------------------------------------

/// Where a packet sits inside the message it belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FragmentPosition {
    /// The whole message rides in this one packet.
    Only,
    /// The first packet of a message.
    First,
    /// A packet between the first and the last.
    Middle,
    /// The last packet of a message.
    Last,
}

impl FragmentPosition {
    /// The two bits the header carries for this position.
    pub const fn code(self) -> u32 {
        match self {
            FragmentPosition::Only => 0b00,
            FragmentPosition::First => 0b10,
            FragmentPosition::Middle => 0b11,
            FragmentPosition::Last => 0b01,
        }
    }

    /// The position the two bits stand for.
    pub fn from_code(code: u32) -> R<Self> {
        match code & 0b11 {
            0b00 => Ok(FragmentPosition::Only),
            0b01 => Ok(FragmentPosition::Last),
            0b10 => Ok(FragmentPosition::First),
            _ => Ok(FragmentPosition::Middle),
        }
    }

    /// Whether the position opens a message.
    pub const fn opens_message(self) -> bool {
        matches!(self, FragmentPosition::Only | FragmentPosition::First)
    }

    /// Whether the position closes a message.
    pub const fn closes_message(self) -> bool {
        matches!(self, FragmentPosition::Only | FragmentPosition::Last)
    }
}

/// A data packet: the header the protocol defines and the payload that
/// rides in it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DataPacket {
    /// The sequence number of the packet, counted from the first packet of
    /// the link.
    pub sequence: u32,
    /// Where the packet sits inside its message.
    pub position: FragmentPosition,
    /// Whether the packet arrived in the order it was sent.
    pub in_order: bool,
    /// Whether the payload is encrypted.
    pub encrypted: bool,
    /// How often the packet has been sent again.
    pub retransmission: u8,
    /// The number of the message the packet belongs to.
    pub message_number: u32,
    /// The time the packet carries, in microseconds.
    pub timestamp_us: u32,
    /// The socket the packet is addressed to.
    pub destination_id: u32,
    /// The bytes the packet carries.
    pub payload: Vec<u8>,
}

impl DataPacket {
    /// The largest sequence number a data packet can carry.
    pub const MAX_SEQUENCE: u32 = 0x7FFF_FFFF;
    /// The largest message number the header can carry.
    pub const MAX_MESSAGE_NUMBER: u32 = 0x01FF_FFFF;

    /// A data packet that starts a message.
    pub fn new(
        sequence: u32,
        message_number: u32,
        timestamp_us: u32,
        position: FragmentPosition,
        payload: Vec<u8>,
    ) -> Self {
        Self {
            sequence,
            position,
            in_order: true,
            encrypted: false,
            retransmission: 0,
            message_number,
            timestamp_us,
            destination_id: 0,
            payload,
        }
    }

    /// The bytes of the packet.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + self.payload.len());
        put_u32(&mut out, self.sequence & Self::MAX_SEQUENCE);
        let flags = (self.position.code() << 30)
            | ((self.in_order as u32) << 29)
            | ((self.encrypted as u32) << 28)
            | (((self.retransmission as u32) & 0b111) << 25)
            | (self.message_number & Self::MAX_MESSAGE_NUMBER);
        put_u32(&mut out, flags);
        put_u32(&mut out, self.timestamp_us);
        put_u32(&mut out, self.destination_id);
        out.extend_from_slice(&self.payload);
        out
    }

    /// Read a data packet from its bytes.
    pub fn decode(bytes: &[u8]) -> R<Self> {
        if bytes.len() < HEADER_LEN {
            return Err("the packet is shorter than its header".into());
        }
        let first = be_u32(&bytes[0..4]);
        if first & 0x8000_0000 != 0 {
            return Err("the packet is a control packet".into());
        }
        let flags = be_u32(&bytes[4..8]);
        Ok(Self {
            sequence: first & Self::MAX_SEQUENCE,
            position: FragmentPosition::from_code(flags >> 30)?,
            in_order: flags & (1 << 29) != 0,
            encrypted: flags & (1 << 28) != 0,
            retransmission: ((flags >> 25) & 0b111) as u8,
            message_number: flags & Self::MAX_MESSAGE_NUMBER,
            timestamp_us: be_u32(&bytes[8..12]),
            destination_id: be_u32(&bytes[12..16]),
            payload: bytes[HEADER_LEN..].to_vec(),
        })
    }
}

/// The kinds of control message the protocol carries.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ControlType {
    /// The handshake that opens a link.
    Handshake,
    /// The message that says the link is still there.
    Keepalive,
    /// The acknowledgement of the packets received so far.
    Ack,
    /// The loss report that names the packets that never arrived.
    Nak,
    /// The warning that the sender cannot keep up.
    CongestionWarning,
    /// The message that closes a link.
    Shutdown,
    /// The answer to an acknowledgement.
    AckAck,
    /// The request to drop a message.
    DropReq,
    /// The report that the peer is unwell.
    PeerError,
    /// The group of correction packets.
    Fec,
    /// A message the protocol reserves for another use.
    Extension(u16),
}

impl ControlType {
    /// The number the header carries for this kind of message.
    pub const fn code(self) -> u16 {
        match self {
            ControlType::Handshake => 0x0000,
            ControlType::Keepalive => 0x0001,
            ControlType::Ack => 0x0002,
            ControlType::Nak => 0x0003,
            ControlType::CongestionWarning => 0x0004,
            ControlType::Shutdown => 0x0005,
            ControlType::AckAck => 0x0006,
            ControlType::DropReq => 0x0007,
            ControlType::PeerError => 0x0008,
            ControlType::Fec => 0x0009,
            ControlType::Extension(code) => code,
        }
    }

    /// The kind of message a number stands for.
    pub fn from_code(code: u16) -> Self {
        match code {
            0x0000 => ControlType::Handshake,
            0x0001 => ControlType::Keepalive,
            0x0002 => ControlType::Ack,
            0x0003 => ControlType::Nak,
            0x0004 => ControlType::CongestionWarning,
            0x0005 => ControlType::Shutdown,
            0x0006 => ControlType::AckAck,
            0x0007 => ControlType::DropReq,
            0x0008 => ControlType::PeerError,
            0x0009 => ControlType::Fec,
            other => ControlType::Extension(other),
        }
    }
}

/// A control packet: the header the protocol defines and the bytes the
/// message carries.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ControlPacket {
    /// The kind of message.
    pub control_type: ControlType,
    /// The number the header carries beside the kind.
    pub info: u16,
    /// The time the message carries, in microseconds.
    pub timestamp_us: u32,
    /// The socket the message is addressed to.
    pub destination_id: u32,
    /// The number that belongs to the kind of the message.
    pub additional: u32,
    /// The bytes the message carries.
    pub payload: Vec<u8>,
}

impl ControlPacket {
    /// A control packet that carries nothing but its kind.
    pub fn new(control_type: ControlType, timestamp_us: u32, destination_id: u32) -> Self {
        Self {
            control_type,
            info: 0,
            timestamp_us,
            destination_id,
            additional: 0,
            payload: Vec::new(),
        }
    }

    /// The bytes of the packet.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + self.payload.len());
        put_u32(
            &mut out,
            0x8000_0000 | (((self.info as u32) & 0x7FFF) << 16) | (self.control_type.code() as u32),
        );
        put_u32(&mut out, self.timestamp_us);
        put_u32(&mut out, self.destination_id);
        put_u32(&mut out, self.additional);
        out.extend_from_slice(&self.payload);
        out
    }

    /// Read a control packet from its bytes.
    pub fn decode(bytes: &[u8]) -> R<Self> {
        if bytes.len() < HEADER_LEN {
            return Err("the packet is shorter than its header".into());
        }
        let first = be_u32(&bytes[0..4]);
        if first & 0x8000_0000 == 0 {
            return Err("the packet is a data packet".into());
        }
        Ok(Self {
            control_type: ControlType::from_code((first & 0xFFFF) as u16),
            info: ((first >> 16) & 0x7FFF) as u16,
            timestamp_us: be_u32(&bytes[4..8]),
            destination_id: be_u32(&bytes[8..12]),
            additional: be_u32(&bytes[12..16]),
            payload: bytes[HEADER_LEN..].to_vec(),
        })
    }
}

/// A packet of either kind.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Packet {
    /// A packet that carries part of a message.
    Data(DataPacket),
    /// A packet that carries a message of the protocol.
    Control(ControlPacket),
}

impl Packet {
    /// The bytes of the packet.
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Packet::Data(packet) => packet.encode(),
            Packet::Control(packet) => packet.encode(),
        }
    }

    /// Read a packet of either kind from its bytes.
    pub fn decode(bytes: &[u8]) -> R<Self> {
        if bytes.len() < HEADER_LEN {
            return Err("the packet is shorter than its header".into());
        }
        if be_u32(&bytes[0..4]) & 0x8000_0000 != 0 {
            Ok(Packet::Control(ControlPacket::decode(bytes)?))
        } else {
            Ok(Packet::Data(DataPacket::decode(bytes)?))
        }
    }
}

/// The numbers an acknowledgement carries.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AckInfo {
    /// The sequence number of the last packet received in order.
    pub ack_sequence: u32,
    /// The time the last acknowledgement took to come back, in microseconds.
    pub round_trip_us: u32,
    /// The spread of the measured round trip, in microseconds.
    pub round_trip_variance_us: u32,
    /// The room the receiver has left, in bytes.
    pub available_buffer_bytes: u32,
    /// The rate the receiver takes packets in, in packets per second.
    pub packets_receiving_rate: u32,
    /// The capacity the receiver measures on the link, in packets per second.
    pub estimated_link_capacity: u32,
    /// The rate the receiver takes bytes in, in bytes per second.
    pub receiving_rate: u32,
}

impl AckInfo {
    /// The bytes of the acknowledgement.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(28);
        put_u32(&mut out, self.ack_sequence);
        put_u32(&mut out, self.round_trip_us);
        put_u32(&mut out, self.round_trip_variance_us);
        put_u32(&mut out, self.available_buffer_bytes);
        put_u32(&mut out, self.packets_receiving_rate);
        put_u32(&mut out, self.estimated_link_capacity);
        put_u32(&mut out, self.receiving_rate);
        out
    }

    /// Read an acknowledgement from its bytes.
    pub fn decode(bytes: &[u8]) -> R<Self> {
        if bytes.len() < 28 {
            return Err("the acknowledgement is shorter than it should be".into());
        }
        Ok(Self {
            ack_sequence: be_u32(&bytes[0..4]),
            round_trip_us: be_u32(&bytes[4..8]),
            round_trip_variance_us: be_u32(&bytes[8..12]),
            available_buffer_bytes: be_u32(&bytes[12..16]),
            packets_receiving_rate: be_u32(&bytes[16..20]),
            estimated_link_capacity: be_u32(&bytes[20..24]),
            receiving_rate: be_u32(&bytes[24..28]),
        })
    }
}

// ---------------------------------------------------------------------------
// The handshake
// ---------------------------------------------------------------------------

/// Which side of the handshake a message belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HandshakePhase {
    /// The opening question a machine asks.
    InductionRequest,
    /// The answer that carries the cookie of the machine that answers.
    InductionResponse,
    /// The question that carries the cookie the sender holds for the peer.
    ConclusionRequest,
    /// The answer that confirms the cookie of the machine that answers.
    ConclusionResponse,
}

impl HandshakePhase {
    /// The number the handshake message carries for this phase.
    pub const fn code(self) -> u32 {
        match self {
            HandshakePhase::InductionRequest => 0,
            HandshakePhase::InductionResponse => 1,
            HandshakePhase::ConclusionRequest => 2,
            HandshakePhase::ConclusionResponse => 3,
        }
    }

    /// The phase a number stands for.
    pub fn from_code(code: u32) -> R<Self> {
        match code {
            0 => Ok(HandshakePhase::InductionRequest),
            1 => Ok(HandshakePhase::InductionResponse),
            2 => Ok(HandshakePhase::ConclusionRequest),
            3 => Ok(HandshakePhase::ConclusionResponse),
            other => Err(format!("the handshake phase {other} is not one this module knows")),
        }
    }

    /// Whether the phase belongs to the induction.
    pub const fn is_induction(self) -> bool {
        matches!(
            self,
            HandshakePhase::InductionRequest | HandshakePhase::InductionResponse
        )
    }
}

/// The fields a handshake message carries.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HandshakeMessage {
    /// Which side of the handshake the message belongs to.
    pub phase: HandshakePhase,
    /// The protocol revision the machine speaks.
    pub revision: u32,
    /// The encryption field: the bits that say what the link protects.
    pub encryption: u16,
    /// The extension field: the bits that say what the link can do.
    pub extensions: u16,
    /// The first sequence number the machine will send.
    pub initial_sequence: u32,
    /// The datagram size the machine will use.
    pub mtu: u16,
    /// The room the machine will keep for packets it has not yet passed on.
    pub flow_window: u32,
    /// The socket the machine answers on.
    pub socket_id: u32,
    /// The cookie the machine holds.
    pub cookie: u32,
    /// The address of the peer, sixteen bytes of it.
    pub peer_address: [u8; 16],
}

impl HandshakeMessage {
    /// A handshake message with the fields a caller states.
    pub fn new(
        phase: HandshakePhase,
        socket_id: u32,
        cookie: u32,
        mtu: u16,
        flow_window: u32,
        initial_sequence: u32,
    ) -> Self {
        Self {
            phase,
            revision: HANDSHAKE_REVISION,
            encryption: 0,
            extensions: 0,
            initial_sequence,
            mtu,
            flow_window,
            socket_id,
            cookie,
            peer_address: [0u8; 16],
        }
    }

    /// The bytes of the message.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HANDSHAKE_BODY_LEN);
        put_u32(&mut out, self.revision);
        put_u16(&mut out, self.encryption);
        put_u16(&mut out, self.extensions);
        put_u32(&mut out, self.initial_sequence);
        put_u16(&mut out, self.mtu);
        put_u16(&mut out, 0);
        put_u32(&mut out, self.flow_window);
        put_u32(&mut out, self.phase.code());
        put_u32(&mut out, self.socket_id);
        put_u32(&mut out, self.cookie);
        out.extend_from_slice(&self.peer_address);
        out
    }

    /// Read a handshake message from its bytes.
    pub fn decode(bytes: &[u8]) -> R<Self> {
        if bytes.len() < HANDSHAKE_BODY_LEN {
            return Err("the handshake message is shorter than it should be".into());
        }
        let mut peer_address = [0u8; 16];
        peer_address.copy_from_slice(&bytes[32..48]);
        Ok(Self {
            revision: be_u32(&bytes[0..4]),
            encryption: be_u16(&bytes[4..6]),
            extensions: be_u16(&bytes[6..8]),
            initial_sequence: be_u32(&bytes[8..12]),
            mtu: be_u16(&bytes[12..14]),
            flow_window: be_u32(&bytes[16..20]),
            phase: HandshakePhase::from_code(be_u32(&bytes[20..24]))?,
            socket_id: be_u32(&bytes[24..28]),
            cookie: be_u32(&bytes[28..32]),
            peer_address,
        })
    }
}

/// The side a machine takes in the handshake.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PeerRole {
    /// The machine that opens the link.
    Caller,
    /// The machine that waits for the link to be opened.
    Listener,
    /// The machine that opens and answers at the same time.
    Rendezvous,
}

impl PeerRole {
    /// The canonical text label of the role.
    pub const fn label(self) -> &'static str {
        match self {
            PeerRole::Caller => "caller",
            PeerRole::Listener => "listener",
            PeerRole::Rendezvous => "rendezvous",
        }
    }

    /// Parse a role from text.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "caller" => Some(PeerRole::Caller),
            "listener" => Some(PeerRole::Listener),
            "rendezvous" => Some(PeerRole::Rendezvous),
            _ => None,
        }
    }
}

/// The state a handshake machine is in.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum HandshakeState {
    /// Nothing has been sent yet.
    Idle,
    /// The opening question has been sent.
    InductionSent,
    /// The question that carries the cookie has been sent.
    ConclusionSent,
    /// The machine waits for the opening question.
    AwaitingInduction,
    /// The machine waits for the question that carries the cookie.
    AwaitingConclusion,
    /// The link is open.
    Connected,
    /// The handshake did not finish.
    Failed(String),
}

/// What a machine learned about its peer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HandshakePeer {
    /// The socket the peer answers on.
    pub socket_id: u32,
    /// The datagram size the peer will use.
    pub mtu: u16,
    /// The room the peer keeps for packets it has not yet passed on.
    pub flow_window: u32,
    /// The encryption field the peer states.
    pub encryption: u16,
    /// The extension field the peer states.
    pub extensions: u16,
    /// The first sequence number the peer will send.
    pub initial_sequence: u32,
    /// The address of the peer.
    pub peer_address: [u8; 16],
}

/// What the handshake machine wants the caller to do.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum HandshakeAction {
    /// Send this packet to the peer.
    Send(ControlPacket),
    /// The link is open and the peer is described.
    Connected {
        /// What the peer stated.
        peer: HandshakePeer,
        /// The answer the peer still waits for.
        reply: Option<ControlPacket>,
    },
    /// Nothing to send; wait for the peer.
    Wait,
    /// The handshake did not finish.
    Failed(String),
}

/// The machine that drives one side of the handshake.
///
/// The caller sends the opening question and waits for the answer that
/// carries the cookie of the listener. The listener answers the opening
/// question and waits for the question that carries its own cookie back. The
/// rendezvous role does both at once, so two machines that both open the link
/// meet in the middle.
///
/// Every message carries the cookie of the machine that sent it, except the
/// two conclusion messages, which carry the cookie the sender holds for the
/// peer. A machine that receives a conclusion message carrying its own
/// cookie knows the peer holds that cookie, and the link is open.
pub struct HandshakeMachine {
    role: PeerRole,
    state: HandshakeState,
    socket_id: u32,
    cookie: u32,
    peer_cookie: Option<u32>,
    peer: Option<HandshakePeer>,
    offer_mtu: u16,
    offer_flow_window: u32,
    offer_encryption: u16,
    offer_extensions: u16,
    initial_sequence: u32,
    conclusion_sent: bool,
    deadline_us: u64,
    timeout_us: u64,
}

impl HandshakeMachine {
    /// A handshake machine for one side of a link.
    pub fn new(
        role: PeerRole,
        socket_id: u32,
        cookie: u32,
        mtu: u16,
        flow_window: u32,
        initial_sequence: u32,
        timeout_us: u64,
    ) -> Self {
        Self {
            role,
            state: HandshakeState::Idle,
            socket_id,
            cookie,
            peer_cookie: None,
            peer: None,
            offer_mtu: mtu,
            offer_flow_window: flow_window,
            offer_encryption: 0,
            offer_extensions: 0,
            initial_sequence,
            conclusion_sent: false,
            deadline_us: 0,
            timeout_us,
        }
    }

    /// The state the machine is in.
    pub fn state(&self) -> &HandshakeState {
        &self.state
    }

    /// The side the machine takes.
    pub fn role(&self) -> PeerRole {
        self.role
    }

    /// What the machine learned about the peer.
    pub fn peer(&self) -> Option<&HandshakePeer> {
        self.peer.as_ref()
    }

    /// The cookie the machine holds for the peer.
    pub fn peer_cookie(&self) -> Option<u32> {
        self.peer_cookie
    }

    /// Begin the handshake and say what the caller should send.
    pub fn start(&mut self, now_us: u64) -> HandshakeAction {
        self.deadline_us = now_us.saturating_add(self.timeout_us);
        match self.role {
            PeerRole::Caller | PeerRole::Rendezvous => {
                self.state = HandshakeState::InductionSent;
                HandshakeAction::Send(self.handshake_packet(HandshakePhase::InductionRequest))
            }
            PeerRole::Listener => {
                self.state = HandshakeState::AwaitingInduction;
                HandshakeAction::Wait
            }
        }
    }

    /// Take a handshake message from the peer and say what to do next.
    pub fn on_message(&mut self, message: &HandshakeMessage, now_us: u64) -> HandshakeAction {
        if self.deadline_us == 0 {
            self.deadline_us = now_us.saturating_add(self.timeout_us);
        }
        self.peer = Some(HandshakePeer {
            socket_id: message.socket_id,
            mtu: message.mtu,
            flow_window: message.flow_window,
            encryption: message.encryption,
            extensions: message.extensions,
            initial_sequence: message.initial_sequence,
            peer_address: message.peer_address,
        });

        if message.phase.is_induction() {
            self.peer_cookie = Some(message.cookie);
            return match message.phase {
                HandshakePhase::InductionRequest => {
                    self.state = HandshakeState::AwaitingConclusion;
                    HandshakeAction::Send(
                        self.handshake_packet(HandshakePhase::InductionResponse),
                    )
                }
                _ => {
                    if self.conclusion_sent {
                        HandshakeAction::Wait
                    } else {
                        self.conclusion_sent = true;
                        self.state = HandshakeState::ConclusionSent;
                        // The conclusion carries the cookie this machine holds
                        // for the peer, so the peer can tell that this machine
                        // knows it.
                        HandshakeAction::Send(self.handshake_packet_with_cookie(
                            HandshakePhase::ConclusionRequest,
                            message.cookie,
                        ))
                    }
                }
            };
        }

        // A conclusion message carries the cookie the sender holds for the
        // peer. When that cookie is the one this machine holds, the peer has
        // confirmed it and the link is open.
        if message.cookie == self.cookie {
            self.state = HandshakeState::Connected;
            let reply = self.peer_cookie.map(|cookie| {
                self.handshake_packet_with_cookie(HandshakePhase::ConclusionResponse, cookie)
            });
            return HandshakeAction::Connected {
                peer: self.peer.clone().unwrap_or(HandshakePeer {
                    socket_id: 0,
                    mtu: 0,
                    flow_window: 0,
                    encryption: 0,
                    extensions: 0,
                    initial_sequence: 0,
                    peer_address: [0u8; 16],
                }),
                reply,
            };
        }

        self.peer_cookie = Some(message.cookie);
        HandshakeAction::Wait
    }

    /// Take a control packet from the peer and say what to do next.
    pub fn on_packet(&mut self, packet: &ControlPacket, now_us: u64) -> HandshakeAction {
        if packet.control_type != ControlType::Handshake {
            return HandshakeAction::Wait;
        }
        let message = match HandshakeMessage::decode(&packet.payload) {
            Ok(message) => message,
            Err(_) => return HandshakeAction::Wait,
        };
        self.on_message(&message, now_us)
    }

    /// Say what to do when the peer has not answered in time.
    pub fn on_timer(&mut self, now_us: u64) -> HandshakeAction {
        match self.state {
            HandshakeState::Connected | HandshakeState::Failed(_) => HandshakeAction::Wait,
            _ => {
                if now_us >= self.deadline_us {
                    self.state = HandshakeState::Failed("the peer did not answer the handshake".into());
                    HandshakeAction::Failed(self.state_message())
                } else {
                    HandshakeAction::Wait
                }
            }
        }
    }

    /// The reason the handshake failed, when it did.
    pub fn state_message(&self) -> String {
        match &self.state {
            HandshakeState::Failed(reason) => reason.clone(),
            _ => String::new(),
        }
    }

    /// The handshake packet that carries the cookie of this machine.
    fn handshake_packet(&self, phase: HandshakePhase) -> ControlPacket {
        self.handshake_packet_with_cookie(phase, self.cookie)
    }

    /// The handshake packet that carries a stated cookie.
    fn handshake_packet_with_cookie(&self, phase: HandshakePhase, cookie: u32) -> ControlPacket {
        let mut message = HandshakeMessage::new(
            phase,
            self.socket_id,
            cookie,
            self.offer_mtu,
            self.offer_flow_window,
            self.initial_sequence,
        );
        message.encryption = self.offer_encryption;
        message.extensions = self.offer_extensions;
        let mut packet = ControlPacket::new(ControlType::Handshake, 0, self.socket_id);
        packet.info = if phase.is_induction() { 0 } else { 1 };
        packet.payload = message.encode();
        packet
    }
}

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

/// The shape of the correction matrix a link runs with: the rows and the
/// columns of packets that are protected together.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FecMatrix {
    /// The number of rows.
    pub rows: usize,
    /// The number of columns.
    pub cols: usize,
}

impl FecMatrix {
    /// A correction matrix of the stated shape.
    pub fn new(rows: usize, cols: usize) -> R<Self> {
        if rows == 0 || cols == 0 {
            return Err("the correction matrix needs a row count and a column count".into());
        }
        Ok(Self { rows, cols })
    }

    /// The number of packets one group holds.
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Whether the matrix holds no packet at all.
    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }

    /// The number the packet at a place in the matrix carries.
    pub fn index(&self, row: usize, col: usize) -> usize {
        row * self.cols + col
    }

    /// The place in the matrix a number stands for.
    pub fn position(&self, index: usize) -> (usize, usize) {
        (index / self.cols, index % self.cols)
    }
}

/// The settings one link runs with.
///
/// Every number here comes from the caller. The module applies no ceiling of
/// its own and states no default that a caller cannot change.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TransportConfig {
    /// The time a packet may wait in the receive buffer, in milliseconds.
    pub latency_ms: u32,
    /// The time the peer may stay silent before the link is given up, in
    /// milliseconds.
    pub peer_idle_timeout_ms: u64,
    /// The size of one datagram, in bytes.
    pub mtu: usize,
    /// The room the overhead of the transport takes, in percent of the
    /// datagram size.
    pub bandwidth_overhead_percent: u32,
    /// The shape of the correction matrix.
    pub fec: FecMatrix,
    /// Whether a packet that arrives too late is dropped instead of waiting.
    pub late_drop: bool,
    /// The time a packet waits before it is sent again, in milliseconds.
    pub retransmit_after_ms: u64,
    /// The time the handshake may take, in milliseconds.
    pub handshake_timeout_ms: u64,
    /// The number of packets the send window holds.
    pub send_window_packets: usize,
}

impl TransportConfig {
    /// A link that runs with the stated settings.
    pub fn new(
        latency_ms: u32,
        peer_idle_timeout_ms: u64,
        mtu: usize,
        bandwidth_overhead_percent: u32,
        fec: FecMatrix,
        send_window_packets: usize,
    ) -> R<Self> {
        if latency_ms == 0 {
            return Err("the latency must be a positive number of milliseconds".into());
        }
        if peer_idle_timeout_ms == 0 {
            return Err("the peer idle timeout must be a positive number of milliseconds".into());
        }
        if mtu <= HEADER_LEN {
            return Err("the datagram size must leave room for a payload".into());
        }
        if send_window_packets == 0 {
            return Err("the send window must hold at least one packet".into());
        }
        Ok(Self {
            latency_ms,
            peer_idle_timeout_ms,
            mtu,
            bandwidth_overhead_percent,
            fec,
            late_drop: true,
            retransmit_after_ms: (latency_ms as u64 / 4).max(1),
            handshake_timeout_ms: peer_idle_timeout_ms,
            send_window_packets,
        })
    }

    /// The largest payload one datagram can carry once the overhead of the
    /// transport has taken its share.
    pub fn max_payload_size(&self) -> usize {
        let overhead = self.bandwidth_overhead_percent as u64;
        let total = self.mtu as u64 * 100;
        let size = total / (100 + overhead);
        let size = size.saturating_sub(HEADER_LEN as u64);
        size.min(usize::MAX as u64) as usize
    }

    /// The time a packet may wait in the receive buffer, in microseconds.
    pub fn latency_us(&self) -> u64 {
        self.latency_ms as u64 * 1_000
    }

    /// The time the peer may stay silent, in microseconds.
    pub fn peer_idle_timeout_us(&self) -> u64 {
        self.peer_idle_timeout_ms.saturating_mul(1_000)
    }
}

// ---------------------------------------------------------------------------
// Reliability
// ---------------------------------------------------------------------------

/// A run of sequence numbers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SequenceRange {
    /// The first sequence number of the run.
    pub first: u32,
    /// The last sequence number of the run.
    pub last: u32,
}

impl SequenceRange {
    /// A run of sequence numbers.
    pub fn new(first: u32, last: u32) -> Self {
        Self { first, last }
    }

    /// A run of one sequence number.
    pub fn single(sequence: u32) -> Self {
        Self {
            first: sequence,
            last: sequence,
        }
    }

    /// The number of sequence numbers the run holds.
    pub fn count(&self) -> u64 {
        (self.last as u64).wrapping_sub(self.first as u64).wrapping_add(1)
    }

    /// Whether the run holds a sequence number.
    pub fn contains(&self, sequence: u32) -> bool {
        sequence >= self.first && sequence <= self.last
    }
}

/// Sort the runs and join the ones that touch, so a loss report carries as
/// few numbers as it can.
pub fn normalize_ranges(ranges: &[SequenceRange]) -> Vec<SequenceRange> {
    let mut sorted: Vec<SequenceRange> = ranges
        .iter()
        .copied()
        .filter(|range| range.first <= range.last)
        .collect();
    sorted.sort_by_key(|range| (range.first, range.last));
    let mut out: Vec<SequenceRange> = Vec::with_capacity(sorted.len());
    for range in sorted {
        match out.last_mut() {
            Some(last) if range.first <= last.last.saturating_add(1) => {
                if range.last > last.last {
                    last.last = range.last;
                }
            }
            _ => out.push(range),
        }
    }
    out
}

/// The bytes of a loss report: the runs of sequence numbers, each as the
/// first and the last number of the run.
pub fn encode_ranges(ranges: &[SequenceRange]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ranges.len() * 8);
    for range in ranges {
        put_u32(&mut out, range.first);
        put_u32(&mut out, range.last);
    }
    out
}

/// Read the runs of sequence numbers from a loss report.
pub fn decode_ranges(bytes: &[u8]) -> R<Vec<SequenceRange>> {
    if bytes.len() % 8 != 0 {
        return Err("the loss report does not hold whole runs of sequence numbers".into());
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks(8) {
        let first = be_u32(&chunk[0..4]);
        let last = be_u32(&chunk[4..8]);
        if first > last {
            return Err("the loss report holds a run that runs backwards".into());
        }
        out.push(SequenceRange::new(first, last));
    }
    Ok(out)
}

/// A packet the peer has not acknowledged yet.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SentPacket {
    /// The sequence number the packet carries.
    pub sequence: u32,
    /// The number of the message the packet belongs to.
    pub message_number: u32,
    /// Where the packet sits inside its message.
    pub position: FragmentPosition,
    /// The bytes the packet carries.
    pub payload: Vec<u8>,
    /// The time the packet was sent, in microseconds.
    pub sent_at_us: u64,
    /// The number of times the packet has been sent.
    pub sends: u32,
}

/// The window of packets a sender holds until the peer acknowledges them.
///
/// The window is a ring: it holds the packets the peer has not acknowledged
/// yet, in the order they were sent, and the oldest one leaves the window
/// when the peer acknowledges past it. The window never holds more packets
/// than the caller allows, and it refuses a packet that would pass that
/// number.
pub struct SendBuffer {
    capacity: usize,
    packets: VecDeque<SentPacket>,
    next_sequence: u32,
    base_sequence: u32,
    retransmit_after_us: u64,
    acked: BTreeSet<u32>,
    lost: BTreeSet<u32>,
    total_sent: u64,
}

impl SendBuffer {
    /// A window that holds the stated number of packets.
    pub fn new(capacity: usize, retransmit_after_us: u64) -> R<Self> {
        if capacity == 0 {
            return Err("the send window must hold at least one packet".into());
        }
        Ok(Self {
            capacity,
            packets: VecDeque::new(),
            next_sequence: 0,
            base_sequence: 0,
            retransmit_after_us,
            acked: BTreeSet::new(),
            lost: BTreeSet::new(),
            total_sent: 0,
        })
    }

    /// The number of packets the window may hold.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The number of packets the window holds now.
    pub fn len(&self) -> usize {
        self.packets.len()
    }

    /// Whether the window holds no packet.
    pub fn is_empty(&self) -> bool {
        self.packets.is_empty()
    }

    /// The sequence number the next packet will carry.
    pub fn next_sequence(&self) -> u32 {
        self.next_sequence
    }

    /// The sequence number of the oldest packet the window holds.
    pub fn base_sequence(&self) -> u32 {
        self.base_sequence
    }

    /// The number of packets the window has sent since it was made.
    pub fn total_sent(&self) -> u64 {
        self.total_sent
    }

    /// The room the window has left.
    pub fn room(&self) -> usize {
        self.capacity - self.packets.len()
    }

    /// Put a packet in the window and hand back its sequence number.
    pub fn push(
        &mut self,
        message_number: u32,
        position: FragmentPosition,
        payload: Vec<u8>,
        now_us: u64,
    ) -> R<u32> {
        if self.packets.len() >= self.capacity {
            return Err("the send window is full".into());
        }
        let sequence = self.next_sequence;
        self.next_sequence = self.next_sequence.wrapping_add(1);
        self.packets.push_back(SentPacket {
            sequence,
            message_number,
            position,
            payload,
            sent_at_us: now_us,
            sends: 1,
        });
        self.total_sent += 1;
        Ok(sequence)
    }

    /// Take the packet of a sequence number out of the window.
    pub fn take(&mut self, sequence: u32) -> Option<SentPacket> {
        let position = self
            .packets
            .iter()
            .position(|packet| packet.sequence == sequence)?;
        self.packets.remove(position)
    }

    /// The packet of a sequence number, as it stands now.
    pub fn get(&self, sequence: u32) -> Option<&SentPacket> {
        self.packets
            .iter()
            .find(|packet| packet.sequence == sequence)
    }

    /// Take the acknowledgement of the peer and drop the packets it covers.
    ///
    /// The acknowledgement names the last packet the peer received in order.
    /// Every packet up to that number leaves the window; the packets beyond
    /// it that the peer has already acknowledged are remembered, so they
    /// leave the window when the base reaches them.
    pub fn acknowledge(&mut self, ack_sequence: u32) -> usize {
        let before = self.packets.len();
        loop {
            let sequence = match self.packets.front() {
                Some(front) => front.sequence,
                None => break,
            };
            if sequence > ack_sequence {
                break;
            }
            self.packets.pop_front();
            self.base_sequence = sequence.wrapping_add(1);
        }
        self.acked.retain(|sequence| {
            self.packets
                .iter()
                .any(|packet| packet.sequence == *sequence)
        });
        before - self.packets.len()
    }

    /// Remember that the peer has acknowledged a packet beyond the base.
    pub fn acknowledge_one(&mut self, sequence: u32) {
        if sequence >= self.base_sequence {
            self.acked.insert(sequence);
        }
    }

    /// Whether the peer has acknowledged a packet.
    pub fn is_acknowledged(&self, sequence: u32) -> bool {
        self.acked.contains(&sequence)
    }

    /// The packets a loss report names, taken out of the window and marked
    /// for sending again.
    pub fn mark_lost(&mut self, ranges: &[SequenceRange], now_us: u64) -> Vec<SentPacket> {
        let mut out = Vec::new();
        for packet in self.packets.iter_mut() {
            if ranges.iter().any(|range| range.contains(packet.sequence)) {
                packet.sends += 1;
                packet.sent_at_us = now_us;
                self.lost.insert(packet.sequence);
                out.push(packet.clone());
            }
        }
        out
    }

    /// The packets the peer reported as lost, ready to be sent again.
    pub fn take_lost(&mut self) -> Vec<SentPacket> {
        let sequences: Vec<u32> = self.lost.iter().copied().collect();
        let mut out = Vec::with_capacity(sequences.len());
        for sequence in sequences {
            if let Some(packet) = self.get(sequence) {
                out.push(packet.clone());
            }
        }
        self.lost.clear();
        out
    }

    /// The packets that have waited longer than the retransmission time and
    /// that the peer has not acknowledged.
    pub fn due_for_retransmission(&mut self, now_us: u64) -> Vec<SentPacket> {
        let mut out = Vec::new();
        for packet in self.packets.iter_mut() {
            if self.acked.contains(&packet.sequence) || self.lost.contains(&packet.sequence) {
                continue;
            }
            if now_us.saturating_sub(packet.sent_at_us) < self.retransmit_after_us {
                continue;
            }
            packet.sends += 1;
            packet.sent_at_us = now_us;
            out.push(packet.clone());
        }
        out
    }

    /// The packets the window holds, from the oldest to the newest.
    pub fn packets(&self) -> impl Iterator<Item = &SentPacket> {
        self.packets.iter()
    }
}

/// A packet the receiver has taken in.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ReceivedPacket {
    /// The sequence number the packet carries.
    pub sequence: u32,
    /// The number of the message the packet belongs to.
    pub message_number: u32,
    /// Where the packet sits inside its message.
    pub position: FragmentPosition,
    /// The time the packet carries, in microseconds.
    pub timestamp_us: u32,
    /// The time the packet arrived, in microseconds.
    pub arrived_at_us: u64,
    /// The bytes the packet carries.
    pub payload: Vec<u8>,
}

/// What the receive buffer did with a packet.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arrival {
    /// The packet was taken in.
    Accepted,
    /// The packet had already been taken in.
    Duplicate,
    /// The packet came after the receiver had moved past it.
    Late,
    /// The buffer had no room for the packet.
    Full,
}

/// A message the receiver put back together.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ReassembledMessage {
    /// The number of the message.
    pub message_number: u32,
    /// The time the message carries.
    pub timestamp_us: u32,
    /// The bytes of the message.
    pub payload: Vec<u8>,
}

/// The pieces of one message the receiver is still collecting.
#[derive(Clone, PartialEq, Eq, Debug)]
struct MessageAssembly {
    first_sequence: Option<u32>,
    last_sequence: Option<u32>,
    parts: BTreeMap<u32, Vec<u8>>,
    length: usize,
    timestamp_us: u32,
}

impl MessageAssembly {
    fn new() -> Self {
        Self {
            first_sequence: None,
            last_sequence: None,
            parts: BTreeMap::new(),
            length: 0,
            timestamp_us: 0,
        }
    }

    fn add(&mut self, packet: &ReceivedPacket) {
        if packet.position.opens_message() {
            self.first_sequence = Some(packet.sequence);
        }
        if packet.position.closes_message() {
            self.last_sequence = Some(packet.sequence);
        }
        self.length += packet.payload.len();
        self.timestamp_us = packet.timestamp_us;
        self.parts.insert(packet.sequence, packet.payload.clone());
    }

    /// The run of sequence numbers that closes the message, when every packet
    /// of the message is in.
    fn complete_run(&self) -> Option<(u32, u32)> {
        let last = self.last_sequence?;
        let mut sequence = last;
        loop {
            if !self.parts.contains_key(&sequence) {
                return None;
            }
            if self.first_sequence == Some(sequence) {
                return Some((sequence, last));
            }
            if sequence == 0 {
                return None;
            }
            sequence -= 1;
        }
    }

    fn is_complete(&self) -> bool {
        self.complete_run().is_some()
    }

    fn payload(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.length);
        for part in self.parts.values() {
            out.extend_from_slice(part);
        }
        out
    }
}

/// The buffer that takes the packets in and holds them until they can be
/// passed on.
///
/// The buffer takes packets in whatever order they arrive. It keeps the
/// messages it has not yet finished, notes the gaps between the packets it
/// holds, and hands the messages that are whole to the caller in the order
/// they were sent. A gap that waits longer than the latency of the link is
/// given up on: the packets that can no longer be completed are dropped and
/// the buffer moves past them.
pub struct ReceiveBuffer {
    capacity: usize,
    packets: BTreeMap<u32, ReceivedPacket>,
    messages: BTreeMap<u32, MessageAssembly>,
    base: u32,
    highest: u32,
    gap_since_us: Option<u64>,
    dropped_messages: u64,
    dropped_packets: u64,
}

impl ReceiveBuffer {
    /// A buffer that holds the stated number of packets.
    pub fn new(capacity: usize) -> R<Self> {
        if capacity == 0 {
            return Err("the receive buffer must hold at least one packet".into());
        }
        Ok(Self {
            capacity,
            packets: BTreeMap::new(),
            messages: BTreeMap::new(),
            base: 0,
            highest: 0,
            gap_since_us: None,
            dropped_messages: 0,
            dropped_packets: 0,
        })
    }

    /// The sequence number the buffer waits for.
    pub fn base_sequence(&self) -> u32 {
        self.base
    }

    /// The highest sequence number the buffer has taken in.
    pub fn highest_sequence(&self) -> u32 {
        self.highest
    }

    /// The number of packets the buffer holds.
    pub fn len(&self) -> usize {
        self.packets.len()
    }

    /// The number of packets the buffer may hold.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Whether the buffer holds no packet.
    pub fn is_empty(&self) -> bool {
        self.packets.is_empty()
    }

    /// The number of messages the buffer dropped because they could not be
    /// finished in time.
    pub fn dropped_messages(&self) -> u64 {
        self.dropped_messages
    }

    /// The number of packets the buffer dropped for the same reason.
    pub fn dropped_packets(&self) -> u64 {
        self.dropped_packets
    }

    /// Take a packet in.
    pub fn insert(&mut self, packet: ReceivedPacket, now_us: u64) -> Arrival {
        if packet.sequence < self.base {
            self.dropped_packets += 1;
            return Arrival::Late;
        }
        if self.packets.contains_key(&packet.sequence) {
            return Arrival::Duplicate;
        }
        if self.packets.len() >= self.capacity {
            return Arrival::Full;
        }
        if packet.sequence > self.highest {
            self.highest = packet.sequence;
        }
        let message_number = packet.message_number;
        let assembly = self
            .messages
            .entry(message_number)
            .or_insert_with(MessageAssembly::new);
        assembly.add(&packet);
        self.packets.insert(packet.sequence, packet);
        // The buffer holds fewer packets than the run from the base to the
        // highest number names, so a packet is missing. The wait for it
        // starts now, whether the packet that is missing is the one at the
        // base or one that lies ahead of it.
        let span = self.highest.saturating_sub(self.base).saturating_add(1) as usize;
        if span > self.packets.len() {
            if self.gap_since_us.is_none() {
                self.gap_since_us = Some(now_us);
            }
        } else {
            self.gap_since_us = None;
        }
        Arrival::Accepted
    }

    /// The gaps between the packets the buffer holds.
    pub fn missing_ranges(&self) -> Vec<SequenceRange> {
        let mut ranges: Vec<SequenceRange> = Vec::new();
        let mut expected = self.base;
        for sequence in self.packets.keys() {
            if *sequence > expected {
                ranges.push(SequenceRange::new(expected, sequence - 1));
            }
            expected = sequence.saturating_add(1);
        }
        ranges
    }

    /// The lowest sequence number the buffer is still waiting for.
    ///
    /// The number may lie ahead of the base: a packet that was lost between
    /// two packets that did arrive is just as missing as the packet at the
    /// base.
    fn first_missing(&self) -> Option<u32> {
        if self.packets.is_empty() {
            return None;
        }
        let mut expected = self.base;
        for sequence in self.packets.keys() {
            if *sequence > expected {
                return Some(expected);
            }
            expected = sequence.saturating_add(1);
        }
        if expected <= self.highest {
            Some(expected)
        } else {
            None
        }
    }

    /// The number of the message a missing packet belongs to.
    ///
    /// The receiver knows the message of the packets it holds. The message of
    /// a packet that never arrived is the message of the packet held just
    /// before it, unless that message is whole, and then it is the message of
    /// the packet held just after it.
    fn message_of(&self, missing: u32) -> Option<u32> {
        let whole = |number: u32| {
            self.messages
                .get(&number)
                .map(|assembly| assembly.is_complete())
                .unwrap_or(false)
        };
        let before = self
            .packets
            .range(..missing)
            .next_back()
            .map(|(_, packet)| packet.message_number);
        let after = self
            .packets
            .range(missing..)
            .next()
            .map(|(_, packet)| packet.message_number);
        match before {
            Some(number) if !whole(number) => Some(number),
            _ => after.filter(|number| !whole(*number)),
        }
    }

    /// The packets that are waiting to be passed on.
    pub fn ready_messages(&mut self) -> Vec<ReassembledMessage> {
        let mut out = Vec::new();
        loop {
            let Some(packet) = self.packets.get(&self.base).cloned() else {
                break;
            };
            let complete = self
                .messages
                .get(&packet.message_number)
                .map(|assembly| assembly.is_complete())
                .unwrap_or(false);
            if !complete {
                break;
            }
            let assembly = self
                .messages
                .remove(&packet.message_number)
                .unwrap_or_else(MessageAssembly::new);
            // The message held more than one packet, so the buffer moves past
            // all of them.
            let mut highest = self.base;
            for sequence in assembly.parts.keys() {
                self.packets.remove(sequence);
                highest = highest.max(*sequence);
            }
            self.base = highest.wrapping_add(1);
            out.push(ReassembledMessage {
                message_number: packet.message_number,
                timestamp_us: assembly.timestamp_us,
                payload: assembly.payload(),
            });
        }
        out
    }

    /// Give up on the packets that have waited longer than the latency of
    /// the link, and hand back the runs that were dropped.
    ///
    /// A packet that is late is worth nothing: the picture it belongs to has
    /// already been shown or has already been missed. The buffer therefore
    /// moves past the gap, drops the messages that can no longer be finished
    /// and reports the runs it dropped.
    pub fn expire(&mut self, now_us: u64, latency_us: u64) -> Vec<SequenceRange> {
        let mut dropped: Vec<u32> = Vec::new();
        while let Some(since) = self.gap_since_us {
            if now_us.saturating_sub(since) < latency_us {
                break;
            }
            let Some(missing) = self.first_missing() else {
                // Nothing is missing, so nothing waits.
                self.gap_since_us = None;
                break;
            };
            // The packet that never arrived is worth nothing: the picture it
            // belongs to has already been shown or has already been missed.
            // The message it belongs to can no longer be finished, so it goes
            // with it.
            dropped.push(missing);
            self.dropped_packets += 1;
            match self.message_of(missing) {
                Some(number) => {
                    if let Some(assembly) = self.messages.remove(&number) {
                        self.dropped_messages += 1;
                        self.dropped_packets += assembly.parts.len() as u64;
                    }
                    let held: Vec<u32> = self
                        .packets
                        .iter()
                        .filter(|(_, packet)| packet.message_number == number)
                        .map(|(sequence, _)| *sequence)
                        .collect();
                    for sequence in &held {
                        dropped.push(*sequence);
                    }
                    let highest = held.iter().copied().max();
                    for sequence in held {
                        self.packets.remove(&sequence);
                    }
                    if let Some(highest) = highest {
                        self.base = self.base.max(highest.wrapping_add(1));
                    }
                }
                None => {
                    // The hole is a whole message the receiver cannot name,
                    // so it moves past it.
                    let next = self
                        .packets
                        .range(missing..)
                        .next()
                        .map(|(sequence, _)| *sequence);
                    self.base = match next {
                        Some(sequence) => sequence,
                        None => missing.wrapping_add(1),
                    };
                }
            }
            if self.first_missing().is_none() {
                // Nothing is missing any more, so nothing waits.
                self.gap_since_us = None;
            }
        }
        let runs: Vec<SequenceRange> = dropped
            .into_iter()
            .map(SequenceRange::single)
            .collect();
        normalize_ranges(&runs)
    }

    /// Whether the buffer is waiting for a packet it has not taken in.
    pub fn has_gap(&self) -> bool {
        self.gap_since_us.is_some()
    }

    /// The time the gap started, in microseconds.
    pub fn gap_since_us(&self) -> Option<u64> {
        self.gap_since_us
    }
}

// ---------------------------------------------------------------------------
// Correction
// ---------------------------------------------------------------------------

/// Which way through the matrix a correction packet protects.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FecAxis {
    /// The packet protects the packets of one row.
    Row,
    /// The packet protects the packets of one column.
    Column,
}

impl FecAxis {
    /// The number the correction packet carries for this way.
    pub const fn code(self) -> u8 {
        match self {
            FecAxis::Row => 1,
            FecAxis::Column => 2,
        }
    }

    /// The way a number stands for.
    pub fn from_code(code: u8) -> R<Self> {
        match code {
            1 => Ok(FecAxis::Row),
            2 => Ok(FecAxis::Column),
            other => Err(format!("the correction way {other} is not one this module knows")),
        }
    }
}

/// The parity of one row or one column, and the packets it protects.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FecPacket {
    /// The group the packet belongs to.
    pub group_id: u32,
    /// The number of rows in the group.
    pub rows: u16,
    /// The number of columns in the group.
    pub cols: u16,
    /// The way the packet protects.
    pub axis: FecAxis,
    /// The row or the column the packet protects.
    pub index: u16,
    /// The packets the parity protects, by their number in the group.
    pub members: Vec<u16>,
    /// The length each protected packet had before it was padded.
    pub lengths: Vec<u32>,
    /// The parity itself.
    pub payload: Vec<u8>,
}

impl FecPacket {
    /// The bytes of the correction packet.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(24 + self.members.len() * 6 + self.payload.len());
        out.extend_from_slice(&FEC_MAGIC);
        put_u32(&mut out, self.group_id);
        put_u16(&mut out, self.rows);
        put_u16(&mut out, self.cols);
        out.push(self.axis.code());
        out.push(0);
        put_u16(&mut out, self.index);
        put_u16(&mut out, self.members.len() as u16);
        for member in &self.members {
            put_u16(&mut out, *member);
        }
        for length in &self.lengths {
            put_u32(&mut out, *length);
        }
        put_u32(&mut out, self.payload.len() as u32);
        out.extend_from_slice(&self.payload);
        out
    }

    /// Read a correction packet from its bytes.
    pub fn decode(bytes: &[u8]) -> R<Self> {
        if bytes.len() < 24 {
            return Err("the correction packet is shorter than it should be".into());
        }
        if bytes[0..2] != FEC_MAGIC {
            return Err("the packet does not open with the correction mark".into());
        }
        let group_id = be_u32(&bytes[2..6]);
        let rows = be_u16(&bytes[6..8]);
        let cols = be_u16(&bytes[8..10]);
        let axis = FecAxis::from_code(bytes[10])?;
        let index = be_u16(&bytes[12..14]);
        let member_count = be_u16(&bytes[14..16]) as usize;
        let mut cursor = 16;
        let mut members = Vec::with_capacity(member_count);
        for _ in 0..member_count {
            if cursor + 2 > bytes.len() {
                return Err("the correction packet is shorter than it should be".into());
            }
            members.push(be_u16(&bytes[cursor..cursor + 2]));
            cursor += 2;
        }
        let mut lengths = Vec::with_capacity(member_count);
        for _ in 0..member_count {
            if cursor + 4 > bytes.len() {
                return Err("the correction packet is shorter than it should be".into());
            }
            lengths.push(be_u32(&bytes[cursor..cursor + 4]));
            cursor += 4;
        }
        if cursor + 4 > bytes.len() {
            return Err("the correction packet is shorter than it should be".into());
        }
        let payload_len = be_u32(&bytes[cursor..cursor + 4]) as usize;
        cursor += 4;
        if bytes.len() - cursor != payload_len {
            return Err("the correction packet does not hold the parity it names".into());
        }
        Ok(Self {
            group_id,
            rows,
            cols,
            axis,
            index,
            members,
            lengths,
            payload: bytes[cursor..].to_vec(),
        })
    }
}

/// The bytes that open a correction packet.
const FEC_MAGIC: [u8; 2] = *b"FE";

/// A packet the correction repaired.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RecoveredPacket {
    /// The group the packet belongs to.
    pub group_id: u32,
    /// The number the packet had in the group.
    pub index: usize,
    /// The bytes of the packet.
    pub payload: Vec<u8>,
}

/// One group of packets and the parity that protects it.
///
/// The group holds the packets in a matrix of the stated shape. The parity
/// of a row is the exclusive or of the packets of that row, and the parity
/// of a column is the exclusive or of the packets of that column. A packet
/// that never arrived can therefore be rebuilt from the parity of its row or
/// from the parity of its column, as long as it is the only packet missing
/// from that row or from that column.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FecGroup {
    /// The shape of the matrix.
    pub matrix: FecMatrix,
    /// The number of the group.
    pub group_id: u32,
    /// The packets of the group, padded to the length of the longest one.
    pub payloads: Vec<Vec<u8>>,
    /// The length each packet had before it was padded.
    pub lengths: Vec<u32>,
    /// The parity of every row.
    pub row_parity: Vec<Vec<u8>>,
    /// The parity of every column.
    pub column_parity: Vec<Vec<u8>>,
}

impl FecGroup {
    /// Build the group and its parity from the packets it carries.
    pub fn encode(matrix: FecMatrix, group_id: u32, payloads: Vec<Vec<u8>>) -> R<Self> {
        if payloads.len() != matrix.len() {
            return Err("the group does not hold as many packets as the matrix has places".into());
        }
        let padded_len = payloads.iter().map(|packet| packet.len()).max().unwrap_or(0);
        let mut padded: Vec<Vec<u8>> = Vec::with_capacity(payloads.len());
        let mut lengths: Vec<u32> = Vec::with_capacity(payloads.len());
        for packet in &payloads {
            let mut item = packet.clone();
            item.resize(padded_len, 0);
            lengths.push(packet.len() as u32);
            padded.push(item);
        }
        let mut row_parity = Vec::with_capacity(matrix.rows);
        for row in 0..matrix.rows {
            let mut parity = vec![0u8; padded_len];
            for col in 0..matrix.cols {
                xor_into(&mut parity, &padded[matrix.index(row, col)]);
            }
            row_parity.push(parity);
        }
        let mut column_parity = Vec::with_capacity(matrix.cols);
        for col in 0..matrix.cols {
            let mut parity = vec![0u8; padded_len];
            for row in 0..matrix.rows {
                xor_into(&mut parity, &padded[matrix.index(row, col)]);
            }
            column_parity.push(parity);
        }
        Ok(Self {
            matrix,
            group_id,
            payloads: padded,
            lengths,
            row_parity,
            column_parity,
        })
    }

    /// The correction packets that carry the parity of the group.
    pub fn parity_packets(&self) -> Vec<FecPacket> {
        let mut out = Vec::with_capacity(self.matrix.rows + self.matrix.cols);
        for row in 0..self.matrix.rows {
            let members: Vec<u16> = (0..self.matrix.cols)
                .map(|col| self.matrix.index(row, col) as u16)
                .collect();
            let lengths = members
                .iter()
                .map(|index| self.lengths[*index as usize])
                .collect();
            out.push(FecPacket {
                group_id: self.group_id,
                rows: self.matrix.rows as u16,
                cols: self.matrix.cols as u16,
                axis: FecAxis::Row,
                index: row as u16,
                members,
                lengths,
                payload: self.row_parity[row].clone(),
            });
        }
        for col in 0..self.matrix.cols {
            let members: Vec<u16> = (0..self.matrix.rows)
                .map(|row| self.matrix.index(row, col) as u16)
                .collect();
            let lengths = members
                .iter()
                .map(|index| self.lengths[*index as usize])
                .collect();
            out.push(FecPacket {
                group_id: self.group_id,
                rows: self.matrix.rows as u16,
                cols: self.matrix.cols as u16,
                axis: FecAxis::Column,
                index: col as u16,
                members,
                lengths,
                payload: self.column_parity[col].clone(),
            });
        }
        out
    }
}

/// What the correction decoder holds of one group.
#[derive(Clone, PartialEq, Eq, Debug)]
struct FecGroupState {
    matrix: FecMatrix,
    data: BTreeMap<usize, Vec<u8>>,
    parity: Vec<FecPacket>,
    lengths: BTreeMap<usize, u32>,
}

/// The machine that repairs the packets the network lost.
///
/// The decoder takes the packets of a group in as they arrive, together with
/// the correction packets of that group. As soon as one packet of a row or
/// of a column is missing and the rest of that row or column has arrived,
/// the missing packet is rebuilt and handed back.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct FecDecoder {
    groups: BTreeMap<u32, FecGroupState>,
}

impl FecDecoder {
    /// A decoder that holds nothing yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Take a packet of a group in.
    pub fn accept_data(
        &mut self,
        group_id: u32,
        matrix: FecMatrix,
        index: usize,
        payload: &[u8],
    ) -> R<()> {
        if index >= matrix.len() {
            return Err("the packet does not stand in a place of the matrix".into());
        }
        let state = self.groups.entry(group_id).or_insert(FecGroupState {
            matrix,
            data: BTreeMap::new(),
            parity: Vec::new(),
            lengths: BTreeMap::new(),
        });
        if state.matrix.rows == 0 || state.matrix.cols == 0 {
            state.matrix = matrix;
        }
        state.data.insert(index, payload.to_vec());
        Ok(())
    }

    /// Take a correction packet in and rebuild whatever it can rebuild.
    pub fn accept_parity(&mut self, packet: &FecPacket) -> Vec<RecoveredPacket> {
        let matrix = FecMatrix {
            rows: packet.rows as usize,
            cols: packet.cols as usize,
        };
        let state = self.groups.entry(packet.group_id).or_insert(FecGroupState {
            matrix,
            data: BTreeMap::new(),
            parity: Vec::new(),
            lengths: BTreeMap::new(),
        });
        if state.matrix.rows == 0 || state.matrix.cols == 0 {
            state.matrix = matrix;
        }
        if !state.parity.contains(packet) {
            state.parity.push(packet.clone());
        }
        for (position, member) in packet.members.iter().enumerate() {
            if let Some(length) = packet.lengths.get(position) {
                state.lengths.insert(*member as usize, *length);
            }
        }
        self.rebuild(packet.group_id)
    }

    /// The packets of a group that have not arrived.
    pub fn missing(&self, group_id: u32) -> Vec<usize> {
        let Some(state) = self.groups.get(&group_id) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for index in 0..state.matrix.len() {
            if !state.data.contains_key(&index) {
                out.push(index);
            }
        }
        out
    }

    /// The packet of a group the decoder holds.
    pub fn packet(&self, group_id: u32, index: usize) -> Option<&Vec<u8>> {
        self.groups.get(&group_id)?.data.get(&index)
    }

    /// Rebuild every packet of a group that the parity allows.
    fn rebuild(&mut self, group_id: u32) -> Vec<RecoveredPacket> {
        let mut recovered: Vec<RecoveredPacket> = Vec::new();
        let Some(state) = self.groups.get_mut(&group_id) else {
            return recovered;
        };
        let parity = state.parity.clone();
        for packet in parity {
            let mut missing: Vec<usize> = Vec::new();
            let mut present: Vec<(usize, Vec<u8>)> = Vec::new();
            for member in &packet.members {
                let index = *member as usize;
                match state.data.get(&index) {
                    Some(payload) => present.push((index, payload.clone())),
                    None => missing.push(index),
                }
            }
            if missing.len() != 1 {
                continue;
            }
            let index = missing[0];
            let mut rebuilt = packet.payload.clone();
            for (_, payload) in &present {
                xor_into(&mut rebuilt, payload);
            }
            let length = state
                .lengths
                .get(&index)
                .copied()
                .unwrap_or(rebuilt.len() as u32);
            rebuilt.truncate(length as usize);
            state.data.insert(index, rebuilt.clone());
            recovered.push(RecoveredPacket {
                group_id,
                index,
                payload: rebuilt,
            });
        }
        recovered
    }
}

/// Fold one set of bytes into another with the exclusive or.
fn xor_into(acc: &mut [u8], other: &[u8]) {
    for (slot, byte) in acc.iter_mut().zip(other.iter()) {
        *slot ^= *byte;
    }
}

// ---------------------------------------------------------------------------
// Keys
// ---------------------------------------------------------------------------

/// The settings the key of a link is derived from.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct EncryptionConfig {
    /// The passphrase the key is derived from.
    pub passphrase: String,
    /// The salt the derivation uses.
    pub salt: [u8; 16],
    /// The number of times the derivation runs.
    pub iterations: u32,
}

impl EncryptionConfig {
    /// The settings of a key, with the passphrase the caller holds.
    pub fn new(passphrase: &str, salt: [u8; 16], iterations: u32) -> R<Self> {
        if passphrase.is_empty() {
            return Err("the passphrase is empty".into());
        }
        if iterations == 0 {
            return Err("the key derivation needs at least one round".into());
        }
        Ok(Self {
            passphrase: passphrase.to_owned(),
            salt,
            iterations,
        })
    }
}

/// The key a link carries its payload with, and the wrapped form of it that
/// travels to the peer.
///
/// The session key is derived from the passphrase and the salt. The peer is
/// given the session key wrapped with a key that only the passphrase
/// produces, so the session key never travels in the clear. The passphrase
/// itself never leaves this module, and the module never writes it down.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct KeyMaterial {
    /// The salt the key was derived from.
    pub salt: [u8; 16],
    /// The number of times the derivation ran.
    pub iterations: u32,
    /// The session key, wrapped for the peer.
    pub wrapped_secret: Vec<u8>,
    secret_key: [u8; 16],
    data_iv: [u8; 16],
    mac_key: [u8; 16],
}

impl KeyMaterial {
    /// Derive the key of a link from the passphrase.
    pub fn establish(config: &EncryptionConfig) -> R<Self> {
        let (secret_key, wrap_key, wrap_iv, data_iv, mac_key) = thread::scope(|scope| {
            let h0 = scope.spawn(|| derive_key(config, 0));
            let h1 = scope.spawn(|| derive_key(config, 1));
            let h2 = scope.spawn(|| derive_key(config, 2));
            let h3 = scope.spawn(|| derive_key(config, 3));
            let h4 = scope.spawn(|| derive_key(config, 4));
            let r0 = h0.join().map_err(|_| "key derivation thread panicked".to_string())??;
            let r1 = h1.join().map_err(|_| "key derivation thread panicked".to_string())??;
            let r2 = h2.join().map_err(|_| "key derivation thread panicked".to_string())??;
            let r3 = h3.join().map_err(|_| "key derivation thread panicked".to_string())??;
            let r4 = h4.join().map_err(|_| "key derivation thread panicked".to_string())??;
            Ok::<_, String>((r0, r1, r2, r3, r4))
        })?;
        let wrapped_secret = ctr_apply(&wrap_key, &wrap_iv, &secret_key)?;
        Ok(Self {
            salt: config.salt,
            iterations: config.iterations,
            wrapped_secret,
            secret_key,
            data_iv,
            mac_key,
        })
    }

    /// Take the key of a link back from the wrapped form the peer sent.
    pub fn restore(config: &EncryptionConfig, wrapped_secret: &[u8]) -> R<Self> {
        let (wrap_key, wrap_iv, data_iv, mac_key) = thread::scope(|scope| {
            let h1 = scope.spawn(|| derive_key(config, 1));
            let h2 = scope.spawn(|| derive_key(config, 2));
            let h3 = scope.spawn(|| derive_key(config, 3));
            let h4 = scope.spawn(|| derive_key(config, 4));
            let r1 = h1.join().map_err(|_| "key derivation thread panicked".to_string())??;
            let r2 = h2.join().map_err(|_| "key derivation thread panicked".to_string())??;
            let r3 = h3.join().map_err(|_| "key derivation thread panicked".to_string())??;
            let r4 = h4.join().map_err(|_| "key derivation thread panicked".to_string())??;
            Ok::<_, String>((r1, r2, r3, r4))
        })?;
        let secret = ctr_apply(&wrap_key, &wrap_iv, wrapped_secret)?;
        if secret.len() != 16 {
            return Err("the wrapped key does not hold a session key".into());
        }
        let mut secret_key = [0u8; 16];
        secret_key.copy_from_slice(&secret);
        Ok(Self {
            salt: config.salt,
            iterations: config.iterations,
            wrapped_secret: wrapped_secret.to_vec(),
            secret_key,
            data_iv,
            mac_key,
        })
    }

    /// The counter a packet of a sequence number is carried under.
    fn counter(&self, sequence: u32) -> [u8; 16] {
        let mut counter = self.data_iv;
        for (index, byte) in sequence.to_be_bytes().iter().enumerate() {
            counter[12 + index] ^= byte;
        }
        counter
    }

    /// Carry a payload under the key.
    pub fn encrypt(&self, sequence: u32, payload: &[u8]) -> R<Vec<u8>> {
        ctr_apply(&self.secret_key, &self.counter(sequence), payload)
    }

    /// Take a payload back out from under the key.
    pub fn decrypt(&self, sequence: u32, payload: &[u8]) -> R<Vec<u8>> {
        ctr_apply(&self.secret_key, &self.counter(sequence), payload)
    }

    fn seal(&self, sequence: u32, plaintext: &[u8]) -> R<Vec<u8>> {
        let mut ciphertext = self.encrypt(sequence, plaintext)?;
        let mut input = sequence.to_be_bytes().to_vec();
        input.extend_from_slice(&ciphertext);
        ciphertext.extend_from_slice(&hmac_sha256(&self.mac_key, &input)[..16]);
        Ok(ciphertext)
    }

    fn open(&self, sequence: u32, payload: &[u8]) -> R<Vec<u8>> {
        if payload.len() < 16 { return Err("encrypted packet has no authentication tag".into()); }
        let (ciphertext, tag) = payload.split_at(payload.len() - 16);
        let mut input = sequence.to_be_bytes().to_vec();
        input.extend_from_slice(ciphertext);
        let expected = hmac_sha256(&self.mac_key, &input);
        let mut difference = 0u8;
        for (a, b) in tag.iter().zip(expected.iter()) { difference |= a ^ b; }
        if difference != 0 { return Err("encrypted packet authentication failed".into()); }
        self.decrypt(sequence, ciphertext)
    }
}

/// Derive one key of a link from the passphrase and the salt.
fn derive_key(config: &EncryptionConfig, tag: u8) -> R<[u8; 16]> {
    let mut salt = config.salt.to_vec();
    salt.push(tag);
    let bytes = pbkdf2_hmac_sha256(config.passphrase.as_bytes(), &salt, config.iterations, 16)?;
    let mut key = [0u8; 16];
    key.copy_from_slice(&bytes);
    Ok(key)
}

/// The keyed hash of a message.
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    let mut block = [0u8; 64];
    if key.len() > 64 {
        let digest = Sha256::digest(key);
        block[..32].copy_from_slice(&digest);
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let mut inner_pad = [0x36u8; 64];
    let mut outer_pad = [0x5cu8; 64];
    for index in 0..64 {
        inner_pad[index] ^= block[index];
        outer_pad[index] ^= block[index];
    }
    let mut inner = Sha256::new();
    inner.update(inner_pad);
    inner.update(message);
    let inner_digest = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(outer_pad);
    outer.update(inner_digest);
    let mut out = [0u8; 32];
    out.copy_from_slice(&outer.finalize());
    out
}

/// Derive a key of the stated length from a passphrase and a salt.
///
/// The derivation runs the keyed hash of the message over the salt and the
/// number of the block, once for the first round and again for every round
/// after it, and folds the results into one another.
pub fn pbkdf2_hmac_sha256(
    password: &[u8],
    salt: &[u8],
    iterations: u32,
    length: usize,
) -> R<Vec<u8>> {
    if iterations == 0 {
        return Err("the key derivation needs at least one round".into());
    }
    if length == 0 {
        return Err("the derived key has no length".into());
    }
    let mut key_block = [0u8; 64];
    if password.len() > 64 {
        let digest = Sha256::digest(password);
        key_block[..32].copy_from_slice(&digest);
    } else {
        key_block[..password.len()].copy_from_slice(password);
    }
    let mut inner_pad = [0x36u8; 64];
    let mut outer_pad = [0x5cu8; 64];
    for index in 0..64 {
        inner_pad[index] ^= key_block[index];
        outer_pad[index] ^= key_block[index];
    }
    let mut inner_base = Sha256::new();
    inner_base.update(inner_pad);
    let mut outer_base = Sha256::new();
    outer_base.update(outer_pad);

    let mut out: Vec<u8> = Vec::with_capacity(length + 32);
    let mut block: u32 = 1;
    while out.len() < length {
        let mut inner = inner_base.clone();
        inner.update(salt);
        inner.update(block.to_be_bytes());
        let inner_digest = inner.finalize();
        let mut outer = outer_base.clone();
        outer.update(inner_digest);
        let mut previous = [0u8; 32];
        previous.copy_from_slice(&outer.finalize());
        let mut folded = previous;
        for _ in 1..iterations {
            let mut inner = inner_base.clone();
            inner.update(previous);
            let inner_digest = inner.finalize();
            let mut outer = outer_base.clone();
            outer.update(inner_digest);
            previous.copy_from_slice(&outer.finalize());
            for index in 0..32 {
                folded[index] ^= previous[index];
            }
        }
        out.extend_from_slice(&folded);
        block = block.wrapping_add(1);
    }
    out.truncate(length);
    Ok(out)
}

/// The block cipher that carries the payload of a link.
pub struct Aes {
    round_keys: Vec<[u8; 16]>,
    rounds: usize,
}

impl Aes {
    /// A cipher for a key of sixteen or thirty-two bytes.
    pub fn new(key: &[u8]) -> R<Self> {
        let (words_in_key, rounds) = match key.len() {
            16 => (4usize, 10usize),
            32 => (8usize, 14usize),
            _ => {
                return Err(
                    "the block cipher takes a key of sixteen or thirty-two bytes".into()
                )
            }
        };
        let total_words = 4 * (rounds + 1);
        let mut words: Vec<[u8; 4]> = Vec::with_capacity(total_words);
        for chunk in key.chunks(4) {
            words.push([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        const RCON: [u8; 11] = [
            0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36,
        ];
        for index in words_in_key..total_words {
            let mut temp = words[index - 1];
            if index % words_in_key == 0 {
                temp = [
                    SBOX[temp[1] as usize] ^ RCON[index / words_in_key],
                    SBOX[temp[2] as usize],
                    SBOX[temp[3] as usize],
                    SBOX[temp[0] as usize],
                ];
            } else if words_in_key > 6 && index % words_in_key == 4 {
                temp = [
                    SBOX[temp[0] as usize],
                    SBOX[temp[1] as usize],
                    SBOX[temp[2] as usize],
                    SBOX[temp[3] as usize],
                ];
            }
            let previous = words[index - words_in_key];
            words.push([
                previous[0] ^ temp[0],
                previous[1] ^ temp[1],
                previous[2] ^ temp[2],
                previous[3] ^ temp[3],
            ]);
        }
        let mut round_keys = Vec::with_capacity(rounds + 1);
        for round in 0..=rounds {
            let mut key_bytes = [0u8; 16];
            for column in 0..4 {
                key_bytes[column * 4..column * 4 + 4].copy_from_slice(&words[round * 4 + column]);
            }
            round_keys.push(key_bytes);
        }
        Ok(Self { round_keys, rounds })
    }

    /// The number of rounds the cipher runs.
    pub fn rounds(&self) -> usize {
        self.rounds
    }

    /// Encrypt one block of sixteen bytes.
    pub fn encrypt_block(&self, block: &mut [u8; 16]) {
        let mut state = *block;
        self.add_round_key(&mut state, 0);
        for round in 1..self.rounds {
            self.sub_bytes(&mut state);
            self.shift_rows(&mut state);
            self.mix_columns(&mut state);
            self.add_round_key(&mut state, round);
        }
        self.sub_bytes(&mut state);
        self.shift_rows(&mut state);
        self.add_round_key(&mut state, self.rounds);
        *block = state;
    }

    fn add_round_key(&self, state: &mut [u8; 16], round: usize) {
        let key = &self.round_keys[round];
        for index in 0..16 {
            state[index] ^= key[index];
        }
    }

    fn sub_bytes(&self, state: &mut [u8; 16]) {
        for byte in state.iter_mut() {
            *byte = SBOX[*byte as usize];
        }
    }

    fn shift_rows(&self, state: &mut [u8; 16]) {
        let source = *state;
        for row in 1..4 {
            for column in 0..4 {
                state[row + 4 * column] = source[row + 4 * ((column + row) % 4)];
            }
        }
    }

    fn mix_columns(&self, state: &mut [u8; 16]) {
        for column in 0..4 {
            let first = state[4 * column];
            let second = state[4 * column + 1];
            let third = state[4 * column + 2];
            let fourth = state[4 * column + 3];
            let all = first ^ second ^ third ^ fourth;
            state[4 * column] = first ^ all ^ xtime(first ^ second);
            state[4 * column + 1] = second ^ all ^ xtime(second ^ third);
            state[4 * column + 2] = third ^ all ^ xtime(third ^ fourth);
            state[4 * column + 3] = fourth ^ all ^ xtime(fourth ^ first);
        }
    }
}

/// Multiply a byte by two in the field the cipher works in.
fn xtime(value: u8) -> u8 {
    (value << 1) ^ if value & 0x80 != 0 { 0x1b } else { 0 }
}

/// Carry bytes under a key in counter mode.
///
/// The counter starts at the value it is given and is raised by one for every
/// block, so the same bytes under the same counter always come out the same
/// way, and two different counters never produce the same stream.
pub fn ctr_apply(key: &[u8], counter: &[u8; 16], data: &[u8]) -> R<Vec<u8>> {
    let cipher = Aes::new(key)?;
    let mut block = *counter;
    let mut out = Vec::with_capacity(data.len());
    for chunk in data.chunks(16) {
        let mut encrypted = block;
        cipher.encrypt_block(&mut encrypted);
        for (index, byte) in chunk.iter().enumerate() {
            out.push(byte ^ encrypted[index]);
        }
        for index in (0..16).rev() {
            let (value, carry) = block[index].overflowing_add(1);
            block[index] = value;
            if !carry {
                break;
            }
        }
    }
    Ok(out)
}

/// Multiply two bytes in the field the cipher works in.
const fn field_multiply(left: u8, right: u8) -> u8 {
    let mut result = 0u8;
    let mut left = left;
    let mut right = right;
    let mut round = 0;
    while round < 8 {
        if right & 1 != 0 {
            result ^= left;
        }
        let high = left & 0x80;
        left = left.wrapping_shl(1);
        if high != 0 {
            left ^= 0x1b;
        }
        right >>= 1;
        round += 1;
    }
    result
}

/// The substitution the cipher works with.
///
/// Every byte is replaced by its inverse in the field the cipher works in,
/// and the inverse is put through the map that turns it into the
/// substitution. The table is built from that definition, so it cannot drift
/// away from it.
const fn build_substitution() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut value: u16 = 0;
    while value < 256 {
        let byte = value as u8;
        // The zero byte is its own inverse; every other byte starts from the
        // identity and is raised to the power of 254.
        let mut inverse: u8 = if byte == 0 { 0 } else { 1 };
        if byte != 0 {
            // The inverse of a byte is the byte raised to the power of 254.
            let mut base = byte;
            let mut exponent: u16 = 254;
            while exponent > 0 {
                if exponent & 1 == 1 {
                    inverse = field_multiply(inverse, base);
                }
                base = field_multiply(base, base);
                exponent >>= 1;
            }
        }
        let mut result = inverse;
        let mut step = 1;
        while step < 5 {
            result ^= inverse.rotate_left(step);
            step += 1;
        }
        table[value as usize] = result ^ 0x63;
        value += 1;
    }
    table
}

/// The substitution the cipher works with.
const SBOX: [u8; 256] = build_substitution();

// ---------------------------------------------------------------------------
// The frame path
// ---------------------------------------------------------------------------

/// The bytes that open a frame packet.
const FRAME_MAGIC: [u8; 4] = *b"FRMP";

/// The bytes that open a discovery beacon.
const BEACON_MAGIC: [u8; 4] = *b"BNCB";

/// Whether a frame travels as it was made or as it was compressed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrameKind {
    /// The frame is the picture itself.
    Raw,
    /// The frame was compressed before it travelled.
    Compressed,
}

impl FrameKind {
    /// The number the frame packet carries for this kind.
    pub const fn code(self) -> u8 {
        match self {
            FrameKind::Raw => 1,
            FrameKind::Compressed => 2,
        }
    }

    /// The kind a number stands for.
    pub fn from_code(code: u8) -> R<Self> {
        match code {
            1 => Ok(FrameKind::Raw),
            2 => Ok(FrameKind::Compressed),
            other => Err(format!("the frame kind {other} is not one this module knows")),
        }
    }

    /// The name the kind is stored under.
    pub const fn id(self) -> &'static str {
        match self {
            FrameKind::Raw => "raw",
            FrameKind::Compressed => "compressed",
        }
    }
}

/// The way a frame was compressed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrameCodec {
    /// The picture itself.
    Raw,
    /// A picture compressed as a picture.
    Jpeg,
    /// A picture compressed as a picture with transparency.
    Png,
    /// A picture in the H.264 format.
    H264,
    /// A picture in the H.265 format.
    Hevc,
    /// A picture in the AV1 format.
    Av1,
}

impl FrameCodec {
    /// The number the frame packet carries for this codec.
    pub const fn code(self) -> u8 {
        match self {
            FrameCodec::Raw => 0,
            FrameCodec::Jpeg => 1,
            FrameCodec::Png => 2,
            FrameCodec::H264 => 3,
            FrameCodec::Hevc => 4,
            FrameCodec::Av1 => 5,
        }
    }

    /// The codec a number stands for.
    pub fn from_code(code: u8) -> R<Self> {
        match code {
            0 => Ok(FrameCodec::Raw),
            1 => Ok(FrameCodec::Jpeg),
            2 => Ok(FrameCodec::Png),
            3 => Ok(FrameCodec::H264),
            4 => Ok(FrameCodec::Hevc),
            5 => Ok(FrameCodec::Av1),
            other => Err(format!("the frame codec {other} is not one this module knows")),
        }
    }

    /// The name the codec is stored under.
    pub const fn id(self) -> &'static str {
        match self {
            FrameCodec::Raw => "raw",
            FrameCodec::Jpeg => "jpeg",
            FrameCodec::Png => "png",
            FrameCodec::H264 => "h264",
            FrameCodec::Hevc => "hevc",
            FrameCodec::Av1 => "av1",
        }
    }

    /// The codec a name stands for.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "raw" => Some(FrameCodec::Raw),
            "jpeg" | "jpg" => Some(FrameCodec::Jpeg),
            "png" => Some(FrameCodec::Png),
            "h264" | "avc" => Some(FrameCodec::H264),
            "hevc" | "h265" => Some(FrameCodec::Hevc),
            "av1" => Some(FrameCodec::Av1),
            _ => None,
        }
    }
}

/// What a frame packet says about the picture it carries.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FrameHeader {
    /// Whether the picture travelled as it was made or as it was compressed.
    pub kind: FrameKind,
    /// The way the picture was compressed.
    pub codec: FrameCodec,
    /// The bits the sender set aside for the receiver.
    pub flags: u16,
    /// The width of the picture.
    pub width: u32,
    /// The height of the picture.
    pub height: u32,
    /// The number of the picture in the stream.
    pub frame_index: u64,
    /// The time the picture was made, in microseconds.
    pub timestamp_us: u64,
}

/// One picture on its way from one machine to another.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FramePacket {
    /// What the packet says about the picture.
    pub header: FrameHeader,
    /// The bytes of the picture.
    pub payload: Vec<u8>,
}

impl FramePacket {
    /// The length of the header a frame packet carries.
    pub const HEADER_LEN: usize = 36;

    /// A frame packet that carries a picture.
    pub fn new(header: FrameHeader, payload: Vec<u8>) -> Self {
        Self { header, payload }
    }

    /// The bytes of the packet.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::HEADER_LEN + self.payload.len());
        out.extend_from_slice(&FRAME_MAGIC);
        out.push(self.header.kind.code());
        out.push(self.header.codec.code());
        put_u16(&mut out, self.header.flags);
        put_u32(&mut out, self.header.width);
        put_u32(&mut out, self.header.height);
        out.extend_from_slice(&self.header.frame_index.to_be_bytes());
        out.extend_from_slice(&self.header.timestamp_us.to_be_bytes());
        put_u32(&mut out, self.payload.len() as u32);
        out.extend_from_slice(&self.payload);
        out
    }

    /// Read a frame packet from its bytes.
    pub fn decode(bytes: &[u8]) -> R<Self> {
        if bytes.len() < Self::HEADER_LEN {
            return Err("the frame packet is shorter than its header".into());
        }
        if bytes[0..4] != FRAME_MAGIC {
            return Err("the packet does not open with the frame mark".into());
        }
        let kind = FrameKind::from_code(bytes[4])?;
        let codec = FrameCodec::from_code(bytes[5])?;
        let flags = be_u16(&bytes[6..8]);
        let width = be_u32(&bytes[8..12]);
        let height = be_u32(&bytes[12..16]);
        let mut frame_index = [0u8; 8];
        frame_index.copy_from_slice(&bytes[16..24]);
        let mut timestamp_us = [0u8; 8];
        timestamp_us.copy_from_slice(&bytes[24..32]);
        let payload_len = be_u32(&bytes[32..36]) as usize;
        if bytes.len() - Self::HEADER_LEN != payload_len {
            return Err("the frame packet does not hold the picture it names".into());
        }
        Ok(Self {
            header: FrameHeader {
                kind,
                codec,
                flags,
                width,
                height,
                frame_index: u64::from_be_bytes(frame_index),
                timestamp_us: u64::from_be_bytes(timestamp_us),
            },
            payload: bytes[Self::HEADER_LEN..].to_vec(),
        })
    }
}

/// What a machine on the network can do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BeaconCapabilities {
    /// The machine sends pictures that were not compressed.
    pub raw: bool,
    /// The machine sends pictures that were compressed.
    pub compressed: bool,
    /// The machine answers a beacon of its own.
    pub discovery: bool,
    /// The machine takes pictures as well as it sends them.
    pub bidirectional: bool,
}

impl BeaconCapabilities {
    /// The capabilities no machine has.
    pub const NONE: BeaconCapabilities = BeaconCapabilities {
        raw: false,
        compressed: false,
        discovery: false,
        bidirectional: false,
    };

    /// The bits the beacon carries for these capabilities.
    pub const fn bits(&self) -> u8 {
        let mut bits = 0u8;
        if self.raw {
            bits |= 1 << 0;
        }
        if self.compressed {
            bits |= 1 << 1;
        }
        if self.discovery {
            bits |= 1 << 2;
        }
        if self.bidirectional {
            bits |= 1 << 3;
        }
        bits
    }

    /// The capabilities the bits stand for.
    pub const fn from_bits(bits: u8) -> Self {
        Self {
            raw: bits & (1 << 0) != 0,
            compressed: bits & (1 << 1) != 0,
            discovery: bits & (1 << 2) != 0,
            bidirectional: bits & (1 << 3) != 0,
        }
    }
}

/// What a machine does on the network.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BeaconRole {
    /// The machine sends pictures.
    Source,
    /// The machine takes pictures.
    Receiver,
}

impl BeaconRole {
    /// The number the beacon carries for this role.
    pub const fn code(self) -> u8 {
        match self {
            BeaconRole::Source => 1,
            BeaconRole::Receiver => 2,
        }
    }

    /// The role a number stands for.
    pub fn from_code(code: u8) -> R<Self> {
        match code {
            1 => Ok(BeaconRole::Source),
            2 => Ok(BeaconRole::Receiver),
            other => Err(format!("the beacon role {other} is not one this module knows")),
        }
    }
}

/// The way a machine on the network is reached.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BeaconTransport {
    /// The pictures travel over the local network.
    LanFrame,
    /// The pictures travel over the low-latency link.
    LowLatency,
}

impl BeaconTransport {
    /// The number the beacon carries for this way.
    pub const fn code(self) -> u8 {
        match self {
            BeaconTransport::LanFrame => 1,
            BeaconTransport::LowLatency => 2,
        }
    }

    /// The way a number stands for.
    pub fn from_code(code: u8) -> R<Self> {
        match code {
            1 => Ok(BeaconTransport::LanFrame),
            2 => Ok(BeaconTransport::LowLatency),
            other => Err(format!("the beacon way {other} is not one this module knows")),
        }
    }
}

/// What one machine on the network tells the others about itself.
///
/// The beacon carries no ceiling and no port of its own: the port is the one
/// the machine listens on, and the size of a picture is the size the machine
/// is willing to send.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DiscoveryBeacon {
    /// The number that names the machine.
    pub device_id: String,
    /// The name the machine is shown under.
    pub name: String,
    /// What the machine does on the network.
    pub role: BeaconRole,
    /// The way the machine is reached.
    pub transport: BeaconTransport,
    /// The port the machine listens on.
    pub port: u16,
    /// What the machine can do.
    pub capabilities: BeaconCapabilities,
    /// The width of the pictures the machine sends.
    pub frame_width: u32,
    /// The height of the pictures the machine sends.
    pub frame_height: u32,
    /// The rate the machine sends pictures in, in thousandths of a picture a
    /// second.
    pub frame_rate_milli: u32,
    /// The largest picture the machine is willing to send, in bytes.
    pub payload_limit: u32,
}

impl DiscoveryBeacon {
    /// The bytes of the beacon.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(28 + self.device_id.len() + self.name.len());
        out.extend_from_slice(&BEACON_MAGIC);
        out.push(self.role.code());
        out.push(self.transport.code());
        out.push(self.capabilities.bits());
        out.push(0);
        put_u16(&mut out, self.port);
        put_u32(&mut out, self.frame_width);
        put_u32(&mut out, self.frame_height);
        put_u32(&mut out, self.frame_rate_milli);
        put_u32(&mut out, self.payload_limit);
        put_u16(&mut out, self.device_id.len() as u16);
        out.extend_from_slice(self.device_id.as_bytes());
        put_u16(&mut out, self.name.len() as u16);
        out.extend_from_slice(self.name.as_bytes());
        out
    }

    /// Read a beacon from its bytes.
    pub fn decode(bytes: &[u8]) -> R<Self> {
        if bytes.len() < 28 {
            return Err("the beacon is shorter than it should be".into());
        }
        if bytes[0..4] != BEACON_MAGIC {
            return Err("the beacon does not open with the beacon mark".into());
        }
        let role = BeaconRole::from_code(bytes[4])?;
        let transport = BeaconTransport::from_code(bytes[5])?;
        let capabilities = BeaconCapabilities::from_bits(bytes[6]);
        let port = be_u16(&bytes[8..10]);
        let frame_width = be_u32(&bytes[10..14]);
        let frame_height = be_u32(&bytes[14..18]);
        let frame_rate_milli = be_u32(&bytes[18..22]);
        let payload_limit = be_u32(&bytes[22..26]);
        let device_len = be_u16(&bytes[26..28]) as usize;
        let mut cursor = 28;
        if bytes.len() - cursor < device_len {
            return Err("the beacon is shorter than it should be".into());
        }
        let device_id = String::from_utf8(bytes[cursor..cursor + device_len].to_vec())
            .map_err(|_| "the beacon holds a device number that is not text".to_string())?;
        cursor += device_len;
        if bytes.len() - cursor < 2 {
            return Err("the beacon is shorter than it should be".into());
        }
        let name_len = be_u16(&bytes[cursor..cursor + 2]) as usize;
        cursor += 2;
        if bytes.len() - cursor != name_len {
            return Err("the beacon does not hold the name it names".into());
        }
        let name = String::from_utf8(bytes[cursor..cursor + name_len].to_vec())
            .map_err(|_| "the beacon holds a name that is not text".to_string())?;
        Ok(Self {
            device_id,
            name,
            role,
            transport,
            port,
            capabilities,
            frame_width,
            frame_height,
            frame_rate_milli,
            payload_limit,
        })
    }
}

// ---------------------------------------------------------------------------
// The link
// ---------------------------------------------------------------------------

/// What a link did with a datagram.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LinkEvent {
    /// The datagram carried packets of the feed, and these messages are
    /// whole.
    Data(Vec<ReassembledMessage>),
    /// The datagram carried a message of the protocol.
    Control(ControlType),
}

/// One end of a low-latency link.
///
/// The link holds the send window, the receive buffer, the correction decoder
/// and the settings the two ends run with. It holds no socket: the caller
/// hands it the datagrams that arrived and sends the datagrams the link
/// hands back, so the same link runs over any transport the product owns.
pub struct Link {
    config: TransportConfig,
    sender: SendBuffer,
    receiver: ReceiveBuffer,
    correction: FecDecoder,
    key: Option<KeyMaterial>,
    next_message_number: u32,
    acknowledged: Option<u32>,
    last_nak_us: u64,
    last_ack_us: u64,
    last_activity_us: u64,
    retransmissions: u64,
    loss_reports: u64,
    loss_repairs: u64,
    acknowledgements: u64,
}

impl Link {
    /// A link that runs with the stated settings.
    pub fn new(config: TransportConfig, key: Option<KeyMaterial>, now_us: u64) -> R<Self> {
        let sender = SendBuffer::new(
            config.send_window_packets,
            config.retransmit_after_ms * 1_000,
        )?;
        let receiver = ReceiveBuffer::new(config.send_window_packets)?;
        Ok(Self {
            config,
            sender,
            receiver,
            correction: FecDecoder::new(),
            key,
            next_message_number: 0,
            acknowledged: None,
            last_nak_us: 0,
            last_ack_us: 0,
            last_activity_us: now_us,
            retransmissions: 0,
            loss_reports: 0,
            loss_repairs: 0,
            acknowledgements: 0,
        })
    }

    /// The settings the link runs with.
    pub fn config(&self) -> &TransportConfig {
        &self.config
    }

    /// The send window the link holds.
    pub fn sender(&self) -> &SendBuffer {
        &self.sender
    }

    /// The receive buffer the link holds.
    pub fn receiver(&self) -> &ReceiveBuffer {
        &self.receiver
    }

    /// The correction decoder the link holds.
    pub fn correction(&self) -> &FecDecoder {
        &self.correction
    }

    /// The number of packets the link has sent again.
    pub fn retransmissions(&self) -> u64 {
        self.retransmissions
    }

    /// The number of packets the link has sent again because the peer asked
    /// for them again.
    pub fn loss_repairs(&self) -> u64 {
        self.loss_repairs
    }

    /// The number of loss reports the link has sent.
    pub fn loss_reports(&self) -> u64 {
        self.loss_reports
    }

    /// The number of acknowledgements the link has taken in.
    pub fn acknowledgements(&self) -> u64 {
        self.acknowledgements
    }

    /// Split a message into packets and hand back the datagrams that carry
    /// them.
    pub fn send_message(&mut self, payload: &[u8], now_us: u64) -> R<Vec<Vec<u8>>> {
        let max = if self.key.is_some() {
            self.config.max_payload_size().checked_sub(16).filter(|n| *n > 0)
                .ok_or("datagram too small for authentication tag")?
        } else { self.config.max_payload_size().max(1) };
        let message_number = self.next_message_number;
        self.next_message_number = self.next_message_number.wrapping_add(1);
        let chunks: Vec<&[u8]> = if payload.is_empty() {
            vec![&[]]
        } else {
            payload.chunks(max).collect()
        };
        let count = chunks.len();
        let mut out = Vec::with_capacity(count);
        for (index, chunk) in chunks.iter().enumerate() {
            let position = match (index, count) {
                (0, 1) => FragmentPosition::Only,
                (0, _) => FragmentPosition::First,
                (position, total) if position + 1 == total => FragmentPosition::Last,
                _ => FragmentPosition::Middle,
            };
            let sequence = self
                .sender
                .push(message_number, position, chunk.to_vec(), now_us)?;
            let mut packet = DataPacket::new(
                sequence,
                message_number,
                now_us as u32,
                position,
                chunk.to_vec(),
            );
            if let Some(key) = &self.key {
                packet.encrypted = true;
                packet.payload = key.seal(sequence, chunk)?;
            }
            out.push(packet.encode());
        }
        Ok(out)
    }

    /// Take a datagram in and say what it carried.
    pub fn on_datagram(&mut self, bytes: &[u8], now_us: u64) -> R<LinkEvent> {
        let packet = Packet::decode(bytes)?;
        self.last_activity_us = now_us;
        match packet {
            Packet::Control(control) => {
                match control.control_type {
                    ControlType::Ack => {
                        if let Ok(info) = AckInfo::decode(&control.payload) {
                            self.sender.acknowledge(info.ack_sequence);
                            self.acknowledgements += 1;
                        }
                    }
                    ControlType::Nak => {
                        if let Ok(ranges) = decode_ranges(&control.payload) {
                            // The packets the peer names are marked to be sent
                            // again. The count of the packets that really go
                            // out is kept when they are sent.
                            self.sender.mark_lost(&ranges, now_us);
                        }
                    }
                    _ => {}
                }
                Ok(LinkEvent::Control(control.control_type))
            }
            Packet::Data(mut data) => {
                if self.key.is_some() && !data.encrypted {
                    return Err("unencrypted packet on protected link".into());
                }
                if data.encrypted {
                    let Some(key) = &self.key else {
                        return Err("the packet is encrypted and the link holds no key".into());
                    };
                    data.payload = key.open(data.sequence, &data.payload)?;
                }
                let received = ReceivedPacket {
                    sequence: data.sequence,
                    message_number: data.message_number,
                    position: data.position,
                    timestamp_us: data.timestamp_us,
                    arrived_at_us: now_us,
                    payload: data.payload,
                };
                self.receiver.insert(received, now_us);
                let messages = self.receiver.ready_messages();
                Ok(LinkEvent::Data(messages))
            }
        }
    }

    /// The datagrams the link wants to send now.
    pub fn poll(&mut self, now_us: u64) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        for sent in self.sender.take_lost() {
            if let Ok(packet) = self.data_packet_for(&sent) {
                out.push(packet.encode());
                self.retransmissions += 1;
                self.loss_repairs += 1;
            }
        }
        for sent in self.sender.due_for_retransmission(now_us) {
            if let Ok(packet) = self.data_packet_for(&sent) {
                out.push(packet.encode());
                self.retransmissions += 1;
            }
        }
        if let Some(since) = self.receiver.gap_since_us() {
            let wait = self.config.latency_us() / 4;
            if now_us.saturating_sub(since) >= wait
                && now_us.saturating_sub(self.last_nak_us) >= wait
            {
                let ranges = self.receiver.missing_ranges();
                if !ranges.is_empty() {
                    let mut packet = ControlPacket::new(ControlType::Nak, now_us as u32, 0);
                    packet.payload = encode_ranges(&ranges);
                    out.push(packet.encode());
                    self.loss_reports += 1;
                    self.last_nak_us = now_us;
                }
            }
        }
        let base = self.receiver.base_sequence();
        if base > 0 {
            let last = base - 1;
            // The acknowledgement is sent again from time to time, so that a
            // peer whose acknowledgement was lost does not hold its window
            // open for ever.
            let period = (self.config.latency_us() / 4).max(1_000);
            if self.acknowledged != Some(last) || now_us.saturating_sub(self.last_ack_us) >= period
            {
                self.acknowledged = Some(last);
                self.last_ack_us = now_us;
                out.push(self.ack_packet(last, now_us).encode());
            }
        }
        out
    }

    /// Give up on the packets that have waited longer than the latency of
    /// the link, and hand back the runs that were dropped.
    pub fn expire(&mut self, now_us: u64) -> Vec<SequenceRange> {
        if !self.config.late_drop {
            return Vec::new();
        }
        self.receiver.expire(now_us, self.config.latency_us())
    }

    /// Whether the peer has said nothing for longer than the idle timeout.
    pub fn peer_is_idle(&self, now_us: u64) -> bool {
        now_us.saturating_sub(self.last_activity_us) >= self.config.peer_idle_timeout_us()
    }

    /// The data packet a packet of the send window travels in.
    fn data_packet_for(&self, sent: &SentPacket) -> R<DataPacket> {
        let mut packet = DataPacket::new(
            sent.sequence,
            sent.message_number,
            sent.sent_at_us as u32,
            sent.position,
            sent.payload.clone(),
        );
        packet.retransmission = sent.sends.saturating_sub(1).min(7) as u8;
        if let Some(key) = &self.key {
            packet.encrypted = true;
            packet.payload = key.seal(sent.sequence, &sent.payload)?;
        }
        Ok(packet)
    }

    /// The acknowledgement that says the packets up to a number arrived.
    fn ack_packet(&self, ack_sequence: u32, now_us: u64) -> ControlPacket {
        let info = AckInfo {
            ack_sequence,
            round_trip_us: 0,
            round_trip_variance_us: 0,
            available_buffer_bytes: (self.receiver.capacity() as u32)
                .saturating_sub(self.receiver.len() as u32),
            packets_receiving_rate: 0,
            estimated_link_capacity: 0,
            receiving_rate: 0,
        };
        let mut packet = ControlPacket::new(ControlType::Ack, now_us as u32, 0);
        packet.payload = info.encode();
        packet
    }
}

// ---------------------------------------------------------------------------
// The socket path
// ---------------------------------------------------------------------------

/// What one end of a socket link needs before it opens the link.
///
/// The options carry what the socket cannot work out for itself: the side
/// this end takes in the handshake, the address the socket binds to, the
/// address of the peer when the peer is known before the link opens, the
/// number that names the socket, the cookie this end holds, and the key the
/// feed is protected with.
pub struct SocketOptions {
    /// The side this end takes in the handshake.
    pub role: PeerRole,
    /// The address the socket binds to.
    pub local: SocketAddr,
    /// The address of the peer, when the peer is known before the link opens.
    pub peer: Option<SocketAddr>,
    /// The number that names this socket.
    pub socket_id: u32,
    /// The cookie this end holds for its peer.
    pub cookie: u32,
    /// The key the feed is protected with.
    pub key: Option<KeyMaterial>,
}

impl SocketOptions {
    /// The options of one end of a link.
    pub fn new(role: PeerRole, local: SocketAddr, socket_id: u32, cookie: u32) -> Self {
        Self {
            role,
            local,
            peer: None,
            socket_id,
            cookie,
            key: None,
        }
    }

    /// The options of one end of a link that opens to a peer whose address is
    /// already known.
    pub fn with_peer(mut self, peer: SocketAddr) -> Self {
        self.peer = Some(peer);
        self
    }

    /// The options of one end of a link whose feed is protected.
    pub fn with_key(mut self, key: KeyMaterial) -> Self {
        self.key = Some(key);
        self
    }
}

/// One end of a link that runs over a real UDP socket.
///
/// The socket carries what the link hands it: the handshake that opens the
/// link, the packets that carry the feed, the acknowledgements that close
/// the send window and the loss reports that ask for a missing packet
/// again. The link itself is unchanged: it still decides what every
/// datagram means, and the socket only moves the bytes.
///
/// The socket applies no ceiling of its own. The datagram size, the latency,
/// the idle timeout, the send window and the handshake timeout all come from
/// the caller, and the socket carries as many datagrams as the caller asks
/// for.
pub struct SocketLink {
    socket: UdpSocket,
    peer: Option<SocketAddr>,
    socket_connected: bool,
    link: Link,
    handshake: HandshakeMachine,
    established: bool,
    datagrams_sent: u64,
    datagrams_received: u64,
    bytes_sent: u64,
    bytes_received: u64,
    discarded: u64,
}

impl SocketLink {
    /// Prove both peers hold the same passphrase, then activate authenticated
    /// encryption. Both peers call this immediately after the socket handshake.
    pub fn negotiate_passphrase(&mut self, passphrase: &str, timeout: Duration) -> R<()> {
        let never = AtomicBool::new(false);
        self.negotiate_passphrase_until_stopped(passphrase, timeout, &never)
    }

    /// Prove both peers hold the same passphrase over the network and return
    /// the agreed [`EncryptionConfig`], stopping early when `stop` is raised.
    fn verify_passphrase_until_stopped(
        &mut self,
        passphrase: &str,
        timeout: Duration,
        stop: &AtomicBool,
    ) -> R<EncryptionConfig> {
        if !self.established { return Err("handshake has not completed".into()); }
        if passphrase.is_empty() { return Err("passphrase is empty".into()); }
        let mut local = [0u8; 16];
        getrandom::fill(&mut local).map_err(|e| format!("random nonce: {e}"))?;
        let deadline = Instant::now().checked_add(timeout).ok_or("timeout is too large")?;
        self.send_message(&[b'N'].into_iter().chain(local).collect::<Vec<_>>())?;
        let peer = loop {
            if stop.load(Ordering::Acquire) {
                return Err("transport stopped during passphrase negotiation".into());
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() { return Err("passphrase negotiation timed out".into()); }
            if let Some(message) = self.receive(left.min(Duration::from_millis(20)))?
                .into_iter().find(|m| m.payload.len() == 17 && m.payload[0] == b'N') {
                let mut nonce = [0u8; 16]; nonce.copy_from_slice(&message.payload[1..]);
                break nonce;
            }
        };
        if local == peer { return Err("peer nonce repeats local nonce".into()); }
        let mut salt_input = Vec::from(if local < peer { local } else { peer });
        salt_input.extend_from_slice(if local < peer { &peer } else { &local });
        let digest = Sha256::digest(&salt_input);
        let mut salt = [0u8; 16]; salt.copy_from_slice(&digest[..16]);
        let config = EncryptionConfig::new(passphrase, salt, 100_000)?;
        let proof_key = derive_key(&config, 5)?;
        let mut own_input = Vec::from(local); own_input.extend_from_slice(&peer);
        let own_proof = hmac_sha256(&proof_key, &own_input);
        self.send_message(&[b'P'].into_iter().chain(own_proof).collect::<Vec<_>>())?;
        let mut peer_input = Vec::from(peer); peer_input.extend_from_slice(&local);
        let expected = hmac_sha256(&proof_key, &peer_input);
        let proof_deadline = Instant::now()
            .checked_add(timeout)
            .ok_or("timeout is too large")?;
        loop {
            if stop.load(Ordering::Acquire) {
                return Err("transport stopped during passphrase proof".into());
            }
            let left = proof_deadline.saturating_duration_since(Instant::now());
            if left.is_zero() { return Err("passphrase proof timed out".into()); }
            for message in self.receive(left.min(Duration::from_millis(20)))? {
                if message.payload.first() == Some(&b'P') {
                    if message.payload.len() != 33 { return Err("invalid passphrase proof".into()); }
                    let mut diff = 0u8;
                    for (a,b) in message.payload[1..].iter().zip(expected) { diff |= a ^ b; }
                    if diff != 0 { return Err("passphrase proof failed".into()); }
                    return Ok(config);
                }
            }
        }
    }

    /// Prove both peers hold the same passphrase, stopping early when `stop` is raised.
    pub fn negotiate_passphrase_until_stopped(
        &mut self,
        passphrase: &str,
        timeout: Duration,
        stop: &AtomicBool,
    ) -> R<()> {
        let config = self.verify_passphrase_until_stopped(passphrase, timeout, stop)?;
        if stop.load(Ordering::Acquire) {
            return Err("transport stopped before key establishment".into());
        }
        self.link.key = Some(KeyMaterial::establish(&config)?);
        Ok(())
    }
    /// Open a socket that waits for the peer to open the link.
    ///
    /// The socket binds to the address the options name and learns the
    /// address of the peer from the first datagram the peer sends.
    pub fn bind(options: SocketOptions, config: TransportConfig) -> R<Self> {
        Self::open(options, config, false)
    }

    /// Open a socket that opens the link to a peer whose address is known.
    ///
    /// The socket binds to the address the options name and connects to the
    /// address of the peer, so that only that peer reaches it.
    pub fn connect(options: SocketOptions, config: TransportConfig) -> R<Self> {
        Self::open(options, config, true)
    }

    fn open(options: SocketOptions, config: TransportConfig, connect: bool) -> R<Self> {
        let socket = UdpSocket::bind(options.local)
            .map_err(|error| format!("bind the socket {}: {error}", options.local))?;
        let mut peer = options.peer;
        let socket_connected = if connect {
            let address = peer.ok_or_else(|| {
                "the socket link to open carries no address for the peer".to_string()
            })?;
            socket
                .connect(address)
                .map_err(|error| format!("connect the socket to {address}: {error}"))?;
            peer = Some(address);
            true
        } else {
            false
        };
        let mtu = u16::try_from(config.mtu).map_err(|_| "MTU exceeds handshake field")?;
        let window = u32::try_from(config.send_window_packets).map_err(|_| "window exceeds handshake field")?;
        let handshake = HandshakeMachine::new(
            options.role,
            options.socket_id,
            options.cookie,
            mtu,
            window,
            0,
            config.handshake_timeout_ms.saturating_mul(1_000),
        );
        let link = Link::new(config, options.key, now_us())?;
        Ok(Self {
            socket,
            peer,
            socket_connected,
            link,
            handshake,
            established: false,
            datagrams_sent: 0,
            datagrams_received: 0,
            bytes_sent: 0,
            bytes_received: 0,
            discarded: 0,
        })
    }

    /// The address the socket is bound to.
    pub fn local_addr(&self) -> R<SocketAddr> {
        self.socket
            .local_addr()
            .map_err(|error| format!("read the address of the socket: {error}"))
    }

    /// The address of the peer, when the peer is known.
    pub fn peer_addr(&self) -> Option<SocketAddr> {
        self.peer
    }

    /// Tell the socket the address of the peer.
    ///
    /// The rendezvous role is the case this serves: both ends bind their own
    /// socket and learn the address of the other from somewhere else, the
    /// beacon of the frame path for instance, and each then answers the
    /// other at that address.
    pub fn set_peer(&mut self, peer: SocketAddr) {
        self.peer = Some(peer);
    }

    /// Whether the handshake has finished and the link carries the feed.
    pub fn established(&self) -> bool {
        self.established
    }

    /// The link the socket carries.
    pub fn link(&self) -> &Link {
        &self.link
    }

    /// The number of datagrams the socket has sent.
    pub fn datagrams_sent(&self) -> u64 {
        self.datagrams_sent
    }

    /// The number of datagrams the socket has taken in.
    pub fn datagrams_received(&self) -> u64 {
        self.datagrams_received
    }

    /// The number of bytes the socket has sent.
    pub fn bytes_sent(&self) -> u64 {
        self.bytes_sent
    }

    /// The number of bytes the socket has taken in.
    pub fn bytes_received(&self) -> u64 {
        self.bytes_received
    }

    /// The number of datagrams that carried nothing this end could read.
    pub fn discarded_datagrams(&self) -> u64 {
        self.discarded
    }

    /// Run the handshake over the socket until the peer is known.
    ///
    /// The handshake sends the opening question, answers the question of the
    /// peer, and waits for the answer that carries this end's own cookie
    /// back. The wait is bounded by the timeout the caller states; a peer
    /// that stays silent past it leaves the link closed and the reason is
    /// returned.
    pub fn handshake(&mut self, timeout: Duration) -> R<HandshakePeer> {
        let never = AtomicBool::new(false);
        self.handshake_until_stopped(timeout, &never)
    }

    /// Run the handshake over the socket, stopping early when `stop` is raised.
    pub fn handshake_until_stopped(
        &mut self,
        timeout: Duration,
        stop: &AtomicBool,
    ) -> R<HandshakePeer> {
        let deadline = Instant::now() + timeout;
        let mut action = self.handshake.start(now_us());
        let mut pending = None;
        loop {
            if stop.load(Ordering::Acquire) {
                return Err("transport stopped during handshake".into());
            }
            match &action {
                HandshakeAction::Send(packet) => {
                    let encoded = packet.encode();
                    self.transmit(&encoded)?;
                    pending = Some(encoded);
                }
                HandshakeAction::Connected { peer, reply } => {
                    if let Some(reply) = reply {
                        self.transmit(&reply.encode())?;
                    }
                    self.established = true;
                    return Ok(peer.clone());
                }
                HandshakeAction::Failed(reason) => return Err(reason.clone()),
                HandshakeAction::Wait => {}
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err("the peer did not open the link in time".into());
            }
            self.socket
                .set_read_timeout(Some(remaining.min(Duration::from_millis(25))))
                .map_err(|error| format!("set the read timeout of the socket: {error}"))?;
            let mut buffer = [0u8; 65_536];
            match self.socket.recv_from(&mut buffer) {
                Ok((read, from)) => {
                    self.datagrams_received += 1;
                    self.bytes_received += read as u64;
                    if self.peer.is_some_and(|peer| peer != from) {
                        self.discarded += 1;
                        continue;
                    }
                    if self.peer.is_none() {
                        self.peer = Some(from);
                    }
                    match Packet::decode(&buffer[..read]) {
                        Ok(Packet::Control(control)) => {
                            action = self.handshake.on_packet(&control, now_us());
                        }
                        Ok(Packet::Data(_)) => {
                            // The peer carried feed before the handshake
                            // finished; the packet is not this module's
                            // to place, so it goes no further.
                            self.discarded += 1;
                        }
                        Err(_) => self.discarded += 1,
                    }
                }
                Err(error) if wait_expired(&error) || error.kind() == ErrorKind::ConnectionRefused => {
                    action = self.handshake.on_timer(now_us());
                    if matches!(action, HandshakeAction::Wait) {
                        if let Some(bytes) = &pending {
                            self.transmit(&bytes.clone())?;
                        }
                    }
                }
                Err(error) => return Err(format!("read from the socket: {error}")),
            }
        }
    }

    /// Notify the peer that the link is closing cleanly.
    pub fn send_shutdown(&mut self) -> R<()> {
        if self.peer.is_none() && !self.socket_connected {
            return Ok(());
        }
        let dest_id = self.handshake.peer().map(|peer| peer.socket_id).unwrap_or(0);
        let packet = ControlPacket::new(ControlType::Shutdown, now_us() as u32, dest_id);
        self.transmit(&packet.encode())
    }

    /// Drive one socket tick: send pending poll datagrams, read incoming datagrams into
    /// `Link::on_datagram`, run `Link::expire`, and flush newly generated control packets.
    pub fn step(
        &mut self,
        read_wait: Duration,
    ) -> R<(Vec<ReassembledMessage>, Vec<SequenceRange>, bool)> {
        self.flush()?;
        self.socket
            .set_read_timeout(Some(read_wait.max(Duration::from_millis(1))))
            .map_err(|error| format!("set the read timeout of the socket: {error}"))?;
        let mut messages = Vec::new();
        let mut peer_shutdown = false;
        let deadline = Instant::now() + read_wait;
        let mut buffer = [0u8; 65_536];
        loop {
            match self.socket.recv_from(&mut buffer) {
                Ok((read, from)) => {
                    self.datagrams_received += 1;
                    self.bytes_received += read as u64;
                    if self.peer.is_some_and(|peer| peer != from) {
                        self.discarded += 1;
                    } else {
                        if self.peer.is_none() {
                            self.peer = Some(from);
                        }
                        match self.link.on_datagram(&buffer[..read], now_us()) {
                            Ok(LinkEvent::Data(whole)) => messages.extend(whole),
                            Ok(LinkEvent::Control(ControlType::Shutdown)) => {
                                peer_shutdown = true;
                                break;
                            }
                            Ok(LinkEvent::Control(_)) => {}
                            Err(_) => self.discarded += 1,
                        }
                    }
                }
                Err(error) if wait_expired(&error) => break,
                Err(error) if error.kind() == ErrorKind::ConnectionRefused => break,
                Err(error) => return Err(format!("read from the socket: {error}")),
            }
            if Instant::now() >= deadline {
                break;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            self.socket
                .set_read_timeout(Some(left))
                .map_err(|error| format!("set the read timeout of the socket: {error}"))?;
        }
        let expired = self.link.expire(now_us());
        self.flush()?;
        Ok((messages, expired, peer_shutdown))
    }

    /// Send a message over the socket.
    ///
    /// The message is split into packets and every datagram that carries one
    /// of them goes out. The number of datagrams sent is returned.
    pub fn send_message(&mut self, payload: &[u8]) -> R<usize> {
        let datagrams = self.link.send_message(payload, now_us())?;
        let count = datagrams.len();
        for datagram in &datagrams {
            self.transmit(datagram)?;
        }
        Ok(count)
    }

    /// Read from the socket until the time is up, and hand back the messages
    /// that came whole.
    ///
    /// Every datagram that arrives is taken in by the link, and the
    /// acknowledgements and the loss reports the link wants to send go out as
    /// they are produced. The wait ends when the timeout the caller states
    /// has passed; the messages that arrived before then are returned.
    pub fn receive(&mut self, timeout: Duration) -> R<Vec<ReassembledMessage>> {
        let deadline = Instant::now() + timeout;
        let mut messages = Vec::new();
        loop {
            self.flush()?;
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            self.socket
                .set_read_timeout(Some(remaining.min(self.read_slice())))
                .map_err(|error| format!("set the read timeout of the socket: {error}"))?;
            let mut buffer = [0u8; 65_536];
            match self.socket.recv_from(&mut buffer) {
                Ok((read, from)) => {
                    self.datagrams_received += 1;
                    self.bytes_received += read as u64;
                    if self.peer.is_some_and(|peer| peer != from) {
                        self.discarded += 1;
                        continue;
                    }
                    if self.peer.is_none() {
                        self.peer = Some(from);
                    }
                    match self.link.on_datagram(&buffer[..read], now_us()) {
                        Ok(LinkEvent::Data(whole)) => messages.extend(whole),
                        Ok(LinkEvent::Control(_)) => {}
                        // A datagram the link cannot read is counted and
                        // dropped: a stray packet on the port must not stop
                        // the feed.
                        Err(_) => self.discarded += 1,
                    }
                }
                Err(error) if wait_expired(&error) => {}
                Err(error) => return Err(format!("read from the socket: {error}")),
            }
        }
        self.flush()?;
        Ok(messages)
    }

    /// Send the datagrams the link wants to send now: the packets that go
    /// again, the acknowledgements and the loss reports. The number of
    /// datagrams sent is returned.
    pub fn flush(&mut self) -> R<usize> {
        let datagrams = self.link.poll(now_us());
        let count = datagrams.len();
        for datagram in &datagrams {
            self.transmit(datagram)?;
        }
        Ok(count)
    }

    /// Give up on the packets that have waited longer than the latency of the
    /// link, and hand back the runs that were dropped.
    ///
    /// The socket path does not drop a late packet on its own: the consumer
    /// decides when a missing packet has waited long enough to be given up
    /// on.
    pub fn expire(&mut self, now_us: u64) -> Vec<SequenceRange> {
        self.link.expire(now_us)
    }

    /// Whether the peer has said nothing for longer than the idle timeout.
    pub fn peer_is_idle(&self) -> bool {
        self.link.peer_is_idle(now_us())
    }

    /// Send one datagram to the peer.
    fn transmit(&mut self, bytes: &[u8]) -> R<()> {
        let sent = match self.peer {
            Some(address) if !self.socket_connected => self.socket.send_to(bytes, address),
            _ => self.socket.send(bytes),
        };
        let sent = sent.map_err(|error| format!("send a datagram to the peer: {error}"))?;
        self.datagrams_sent += 1;
        self.bytes_sent += sent as u64;
        Ok(())
    }

    /// The time one wait for a datagram may last.
    ///
    /// The wait is the shorter of the time the caller allows and the time a
    /// packet waits before it is sent again, so that a packet that is due
    /// goes out on time even while the peer stays silent.
    fn read_slice(&self) -> Duration {
        Duration::from_millis(self.link.config().retransmit_after_ms.max(1))
    }
}

/// The clock of the machine, in microseconds.
fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

/// Whether the error says the wait ran out rather than that the socket
/// failed.
fn wait_expired(error: &std::io::Error) -> bool {
    matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut)
}

// ---------------------------------------------------------------------------
// LAN beacon discovery over UDP
// ---------------------------------------------------------------------------

/// One peer observed via a LAN UDP discovery beacon.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DiscoveredPeer {
    /// The socket address the beacon arrived from.
    pub from: SocketAddr,
    /// The decoded discovery beacon payload.
    pub beacon: DiscoveryBeacon,
    /// When the beacon was observed, in unix microseconds.
    pub observed_at_us: u64,
}

/// Owned UDP socket for sending and discovering LAN [`DiscoveryBeacon`] datagrams.
pub struct BeaconSocket {
    socket: UdpSocket,
}

impl BeaconSocket {
    /// Bind a UDP socket for beacon announcements or discovery.
    pub fn bind(local: SocketAddr) -> R<Self> {
        let socket = UdpSocket::bind(local)
            .map_err(|error| format!("bind beacon socket {local}: {error}"))?;
        let _ = socket.set_broadcast(true);
        Ok(Self { socket })
    }

    /// The bound local address.
    pub fn local_addr(&self) -> R<SocketAddr> {
        self.socket
            .local_addr()
            .map_err(|error| format!("read beacon socket address: {error}"))
    }

    /// Transmit one discovery beacon datagram to `target` (unicast, loopback, or LAN broadcast).
    pub fn announce(&self, beacon: &DiscoveryBeacon, target: SocketAddr) -> R<usize> {
        let encoded = beacon.encode();
        self.socket
            .send_to(&encoded, target)
            .map_err(|error| format!("send discovery beacon to {target}: {error}"))
    }

    /// Listen for discovery beacons until `timeout` expires and return every unique peer observed.
    pub fn discover(&self, timeout: Duration) -> R<Vec<DiscoveredPeer>> {
        let deadline = Instant::now() + timeout;
        let mut peers: BTreeMap<(SocketAddr, String, u16), DiscoveredPeer> = BTreeMap::new();
        let mut buffer = [0u8; 4096];
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            self.socket
                .set_read_timeout(Some(remaining.min(Duration::from_millis(25))))
                .map_err(|error| format!("set beacon read timeout: {error}"))?;
            match self.socket.recv_from(&mut buffer) {
                Ok((read, from)) => {
                    if let Ok(beacon) = DiscoveryBeacon::decode(&buffer[..read]) {
                        let key = (from, beacon.device_id.clone(), beacon.port);
                        peers.insert(
                            key,
                            DiscoveredPeer {
                                from,
                                beacon,
                                observed_at_us: now_us(),
                            },
                        );
                    }
                }
                Err(error) if wait_expired(&error) => {}
                Err(error) => return Err(format!("read discovery beacon: {error}")),
            }
        }
        Ok(peers.into_values().collect())
    }
}

/// Configuration for periodic LAN beacon announcements alongside a transport session.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BeaconAnnouncement {
    /// Local UDP address to bind the beacon transmitter on.
    pub bind: SocketAddr,
    /// Destination address (LAN broadcast or loopback/unicast receiver).
    pub target: SocketAddr,
    /// Beacon payload to advertise.
    pub beacon: DiscoveryBeacon,
    /// Interval between consecutive beacon transmissions.
    pub interval: Duration,
}

/// Background thread that periodically emits [`DiscoveryBeacon`] datagrams until stopped.
pub struct BeaconAdvertiser {
    local_addr: SocketAddr,
    stop: Arc<AtomicBool>,
    sent: Arc<AtomicU64>,
    handle: Option<JoinHandle<()>>,
}

impl BeaconAdvertiser {
    /// Start announcing `announcement.beacon` on a dedicated UDP socket thread.
    pub fn start(announcement: BeaconAnnouncement) -> R<Self> {
        let socket = BeaconSocket::bind(announcement.bind)?;
        let local_addr = socket.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let sent = Arc::new(AtomicU64::new(0));
        let thread_stop = Arc::clone(&stop);
        let thread_sent = Arc::clone(&sent);
        let interval = announcement.interval.max(Duration::from_millis(10));
        let handle = thread::Builder::new()
            .name("transport-srt-beacon".into())
            .spawn(move || {
                while !thread_stop.load(Ordering::Acquire) {
                    if socket.announce(&announcement.beacon, announcement.target).is_ok() {
                        thread_sent.fetch_add(1, Ordering::Relaxed);
                    }
                    let mut slept = Duration::ZERO;
                    while slept < interval && !thread_stop.load(Ordering::Acquire) {
                        let step = (interval - slept).min(Duration::from_millis(25));
                        thread::sleep(step);
                        slept += step;
                    }
                }
            })
            .map_err(|error| format!("start beacon advertiser thread: {error}"))?;
        Ok(Self {
            local_addr,
            stop,
            sent,
            handle: Some(handle),
        })
    }

    /// The bound local socket address of the beacon advertiser.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// How many beacon datagrams have been transmitted.
    pub fn sent_count(&self) -> u64 {
        self.sent.load(Ordering::Relaxed)
    }

    /// Stop announcing and join the background thread cleanly.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for BeaconAdvertiser {
    fn drop(&mut self) {
        self.stop();
    }
}

// ---------------------------------------------------------------------------
// Real-timer owned UDP socket runner
// ---------------------------------------------------------------------------

/// Lifecycle state of a [`TransportRunner`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TransportState {
    Starting,
    Handshaking,
    Connected,
    Stopping,
    Stopped,
    Failed(String),
}

impl TransportState {
    /// Short stable label for CLI, RPC, and GUI status views.
    pub fn label(&self) -> &'static str {
        match self {
            TransportState::Starting => "starting",
            TransportState::Handshaking => "handshaking",
            TransportState::Connected => "connected",
            TransportState::Stopping => "stopping",
            TransportState::Stopped => "stopped",
            TransportState::Failed(_) => "failed",
        }
    }

    /// Failure reason when the runner ended in [`TransportState::Failed`].
    pub fn error(&self) -> Option<&str> {
        match self {
            TransportState::Failed(reason) => Some(reason.as_str()),
            _ => None,
        }
    }
}

/// Configuration for [`TransportRunner`]. Every transport bound comes from the caller.
#[derive(Clone, Debug)]
pub struct TransportRunnerConfig {
    pub role: PeerRole,
    pub bind: SocketAddr,
    pub peer: Option<SocketAddr>,
    pub config: TransportConfig,
    pub passphrase: Option<String>,
    pub key: Option<KeyMaterial>,
    pub handshake_timeout: Duration,
    pub tick_interval: Duration,
    pub beacon: Option<BeaconAnnouncement>,
}

impl TransportRunnerConfig {
    /// Build a runner configuration with explicit role, bind address, and [`TransportConfig`].
    pub fn new(role: PeerRole, bind: SocketAddr, config: TransportConfig) -> Self {
        let handshake_timeout = Duration::from_millis(config.handshake_timeout_ms.max(1));
        let tick_interval = Duration::from_millis((config.retransmit_after_ms / 2).clamp(2, 20));
        Self {
            role,
            bind,
            peer: None,
            config,
            passphrase: None,
            key: None,
            handshake_timeout,
            tick_interval,
            beacon: None,
        }
    }

    /// Set the peer address (required for Caller and Rendezvous roles).
    pub fn with_peer(mut self, peer: SocketAddr) -> Self {
        self.peer = Some(peer);
        self
    }

    /// Set the passphrase negotiated after the handshake.
    pub fn with_passphrase(mut self, passphrase: impl Into<String>) -> Self {
        let value = passphrase.into();
        self.passphrase = (!value.is_empty()).then_some(value);
        self
    }

    /// Attach a pre-established key material directly.
    pub fn with_key(mut self, key: KeyMaterial) -> Self {
        self.key = Some(key);
        self
    }

    /// Set the handshake and passphrase negotiation timeout.
    pub fn with_handshake_timeout(mut self, timeout: Duration) -> Self {
        self.handshake_timeout = timeout;
        self
    }

    /// Set the timer tick cadence for polling/expiring the underlying [`Link`].
    pub fn with_tick_interval(mut self, interval: Duration) -> Self {
        self.tick_interval = interval.max(Duration::from_millis(1));
        self
    }

    /// Enable periodic LAN beacon advertising while the runner is active.
    pub fn with_beacon(mut self, announcement: BeaconAnnouncement) -> Self {
        self.beacon = Some(announcement);
        self
    }
}

/// Live or final status snapshot of a [`TransportRunner`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TransportStatus {
    pub state: TransportState,
    pub role: PeerRole,
    pub local_addr: SocketAddr,
    pub peer_addr: Option<SocketAddr>,
    pub latency_ms: u32,
    pub peer_idle_timeout_ms: u64,
    pub mtu: usize,
    pub bandwidth_overhead_percent: u32,
    pub fec_rows: usize,
    pub fec_cols: usize,
    pub late_drop: bool,
    pub retransmit_after_ms: u64,
    pub handshake_timeout_ms: u64,
    pub send_window_packets: usize,
    pub encrypted: bool,
    pub datagrams_sent: u64,
    pub datagrams_received: u64,
    pub bytes_sent: u64,
    pub bytes_received: u64,
    pub discarded_datagrams: u64,
    pub messages_sent: u64,
    pub messages_received: u64,
    pub retransmissions: u64,
    pub loss_reports: u64,
    pub loss_repairs: u64,
    pub acknowledgements: u64,
    pub expired_ranges: u64,
    pub beacons_sent: u64,
    pub peer_idle: bool,
    pub uptime_ms: u64,
}

struct RunnerShared {
    status: Mutex<TransportStatus>,
    establishing_keys: AtomicBool,
    state_changed: Condvar,
}

struct OutgoingItem {
    payload: Vec<u8>,
    reply: Option<mpsc::SyncSender<R<usize>>>,
}

/// Owned real-timer UDP socket runner that drives [`Link`] on a background thread:
/// completes Caller/Listener/Rendezvous handshake and optional passphrase proof,
/// sends outgoing messages as datagrams, feeds incoming datagrams into `on_datagram`,
/// ticks `poll` and `expire` on a real timer, optionally advertises a LAN discovery
/// beacon, and closes cleanly with a `Shutdown` control packet on `stop()`.
pub struct TransportRunner {
    local_addr: SocketAddr,
    shared: Arc<RunnerShared>,
    stop: Arc<AtomicBool>,
    out_tx: mpsc::Sender<OutgoingItem>,
    in_rx: Mutex<mpsc::Receiver<ReassembledMessage>>,
    beacon: Option<BeaconAdvertiser>,
    handle: Option<JoinHandle<()>>,
}

impl TransportRunner {
    /// Bind the UDP socket and start the background runner thread.
    pub fn start(runner_config: TransportRunnerConfig) -> R<Self> {
        if matches!(runner_config.role, PeerRole::Caller | PeerRole::Rendezvous)
            && runner_config.peer.is_none()
        {
            return Err("peer address is required for caller and rendezvous roles".into());
        }
        let mut random = [0u8; 8];
        getrandom::fill(&mut random).map_err(|error| format!("generate link identity: {error}"))?;
        let socket_id = u32::from_be_bytes([random[0], random[1], random[2], random[3]]);
        let cookie = u32::from_be_bytes([random[4], random[5], random[6], random[7]]);
        let mut options = SocketOptions::new(runner_config.role, runner_config.bind, socket_id, cookie);
        if let Some(peer) = runner_config.peer {
            options = options.with_peer(peer);
        }
        let encrypted_initially = runner_config.key.is_some();
        if let Some(key) = runner_config.key.clone() {
            options = options.with_key(key);
        }
        let mut socket_link = if runner_config.role == PeerRole::Caller {
            SocketLink::connect(options, runner_config.config.clone())?
        } else {
            SocketLink::bind(options, runner_config.config.clone())?
        };
        let local_addr = socket_link.local_addr()?;

        let beacon = match runner_config.beacon {
            Some(mut announcement) => {
                if announcement.beacon.port == 0 {
                    announcement.beacon.port = local_addr.port();
                }
                Some(BeaconAdvertiser::start(announcement)?)
            }
            None => None,
        };
        let beacon_sent = beacon.as_ref().map(|advertiser| Arc::clone(&advertiser.sent));

        let initial_status = TransportStatus {
            state: TransportState::Starting,
            role: runner_config.role,
            local_addr,
            peer_addr: socket_link.peer_addr(),
            latency_ms: runner_config.config.latency_ms,
            peer_idle_timeout_ms: runner_config.config.peer_idle_timeout_ms,
            mtu: runner_config.config.mtu,
            bandwidth_overhead_percent: runner_config.config.bandwidth_overhead_percent,
            fec_rows: runner_config.config.fec.rows,
            fec_cols: runner_config.config.fec.cols,
            late_drop: runner_config.config.late_drop,
            retransmit_after_ms: runner_config.config.retransmit_after_ms,
            handshake_timeout_ms: runner_config.config.handshake_timeout_ms,
            send_window_packets: runner_config.config.send_window_packets,
            encrypted: encrypted_initially,
            datagrams_sent: 0,
            datagrams_received: 0,
            bytes_sent: 0,
            bytes_received: 0,
            discarded_datagrams: 0,
            messages_sent: 0,
            messages_received: 0,
            retransmissions: 0,
            loss_reports: 0,
            loss_repairs: 0,
            acknowledgements: 0,
            expired_ranges: 0,
            beacons_sent: 0,
            peer_idle: false,
            uptime_ms: 0,
        };
        let shared = Arc::new(RunnerShared {
            status: Mutex::new(initial_status),
            establishing_keys: AtomicBool::new(false),
            state_changed: Condvar::new(),
        });
        let stop = Arc::new(AtomicBool::new(false));
        let (out_tx, out_rx) = mpsc::channel::<OutgoingItem>();
        let (in_tx, in_rx) = mpsc::channel::<ReassembledMessage>();

        let thread_shared = Arc::clone(&shared);
        let thread_stop = Arc::clone(&stop);
        let passphrase = runner_config.passphrase;
        let handshake_timeout = runner_config.handshake_timeout;
        let tick_interval = runner_config.tick_interval.max(Duration::from_millis(1));
        let started = Instant::now();

        let handle = thread::Builder::new()
            .name("transport-srt-runner".into())
            .spawn(move || {
                let mut messages_sent = 0u64;
                let mut messages_received = 0u64;
                let mut expired_ranges = 0u64;

                let sync_status = |link: &SocketLink,
                                   state: TransportState,
                                   encrypted: bool,
                                   msgs_sent: u64,
                                   msgs_recv: u64,
                                   expired: u64| {
                    let mut guard = thread_shared
                        .status
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    guard.state = state;
                    guard.peer_addr = link.peer_addr();
                    guard.encrypted = encrypted;
                    guard.datagrams_sent = link.datagrams_sent();
                    guard.datagrams_received = link.datagrams_received();
                    guard.bytes_sent = link.bytes_sent();
                    guard.bytes_received = link.bytes_received();
                    guard.discarded_datagrams = link.discarded_datagrams();
                    guard.messages_sent = msgs_sent;
                    guard.messages_received = msgs_recv;
                    guard.retransmissions = link.link().retransmissions();
                    guard.loss_reports = link.link().loss_reports();
                    guard.loss_repairs = link.link().loss_repairs();
                    guard.acknowledgements = link.link().acknowledgements();
                    guard.expired_ranges = expired;
                    guard.beacons_sent = beacon_sent
                        .as_ref()
                        .map_or(0, |counter| counter.load(Ordering::Relaxed));
                    guard.peer_idle = link.peer_is_idle();
                    guard.uptime_ms = started.elapsed().as_millis() as u64;
                    thread_shared.state_changed.notify_all();
                };

                let mut encrypted = encrypted_initially;
                sync_status(
                    &socket_link,
                    TransportState::Handshaking,
                    encrypted,
                    messages_sent,
                    messages_received,
                    expired_ranges,
                );

                if let Err(reason) =
                    socket_link.handshake_until_stopped(handshake_timeout, &thread_stop)
                {
                    let final_state = if thread_stop.load(Ordering::Acquire) {
                        TransportState::Stopped
                    } else {
                        TransportState::Failed(reason)
                    };
                    sync_status(
                        &socket_link,
                        final_state,
                        encrypted,
                        messages_sent,
                        messages_received,
                        expired_ranges,
                    );
                    return;
                }
                sync_status(
                    &socket_link,
                    TransportState::Handshaking,
                    encrypted,
                    messages_sent,
                    messages_received,
                    expired_ranges,
                );

                if let Some(secret) = passphrase.as_deref().filter(|s| !s.is_empty()) {
                    if !encrypted {
                        let enc_cfg = match socket_link.verify_passphrase_until_stopped(
                            secret,
                            handshake_timeout,
                            &thread_stop,
                        ) {
                            Ok(cfg) => cfg,
                            Err(reason) => {
                                let final_state = if thread_stop.load(Ordering::Acquire) {
                                    TransportState::Stopped
                                } else {
                                    TransportState::Failed(reason)
                                };
                                sync_status(
                                    &socket_link,
                                    final_state,
                                    encrypted,
                                    messages_sent,
                                    messages_received,
                                    expired_ranges,
                                );
                                return;
                            }
                        };
                        if thread_stop.load(Ordering::Acquire) {
                            sync_status(
                                &socket_link,
                                TransportState::Stopped,
                                encrypted,
                                messages_sent,
                                messages_received,
                                expired_ranges,
                            );
                            return;
                        }
                        thread_shared.establishing_keys.store(true, Ordering::Release);
                        sync_status(
                            &socket_link,
                            TransportState::Handshaking,
                            encrypted,
                            messages_sent,
                            messages_received,
                            expired_ranges,
                        );
                        let key_result = KeyMaterial::establish(&enc_cfg);
                        thread_shared.establishing_keys.store(false, Ordering::Release);
                        match key_result {
                            Ok(material) => {
                                socket_link.link.key = Some(material);
                                encrypted = true;
                            }
                            Err(reason) => {
                                sync_status(
                                    &socket_link,
                                    TransportState::Failed(reason),
                                    encrypted,
                                    messages_sent,
                                    messages_received,
                                    expired_ranges,
                                );
                                return;
                            }
                        }
                    }
                }

                sync_status(
                    &socket_link,
                    TransportState::Connected,
                    encrypted,
                    messages_sent,
                    messages_received,
                    expired_ranges,
                );

                let mut deferred: VecDeque<OutgoingItem> = VecDeque::new();
                while !thread_stop.load(Ordering::Acquire) {
                    while let Ok(item) = out_rx.try_recv() {
                        deferred.push_back(item);
                    }
                    while let Some(item) = deferred.pop_front() {
                        match socket_link.send_message(&item.payload) {
                            Ok(count) => {
                                messages_sent += 1;
                                if let Some(reply) = item.reply {
                                    let _ = reply.send(Ok(count));
                                }
                            }
                            Err(reason) if reason.contains("send window is full") => {
                                deferred.push_front(item);
                                break;
                            }
                            Err(reason) => {
                                if let Some(reply) = item.reply {
                                    let _ = reply.send(Err(reason.clone()));
                                }
                                sync_status(
                                    &socket_link,
                                    TransportState::Failed(reason),
                                    encrypted,
                                    messages_sent,
                                    messages_received,
                                    expired_ranges,
                                );
                                return;
                            }
                        }
                    }

                    match socket_link.step(tick_interval) {
                        Ok((incoming, expired, peer_shutdown)) => {
                            expired_ranges += expired.len() as u64;
                            for message in incoming {
                                messages_received += 1;
                                let _ = in_tx.send(message);
                            }
                            if peer_shutdown {
                                while let Some(item) = deferred.pop_front() {
                                    if let Some(reply) = item.reply {
                                        let _ = reply.send(Err("peer closed the transport link".into()));
                                    }
                                }
                                sync_status(
                                    &socket_link,
                                    TransportState::Stopped,
                                    encrypted,
                                    messages_sent,
                                    messages_received,
                                    expired_ranges,
                                );
                                return;
                            }
                            sync_status(
                                &socket_link,
                                TransportState::Connected,
                                encrypted,
                                messages_sent,
                                messages_received,
                                expired_ranges,
                            );
                        }
                        Err(reason) => {
                            let final_state = if thread_stop.load(Ordering::Acquire) {
                                TransportState::Stopped
                            } else {
                                TransportState::Failed(reason.clone())
                            };
                            while let Some(item) = deferred.pop_front() {
                                if let Some(reply) = item.reply {
                                    let _ = reply.send(Err(reason.clone()));
                                }
                            }
                            sync_status(
                                &socket_link,
                                final_state,
                                encrypted,
                                messages_sent,
                                messages_received,
                                expired_ranges,
                            );
                            return;
                        }
                    }
                }

                // Drain any messages queued just before stop() and send Shutdown cleanly.
                while let Ok(item) = out_rx.try_recv() {
                    deferred.push_back(item);
                }
                while let Some(item) = deferred.pop_front() {
                    match socket_link.send_message(&item.payload) {
                        Ok(count) => {
                            messages_sent += 1;
                            if let Some(reply) = item.reply {
                                let _ = reply.send(Ok(count));
                            }
                        }
                        Err(reason) => {
                            if let Some(reply) = item.reply {
                                let _ = reply.send(Err(reason));
                            }
                            break;
                        }
                    }
                }
                let _ = socket_link.flush();
                let _ = socket_link.send_shutdown();
                sync_status(
                    &socket_link,
                    TransportState::Stopped,
                    encrypted,
                    messages_sent,
                    messages_received,
                    expired_ranges,
                );
            })
            .map_err(|error| format!("start transport runner thread: {error}"))?;

        Ok(Self {
            local_addr,
            shared,
            stop,
            out_tx,
            in_rx: Mutex::new(in_rx),
            beacon,
            handle: Some(handle),
        })
    }

    /// The bound local socket address.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Block until the runner connects, fails, stops, or `timeout` elapses.
    pub fn wait_connected(&self, timeout: Duration) -> R<TransportStatus> {
        let deadline = Instant::now() + timeout;
        let mut guard = self
            .shared
            .status
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            match &guard.state {
                TransportState::Connected => return Ok(guard.clone()),
                TransportState::Failed(reason) => return Err(reason.clone()),
                TransportState::Stopped => return Err("transport stopped before connecting".into()),
                _ => {}
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                if self.shared.establishing_keys.load(Ordering::Acquire) {
                    let (next, _) = self
                        .shared
                        .state_changed
                        .wait_timeout(guard, Duration::from_millis(50))
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    guard = next;
                    continue;
                }
                return Err("timed out waiting for transport handshake".into());
            }
            let (next, _) = self
                .shared
                .state_changed
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = next;
        }
    }

    /// Queue an application message to be fragmented and transmitted over the UDP link.
    pub fn send(&self, payload: Vec<u8>) -> R<()> {
        let status = self.status();
        if let TransportState::Failed(reason) = status.state {
            return Err(reason);
        }
        if matches!(status.state, TransportState::Stopping | TransportState::Stopped) {
            return Err("transport runner is stopped".into());
        }
        self.out_tx
            .send(OutgoingItem {
                payload,
                reply: None,
            })
            .map_err(|_| "transport runner channel is closed".to_string())
    }

    /// Transmit an application message over the UDP link and wait up to `timeout`
    /// for the runner to emit its datagrams, returning the datagram count sent.
    pub fn send_sync(&self, payload: Vec<u8>, timeout: Duration) -> R<usize> {
        let status = self.status();
        if let TransportState::Failed(reason) = status.state {
            return Err(reason);
        }
        if matches!(status.state, TransportState::Stopping | TransportState::Stopped) {
            return Err("transport runner is stopped".into());
        }
        let (tx, rx) = mpsc::sync_channel(1);
        self.out_tx
            .send(OutgoingItem {
                payload,
                reply: Some(tx),
            })
            .map_err(|_| "transport runner channel is closed".to_string())?;
        match rx.recv_timeout(timeout) {
            Ok(result) => result,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                Err("timed out waiting for transport runner to transmit payload".into())
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let final_status = self.status();
                Err(final_status
                    .state
                    .error()
                    .unwrap_or("transport runner stopped before transmitting payload")
                    .to_owned())
            }
        }
    }

    /// Receive the next reassembled message, waiting up to `timeout`.
    pub fn recv_timeout(&self, timeout: Duration) -> Option<ReassembledMessage> {
        let guard = self
            .in_rx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.recv_timeout(timeout).ok()
    }

    /// Non-blocking check for the next reassembled message.
    pub fn try_recv(&self) -> Option<ReassembledMessage> {
        let guard = self
            .in_rx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.try_recv().ok()
    }

    /// Snapshot the current state and metrics of the runner.
    pub fn status(&self) -> TransportStatus {
        let mut status = self
            .shared
            .status
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        if let Some(advertiser) = &self.beacon {
            status.beacons_sent = advertiser.sent_count();
        }
        status
    }

    /// Whether the background runner thread is still active.
    pub fn is_running(&self) -> bool {
        self.handle
            .as_ref()
            .is_some_and(|handle| !handle.is_finished())
    }

    /// Stop the runner cleanly, send a Shutdown packet to the peer, join the
    /// background thread, and return the final status snapshot.
    pub fn stop(&mut self) -> TransportStatus {
        if let Some(mut beacon) = self.beacon.take() {
            beacon.stop();
        }
        {
            let mut guard = self
                .shared
                .status
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if matches!(
                guard.state,
                TransportState::Starting | TransportState::Handshaking | TransportState::Connected
            ) {
                guard.state = TransportState::Stopping;
            }
            self.shared.state_changed.notify_all();
        }
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        self.status()
    }
}

impl Drop for TransportRunner {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

