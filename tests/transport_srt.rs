//! Proofs for the low-latency transport: the framing, the handshake, the
//! reliability machinery, the correction, the keys and the frame path.
//!
//! The proofs here read the module directly, so the module is proved on its
//! own and not only through the program that will use it.

#[path = "../src/stream.rs"]
mod stream;
#[path = "../src/transport_srt.rs"]
mod transport_srt;

use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use transport_srt::*;

#[test]
fn file_stream_delivers_complete_ordered_bytes() {
    use serde_json::json;
    let socket = UdpSocket::bind("127.0.0.1:0").expect("reserve address");
    let address = socket.local_addr().expect("address");
    drop(socket);
    let base = std::env::temp_dir();
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let source = base.join(format!("stream-source-{nonce}"));
    let output = base.join(format!("stream-output-{nonce}"));
    let contents: Vec<u8> = (0..100_000).map(|n| (n % 251) as u8).collect();
    std::fs::write(&source, &contents).expect("source");
    let destination = output.clone();
    let listener = thread::spawn(move || {
        stream::operation(
            &json!({"action":"listen", "role":"listener", "bind":address.to_string(), "output":destination, "timeout_ms":15000}),
        )
    });
    thread::sleep(Duration::from_millis(30));
    let sent = stream::operation(
        &json!({"action":"send", "role":"caller", "peer":address.to_string(), "source":source, "timeout_ms":15000}),
    );
    let received = listener.join().expect("listener thread");
    assert!(
        sent.is_ok() && received.is_ok(),
        "send={sent:?}, receive={received:?}"
    );
    let sent = sent.expect("send");
    let received = received.expect("receive");
    assert_eq!(sent["bytes"], contents.len());
    assert_eq!(received["bytes"], contents.len());
    assert!(sent["packet_count"].as_u64().unwrap() > 1);
    assert_eq!(std::fs::read(&output).expect("output"), contents);
    std::fs::remove_file(source).expect("clean source");
    std::fs::remove_file(output).expect("clean output");
}

/// Read a number out of its written form.
fn hex(text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut index = 0;
    while index + 1 < bytes.len() {
        let high = (bytes[index] as char)
            .to_digit(16)
            .expect("a written number");
        let low = (bytes[index + 1] as char)
            .to_digit(16)
            .expect("a written number");
        out.push(((high << 4) | low) as u8);
        index += 2;
    }
    out
}

/// A packet the receiver has taken in.
fn received(
    sequence: u32,
    message_number: u32,
    position: FragmentPosition,
    payload: Vec<u8>,
    arrived_at_us: u64,
) -> ReceivedPacket {
    ReceivedPacket {
        sequence,
        message_number,
        position,
        timestamp_us: sequence,
        arrived_at_us,
        payload,
    }
}

// ---------------------------------------------------------------------------
// The framing
// ---------------------------------------------------------------------------

#[test]
fn a_data_packet_survives_the_round_trip() {
    let packet = DataPacket {
        sequence: 0x1234_5678,
        position: FragmentPosition::Middle,
        in_order: false,
        encrypted: true,
        retransmission: 5,
        message_number: 0x00FF_FFFF,
        timestamp_us: 987_654_321,
        destination_id: 0xDEAD_BEEF,
        payload: vec![1, 2, 3, 4, 5],
    };
    let bytes = packet.encode();
    assert_eq!(bytes.len(), HEADER_LEN + 5);
    assert_eq!(DataPacket::decode(&bytes).expect("the packet"), packet);
}

#[test]
fn every_position_of_a_message_survives_the_round_trip() {
    for position in [
        FragmentPosition::Only,
        FragmentPosition::First,
        FragmentPosition::Middle,
        FragmentPosition::Last,
    ] {
        let mut packet = DataPacket::new(7, 9, 1_000, position, vec![7, 7]);
        packet.in_order = true;
        let bytes = packet.encode();
        assert_eq!(DataPacket::decode(&bytes).expect("the packet"), packet);
        assert_eq!(
            DataPacket::decode(&bytes).expect("the packet").position,
            position
        );
    }
}

#[test]
fn every_kind_of_control_message_survives_the_round_trip() {
    let kinds = [
        ControlType::Handshake,
        ControlType::Keepalive,
        ControlType::Ack,
        ControlType::Nak,
        ControlType::CongestionWarning,
        ControlType::Shutdown,
        ControlType::AckAck,
        ControlType::DropReq,
        ControlType::PeerError,
        ControlType::Fec,
        ControlType::Extension(0x4242),
    ];
    for control_type in kinds {
        let packet = ControlPacket {
            control_type,
            info: 0x1234,
            timestamp_us: 42,
            destination_id: 7,
            additional: 9,
            payload: vec![1, 2, 3],
        };
        let bytes = packet.encode();
        assert_eq!(ControlPacket::decode(&bytes).expect("the packet"), packet);
        assert_eq!(
            Packet::decode(&bytes).expect("the packet"),
            Packet::Control(packet)
        );
        assert_eq!(ControlType::from_code(control_type.code()), control_type);
    }
}

#[test]
fn a_packet_that_is_too_short_is_refused() {
    let short = vec![0u8; HEADER_LEN - 1];
    assert!(Packet::decode(&short).is_err());
    assert!(DataPacket::decode(&short).is_err());
    assert!(ControlPacket::decode(&short).is_err());
}

#[test]
fn a_data_packet_is_not_read_as_a_control_packet_and_the_other_way_about() {
    let data = DataPacket::new(3, 4, 5, FragmentPosition::Only, vec![1]).encode();
    assert!(ControlPacket::decode(&data).is_err());
    let control = ControlPacket::new(ControlType::Keepalive, 1, 2).encode();
    assert!(DataPacket::decode(&control).is_err());
}

#[test]
fn the_acknowledgement_survives_the_round_trip() {
    let info = AckInfo {
        ack_sequence: 4_294_967_295,
        round_trip_us: 12_345,
        round_trip_variance_us: 678,
        available_buffer_bytes: 1_048_576,
        packets_receiving_rate: 1_200,
        estimated_link_capacity: 2_400,
        receiving_rate: 3_600,
    };
    let bytes = info.encode();
    assert_eq!(bytes.len(), 28);
    assert_eq!(AckInfo::decode(&bytes).expect("the acknowledgement"), info);
}

#[test]
fn the_runs_of_lost_packets_survive_the_round_trip() {
    let runs = vec![SequenceRange::new(1, 4), SequenceRange::single(9)];
    let bytes = encode_ranges(&runs);
    assert_eq!(bytes.len(), 16);
    assert_eq!(decode_ranges(&bytes).expect("the loss report"), runs);
    // The runs that touch are put into one run.
    let joined = normalize_ranges(&[
        SequenceRange::new(1, 4),
        SequenceRange::new(5, 8),
        SequenceRange::single(20),
    ]);
    assert_eq!(
        joined,
        vec![SequenceRange::new(1, 8), SequenceRange::single(20)]
    );
    // A loss report that does not hold whole runs is refused.
    assert!(decode_ranges(&[0u8; 9]).is_err());
}

// ---------------------------------------------------------------------------
// The handshake
// ---------------------------------------------------------------------------

#[test]
fn the_caller_and_the_listener_meet() {
    let mut caller =
        HandshakeMachine::new(PeerRole::Caller, 11, 0xAAAA, 1_400, 4_096, 0, 5_000_000);
    let mut listener =
        HandshakeMachine::new(PeerRole::Listener, 22, 0xBBBB, 1_400, 4_096, 0, 5_000_000);

    // The caller opens the link.
    let HandshakeAction::Send(opening) = caller.start(0) else {
        panic!("the caller must open the link");
    };
    assert_eq!(opening.control_type, ControlType::Handshake);

    // The listener answers the opening question.
    let HandshakeAction::Send(answer) = listener.on_packet(&opening, 10) else {
        panic!("the listener must answer the opening question");
    };
    assert_eq!(listener.peer_cookie(), Some(0xAAAA));

    // The caller confirms the cookie the listener holds.
    let HandshakeAction::Send(conclusion) = caller.on_packet(&answer, 20) else {
        panic!("the caller must confirm the cookie");
    };
    assert_eq!(caller.peer_cookie(), Some(0xBBBB));

    // The listener sees its own cookie come back and opens the link.
    let HandshakeAction::Connected { peer, reply } = listener.on_packet(&conclusion, 30) else {
        panic!("the listener must open the link");
    };
    assert_eq!(peer.socket_id, 11);
    assert_eq!(peer.mtu, 1_400);
    assert_eq!(peer.flow_window, 4_096);
    let reply = reply.expect("the listener must answer the conclusion");
    assert_eq!(reply.control_type, ControlType::Handshake);

    // The caller sees its own cookie come back and opens the link.
    let HandshakeAction::Connected { peer, .. } = caller.on_packet(&reply, 40) else {
        panic!("the caller must open the link");
    };
    assert_eq!(peer.socket_id, 22);
    assert_eq!(*caller.state(), HandshakeState::Connected);
    assert_eq!(*listener.state(), HandshakeState::Connected);
}

#[test]
fn two_machines_that_open_the_link_at_once_meet() {
    let mut first =
        HandshakeMachine::new(PeerRole::Rendezvous, 1, 0x1111, 1_200, 2_048, 0, 5_000_000);
    let mut second =
        HandshakeMachine::new(PeerRole::Rendezvous, 2, 0x2222, 1_200, 2_048, 0, 5_000_000);

    let HandshakeAction::Send(first_opening) = first.start(0) else {
        panic!("the first machine must open the link");
    };
    let HandshakeAction::Send(second_opening) = second.start(0) else {
        panic!("the second machine must open the link");
    };

    let HandshakeAction::Send(first_answer) = second.on_packet(&first_opening, 10) else {
        panic!("the second machine must answer the opening question");
    };
    let HandshakeAction::Send(second_answer) = first.on_packet(&second_opening, 10) else {
        panic!("the first machine must answer the opening question");
    };

    let HandshakeAction::Send(first_conclusion) = first.on_packet(&first_answer, 20) else {
        panic!("the first machine must confirm the cookie");
    };
    let HandshakeAction::Send(second_conclusion) = second.on_packet(&second_answer, 20) else {
        panic!("the second machine must confirm the cookie");
    };

    let HandshakeAction::Connected { reply: _, .. } = first.on_packet(&second_conclusion, 30)
    else {
        panic!("the first machine must open the link");
    };
    let HandshakeAction::Connected { reply: _, .. } = second.on_packet(&first_conclusion, 30)
    else {
        panic!("the second machine must open the link");
    };
    assert_eq!(*first.state(), HandshakeState::Connected);
    assert_eq!(*second.state(), HandshakeState::Connected);
}

#[test]
fn a_machine_that_hears_nothing_gives_up() {
    let mut caller = HandshakeMachine::new(PeerRole::Caller, 11, 0xAAAA, 1_400, 4_096, 0, 1_000);
    let _ = caller.start(0);
    assert!(matches!(caller.on_timer(500), HandshakeAction::Wait));
    let HandshakeAction::Failed(reason) = caller.on_timer(2_000) else {
        panic!("the machine must give up when the peer stays silent");
    };
    assert!(reason.contains("handshake"));
    assert!(matches!(*caller.state(), HandshakeState::Failed(_)));
}

#[test]
fn the_handshake_message_survives_the_round_trip() {
    let mut message = HandshakeMessage::new(
        HandshakePhase::ConclusionRequest,
        77,
        0xDEAD_BEEF,
        1_400,
        8_192,
        123,
    );
    message.encryption = 2;
    message.extensions = 5;
    message.peer_address = [9u8; 16];
    let bytes = message.encode();
    assert_eq!(bytes.len(), HANDSHAKE_BODY_LEN);
    let read = HandshakeMessage::decode(&bytes).expect("the handshake message");
    assert_eq!(read, message);
    assert_eq!(read.phase, HandshakePhase::ConclusionRequest);
    assert_eq!(read.revision, HANDSHAKE_REVISION);
}

// ---------------------------------------------------------------------------
// The reliability machinery
// ---------------------------------------------------------------------------

#[test]
fn a_message_that_was_split_is_put_back_together() {
    let mut buffer = ReceiveBuffer::new(64).expect("the buffer");
    assert_eq!(
        buffer.insert(received(0, 1, FragmentPosition::First, vec![1, 2], 0), 0),
        Arrival::Accepted
    );
    assert_eq!(
        buffer.insert(received(1, 1, FragmentPosition::Middle, vec![3, 4], 0), 0),
        Arrival::Accepted
    );
    // The last piece is still missing, so nothing is handed over yet.
    assert!(buffer.ready_messages().is_empty());
    assert_eq!(
        buffer.insert(received(2, 1, FragmentPosition::Last, vec![5, 6], 0), 0),
        Arrival::Accepted
    );
    let messages = buffer.ready_messages();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].payload, vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(messages[0].message_number, 1);
    assert_eq!(buffer.base_sequence(), 3);
}

#[test]
fn a_packet_that_arrives_twice_is_taken_in_once() {
    let mut buffer = ReceiveBuffer::new(64).expect("the buffer");
    let packet = received(0, 1, FragmentPosition::Only, vec![1], 0);
    assert_eq!(buffer.insert(packet.clone(), 0), Arrival::Accepted);
    assert_eq!(buffer.insert(packet, 0), Arrival::Duplicate);
    assert_eq!(buffer.ready_messages().len(), 1);
}

#[test]
fn live_transition_frames_behind_two_lost_messages_survive_in_order() {
    let matrix = FecMatrix::new(2, 2).unwrap();
    let settings = TransportConfig::new(120, 10_000, 1_400, 0, matrix, 256).unwrap();
    let mut sender = Link::new(settings.clone(), None, 0).unwrap();
    let mut receiver = Link::new(settings.clone(), None, 0).unwrap();
    for number in 0u8..5 {
        let encoded = sender.send_message(&[number], 1_000).unwrap();
        if number != 0 && number != 2 {
            receiver.on_datagram(&encoded[0], 1_000).unwrap();
        }
    }
    assert!(receiver.drain_live(120_999).is_empty());
    let pictures = receiver.drain_live(121_000);
    assert_eq!(
        pictures.iter().map(|p| p.payload[0]).collect::<Vec<_>>(),
        [1, 3, 4]
    );
    assert_eq!(receiver.receiver().base_sequence(), 5);
    assert_eq!(receiver.receiver().dropped_packets(), 2);
    assert!(receiver.drain_live(122_000).is_empty());

    let mut reliable = settings;
    reliable.late_drop = false;
    let mut receiver = Link::new(reliable.clone(), None, 0).unwrap();
    let mut sender = Link::new(reliable, None, 0).unwrap();
    let first = sender.send_message(&[0], 0).unwrap();
    let next = sender.send_message(&[1], 0).unwrap();
    receiver.on_datagram(&next[0], 1).unwrap();
    assert!(receiver.drain_live(1_000_000).is_empty());
    receiver.on_datagram(&first[0], 1_000_001).unwrap();
    assert_eq!(receiver.receiver().base_sequence(), 2);
    assert_eq!(receiver.receiver().dropped_packets(), 0);
}

#[test]
fn a_late_packet_is_dropped_and_the_feed_moves_on() {
    let mut buffer = ReceiveBuffer::new(64).expect("the buffer");
    // The first piece of a message never arrives.
    let first = received(0, 7, FragmentPosition::First, vec![1, 2, 3], 0);
    let middle = received(1, 7, FragmentPosition::Middle, vec![4, 5, 6], 0);
    let last = received(2, 7, FragmentPosition::Last, vec![7, 8, 9], 0);
    assert_eq!(buffer.insert(middle, 1_000), Arrival::Accepted);
    assert_eq!(buffer.insert(last, 1_000), Arrival::Accepted);
    assert_eq!(buffer.base_sequence(), 0);
    assert!(buffer.has_gap());

    // The wait for the missing piece passes the latency of the link.
    let dropped = buffer.expire(1_000 + 200_000, 100_000);
    assert_eq!(dropped, vec![SequenceRange::new(0, 2)]);
    assert_eq!(buffer.base_sequence(), 3);
    assert_eq!(buffer.dropped_messages(), 1);
    assert!(buffer.dropped_packets() >= 3);

    // The piece that arrives now is too late and is dropped.
    assert_eq!(buffer.insert(first, 200_000), Arrival::Late);
    assert!(buffer.ready_messages().is_empty());
}

#[test]
fn the_send_window_holds_the_packets_until_the_peer_acknowledges_them() {
    let mut window = SendBuffer::new(4, 1_000).expect("the window");
    assert_eq!(
        window
            .push(1, FragmentPosition::Only, vec![1], 0)
            .expect("the packet"),
        0
    );
    assert_eq!(
        window
            .push(1, FragmentPosition::Only, vec![2], 0)
            .expect("the packet"),
        1
    );
    assert_eq!(window.len(), 2);
    assert_eq!(window.room(), 2);
    // The window refuses a packet that would pass its size.
    assert!(window.push(1, FragmentPosition::Only, vec![3], 0).is_ok());
    assert!(window.push(1, FragmentPosition::Only, vec![4], 0).is_ok());
    assert!(window.push(1, FragmentPosition::Only, vec![5], 0).is_err());

    // The peer acknowledges the first packet; it leaves the window.
    assert_eq!(window.acknowledge(0), 1);
    assert_eq!(window.len(), 3);
    assert_eq!(window.base_sequence(), 1);

    // The packet that waited long enough is sent again.
    let due = window.due_for_retransmission(2_000);
    assert_eq!(due.len(), 3);
    assert!(due.iter().all(|packet| packet.sends == 2));
}

#[test]
fn the_loss_report_names_the_packets_that_are_to_be_sent_again() {
    let mut window = SendBuffer::new(8, 1_000_000).expect("the window");
    for index in 0..5 {
        window
            .push(index, FragmentPosition::Only, vec![index as u8], 0)
            .expect("the packet");
    }
    let lost = window.mark_lost(&[SequenceRange::new(1, 3)], 10);
    assert_eq!(lost.len(), 3);
    assert!(lost
        .iter()
        .all(|packet| packet.sequence >= 1 && packet.sequence <= 3));
    let again = window.take_lost();
    assert_eq!(again.len(), 3);
    assert!(window.take_lost().is_empty());
}

/// A network that loses packets and hands them back out of order.
///
/// Each direction has a queue of its own, so a datagram one end sends goes
/// to the other end and never back to the end that sent it.
struct WobblyLink {
    state: u64,
    loss_percent: u32,
    to_receiver: Vec<(u64, Vec<u8>)>,
    to_sender: Vec<(u64, Vec<u8>)>,
    lost: usize,
    lost_feed: usize,
    lost_control: usize,
    sent: usize,
}

impl WobblyLink {
    fn new(seed: u64, loss_percent: u32) -> Self {
        Self {
            state: seed | 1,
            loss_percent,
            to_receiver: Vec::new(),
            to_sender: Vec::new(),
            lost: 0,
            lost_feed: 0,
            lost_control: 0,
            sent: 0,
        }
    }

    /// The next number of the run. The seed is fixed, so the run is the same
    /// every time and a failure can be looked at again.
    fn next(&mut self) -> u64 {
        let mut value = self.state;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.state = value;
        value
    }

    /// Hand a datagram to the network on its way to the receiver.
    fn send_to_receiver(&mut self, bytes: Vec<u8>, now: u64) {
        self.send(bytes, now, true);
    }

    /// Hand a datagram to the network on its way to the sender.
    fn send_to_sender(&mut self, bytes: Vec<u8>, now: u64) {
        self.send(bytes, now, false);
    }

    /// Hand a datagram to the network.
    fn send(&mut self, bytes: Vec<u8>, now: u64, toward_receiver: bool) {
        self.sent += 1;
        let roll = (self.next() % 100) as u32;
        if roll < self.loss_percent {
            self.lost += 1;
            // The top bit of the first word of the header tells a control
            // packet from a packet of the feed.
            if bytes.first().is_some_and(|first| first & 0x80 != 0) {
                self.lost_control += 1;
            } else {
                self.lost_feed += 1;
            }
            return;
        }
        // The travel time of every packet differs, so the packets come back
        // in an order that is not the order they were sent in.
        let travel = self.next() % 2_000;
        let time = now + travel + 1;
        if toward_receiver {
            self.to_receiver.push((time, bytes));
        } else {
            self.to_sender.push((time, bytes));
        }
    }

    /// The datagrams that have reached the receiver by now.
    fn deliver_to_receiver(&mut self, now: u64) -> Vec<Vec<u8>> {
        take_arrived(&mut self.to_receiver, now)
    }

    /// The datagrams that have reached the sender by now.
    fn deliver_to_sender(&mut self, now: u64) -> Vec<Vec<u8>> {
        take_arrived(&mut self.to_sender, now)
    }
}

/// The datagrams of a queue that have arrived by now.
fn take_arrived(queue: &mut Vec<(u64, Vec<u8>)>, now: u64) -> Vec<Vec<u8>> {
    let mut ready: Vec<(u64, Vec<u8>)> = queue
        .iter()
        .filter(|(time, _)| *time <= now)
        .cloned()
        .collect();
    queue.retain(|(time, _)| *time > now);
    ready.sort_by_key(|(time, _)| *time);
    ready.into_iter().map(|(_, bytes)| bytes).collect()
}

#[test]
fn the_packets_that_the_network_lost_are_asked_for_again() {
    let matrix = FecMatrix::new(4, 4).expect("the matrix");
    let mut config =
        TransportConfig::new(120, 10_000, 1_400, 25, matrix, 4_096).expect("the settings");
    // The timer that sends a packet again on its own waits far longer than
    // the loss report does, so the report is what brings a lost packet back.
    config.retransmit_after_ms = 250;
    let mut sender = Link::new(config.clone(), None, 0).expect("the sender");
    let mut receiver = Link::new(config.clone(), None, 0).expect("the receiver");
    let mut network = WobblyLink::new(0x5EED_1234_ABCD_9876, 10);

    let mut sent: Vec<Vec<u8>> = Vec::new();
    let mut packets_sent = 0usize;
    for index in 0..40u32 {
        let payload: Vec<u8> = (0..3_000u32)
            .map(|offset| ((index * 7 + offset) % 251) as u8)
            .collect();
        sent.push(payload.clone());
        for datagram in sender.send_message(&payload, 0).expect("the message") {
            packets_sent += 1;
            network.send_to_receiver(datagram, 0);
        }
    }
    assert!(
        network.lost_feed > 0,
        "the network must have lost packets of the feed for this proof to mean anything"
    );

    let mut delivered: Vec<Vec<u8>> = Vec::new();
    let mut now = 0u64;
    for _ in 0..2_000 {
        now += 1_000;
        for datagram in network.deliver_to_receiver(now) {
            match receiver.on_datagram(&datagram, now).expect("the datagram") {
                LinkEvent::Data(messages) => {
                    for message in messages {
                        delivered.push(message.payload);
                    }
                }
                LinkEvent::Control(_) => {}
            }
        }
        for datagram in network.deliver_to_sender(now) {
            let _ = sender.on_datagram(&datagram, now).expect("the datagram");
        }
        for datagram in receiver.poll(now) {
            network.send_to_sender(datagram, now);
        }
        for datagram in sender.poll(now) {
            network.send_to_receiver(datagram, now);
        }
        if delivered.len() == sent.len() {
            break;
        }
    }

    assert_eq!(delivered.len(), sent.len(), "every message must arrive");
    assert_eq!(
        delivered, sent,
        "the messages must arrive whole and in order"
    );
    assert!(
        receiver.loss_reports() > 0,
        "the receiver must have asked for the lost packets"
    );
    assert!(
        sender.loss_repairs() > 0,
        "the sender must have sent a packet again because the peer asked for it"
    );
    assert!(
        sender.retransmissions() > 0,
        "the sender must have sent the lost packets again"
    );
    assert!(
        sender.sender().len() < packets_sent,
        "the acknowledgements must have emptied the send window"
    );
}

#[test]
fn a_clean_link_carries_the_feed_whole() {
    let matrix = FecMatrix::new(2, 2).expect("the matrix");
    let config = TransportConfig::new(120, 10_000, 1_400, 25, matrix, 512).expect("the settings");
    let mut sender = Link::new(config.clone(), None, 0).expect("the sender");
    let mut receiver = Link::new(config.clone(), None, 0).expect("the receiver");
    let mut now = 0u64;
    let mut delivered: Vec<Vec<u8>> = Vec::new();
    for index in 0..10u32 {
        now += 1_000;
        let payload: Vec<u8> = (0..5_000u32).map(|i| (index + i) as u8).collect();
        for datagram in sender.send_message(&payload, now).expect("the message") {
            match receiver.on_datagram(&datagram, now).expect("the datagram") {
                LinkEvent::Data(messages) => {
                    for message in messages {
                        delivered.push(message.payload);
                    }
                }
                LinkEvent::Control(_) => {}
            }
        }
        for datagram in receiver.poll(now) {
            let _ = sender
                .on_datagram(&datagram, now)
                .expect("the acknowledgement");
        }
    }
    assert_eq!(delivered.len(), 10);
    for (index, message) in delivered.iter().enumerate() {
        let expected: Vec<u8> = (0..5_000u32).map(|i| (index as u32 + i) as u8).collect();
        assert_eq!(message.len(), 5_000);
        assert_eq!(message, &expected);
    }
}

// ---------------------------------------------------------------------------
// The correction
// ---------------------------------------------------------------------------

/// The payload of a packet in a correction group, different for every
/// packet and every byte.
fn correction_payload(index: u32) -> Vec<u8> {
    (0..96u32)
        .map(|byte| (index as u8).wrapping_add(byte as u8))
        .collect()
}

#[test]
fn a_packet_lost_from_a_row_is_rebuilt_from_the_row() {
    let matrix = FecMatrix::new(4, 4).expect("the matrix");
    let payloads: Vec<Vec<u8>> = (0..16u32).map(correction_payload).collect();
    let group = FecGroup::encode(matrix, 21, payloads.clone()).expect("the group");
    let missing = 6usize;
    let (row, _) = matrix.position(missing);

    let mut decoder = FecDecoder::new();
    for index in 0..16usize {
        if index != missing {
            decoder
                .accept_data(21, matrix, index, &group.payloads[index])
                .expect("the packet");
        }
    }
    assert_eq!(decoder.missing(21), vec![missing]);

    let parity = group.parity_packets();
    let row_parity = parity
        .iter()
        .find(|packet| packet.axis == FecAxis::Row && packet.index == row as u16)
        .expect("the parity of the row");
    let recovered = decoder.accept_parity(row_parity);
    assert_eq!(recovered.len(), 1);
    assert_eq!(recovered[0].index, missing);
    assert_eq!(recovered[0].payload, payloads[missing]);
    assert!(decoder.missing(21).is_empty());
}

#[test]
fn a_packet_lost_from_a_column_is_rebuilt_from_the_column() {
    let matrix = FecMatrix::new(4, 4).expect("the matrix");
    let payloads: Vec<Vec<u8>> = (0..16u32).map(correction_payload).collect();
    let group = FecGroup::encode(matrix, 22, payloads.clone()).expect("the group");
    let missing = 9usize;
    let (_, column) = matrix.position(missing);

    let mut decoder = FecDecoder::new();
    for index in 0..16usize {
        if index != missing {
            decoder
                .accept_data(22, matrix, index, &group.payloads[index])
                .expect("the packet");
        }
    }

    let parity = group.parity_packets();
    let column_parity = parity
        .iter()
        .find(|packet| packet.axis == FecAxis::Column && packet.index == column as u16)
        .expect("the parity of the column");
    let recovered = decoder.accept_parity(column_parity);
    assert_eq!(recovered.len(), 1);
    assert_eq!(recovered[0].index, missing);
    assert_eq!(recovered[0].payload, payloads[missing]);
}

#[test]
fn the_correction_packet_survives_the_round_trip() {
    let matrix = FecMatrix::new(3, 5).expect("the matrix");
    let payloads: Vec<Vec<u8>> = (0..15u32).map(correction_payload).collect();
    let group = FecGroup::encode(matrix, 5, payloads).expect("the group");
    for packet in group.parity_packets() {
        let bytes = packet.encode();
        assert_eq!(
            FecPacket::decode(&bytes).expect("the correction packet"),
            packet
        );
    }
}

#[test]
fn a_group_of_the_wrong_size_is_refused() {
    let matrix = FecMatrix::new(4, 4).expect("the matrix");
    let payloads: Vec<Vec<u8>> = (0..10u32).map(correction_payload).collect();
    assert!(FecGroup::encode(matrix, 1, payloads).is_err());
    assert!(FecMatrix::new(0, 4).is_err());
    assert!(FecMatrix::new(4, 0).is_err());
}

// ---------------------------------------------------------------------------
// The keys
// ---------------------------------------------------------------------------

#[test]
fn the_block_cipher_matches_the_published_vector() {
    let key = hex("000102030405060708090a0b0c0d0e0f");
    let plain = hex("00112233445566778899aabbccddeeff");
    let mut block = [0u8; 16];
    block.copy_from_slice(&plain);
    let cipher = Aes::new(&key).expect("the cipher");
    assert_eq!(cipher.rounds(), 10);
    cipher.encrypt_block(&mut block);
    assert_eq!(block.to_vec(), hex("69c4e0d86a7b0430d8cdb78070b4c55a"));

    let key = hex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f");
    let mut block = [0u8; 16];
    block.copy_from_slice(&plain);
    let cipher = Aes::new(&key).expect("the cipher");
    assert_eq!(cipher.rounds(), 14);
    cipher.encrypt_block(&mut block);
    assert_eq!(block.to_vec(), hex("8ea2b7ca516745bfeafc49904b496089"));

    // A key the cipher does not take is refused.
    assert!(Aes::new(&[0u8; 20]).is_err());
}

#[test]
fn the_counter_mode_matches_the_published_vector() {
    let key = hex("2b7e151628aed2a6abf7158809cf4f3c");
    let mut counter = [0u8; 16];
    counter.copy_from_slice(&hex("f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff"));
    let plain = hex("6bc1bee22e409f96e93d7e117393172a");
    let carried = ctr_apply(&key, &counter, &plain).expect("the carried bytes");
    assert_eq!(carried, hex("874d6191b620e3261bef6864990db6ce"));
    // The bytes come back out again.
    assert_eq!(
        ctr_apply(&key, &counter, &carried).expect("the bytes"),
        plain
    );
}

#[test]
fn the_key_derivation_matches_the_published_vectors() {
    let derived = pbkdf2_hmac_sha256(b"password", b"salt", 1, 32).expect("the derived key");
    assert_eq!(
        derived,
        hex("120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b")
    );
    let derived = pbkdf2_hmac_sha256(b"password", b"salt", 2, 32).expect("the derived key");
    assert_eq!(
        derived,
        hex("ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43")
    );
    let derived = pbkdf2_hmac_sha256(b"password", b"salt", 4_096, 32).expect("the derived key");
    assert_eq!(
        derived,
        hex("c5e478d59288c841aa530db6845c4c8d962893a001ce4e11a4963873aa98134a")
    );
    let derived = pbkdf2_hmac_sha256(
        b"passwordPASSWORDpassword",
        b"saltSALTsaltSALTsaltSALTsaltSALTsalt",
        4_096,
        32,
    )
    .expect("the derived key");
    assert_eq!(
        derived,
        hex("348c89dbcbd32b2f32d814b8116e84cf2b17347ebc1800181c4e2a1fb8dd53e1")
    );
    // A derivation that runs no round is refused.
    assert!(pbkdf2_hmac_sha256(b"password", b"salt", 0, 32).is_err());
}

#[test]
fn the_key_of_a_link_carries_the_payload_and_comes_back() {
    let salt = [7u8; 16];
    let config = EncryptionConfig::new("the passphrase of the studio", salt, 1_000)
        .expect("the key settings");
    let material = KeyMaterial::establish(&config).expect("the key");

    // The peer takes the key back from the wrapped form.
    let peer = KeyMaterial::restore(&config, &material.wrapped_secret).expect("the key");
    assert_eq!(peer.wrapped_secret, material.wrapped_secret);

    let payload = b"the picture that travels between the machines";
    let carried = material.encrypt(11, payload).expect("the carried bytes");
    assert_ne!(carried, payload.to_vec());
    assert_eq!(
        peer.decrypt(11, &carried).expect("the bytes"),
        payload.to_vec()
    );

    // The same bytes under a different packet travel differently.
    let other = material.encrypt(12, payload).expect("the carried bytes");
    assert_ne!(other, carried);

    // A passphrase that is not the right one gives a different key.
    let wrong = EncryptionConfig::new("another passphrase", salt, 1_000).expect("the key settings");
    let wrong = KeyMaterial::restore(&wrong, &material.wrapped_secret).expect("the key");
    assert_ne!(
        wrong.decrypt(11, &carried).expect("the bytes"),
        payload.to_vec()
    );
}

#[test]
fn a_link_with_a_key_carries_the_feed_under_it() {
    let salt = [3u8; 16];
    let config = EncryptionConfig::new("the passphrase", salt, 500).expect("the key settings");
    let material = KeyMaterial::establish(&config).expect("the key");
    let matrix = FecMatrix::new(2, 2).expect("the matrix");
    let settings = TransportConfig::new(120, 10_000, 1_400, 25, matrix, 512).expect("the settings");
    let mut sender = Link::new(settings.clone(), Some(material.clone()), 0).expect("the sender");
    let mut receiver = Link::new(settings.clone(), None, 0).expect("the receiver");

    let datagrams = sender
        .send_message(b"the picture", 1_000)
        .expect("the message");
    assert!(!datagrams.is_empty());
    // The payload does not travel in the clear.
    assert!(!datagrams[0]
        .windows(11)
        .any(|window| window == b"the picture"));
    // The receiver without the key cannot take the packet in.
    assert!(receiver.on_datagram(&datagrams[0], 1_000).is_err());

    let mut receiver = Link::new(settings, Some(material), 0).expect("the receiver");
    let mut delivered = Vec::new();
    for datagram in datagrams {
        if let LinkEvent::Data(messages) = receiver
            .on_datagram(&datagram, 1_000)
            .expect("the datagram")
        {
            for message in messages {
                delivered.push(message.payload);
            }
        }
    }
    assert_eq!(delivered, vec![b"the picture".to_vec()]);
}

// ---------------------------------------------------------------------------
// The frame path
// ---------------------------------------------------------------------------

#[test]
fn a_frame_survives_the_round_trip() {
    let header = FrameHeader {
        kind: FrameKind::Compressed,
        codec: FrameCodec::H264,
        flags: 3,
        width: 1_920,
        height: 1_080,
        frame_index: 42,
        timestamp_us: 123_456_789,
    };
    let packet = FramePacket::new(header, vec![9; 4_096]);
    let bytes = packet.encode();
    assert_eq!(bytes.len(), FramePacket::HEADER_LEN + 4_096);
    assert_eq!(FramePacket::decode(&bytes).expect("the frame"), packet);
    // A frame that does not hold the picture it names is refused.
    let mut short = bytes.clone();
    short.pop();
    assert!(FramePacket::decode(&short).is_err());
}

#[test]
fn the_beacon_survives_the_round_trip() {
    let beacon = DiscoveryBeacon {
        device_id: "studio-one".into(),
        name: "Studio One".into(),
        role: BeaconRole::Source,
        transport: BeaconTransport::LanFrame,
        port: 9_001,
        capabilities: BeaconCapabilities {
            raw: true,
            compressed: true,
            discovery: false,
            bidirectional: true,
        },
        frame_width: 1_920,
        frame_height: 1_080,
        frame_rate_milli: 60_000,
        payload_limit: 4_000_000,
    };
    let bytes = beacon.encode();
    assert_eq!(DiscoveryBeacon::decode(&bytes).expect("the beacon"), beacon);
    // A beacon that is not one is refused.
    let mut broken = bytes.clone();
    broken[0] = b'X';
    assert!(DiscoveryBeacon::decode(&broken).is_err());
}

#[test]
fn the_settings_of_a_link_refuse_what_cannot_work() {
    let matrix = FecMatrix::new(2, 2).expect("the matrix");
    assert!(TransportConfig::new(0, 10, 1_400, 25, matrix, 512).is_err());
    assert!(TransportConfig::new(120, 0, 1_400, 25, matrix, 512).is_err());
    assert!(TransportConfig::new(120, 10, 8, 25, matrix, 512).is_err());
    assert!(TransportConfig::new(120, 10, 1_400, 25, matrix, 0).is_err());
    let settings = TransportConfig::new(120, 10, 1_400, 25, matrix, 512).expect("the settings");
    // The room the overhead takes is taken out of the datagram.
    assert!(settings.max_payload_size() < 1_400);
    assert!(settings.max_payload_size() > 1_000);
    assert_eq!(settings.latency_us(), 120_000);
    assert_eq!(settings.peer_idle_timeout_us(), 10_000);
}

// ---------------------------------------------------------------------------
// What the module says about itself
// ---------------------------------------------------------------------------

#[test]
fn the_module_says_what_it_holds() {
    // A packet of either kind survives the round trip through the one
    // framing that carries both.
    let data = Packet::Data(DataPacket::new(3, 4, 5, FragmentPosition::Only, vec![1]));
    let data_bytes = data.encode();
    assert_eq!(Packet::decode(&data_bytes).expect("the packet"), data);
    let control = Packet::Control(ControlPacket::new(ControlType::Keepalive, 1, 2));
    let control_bytes = control.encode();
    assert_eq!(Packet::decode(&control_bytes).expect("the packet"), control);

    // The machine says which side it takes and what it learned of the peer.
    let mut caller =
        HandshakeMachine::new(PeerRole::Caller, 11, 0xAAAA, 1_400, 4_096, 0, 5_000_000);
    let mut listener =
        HandshakeMachine::new(PeerRole::Listener, 22, 0xBBBB, 1_400, 4_096, 0, 5_000_000);
    assert_eq!(caller.role(), PeerRole::Caller);
    assert_eq!(listener.role(), PeerRole::Listener);
    assert!(caller.peer().is_none());
    let HandshakeAction::Send(opening) = caller.start(0) else {
        panic!("the caller must open the link");
    };
    let HandshakeAction::Send(answer) = listener.on_packet(&opening, 10) else {
        panic!("the listener must answer the opening question");
    };
    let HandshakeAction::Send(conclusion) = caller.on_packet(&answer, 20) else {
        panic!("the caller must confirm the cookie");
    };
    let HandshakeAction::Connected { .. } = listener.on_packet(&conclusion, 30) else {
        panic!("the listener must open the link");
    };
    let peer = listener.peer().expect("the listener must know the peer");
    assert_eq!(peer.socket_id, 11);
    assert_eq!(peer.mtu, 1_400);

    // A matrix of no rows or no columns holds no packet at all.
    assert!(!FecMatrix::new(2, 3).expect("the matrix").is_empty());
    assert!(FecMatrix { rows: 0, cols: 3 }.is_empty());
    assert!(FecMatrix { rows: 3, cols: 0 }.is_empty());

    // A run of sequence numbers says how many it holds.
    assert_eq!(SequenceRange::new(1, 4).count(), 4);
    assert_eq!(SequenceRange::single(9).count(), 1);

    // The window says how much room it has, what it holds and what is left
    // of it.
    let mut window = SendBuffer::new(4, 1_000).expect("the window");
    assert_eq!(window.capacity(), 4);
    assert!(window.is_empty());
    assert_eq!(window.len(), 0);
    assert_eq!(window.next_sequence(), 0);
    assert_eq!(window.total_sent(), 0);
    let first = window
        .push(1, FragmentPosition::Only, vec![1], 0)
        .expect("the packet");
    let second = window
        .push(1, FragmentPosition::Only, vec![2], 0)
        .expect("the packet");
    assert_eq!(first, 0);
    assert_eq!(second, 1);
    assert_eq!(window.next_sequence(), 2);
    assert_eq!(window.total_sent(), 2);
    assert!(!window.is_empty());
    assert_eq!(window.packets().count(), 2);
    // A packet leaves the window by its number.
    let taken = window.take(first).expect("the packet");
    assert_eq!(taken.sequence, first);
    assert_eq!(window.len(), 1);
    // The peer may acknowledge a packet that lies beyond the base.
    window.acknowledge_one(second);
    assert!(window.is_acknowledged(second));
    assert!(!window.is_acknowledged(first));

    // The receive buffer says what it holds and what is the highest number.
    let mut buffer = ReceiveBuffer::new(64).expect("the buffer");
    assert!(buffer.is_empty());
    assert_eq!(buffer.highest_sequence(), 0);
    assert_eq!(
        buffer.insert(received(0, 7, FragmentPosition::First, vec![1], 0), 0),
        Arrival::Accepted
    );
    assert_eq!(buffer.highest_sequence(), 0);
    assert_eq!(
        buffer.insert(received(4, 7, FragmentPosition::Last, vec![2], 0), 0),
        Arrival::Accepted
    );
    assert_eq!(buffer.highest_sequence(), 4);
    assert!(!buffer.is_empty());

    // The correction decoder keeps the packets of a group and hands them
    // back by their place.
    let matrix = FecMatrix::new(2, 2).expect("the matrix");
    let mut decoder = FecDecoder::new();
    decoder
        .accept_data(0, matrix, 0, &[7, 7])
        .expect("the packet");
    assert_eq!(decoder.packet(0, 0), Some(&vec![7, 7]));
    assert!(decoder.packet(1, 0).is_none());

    // The frame path names the kinds and the codecs it knows.
    assert_eq!(FrameKind::Raw.id(), "raw");
    assert_eq!(FrameKind::Compressed.id(), "compressed");
    assert_eq!(FrameCodec::Jpeg.id(), "jpeg");
    assert_eq!(FrameCodec::H264.id(), "h264");
    assert_eq!(FrameCodec::parse("H265"), Some(FrameCodec::Hevc));
    assert_eq!(FrameCodec::parse("avc"), Some(FrameCodec::H264));
    assert_eq!(FrameCodec::parse("nothing"), None);

    // The capabilities no machine has are the bits no machine sets.
    assert_eq!(BeaconCapabilities::NONE.bits(), 0);
    assert_eq!(BeaconCapabilities::from_bits(0), BeaconCapabilities::NONE);

    // The link says what it runs with and what it holds.
    let matrix = FecMatrix::new(2, 2).expect("the matrix");
    let settings = TransportConfig::new(120, 10_000, 1_400, 25, matrix, 512).expect("the settings");
    let mut link = Link::new(settings.clone(), None, 0).expect("the link");
    assert_eq!(link.config(), &settings);
    assert_eq!(link.receiver().base_sequence(), 0);
    assert!(link.correction().missing(0).is_empty());
    assert_eq!(link.acknowledgements(), 0);
    assert!(!link.peer_is_idle(0));
    assert!(link.peer_is_idle(settings.peer_idle_timeout_us()));
    assert!(link.expire(0).is_empty());
    assert_eq!(
        link.send_message(b"the picture", 0)
            .expect("the message")
            .len(),
        1
    );
    assert_eq!(link.receiver().base_sequence(), 0);
}

// ---------------------------------------------------------------------------
// The socket path
// ---------------------------------------------------------------------------

/// The address every socket in these proofs binds to.
fn loopback() -> SocketAddr {
    "127.0.0.1:0".parse().expect("the loopback address")
}

/// The settings the socket proofs run with.
fn socket_settings() -> TransportConfig {
    let matrix = FecMatrix::new(4, 4).expect("the matrix");
    TransportConfig::new(200, 10_000, 1_400, 25, matrix, 512).expect("the settings")
}

/// The body the socket proofs carry: more bytes than one datagram holds.
fn body(length: usize) -> Vec<u8> {
    (0..length).map(|index| (index % 251) as u8).collect()
}

/// The clock of the machine, in microseconds.
fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

/// Read from a socket until the body has all arrived or the time is up.
fn take_body(socket: &mut SocketLink, length: usize, wait: Duration) -> Vec<u8> {
    let deadline = Instant::now() + wait;
    let mut received = Vec::new();
    while received.len() < length && Instant::now() < deadline {
        let messages = socket
            .receive(Duration::from_millis(100))
            .expect("the read");
        for message in messages {
            received.extend(message.payload);
        }
    }
    received
}

#[test]
fn a_completed_message_survives_the_sender_closing_before_its_ack() {
    let config = socket_settings();
    let options = SocketOptions::new(PeerRole::Listener, loopback(), 22, 0xBBBB);
    let mut listener = SocketLink::bind(options, config.clone()).unwrap();
    let address = listener.local_addr().unwrap();
    let options = SocketOptions::new(PeerRole::Caller, loopback(), 11, 0xAAAA).with_peer(address);
    let mut caller = SocketLink::connect(options, config).unwrap();
    let handshake = thread::spawn(move || {
        listener.handshake(Duration::from_secs(5)).unwrap();
        listener
    });
    caller.handshake(Duration::from_secs(5)).unwrap();
    let mut listener = handshake.join().unwrap();
    let payload = body(256);
    caller.send_message(&payload).unwrap();
    drop(caller);
    // Reading now forces the transport acknowledgement to a closed port.
    let messages = listener.receive(Duration::from_millis(250)).unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].payload, payload);
}

#[test]
fn the_socket_path_opens_a_link_and_carries_a_payload() {
    let config = socket_settings();
    let payload = body(9_000);

    let listener_options = SocketOptions::new(PeerRole::Listener, loopback(), 22, 0xBBBB);
    let mut listener = SocketLink::bind(listener_options, config.clone()).expect("the listener");
    let address = listener.local_addr().expect("the address of the listener");

    let caller_options =
        SocketOptions::new(PeerRole::Caller, loopback(), 11, 0xAAAA).with_peer(address);
    let mut caller = SocketLink::connect(caller_options, config.clone()).expect("the caller");

    let expected = payload.clone();
    let listener_thread = thread::spawn(move || {
        let peer = listener
            .handshake(Duration::from_secs(5))
            .expect("the handshake");
        let received = take_body(&mut listener, expected.len(), Duration::from_secs(5));
        (
            peer,
            received,
            listener.datagrams_received(),
            listener.peer_addr(),
        )
    });

    let peer = caller
        .handshake(Duration::from_secs(5))
        .expect("the handshake");
    assert_eq!(
        peer.socket_id, 22,
        "the listener states the number of its socket"
    );
    assert!(caller.established(), "the caller knows the link is open");
    assert_eq!(
        caller.peer_addr(),
        Some(address),
        "the caller knows the peer"
    );

    let datagrams = caller.send_message(&payload).expect("the message");
    assert!(
        datagrams > 1,
        "the payload travels in more than one datagram"
    );

    // The caller keeps reading while the peer answers, so that the
    // acknowledgement that closes the send window comes back over the
    // socket.
    let deadline = Instant::now() + Duration::from_secs(5);
    while !caller.link().sender().is_empty() && Instant::now() < deadline {
        caller
            .receive(Duration::from_millis(100))
            .expect("the read");
    }

    let (listener_peer, received, datagrams_received, listener_peer_address) =
        listener_thread.join().expect("the thread");
    assert_eq!(
        listener_peer.socket_id, 11,
        "the caller states the number of its socket"
    );
    assert_eq!(received, payload, "the payload arrives whole");
    assert!(datagrams_received > 1, "the listener took the datagrams in");
    assert!(
        listener_peer_address.is_some(),
        "the listener learned the address of the caller"
    );
    assert!(
        caller.link().sender().is_empty(),
        "the acknowledgement over the socket closes the send window"
    );
    assert!(
        caller.link().acknowledgements() >= 1,
        "the caller took the acknowledgement in"
    );
    assert!(caller.datagrams_sent() > 0, "the caller sent datagrams");
    assert!(caller.bytes_sent() > 0, "the caller sent bytes");
    assert!(caller.bytes_received() > 0, "the caller took bytes in");
    assert_eq!(
        caller.discarded_datagrams(),
        0,
        "every datagram the caller took in carried something it could read"
    );
    assert!(
        !caller.peer_is_idle(),
        "the peer is talking, so it is not idle"
    );
    assert!(
        caller.expire(now_us()).is_empty(),
        "nothing waited long enough to be given up on"
    );
}

#[test]
fn the_socket_path_carries_a_protected_feed() {
    let config = socket_settings();
    let payload = body(3_000);
    let encryption = EncryptionConfig::new("the passphrase of the feed", [9u8; 16], 1_000)
        .expect("the encryption");
    let key = KeyMaterial::establish(&encryption).expect("the key");

    let listener_options =
        SocketOptions::new(PeerRole::Listener, loopback(), 22, 0xBBBB).with_key(key.clone());
    let mut listener = SocketLink::bind(listener_options, config.clone()).expect("the listener");
    let address = listener.local_addr().expect("the address of the listener");

    let caller_options = SocketOptions::new(PeerRole::Caller, loopback(), 11, 0xAAAA)
        .with_peer(address)
        .with_key(key);
    let mut caller = SocketLink::connect(caller_options, config.clone()).expect("the caller");

    let expected = payload.clone();
    let listener_thread = thread::spawn(move || {
        listener
            .handshake(Duration::from_secs(5))
            .expect("the handshake");
        take_body(&mut listener, expected.len(), Duration::from_secs(5))
    });

    caller
        .handshake(Duration::from_secs(5))
        .expect("the handshake");
    caller.send_message(&payload).expect("the message");
    let received = listener_thread.join().expect("the thread");
    assert_eq!(
        received, payload,
        "the protected feed arrives whole and readable"
    );
}

#[test]
fn the_socket_path_asks_for_a_lost_packet_again() {
    let config = socket_settings();
    let payload = body(6_000);

    // The relay sits between the two ends. It forwards what it receives and
    // drops one packet in three on the way to the listener, so that the loss
    // report has something to report. The handshake and the control packets
    // are never dropped: only the packets that carry the feed are.
    let front = UdpSocket::bind(loopback()).expect("the front of the relay");
    let back = UdpSocket::bind(loopback()).expect("the back of the relay");
    let front_address = front.local_addr().expect("the front address");
    front
        .set_read_timeout(Some(Duration::from_millis(50)))
        .expect("the read timeout");
    back.set_read_timeout(Some(Duration::from_millis(50)))
        .expect("the read timeout");

    let listener_options = SocketOptions::new(PeerRole::Listener, loopback(), 22, 0xBBBB);
    let mut listener = SocketLink::bind(listener_options, config.clone()).expect("the listener");
    let listener_address = listener.local_addr().expect("the address of the listener");

    let stop = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(AtomicU64::new(0));
    let relay_stop = Arc::clone(&stop);
    let relay_dropped = Arc::clone(&dropped);
    let relay_thread = thread::spawn(move || {
        let mut client: Option<SocketAddr> = None;
        let mut carried = 0u64;
        let mut buffer = [0u8; 65_536];
        while !relay_stop.load(Ordering::Relaxed) {
            match front.recv_from(&mut buffer) {
                Ok((read, from)) => {
                    client = Some(from);
                    let control = buffer[0] & 0x80 != 0;
                    if control {
                        let _ = back.send_to(&buffer[..read], listener_address);
                    } else {
                        carried += 1;
                        if carried % 3 == 0 {
                            relay_dropped.fetch_add(1, Ordering::Relaxed);
                        } else {
                            let _ = back.send_to(&buffer[..read], listener_address);
                        }
                    }
                }
                Err(_) => {}
            }
            match back.recv_from(&mut buffer) {
                Ok((read, _)) => {
                    if let Some(client) = client {
                        let _ = front.send_to(&buffer[..read], client);
                    }
                }
                Err(_) => {}
            }
        }
    });

    let caller_options =
        SocketOptions::new(PeerRole::Caller, loopback(), 11, 0xAAAA).with_peer(front_address);
    let mut caller = SocketLink::connect(caller_options, config.clone()).expect("the caller");

    let expected = payload.clone();
    let listener_thread = thread::spawn(move || {
        let peer = listener
            .handshake(Duration::from_secs(5))
            .expect("the handshake");
        let received = take_body(&mut listener, expected.len(), Duration::from_secs(10));
        (peer, received, listener.link().loss_reports())
    });

    caller
        .handshake(Duration::from_secs(5))
        .expect("the handshake");
    caller.send_message(&payload).expect("the message");

    // The caller keeps reading so that the loss report comes back in and the
    // packet that was lost goes again.
    let deadline = Instant::now() + Duration::from_secs(10);
    while !caller.link().sender().is_empty() && Instant::now() < deadline {
        caller
            .receive(Duration::from_millis(100))
            .expect("the read");
    }

    let (listener_peer, received, loss_reports) = listener_thread.join().expect("the thread");
    assert_eq!(
        listener_peer.socket_id, 11,
        "the caller states the number of its socket"
    );
    assert_eq!(
        received, payload,
        "the payload arrives whole after the loss"
    );
    assert!(
        dropped.load(Ordering::Relaxed) >= 1,
        "the relay dropped a packet on the way to the listener"
    );
    assert!(
        loss_reports >= 1,
        "the receiver reported the lost packet over the socket"
    );
    assert!(
        caller.link().loss_repairs() >= 1,
        "the loss report over the socket sent the lost packet again"
    );
    assert!(
        caller.link().retransmissions() >= 1,
        "the packet went again"
    );

    stop.store(true, Ordering::Relaxed);
    relay_thread.join().expect("the relay");
}

#[test]
fn the_socket_path_meets_in_the_middle_as_a_rendezvous() {
    let config = socket_settings();
    let payload = body(4_000);

    let first_options = SocketOptions::new(PeerRole::Rendezvous, loopback(), 1, 0x1111);
    let mut first = SocketLink::bind(first_options, config.clone()).expect("the first end");
    let first_address = first.local_addr().expect("the address of the first end");

    let second_options = SocketOptions::new(PeerRole::Rendezvous, loopback(), 2, 0x2222);
    let mut second = SocketLink::bind(second_options, config.clone()).expect("the second end");
    let second_address = second.local_addr().expect("the address of the second end");

    // Each end is told the address of the other, the way the beacon of the
    // frame path tells one machine where the other one is.
    first.set_peer(second_address);
    second.set_peer(first_address);

    // The end that sends waits for the other end to say that its handshake
    // is done, so that no packet of the feed arrives before the link is
    // open on both sides.
    let (ready_tx, ready_rx) = mpsc::channel();
    let expected = payload.clone();
    let sent = payload.clone();
    let first_thread = thread::spawn(move || {
        let peer = first
            .handshake(Duration::from_secs(5))
            .expect("the handshake");
        ready_tx.send(()).expect("the ready signal");
        let received = take_body(&mut first, expected.len(), Duration::from_secs(5));
        (peer, received)
    });
    let second_thread = thread::spawn(move || {
        let peer = second
            .handshake(Duration::from_secs(5))
            .expect("the handshake");
        ready_rx.recv().expect("the ready signal");
        second.send_message(&sent).expect("the message");
        peer
    });

    let (peer, received) = first_thread.join().expect("the thread");
    let other = second_thread.join().expect("the thread");

    assert_eq!(
        peer.socket_id, 2,
        "the other end states the number of its socket"
    );
    assert_eq!(
        other.socket_id, 1,
        "the other end states the number of its socket"
    );
    assert_eq!(received, payload, "the payload arrives whole");
}

#[test]
fn live_drain_recovers_past_incomplete_head_without_dropping_following_complete_frame() {
    let matrix = FecMatrix::new(2, 2).unwrap();
    let settings = TransportConfig::new(120, 10_000, 80, 0, matrix, 64).unwrap();
    let mut sender = Link::new(settings.clone(), None, 0).unwrap();
    let mut receiver = Link::new(settings, None, 0).unwrap();

    // Message 0 spans 3 packets (seq 0, 1, 2); drop seq 0 and seq 2 so only an
    // incomplete middle fragment (seq 1) sits behind seq 0.
    let big = vec![0xAA; 160];
    let msg0 = sender.send_message(&big, 1_000).unwrap();
    assert!(msg0.len() >= 3);
    // Message 1: single-packet complete frame.
    let msg1 = sender.send_message(&[11], 1_000).unwrap();
    // Message 2: single-packet frame that is lost entirely.
    let _msg2 = sender.send_message(&[22], 1_000).unwrap();
    // Message 3: single-packet complete frame behind the second gap.
    let msg3 = sender.send_message(&[33], 1_000).unwrap();

    // Deliver only middle of msg0, all of msg1, and all of msg3.
    receiver.on_datagram(&msg0[1], 1_000).unwrap();
    receiver.on_datagram(&msg1[0], 1_000).unwrap();
    receiver.on_datagram(&msg3[0], 1_000).unwrap();

    let delivered = receiver.drain_live(121_000);
    let payloads: Vec<Vec<u8>> = delivered.into_iter().map(|m| m.payload).collect();
    assert_eq!(payloads, vec![vec![11], vec![33]]);
    assert!(!receiver.receiver().has_gap());
    assert!(receiver.drain_live(122_000).is_empty());
}

#[test]
fn send_message_window_full_is_atomic_without_partial_corruption() {
    let matrix = FecMatrix::new(2, 2).unwrap();
    let settings = TransportConfig::new(120, 10_000, 80, 0, matrix, 3).unwrap();
    let mut sender = Link::new(settings.clone(), None, 0).unwrap();
    let mut receiver = Link::new(settings, None, 0).unwrap();

    let first = sender.send_message(&[1], 0).unwrap();
    assert_eq!(first.len(), 1);
    assert_eq!(sender.sender().len(), 1);
    assert_eq!(sender.sender().room(), 2);

    // 160 bytes needs 3 packets, which exceeds the 2 remaining slots.
    let multi = vec![0x55; 160];
    let err = sender.send_message(&multi, 10).unwrap_err();
    assert!(err.contains("send window is full"), "got: {err}");
    assert_eq!(
        sender.sender().len(),
        1,
        "failed push must not leave partial packets"
    );
    assert_eq!(
        sender.sender().next_sequence(),
        1,
        "failed push must not advance sequence"
    );

    // Once seq 0 is acknowledged, all 3 slots are open and the message sends cleanly.
    receiver.on_datagram(&first[0], 10).unwrap();
    for ctrl in receiver.poll(20) {
        sender.on_datagram(&ctrl, 20).unwrap();
    }
    assert_eq!(sender.sender().room(), 3);
    let encoded = sender.send_message(&multi, 30).unwrap();
    assert_eq!(encoded.len(), 3);
    let mut got = Vec::new();
    for d in encoded {
        if let LinkEvent::Data(msgs) = receiver.on_datagram(&d, 40).unwrap() {
            got.extend(msgs);
        }
    }
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].payload, multi);
}

#[test]
fn passphrase_negotiation_delivers_immediate_encrypted_burst_under_window_pressure() {
    let matrix = FecMatrix::new(2, 2).unwrap();
    let config = TransportConfig::new(120, 10_000, 1_400, 0, matrix, 8).unwrap();

    let listener_options = SocketOptions::new(PeerRole::Listener, loopback(), 41, 0x4141);
    let mut listener = SocketLink::bind(listener_options, config.clone()).unwrap();
    let addr = listener.local_addr().unwrap();

    let caller_options =
        SocketOptions::new(PeerRole::Caller, loopback(), 42, 0x4242).with_peer(addr);
    let mut caller = SocketLink::connect(caller_options, config).unwrap();

    let phrase = "studio transition live passphrase";
    let total_messages = 24usize;
    let listener_thread = thread::spawn(move || {
        listener.handshake(Duration::from_secs(10)).unwrap();
        listener
            .negotiate_passphrase(phrase, Duration::from_secs(10))
            .unwrap();
        let mut received = Vec::new();
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while received.len() < total_messages {
            assert!(
                std::time::Instant::now() < deadline,
                "listener timed out with {}/{total_messages} messages",
                received.len()
            );
            for msg in listener.receive_live(Duration::from_millis(20)).unwrap() {
                received.push(msg.payload);
            }
        }
        received
    });

    caller.handshake(Duration::from_secs(10)).unwrap();
    caller
        .negotiate_passphrase(phrase, Duration::from_secs(10))
        .unwrap();
    for index in 0..total_messages {
        let payload = vec![index as u8; 128];
        caller.pump().unwrap();
        let needed = caller.link().packets_needed(payload.len()).unwrap();
        caller
            .wait_for_send_room(needed, Duration::from_secs(5))
            .unwrap();
        caller.send_message(&payload).unwrap();
        caller.pump().unwrap();
    }

    let received = listener_thread.join().unwrap();
    assert_eq!(received.len(), total_messages);
    for (index, payload) in received.iter().enumerate() {
        assert_eq!(payload, &vec![index as u8; 128]);
    }
}
