//! Unit and loopback UDP integration tests for RIST (VSF TR-06-1 Simple Profile
//! and VSF TR-06-2 Main Profile): RTP/RTCP framing, Range and Bitmask NACK ARQ,
//! jitter buffering & reordering, GRE tunneling (Reduced-Overhead & IPv4/UDP),
//! AES-128/AES-256 PSK encryption with authentication and key rotation, and
//! file/live transfer operations.

use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicU16, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use disc_library::transport_rist::*;
use serde_json::json;

static NEXT_TEST_PORT: AtomicU16 = AtomicU16::new(22000);

fn reserve_even_udp_port() -> u16 {
    let pid_offset = ((std::process::id() as u16).wrapping_mul(13) % 8000) & !1;
    for _ in 0..500 {
        let step = NEXT_TEST_PORT.fetch_add(2, Ordering::Relaxed);
        let even = 20000 + ((step.wrapping_add(pid_offset)) % 16000) & !1;
        if let Ok(a) = UdpSocket::bind(("127.0.0.1", even)) {
            if let Ok(b) = UdpSocket::bind(("127.0.0.1", even + 1)) {
                drop(b);
                drop(a);
                return even;
            }
        }
    }
    panic!("could not reserve an even UDP port pair");
}

// ---------------------------------------------------------------------------
// 1. RTP Framing & Extended Sequence Rollover
// ---------------------------------------------------------------------------

#[test]
fn rtp_packet_round_trips_with_csrc_extension_and_retransmission_flag() {
    let mut pkt = RtpPacket::new(RTP_PT_MPEG_TS, 0xBEEF, 90_000 * 42, 0x1234_5678, true, vec![0x47; 188]);
    pkt.csrcs = vec![0xAABB_CCDD, 0x1122_3344];
    pkt.extension = Some((0xCAFE, vec![1, 2, 3, 4, 5, 6, 7, 8]));
    assert!(!pkt.is_retransmission());
    assert_eq!(pkt.original_ssrc(), 0x1234_5678);

    let encoded = pkt.encode().expect("encode RTP");
    let decoded = RtpPacket::decode(&encoded).expect("decode RTP");
    assert_eq!(decoded, pkt);

    // VSF TR-06-1 §5.3.2 retransmission sets SSRC LSB = 1 while preserving seq & payload.
    let rtx = pkt.as_retransmission();
    assert!(rtx.is_retransmission());
    assert_eq!(rtx.original_ssrc(), 0x1234_5678);
    assert_eq!(rtx.sequence, pkt.sequence);
    let rtx_dec = RtpPacket::decode(&rtx.encode().unwrap()).unwrap();
    assert!(rtx_dec.is_retransmission());
    assert_eq!(rtx_dec.payload, pkt.payload);
}

#[test]
fn rtp_rejects_short_or_wrong_version_packets() {
    assert!(RtpPacket::decode(&[0u8; 11]).is_err());
    let mut bad_ver = vec![0u8; 12];
    bad_ver[0] = 0x40; // version 1
    assert!(RtpPacket::decode(&bad_ver).is_err());
}

#[test]
fn extended_sequence_handles_16bit_rollover_and_reordering() {
    let mut ext = ExtendedSequence::new();
    assert_eq!(ext.unwrap(65534), 65534);
    assert_eq!(ext.unwrap(65535), 65535);
    assert_eq!(ext.unwrap(0), 65536);
    assert_eq!(ext.unwrap(2), 65538);
    // Out-of-order packet 1 arrives after 2 (post-rollover).
    assert_eq!(ext.unwrap(1), 65537);
    // Late packet 65533 from before rollover resolves to ROC=0.
    assert_eq!(ext.unwrap(65533), 65533);
    assert_eq!(ext.highest_extended(), Some(65538));
}

// ---------------------------------------------------------------------------
// 2. RTCP Compound Framing, Range NACK (TR-06-1), Bitmask NACK (RFC 4585), Echo
// ---------------------------------------------------------------------------

#[test]
fn compound_rtcp_round_trips_sr_rr_sdes_nacks_echo_and_bye() {
    let packets = vec![
        RtcpPacket::SenderReport {
            ssrc: 0x1020_3040,
            ntp_sec: 0xAABB_CCDD,
            ntp_frac: 0x1122_3344,
            rtp_timestamp: 90_000,
            packet_count: 500,
            octet_count: 658_000,
            reports: vec![ReceptionReportBlock {
                ssrc: 0x5566_7788,
                fraction_lost: 3,
                cumulative_lost: -2,
                extended_highest_seq: 0x0001_0005,
                jitter: 45,
                lsr: 0xCCDD_1122,
                dlsr: 655,
            }],
        },
        RtcpPacket::ReceiverReport {
            ssrc: 0x5566_7788,
            reports: vec![ReceptionReportBlock {
                ssrc: 0x1020_3040,
                fraction_lost: 0,
                cumulative_lost: 12,
                extended_highest_seq: 500,
                jitter: 18,
                lsr: 0x1234_5678,
                dlsr: 128,
            }],
        },
        RtcpPacket::Sdes {
            chunks: vec![(0x1020_3040, "disc-library".to_string())],
        },
        RtcpPacket::NackBitmask {
            sender_ssrc: 0x5566_7788,
            media_ssrc: 0x1020_3040,
            entries: encode_bitmask_nacks(&[100, 101, 103, 116, 200]),
        },
        RtcpPacket::NackRange {
            sender_ssrc: 0x5566_7788,
            media_ssrc: 0x1020_3040,
            ranges: encode_range_nacks(&[65534, 65535, 0, 1, 50]),
        },
        RtcpPacket::EchoRequest {
            sender_ssrc: 0x5566_7788,
            ntp_sec: 12345,
            ntp_frac: 67890,
        },
        RtcpPacket::EchoResponse {
            sender_ssrc: 0x1020_3040,
            ntp_sec: 12345,
            ntp_frac: 67890,
            delay_ticks: 42,
        },
        RtcpPacket::Bye {
            ssrcs: vec![0x1020_3040],
            reason: Some("normal shutdown".to_string()),
        },
    ];
    let wire = encode_compound_rtcp(&packets).expect("encode compound RTCP");
    assert_eq!(wire.len() % 4, 0);
    let decoded = decode_compound_rtcp(&wire).expect("decode compound RTCP");
    assert_eq!(decoded, packets);

    // Verify NACK expansion across gaps and wraparound.
    let bm = encode_bitmask_nacks(&[100, 101, 103, 116, 200]);
    let expanded_bm: Vec<u16> = bm.into_iter().flat_map(BitmaskNackEntry::expand).collect();
    assert_eq!(expanded_bm, vec![100, 101, 103, 116, 200]);

    let rn = encode_range_nacks(&[65534, 65535, 0, 1, 50]);
    assert_eq!(rn.len(), 2);
    assert_eq!(rn[0], RangeNackEntry { start: 65534, additional: 3 });
    assert_eq!(rn[1], RangeNackEntry { start: 50, additional: 0 });
    let expanded_rn: Vec<u16> = rn.into_iter().flat_map(RangeNackEntry::expand).collect();
    assert_eq!(expanded_rn, vec![65534, 65535, 0, 1, 50]);
}

// ---------------------------------------------------------------------------
// 3. GRE Tunneling & Main Profile Encryption (AES-128/256 + Auth + Key Rotation)
// ---------------------------------------------------------------------------

#[test]
fn gre_tunnel_supports_reduced_overhead_and_ipv4_udp_with_aes128_and_aes256_and_key_rotation() {
    for tunnel_mode in [TunnelMode::ReducedOverhead, TunnelMode::Ipv4Udp] {
        for encryption in [RistEncryption::None, RistEncryption::Aes128, RistEncryption::Aes256] {
            let mut cfg = RistConfig::default();
            cfg.profile = RistProfile::Main;
            cfg.tunnel_mode = tunnel_mode;
            cfg.encryption = encryption;
            cfg.passphrase = if encryption == RistEncryption::None {
                String::new()
            } else {
                "broadcast-link-passphrase-2026".to_string()
            };
            cfg.pbkdf2_iterations = 64; // fast deterministic derivation for unit test
            cfg.key_rotation_packets = 3;
            cfg.virt_src_port = 1968;
            cfg.virt_dst_port = 1968;

            let mut tx = GreTunnel::new(&cfg).expect("tx tunnel");
            let mut rx = GreTunnel::new(&cfg).expect("rx tunnel");

            for i in 0..10u8 {
                let rtp_payload = vec![0x47, i, 0x10, 0x20, i.wrapping_mul(7)];
                let wire = tx.wrap_rtp(&rtp_payload).expect("wrap rtp");
                if encryption != RistEncryption::None {
                    assert!(
                        !wire.windows(rtp_payload.len()).any(|w| w == rtp_payload.as_slice()),
                        "encrypted GRE datagram must not contain plaintext RTP bytes"
                    );
                }
                match rx.unwrap(&wire).expect("unwrap rtp") {
                    TunnelPayload::Rtp {
                        virt_src_port,
                        virt_dst_port,
                        data,
                    } => {
                        assert_eq!(virt_src_port, 1968);
                        assert_eq!(virt_dst_port, 1968);
                        assert_eq!(data, rtp_payload);
                    }
                    other => panic!("expected Rtp, got {other:?}"),
                }

                // RTCP multiplexing over the exact same GRE tunnel (virt port + 1).
                let rtcp_bytes = encode_compound_rtcp(&[RtcpPacket::Sdes {
                    chunks: vec![(0x1122_3344, "disc-library".to_string())],
                }])
                .unwrap();
                let rtcp_wire = tx.wrap_rtcp(&rtcp_bytes).expect("wrap rtcp");
                match rx.unwrap(&rtcp_wire).expect("unwrap rtcp") {
                    TunnelPayload::Rtcp {
                        virt_src_port,
                        virt_dst_port,
                        data,
                    } => {
                        assert_eq!(virt_src_port, 1969);
                        assert_eq!(virt_dst_port, 1969);
                        assert_eq!(data, rtcp_bytes);
                    }
                    other => panic!("expected Rtcp, got {other:?}"),
                }
            }

            if encryption != RistEncryption::None {
                assert!(tx.rotations() >= 6, "key rotation must occur during traffic");
            }
        }
    }
}

#[test]
fn encrypted_gre_tunnel_rejects_wrong_passphrase_and_tampered_bytes() {
    let mut tx_cfg = RistConfig::default();
    tx_cfg.profile = RistProfile::Main;
    tx_cfg.encryption = RistEncryption::Aes256;
    tx_cfg.passphrase = "correct-horse-battery-staple".to_string();
    tx_cfg.pbkdf2_iterations = 64;

    let mut wrong_cfg = tx_cfg.clone();
    wrong_cfg.passphrase = "wrong-passphrase-value".to_string();

    let mut tx = GreTunnel::new(&tx_cfg).unwrap();
    let mut rx_ok = GreTunnel::new(&tx_cfg).unwrap();
    let mut rx_wrong = GreTunnel::new(&wrong_cfg).unwrap();

    let wire = tx.wrap_rtp(b"secret-mpeg-ts-payload").unwrap();
    assert!(
        rx_wrong.unwrap(&wire).is_err(),
        "wrong passphrase must be rejected by authentication tag"
    );

    let mut tampered = wire.clone();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0xFF;
    assert!(
        rx_ok.unwrap(&tampered).is_err(),
        "tampered datagram must fail authentication"
    );
}

#[test]
fn simple_profile_refuses_encryption_configuration() {
    let mut cfg = RistConfig::default();
    cfg.profile = RistProfile::Simple;
    cfg.encryption = RistEncryption::Aes128;
    cfg.passphrase = "not-allowed-in-simple".to_string();
    assert!(cfg.validate().is_err());
}

// ---------------------------------------------------------------------------
// 4. Jitter Buffer Reordering, NACK Recovery & Bounded Late-Drop
// ---------------------------------------------------------------------------

#[test]
fn jitter_buffer_reorders_recovers_missing_via_nack_and_late_drops_unrecovered() {
    let mut jb = JitterBuffer::new(128);
    let make = |seq: u16, rtx: bool| {
        let p = RtpPacket::new(RTP_PT_MPEG_TS, seq, u32::from(seq) * 900, 0x2222_0000, false, vec![seq as u8]);
        if rtx { p.as_retransmission() } else { p }
    };

    assert_eq!(jb.push(make(1, false), 1_000), JitterInsertOutcome::Accepted);
    // Packet 2 and 3 lost; packet 4 arrives.
    assert_eq!(jb.push(make(4, false), 10_000), JitterInsertOutcome::Accepted);
    assert_eq!(jb.missing_count(), 2);

    let nacks = jb.collect_due_nacks(10_000, 20_000, 5);
    assert_eq!(nacks, vec![2, 3]);
    // Not due again before nack_interval_us.
    assert!(jb.collect_due_nacks(15_000, 20_000, 5).is_empty());

    // Packet 2 arrives via retransmission; packet 3 remains permanently lost.
    assert_eq!(jb.push(make(2, true), 25_000), JitterInsertOutcome::Recovered);
    assert_eq!(jb.recovered_packets, 1);

    // At 30_000 with 50_000 us buffer, packet 1 is not yet past 50ms.
    assert!(jb.pop_ready(30_000, 50_000, false).is_empty());

    // At 70_000 (past 1_000 + 50_000 and 10_000 + 50_000), packet 1 & 2 release,
    // packet 3 is late-dropped, and packet 4 releases in strict sequence order!
    let released = jb.pop_ready(70_000, 50_000, false);
    let seqs: Vec<u16> = released.into_iter().map(|p| p.sequence).collect();
    assert_eq!(seqs, vec![1, 2, 4]);
    assert_eq!(jb.late_dropped_packets, 1);
}

// ---------------------------------------------------------------------------
// 5. Real UDP Loopback: Simple Profile + Main Profile + Simulated Loss Recovery
// ---------------------------------------------------------------------------

#[test]
fn simple_profile_recovers_simulated_packet_loss_over_real_udp() {
    for nack_mode in [NackMode::Range, NackMode::Bitmask] {
        let port = reserve_even_udp_port();
        let recv_addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();

        let mut rx_cfg = RistConfig::default();
        rx_cfg.profile = RistProfile::Simple;
        rx_cfg.buffer_ms = 120;
        rx_cfg.nack_interval_ms = 15;
        rx_cfg.rtcp_interval_ms = 40;
        rx_cfg.nack_mode = nack_mode;

        let mut tx_cfg = rx_cfg.clone();
        tx_cfg.buffer_ms = 200;

        let mut receiver =
            RistReceiver::open(RistRole::Listener, recv_addr, None, rx_cfg).expect("open rx");
        let mut sender = RistSender::open(
            RistRole::Caller,
            "127.0.0.1:0".parse().unwrap(),
            Some(recv_addr),
            tx_cfg,
        )
        .expect("open tx");

        // Drop initial transmissions of sequences 3, 4, 5 (burst) and 11 (isolated).
        sender.set_simulated_initial_drops([3, 4, 5, 11]);

        let total = 20u16;
        let mut got = Vec::new();
        let started = Instant::now();
        for i in 1..=total {
            let mut ts_pkt = vec![0x47u8; 188];
            ts_pkt[1] = (i >> 8) as u8;
            ts_pkt[2] = (i & 0xFF) as u8;
            sender
                .send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 3_000, i == total, &ts_pkt)
                .expect("send rtp");
            got.extend(receiver.receive_rtp(Duration::from_millis(5)).unwrap());
            sender.pump().unwrap();
        }

        // Pump both sides until all 20 packets arrive in strict order via NACK recovery.
        while got.len() < total as usize && started.elapsed() < Duration::from_secs(4) {
            sender.pump().unwrap();
            got.extend(receiver.receive_rtp(Duration::from_millis(10)).unwrap());
        }

        let seqs: Vec<u16> = got.iter().map(|p| p.sequence).collect();
        let expected: Vec<u16> = (1..=total).collect();
        assert_eq!(seqs, expected, "Simple profile ({nack_mode:?}) must deliver all 20 packets in order");
        assert!(
            sender.stats().retransmitted_packets >= 4,
            "sender must retransmit the 4 dropped packets, stats={:?}",
            sender.stats()
        );
        assert!(
            receiver.stats().recovered_packets >= 4,
            "receiver must record 4 recovered packets, stats={:?}",
            receiver.stats()
        );
        assert_eq!(receiver.stats().late_dropped_packets, 0);
    }
}

#[test]
fn main_profile_gre_tunnel_encrypted_aes256_recovers_burst_loss_over_single_udp_port() {
    let mut rx_cfg = RistConfig::default();
    rx_cfg.profile = RistProfile::Main;
    rx_cfg.encryption = RistEncryption::Aes256;
    rx_cfg.passphrase = "main-profile-tunnel-secret".to_string();
    rx_cfg.pbkdf2_iterations = 64;
    rx_cfg.key_rotation_packets = 8;
    rx_cfg.buffer_ms = 120;
    rx_cfg.nack_interval_ms = 15;
    rx_cfg.rtcp_interval_ms = 40;
    rx_cfg.tunnel_mode = TunnelMode::ReducedOverhead;

    let mut receiver = RistReceiver::open(
        RistRole::Listener,
        "127.0.0.1:0".parse().unwrap(),
        None,
        rx_cfg.clone(),
    )
    .expect("open Main rx");
    let recv_addr = receiver.local_addr().unwrap();

    let mut sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(recv_addr),
        rx_cfg,
    )
    .expect("open Main tx");
    // Drop burst of 5 consecutive packets on initial send.
    sender.set_simulated_initial_drops([6, 7, 8, 9, 10]);

    let total = 25u16;
    let mut got = Vec::new();
    let started = Instant::now();
    for i in 1..=total {
        let payload = format!("main-profile-frame-{i:03}").into_bytes();
        sender
            .send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 3_000, i == total, &payload)
            .unwrap();
        got.extend(receiver.receive_rtp(Duration::from_millis(5)).unwrap());
        sender.pump().unwrap();
    }
    while got.len() < total as usize && started.elapsed() < Duration::from_secs(4) {
        sender.pump().unwrap();
        got.extend(receiver.receive_rtp(Duration::from_millis(10)).unwrap());
    }

    assert_eq!(got.len(), total as usize);
    for (idx, pkt) in got.iter().enumerate() {
        let i = (idx + 1) as u16;
        assert_eq!(pkt.sequence, i);
        assert_eq!(pkt.payload, format!("main-profile-frame-{i:03}").into_bytes());
    }
    assert!(sender.stats().retransmitted_packets >= 5);
    assert!(receiver.stats().recovered_packets >= 5);
    assert!(sender.stats().key_rotations >= 2);
    assert_eq!(receiver.stats().auth_failures, 0);
}

#[test]
fn main_profile_wrong_passphrase_over_udp_counts_auth_failures_and_delivers_nothing() {
    let mut rx_cfg = RistConfig::default();
    rx_cfg.profile = RistProfile::Main;
    rx_cfg.encryption = RistEncryption::Aes128;
    rx_cfg.passphrase = "receiver-secret-key".to_string();
    rx_cfg.pbkdf2_iterations = 64;
    rx_cfg.buffer_ms = 20;

    let mut tx_cfg = rx_cfg.clone();
    tx_cfg.passphrase = "attacker-wrong-key".to_string();

    let mut receiver = RistReceiver::open(
        RistRole::Listener,
        "127.0.0.1:0".parse().unwrap(),
        None,
        rx_cfg,
    )
    .unwrap();
    let recv_addr = receiver.local_addr().unwrap();

    let mut sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(recv_addr),
        tx_cfg,
    )
    .unwrap();

    for i in 1..=5u16 {
        sender
            .send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 900, false, b"forged-packet")
            .unwrap();
    }
    let delivered = receiver.receive_rtp(Duration::from_millis(80)).unwrap();
    assert!(delivered.is_empty(), "wrong passphrase must deliver zero packets");
    assert!(
        receiver.stats().auth_failures >= 5,
        "receiver must count rejected datagrams as auth_failures"
    );
}

#[test]
fn rist_url_parses_all_parameters_and_ipv6_and_rejects_invalid() {
    let u = RistUrl::parse(
        "rist://@127.0.0.1:1968/studio1?profile=main&buffer=150&encryption=aes256&secret=mykey&virt-dst-port=2000&tunnel=ipv4_udp&nack=bitmask&bandwidth=8000&cname=node-a",
    )
    .expect("parse full rist url");
    assert_eq!(u.host, "127.0.0.1");
    assert_eq!(u.port, 1968);
    assert_eq!(u.role, Some(RistRole::Listener));
    assert_eq!(u.profile, Some(RistProfile::Main));
    assert_eq!(u.buffer_ms, Some(150));
    assert_eq!(u.encryption, Some(RistEncryption::Aes256));
    assert_eq!(u.passphrase.as_deref(), Some("mykey"));
    assert_eq!(u.virt_dst_port, Some(2000));
    assert_eq!(u.tunnel_mode, Some(TunnelMode::Ipv4Udp));
    assert_eq!(u.nack_mode, Some(NackMode::Bitmask));
    assert_eq!(u.bandwidth_kbps, Some(8000));
    assert_eq!(u.cname.as_deref(), Some("node-a"));
    assert_eq!(u.stream_id, "studio1");

    let v6 = RistUrl::parse("rist://[::1]:1970?profile=simple").unwrap();
    assert_eq!(v6.host, "[::1]");
    assert_eq!(v6.port, 1970);
    assert_eq!(v6.profile, Some(RistProfile::Simple));

    assert!(RistUrl::parse("srt://127.0.0.1:1968").is_err());
    assert!(RistUrl::parse("rist://").is_err());
    assert!(RistUrl::parse("rist://127.0.0.1:0").is_err());
    assert!(RistUrl::parse("rist://127.0.0.1:1968?profile=unknown").is_err());
}

#[test]
fn rist_operation_transfers_100kb_file_end_to_end_over_encrypted_main_profile() {
    let port = reserve_even_udp_port();
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let base = std::env::temp_dir();
    let src = base.join(format!("rist-src-{nonce}.bin"));
    let dst = base.join(format!("rist-dst-{nonce}.bin"));
    let contents: Vec<u8> = (0..100_000usize).map(|i| ((i * 31 + 7) % 251) as u8).collect();
    std::fs::write(&src, &contents).unwrap();

    let dst_clone = dst.clone();
    let pass = "rist-file-transfer-secret-key";
    let listener = thread::spawn(move || {
        operation(&json!({
            "action": "listen",
            "role": "listener",
            "profile": "main",
            "bind": addr.to_string(),
            "output": dst_clone,
            "encryption": "aes256",
            "passphrase": pass,
            "pbkdf2_iterations": 64,
            "buffer_ms": 60,
            "timeout_ms": 15000
        }))
    });

    thread::sleep(Duration::from_millis(40));
    let sent = operation(&json!({
        "action": "send",
        "role": "caller",
        "profile": "main",
        "peer": addr.to_string(),
        "source": src,
        "encryption": "aes256",
        "passphrase": pass,
        "pbkdf2_iterations": 64,
        "buffer_ms": 60,
        "timeout_ms": 15000
    }))
    .expect("RIST file send succeeds");
    let received = listener.join().expect("listener thread").expect("RIST file receive succeeds");

    assert_eq!(sent["bytes"], json!(contents.len()));
    assert_eq!(received["bytes"], json!(contents.len()));
    assert!(!sent.to_string().contains(pass), "passphrase must never leak into response");
    assert!(!received.to_string().contains(pass), "passphrase must never leak into response");
    assert_eq!(std::fs::read(&dst).unwrap(), contents);

    let _ = std::fs::remove_file(src);
    let _ = std::fs::remove_file(dst);
}
