//! Unit and loopback UDP integration tests for RIST (VSF TR-06-1 Simple Profile
//! and VSF TR-06-2 Main Profile): RTP/RTCP framing, Range and Bitmask NACK ARQ,
//! jitter buffering & reordering, GRE tunneling (Reduced-Overhead & IPv4/UDP),
//! AES-128/AES-256 PSK encryption with authentication and key rotation, and
//! file/live transfer operations.

use std::collections::BTreeSet;
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::Arc;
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

fn hex_to_bytes(hex: &str) -> Vec<u8> {
    assert_eq!(hex.len() % 2, 0);
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

/// Pure test-only UDP middlebox proxy that deterministically drops selected
/// initial data packets on the real loopback wire while forwarding all
/// retransmissions, keepalives, and RTCP traffic. Zero production loss hooks.
struct TestUdpLossProxy {
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
    frontend_addr: SocketAddr,
}

impl TestUdpLossProxy {
    /// Simple Profile dual-port proxy: drops initial RTP packets (SSRC LSB=0) whose
    /// 16-bit sequence number is in `drop_rtp_seqs` once; forwards retransmissions (SSRC LSB=1)
    /// and all RTCP traffic bidirectionally on `frontend_port + 1`.
    fn start_simple(target_rtp: SocketAddr, drop_rtp_seqs: impl IntoIterator<Item = u16>) -> Self {
        let port = reserve_even_udp_port();
        let front_rtp_addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        let front_rtcp_addr: SocketAddr = format!("127.0.0.1:{}", port + 1).parse().unwrap();
        let target_rtcp = SocketAddr::new(target_rtp.ip(), target_rtp.port() + 1);

        let front_rtp = UdpSocket::bind(front_rtp_addr).unwrap();
        let front_rtcp = UdpSocket::bind(front_rtcp_addr).unwrap();
        front_rtp.set_nonblocking(true).unwrap();
        front_rtcp.set_nonblocking(true).unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let mut drops: BTreeSet<u16> = drop_rtp_seqs.into_iter().collect();

        let handle = thread::spawn(move || {
            let mut sender_rtcp: Option<SocketAddr> = None;
            let mut buf = [0u8; 65_535];
            while !stop_bg.load(Ordering::Relaxed) {
                let mut active = false;
                while let Ok((n, from)) = front_rtp.recv_from(&mut buf) {
                    active = true;
                    if from != target_rtp {
                        let drop_it = if n >= 12 {
                            let seq = u16::from_be_bytes([buf[2], buf[3]]);
                            let is_rtx = (buf[11] & 1) != 0;
                            !is_rtx && drops.remove(&seq)
                        } else {
                            false
                        };
                        if !drop_it {
                            let _ = front_rtp.send_to(&buf[..n], target_rtp);
                        }
                    }
                }
                while let Ok((n, from)) = front_rtcp.recv_from(&mut buf) {
                    active = true;
                    if from == target_rtcp {
                        if let Some(s) = sender_rtcp {
                            let _ = front_rtcp.send_to(&buf[..n], s);
                        }
                    } else {
                        sender_rtcp = Some(from);
                        let _ = front_rtcp.send_to(&buf[..n], target_rtcp);
                    }
                }
                if !active {
                    thread::sleep(Duration::from_millis(1));
                }
            }
        });
        Self {
            stop,
            handle: Some(handle),
            frontend_addr: front_rtp_addr,
        }
    }

    /// Main Profile single-port GRE proxy: drops selected 1-based forward datagrams
    /// matching `drop_forward_indices` once, without needing the encryption passphrase.
    /// Forward datagrams larger than keepalive/RTCP probes are data packets; we drop
    /// only packets whose payload length exceeds `min_data_wire_len`.
    fn start_main(
        target: SocketAddr,
        min_data_wire_len: usize,
        drop_data_ordinals: impl IntoIterator<Item = usize>,
    ) -> Self {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        sock.set_nonblocking(true).unwrap();
        let frontend_addr = sock.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let mut drops: BTreeSet<usize> = drop_data_ordinals.into_iter().collect();

        let handle = thread::spawn(move || {
            let mut client: Option<SocketAddr> = None;
            let mut data_ordinal = 0usize;
            let mut buf = [0u8; 65_535];
            while !stop_bg.load(Ordering::Relaxed) {
                let mut active = false;
                while let Ok((n, from)) = sock.recv_from(&mut buf) {
                    active = true;
                    if from == target {
                        if let Some(c) = client {
                            let _ = sock.send_to(&buf[..n], c);
                        }
                    } else {
                        client = Some(from);
                        let drop_it = if n >= min_data_wire_len {
                            data_ordinal += 1;
                            drops.remove(&data_ordinal)
                        } else {
                            false
                        };
                        if !drop_it {
                            let _ = sock.send_to(&buf[..n], target);
                        }
                    }
                }
                if !active {
                    thread::sleep(Duration::from_millis(1));
                }
            }
        });
        Self {
            stop,
            handle: Some(handle),
            frontend_addr,
        }
    }

    fn addr(&self) -> SocketAddr {
        self.frontend_addr
    }
}

impl Drop for TestUdpLossProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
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
// 3. VSF TR-06-2:2026 Protocol Vectors, GRE Tunneling & PSK Encryption
// ---------------------------------------------------------------------------

#[test]
fn tr06_2_annex_b_psk_key_derivation_and_default_iterations_match_official_vectors() {
    // VSF TR-06-2:2026 §7.3 mandates PBKDF2-HMAC-SHA256 defaulting to 1,024 iterations.
    assert_eq!(DEFAULT_PBKDF2_ITERATIONS, 1024);
    assert_eq!(RistConfig::default().pbkdf2_iterations, 1024);

    // Official VSF TR-06-2:2026 Annex B test vector:
    // Passphrase: "Reliable Internet Stream Transport"
    // Nonce:      0x52495354 ("RIST" in ASCII, network byte order)
    // Iterations: 1024
    let passphrase = b"Reliable Internet Stream Transport";
    let nonce: u32 = 0x5249_5354;

    let key128 = derive_psk_key(passphrase, nonce, DEFAULT_PBKDF2_ITERATIONS, RistEncryption::Aes128)
        .expect("derive AES-128 key");
    let expected128 = hex_to_bytes("1c2b0cfc90ae2638fea78c7fb2977047");
    assert_eq!(
        key128, expected128,
        "VSF TR-06-2 Annex B 128-bit PSK vector mismatch"
    );

    let key256 = derive_psk_key(passphrase, nonce, DEFAULT_PBKDF2_ITERATIONS, RistEncryption::Aes256)
        .expect("derive AES-256 key");
    let expected256 =
        hex_to_bytes("1c2b0cfc90ae2638fea78c7fb297704718bff7f4052743001a9b7ebb51cc9f1c");
    assert_eq!(
        key256, expected256,
        "VSF TR-06-2 Annex B 256-bit PSK vector mismatch"
    );

    // Zero nonce must be rejected per §7.2.
    assert!(derive_psk_key(passphrase, 0, 1024, RistEncryption::Aes128).is_err());
}

#[test]
fn tr06_2_wire_format_interoperates_with_independently_constructed_spec_packets() {
    // Verify VSF TR-06-2:2026 §5.1, §5.2, §5.3.2, §5.6.3, §7.2, §7.3 byte-for-byte!
    // Constants check:
    assert_eq!(GRE_PROTO_VSF, 0xCCE0);
    assert_eq!(GRE_PROTO_RIST_REDUCED_LEGACY, 0x88B6);
    assert_eq!(GRE_PROTO_RIST_KEEPALIVE_LEGACY, 0x88B5);
    assert_eq!(VSF_PROTO_RIST, 0x0000);
    assert_eq!(VSF_SUBTYPE_REDUCED_OVERHEAD, 0x0000);
    assert_eq!(VSF_SUBTYPE_KEEPALIVE, 0x8000);
    assert_eq!(VSF_SUBTYPE_FUTURE_NONCE, 0x8001);

    // 1. Verify AES-128-CTR and AES-256-CTR multi-block keystreams with IV = gre_seq_be || 0*12
    //    against independent reference vectors (FIPS-197 + VSF TR-06-2 Annex B keys at gre_seq=42).
    let nist_key = hex_to_bytes("000102030405060708090a0b0c0d0e0f");
    let ks0 = aes_ctr_transform(&nist_key, 0, &[0u8; 16]).expect("aes-ctr block 0");
    assert_eq!(
        ks0,
        hex_to_bytes("c6a13b37878f5b826f4f8162a1c8d879"),
        "AES-128-CTR block 0 must match FIPS-197 keystream"
    );
    let annex_b_128 = hex_to_bytes("1c2b0cfc90ae2638fea78c7fb2977047");
    let annex_b_256 =
        hex_to_bytes("1c2b0cfc90ae2638fea78c7fb297704718bff7f4052743001a9b7ebb51cc9f1c");
    assert_eq!(
        aes_ctr_transform(&annex_b_128, 0x2A, &[0u8; 32]).unwrap(),
        hex_to_bytes("ba5bdbfcb29b436846d9196eaae5f6002824e8ac0feb2958d5372f68bcc625f9"),
        "AES-128-CTR 2-block keystream for TR-06-2 IV=(seq=42 || 0*12) mismatch"
    );
    assert_eq!(
        aes_ctr_transform(&annex_b_256, 0x2A, &[0u8; 32]).unwrap(),
        hex_to_bytes("2c9d3ec984e7cbe20c8592b97a33ebb9723b73e82e2054f3ae0f41068cad797d"),
        "AES-256-CTR 2-block keystream for TR-06-2 IV=(seq=42 || 0*12) mismatch"
    );

    // 2. Construct an independent conforming TR-06-2:2026 packet byte-by-byte using the
    //    Annex B passphrase & nonce and verify GreTunnel::unwrap() accepts it identically
    //    for both AES-128 (H=0, flags=0x3010) and AES-256 (H=1, flags=0x3050).
    let passphrase = "Reliable Internet Stream Transport";
    let nonce: u32 = 0x5249_5354;
    let gre_seq: u32 = 0x0000_002A;
    let rtp = RtpPacket::new(
        RTP_PT_MPEG_TS,
        7,
        90_000,
        0x1234_5678,
        true,
        vec![0x47; 188],
    )
    .encode()
    .unwrap();

    for (enc, expected_flags, annex_b_key_hex) in [
        (
            RistEncryption::Aes128,
            0x3010u16, // C=0, K=1, S=1, H=0, RV=010, Ver=0
            "1c2b0cfc90ae2638fea78c7fb2977047",
        ),
        (
            RistEncryption::Aes256,
            0x3050u16, // C=0, K=1, S=1, H=1, RV=010, Ver=0
            "1c2b0cfc90ae2638fea78c7fb297704718bff7f4052743001a9b7ebb51cc9f1c",
        ),
    ] {
        // Build plaintext GRE payload: VSF Packet Header (0x0000, 0x0000) + Reduced UDP Header + RTP
        let mut plain = Vec::new();
        plain.extend_from_slice(&0x0000u16.to_be_bytes()); // VSF Protocol Type = RIST
        plain.extend_from_slice(&0x0000u16.to_be_bytes()); // VSF Subtype = Reduced Overhead
        plain.extend_from_slice(&1968u16.to_be_bytes()); // virt_src_port
        plain.extend_from_slice(&1968u16.to_be_bytes()); // virt_dst_port
        plain.extend_from_slice(&rtp);

        let key = hex_to_bytes(annex_b_key_hex);
        let ciphertext = aes_ctr_transform(&key, gre_seq, &plain).unwrap();

        let mut wire = Vec::new();
        wire.extend_from_slice(&expected_flags.to_be_bytes());
        wire.extend_from_slice(&0xCCE0u16.to_be_bytes()); // IEEE VSF EtherType
        wire.extend_from_slice(&nonce.to_be_bytes()); // Key/Nonce
        wire.extend_from_slice(&gre_seq.to_be_bytes()); // Sequence Number
        wire.extend_from_slice(&ciphertext);

        let mut cfg = RistConfig::default();
        cfg.profile = RistProfile::Main;
        cfg.encryption = enc;
        cfg.passphrase = passphrase.to_string();
        assert_eq!(cfg.pbkdf2_iterations, 1024);
        let mut rx = GreTunnel::new(&cfg).unwrap();

        match rx.unwrap(&wire).expect("decode independent TR-06-2 packet") {
            TunnelPayload::Rtp {
                virt_src_port,
                virt_dst_port,
                data,
            } => {
                assert_eq!(virt_src_port, 1968);
                assert_eq!(virt_dst_port, 1968);
                assert_eq!(data, rtp);
            }
            other => panic!("expected Rtp, got {other:?}"),
        }

        // Also verify outbound GreTunnel::wrap_rtp emits exact TR-06-2 wire layout:
        // 12-byte GRE header (exact flags + 0xCCE0 + non-zero nonce + seq) + exact len ciphertext (no extra tag).
        let mut tx = GreTunnel::new(&cfg).unwrap();
        let out_wire = tx.wrap_rtp(&rtp).unwrap();
        assert_eq!(
            out_wire.len(),
            12 + 4 + 4 + rtp.len(),
            "TR-06-2 PSK packet must have exact GRE(12) + VSF(4) + ReducedUDP(4) + RTP length"
        );
        assert_eq!(u16::from_be_bytes([out_wire[0], out_wire[1]]), expected_flags);
        assert_eq!(u16::from_be_bytes([out_wire[2], out_wire[3]]), 0xCCE0);
        let tx_nonce = u32::from_be_bytes([out_wire[4], out_wire[5], out_wire[6], out_wire[7]]);
        let tx_seq = u32::from_be_bytes([out_wire[8], out_wire[9], out_wire[10], out_wire[11]]);
        assert_ne!(tx_nonce, 0, "TR-06-2 Key/Nonce must be non-zero");

        // Independently decrypt outbound packet using TR-06-2 formulas!
        let derived = derive_psk_key(passphrase.as_bytes(), tx_nonce, 1024, enc).unwrap();
        let dec = aes_ctr_transform(&derived, tx_seq, &out_wire[12..]).unwrap();
        assert_eq!(&dec[0..4], &[0x00, 0x00, 0x00, 0x00]); // VSF Packet Header
        assert_eq!(&dec[4..8], &[0x07, 0xB0, 0x07, 0xB0]); // virt ports 1968/1968
        assert_eq!(&dec[8..], rtp.as_slice());
    }

    // 3. Verify backward-compatible reception of legacy TR-06-2:2021 0x88B6 (Reduced) & 0x88B5 (Keep-Alive),
    //    and rejection of insecure RV=000 encrypted packets and unknown RV>=5 packets!
    let mut plain_cfg = RistConfig::default();
    plain_cfg.profile = RistProfile::Main;
    let mut rx_plain = GreTunnel::new(&plain_cfg).unwrap();

    // Legacy 0x88B6 unencrypted (RV=001, S=1 -> flags=0x1008)
    let mut legacy_red = vec![0x10, 0x08, 0x88, 0xB6, 0, 0, 0, 1];
    legacy_red.extend_from_slice(&1968u16.to_be_bytes());
    legacy_red.extend_from_slice(&1968u16.to_be_bytes());
    legacy_red.extend_from_slice(&rtp);
    match rx_plain.unwrap(&legacy_red).expect("legacy 0x88B6 accepted") {
        TunnelPayload::Rtp { data, .. } => assert_eq!(data, rtp),
        other => panic!("expected Rtp from legacy 0x88B6, got {other:?}"),
    }

    // Legacy 0x88B5 Keep-Alive (RV=001, S=1 -> flags=0x1008)
    let mut legacy_ka = vec![0x10, 0x08, 0x88, 0xB5, 0, 0, 0, 2];
    legacy_ka.extend_from_slice(&[0x02, 0x11, 0x22, 0x33, 0x44, 0x55]); // MAC
    legacy_ka.extend_from_slice(&(KEEPALIVE_FLAG_REDUCED_OVERHEAD | KEEPALIVE_FLAG_JSON).to_be_bytes());
    legacy_ka.extend_from_slice(br#"{"routing":false}"#);
    match rx_plain.unwrap(&legacy_ka).expect("legacy 0x88B5 accepted") {
        TunnelPayload::Keepalive { mac, flags, payload } => {
            assert_eq!(mac, [0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);
            assert_eq!(flags, KEEPALIVE_FLAG_REDUCED_OVERHEAD | KEEPALIVE_FLAG_JSON);
            assert_eq!(payload, br#"{"routing":false}"#);
        }
        other => panic!("expected Keepalive from legacy 0x88B5, got {other:?}"),
    }

    // Reject unknown RV=5 (flags=0x1028)
    let bad_rv = vec![0x10, 0x28, 0xCC, 0xE0, 0, 0, 0, 1, 0, 0, 0, 0];
    assert!(rx_plain.unwrap(&bad_rv).is_err(), "RV>=5 must be discarded per TR-06-2 §5.1");

    // Reject insecure TR-06-2:2020 RV=0 encrypted packet (flags=0x3000, proto=0x88B6)
    let mut enc_cfg = RistConfig::default();
    enc_cfg.encryption = RistEncryption::Aes128;
    enc_cfg.passphrase = passphrase.to_string();
    let mut rx_enc = GreTunnel::new(&enc_cfg).unwrap();
    let insecure_2020 = vec![0x30, 0x00, 0x88, 0xB6, 0x52, 0x49, 0x53, 0x54, 0, 0, 0, 1, 0, 0, 0, 0];
    assert!(
        rx_enc.unwrap(&insecure_2020).is_err(),
        "RV=000 encrypted packet must be rejected by default per TR-06-2 §7.2"
    );
}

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

                // Keep-Alive and Future Nonce over 0xCCE0 VSF Packet Header.
                let ka_wire = tx.wrap_keepalive(br#"{"routing":false}"#).expect("wrap ka");
                match rx.unwrap(&ka_wire).expect("unwrap ka") {
                    TunnelPayload::Keepalive { mac, flags, payload } => {
                        assert_eq!(mac, tx.device_mac());
                        assert_eq!(flags & KEEPALIVE_FLAG_REDUCED_OVERHEAD, KEEPALIVE_FLAG_REDUCED_OVERHEAD);
                        assert_eq!(flags & KEEPALIVE_FLAG_JSON, KEEPALIVE_FLAG_JSON);
                        assert_eq!(payload, br#"{"routing":false}"#);
                    }
                    other => panic!("expected Keepalive, got {other:?}"),
                }
            }

            if encryption != RistEncryption::None {
                assert!(tx.rotations() >= 6, "key rotation must occur during traffic");
            }
        }
    }
}

#[test]
fn encrypted_gre_tunnel_rejects_wrong_passphrase_and_tampered_headers() {
    for tunnel_mode in [TunnelMode::ReducedOverhead, TunnelMode::Ipv4Udp] {
        let mut tx_cfg = RistConfig::default();
        tx_cfg.profile = RistProfile::Main;
        tx_cfg.tunnel_mode = tunnel_mode;
        tx_cfg.encryption = RistEncryption::Aes256;
        tx_cfg.passphrase = "correct-horse-battery-staple".to_string();
        tx_cfg.pbkdf2_iterations = 64;

        let mut wrong_cfg = tx_cfg.clone();
        wrong_cfg.passphrase = "wrong-passphrase-value".to_string();

        let mut tx = GreTunnel::new(&tx_cfg).unwrap();
        let mut rx_ok = GreTunnel::new(&tx_cfg).unwrap();
        let mut rx_wrong = GreTunnel::new(&wrong_cfg).unwrap();

        let rtp = RtpPacket::new(RTP_PT_MPEG_TS, 1, 90_000, 0x2222_0000, true, b"secret-mpeg-ts-payload".to_vec())
            .encode()
            .unwrap();
        let wire = tx.wrap_rtp(&rtp).unwrap();
        assert!(
            rx_wrong.unwrap(&wire).is_err(),
            "wrong passphrase must be rejected on {tunnel_mode:?} via VSF/IPv4 header validation"
        );

        // Tampering the encrypted VSF Packet Header (0xCCE0) or IPv4 header (0x0800) must fail.
        let mut tampered = wire.clone();
        tampered[12] ^= 0xFF;
        assert!(
            rx_ok.unwrap(&tampered).is_err(),
            "tampered encrypted header must fail on {tunnel_mode:?}"
        );
    }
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
        // Drop initial transmissions of sequences 3, 4, 5 (burst) and 11 (isolated) via test UDP proxy.
        let proxy = TestUdpLossProxy::start_simple(recv_addr, [3, 4, 5, 11]);
        let mut sender = RistSender::open(
            RistRole::Caller,
            "127.0.0.1:0".parse().unwrap(),
            Some(proxy.addr()),
            tx_cfg,
        )
        .expect("open tx");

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

    // Drop burst of 5 consecutive data datagrams on the real wire via test-only UDP proxy.
    // Payload is 220 bytes (> keepalive/RTCP size) so proxy cleanly distinguishes data packets.
    let proxy = TestUdpLossProxy::start_main(recv_addr, 220, [6, 7, 8, 9, 10]);

    let mut sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(proxy.addr()),
        rx_cfg,
    )
    .expect("open Main tx");

    let total = 25u16;
    let mut got = Vec::new();
    let started = Instant::now();
    for i in 1..=total {
        let mut payload = format!("main-profile-frame-{i:03}").into_bytes();
        payload.resize(220, (i & 0xFF) as u8);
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
        let mut expected_payload = format!("main-profile-frame-{i:03}").into_bytes();
        expected_payload.resize(220, (i & 0xFF) as u8);
        assert_eq!(pkt.sequence, i);
        assert_eq!(pkt.payload, expected_payload);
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

// ---------------------------------------------------------------------------
// 6. Regression Tests: Empty Link Quality, Bounded Streamed Receive, Real Probe & Stats
// ---------------------------------------------------------------------------

#[test]
fn empty_stats_report_unknown_quality_until_packets_are_observed() {
    let empty = RistStats::default();
    assert_eq!(empty.quality_percent(), None);
    let j = empty.to_json();
    assert!(j["quality_percent"].is_null(), "empty stats must not report 100.0: {j}");
    assert_eq!(j["quality_status"], json!("unknown"));

    let mut observed = RistStats::default();
    observed.packets_received = 9;
    observed.late_dropped_packets = 1;
    assert_eq!(observed.quality_percent(), Some(90.0));
    let jo = observed.to_json();
    assert_eq!(jo["quality_percent"], json!(90.0));
    assert_eq!(jo["quality_status"], json!("measured"));
}

#[test]
fn file_receive_rejects_impossible_peer_declared_length_without_unbounded_allocation() {
    // Regression test for Finding 2: peer announces u64::MAX in FILE_TAG_START and sends no data.
    // Receiver must NOT attempt Vec::with_capacity(u64::MAX), must fail cleanly, and leave no files.
    let port = reserve_even_udp_port();
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dst = std::env::temp_dir().join(format!("rist-impossible-len-{nonce}.bin"));
    let _ = std::fs::remove_file(&dst);

    let dst_clone = dst.clone();
    let listener = thread::spawn(move || {
        operation(&json!({
            "action": "listen",
            "role": "listener",
            "profile": "main",
            "bind": addr.to_string(),
            "output": dst_clone,
            "buffer_ms": 20,
            "timeout_ms": 1500
        }))
    });

    thread::sleep(Duration::from_millis(50));
    let mut cfg = RistConfig::default();
    cfg.profile = RistProfile::Main;
    cfg.buffer_ms = 20;
    let mut sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(addr),
        cfg,
    )
    .unwrap();
    // Send malicious FILE_TAG_START claiming u64::MAX bytes, then immediately drain/BYE.
    let mut start_msg = Vec::with_capacity(9);
    start_msg.push(b'S');
    start_msg.extend_from_slice(&u64::MAX.to_be_bytes());
    sender.send_message(RTP_PT_STREAM_MESSAGE, 0, &start_msg).unwrap();
    sender.drain(Duration::from_millis(120)).unwrap();

    let res = listener.join().expect("listener must not panic or abort");
    let err = res.expect_err("impossible declared length must fail cleanly");
    assert!(
        err.contains("incomplete"),
        "expected incomplete transfer error, got: {err}"
    );
    assert!(!dst.exists(), "failed transfer must not create output file");
}

#[test]
fn real_probe_and_stats_measure_live_endpoints_instead_of_echoing_config() {
    // 1. Live encrypted Main Profile peer responds to real UDP probe with measured RTT.
    let mut rx_cfg = RistConfig::default();
    rx_cfg.profile = RistProfile::Main;
    rx_cfg.encryption = RistEncryption::Aes256;
    rx_cfg.passphrase = "probe-live-secret".to_string();
    rx_cfg.pbkdf2_iterations = 64;
    rx_cfg.buffer_ms = 20;

    let mut listener = RistReceiver::open(
        RistRole::Listener,
        "127.0.0.1:0".parse().unwrap(),
        None,
        rx_cfg,
    )
    .unwrap();
    let listen_addr = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = stop.clone();
    let peer_thread = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            let _ = listener.receive_rtp(Duration::from_millis(15));
        }
    });

    let probe_ok = operation(&json!({
        "action": "probe",
        "role": "caller",
        "profile": "main",
        "peer": listen_addr.to_string(),
        "encryption": "aes256",
        "passphrase": "probe-live-secret",
        "pbkdf2_iterations": 64,
        "timeout_ms": 2000
    }))
    .expect("live probe succeeds");
    stop.store(true, Ordering::Relaxed);
    peer_thread.join().unwrap();

    assert_eq!(probe_ok["reachable"], json!(true), "live peer must be reachable: {probe_ok}");
    assert!(
        probe_ok["responses_received"].as_u64().unwrap_or(0) >= 1,
        "probe must observe real responses: {probe_ok}"
    );
    assert!(
        probe_ok["rtt_ms"].as_f64().is_some_and(|ms| ms >= 0.0 && ms < 2000.0),
        "probe must report real measured RTT: {probe_ok}"
    );
    assert!(!probe_ok.to_string().contains("probe-live-secret"));

    // 2. Unreachable port returns truthful reachable=false and null RTT.
    let unused_port = reserve_even_udp_port();
    let probe_miss = operation(&json!({
        "action": "probe",
        "role": "caller",
        "profile": "main",
        "peer": format!("127.0.0.1:{unused_port}"),
        "timeout_ms": 180
    }))
    .expect("probe returns truthful unreachable report");
    assert_eq!(probe_miss["reachable"], json!(false));
    assert!(probe_miss["rtt_ms"].is_null());

    // 3. Stats action returns real recorded session telemetry from the completed probe/sessions.
    let stats_res = operation(&json!({
        "action": "stats",
        "peer": listen_addr.to_string()
    }))
    .expect("stats succeeds");
    assert_eq!(stats_res["observations"], json!("measured"));
    assert!(
        stats_res["completed_sessions"].as_u64().unwrap_or(0) >= 1,
        "stats must reflect real recorded sessions: {stats_res}"
    );
    assert!(
        stats_res["stats"]["keepalives_sent"].as_u64().unwrap_or(0) >= 1
            || stats_res["stats"]["rtcp_sent"].as_u64().unwrap_or(0) >= 1,
        "stats must include real wire telemetry: {stats_res}"
    );
}
