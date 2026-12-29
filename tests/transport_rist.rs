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
    let mut pkt = RtpPacket::new(
        RTP_PT_MPEG_TS,
        0xBEEF,
        90_000 * 42,
        0x1234_5678,
        true,
        vec![0x47; 188],
    );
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
            ssrc: 0x1020_3040,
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
    assert_eq!(
        rn[0],
        RangeNackEntry {
            start: 65534,
            additional: 3
        }
    );
    assert_eq!(
        rn[1],
        RangeNackEntry {
            start: 50,
            additional: 0
        }
    );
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

    let key128 = derive_psk_key(
        passphrase,
        nonce,
        DEFAULT_PBKDF2_ITERATIONS,
        RistEncryption::Aes128,
    )
    .expect("derive AES-128 key");
    let expected128 = hex_to_bytes("1c2b0cfc90ae2638fea78c7fb2977047");
    assert_eq!(
        key128, expected128,
        "VSF TR-06-2 Annex B 128-bit PSK vector mismatch"
    );

    let key256 = derive_psk_key(
        passphrase,
        nonce,
        DEFAULT_PBKDF2_ITERATIONS,
        RistEncryption::Aes256,
    )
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
                src_ip,
                dst_ip,
                virt_src_port,
                virt_dst_port,
                data,
            } => {
                assert_eq!(src_ip, None);
                assert_eq!(dst_ip, None);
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
        assert_eq!(
            u16::from_be_bytes([out_wire[0], out_wire[1]]),
            expected_flags
        );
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
    match rx_plain
        .unwrap(&legacy_red)
        .expect("legacy 0x88B6 accepted")
    {
        TunnelPayload::Rtp { data, .. } => assert_eq!(data, rtp),
        other => panic!("expected Rtp from legacy 0x88B6, got {other:?}"),
    }

    // Legacy 0x88B5 Keep-Alive (RV=001, S=1 -> flags=0x1008)
    let mut legacy_ka = vec![0x10, 0x08, 0x88, 0xB5, 0, 0, 0, 2];
    legacy_ka.extend_from_slice(&[0x02, 0x11, 0x22, 0x33, 0x44, 0x55]); // MAC
    legacy_ka
        .extend_from_slice(&(KEEPALIVE_FLAG_REDUCED_OVERHEAD | KEEPALIVE_FLAG_JSON).to_be_bytes());
    legacy_ka.extend_from_slice(br#"{"routing":false}"#);
    match rx_plain.unwrap(&legacy_ka).expect("legacy 0x88B5 accepted") {
        TunnelPayload::Keepalive {
            mac,
            flags,
            payload,
        } => {
            assert_eq!(mac, [0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);
            assert_eq!(flags, KEEPALIVE_FLAG_REDUCED_OVERHEAD | KEEPALIVE_FLAG_JSON);
            assert_eq!(payload, br#"{"routing":false}"#);
        }
        other => panic!("expected Keepalive from legacy 0x88B5, got {other:?}"),
    }

    // Reject unknown RV=5 (flags=0x1028)
    let bad_rv = vec![0x10, 0x28, 0xCC, 0xE0, 0, 0, 0, 1, 0, 0, 0, 0];
    assert!(
        rx_plain.unwrap(&bad_rv).is_err(),
        "RV>=5 must be discarded per TR-06-2 §5.1"
    );

    // Reject insecure TR-06-2:2020 RV=0 encrypted packet (flags=0x3000, proto=0x88B6)
    let mut enc_cfg = RistConfig::default();
    enc_cfg.encryption = RistEncryption::Aes128;
    enc_cfg.passphrase = passphrase.to_string();
    let mut rx_enc = GreTunnel::new(&enc_cfg).unwrap();
    let insecure_2020 = vec![
        0x30, 0x00, 0x88, 0xB6, 0x52, 0x49, 0x53, 0x54, 0, 0, 0, 1, 0, 0, 0, 0,
    ];
    assert!(
        rx_enc.unwrap(&insecure_2020).is_err(),
        "RV=000 encrypted packet must be rejected by default per TR-06-2 §7.2"
    );
}

#[test]
fn gre_tunnel_supports_reduced_overhead_and_ipv4_udp_with_aes128_and_aes256_and_key_rotation() {
    for tunnel_mode in [TunnelMode::ReducedOverhead, TunnelMode::Ipv4Udp] {
        for encryption in [
            RistEncryption::None,
            RistEncryption::Aes128,
            RistEncryption::Aes256,
        ] {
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
                        !wire
                            .windows(rtp_payload.len())
                            .any(|w| w == rtp_payload.as_slice()),
                        "encrypted GRE datagram must not contain plaintext RTP bytes"
                    );
                }
                match rx.unwrap(&wire).expect("unwrap rtp") {
                    TunnelPayload::Rtp {
                        src_ip,
                        dst_ip,
                        virt_src_port,
                        virt_dst_port,
                        data,
                    } => {
                        if tunnel_mode == TunnelMode::Ipv4Udp {
                            assert_eq!(src_ip, Some(cfg.tunnel_src_ip));
                            assert_eq!(dst_ip, Some(cfg.tunnel_dst_ip));
                        } else {
                            assert_eq!(src_ip, None);
                            assert_eq!(dst_ip, None);
                        }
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
                        src_ip,
                        dst_ip,
                        virt_src_port,
                        virt_dst_port,
                        data,
                    } => {
                        if tunnel_mode == TunnelMode::Ipv4Udp {
                            assert_eq!(src_ip, Some(cfg.tunnel_src_ip));
                            assert_eq!(dst_ip, Some(cfg.tunnel_dst_ip));
                        } else {
                            assert_eq!(src_ip, None);
                            assert_eq!(dst_ip, None);
                        }
                        assert_eq!(virt_src_port, 1969);
                        assert_eq!(virt_dst_port, 1969);
                        assert_eq!(data, rtcp_bytes);
                    }
                    other => panic!("expected Rtcp, got {other:?}"),
                }

                // Keep-Alive and Future Nonce over 0xCCE0 VSF Packet Header.
                let ka_wire = tx.wrap_keepalive(br#"{"routing":false}"#).expect("wrap ka");
                match rx.unwrap(&ka_wire).expect("unwrap ka") {
                    TunnelPayload::Keepalive {
                        mac,
                        flags,
                        payload,
                    } => {
                        assert_eq!(mac, tx.device_mac());
                        assert_eq!(
                            flags & KEEPALIVE_FLAG_REDUCED_OVERHEAD,
                            KEEPALIVE_FLAG_REDUCED_OVERHEAD
                        );
                        assert_eq!(flags & KEEPALIVE_FLAG_JSON, KEEPALIVE_FLAG_JSON);
                        assert_eq!(payload, br#"{"routing":false}"#);
                    }
                    other => panic!("expected Keepalive, got {other:?}"),
                }
            }

            if encryption != RistEncryption::None {
                assert!(
                    tx.rotations() >= 6,
                    "key rotation must occur during traffic"
                );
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

        let rtp = RtpPacket::new(
            RTP_PT_MPEG_TS,
            1,
            90_000,
            0x2222_0000,
            true,
            b"secret-mpeg-ts-payload".to_vec(),
        )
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
        let p = RtpPacket::new(
            RTP_PT_MPEG_TS,
            seq,
            u32::from(seq) * 900,
            0x2222_0000,
            false,
            vec![seq as u8],
        );
        if rtx {
            p.as_retransmission()
        } else {
            p
        }
    };

    assert_eq!(
        jb.push(make(1, false), 1_000),
        JitterInsertOutcome::Accepted
    );
    // Packet 2 and 3 lost; packet 4 arrives.
    assert_eq!(
        jb.push(make(4, false), 10_000),
        JitterInsertOutcome::Accepted
    );
    assert_eq!(jb.missing_count(), 2);

    let nacks = jb.collect_due_nacks(10_000, 20_000, 5);
    assert_eq!(nacks, vec![2, 3]);
    // Not due again before nack_interval_us.
    assert!(jb.collect_due_nacks(15_000, 20_000, 5).is_empty());

    // Packet 2 arrives via retransmission; packet 3 remains permanently lost.
    assert_eq!(
        jb.push(make(2, true), 25_000),
        JitterInsertOutcome::Recovered
    );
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
        assert_eq!(
            seqs, expected,
            "Simple profile ({nack_mode:?}) must deliver all 20 packets in order"
        );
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
    assert!(
        delivered.is_empty(),
        "wrong passphrase must deliver zero packets"
    );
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
    let contents: Vec<u8> = (0..100_000usize)
        .map(|i| ((i * 31 + 7) % 251) as u8)
        .collect();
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
    let received = listener
        .join()
        .expect("listener thread")
        .expect("RIST file receive succeeds");

    assert_eq!(sent["bytes"], json!(contents.len()));
    assert_eq!(received["bytes"], json!(contents.len()));
    assert!(
        !sent.to_string().contains(pass),
        "passphrase must never leak into response"
    );
    assert!(
        !received.to_string().contains(pass),
        "passphrase must never leak into response"
    );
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
    assert!(
        j["quality_percent"].is_null(),
        "empty stats must not report 100.0: {j}"
    );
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
    sender
        .send_message(RTP_PT_STREAM_MESSAGE, 0, &start_msg)
        .unwrap();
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

    assert_eq!(
        probe_ok["reachable"],
        json!(true),
        "live peer must be reachable: {probe_ok}"
    );
    assert!(
        probe_ok["responses_received"].as_u64().unwrap_or(0) >= 1,
        "probe must observe real responses: {probe_ok}"
    );
    assert!(
        probe_ok["rtt_ms"]
            .as_f64()
            .is_some_and(|ms| ms >= 0.0 && ms < 2000.0),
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

// ---------------------------------------------------------------------------
// 7. Regression Tests for All 8 Protocol, Memory, Security & ARQ Findings
// ---------------------------------------------------------------------------

#[test]
fn finding1_tr06_1_range_nack_wire_encoding_and_incremental_non_allocating_processing() {
    // 1. Verify exact VSF TR-06-1 §5.3.2 Figure 5 wire layout:
    //    bytes 0..4: V=2, P=0, subtype=0 (0x80), PT=204 (0xCC), length = 2 + N (words)
    //    bytes 4..8: SSRC of media packet source (no extra media_ssrc word after "RIST")
    //    bytes 8..12: ASCII "RIST"
    //    bytes 12..: 4-byte (start: u16, additional: u16) range records directly.
    let ssrc = 0x1020_3040u32;
    let ranges = vec![
        RangeNackEntry {
            start: 100,
            additional: 2,
        },
        RangeNackEntry {
            start: 65535,
            additional: 1,
        },
    ];
    let wire = encode_compound_rtcp(&[RtcpPacket::NackRange {
        ssrc,
        ranges: ranges.clone(),
    }])
    .expect("encode TR-06-1 Range NACK");
    assert_eq!(
        wire.len(),
        12 + 2 * 4,
        "TR-06-1 Range NACK must be 12 + 4*N bytes"
    );
    assert_eq!(wire[0], 0x80); // V=2, P=0, subtype=0
    assert_eq!(wire[1], 204); // PT=APP
    assert_eq!(u16::from_be_bytes([wire[2], wire[3]]), 2 + 2); // length = 2 + N
    assert_eq!(
        u32::from_be_bytes([wire[4], wire[5], wire[6], wire[7]]),
        ssrc
    );
    assert_eq!(&wire[8..12], b"RIST");
    assert_eq!(u16::from_be_bytes([wire[12], wire[13]]), 100);
    assert_eq!(u16::from_be_bytes([wire[14], wire[15]]), 2);
    assert_eq!(u16::from_be_bytes([wire[16], wire[17]]), 65535);
    assert_eq!(u16::from_be_bytes([wire[18], wire[19]]), 1);
    let decoded = decode_compound_rtcp(&wire).expect("decode TR-06-1 Range NACK");
    assert_eq!(decoded, vec![RtcpPacket::NackRange { ssrc, ranges }]);

    // 2. Encoder enforces VSF TR-06-1 §5.3.2.2 (max 16 range requests per Range NACK APP packet),
    //    and an adversarial ~60 KB compound UDP control packet carrying 800 conformant 16-entry
    //    full-span Range NACK packets (12,800 full-span entries, ~1.6 GB if naively expanded!)
    //    sent over real UDP to a live Simple Profile sender retaining 8 real MPEG-TS packets
    //    must complete quickly with bounded memory and retransmit each of the 8 packets ONCE!
    let seventeen_ranges: Vec<RangeNackEntry> = (0..17u16)
        .map(|i| RangeNackEntry {
            start: i * 2,
            additional: 0,
        })
        .collect();
    let over_limit_err = encode_compound_rtcp(&[RtcpPacket::NackRange {
        ssrc,
        ranges: seventeen_ranges,
    }])
    .expect_err("encode_compound_rtcp must reject > 16 Range NACK entries per TR-06-1 §5.3.2.2");
    assert!(
        over_limit_err.contains("16"),
        "expected 16-entry TR-06-1 error, got: {over_limit_err}"
    );
    let huge_ranges: Vec<RangeNackEntry> = (0..14_000)
        .map(|i| RangeNackEntry {
            start: (i % 65_536) as u16,
            additional: u16::MAX,
        })
        .collect();
    assert!(
        encode_compound_rtcp(&[RtcpPacket::NackRange {
            ssrc,
            ranges: huge_ranges,
        }])
        .is_err(),
        "encode_compound_rtcp must reject 14,000-entry single Range NACK packet"
    );

    let port = reserve_even_udp_port();
    let recv_rtp_addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let recv_rtcp_addr: SocketAddr = format!("127.0.0.1:{}", port + 1).parse().unwrap();
    let raw_rtp = UdpSocket::bind(recv_rtp_addr).unwrap();
    let raw_rtcp = UdpSocket::bind(recv_rtcp_addr).unwrap();
    raw_rtp.set_nonblocking(true).unwrap();
    raw_rtcp.set_nonblocking(true).unwrap();

    let mut cfg = RistConfig::default();
    cfg.profile = RistProfile::Simple;
    cfg.buffer_ms = 200;
    cfg.rtcp_interval_ms = 50;
    let mut sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(recv_rtp_addr),
        cfg,
    )
    .unwrap();
    let sender_rtcp = sender.local_rtcp_addr().unwrap();

    for i in 1..=8u16 {
        let mut ts = vec![0x47u8; 188];
        ts[1] = i as u8;
        sender
            .send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 3000, i == 8, &ts)
            .unwrap();
    }
    // Drain the 8 original RTP packets from raw_rtp.
    let mut buf = [0u8; 65_535];
    let mut orig_seen = 0usize;
    let drain_deadline = Instant::now() + Duration::from_millis(500);
    while orig_seen < 8 && Instant::now() < drain_deadline {
        if raw_rtp.recv_from(&mut buf).is_ok() {
            orig_seen += 1;
        } else {
            thread::sleep(Duration::from_millis(1));
        }
    }
    assert_eq!(orig_seen, 8);

    // Construct a ~60.8 KB compound RTCP datagram with 800 TR-06-1-compliant 16-entry
    // Range NACK APP packets (= 12,800 full-span entries).
    let attack_packets: Vec<RtcpPacket> = (0..800u32)
        .map(|chunk_idx| RtcpPacket::NackRange {
            ssrc: sender.ssrc(),
            ranges: (0..RIST_MAX_RANGE_NACK_ENTRIES)
                .map(|j| RangeNackEntry {
                    start: ((chunk_idx as usize * RIST_MAX_RANGE_NACK_ENTRIES + j) % 65_536) as u16,
                    additional: u16::MAX,
                })
                .collect(),
        })
        .collect();
    let attack_rtcp = encode_compound_rtcp(&attack_packets).unwrap();
    assert!(attack_rtcp.len() > 50_000 && attack_rtcp.len() < 65_000);
    raw_rtcp.send_to(&attack_rtcp, sender_rtcp).unwrap();

    let t0 = Instant::now();
    for _ in 0..20 {
        sender.pump().unwrap();
        if sender.stats().retransmitted_packets >= 8 {
            break;
        }
        thread::sleep(Duration::from_millis(2));
    }
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "incremental Range NACK processing took too long: {elapsed:?}"
    );
    assert_eq!(
        sender.stats().retransmitted_packets,
        8,
        "each of the 8 retained packets must be retransmitted exactly once, got {:?}",
        sender.stats()
    );
}

#[test]
fn receiver_splits_disjoint_range_nacks_at_tr06_1_16_entry_limit_and_recovers() {
    // 1. Wire-level proof over real loopback UDP: 25 disjoint missing packets (2, 4, ..., 50)
    //    must be split into compliant Range NACK APP packets of <= 16 entries each.
    let rx_port = reserve_even_udp_port();
    let rx_rtp_addr: SocketAddr = format!("127.0.0.1:{rx_port}").parse().unwrap();
    let tx_port = reserve_even_udp_port();
    let tx_rtp_addr: SocketAddr = format!("127.0.0.1:{tx_port}").parse().unwrap();
    let tx_rtcp_addr: SocketAddr = format!("127.0.0.1:{}", tx_port + 1).parse().unwrap();

    let raw_tx_rtp = UdpSocket::bind(tx_rtp_addr).unwrap();
    let raw_tx_rtcp = UdpSocket::bind(tx_rtcp_addr).unwrap();
    raw_tx_rtcp.set_nonblocking(true).unwrap();

    let mut rx_cfg = RistConfig::default();
    rx_cfg.profile = RistProfile::Simple;
    rx_cfg.nack_mode = NackMode::Range;
    rx_cfg.buffer_ms = 250;
    rx_cfg.nack_interval_ms = 200;
    rx_cfg.rtcp_interval_ms = 50;
    let mut receiver =
        RistReceiver::open(RistRole::Listener, rx_rtp_addr, Some(tx_rtp_addr), rx_cfg).unwrap();

    let dropped: BTreeSet<u16> = (1..=25u16).map(|k| k * 2).collect(); // 25 disjoint gaps
    let media_ssrc = 0x2244_6688u32;
    for seq in 1..=55u16 {
        if dropped.contains(&seq) {
            continue;
        }
        let wire = RtpPacket::new(
            RTP_PT_MPEG_TS,
            seq,
            u32::from(seq) * 3000,
            media_ssrc,
            seq == 55,
            vec![0x47; 188],
        )
        .encode()
        .unwrap();
        raw_tx_rtp.send_to(&wire, rx_rtp_addr).unwrap();
    }

    let _ = receiver.receive_rtp(Duration::from_millis(60)).unwrap();

    let mut observed_nack_packets = Vec::new();
    let mut observed_seqs = BTreeSet::new();
    let mut buf = [0u8; 4096];
    let deadline = Instant::now() + Duration::from_millis(300);
    while Instant::now() < deadline {
        match raw_tx_rtcp.recv_from(&mut buf) {
            Ok((n, _)) => {
                let decoded = decode_compound_rtcp(&buf[..n]).expect("valid compound RTCP");
                for pkt in decoded {
                    if let RtcpPacket::NackRange { ranges, .. } = pkt {
                        assert!(
                            !ranges.is_empty() && ranges.len() <= RIST_MAX_RANGE_NACK_ENTRIES,
                            "TR-06-1 §5.3.2.2 forbids > 16 Range NACK entries per packet, got {}",
                            ranges.len()
                        );
                        for r in &ranges {
                            for s in r.expand() {
                                observed_seqs.insert(s);
                            }
                        }
                        observed_nack_packets.push(ranges.len());
                    }
                }
                if observed_seqs == dropped {
                    break;
                }
            }
            Err(_) => {
                let _ = receiver.receive_rtp(Duration::from_millis(5)).unwrap();
                thread::sleep(Duration::from_millis(5));
            }
        }
    }
    assert!(
        observed_nack_packets.len() >= 2,
        "25 disjoint missing ranges must be split across >= 2 Range NACK packets, got {observed_nack_packets:?}"
    );
    assert_eq!(
        observed_seqs, dropped,
        "split Range NACK packets must cover all 25 disjoint missing sequences"
    );

    // 2. End-to-end recovery over real loopback UDP with 25 disjoint drops for Range & Both modes.
    for mode in [NackMode::Range, NackMode::Both] {
        let port = reserve_even_udp_port();
        let recv_addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        let mut cfg = RistConfig::default();
        cfg.profile = RistProfile::Simple;
        cfg.nack_mode = mode;
        cfg.buffer_ms = 250;
        cfg.nack_interval_ms = 40;
        cfg.rtcp_interval_ms = 50;

        let mut rx = RistReceiver::open(RistRole::Listener, recv_addr, None, cfg.clone()).unwrap();
        let proxy = TestUdpLossProxy::start_simple(recv_addr, dropped.iter().copied());
        let mut tx = RistSender::open(
            RistRole::Caller,
            "127.0.0.1:0".parse().unwrap(),
            Some(proxy.addr()),
            cfg,
        )
        .unwrap();

        let total = 55u16;
        let mut got = Vec::new();
        let started = Instant::now();
        for i in 1..=total {
            let mut ts = vec![0x47u8; 188];
            ts[1] = i as u8;
            tx.send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 3000, i == total, &ts)
                .unwrap();
            got.extend(rx.receive_rtp(Duration::from_millis(2)).unwrap());
            tx.pump().unwrap();
        }
        while got.len() < total as usize && started.elapsed() < Duration::from_secs(4) {
            tx.pump().unwrap();
            got.extend(rx.receive_rtp(Duration::from_millis(10)).unwrap());
        }
        let seqs: Vec<u16> = got.iter().map(|p| p.sequence).collect();
        assert_eq!(
            seqs,
            (1..=total).collect::<Vec<u16>>(),
            "all 55 packets including 25 disjoint gaps must recover in order for {mode:?}"
        );
        assert!(rx.stats().nacks_sent >= 2);
        assert!(tx.stats().retransmitted_packets >= 25);
    }
}

#[test]
fn finding2_message_reassembler_accounts_bytes_and_expires_incomplete_messages() {
    // 1. Unit verification of byte accounting, duplicate fragment updates, eviction, and age expiration.
    let mut r = MessageReassembler::with_limits(64, 500, 100); // max 500 bytes, 100 ms timeout
    let f1 = fragment_message(1, &vec![0xAA; 200], 108).unwrap(); // 2 fragments of 100 bytes each
    let f2 = fragment_message(2, &vec![0xBB; 300], 108).unwrap(); // 3 fragments of 100 bytes each
    let f3 = fragment_message(3, &vec![0xCC; 300], 108).unwrap(); // 3 fragments of 100 bytes each

    // Push first fragment of msg 1 (100 bytes) at t=0.
    assert!(r.push_at(&f1[0], 0).unwrap().is_none());
    assert_eq!(r.buffered_bytes(), 100);
    assert_eq!(r.in_flight_count(), 1);

    // Duplicate fragment of msg 1 must NOT double-count bytes.
    assert!(r.push_at(&f1[0], 10_000).unwrap().is_none());
    assert_eq!(r.buffered_bytes(), 100);

    // Push 2 fragments of msg 2 (200 bytes) at t=20ms -> total 300 bytes.
    assert!(r.push_at(&f2[0], 20_000).unwrap().is_none());
    assert!(r.push_at(&f2[1], 25_000).unwrap().is_none());
    assert_eq!(r.buffered_bytes(), 300);
    assert_eq!(r.in_flight_count(), 2);

    // Push 2 fragments of msg 3 (200 bytes) at t=30ms -> total 500 bytes (exact ceiling).
    assert!(r.push_at(&f3[0], 30_000).unwrap().is_none());
    assert!(r.push_at(&f3[1], 35_000).unwrap().is_none());
    assert_eq!(r.buffered_bytes(), 500);
    assert_eq!(r.in_flight_count(), 3);

    // Pushing 100-byte fragment of msg 4 at t=40ms exceeds 500-byte limit -> evicts oldest (msg 1).
    let f4 = fragment_message(4, &vec![0xDD; 200], 108).unwrap();
    assert!(r.push_at(&f4[0], 40_000).unwrap().is_none());
    assert!(r.buffered_bytes() <= 500);
    assert_eq!(r.buffered_bytes(), 500);
    assert_eq!(r.evicted_messages(), 1);

    // Advance clock to t=130ms: msg 2 (created at 20ms, age 110ms >= 100ms) and msg 3
    // (created at 30ms, age 100ms >= 100ms) expire; msg 4 (created at 40ms, age 90ms) stays!
    let expired = r.expire(130_000);
    assert_eq!(expired, 2);
    assert_eq!(r.expired_messages(), 2);
    assert_eq!(r.in_flight_count(), 1);
    assert_eq!(r.buffered_bytes(), 100);

    // Completing msg 4 frees its buffered bytes back to zero.
    let (id, payload) = r
        .push_at(&f4[1], 135_000)
        .unwrap()
        .expect("msg 4 completes");
    assert_eq!(id, 4);
    assert_eq!(payload, vec![0xDD; 200]);
    assert_eq!(r.buffered_bytes(), 0);
    assert_eq!(r.in_flight_count(), 0);

    // Oversized fragment beyond max_bytes is rejected cleanly.
    let big = fragment_message(5, &vec![0xEE; 600], 700).unwrap();
    assert!(r.push_at(&big[0], 140_000).is_err());

    // Uncapped / YOLO mode (0 bytes, 0 timeout) retains arbitrarily large messages without expiring.
    let mut yolo = MessageReassembler::with_limits(0, 0, 0);
    assert!(yolo.push_at(&f1[0], 0).unwrap().is_none());
    assert_eq!(yolo.expire(999_999_999), 0);
    assert_eq!(yolo.buffered_bytes(), 100);

    // 2. Real UDP receiver test: incomplete message expires after configured `reassembly_timeout_ms`.
    let mut rx_cfg = RistConfig::default();
    rx_cfg.profile = RistProfile::Main;
    rx_cfg.buffer_ms = 0;
    rx_cfg.reassembly_max_bytes = 2048;
    rx_cfg.reassembly_timeout_ms = 80;
    let mut receiver = RistReceiver::open(
        RistRole::Listener,
        "127.0.0.1:0".parse().unwrap(),
        None,
        rx_cfg.clone(),
    )
    .unwrap();
    let recv_addr = receiver.local_addr().unwrap();
    let mut sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(recv_addr),
        rx_cfg,
    )
    .unwrap();
    let orphan_frags = fragment_message(77, &vec![0x55; 400], 208).unwrap();
    // Send ONLY fragment 0 of 2.
    sender
        .send_rtp_payload(RTP_PT_STREAM_MESSAGE, 900, false, &orphan_frags[0])
        .unwrap();
    let _ = receiver
        .receive_messages(Duration::from_millis(25))
        .unwrap();
    assert_eq!(receiver.reassembler_in_flight(), 1);
    assert_eq!(receiver.reassembler_buffered_bytes(), 200);

    // Wait past reassembly_timeout_ms (80 ms) and poll again -> expired & freed!
    thread::sleep(Duration::from_millis(100));
    let _ = receiver
        .receive_messages(Duration::from_millis(10))
        .unwrap();
    assert_eq!(receiver.reassembler_in_flight(), 0);
    assert_eq!(receiver.reassembler_buffered_bytes(), 0);
}

#[test]
fn finding3_invalid_rist_url_errors_never_echo_passphrases_or_credentials() {
    // Whole userinfo (both username and password) must be redacted while preserving
    // the leading `@` listener marker.
    assert_eq!(
        redact_rist_url("rist://operator:RIST_AUDIT_SECRET_543@127.0.0.1:1968"),
        "rist://<redacted>@127.0.0.1:1968"
    );
    assert_eq!(
        redact_rist_url("rist://solo_account_user@127.0.0.1:1968"),
        "rist://<redacted>@127.0.0.1:1968"
    );
    assert_eq!(
        redact_rist_url("rist://@0.0.0.0:1968"),
        "rist://@0.0.0.0:1968"
    );

    let cases = [
        (
            "http://127.0.0.1:1968?secret=ULTRA_SECRET_TOKEN_1&passphrase=ULTRA_SECRET_TOKEN_2",
            &["ULTRA_SECRET_TOKEN_1", "ULTRA_SECRET_TOKEN_2"][..],
        ),
        (
            "rist://operator:ULTRA_SECRET_TOKEN_3@127.0.0.1:1968?profile=main",
            &["operator", "ULTRA_SECRET_TOKEN_3"][..],
        ),
        (
            "rist://solo_account_user@127.0.0.1:1968?profile=main",
            &["solo_account_user"][..],
        ),
        (
            "rist://127.0.0.1:notaport&secret=ULTRA_SECRET_TOKEN_4",
            &["ULTRA_SECRET_TOKEN_4"][..],
        ),
        (
            "rist://127.0.0.1:1968?profile=bogussecret=ULTRA_SECRET_TOKEN_5",
            &["ULTRA_SECRET_TOKEN_5"][..],
        ),
        (
            "rist://127.0.0.1:1968?buffer=nan;passphrase=ULTRA_SECRET_TOKEN_6",
            &["ULTRA_SECRET_TOKEN_6"][..],
        ),
    ];

    for (raw_url, secrets) in cases {
        let err = RistUrl::parse(raw_url).expect_err(&format!("must reject {raw_url}"));
        for secret in secrets {
            assert!(
                !err.contains(secret),
                "RistUrl::parse error leaked secret '{secret}': {err}"
            );
        }
        let op_err = operation(&json!({
            "action": "inspect",
            "url": raw_url
        }))
        .expect_err("operation inspect must reject invalid url");
        for secret in secrets {
            assert!(
                !op_err.contains(secret),
                "transport_rist operation error leaked secret '{secret}': {op_err}"
            );
        }
    }
}

#[test]
fn finding4_main_profile_startup_keepalive_burst_independent_periodic_and_idle_peer() {
    // 1. Verify protocol-compliant TR-06-2 defaults.
    let def = RistConfig::default();
    assert_eq!(def.keepalive_ms, 1_000);
    assert_eq!(def.keepalive_startup_burst, 3);
    assert_eq!(def.keepalive_startup_interval_ms, 100);
    assert_eq!(def.peer_idle_timeout_ms, 60_000);

    // 2. Startup burst + periodic keep-alives sent independently of RTP media using
    //    conformant TR-06-1/TR-06-2 timings (rtcp <= 100 ms, keepalive 1..=10 s, burst 3..=10).
    let raw_peer = UdpSocket::bind("127.0.0.1:0").unwrap();
    raw_peer.set_nonblocking(true).unwrap();
    let peer_addr = raw_peer.local_addr().unwrap();

    let mut cfg = RistConfig::default();
    cfg.profile = RistProfile::Main;
    cfg.keepalive_startup_burst = 3;
    cfg.keepalive_startup_interval_ms = 25;
    cfg.keepalive_ms = 1_000;
    cfg.rtcp_interval_ms = 50;
    let mut tx_tunnel_check = GreTunnel::new(&cfg).unwrap();

    let mut sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(peer_addr),
        cfg,
    )
    .unwrap();

    // Pump for 1,250 ms WITHOUT sending a single RTP packet!
    let mut ka_times = Vec::new();
    let start = Instant::now();
    let mut buf = [0u8; 2048];
    while start.elapsed() < Duration::from_millis(1_250) {
        sender.pump().unwrap();
        while let Ok((n, _)) = raw_peer.recv_from(&mut buf) {
            if let Ok(TunnelPayload::Keepalive { .. }) = tx_tunnel_check.unwrap(&buf[..n]) {
                ka_times.push(start.elapsed());
            }
        }
        thread::sleep(Duration::from_millis(5));
    }
    assert!(
        ka_times.len() >= 4,
        "Main profile must send 3 startup burst keep-alives plus periodic 1s keep-alive with zero RTP; saw {} at {:?}",
        ka_times.len(),
        ka_times
    );
    assert!(
        ka_times[2] < Duration::from_millis(160),
        "3-packet startup keep-alive burst must complete rapidly; times={ka_times:?}"
    );
    assert_eq!(sender.stats().packets_sent, 0);

    // 3. Idle peer timeout clears unresponsive Listener peer; Disconnect (D=1) acks and marks disconnected.
    let mut idle_cfg = RistConfig::default();
    idle_cfg.profile = RistProfile::Main;
    idle_cfg.keepalive_startup_burst = 3;
    idle_cfg.keepalive_startup_interval_ms = 15;
    idle_cfg.keepalive_ms = 1_000;
    idle_cfg.peer_idle_timeout_ms = 120;

    let mut rx = RistReceiver::open(
        RistRole::Listener,
        "127.0.0.1:0".parse().unwrap(),
        None,
        idle_cfg.clone(),
    )
    .unwrap();
    let rx_addr = rx.local_addr().unwrap();
    let mut tx = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(rx_addr),
        idle_cfg.clone(),
    )
    .unwrap();

    // Establish live session via keep-alives.
    for _ in 0..10 {
        tx.pump().unwrap();
        let _ = rx.receive_rtp(Duration::from_millis(10)).unwrap();
        if rx.is_peer_connected() && tx.is_peer_connected() {
            break;
        }
    }
    assert!(
        rx.is_peer_connected(),
        "listener must become connected after client keep-alive"
    );
    assert!(
        tx.is_peer_connected(),
        "caller must become connected after server keep-alive"
    );

    // Silence the caller completely and let peer_idle_timeout_ms (120 ms) elapse on listener.
    drop(tx);
    let wait_start = Instant::now();
    while wait_start.elapsed() < Duration::from_millis(300) {
        let _ = rx.receive_rtp(Duration::from_millis(15)).unwrap();
        if rx.is_peer_idle_timed_out() {
            break;
        }
    }
    assert!(
        rx.is_peer_idle_timed_out(),
        "idle listener peer must time out"
    );
    assert!(!rx.is_peer_connected());
    assert!(
        rx.peer_addr().is_none(),
        "listener must drop idle peer session"
    );
    assert!(rx.stats().peer_timeouts >= 1);

    // Reconnect a new caller, then tear down explicitly via D=1 disconnect Keep-Alive.
    let mut tx2 = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(rx_addr),
        idle_cfg,
    )
    .unwrap();
    for _ in 0..10 {
        tx2.pump().unwrap();
        let _ = rx.receive_rtp(Duration::from_millis(10)).unwrap();
        if rx.is_peer_connected() {
            break;
        }
    }
    assert!(
        rx.is_peer_connected(),
        "listener must accept peer reconnection after idle timeout"
    );
    tx2.send_disconnect().unwrap();
    for _ in 0..10 {
        let _ = rx.receive_rtp(Duration::from_millis(10)).unwrap();
        tx2.pump().unwrap();
        if rx.peer_disconnected() && tx2.peer_disconnected() {
            break;
        }
    }
    assert!(
        rx.peer_disconnected(),
        "listener must observe peer D=1 disconnect"
    );
    assert!(
        tx2.peer_disconnected(),
        "caller must observe listener D=1 disconnect ack"
    );
}

#[test]
fn finding5_full_datagram_mode_writes_configured_tunnel_addresses_and_preserves_decoded_addrs() {
    use std::net::Ipv4Addr;

    // Default tunnel addresses must NOT be loopback (127.0.0.1).
    let def = RistConfig::default();
    assert!(
        !def.tunnel_src_ip.is_loopback(),
        "default tunnel_src_ip must not be loopback"
    );
    assert!(
        !def.tunnel_dst_ip.is_loopback(),
        "default tunnel_dst_ip must not be loopback"
    );

    let custom_src = Ipv4Addr::new(192, 0, 2, 10);
    let custom_dst = Ipv4Addr::new(198, 51, 100, 20);
    let mut cfg = RistConfig::default();
    cfg.profile = RistProfile::Main;
    cfg.tunnel_mode = TunnelMode::Ipv4Udp;
    cfg.tunnel_src_ip = custom_src;
    cfg.tunnel_dst_ip = custom_dst;

    let mut tx_tunnel = GreTunnel::new(&cfg).unwrap();
    let mut rx_tunnel = GreTunnel::new(&cfg).unwrap();
    let rtp = RtpPacket::new(
        RTP_PT_MPEG_TS,
        1,
        90_000,
        0x4444_0000,
        true,
        vec![0x47; 188],
    )
    .encode()
    .unwrap();
    let wire = tx_tunnel.wrap_rtp(&rtp).unwrap();
    // GRE header without key (S=1, RV=010) is 8 bytes; inner IPv4 header starts at byte 8.
    assert_eq!(u16::from_be_bytes([wire[2], wire[3]]), GRE_PROTO_IPV4);
    assert_eq!(
        &wire[8 + 12..8 + 16],
        &custom_src.octets(),
        "IPv4 src must be configured tunnel_src_ip"
    );
    assert_eq!(
        &wire[8 + 16..8 + 20],
        &custom_dst.octets(),
        "IPv4 dst must be configured tunnel_dst_ip"
    );

    match rx_tunnel.unwrap(&wire).unwrap() {
        TunnelPayload::Rtp {
            src_ip,
            dst_ip,
            data,
            ..
        } => {
            assert_eq!(src_ip, Some(custom_src));
            assert_eq!(dst_ip, Some(custom_dst));
            assert_eq!(data, rtp);
        }
        other => panic!("expected Rtp, got {other:?}"),
    }
    assert_eq!(
        rx_tunnel.last_peer_tunnel_addrs(),
        Some((custom_src, custom_dst))
    );

    // Verify end-to-end over real loopback UDP with AES-256 encryption.
    cfg.encryption = RistEncryption::Aes256;
    cfg.passphrase = "full-datagram-addr-secret".to_string();
    cfg.pbkdf2_iterations = 64;
    cfg.buffer_ms = 0;

    let mut rx_cfg = cfg.clone();
    rx_cfg.tunnel_src_ip = custom_dst;
    rx_cfg.tunnel_dst_ip = custom_src;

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
        cfg,
    )
    .unwrap();

    sender
        .send_rtp_payload(RTP_PT_MPEG_TS, 90_000, true, &vec![0x47; 188])
        .unwrap();
    let pkts = receiver.receive_rtp(Duration::from_millis(80)).unwrap();
    assert_eq!(pkts.len(), 1);
    assert_eq!(
        receiver.peer_tunnel_addrs(),
        Some((custom_src, custom_dst)),
        "receiver must preserve decoded Full Datagram inner IPv4 addresses"
    );
}

#[test]
fn finding6_simple_profile_rtcp_continues_while_media_paused_with_compliant_cadence() {
    // VSF TR-06-1 §5.2.1 requires RTCP interval <= 100 ms; default 50 ms provides jitter headroom.
    assert_eq!(RistConfig::default().rtcp_interval_ms, 50);
    assert!(RistConfig::default().rtcp_interval_ms <= 100);

    let port = reserve_even_udp_port();
    let recv_addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();

    let mut cfg = RistConfig::default();
    cfg.profile = RistProfile::Simple;
    cfg.buffer_ms = 0;
    // Use default protocol-compliant cadence (50 ms).
    let mut receiver =
        RistReceiver::open(RistRole::Listener, recv_addr, None, cfg.clone()).unwrap();
    let mut sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(recv_addr),
        cfg,
    )
    .unwrap();

    // Send 3 packets then pause media completely!
    for i in 1..=3u16 {
        sender
            .send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 3000, false, &vec![0x47; 188])
            .unwrap();
        let _ = receiver.receive_rtp(Duration::from_millis(5)).unwrap();
    }
    let tx_rtcp_before = sender.stats().rtcp_sent;
    let rx_rtcp_before = receiver.stats().rtcp_sent;
    let pkts_before = sender.stats().packets_sent;

    // Media paused for 240 ms while both sides pump control traffic.
    let pause_start = Instant::now();
    while pause_start.elapsed() < Duration::from_millis(240) {
        sender.pump().unwrap();
        let _ = receiver.receive_rtp(Duration::from_millis(10)).unwrap();
    }

    assert_eq!(
        sender.stats().packets_sent,
        pkts_before,
        "no media sent during pause"
    );
    let tx_delta = sender.stats().rtcp_sent.saturating_sub(tx_rtcp_before);
    let rx_delta = receiver.stats().rtcp_sent.saturating_sub(rx_rtcp_before);
    assert!(
        tx_delta >= 3,
        "Simple profile sender RTCP must continue at <=100ms cadence while media pauses (sent {tx_delta} in 240ms)"
    );
    assert!(
        rx_delta >= 3,
        "Simple profile receiver RTCP must continue at <=100ms cadence while media pauses (sent {rx_delta} in 240ms)"
    );
    assert!(sender.stats().rtcp_received >= 3);
    assert!(receiver.stats().rtcp_received >= 3);
}

#[test]
fn finding7_nack_mode_both_deduplicates_retransmissions_over_real_udp() {
    let port = reserve_even_udp_port();
    let recv_addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();

    let mut cfg = RistConfig::default();
    cfg.profile = RistProfile::Simple;
    cfg.nack_mode = NackMode::Both;
    cfg.buffer_ms = 120;
    cfg.nack_interval_ms = 200; // long enough that only 1 NACK round fires for each dropped packet
    cfg.rtcp_interval_ms = 50;

    let mut receiver =
        RistReceiver::open(RistRole::Listener, recv_addr, None, cfg.clone()).unwrap();
    let proxy = TestUdpLossProxy::start_simple(recv_addr, [3, 4, 5, 11]);
    let mut sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(proxy.addr()),
        cfg,
    )
    .unwrap();

    let total = 20u16;
    let mut got = Vec::new();
    let started = Instant::now();
    for i in 1..=total {
        let mut ts = vec![0x47u8; 188];
        ts[1] = i as u8;
        sender
            .send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 3000, i == total, &ts)
            .unwrap();
        got.extend(receiver.receive_rtp(Duration::from_millis(5)).unwrap());
        sender.pump().unwrap();
    }
    while got.len() < total as usize && started.elapsed() < Duration::from_secs(3) {
        sender.pump().unwrap();
        got.extend(receiver.receive_rtp(Duration::from_millis(10)).unwrap());
    }

    let seqs: Vec<u16> = got.iter().map(|p| p.sequence).collect();
    assert_eq!(seqs, (1..=total).collect::<Vec<u16>>());
    assert_eq!(
        sender.stats().retransmitted_packets,
        4,
        "NackMode::Both must deduplicate Range+Bitmask and retransmit each lost packet once, got {:?}",
        sender.stats()
    );
    assert_eq!(
        receiver.stats().duplicate_packets,
        0,
        "deduplicated NackMode::Both must produce zero duplicate packets, got {:?}",
        receiver.stats()
    );
}

#[test]
fn finding8_sender_reports_count_rtp_payload_octets_not_wire_bytes() {
    for profile in [RistProfile::Simple, RistProfile::Main] {
        let port = reserve_even_udp_port();
        let rtp_addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        let rtcp_addr: SocketAddr = format!("127.0.0.1:{}", port + 1).parse().unwrap();

        let raw_rtp = UdpSocket::bind(rtp_addr).unwrap();
        raw_rtp.set_nonblocking(true).unwrap();
        let raw_rtcp = if profile == RistProfile::Simple {
            let s = UdpSocket::bind(rtcp_addr).unwrap();
            s.set_nonblocking(true).unwrap();
            Some(s)
        } else {
            None
        };

        let mut cfg = RistConfig::default();
        cfg.profile = profile;
        cfg.rtcp_interval_ms = 20;
        if profile == RistProfile::Main {
            cfg.encryption = RistEncryption::Aes256;
            cfg.passphrase = "sr-octet-count-secret".to_string();
            cfg.pbkdf2_iterations = 64;
        }
        let mut rx_tunnel = if profile == RistProfile::Main {
            Some(GreTunnel::new(&cfg).unwrap())
        } else {
            None
        };

        let mut sender = RistSender::open(
            RistRole::Caller,
            "127.0.0.1:0".parse().unwrap(),
            Some(rtp_addr),
            cfg,
        )
        .unwrap();

        // Send 5 packets with distinct known RTP payload sizes.
        let sizes = [188usize, 376, 564, 188, 376];
        let expected_octets: u32 = sizes.iter().map(|&n| n as u32).sum(); // 1,692 payload octets
        for (idx, &sz) in sizes.iter().enumerate() {
            sender
                .send_rtp_payload(
                    RTP_PT_MPEG_TS,
                    ((idx + 1) as u32) * 3000,
                    false,
                    &vec![0x47; sz],
                )
                .unwrap();
        }
        assert_eq!(sender.rtp_payload_octets_sent(), u64::from(expected_octets));
        assert!(
            sender.stats().bytes_sent > u64::from(expected_octets),
            "wire bytes must exceed RTP payload octets"
        );

        // Wait past rtcp_interval_ms so a fresh Sender Report containing all 5 packets is emitted.
        thread::sleep(Duration::from_millis(35));
        sender.pump().unwrap();

        let mut observed_sr: Option<(u32, u32)> = None;
        let mut buf = [0u8; 65_535];
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline {
            let sock = raw_rtcp.as_ref().unwrap_or(&raw_rtp);
            match sock.recv_from(&mut buf) {
                Ok((n, _)) => {
                    let rtcp_bytes = if let Some(ref mut tunnel) = rx_tunnel {
                        match tunnel.unwrap(&buf[..n]) {
                            Ok(TunnelPayload::Rtcp { data, .. }) => data,
                            _ => continue,
                        }
                    } else {
                        buf[..n].to_vec()
                    };
                    if let Ok(pkts) = decode_compound_rtcp(&rtcp_bytes) {
                        for p in pkts {
                            if let RtcpPacket::SenderReport {
                                packet_count,
                                octet_count,
                                ..
                            } = p
                            {
                                if packet_count == sizes.len() as u32 {
                                    observed_sr = Some((packet_count, octet_count));
                                }
                            }
                        }
                    }
                    if observed_sr.is_some() {
                        break;
                    }
                }
                Err(_) => {
                    sender.pump().unwrap();
                    thread::sleep(Duration::from_millis(5));
                }
            }
        }

        let (pkt_cnt, oct_cnt) = observed_sr.unwrap_or_else(|| {
            panic!("did not observe RTCP SenderReport with 5 packets for profile {profile:?}")
        });
        assert_eq!(pkt_cnt, 5);
        assert_eq!(
            oct_cnt, expected_octets,
            "RTCP SenderReport octet_count ({oct_cnt}) for {profile:?} must equal RTP payload octets ({expected_octets}), not wire bytes ({})",
            sender.stats().bytes_sent
        );
    }
}

#[test]
fn protocol_conformance_rejects_nonconformant_rtcp_keepalive_and_burst_consistently() {
    // Valid boundary values pass core validate(), URL parsing, and operation("inspect").
    for (rtcp, ka, burst) in [(1, 1_000, 3), (50, 5_000, 6), (100, 10_000, 10)] {
        let mut cfg = RistConfig::default();
        cfg.rtcp_interval_ms = rtcp;
        cfg.keepalive_ms = ka;
        cfg.keepalive_startup_burst = burst;
        cfg.validate()
            .unwrap_or_else(|e| panic!("expected ({rtcp},{ka},{burst}) valid: {e}"));

        let url = format!(
            "rist://127.0.0.1:1968?rtcp_interval_ms={rtcp}&keepalive_ms={ka}&keepalive_startup_burst={burst}"
        );
        let parsed = RistUrl::parse(&url).unwrap();
        assert_eq!(parsed.rtcp_interval_ms, Some(rtcp));
        assert_eq!(parsed.keepalive_ms, Some(ka));
        assert_eq!(parsed.keepalive_startup_burst, Some(burst));

        let inspected = operation(&json!({
            "action": "inspect",
            "rtcp_interval_ms": rtcp,
            "keepalive_ms": ka,
            "keepalive_startup_burst": burst
        }))
        .unwrap();
        assert_eq!(inspected["config"]["rtcp_interval_ms"], json!(rtcp));
        assert_eq!(inspected["config"]["keepalive_ms"], json!(ka));
        assert_eq!(inspected["config"]["keepalive_startup_burst"], json!(burst));
    }

    // Invalid values outside TR-06-1 §5.2.1 (1..=100) and TR-06-2 §5.6.2 (1000..=10000, 3..=10).
    for bad_rtcp in [0u32, 101, 500] {
        let mut cfg = RistConfig::default();
        cfg.rtcp_interval_ms = bad_rtcp;
        assert!(
            cfg.validate().is_err(),
            "rtcp_interval_ms={bad_rtcp} must fail"
        );
        assert!(RistUrl::parse(&format!(
            "rist://127.0.0.1:1968?rtcp_interval_ms={bad_rtcp}"
        ))
        .is_err());
        assert!(operation(&json!({"action": "inspect", "rtcp_interval_ms": bad_rtcp})).is_err());
    }
    for bad_ka in [0u32, 40, 999, 10_001, 30_000] {
        let mut cfg = RistConfig::default();
        cfg.keepalive_ms = bad_ka;
        assert!(cfg.validate().is_err(), "keepalive_ms={bad_ka} must fail");
        assert!(RistUrl::parse(&format!("rist://127.0.0.1:1968?keepalive_ms={bad_ka}")).is_err());
        assert!(operation(&json!({"action": "inspect", "keepalive_ms": bad_ka})).is_err());
    }
    for bad_burst in [0u32, 1, 2, 11, 20] {
        let mut cfg = RistConfig::default();
        cfg.keepalive_startup_burst = bad_burst;
        assert!(
            cfg.validate().is_err(),
            "keepalive_startup_burst={bad_burst} must fail"
        );
        assert!(RistUrl::parse(&format!(
            "rist://127.0.0.1:1968?keepalive_startup_burst={bad_burst}"
        ))
        .is_err());
        assert!(
            operation(&json!({"action": "inspect", "keepalive_startup_burst": bad_burst})).is_err()
        );
    }
}

#[test]
fn configurable_send_drain_and_retry_horizon_never_cut_short_over_real_udp() {
    // 1. Unit verification of uncapped effective_drain_ms() and retry_horizon_ms().
    let def = RistConfig::default();
    assert_eq!(def.drain_ms, 0);
    assert_eq!(def.retry_horizon_ms(), 200);
    assert_eq!(def.effective_drain_ms(), 400);

    let mut long_retry = RistConfig::default();
    long_retry.buffer_ms = 200;
    long_retry.nack_interval_ms = 500;
    long_retry.max_retransmits = 6; // 3,000 ms retry horizon (> old 2,000 ms & 1,500 ms caps)
    assert_eq!(long_retry.retry_horizon_ms(), 3_000);
    assert_eq!(long_retry.effective_drain_ms(), 3_000);

    let mut big_buf = RistConfig::default();
    big_buf.buffer_ms = 2_500; // 5,000 ms 2x buffer
    assert_eq!(big_buf.effective_drain_ms(), 5_000);

    let mut explicit_drain = RistConfig::default();
    explicit_drain.drain_ms = 4_200;
    assert_eq!(explicit_drain.effective_drain_ms(), 4_200);

    let mut short_explicit = RistConfig::default();
    short_explicit.drain_ms = 80;
    assert_eq!(short_explicit.effective_drain_ms(), 80);

    // 2. Real loopback UDP live-send test: configure a 2,100 ms retry horizon (700 ms * 3,
    //    exceeding the old 1,500 ms live-send cap), drop initial packet 1 on the wire,
    //    wait 1,700 ms before sending a Range NACK, and verify live-send STILL retransmits
    //    packet 1 before BYE!
    {
        let port = reserve_even_udp_port();
        let recv_rtp_addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        let recv_rtcp_addr: SocketAddr = format!("127.0.0.1:{}", port + 1).parse().unwrap();
        let raw_rtp = UdpSocket::bind(recv_rtp_addr).unwrap();
        let raw_rtcp = UdpSocket::bind(recv_rtcp_addr).unwrap();
        raw_rtp.set_nonblocking(true).unwrap();
        raw_rtcp.set_nonblocking(true).unwrap();

        let tx_handle = thread::spawn(move || {
            operation(&json!({
                "action": "live-send",
                "profile": "simple",
                "role": "caller",
                "peer": recv_rtp_addr.to_string(),
                "buffer_ms": 200,
                "nack_interval_ms": 700,
                "max_retransmits": 3,
                "packets": [
                    {"kind": 1, "pts_ms": 0, "payload_base64": "AAAA"},
                    {"kind": 2, "pts_ms": 33, "payload_base64": "BBBB"}
                ]
            }))
        });

        let mut buf = [0u8; 4096];
        let mut sender_ssrc = None;
        let mut sender_rtcp_addr = None;
        let mut saw_orig_seq1 = false;
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(1) {
            if let Ok((n, _)) = raw_rtp.recv_from(&mut buf) {
                if let Ok(pkt) = RtpPacket::decode(&buf[..n]) {
                    sender_ssrc = Some(pkt.original_ssrc());
                    if pkt.sequence == 1 && !pkt.is_retransmission() {
                        saw_orig_seq1 = true;
                    }
                }
            }
            if let Ok((_, from)) = raw_rtcp.recv_from(&mut buf) {
                sender_rtcp_addr = Some(from);
            }
            if saw_orig_seq1 && sender_rtcp_addr.is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(saw_orig_seq1, "must receive initial RTP seq 1");
        let ssrc = sender_ssrc.expect("sender ssrc");
        let peer_rtcp = sender_rtcp_addr.expect("sender rtcp addr");

        // Wait 1,700 ms (past the old hidden 1,500 ms live-send drain ceiling!), then send Range NACK for seq 1.
        thread::sleep(Duration::from_millis(1_700));
        let nack_wire = encode_compound_rtcp(&[
            RtcpPacket::ReceiverReport {
                ssrc: 0x9988_7766,
                reports: Vec::new(),
            },
            RtcpPacket::Sdes {
                chunks: vec![(0x9988_7766, "late-nack-test".to_string())],
            },
            RtcpPacket::NackRange {
                ssrc,
                ranges: vec![RangeNackEntry {
                    start: 1,
                    additional: 0,
                }],
            },
        ])
        .unwrap();
        raw_rtcp.send_to(&nack_wire, peer_rtcp).unwrap();

        let mut saw_late_rtx = false;
        let rtx_deadline = Instant::now() + Duration::from_millis(800);
        while Instant::now() < rtx_deadline {
            if let Ok((n, _)) = raw_rtp.recv_from(&mut buf) {
                if let Ok(pkt) = RtpPacket::decode(&buf[..n]) {
                    if pkt.sequence == 1 && pkt.is_retransmission() {
                        saw_late_rtx = true;
                        break;
                    }
                }
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }
        let tx_res = tx_handle.join().unwrap().expect("live-send succeeds");
        assert_eq!(tx_res["drain_ms"], json!(2_100));
        assert!(
            saw_late_rtx,
            "live-send with 2,100 ms retry horizon must retransmit late NACK at 1,700 ms (not cut short at 1,500 ms)"
        );
    }

    // 3. Real loopback UDP file-send test: explicit `drain_ms = 2_300` (exceeding old 2,000 ms cap)
    //    must keep draining and answer a Range NACK sent at 2,100 ms before BYE!
    {
        let scratch = std::env::temp_dir().join(format!(
            "dl-rist-drain-file-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&scratch).unwrap();
        let src_file = scratch.join("payload.bin");
        std::fs::write(&src_file, vec![0x5Au8; 4096]).unwrap();

        let port = reserve_even_udp_port();
        let recv_rtp_addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        let recv_rtcp_addr: SocketAddr = format!("127.0.0.1:{}", port + 1).parse().unwrap();
        let raw_rtp = UdpSocket::bind(recv_rtp_addr).unwrap();
        let raw_rtcp = UdpSocket::bind(recv_rtcp_addr).unwrap();
        raw_rtp.set_nonblocking(true).unwrap();
        raw_rtcp.set_nonblocking(true).unwrap();

        let src_str = src_file.to_string_lossy().to_string();
        let tx_handle = thread::spawn(move || {
            operation(&json!({
                "action": "send",
                "profile": "simple",
                "role": "caller",
                "peer": recv_rtp_addr.to_string(),
                "source": src_str,
                "buffer_ms": 200,
                "drain_ms": 2_300
            }))
        });

        let mut buf = [0u8; 4096];
        let mut sender_ssrc = None;
        let mut sender_rtcp_addr = None;
        let mut saw_seq1 = false;
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(1) {
            if let Ok((n, _)) = raw_rtp.recv_from(&mut buf) {
                if let Ok(pkt) = RtpPacket::decode(&buf[..n]) {
                    sender_ssrc = Some(pkt.original_ssrc());
                    if pkt.sequence == 1 && !pkt.is_retransmission() {
                        saw_seq1 = true;
                    }
                }
            }
            if let Ok((_, from)) = raw_rtcp.recv_from(&mut buf) {
                sender_rtcp_addr = Some(from);
            }
            if saw_seq1 && sender_rtcp_addr.is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(saw_seq1, "must receive initial file RTP seq 1");
        let ssrc = sender_ssrc.expect("sender ssrc");
        let peer_rtcp = sender_rtcp_addr.expect("sender rtcp addr");

        // Wait 2,100 ms (past the old hidden 2,000 ms file-send ceiling!), then send Range NACK.
        thread::sleep(Duration::from_millis(2_100));
        let nack_wire = encode_compound_rtcp(&[
            RtcpPacket::ReceiverReport {
                ssrc: 0x8877_6655,
                reports: Vec::new(),
            },
            RtcpPacket::Sdes {
                chunks: vec![(0x8877_6655, "late-file-nack-test".to_string())],
            },
            RtcpPacket::NackRange {
                ssrc,
                ranges: vec![RangeNackEntry {
                    start: 1,
                    additional: 0,
                }],
            },
        ])
        .unwrap();
        raw_rtcp.send_to(&nack_wire, peer_rtcp).unwrap();

        let mut saw_late_rtx = false;
        let rtx_deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < rtx_deadline {
            if let Ok((n, _)) = raw_rtp.recv_from(&mut buf) {
                if let Ok(pkt) = RtpPacket::decode(&buf[..n]) {
                    if pkt.sequence == 1 && pkt.is_retransmission() {
                        saw_late_rtx = true;
                        break;
                    }
                }
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }
        let tx_res = tx_handle.join().unwrap().expect("file send succeeds");
        let _ = std::fs::remove_dir_all(&scratch);
        assert_eq!(tx_res["drain_ms"], json!(2_300));
        assert!(
            saw_late_rtx,
            "file-send with explicit drain_ms=2300 must retransmit late NACK at 2,100 ms (not cut short at 2,000 ms)"
        );
    }
}

#[test]
fn retransmit_history_retains_packets_across_configured_recovery_horizon() {
    // 0. Verify recovery_horizon_ms() and RetransmitBuffer horizon/addressability invariants.
    {
        let mut cfg = RistConfig::default();
        cfg.buffer_ms = 500;
        cfg.nack_interval_ms = 400;
        cfg.max_retransmits = 10; // retry_horizon = 4_000 ms; buffer + retry = 4_500 ms
        assert_eq!(cfg.recovery_horizon_ms(), 4_500);

        let mut drain_cfg = RistConfig::default();
        drain_cfg.buffer_ms = 200;
        drain_cfg.drain_ms = 5_200;
        assert_eq!(drain_cfg.recovery_horizon_ms(), 5_200);

        let mut buf = RetransmitBuffer::new(0);
        let mk = |seq: u16| {
            RtpPacket::new(
                RTP_PT_MPEG_TS,
                seq,
                u32::from(seq) * 90,
                0x2222_0000,
                false,
                vec![0x47; 16],
            )
        };
        buf.insert(1, mk(1), 100_000);
        buf.insert(2, mk(2), 1_000_000);
        buf.insert(3, mk(3), 4_600_000);
        assert!(buf.fill_percent().is_some());
        // At now = 4_600_000 us with 4_500 ms horizon (cutoff = 100_000 us), seq 1 is at exact boundary -> retained!
        buf.prune_older_than(4_600_000, 4_500_000);
        assert_eq!(buf.len(), 3);
        // 1 us later (cutoff = 100_001 us), seq 1 expires cleanly while seq 2 & 3 remain!
        buf.prune_older_than(4_600_001, 4_500_000);
        assert_eq!(buf.len(), 2);
        assert!(buf.fetch_retransmit(1, 0).is_none());
        assert!(buf.fetch_retransmit(2, 0).is_some());
        // Inserting seq > 32_768 ahead prunes unaddressable older entries (e.g. seq 2 when latest = 32_771).
        buf.insert(32_771, mk(32_771), 4_600_002);
        assert_eq!(buf.len(), 2); // seq 3 (offset 32_768) + seq 32_771 remain; seq 2 (offset 32_769) pruned!
        assert!(buf.fetch_retransmit(3, 0).is_some());
    }

    // 1. Real UDP test with small reorder_window_packets (16) and configured recovery horizon:
    //    sending 64 packets (> 2 * 16 = 32) within a few milliseconds must NOT evict seq 1..=3
    //    because they are still well inside the configured recovery horizon.
    {
        let port = reserve_even_udp_port();
        let recv_rtp_addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        let recv_rtcp_addr: SocketAddr = format!("127.0.0.1:{}", port + 1).parse().unwrap();
        let raw_rtp = UdpSocket::bind(recv_rtp_addr).unwrap();
        let raw_rtcp = UdpSocket::bind(recv_rtcp_addr).unwrap();
        raw_rtp.set_nonblocking(true).unwrap();
        raw_rtcp.set_nonblocking(true).unwrap();

        let mut cfg = RistConfig::default();
        cfg.profile = RistProfile::Simple;
        cfg.buffer_ms = 300;
        cfg.reorder_window_packets = 16;
        cfg.nack_interval_ms = 20;
        cfg.max_retransmits = 10;

        let mut sender = RistSender::open(
            RistRole::Caller,
            "127.0.0.1:0".parse().unwrap(),
            Some(recv_rtp_addr),
            cfg,
        )
        .unwrap();
        let sender_rtcp = sender.local_rtcp_addr().unwrap();

        for i in 1..=64u16 {
            let mut ts = vec![0x47u8; 188];
            ts[1] = (i >> 8) as u8;
            ts[2] = (i & 0xFF) as u8;
            sender
                .send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 3_000, i == 64, &ts)
                .unwrap();
        }
        // Drain original packets from raw_rtp.
        let mut buf = [0u8; 4096];
        let drain_end = Instant::now() + Duration::from_millis(80);
        while Instant::now() < drain_end {
            match raw_rtp.recv_from(&mut buf) {
                Ok(_) => {}
                Err(_) => thread::sleep(Duration::from_millis(2)),
            }
        }

        // Send a real RTCP Range NACK for seq 1, 2, 3 while still inside the recovery horizon.
        let nack_wire = encode_compound_rtcp(&[
            RtcpPacket::ReceiverReport {
                ssrc: 0x5544_3322,
                reports: Vec::new(),
            },
            RtcpPacket::Sdes {
                chunks: vec![(0x5544_3322, "horizon-test".to_string())],
            },
            RtcpPacket::NackRange {
                ssrc: sender.ssrc(),
                ranges: vec![RangeNackEntry {
                    start: 1,
                    additional: 2,
                }],
            },
        ])
        .unwrap();
        raw_rtcp.send_to(&nack_wire, sender_rtcp).unwrap();

        let mut recovered = Vec::new();
        let wait_end = Instant::now() + Duration::from_millis(300);
        while recovered.len() < 3 && Instant::now() < wait_end {
            sender.pump().unwrap();
            while let Ok((n, _)) = raw_rtp.recv_from(&mut buf) {
                if let Ok(pkt) = RtpPacket::decode(&buf[..n]) {
                    if pkt.is_retransmission() {
                        recovered.push((pkt.sequence, pkt.payload[2]));
                    }
                }
            }
            thread::sleep(Duration::from_millis(2));
        }

        assert_eq!(
            recovered,
            vec![(1, 1), (2, 2), (3, 3)],
            "packets within configured recovery horizon must be retransmitted even when count exceeds 2*reorder_window_packets; stats={:?}",
            sender.stats()
        );
        assert_eq!(sender.stats().rtx_not_found, 0);
    }

    // 2. Real UDP burst test with default reorder_window_packets (1024): sending 2,200 RTP
    //    packets (> old 2,048 cap) within the recovery horizon must still retain seq 1 and seq 100.
    {
        let port = reserve_even_udp_port();
        let recv_rtp_addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        let recv_rtcp_addr: SocketAddr = format!("127.0.0.1:{}", port + 1).parse().unwrap();
        let raw_rtp = UdpSocket::bind(recv_rtp_addr).unwrap();
        let raw_rtcp = UdpSocket::bind(recv_rtcp_addr).unwrap();
        raw_rtp.set_nonblocking(true).unwrap();
        raw_rtcp.set_nonblocking(true).unwrap();

        let mut cfg = RistConfig::default();
        cfg.profile = RistProfile::Simple;
        cfg.buffer_ms = 500;
        let mut sender = RistSender::open(
            RistRole::Caller,
            "127.0.0.1:0".parse().unwrap(),
            Some(recv_rtp_addr),
            cfg,
        )
        .unwrap();
        let sender_rtcp = sender.local_rtcp_addr().unwrap();

        let mut drain_buf = [0u8; 4096];
        for i in 1..=2_200u16 {
            let mut ts = vec![0x47u8; 188];
            ts[1] = (i >> 8) as u8;
            ts[2] = (i & 0xFF) as u8;
            sender
                .send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 900, i == 2_200, &ts)
                .unwrap();
            if i % 64 == 0 {
                while raw_rtp.recv_from(&mut drain_buf).is_ok() {}
            }
        }
        while raw_rtp.recv_from(&mut drain_buf).is_ok() {}

        let nack_wire = encode_compound_rtcp(&[
            RtcpPacket::ReceiverReport {
                ssrc: 0x6655_4433,
                reports: Vec::new(),
            },
            RtcpPacket::Sdes {
                chunks: vec![(0x6655_4433, "burst-horizon-test".to_string())],
            },
            RtcpPacket::NackRange {
                ssrc: sender.ssrc(),
                ranges: vec![
                    RangeNackEntry {
                        start: 1,
                        additional: 0,
                    },
                    RangeNackEntry {
                        start: 100,
                        additional: 0,
                    },
                ],
            },
        ])
        .unwrap();
        raw_rtcp.send_to(&nack_wire, sender_rtcp).unwrap();

        let mut recovered = Vec::new();
        let wait_end = Instant::now() + Duration::from_millis(400);
        while recovered.len() < 2 && Instant::now() < wait_end {
            sender.pump().unwrap();
            while let Ok((n, _)) = raw_rtp.recv_from(&mut drain_buf) {
                if let Ok(pkt) = RtpPacket::decode(&drain_buf[..n]) {
                    if pkt.is_retransmission() {
                        recovered.push(pkt.sequence);
                    }
                }
            }
            thread::sleep(Duration::from_millis(2));
        }

        assert_eq!(
            recovered,
            vec![1, 100],
            "default reorder_window_packets must not truncate retransmit history inside the configured recovery horizon; stats={:?}",
            sender.stats()
        );
        assert_eq!(sender.stats().rtx_not_found, 0);
    }
}

#[test]
fn main_profile_timeout_fires_before_first_peer_activity_and_stops_keepalives() {
    // 1. Main Profile Caller sender with silent peer (zero peer activity ever):
    //    timeout must fire after peer_idle_timeout_ms, and keep-alives must STOP afterwards.
    {
        let raw_peer = UdpSocket::bind("127.0.0.1:0").unwrap();
        raw_peer.set_nonblocking(true).unwrap();
        let peer_addr = raw_peer.local_addr().unwrap();

        let mut cfg = RistConfig::default();
        cfg.profile = RistProfile::Main;
        cfg.keepalive_startup_burst = 3;
        cfg.keepalive_startup_interval_ms = 15;
        cfg.keepalive_ms = 1_000;
        cfg.peer_idle_timeout_ms = 140;
        let mut peer_tunnel = GreTunnel::new(&cfg).unwrap();

        let mut sender = RistSender::open(
            RistRole::Caller,
            "127.0.0.1:0".parse().unwrap(),
            Some(peer_addr),
            cfg,
        )
        .unwrap();

        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(400) && !sender.is_peer_idle_timed_out() {
            sender.pump().unwrap();
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            sender.is_peer_idle_timed_out(),
            "Main Profile Caller sender must time out even before any first peer activity"
        );
        assert!(!sender.is_peer_connected());
        assert_eq!(sender.stats().peer_timeouts, 1);

        // Drain any keep-alives sent prior to timeout.
        let mut buf = [0u8; 2048];
        let mut pre_timeout_ka = 0usize;
        while let Ok((n, _)) = raw_peer.recv_from(&mut buf) {
            if matches!(
                peer_tunnel.unwrap(&buf[..n]),
                Ok(TunnelPayload::Keepalive { .. })
            ) {
                pre_timeout_ka += 1;
            }
        }
        assert!(
            pre_timeout_ka >= 1,
            "startup keep-alives should be sent prior to timeout"
        );

        let ka_count_at_timeout = sender.stats().keepalives_sent;

        // Pump past keepalive_ms (1,000 ms) after timeout: ZERO further keep-alives allowed!
        let post_start = Instant::now();
        let mut post_timeout_wire_ka = 0usize;
        while post_start.elapsed() < Duration::from_millis(1_150) {
            sender.pump().unwrap();
            while let Ok((n, _)) = raw_peer.recv_from(&mut buf) {
                if matches!(
                    peer_tunnel.unwrap(&buf[..n]),
                    Ok(TunnelPayload::Keepalive { .. })
                ) {
                    post_timeout_wire_ka += 1;
                }
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            sender.stats().keepalives_sent,
            ka_count_at_timeout,
            "Main Profile sender must stop keep-alives after timeout"
        );
        assert_eq!(
            post_timeout_wire_ka, 0,
            "zero Keep-Alive datagrams may be transmitted on the wire after timeout"
        );
        assert_eq!(
            sender.stats().peer_timeouts,
            1,
            "timeout counter must not repeatedly increment while already timed out"
        );
    }

    // 2. Main Profile Caller sender AFTER initial peer activity, when peer goes silent:
    //    must time out and MUST NOT re-arm startup burst or send further keep-alives.
    {
        let mut cfg = RistConfig::default();
        cfg.profile = RistProfile::Main;
        cfg.keepalive_startup_burst = 3;
        cfg.keepalive_startup_interval_ms = 15;
        cfg.keepalive_ms = 1_000;
        cfg.peer_idle_timeout_ms = 140;

        let mut rx = RistReceiver::open(
            RistRole::Listener,
            "127.0.0.1:0".parse().unwrap(),
            None,
            cfg.clone(),
        )
        .unwrap();
        let rx_addr = rx.local_addr().unwrap();
        let mut tx = RistSender::open(
            RistRole::Caller,
            "127.0.0.1:0".parse().unwrap(),
            Some(rx_addr),
            cfg,
        )
        .unwrap();

        for _ in 0..15 {
            tx.pump().unwrap();
            let _ = rx.receive_rtp(Duration::from_millis(10)).unwrap();
            if tx.is_peer_connected() && rx.is_peer_connected() {
                break;
            }
        }
        assert!(
            tx.is_peer_connected(),
            "caller must connect via peer keep-alive"
        );

        // Silence listener completely (do not drop rx so socket stays bound, just stop pumping it).
        let wait_start = Instant::now();
        while wait_start.elapsed() < Duration::from_millis(400) && !tx.is_peer_idle_timed_out() {
            tx.pump().unwrap();
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            tx.is_peer_idle_timed_out(),
            "caller must time out after peer goes silent"
        );
        let ka_after_timeout = tx.stats().keepalives_sent;

        let post = Instant::now();
        while post.elapsed() < Duration::from_millis(1_150) {
            tx.pump().unwrap();
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            tx.stats().keepalives_sent,
            ka_after_timeout,
            "caller must NOT re-arm startup burst or send periodic keep-alives after idle timeout"
        );
        drop(rx);
    }

    // 3. Main Profile Caller receiver with silent peer (zero peer activity ever):
    //    must also time out before first peer activity and stop keep-alives afterwards,
    //    then resume cleanly if the peer later sends a valid Keep-Alive.
    {
        let raw_peer = UdpSocket::bind("127.0.0.1:0").unwrap();
        raw_peer.set_nonblocking(true).unwrap();
        let peer_addr = raw_peer.local_addr().unwrap();

        let mut cfg = RistConfig::default();
        cfg.profile = RistProfile::Main;
        cfg.keepalive_startup_burst = 3;
        cfg.keepalive_startup_interval_ms = 15;
        cfg.keepalive_ms = 1_000;
        cfg.peer_idle_timeout_ms = 140;
        let mut peer_tunnel = GreTunnel::new(&cfg).unwrap();

        let mut receiver = RistReceiver::open(
            RistRole::Caller,
            "127.0.0.1:0".parse().unwrap(),
            Some(peer_addr),
            cfg,
        )
        .unwrap();
        let rx_addr = receiver.local_addr().unwrap();

        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(400) && !receiver.is_peer_idle_timed_out() {
            let _ = receiver.receive_rtp(Duration::from_millis(10)).unwrap();
        }
        assert!(
            receiver.is_peer_idle_timed_out(),
            "Main Profile Caller receiver must time out before first peer activity"
        );
        assert_eq!(receiver.stats().peer_timeouts, 1);

        let mut buf = [0u8; 2048];
        while raw_peer.recv_from(&mut buf).is_ok() {}
        let ka_at_timeout = receiver.stats().keepalives_sent;

        let post = Instant::now();
        let mut post_wire_ka = 0usize;
        while post.elapsed() < Duration::from_millis(1_150) {
            let _ = receiver.receive_rtp(Duration::from_millis(15)).unwrap();
            while let Ok((n, _)) = raw_peer.recv_from(&mut buf) {
                if matches!(
                    peer_tunnel.unwrap(&buf[..n]),
                    Ok(TunnelPayload::Keepalive { .. })
                ) {
                    post_wire_ka += 1;
                }
            }
        }
        assert_eq!(
            receiver.stats().keepalives_sent,
            ka_at_timeout,
            "Main Profile receiver must stop keep-alives after timeout"
        );
        assert_eq!(post_wire_ka, 0);

        // If the peer later sends a valid Keep-Alive, the receiver recovers and marks connected.
        let ka_wire = peer_tunnel.wrap_keepalive(br#"{"routing":false}"#).unwrap();
        raw_peer.send_to(&ka_wire, rx_addr).unwrap();
        let _ = receiver.receive_rtp(Duration::from_millis(30)).unwrap();
        assert!(receiver.is_peer_connected());
        assert!(!receiver.is_peer_idle_timed_out());
    }
}

// ---------------------------------------------------------------------------
// 11. Regression Tests: Simple Profile Ephemeral RTP+1 Pair, Zero-Buffer Gap
//     Expiry, and Duplicate-Safe Link Quality Accounting
// ---------------------------------------------------------------------------

#[test]
fn simple_profile_ephemeral_caller_binds_consecutive_rtp_plus_one_and_handles_direct_nack() {
    let peer_port = reserve_even_udp_port();
    let peer_rtp_addr: SocketAddr = format!("127.0.0.1:{peer_port}").parse().unwrap();
    let peer_rtcp_addr: SocketAddr = format!("127.0.0.1:{}", peer_port + 1).parse().unwrap();
    let raw_peer_rtp = UdpSocket::bind(peer_rtp_addr).unwrap();
    let raw_peer_rtcp = UdpSocket::bind(peer_rtcp_addr).unwrap();
    raw_peer_rtp.set_nonblocking(true).unwrap();
    raw_peer_rtcp.set_nonblocking(true).unwrap();

    // 1. Open 16 Simple Profile callers with ephemeral bind ("127.0.0.1:0");
    //    every one must bind an even RTP port and RTCP at RTP + 1.
    let mut cfg = RistConfig::default();
    cfg.profile = RistProfile::Simple;
    cfg.buffer_ms = 200;
    cfg.rtcp_interval_ms = 50;

    let mut callers = Vec::new();
    for i in 0..16 {
        let sender = RistSender::open(
            RistRole::Caller,
            "127.0.0.1:0".parse().unwrap(),
            Some(peer_rtp_addr),
            cfg.clone(),
        )
        .expect("open ephemeral Simple Profile caller");
        let rtp_local = sender.local_addr().unwrap();
        let rtcp_local = sender.local_rtcp_addr().unwrap();
        assert_eq!(
            rtp_local.port() % 2,
            0,
            "caller #{i}: Simple Profile ephemeral RTP port must be even, got {rtp_local}"
        );
        assert_eq!(
            rtcp_local.port(),
            rtp_local.port() + 1,
            "caller #{i}: Simple Profile RTCP port must equal RTP + 1 (rtp={rtp_local}, rtcp={rtcp_local})"
        );
        callers.push(sender);
    }

    // 2. Prove direct, unproxied RTCP NACK delivery to RTP_source_port + 1 recovers a dropped
    //    MPEG-TS packet from an ephemeral Simple Profile caller without relying on prior RTCP.
    let mut sender = callers.pop().unwrap();
    drop(callers);

    // Drain any startup SR packets so the peer derives RTCP strictly from RTP source port + 1.
    let mut buf = [0u8; 4096];
    while raw_peer_rtcp.recv_from(&mut buf).is_ok() {}

    let mut sent_payloads = Vec::new();
    for seq_idx in 1..=4u16 {
        let mut ts = vec![0x47u8; 188];
        ts[1] = 0x10;
        ts[2] = seq_idx as u8;
        ts[3] = 0xA0 | (seq_idx as u8 & 0x0F);
        sender
            .send_rtp_payload(
                RTP_PT_MPEG_TS,
                u32::from(seq_idx) * 3_000,
                seq_idx == 4,
                &ts,
            )
            .expect("send real MPEG-TS packet");
        sent_payloads.push(ts);
    }

    let mut observed_rtp_from: Option<SocketAddr> = None;
    let mut observed_ssrc: u32 = 0;
    let mut kept_seqs = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(1);
    while kept_seqs.len() < 3 && Instant::now() < deadline {
        match raw_peer_rtp.recv_from(&mut buf) {
            Ok((n, from)) => {
                let pkt = RtpPacket::decode(&buf[..n]).expect("decode real RTP");
                observed_rtp_from = Some(from);
                observed_ssrc = pkt.original_ssrc();
                // Simulate unproxied loss of sequence 2.
                if pkt.sequence != 2 {
                    kept_seqs.push(pkt.sequence);
                }
            }
            Err(_) => thread::sleep(Duration::from_millis(2)),
        }
    }
    let sender_rtp_src = observed_rtp_from.expect("peer must receive sender RTP packets");
    assert_eq!(sender_rtp_src, sender.local_addr().unwrap());
    assert_eq!(kept_seqs, vec![1, 3, 4]);

    // Send a conforming VSF TR-06-1 Range NACK for sequence 2 directly to RTP_source_port + 1.
    let derived_sender_rtcp = SocketAddr::new(sender_rtp_src.ip(), sender_rtp_src.port() + 1);
    assert_eq!(derived_sender_rtcp, sender.local_rtcp_addr().unwrap());
    let nack_wire = encode_compound_rtcp(&[
        RtcpPacket::ReceiverReport {
            ssrc: 0x4444_0000,
            reports: Vec::new(),
        },
        RtcpPacket::Sdes {
            chunks: vec![(0x4444_0000, "direct-peer".to_string())],
        },
        RtcpPacket::NackRange {
            ssrc: observed_ssrc,
            ranges: encode_range_nacks(&[2]),
        },
    ])
    .expect("encode NACK");
    raw_peer_rtcp
        .send_to(&nack_wire, derived_sender_rtcp)
        .expect("send direct RTCP NACK to RTP+1");

    let mut recovered: Option<RtpPacket> = None;
    let rtx_deadline = Instant::now() + Duration::from_secs(2);
    while recovered.is_none() && Instant::now() < rtx_deadline {
        sender.pump().unwrap();
        while let Ok((n, _from)) = raw_peer_rtp.recv_from(&mut buf) {
            let pkt = RtpPacket::decode(&buf[..n]).expect("decode retransmitted RTP");
            if pkt.sequence == 2 && pkt.is_retransmission() {
                recovered = Some(pkt);
                break;
            }
        }
        if recovered.is_none() {
            thread::sleep(Duration::from_millis(5));
        }
    }
    let rtx = recovered
        .expect("ephemeral Simple caller must receive direct NACK on RTP+1 and retransmit seq 2");
    assert_eq!(rtx.payload, sent_payloads[1]);
    assert_eq!(rtx.original_ssrc(), observed_ssrc);
    assert!(sender.stats().nacks_received >= 1);
    assert!(sender.stats().retransmitted_packets >= 1);
}

#[test]
fn zero_jitter_buffer_expires_permanent_gaps_without_stalling_later_packets() {
    // 1. Direct JitterBuffer unit verification on real MPEG-TS RTP packets:
    //    push seq 1 and seq 3 (permanent gap at seq 2), pop with buffer_us = 0.
    let mut jb = JitterBuffer::new(128);
    let make_ts = |seq: u16| {
        let mut payload = vec![0x47u8; 188];
        payload[1] = 0x22;
        payload[2] = seq as u8;
        RtpPacket::new(
            RTP_PT_MPEG_TS,
            seq,
            u32::from(seq) * 3_000,
            0x3333_0000,
            false,
            payload,
        )
    };

    assert_eq!(jb.push(make_ts(1), 1_000), JitterInsertOutcome::Accepted);
    assert_eq!(jb.push(make_ts(3), 2_000), JitterInsertOutcome::Accepted);
    assert_eq!(jb.missing_count(), 1);

    let first_pop = jb.pop_ready(2_000, 0, false);
    let seqs: Vec<u16> = first_pop.iter().map(|p| p.sequence).collect();
    assert_eq!(
        seqs,
        vec![1, 3],
        "zero jitter buffer must expire missing head seq 2 and immediately release seq 3"
    );
    assert_eq!(jb.missing_count(), 0);
    assert_eq!(jb.buffered_count(), 0);
    assert_eq!(jb.late_dropped_packets, 1);

    // Subsequent packet after the gap also releases cleanly with no lingering stall.
    assert_eq!(jb.push(make_ts(4), 3_000), JitterInsertOutcome::Accepted);
    let next_pop = jb.pop_ready(3_000, 0, false);
    assert_eq!(
        next_pop.iter().map(|p| p.sequence).collect::<Vec<_>>(),
        vec![4]
    );

    // 2. End-to-end real UDP verification through RistReceiver::receive_rtp with buffer_ms = 0:
    //    raw peer sends seq 1, drops seq 2 permanently, then sends seq 3 and seq 4.
    let recv_port = reserve_even_udp_port();
    let recv_addr: SocketAddr = format!("127.0.0.1:{recv_port}").parse().unwrap();
    let mut rx_cfg = RistConfig::default();
    rx_cfg.profile = RistProfile::Simple;
    rx_cfg.buffer_ms = 0;

    let mut receiver = RistReceiver::open(RistRole::Listener, recv_addr, None, rx_cfg)
        .expect("open zero-buffer rx");
    let raw_tx = UdpSocket::bind("127.0.0.1:0").unwrap();

    raw_tx
        .send_to(&make_ts(1).encode().unwrap(), recv_addr)
        .unwrap();
    let got1 = receiver.receive_rtp(Duration::from_millis(80)).unwrap();
    assert_eq!(got1.iter().map(|p| p.sequence).collect::<Vec<_>>(), vec![1]);

    // Skip seq 2 permanently, send seq 3 and seq 4 over real loopback UDP.
    raw_tx
        .send_to(&make_ts(3).encode().unwrap(), recv_addr)
        .unwrap();
    raw_tx
        .send_to(&make_ts(4).encode().unwrap(), recv_addr)
        .unwrap();

    let mut got_after_gap = Vec::new();
    let deadline = Instant::now() + Duration::from_millis(300);
    while got_after_gap.len() < 2 && Instant::now() < deadline {
        got_after_gap.extend(receiver.receive_rtp(Duration::from_millis(20)).unwrap());
    }
    assert_eq!(
        got_after_gap.iter().map(|p| p.sequence).collect::<Vec<_>>(),
        vec![3, 4],
        "RistReceiver with buffer_ms=0 must release seq 3 and 4 behind permanent gap at seq 2"
    );
    assert_eq!(receiver.stats().late_dropped_packets, 1);
}

#[test]
fn duplicate_rtp_packets_do_not_penalize_reported_link_quality() {
    // 1. Direct RistStats accounting: duplicates without loss must report 100.0%,
    //    and duplicates combined with real loss must reflect only unique loss ratio.
    let mut dup_no_loss = RistStats::default();
    dup_no_loss.packets_received = 2;
    dup_no_loss.duplicate_packets = 1;
    dup_no_loss.late_dropped_packets = 0;
    assert_eq!(
        dup_no_loss.quality_percent(),
        Some(100.0),
        "1 unique packet + 1 duplicate with 0 loss must report 100% quality"
    );
    assert_eq!(dup_no_loss.to_json()["quality_percent"], json!(100.0));

    let mut dup_with_loss = RistStats::default();
    dup_with_loss.packets_received = 12; // 8 unique + 4 duplicates
    dup_with_loss.duplicate_packets = 4;
    dup_with_loss.late_dropped_packets = 2; // 2 unique lost => 8 / (8 + 2) = 80.0%
    assert_eq!(dup_with_loss.quality_percent(), Some(80.0));
    assert_eq!(dup_with_loss.to_json()["quality_percent"], json!(80.0));

    // 2. Real loopback UDP verification for both Simple Profile and Main Profile:
    //    send real MPEG-TS RTP packets with intentional duplicate datagrams on the wire.
    for profile in [RistProfile::Simple, RistProfile::Main] {
        let mut cfg = RistConfig::default();
        cfg.profile = profile;
        cfg.buffer_ms = 0;
        let bind_addr: SocketAddr = if profile == RistProfile::Simple {
            format!("127.0.0.1:{}", reserve_even_udp_port())
                .parse()
                .unwrap()
        } else {
            "127.0.0.1:0".parse().unwrap()
        };
        let mut receiver =
            RistReceiver::open(RistRole::Listener, bind_addr, None, cfg.clone()).unwrap();
        let recv_addr = receiver.local_addr().unwrap();
        let raw_tx = UdpSocket::bind("127.0.0.1:0").unwrap();
        let mut tx_tunnel = (profile == RistProfile::Main).then(|| GreTunnel::new(&cfg).unwrap());

        let mut send_wire = |pkt: &RtpPacket| {
            let raw = pkt.encode().unwrap();
            let wire = if let Some(ref mut t) = tx_tunnel {
                t.wrap_rtp(&raw).unwrap()
            } else {
                raw
            };
            raw_tx.send_to(&wire, recv_addr).unwrap();
        };

        let mut payload1 = vec![0x47u8; 188];
        payload1[1] = 0x55;
        payload1[2] = 0x01;
        let pkt1 = RtpPacket::new(RTP_PT_MPEG_TS, 1, 3_000, 0x6666_0000, false, payload1);

        let mut payload2 = vec![0x47u8; 188];
        payload2[1] = 0x55;
        payload2[2] = 0x02;
        let pkt2 = RtpPacket::new(RTP_PT_MPEG_TS, 2, 6_000, 0x6666_0000, true, payload2);

        // Send pkt1 twice (duplicate while/after playout) and pkt2 twice -> 4 arrivals, 2 unique, 2 duplicates, 0 lost.
        send_wire(&pkt1);
        send_wire(&pkt1.as_retransmission());
        send_wire(&pkt2);
        send_wire(&pkt2);

        let mut received_seqs = Vec::new();
        let deadline = Instant::now() + Duration::from_millis(300);
        while (receiver.stats().packets_received < 4) && Instant::now() < deadline {
            for p in receiver.receive_rtp(Duration::from_millis(15)).unwrap() {
                received_seqs.push(p.sequence);
            }
        }
        assert_eq!(
            received_seqs,
            vec![1, 2],
            "{profile:?} must deliver each unique packet once"
        );
        let st = receiver.stats();
        assert_eq!(st.packets_received, 4, "{profile:?} stats={st:?}");
        assert_eq!(st.duplicate_packets, 2, "{profile:?} stats={st:?}");
        assert_eq!(st.late_dropped_packets, 0, "{profile:?} stats={st:?}");
        assert_eq!(
            st.quality_percent(),
            Some(100.0),
            "{profile:?}: duplicate RTP packets with zero loss must report 100.0% quality, stats={st:?}"
        );
        assert_eq!(st.to_json()["quality_percent"], json!(100.0));
    }
}
