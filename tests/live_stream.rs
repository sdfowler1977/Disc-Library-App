use disc_library::transport_srt;
#[path = "../src/stream.rs"]
mod stream;

use serde_json::json;
use std::net::UdpSocket;
use std::thread;
use std::time::Duration;
use stream::{LiveLink, LivePacket};
use transport_srt::{FecMatrix, PeerRole, TransportConfig};

fn config() -> TransportConfig {
    TransportConfig::new(200, 5_000, 1200, 0, FecMatrix::new(2, 2).unwrap(), 256).unwrap()
}

#[test]
fn cli_live_actions_share_encoded_wire_path() {
    let reserved = UdpSocket::bind("127.0.0.1:0").unwrap();
    let address = reserved.local_addr().unwrap();
    drop(reserved);
    let receiver = thread::spawn(move || {
        stream::operation(&json!({
            "action":"live-receive", "role":"listener", "bind":address.to_string(),
            "passphrase":"cli phrase", "count":1, "timeout_ms":4000
        }))
    });
    thread::sleep(Duration::from_millis(30));
    let sent = stream::operation(&json!({
        "action":"live-send", "role":"caller", "peer":address.to_string(),
        "passphrase":"cli phrase", "timeout_ms":4000,
        "packets":[{"kind":1,"pts_ms":42,"payload_base64":"AQIDBA=="}]
    }))
    .unwrap();
    let received = receiver.join().unwrap().unwrap();
    assert_eq!(sent["packets"], 1);
    assert_eq!(received["packets"][0]["kind"], 1);
    assert_eq!(received["packets"][0]["pts_ms"], 42);
    assert_eq!(received["packets"][0]["payload_base64"], "AQIDBA==");
}

#[test]
fn file_transfer_with_explicit_passphrase_remains_compatible() {
    let reserved = UdpSocket::bind("127.0.0.1:0").unwrap();
    let address = reserved.local_addr().unwrap();
    drop(reserved);
    let scratch = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bloat/tmp");
    std::fs::create_dir_all(&scratch).unwrap();
    let mark = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let source = scratch.join(format!("srt-source-{mark}"));
    let output = scratch.join(format!("srt-received-{mark}"));
    let content = vec![73u8; 4096];
    std::fs::write(&source, &content).unwrap();
    let receiver = thread::spawn(move || {
        stream::operation(&json!({
            "action":"receive", "bind":address.to_string(), "output":output,
            "passphrase":"transfer phrase", "timeout_ms":10000
        }))
        .map(|result| (result, output))
    });
    thread::sleep(Duration::from_millis(30));
    let sent = stream::operation(&json!({
        "action":"send", "peer":address.to_string(), "source":source,
        "passphrase":"transfer phrase", "timeout_ms":10000
    }));
    let (received, output) = receiver.join().unwrap().unwrap();
    assert!(sent.is_ok(), "{sent:?}");
    assert_eq!(received["bytes"], content.len());
    assert_eq!(std::fs::read(output).unwrap(), content);
}

#[test]
fn encrypted_live_packets_cross_udp_and_wrong_passphrase_fails() {
    let reserved = UdpSocket::bind("127.0.0.1:0").unwrap();
    let address = reserved.local_addr().unwrap();
    drop(reserved);
    let listener = thread::spawn(move || {
        let mut link = LiveLink::open(
            PeerRole::Listener,
            address,
            None,
            "shared program phrase",
            config(),
            Duration::from_secs(4),
        )?;
        let deadline = std::time::Instant::now() + Duration::from_secs(4);
        loop {
            for packet in link.receive(Duration::from_millis(50))? {
                return Ok::<_, String>(packet);
            }
            if std::time::Instant::now() >= deadline {
                return Err("no encoded packet".into());
            }
        }
    });
    thread::sleep(Duration::from_millis(30));
    let mut caller = LiveLink::open(
        PeerRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(address),
        "shared program phrase",
        config(),
        Duration::from_secs(4),
    )
    .unwrap();
    let packet = LivePacket {
        kind: 2,
        pts_ms: 123_456,
        payload: vec![7; 4096],
    };
    caller.send(&packet).unwrap();
    assert_eq!(listener.join().unwrap().unwrap(), packet);

    let reserved = UdpSocket::bind("127.0.0.1:0").unwrap();
    let address = reserved.local_addr().unwrap();
    drop(reserved);
    let listener = thread::spawn(move || {
        LiveLink::open(
            PeerRole::Listener,
            address,
            None,
            "correct phrase",
            config(),
            Duration::from_secs(2),
        )
        .map(|_| ())
    });
    thread::sleep(Duration::from_millis(30));
    let caller = LiveLink::open(
        PeerRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(address),
        "different phrase",
        config(),
        Duration::from_secs(2),
    );
    assert!(caller.is_err());
    assert!(listener.join().unwrap().is_err());
}
