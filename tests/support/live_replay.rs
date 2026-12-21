use crate::footage::{self, Clip};
use crate::replay_buffer::{CaptureMode, PacketKind, ReplayBuffer, ReplayConfig, ReplayPacket};

#[test]
fn captured_packets_save_as_decodable_movie() {
    let width = 32usize;
    let height = 32usize;
    let mut ring =
        ReplayBuffer::new(ReplayConfig::new(CaptureMode::Professional, 1000, 1024 * 1024).unwrap());
    for index in 0..3u64 {
        let mut bgra = vec![0u8; width * height * 4];
        for pixel in bgra.chunks_exact_mut(4) {
            pixel.copy_from_slice(&[(index * 20) as u8, 60, 100, 255]);
        }
        ring.push(ReplayPacket {
            kind: if index == 0 {
                PacketKind::KeyFrame
            } else {
                PacketKind::DeltaFrame
            },
            pts_ms: index * 40,
            bytes: bgra,
        })
        .unwrap();
    }
    let flushed = ring.flush(80, 1000).unwrap();
    assert_eq!(flushed.video_packet_count, 3);
    let frames = flushed
        .packets
        .iter()
        .filter(|packet| matches!(packet.kind, PacketKind::KeyFrame | PacketKind::DeltaFrame))
        .map(|packet| {
            let mut rgb = Vec::with_capacity(width * height * 3);
            for pixel in packet.bytes.chunks_exact(4) {
                rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
            }
            rgb
        })
        .collect();
    let movie = Clip {
        width,
        height,
        fps: (25, 1),
        frames,
        audio: Vec::new(),
    };
    let output = std::path::PathBuf::from(format!(
        "bloat/tmp/live-replay-{}-{}.mp4",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(output.parent().unwrap()).unwrap();
    footage::write(&output, &movie, 400).unwrap();
    assert!(std::fs::metadata(&output).unwrap().len() > 0);
    let decoded = footage::read(&output).unwrap();
    assert_eq!(decoded.frames.len(), 3);
    assert_eq!((decoded.width, decoded.height), (width, height));
}
