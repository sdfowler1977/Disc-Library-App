#[allow(dead_code)]
#[path = "../src/media_pipeline/av1.rs"]
mod av1;
#[allow(dead_code)]
#[path = "../src/media_pipeline/av1_cdf.rs"]
mod av1_cdf;
#[allow(dead_code)]
#[path = "../src/media_pipeline/av1_dsp.rs"]
mod av1_dsp;
#[path = "../src/media_pipeline/compute.rs"]
mod compute;
#[path = "../src/media_pipeline/h264.rs"]
mod h264;
#[path = "../src/media_pipeline/h264_cabac.rs"]
mod h264_cabac;
#[path = "../src/media_pipeline/h264_deblock.rs"]
mod h264_deblock;
#[path = "../src/media_pipeline/metadata.rs"]
mod metadata;
#[path = "../src/overrides.rs"]
pub mod overrides;
#[path = "../src/media_pipeline/types.rs"]
mod types;
// The hardware decoder travels with the analysis module it serves; this
// harness exercises the analysis path, so the dead-code lint is scoped off
// for this compilation of it.
#[path = "../src/media_pipeline/ac3.rs"]
mod ac3;
#[path = "../src/media_pipeline/analysis.rs"]
mod analysis;
#[path = "../src/media_pipeline/containers.rs"]
mod containers;
#[allow(dead_code)]
#[path = "../src/media_pipeline/hardware_decode.rs"]
mod hardware_decode;
#[path = "../src/media_pipeline/legacy.rs"]
mod legacy;
#[path = "../src/media_pipeline/mp2.rs"]
mod mp2;
#[path = "../src/media_pipeline/mp4.rs"]
mod mp4;
#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;
#[path = "../src/media_pipeline/picture_clock.rs"]
mod picture_clock;
#[path = "../src/media_pipeline/profile.rs"]
mod profile;
#[path = "../src/media_pipeline/ps.rs"]
mod ps;
#[path = "../src/media_pipeline/source.rs"]
mod source;
#[path = "../src/media_pipeline/transport.rs"]
mod transport;
mod media_pipeline {
    pub(crate) use crate::{ac3, analysis, compute, h264, mp4, mpeg2, types};
    #[cfg(test)]
    pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("{prefix}-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }
}
use ac3::{generate_ac3_stream, split_syncframes, Ac3Role};
use compute::ComputeTopology;
use h264::RealH264Encoder;
use mp4::{AudioTrackSpec, Mp4Writer};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use types::{MediaTags, MemoryPolicy};

struct Server(std::process::Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn fixture(dir: &Path) -> PathBuf {
    let path = dir.join("source.mp4");
    let mut writer = Mp4Writer::create(&path, 64, 32, 25, &MediaTags::default(), &[]).unwrap();
    let mut encoder = RealH264Encoder::new(64, 32, 25, 1000);
    writer.set_video_config(encoder.avcc_record());
    // The selected main track is declared first: the writer keeps the
    // declared order and marks the first sound track as the default, so the
    // fixture declares the English main track ahead of the French alternate.
    let english = writer.add_audio(AudioTrackSpec::ac3("English", *b"eng", 48_000, 2));
    let french = writer.add_audio(AudioTrackSpec::ac3("French", *b"fra", 48_000, 2));
    writer.set_audio_frame_samples(english, 1536);
    writer.set_audio_frame_samples(french, 1536);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let (y, u, v) = (vec![100; 64 * 32], vec![128; 32 * 16], vec![128; 32 * 16]);
    let packets = split_syncframes(&generate_ac3_stream(5, Ac3Role::Main)).frames;
    for (index, packet) in packets.iter().enumerate() {
        if index < 4 {
            let (video, _) =
                encoder.encode_yuv420p(&topology, &y, &u, &v, index as u64 * 40_000, index == 0);
            writer
                .write_video_sample(&video.avcc_sample, video.keyframe)
                .unwrap();
        }
        writer.write_audio_sample(english, packet).unwrap();
        writer.write_audio_sample(french, packet).unwrap();
    }
    writer.finish().unwrap();
    path
}

fn assert_tracks(path: &Path) {
    assert_eq!(path.extension().and_then(|s| s.to_str()), Some("mp4"));
    let tracks = mp4::read_tracks(path).unwrap();
    assert!(tracks.iter().any(|t| t.is_video() && !t.sizes.is_empty()));
    let audio: Vec<_> = tracks.iter().filter(|t| t.handler == *b"soun").collect();
    assert_eq!(audio.len(), 2);
    assert_eq!(audio[0].language, *b"eng");
    assert_eq!(audio[0].name, "English");
    assert!(audio[0].enabled);
    assert!(!audio[1].enabled);
    assert!(audio.iter().all(|track| track.alternate_group == 1));
    assert!(audio
        .iter()
        .any(|track| track.language == *b"fra" && track.name == "French"));
    for track in audio {
        assert!(!track.sizes.is_empty());
        let mut file = fs::File::open(path).unwrap();
        assert!(!mp4::read_sample(&mut file, track, 0).unwrap().is_empty());
    }
    let bytes = fs::read(path).unwrap();
    let headers: Vec<_> = bytes
        .windows(4)
        .enumerate()
        .filter_map(|(offset, marker)| (marker == b"tkhd").then_some(offset))
        .collect();
    assert_eq!(headers.len(), 3);
    for (index, offset) in headers.into_iter().skip(1).enumerate() {
        assert_eq!(
            &bytes[offset + 4..offset + 8],
            if index == 0 {
                &[0, 0, 0, 3]
            } else {
                &[0, 0, 0, 2]
            }
        );
        assert_eq!(&bytes[offset + 38..offset + 40], &1u16.to_be_bytes());
    }
}

fn audio_packets(path: &Path) -> Vec<Vec<Vec<u8>>> {
    let tracks = mp4::read_tracks(path).unwrap();
    let mut file = fs::File::open(path).unwrap();
    tracks
        .iter()
        .filter(|track| track.handler == *b"soun")
        .map(|track| {
            (0..track.sizes.len())
                .map(|index| mp4::read_sample(&mut file, track, index).unwrap())
                .collect()
        })
        .collect()
}

#[test]
fn binary_and_served_delivery_preserve_both_tracks() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("delivery-tracks-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let mut settings = [""; 11];
    settings[9] = "true";
    fs::write(dir.join("settings"), settings.join("\n")).unwrap();
    let source = fixture(&dir);
    let output = dir.join("cli.mp4");
    let binary = env!("CARGO_BIN_EXE_disc-library");
    let fast = dir.join("fast.mp4");
    let input =
        json!({"source":source,"output":fast,"mode":"render","spans":[{"start":0,"end":4}]});
    let result = Command::new(binary)
        .env("DISC_LIBRARY_DATA", &dir)
        .args(["--proxy-smartrender", &input.to_string()])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let receipt: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(receipt["copied_frames"], 4, "{receipt}");
    assert_tracks(&fast);
    let original_packets = audio_packets(&source);
    let copied_packets = audio_packets(&fast);
    assert_eq!(original_packets.len(), 2);
    for (original, copied) in original_packets.iter().zip(&copied_packets) {
        assert_eq!(original.len(), 5);
        assert_eq!(copied, original);
        assert!(copied
            .iter()
            .all(|packet| !packet.is_empty() && packet.iter().any(|byte| *byte != 0)));
    }
    let result = Command::new(binary)
        .env("DISC_LIBRARY_DATA", &dir)
        .args([
            "--pipeline",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
            "archival-master",
            "--cpu",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_tracks(&output);

    let chained = dir.join("chained.mp4");
    let steps = json!([
        {"operation":"audio_restoration"},
        {"operation":"video_filters","amount":1.2,"radius":1,"threshold":0.0}
    ]);
    let result = Command::new(binary)
        .env("DISC_LIBRARY_DATA", &dir)
        .args([
            "--pipeline",
            source.to_str().unwrap(),
            chained.to_str().unwrap(),
            "archival-master",
            "--steps",
            &steps.to_string(),
            "--cpu",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_tracks(&chained);

    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        Command::new(binary)
            .env("DISC_LIBRARY_DATA", &dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut line = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert!(line.contains("/mcp"));
    let key = fs::read_to_string(dir.join("server.key")).unwrap();
    let served = dir.join("served.mp4");
    let input = json!({"source":source,"output":served});
    let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"video_filters","arguments":{"input":input.to_string()}}}).to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(stream, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}", key.trim(), body.len()).unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(reply["result"]["isError"], false, "{reply}");
    assert_tracks(&served);
}
